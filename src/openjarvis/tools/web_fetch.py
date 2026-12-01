"""Dedicated model-agnostic, SSRF-safe 3-tier web_fetch tool.

Pipeline:
1. Execution-layer Online/Offline check + ``blocked_domains`` guard.
2. Cache lookup in ``.assistant/web_cache.db`` (unless ``refresh=True``).
3. Pre-fetch fast-paths (GitHub ``/blob/`` -> ``raw.githubusercontent.com``,
   arXiv ``/abs/`` & ``/pdf/`` -> ``/html/`` with stub fallback to ``/pdf/``,
   ``Accept: text/markdown`` content negotiation).
4. SSRF-safe 3-tier fetch with manual redirect hops (<= 5), header-first MIME
   guard, and streaming byte caps (5 MB text / 20 MB PDF):
   - Tier 1: ``httpx.AsyncClient`` (12s timeout, proxy)
   - Tier 2: ``curl_cffi.requests.AsyncSession(impersonate="chrome")`` streamed
     via ``stream=True`` + ``aiter_content()``
   - Tier 3: Unified ``CamoufoxManager`` (only when ``allow_browser=True``)
5. Real extraction via ``asyncio.to_thread()``:
   - HTML -> Markdown via ``trafilatura`` + code/docs recall guard + ``lxml`` fallback
   - PDF -> Markdown via upfront ``pymupdf`` encryption & scanned-PDF check ->
     ``pymupdf4llm`` + per-page ``pdfplumber`` fallback (<= 60 pages, in-memory)
6. Cache full Markdown BEFORE pagination or ``focus_query`` reranking.
7. Model-agnostic budget resolution + Markdown-aware chunking + code/Unicode
   BM25 + ``:8081`` ``Qwen3EmbeddingClient`` hybrid reranking (5s timeout).
8. Nonce-hardened untrusted-content delimiters + structured ``metadata.sources``.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urljoin, urlparse

import httpx

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._async_runtime import (
    get_execution_context,
    resolve_active_context_window,
    run_async,
)
from openjarvis.tools._stubs import BaseTool, ToolSpec
from openjarvis.tools._web_security import ssrf_safe_check, wrap_untrusted_web_content
from openjarvis.tools.browser import get_camoufox_manager
from openjarvis.tools.web_cache import canonicalize_url, get_web_cache
from openjarvis.tools.web_settings import (
    find_blocked_domain,
    get_web_settings,
    is_web_access_enabled,
)

logger = logging.getLogger(__name__)

_MAX_REDIRECTS = 5
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_TIER1_TIMEOUT_S = 12.0
_TIER2_TIMEOUT_S = 15.0
_TIER3_TIMEOUT_S = 20.0
_MAX_TEXT_BYTES = 5 * 1024 * 1024  # 5 MB
_MAX_PDF_BYTES = 20 * 1024 * 1024  # 20 MB
_MAX_PDF_PAGES = 60
_EMBED_TIMEOUT_S = 5.0

_DETAIL_BUDGETS: Dict[str, int] = {
    "compact": 4_000,
    "standard": 12_000,
    "full": 32_000,
}

_ACCEPT_HEADER = (
    "text/markdown, text/html;q=0.9, application/xhtml+xml;q=0.8, */*;q=0.5"
)
_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

_UNSUPPORTED_MIME_PREFIXES = ("image/", "video/", "audio/")
_UNSUPPORTED_MIME_EXACT = frozenset(
    {
        "application/zip",
        "application/x-zip-compressed",
        "application/gzip",
        "application/x-tar",
        "application/x-7z-compressed",
        "application/x-rar-compressed",
        "application/octet-stream",
        "application/x-msdownload",
        "application/x-executable",
        "application/x-dosexec",
        "application/vnd.microsoft.portable-executable",
    }
)
_ALLOWED_MIME_TOKENS = (
    "text/html",
    "application/xhtml+xml",
    "application/pdf",
    "text/plain",
    "text/markdown",
    "text/x-markdown",
    "application/json",
    "text/json",
    "application/xml",
    "text/xml",
    "application/rss+xml",
    "application/atom+xml",
)

_WAF_MARKERS = (
    "just a moment...",
    "cf-browser-verification",
    "attention required! | cloudflare",
    "checking your browser",
    "enable javascript and cookies to continue",
)
_HARD_BLOCK_MARKERS = (
    "please verify you are a human",
    "g-recaptcha",
    "h-captcha",
    "cf-turnstile",
    "subscribe to continue reading",
    "sign in to continue reading",
    "create a free account to continue",
)
_SPA_MARKERS = (
    "<noscript",
    'id="root"',
    "id='root'",
    'id="app"',
    "id='app'",
    'id="__next"',
    "id='__next'",
    "enable javascript",
)

_GITHUB_BLOB_RE = re.compile(
    r"^https?://github\.com/([^/]+)/([^/]+)/blob/(.+)$",
    re.IGNORECASE,
)
_ARXIV_RE = re.compile(
    r"^https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/"
    r"((?:\d{4}\.\d{4,5}|[a-z\-]+/\d{7})(?:v\d+)?)(?:\.pdf)?/?$",
    re.IGNORECASE,
)


class _FetchPipelineError(Exception):
    def __init__(self, code: str, message: str, *, status_code: Optional[int] = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass
class _RawFetchResponse:
    url: str
    final_url: str
    status_code: int
    content_type: str
    body: bytes
    tier: str


@dataclass
class MarkdownChunk:
    index: int
    start_char: int
    end_char: int
    text: str


@dataclass
class WebFetchData:
    url: str
    final_url: str
    title: str
    content_md: str
    content_type: str
    tier: str
    content_hash: str
    fetched_at: str
    from_cache: bool = False
    is_pdf: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Budget resolution
# ---------------------------------------------------------------------------


def resolve_max_chars(
    *,
    max_chars: Optional[int] = None,
    detail: Optional[str] = None,
    context_window: Optional[int] = None,
) -> int:
    """Resolve model-agnostic character budget for ``web_fetch`` output."""
    if max_chars is not None:
        return max(500, min(60_000, int(max_chars)))
    if detail is not None:
        d = str(detail).strip().lower()
        if d in _DETAIL_BUDGETS:
            return _DETAIL_BUDGETS[d]
    ctx_win = (
        context_window
        if context_window is not None
        else resolve_active_context_window()
    )
    if ctx_win is None:
        return 12_000
    if ctx_win <= 16_384:
        return 6_000
    if ctx_win < 65_536:
        return 14_000
    return 28_000


# ---------------------------------------------------------------------------
# Pre-fetch fast-path resolvers & MIME helpers
# ---------------------------------------------------------------------------


def resolve_fast_path_url(url: str) -> Tuple[Optional[str], Optional[str]]:
    """Return ``(fast_url, kind)`` for GitHub blob / arXiv URLs, else ``(None, None)``."""
    parsed = urlparse(url)
    clean_no_qf = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"

    m_gh = _GITHUB_BLOB_RE.match(clean_no_qf)
    if m_gh:
        owner, repo, ref_and_path = m_gh.group(1), m_gh.group(2), m_gh.group(3)
        return (
            f"https://raw.githubusercontent.com/{owner}/{repo}/{ref_and_path}",
            "github_raw",
        )

    m_ax = _ARXIV_RE.match(clean_no_qf)
    if m_ax:
        arxiv_id = m_ax.group(1)
        return f"https://arxiv.org/html/{arxiv_id}", f"arxiv_html:{arxiv_id}"

    return None, None


def _base_mime(content_type: str) -> str:
    return (content_type or "").split(";", 1)[0].strip().lower()


def _is_unsupported_mime(content_type: str) -> bool:
    mime = _base_mime(content_type)
    if not mime:
        return False
    if mime in _UNSUPPORTED_MIME_EXACT:
        return True
    if any(mime.startswith(p) for p in _UNSUPPORTED_MIME_PREFIXES):
        return True
    if any(tok in mime for tok in _ALLOWED_MIME_TOKENS):
        return False
    if mime.startswith("text/"):
        return False
    return True


def _is_pdf_response(content_type: str, body: bytes) -> bool:
    if "application/pdf" in _base_mime(content_type):
        return True
    return body[:5] == b"%PDF-"


def _has_waf_marker(text: str) -> bool:
    low = (text or "")[:16_000].lower()
    return any(marker in low for marker in _WAF_MARKERS)


def _has_hard_block_marker(text: str) -> bool:
    low = (text or "")[:16_000].lower()
    return any(marker in low for marker in _HARD_BLOCK_MARKERS)


def _has_spa_marker(html: str) -> bool:
    low = (html or "")[:32_000].lower()
    return any(marker in low for marker in _SPA_MARKERS)


def _check_url_allowed(url: str, blocked_domains: List[str]) -> None:
    ssrf_err = ssrf_safe_check(url)
    if ssrf_err:
        raise _FetchPipelineError("ssrf_blocked", f"SSRF blocked: {ssrf_err}")
    blocked = find_blocked_domain(url, blocked_domains)
    if blocked:
        raise _FetchPipelineError(
            "blocked_domain",
            f"URL host is in blocked_domains ('{blocked}').",
        )


# ---------------------------------------------------------------------------
# Tier 1 (httpx) & Tier 2 (curl_cffi streamed) fetchers
# ---------------------------------------------------------------------------


async def _fetch_tier1_httpx(
    url: str,
    *,
    proxy_url: Optional[str],
    blocked_domains: List[str],
    timeout: float = _TIER1_TIMEOUT_S,
) -> _RawFetchResponse:
    headers = {"User-Agent": _USER_AGENT, "Accept": _ACCEPT_HEADER}
    client_kwargs: Dict[str, Any] = {
        "follow_redirects": False,
        "timeout": timeout,
        "headers": headers,
        "trust_env": False,
    }
    if proxy_url:
        client_kwargs["proxy"] = proxy_url

    current_url = url
    async with httpx.AsyncClient(**client_kwargs) as client:
        for _ in range(_MAX_REDIRECTS + 1):
            _check_url_allowed(current_url, blocked_domains)
            async with client.stream("GET", current_url) as resp:
                if resp.status_code in _REDIRECT_STATUSES:
                    location = resp.headers.get("location", "").strip()
                    if not location:
                        break
                    current_url = urljoin(str(resp.url), location)
                    continue

                ctype = resp.headers.get("content-type", "")
                if resp.status_code < 400 and _is_unsupported_mime(ctype):
                    raise _FetchPipelineError(
                        "unsupported_content_type",
                        f"Unsupported content type '{_base_mime(ctype)}' for {current_url}.",
                        status_code=resp.status_code,
                    )

                is_pdf = "application/pdf" in _base_mime(ctype)
                byte_cap = _MAX_PDF_BYTES if is_pdf else _MAX_TEXT_BYTES
                cl_hdr = resp.headers.get("content-length")
                if cl_hdr and cl_hdr.isdigit() and int(cl_hdr) > byte_cap:
                    raise _FetchPipelineError(
                        "response_too_large",
                        f"Response exceeds {byte_cap // (1024 * 1024)} MB limit.",
                        status_code=resp.status_code,
                    )

                chunks: list[bytes] = []
                total = 0
                async for chunk in resp.aiter_bytes():
                    if not chunk:
                        continue
                    if total == 0 and not is_pdf and chunk[:5] == b"%PDF-":
                        is_pdf = True
                        byte_cap = _MAX_PDF_BYTES
                    total += len(chunk)
                    if total > byte_cap:
                        raise _FetchPipelineError(
                            "response_too_large",
                            f"Response stream exceeded {byte_cap // (1024 * 1024)} MB cap.",
                            status_code=resp.status_code,
                        )
                    chunks.append(chunk)

                return _RawFetchResponse(
                    url=url,
                    final_url=str(resp.url),
                    status_code=resp.status_code,
                    content_type=ctype,
                    body=b"".join(chunks),
                    tier="httpx",
                )

    raise _FetchPipelineError(
        "too_many_redirects",
        f"Exceeded maximum of {_MAX_REDIRECTS} redirects for {url}.",
    )


async def _fetch_tier2_curl_cffi(
    url: str,
    *,
    proxy_url: Optional[str],
    blocked_domains: List[str],
    timeout: float = _TIER2_TIMEOUT_S,
) -> _RawFetchResponse:
    from curl_cffi.requests import AsyncSession

    headers = {"Accept": _ACCEPT_HEADER}
    session_kwargs: Dict[str, Any] = {
        "impersonate": "chrome",
        "timeout": timeout,
        "headers": headers,
    }
    if proxy_url:
        session_kwargs["proxy"] = proxy_url

    current_url = url
    async with AsyncSession(**session_kwargs) as session:
        for _ in range(_MAX_REDIRECTS + 1):
            _check_url_allowed(current_url, blocked_domains)
            resp = await session.request(
                "GET",
                current_url,
                stream=True,
                allow_redirects=False,
            )
            try:
                status = int(resp.status_code)
                if status in _REDIRECT_STATUSES:
                    location = (resp.headers.get("location") or "").strip()
                    if not location:
                        break
                    current_url = urljoin(str(resp.url or current_url), location)
                    continue

                ctype = resp.headers.get("content-type", "") or ""
                if status < 400 and _is_unsupported_mime(ctype):
                    raise _FetchPipelineError(
                        "unsupported_content_type",
                        f"Unsupported content type '{_base_mime(ctype)}' for {current_url}.",
                        status_code=status,
                    )

                is_pdf = "application/pdf" in _base_mime(ctype)
                byte_cap = _MAX_PDF_BYTES if is_pdf else _MAX_TEXT_BYTES
                cl_hdr = resp.headers.get("content-length")
                if cl_hdr and str(cl_hdr).isdigit() and int(cl_hdr) > byte_cap:
                    raise _FetchPipelineError(
                        "response_too_large",
                        f"Response exceeds {byte_cap // (1024 * 1024)} MB limit.",
                        status_code=status,
                    )

                chunks: list[bytes] = []
                total = 0
                async for chunk in resp.aiter_content():
                    if not chunk:
                        continue
                    if total == 0 and not is_pdf and chunk[:5] == b"%PDF-":
                        is_pdf = True
                        byte_cap = _MAX_PDF_BYTES
                    total += len(chunk)
                    if total > byte_cap:
                        raise _FetchPipelineError(
                            "response_too_large",
                            f"Response stream exceeded {byte_cap // (1024 * 1024)} MB cap.",
                            status_code=status,
                        )
                    chunks.append(chunk)

                return _RawFetchResponse(
                    url=url,
                    final_url=str(resp.url or current_url),
                    status_code=status,
                    content_type=ctype,
                    body=b"".join(chunks),
                    tier="curl_cffi",
                )
            finally:
                close_fn = getattr(resp, "aclose", None) or getattr(resp, "close", None)
                if callable(close_fn):
                    res = close_fn()
                    if asyncio.iscoroutine(res):
                        await res

    raise _FetchPipelineError(
        "too_many_redirects",
        f"Exceeded maximum of {_MAX_REDIRECTS} redirects for {url}.",
    )


# ---------------------------------------------------------------------------
# Extraction (HTML -> Markdown via trafilatura, PDF -> Markdown via pymupdf4llm+pdfplumber)
# ---------------------------------------------------------------------------


def _extract_title_from_html(html: str) -> str:
    m = re.search(
        r"<title[^>]*>(.*?)</title>", html or "", flags=re.IGNORECASE | re.DOTALL
    )
    if not m:
        return ""
    return " ".join(m.group(1).split()).strip()


def _extract_html_sync(html: str, final_url: str) -> Tuple[str, str, Dict[str, Any]]:
    """Extract clean Markdown and metadata from HTML using trafilatura + recall guard."""
    import trafilatura

    extracted = (
        trafilatura.extract(
            html,
            url=final_url,
            output_format="markdown",
            include_links=True,
            include_tables=True,
            include_formatting=True,
            include_comments=False,
            with_metadata=False,
        )
        or ""
    ).strip()

    # Code/Docs recall guard
    low = (html or "").lower()
    has_doc_tags = any(t in low for t in ("<pre", "<code", "<article", "<main"))
    if len(extracted) < 300 and len(html) > 5_000 and has_doc_tags:
        retry = (
            trafilatura.extract(
                html,
                url=final_url,
                output_format="markdown",
                include_links=True,
                include_tables=True,
                include_formatting=True,
                include_comments=False,
                with_metadata=False,
                favor_recall=True,
            )
            or ""
        ).strip()
        if len(retry) > len(extracted):
            extracted = retry

    # lxml main-node fallback if trafilatura still returned empty
    if not extracted:
        try:
            from lxml import html as lxml_html

            doc = lxml_html.fromstring(html)
            for bad in doc.xpath("//script|//style|//noscript|//svg"):
                parent = bad.getparent()
                if parent is not None:
                    parent.remove(bad)
            main_nodes = doc.xpath("//main|//article")
            target = main_nodes[0] if main_nodes else doc
            extracted = "\n".join(
                line.strip()
                for line in target.text_content().splitlines()
                if line.strip()
            )
        except Exception:
            extracted = ""

    meta_dict: Dict[str, Any] = {}
    title = ""
    try:
        meta = trafilatura.extract_metadata(html, default_url=final_url)
        if meta is not None:
            title = getattr(meta, "title", "") or ""
            for attr in ("author", "date", "sitename", "description"):
                val = getattr(meta, attr, None)
                if val:
                    meta_dict[attr] = str(val)
    except Exception:
        pass

    if not title:
        title = _extract_title_from_html(html)
    return extracted, title, meta_dict


def _format_pdfplumber_tables(
    tables: Sequence[Sequence[Sequence[Optional[str]]]],
) -> str:
    md_tables: list[str] = []
    for table in tables or []:
        rows = [
            [(cell or "").replace("\n", " ").strip() for cell in row]
            for row in table
            if row and any((cell or "").strip() for cell in row)
        ]
        if not rows:
            continue
        col_count = max(len(r) for r in rows)
        padded = [r + [""] * (col_count - len(r)) for r in rows]
        header = "| " + " | ".join(padded[0]) + " |"
        sep = "| " + " | ".join("---" for _ in range(col_count)) + " |"
        body_lines = ["| " + " | ".join(r) + " |" for r in padded[1:]]
        md_tables.append("\n".join([header, sep, *body_lines]))
    return "\n\n".join(md_tables)


def _extract_pdf_sync(
    pdf_bytes: bytes, final_url: str
) -> Tuple[str, str, Dict[str, Any]]:
    """Extract PDF bytes to Markdown purely in-memory with fast upfront checks.

    1. Open with ``pymupdf``: check encryption (``needs_pass``/``is_encrypted``)
       and fast-check selectable text across first <=60 pages BEFORE touching
       ``pdfplumber`` (instant ``pdf_scanned_no_ocr`` detection).
    2. Run ``pymupdf4llm.to_markdown(doc, page_chunks=True)`` and normalize page
       numbers across both layout and standard chunk shapes.
    3. Per-page ``pdfplumber`` fallback ONLY for pages where ``pymupdf`` shows
       selectable text but ``pymupdf4llm`` yielded empty/corrupted output.
    """
    import pymupdf
    import pymupdf4llm

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        if getattr(doc, "needs_pass", False) or getattr(doc, "is_encrypted", False):
            auth_ok = False
            try:
                auth_ok = bool(doc.authenticate(""))
            except Exception:
                auth_ok = False
            if not auth_ok:
                raise _FetchPipelineError(
                    "pdf_encrypted",
                    f"PDF at {final_url} is password-encrypted and cannot be read.",
                )

        total_pages = len(doc)
        if total_pages == 0:
            raise _FetchPipelineError(
                "pdf_scanned_no_ocr",
                f"PDF at {final_url} contains no pages.",
            )

        pages_to_read = min(total_pages, _MAX_PDF_PAGES)
        page_text_lens: list[int] = []
        for i in range(pages_to_read):
            txt = (doc[i].get_text("text") or "").strip()
            page_text_lens.append(len(txt))

        if sum(page_text_lens) == 0:
            raise _FetchPipelineError(
                "pdf_scanned_no_ocr",
                f"PDF at {final_url} appears to be scanned/image-only with no selectable text.",
            )

        title = (doc.metadata or {}).get("title") or ""
        page_indices = list(range(pages_to_read))
        raw_chunks = pymupdf4llm.to_markdown(doc, pages=page_indices, page_chunks=True)

    page_md_map: Dict[int, str] = {}
    fallback_pages: list[int] = []

    if isinstance(raw_chunks, list):
        for idx, chunk in enumerate(raw_chunks):
            if isinstance(chunk, dict):
                page_num = (
                    chunk.get("page_number")
                    or (chunk.get("metadata") or {}).get("page")
                    or (idx + 1)
                )
                page_num = int(page_num)
                text = (chunk.get("text") or "").strip()
            else:
                page_num = idx + 1
                text = str(chunk or "").strip()
            page_md_map[page_num] = text
            zero_idx = page_num - 1
            if (
                0 <= zero_idx < len(page_text_lens)
                and page_text_lens[zero_idx] > 20
                and len(text) < 15
            ):
                fallback_pages.append(page_num)
    elif isinstance(raw_chunks, str):
        page_md_map[1] = raw_chunks.strip()

    # Check if any page with text was completely omitted by pymupdf4llm
    for zero_idx, text_len in enumerate(page_text_lens):
        pnum = zero_idx + 1
        if text_len > 20 and pnum not in page_md_map:
            fallback_pages.append(pnum)

    # Open pdfplumber ONLY for pages needing per-page fallback
    if fallback_pages:
        import pdfplumber

        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for pnum in sorted(set(fallback_pages)):
                if 1 <= pnum <= len(pdf.pages):
                    p = pdf.pages[pnum - 1]
                    p_text = (p.extract_text() or "").strip()
                    p_tables = _format_pdfplumber_tables(p.extract_tables() or [])
                    combined = "\n\n".join(part for part in (p_text, p_tables) if part)
                    if combined:
                        page_md_map[pnum] = combined

    sections: list[str] = []
    for pnum in sorted(page_md_map):
        body = page_md_map[pnum].strip()
        if body:
            sections.append(f"## Page {pnum}\n\n{body}")

    if total_pages > _MAX_PDF_PAGES:
        sections.append(
            f"\n[PDF truncated: extracted first {_MAX_PDF_PAGES} of {total_pages} pages.]"
        )

    full_md = "\n\n".join(sections).strip()
    if not full_md:
        raise _FetchPipelineError(
            "pdf_scanned_no_ocr",
            f"No text could be extracted from PDF at {final_url}.",
        )

    return (
        full_md,
        title,
        {
            "total_pages": total_pages,
            "pages_extracted": pages_to_read,
            "pdf_truncated": total_pages > _MAX_PDF_PAGES,
            "pdfplumber_fallback_pages": sorted(set(fallback_pages)),
        },
    )


# ---------------------------------------------------------------------------
# Markdown-aware chunking + Code/Unicode BM25 + Qwen3 :8081 hybrid reranking
# ---------------------------------------------------------------------------

_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")


def tokenize_code_and_unicode(text: str) -> List[str]:
    """Tokenize English, code identifiers (snake_case, camelCase), and Unicode scripts (Devanagari/Hindi, etc.)."""
    if not text:
        return []
    import unicodedata

    expanded = _CAMEL_RE.sub(r"\1 \2", text)
    tokens: list[str] = []
    buf: list[str] = []
    for ch in expanded:
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "M", "N"):
            buf.append(ch.lower())
        else:
            if buf:
                tokens.append("".join(buf))
                buf = []
    if buf:
        tokens.append("".join(buf))
    return tokens


def chunk_markdown(
    text: str,
    *,
    target_chars: int = 1_200,
    overlap_chars: int = 150,
    max_block_chars: int = 2_000,
) -> List[MarkdownChunk]:
    """Split Markdown into ~1200-char chunks preserving headings, code fences, and tables."""
    if not text:
        return []
    if len(text) <= target_chars:
        return [MarkdownChunk(index=0, start_char=0, end_char=len(text), text=text)]

    # Split into atomic logical blocks with exact character offsets
    blocks: list[tuple[int, int, str]] = []
    lines = text.splitlines(keepends=True)
    pos = 0
    buf_lines: list[str] = []
    buf_start = 0
    in_fence = False
    in_table = False

    def _flush() -> None:
        nonlocal buf_lines, buf_start
        if buf_lines:
            joined = "".join(buf_lines)
            blocks.append((buf_start, buf_start + len(joined), joined))
            buf_lines = []

    for line in lines:
        stripped = line.strip()
        is_fence_line = stripped.startswith("```") or stripped.startswith("~~~")
        is_table_line = stripped.startswith("|") and "|" in stripped[1:]
        is_heading = bool(re.match(r"^#{1,3}\s+", stripped))

        if is_fence_line:
            if not in_fence:
                _flush()
                buf_start = pos
                buf_lines.append(line)
                in_fence = True
            else:
                buf_lines.append(line)
                _flush()
                in_fence = False
            pos += len(line)
            continue

        if in_fence:
            buf_lines.append(line)
            pos += len(line)
            continue

        if is_table_line:
            if not in_table:
                _flush()
                buf_start = pos
                in_table = True
            buf_lines.append(line)
            pos += len(line)
            continue
        elif in_table:
            _flush()
            in_table = False

        if is_heading:
            _flush()
            buf_start = pos
            buf_lines.append(line)
            pos += len(line)
            continue

        if not stripped:
            if buf_lines:
                buf_lines.append(line)
                _flush()
            pos += len(line)
            continue

        if not buf_lines:
            buf_start = pos
        buf_lines.append(line)
        pos += len(line)

    _flush()

    # Sub-split only oversized single blocks (> max_block_chars)
    norm_blocks: list[tuple[int, int, str]] = []
    for b_start, b_end, b_text in blocks:
        if len(b_text) <= max_block_chars:
            norm_blocks.append((b_start, b_end, b_text))
        else:
            offset = 0
            while offset < len(b_text):
                end = min(len(b_text), offset + max_block_chars)
                if end < len(b_text):
                    nl = b_text.rfind("\n", offset + max_block_chars // 2, end)
                    if nl > offset:
                        end = nl + 1
                piece = b_text[offset:end]
                norm_blocks.append((b_start + offset, b_start + end, piece))
                offset = end

    # Pack blocks into ~target_chars chunks with overlap_chars tail carryover
    chunks: list[MarkdownChunk] = []
    cur_start: Optional[int] = None
    cur_end = 0
    cur_parts: list[str] = []
    cur_len = 0

    for b_start, b_end, b_text in norm_blocks:
        if cur_parts and cur_len + len(b_text) > target_chars:
            chunk_text = "".join(cur_parts).strip()
            if chunk_text:
                chunks.append(
                    MarkdownChunk(
                        index=len(chunks),
                        start_char=cur_start or 0,
                        end_char=cur_end,
                        text=chunk_text,
                    )
                )
            # Carry tail overlap
            overlap_str = chunk_text[-overlap_chars:] if overlap_chars > 0 else ""
            if overlap_str:
                cur_start = max(0, cur_end - len(overlap_str))
                cur_parts = [overlap_str, "\n", b_text]
                cur_len = len(overlap_str) + 1 + len(b_text)
                cur_end = b_end
            else:
                cur_start = b_start
                cur_parts = [b_text]
                cur_len = len(b_text)
                cur_end = b_end
        else:
            if cur_start is None:
                cur_start = b_start
            cur_parts.append(b_text)
            cur_len += len(b_text)
            cur_end = b_end

    if cur_parts:
        chunk_text = "".join(cur_parts).strip()
        if chunk_text:
            chunks.append(
                MarkdownChunk(
                    index=len(chunks),
                    start_char=cur_start or 0,
                    end_char=cur_end,
                    text=chunk_text,
                )
            )
    return chunks


def _bm25_scores(query: str, chunks: Sequence[MarkdownChunk]) -> List[float]:
    from rank_bm25 import BM25Okapi

    tokenized_corpus = [tokenize_code_and_unicode(c.text) for c in chunks]
    tokenized_query = tokenize_code_and_unicode(query)
    if not tokenized_query or not any(tokenized_corpus):
        return [0.0] * len(chunks)
    bm25 = BM25Okapi(tokenized_corpus)
    raw = bm25.get_scores(tokenized_query)
    return [float(s) for s in raw]


def _min_max_norm(scores: Sequence[float]) -> List[float]:
    if not scores:
        return []
    lo = min(scores)
    hi = max(scores)
    if hi - lo <= 1e-12:
        return [1.0 if hi > 0 else 0.0 for _ in scores]
    return [(s - lo) / (hi - lo) for s in scores]


def _embed_for_rerank_sync(query: str, texts: Sequence[str]) -> Optional[List[float]]:
    """Embed ``[query] + texts`` via local Qwen3 :8081 client and return cosine scores."""
    import numpy as np

    from openjarvis.engine.retrieval_daemons import get_embedding_client

    client = get_embedding_client()
    if not client.is_available():
        return None
    q_vec = client.embed_query(query)
    if q_vec is None or q_vec.size == 0:
        return None
    doc_vecs = client._request_embeddings(list(texts))
    if len(doc_vecs) != len(texts):
        return None
    return [float(np.dot(q_vec, d_vec)) for d_vec in doc_vecs]


async def select_focused_excerpts(
    full_md: str,
    focus_query: str,
    max_chars: int,
    *,
    is_pdf: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    """Rank chunks for *focus_query*, pack within *max_chars*, and restore document order."""
    chunks = await asyncio.to_thread(chunk_markdown, full_md)
    if not chunks:
        return full_md[:max_chars], {"ranking": "none", "chunks_selected": 0}

    bm25_raw = await asyncio.to_thread(_bm25_scores, focus_query, chunks)
    use_hybrid = (len(full_md) > 30_000) or (len(chunks) > 25) or is_pdf

    ranking_mode = "bm25"
    scored_indices: list[tuple[int, float]]

    if use_hybrid:
        # Shortlist top 25 BM25 candidates before calling :8081 embeddings
        shortlist = sorted(range(len(chunks)), key=lambda i: bm25_raw[i], reverse=True)[
            :25
        ]
        shortlist_texts = [chunks[i].text for i in shortlist]
        cos_scores: Optional[List[float]] = None
        try:
            cos_scores = await asyncio.wait_for(
                asyncio.to_thread(_embed_for_rerank_sync, focus_query, shortlist_texts),
                timeout=_EMBED_TIMEOUT_S,
            )
        except Exception as exc:
            logger.debug("Hybrid web_fetch embedding fell back to BM25: %s", exc)
            cos_scores = None

        if cos_scores is not None and len(cos_scores) == len(shortlist):
            bm25_norm = _min_max_norm([bm25_raw[i] for i in shortlist])
            cos_norm = _min_max_norm(cos_scores)
            scored_indices = [
                (idx, 0.7 * c_s + 0.3 * b_s)
                for idx, c_s, b_s in zip(shortlist, cos_norm, bm25_norm)
            ]
            ranking_mode = "hybrid_bm25_embed"
        else:
            scored_indices = [(i, bm25_raw[i]) for i in range(len(chunks))]
    else:
        scored_indices = [(i, bm25_raw[i]) for i in range(len(chunks))]

    scored_indices.sort(key=lambda item: item[1], reverse=True)

    selected: list[MarkdownChunk] = []
    used_chars = 0
    for idx, _score in scored_indices:
        ch = chunks[idx]
        overhead = 48  # excerpt header allowance
        if selected and used_chars + len(ch.text) + overhead > max_chars:
            continue
        if not selected and len(ch.text) > max_chars:
            selected.append(
                MarkdownChunk(
                    index=ch.index,
                    start_char=ch.start_char,
                    end_char=ch.start_char + max_chars,
                    text=ch.text[:max_chars],
                )
            )
            break
        selected.append(ch)
        used_chars += len(ch.text) + overhead
        if used_chars >= max_chars:
            break

    # Re-sort back into original document order
    selected.sort(key=lambda c: c.start_char)
    parts = [
        f"--- [Excerpt {n} | chars {c.start_char}-{c.end_char}] ---\n{c.text}"
        for n, c in enumerate(selected, start=1)
    ]
    return "\n\n".join(parts), {
        "ranking": ranking_mode,
        "chunks_total": len(chunks),
        "chunks_selected": len(selected),
    }


def slice_markdown_paginated(
    full_md: str, *, start_char: int = 0, max_chars: int = 12_000
) -> Tuple[str, Dict[str, Any]]:
    """Slice *full_md* cleanly on a paragraph/newline boundary."""
    total = len(full_md)
    start = max(0, min(int(start_char), total))
    end = min(total, start + max_chars)

    if end < total:
        # Snap end back to a paragraph or newline break within last 20% of window
        floor = start + int((end - start) * 0.8)
        para_break = full_md.rfind("\n\n", floor, end)
        if para_break > start:
            end = para_break
        else:
            nl_break = full_md.rfind("\n", floor, end)
            if nl_break > start:
                end = nl_break

    snippet = full_md[start:end]
    has_more = end < total
    next_start = end if has_more else None
    return snippet, {
        "total_chars": total,
        "returned_range": [start, end],
        "has_more": has_more,
        "next_start_char": next_start,
    }


# ---------------------------------------------------------------------------
# Full async fetch service (reusable by web_fetch tool, web_search, save_web_page)
# ---------------------------------------------------------------------------


async def _download_with_tiers(
    target_url: str,
    *,
    proxy_url: Optional[str],
    blocked_domains: List[str],
    render_js: bool,
    allow_browser: bool,
) -> _RawFetchResponse:
    """Execute Tier 1 -> Tier 2 -> Tier 3 fetch for a single concrete URL."""
    _check_url_allowed(target_url, blocked_domains)

    if render_js and allow_browser:
        html, final_url, status = await get_camoufox_manager().fetch_rendered_html(
            target_url,
            timeout=_TIER3_TIMEOUT_S,
            blocked_domains=blocked_domains,
        )
        return _RawFetchResponse(
            url=target_url,
            final_url=final_url,
            status_code=status,
            content_type="text/html; charset=utf-8",
            body=html.encode("utf-8"),
            tier="camoufox",
        )

    tier1_resp: Optional[_RawFetchResponse] = None
    tier1_exc: Optional[Exception] = None
    need_tier2 = False

    try:
        tier1_resp = await _fetch_tier1_httpx(
            target_url,
            proxy_url=proxy_url,
            blocked_domains=blocked_domains,
        )
        if tier1_resp.status_code in (404, 410):
            return tier1_resp
        if tier1_resp.status_code in (403, 429, 503):
            need_tier2 = True
        elif not _is_pdf_response(tier1_resp.content_type, tier1_resp.body):
            preview = tier1_resp.body[:16_000].decode("utf-8", errors="ignore")
            if _has_waf_marker(preview):
                need_tier2 = True
    except _FetchPipelineError:
        raise
    except (httpx.HTTPError, OSError) as exc:
        tier1_exc = exc
        need_tier2 = True

    active_resp = tier1_resp

    if need_tier2:
        try:
            tier2_resp = await _fetch_tier2_curl_cffi(
                target_url,
                proxy_url=proxy_url,
                blocked_domains=blocked_domains,
            )
            active_resp = tier2_resp
        except _FetchPipelineError:
            raise
        except Exception as exc:
            logger.debug("Tier 2 curl_cffi failed for %s: %s", target_url, exc)
            if active_resp is None and not allow_browser:
                raise _FetchPipelineError(
                    "fetch_failed",
                    f"Failed to fetch {target_url}: {tier1_exc or exc}",
                ) from exc

    # Decide whether Tier 3 Camoufox is needed for WAF/JS challenge
    need_tier3 = False
    if allow_browser:
        if active_resp is None:
            need_tier3 = True
        elif active_resp.status_code in (403, 429, 503):
            need_tier3 = True
        elif not _is_pdf_response(active_resp.content_type, active_resp.body):
            preview = active_resp.body[:16_000].decode("utf-8", errors="ignore")
            if _has_waf_marker(preview):
                need_tier3 = True

    if need_tier3 and allow_browser:
        html, final_url, status = await get_camoufox_manager().fetch_rendered_html(
            target_url,
            timeout=_TIER3_TIMEOUT_S,
            blocked_domains=blocked_domains,
        )
        return _RawFetchResponse(
            url=target_url,
            final_url=final_url,
            status_code=status,
            content_type="text/html; charset=utf-8",
            body=html.encode("utf-8"),
            tier="camoufox",
        )

    if active_resp is None:
        raise _FetchPipelineError(
            "fetch_failed",
            f"Failed to fetch {target_url}: {tier1_exc}",
        )
    return active_resp


async def fetch_page_data_async(
    url: str,
    *,
    render_js: bool = False,
    refresh: bool = False,
    allow_browser: bool = True,
) -> WebFetchData:
    """Fetch, extract, and cache full Markdown for *url* (cache-first unless *refresh*)."""
    settings = get_web_settings()
    blocked_domains = list(settings.blocked_domains)
    proxy_url = settings.proxy_url

    _check_url_allowed(url, blocked_domains)

    cache = get_web_cache()
    if not refresh:
        cached = await cache.get_fetch(url)
        if cached is not None:
            return WebFetchData(
                url=url,
                final_url=cached.final_url,
                title=cached.title,
                content_md=cached.content_md,
                content_type=cached.content_type,
                tier=cached.tier,
                content_hash=cached.content_hash,
                fetched_at=datetime.fromtimestamp(
                    cached.created_at, tz=timezone.utc
                ).isoformat(),
                from_cache=True,
                is_pdf="pdf" in (cached.content_type or "").lower(),
                metadata=dict(cached.metadata),
            )

    # Pre-fetch fast paths
    fast_url, fast_kind = resolve_fast_path_url(url)
    raw_resp: Optional[_RawFetchResponse] = None

    if fast_url and fast_kind == "github_raw":
        _check_url_allowed(fast_url, blocked_domains)
        try:
            cand = await _fetch_tier1_httpx(
                fast_url, proxy_url=proxy_url, blocked_domains=blocked_domains
            )
            if cand.status_code == 200 and cand.body:
                raw_resp = cand
        except _FetchPipelineError:
            raise
        except Exception:
            raw_resp = None

    elif fast_url and fast_kind and fast_kind.startswith("arxiv_html:"):
        arxiv_id = fast_kind.split(":", 1)[1]
        _check_url_allowed(fast_url, blocked_domains)
        html_ok = False
        try:
            cand = await _fetch_tier1_httpx(
                fast_url, proxy_url=proxy_url, blocked_domains=blocked_domains
            )
            if cand.status_code == 200:
                text_check = cand.body.decode("utf-8", errors="ignore")
                if len(text_check) >= 1500 and "no html" not in text_check.lower():
                    raw_resp = cand
                    html_ok = True
        except _FetchPipelineError:
            raise
        except Exception:
            html_ok = False

        if not html_ok:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"
            _check_url_allowed(pdf_url, blocked_domains)
            raw_resp = await _download_with_tiers(
                pdf_url,
                proxy_url=proxy_url,
                blocked_domains=blocked_domains,
                render_js=False,
                allow_browser=False,
            )

    if raw_resp is None:
        raw_resp = await _download_with_tiers(
            url,
            proxy_url=proxy_url,
            blocked_domains=blocked_domains,
            render_js=render_js,
            allow_browser=allow_browser,
        )

    if raw_resp.status_code >= 400:
        body_preview = raw_resp.body[:8000].decode("utf-8", errors="ignore")
        if raw_resp.status_code in (403, 429, 503) and (
            _has_waf_marker(body_preview) or _has_hard_block_marker(body_preview)
        ):
            raise _FetchPipelineError(
                "blocked_by_captcha_or_paywall",
                f"Access blocked by anti-bot/CAPTCHA/paywall (HTTP {raw_resp.status_code}).",
                status_code=raw_resp.status_code,
            )
        raise _FetchPipelineError(
            f"http_{raw_resp.status_code}",
            f"HTTP {raw_resp.status_code} fetching {raw_resp.final_url}.",
            status_code=raw_resp.status_code,
        )

    mime = _base_mime(raw_resp.content_type)
    is_pdf = _is_pdf_response(raw_resp.content_type, raw_resp.body)
    title = ""
    extra_meta: Dict[str, Any] = {}

    if is_pdf:
        content_md, title, extra_meta = await asyncio.to_thread(
            _extract_pdf_sync, raw_resp.body, raw_resp.final_url
        )
    elif mime in (
        "text/markdown",
        "text/x-markdown",
        "text/plain",
        "application/json",
        "text/json",
    ):
        content_md = raw_resp.body.decode("utf-8", errors="replace").strip()
    else:
        html_text = raw_resp.body.decode("utf-8", errors="replace")
        content_md, title, extra_meta = await asyncio.to_thread(
            _extract_html_sync, html_text, raw_resp.final_url
        )

        # Tier 3 SPA escalation when static extraction is nearly empty on SPA markup
        if (
            allow_browser
            and raw_resp.tier != "camoufox"
            and len(content_md) < 200
            and _has_spa_marker(html_text)
        ):
            (
                rendered_html,
                final_url,
                status,
            ) = await get_camoufox_manager().fetch_rendered_html(
                raw_resp.final_url,
                timeout=_TIER3_TIMEOUT_S,
                blocked_domains=blocked_domains,
            )
            if status < 400:
                r_md, r_title, r_meta = await asyncio.to_thread(
                    _extract_html_sync, rendered_html, final_url
                )
                if len(r_md) > len(content_md):
                    content_md = r_md
                    title = r_title or title
                    extra_meta = r_meta or extra_meta
                    raw_resp = _RawFetchResponse(
                        url=raw_resp.url,
                        final_url=final_url,
                        status_code=status,
                        content_type="text/html; charset=utf-8",
                        body=rendered_html.encode("utf-8"),
                        tier="camoufox",
                    )

        # Check for hard CAPTCHA / paywall after rendering
        if len(content_md) < 300 and (
            _has_hard_block_marker(html_text) or _has_waf_marker(html_text)
        ):
            raise _FetchPipelineError(
                "blocked_by_captcha_or_paywall",
                f"Page at {raw_resp.final_url} is gated by a CAPTCHA, login, or paywall.",
            )

    if not content_md or not content_md.strip():
        raise _FetchPipelineError(
            "empty_extraction",
            f"No readable content extracted from {raw_resp.final_url}.",
        )

    content_hash = hashlib.sha256(content_md.encode("utf-8")).hexdigest()
    fetched_at = datetime.now(timezone.utc).isoformat()
    cache_meta = {**extra_meta, "fetched_at": fetched_at, "is_pdf": is_pdf}

    # Cache FULL Markdown under both requested canonical URL and final URL
    await cache.put_fetch(
        url=url,
        final_url=raw_resp.final_url,
        title=title,
        content_md=content_md,
        content_type=raw_resp.content_type,
        tier=raw_resp.tier,
        content_hash=content_hash,
        metadata=cache_meta,
    )
    if canonicalize_url(raw_resp.final_url) != canonicalize_url(url):
        await cache.put_fetch(
            url=raw_resp.final_url,
            final_url=raw_resp.final_url,
            title=title,
            content_md=content_md,
            content_type=raw_resp.content_type,
            tier=raw_resp.tier,
            content_hash=content_hash,
            metadata=cache_meta,
        )

    return WebFetchData(
        url=url,
        final_url=raw_resp.final_url,
        title=title,
        content_md=content_md,
        content_type=raw_resp.content_type,
        tier=raw_resp.tier,
        content_hash=content_hash,
        fetched_at=fetched_at,
        from_cache=False,
        is_pdf=is_pdf,
        metadata=cache_meta,
    )


async def fetch_url_async(
    url: str,
    *,
    focus_query: Optional[str] = None,
    detail: Optional[str] = None,
    start_char: int = 0,
    max_chars: Optional[int] = None,
    render_js: bool = False,
    refresh: bool = False,
    allow_browser: bool = True,
    agent_id: Optional[str] = None,
) -> ToolResult:
    """Full ``web_fetch`` async entrypoint returning a wrapped ``ToolResult``."""
    effective_agent = (
        agent_id if agent_id is not None else get_execution_context().agent_id
    )
    if not is_web_access_enabled(agent_id=effective_agent):
        return ToolResult(
            tool_name="web_fetch",
            content=(
                "Web access is disabled because OpenJarvis (or this agent) "
                "is currently in Offline mode."
            ),
            success=False,
            metadata={"error": "offline_mode"},
        )

    if not url or not isinstance(url, str) or not url.strip():
        return ToolResult(
            tool_name="web_fetch",
            content="No URL provided.",
            success=False,
            metadata={"error": "missing_url"},
        )

    target_url = url.strip()
    budget = resolve_max_chars(max_chars=max_chars, detail=detail)

    try:
        data = await fetch_page_data_async(
            target_url,
            render_js=render_js,
            refresh=refresh,
            allow_browser=allow_browser,
        )
    except _FetchPipelineError as exc:
        meta: Dict[str, Any] = {"error": exc.code, "url": target_url}
        if exc.code == "blocked_domain":
            meta["domain"] = find_blocked_domain(
                target_url, get_web_settings().blocked_domains
            )
        if exc.code == "blocked_by_captcha_or_paywall":
            meta["status"] = "blocked_by_captcha_or_paywall"
        if exc.status_code is not None:
            meta["http_status"] = exc.status_code
        return ToolResult(
            tool_name="web_fetch",
            content=exc.message,
            success=False,
            metadata=meta,
        )
    except Exception as exc:
        logger.warning("web_fetch unexpected error for %s: %s", target_url, exc)
        return ToolResult(
            tool_name="web_fetch",
            content=f"Failed to fetch URL: {exc}",
            success=False,
            metadata={"error": "fetch_failed", "url": target_url},
        )

    total_chars = len(data.content_md)
    extra_result_meta: Dict[str, Any] = {}

    if focus_query and focus_query.strip() and total_chars > budget:
        body_out, rank_meta = await select_focused_excerpts(
            data.content_md,
            focus_query.strip(),
            budget,
            is_pdf=data.is_pdf,
        )
        extra_result_meta.update(rank_meta)
        extra_result_meta["total_chars"] = total_chars
        extra_result_meta["focus_query"] = focus_query.strip()
    else:
        body_out, page_meta = slice_markdown_paginated(
            data.content_md,
            start_char=start_char,
            max_chars=budget,
        )
        extra_result_meta.update(page_meta)
        if page_meta.get("has_more"):
            body_out += (
                f"\n\n[Truncated at char {page_meta['returned_range'][1]} of {total_chars}. "
                f"Call web_fetch(url=..., start_char={page_meta['next_start_char']}) "
                "or pass focus_query=... to read specific sections.]"
            )

    wrapped = wrap_untrusted_web_content(
        body_out,
        url=data.final_url,
        title=data.title,
        fetched_at=data.fetched_at,
        tier=data.tier,
        mode="fetch",
    )

    domain = (urlparse(data.final_url).hostname or "").lower()
    return ToolResult(
        tool_name="web_fetch",
        content=wrapped,
        success=True,
        metadata={
            "url": data.final_url,
            "requested_url": target_url,
            "canonical_url": canonicalize_url(data.final_url),
            "title": data.title,
            "tier": data.tier,
            "from_cache": data.from_cache,
            "content_hash": data.content_hash,
            "fetched_at": data.fetched_at,
            "max_chars": budget,
            "sources": [
                {
                    "title": data.title or domain or data.final_url,
                    "url": data.final_url,
                    "domain": domain,
                    "tier": data.tier,
                    "content_hash": data.content_hash,
                }
            ],
            **extra_result_meta,
        },
    )


# ---------------------------------------------------------------------------
# Registered BaseTool
# ---------------------------------------------------------------------------


@ToolRegistry.register("web_fetch")
class WebFetchTool(BaseTool):
    """Fetch and extract clean Markdown from a web page or PDF URL."""

    tool_id = "web_fetch"
    is_local = False

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="web_fetch",
            description=(
                "Fetch a specific web page or PDF URL and return clean Markdown. "
                "Supports GitHub files, arXiv papers, JS-rendered pages (render_js=true), "
                "pagination (start_char), and semantic/BM25 excerpting (focus_query) "
                "for long documents and PDFs."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "HTTP/HTTPS URL of the web page or PDF to fetch.",
                    },
                    "focus_query": {
                        "type": "string",
                        "description": (
                            "Optional question/keywords to extract the most relevant "
                            "excerpts from long pages or PDFs."
                        ),
                    },
                    "detail": {
                        "type": "string",
                        "enum": ["compact", "standard", "full"],
                        "description": (
                            "Optional output length preset: compact (4k), standard (12k), "
                            "or full (32k). Auto-scales to active model context if omitted."
                        ),
                    },
                    "start_char": {
                        "type": "integer",
                        "description": "Character offset for paginating through cached content. Default: 0.",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "Explicit character budget override (clamped 500..60000).",
                    },
                    "render_js": {
                        "type": "boolean",
                        "description": "Force headless Camoufox browser rendering for JS-heavy SPAs.",
                    },
                    "refresh": {
                        "type": "boolean",
                        "description": "Bypass local fetch cache and re-download the URL.",
                    },
                },
                "required": ["url"],
            },
            category="search",
            timeout_seconds=45.0,
            required_capabilities=["network:fetch"],
        )

    def execute(self, **params: Any) -> ToolResult:
        return run_async(
            fetch_url_async(
                url=str(params.get("url") or ""),
                focus_query=params.get("focus_query"),
                detail=params.get("detail"),
                start_char=int(params.get("start_char") or 0),
                max_chars=params.get("max_chars"),
                render_js=bool(params.get("render_js", False)),
                refresh=bool(params.get("refresh", False)),
            ),
            timeout=45.0,
        )


__all__ = [
    "MarkdownChunk",
    "WebFetchData",
    "WebFetchTool",
    "chunk_markdown",
    "fetch_page_data_async",
    "fetch_url_async",
    "resolve_fast_path_url",
    "resolve_max_chars",
    "select_focused_excerpts",
    "slice_markdown_paginated",
    "tokenize_code_and_unicode",
]
