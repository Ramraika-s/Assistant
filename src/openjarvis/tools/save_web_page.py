"""Save web pages into the dedicated ``web_captures`` Knowledge Base collection.

Shared async service used by both:
- Agent tool ``save_web_page`` (gated by Online/Offline execution check)
- Web UI endpoint ``POST /api/web/save-to-kb`` (works Offline if URL is cached
  in ``.assistant/web_cache.db``, returning 409 Conflict only on cache miss).
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional

from openjarvis.connectors.store import KnowledgeStore
from openjarvis.core.paths import get_config_dir
from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._async_runtime import get_execution_context, run_async
from openjarvis.tools._stubs import BaseTool, ToolSpec
from openjarvis.tools._web_security import ssrf_safe_check
from openjarvis.tools.web_cache import canonicalize_url, get_web_cache
from openjarvis.tools.web_fetch import chunk_markdown, fetch_page_data_async
from openjarvis.tools.web_settings import (
    find_blocked_domain,
    get_web_settings,
    is_web_access_enabled,
)

logger = logging.getLogger(__name__)

WEB_CAPTURES_COLLECTION = "web_captures"

# Preserve exception class identity across importlib.reload() triggered by
# ToolRegistry re-population in tests/conftest.py.
if "SaveWebPageError" not in globals():

    class SaveWebPageError(Exception):
        def __init__(self, code: str, message: str, *, http_status: int = 400) -> None:
            super().__init__(message)
            self.code = code
            self.message = message
            self.http_status = http_status


@dataclass
class SaveWebPageResult:
    status: str  # "saved" | "updated" | "already_saved"
    url: str
    canonical_url: str
    title: str
    collection: str
    chunks_saved: int
    content_hash: str
    from_cache: bool


def _best_effort_embed_chunks(texts: List[str]) -> tuple[List[Optional[bytes]], str]:
    """Best-effort local :8081 Qwen3 embedding; falls back cleanly to FTS5-only."""
    if not texts:
        return [], ""
    try:
        from openjarvis.engine.retrieval_daemons import get_embedding_client

        client = get_embedding_client()
        if not client.is_available():
            return [None] * len(texts), ""
        embs = client.embed_batch(texts)
        if len(embs) == len(texts):
            return embs, client.model_version
    except Exception as exc:
        logger.debug("save_web_page embedding skipped: %s", exc)
    return [None] * len(texts), ""


def _upsert_web_capture_sync(
    *,
    db_path: Path,
    canonical_url: str,
    final_url: str,
    title: str,
    content_md: str,
    content_hash: str,
    fetched_at: str,
    tags: List[str],
    from_cache: bool,
) -> SaveWebPageResult:
    store = KnowledgeStore(db_path=db_path)
    try:
        existing_hash = store.get_content_hash_by_source_id("web", canonical_url)
        if existing_hash and existing_hash == content_hash:
            return SaveWebPageResult(
                status="already_saved",
                url=final_url,
                canonical_url=canonical_url,
                title=title,
                collection=WEB_CAPTURES_COLLECTION,
                chunks_saved=0,
                content_hash=content_hash,
                from_cache=from_cache,
            )

        removed = store.delete_by_source_and_source_id("web", canonical_url)
        chunks = chunk_markdown(content_md, target_chars=1_200, overlap_chars=150)
        chunk_texts = [c.text for c in chunks]
        embeddings, emb_ver = _best_effort_embed_chunks(chunk_texts)

        doc_id = f"web_capture:{hashlib.sha256(canonical_url.encode('utf-8')).hexdigest()[:24]}"
        for idx, ch in enumerate(chunks):
            emb = embeddings[idx] if idx < len(embeddings) else None
            store.store(
                ch.text,
                source="web",
                source_id=canonical_url,
                doc_type="web_page",
                doc_id=doc_id,
                title=title,
                timestamp=fetched_at,
                url=canonical_url,
                chunk_index=idx,
                content_hash=content_hash,
                embedding=emb,
                embedding_model_version=emb_ver if emb is not None else "",
                collection=WEB_CAPTURES_COLLECTION,
                tainted=True,
                metadata={
                    "collection": WEB_CAPTURES_COLLECTION,
                    "source": "web",
                    "url": canonical_url,
                    "final_url": final_url,
                    "title": title,
                    "fetched_at": fetched_at,
                    "content_hash": content_hash,
                    "tags": tags,
                    "tainted": True,
                },
            )

        return SaveWebPageResult(
            status="updated" if removed > 0 else "saved",
            url=final_url,
            canonical_url=canonical_url,
            title=title,
            collection=WEB_CAPTURES_COLLECTION,
            chunks_saved=len(chunks),
            content_hash=content_hash,
            from_cache=from_cache,
        )
    finally:
        store.close()


async def save_web_page_to_kb(
    url: str,
    *,
    title: Optional[str] = None,
    tags: Optional[List[str]] = None,
    allow_network: bool = True,
    knowledge_db_path: Optional[Path] = None,
) -> SaveWebPageResult:
    """Save a web page (cache-first, offline-safe if cached) into ``web_captures``."""
    raw_url = (url or "").strip()
    if not raw_url:
        raise SaveWebPageError("missing_url", "URL is required.", http_status=422)

    ssrf_err = ssrf_safe_check(raw_url)
    if ssrf_err:
        raise SaveWebPageError(
            "ssrf_blocked", f"SSRF blocked: {ssrf_err}", http_status=422
        )

    settings = get_web_settings()
    blocked = find_blocked_domain(raw_url, settings.blocked_domains)
    if blocked:
        raise SaveWebPageError(
            "blocked_domain",
            f"URL host is in blocked_domains ('{blocked}').",
            http_status=422,
        )

    canon = canonicalize_url(raw_url)
    cache = get_web_cache()
    cached = await cache.get_fetch(raw_url, allow_expired=not allow_network)

    if cached is not None:
        final_url = cached.final_url or raw_url
        resolved_title = (title or "").strip() or cached.title or final_url
        content_md = cached.content_md
        content_hash = cached.content_hash
        fetched_at = datetime.fromtimestamp(
            cached.created_at, tz=timezone.utc
        ).isoformat()
        from_cache = True
    else:
        if not allow_network:
            raise SaveWebPageError(
                "offline_cache_miss",
                "Offline mode is enabled and this URL is not in the local web cache.",
                http_status=409,
            )
        try:
            data = await fetch_page_data_async(raw_url, allow_browser=True)
        except Exception as exc:
            code = getattr(exc, "code", "fetch_failed")
            msg = getattr(exc, "message", str(exc))
            status = 422 if code in ("ssrf_blocked", "blocked_domain") else 502
            raise SaveWebPageError(code, msg, http_status=status) from exc
        final_url = data.final_url
        canon = canonicalize_url(final_url)
        resolved_title = (title or "").strip() or data.title or final_url
        content_md = data.content_md
        content_hash = data.content_hash
        fetched_at = data.fetched_at
        from_cache = data.from_cache

    clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()]
    db_path = knowledge_db_path or (get_config_dir() / "knowledge.db")

    return await asyncio.to_thread(
        _upsert_web_capture_sync,
        db_path=db_path,
        canonical_url=canon,
        final_url=final_url,
        title=resolved_title,
        content_md=content_md,
        content_hash=content_hash,
        fetched_at=fetched_at,
        tags=clean_tags,
        from_cache=from_cache,
    )


@ToolRegistry.register("save_web_page")
class SaveWebPageTool(BaseTool):
    """Save a web page into the dedicated ``web_captures`` knowledge base collection."""

    tool_id = "save_web_page"
    is_local = False

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="save_web_page",
            description=(
                "Save a web page into the user's Knowledge Base under the dedicated "
                "'web_captures' collection (tagged as untrusted web capture). "
                "Only call when the user explicitly asks to save or keep a web page."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "HTTP/HTTPS URL of the web page to save.",
                    },
                    "title": {
                        "type": "string",
                        "description": "Optional custom title override.",
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional tags to attach to the saved web capture.",
                    },
                },
                "required": ["url"],
            },
            category="knowledge",
            timeout_seconds=45.0,
            required_capabilities=["network:fetch", "memory:write"],
        )

    def execute(self, **params: Any) -> ToolResult:
        ctx = get_execution_context()
        if not is_web_access_enabled(agent_id=ctx.agent_id):
            return ToolResult(
                tool_name="save_web_page",
                content=(
                    "Web access is disabled because OpenJarvis (or this agent) "
                    "is currently in Offline mode."
                ),
                success=False,
                metadata={"error": "offline_mode"},
            )

        url = str(params.get("url") or "").strip()
        title = params.get("title")
        tags = params.get("tags") if isinstance(params.get("tags"), list) else None

        try:
            res = run_async(
                save_web_page_to_kb(url, title=title, tags=tags, allow_network=True),
                timeout=45.0,
            )
            return ToolResult(
                tool_name="save_web_page",
                content=(
                    f"Web page {res.status} in collection '{res.collection}' "
                    f"({res.chunks_saved} chunks): {res.title} ({res.canonical_url})"
                ),
                success=True,
                metadata={
                    "status": res.status,
                    "url": res.url,
                    "canonical_url": res.canonical_url,
                    "title": res.title,
                    "collection": res.collection,
                    "chunks_saved": res.chunks_saved,
                    "content_hash": res.content_hash,
                    "from_cache": res.from_cache,
                    "tainted": True,
                },
            )
        except SaveWebPageError as exc:
            return ToolResult(
                tool_name="save_web_page",
                content=exc.message,
                success=False,
                metadata={"error": exc.code, "url": url},
            )
        except Exception as exc:
            return ToolResult(
                tool_name="save_web_page",
                content=f"Failed to save web page: {exc}",
                success=False,
                metadata={"error": "save_failed", "url": url},
            )


__all__ = [
    "SaveWebPageError",
    "SaveWebPageResult",
    "SaveWebPageTool",
    "WEB_CAPTURES_COLLECTION",
    "save_web_page_to_kb",
]
