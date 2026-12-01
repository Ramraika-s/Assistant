"""Comprehensive tests for web_fetch: fast-paths, 3-tier fetch, PDF/HTML extraction, hybrid rerank, SSRF."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx

from openjarvis.tools import web_fetch as wf
from openjarvis.tools.web_settings import reset_web_settings_cache, update_web_settings


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("OPENJARVIS_HOME", str(tmp_path))
    reset_web_settings_cache()
    yield tmp_path
    reset_web_settings_cache()


class TestBudgetAndFastPaths:
    def test_model_agnostic_budget_scaling(self) -> None:
        assert wf.resolve_max_chars(context_window=8_192) == 6_000
        assert wf.resolve_max_chars(context_window=16_384) == 6_000
        assert wf.resolve_max_chars(context_window=32_768) == 14_000
        assert wf.resolve_max_chars(context_window=128_000) == 28_000
        assert wf.resolve_max_chars(context_window=None) == 12_000
        assert wf.resolve_max_chars(detail="compact", context_window=128_000) == 4_000
        assert wf.resolve_max_chars(detail="standard") == 12_000
        assert wf.resolve_max_chars(detail="full") == 32_000
        assert wf.resolve_max_chars(max_chars=100) == 500
        assert wf.resolve_max_chars(max_chars=999_999) == 60_000

    def test_github_and_arxiv_fast_paths(self) -> None:
        raw_url, kind = wf.resolve_fast_path_url(
            "https://github.com/org/repo/blob/main/src/app.py?plain=1#L10-L20"
        )
        assert raw_url == "https://raw.githubusercontent.com/org/repo/main/src/app.py"
        assert kind == "github_raw"

        ax_new, k_new = wf.resolve_fast_path_url(
            "https://arxiv.org/pdf/2401.12345v2.pdf"
        )
        assert ax_new == "https://arxiv.org/html/2401.12345v2"
        assert k_new == "arxiv_html:2401.12345v2"

        ax_leg, k_leg = wf.resolve_fast_path_url("https://arxiv.org/abs/hep-th/9901001")
        assert ax_leg == "https://arxiv.org/html/hep-th/9901001"
        assert k_leg == "arxiv_html:hep-th/9901001"


class TestSSRFBlockedDomainsAndMimeGuards:
    @pytest.mark.asyncio
    async def test_blocks_private_ip_initial_and_302_redirect(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Initial SSRF
        res = await wf.fetch_url_async("http://127.0.0.1:8080/admin")
        assert res.success is False
        assert res.metadata["error"] == "ssrf_blocked"

        # 302 redirect to metadata IP
        monkeypatch.setattr(
            wf,
            "ssrf_safe_check",
            lambda u: "Blocked host" if "169.254.169.254" in u else None,
        )
        with respx.mock:
            respx.get("https://public.example/start").mock(
                return_value=httpx.Response(
                    302, headers={"Location": "http://169.254.169.254/latest/meta-data"}
                )
            )
            res2 = await wf.fetch_url_async("https://public.example/start")
            assert res2.success is False
            assert res2.metadata["error"] == "ssrf_blocked"

    @pytest.mark.asyncio
    async def test_blocked_domains_enforced_in_web_fetch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        update_web_settings(blocked_domains=["pinterest.com"])
        monkeypatch.setattr(wf, "ssrf_safe_check", lambda _u: None)
        res = await wf.fetch_url_async("https://www.pinterest.com/pin/123")
        assert res.success is False
        assert res.metadata["error"] == "blocked_domain"
        assert res.metadata["domain"] == "pinterest.com"

    @pytest.mark.asyncio
    async def test_unsupported_binary_mime_rejected_header_first(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(wf, "ssrf_safe_check", lambda _u: None)
        with respx.mock:
            respx.get("https://public.example/pic.png").mock(
                return_value=httpx.Response(
                    200,
                    headers={"Content-Type": "image/png"},
                    content=b"\x89PNG\r\n\x1a\n",
                )
            )
            res = await wf.fetch_url_async("https://public.example/pic.png")
            assert res.success is False
            assert res.metadata["error"] == "unsupported_content_type"

    @pytest.mark.asyncio
    async def test_markdown_content_negotiation_bypasses_trafilatura(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(wf, "ssrf_safe_check", lambda _u: None)
        called_html = False

        def _fail_html(*_args, **_kwargs):
            nonlocal called_html
            called_html = True
            raise AssertionError("trafilatura should not run on text/markdown")

        monkeypatch.setattr(wf, "_extract_html_sync", _fail_html)
        with respx.mock:
            respx.get("https://docs.example/readme").mock(
                return_value=httpx.Response(
                    200,
                    headers={"Content-Type": "text/markdown; charset=utf-8"},
                    text="# Direct Markdown\n\nClean body text.",
                )
            )
            res = await wf.fetch_url_async("https://docs.example/readme")
            assert res.success is True
            assert called_html is False
            assert "# Direct Markdown" in res.content
            assert res.metadata["from_cache"] is False

        # Second call hits fetch_cache without network
        res_cached = await wf.fetch_url_async("https://docs.example/readme")
        assert res_cached.success is True
        assert res_cached.metadata["from_cache"] is True


class TestTiersAndArxivFallback:
    @pytest.mark.asyncio
    async def test_tier1_to_tier2_to_tier3_escalation_and_no_negative_cache(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(wf, "ssrf_safe_check", lambda _u: None)

        async def _t1(*_args, **_kwargs):
            return wf._RawFetchResponse(
                url="https://waf.example/doc",
                final_url="https://waf.example/doc",
                status_code=403,
                content_type="text/html",
                body=b"<html>Just a moment...</html>",
                tier="httpx",
            )

        async def _t2(*_args, **_kwargs):
            return wf._RawFetchResponse(
                url="https://waf.example/doc",
                final_url="https://waf.example/doc",
                status_code=403,
                content_type="text/html",
                body=b"<html>cf-browser-verification</html>",
                tier="curl_cffi",
            )

        fake_mgr = MagicMock()
        fake_mgr.fetch_rendered_html = AsyncMock(
            return_value=(
                "<html><title>Unlocked</title><body><article><h1>Unlocked Page</h1>"
                + ("Useful content sentence. " * 20)
                + "</article></body></html>",
                "https://waf.example/doc",
                200,
            )
        )
        monkeypatch.setattr(wf, "_fetch_tier1_httpx", _t1)
        monkeypatch.setattr(wf, "_fetch_tier2_curl_cffi", _t2)
        monkeypatch.setattr(wf, "get_camoufox_manager", lambda: fake_mgr)

        res = await wf.fetch_url_async("https://waf.example/doc")
        assert res.success is True
        assert res.metadata["tier"] == "camoufox"
        assert "Unlocked Page" in res.content

        # Error pages must NOT be cached
        async def _t1_404(*_args, **_kwargs):
            return wf._RawFetchResponse(
                url="https://waf.example/missing",
                final_url="https://waf.example/missing",
                status_code=404,
                content_type="text/html",
                body=b"Not Found",
                tier="httpx",
            )

        monkeypatch.setattr(wf, "_fetch_tier1_httpx", _t1_404)
        r404 = await wf.fetch_url_async("https://waf.example/missing")
        assert r404.success is False
        assert await wf.get_web_cache().get_fetch("https://waf.example/missing") is None

    @pytest.mark.asyncio
    async def test_arxiv_stub_html_falls_back_to_pdf(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(wf, "ssrf_safe_check", lambda _u: None)

        async def _t1(url, **_kwargs):
            if "/html/" in url:
                return wf._RawFetchResponse(
                    url=url,
                    final_url=url,
                    status_code=200,
                    content_type="text/html",
                    body=b"<html><body>No HTML available for this paper</body></html>",
                    tier="httpx",
                )
            return wf._RawFetchResponse(
                url=url,
                final_url=url,
                status_code=200,
                content_type="application/pdf",
                body=b"%PDF-1.4 fake",
                tier="httpx",
            )

        monkeypatch.setattr(wf, "_fetch_tier1_httpx", _t1)
        monkeypatch.setattr(
            wf,
            "_extract_pdf_sync",
            lambda _b, _u: (
                "## Page 1\n\nPaper abstract from PDF.",
                "ArXiv Paper",
                {"total_pages": 1},
            ),
        )
        res = await wf.fetch_url_async("https://arxiv.org/abs/2401.12345")
        assert res.success is True
        assert "Paper abstract from PDF." in res.content


class TestPDFExtraction:
    def test_scanned_pdf_detected_upfront_before_pdfplumber(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import pymupdf

        doc = pymupdf.open()
        doc.new_page()  # blank image-only / no-text page
        pdf_bytes = doc.tobytes()
        doc.close()

        import pdfplumber

        monkeypatch.setattr(
            pdfplumber,
            "open",
            lambda *_a, **_kw: (_ for _ in ()).throw(
                AssertionError("pdfplumber must not open for scanned PDF")
            ),
        )
        with pytest.raises(wf._FetchPipelineError) as exc_info:
            wf._extract_pdf_sync(pdf_bytes, "https://example.com/scan.pdf")
        assert exc_info.value.code == "pdf_scanned_no_ocr"

    def test_pymupdf4llm_page_normalization_and_pdfplumber_per_page_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import pymupdf
        import pymupdf4llm

        doc = pymupdf.open()
        p1 = doc.new_page()
        p1.insert_text((72, 72), "Page one has plenty of selectable text content here.")
        p2 = doc.new_page()
        p2.insert_text((72, 72), "Page two has selectable text that pymupdf4llm drops.")
        pdf_bytes = doc.tobytes()
        doc.close()

        # Simulate layout/standard metadata['page'] on page 1 and empty on page 2
        monkeypatch.setattr(
            pymupdf4llm,
            "to_markdown",
            lambda _d, **_kw: [
                {
                    "metadata": {"page": 1},
                    "text": "Page one markdown from pymupdf4llm.",
                },
                {"page_number": 2, "text": ""},
            ],
        )

        md, _title, meta = wf._extract_pdf_sync(
            pdf_bytes, "https://example.com/doc.pdf"
        )
        assert "## Page 1" in md
        assert "Page one markdown from pymupdf4llm." in md
        assert "## Page 2" in md
        assert "Page two has selectable text" in md
        assert meta["pdfplumber_fallback_pages"] == [2]


class TestChunkingAndHybridReranking:
    def test_code_and_unicode_tokenizer(self) -> None:
        tokens = wf.tokenize_code_and_unicode("fetchUserData snake_case भारत नमस्ते 2026")
        assert "fetch" in tokens and "user" in tokens and "data" in tokens
        assert "snake" in tokens and "case" in tokens
        assert "भारत" in tokens and "नमस्ते" in tokens

    def test_markdown_chunker_preserves_code_fences(self) -> None:
        code_block = (
            "```python\n" + "\n".join(f"x_{i} = {i}" for i in range(40)) + "\n```"
        )
        doc = (
            "# Heading\n\n"
            + ("Intro paragraph. " * 40)
            + "\n\n"
            + code_block
            + "\n\n## End\n\nTail."
        )
        chunks = wf.chunk_markdown(doc, target_chars=600, overlap_chars=50)
        # Verify the fenced block was not split mid-fence
        fence_chunks = [c for c in chunks if "x_0 = 0" in c.text]
        assert len(fence_chunks) == 1
        assert "x_39 = 39" in fence_chunks[0].text

    @pytest.mark.asyncio
    async def test_hybrid_rerank_document_order_and_timeout_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sections = [
            f"## Section {i}\n\n" + (f"Topic {i} details about widget_{i}. " * 45)
            for i in range(30)
        ]
        long_md = "\n\n".join(sections)
        assert len(long_md) > 30_000

        # Mock embedding scores favoring sections 25 and 5 -> output MUST be sorted in document order (5 before 25)
        def _fake_embed(_q, texts):
            scores = []
            for t in texts:
                if "widget_25" in t:
                    scores.append(0.99)
                elif "widget_5" in t:
                    scores.append(0.95)
                else:
                    scores.append(0.1)
            return scores

        monkeypatch.setattr(wf, "_embed_for_rerank_sync", _fake_embed)
        excerpt, meta = await wf.select_focused_excerpts(
            long_md, "widget_25 widget_5", max_chars=4_000
        )
        assert meta["ranking"] == "hybrid_bm25_embed"
        assert "--- [Excerpt 1 |" in excerpt
        assert excerpt.index("widget_5") < excerpt.index("widget_25")

        # Timeout/error falls back silently to BM25
        def _slow_embed(_q, _texts):
            raise TimeoutError("embed timeout")

        monkeypatch.setattr(wf, "_embed_for_rerank_sync", _slow_embed)
        excerpt2, meta2 = await wf.select_focused_excerpts(
            long_md, "widget_12", max_chars=4_000
        )
        assert meta2["ranking"] == "bm25"
        assert "widget_12" in excerpt2
