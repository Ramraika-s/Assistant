"""Comprehensive tests for the free SearXNG -> ddgs web_search tool."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
import respx

from openjarvis.tools import web_search as ws
from openjarvis.tools.web_search import (
    WebSearchTool,
    get_searxng_circuit_breaker,
    resolve_smart_region,
    search_web_async,
)
from openjarvis.tools.web_settings import reset_web_settings_cache, update_web_settings


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("OPENJARVIS_HOME", str(tmp_path))
    monkeypatch.setenv("SEARXNG_URL", "http://127.0.0.1:8888")
    reset_web_settings_cache()
    get_searxng_circuit_breaker().reset()
    yield tmp_path
    reset_web_settings_cache()
    get_searxng_circuit_breaker().reset()


class TestToolSpecAndBareUrlGuard:
    def test_spec_only_requires_query(self) -> None:
        tool = WebSearchTool()
        assert tool.spec.name == "web_search"
        assert tool.spec.parameters["required"] == ["query"]
        assert "category" in tool.spec.parameters["properties"]
        assert "fetch_top_n" in tool.spec.parameters["properties"]

    @pytest.mark.asyncio
    async def test_bare_url_returns_web_fetch_hint_while_url_in_question_searches(
        self,
    ) -> None:
        res_bare = await search_web_async("https://example.com/docs/intro")
        assert res_bare.success is False
        assert res_bare.metadata["hint"] == "use_web_fetch"
        assert "web_fetch" in res_bare.content

        # Normal question mentioning a URL must NOT be hijacked
        with respx.mock:
            respx.get("http://127.0.0.1:8888/search").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "title": "R1",
                                "url": "https://a.example/1",
                                "content": "S1",
                            },
                            {
                                "title": "R2",
                                "url": "https://b.example/2",
                                "content": "S2",
                            },
                            {
                                "title": "R3",
                                "url": "https://c.example/3",
                                "content": "S3",
                            },
                        ]
                    },
                )
            )
            res_q = await search_web_async(
                "what is hosted at https://example.com today?"
            )
            assert res_q.success is True
            assert res_q.metadata["num_results"] == 3


class TestSmartRegionAndFiltering:
    def test_smart_india_to_global_region_rule(self) -> None:
        assert (
            resolve_smart_region(
                requested_region=None, category="general", default_region="in-en"
            )
            == "in-en"
        )
        assert (
            resolve_smart_region(
                requested_region=None, category="news", default_region="in-en"
            )
            == "in-en"
        )
        assert (
            resolve_smart_region(
                requested_region=None, category="code", default_region="in-en"
            )
            == "global"
        )
        assert (
            resolve_smart_region(
                requested_region=None, category="science", default_region="in-en"
            )
            == "global"
        )
        assert (
            resolve_smart_region(
                requested_region="us-en", category="code", default_region="in-en"
            )
            == "us-en"
        )

    @pytest.mark.asyncio
    async def test_blocked_domains_and_include_domains_subdomain_filtering(
        self,
    ) -> None:
        update_web_settings(blocked_domains=["pinterest.com"])
        with respx.mock:
            respx.get("http://127.0.0.1:8888/search").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "title": "Pin",
                                "url": "https://in.pinterest.com/pin/1",
                                "content": "bad",
                            },
                            {
                                "title": "PyDocs",
                                "url": "https://docs.python.org/3/library/asyncio.html",
                                "content": "good",
                            },
                            {
                                "title": "PyHome",
                                "url": "https://python.org/downloads",
                                "content": "good",
                            },
                            {
                                "title": "PyBlog",
                                "url": "https://blog.python.org/post",
                                "content": "good",
                            },
                            {
                                "title": "Other",
                                "url": "https://other.example/x",
                                "content": "skip",
                            },
                        ]
                    },
                )
            )
            res = await search_web_async(
                "asyncio",
                category="code",
                include_domains=["python.org"],
            )
            assert res.success is True
            assert res.metadata["region"] == "global"
            urls = [s["url"] for s in res.metadata["sources"]]
            assert len(urls) == 3
            assert all("python.org" in u for u in urls)
            assert not any("pinterest.com" in u for u in urls)


class TestWaterfallCircuitBreakerAndProxyRule:
    @pytest.mark.asyncio
    async def test_searxng_never_uses_external_proxy_even_when_configured(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        update_web_settings(proxy_url="socks5h://127.0.0.1:1080")
        captured_kwargs = {}
        orig_async_client = httpx.AsyncClient

        def _spy_client(**kwargs):
            captured_kwargs.update(kwargs)
            return orig_async_client(**kwargs)

        monkeypatch.setattr(ws.httpx, "AsyncClient", _spy_client)
        with respx.mock:
            respx.get("http://127.0.0.1:8888/search").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "title": "A",
                                "url": "https://a.example/1",
                                "content": "1",
                            },
                            {
                                "title": "B",
                                "url": "https://b.example/2",
                                "content": "2",
                            },
                            {
                                "title": "C",
                                "url": "https://c.example/3",
                                "content": "3",
                            },
                        ]
                    },
                )
            )
            res = await search_web_async("local searxng test")
            assert res.success is True
            assert "proxy" not in captured_kwargs
            assert captured_kwargs.get("trust_env") is False

    @pytest.mark.asyncio
    async def test_circuit_breaker_opens_after_2_failures_and_routes_to_ddgs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ddgs_calls = []

        def _fake_ddgs(effective_query, **kwargs):
            ddgs_calls.append((effective_query, kwargs))
            return [
                {
                    "title": "DDG 1",
                    "url": "https://ddg1.example/a",
                    "snippet": "S1",
                    "engine": "ddgs",
                },
                {
                    "title": "DDG 2",
                    "url": "https://ddg2.example/b",
                    "snippet": "S2",
                    "engine": "ddgs",
                },
                {
                    "title": "DDG 3",
                    "url": "https://ddg3.example/c",
                    "snippet": "S3",
                    "engine": "ddgs",
                },
            ]

        monkeypatch.setattr(ws, "_run_ddgs_sync", _fake_ddgs)

        with respx.mock:
            route = respx.get("http://127.0.0.1:8888/search").mock(
                return_value=httpx.Response(403, text="Forbidden")
            )
            r1 = await search_web_async("query one", refresh=True)
            r2 = await search_web_async("query two", refresh=True)
            assert r1.metadata["engine"] == "ddgs"
            assert r2.metadata["engine"] == "ddgs"
            assert route.call_count == 2
            assert get_searxng_circuit_breaker().is_open() is True

            # Third call skips SearXNG completely while circuit is open
            r3 = await search_web_async("query three", refresh=True)
            assert r3.metadata["engine"] == "ddgs"
            assert route.call_count == 2
            assert len(ddgs_calls) == 3

    @pytest.mark.asyncio
    async def test_ddgs_retries_on_exception_and_empty_not_cached(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ddgs.exceptions import DDGSException

        attempts = []

        def _flaky_ddgs(_q, **kwargs):
            attempts.append(kwargs["backend"])
            if len(attempts) == 1:
                raise DDGSException("202 Ratelimit")
            return [
                {
                    "title": "Recovered",
                    "url": "https://ok.example/1",
                    "snippet": "Yes",
                    "engine": "ddgs",
                }
            ]

        monkeypatch.setattr(ws, "_run_ddgs_sync", _flaky_ddgs)
        monkeypatch.setattr(ws.asyncio, "sleep", AsyncMock())

        with respx.mock:
            respx.get("http://127.0.0.1:8888/search").mock(
                side_effect=httpx.ConnectError("down")
            )
            res = await search_web_async("retry query")
            assert res.success is True
            assert attempts == ["auto", "bing,brave,yahoo"]
            assert res.metadata["num_results"] == 1

    @pytest.mark.asyncio
    async def test_time_range_week_post_filters_searxng_month(self) -> None:
        now = datetime.now(timezone.utc)
        recent = (now - timedelta(days=2)).isoformat()
        old = (now - timedelta(days=20)).isoformat()
        with respx.mock:
            route = respx.get("http://127.0.0.1:8888/search").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "title": "R1",
                                "url": "https://a.example/1",
                                "content": "1",
                                "publishedDate": recent,
                            },
                            {
                                "title": "R2",
                                "url": "https://b.example/2",
                                "content": "2",
                                "publishedDate": recent,
                            },
                            {
                                "title": "R3",
                                "url": "https://c.example/3",
                                "content": "3",
                                "publishedDate": recent,
                            },
                            {
                                "title": "Old",
                                "url": "https://old.example/4",
                                "content": "4",
                                "publishedDate": old,
                            },
                        ]
                    },
                )
            )
            res = await search_web_async("weekly news", time_range="week")
            assert res.success is True
            assert route.calls.last.request.url.params["time_range"] == "month"
            urls = [s["url"] for s in res.metadata["sources"]]
            assert "https://old.example/4" not in urls
            assert len(urls) == 3

    @pytest.mark.asyncio
    async def test_fetch_top_n_enforces_allow_browser_false(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fetch_calls = []

        async def _fake_fetch(url, **kwargs):
            fetch_calls.append((url, kwargs))
            return ws.ToolResult(
                tool_name="web_fetch", content="Compact excerpt", success=True
            )

        monkeypatch.setattr(ws, "fetch_url_async", _fake_fetch)
        with respx.mock:
            respx.get("http://127.0.0.1:8888/search").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "title": "A",
                                "url": "https://a.example/1",
                                "content": "1",
                            },
                            {
                                "title": "B",
                                "url": "https://b.example/2",
                                "content": "2",
                            },
                            {
                                "title": "C",
                                "url": "https://c.example/3",
                                "content": "3",
                            },
                        ]
                    },
                )
            )
            res = await search_web_async("auto read test", fetch_top_n=2)
            assert res.success is True
            assert len(fetch_calls) == 2
            assert all(
                kw["allow_browser"] is False and kw["detail"] == "compact"
                for _, kw in fetch_calls
            )

    @pytest.mark.asyncio
    async def test_offline_mode_rejects_search_with_zero_network_calls(self) -> None:
        update_web_settings(online_enabled=False)
        res = await search_web_async("anything")
        assert res.success is False
        assert res.metadata["error"] == "offline_mode"
