"""Tests for SQLite WAL web_cache (canonical URLs, cache keys, TTL, non-caching of empties)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from openjarvis.tools.web_cache import (
    WebCache,
    build_search_cache_key,
    canonicalize_url,
)


class TestCanonicalUrlAndSearchKey:
    def test_canonicalize_url_normalizes_and_strips_tracking(self) -> None:
        url = (
            "HTTPS://Example.COM:443/Docs/Page/?b=2&utm_source=x&fbclid=123&"
            "a=1&gclid=9&mc_cid=m&mc_eid=e#section-2"
        )
        assert canonicalize_url(url) == "https://example.com/Docs/Page?a=1&b=2"

    def test_canonicalize_url_preserves_meaningful_params(self) -> None:
        u1 = "https://youtube.com/watch?v=abc123&utm_medium=share"
        u2 = "https://youtube.com/watch?v=abc123"
        assert canonicalize_url(u1) == canonicalize_url(u2)
        assert "v=abc123" in canonicalize_url(u1)

    def test_search_cache_key_sensitivity(self) -> None:
        base = dict(
            query="Python Asyncio",
            category="code",
            time_range="week",
            region="global",
            include_domains=["docs.python.org"],
            exclude_domains=["quora.com", "pinterest.com"],
            filetype="md",
            page=1,
            max_results=8,
        )
        k1 = build_search_cache_key(**base)
        # Domain order and query whitespace/casing should produce same key
        k2 = build_search_cache_key(
            **{
                **base,
                "query": "  python   asyncio ",
                "exclude_domains": ["pinterest.com", "quora.com"],
            }
        )
        assert k1 == k2

        # Changing any parameter changes the key
        for field, alt in (
            ("category", "general"),
            ("time_range", "month"),
            ("region", "in-en"),
            ("include_domains", ["realpython.com"]),
            ("exclude_domains", ["quora.com"]),
            ("filetype", "pdf"),
            ("page", 2),
            ("max_results", 10),
        ):
            assert build_search_cache_key(**{**base, field: alt}) != k1


class TestWebCacheStorage:
    @pytest.mark.asyncio
    async def test_wal_mode_and_roundtrip_and_non_empty_guards(
        self, tmp_path: Path
    ) -> None:
        db_file = tmp_path / "web_cache.db"
        cache = WebCache(db_path=db_file)

        # Empty search results must NOT be cached
        saved_empty = await cache.put_search("k-empty", {"results": []})
        assert saved_empty is False
        assert await cache.get_search("k-empty") is None

        # Non-empty search results ARE cached
        saved = await cache.put_search(
            "k1", {"results": [{"title": "Hi", "url": "https://example.com"}]}
        )
        assert saved is True
        hit = await cache.get_search("k1")
        assert hit is not None and hit["results"][0]["title"] == "Hi"

        # Empty fetch content must NOT be cached
        assert (
            await cache.put_fetch(
                url="https://example.com/empty",
                final_url="https://example.com/empty",
                title="",
                content_md="   ",
                content_type="text/html",
                tier="httpx",
                content_hash="abc",
            )
            is False
        )

        # Non-empty fetch is cached and retrievable via tracking-param variant
        assert (
            await cache.put_fetch(
                url="https://example.com/article?id=42&utm_source=tw",
                final_url="https://example.com/article?id=42",
                title="Article",
                content_md="# Hello World",
                content_type="text/html",
                tier="httpx",
                content_hash="hash42",
                metadata={"author": "Ada"},
            )
            is True
        )
        entry = await cache.get_fetch("https://example.com/article?id=42#top")
        assert entry is not None
        assert entry.title == "Article"
        assert entry.content_md == "# Hello World"
        assert entry.content_hash == "hash42"

        # Verify WAL mode is active
        conn = sqlite3.connect(str(db_file))
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        conn.close()
        assert str(mode).lower() == "wal"

        stats = await cache.get_stats()
        assert stats["search_entries"] == 1
        assert stats["fetch_entries"] == 1
        assert stats["total_entries"] == 2
        assert stats["db_size_bytes"] > 0

        cleared = await cache.clear_all()
        assert cleared["cleared_total"] == 2
        assert (await cache.get_stats())["total_entries"] == 0
