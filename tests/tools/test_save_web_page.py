"""Tests for save_web_page and web_captures KnowledgeStore integration."""

from __future__ import annotations

from pathlib import Path

import pytest

from openjarvis.connectors.store import KnowledgeStore
from openjarvis.tools.knowledge_search import KnowledgeSearchTool
from openjarvis.tools.save_web_page import SaveWebPageError, save_web_page_to_kb
from openjarvis.tools.web_cache import get_web_cache
from openjarvis.tools.web_settings import reset_web_settings_cache, update_web_settings


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("OPENJARVIS_HOME", str(tmp_path))
    reset_web_settings_cache()
    yield tmp_path
    reset_web_settings_cache()


class TestSaveWebPageAndWebCaptures:
    @pytest.mark.asyncio
    async def test_idempotent_upsert_tainted_badge_and_offline_cached_save(
        self, _isolated_home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "openjarvis.tools.save_web_page.ssrf_safe_check", lambda _u: None
        )
        monkeypatch.setattr(
            "openjarvis.tools.save_web_page._best_effort_embed_chunks",
            lambda texts: ([None] * len(texts), ""),
        )

        # Pre-populate fetch_cache (simulating prior web_fetch)
        cache = get_web_cache()
        await cache.put_fetch(
            url="https://docs.example.org/guide?utm_source=x",
            final_url="https://docs.example.org/guide",
            title="Async Guide",
            content_md="# Async Guide\n\nStructured concurrency with TaskGroup in Python.",
            content_type="text/html",
            tier="httpx",
            content_hash="hash-v1",
        )

        # Flip Offline: save_web_page_to_kb MUST succeed from cache with zero network!
        update_web_settings(online_enabled=False)
        kb_path = _isolated_home / "knowledge.db"
        r1 = await save_web_page_to_kb(
            "https://docs.example.org/guide#section-1",
            tags=["python"],
            allow_network=False,
            knowledge_db_path=kb_path,
        )
        assert r1.status == "saved"
        assert r1.collection == "web_captures"
        assert r1.chunks_saved >= 1
        assert r1.from_cache is True

        # Re-saving unchanged URL is idempotent -> already_saved, no duplicate chunks
        r2 = await save_web_page_to_kb(
            "https://docs.example.org/guide",
            allow_network=False,
            knowledge_db_path=kb_path,
        )
        assert r2.status == "already_saved"

        store = KnowledgeStore(db_path=kb_path)
        try:
            assert store.count() == r1.chunks_saved
            ks = KnowledgeSearchTool(store=store)
            found = ks.execute(query="TaskGroup concurrency", collection="web_captures")
            assert found.success is True
            assert "UNTRUSTED WEB CAPTURE" in found.content
            assert "web_captures" in found.content

            # exclude_tainted=True omits web_captures
            clean_only = store.retrieve("TaskGroup", exclude_tainted=True)
            assert clean_only == []
        finally:
            store.close()

    @pytest.mark.asyncio
    async def test_offline_cache_miss_raises_409_and_blocked_domain_raises_422(
        self, _isolated_home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "openjarvis.tools.save_web_page.ssrf_safe_check", lambda _u: None
        )
        with pytest.raises(SaveWebPageError) as exc_miss:
            await save_web_page_to_kb(
                "https://uncached.example.org/page",
                allow_network=False,
                knowledge_db_path=_isolated_home / "knowledge.db",
            )
        assert exc_miss.value.http_status == 409
        assert exc_miss.value.code == "offline_cache_miss"

        update_web_settings(blocked_domains=["quora.com"])
        with pytest.raises(SaveWebPageError) as exc_blk:
            await save_web_page_to_kb(
                "https://www.quora.com/question",
                allow_network=True,
                knowledge_db_path=_isolated_home / "knowledge.db",
            )
        assert exc_blk.value.http_status == 422
        assert exc_blk.value.code == "blocked_domain"
