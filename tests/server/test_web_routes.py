"""Tests for FastAPI /api/web/* control plane routes."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from openjarvis.agents.manager import AgentManager
from openjarvis.server.app import create_app
from openjarvis.server.web_routes import reset_web_status_cache
from openjarvis.tools.web_cache import get_web_cache
from openjarvis.tools.web_search import get_searxng_circuit_breaker
from openjarvis.tools.web_settings import reset_web_settings_cache, update_web_settings


@pytest.fixture
def web_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENJARVIS_HOME", str(tmp_path))
    monkeypatch.setenv("SEARXNG_URL", "http://127.0.0.1:8888")
    reset_web_settings_cache()
    reset_web_status_cache()
    get_searxng_circuit_breaker().reset()

    mgr = AgentManager(db_path=str(tmp_path / "agents.db"))
    ag = mgr.create_agent(
        "My Assistant", agent_type="deep_research", config={"tools": ["web_search"]}
    )
    engine = MagicMock()
    app = create_app(engine, "test-model", agent_manager=mgr)
    app.state.knowledge_db_path = tmp_path / "knowledge.db"
    client = TestClient(app)
    yield client, mgr, ag, tmp_path
    mgr.close()
    reset_web_settings_cache()
    reset_web_status_cache()


class TestWebControlPlaneRoutes:
    def test_get_and_patch_settings_validation_and_agent_offline_only(
        self, web_client
    ) -> None:
        client, _mgr, ag, _tmp = web_client

        r0 = client.get("/api/web/settings")
        assert r0.status_code == 200
        d0 = r0.json()
        assert d0["online_enabled"] is True
        assert d0["default_region"] == "in-en"
        assert len(d0["region_presets"]) == 9
        assert d0["agent_offline_only"][ag["id"]] is False

        # Invalid proxy scheme -> 422
        r_bad_proxy = client.patch(
            "/api/web/settings", json={"proxy_url": "ftp://proxy.local:21"}
        )
        assert r_bad_proxy.status_code == 422

        # Invalid region -> 422
        r_bad_reg = client.patch(
            "/api/web/settings", json={"default_region": "invalid-xx"}
        )
        assert r_bad_reg.status_code == 422

        # Valid update with credentials + per-agent offline_only
        r1 = client.patch(
            "/api/web/settings",
            json={
                "default_region": "sg-en",
                "blocked_domains": ["https://www.pinterest.com/"],
                "proxy_url": "socks5h://bob:s3cr3t@127.0.0.1:1080",
                "agent_offline_only": {ag["id"]: True},
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["default_region"] == "sg-en"
        assert d1["blocked_domains"] == ["pinterest.com"]
        assert d1["proxy_url"] == "socks5h://bob:***@127.0.0.1:1080"
        assert "s3cr3t" not in r1.text
        assert d1["agent_offline_only"][ag["id"]] is True

    def test_status_offline_zero_network_and_searxng_active_and_fallback(
        self, web_client, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client, _mgr, _ag, _tmp = web_client

        # Offline -> zero network calls
        update_web_settings(online_enabled=False)
        with respx.mock(assert_all_called=False) as mock:
            route = mock.get("http://127.0.0.1:8888/healthz").mock(
                return_value=httpx.Response(200)
            )
            r_off = client.get("/api/web/status")
            assert r_off.status_code == 200
            assert r_off.json()["state"] == "offline"
            assert route.called is False

        # Online + SearXNG healthy -> searxng_active
        update_web_settings(online_enabled=True)
        reset_web_status_cache()
        with respx.mock:
            respx.get("http://127.0.0.1:8888/healthz").mock(
                return_value=httpx.Response(200, text="OK")
            )
            r_ok = client.get("/api/web/status")
            assert r_ok.status_code == 200
            assert r_ok.json()["state"] == "searxng_active"

        # Online + SearXNG down -> ddgs_fallback
        reset_web_status_cache()
        with respx.mock:
            respx.get("http://127.0.0.1:8888/healthz").mock(
                side_effect=httpx.ConnectError("refused")
            )
            r_fb = client.get("/api/web/status")
            assert r_fb.status_code == 200
            assert r_fb.json()["state"] == "ddgs_fallback"

    def test_cache_clear_and_offline_save_to_kb(
        self, web_client, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client, _mgr, _ag, _tmp = web_client
        monkeypatch.setattr(
            "openjarvis.tools.save_web_page.ssrf_safe_check", lambda _u: None
        )
        monkeypatch.setattr(
            "openjarvis.tools.save_web_page._best_effort_embed_chunks",
            lambda texts: ([None] * len(texts), ""),
        )

        # Seed cache
        get_web_cache().put_fetch_sync(
            url="https://cached.example/page",
            final_url="https://cached.example/page",
            title="Cached Doc",
            content_md="# Cached Doc\n\nOffline save works!",
            content_type="text/html",
            tier="httpx",
            content_hash="h1",
        )

        # Offline save of cached page succeeds (200)
        update_web_settings(online_enabled=False)
        r_save = client.post(
            "/api/web/save-to-kb", json={"url": "https://cached.example/page"}
        )
        assert r_save.status_code == 200
        assert r_save.json()["collection"] == "web_captures"
        assert r_save.json()["status"] == "saved"

        # Offline save of uncached page returns 409 Conflict
        r_miss = client.post(
            "/api/web/save-to-kb", json={"url": "https://uncached.example/page"}
        )
        assert r_miss.status_code == 409

        # Clear cache
        r_clr = client.post("/api/web/cache/clear")
        assert r_clr.status_code == 200
        assert r_clr.json()["cleared_fetch"] == 1
        assert r_clr.json()["cache_stats"]["total_entries"] == 0
