"""Tests for API key authentication middleware."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi", reason="openjarvis[server] not installed")

from fastapi import FastAPI
from fastapi.testclient import TestClient

from openjarvis.server.auth_middleware import AuthMiddleware


def _make_app(api_key: str) -> FastAPI:
    app = FastAPI()
    app.add_middleware(AuthMiddleware, api_key=api_key)

    @app.get("/v1/models")
    async def models():
        return {"models": []}

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/webhooks/twilio")
    async def twilio_webhook():
        return {"status": "received"}

    @app.get("/metrics")
    async def metrics():
        return {"requests": 0}

    return app


@pytest.fixture
def client():
    return TestClient(_make_app("oj_sk_test123"))


class TestAuthMiddleware:
    def test_rejects_missing_auth_header(self, client):
        resp = client.get("/v1/models")
        assert resp.status_code == 401
        assert "missing" in resp.json()["detail"].lower()

    def test_rejects_wrong_key(self, client):
        resp = client.get(
            "/v1/models",
            headers={"Authorization": "Bearer wrong"},
        )
        assert resp.status_code == 401
        assert "invalid" in resp.json()["detail"].lower()

    def test_accepts_valid_key(self, client):
        resp = client.get(
            "/v1/models",
            headers={"Authorization": "Bearer oj_sk_test123"},
        )
        assert resp.status_code == 200

    def test_health_exempt(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_webhooks_exempt(self, client):
        resp = client.post("/webhooks/twilio")
        assert resp.status_code == 200

    def test_metrics_requires_auth(self, client):
        resp = client.get("/metrics")
        assert resp.status_code == 401

    def test_metrics_accepts_valid_key(self, client):
        resp = client.get("/metrics", headers={"Authorization": "Bearer oj_sk_test123"})
        assert resp.status_code == 200

    def test_no_key_configured_allows_all(self, monkeypatch):
        monkeypatch.delenv("OPENJARVIS_API_KEY", raising=False)
        client = TestClient(_make_app(""))
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        assert client.get("/metrics").status_code == 200

    def test_cors_preflight_exempt(self, client):
        """Regression for #758: browser preflights never carry Authorization,
        so AuthMiddleware must not reject OPTIONS with 401 -- otherwise the
        request never reaches CORSMiddleware and preflight fails outright."""
        resp = client.options(
            "/v1/models",
            headers={
                "Origin": "https://example.com",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert resp.status_code != 401

    @pytest.mark.parametrize(
        "headers",
        [
            {},
            {"Origin": "https://example.com"},
            {"Access-Control-Request-Method": "GET"},
        ],
    )
    def test_non_preflight_options_still_requires_auth(self, client, headers):
        resp = client.options("/v1/models", headers=headers)
        assert resp.status_code == 401


class TestApiDocsAreGated:
    """The OpenAPI schema and its viewers must not be readable unauthenticated.

    On an exposed deployment they hand an attacker a complete map of every
    route and payload shape, which is useful reconnaissance even though the
    endpoints themselves are protected.
    """

    @pytest.mark.parametrize("path", ["/openapi.json", "/docs", "/redoc"])
    def test_docs_require_auth(self, path):
        app = _make_app("oj_sk_test123")
        with TestClient(app) as c:
            assert c.get(path).status_code == 401

    @pytest.mark.parametrize("path", ["/openapi.json", "/docs"])
    def test_docs_reachable_with_key(self, path):
        app = _make_app("oj_sk_test123")
        with TestClient(app) as c:
            r = c.get(path, headers={"Authorization": "Bearer oj_sk_test123"})
            assert r.status_code == 200

    @pytest.mark.parametrize("path", ["/openapi.json", "/docs"])
    def test_docs_open_when_no_key_configured(self, path, monkeypatch):
        """Keyless local use is unchanged — the middleware no-ops without a key."""
        monkeypatch.delenv("OPENJARVIS_API_KEY", raising=False)
        app = _make_app("")
        with TestClient(app) as c:
            assert c.get(path).status_code == 200

    def test_health_stays_open(self):
        app = _make_app("oj_sk_test123")
        with TestClient(app) as c:
            assert c.get("/health").status_code == 200


class TestTrustedHostMiddlewareSecurity:
    """Verify localhost Host validation, pytest testserver, and ALLOWED_HOSTS."""

    @staticmethod
    def _create_test_app(**kwargs):
        from unittest.mock import MagicMock

        from openjarvis.core.config import JarvisConfig
        from openjarvis.server.app import create_app

        engine = MagicMock(engine_id="mock")
        engine.health.return_value = True
        engine.list_models.return_value = ["test-model"]
        cfg = JarvisConfig()
        cfg.analytics.enabled = False
        cfg.traces.enabled = False
        return create_app(engine, "test-model", config=cfg, **kwargs)

    def test_rejects_untrusted_host_even_under_pytest(self):
        client = TestClient(self._create_test_app())
        assert client.get("/health").status_code == 200
        assert (
            client.get("/health", headers={"Host": "evil.example.com"}).status_code
            == 400
        )

    def test_allows_configurable_allowed_hosts_and_rejects_wildcard(self, monkeypatch):
        monkeypatch.delenv("OPENJARVIS_ALLOWED_HOSTS", raising=False)
        monkeypatch.setenv("ALLOWED_HOSTS", "*, assistant.local")
        client = TestClient(self._create_test_app())
        assert (
            client.get("/health", headers={"Host": "assistant.local"}).status_code
            == 200
        )
        assert (
            client.get("/health", headers={"Host": "evil.example.com"}).status_code
            == 400
        )
        # Explicit env list does not inject testserver silently
        assert client.get("/health", headers={"Host": "testserver"}).status_code == 400

    def test_production_defaults_reject_testserver_when_not_in_pytest(
        self, monkeypatch
    ):
        import sys

        monkeypatch.delenv("OPENJARVIS_ALLOWED_HOSTS", raising=False)
        monkeypatch.delenv("ALLOWED_HOSTS", raising=False)
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        monkeypatch.delitem(sys.modules, "pytest", raising=False)

        client = TestClient(self._create_test_app())
        assert client.get("/health", headers={"Host": "localhost"}).status_code == 200
        assert client.get("/health", headers={"Host": "testserver"}).status_code == 400
