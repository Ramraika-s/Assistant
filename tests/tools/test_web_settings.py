"""Tests for persistent web settings, region presets, proxy validation, and listeners."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from openjarvis.tools.web_settings import (
    ONLINE_WEB_TOOLS,
    REGION_PRESETS,
    find_blocked_domain,
    get_web_settings,
    host_matches_domain,
    invalidate_agent_offline_cache,
    is_local_url,
    is_web_access_enabled,
    mask_proxy_url,
    normalize_domain,
    normalize_domain_list,
    register_settings_listener,
    reset_web_settings_cache,
    should_hide_tool,
    update_web_settings,
    validate_proxy_url,
)


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("OPENJARVIS_HOME", str(tmp_path))
    reset_web_settings_cache()
    yield tmp_path
    reset_web_settings_cache()


class TestRegionPresetsAndNormalization:
    def test_region_presets_cover_all_required_countries(self) -> None:
        expected = {
            "in-en": ("en-IN", "in-en"),
            "global": ("all", "wt-wt"),
            "us-en": ("en-US", "us-en"),
            "uk-en": ("en-GB", "uk-en"),
            "de-de": ("de-DE", "de-de"),
            "jp-jp": ("ja-JP", "jp-jp"),
            "sg-en": ("en-SG", "sg-en"),
            "au-en": ("en-AU", "au-en"),
            "ca-en": ("en-CA", "ca-en"),
        }
        for key, (sx, ddg) in expected.items():
            assert REGION_PRESETS[key]["searxng_language"] == sx
            assert REGION_PRESETS[key]["ddgs_region"] == ddg

    def test_normalize_domain_strips_scheme_www_wildcard_path(self) -> None:
        assert (
            normalize_domain("https://www.Pinterest.com/pin/123?a=1") == "pinterest.com"
        )
        assert normalize_domain("*.quora.com/questions") == "quora.com"
        assert normalize_domain("http://docs.python.org:443/3/") == "docs.python.org"
        assert normalize_domain("not_a_domain") is None
        assert normalize_domain("   ") is None

    def test_normalize_domain_list_deduplicates(self) -> None:
        assert normalize_domain_list(
            ["https://www.quora.com", "quora.com", "*.pinterest.com", "bad"]
        ) == ["quora.com", "pinterest.com"]

    def test_host_matches_domain_and_subdomains(self) -> None:
        assert host_matches_domain("docs.python.org", "python.org")
        assert host_matches_domain("www.python.org", "python.org")
        assert not host_matches_domain("notpython.org", "python.org")
        assert (
            find_blocked_domain("https://sub.pinterest.com/a", ["pinterest.com"])
            == "pinterest.com"
        )


class TestProxyValidationAndMasking:
    @pytest.mark.parametrize(
        "url",
        [
            "http://127.0.0.1:7890",
            "https://localhost:8443",
            "socks5://127.0.0.1:9050",
            "socks5h://user:secret@192.168.1.5:1080",
            "http://[::1]:8080",
        ],
    )
    def test_allows_valid_and_local_proxies(self, url: str) -> None:
        assert validate_proxy_url(url) == url

    @pytest.mark.parametrize(
        "bad_url",
        [
            "ftp://proxy.example.com:21",
            "file:///etc/passwd",
            "http://",
            "http://169.254.169.254:80",
            "http://169.254.10.20:8080",
            "http://metadata.google.internal:80",
            "http://metadata.google.com:80",
            "http://100.100.100.200:80",
            "http://[fe80::1]:8080",
            "http://proxy.example.com:99999",
        ],
    )
    def test_rejects_invalid_and_metadata_proxies(self, bad_url: str) -> None:
        with pytest.raises(ValueError):
            validate_proxy_url(bad_url)

    def test_mask_proxy_url_hides_password(self) -> None:
        assert (
            mask_proxy_url("socks5h://alice:supersecret@127.0.0.1:1080")
            == "socks5h://alice:***@127.0.0.1:1080"
        )
        assert mask_proxy_url("http://127.0.0.1:7890") == "http://127.0.0.1:7890"
        assert mask_proxy_url(None) is None

    def test_is_local_url(self) -> None:
        assert is_local_url("http://127.0.0.1:8888/search")
        assert is_local_url("http://localhost:8081/v1/embeddings")
        assert not is_local_url("https://example.com")


class TestPersistenceListenersAndOfflineRules:
    def test_defaults_and_atomic_update(self, _isolated_home: Path) -> None:
        s0 = get_web_settings()
        assert s0.online_enabled is True
        assert s0.default_region == "in-en"
        assert s0.blocked_domains == []
        assert s0.proxy_url is None

        events = []
        register_settings_listener(
            lambda old, new: events.append((old.online_enabled, new.online_enabled))
        )

        s1 = update_web_settings(
            online_enabled=False,
            default_region="us-en",
            blocked_domains=["https://www.quora.com/foo", "pinterest.com"],
            proxy_url="socks5h://u:pw@127.0.0.1:1080",
        )
        assert s1.online_enabled is False
        assert s1.default_region == "us-en"
        assert s1.blocked_domains == ["quora.com", "pinterest.com"]
        assert s1.proxy_url == "socks5h://u:pw@127.0.0.1:1080"
        assert events == [(True, False)]

        # Re-submitting masked proxy preserves original credential
        s2 = update_web_settings(proxy_url=mask_proxy_url(s1.proxy_url))
        assert s2.proxy_url == "socks5h://u:pw@127.0.0.1:1080"

        # Persisted on disk
        raw = json.loads(
            (_isolated_home / "web_settings.json").read_text(encoding="utf-8")
        )
        assert raw["default_region"] == "us-en"

    def test_invalid_region_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Unknown region"):
            update_web_settings(default_region="mars-xx")

    def test_online_web_tools_include_browser_tools(self) -> None:
        for name in (
            "web_search",
            "web_fetch",
            "save_web_page",
            "browser_navigate",
            "browser_click",
            "browser_type",
            "browser_screenshot",
            "browser_extract",
            "browser_axtree",
        ):
            assert name in ONLINE_WEB_TOOLS

    def test_per_agent_offline_only_and_global_override(
        self, _isolated_home: Path
    ) -> None:
        db_path = _isolated_home / "agents.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute(
            "CREATE TABLE managed_agents (id TEXT PRIMARY KEY, config_json TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO managed_agents (id, config_json) VALUES (?, ?)",
            ("agent-offline", json.dumps({"offline_only": True})),
        )
        conn.execute(
            "INSERT INTO managed_agents (id, config_json) VALUES (?, ?)",
            ("agent-online", json.dumps({"offline_only": False})),
        )
        conn.commit()
        conn.close()
        invalidate_agent_offline_cache()

        assert is_web_access_enabled("agent-online") is True
        assert is_web_access_enabled("agent-offline") is False
        assert should_hide_tool("web_search", agent_id="agent-offline") is True
        assert should_hide_tool("browser_navigate", agent_id="agent-offline") is True
        assert should_hide_tool("calculator", agent_id="agent-offline") is False

        # Global offline overrides online agents too
        update_web_settings(online_enabled=False)
        assert is_web_access_enabled("agent-online") is False
        assert should_hide_tool("web_fetch", agent_id="agent-online") is True
