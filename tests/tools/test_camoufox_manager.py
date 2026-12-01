"""Tests for unified CamoufoxManager lifecycle, fingerprint invalidation, SSRF route guard, and offline guards."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from openjarvis.tools.browser import (
    BrowserClickTool,
    BrowserExtractTool,
    BrowserNavigateTool,
    BrowserScreenshotTool,
    BrowserTypeTool,
    CamoufoxManager,
    detect_camoufox_headless,
)
from openjarvis.tools.browser_axtree import BrowserAXTreeTool
from openjarvis.tools.web_settings import (
    reset_web_settings_cache,
    update_web_settings,
)


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("OPENJARVIS_HOME", str(tmp_path))
    reset_web_settings_cache()
    yield tmp_path
    reset_web_settings_cache()


class _FakeRoute:
    def __init__(self, url: str, resource_type: str = "document") -> None:
        self.request = SimpleNamespace(url=url, resource_type=resource_type)
        self.aborted = False
        self.continued = False

    async def abort(self, _reason: str = "") -> None:
        self.aborted = True

    async def continue_(self) -> None:
        self.continued = True


class _FakePage:
    def __init__(
        self,
        html: str = "<html><body>Rendered</body></html>",
        final_url: str = "https://1.1.1.1/page",
    ) -> None:
        self._html = html
        self.url = final_url
        self.route_handler = None

    async def route(self, _pattern: str, handler) -> None:
        self.route_handler = handler

    async def goto(self, url: str, **_kwargs):
        self.url = url
        return SimpleNamespace(status=200)

    async def wait_for_load_state(self, *_args, **_kwargs) -> None:
        return None

    async def content(self) -> str:
        return self._html


class _FakeContext:
    def __init__(self, page: _FakePage) -> None:
        self._page = page
        self.closed = False

    async def new_page(self) -> _FakePage:
        return self._page

    async def close(self) -> None:
        self.closed = True


class _FakeBrowser:
    def __init__(self, page: _FakePage, *, fail_first_context: bool = False) -> None:
        self._page = page
        self._connected = True
        self._fail_first_context = fail_first_context
        self.closed = False

    def is_connected(self) -> bool:
        return self._connected

    async def new_context(self) -> _FakeContext:
        if self._fail_first_context:
            self._fail_first_context = False
            raise RuntimeError("Target page, context or browser has been closed")
        return _FakeContext(self._page)

    async def close(self) -> None:
        self._connected = False
        self.closed = True


class TestCamoufoxHeadlessAutoDetect:
    def test_virtual_when_xvfb_and_setpriv_present_on_linux(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("openjarvis.tools.browser.sys.platform", "linux")
        monkeypatch.setattr(
            "openjarvis.tools.browser.shutil.which", lambda cmd: f"/usr/bin/{cmd}"
        )
        assert detect_camoufox_headless() == "virtual"

    def test_headless_true_when_xvfb_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("openjarvis.tools.browser.sys.platform", "linux")
        monkeypatch.setattr(
            "openjarvis.tools.browser.shutil.which",
            lambda cmd: "/usr/bin/setpriv" if cmd == "setpriv" else None,
        )
        assert detect_camoufox_headless() is True


class TestCamoufoxManagerLifecycle:
    @pytest.mark.asyncio
    async def test_route_guard_blocks_ssrf_and_heavy_assets_and_blocked_domains(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        page = _FakePage()
        browser = _FakeBrowser(page)
        mgr = CamoufoxManager(max_concurrency=2, idle_timeout_seconds=0)

        async def _fake_launch(_settings):
            mgr._browser = browser
            mgr._fingerprint = (None, "en-IN")
            return browser

        monkeypatch.setattr(mgr, "_launch_locked", _fake_launch)

        html, final_url, status = await mgr.fetch_rendered_html(
            "https://1.1.1.1/app",
            blocked_domains=["pinterest.com"],
        )
        assert "Rendered" in html
        assert status == 200
        assert final_url == "https://1.1.1.1/app"
        assert page.route_handler is not None

        # Verify SSRF private IP is aborted
        r_private = _FakeRoute("http://127.0.0.1:8080/secret")
        await page.route_handler(r_private)
        assert r_private.aborted and not r_private.continued

        # Verify metadata IP is aborted
        r_meta = _FakeRoute("http://169.254.169.254/latest/meta-data")
        await page.route_handler(r_meta)
        assert r_meta.aborted

        # Verify non-HTTP scheme is aborted
        r_file = _FakeRoute("file:///etc/passwd")
        await page.route_handler(r_file)
        assert r_file.aborted

        # Verify heavy asset is aborted
        r_font = _FakeRoute("https://1.1.1.1/font.woff2", resource_type="font")
        await page.route_handler(r_font)
        assert r_font.aborted

        # Verify blocked domain is aborted
        r_blocked = _FakeRoute("https://sub.pinterest.com/pin/1")
        await page.route_handler(r_blocked)
        assert r_blocked.aborted

        # Verify clean public IP continues
        r_ok = _FakeRoute("https://1.1.1.1/api/data")
        await page.route_handler(r_ok)
        assert r_ok.continued and not r_ok.aborted

        await mgr.close()

    @pytest.mark.asyncio
    async def test_fingerprint_invalidation_and_idle_shutdown_and_crash_recovery(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        launches = []

        async def _fake_launch(settings):
            page = _FakePage()
            fail_first = len(launches) == 1
            b = _FakeBrowser(page, fail_first_context=fail_first)
            launches.append((settings.proxy_url, settings.default_region, b))
            mgr._browser = b
            mgr._fingerprint = (
                settings.proxy_url,
                "en-US" if settings.default_region == "us-en" else "en-IN",
            )
            mgr._stale = False
            return b

        mgr = CamoufoxManager(max_concurrency=2, idle_timeout_seconds=0.05)
        monkeypatch.setattr(mgr, "_launch_locked", _fake_launch)

        # First fetch launches browser #1
        await mgr.fetch_rendered_html("https://1.1.1.1/1")
        assert len(launches) == 1

        # Changing region invalidates fingerprint -> closes #1, launches #2 (which crashes once -> recovers with #3)
        update_web_settings(default_region="us-en")
        await mgr.fetch_rendered_html("https://1.1.1.1/2")
        assert launches[0][2].closed is True
        assert len(launches) == 3

        # Idle timer closes browser #3 after 0.05s
        await asyncio.sleep(0.12)
        assert launches[2][2].closed is True
        assert mgr._browser is None


class TestOfflineGuardsOnAllBrowserTools:
    def test_all_browser_tools_block_when_offline(self) -> None:
        update_web_settings(online_enabled=False)
        for tool, kwargs in (
            (BrowserNavigateTool(), {"url": "https://example.com"}),
            (BrowserClickTool(), {"selector": "button"}),
            (BrowserTypeTool(), {"selector": "input", "text": "hi"}),
            (BrowserScreenshotTool(), {}),
            (BrowserExtractTool(), {}),
            (BrowserAXTreeTool(), {}),
        ):
            res = tool.execute(**kwargs)
            assert res.success is False
            assert res.metadata.get("error") == "offline_mode"
