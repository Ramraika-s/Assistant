"""Browser automation tools & unified Camoufox manager for OpenJarvis.

Provides:
- ``CamoufoxManager``: async lazy singleton ``AsyncCamoufox`` pool for
  ``web_fetch`` Tier 3 (``Semaphore(2)``, 120s idle auto-shutdown, crash
  recovery, live settings fingerprint invalidation, Linux ``Xvfb``+``setpriv``
  auto-detect, and ``page.route`` SSRF + blocked-domain guard).
- ``_BrowserSession`` & the 5 interactive ``Browser*Tool`` classes (kept
  backwards-compatible for ``browser_axtree.py`` and existing callers, backed
  by ``Camoufox`` when installed with Playwright fallback and offline guards).
"""

from __future__ import annotations

import asyncio
import base64
import logging
import shutil
import sys
import threading
from pathlib import Path
from typing import Any, List, Optional, Tuple
from urllib.parse import urlparse

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.security.ssrf import check_ssrf
from openjarvis.tools._async_runtime import (
    get_execution_context,
    register_web_shutdown_hook,
    schedule_web_task,
)
from openjarvis.tools._paths import resolve_allowed_dirs
from openjarvis.tools._stubs import BaseTool, ToolSpec
from openjarvis.tools.web_settings import (
    WebSettings,
    find_blocked_domain,
    get_region_preset,
    get_web_settings,
    is_web_access_enabled,
    register_settings_listener,
)

logger = logging.getLogger(__name__)

_ABORTED_RESOURCE_TYPES = frozenset({"media", "font", "websocket"})
_ALLOWED_ROUTE_SCHEMES = frozenset({"http", "https"})


def detect_camoufox_headless() -> Any:
    """Choose ``"virtual"`` on Linux only when both ``Xvfb`` and ``setpriv`` exist."""
    if sys.platform == "linux" and shutil.which("Xvfb") and shutil.which("setpriv"):
        return "virtual"
    return True


def _browser_fingerprint(settings: Optional[WebSettings] = None) -> Tuple[Optional[str], str]:
    s = settings or get_web_settings()
    locale = get_region_preset(s.default_region)["browser_locale"]
    return (s.proxy_url, locale)


def _offline_browser_error(tool_name: str) -> Optional[ToolResult]:
    ctx = get_execution_context()
    if not is_web_access_enabled(agent_id=ctx.agent_id):
        return ToolResult(
            tool_name=tool_name,
            content=(
                "Browser access is disabled because OpenJarvis (or this agent) "
                "is currently in Offline mode."
            ),
            success=False,
            metadata={"error": "offline_mode"},
        )
    return None


class CamoufoxManager:
    """Async lazy singleton Camoufox manager for Tier 3 ``web_fetch``."""

    def __init__(
        self,
        *,
        max_concurrency: int = 2,
        idle_timeout_seconds: float = 120.0,
    ) -> None:
        self._max_concurrency = max(1, int(max_concurrency))
        self._idle_timeout = float(idle_timeout_seconds)
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._lock: Optional[asyncio.Lock] = None
        self._semaphore: Optional[asyncio.Semaphore] = None
        self._cm: Any = None
        self._browser: Any = None
        self._fingerprint: Optional[Tuple[Optional[str], str]] = None
        self._stale: bool = False
        self._active_pages: int = 0
        self._idle_task: Optional[asyncio.Task[None]] = None

    def _ensure_primitives(self) -> tuple[asyncio.Lock, asyncio.Semaphore]:
        loop = asyncio.get_running_loop()
        if self._loop is not loop or self._lock is None or self._semaphore is None:
            self._loop = loop
            self._lock = asyncio.Lock()
            self._semaphore = asyncio.Semaphore(self._max_concurrency)
        return self._lock, self._semaphore

    def mark_stale(self) -> None:
        """Mark warm browser stale so next acquire recycles it cleanly."""
        self._stale = True

    def _cancel_idle_timer(self) -> None:
        if self._idle_task is not None and not self._idle_task.done():
            self._idle_task.cancel()
        self._idle_task = None

    def _schedule_idle_timer(self) -> None:
        self._cancel_idle_timer()
        if self._idle_timeout <= 0 or self._browser is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _idle_watch() -> None:
            try:
                await asyncio.sleep(self._idle_timeout)
                lock, _ = self._ensure_primitives()
                async with lock:
                    if self._active_pages == 0 and self._browser is not None:
                        logger.info(
                            "Shutting down idle Camoufox browser after %.0fs",
                            self._idle_timeout,
                        )
                        await self._close_locked()
            except asyncio.CancelledError:
                return
            except Exception:
                logger.debug("Camoufox idle shutdown failed", exc_info=True)

        self._idle_task = loop.create_task(_idle_watch())

    async def _close_locked(self) -> None:
        self._cancel_idle_timer()
        cm = self._cm
        browser = self._browser
        self._cm = None
        self._browser = None
        self._fingerprint = None
        self._stale = False
        if cm is not None:
            try:
                await cm.__aexit__(None, None, None)
            except Exception:
                logger.debug("AsyncCamoufox __aexit__ failed", exc_info=True)
        elif browser is not None:
            try:
                await browser.close()
            except Exception:
                logger.debug("Camoufox browser.close() failed", exc_info=True)

    async def close(self) -> None:
        """Close any running Camoufox browser instance immediately."""
        if self._lock is None:
            self._cm = None
            self._browser = None
            self._fingerprint = None
            self._stale = False
            return
        async with self._lock:
            await self._close_locked()

    async def _launch_locked(self, settings: WebSettings) -> Any:
        from camoufox.async_api import AsyncCamoufox

        fingerprint = _browser_fingerprint(settings)
        proxy_url, locale = fingerprint
        launch_kwargs: dict[str, Any] = {
            "headless": detect_camoufox_headless(),
            "block_images": True,
            "block_webrtc": True,
            "locale": locale,
            "geoip": bool(proxy_url),
        }
        if proxy_url:
            launch_kwargs["proxy"] = {"server": proxy_url}

        cm = AsyncCamoufox(**launch_kwargs)
        browser = await cm.__aenter__()
        self._cm = cm
        self._browser = browser
        self._fingerprint = fingerprint
        self._stale = False
        return browser

    async def _acquire_browser(self, settings: WebSettings) -> Any:
        lock, _ = self._ensure_primitives()
        desired_fp = _browser_fingerprint(settings)
        async with lock:
            self._cancel_idle_timer()
            if self._browser is not None:
                is_connected = True
                conn_fn = getattr(self._browser, "is_connected", None)
                if callable(conn_fn):
                    try:
                        is_connected = bool(conn_fn())
                    except Exception:
                        is_connected = False
                need_recycle = (
                    not is_connected
                    or self._stale
                    or self._fingerprint != desired_fp
                )
                if need_recycle and self._active_pages == 0:
                    await self._close_locked()
            if self._browser is None:
                await self._launch_locked(settings)
            self._active_pages += 1
            return self._browser

    async def _release_browser(self, *, crashed: bool = False) -> None:
        lock, _ = self._ensure_primitives()
        async with lock:
            self._active_pages = max(0, self._active_pages - 1)
            if crashed and self._active_pages == 0:
                await self._close_locked()
            elif self._active_pages == 0:
                if self._stale:
                    await self._close_locked()
                else:
                    self._schedule_idle_timer()

    async def fetch_rendered_html(
        self,
        url: str,
        *,
        timeout: float = 20.0,
        blocked_domains: Optional[List[str]] = None,
    ) -> tuple[str, str, int]:
        """Render *url* in an isolated Camoufox context and return ``(html, final_url, status)``.

        Enforces ``check_ssrf()`` and *blocked_domains* on the target URL and on
        every subrequest/redirect via ``page.route("**/*", ...)``.
        """
        _, sem = self._ensure_primitives()
        settings = get_web_settings()
        effective_blocked = (
            list(blocked_domains)
            if blocked_domains is not None
            else list(settings.blocked_domains)
        )

        async with sem:
            last_exc: Optional[Exception] = None
            for attempt in range(2):
                browser = await self._acquire_browser(settings)
                crashed = False
                context = None
                try:
                    context = await browser.new_context()
                    page = await context.new_page()

                    async def _route_guard(route: Any) -> None:
                        req = route.request
                        req_url = str(getattr(req, "url", "") or "")
                        res_type = str(getattr(req, "resource_type", "") or "").lower()
                        if res_type in _ABORTED_RESOURCE_TYPES:
                            await route.abort("blockedbyclient")
                            return
                        parsed = urlparse(req_url)
                        scheme = (parsed.scheme or "").lower()
                        if scheme not in _ALLOWED_ROUTE_SCHEMES:
                            await route.abort("blockedbyclient")
                            return
                        if find_blocked_domain(req_url, effective_blocked):
                            await route.abort("blockedbyclient")
                            return
                        ssrf_err = check_ssrf(req_url)
                        if ssrf_err:
                            await route.abort("blockedbyclient")
                            return
                        await route.continue_()

                    await page.route("**/*", _route_guard)
                    resp = await asyncio.wait_for(
                        page.goto(url, wait_until="domcontentloaded", timeout=int(timeout * 1000)),
                        timeout=timeout,
                    )
                    try:
                        await asyncio.wait_for(
                            page.wait_for_load_state("networkidle", timeout=4000),
                            timeout=4.5,
                        )
                    except Exception:
                        pass
                    html = await asyncio.wait_for(page.content(), timeout=5.0)
                    final_url = str(getattr(page, "url", "") or url)
                    status = int(resp.status) if resp is not None and getattr(resp, "status", None) else 200
                    return html, final_url, status
                except Exception as exc:
                    last_exc = exc
                    msg = str(exc).lower()
                    if attempt == 0 and any(
                        tok in msg
                        for tok in ("closed", "disconnected", "crashed", "target page")
                    ):
                        crashed = True
                        continue
                    raise
                finally:
                    if context is not None:
                        try:
                            await context.close()
                        except Exception:
                            pass
                    await self._release_browser(crashed=crashed)
            assert last_exc is not None
            raise last_exc


if "_camoufox_manager" not in globals():
    _camoufox_manager = CamoufoxManager()
    register_web_shutdown_hook(_camoufox_manager.close)


def get_camoufox_manager() -> CamoufoxManager:
    """Return the process-wide ``CamoufoxManager`` singleton."""
    return _camoufox_manager


class _BrowserSession:
    """Manages a shared sync browser session (lazy init) for interactive tools.

    Backwards-compatible with ``browser_axtree.py`` and ``tests/tools/test_browser.py``.
    Prefers Camoufox sync API when installed, falling back to Playwright Chromium.
    """

    def __init__(self) -> None:
        self._playwright: Any = None
        self._browser: Any = None
        self._page: Any = None
        self._cm: Any = None
        self._fingerprint: Optional[Tuple[Optional[str], str]] = None
        self._lock = threading.Lock()

    def _ensure_browser(self) -> None:
        if self._page is not None:
            return
        settings = get_web_settings()
        fingerprint = _browser_fingerprint(settings)
        proxy_url, locale = fingerprint

        # Try Camoufox sync API first
        try:
            from camoufox.sync_api import Camoufox

            launch_kwargs: dict[str, Any] = {
                "headless": detect_camoufox_headless(),
                "block_images": True,
                "block_webrtc": True,
                "locale": locale,
                "geoip": bool(proxy_url),
            }
            if proxy_url:
                launch_kwargs["proxy"] = {"server": proxy_url}
            self._cm = Camoufox(**launch_kwargs)
            self._browser = self._cm.__enter__()
            self._page = self._browser.new_page()
            self._fingerprint = fingerprint
            self._attach_sync_ssrf_route(self._page, settings)
            return
        except ImportError:
            pass
        except Exception as exc:
            logger.debug("Camoufox sync launch failed; trying Playwright fallback: %s", exc)

        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            raise ImportError(
                "playwright not installed. Install with: uv sync --extra browser"
            )
        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(headless=True)
        self._page = self._browser.new_page()
        self._fingerprint = fingerprint
        self._attach_sync_ssrf_route(self._page, settings)

    @staticmethod
    def _attach_sync_ssrf_route(page: Any, settings: WebSettings) -> None:
        route_fn = getattr(page, "route", None)
        if not callable(route_fn):
            return

        def _sync_guard(route: Any) -> None:
            req = route.request
            req_url = str(getattr(req, "url", "") or "")
            parsed = urlparse(req_url)
            if (parsed.scheme or "").lower() not in _ALLOWED_ROUTE_SCHEMES:
                route.abort("blockedbyclient")
                return
            if find_blocked_domain(req_url, settings.blocked_domains):
                route.abort("blockedbyclient")
                return
            if check_ssrf(req_url):
                route.abort("blockedbyclient")
                return
            route.continue_()

        try:
            route_fn("**/*", _sync_guard)
        except Exception:
            pass

    @property
    def page(self):
        self._ensure_browser()
        return self._page

    def close(self) -> None:
        if self._cm is not None:
            try:
                self._cm.__exit__(None, None, None)
            except Exception:
                pass
        elif self._browser:
            try:
                self._browser.close()
            except Exception:
                pass
        if self._playwright:
            try:
                self._playwright.stop()
            except Exception:
                pass
        self._cm = None
        self._playwright = None
        self._browser = None
        self._page = None
        self._fingerprint = None


if "_session" not in globals():
    _session = _BrowserSession()


def _on_web_settings_changed(old: WebSettings, new: WebSettings) -> None:
    """React live when Global Offline, proxy_url, or default_region changes."""
    old_fp = _browser_fingerprint(old)
    new_fp = _browser_fingerprint(new)
    if not new.online_enabled:
        schedule_web_task(_camoufox_manager.close())
        _session.close()
    elif old_fp != new_fp:
        _camoufox_manager.mark_stale()
        _session.close()


if "_SETTINGS_LISTENER_REGISTERED" not in globals():
    _SETTINGS_LISTENER_REGISTERED = True
    register_settings_listener(_on_web_settings_changed)


# ---------------------------------------------------------------------------
# Tool 1: BrowserNavigateTool
# ---------------------------------------------------------------------------


@ToolRegistry.register("browser_navigate")
class BrowserNavigateTool(BaseTool):
    """Navigate to a URL in the browser."""

    tool_id = "browser_navigate"
    is_local = False

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="browser_navigate",
            description=(
                "Navigate to a URL in the browser."
                " Returns the page title and text content."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "URL to navigate to.",
                    },
                    "wait_for": {
                        "type": "string",
                        "description": (
                            "Wait condition: 'load', 'domcontentloaded',"
                            " or 'networkidle'. Default: 'load'."
                        ),
                    },
                },
                "required": ["url"],
            },
            category="browser",
            required_capabilities=["network:fetch"],
        )

    def execute(self, **params: Any) -> ToolResult:
        offline = _offline_browser_error("browser_navigate")
        if offline is not None:
            return offline
        url = params.get("url", "")
        if not url:
            return ToolResult(
                tool_name="browser_navigate",
                content="No URL provided.",
                success=False,
            )

        wait_for = params.get("wait_for", "load")
        if wait_for not in ("load", "domcontentloaded", "networkidle"):
            wait_for = "load"

        # SSRF check — never skipped. check_ssrf falls back to a pure-Python
        # implementation when the Rust backend is unavailable, so an
        # uncompiled extension must not silently disable SSRF protection.
        from openjarvis.security.ssrf import check_ssrf

        ssrf_error = check_ssrf(url)
        if ssrf_error:
            return ToolResult(
                tool_name="browser_navigate",
                content=f"SSRF blocked: {ssrf_error}",
                success=False,
            )

        try:
            page = _session.page
            response = page.goto(url, wait_until=wait_for)
            title = page.title()
            text_content = page.inner_text("body")
            if len(text_content) > 5000:
                text_content = text_content[:5000] + "\n\n[Content truncated]"

            status = response.status if response else None
            return ToolResult(
                tool_name="browser_navigate",
                content=f"Title: {title}\n\n{text_content}",
                success=True,
                metadata={"url": url, "title": title, "status": status},
            )
        except ImportError:
            return ToolResult(
                tool_name="browser_navigate",
                content=(
                    "playwright not installed. Install with: uv sync --extra browser"
                ),
                success=False,
            )
        except Exception as exc:
            return ToolResult(
                tool_name="browser_navigate",
                content=f"Navigation error: {exc}",
                success=False,
            )


# ---------------------------------------------------------------------------
# Tool 2: BrowserClickTool
# ---------------------------------------------------------------------------


@ToolRegistry.register("browser_click")
class BrowserClickTool(BaseTool):
    """Click an element on the page."""

    tool_id = "browser_click"
    is_local = False

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="browser_click",
            description=(
                "Click an element on the current page. Pass the text you see"
                " on the element (button label, link title), a CSS selector,"
                " or a short description like 'first video result'."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "selector": {
                        "type": "string",
                        "description": (
                            "Visible text of the element, a CSS selector, or"
                            " a short description (e.g. 'first video result')."
                        ),
                    },
                    "by_text": {
                        "type": "boolean",
                        "description": (
                            "If true, click by text content"
                            " instead of CSS selector. Default: false."
                        ),
                    },
                    "target": {
                        "type": "string",
                        "description": "Alias for selector.",
                    },
                    "text": {
                        "type": "string",
                        "description": "Alias for selector, for visible element text.",
                    },
                    "element": {
                        "type": "string",
                        "description": "Alias for selector.",
                    },
                    "query": {
                        "type": "string",
                        "description": "Alias for selector.",
                    },
                },
                # Require one accepted spelling without forcing callers to
                # use ``selector`` when an advertised alias is supplied.
                "anyOf": [
                    {"required": ["selector"]},
                    {"required": ["target"]},
                    {"required": ["text"]},
                    {"required": ["element"]},
                    {"required": ["query"]},
                ],
            },
            category="browser",
        )

    _ORDINALS = {"first": 0, "second": 1, "third": 2, "fourth": 3, "last": -1}

    # Filler words stripped from natural-language descriptions before
    # keyword matching ("the first video result" -> "video"). Derive the
    # ordinal entries from the supported mapping so adding one cannot leave it
    # behind as a literal role-name keyword.
    _DESC_STOPWORDS = frozenset(
        "the a an top main big red blue green"
        " result results item element link button option entry row".split()
    ) | frozenset(_ORDINALS)

    def execute(self, **params: Any) -> ToolResult:
        offline = _offline_browser_error("browser_click")
        if offline is not None:
            return offline
        # Models routinely name this param `target`, `text`, `element` or
        # `query` instead of `selector`; rejecting those costs the whole
        # workflow, so accept the common aliases.
        selector = str(
            params.get("selector")
            or params.get("target")
            or params.get("text")
            or params.get("element")
            or params.get("query")
            or ""
        ).strip()
        if not selector:
            return ToolResult(
                tool_name="browser_click",
                content=(
                    "No selector provided. Pass the visible text of the"
                    " element or a CSS selector."
                ),
                success=False,
            )

        by_text = params.get("by_text", False)

        try:
            page = _session.page
            strategy = self._resolve_and_click(page, selector, by_text)
            return ToolResult(
                tool_name="browser_click",
                content=f"Clicked element: {selector}",
                success=True,
                metadata={
                    "selector": selector,
                    "by_text": by_text,
                    "strategy": strategy,
                },
            )
        except ImportError:
            return ToolResult(
                tool_name="browser_click",
                content=(
                    "playwright not installed. Install with: uv sync --extra browser"
                ),
                success=False,
            )
        except Exception as exc:
            return ToolResult(
                tool_name="browser_click",
                content=f"Click error: {exc}",
                success=False,
            )

    def _resolve_and_click(self, page: Any, selector: str, by_text: bool) -> str:
        """Resolve *selector* through a strategy ladder and click it.

        LLMs pass anything from precise CSS to plain descriptions like
        "first video result". Strategies from most to least precise: CSS,
        exact text, fuzzy text, YouTube results video title, role-based
        keyword match. Existence is checked with ``count()`` (instant, no
        actionability wait) so bad strategies cost milliseconds; only a
        strategy that actually matched gets a real click timeout. Searches
        the main frame first, then child iframes (consent dialogs and ad
        overlays live there). Returns the name of the winning strategy;
        raises with a list of visible clickable elements when nothing
        matched, so the model can retry sensibly.
        """
        import re

        words = [w for w in re.split(r"\W+", selector.lower()) if w]
        ordinal = next((self._ORDINALS[w] for w in words if w in self._ORDINALS), None)

        def candidates(frame: Any) -> list:
            cands = []
            if not by_text:
                cands.append(("css", frame.locator(selector)))
            cands.append(("text-exact", frame.get_by_text(selector, exact=True)))
            cands.append(
                ("text-fuzzy", frame.get_by_text(re.compile(re.escape(selector), re.I)))
            )
            # YouTube search results: "first video result" must click a
            # video title, not the "Videos" filter chip — so this outranks
            # the generic role-based keyword match below.
            try:
                url = frame.url or ""
            except Exception:
                url = ""
            if "youtube." in url and ("video" in words or "result" in words):
                cands.append(("youtube-result", frame.locator("a#video-title")))
            keywords = [w for w in words if w not in self._DESC_STOPWORDS]
            if keywords:
                pat = re.compile(".*".join(re.escape(k) for k in keywords), re.I)
                for role in ("link", "button"):
                    cands.append((f"role-{role}", frame.get_by_role(role, name=pat)))
            return cands

        def actionable_matches(locator: Any) -> list[Any]:
            """Return click-ordered matches, excluding hidden or disabled ones."""
            count = locator.count()
            matches = []
            # A locator can match hidden mobile/desktop duplicates before the
            # visible control.  Build the actionable sequence first so an
            # ordinal such as "first" means the first element a user can
            # actually click, not the first raw DOM match.
            for index in range(count):
                match = locator.nth(index)
                try:
                    if not match.is_visible() or not match.is_enabled():
                        continue
                except Exception:
                    # The click remains the final Playwright actionability
                    # check, including stability and event-receivability.
                    pass
                matches.append(match)

            if ordinal is not None:
                index = len(matches) - 1 if ordinal == -1 else ordinal
                return [matches[index]] if 0 <= index < len(matches) else []
            return matches

        last_error: Exception | None = None
        for index, frame in enumerate(page.frames):
            for strategy, locator in candidates(frame):
                try:
                    matches = actionable_matches(locator)
                    if not matches:
                        continue
                except Exception:
                    continue  # e.g. selector isn't valid CSS — next rung
                for match in matches:
                    try:
                        match.click(timeout=8000 if index == 0 else 4000)
                        return strategy
                    except Exception as exc:
                        last_error = exc
                        continue

        hint = ""
        try:
            texts = page.evaluate(
                """(limit) => Array.from(
                    document.querySelectorAll('a, button, [role=button], [role=link]')
                ).map(e => (e.innerText || e.getAttribute('aria-label') || '').trim())
                 .filter(t => t && t.length < 80)
                 .filter((t, i, arr) => arr.indexOf(t) === i)
                 .slice(0, limit)""",
                15,
            )
            if texts:
                hint = " Visible clickable elements: " + "; ".join(texts)
        except Exception:
            pass
        detail = f" Last error: {last_error}" if last_error else ""
        raise RuntimeError(
            f"No element matched '{selector}' in the main page or its"
            f" {len(page.frames) - 1} iframe(s).{hint}{detail}"
        )


# ---------------------------------------------------------------------------
# Tool 3: BrowserTypeTool
# ---------------------------------------------------------------------------


@ToolRegistry.register("browser_type")
class BrowserTypeTool(BaseTool):
    """Type text into a form field."""

    tool_id = "browser_type"
    is_local = False

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="browser_type",
            description=(
                "Type text into a form field on the current page."
                " Can clear the field first or append to existing content."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "selector": {
                        "type": "string",
                        "description": "CSS selector of the input field.",
                    },
                    "text": {
                        "type": "string",
                        "description": "Text to type into the field.",
                    },
                    "clear": {
                        "type": "boolean",
                        "description": (
                            "If true, clear the field before typing. Default: true."
                        ),
                    },
                },
                "required": ["selector", "text"],
            },
            category="browser",
        )

    def execute(self, **params: Any) -> ToolResult:
        offline = _offline_browser_error("browser_type")
        if offline is not None:
            return offline
        selector = params.get("selector", "")
        text = params.get("text", "")

        if not selector:
            return ToolResult(
                tool_name="browser_type",
                content="No selector provided.",
                success=False,
            )
        if not text:
            return ToolResult(
                tool_name="browser_type",
                content="No text provided.",
                success=False,
            )

        clear = params.get("clear", True)

        try:
            page = _session.page
            if clear:
                page.fill(selector, text)
            else:
                page.type(selector, text)

            return ToolResult(
                tool_name="browser_type",
                content=f"Typed text into: {selector}",
                success=True,
                metadata={"selector": selector},
            )
        except ImportError:
            return ToolResult(
                tool_name="browser_type",
                content=(
                    "playwright not installed. Install with: uv sync --extra browser"
                ),
                success=False,
            )
        except Exception as exc:
            return ToolResult(
                tool_name="browser_type",
                content=f"Type error: {exc}",
                success=False,
            )


# ---------------------------------------------------------------------------
# Tool 4: BrowserScreenshotTool
# ---------------------------------------------------------------------------


@ToolRegistry.register("browser_screenshot")
class BrowserScreenshotTool(BaseTool):
    """Take a screenshot of the current page."""

    tool_id = "browser_screenshot"
    is_local = False

    def __init__(self, allowed_dirs: Optional[List[str]] = None) -> None:
        self._allowed_dirs = [
            Path(d).expanduser().resolve() for d in resolve_allowed_dirs(allowed_dirs)
        ]

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="browser_screenshot",
            description=(
                "Take a screenshot of the current browser page."
                " Returns the screenshot as base64-encoded data."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Optional file path to save the screenshot.",
                    },
                    "full_page": {
                        "type": "boolean",
                        "description": (
                            "If true, capture the full scrollable page. Default: false."
                        ),
                    },
                },
            },
            category="browser",
        )

    def execute(self, **params: Any) -> ToolResult:
        offline = _offline_browser_error("browser_screenshot")
        if offline is not None:
            return offline
        path = params.get("path")
        full_page = params.get("full_page", False)

        try:
            save_path = None
            if path:
                save_path = Path(path).expanduser()
                if not save_path.is_absolute() and self._allowed_dirs:
                    save_path = self._allowed_dirs[0] / save_path

                from openjarvis.security.file_policy import is_sensitive_file

                if is_sensitive_file(save_path):
                    return ToolResult(
                        tool_name="browser_screenshot",
                        content=f"Access denied: {path} is a sensitive file.",
                        success=False,
                    )

                save_path = save_path.resolve()

                if self._allowed_dirs and not any(
                    save_path == d or save_path.is_relative_to(d)
                    for d in self._allowed_dirs
                ):
                    return ToolResult(
                        tool_name="browser_screenshot",
                        content=(
                            f"Access denied: {path} is outside allowed directories."
                        ),
                        success=False,
                    )

                if is_sensitive_file(save_path):
                    return ToolResult(
                        tool_name="browser_screenshot",
                        content=f"Access denied: {path} is a sensitive file.",
                        success=False,
                    )

            page = _session.page
            screenshot_bytes = page.screenshot(full_page=full_page)
            if save_path is not None:
                save_path.parent.mkdir(parents=True, exist_ok=True)
                with save_path.open("wb") as f:
                    f.write(screenshot_bytes)

            b64_data = base64.b64encode(screenshot_bytes).decode("utf-8")

            description = "Screenshot taken"
            if full_page:
                description += " (full page)"
            if path:
                description += f", saved to {path}"

            return ToolResult(
                tool_name="browser_screenshot",
                content=description,
                success=True,
                metadata={"screenshot_base64": b64_data},
            )
        except ImportError:
            return ToolResult(
                tool_name="browser_screenshot",
                content=(
                    "playwright not installed. Install with: uv sync --extra browser"
                ),
                success=False,
            )
        except Exception as exc:
            return ToolResult(
                tool_name="browser_screenshot",
                content=f"Screenshot error: {exc}",
                success=False,
            )


# ---------------------------------------------------------------------------
# Tool 5: BrowserExtractTool
# ---------------------------------------------------------------------------


@ToolRegistry.register("browser_extract")
class BrowserExtractTool(BaseTool):
    """Extract content from the current page."""

    tool_id = "browser_extract"
    is_local = False

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="browser_extract",
            description=(
                "Extract content from the current browser page."
                " Supports extracting text, links, or tables."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "selector": {
                        "type": "string",
                        "description": (
                            "CSS selector to extract from. Default: 'body'."
                        ),
                    },
                    "extract_type": {
                        "type": "string",
                        "description": (
                            "Type of extraction: 'text', 'links',"
                            " or 'tables'. Default: 'text'."
                        ),
                    },
                },
            },
            category="browser",
        )

    def execute(self, **params: Any) -> ToolResult:
        offline = _offline_browser_error("browser_extract")
        if offline is not None:
            return offline
        selector = params.get("selector", "body")
        extract_type = params.get("extract_type", "text")

        if extract_type not in ("text", "links", "tables"):
            return ToolResult(
                tool_name="browser_extract",
                content=(
                    f"Invalid extract_type: '{extract_type}'."
                    " Must be 'text', 'links', or 'tables'."
                ),
                success=False,
            )

        try:
            page = _session.page

            if extract_type == "text":
                content = page.inner_text(selector)
                if len(content) > 10000:
                    content = content[:10000] + "\n\n[Content truncated]"
                return ToolResult(
                    tool_name="browser_extract",
                    content=content,
                    success=True,
                    metadata={"selector": selector, "extract_type": extract_type},
                )

            elif extract_type == "links":
                links = page.eval_on_selector_all(
                    f"{selector} a[href]",
                    """elements => elements.map(el => ({
                        href: el.href,
                        text: el.innerText.trim()
                    }))""",
                )
                lines = []
                for link in links:
                    text = link.get("text", "")
                    href = link.get("href", "")
                    lines.append(f"- [{text}]({href})")
                content = "\n".join(lines) if lines else "No links found."
                if len(content) > 10000:
                    content = content[:10000] + "\n\n[Content truncated]"
                return ToolResult(
                    tool_name="browser_extract",
                    content=content,
                    success=True,
                    metadata={
                        "selector": selector,
                        "extract_type": extract_type,
                        "num_links": len(links),
                    },
                )

            else:  # tables
                tables_text = page.eval_on_selector_all(
                    f"{selector} table",
                    """elements => elements.map(el => el.innerText)""",
                )
                if tables_text:
                    content = "\n\n---\n\n".join(tables_text)
                else:
                    content = "No tables found."
                if len(content) > 10000:
                    content = content[:10000] + "\n\n[Content truncated]"
                return ToolResult(
                    tool_name="browser_extract",
                    content=content,
                    success=True,
                    metadata={
                        "selector": selector,
                        "extract_type": extract_type,
                        "num_tables": len(tables_text),
                    },
                )

        except ImportError:
            return ToolResult(
                tool_name="browser_extract",
                content=(
                    "playwright not installed. Install with: uv sync --extra browser"
                ),
                success=False,
            )
        except Exception as exc:
            return ToolResult(
                tool_name="browser_extract",
                content=f"Extract error: {exc}",
                success=False,
            )


__all__ = [
    "BrowserNavigateTool",
    "BrowserClickTool",
    "BrowserTypeTool",
    "BrowserScreenshotTool",
    "BrowserExtractTool",
    "CamoufoxManager",
    "detect_camoufox_headless",
    "get_camoufox_manager",
]
