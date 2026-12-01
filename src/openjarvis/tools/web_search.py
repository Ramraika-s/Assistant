"""100% Free, SSRF-safe, Model-Agnostic Web Search Tool.

Strictly free search waterfall:
  1. Primary: Local SearXNG Docker instance (``SEARXNG_URL``, default
     ``http://127.0.0.1:8888``) — NEVER routed through outbound proxy.
  2. Silent fallback: ``ddgs`` (run via ``asyncio.to_thread`` with outbound
     proxy and 1 retry on ``DDGSException`` / empty result).

Keyless You.com and paid engines are removed from the default waterfall.
URL fetching is separated into the dedicated ``web_fetch`` tool.
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._async_runtime import get_execution_context, run_async
from openjarvis.tools._stubs import BaseTool, ToolSpec
from openjarvis.tools._web_security import wrap_untrusted_web_content
from openjarvis.tools.web_cache import (
    build_search_cache_key,
    canonicalize_url,
    get_web_cache,
)
from openjarvis.tools.web_fetch import fetch_url_async
from openjarvis.tools.web_settings import (
    REGION_PRESETS,
    find_blocked_domain,
    get_region_preset,
    get_web_settings,
    host_matches_domain,
    is_local_url,
    is_web_access_enabled,
    normalize_domain_list,
)

logger = logging.getLogger(__name__)

DEFAULT_SEARXNG_URL = "http://127.0.0.1:8888"
SEARXNG_URL_ENV = "SEARXNG_URL"

_BARE_URL_RE = re.compile(r"^https?://\S+$", re.IGNORECASE)
_SEARXNG_CATEGORY_MAP: Dict[str, str] = {
    "general": "general",
    "news": "news",
    "code": "it",
    "science": "science",
}
_DDGS_TIMELIMIT_MAP: Dict[str, str] = {
    "day": "d",
    "week": "w",
    "month": "m",
    "year": "y",
}
_FILETYPE_EXTS = frozenset({"pdf", "md", "doc"})


def get_searxng_url() -> str:
    return (os.environ.get(SEARXNG_URL_ENV) or DEFAULT_SEARXNG_URL).strip().rstrip("/")


# ---------------------------------------------------------------------------
# SearXNG Circuit Breaker (shared with GET /api/web/status)
# ---------------------------------------------------------------------------


class SearxngCircuitBreaker:
    """Opens for ``cooldown_seconds`` after ``failure_threshold`` consecutive failures."""

    def __init__(
        self, *, failure_threshold: int = 2, cooldown_seconds: float = 30.0
    ) -> None:
        self._threshold = int(failure_threshold)
        self._cooldown = float(cooldown_seconds)
        self._lock = threading.Lock()
        self._consecutive_failures = 0
        self._open_until: float = 0.0
        self._last_failure_reason: Optional[str] = None

    def is_open(self) -> bool:
        with self._lock:
            if self._open_until <= 0.0:
                return False
            if time.monotonic() >= self._open_until:
                # Cooldown elapsed -> allow a half-open probe
                self._open_until = 0.0
                return False
            return True

    def record_success(self) -> None:
        with self._lock:
            self._consecutive_failures = 0
            self._open_until = 0.0
            self._last_failure_reason = None

    def record_failure(self, reason: str) -> None:
        with self._lock:
            self._consecutive_failures += 1
            self._last_failure_reason = reason
            if self._consecutive_failures >= self._threshold:
                self._open_until = time.monotonic() + self._cooldown

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            is_open = self._open_until > now
            return {
                "is_open": is_open,
                "consecutive_failures": self._consecutive_failures,
                "cooldown_remaining_s": max(0.0, self._open_until - now)
                if is_open
                else 0.0,
                "last_failure_reason": self._last_failure_reason,
            }

    def reset(self) -> None:
        with self._lock:
            self._consecutive_failures = 0
            self._open_until = 0.0
            self._last_failure_reason = None


if "_SEARXNG_BREAKER" not in globals():
    _SEARXNG_BREAKER = SearxngCircuitBreaker()


def get_searxng_circuit_breaker() -> SearxngCircuitBreaker:
    """Return the shared SearXNG circuit breaker instance."""
    return _SEARXNG_BREAKER


# ---------------------------------------------------------------------------
# Smart Region, Query Operators & Post-Filtering
# ---------------------------------------------------------------------------


def resolve_smart_region(
    *,
    requested_region: Optional[str],
    category: str,
    default_region: str,
) -> str:
    """Smart India-to-Global region rule.

    - Valid explicit caller ``region`` wins.
    - Else ``category in ("code", "science")`` auto-widens to ``"global"``.
    - Else uses ``default_region`` (default ``"in-en"``).
    """
    if requested_region:
        key = requested_region.strip().lower()
        if key in REGION_PRESETS:
            return key
    if (category or "general").strip().lower() in ("code", "science"):
        return "global"
    return default_region if default_region in REGION_PRESETS else "in-en"


def build_effective_query(
    query: str,
    *,
    include_domains: List[str],
    exclude_domains: List[str],
    filetype: Optional[str],
) -> str:
    """Append ``site:``, ``-site:``, and ``filetype:`` operators only when absent."""
    parts = [query.strip()]
    low = query.lower()

    if include_domains and "site:" not in low:
        if len(include_domains) == 1:
            parts.append(f"site:{include_domains[0]}")
        else:
            joined = " OR ".join(f"site:{d}" for d in include_domains)
            parts.append(f"({joined})")

    for dom in exclude_domains:
        token = f"-site:{dom}"
        if token not in low:
            parts.append(token)

    if filetype and filetype in _FILETYPE_EXTS and "filetype:" not in low:
        parts.append(f"filetype:{filetype}")

    return " ".join(p for p in parts if p)


def _matches_filetype(url: str, filetype: str) -> bool:
    path = (urlparse(url).path or "").lower()
    if filetype == "pdf":
        return path.endswith(".pdf") or "/pdf/" in path
    if filetype == "md":
        return path.endswith(".md") or path.endswith(".markdown")
    if filetype == "doc":
        return path.endswith(".doc") or path.endswith(".docx")
    return True


def _post_filter_and_dedupe(
    items: List[Dict[str, Any]],
    *,
    include_domains: List[str],
    exclude_domains: List[str],
    filetype: Optional[str],
    max_results: int,
) -> List[Dict[str, Any]]:
    """Filter by include/exclude domains (with subdomains), filetype, and canonical URL dedupe."""
    out: List[Dict[str, Any]] = []
    seen_canon: set[str] = set()
    for item in items:
        url = (item.get("url") or "").strip()
        if not url or not url.lower().startswith(("http://", "https://")):
            continue
        host = (urlparse(url).hostname or "").lower()
        if not host:
            continue
        if exclude_domains and any(
            host_matches_domain(host, d) for d in exclude_domains
        ):
            continue
        if include_domains and not any(
            host_matches_domain(host, d) for d in include_domains
        ):
            continue
        if filetype and not _matches_filetype(url, filetype):
            continue
        canon = canonicalize_url(url)
        if canon in seen_canon:
            continue
        seen_canon.add(canon)
        item_copy = dict(item)
        item_copy["domain"] = host
        out.append(item_copy)
        if len(out) >= max_results:
            break
    return out


def _parse_iso_dt(raw: Any) -> Optional[datetime]:
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _filter_week_results(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Boost/filter SearXNG ``month`` results to items published within the last 7 days.

    Keeps undated items only when fewer than 3 dated items match within 7 days.
    """
    cutoff = datetime.now(timezone.utc) - timedelta(days=7)
    recent_dated: list[Dict[str, Any]] = []
    undated: list[Dict[str, Any]] = []
    for item in items:
        dt = _parse_iso_dt(item.get("published_date"))
        if dt is None:
            undated.append(item)
        elif dt >= cutoff:
            recent_dated.append(item)
    if len(recent_dated) >= 3:
        return recent_dated
    return recent_dated + undated


# ---------------------------------------------------------------------------
# Search Backends: Primary (SearXNG) & Silent Fallback (ddgs)
# ---------------------------------------------------------------------------


async def _search_searxng(
    effective_query: str,
    *,
    category: str,
    time_range: Optional[str],
    region_key: str,
    page: int,
) -> List[Dict[str, Any]]:
    base_url = get_searxng_url()
    preset = get_region_preset(region_key)
    sx_cat = _SEARXNG_CATEGORY_MAP.get(category, "general")
    params: Dict[str, Any] = {
        "q": effective_query,
        "format": "json",
        "categories": sx_cat,
        "language": preset["searxng_language"],
        "pageno": page,
    }
    if time_range == "week":
        params["time_range"] = "month"
    elif time_range in ("day", "month", "year"):
        params["time_range"] = time_range

    # CRITICAL PROXY RULE: Never pass external proxy to local SearXNG!
    client_kwargs: Dict[str, Any] = {
        "timeout": 6.0,
        "trust_env": False,
    }
    if not is_local_url(base_url):
        proxy = get_web_settings().proxy_url
        if proxy:
            client_kwargs["proxy"] = proxy

    async with httpx.AsyncClient(**client_kwargs) as client:
        resp = await client.get(f"{base_url}/search", params=params)
        if resp.status_code == 403:
            raise RuntimeError(
                "SearXNG returned HTTP 403 (ensure search.formats includes 'json' in settings.yml)"
            )
        if resp.status_code >= 500:
            raise RuntimeError(f"SearXNG server error HTTP {resp.status_code}")
        resp.raise_for_status()
        payload = resp.json()

    raw_results = payload.get("results") or []
    normalized: List[Dict[str, Any]] = []
    for r in raw_results:
        if not isinstance(r, dict):
            continue
        normalized.append(
            {
                "title": (r.get("title") or "Untitled").strip(),
                "url": (r.get("url") or "").strip(),
                "snippet": (r.get("content") or r.get("snippet") or "").strip(),
                "published_date": r.get("publishedDate") or r.get("pubdate") or "",
                "engine": r.get("engine") or "searxng",
            }
        )

    if time_range == "week":
        normalized = _filter_week_results(normalized)
    return normalized


def _run_ddgs_sync(
    effective_query: str,
    *,
    category: str,
    time_range: Optional[str],
    ddgs_region: str,
    max_results: int,
    proxy_url: Optional[str],
    backend: str = "auto",
) -> List[Dict[str, Any]]:
    """Module-level synchronous ``ddgs`` wrapper (clean mock target for unit tests)."""
    from ddgs import DDGS

    timelimit = _DDGS_TIMELIMIT_MAP.get(time_range or "", None)
    ddgs = DDGS(proxy=proxy_url, timeout=10)
    if category == "news":
        raw = list(
            ddgs.news(
                effective_query,
                region=ddgs_region,
                timelimit=timelimit,
                max_results=max_results,
            )
        )
        return [
            {
                "title": (r.get("title") or "Untitled").strip(),
                "url": (r.get("url") or "").strip(),
                "snippet": (r.get("body") or "").strip(),
                "published_date": r.get("date") or "",
                "source": r.get("source") or "",
                "engine": "ddgs",
            }
            for r in raw
            if isinstance(r, dict)
        ]

    raw = list(
        ddgs.text(
            effective_query,
            region=ddgs_region,
            timelimit=timelimit,
            max_results=max_results,
            backend=backend,
        )
    )
    return [
        {
            "title": (r.get("title") or "Untitled").strip(),
            "url": (r.get("href") or r.get("url") or "").strip(),
            "snippet": (r.get("body") or r.get("snippet") or "").strip(),
            "published_date": "",
            "engine": "ddgs",
        }
        for r in raw
        if isinstance(r, dict)
    ]


async def _search_ddgs_with_retry(
    effective_query: str,
    *,
    category: str,
    time_range: Optional[str],
    region_key: str,
    max_results: int,
    proxy_url: Optional[str],
) -> List[Dict[str, Any]]:
    try:
        from ddgs.exceptions import DDGSException
    except ImportError:
        DDGSException = Exception  # type: ignore[misc,assignment]

    ddgs_region = get_region_preset(region_key)["ddgs_region"]
    fetch_count = max(max_results * 2, 10)

    try:
        first = await asyncio.to_thread(
            _run_ddgs_sync,
            effective_query,
            category=category,
            time_range=time_range,
            ddgs_region=ddgs_region,
            max_results=fetch_count,
            proxy_url=proxy_url,
            backend="auto",
        )
        if first:
            return first
    except DDGSException as exc:
        logger.debug(
            "ddgs primary attempt failed (%s); retrying with fallback backends", exc
        )
    except Exception as exc:
        logger.debug(
            "ddgs primary attempt error (%s); retrying with fallback backends", exc
        )

    # 1 retry with 0.5-1.0s jitter and explicit backend list
    await asyncio.sleep(random.uniform(0.5, 1.0))
    try:
        return await asyncio.to_thread(
            _run_ddgs_sync,
            effective_query,
            category=category,
            time_range=time_range,
            ddgs_region=ddgs_region,
            max_results=fetch_count,
            proxy_url=proxy_url,
            backend="bing,brave,yahoo",
        )
    except DDGSException as exc:
        logger.warning("ddgs retry failed: %s", exc)
        return []
    except Exception as exc:
        logger.warning("ddgs retry error: %s", exc)
        return []


# ---------------------------------------------------------------------------
# Main async search orchestration
# ---------------------------------------------------------------------------


async def search_web_async(
    query: str,
    *,
    category: str = "general",
    time_range: Optional[str] = None,
    region: Optional[str] = None,
    include_domains: Optional[List[str]] = None,
    exclude_domains: Optional[List[str]] = None,
    filetype: Optional[str] = None,
    max_results: int = 8,
    page: int = 1,
    fetch_top_n: int = 0,
    refresh: bool = False,
    agent_id: Optional[str] = None,
) -> ToolResult:
    """Execute a free, SSRF-safe web search with SearXNG primary -> ddgs fallback."""
    effective_agent = (
        agent_id if agent_id is not None else get_execution_context().agent_id
    )
    if not is_web_access_enabled(agent_id=effective_agent):
        return ToolResult(
            tool_name="web_search",
            content=(
                "Web access is disabled because OpenJarvis (or this agent) "
                "is currently in Offline mode."
            ),
            success=False,
            metadata={"error": "offline_mode"},
        )

    raw_query = (query or "").strip()
    if not raw_query:
        return ToolResult(
            tool_name="web_search",
            content="No query provided.",
            success=False,
            metadata={"error": "empty_query"},
        )

    # Bare URL guard: ONLY when the entire query is a single http(s) URL
    if _BARE_URL_RE.match(raw_query):
        return ToolResult(
            tool_name="web_search",
            content=(
                f"'{raw_query}' is a direct URL. Use web_fetch(url=\"{raw_query}\") "
                "to read its contents instead of web_search."
            ),
            success=False,
            metadata={"hint": "use_web_fetch", "url": raw_query},
        )

    cat = (category or "general").strip().lower()
    if cat not in _SEARXNG_CATEGORY_MAP:
        cat = "general"

    tr = (time_range or "").strip().lower() or None
    if tr not in (None, "day", "week", "month", "year"):
        tr = None

    ft = (filetype or "").strip().lower() or None
    if ft not in _FILETYPE_EXTS:
        ft = None

    clamped_max = max(1, min(15, int(max_results or 8)))
    clamped_page = max(1, min(5, int(page or 1)))
    clamped_fetch_n = max(0, min(3, int(fetch_top_n or 0)))

    settings = get_web_settings()
    resolved_region = resolve_smart_region(
        requested_region=region,
        category=cat,
        default_region=settings.default_region,
    )

    clean_include = normalize_domain_list(include_domains)
    merged_exclude = normalize_domain_list(
        list(exclude_domains or []) + list(settings.blocked_domains)
    )

    cache_key = build_search_cache_key(
        query=raw_query,
        category=cat,
        time_range=tr,
        region=resolved_region,
        include_domains=clean_include,
        exclude_domains=merged_exclude,
        filetype=ft,
        page=clamped_page,
        max_results=clamped_max,
    )

    cache = get_web_cache()
    results: List[Dict[str, Any]] = []
    engine_used = "searxng"
    fallback_reason: Optional[str] = None
    from_cache = False

    if not refresh:
        cached = await cache.get_search(cache_key)
        if cached and cached.get("results"):
            results = list(cached["results"])
            engine_used = str(cached.get("engine") or "cache")
            from_cache = True

    if not from_cache:
        effective_query = build_effective_query(
            raw_query,
            include_domains=clean_include,
            exclude_domains=merged_exclude,
            filetype=ft,
        )

        breaker = get_searxng_circuit_breaker()
        sx_results: List[Dict[str, Any]] = []
        need_ddgs = False

        if breaker.is_open():
            need_ddgs = True
            fallback_reason = (
                breaker.snapshot().get("last_failure_reason") or "circuit_open"
            )
        else:
            try:
                raw_sx = await _search_searxng(
                    effective_query,
                    category=cat,
                    time_range=tr,
                    region_key=resolved_region,
                    page=clamped_page,
                )
                breaker.record_success()
                sx_results = _post_filter_and_dedupe(
                    raw_sx,
                    include_domains=clean_include,
                    exclude_domains=merged_exclude,
                    filetype=ft,
                    max_results=clamped_max,
                )
                if clamped_page == 1 and len(sx_results) < 3:
                    need_ddgs = True
                    fallback_reason = f"searxng_low_results ({len(sx_results)})"
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                breaker.record_failure(reason)
                fallback_reason = reason
                need_ddgs = True
                logger.warning(
                    "SearXNG search failed (%s); falling back to ddgs", reason
                )

        if need_ddgs:
            ddgs_raw = await _search_ddgs_with_retry(
                effective_query,
                category=cat,
                time_range=tr,
                region_key=resolved_region,
                max_results=clamped_max,
                proxy_url=settings.proxy_url,
            )
            ddgs_filtered = _post_filter_and_dedupe(
                ddgs_raw,
                include_domains=clean_include,
                exclude_domains=merged_exclude,
                filetype=ft,
                max_results=clamped_max,
            )
            if sx_results:
                # Merge SearXNG hits first, then unique ddgs hits
                results = _post_filter_and_dedupe(
                    sx_results + ddgs_filtered,
                    include_domains=clean_include,
                    exclude_domains=merged_exclude,
                    filetype=ft,
                    max_results=clamped_max,
                )
                engine_used = "searxng+ddgs" if ddgs_filtered else "searxng"
            else:
                results = ddgs_filtered
                engine_used = "ddgs"
        else:
            results = sx_results
            engine_used = "searxng"

        # Never cache empty [] results
        if results:
            await cache.put_search(
                cache_key,
                {
                    "engine": engine_used,
                    "region": resolved_region,
                    "results": results,
                },
            )

    # Auto-read top N URLs concurrently (Tier 1 + Tier 2 ONLY: allow_browser=False)
    auto_reads: Dict[str, str] = {}
    if clamped_fetch_n > 0 and results:
        urls_to_read: list[str] = []
        for item in results:
            u = item.get("url", "")
            if u and not find_blocked_domain(u, merged_exclude):
                urls_to_read.append(u)
            if len(urls_to_read) >= clamped_fetch_n:
                break

        if urls_to_read:

            async def _read_one(target_u: str) -> Tuple[str, str]:
                res = await fetch_url_async(
                    target_u,
                    focus_query=raw_query,
                    detail="compact",
                    allow_browser=False,
                    agent_id=effective_agent,
                )
                return target_u, (res.content if res.success else "")

            try:
                gathered = await asyncio.wait_for(
                    asyncio.gather(
                        *(_read_one(u) for u in urls_to_read),
                        return_exceptions=True,
                    ),
                    timeout=15.0,
                )
                for entry in gathered:
                    if isinstance(entry, tuple) and entry[1]:
                        auto_reads[entry[0]] = entry[1]
            except asyncio.TimeoutError:
                logger.debug("web_search fetch_top_n hit 15s overall timeout budget")

    if not results:
        return ToolResult(
            tool_name="web_search",
            content="No results found.",
            success=True,
            metadata={
                "num_results": 0,
                "engine": engine_used,
                "region": resolved_region,
                "from_cache": from_cache,
                "fallback_reason": fallback_reason,
                "sources": [],
            },
        )

    formatted_parts: list[str] = []
    for idx, item in enumerate(results, start=1):
        lines = [
            f"### {idx}. {item['title']}",
            f"Source: {item['url']}",
        ]
        if item.get("published_date"):
            lines.append(f"Date: {item['published_date']}")
        if item.get("snippet"):
            lines.append(f"Summary: {item['snippet']}")
        if item["url"] in auto_reads:
            lines.append(f"\nExcerpt:\n{auto_reads[item['url']]}")
        formatted_parts.append("\n".join(lines))

    body = "\n\n---\n\n".join(formatted_parts)
    wrapped = wrap_untrusted_web_content(
        body,
        title=f"Search: {raw_query}",
        tier=engine_used,
        mode="search",
    )

    sources_meta = [
        {
            "title": item["title"],
            "url": item["url"],
            "domain": item.get("domain") or (urlparse(item["url"]).hostname or ""),
            "snippet": item.get("snippet", ""),
            "published_date": item.get("published_date", ""),
            "engine": item.get("engine", engine_used),
        }
        for item in results
    ]

    return ToolResult(
        tool_name="web_search",
        content=wrapped,
        success=True,
        metadata={
            "num_results": len(results),
            "engine": engine_used,
            "region": resolved_region,
            "from_cache": from_cache,
            "fallback_reason": fallback_reason,
            "sources": sources_meta,
        },
    )


# ---------------------------------------------------------------------------
# Registered BaseTool
# ---------------------------------------------------------------------------


@ToolRegistry.register("web_search")
class WebSearchTool(BaseTool):
    """Search the web via local SearXNG with silent ddgs fallback (100% free)."""

    tool_id = "web_search"
    is_local = False

    def __init__(self, max_results: int = 8, **_legacy_kwargs: Any) -> None:
        self._max_results = max(1, min(15, int(max_results)))

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="web_search",
            description=(
                "Search the web for current information, news, documentation, or papers. "
                "Uses local SearXNG with silent ddgs fallback (100% free). "
                "To read a specific URL, use web_fetch instead."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query keywords.",
                    },
                    "category": {
                        "type": "string",
                        "enum": ["general", "news", "code", "science"],
                        "description": "Search vertical (default: general).",
                    },
                    "time_range": {
                        "type": "string",
                        "enum": ["day", "week", "month", "year"],
                        "description": "Optional recency filter.",
                    },
                    "region": {
                        "type": "string",
                        "description": (
                            "Optional region preset (e.g. 'in-en', 'global', 'us-en'). "
                            "Auto-widens to 'global' for code/science if omitted."
                        ),
                    },
                    "include_domains": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Restrict results to these domains.",
                    },
                    "exclude_domains": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Exclude results from these domains.",
                    },
                    "filetype": {
                        "type": "string",
                        "enum": ["pdf", "md", "doc"],
                        "description": "Optional file extension filter.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum results to return (1..15, default 8).",
                    },
                    "page": {
                        "type": "integer",
                        "description": "Result page number (1..5, default 1).",
                    },
                    "fetch_top_n": {
                        "type": "integer",
                        "description": (
                            "Optional count (0..3) of top results to auto-fetch "
                            "compact excerpts for concurrently."
                        ),
                    },
                    "refresh": {
                        "type": "boolean",
                        "description": "Bypass local search cache when true.",
                    },
                },
                "required": ["query"],
            },
            category="search",
            timeout_seconds=35.0,
            required_capabilities=["network:fetch"],
            metadata={
                "engine": "searxng",
                "fallback": "ddgs",
                "free": True,
            },
        )

    def execute(self, **params: Any) -> ToolResult:
        return run_async(
            search_web_async(
                query=str(params.get("query") or ""),
                category=str(params.get("category") or "general"),
                time_range=params.get("time_range"),
                region=params.get("region"),
                include_domains=params.get("include_domains"),
                exclude_domains=params.get("exclude_domains"),
                filetype=params.get("filetype"),
                max_results=int(params.get("max_results") or self._max_results),
                page=int(params.get("page") or 1),
                fetch_top_n=int(params.get("fetch_top_n") or 0),
                refresh=bool(params.get("refresh", False)),
            ),
            timeout=35.0,
        )


__all__ = [
    "DEFAULT_SEARXNG_URL",
    "SEARXNG_URL_ENV",
    "SearxngCircuitBreaker",
    "WebSearchTool",
    "build_effective_query",
    "get_searxng_circuit_breaker",
    "get_searxng_url",
    "resolve_smart_region",
    "search_web_async",
]
