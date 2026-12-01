"""FastAPI Control Plane routes for Web & Internet Access (``/api/web/*``).

All routes live under ``/api/web`` and are automatically protected by
``AuthMiddleware`` when an API key is configured.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional

import httpx
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from openjarvis.tools.save_web_page import SaveWebPageError, save_web_page_to_kb
from openjarvis.tools.web_cache import get_web_cache
from openjarvis.tools.web_search import (
    get_searxng_circuit_breaker,
    get_searxng_url,
)
from openjarvis.tools.web_settings import (
    REGION_PRESETS,
    get_web_settings,
    invalidate_agent_offline_cache,
    is_local_url,
    mask_proxy_url,
    update_web_settings,
)

logger = logging.getLogger(__name__)

web_router = APIRouter(prefix="/api/web", tags=["web"])

# Cached /healthz probe for SearXNG (30s TTL)
_HEALTHZ_TTL_S = 30.0
_healthz_cache: Dict[str, Any] = {"ts": 0.0, "ok": False, "reason": None}


def reset_web_status_cache() -> None:
    """Clear the cached SearXNG /healthz probe (used by tests)."""
    _healthz_cache["ts"] = 0.0
    _healthz_cache["ok"] = False
    _healthz_cache["reason"] = None


class WebSettingsPatchRequest(BaseModel):
    online_enabled: Optional[bool] = None
    default_region: Optional[str] = None
    blocked_domains: Optional[List[str]] = None
    proxy_url: Optional[str] = Field(
        default=None,
        description="Optional outbound proxy URL (http, https, socks5, socks5h).",
    )
    clear_proxy: bool = False
    agent_offline_only: Optional[Dict[str, bool]] = None


class SaveToKBRequest(BaseModel):
    url: str
    title: Optional[str] = None
    tags: Optional[List[str]] = None


def _list_managed_agents(request: Request) -> List[Dict[str, Any]]:
    manager = getattr(request.app.state, "agent_manager", None)
    if manager is None:
        return []
    try:
        agents = manager.list_agents()
    except Exception:
        return []
    out: List[Dict[str, Any]] = []
    for ag in agents:
        cfg = ag.get("config") if isinstance(ag.get("config"), dict) else {}
        out.append(
            {
                "id": ag.get("id", ""),
                "name": ag.get("name", ""),
                "agent_type": ag.get("agent_type", ""),
                "offline_only": bool(cfg.get("offline_only", False)),
            }
        )
    return out


async def _build_settings_response(request: Request) -> Dict[str, Any]:
    settings = get_web_settings()
    cache_stats = await get_web_cache().get_stats()
    agents = await asyncio.to_thread(_list_managed_agents, request)
    return {
        "online_enabled": settings.online_enabled,
        "default_region": settings.default_region,
        "region_presets": [
            {"key": v["key"], "label": v["label"]} for v in REGION_PRESETS.values()
        ],
        "blocked_domains": list(settings.blocked_domains),
        "proxy_url": mask_proxy_url(settings.proxy_url),
        "proxy_configured": bool(settings.proxy_url),
        "agents": agents,
        "agent_offline_only": {a["id"]: a["offline_only"] for a in agents},
        "cache_stats": cache_stats,
    }


@web_router.get("/settings")
async def get_web_settings_route(request: Request) -> Dict[str, Any]:
    """Return global web settings, per-agent offline flags, and cache stats."""
    return await _build_settings_response(request)


@web_router.patch("/settings")
async def patch_web_settings_route(
    body: WebSettingsPatchRequest, request: Request
) -> Dict[str, Any]:
    """Live-update global web settings and/or per-agent ``offline_only`` flags."""
    fields_set = body.model_fields_set
    proxy_arg: Any = ...
    if body.clear_proxy:
        proxy_arg = None
    elif "proxy_url" in fields_set:
        proxy_arg = body.proxy_url

    try:
        update_web_settings(
            online_enabled=body.online_enabled
            if "online_enabled" in fields_set
            else None,
            default_region=body.default_region
            if "default_region" in fields_set
            else None,
            blocked_domains=body.blocked_domains
            if "blocked_domains" in fields_set
            else None,
            proxy_url=proxy_arg,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if body.agent_offline_only:
        manager = getattr(request.app.state, "agent_manager", None)
        if manager is not None:

            def _update_agents() -> None:
                for ag_id, offline_flag in (body.agent_offline_only or {}).items():
                    ag = manager.get_agent(ag_id)
                    if ag is None:
                        continue
                    cfg = dict(ag.get("config") or {})
                    cfg["offline_only"] = bool(offline_flag)
                    manager.update_agent(ag_id, config=cfg)
                    invalidate_agent_offline_cache(ag_id)

            await asyncio.to_thread(_update_agents)

    return await _build_settings_response(request)


async def _probe_searxng_healthz() -> tuple[bool, Optional[str]]:
    now = time.monotonic()
    if (now - float(_healthz_cache["ts"])) < _HEALTHZ_TTL_S:
        return bool(_healthz_cache["ok"]), _healthz_cache["reason"]

    base_url = get_searxng_url()
    client_kwargs: Dict[str, Any] = {"timeout": 2.5, "trust_env": False}
    if not is_local_url(base_url):
        proxy = get_web_settings().proxy_url
        if proxy:
            client_kwargs["proxy"] = proxy

    ok = False
    reason: Optional[str] = None
    try:
        async with httpx.AsyncClient(**client_kwargs) as client:
            resp = await client.get(f"{base_url}/healthz")
            if resp.status_code == 200:
                ok = True
            else:
                reason = f"SearXNG /healthz returned HTTP {resp.status_code}"
    except Exception as exc:
        reason = f"SearXNG unreachable ({type(exc).__name__})"

    _healthz_cache["ts"] = now
    _healthz_cache["ok"] = ok
    _healthz_cache["reason"] = reason
    return ok, reason


def _ddgs_installed() -> bool:
    try:
        import ddgs  # noqa: F401

        return True
    except ImportError:
        return False


@web_router.get("/status")
async def get_web_status_route() -> Dict[str, Any]:
    """Return live search engine status (zero network calls when Offline)."""
    settings = get_web_settings()
    if not settings.online_enabled:
        return {
            "state": "offline",
            "label": "Offline",
            "reason": None,
        }

    breaker = get_searxng_circuit_breaker().snapshot()
    if breaker["is_open"]:
        reason = breaker.get("last_failure_reason") or "SearXNG circuit breaker open"
        if _ddgs_installed():
            return {
                "state": "ddgs_fallback",
                "label": "Fallback: ddgs",
                "reason": reason,
            }
        return {
            "state": "unavailable",
            "label": "Search Unavailable",
            "reason": f"{reason}; ddgs package not installed",
        }

    ok, health_reason = await _probe_searxng_healthz()
    if ok:
        return {
            "state": "searxng_active",
            "label": "SearXNG Active",
            "reason": None,
        }

    if _ddgs_installed():
        return {
            "state": "ddgs_fallback",
            "label": "Fallback: ddgs",
            "reason": health_reason or "SearXNG unavailable",
        }
    return {
        "state": "unavailable",
        "label": "Search Unavailable",
        "reason": f"{health_reason or 'SearXNG unavailable'}; ddgs package not installed",
    }


@web_router.post("/cache/clear")
async def clear_web_cache_route() -> Dict[str, Any]:
    """Wipe ``.assistant/web_cache.db`` and return cleared counts."""
    cleared = await get_web_cache().clear_all()
    stats = await get_web_cache().get_stats()
    return {**cleared, "cache_stats": stats}


@web_router.post("/save-to-kb")
async def save_web_page_to_kb_route(
    body: SaveToKBRequest, request: Request
) -> Dict[str, Any]:
    """Save a URL into ``web_captures`` (works Offline if cached, 409 on offline miss)."""
    settings = get_web_settings()
    kb_path = getattr(request.app.state, "knowledge_db_path", None)
    try:
        res = await save_web_page_to_kb(
            body.url,
            title=body.title,
            tags=body.tags,
            allow_network=settings.online_enabled,
            knowledge_db_path=kb_path,
        )
    except Exception as exc:
        if isinstance(exc, SaveWebPageError) or (
            hasattr(exc, "http_status")
            and hasattr(exc, "code")
            and hasattr(exc, "message")
        ):
            raise HTTPException(
                status_code=int(getattr(exc, "http_status", 400)),
                detail={
                    "error": str(getattr(exc, "code", "save_failed")),
                    "message": str(getattr(exc, "message", str(exc))),
                },
            ) from exc
        raise

    return {
        "status": res.status,
        "collection": res.collection,
        "chunks_saved": res.chunks_saved,
        "url": res.url,
        "canonical_url": res.canonical_url,
        "title": res.title,
        "content_hash": res.content_hash,
        "from_cache": res.from_cache,
        "tainted": True,
    }


__all__ = ["reset_web_status_cache", "web_router"]
