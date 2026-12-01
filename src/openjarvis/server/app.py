"""FastAPI application factory for the OpenJarvis API server."""

from __future__ import annotations

import logging
import os
import pathlib
import sys
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from openjarvis.server.api_routes import include_all_routes
from openjarvis.server.comparison import comparison_router
from openjarvis.server.connectors_router import create_connectors_router
from openjarvis.server.dashboard import dashboard_router
from openjarvis.server.digest_routes import create_digest_router
from openjarvis.server.research_router import router as research_router
from openjarvis.server.routes import router
from openjarvis.server.upload_router import router as upload_router

logger = logging.getLogger(__name__)
_MANAGED_SHUTDOWN_GRACE_SECONDS = 0.25
_MANAGED_SHUTDOWN_DRAIN_SECONDS = 10.0


def _run_one_time_migrations() -> None:
    """Run idempotent local DB cleanups tracked in ``.migrations.json``."""
    import json

    from openjarvis.core.paths import get_config_dir

    state_dir = get_config_dir()
    marker_path = state_dir / ".migrations.json"
    done: dict = {}
    if marker_path.is_file():
        try:
            done = json.loads(marker_path.read_text(encoding="utf-8"))
        except Exception:
            done = {}

    changed = False

    # Phase 3 migration: wipe stale/leaked chunks in knowledge.db once
    if not done.get("wipe_stale_knowledge_v1"):
        kb_path = state_dir / "knowledge.db"
        if kb_path.is_file():
            try:
                import sqlite3

                con = sqlite3.connect(str(kb_path))
                con.execute("DELETE FROM knowledge_chunks")
                con.commit()
                con.close()
                logger.info("One-time migration: cleared stale chunks in %s", kb_path)
            except Exception as exc:
                logger.debug("knowledge.db one-time wipe skipped: %s", exc)
        done["wipe_stale_knowledge_v1"] = True
        changed = True

    if not done.get("purge_zero_energy_telemetry_v1"):
        tdb = state_dir / "telemetry.db"
        if tdb.is_file():
            try:
                conn = sqlite3.connect(str(tdb))
                try:
                    conn.execute("DELETE FROM telemetry WHERE energy_joules <= 0.0")
                    conn.commit()
                finally:
                    conn.close()
                logger.info("Purged legacy zero-energy rows from telemetry.db")
            except Exception as exc:
                logger.debug("telemetry.db one-time purge skipped: %s", exc)
        done["purge_zero_energy_telemetry_v1"] = True
        changed = True

    # Enable web_search, web_fetch, and save_web_page on existing non-archived managed agents
    if not done.get("enable_web_tools_v1"):
        agents_db = state_dir / "agents.db"
        if agents_db.is_file():
            try:
                import sqlite3

                con = sqlite3.connect(str(agents_db))
                try:
                    rows = con.execute(
                        "SELECT id, config_json FROM managed_agents WHERE status != 'archived'"
                    ).fetchall()
                    for ag_id, cfg_raw in rows:
                        try:
                            cfg = json.loads(cfg_raw) if cfg_raw else {}
                        except Exception:
                            continue
                        if not isinstance(cfg, dict):
                            continue
                        tools_list = cfg.get("tools")
                        if not isinstance(tools_list, list):
                            continue
                        updated = False
                        for wt in ("web_search", "web_fetch", "save_web_page"):
                            if wt not in tools_list:
                                tools_list.append(wt)
                                updated = True
                        if updated:
                            cfg["tools"] = tools_list
                            con.execute(
                                "UPDATE managed_agents SET config_json = ? WHERE id = ?",
                                (json.dumps(cfg), ag_id),
                            )
                    con.commit()
                finally:
                    con.close()
                logger.info("One-time migration: enabled web tools on existing managed agents")
            except Exception as exc:
                logger.debug("agents.db enable_web_tools_v1 skipped: %s", exc)
        done["enable_web_tools_v1"] = True
        changed = True

    if changed:
        try:
            state_dir.mkdir(parents=True, exist_ok=True)
            marker_path.write_text(json.dumps(done, indent=2), encoding="utf-8")
        except OSError:
            pass


def _restore_channel_bindings(app: FastAPI) -> None:
    """Restore persisted channel bindings (e.g. Telegram) from agents.db on startup."""
    manager = getattr(app.state, "agent_manager", None)
    if manager is None:
        return
    try:
        agents = manager.list_agents()
    except Exception:
        return
    for ag in agents:
        ag_id = ag.get("id")
        if not ag_id:
            continue
        try:
            bindings = manager.list_channel_bindings(ag_id)
        except Exception:
            continue
        for b in bindings:
            if b.get("channel_type") != "telegram":
                continue
            cfg = b.get("config") or {}
            token = str(cfg.get("bot_token") or "").strip()
            allowed = str(cfg.get("allowed_chat_ids") or "").strip()
            if not token or not allowed:
                continue
            try:
                from openjarvis.channels.telegram import (
                    TelegramChannel,
                    TelegramUnifiedBridge,
                )

                ch = TelegramChannel(
                    bot_token=token,
                    allowed_chat_ids=allowed,
                    bus=getattr(app.state, "bus", None),
                )
                bridge = TelegramUnifiedBridge(app, ch)
                ch.on_message(bridge.handle_incoming_sync)
                ch.connect()
                app.state.telegram_channel = ch
                app.state.telegram_bridge = bridge
                logger.info("Restored Telegram channel binding for agent %s", ag_id)
                return
            except Exception as exc:
                logger.warning("Failed to restore Telegram binding: %s", exc)


# No-cache headers applied to static file responses
_NO_CACHE_HEADERS = {
    "Cache-Control": "no-cache, no-store, must-revalidate",
    "Pragma": "no-cache",
    "Expires": "0",
}


class _NoCacheStaticFiles(StaticFiles):
    """StaticFiles subclass that adds no-cache headers to every response."""

    async def __call__(self, scope, receive, send):
        async def _send_with_headers(message):
            if message["type"] == "http.response.start":
                extra = [(k.encode(), v.encode()) for k, v in _NO_CACHE_HEADERS.items()]
                # Remove etag and last-modified
                existing = [
                    (k, v)
                    for k, v in message.get("headers", [])
                    if k.lower() not in (b"etag", b"last-modified")
                ]
                message = {**message, "headers": existing + extra}
            await send(message)

        await super().__call__(scope, receive, _send_with_headers)


def create_app(
    engine,
    model: str,
    *,
    agent=None,
    bus=None,
    engine_name: str = "",
    agent_name: str = "",
    channel_bridge=None,
    config=None,
    memory_backend=None,
    own_memory_backend: bool = False,
    memory_service=None,
    speech_backend=None,
    agent_manager=None,
    agent_scheduler=None,
    mcp_tools=None,
    mcp_clients=None,
    capability_policy=None,
    rate_limiter=None,
    audit_logger=None,
    api_key: str = "",
    webhook_config: dict | None = None,
    cors_origins: list[str] | None = None,
    allowed_hosts: list[str] | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application.

    Parameters
    ----------
    engine:
        The inference engine to use for completions.
    model:
        Default model name.
    agent:
        Optional agent instance for agent-mode completions.
    bus:
        Optional event bus for telemetry.
    channel_bridge:
        Optional channel bridge for multi-platform messaging.
    config:
        Optional JarvisConfig for other settings.
    """
    original_engine = engine
    try:
        from openjarvis.server.assistant_routes import _inject_cloud_env_from_files

        _inject_cloud_env_from_files()
    except Exception as exc:
        logger.debug("Cloud keys startup load skipped: %s", exc)
    security_enabled = config is not None and getattr(
        getattr(config, "security", None), "enabled", False
    )
    if security_enabled:
        if bus is None:
            from openjarvis.core.events import EventBus

            bus = EventBus(record_history=False)
        if any(
            primitive is None
            for primitive in (capability_policy, rate_limiter, audit_logger)
        ):
            # Programmatic factory callers must receive the same config-driven
            # enforcement as ``jarvis serve``. Explicitly injected primitives
            # remain authoritative; only missing pieces are derived.
            from openjarvis.security import setup_security

            derived_security = setup_security(config, engine, bus)
            engine = derived_security.engine
            if capability_policy is None:
                capability_policy = derived_security.capability_policy
            if rate_limiter is None:
                rate_limiter = derived_security.rate_limiter
            if audit_logger is None:
                audit_logger = derived_security.audit_logger

    # A pre-built tool-using agent is part of the factory's remote execution
    # surface too. Fill only missing executor fields so explicit per-agent
    # wiring remains authoritative.
    if agent is not None and getattr(agent, "_engine", None) is original_engine:
        agent._engine = engine
    from openjarvis.security.runtime import wire_agent_security

    wire_agent_security(
        agent,
        bus=bus,
        capability_policy=capability_policy,
        rate_limiter=rate_limiter,
        agent_id=(
            agent_name
            or getattr(agent, "_runtime_agent_id", "")
            or getattr(agent, "agent_id", "")
        ),
        overwrite=False,
        synchronize_runtime_cache=True,
    )

    @asynccontextmanager
    async def _lifespan(app_instance: FastAPI):
        try:
            from openjarvis.engine.llamacpp_launcher import check_ttm_gtt_headroom

            check_ttm_gtt_headroom()
        except Exception:
            logger.debug("TTM GTT headroom check skipped", exc_info=True)
        try:
            _run_one_time_migrations()
        except Exception:
            logger.debug("One-time migrations skipped", exc_info=True)
        try:
            import asyncio

            hub = getattr(app_instance.state, "event_hub", None)
            if hub is not None:
                hub.set_loop(asyncio.get_running_loop())
        except Exception:
            logger.debug("Event hub loop bind skipped", exc_info=True)
        try:
            _restore_channel_bindings(app_instance)
        except Exception:
            logger.debug("Channel binding restore skipped", exc_info=True)
        yield
        # Disconnect Telegram poller & release telegram.lock cleanly
        tg_ch = getattr(app_instance.state, "telegram_channel", None)
        if tg_ch is not None:
            try:
                tg_ch.disconnect()
            except Exception:
                logger.debug("Telegram channel shutdown failed", exc_info=True)
            app_instance.state.telegram_channel = None
            app_instance.state.telegram_bridge = None

        conv_store_ref = getattr(app_instance.state, "conversation_store", None)
        if conv_store_ref is not None:
            try:
                conv_store_ref.close()
            except Exception:
                pass
        # Quiesce every producer before touching the shared MCP pool.
        with app_instance.state._managed_worker_lock:
            app_instance.state._managed_runtime_stopping = True
            managed_workers = list(app_instance.state._managed_workers)

        channel_bridge_ref = getattr(app_instance.state, "channel_bridge", None)
        disconnect_channels = getattr(channel_bridge_ref, "disconnect", None)
        if callable(disconnect_channels):
            try:
                disconnect_channels()
            except Exception:
                logger.debug("Channel bridge shutdown failed", exc_info=True)

        def _join_workers(timeout: float) -> None:
            deadline = time.monotonic() + timeout
            for thread in managed_workers:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                thread.join(timeout=remaining)

        scheduler = getattr(app_instance.state, "agent_scheduler", None)
        scheduler_wait = None
        scheduler_drained = True
        if scheduler is not None:
            try:
                request_stop = getattr(scheduler, "request_stop", None)
                wait_stopped = getattr(scheduler, "wait_stopped", None)
                if callable(request_stop) and callable(wait_stopped):
                    request_stop()
                    scheduler_wait = wait_stopped
                    scheduler_drained = bool(
                        wait_stopped(timeout=_MANAGED_SHUTDOWN_GRACE_SECONDS)
                    )
                else:
                    scheduler.stop()
                    scheduler_drained = not bool(
                        getattr(scheduler, "is_running", False)
                    )
            except Exception:
                scheduler_drained = False
                logger.debug("Agent scheduler shutdown failed", exc_info=True)

        _join_workers(timeout=_MANAGED_SHUTDOWN_GRACE_SECONDS)
        with app_instance.state._mcp_clients_lock:
            mcp_clients_to_close = list(app_instance.state._mcp_clients)
        for client in mcp_clients_to_close:
            try:
                client.close()
            except Exception:
                logger.debug("MCP client shutdown failed", exc_info=True)

        if scheduler_wait is not None:
            try:
                scheduler_drained = bool(
                    scheduler_wait(timeout=_MANAGED_SHUTDOWN_DRAIN_SECONDS)
                )
            except Exception:
                scheduler_drained = False
                logger.debug("Agent scheduler drain failed", exc_info=True)
        _join_workers(timeout=_MANAGED_SHUTDOWN_DRAIN_SECONDS)
        alive = [thread.name for thread in managed_workers if thread.is_alive()]
        if alive:
            logger.warning("Managed workers did not stop during shutdown: %s", alive)

        owned_memory_backend = None
        runtime_drained = scheduler_drained and not alive
        if runtime_drained:
            with app_instance.state._memory_backend_lock:
                if app_instance.state._owns_memory_backend:
                    owned_memory_backend = app_instance.state.memory_backend
                    app_instance.state.memory_backend = None
                    app_instance.state._owns_memory_backend = False
        else:
            logger.warning(
                "Skipping memory backend cleanup because managed runtime "
                "consumers did not stop"
            )
        close_memory = getattr(owned_memory_backend, "close", None)
        if callable(close_memory):
            try:
                close_memory()
            except Exception:
                logger.debug("Memory backend shutdown failed", exc_info=True)

        svc = getattr(app_instance.state, "memory_service", None)
        if svc is not None:
            try:
                svc.stop()
            except Exception:
                pass

        try:
            from openjarvis.engine.llamacpp_launcher import get_llamacpp_launcher

            get_llamacpp_launcher().stop()
        except Exception:
            logger.debug("llama.cpp launcher shutdown failed", exc_info=True)

        try:
            from openjarvis.engine.retrieval_daemons import stop_retrieval_daemons

            stop_retrieval_daemons()
        except Exception:
            logger.debug("Retrieval daemons shutdown failed", exc_info=True)

        try:
            from openjarvis.tools._async_runtime import shutdown_web_runtime

            shutdown_web_runtime()
        except Exception:
            logger.debug("Web runtime / Camoufox shutdown failed", exc_info=True)

    app = FastAPI(
        title="OpenJarvis API",
        description="OpenAI-compatible API server for OpenJarvis",
        version="0.1.0",
        lifespan=_lifespan,
    )

    from fastapi.middleware.cors import CORSMiddleware

    # Allow deployments to pin the exact browser origins via
    # OPENJARVIS_CORS_ORIGINS (comma-separated). On an exposed server this
    # should be set to your real frontend origin(s) only — never "*", which
    # combined with allow_credentials=True would let any website call the API
    # in the user's authenticated context.
    _env_origins = os.environ.get("OPENJARVIS_CORS_ORIGINS", "").strip()
    if cors_origins is not None:
        _origins = cors_origins
    elif _env_origins:
        _origins = [o.strip() for o in _env_origins.split(",") if o.strip()]
    else:
        _origins = [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:5174",
            "http://127.0.0.1:5174",
            # Tauri 2 production webview origins:
            #   macOS / Linux / iOS  -> tauri://localhost
            #   Windows / Android    -> http://tauri.localhost (default),
            #                           https://tauri.localhost when
            #                           windows.useHttpsScheme is enabled
            "tauri://localhost",
            "http://tauri.localhost",
            "https://tauri.localhost",
        ]
    # Defense in depth: a literal "*" with credentials is unsafe. Refuse it.
    _origins = [o for o in _origins if o != "*"]
    # Store dependencies in app state
    app.state.cors_origins = list(_origins)
    app.state.engine = engine
    app.state.model = model
    app.state.agent = agent
    app.state.bus = bus
    app.state.engine_name = engine_name
    app.state.agent_name = agent_name or (
        getattr(agent, "agent_id", None) if agent else None
    )
    app.state.channel_bridge = channel_bridge
    app.state.config = config
    app.state._memory_backend_lock = threading.Lock()
    app.state.memory_backend = memory_backend
    app.state._owns_memory_backend = bool(own_memory_backend)
    app.state.memory_service = memory_service
    app.state.fact_store = None
    app.state.unified_retriever = None
    try:
        from openjarvis.memory.store import LocalFactStore
        from openjarvis.memory.unified_retriever import UnifiedRetriever
        from openjarvis.server.api_routes import _read_retrieval_toml_overrides

        app.state.fact_store = LocalFactStore()
        fact_source = (
            memory_service
            if memory_service is not None
            and hasattr(memory_service, "list_facts")
            and not app.state.fact_store.list()
            else app.state.fact_store
        )
        retriever = UnifiedRetriever(
            memory_store=memory_backend,
            fact_store=fact_source,
        )
        overrides = _read_retrieval_toml_overrides()
        if overrides:
            retriever.apply_config(overrides)
        app.state.unified_retriever = retriever
    except Exception:
        logger.debug("UnifiedRetriever init skipped", exc_info=True)

    app.state.telegram_channel = None
    app.state.telegram_bridge = None
    try:
        from openjarvis.server.conversation_routes import (
            ConversationEventHub,
            conversation_router,
        )
        from openjarvis.server.conversation_store import ConversationStore

        app.state.conversation_store = ConversationStore()
        app.state.event_hub = ConversationEventHub()
        app.include_router(conversation_router)
    except Exception:
        logger.debug("Conversation store/router init skipped", exc_info=True)
        app.state.conversation_store = None
        app.state.event_hub = None
    app.state.speech_backend = speech_backend
    app.state.agent_manager = agent_manager
    app.state.agent_scheduler = agent_scheduler
    # Security primitives for the managed-agent HTTP/SSE routes
    # (agent_manager_routes.py). Previously never passed here at all, so
    # every managed agent reached over the network ran with no RBAC gate,
    # no rate limiting, and no audit trail regardless of config.
    app.state.capability_policy = capability_policy
    app.state.rate_limiter = rate_limiter
    app.state.audit_logger = audit_logger
    app.state.mcp_tools = list(mcp_tools or [])
    app.state._mcp_discovery_lock = threading.Lock()
    app.state._mcp_clients_lock = threading.Lock()
    app.state._mcp_clients = list(mcp_clients or [])
    app.state._managed_worker_lock = threading.Lock()
    app.state._managed_workers: set[threading.Thread] = set()
    app.state._managed_runtime_stopping = False
    app.state.session_start = time.time()
    # Exposed so WebSocket handlers can authenticate the handshake (the HTTP
    # AuthMiddleware never sees WS upgrade requests). Empty = auth disabled.
    app.state.api_key = api_key

    # Wire up trace store if traces are enabled.
    #
    # We deliberately do NOT subscribe the trace store to the bus. The chat
    # endpoints persist through a TraceCollector that calls store.save()
    # directly (mirroring system/orchestrator.py), and the collector ALSO
    # publishes TRACE_COMPLETE. A store subscribed to that same bus would
    # therefore save every agent trace twice — the second INSERT hitting the
    # UNIQUE constraint on trace_id (a 500 on every completion). Keeping the
    # collector the single writer is what makes the dual code path safe; only
    # the telemetry store is bus-subscribed (see system/builder.py).
    app.state.trace_store = None
    try:
        from openjarvis.core.config import load_config
        from openjarvis.traces.store import TraceStore

        cfg = config if config is not None else load_config()
        if cfg.traces.enabled:
            app.state.trace_store = TraceStore(db_path=cfg.traces.db_path)
    except Exception:
        pass  # traces are optional; don't block server startup

    app.include_router(router)
    app.include_router(dashboard_router)
    app.include_router(comparison_router)
    app.include_router(
        create_connectors_router(event_hub=getattr(app.state, "event_hub", None))
    )
    app.include_router(create_digest_router())
    app.include_router(upload_router)
    app.include_router(research_router)
    from openjarvis.server.assistant_routes import router as assistant_router

    app.include_router(assistant_router)
    from openjarvis.server.web_routes import web_router

    app.include_router(web_router)
    include_all_routes(app)

    # Restore persisted channel bindings from database on startup
    _restore_channel_bindings(app)

    # Add security headers middleware
    try:
        from openjarvis.server.middleware import create_security_middleware

        middleware_cls = create_security_middleware()
        if middleware_cls is not None:
            app.add_middleware(middleware_cls)
    except Exception as exc:
        logger.debug("Security middleware init skipped: %s", exc)

    # Per-request user time zone for prompts (X-OpenJarvis-Timezone)
    from openjarvis.server.timezone_middleware import TimezoneMiddleware

    app.add_middleware(TimezoneMiddleware)

    # API key authentication middleware (fail closed — never silently skip)
    if api_key:
        from openjarvis.server.auth_middleware import AuthMiddleware

        app.add_middleware(AuthMiddleware, api_key=api_key)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Outermost DNS-rebinding protection via Host header validation.
    from starlette.middleware.trustedhost import TrustedHostMiddleware

    _env_hosts = (
        os.environ.get("OPENJARVIS_ALLOWED_HOSTS", "").strip()
        or os.environ.get("ALLOWED_HOSTS", "").strip()
    )
    if allowed_hosts is not None:
        _hosts = [h.strip() for h in allowed_hosts if h.strip() and h.strip() != "*"]
    elif _env_hosts:
        _hosts = [
            h.strip() for h in _env_hosts.split(",") if h.strip() and h.strip() != "*"
        ]
    else:
        _hosts = ["127.0.0.1", "localhost", "[::1]"]
        # Starlette's TestClient sends Host: testserver; allow it only under pytest
        # so production deployments stay locked to localhost unless configured.
        if os.environ.get("PYTEST_CURRENT_TEST") or "pytest" in sys.modules:
            _hosts.append("testserver")
    if not _hosts:
        _hosts = ["127.0.0.1", "localhost", "[::1]"]
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=_hosts)

    # Mount webhook routes (always — SendBlue may be configured dynamically)
    if webhook_config:
        try:
            from openjarvis.server.webhook_routes import (
                create_webhook_router,
            )

            webhook_router = create_webhook_router(
                bridge=channel_bridge,
                twilio_auth_token=webhook_config.get("twilio_auth_token", ""),
                bluebubbles_password=webhook_config.get("bluebubbles_password", ""),
                whatsapp_verify_token=webhook_config.get("whatsapp_verify_token", ""),
                whatsapp_app_secret=webhook_config.get("whatsapp_app_secret", ""),
            )
            app.include_router(webhook_router)
        except Exception as exc:
            logger.debug("Webhook routes init skipped: %s", exc)

    # Serve static frontend assets if the static/ directory exists
    static_dir = pathlib.Path(__file__).parent / "static"
    if static_dir.is_dir():
        assets_dir = static_dir / "assets"
        if assets_dir.is_dir():
            app.mount(
                "/assets",
                _NoCacheStaticFiles(directory=assets_dir),
                name="static-assets",
            )

        @app.get("/{full_path:path}")
        async def spa_catch_all(full_path: str):
            """Serve static files directly, fall back to index.html for SPA routes."""
            if full_path:
                candidate = (static_dir / full_path).resolve()
                # Path traversal prevention
                resolved_root = static_dir.resolve()
                if candidate.is_relative_to(resolved_root) and candidate.is_file():
                    return FileResponse(candidate, headers=_NO_CACHE_HEADERS)
            return FileResponse(
                static_dir / "index.html",
                headers=_NO_CACHE_HEADERS,
            )

    return app


__all__ = ["create_app"]
