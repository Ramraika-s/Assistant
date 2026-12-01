"""Persistent background asyncio runtime and execution-context propagation for web tools.

``ToolExecutor`` runs ``BaseTool.execute()`` synchronously inside bounded daemon
worker threads (``_BoundedToolRunner``).  Async web primitives — especially the
lazy ``AsyncCamoufox`` singleton, ``asyncio.Semaphore(2)``, and idle shutdown
timer — must remain pinned to a single long-lived event loop rather than
ephemeral per-call ``asyncio.run()`` loops.
"""

from __future__ import annotations

import asyncio
import atexit
import contextvars
import logging
import threading
from dataclasses import dataclass
from typing import Any, Callable, Coroutine, Optional, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass(frozen=True)
class ToolExecutionContext:
    """Active agent and model metadata propagated into synchronous/async web tools."""

    agent_id: Optional[str] = None
    model_name: Optional[str] = None
    context_window: Optional[int] = None


if "EXECUTION_CONTEXT" not in globals():
    EXECUTION_CONTEXT: contextvars.ContextVar[ToolExecutionContext] = (
        contextvars.ContextVar(
            "openjarvis_web_execution_context",
            default=ToolExecutionContext(),
        )
    )


def get_execution_context() -> ToolExecutionContext:
    """Return the active ``ToolExecutionContext`` for the current thread/task."""
    return EXECUTION_CONTEXT.get()


def resolve_active_context_window(model_name: Optional[str] = None) -> Optional[int]:
    """Infer the active model's configured context window (in tokens), or ``None``.

    Resolution order:
    1. Explicit ``context_window`` on ``EXECUTION_CONTEXT`` (if already resolved).
    2. Local ``llama.cpp`` launcher (``_active_ctx`` or configured ``CONTEXT_PRESETS``)
       when *model_name* looks like a local ``.gguf`` or matches the active local model.
    3. ``ModelRegistry`` / ``BUILTIN_MODELS`` catalog lookup (``context_length``).
    4. ``None`` when unknown (callers fall back to 12,000-char standard budget).
    """
    ctx = EXECUTION_CONTEXT.get()
    if ctx.context_window and ctx.context_window > 0:
        return ctx.context_window

    effective_model = (model_name or ctx.model_name or "").strip()

    # Check local llama.cpp launcher first for local GGUF / active local model.
    try:
        from openjarvis.engine.llamacpp_launcher import (
            CONTEXT_PRESETS,
            get_llamacpp_launcher,
        )

        launcher = get_llamacpp_launcher()
        is_local_gguf = effective_model.lower().endswith(".gguf") or (
            effective_model and launcher.active_model == effective_model
        )
        if is_local_gguf or (not effective_model and launcher.active_model):
            active_ctx = getattr(launcher, "_active_ctx", None)
            if isinstance(active_ctx, int) and active_ctx > 0:
                return active_ctx
            preset = getattr(launcher, "context_preset", "")
            if preset in CONTEXT_PRESETS:
                return CONTEXT_PRESETS[preset]
    except Exception:
        logger.debug("LlamaCppLauncher context lookup skipped", exc_info=True)

    if not effective_model:
        return None

    # Check registered ModelRegistry / BUILTIN_MODELS catalog.
    try:
        from openjarvis.core.registry import ModelRegistry

        if ModelRegistry.contains(effective_model):
            spec = ModelRegistry.get(effective_model)
            ctx_len = getattr(spec, "context_length", None)
            if isinstance(ctx_len, int) and ctx_len > 0:
                return ctx_len
    except Exception:
        pass

    try:
        from openjarvis.intelligence.model_catalog import BUILTIN_MODELS

        lower = effective_model.lower()
        for spec in BUILTIN_MODELS:
            sid = getattr(spec, "model_id", "") or ""
            if (
                sid == effective_model
                or sid.lower() == lower
                or lower.endswith("/" + sid.lower())
            ):
                ctx_len = getattr(spec, "context_length", None)
                if isinstance(ctx_len, int) and ctx_len > 0:
                    return ctx_len
    except Exception:
        pass

    return None


class _WebAsyncRuntime:
    """Lazily-started daemon thread hosting one persistent asyncio event loop."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self._shutdown_callbacks: list[Callable[[], Coroutine[Any, Any, None]]] = []

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if (
                self._loop is not None
                and not self._loop.is_closed()
                and self._thread is not None
                and self._thread.is_alive()
            ):
                return self._loop

            self._ready.clear()
            loop = asyncio.new_event_loop()
            self._loop = loop

            def _run_loop() -> None:
                asyncio.set_event_loop(loop)
                self._ready.set()
                try:
                    loop.run_forever()
                finally:
                    try:
                        pending = asyncio.all_tasks(loop)
                        for task in pending:
                            task.cancel()
                        if pending:
                            loop.run_until_complete(
                                asyncio.gather(*pending, return_exceptions=True)
                            )
                    except Exception:
                        pass
                    try:
                        loop.close()
                    except Exception:
                        pass

            thread = threading.Thread(
                target=_run_loop,
                name="openjarvis-web-asyncio",
                daemon=True,
            )
            self._thread = thread
            thread.start()

        self._ready.wait(timeout=5.0)
        return loop

    def get_loop(self) -> asyncio.AbstractEventLoop:
        """Return the persistent background event loop (starting it if needed)."""
        return self._ensure_loop()

    def register_shutdown_hook(
        self, callback: Callable[[], Coroutine[Any, Any, None]]
    ) -> None:
        """Register an async cleanup coroutine to run before loop shutdown."""
        with self._lock:
            if callback not in self._shutdown_callbacks:
                self._shutdown_callbacks.append(callback)

    def run(
        self,
        coro: Coroutine[Any, Any, T],
        *,
        timeout: Optional[float] = None,
    ) -> T:
        """Submit *coro* to the persistent web loop, propagating contextvars."""
        loop = self._ensure_loop()
        ctx = contextvars.copy_context()

        async def _runner() -> T:
            return await coro

        concurrent_fut = asyncio.run_coroutine_threadsafe(
            self._await_with_context(_runner, ctx),
            loop,
        )
        return concurrent_fut.result(timeout=timeout)

    @staticmethod
    async def _await_with_context(
        coro_factory: Callable[[], Coroutine[Any, Any, T]],
        ctx: contextvars.Context,
    ) -> T:
        loop = asyncio.get_running_loop()
        task = ctx.run(loop.create_task, coro_factory())
        return await task

    def schedule_fire_and_forget(self, coro: Coroutine[Any, Any, Any]) -> None:
        """Schedule a background coroutine on the web loop if it is running."""
        with self._lock:
            loop = self._loop
            if loop is None or loop.is_closed():
                coro.close()
                return
        try:
            asyncio.run_coroutine_threadsafe(coro, loop)
        except Exception:
            coro.close()
            logger.debug(
                "Fire-and-forget web coroutine scheduling failed", exc_info=True
            )

    def shutdown(self, timeout: float = 5.0) -> None:
        """Run registered async cleanup hooks and stop the background event loop."""
        with self._lock:
            loop = self._loop
            thread = self._thread
            callbacks = list(self._shutdown_callbacks)
            self._loop = None
            self._thread = None

        if loop is None or loop.is_closed():
            return

        async def _cleanup() -> None:
            for cb in callbacks:
                try:
                    await cb()
                except Exception:
                    logger.debug("Web runtime shutdown hook failed", exc_info=True)

        try:
            fut = asyncio.run_coroutine_threadsafe(_cleanup(), loop)
            fut.result(timeout=timeout)
        except Exception:
            logger.debug("Web runtime async cleanup timed out or failed", exc_info=True)

        try:
            loop.call_soon_threadsafe(loop.stop)
        except Exception:
            pass

        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=timeout)


if "_RUNTIME" not in globals():
    _RUNTIME = _WebAsyncRuntime()
    atexit.register(_RUNTIME.shutdown)


def run_async(coro: Coroutine[Any, Any, T], *, timeout: Optional[float] = None) -> T:
    """Run an async coroutine on the persistent web runtime loop."""
    return _RUNTIME.run(coro, timeout=timeout)


def schedule_web_task(coro: Coroutine[Any, Any, Any]) -> None:
    """Fire-and-forget schedule *coro* on the persistent web loop (if active)."""
    _RUNTIME.schedule_fire_and_forget(coro)


def register_web_shutdown_hook(
    callback: Callable[[], Coroutine[Any, Any, None]],
) -> None:
    """Register an async cleanup callback invoked during server/process shutdown."""
    _RUNTIME.register_shutdown_hook(callback)


def shutdown_web_runtime(timeout: float = 5.0) -> None:
    """Cleanly shut down Camoufox and the persistent web asyncio runtime."""
    _RUNTIME.shutdown(timeout=timeout)


__all__ = [
    "EXECUTION_CONTEXT",
    "ToolExecutionContext",
    "get_execution_context",
    "register_web_shutdown_hook",
    "resolve_active_context_window",
    "run_async",
    "schedule_web_task",
    "shutdown_web_runtime",
]
