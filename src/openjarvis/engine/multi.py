"""Multi-engine wrapper — routes requests to the right backend by model name."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any, Dict, List

from openjarvis.core.types import Message
from openjarvis.engine._base import InferenceEngine
from openjarvis.engine._stubs import StreamChunk

logger = logging.getLogger(__name__)


class MultiEngine(InferenceEngine):
    """Wraps multiple engines and routes by model name.

    Models from each engine are discovered via ``list_models()``.
    When ``generate()`` or ``stream()`` is called, the model name
    is looked up to find which engine owns it.
    """

    engine_id = "multi"

    def __init__(self, engines: list[tuple[str, InferenceEngine]]) -> None:
        self._engines = engines
        self._model_map: Dict[str, InferenceEngine] = {}
        self._model_key_map: Dict[str, str] = {}
        self._refresh_map()

    def _refresh_map(self) -> None:
        model_map: Dict[str, InferenceEngine] = {}
        key_map: Dict[str, str] = {}
        for key, engine in self._engines:
            try:
                model_ids = engine.list_models()
            except Exception as exc:
                logger.debug("Failed to list models for %s: %s", key, exc)
                # A transient discovery outage must not erase known ownership
                # and let a private org/model request switch to a cloud route.
                model_ids = [
                    model
                    for model, owner in self._model_map.items()
                    if owner is engine and self._model_key_map.get(model) == key
                ]
            for model_id in model_ids:
                model_map[model_id] = engine
                key_map[model_id] = key
        self._model_map = model_map
        self._model_key_map = key_map

    _CLOUD_PREFIXES = (
        "gpt-",
        "chatgpt-",
        "o1-",
        "o3-",
        "o4-",
        "claude-",
        "gemini-",
        "openrouter/",
        "atlascloud/",
        "MiniMax-",
        "deepseek-",
        "codex/",
    )

    def _lookup_cached(self, model: str) -> tuple[InferenceEngine, str | None] | None:
        """Look up *model* in cached maps, matching GGUF basenames for llamacpp."""
        engine = self._model_map.get(model)
        if engine is not None:
            return engine, self._model_key_map.get(model)
        for model_id, owner in self._model_map.items():
            if (
                self._model_key_map.get(model_id) == "llamacpp"
                and Path(model_id).name == model
            ):
                return owner, "llamacpp"
        return None

    def _touch_if_llamacpp(self, key: str | None) -> None:
        if key != "llamacpp":
            return
        try:
            from openjarvis.engine.llamacpp_launcher import get_llamacpp_launcher

            get_llamacpp_launcher().touch()
        except Exception:
            pass

    def _maybe_wake_local_gguf(self, model: str) -> InferenceEngine | None:
        """Lazily restart ``llama-server`` if *model* is a local GGUF in ``models/``."""
        try:
            from openjarvis.engine.llamacpp_launcher import get_llamacpp_launcher

            launcher = get_llamacpp_launcher()
            if not launcher.has_local_model(model) or not launcher._binary.is_file():
                return None
            url = launcher.ensure_running(Path(model).name)
        except Exception as exc:
            logger.debug("Lazy wake for local GGUF %r failed: %s", model, exc)
            return None

        existing = next((eng for k, eng in self._engines if k == "llamacpp"), None)
        if existing is None or getattr(existing, "_host", None) != url.rstrip("/"):
            from openjarvis.engine.openai_compat_engines import LlamaCppEngine

            existing = LlamaCppEngine(host=url)
            self._engines = [(k, e) for k, e in self._engines if k != "llamacpp"]
            self._engines.insert(0, ("llamacpp", existing))
        self._refresh_map()
        return existing

    def _engine_for(self, model: str) -> InferenceEngine:
        """Find the engine that owns a model, refreshing the map once if needed."""
        hit = self._lookup_cached(model)
        if hit is not None:
            self._touch_if_llamacpp(hit[1])
            return hit[0]
        # Refresh and retry (a new model may have been pulled)
        self._refresh_map()
        hit = self._lookup_cached(model)
        if hit is not None:
            self._touch_if_llamacpp(hit[1])
            return hit[0]
        # Prefer NIM when the model is explicitly configured in NIM_MODEL_KEYS
        nim_eng = next((eng for key, eng in self._engines if key == "nim"), None)
        if nim_eng is not None:
            try:
                from openjarvis.engine.nim import list_configured_nim_models

                if model in list_configured_nim_models():
                    return nim_eng
            except Exception:
                pass
        # If model looks like a cloud model, route to the cloud engine
        # rather than falling back to the local engine (which would 404).
        cloud_eng = next((eng for key, eng in self._engines if key == "cloud"), None)
        if cloud_eng is not None and (
            any(model.startswith(p) for p in self._CLOUD_PREFIXES)
            or (callable(getattr(cloud_eng, "can_serve", None)) and cloud_eng.can_serve(model))
        ):
            logger.info("Routing cloud model %r to cloud engine", model)
            return cloud_eng
        # If local llama-server stopped after idle timeout, lazily wake it for .gguf files
        woken = self._maybe_wake_local_gguf(model)
        if woken is not None:
            return woken
        # Non-cloud models: do NOT silently fall back to cloud. A transient
        # vLLM outage during a long agentic run would otherwise route every
        # call to cloud, producing confusing "invalid model ID" errors
        # across all tasks.
        raise ValueError(
            f"Model {model!r} not found in any engine "
            f"(known: {', '.join(sorted(self._model_map.keys())) or '<none>'}). "
            f"Check that the expected backend (e.g. vLLM server) is reachable."
        )

    def generate(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return self._engine_for(model).generate(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )

    async def stream(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        async for token in self._engine_for(model).stream(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        ):
            yield token

    async def stream_full(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        **kwargs: Any,
    ) -> AsyncIterator["StreamChunk"]:
        """Delegate stream_full() to the engine that owns the model."""
        engine = self._engine_for(model)
        async for chunk in engine.stream_full(messages, model=model, **kwargs):
            yield chunk

    def list_models(self) -> List[str]:
        self._refresh_map()
        return list(self._model_map.keys())

    def engine_key_for(self, model: str) -> str | None:
        """Return the registry key of the engine advertising *model*."""
        hit = self._lookup_cached(model)
        if hit is not None:
            return hit[1]
        self._refresh_map()
        hit = self._lookup_cached(model)
        return hit[1] if hit is not None else None

    def health(self) -> bool:
        return any(engine.health() for _key, engine in self._engines)

    def close(self) -> None:
        for _key, engine in self._engines:
            engine.close()


__all__ = ["MultiEngine"]
