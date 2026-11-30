"""Assistant-specific routes: local llama.cpp lifecycle, context presets,
unified cloud API model listing/selection (NIM, OpenAI, Anthropic, Gemini,
OpenRouter, AtlasCloud, MiniMax, DeepSeek), and on-demand /compact compaction.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from openjarvis.engine.llamacpp_launcher import (
    CONTEXT_PRESETS,
    get_llamacpp_launcher,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/assistant", tags=["assistant"])

_CLOUD_KEY_ENV_NAMES = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY",
    "ATLASCLOUD_API_KEY",
    "MINIMAX_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENAI_CODEX_API_KEY",
    "NIM_API_KEY",
    "NIM_MODEL_KEYS",
)


class ModelSelectRequest(BaseModel):
    provider: str = Field(
        default="auto",
        description="'llamacpp' (local), 'nim' (NVIDIA NIM), 'cloud' (cloud APIs), or 'auto'",
    )
    model: str = Field(..., description="Local .gguf filename or cloud model ID")
    context_preset: Optional[str] = Field(
        default=None,
        description="Local context preset: low | medium | high | extra_high",
    )


class ContextPresetRequest(BaseModel):
    provider: str = Field(default="llamacpp")
    preset: str = Field(default="medium")


class CompactRequest(BaseModel):
    messages: List[Dict[str, Any]] = Field(..., description="Conversation messages to compact")
    keep_recent: int = Field(default=4, ge=1, le=20)
    model: Optional[str] = None


def _collect_cloud_key_status() -> Dict[str, bool]:
    """Return boolean availability for every supported cloud API key (never secrets)."""
    from openjarvis.core.env_loader import load_repo_dotenv
    from openjarvis.engine.nim import list_configured_nim_models
    from openjarvis.server.cloud_router import _load_keys

    load_repo_dotenv()
    file_keys = _load_keys()
    status: Dict[str, bool] = {}
    for name in _CLOUD_KEY_ENV_NAMES:
        if name == "NIM_MODEL_KEYS":
            status[name] = bool(list_configured_nim_models())
        else:
            val = (os.environ.get(name) or file_keys.get(name) or "").strip()
            status[name] = bool(val)
    # Mirror GOOGLE_API_KEY onto GEMINI_API_KEY for UI display
    if status.get("GOOGLE_API_KEY") and not status.get("GEMINI_API_KEY"):
        status["GEMINI_API_KEY"] = True
    return status


def _collect_configured_cloud_providers() -> Dict[str, Dict[str, Any]]:
    """Collect configured cloud providers and their selectable models."""
    from openjarvis.engine.cloud import (
        _ANTHROPIC_MODELS,
        _ATLASCLOUD_POPULAR,
        _CODEX_MODELS,
        _DEEPSEEK_MODELS,
        _GOOGLE_MODELS,
        _MINIMAX_MODELS,
        _OPENAI_MODELS,
        _OPENROUTER_POPULAR,
    )
    from openjarvis.engine.nim import list_configured_nim_models

    key_status = _collect_cloud_key_status()
    nim_models = list_configured_nim_models()

    providers: Dict[str, Dict[str, Any]] = {
        "nim": {
            "provider": "nim",
            "label": "NVIDIA NIM",
            "connected": bool(nim_models or key_status.get("NIM_API_KEY")),
            "models": nim_models,
        },
        "openai": {
            "provider": "cloud",
            "label": "OpenAI",
            "connected": bool(key_status.get("OPENAI_API_KEY")),
            "models": list(_OPENAI_MODELS) if key_status.get("OPENAI_API_KEY") else [],
        },
        "anthropic": {
            "provider": "cloud",
            "label": "Anthropic",
            "connected": bool(key_status.get("ANTHROPIC_API_KEY")),
            "models": list(_ANTHROPIC_MODELS) if key_status.get("ANTHROPIC_API_KEY") else [],
        },
        "google": {
            "provider": "cloud",
            "label": "Google Gemini",
            "connected": bool(key_status.get("GEMINI_API_KEY") or key_status.get("GOOGLE_API_KEY")),
            "models": list(_GOOGLE_MODELS)
            if (key_status.get("GEMINI_API_KEY") or key_status.get("GOOGLE_API_KEY"))
            else [],
        },
        "openrouter": {
            "provider": "cloud",
            "label": "OpenRouter",
            "connected": bool(key_status.get("OPENROUTER_API_KEY")),
            "models": list(_OPENROUTER_POPULAR) if key_status.get("OPENROUTER_API_KEY") else [],
        },
        "atlascloud": {
            "provider": "cloud",
            "label": "Atlas Cloud",
            "connected": bool(key_status.get("ATLASCLOUD_API_KEY")),
            "models": list(_ATLASCLOUD_POPULAR) if key_status.get("ATLASCLOUD_API_KEY") else [],
        },
        "minimax": {
            "provider": "cloud",
            "label": "MiniMax",
            "connected": bool(key_status.get("MINIMAX_API_KEY")),
            "models": list(_MINIMAX_MODELS) if key_status.get("MINIMAX_API_KEY") else [],
        },
        "deepseek": {
            "provider": "cloud",
            "label": "DeepSeek",
            "connected": bool(key_status.get("DEEPSEEK_API_KEY")),
            "models": list(_DEEPSEEK_MODELS) if key_status.get("DEEPSEEK_API_KEY") else [],
        },
        "codex": {
            "provider": "cloud",
            "label": "OpenAI Codex",
            "connected": bool(key_status.get("OPENAI_CODEX_API_KEY")),
            "models": list(_CODEX_MODELS) if key_status.get("OPENAI_CODEX_API_KEY") else [],
        },
    }
    return providers


@router.get("/cloud/status")
async def get_cloud_status() -> Dict[str, Any]:
    """Return boolean key status and connected cloud providers (never exposes keys)."""
    return {
        "keys": _collect_cloud_key_status(),
        "providers": _collect_configured_cloud_providers(),
    }


@router.get("/models")
async def list_assistant_models() -> Dict[str, Any]:
    """List local GGUF models, all configured cloud API models, and active context state."""
    launcher = get_llamacpp_launcher()
    st = launcher.status()
    providers = _collect_configured_cloud_providers()
    key_status = _collect_cloud_key_status()

    all_cloud_models: List[str] = []
    model_owners: Dict[str, str] = {}
    seen: set[str] = set()
    for p_info in providers.values():
        owner = p_info["provider"]
        for mid in p_info["models"]:
            if mid not in seen:
                seen.add(mid)
                all_cloud_models.append(mid)
                model_owners[mid] = owner

    return {
        "local": {
            "provider": "llamacpp",
            "models": st["available_models"],
            "active_model": st["active_model"],
            "running": st["running"],
            "context_preset": st["context_preset"],
            "context_tokens": st["context_tokens"],
            "context_presets": CONTEXT_PRESETS,
            "idle_seconds": st["idle_seconds"],
            "idle_timeout_seconds": st["idle_timeout_seconds"],
        },
        "cloud": {
            "provider": "cloud",
            "models": all_cloud_models,
            "model_owners": model_owners,
            "providers": providers,
            "key_status": key_status,
            "context_label": "adequate",
        },
    }


def _unwrap_engine(outer: Any) -> tuple[Any, str | None, Any]:
    """Return ``(parent, attr_name, innermost)`` through engine wrappers."""
    from openjarvis.security.guardrails import GuardrailsEngine
    from openjarvis.telemetry.instrumented_engine import InstrumentedEngine

    parent = None
    attr: str | None = None
    current = outer
    while current is not None:
        if isinstance(current, InstrumentedEngine):
            parent, attr = current, "_inner"
            current = current._inner
        elif isinstance(current, GuardrailsEngine):
            parent, attr = current, "_engine"
            current = current._engine
        else:
            break
    return parent, attr, current


def _inject_cloud_env_from_files() -> None:
    """Populate process env from repo ``.env`` and ``cloud-keys.env`` when missing."""
    from openjarvis.core.env_loader import load_repo_dotenv
    from openjarvis.server.cloud_router import _load_keys

    load_repo_dotenv()
    for key, val in _load_keys().items():
        if val and not os.environ.get(key):
            os.environ[key] = val


def _build_provider_engine(provider: str, host: Optional[str] = None) -> Any:
    if provider == "llamacpp":
        from openjarvis.engine.openai_compat_engines import LlamaCppEngine

        return LlamaCppEngine(host=host) if host else LlamaCppEngine()
    if provider == "nim":
        from openjarvis.engine.nim import NIMEngine

        return NIMEngine(host=host) if host else NIMEngine()
    if provider == "cloud":
        from openjarvis.engine.cloud import CloudEngine

        _inject_cloud_env_from_files()
        return CloudEngine()
    raise ValueError(f"Unsupported provider: {provider!r}")


def _infer_provider(model: str) -> str:
    """Infer whether *model* belongs to ``llamacpp``, ``nim``, or ``cloud``."""
    launcher = get_llamacpp_launcher()
    if launcher.has_local_model(model) or model.endswith(".gguf"):
        return "llamacpp"
    try:
        from openjarvis.engine.nim import list_configured_nim_models

        if model in list_configured_nim_models():
            return "nim"
    except Exception:
        pass
    try:
        from openjarvis.server.cloud_router import is_cloud_model

        if is_cloud_model(model):
            return "cloud"
    except Exception:
        pass
    return "llamacpp"


def ensure_model_provider_for_request(app: Any, model: str) -> None:
    """Best-effort ensure the engine for *model* is attached on ``app.state.engine``.

    Allows seamless mid-chat switching via ``POST /v1/chat/completions`` even
    without a prior ``/v1/assistant/model/select`` call. Never mutates mocked
    engines in unit tests.
    """
    from unittest.mock import MagicMock

    outer = getattr(app.state, "engine", None)
    if outer is None or isinstance(outer, MagicMock):
        return
    _, _, inner = _unwrap_engine(outer)
    if isinstance(inner, MagicMock):
        return
    if getattr(inner, "engine_id", "") == "mock":
        return

    launcher = get_llamacpp_launcher()
    if launcher.has_local_model(model) and launcher._binary.is_file():
        url = launcher.ensure_running(model)
        _ensure_provider_engine(app, "llamacpp", host=url)
        return

    try:
        from openjarvis.engine.nim import list_configured_nim_models

        if model in list_configured_nim_models():
            _ensure_provider_engine(app, "nim")
            return
    except Exception:
        pass

    try:
        from openjarvis.server.cloud_router import is_cloud_model

        if is_cloud_model(model):
            from openjarvis.engine.multi import MultiEngine

            has_cloud = (
                isinstance(inner, MultiEngine)
                and any(k == "cloud" for k, _ in inner._engines)
            ) or getattr(inner, "engine_id", "") == "cloud"
            if not has_cloud:
                _inject_cloud_env_from_files()
                from openjarvis.engine.cloud import CloudEngine

                candidate = CloudEngine()
                if candidate.can_serve(model):
                    _ensure_provider_engine(app, "cloud")
    except Exception:
        pass


def _ensure_provider_engine(
    app: Any, provider: str, host: Optional[str] = None
) -> None:
    """Ensure *provider* is wired into ``app.state.engine`` (via MultiEngine)."""
    from openjarvis.engine.multi import MultiEngine

    outer = getattr(app.state, "engine", None)
    if outer is None:
        engine = _build_provider_engine(provider, host=host)
        app.state.engine = engine
        app.state.engine_name = provider
        agent = getattr(app.state, "agent", None)
        if agent is not None:
            agent._engine = engine
        return

    parent, attr, inner = _unwrap_engine(outer)
    expected_host = host.rstrip("/") if host else None

    if isinstance(inner, MultiEngine):
        existing = next((eng for key, eng in inner._engines if key == provider), None)
        if existing is not None and (
            expected_host is None or getattr(existing, "_host", None) == expected_host
        ):
            inner._refresh_map()
            return
        new_engine = _build_provider_engine(provider, host=host)
        new_engines = [(k, e) for k, e in inner._engines if k != provider]
        new_engines.append((provider, new_engine))
        inner._engines = new_engines
        inner._refresh_map()
        return

    inner_key = (
        getattr(inner, "engine_id", None)
        or getattr(app.state, "engine_name", None)
        or "default"
    )
    if inner_key == provider and (
        expected_host is None or getattr(inner, "_host", None) == expected_host
    ):
        return

    new_engine = _build_provider_engine(provider, host=host)
    if inner_key == provider:
        replacement = new_engine
        new_engine_name = provider
    else:
        replacement = MultiEngine([(inner_key, inner), (provider, new_engine)])
        new_engine_name = "multi"

    if parent is not None and attr is not None:
        setattr(parent, attr, replacement)
    else:
        app.state.engine = replacement
        agent = getattr(app.state, "agent", None)
        if agent is not None and getattr(agent, "_engine", None) is outer:
            agent._engine = replacement
    app.state.engine_name = new_engine_name


def _set_active_model(app: Any, model: str) -> None:
    app.state.model = model
    agent = getattr(app.state, "agent", None)
    if agent is not None and hasattr(agent, "_model"):
        agent._model = model


@router.post("/model/select")
async def select_assistant_model(
    body: ModelSelectRequest, request: Request
) -> Dict[str, Any]:
    """Select a local GGUF model (lazy-starting llama-server) or cloud API model.

    Switching to any cloud model (NIM, OpenAI, Anthropic, Gemini, OpenRouter,
    etc.) leaves llama-server warm for its configured idle window before the
    reaper frees GPU VRAM.
    """
    import asyncio

    raw_provider = (body.provider or "auto").strip().lower()
    if raw_provider in ("", "auto"):
        provider = _infer_provider(body.model)
    elif raw_provider in (
        "openai",
        "anthropic",
        "google",
        "gemini",
        "openrouter",
        "atlascloud",
        "minimax",
        "deepseek",
        "codex",
    ):
        provider = "cloud"
    else:
        provider = raw_provider

    launcher = get_llamacpp_launcher()

    if provider == "llamacpp":
        try:
            url = await asyncio.to_thread(
                launcher.ensure_running,
                body.model,
                context_preset=body.context_preset,
            )
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        await asyncio.to_thread(
            _ensure_provider_engine, request.app, "llamacpp", host=url
        )
        if launcher.active_model:
            _set_active_model(request.app, launcher.active_model)
        return {
            "provider": "llamacpp",
            "model": launcher.active_model,
            "is_cloud": False,
            "host": url,
            "context_preset": launcher.context_preset,
            "context_tokens": CONTEXT_PRESETS[launcher.context_preset],
        }

    if provider in ("nim", "cloud"):
        # Do NOT kill llama-server immediately — leave it warm for the idle reaper
        await asyncio.to_thread(_ensure_provider_engine, request.app, provider)
        _set_active_model(request.app, body.model)
        return {
            "provider": provider,
            "model": body.model,
            "is_cloud": True,
            "context_preset": "adequate",
        }

    raise HTTPException(status_code=400, detail=f"Unsupported provider: {body.provider!r}")


@router.post("/context")
async def set_context_preset(body: ContextPresetRequest) -> Dict[str, Any]:
    """Update local context window preset (low/medium/high/extra_high) or report 'adequate' for cloud."""
    if body.provider.strip().lower() != "llamacpp":
        return {"provider": body.provider, "preset": "adequate", "context_tokens": None}
    launcher = get_llamacpp_launcher()
    try:
        res = launcher.set_context_preset(body.preset)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"provider": "llamacpp", **res}


def compact_messages(
    messages: List[Dict[str, Any]],
    *,
    keep_recent: int = 4,
    summarizer=None,
) -> Dict[str, Any]:
    """Compact conversation history on demand (used by ``/compact`` and API)."""
    if len(messages) <= keep_recent + 1:
        return {
            "compacted": False,
            "original_count": len(messages),
            "new_count": len(messages),
            "messages": messages,
        }

    system_msgs = [m for m in messages if m.get("role") == "system"]
    non_system = [m for m in messages if m.get("role") != "system"]
    if len(non_system) <= keep_recent:
        return {
            "compacted": False,
            "original_count": len(messages),
            "new_count": len(messages),
            "messages": messages,
        }

    older = non_system[:-keep_recent]
    recent = non_system[-keep_recent:]

    transcript_lines = []
    for m in older:
        role = m.get("role", "user")
        content = str(m.get("content", "")).strip()
        if content:
            transcript_lines.append(f"{role}: {content[:400]}")
    transcript = "\n".join(transcript_lines)

    summary_text = ""
    if callable(summarizer):
        try:
            summary_text = str(summarizer(transcript)).strip()
        except Exception as exc:
            logger.debug("LLM compaction summarizer fallback: %s", exc)

    if not summary_text:
        # Deterministic extractive fallback when no engine is active
        bullets = [f"- {line[:180]}" for line in transcript_lines[-8:]]
        summary_text = "Compacted conversation summary:\n" + "\n".join(bullets)

    summary_msg = {
        "role": "system",
        "content": f"[Compacted context from {len(older)} earlier messages]\n{summary_text}",
    }
    compacted = [*system_msgs, summary_msg, *recent]
    return {
        "compacted": True,
        "original_count": len(messages),
        "new_count": len(compacted),
        "dropped_messages": len(older),
        "messages": compacted,
    }


@router.post("/compact")
async def compact_conversation(body: CompactRequest, request: Request) -> Dict[str, Any]:
    """Compact conversation history on demand (/compact)."""
    engine = getattr(request.app.state, "engine", None)
    model_name = body.model or getattr(request.app.state, "model", "")

    def _llm_summarize(transcript: str) -> str:
        if engine is None or not model_name:
            return ""
        from openjarvis.core.types import Message, Role

        resp = engine.generate(
            [
                Message(
                    role=Role.SYSTEM,
                    content="Summarize the earlier conversation concisely, preserving key facts, file paths, and decisions.",
                ),
                Message(role=Role.USER, content=transcript[:12000]),
            ],
            model=model_name,
            max_tokens=512,
        )
        if isinstance(resp, dict):
            return str(resp.get("content") or "")
        return getattr(resp, "content", "") or ""

    return compact_messages(
        body.messages,
        keep_recent=body.keep_recent,
        summarizer=_llm_summarize if engine is not None else None,
    )


__all__ = ["compact_messages", "ensure_model_provider_for_request", "router"]
