"""Assistant-specific routes: local llama.cpp lifecycle, context presets,
multi-key NVIDIA NIM model listing, and on-demand /compact conversation compaction.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from openjarvis.engine.llamacpp_launcher import (
    CONTEXT_PRESETS,
    get_llamacpp_launcher,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/assistant", tags=["assistant"])


class ModelSelectRequest(BaseModel):
    provider: str = Field(..., description="'llamacpp' (local) or 'nim' (cloud)")
    model: str = Field(..., description="Local .gguf filename or NVIDIA NIM model ID")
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


@router.get("/models")
async def list_assistant_models() -> Dict[str, Any]:
    """List local GGUF models, configured NVIDIA NIM models, and active context state."""
    launcher = get_llamacpp_launcher()
    from openjarvis.engine.nim import list_configured_nim_models

    st = launcher.status()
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
            "provider": "nim",
            "models": list_configured_nim_models(),
            "context_label": "adequate",
        },
    }


@router.post("/model/select")
async def select_assistant_model(body: ModelSelectRequest, request: Request) -> Dict[str, Any]:
    """Select a local GGUF model (lazy-starting llama-server) or cloud NIM model.

    Switching to cloud NIM leaves llama-server warm for its configured 10-minute
    idle window before the reaper frees GPU VRAM.
    """
    import asyncio

    provider = body.provider.strip().lower()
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
        if launcher.active_model:
            request.app.state.model = launcher.active_model
        return {
            "provider": "llamacpp",
            "model": launcher.active_model,
            "is_cloud": False,
            "host": url,
            "context_preset": launcher.context_preset,
            "context_tokens": CONTEXT_PRESETS[launcher.context_preset],
        }

    if provider == "nim":
        # Do NOT kill llama-server immediately — leave it warm for the 10-min idle reaper
        request.app.state.model = body.model
        return {
            "provider": "nim",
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


__all__ = ["compact_messages", "router"]
