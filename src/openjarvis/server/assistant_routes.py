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

from openjarvis.core.model_capabilities import is_non_chat_model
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
        description="'llamacpp' (local), 'nim' (NIM), 'cloud' (API), or 'auto'",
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
    messages: List[Dict[str, Any]] = Field(
        ..., description="Conversation messages to compact"
    )
    keep_recent: int = Field(default=4, ge=1, le=20)
    model: Optional[str] = None


class CloudKeyUpsertRequest(BaseModel):
    key_name: str = Field(..., description="Cloud provider environment key name")
    key_value: str = Field(..., description="API key value")


class AssistantSettingsPatch(BaseModel):
    telegram_default_model: Optional[str] = None


_WRITABLE_CLOUD_KEYS = frozenset(
    {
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
    }
)


def _parse_env_file(path: Any) -> Dict[str, str]:
    """Parse KEY=VALUE pairs from a dotenv-style file (supports multi-line quotes)."""
    from pathlib import Path

    p = Path(path)
    if not p.is_file():
        return {}
    result: Dict[str, str] = {}
    try:
        lines = p.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    i = 0
    while i < len(lines):
        raw = lines[i].strip()
        i += 1
        if not raw or raw.startswith("#") or "=" not in raw:
            continue
        k, v = raw.split("=", 1)
        key = k.strip()
        val = v.strip()
        if val and val[0] in ("'", '"'):
            quote = val[0]
            if len(val) >= 2 and val.endswith(quote):
                val = val[1:-1]
            else:
                buf = [val[1:]]
                while i < len(lines):
                    nxt = lines[i]
                    i += 1
                    if nxt.rstrip().endswith(quote):
                        buf.append(nxt.rstrip()[:-1])
                        break
                    buf.append(nxt)
                val = "\n".join(buf)
        result[key] = val
    return result


def _repo_dotenv_keys() -> Dict[str, str]:
    """Return non-empty key values defined directly in the repository ``.env`` file."""
    from openjarvis.core.env_loader import find_repo_root

    env_path = find_repo_root() / ".env"
    parsed = _parse_env_file(env_path)
    return {k: v for k, v in parsed.items() if v.strip()}


def _cloud_keys_file() -> Any:
    from openjarvis.core.paths import get_config_dir

    return get_config_dir() / "cloud-keys.env"


def _write_cloud_keys_file(keys: Dict[str, str]) -> None:
    """Atomically write ``.assistant/cloud-keys.env`` with ``0o600`` permissions."""
    import tempfile
    from pathlib import Path

    target: Path = _cloud_keys_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{k}={v}\n" for k, v in sorted(keys.items()) if v.strip()]
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=".cloud-keys.", suffix=".tmp"
    )
    try:
        if os.name == "posix":
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.writelines(lines)
        os.replace(tmp_name, target)
        if os.name == "posix":
            os.chmod(target, 0o600)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _collect_cloud_key_details() -> Dict[str, Dict[str, Any]]:
    """Return provenance and lock status for each supported cloud API key."""
    from openjarvis.core.env_loader import load_repo_dotenv
    from openjarvis.engine.nim import list_configured_nim_models

    load_repo_dotenv()
    dotenv_keys = _repo_dotenv_keys()
    file_keys = _parse_env_file(_cloud_keys_file())
    details: Dict[str, Dict[str, Any]] = {}
    for name in _CLOUD_KEY_ENV_NAMES:
        if name == "NIM_MODEL_KEYS":
            has_nim_models = bool(list_configured_nim_models())
            in_dotenv = bool(dotenv_keys.get("NIM_MODEL_KEYS"))
            details[name] = {
                "set": has_nim_models,
                "source": "env" if (in_dotenv or has_nim_models) else "none",
                "locked": True,
            }
            continue
        if dotenv_keys.get(name):
            details[name] = {"set": True, "source": "env", "locked": True}
        elif file_keys.get(name):
            details[name] = {"set": True, "source": "file", "locked": False}
        elif os.environ.get(name, "").strip():
            details[name] = {"set": True, "source": "env", "locked": True}
        else:
            details[name] = {"set": False, "source": "none", "locked": False}
    if details.get("GOOGLE_API_KEY", {}).get("set") and not details.get(
        "GEMINI_API_KEY", {}
    ).get("set"):
        details["GEMINI_API_KEY"] = dict(details["GOOGLE_API_KEY"])
    return details


def _collect_cloud_key_status() -> Dict[str, bool]:
    """Return boolean availability for every supported cloud API key (never secrets)."""
    details = _collect_cloud_key_details()
    return {k: bool(v["set"]) for k, v in details.items()}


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
            "models": list(_ANTHROPIC_MODELS)
            if key_status.get("ANTHROPIC_API_KEY")
            else [],
        },
        "google": {
            "provider": "cloud",
            "label": "Google Gemini",
            "connected": bool(
                key_status.get("GEMINI_API_KEY") or key_status.get("GOOGLE_API_KEY")
            ),
            "models": list(_GOOGLE_MODELS)
            if (key_status.get("GEMINI_API_KEY") or key_status.get("GOOGLE_API_KEY"))
            else [],
        },
        "openrouter": {
            "provider": "cloud",
            "label": "OpenRouter",
            "connected": bool(key_status.get("OPENROUTER_API_KEY")),
            "models": list(_OPENROUTER_POPULAR)
            if key_status.get("OPENROUTER_API_KEY")
            else [],
        },
        "atlascloud": {
            "provider": "cloud",
            "label": "Atlas Cloud",
            "connected": bool(key_status.get("ATLASCLOUD_API_KEY")),
            "models": list(_ATLASCLOUD_POPULAR)
            if key_status.get("ATLASCLOUD_API_KEY")
            else [],
        },
        "minimax": {
            "provider": "cloud",
            "label": "MiniMax",
            "connected": bool(key_status.get("MINIMAX_API_KEY")),
            "models": list(_MINIMAX_MODELS)
            if key_status.get("MINIMAX_API_KEY")
            else [],
        },
        "deepseek": {
            "provider": "cloud",
            "label": "DeepSeek",
            "connected": bool(key_status.get("DEEPSEEK_API_KEY")),
            "models": list(_DEEPSEEK_MODELS)
            if key_status.get("DEEPSEEK_API_KEY")
            else [],
        },
        "codex": {
            "provider": "cloud",
            "label": "OpenAI Codex",
            "connected": bool(key_status.get("OPENAI_CODEX_API_KEY")),
            "models": list(_CODEX_MODELS)
            if key_status.get("OPENAI_CODEX_API_KEY")
            else [],
        },
    }
    return providers


@router.get("/cloud/status")
async def get_cloud_status() -> Dict[str, Any]:
    """Return boolean key status, lock provenance, and configured cloud providers."""
    details = _collect_cloud_key_details()
    return {
        "keys": {k: bool(v["set"]) for k, v in details.items()},
        "key_details": details,
        "providers": _collect_configured_cloud_providers(),
    }


@router.post("/cloud/keys")
async def upsert_cloud_key(body: CloudKeyUpsertRequest) -> Dict[str, Any]:
    """Persist a cloud API key to ``.assistant/cloud-keys.env`` (0o600).

    Strictly enforces ``.env`` precedence: keys present in ``.env`` return HTTP 409.
    """
    key_name = body.key_name.strip().upper()
    key_value = body.key_value.strip()
    if key_name not in _WRITABLE_CLOUD_KEYS:
        raise HTTPException(
            status_code=400, detail=f"Unsupported or read-only cloud key: {key_name}"
        )
    if not key_value:
        raise HTTPException(status_code=400, detail="API key value cannot be empty")
    if _repo_dotenv_keys().get(key_name):
        raise HTTPException(
            status_code=409,
            detail=f"{key_name} is managed in .env — edit .env directly.",
        )

    file_keys = _parse_env_file(_cloud_keys_file())
    file_keys[key_name] = key_value
    _write_cloud_keys_file(file_keys)
    os.environ[key_name] = key_value
    return {"status": "saved", "key_name": key_name, "source": "file"}


@router.delete("/cloud/keys/{key_name}")
async def delete_cloud_key(key_name: str) -> Dict[str, Any]:
    """Delete a cloud API key stored in ``.assistant/cloud-keys.env``."""
    norm = key_name.strip().upper()
    if norm not in _WRITABLE_CLOUD_KEYS:
        raise HTTPException(
            status_code=400, detail=f"Unsupported or read-only cloud key: {norm}"
        )
    if _repo_dotenv_keys().get(norm):
        raise HTTPException(
            status_code=409,
            detail=f"{norm} is managed in .env — edit .env directly.",
        )

    file_keys = _parse_env_file(_cloud_keys_file())
    file_keys.pop(norm, None)
    _write_cloud_keys_file(file_keys)
    os.environ.pop(norm, None)
    return {"status": "deleted", "key_name": norm}


def _read_assistant_toml_section() -> Dict[str, Any]:
    import tomlkit

    from openjarvis.core.paths import get_config_path

    cfg_path = get_config_path()
    if not cfg_path.is_file():
        return {}
    try:
        doc = tomlkit.parse(cfg_path.read_text(encoding="utf-8"))
        sec = doc.get("assistant")
        return dict(sec) if isinstance(sec, dict) else {}
    except Exception:
        return {}


def _write_assistant_toml_section(updates: Dict[str, Any]) -> None:
    import tempfile
    from pathlib import Path

    import tomlkit

    from openjarvis.core.paths import get_config_path

    cfg_path = get_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    doc = (
        tomlkit.parse(cfg_path.read_text(encoding="utf-8"))
        if cfg_path.is_file()
        else tomlkit.document()
    )
    if "assistant" not in doc:
        doc.add("assistant", tomlkit.table())
    for k, v in updates.items():
        if v is not None:
            doc["assistant"][k] = v
    tmp: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=cfg_path.parent, delete=False
        ) as handle:
            tmp = Path(handle.name)
            handle.write(tomlkit.dumps(doc))
        tmp.replace(cfg_path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


@router.get("/settings")
async def get_assistant_settings() -> Dict[str, Any]:
    """Return local runtime paths, version, llama port, and Telegram default model."""
    from pathlib import Path

    import openjarvis
    from openjarvis.core.env_loader import find_repo_root
    from openjarvis.core.paths import get_config_dir

    sec = _read_assistant_toml_section()
    launcher = get_llamacpp_launcher()
    ws_env = os.environ.get("OPENJARVIS_WORKSPACE_DIR", "").strip()
    workspace_dir = (
        Path(ws_env).expanduser().resolve()
        if ws_env
        else (find_repo_root() / "workspace").resolve()
    )
    return {
        "version": getattr(openjarvis, "__version__", "0.0.0"),
        "assistant_dir": str(get_config_dir()),
        "workspace_dir": str(workspace_dir),
        "llama_port": launcher.port,
        "telegram_default_model": str(sec.get("telegram_default_model", "") or ""),
    }


@router.patch("/settings")
async def patch_assistant_settings(body: AssistantSettingsPatch) -> Dict[str, Any]:
    """Persist assistant-level UI settings (such as Telegram pinned default model)."""
    updates: Dict[str, Any] = {}
    if body.telegram_default_model is not None:
        updates["telegram_default_model"] = body.telegram_default_model.strip()
    if updates:
        _write_assistant_toml_section(updates)
    return await get_assistant_settings()


@router.get("/models")
async def list_assistant_models(request: Request) -> Dict[str, Any]:
    """List local GGUF models, configured cloud API models, and context state."""
    launcher = get_llamacpp_launcher()
    st = launcher.status()
    providers = _collect_configured_cloud_providers()
    key_status = _collect_cloud_key_status()

    # Include live discovered NIM models (e.g. when global NIM_API_KEY is used
    # without per-model NIM_MODEL_KEYS entries).
    try:
        import asyncio

        from openjarvis.engine.multi import MultiEngine

        outer = getattr(request.app.state, "engine", None)
        _, _, inner = _unwrap_engine(outer)
        discovered_nim: List[str] = []
        if isinstance(inner, MultiEngine):
            nim_eng = next(
                (eng for key, eng in inner._engines if key == "nim"), None
            )
            if nim_eng is not None:
                discovered_nim = [
                    str(m)
                    for m in (
                        await asyncio.wait_for(
                            asyncio.to_thread(nim_eng.list_models), timeout=4.5
                        )
                        or []
                    )
                ]
            else:
                if not inner._model_key_map:
                    inner._refresh_map()
                discovered_nim = [
                    mid for mid, key in inner._model_key_map.items() if key == "nim"
                ]
        elif getattr(inner, "engine_id", "") == "nim":
            discovered_nim = [
                str(m)
                for m in (
                    await asyncio.wait_for(
                        asyncio.to_thread(inner.list_models), timeout=4.5
                    )
                    or []
                )
            ]
        discovered_nim = [m for m in discovered_nim if not is_non_chat_model(m)]
        if discovered_nim and "nim" in providers:
            existing_nim = providers["nim"]["models"]
            seen_nim = set(existing_nim)
            merged_nim = list(existing_nim) + [
                m for m in discovered_nim if m not in seen_nim
            ]
            providers["nim"]["models"] = merged_nim
            providers["nim"]["connected"] = True
    except Exception:
        pass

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
            "port": st.get("port", 8080),
            "models": st["available_models"],
            "active_model": st["active_model"],
            "running": st["running"],
            "reloading": st.get("reloading", False),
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
    """Populate cloud keys from repo ``.env`` and ``cloud-keys.env`` when missing."""
    from openjarvis.server.cloud_router import _load_keys

    for dk, dv in _repo_dotenv_keys().items():
        if dk in _WRITABLE_CLOUD_KEYS and dv and not os.environ.get(dk):
            os.environ[dk] = dv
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


def _is_global_nim_model(model: str) -> bool:
    """Return True if *model* looks like an ``org/model`` NIM ID with NIM key set."""
    if (
        "/" not in model
        or model.endswith(".gguf")
        or model.startswith(("openrouter/", "atlascloud/", "codex/"))
    ):
        return False
    _inject_cloud_env_from_files()
    return bool(os.environ.get("NIM_API_KEY", "").strip())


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
    if _is_global_nim_model(model):
        try:
            from openjarvis.server.cloud_router import get_provider

            if get_provider(model) in (None, "openrouter"):
                return "nim"
        except Exception:
            return "nim"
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

    if _is_global_nim_model(model):
        try:
            from openjarvis.server.cloud_router import get_provider

            if get_provider(model) in (None, "openrouter"):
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
            return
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

    raise HTTPException(
        status_code=400, detail=f"Unsupported provider: {body.provider!r}"
    )


@router.post("/context")
async def set_context_preset(body: ContextPresetRequest) -> Dict[str, Any]:
    """Update local context preset (low..extra_high) or 'adequate' for cloud."""
    if body.provider.strip().lower() != "llamacpp":
        return {
            "provider": body.provider,
            "preset": "adequate",
            "context_tokens": None,
        }
    launcher = get_llamacpp_launcher()
    try:
        res = await launcher.async_set_context_preset(body.preset)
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
        "content": (
            f"[Compacted context from {len(older)} earlier messages]\n{summary_text}"
        ),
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
async def compact_conversation(
    body: CompactRequest, request: Request
) -> Dict[str, Any]:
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
                    content=(
                        "Summarize the earlier conversation concisely, "
                        "preserving key facts, file paths, and decisions."
                    ),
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
