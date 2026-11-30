"""Managed lazy launcher for local llama.cpp ``llama-server``.

Starts ``./llama.cpp/build/bin/llama-server`` lazily only when a local ``.gguf``
model from ``./models/`` is selected, applies KV-cache quantization and GPU
offload flags, authenticates with ``--api-key``, isolates subprocess env vars,
and keeps the server warm for ``idle_timeout_seconds`` (default 600s = 10 min)
before stopping it to free GPU VRAM.
"""

from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from openjarvis.core.env_loader import find_repo_root, load_repo_dotenv

logger = logging.getLogger(__name__)

CONTEXT_PRESETS: Dict[str, int] = {
    "low": 4096,
    "medium": 8192,
    "high": 16384,
    "extra_high": 32768,
}

# Only minimal runtime/GPU env vars are forwarded to llama-server — never NIM
# keys or OPENJARVIS_API_KEY.
_SAFE_SUBPROCESS_ENV_KEYS = (
    "PATH",
    "HOME",
    "USER",
    "LANG",
    "LC_ALL",
    "LD_LIBRARY_PATH",
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "VK_ICD_FILENAMES",
    "GGML_VK_VISIBLE_DEVICES",
    "XDG_RUNTIME_DIR",
)


def resolve_context_tokens(preset: str) -> int:
    key = preset.strip().lower().replace("-", "_").replace(" ", "_")
    if key not in CONTEXT_PRESETS:
        raise ValueError(
            f"Unknown context preset {preset!r}. Choose from: {', '.join(CONTEXT_PRESETS)}"
        )
    return CONTEXT_PRESETS[key]


class LlamaCppLauncher:
    """Lazy, warm-idle-reaping process manager for ``llama.cpp/build/bin/llama-server``."""

    def __init__(
        self,
        *,
        repo_root: Optional[Path] = None,
        binary_path: Optional[Path] = None,
        models_dir: Optional[Path] = None,
        port: Optional[int] = None,
        idle_timeout_seconds: Optional[int] = None,
        api_key: Optional[str] = None,
    ) -> None:
        load_repo_dotenv()
        self._root = (repo_root or find_repo_root()).resolve()
        env_bin = os.environ.get("LLAMA_BINARY_PATH", "").strip()
        self._binary = (
            Path(binary_path)
            if binary_path
            else (self._root / env_bin if env_bin else self._root / "llama.cpp/build/bin/llama-server")
        ).resolve()
        env_models = os.environ.get("LLAMA_MODELS_DIR", "").strip()
        self._models_dir = (
            Path(models_dir)
            if models_dir
            else (self._root / env_models if env_models else self._root / "models")
        ).resolve()
        self._port = int(port or os.environ.get("LLAMA_PORT", "8080"))
        self._idle_timeout = int(
            idle_timeout_seconds
            if idle_timeout_seconds is not None
            else os.environ.get("LLAMA_IDLE_TIMEOUT_SECONDS", "600")
        )
        self._api_key = (
            api_key if api_key is not None else os.environ.get("LLAMA_API_KEY", "").strip()
        )
        self._context_preset = os.environ.get("LLAMA_CONTEXT_PRESET", "medium").strip().lower()
        if self._context_preset not in CONTEXT_PRESETS:
            self._context_preset = "medium"

        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._active_model: Optional[str] = None
        self._active_ctx: Optional[int] = None
        self._last_used: float = 0.0
        self._reaper_stop = threading.Event()
        self._reaper_thread: Optional[threading.Thread] = None

    @property
    def host_url(self) -> str:
        return f"http://127.0.0.1:{self._port}"

    @property
    def active_model(self) -> Optional[str]:
        return self._active_model

    @property
    def context_preset(self) -> str:
        return self._context_preset

    def list_local_models(self) -> List[str]:
        """Return sorted ``.gguf`` filenames available under ``models/``."""
        if not self._models_dir.is_dir():
            return []
        return sorted(p.name for p in self._models_dir.glob("*.gguf") if p.is_file())

    def has_local_model(self, model_name: str) -> bool:
        """Return True if *model_name* resolves to an existing ``.gguf`` under ``models/``."""
        if not model_name:
            return False
        clean = Path(model_name).name
        if not clean.endswith(".gguf"):
            clean = f"{clean}.gguf"
        candidate = (self._models_dir / clean).resolve()
        return candidate.is_relative_to(self._models_dir) and candidate.is_file()

    def is_reachable(self) -> bool:
        """Return True if a ``llama-server`` is already healthy at ``host_url``."""
        import urllib.request

        req = urllib.request.Request(f"{self.host_url}/health")
        if self._api_key:
            req.add_header("Authorization", f"Bearer {self._api_key}")
        try:
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                return resp.status == 200
        except Exception:
            return False

    def resolve_model_path(self, model_name: str) -> Path:
        """Resolve *model_name* safely inside ``models/`` (rejecting path traversal)."""
        clean = Path(model_name).name
        if not clean.endswith(".gguf"):
            clean = f"{clean}.gguf"
        candidate = (self._models_dir / clean).resolve()
        if not candidate.is_relative_to(self._models_dir):
            raise ValueError(f"Model path escapes models/: {model_name}")
        if not candidate.is_file():
            raise FileNotFoundError(f"Local GGUF model not found: {candidate}")
        return candidate

    def build_command(self, model_path: Path, ctx_size: int) -> List[str]:
        """Build the hardened ``llama-server`` argv list."""
        cmd = [
            str(self._binary),
            "-m",
            str(model_path),
            "--alias",
            model_path.name,
            "-ngl",
            "99",
            "-c",
            str(ctx_size),
            "-np",
            "1",
            "-fa",
            "on",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "-b",
            "2048",
            "-ub",
            "1024",
            "--jinja",
            "--host",
            "127.0.0.1",
            "--port",
            str(self._port),
        ]
        if self._api_key:
            cmd.extend(["--api-key", self._api_key])
        return cmd

    def _safe_env(self) -> Dict[str, str]:
        return {k: os.environ[k] for k in _SAFE_SUBPROCESS_ENV_KEYS if k in os.environ}

    def set_context_preset(self, preset: str) -> Dict[str, Any]:
        """Update local context preset; restarts llama-server immediately if warm."""
        ctx_tokens = resolve_context_tokens(preset)
        norm = preset.strip().lower().replace("-", "_").replace(" ", "_")
        with self._lock:
            self._context_preset = norm
            running = self._proc is not None and self._proc.poll() is None
            model = self._active_model
        if running and model:
            self.ensure_running(model, context_preset=norm)
        return {"preset": norm, "context_tokens": ctx_tokens, "restarted": bool(running and model)}

    def touch(self) -> None:
        """Reset the 10-minute warm-idle timer on local inference activity."""
        with self._lock:
            self._last_used = time.monotonic()

    def ensure_running(
        self,
        model_name: str,
        *,
        context_preset: Optional[str] = None,
    ) -> str:
        """Lazily start or switch ``llama-server`` to *model_name* and return its base URL."""
        preset = (context_preset or self._context_preset).strip().lower().replace("-", "_").replace(" ", "_")
        ctx_size = resolve_context_tokens(preset)
        model_path = self.resolve_model_path(model_name)

        with self._lock:
            self._context_preset = preset
            self._last_used = time.monotonic()
            if (
                self._proc is not None
                and self._proc.poll() is None
                and self._active_model == model_path.name
                and self._active_ctx == ctx_size
            ):
                return self.host_url

            self._stop_locked()

            if not self._binary.is_file():
                raise FileNotFoundError(
                    f"llama-server binary not found at {self._binary}. "
                    "Compile llama.cpp in ./llama.cpp first."
                )

            cmd = self.build_command(model_path, ctx_size)
            logger.info(
                "Starting llama-server lazily: model=%s ctx=%d port=%d",
                model_path.name,
                ctx_size,
                self._port,
            )
            state_dir = self._root / ".assistant"
            state_dir.mkdir(parents=True, exist_ok=True)
            try:
                if os.name == "posix":
                    os.chmod(state_dir, 0o700)
            except OSError:
                pass
            log_path = state_dir / "llama-server.log"
            log_file = open(log_path, "ab")
            try:
                self._proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=log_file,
                    env=self._safe_env(),
                )
            finally:
                log_file.close()
            self._active_model = model_path.name
            self._active_ctx = ctx_size
            self._start_reaper_locked()
            proc = self._proc

        self._wait_until_ready(proc)
        return self.host_url

    def _wait_until_ready(self, proc: subprocess.Popen[bytes], timeout: float = 30.0) -> None:
        """Poll ``llama-server`` ``/health`` until ready (200) or process exits."""
        import urllib.error
        import urllib.request

        deadline = time.monotonic() + timeout
        req = urllib.request.Request(f"{self.host_url}/health")
        if self._api_key:
            req.add_header("Authorization", f"Bearer {self._api_key}")
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return
            try:
                with urllib.request.urlopen(req, timeout=1.0) as resp:
                    if resp.status == 200:
                        return
            except urllib.error.HTTPError as exc:
                # 503 = llama-server is still loading model weights into VRAM
                if exc.code != 503:
                    return
            except Exception:
                pass
            time.sleep(0.25)

    def _start_reaper_locked(self) -> None:
        if self._reaper_thread is not None and self._reaper_thread.is_alive():
            return
        self._reaper_stop.clear()

        def _reaper_loop() -> None:
            while not self._reaper_stop.wait(timeout=15.0):
                with self._lock:
                    if self._proc is None or self._proc.poll() is not None:
                        continue
                    idle_for = time.monotonic() - self._last_used
                    if idle_for >= self._idle_timeout:
                        logger.info(
                            "Stopping idle llama-server after %.0fs to free GPU VRAM (model=%s)",
                            idle_for,
                            self._active_model,
                        )
                        self._stop_locked()

        self._reaper_thread = threading.Thread(
            target=_reaper_loop,
            daemon=True,
            name="llama-cpp-idle-reaper",
        )
        self._reaper_thread.start()

    def _stop_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._active_model = None
        self._active_ctx = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except OSError:
                    pass

    def stop(self) -> None:
        """Stop ``llama-server`` and its idle reaper cleanly."""
        self._reaper_stop.set()
        with self._lock:
            self._stop_locked()

    def status(self) -> Dict[str, Any]:
        with self._lock:
            running = self._proc is not None and self._proc.poll() is None
            idle_sec = round(time.monotonic() - self._last_used, 1) if running else 0.0
            return {
                "running": running,
                "host": self.host_url,
                "active_model": self._active_model if running else None,
                "context_preset": self._context_preset,
                "context_tokens": CONTEXT_PRESETS[self._context_preset],
                "idle_seconds": idle_sec,
                "idle_timeout_seconds": self._idle_timeout,
                "available_models": self.list_local_models(),
            }


_LAUNCHER: Optional[LlamaCppLauncher] = None


def get_llamacpp_launcher() -> LlamaCppLauncher:
    global _LAUNCHER
    if _LAUNCHER is None:
        _LAUNCHER = LlamaCppLauncher()
    return _LAUNCHER


def _is_cloud_model_id(model: str) -> bool:
    if not model:
        return False
    try:
        from openjarvis.engine.nim import list_configured_nim_models

        if model in list_configured_nim_models():
            return True
    except Exception:
        pass
    try:
        from openjarvis.server.cloud_router import is_cloud_model

        if is_cloud_model(model):
            return True
    except Exception:
        pass
    return False


def bootstrap_default_llamacpp(
    model: Optional[str] = None,
    *,
    engine_key: Optional[str] = None,
    default_engine: str = "llamacpp",
) -> Optional[str]:
    """Lazily start root ``./llama.cpp`` if it is the preferred local engine.

    Returns the ``llama-server`` URL when ready (or already reachable), or
    ``None`` when another engine was explicitly requested, the target model is
    a cloud model, or no binary/GGUF model exists in the repository root.
    """
    if engine_key not in (None, "llamacpp"):
        return None
    if engine_key is None and default_engine != "llamacpp":
        return None
    if engine_key is None and model and _is_cloud_model_id(model):
        return None

    launcher = get_llamacpp_launcher()
    if launcher.is_reachable():
        launcher.touch()
        return launcher.host_url

    local_ggufs = launcher.list_local_models()
    if not local_ggufs or not launcher._binary.is_file():
        return None

    target_gguf = (
        Path(model).name
        if model and launcher.has_local_model(model)
        else local_ggufs[0]
    )
    return launcher.ensure_running(target_gguf)


__all__ = [
    "CONTEXT_PRESETS",
    "LlamaCppLauncher",
    "bootstrap_default_llamacpp",
    "get_llamacpp_launcher",
    "resolve_context_tokens",
]
