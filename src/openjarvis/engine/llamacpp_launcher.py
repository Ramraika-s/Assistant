"""Managed lazy launcher for local llama.cpp ``llama-server``.

Starts ``./llama.cpp/build/bin/llama-server`` lazily only when a local ``.gguf``
model from ``./models/`` is selected, applies KV-cache quantization and GPU
offload flags, authenticates with ``--api-key``, isolates subprocess env vars,
and keeps the server warm for ``idle_timeout_seconds`` (default 600s = 10 min)
before stopping it to free GPU VRAM.
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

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
            f"Unknown context preset {preset!r}. "
            f"Choose from: {', '.join(CONTEXT_PRESETS)}"
        )
    return CONTEXT_PRESETS[key]


_TTM_PAGES_LIMIT_PATH = Path("/sys/module/ttm/parameters/pages_limit")
_MIN_RECOMMENDED_GTT_PAGES = 5_500_000  # ~21 GiB (target 24 GiB via grubby)


def check_ttm_gtt_headroom(
    path: Path = _TTM_PAGES_LIMIT_PATH,
) -> Optional[int]:
    """Warn on Linux if AMD GTT headroom is still at default (~15.3 GiB)."""
    if not path.is_file():
        return None
    try:
        pages = int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    if pages < _MIN_RECOMMENDED_GTT_PAGES:
        gib = (pages * 4096) / (1024**3)
        logger.warning(
            "TTM GTT pages_limit is %d (~%.1f GiB, default ~15.3 GiB). "
            "Consider bumping GTT headroom (e.g. 24 GiB via grubby) for large contexts "
            "alongside local retrieval models.",
            pages,
            gib,
        )
    return pages


class LlamaStreamGate:
    """Asyncio-safe coordinator for :8080 streams, reloads, and local extraction.

    - Multiple chat streams can be tracked concurrently; a pending context reload
      waits asynchronously for active chat streams to finish draining before
      restarting :8080 (never blocking the FastAPI event loop).
    - Queued background extraction waits asynchronously until no chat stream or
      context reload is active, then holds a non-chat turn on :8080.
    """

    def __init__(self) -> None:
        self._active_streams: int = 0
        self._reloading: bool = False
        self._extraction_running: bool = False
        self._state_lock = threading.Lock()
        self._cond: Optional[asyncio.Condition] = None
        self._cond_loop: Optional[asyncio.AbstractEventLoop] = None

    def _get_cond(self) -> asyncio.Condition:
        loop = asyncio.get_running_loop()
        if self._cond is None or self._cond_loop is not loop:
            self._cond = asyncio.Condition()
            self._cond_loop = loop
        return self._cond

    @property
    def reloading(self) -> bool:
        with self._state_lock:
            return self._reloading

    @property
    def active_streams(self) -> int:
        with self._state_lock:
            return self._active_streams

    @asynccontextmanager
    async def chat_stream(self) -> AsyncIterator[None]:
        cond = self._get_cond()
        async with cond:
            while self._reloading:
                await cond.wait()
            with self._state_lock:
                self._active_streams += 1
        try:
            yield
        finally:
            async with cond:
                with self._state_lock:
                    self._active_streams = max(0, self._active_streams - 1)
                cond.notify_all()

    @asynccontextmanager
    async def context_reload(self) -> AsyncIterator[None]:
        cond = self._get_cond()
        async with cond:
            while self._reloading:
                await cond.wait()
            with self._state_lock:
                self._reloading = True
            while self._active_streams > 0 or self._extraction_running:
                await cond.wait()
        try:
            yield
        finally:
            async with cond:
                with self._state_lock:
                    self._reloading = False
                cond.notify_all()

    @asynccontextmanager
    async def background_extraction(self) -> AsyncIterator[None]:
        cond = self._get_cond()
        async with cond:
            while (
                self._active_streams > 0 or self._reloading or self._extraction_running
            ):
                await cond.wait()
            with self._state_lock:
                self._extraction_running = True
        try:
            yield
        finally:
            async with cond:
                with self._state_lock:
                    self._extraction_running = False
                cond.notify_all()


class LlamaCppLauncher:
    """Lazy, warm-idle-reaping process manager for ``llama-server``."""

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
            else (
                self._root / env_bin
                if env_bin
                else self._root / "llama.cpp/build/bin/llama-server"
            )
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
            api_key
            if api_key is not None
            else os.environ.get("LLAMA_API_KEY", "").strip()
        )
        self._context_preset = (
            os.environ.get("LLAMA_CONTEXT_PRESET", "medium").strip().lower()
        )
        if self._context_preset not in CONTEXT_PRESETS:
            self._context_preset = "medium"

        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._active_model: Optional[str] = None
        self._active_ctx: Optional[int] = None
        self._last_used: float = 0.0
        self._reaper_stop = threading.Event()
        self._reaper_thread: Optional[threading.Thread] = None
        self._stream_gate = LlamaStreamGate()

    @property
    def stream_gate(self) -> LlamaStreamGate:
        return self._stream_gate

    @property
    def port(self) -> int:
        return self._port

    @property
    def host_url(self) -> str:
        return f"http://127.0.0.1:{self._port}"

    @property
    def active_model(self) -> Optional[str]:
        return self._active_model

    @property
    def context_preset(self) -> str:
        return self._context_preset

    def _is_retrieval_model(self, model_name: str) -> bool:
        """Return True if *model_name* refers to a file under ``models/retrieval/``."""
        norm = str(model_name).replace("\\", "/").strip()
        if "retrieval/" in norm or norm.startswith("retrieval"):
            return True
        retrieval_dir = (self._models_dir / "retrieval").resolve()
        clean = Path(norm).name
        if not clean.endswith(".gguf"):
            clean = f"{clean}.gguf"
        if retrieval_dir.is_dir() and (retrieval_dir / clean).is_file():
            # Only treat as retrieval-only if it does NOT also exist directly in models/
            if not (self._models_dir / clean).is_file():
                return True
        return False

    def list_local_models(self) -> List[str]:
        """Return sorted chat ``.gguf`` filenames under ``models/`` (no retrieval)."""
        if not self._models_dir.is_dir():
            return []
        return sorted(
            p.name
            for p in self._models_dir.glob("*.gguf")
            if p.is_file() and p.parent.resolve() == self._models_dir
        )

    def has_local_model(self, model_name: str) -> bool:
        """Return True if *model_name* resolves to a chat ``.gguf`` in ``models/``."""
        if not model_name or self._is_retrieval_model(model_name):
            return False
        clean = Path(model_name).name
        if not clean.endswith(".gguf"):
            clean = f"{clean}.gguf"
        candidate = (self._models_dir / clean).resolve()
        return (
            candidate.parent == self._models_dir
            and candidate.is_relative_to(self._models_dir)
            and candidate.is_file()
        )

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
            "--cors-origins",
            "localhost",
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
        return {
            "preset": norm,
            "context_tokens": ctx_tokens,
            "restarted": bool(running and model),
        }

    async def async_set_context_preset(self, preset: str) -> Dict[str, Any]:
        """Gracefully drain active :8080 streams, then apply context preset."""
        ctx_tokens = resolve_context_tokens(preset)
        norm = preset.strip().lower().replace("-", "_").replace(" ", "_")
        async with self._stream_gate.context_reload():
            with self._lock:
                self._context_preset = norm
                running = self._proc is not None and self._proc.poll() is None
                model = self._active_model
            if running and model:
                await asyncio.to_thread(self.ensure_running, model, context_preset=norm)
        return {
            "preset": norm,
            "context_tokens": ctx_tokens,
            "restarted": bool(running and model),
        }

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
        """Lazily start or switch ``llama-server`` and return its base URL."""
        preset = (
            (context_preset or self._context_preset)
            .strip()
            .lower()
            .replace("-", "_")
            .replace(" ", "_")
        )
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

    def _wait_until_ready(
        self, proc: subprocess.Popen[bytes], timeout: float = 30.0
    ) -> None:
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
                            "Stopping idle llama-server after %.0fs "
                            "to free GPU VRAM (model=%s)",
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
                "reloading": self._stream_gate.reloading,
                "port": self._port,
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
    "LlamaStreamGate",
    "bootstrap_default_llamacpp",
    "check_ttm_gtt_headroom",
    "get_llamacpp_launcher",
    "resolve_context_tokens",
]
