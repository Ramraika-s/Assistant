"""Managed lazy llama-server daemons for local Qwen3-0.6B embeddings (:8081)
and reranking (:8082).

Both daemons:
- Bind strictly to 127.0.0.1 with ``--cors-origins localhost`` and ``--cache-ram 0``.
- Forward ``--api-key $LLAMA_API_KEY`` when set and send
  ``Authorization: Bearer $LLAMA_API_KEY`` on all ``/health``, ``/v1/embeddings``,
  and ``/v1/rerank`` requests.
- Start lazily on first use and terminate automatically after 10 minutes (600 s)
  of inactivity to free unified GPU/GTT memory.
"""

from __future__ import annotations

import logging
import math
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import httpx
import numpy as np

from openjarvis.core.env_loader import find_repo_root, load_repo_dotenv
from openjarvis.engine.llamacpp_launcher import _SAFE_SUBPROCESS_ENV_KEYS

logger = logging.getLogger(__name__)

QUERY_INSTRUCTION = (
    "Given a search query, retrieve relevant personal notes, memories, "
    "and documents that answer the query"
)
DEFAULT_EMBED_MODEL_FILE = "Qwen3-Embedding-0.6B-Q8_0.gguf"
DEFAULT_RERANK_MODEL_FILE = "qwen3-reranker-0.6b-q8_0.gguf"
DEFAULT_EMBED_ALIAS = "qwen3-embedding-0.6b"
DEFAULT_RERANK_ALIAS = "qwen3-reranker-0.6b"
MAX_EMBED_BATCH_ITEMS = 16
MAX_EMBED_BATCH_TOKENS = 6500  # safely under -ub 8192


def _estimate_tokens(text: str) -> int:
    """Fast conservative token estimate (~3.2 chars/token + whitespace floor)."""
    if not text:
        return 1
    return max(len(text.split()), (len(text) + 2) // 3, 1)


def slice_and_normalize_embedding(
    vec: Sequence[float], mrl_dim: int = 512
) -> np.ndarray:
    """Slice a Qwen3 MRL vector to *mrl_dim* and L2-normalize to unit float32."""
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("Embedding vector must be a non-empty 1-D array")
    if 0 < mrl_dim < arr.shape[0]:
        arr = arr[:mrl_dim]
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.astype(np.float32, copy=False)


def normalize_rerank_scores(scores: Sequence[float]) -> List[float]:
    """Batch-level reranker score normalization.

    Checks at the batch level whether any score falls outside ``[0, 1]``.
    If all scores are already in ``[0, 1]`` (native probabilities), returns
    them untouched; otherwise applies sigmoid consistently across the whole batch.
    """
    vals = [float(s) for s in scores]
    if not vals:
        return []
    if any(s < 0.0 or s > 1.0 for s in vals):
        out: List[float] = []
        for s in vals:
            if s >= 0:
                z = math.exp(-s)
                out.append(1.0 / (1.0 + z))
            else:
                z = math.exp(s)
                out.append(z / (1.0 + z))
        return out
    return vals


def build_batches(
    texts: Sequence[str],
    *,
    max_items: int = MAX_EMBED_BATCH_ITEMS,
    max_tokens: int = MAX_EMBED_BATCH_TOKENS,
) -> List[List[str]]:
    """Split *texts* into batches capped by both item count and estimated tokens."""
    batches: List[List[str]] = []
    current: List[str] = []
    cur_tokens = 0
    for text in texts:
        tok = _estimate_tokens(text)
        if current and (len(current) >= max_items or cur_tokens + tok > max_tokens):
            batches.append(current)
            current = []
            cur_tokens = 0
        current.append(text)
        cur_tokens += tok
    if current:
        batches.append(current)
    return batches


class _ManagedLlamaSidecar:
    """Base lazy-started, idle-reaped ``llama-server`` subprocess manager."""

    def __init__(
        self,
        *,
        name: str,
        port: int,
        model_path: Path,
        log_filename: str,
        repo_root: Optional[Path] = None,
        binary_path: Optional[Path] = None,
        idle_timeout_seconds: int = 600,
        api_key: Optional[str] = None,
    ) -> None:
        load_repo_dotenv()
        self._name = name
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
        self._port = int(port)
        self._model_path = model_path.resolve()
        self._log_filename = log_filename
        self._idle_timeout = int(idle_timeout_seconds)
        self._api_key = (
            api_key
            if api_key is not None
            else os.environ.get("LLAMA_API_KEY", "").strip()
        )
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._last_used: float = 0.0
        self._reaper_stop = threading.Event()
        self._reaper_thread: Optional[threading.Thread] = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._port}"

    @property
    def port(self) -> int:
        return self._port

    def _auth_headers(self) -> Dict[str, str]:
        if self._api_key:
            return {"Authorization": f"Bearer {self._api_key}"}
        return {}

    def _safe_env(self) -> Dict[str, str]:
        return {k: os.environ[k] for k in _SAFE_SUBPROCESS_ENV_KEYS if k in os.environ}

    def build_command(self) -> List[str]:
        raise NotImplementedError

    def is_available_on_disk(self) -> bool:
        return self._binary.is_file() and self._model_path.is_file()

    def is_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def is_healthy(self, timeout: float = 1.5) -> bool:
        try:
            resp = httpx.get(
                f"{self.base_url}/health",
                headers=self._auth_headers(),
                timeout=timeout,
            )
            return resp.status_code == 200
        except Exception:
            return False

    def touch(self) -> None:
        with self._lock:
            self._last_used = time.monotonic()

    def ensure_running(self, timeout: float = 45.0) -> str:
        with self._lock:
            self._last_used = time.monotonic()
            if self._proc is not None and self._proc.poll() is None:
                return self.base_url

        if self.is_healthy(timeout=1.0):
            self.touch()
            return self.base_url

        with self._lock:
            self._last_used = time.monotonic()
            if self._proc is not None and self._proc.poll() is None:
                return self.base_url
            if not self._binary.is_file():
                raise FileNotFoundError(
                    f"llama-server binary not found: {self._binary}"
                )
            if not self._model_path.is_file():
                raise FileNotFoundError(
                    f"Retrieval model not found: {self._model_path}"
                )

            cmd = self.build_command()
            logger.info(
                "Starting %s daemon lazily on port %d (%s)",
                self._name,
                self._port,
                self._model_path.name,
            )
            from openjarvis.core.paths import get_config_dir

            state_dir = get_config_dir()
            state_dir.mkdir(parents=True, exist_ok=True)
            log_file = open(state_dir / self._log_filename, "ab")
            try:
                self._proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=log_file,
                    env=self._safe_env(),
                )
            finally:
                log_file.close()
            self._start_reaper_locked()
            proc = self._proc

        self._wait_until_ready(proc, timeout=timeout)
        return self.base_url

    def _wait_until_ready(
        self, proc: subprocess.Popen[bytes], timeout: float = 45.0
    ) -> None:
        deadline = time.monotonic() + timeout
        headers = self._auth_headers()
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"{self._name} daemon exited prematurely (code={proc.returncode})"
                )
            try:
                resp = httpx.get(
                    f"{self.base_url}/health", headers=headers, timeout=1.5
                )
                if resp.status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(0.25)
        raise TimeoutError(
            f"{self._name} daemon did not become ready within {timeout}s"
        )

    def _start_reaper_locked(self) -> None:
        if self._reaper_thread is not None and self._reaper_thread.is_alive():
            return
        self._reaper_stop.clear()

        def _loop() -> None:
            while not self._reaper_stop.wait(timeout=15.0):
                with self._lock:
                    if self._proc is None or self._proc.poll() is not None:
                        continue
                    idle_for = time.monotonic() - self._last_used
                    if idle_for >= self._idle_timeout:
                        logger.info(
                            "Stopping idle %s daemon after %.0fs",
                            self._name,
                            idle_for,
                        )
                        self._stop_locked()

        self._reaper_thread = threading.Thread(
            target=_loop, daemon=True, name=f"llama-{self._name}-reaper"
        )
        self._reaper_thread.start()

    def _stop_locked(self) -> None:
        proc = self._proc
        self._proc = None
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
        self._reaper_stop.set()
        with self._lock:
            self._stop_locked()


class Qwen3EmbeddingClient(_ManagedLlamaSidecar):
    """Managed :8081 Qwen3-Embedding-0.6B client with MRL 512-dim L2 normalization."""

    def __init__(
        self,
        *,
        port: Optional[int] = None,
        mrl_dim: int = 512,
        repo_root: Optional[Path] = None,
        binary_path: Optional[Path] = None,
        model_path: Optional[Path] = None,
        idle_timeout_seconds: int = 600,
        api_key: Optional[str] = None,
        timeout: float = 60.0,
    ) -> None:
        load_repo_dotenv()
        root = (repo_root or find_repo_root()).resolve()
        resolved_port = int(
            port if port is not None else os.environ.get("LLAMA_EMBED_PORT", "8081")
        )
        resolved_model = (
            Path(model_path)
            if model_path
            else root / "models" / "retrieval" / DEFAULT_EMBED_MODEL_FILE
        )
        super().__init__(
            name="embeddings",
            port=resolved_port,
            model_path=resolved_model,
            log_filename="llama-embed.log",
            repo_root=root,
            binary_path=binary_path,
            idle_timeout_seconds=idle_timeout_seconds,
            api_key=api_key,
        )
        self._mrl_dim = int(mrl_dim)
        self._timeout = float(timeout)

    @property
    def model_version(self) -> str:
        return f"qwen3-embedding-0.6b:mrl{self._mrl_dim}"

    @property
    def mrl_dim(self) -> int:
        return self._mrl_dim

    def set_mrl_dim(self, dim: int) -> None:
        self._mrl_dim = int(dim)

    def build_command(self) -> List[str]:
        cmd = [
            str(self._binary),
            "-m",
            str(self._model_path),
            "--alias",
            DEFAULT_EMBED_ALIAS,
            "--embeddings",
            "--pooling",
            "last",
            "--override-kv",
            "tokenizer.ggml.add_eos_token=bool:true",
            "-c",
            "8192",
            "-b",
            "8192",
            "-ub",
            "8192",
            "-np",
            "2",
            "-ngl",
            "99",
            "--cache-ram",
            "0",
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

    def is_available(self) -> bool:
        return self.is_available_on_disk() or self.is_healthy(timeout=1.0)

    def _request_embeddings(
        self, inputs: Sequence[str], *, mrl_dim: Optional[int] = None
    ) -> List[np.ndarray]:
        self.ensure_running()
        self.touch()
        target_dim = int(mrl_dim) if mrl_dim is not None else self._mrl_dim
        resp = httpx.post(
            f"{self.base_url}/v1/embeddings",
            json={"model": DEFAULT_EMBED_ALIAS, "input": list(inputs)},
            headers={"Content-Type": "application/json", **self._auth_headers()},
            timeout=self._timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        data = sorted(payload.get("data", []), key=lambda item: item.get("index", 0))
        if len(data) != len(inputs):
            raise RuntimeError(
                f"Embedding count mismatch: expected {len(inputs)}, got {len(data)}"
            )
        return [
            slice_and_normalize_embedding(item["embedding"], target_dim)
            for item in data
        ]

    def embed_documents(self, texts: Sequence[str]) -> List[Optional[bytes]]:
        """Embed raw document chunks (no prefix) in token-capped batches."""
        if not texts:
            return []
        results: List[Optional[bytes]] = [None] * len(texts)
        indexed = [(i, t) for i, t in enumerate(texts) if t and t.strip()]
        if not indexed:
            return results

        # Batch while preserving original indices
        cur_indices: List[int] = []
        cur_texts: List[str] = []
        cur_tokens = 0
        groups: List[tuple[List[int], List[str]]] = []
        for idx, text in indexed:
            tok = _estimate_tokens(text)
            if cur_texts and (
                len(cur_texts) >= MAX_EMBED_BATCH_ITEMS
                or cur_tokens + tok > MAX_EMBED_BATCH_TOKENS
            ):
                groups.append((cur_indices, cur_texts))
                cur_indices, cur_texts, cur_tokens = [], [], 0
            cur_indices.append(idx)
            cur_texts.append(text)
            cur_tokens += tok
        if cur_texts:
            groups.append((cur_indices, cur_texts))

        for idxs, batch_texts in groups:
            vecs = self._request_embeddings(batch_texts)
            for i, vec in zip(idxs, vecs):
                results[i] = vec.tobytes()
        return results

    def embed_query(
        self, query: str, *, mrl_dim: Optional[int] = None
    ) -> Optional[np.ndarray]:
        """Embed a search query with the Qwen3 English retrieval instruction."""
        cleaned = (query or "").strip()
        if not cleaned:
            return None
        formatted = f"Instruct: {QUERY_INSTRUCTION}\nQuery: {cleaned}"
        vecs = self._request_embeddings([formatted], mrl_dim=mrl_dim)
        return vecs[0] if vecs else None

    # Compatibility interface for KnowledgeStore / IngestionPipeline
    def embed(self, text: str) -> Optional[bytes]:
        if not text or not text.strip():
            return None
        try:
            out = self.embed_documents([text])
            return out[0] if out else None
        except Exception as exc:
            logger.warning("Qwen3EmbeddingClient.embed failed: %s", exc)
            return None

    def embed_batch(self, texts: List[str]) -> List[Optional[bytes]]:
        try:
            return self.embed_documents(texts)
        except Exception as exc:
            logger.warning("Qwen3EmbeddingClient.embed_batch failed: %s", exc)
            return [None] * len(texts)


class Qwen3RerankerClient(_ManagedLlamaSidecar):
    """Managed :8082 Qwen3-Reranker-0.6B client with probe & batch score norm."""

    def __init__(
        self,
        *,
        port: Optional[int] = None,
        repo_root: Optional[Path] = None,
        binary_path: Optional[Path] = None,
        model_path: Optional[Path] = None,
        idle_timeout_seconds: int = 600,
        api_key: Optional[str] = None,
        timeout: float = 60.0,
    ) -> None:
        load_repo_dotenv()
        root = (repo_root or find_repo_root()).resolve()
        resolved_port = int(
            port if port is not None else os.environ.get("LLAMA_RERANK_PORT", "8082")
        )
        resolved_model = (
            Path(model_path)
            if model_path
            else root / "models" / "retrieval" / DEFAULT_RERANK_MODEL_FILE
        )
        super().__init__(
            name="reranker",
            port=resolved_port,
            model_path=resolved_model,
            log_filename="llama-rerank.log",
            repo_root=root,
            binary_path=binary_path,
            idle_timeout_seconds=idle_timeout_seconds,
            api_key=api_key,
        )
        self._timeout = float(timeout)
        self._probe_passed = False
        self._probe_lock = threading.Lock()

    def build_command(self) -> List[str]:
        cmd = [
            str(self._binary),
            "-m",
            str(self._model_path),
            "--alias",
            DEFAULT_RERANK_ALIAS,
            "--reranking",
            "--pooling",
            "rank",
            "-c",
            "16384",
            "-b",
            "2048",
            "-ub",
            "2048",
            "-np",
            "8",
            "-ngl",
            "99",
            "--cache-ram",
            "0",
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

    def _post_rerank(self, query: str, documents: Sequence[str]) -> List[float]:
        resp = httpx.post(
            f"{self.base_url}/v1/rerank",
            json={
                "model": DEFAULT_RERANK_ALIAS,
                "query": query,
                "documents": list(documents),
            },
            headers={"Content-Type": "application/json", **self._auth_headers()},
            timeout=self._timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        results = payload.get("results", [])
        raw_scores = [0.0] * len(documents)
        for item in results:
            idx = int(item.get("index", -1))
            if 0 <= idx < len(documents):
                raw_scores[idx] = float(item.get("relevance_score", 0.0))
        return normalize_rerank_scores(raw_scores)

    def _run_startup_probe(self) -> None:
        """Verify :8082 scores a relevant doc > 0.5 and an irrelevant doc < 0.1."""
        scores = self._post_rerank(
            "What is the capital of France?",
            [
                "Paris is the capital and most populous city of France.",
                "Bananas are yellow tropical fruits grown in warm climates.",
            ],
        )
        if len(scores) != 2 or not (scores[0] > 0.5 and scores[1] < 0.1):
            raise RuntimeError(
                f"Reranker startup probe failed on :{self._port}: "
                f"expected relevant > 0.5 and irrelevant < 0.1, got {scores}"
            )
        logger.info(
            "Reranker startup probe passed on :%d (relevant=%.3f, irrelevant=%.3f)",
            self._port,
            scores[0],
            scores[1],
        )

    def rerank(self, query: str, documents: Sequence[str]) -> List[float]:
        """Score *documents* against *query* in one batch on :8082."""
        if not documents:
            return []
        self.ensure_running()
        self.touch()
        with self._probe_lock:
            if not self._probe_passed:
                self._run_startup_probe()
                self._probe_passed = True
        return self._post_rerank(query, documents)

    def stop(self) -> None:
        with self._probe_lock:
            self._probe_passed = False
        super().stop()


_EMBED_CLIENT: Optional[Qwen3EmbeddingClient] = None
_RERANK_CLIENT: Optional[Qwen3RerankerClient] = None


def get_embedding_client() -> Qwen3EmbeddingClient:
    global _EMBED_CLIENT
    if _EMBED_CLIENT is None:
        _EMBED_CLIENT = Qwen3EmbeddingClient()
    return _EMBED_CLIENT


def get_reranker_client() -> Qwen3RerankerClient:
    global _RERANK_CLIENT
    if _RERANK_CLIENT is None:
        _RERANK_CLIENT = Qwen3RerankerClient()
    return _RERANK_CLIENT


def stop_retrieval_daemons() -> None:
    """Stop both :8081 embedding and :8082 reranker daemons cleanly."""
    if _EMBED_CLIENT is not None:
        _EMBED_CLIENT.stop()
    if _RERANK_CLIENT is not None:
        _RERANK_CLIENT.stop()


__all__ = [
    "DEFAULT_EMBED_ALIAS",
    "DEFAULT_EMBED_MODEL_FILE",
    "DEFAULT_RERANK_ALIAS",
    "DEFAULT_RERANK_MODEL_FILE",
    "MAX_EMBED_BATCH_ITEMS",
    "MAX_EMBED_BATCH_TOKENS",
    "QUERY_INSTRUCTION",
    "Qwen3EmbeddingClient",
    "Qwen3RerankerClient",
    "build_batches",
    "get_embedding_client",
    "get_reranker_client",
    "normalize_rerank_scores",
    "slice_and_normalize_embedding",
    "stop_retrieval_daemons",
]
