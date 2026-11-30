"""Extended API routes for agents, workflows, memory, traces, etc."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import (
    APIRouter,
    HTTPException,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from pydantic import BaseModel

logger = logging.getLogger(__name__)

# ---- Request/Response models ----


class AgentCreateRequest(BaseModel):
    agent_type: str
    tools: Optional[List[str]] = None
    agent_id: Optional[str] = None


class AgentMessageRequest(BaseModel):
    message: str


class SpeechSynthesizeRequest(BaseModel):
    text: str
    voice_id: Optional[str] = None
    speed: Optional[float] = None


class MemoryStoreRequest(BaseModel):
    content: str
    metadata: Optional[Dict[str, Any]] = None


class MemorySearchRequest(BaseModel):
    query: str
    top_k: int = 5


class MemoryIndexRequest(BaseModel):
    path: str


class BudgetLimitsRequest(BaseModel):
    max_tokens_per_day: Optional[int] = None
    max_requests_per_hour: Optional[int] = None


class FeedbackScoreRequest(BaseModel):
    trace_id: str
    score: float
    source: str = "api"


class OptimizeRunRequest(BaseModel):
    benchmark: str
    max_trials: int = 20
    optimizer_model: str = "claude-sonnet-4-6"
    max_samples: int = 50


# ---- Agent routes ----

agents_router = APIRouter(prefix="/v1/agents", tags=["agents"])


def _execute_agent_admin_tool(request: Request, tool: Any, params: Dict[str, Any]):
    """Execute an agent lifecycle operation through server security gates."""
    from openjarvis.security.runtime import execute_secured_tool

    state = request.app.state
    return execute_secured_tool(
        tool,
        params,
        bus=getattr(state, "bus", None),
        capability_policy=getattr(state, "capability_policy", None),
        rate_limiter=getattr(state, "rate_limiter", None),
        agent_id="server:api",
    )


def _raise_agent_tool_failure(result: Any, *, not_found: bool = False) -> None:
    if result.success:
        return
    if "Capability '" in result.content and " denied " in result.content:
        raise HTTPException(status_code=403, detail=result.content)
    if result.content.startswith("Rate limit exceeded"):
        raise HTTPException(status_code=429, detail=result.content)
    raise HTTPException(status_code=404 if not_found else 400, detail=result.content)


@agents_router.get("")
async def list_agents(request: Request):
    """List available agent types and running agents."""
    try:
        from openjarvis.tools.agent_tools import AgentListTool

        # Registry names and live agent metadata are administrative state,
        # just like spawn/send/kill.  Authorize before reading either source
        # so default-deny and rate-limit policies cannot be bypassed by GET.
        result = _execute_agent_admin_tool(request, AgentListTool(), {})
        _raise_agent_tool_failure(result)
    except ImportError:
        raise HTTPException(status_code=501, detail="Agent tools not available")

    registered = []
    try:
        import openjarvis.agents  # noqa: F401 — side-effect registration
        from openjarvis.core.registry import AgentRegistry

        for key in sorted(AgentRegistry.keys()):
            cls = AgentRegistry.get(key)
            registered.append(
                {
                    "key": key,
                    "class": cls.__name__,
                    "accepts_tools": getattr(cls, "accepts_tools", False),
                }
            )
    except Exception as exc:
        logger.warning("Failed to list registered agents: %s", exc)

    running = []
    try:
        from openjarvis.tools.agent_tools import _SPAWNED_AGENTS

        running = [{"id": k, **v} for k, v in _SPAWNED_AGENTS.items()]
    except ImportError:
        pass

    return {"registered": registered, "running": running}


@agents_router.post("")
async def create_agent(req: AgentCreateRequest, request: Request):
    """Spawn a new agent."""
    try:
        from openjarvis.tools.agent_tools import AgentSpawnTool

        tool = AgentSpawnTool()
        params = {"agent_type": req.agent_type}
        if req.tools:
            params["tools"] = ",".join(req.tools)
        if req.agent_id:
            params["agent_id"] = req.agent_id
        result = _execute_agent_admin_tool(request, tool, params)
        _raise_agent_tool_failure(result)
        return {
            "status": "created",
            "content": result.content,
            "metadata": result.metadata,
        }
    except ImportError:
        raise HTTPException(status_code=501, detail="Agent tools not available")


@agents_router.delete("/{agent_id}")
async def kill_agent(agent_id: str, request: Request):
    """Kill a running agent."""
    try:
        from openjarvis.tools.agent_tools import AgentKillTool

        tool = AgentKillTool()
        result = _execute_agent_admin_tool(request, tool, {"agent_id": agent_id})
        _raise_agent_tool_failure(result, not_found=True)
        return {"status": "stopped", "agent_id": agent_id}
    except ImportError:
        raise HTTPException(status_code=501, detail="Agent tools not available")


@agents_router.post("/{agent_id}/message")
async def message_agent(agent_id: str, req: AgentMessageRequest, request: Request):
    """Send a message to a running agent."""
    try:
        from openjarvis.tools.agent_tools import AgentSendTool

        tool = AgentSendTool()
        result = _execute_agent_admin_tool(
            request,
            tool,
            {"agent_id": agent_id, "message": req.message},
        )
        _raise_agent_tool_failure(result, not_found=True)
        return {"status": "sent", "content": result.content}
    except ImportError:
        raise HTTPException(status_code=501, detail="Agent tools not available")


# ---- Memory routes ----

memory_router = APIRouter(prefix="/v1/memory", tags=["memory"])


def _get_memory_backend(request: Request):
    """Return the app-level memory backend, falling back to a fresh SQLiteMemory.

    Raises ``HTTPException(503)`` with an actionable message when the backend
    cannot be built because the mandatory ``openjarvis_rust`` extension is not
    installed in the serving venv. This is deliberately distinct from a benign
    "memory not configured" case (which returns ``None``): a missing native
    extension must fail loudly, never silently degrade (#502).
    """
    backend = getattr(request.app.state, "memory_backend", None)
    if backend is None:
        from openjarvis.tools.storage._stubs import MemoryBackendUnavailable

        try:
            from openjarvis.tools.storage.sqlite import SQLiteMemory

            backend = SQLiteMemory()
        except MemoryBackendUnavailable as exc:
            # The native extension is missing — surface a loud, actionable error
            # rather than a misleading "no backend" / silent no-op.
            logger.error("%s", exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception:
            # Memory is genuinely unconfigured for a benign reason — preserve
            # the existing graceful "no backend" behaviour.
            return None
    return backend


def _get_fact_store(request: Request):
    """Return the app-level LocalFactStore, creating it lazily if needed."""
    store = getattr(request.app.state, "fact_store", None)
    if store is None:
        from openjarvis.memory.store import LocalFactStore

        store = LocalFactStore()
        request.app.state.fact_store = store
    return store


def _try_embed_texts(texts: list[str]) -> tuple[list | None, str]:
    """Best-effort embed via managed :8081 Qwen3 daemon; returns (vecs, model_name)."""
    if not texts:
        return None, ""
    try:
        from openjarvis.engine.retrieval_daemons import get_embedding_client

        client = get_embedding_client()
        vecs = client.embed_documents(texts)
        if vecs and len(vecs) == len(texts):
            return vecs, getattr(client, "model_alias", "qwen3-embedding-0.6b")
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Embedding daemon unavailable during memory ingest; storing FTS5-only: %s",
            exc,
        )
    return None, ""


@memory_router.post("/store")
def memory_store(req: MemoryStoreRequest, request: Request):
    """Store content in memory (embedding via :8081 with FTS5-only fallback)."""
    backend = _get_memory_backend(request)
    if backend is None:
        # Memory is intentionally disabled; report it honestly instead of a
        # 200 that silently discards the write (#502).
        raise HTTPException(status_code=503, detail="Memory is not configured")
    try:
        meta = dict(req.metadata or {})
        source = str(meta.get("source", "manual") or "manual")
        vecs, emb_model = _try_embed_texts([req.content])
        emb = vecs[0] if vecs else None
        if emb is not None and hasattr(backend, "store_with_embedding"):
            doc_id = backend.store_with_embedding(
                req.content,
                source=source,
                metadata=meta,
                embedding=emb,
                embedding_model=emb_model,
            )
        else:
            doc_id = backend.store(req.content, source=source, metadata=meta)
        return {
            "status": "stored",
            "id": doc_id,
            "embedded": emb is not None,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@memory_router.post("/search")
def memory_search(req: MemorySearchRequest, request: Request):
    """Search memory for relevant content."""
    backend = _get_memory_backend(request)
    if backend is None:
        return {"results": []}
    try:
        results = backend.retrieve(req.query, top_k=req.top_k)
        items = [
            {
                "content": r.content,
                "score": getattr(r, "score", 0.0),
                "source": getattr(r, "source", ""),
                "metadata": getattr(r, "metadata", {}),
            }
            for r in results
        ]
        return {"results": items}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@memory_router.get("/stats")
def memory_stats(request: Request):
    """Get hybrid memory backend statistics (memory.db + knowledge.db + facts)."""
    backend = _get_memory_backend(request)
    if backend is None:
        return {
            "entries": 0,
            "memory_entries": 0,
            "knowledge_entries": 0,
            "embedded_entries": 0,
            "facts": 0,
            "backend": "none",
            "available": False,
            "status": "not_configured",
        }
    try:
        mem_entries = int(backend.count())
        embedded_entries = (
            int(backend.count_embedded()) if hasattr(backend, "count_embedded") else 0
        )

        knowledge_entries = 0
        try:
            from openjarvis.connectors.store import KnowledgeStore
            from openjarvis.core.paths import get_config_dir

            kdb_path = get_config_dir() / "knowledge.db"
            if kdb_path.is_file():
                kstore = KnowledgeStore(kdb_path)
                try:
                    row = kstore._conn.execute(
                        "SELECT COUNT(*) FROM knowledge_chunks WHERE deleted_at IS NULL"
                    ).fetchone()
                    knowledge_entries = int(row[0]) if row else 0
                finally:
                    kstore.close()
        except Exception:  # noqa: BLE001
            pass

        fact_count = 0
        try:
            fact_count = _get_fact_store(request).count()
        except Exception:  # noqa: BLE001
            pass

        hybrid_ready = embedded_entries > 0
        if not hybrid_ready:
            try:
                from openjarvis.engine.retrieval_daemons import get_embedding_client

                hybrid_ready = get_embedding_client().model_path.is_file()
            except Exception:  # noqa: BLE001
                hybrid_ready = False

        backend_label = (
            "SQLite Hybrid FTS5 + Qwen3" if hybrid_ready else "SQLite FTS5"
        )
        return {
            "entries": mem_entries + knowledge_entries,
            "memory_entries": mem_entries,
            "knowledge_entries": knowledge_entries,
            "embedded_entries": embedded_entries,
            "facts": fact_count,
            "backend": backend_label,
            "available": True,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@memory_router.get("/documents")
def memory_list_documents(request: Request, limit: int = 50, offset: int = 0):
    """List recently stored documents in memory.db."""
    backend = _get_memory_backend(request)
    if backend is None:
        return {"documents": []}
    if hasattr(backend, "list_recent"):
        docs = backend.list_recent(limit=limit, offset=offset)
    else:
        docs = []
    return {"documents": docs}


@memory_router.delete("/documents/{doc_id}")
def memory_delete_document(doc_id: str, request: Request):
    """Delete a stored document by UUID."""
    backend = _get_memory_backend(request)
    if backend is None:
        raise HTTPException(status_code=503, detail="Memory is not configured")
    deleted = backend.delete(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Document {doc_id!r} not found")
    return {"status": "deleted", "id": doc_id}


class FactCreateRequest(BaseModel):
    text: str
    source: str = "manual"


@memory_router.get("/facts")
def memory_list_facts(request: Request):
    """List durable remembered facts with stable UUIDs."""
    store = _get_fact_store(request)
    facts = [
        {
            "id": f.id,
            "text": f.text,
            "source": f.source,
            "created_at": f.created_at,
            "trust": f.trust,
        }
        for f in store.list()
    ]
    return {"facts": facts, "count": len(facts)}


@memory_router.post("/facts")
def memory_create_fact(body: FactCreateRequest, request: Request):
    """Manually add a durable remembered fact."""
    text = (body.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Fact text must not be empty")
    from openjarvis.memory.store import TRUST_TRUSTED

    store = _get_fact_store(request)
    added = store.add(text, source=body.source or "manual", trust=TRUST_TRUSTED)
    facts = store.list()
    created = next((f for f in reversed(facts) if f.text.lower() == text.lower()), None)
    return {
        "status": "added" if added else "duplicate",
        "fact": (
            {
                "id": created.id,
                "text": created.text,
                "source": created.source,
                "created_at": created.created_at,
                "trust": created.trust,
            }
            if created is not None
            else None
        ),
    }


@memory_router.delete("/facts/{fact_id}")
def memory_delete_fact(fact_id: str, request: Request):
    """Delete a durable remembered fact by its stable UUID."""
    store = _get_fact_store(request)
    if not store.delete_by_id(fact_id):
        raise HTTPException(status_code=404, detail=f"Fact {fact_id!r} not found")
    return {"status": "deleted", "id": fact_id}


class MemoryConfigPatch(BaseModel):
    """Live-updatable memory and retrieval configuration."""

    context_from_memory: Optional[bool] = None
    rerank_min_score: Optional[float] = None
    stage1_top_k: Optional[int] = None
    final_top_k: Optional[int] = None
    context_top_k: Optional[int] = None
    context_min_score: Optional[float] = None
    context_max_tokens: Optional[int] = None
    mrl_dim: Optional[int] = None
    extract_turn_threshold: Optional[int] = None
    extract_minutes_threshold: Optional[int] = None


def _read_retrieval_toml_overrides() -> dict:
    """Read persisted retrieval/memory overrides from ``.assistant/config.toml``."""
    import tomlkit

    from openjarvis.core.paths import get_config_path

    cfg_path = get_config_path()
    if not cfg_path.is_file():
        return {}
    try:
        doc = tomlkit.parse(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: dict = {}
    mem_sec = doc.get("memory")
    if isinstance(mem_sec, dict):
        for k in (
            "rerank_min_score",
            "stage1_top_k",
            "final_top_k",
            "context_top_k",
            "context_min_score",
            "context_max_tokens",
            "mrl_dim",
            "extract_turn_threshold",
            "extract_minutes_threshold",
        ):
            if k in mem_sec:
                out[k] = mem_sec[k]
    agent_sec = doc.get("agent")
    if isinstance(agent_sec, dict) and "context_from_memory" in agent_sec:
        out["context_from_memory"] = bool(agent_sec["context_from_memory"])
    return out


def _write_retrieval_toml_overrides(updates: dict) -> None:
    """Atomically persist memory/retrieval settings to ``.assistant/config.toml``."""
    import tempfile

    import tomlkit

    from openjarvis.core.paths import get_config_path

    cfg_path = get_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    doc = (
        tomlkit.parse(cfg_path.read_text(encoding="utf-8"))
        if cfg_path.is_file()
        else tomlkit.document()
    )
    if "memory" not in doc:
        doc.add("memory", tomlkit.table())
    if "agent" not in doc:
        doc.add("agent", tomlkit.table())

    for k, v in updates.items():
        if v is None:
            continue
        if k == "context_from_memory":
            doc["agent"]["context_from_memory"] = bool(v)
        else:
            doc["memory"][k] = v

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


def _build_memory_config_payload(request: Request) -> dict:
    from openjarvis.core.config import load_config

    config = getattr(request.app.state, "config", None)
    if config is None:
        config = load_config()
    overrides = _read_retrieval_toml_overrides()

    backend = getattr(request.app.state, "memory_backend", None)
    available = True
    detail: Optional[str] = None
    if backend is None:
        from openjarvis.tools.storage._stubs import MemoryBackendUnavailable

        try:
            from openjarvis.tools.storage.sqlite import SQLiteMemory

            backend = SQLiteMemory()
        except MemoryBackendUnavailable as exc:
            available = False
            detail = str(exc)
        except Exception:
            pass

    final_top_k = int(
        overrides.get(
            "final_top_k",
            overrides.get("context_top_k", getattr(config.memory, "context_top_k", 6)),
        )
    )
    rerank_min_score = float(
        overrides.get(
            "rerank_min_score",
            overrides.get(
                "context_min_score", getattr(config.memory, "context_min_score", 0.25)
            ),
        )
    )
    context_max_tokens = int(
        overrides.get(
            "context_max_tokens", getattr(config.memory, "context_max_tokens", 2048)
        )
    )
    context_from_memory = bool(
        overrides.get(
            "context_from_memory",
            getattr(config.agent, "context_from_memory", True),
        )
    )
    stage1_top_k = int(overrides.get("stage1_top_k", 32))
    mrl_dim = int(overrides.get("mrl_dim", 512))
    extract_turn_threshold = int(overrides.get("extract_turn_threshold", 5))
    extract_minutes_threshold = int(overrides.get("extract_minutes_threshold", 5))

    return {
        "backend_type": (
            backend.backend_id if backend is not None else config.memory.default_backend
        ),
        "available": available,
        "detail": detail,
        "context_from_memory": context_from_memory,
        "rerank_min_score": rerank_min_score,
        "stage1_top_k": stage1_top_k,
        "final_top_k": final_top_k,
        "context_top_k": final_top_k,
        "context_min_score": rerank_min_score,
        "context_max_tokens": context_max_tokens,
        "mrl_dim": mrl_dim,
        "extract_turn_threshold": extract_turn_threshold,
        "extract_minutes_threshold": extract_minutes_threshold,
    }


@memory_router.get("/config")
async def memory_config(request: Request):
    """Return current memory and retrieval configuration."""
    try:
        return _build_memory_config_payload(request)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@memory_router.patch("/config")
async def update_memory_config(body: MemoryConfigPatch, request: Request):
    """Persist memory/retrieval settings to config.toml and live-update state."""
    try:
        updates: dict = {}
        if body.context_from_memory is not None:
            updates["context_from_memory"] = bool(body.context_from_memory)
        if body.rerank_min_score is not None:
            val = max(0.0, min(1.0, float(body.rerank_min_score)))
            updates["rerank_min_score"] = val
            updates["context_min_score"] = val
        elif body.context_min_score is not None:
            val = max(0.0, min(1.0, float(body.context_min_score)))
            updates["rerank_min_score"] = val
            updates["context_min_score"] = val
        if body.stage1_top_k is not None:
            updates["stage1_top_k"] = max(4, min(128, int(body.stage1_top_k)))
        if body.final_top_k is not None:
            val = max(1, min(32, int(body.final_top_k)))
            updates["final_top_k"] = val
            updates["context_top_k"] = val
        elif body.context_top_k is not None:
            val = max(1, min(32, int(body.context_top_k)))
            updates["final_top_k"] = val
            updates["context_top_k"] = val
        if body.context_max_tokens is not None:
            updates["context_max_tokens"] = max(
                256, min(16384, int(body.context_max_tokens))
            )
        if body.mrl_dim is not None:
            if int(body.mrl_dim) not in (256, 512, 768, 1024):
                raise HTTPException(
                    status_code=400, detail="mrl_dim must be one of 256, 512, 768, 1024"
                )
            updates["mrl_dim"] = int(body.mrl_dim)
        if body.extract_turn_threshold is not None:
            updates["extract_turn_threshold"] = max(
                1, min(50, int(body.extract_turn_threshold))
            )
        if body.extract_minutes_threshold is not None:
            updates["extract_minutes_threshold"] = max(
                1, min(120, int(body.extract_minutes_threshold))
            )

        if updates:
            _write_retrieval_toml_overrides(updates)
            from openjarvis.core.config import load_config

            if hasattr(load_config, "cache_clear"):
                load_config.cache_clear()
            cfg = getattr(request.app.state, "config", None)
            if cfg is not None:
                if "context_from_memory" in updates:
                    cfg.agent.context_from_memory = updates["context_from_memory"]
                if "context_top_k" in updates:
                    cfg.memory.context_top_k = updates["context_top_k"]
                if "context_min_score" in updates:
                    cfg.memory.context_min_score = updates["context_min_score"]
                if "context_max_tokens" in updates:
                    cfg.memory.context_max_tokens = updates["context_max_tokens"]

            retriever = getattr(request.app.state, "unified_retriever", None)
            if retriever is not None and hasattr(retriever, "apply_config"):
                retriever.apply_config(updates)

        return _build_memory_config_payload(request)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@memory_router.post("/index")
def memory_index(req: MemoryIndexRequest, request: Request):
    """Index files from a path into memory."""
    try:
        import os
        from pathlib import Path

        from openjarvis.security.file_policy import is_sensitive_file
        from openjarvis.tools.storage.ingest import ingest_path

        target = Path(req.path).expanduser().resolve()
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Path not found: {req.path}")

        # Sandbox: when workspace roots are configured via OPENJARVIS_WORKSPACE
        # (os.pathsep-separated), only allow indexing inside them. This endpoint
        # must not become an arbitrary-filesystem read primitive over the API.
        workspace = os.environ.get("OPENJARVIS_WORKSPACE", "").strip()
        if workspace:
            roots = [
                Path(d).expanduser().resolve()
                for d in workspace.split(os.pathsep)
                if d.strip()
            ]
            if not any(target == root or root in target.parents for root in roots):
                raise HTTPException(
                    status_code=403,
                    detail="Path is outside the allowed workspace directories.",
                )
        # Never ingest sensitive files (.env, private keys, credentials, ...).
        if target.is_file() and is_sensitive_file(target):
            raise HTTPException(
                status_code=403, detail="Refusing to index a sensitive file."
            )

        backend = _get_memory_backend(request)
        if backend is None:
            raise HTTPException(status_code=503, detail="Memory is not configured")

        chunks = ingest_path(target)
        vecs, emb_model = _try_embed_texts([c.content for c in chunks]) if chunks else (None, "")
        stored = 0
        for idx, chunk in enumerate(chunks):
            source_val = str(getattr(chunk, "source", str(target)))
            metadata = {"source": source_val}
            if hasattr(chunk, "metadata") and chunk.metadata:
                metadata.update(chunk.metadata)
            emb = vecs[idx] if vecs and idx < len(vecs) else None
            if emb is not None and hasattr(backend, "store_with_embedding"):
                backend.store_with_embedding(
                    chunk.content,
                    source=source_val,
                    metadata=metadata,
                    embedding=emb,
                    embedding_model=emb_model,
                )
            else:
                backend.store(chunk.content, source=source_val, metadata=metadata)
            stored += 1

        result = {
            "status": "indexed",
            "chunks_indexed": stored,
            "embedded": bool(vecs),
        }
        if stored == 0:
            # "indexed" must never silently mean "stored nothing". Surface why
            # so a folder of short notes doesn't look like a successful no-op
            # (#502 follow-up).
            result["note"] = (
                "no content was indexed — the path contained no readable "
                "documents with indexable text"
            )
        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ---- Traces routes ----

traces_router = APIRouter(prefix="/v1/traces", tags=["traces"])


def _serialise_trace(trace) -> dict:
    """Convert a Trace dataclass to a frontend-friendly dict."""
    import datetime
    from dataclasses import asdict

    d = asdict(trace)
    d["id"] = d.pop("trace_id", "")
    started = d.pop("started_at", 0.0)
    d["created_at"] = (
        datetime.datetime.fromtimestamp(started, tz=datetime.timezone.utc).isoformat()
        if started
        else None
    )
    dur = d.pop("total_latency_seconds", 0.0)
    d["duration_ms"] = round(dur * 1000)
    for step in d.get("steps", []):
        st = step.get("step_type")
        if hasattr(st, "value"):
            step["step_type"] = st.value
        # The trace viewers read a flat ``data`` mapping and ``duration_ms``.
        step["duration_ms"] = round((step.get("duration_seconds") or 0.0) * 1000)
        data: dict = {}
        for part in ("input", "output", "metadata"):
            value = step.get(part)
            if isinstance(value, dict):
                data.update(value)
        step["data"] = {k: v for k, v in data.items() if v not in (None, "", [], {})}
    return d


@traces_router.get("")
async def list_traces(request: Request, limit: int = 20):
    """List recent traces."""
    try:
        store = getattr(request.app.state, "trace_store", None)
        if store is None:
            return {"traces": []}
        traces = store.list_traces(limit=limit)
        items = [_serialise_trace(t) for t in traces]
        return {"traces": items}
    except Exception as exc:
        return {"traces": [], "error": str(exc)}


@traces_router.get("/{trace_id}")
async def get_trace(trace_id: str, request: Request):
    """Get a specific trace by ID."""
    try:
        store = getattr(request.app.state, "trace_store", None)
        if store is None:
            raise HTTPException(status_code=404, detail="Trace not found")
        trace = store.get(trace_id)
        if trace is None:
            raise HTTPException(status_code=404, detail="Trace not found")
        return _serialise_trace(trace)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ---- Telemetry routes ----

telemetry_router = APIRouter(prefix="/v1/telemetry", tags=["telemetry"])


def _telemetry_db_path(request: Request) -> Path:
    """Resolve telemetry storage from the active app configuration.

    ``DEFAULT_CONFIG_DIR`` is fixed when :mod:`openjarvis.core.config` is
    imported, so it cannot honor a later ``OPENJARVIS_HOME`` override.  The
    running app's config is authoritative; lightweight apps that include these
    routes directly fall back to the env-aware path resolver.
    """
    config = getattr(request.app.state, "config", None)
    telemetry = getattr(config, "telemetry", None)
    configured_path = getattr(telemetry, "db_path", None)
    if configured_path:
        return Path(configured_path).expanduser()

    from openjarvis.core.paths import get_config_dir

    return get_config_dir() / "telemetry.db"


def _read_live_hwmon_sensors(request: Request) -> dict:
    """Read instantaneous power and dual CPU/iGPU temperatures if available."""
    default = {
        "current_power_w": None,
        "cpu_temp_c": None,
        "gpu_temp_c": None,
        "sensor_label": "APU PPT (hwmon)",
        "energy_method": "hwmon_polling",
    }
    try:
        engine = getattr(request.app.state, "engine", None)
        mon = getattr(engine, "_energy_monitor", None) if engine is not None else None
        if mon is not None and hasattr(mon, "read_live_sensors"):
            return mon.read_live_sensors()

        cached = getattr(request.app.state, "_hwmon_sensor_monitor", None)
        if cached is None:
            from openjarvis.telemetry.energy_hwmon import LinuxHwmonEnergyMonitor

            cached = LinuxHwmonEnergyMonitor()
            request.app.state._hwmon_sensor_monitor = cached
        return cached.read_live_sensors()
    except Exception:  # noqa: BLE001
        return default


def _query_chat_telemetry(
    db_path: Path,
    *,
    since: Optional[float],
    positive_energy_only: bool,
) -> dict:
    import sqlite3
    from datetime import datetime, timezone

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        cols = {
            row[1]
            for row in conn.execute("PRAGMA table_info(telemetry)").fetchall()
        }
        has_task_type = "task_type" in cols
        where = []
        params: list = []
        if has_task_type:
            where.append("COALESCE(task_type, 'chat') = 'chat'")
        if positive_energy_only:
            where.append("energy_joules > 0")
        if since is not None:
            where.append("timestamp >= ?")
            params.append(float(since))
        where_sql = ("WHERE " + " AND ".join(where)) if where else ""

        agg = conn.execute(
            f"""
            SELECT
                COUNT(*) AS total_requests,
                COALESCE(SUM(CASE WHEN total_tokens > 0 THEN total_tokens
                                  ELSE prompt_tokens + completion_tokens END), 0) AS total_tokens,
                COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                COALESCE(SUM(energy_joules), 0.0) AS total_energy_j,
                COALESCE(SUM(latency_seconds), 0.0) AS total_latency_s,
                COALESCE(AVG(NULLIF(power_watts, 0.0)), 0.0) AS avg_power_w
            FROM telemetry
            {where_sql}
            """,
            params,
        ).fetchone()

        sample_rows = conn.execute(
            f"""
            SELECT timestamp, power_watts, energy_joules, model_id, engine
            FROM telemetry
            {where_sql}
            ORDER BY timestamp DESC
            LIMIT 100
            """,
            params,
        ).fetchall()

        samples = [
            {
                "timestamp": datetime.fromtimestamp(
                    float(r["timestamp"]), tz=timezone.utc
                ).isoformat(),
                "power_w": round(float(r["power_watts"] or 0.0), 2),
                "energy_j": round(float(r["energy_joules"] or 0.0), 3),
                "model_id": r["model_id"] or "",
                "engine": r["engine"] or "",
            }
            for r in reversed(sample_rows)
        ]

        total_energy = float(agg["total_energy_j"] or 0.0)
        total_tokens = int(agg["total_tokens"] or 0)
        completion_tokens = int(agg["completion_tokens"] or 0)
        total_latency = float(agg["total_latency_s"] or 0.0)
        denom_tokens = completion_tokens if completion_tokens > 0 else total_tokens
        avg_power = (
            total_energy / total_latency
            if total_latency > 0 and total_energy > 0
            else float(agg["avg_power_w"] or 0.0)
        )
        return {
            "total_requests": int(agg["total_requests"] or 0),
            "total_tokens": total_tokens,
            "total_energy_j": round(total_energy, 3),
            "energy_per_token_j": (
                round(total_energy / denom_tokens, 5) if denom_tokens > 0 else 0.0
            ),
            "avg_power_w": round(avg_power, 2),
            "samples": samples,
        }
    finally:
        conn.close()


@telemetry_router.get("/stats")
async def telemetry_stats(request: Request, scope: str = "session"):
    """Get aggregated chat telemetry statistics (filtered to task_type = 'chat')."""
    try:
        db_path = _telemetry_db_path(request)
        if not db_path.exists():
            return {"total_requests": 0, "total_tokens": 0}

        since = (
            getattr(request.app.state, "session_start", None)
            if scope != "all"
            else None
        )
        data = _query_chat_telemetry(db_path, since=since, positive_energy_only=False)
        data.pop("samples", None)
        return data
    except Exception as exc:
        return {"error": str(exc)}


@telemetry_router.get("/energy")
async def telemetry_energy(request: Request, scope: str = "session"):
    """Get hardware energy telemetry (filtered to energy_joules > 0 & task_type = 'chat')
    plus live hwmon power and dual CPU/iGPU temperatures."""
    live = _read_live_hwmon_sensors(request)
    try:
        db_path = _telemetry_db_path(request)
        if not db_path.exists():
            return {
                "total_energy_j": 0.0,
                "energy_per_token_j": 0.0,
                "avg_power_w": 0.0,
                "total_requests": 0,
                "total_tokens": 0,
                "samples": [],
                "scope": scope,
                **live,
            }

        since = (
            getattr(request.app.state, "session_start", None)
            if scope != "all"
            else None
        )
        data = _query_chat_telemetry(db_path, since=since, positive_energy_only=True)
        return {
            **data,
            "scope": scope,
            **live,
        }
    except Exception as exc:
        return {"error": str(exc), **live}


# ---- Skills routes ----

skills_router = APIRouter(prefix="/v1/skills", tags=["skills"])


@skills_router.get("")
async def list_skills(request: Request):
    """List installed skills."""
    try:
        from openjarvis.core.registry import SkillRegistry

        skills = []
        for key in sorted(SkillRegistry.keys()):
            skills.append({"name": key})
        return {"skills": skills}
    except Exception as exc:
        logger.warning("Failed to list skills: %s", exc)
        return {"skills": []}


@skills_router.post("")
async def install_skill(request: Request):
    """Install a skill (placeholder)."""
    return {
        "status": "not_implemented",
        "message": "Use TOML files in ~/.openjarvis/skills/",
    }


@skills_router.delete("/{skill_name}")
async def remove_skill(skill_name: str, request: Request):
    """Remove a skill (placeholder)."""
    return {
        "status": "not_implemented",
        "message": "Skill removal not yet supported via API",
    }


# ---- Sessions routes ----

sessions_router = APIRouter(prefix="/v1/sessions", tags=["sessions"])


@sessions_router.get("")
async def list_sessions(request: Request, limit: int = 20):
    """List active sessions."""
    try:
        from openjarvis.sessions.store import SessionStore

        store = SessionStore()
        sessions = store.recent(limit=limit)
        items = [s.to_dict() if hasattr(s, "to_dict") else str(s) for s in sessions]
        return {"sessions": items}
    except Exception as exc:
        return {"sessions": [], "error": str(exc)}


@sessions_router.get("/{session_id}")
async def get_session(session_id: str, request: Request):
    """Get a specific session."""
    try:
        from openjarvis.sessions.store import SessionStore

        store = SessionStore()
        session = store.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return session.to_dict() if hasattr(session, "to_dict") else {"id": session_id}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ---- Budget routes ----

budget_router = APIRouter(prefix="/v1/budget", tags=["budget"])

_budget_limits: Dict[str, Any] = {
    "max_tokens_per_day": None,
    "max_requests_per_hour": None,
}
_budget_usage: Dict[str, int] = {
    "tokens_today": 0,
    "requests_this_hour": 0,
}


@budget_router.get("")
async def get_budget(request: Request):
    """Get current budget usage and limits."""
    return {"limits": _budget_limits, "usage": _budget_usage}


@budget_router.put("/limits")
async def set_budget_limits(req: BudgetLimitsRequest, request: Request):
    """Update budget limits."""
    if req.max_tokens_per_day is not None:
        _budget_limits["max_tokens_per_day"] = req.max_tokens_per_day
    if req.max_requests_per_hour is not None:
        _budget_limits["max_requests_per_hour"] = req.max_requests_per_hour
    return {"status": "updated", "limits": _budget_limits}


# ---- Prometheus metrics ----

metrics_router = APIRouter(tags=["metrics"])


@metrics_router.get("/metrics")
async def prometheus_metrics(request: Request):
    """Prometheus-compatible metrics endpoint."""
    try:
        from openjarvis.telemetry.aggregator import TelemetryAggregator

        db_path = _telemetry_db_path(request)
        if not db_path.exists():
            from starlette.responses import PlainTextResponse

            return PlainTextResponse("# no telemetry data\n", media_type="text/plain")

        agg = TelemetryAggregator(db_path)
        try:
            stats = agg.summary()
        finally:
            agg.close()

        avg_latency_ms = (
            (stats.total_latency / stats.total_calls) * 1000
            if stats.total_calls
            else 0.0
        )

        lines = [
            "# HELP openjarvis_requests_total Total requests processed",
            "# TYPE openjarvis_requests_total counter",
            f"openjarvis_requests_total {stats.total_calls}",
            "# HELP openjarvis_tokens_total Total tokens generated",
            "# TYPE openjarvis_tokens_total counter",
            f"openjarvis_tokens_total {stats.total_tokens}",
            "# HELP openjarvis_latency_avg_ms Average latency in milliseconds",
            "# TYPE openjarvis_latency_avg_ms gauge",
            f"openjarvis_latency_avg_ms {avg_latency_ms}",
        ]
        from starlette.responses import PlainTextResponse

        return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain")
    except Exception as exc:
        logger.warning("Failed to collect Prometheus metrics: %s", exc)
        from starlette.responses import PlainTextResponse

        return PlainTextResponse("# No metrics available\n", media_type="text/plain")


# ---- WebSocket streaming routes ----

websocket_router = APIRouter(tags=["websocket"])
_SYNC_STREAM_END = object()


async def _next_sync_stream(iterator: Any) -> Any:
    """Fetch one sync-stream item without blocking or racing cancellation."""
    next_task = asyncio.create_task(asyncio.to_thread(next, iterator, _SYNC_STREAM_END))
    try:
        return await asyncio.shield(next_task)
    except asyncio.CancelledError:
        # ``to_thread`` cannot stop a running ``next()``. Wait for it before
        # allowing the iterator to be closed so cancellation cannot race a
        # generator that is still executing in the worker thread.
        try:
            await next_task
        except Exception:
            pass
        raise


async def _iterate_sync_stream(iterator: Any):
    """Adapt a blocking iterator to an async generator, closing it safely."""
    try:
        while True:
            item = await _next_sync_stream(iterator)
            if item is _SYNC_STREAM_END:
                return
            yield item
    finally:
        close = getattr(iterator, "close", None)
        if callable(close):
            try:
                await asyncio.to_thread(close)
            except Exception as exc:
                logger.warning("Failed to close synchronous engine stream: %s", exc)


def _record_ws_trace(
    trace_store,
    *,
    query: str,
    result: str,
    model: str,
    started_at: float,
    ended_at: float,
) -> None:
    """Record a trace for a completed WebSocket chat (best-effort)."""
    if trace_store is None or not result:
        return
    from openjarvis.traces.collector import record_response_trace

    record_response_trace(
        trace_store,
        query=query,
        result=result,
        model=model,
        started_at=started_at,
        ended_at=ended_at,
    )


@websocket_router.websocket("/v1/chat/stream")
async def websocket_chat_stream(websocket: WebSocket):
    """Stream chat responses over a WebSocket connection.

    Accepts JSON messages of the form::

        {"message": "...", "model": "...", "agent": "..."}

    Sends back JSON chunks::

        {"type": "chunk", "content": "..."}   -- per-token streaming
        {"type": "done",  "content": "..."}   -- final assembled response
        {"type": "error", "detail": "..."}    -- on failure
    """
    from openjarvis.server.auth_middleware import authenticate_websocket

    expected_key = getattr(websocket.app.state, "api_key", "")
    authorized, subprotocol = authenticate_websocket(websocket, expected_key)
    if not authorized:
        # Closing before accept rejects the HTTP upgrade request.
        await websocket.close(code=1008)
        return
    await websocket.accept(subprotocol=subprotocol)
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                data = json.loads(raw)
            except (json.JSONDecodeError, ValueError):
                await websocket.send_json(
                    {"type": "error", "detail": "Invalid JSON"},
                )
                continue

            message = data.get("message")
            if not message:
                await websocket.send_json(
                    {"type": "error", "detail": "Missing 'message' field"},
                )
                continue

            model = data.get("model") or getattr(
                websocket.app.state,
                "model",
                "default",
            )
            engine = getattr(websocket.app.state, "engine", None)
            if engine is None:
                await websocket.send_json(
                    {"type": "error", "detail": "No engine configured"},
                )
                continue

            messages = [{"role": "user", "content": message}]

            # This WS path streams straight from the engine (no agent /
            # TraceCollector), so record the interaction directly once it
            # finishes — otherwise WebSocket chats never reach traces.db.
            import time as _time

            trace_store = getattr(websocket.app.state, "trace_store", None)
            _ws_started_at = _time.time()

            try:
                # Prefer streaming if the engine supports it
                stream_fn = getattr(engine, "stream", None)
                if stream_fn is not None and (
                    inspect.isasyncgenfunction(stream_fn) or callable(stream_fn)
                ):
                    full_content = ""
                    try:
                        gen = stream_fn(messages, model=model)
                        # Handle both async and sync generators
                        if inspect.isasyncgen(gen):
                            async for token in gen:
                                full_content += token
                                await websocket.send_json(
                                    {"type": "chunk", "content": token},
                                )
                        else:
                            # Each ``next()`` can perform a blocking upstream
                            # read, so offload iteration one item at a time.
                            async for token in _iterate_sync_stream(iter(gen)):
                                full_content += token
                                await websocket.send_json(
                                    {"type": "chunk", "content": token},
                                )
                    except TypeError:
                        # stream() didn't return an iterable; fall back to
                        # generate(). It makes a blocking upstream call, so run
                        # it in a worker thread to keep the event loop free.
                        result = await asyncio.to_thread(
                            engine.generate, messages, model=model
                        )
                        content = (
                            result.get("content", "")
                            if isinstance(
                                result,
                                dict,
                            )
                            else str(result)
                        )
                        full_content = content
                        await websocket.send_json(
                            {"type": "chunk", "content": content},
                        )
                    await websocket.send_json(
                        {"type": "done", "content": full_content},
                    )
                    _record_ws_trace(
                        trace_store,
                        query=message,
                        result=full_content,
                        model=model,
                        started_at=_ws_started_at,
                        ended_at=_time.time(),
                    )
                else:
                    # No stream method — single-shot generate. Blocking upstream
                    # call, so run in a worker thread to keep the event loop free.
                    result = await asyncio.to_thread(
                        engine.generate, messages, model=model
                    )
                    content = (
                        result.get("content", "")
                        if isinstance(
                            result,
                            dict,
                        )
                        else str(result)
                    )
                    await websocket.send_json(
                        {"type": "chunk", "content": content},
                    )
                    await websocket.send_json(
                        {"type": "done", "content": content},
                    )
                    _record_ws_trace(
                        trace_store,
                        query=message,
                        result=content,
                        model=model,
                        started_at=_ws_started_at,
                        ended_at=_time.time(),
                    )
            except WebSocketDisconnect:
                raise
            except Exception as exc:
                await websocket.send_json(
                    {"type": "error", "detail": str(exc)},
                )
    except WebSocketDisconnect:
        pass  # Client disconnected — nothing to clean up


# ---- Learning routes ----

learning_router = APIRouter(prefix="/v1/learning", tags=["learning"])


@learning_router.get("/stats")
async def learning_stats(request: Request):
    """Return learning system statistics across all sub-policies."""
    result: Dict[str, Any] = {}

    # Skill discovery
    try:
        from openjarvis.learning.agents.skill_discovery import SkillDiscovery

        discovery = SkillDiscovery()
        result["skill_discovery"] = {
            "available": True,
            "discovered_count": len(discovery.discovered_skills),
        }
    except Exception as exc:
        logger.warning("Failed to load skill discovery stats: %s", exc)
        result["skill_discovery"] = {"available": False}

    return result


@learning_router.get("/policy")
async def learning_policy(request: Request):
    """Return current routing policy configuration."""
    result: Dict[str, Any] = {}

    # Load config and extract learning section
    try:
        from openjarvis.core.config import load_config

        config = load_config()
        lc = config.learning
        result["enabled"] = lc.enabled
        result["update_interval"] = lc.update_interval
        result["auto_update"] = lc.auto_update
        result["routing"] = {
            "policy": lc.routing.policy,
            "min_samples": lc.routing.min_samples,
        }
        result["intelligence"] = {
            "policy": lc.intelligence.policy,
        }
        result["agent"] = {
            "policy": lc.agent.policy,
        }
        result["metrics"] = {
            "accuracy_weight": lc.metrics.accuracy_weight,
            "latency_weight": lc.metrics.latency_weight,
            "cost_weight": lc.metrics.cost_weight,
            "efficiency_weight": lc.metrics.efficiency_weight,
        }
    except Exception as exc:
        logger.warning("Failed to load learning config: %s", exc)
        result["enabled"] = False
        result["routing"] = {"policy": "heuristic", "min_samples": 5}
        result["intelligence"] = {"policy": "none"}
        result["agent"] = {"policy": "none"}
        result["metrics"] = {}

    return result


# ---- Speech routes ----

speech_router = APIRouter(prefix="/v1/speech", tags=["speech"])


@speech_router.post("/transcribe")
async def transcribe_speech(request: Request):
    """Transcribe uploaded audio to text."""
    backend = getattr(request.app.state, "speech_backend", None)
    if backend is None:
        raise HTTPException(status_code=501, detail="Speech backend not configured")

    form = await request.form()
    audio_file = form.get("file")
    if audio_file is None:
        raise HTTPException(status_code=400, detail="Missing 'file' field")

    audio_bytes = await audio_file.read()
    language = form.get("language")
    raw_hotwords = form.get("hotwords")
    if raw_hotwords is not None and not isinstance(raw_hotwords, str):
        raise HTTPException(status_code=400, detail="'hotwords' must be text")
    hotwords = (raw_hotwords or "").strip()[:200]
    extra = (
        {"hotwords": hotwords}
        if hotwords and getattr(backend, "supports_hotwords", False)
        else {}
    )

    # Detect format from filename
    filename = getattr(audio_file, "filename", "audio.wav")
    ext = filename.rsplit(".", 1)[-1] if "." in filename else "wav"

    try:
        result = await asyncio.to_thread(
            backend.transcribe,
            audio_bytes,
            format=ext,
            language=language or None,
            **extra,
        )
    except Exception as exc:
        logger.exception("Speech transcription failed")
        raise HTTPException(
            status_code=500,
            detail=f"Speech transcription failed: {exc}",
        ) from exc

    return {
        "text": result.text,
        "language": result.language,
        "confidence": result.confidence,
        "duration_seconds": result.duration_seconds,
    }


@speech_router.get("/health")
async def speech_health(request: Request):
    """Check if a speech backend is available."""
    backend = getattr(request.app.state, "speech_backend", None)
    if backend is None:
        return {"available": False, "reason": "No speech backend configured"}
    try:
        available = backend.health()
        reason = None
    except Exception as exc:
        logger.exception("Speech health check failed")
        available = False
        reason = str(exc)

    if not available and reason is None:
        last_error = getattr(backend, "last_error", None)
        if callable(last_error):
            reason = last_error()

    return {
        "available": available,
        "backend": backend.backend_id,
        **({"reason": reason} if reason else {}),
    }


# Synthesis is CPU-bound and runs in a worker thread; cap the input so one
# request cannot occupy that thread for minutes.
_MAX_TTS_CHARS = 5000


async def _resolve_tts_backend(request: Request):
    """Return a healthy TTS backend, resolved once and cached on app state.

    Backends load models on construction, so this stays lazy: a server whose
    users never ask for audio never pays for it.
    """
    app = request.app
    if getattr(app.state, "tts_resolved", False):
        return getattr(app.state, "tts_backend", None)

    # The first health probe can load Kokoro's model. A shared task keeps that
    # work off the event loop and coalesces concurrent probes, including when
    # the backend is unavailable. A later request may retry that failure.
    task = getattr(app.state, "tts_resolution_task", None)
    if task is None:

        def discover():
            from openjarvis.speech._tts_discovery import (
                get_tts_backend,
                voice_preferences,
            )

            config = getattr(app.state, "config", None)
            if config is None:
                from openjarvis.core.config import load_config

                config = load_config()

            preferred, _, _ = voice_preferences(config)
            return get_tts_backend(preferred)

        task = asyncio.create_task(asyncio.to_thread(discover))
        app.state.tts_resolution_task = task

    try:
        backend = await asyncio.shield(task)
    finally:
        if task.done() and getattr(app.state, "tts_resolution_task", None) is task:
            app.state.tts_resolution_task = None

    if backend is not None:
        app.state.tts_backend = backend
        app.state.tts_resolved = True
    return backend


def _tts_voice_and_speed(request: Request, backend) -> tuple[str, float]:
    """Resolve the voice ID and speed to use with *backend*.

    Voice IDs are not portable between backends, so a configured ``voice_id``
    applies only when the resolved backend is the configured one; otherwise the
    fallback backend's own default is used.
    """
    from openjarvis.speech._tts_discovery import default_voice_for, voice_preferences

    config = getattr(request.app.state, "config", None)
    if config is None:
        return "", 1.0

    preferred, voice_id, speed = voice_preferences(config)
    active = getattr(backend, "backend_id", "")
    if active and active != preferred:
        voice_id = default_voice_for(active)
    return voice_id, speed


@speech_router.post("/synthesize")
async def synthesize_speech(request: Request, body: SpeechSynthesizeRequest):
    """Synthesize text to speech and return the audio as WAV."""
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Missing 'text'")
    if len(text) > _MAX_TTS_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"Text exceeds {_MAX_TTS_CHARS} characters",
        )

    backend = await _resolve_tts_backend(request)
    if backend is None:
        raise HTTPException(
            status_code=501, detail="No text-to-speech backend available"
        )

    voice_id, speed = _tts_voice_and_speed(request, backend)
    if body.voice_id:
        voice_id = body.voice_id
    if body.speed is not None:
        speed = body.speed

    try:
        result = await asyncio.to_thread(
            backend.synthesize,
            text,
            voice_id=voice_id,
            speed=speed,
            output_format="wav",
        )
    except Exception as exc:
        logger.exception("Speech synthesis failed")
        raise HTTPException(status_code=500, detail="Speech synthesis failed") from exc

    return Response(
        content=result.audio,
        media_type="audio/wav",
        headers={
            "X-Voice-Id": result.voice_id or voice_id,
            "X-Sample-Rate": str(result.sample_rate),
        },
    )


@speech_router.get("/tts/health")
async def tts_health(request: Request):
    """Report whether voice output is available, and with which voice."""
    backend = await _resolve_tts_backend(request)
    if backend is None:
        return {"available": False, "reason": "No text-to-speech backend available"}

    voice_id, speed = _tts_voice_and_speed(request, backend)
    return {
        "available": True,
        "backend": getattr(backend, "backend_id", ""),
        "voice_id": voice_id,
        "speed": speed,
    }


# ---- Feedback routes ----

feedback_router = APIRouter(prefix="/v1/feedback", tags=["feedback"])


@feedback_router.post("")
async def submit_feedback(req: FeedbackScoreRequest, request: Request):
    """Submit feedback for a trace."""
    try:
        from openjarvis.core.config import DEFAULT_CONFIG_DIR
        from openjarvis.traces.store import TraceStore

        db_path = DEFAULT_CONFIG_DIR / "traces.db"
        if not db_path.exists():
            raise HTTPException(status_code=404, detail="No trace database")

        store = TraceStore(db_path)
        updated = store.update_feedback(req.trace_id, req.score)
        store.close()

        if not updated:
            raise HTTPException(
                status_code=404, detail=f"Trace '{req.trace_id}' not found"
            )
        return {"status": "recorded", "trace_id": req.trace_id}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@feedback_router.get("/stats")
async def feedback_stats(request: Request):
    """Get feedback statistics."""
    return {"total": 0, "mean_score": 0.0}


# ---- Optimize routes ----

optimize_router = APIRouter(prefix="/v1/optimize", tags=["optimize"])


@optimize_router.get("/runs")
async def list_optimize_runs(request: Request):
    """List optimization runs."""
    try:
        from openjarvis.core.config import DEFAULT_CONFIG_DIR
        from openjarvis.learning.optimize.store import OptimizationStore

        db_path = DEFAULT_CONFIG_DIR / "optimize.db"
        if not db_path.exists():
            return {"runs": []}

        store = OptimizationStore(db_path)
        runs = store.list_runs()
        store.close()
        return {"runs": runs}
    except Exception as exc:
        logger.warning("Failed to list optimization runs: %s", exc)
        return {"runs": []}


@optimize_router.get("/runs/{run_id}")
async def get_optimize_run(run_id: str, request: Request):
    """Get optimization run details."""
    try:
        from openjarvis.core.config import DEFAULT_CONFIG_DIR
        from openjarvis.learning.optimize.store import OptimizationStore

        db_path = DEFAULT_CONFIG_DIR / "optimize.db"
        if not db_path.exists():
            return {"run_id": run_id, "status": "not_found"}

        store = OptimizationStore(db_path)
        run = store.get_run(run_id)
        store.close()

        if run is None:
            return {"run_id": run_id, "status": "not_found"}

        return {
            "run_id": run.run_id,
            "status": run.status,
            "benchmark": run.benchmark,
            "trials": len(run.trials),
            "best_trial_id": (run.best_trial.trial_id if run.best_trial else None),
        }
    except Exception as exc:
        logger.warning("Failed to get optimization run %s: %s", run_id, exc)
        return {"run_id": run_id, "status": "not_found"}


@optimize_router.post("/runs")
async def start_optimize_run(req: OptimizeRunRequest, request: Request):
    """Start a new optimization run."""
    return {"status": "started", "run_id": "placeholder"}


def include_all_routes(app) -> None:
    """Include all extended API routers in a FastAPI app."""
    from openjarvis.server.approval_routes import (
        router as approval_router,  # noqa: PLC0415
    )

    app.include_router(approval_router)
    app.include_router(agents_router)
    app.include_router(memory_router)
    app.include_router(traces_router)
    app.include_router(telemetry_router)
    app.include_router(skills_router)
    app.include_router(sessions_router)
    app.include_router(budget_router)
    app.include_router(metrics_router)
    app.include_router(websocket_router)
    app.include_router(learning_router)
    app.include_router(speech_router)
    app.include_router(feedback_router)
    app.include_router(optimize_router)

    # Agent Manager routes (if available)
    try:
        if hasattr(app.state, "agent_manager") and app.state.agent_manager:
            from openjarvis.server.agent_manager_routes import (  # noqa: PLC0415
                create_agent_manager_router,
            )

            (
                agents_r,
                templates_r,
                global_r,
                tools_r,
            ) = create_agent_manager_router(app.state.agent_manager)
            app.include_router(agents_r)
            app.include_router(templates_r)
            app.include_router(global_r)
            app.include_router(tools_r)
    except ImportError:
        pass

    # WebSocket bridge for real-time agent events. Must subscribe on the
    # same EventBus instance channels/agents actually publish to
    # (app.state.bus, set in server/app.py) — the get_event_bus() global
    # singleton is a *different* bus that nothing in `jarvis serve` ever
    # publishes to, so events silently never reached this endpoint.
    try:
        from openjarvis.core.events import get_event_bus
        from openjarvis.server.ws_bridge import create_ws_router

        ws_router = create_ws_router(getattr(app.state, "bus", None) or get_event_bus())
        app.include_router(ws_router)
    except Exception:
        logger.debug("WebSocket bridge not available", exc_info=True)


__all__ = [
    "include_all_routes",
    "agents_router",
    "memory_router",
    "traces_router",
    "telemetry_router",
    "skills_router",
    "sessions_router",
    "budget_router",
    "metrics_router",
    "websocket_router",
    "learning_router",
    "speech_router",
    "feedback_router",
    "optimize_router",
]
