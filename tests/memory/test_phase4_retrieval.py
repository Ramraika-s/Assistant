"""Phase 4 tests: pure-Python SQLiteMemory, LocalFactStore atomic RMW, FactExtractor,
UnifiedRetriever two-stage pipeline, and /v1/memory/* endpoints."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from openjarvis.connectors.store import KnowledgeStore
from openjarvis.memory.extractor import FactExtractor
from openjarvis.memory.store import TRUST_AUTO, LocalFactStore
from openjarvis.memory.unified_retriever import UnifiedRetriever
from openjarvis.server.api_routes import memory_router
from openjarvis.tools.storage.sqlite import SQLiteMemory


def test_sqlite_memory_small_db_bm25_and_vector(tmp_path: Path):
    mem = SQLiteMemory(db_path=tmp_path / "memory.db")
    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    d1 = mem.store_with_embedding(
        "Fedora Linux running on Ryzen 7 8840HS",
        source="notes.md",
        embedding=v1,
        embedding_model="qwen3-embedding-0.6b",
    )
    d2 = mem.store_with_embedding(
        "Pasta recipe with tomato sauce",
        source="cooking.md",
        embedding=v2,
        embedding_model="qwen3-embedding-0.6b",
    )

    fts_res = mem.retrieve("Fedora Ryzen", top_k=5)
    assert len(fts_res) == 1
    assert 0.0 < fts_res[0].score <= 1.0
    assert fts_res[0].metadata["doc_id"] == d1

    vec_res = mem.search_vector(
        np.array([0.99, 0.01, 0.0, 0.0], dtype=np.float32), top_k=2
    )
    assert len(vec_res) == 2
    assert vec_res[0].metadata["doc_id"] == d1
    assert vec_res[0].score > vec_res[1].score

    recent = mem.list_recent(limit=10)
    assert len(recent) == 2
    assert all(r["has_embedding"] for r in recent)
    assert mem.count_embedded() == 2
    assert mem.delete(d2) is True
    assert mem.count() == 1
    mem.close()


def test_local_fact_store_legacy_uuid_atomic_rmw_and_ops(tmp_path: Path):
    path = tmp_path / "memory_facts.jsonl"
    # Legacy row without an "id" field
    path.write_text(
        json.dumps(
            {
                "text": "User uses Fedora 45",
                "source": "legacy",
                "created_at": 1.0,
                "trust": "",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    store = LocalFactStore(path=path)
    facts1 = store.list()
    facts2 = store.list()
    assert len(facts1) == 1
    assert facts1[0].id == facts2[0].id  # deterministic UUID5 backfill
    legacy_id = facts1[0].id

    # apply_operations: UPDATE + ADD + NOOP
    summary = store.apply_operations(
        [
            {
                "op": "UPDATE",
                "id": legacy_id,
                "text": "User runs Fedora 45 on EliteBook 845 G11",
            },
            {"op": "ADD", "text": "Prefers concise answers"},
            {"op": "NOOP", "id": legacy_id, "text": "unchanged"},
        ],
        source="extract",
        trust=TRUST_AUTO,
    )
    assert summary == {"added": 1, "updated": 1, "noop": 1}
    after = store.list()
    assert len(after) == 2
    assert any("EliteBook 845 G11" in f.text for f in after)

    # Concurrent atomic writes from multiple threads must not corrupt JSONL
    errors: list[Exception] = []

    def worker(idx: int) -> None:
        try:
            store.add(f"Concurrent fact #{idx}", source="thread", trust=TRUST_AUTO)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert store.count() == 14

    # Delete by stable UUID
    assert store.delete_by_id(legacy_id) is True
    assert store.delete_by_id(legacy_id) is False
    assert store.count() == 13


def test_fact_extractor_structured_operations():
    mock_engine = MagicMock()
    mock_engine.generate.return_value = {
        "content": (
            "```json\n"
            '[{"op": "UPDATE", "id": "f-1", "text": "User prefers dark mode and Vim"},'
            ' {"op": "ADD", "text": "Building a local AI assistant"},'
            ' {"op": "UPDATE", "id": "bogus-id", "text": "should be ignored"}]\n'
            "```"
        )
    }
    extractor = FactExtractor(mock_engine, model="local-test")
    ops = extractor.extract_operations(
        [
            {
                "role": "user",
                "content": "I use dark mode and Vim for my local AI assistant.",
            }
        ],
        existing_facts=[{"id": "f-1", "text": "User prefers dark mode"}],
    )
    assert ops == [
        {"op": "UPDATE", "id": "f-1", "text": "User prefers dark mode and Vim"},
        {"op": "ADD", "text": "Building a local AI assistant"},
    ]


def test_unified_retriever_two_stage_and_fallbacks(tmp_path: Path):
    mem = SQLiteMemory(db_path=tmp_path / "memory.db")
    kstore = KnowledgeStore(db_path=tmp_path / "knowledge.db")
    fstore = LocalFactStore(path=tmp_path / "facts.jsonl")

    v_match = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v_other = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    mem.store_with_embedding(
        "My Vulkan llama-server runs on port 8080.",
        source="setup.md",
        embedding=v_match,
    )
    kstore.store(
        "Obsidian note about Radeon 780M GTT memory limits.",
        source="obsidian",
        source_id="note-1",
        embedding=v_match.tobytes(),
    )
    mem.store_with_embedding(
        "Unrelated gardening note about roses.",
        source="garden.md",
        embedding=v_other,
    )
    fstore.add("User prefers concise technical answers", source="manual")

    mock_emb = MagicMock()
    mock_emb.embed_query.return_value = v_match
    mock_rerank = MagicMock()
    # Return high score for Vulkan/Radeon chunks, low score for gardening
    mock_rerank.rerank.side_effect = lambda q, docs: [
        0.92 if ("Vulkan" in d or "Radeon" in d) else 0.05 for d in docs
    ]

    retriever = UnifiedRetriever(
        memory_store=mem,
        knowledge_store=kstore,
        fact_store=fstore,
        embedding_client=mock_emb,
        reranker_client=mock_rerank,
        rerank_min_score=0.25,
        final_top_k=6,
    )
    bundle = retriever.retrieve("llama-server Vulkan Radeon")
    assert bundle.provenance["chunk_count"] == 2
    assert bundle.provenance["fact_count"] == 1
    assert "Remembered user facts" in bundle.system_context
    assert "Relevant personal context" in bundle.system_context
    sources = {c["source"] for c in bundle.provenance["chunks"]}
    assert "Obsidian" in sources

    # Graceful fallback when both :8081 and :8082 fail
    mock_emb.embed_query.side_effect = RuntimeError("embed down")
    mock_rerank.rerank.side_effect = RuntimeError("rerank down")
    fallback_bundle = retriever.retrieve("Vulkan llama-server")
    assert fallback_bundle.provenance["chunk_count"] >= 1
    assert fallback_bundle.provenance["fact_count"] == 1

    # Disabled per-conversation memory returns empty bundle
    off_bundle = retriever.retrieve("Vulkan", memory_enabled=False)
    assert off_bundle.system_context == ""
    assert off_bundle.provenance["chunk_count"] == 0

    mem.close()
    kstore.close()


def test_memory_api_endpoints_crud_and_fallback(tmp_path: Path):
    app = FastAPI()
    app.include_router(memory_router)
    app.state.memory_backend = SQLiteMemory(db_path=tmp_path / "memory.db")
    app.state.fact_store = LocalFactStore(path=tmp_path / "facts.jsonl")

    client = TestClient(app, base_url="http://127.0.0.1")

    # Store text when :8081 is unavailable -> falls back to FTS5 without 500
    with patch(
        "openjarvis.server.api_routes._try_embed_texts",
        return_value=(None, ""),
    ):
        r = client.post(
            "/v1/memory/store", json={"content": "Remember to check GTT limit"}
        )
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "stored"
        assert data["embedded"] is False
        doc_id = data["id"]

    # Facts CRUD
    r = client.post("/v1/memory/facts", json={"text": "Uses EliteBook 845 G11"})
    assert r.status_code == 200
    fact_id = r.json()["fact"]["id"]

    r = client.get("/v1/memory/facts")
    assert r.status_code == 200
    assert r.json()["count"] == 1
    assert r.json()["facts"][0]["id"] == fact_id

    # Stats reports SQLite backend, entries, and facts
    r = client.get("/v1/memory/stats")
    assert r.status_code == 200
    stats = r.json()
    assert stats["available"] is True
    assert stats["entries"] >= 1
    assert stats["facts"] == 1
    assert "SQLite" in stats["backend"]

    # Documents list + delete
    r = client.get("/v1/memory/documents")
    assert r.status_code == 200
    assert len(r.json()["documents"]) == 1

    assert client.delete(f"/v1/memory/documents/{doc_id}").status_code == 200
    assert client.delete(f"/v1/memory/documents/{doc_id}").status_code == 404

    # Delete fact by UUID
    assert client.delete(f"/v1/memory/facts/{fact_id}").status_code == 200
    assert client.delete(f"/v1/memory/facts/{fact_id}").status_code == 404
    app.state.memory_backend.close()


def test_qwen3_embed_query_accepts_mrl_dim(monkeypatch, tmp_path):
    from unittest.mock import patch

    from openjarvis.engine.retrieval_daemons import Qwen3EmbeddingClient

    client = Qwen3EmbeddingClient(repo_root=tmp_path, port=18081)
    monkeypatch.setattr(client, "ensure_running", lambda: None)
    monkeypatch.setattr(client, "touch", lambda: None)

    mock_resp = type(
        "_Resp",
        (),
        {
            "raise_for_status": lambda self: None,
            "json": lambda self: {
                "data": [{"index": 0, "embedding": [float(i + 1) for i in range(1024)]}]
            },
        },
    )()
    with patch("httpx.post", return_value=mock_resp):
        vec = client.embed_query("check mrl slicing", mrl_dim=512)
    assert vec is not None
    assert vec.shape == (512,)


def test_unified_retriever_skips_embedder_when_stores_have_no_vectors(tmp_path: Path):
    mem = SQLiteMemory(db_path=tmp_path / "mem.db")
    kstore = KnowledgeStore(db_path=tmp_path / "knowledge.db")
    fstore = LocalFactStore(path=tmp_path / "facts.jsonl")

    calls = {"embed": 0}

    class _TrackingEmbedder:
        def embed_query(self, _query: str, *, mrl_dim: int = 512):
            calls["embed"] += 1
            return [0.1] * mrl_dim

    retriever = UnifiedRetriever(
        memory_store=mem,
        knowledge_store=kstore,
        fact_store=fstore,
        embedding_client=_TrackingEmbedder(),
    )
    bundle = retriever.retrieve("hello", memory_enabled=True)
    assert bundle.provenance["chunk_count"] == 0
    assert calls["embed"] == 0

    mem.close()
    kstore.close()
