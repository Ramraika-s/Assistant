"""Two-stage unified hybrid retriever across memory.db, knowledge.db, and durable facts.

Stage 1: FTS5 BM25 + Qwen3 float32 cosine similarity on both ``memory.db``
(``SQLiteMemory``) and ``knowledge.db`` (``KnowledgeStore``), fused via
Reciprocal Rank Fusion (RRF) into the top ``stage1_top_k`` (default 32)
deduplicated candidates.

Stage 2: Single batched ``:8082`` Qwen3-Reranker-0.6B pass, thresholded by
``rerank_min_score`` (default 0.25) and capped at ``final_top_k`` (default 6)
and ``context_max_tokens`` (default 2048).

Durable facts from ``memory_facts.jsonl`` are injected alongside chunks (all
if ``<= 50`` facts / ~600 tokens, else reranked via ``:8082``).

This module runs strictly *outside* the chat engine's ``energy_monitor.sample()``
bracket so retrieval watts never contaminate chat ``energy_per_token_j``.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

_RRF_K = 60.0
_CHARS_PER_TOKEN = 4
_DIRECT_FACT_LIMIT = 50
_FACT_TOKEN_BUDGET = 600


def _format_source_label(raw_source: str, store_kind: str) -> str:
    src = (raw_source or "").strip()
    low = src.lower()
    if not src:
        return "Memory" if store_kind == "memory" else "Knowledge"
    if "obsidian" in low:
        return "Obsidian"
    if "whatsapp" in low:
        return "WhatsApp"
    if "hackernews" in low or "hacker_news" in low or low == "hn":
        return "HackerNews"
    if "upload" in low or "file" in low:
        return "Upload"
    if low == "web" or "web_captures" in low:
        return "Web Capture (Untrusted)"
    if store_kind == "memory":
        return f"Memory ({src})" if len(src) <= 32 else "Memory"
    return src.capitalize() if len(src) <= 32 else src[:32]


def _content_fingerprint(text: str) -> str:
    norm = " ".join((text or "").split()).lower()
    return hashlib.sha1(norm.encode("utf-8", errors="ignore")).hexdigest()


@dataclass(slots=True)
class RetrievedChunk:
    """A single ranked chunk with source provenance."""

    content: str
    source: str
    score: float
    store: str = "memory"
    doc_id: str = ""

    def snippet(self, max_chars: int = 240) -> str:
        clean = " ".join(self.content.split())
        if len(clean) <= max_chars:
            return clean
        return clean[: max_chars - 1].rstrip() + "…"


@dataclass(slots=True)
class RetrievalBundle:
    """Complete retrieval output ready for system-prompt injection and UI provenance."""

    chunks: List[RetrievedChunk] = field(default_factory=list)
    facts: List[Dict[str, Any]] = field(default_factory=list)
    system_context: str = ""
    provenance: Dict[str, Any] = field(
        default_factory=lambda: {
            "chunk_count": 0,
            "fact_count": 0,
            "chunks": [],
            "facts": [],
        }
    )


class UnifiedRetriever:
    """Hybrid two-stage retriever combining memory.db, knowledge.db, and facts."""

    def __init__(
        self,
        *,
        memory_store: Any = None,
        knowledge_store: Any = None,
        fact_store: Any = None,
        embedding_client: Any = None,
        reranker_client: Any = None,
        stage1_top_k: int = 32,
        final_top_k: int = 6,
        rerank_min_score: float = 0.25,
        context_max_tokens: int = 2048,
        mrl_dim: int = 512,
    ) -> None:
        self._memory_store = memory_store
        self._knowledge_store = knowledge_store
        self._fact_store = fact_store
        self._embedding_client = embedding_client
        self._reranker_client = reranker_client

        self.stage1_top_k = int(stage1_top_k)
        self.final_top_k = int(final_top_k)
        self.rerank_min_score = float(rerank_min_score)
        self.context_max_tokens = int(context_max_tokens)
        self.mrl_dim = int(mrl_dim)

    def apply_config(self, updates: Dict[str, Any]) -> None:
        """Apply live configuration updates from PATCH /v1/memory/config."""
        if "stage1_top_k" in updates:
            self.stage1_top_k = max(1, int(updates["stage1_top_k"]))
        if "final_top_k" in updates:
            self.final_top_k = max(1, int(updates["final_top_k"]))
        if "rerank_min_score" in updates:
            self.rerank_min_score = max(
                0.0, min(1.0, float(updates["rerank_min_score"]))
            )
        if "context_max_tokens" in updates:
            self.context_max_tokens = max(128, int(updates["context_max_tokens"]))
        if "mrl_dim" in updates:
            self.mrl_dim = max(64, int(updates["mrl_dim"]))

    # -- lazy getters -------------------------------------------------------

    def _get_memory_store(self) -> Any:
        if self._memory_store is None:
            from openjarvis.tools.storage.sqlite import SQLiteMemory

            self._memory_store = SQLiteMemory()
        return self._memory_store

    def _get_knowledge_store(self) -> Any:
        if self._knowledge_store is None:
            try:
                from openjarvis.connectors.store import KnowledgeStore
                from openjarvis.core.paths import get_config_dir

                self._knowledge_store = KnowledgeStore(
                    get_config_dir() / "knowledge.db"
                )
            except Exception:  # noqa: BLE001
                logger.debug("KnowledgeStore unavailable", exc_info=True)
                return None
        return self._knowledge_store

    def _get_fact_store(self) -> Any:
        if self._fact_store is None:
            from openjarvis.memory.store import LocalFactStore

            self._fact_store = LocalFactStore()
        return self._fact_store

    def _get_embedding_client(self) -> Any:
        if self._embedding_client is None:
            from openjarvis.engine.retrieval_daemons import get_embedding_client

            self._embedding_client = get_embedding_client()
        return self._embedding_client

    def _get_reranker_client(self) -> Any:
        if self._reranker_client is None:
            from openjarvis.engine.retrieval_daemons import get_reranker_client

            self._reranker_client = get_reranker_client()
        return self._reranker_client

    @staticmethod
    def _stores_have_vectors(mstore: Any, kstore: Any) -> bool:
        """Return True if either store contains (or may contain) vector rows.

        Avoids cold-starting/calling ``llama-embed :8081`` on empty DBs while
        staying conservative for custom/mock store doubles without ``_conn``.
        """
        for store_obj, sql in (
            (mstore, "SELECT 1 FROM documents WHERE embedding IS NOT NULL LIMIT 1"),
            (
                kstore,
                "SELECT 1 FROM knowledge_chunks WHERE embedding IS NOT NULL "
                "AND deleted_at IS NULL LIMIT 1",
            ),
        ):
            if store_obj is None:
                continue
            conn = getattr(store_obj, "_conn", None)
            if conn is None:
                return True
            try:
                lock = getattr(store_obj, "_lock", None)
                if lock is not None:
                    with lock:
                        row = conn.execute(sql).fetchone()
                else:
                    row = conn.execute(sql).fetchone()
                if row is not None:
                    return True
            except Exception:  # noqa: BLE001
                return True
        return False

    # -- vector search over KnowledgeStore ----------------------------------

    def _search_knowledge_vectors(
        self,
        kstore: Any,
        q_vec: np.ndarray,
        top_k: int,
    ) -> List[RetrievedChunk]:
        conn = getattr(kstore, "_conn", None)
        if conn is None or q_vec.size == 0:
            return []
        expected_bytes = q_vec.size * 4
        try:
            rows = conn.execute(
                """
                SELECT id, content, source, title, embedding
                FROM knowledge_chunks
                WHERE embedding IS NOT NULL
                  AND deleted_at IS NULL
                  AND length(embedding) = ?
                """,
                (expected_bytes,),
            ).fetchall()
        except Exception:  # noqa: BLE001
            logger.debug("Knowledge vector scan failed", exc_info=True)
            return []

        scored: List[tuple[float, Any]] = []
        for row in rows:
            vec = np.frombuffer(row["embedding"], dtype=np.float32)
            v_norm = float(np.linalg.norm(vec))
            if v_norm <= 0.0:
                continue
            sim = float(np.dot(q_vec, vec) / v_norm)
            scored.append((sim, row))

        scored.sort(key=lambda item: item[0], reverse=True)
        out: List[RetrievedChunk] = []
        for sim, row in scored[:top_k]:
            label = _format_source_label(
                row["source"] or row["title"] or "", "knowledge"
            )
            out.append(
                RetrievedChunk(
                    content=row["content"],
                    source=label,
                    score=max(0.0, min(1.0, (sim + 1.0) / 2.0)),
                    store="knowledge",
                    doc_id=str(row["id"]),
                )
            )
        return out

    # -- Stage 1: RRF fusion ------------------------------------------------

    def _stage1_candidates(self, query: str) -> List[RetrievedChunk]:
        ranked_lists: List[List[RetrievedChunk]] = []
        stage1_k = max(1, self.stage1_top_k)

        mstore = self._get_memory_store()
        kstore = self._get_knowledge_store()

        # 1a. FTS5 on memory.db
        if mstore is not None:
            try:
                mem_fts = mstore.retrieve(query, top_k=stage1_k)
                ranked_lists.append(
                    [
                        RetrievedChunk(
                            content=r.content,
                            source=_format_source_label(r.source, "memory"),
                            score=float(r.score),
                            store="memory",
                            doc_id=str(r.metadata.get("doc_id", "")),
                        )
                        for r in mem_fts
                    ]
                )
            except Exception:  # noqa: BLE001
                logger.warning("SQLiteMemory FTS5 retrieval failed", exc_info=True)

        # 1b. FTS5 on knowledge.db
        if kstore is not None:
            try:
                k_fts = kstore.retrieve(query, top_k=stage1_k)
                ranked_lists.append(
                    [
                        RetrievedChunk(
                            content=r.content,
                            source=_format_source_label(r.source, "knowledge"),
                            score=float(r.score),
                            store="knowledge",
                            doc_id=str(r.metadata.get("chunk_id", "")),
                        )
                        for r in k_fts
                    ]
                )
            except Exception:  # noqa: BLE001
                logger.warning("KnowledgeStore FTS5 retrieval failed", exc_info=True)

        # 1c. Dense vector search via :8081 (skip when both stores have zero vectors)
        has_vectors = self._stores_have_vectors(mstore, kstore)
        q_vec: Optional[np.ndarray] = None
        emb_client = self._get_embedding_client() if has_vectors else None
        if emb_client is not None:
            try:
                raw_q = emb_client.embed_query(query, mrl_dim=self.mrl_dim)
                arr = np.asarray(raw_q, dtype=np.float32)
                norm = float(np.linalg.norm(arr))
                if arr.ndim == 1 and arr.size > 0 and norm > 0.0:
                    q_vec = arr / norm
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Embedding daemon unavailable for query; FTS5-only Stage 1: %s",
                    exc,
                )

        if q_vec is not None:
            if mstore is not None and hasattr(mstore, "search_vector"):
                try:
                    mem_vec = mstore.search_vector(q_vec, top_k=stage1_k)
                    ranked_lists.append(
                        [
                            RetrievedChunk(
                                content=r.content,
                                source=_format_source_label(r.source, "memory"),
                                score=float(r.score),
                                store="memory",
                                doc_id=str(r.metadata.get("doc_id", "")),
                            )
                            for r in mem_vec
                        ]
                    )
                except Exception:  # noqa: BLE001
                    logger.debug("SQLiteMemory vector search failed", exc_info=True)

            if kstore is not None:
                k_vec = self._search_knowledge_vectors(kstore, q_vec, stage1_k)
                if k_vec:
                    ranked_lists.append(k_vec)

        # Fuse with Reciprocal Rank Fusion and deduplicate by content fingerprint
        rrf_scores: Dict[str, float] = {}
        best_chunk: Dict[str, RetrievedChunk] = {}

        for rlist in ranked_lists:
            for rank, chunk in enumerate(rlist, start=1):
                fp = _content_fingerprint(chunk.content)
                rrf_scores[fp] = rrf_scores.get(fp, 0.0) + (1.0 / (_RRF_K + rank))
                if fp not in best_chunk:
                    best_chunk[fp] = chunk

        if not rrf_scores:
            return []

        max_rrf = max(rrf_scores.values()) or 1.0
        ordered = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)
        candidates: List[RetrievedChunk] = []
        for fp, rrf_val in ordered[:stage1_k]:
            chunk = best_chunk[fp]
            candidates.append(
                RetrievedChunk(
                    content=chunk.content,
                    source=chunk.source,
                    score=min(1.0, rrf_val / max_rrf),
                    store=chunk.store,
                    doc_id=chunk.doc_id,
                )
            )
        return candidates

    # -- Stage 2: Batched Rerank --------------------------------------------

    def _stage2_rerank(
        self,
        query: str,
        candidates: List[RetrievedChunk],
    ) -> List[RetrievedChunk]:
        if not candidates:
            return []

        reranker = self._get_reranker_client()
        reranked: List[RetrievedChunk] = []

        if reranker is not None:
            try:
                scores = reranker.rerank(query, [c.content for c in candidates])
                if len(scores) == len(candidates):
                    for chunk, score in zip(candidates, scores):
                        s = float(score)
                        if s >= self.rerank_min_score:
                            reranked.append(
                                RetrievedChunk(
                                    content=chunk.content,
                                    source=chunk.source,
                                    score=s,
                                    store=chunk.store,
                                    doc_id=chunk.doc_id,
                                )
                            )
                    reranked.sort(key=lambda c: c.score, reverse=True)
                    return self._apply_token_budget(reranked[: self.final_top_k])
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Reranker daemon unavailable; falling back to Stage 1 RRF: %s",
                    exc,
                )

        # Fallback: keep Stage 1 RRF order capped by final_top_k & token budget
        return self._apply_token_budget(candidates[: self.final_top_k])

    def _apply_token_budget(
        self, chunks: Sequence[RetrievedChunk]
    ) -> List[RetrievedChunk]:
        max_chars = max(256, self.context_max_tokens * _CHARS_PER_TOKEN)
        kept: List[RetrievedChunk] = []
        used = 0
        for chunk in chunks:
            length = len(chunk.content)
            if kept and used + length > max_chars:
                break
            kept.append(chunk)
            used += length
        return kept

    # -- Durable Facts ------------------------------------------------------

    def _select_facts(self, query: str) -> List[Dict[str, Any]]:
        fstore = self._get_fact_store()
        if fstore is None:
            return []
        try:
            raw_facts = (
                fstore.list()
                if hasattr(fstore, "list")
                else fstore.list_facts()
                if hasattr(fstore, "list_facts")
                else []
            )
            all_facts = [f for f in raw_facts if getattr(f, "trusted_for_recall", True)]
        except Exception:  # noqa: BLE001
            logger.debug("Fact store read failed", exc_info=True)
            return []

        if not all_facts:
            return []

        budget_chars = _FACT_TOKEN_BUDGET * _CHARS_PER_TOKEN
        selected = all_facts

        if len(all_facts) > _DIRECT_FACT_LIMIT:
            reranker = self._get_reranker_client()
            if reranker is not None:
                try:
                    scores = reranker.rerank(query, [f.text for f in all_facts])
                    if len(scores) == len(all_facts):
                        paired = sorted(
                            zip(scores, all_facts),
                            key=lambda item: item[0],
                            reverse=True,
                        )
                        selected = [f for _, f in paired[:_DIRECT_FACT_LIMIT]]
                    else:
                        selected = all_facts[-_DIRECT_FACT_LIMIT:]
                except Exception:  # noqa: BLE001
                    selected = all_facts[-_DIRECT_FACT_LIMIT:]
            else:
                selected = all_facts[-_DIRECT_FACT_LIMIT:]

        out: List[Dict[str, Any]] = []
        used = 0
        for fact in selected:
            if out and used + len(fact.text) > budget_chars:
                break
            out.append({"id": fact.id, "text": fact.text})
            used += len(fact.text)
        return out

    # -- Public Entry Point -------------------------------------------------

    def retrieve(
        self,
        query: str,
        *,
        memory_enabled: bool = True,
    ) -> RetrievalBundle:
        """Run unified two-stage retrieval and return prompt context + provenance."""
        if not memory_enabled or not query or not query.strip():
            return RetrievalBundle()

        candidates = self._stage1_candidates(query)
        chunks = self._stage2_rerank(query, candidates)
        facts = self._select_facts(query)

        sections: List[str] = []
        if facts:
            fact_lines = "\n".join(f"- {f['text']}" for f in facts)
            sections.append(f"Remembered user facts:\n{fact_lines}")
        if chunks:
            chunk_lines = "\n\n".join(
                f"[{idx}] ({c.source}, score={c.score:.2f})\n{c.content}"
                for idx, c in enumerate(chunks, start=1)
            )
            sections.append(f"Relevant personal context:\n{chunk_lines}")

        system_context = "\n\n".join(sections)
        provenance = {
            "chunk_count": len(chunks),
            "fact_count": len(facts),
            "chunks": [
                {
                    "source": c.source,
                    "snippet": c.snippet(),
                    "score": round(c.score, 4),
                    "doc_id": c.doc_id,
                }
                for c in chunks
            ],
            "facts": facts,
        }
        return RetrievalBundle(
            chunks=chunks,
            facts=facts,
            system_context=system_context,
            provenance=provenance,
        )


__all__ = ["RetrievalBundle", "RetrievedChunk", "UnifiedRetriever"]
