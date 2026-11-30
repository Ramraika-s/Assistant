"""SQLite/FTS5 + vector memory backend — pure Python, zero native dependencies."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

if TYPE_CHECKING:
    import numpy as np

from openjarvis.core.events import EventType, get_event_bus
from openjarvis.core.paths import get_config_dir
from openjarvis.core.registry import MemoryRegistry
from openjarvis.tools.storage._stubs import (
    MemoryBackend,
    RetrievalResult,
)

logger = logging.getLogger(__name__)


def _check_fts5(conn: sqlite3.Connection) -> bool:
    """Return True if the SQLite build includes FTS5."""
    try:
        opts = conn.execute("PRAGMA compile_options").fetchall()
        return any("FTS5" in o[0].upper() for o in opts)
    except sqlite3.Error:
        return False


def _build_fts_query(query: str) -> str:
    """Convert plain-text query into a safe FTS5 MATCH expression."""
    terms = re.findall(r"\w+", query)
    if not terms:
        return ""
    return " OR ".join(f'"{term}"' for term in terms)


def _normalize_bm25(raw_bm25: float) -> float:
    """Normalize SQLite FTS5 bm25() (negative or 0 on tiny DBs) into (0, 1]."""
    magnitude = abs(float(raw_bm25 or 0.0))
    return (magnitude + 1.0) / (magnitude + 2.0)


def _encode_embedding(
    vec: Optional[Sequence[float] | np.ndarray | bytes],
) -> Optional[bytes]:
    if vec is None:
        return None
    if isinstance(vec, (bytes, bytearray, memoryview)):
        return bytes(vec)
    import numpy as np

    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        return None
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.tobytes()


@MemoryRegistry.register("sqlite")
class SQLiteMemory(MemoryBackend):
    """Full-text + vector memory backend using stdlib ``sqlite3`` + FTS5.

    Supports hybrid retrieval (FTS5 BM25 + optional float32 embeddings stored
    as BLOBs) without requiring the native ``openjarvis_rust`` extension.
    """

    backend_id: str = "sqlite"

    def __init__(self, db_path: str | Path = "") -> None:
        if not db_path:
            db_path = str(get_config_dir() / "memory.db")

        self._db_path = str(db_path)
        self._lock = threading.RLock()

        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA busy_timeout=10000;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._has_fts5 = _check_fts5(self._conn)
        self._create_tables()

    def _create_tables(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id              TEXT PRIMARY KEY,
                    content         TEXT NOT NULL,
                    source          TEXT NOT NULL DEFAULT '',
                    metadata        TEXT NOT NULL DEFAULT '{}',
                    created_at      REAL NOT NULL,
                    embedding       BLOB,
                    embedding_model TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_documents_source
                    ON documents(source);
                CREATE INDEX IF NOT EXISTS idx_documents_created_at
                    ON documents(created_at DESC);
                """
            )
            # Additive migration for older memory.db files
            existing_cols = {
                row[1]
                for row in self._conn.execute("PRAGMA table_info(documents)").fetchall()
            }
            if "embedding" not in existing_cols:
                self._conn.execute("ALTER TABLE documents ADD COLUMN embedding BLOB")
            if "embedding_model" not in existing_cols:
                self._conn.execute(
                    "ALTER TABLE documents ADD COLUMN "
                    "embedding_model TEXT NOT NULL DEFAULT ''"
                )

            if self._has_fts5:
                self._conn.executescript(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts
                    USING fts5(
                        content,
                        source,
                        content='documents',
                        content_rowid='rowid',
                        tokenize='porter unicode61'
                    );

                    CREATE TRIGGER IF NOT EXISTS documents_ai
                    AFTER INSERT ON documents BEGIN
                        INSERT INTO documents_fts(rowid, content, source)
                        VALUES (new.rowid, new.content, new.source);
                    END;

                    CREATE TRIGGER IF NOT EXISTS documents_ad
                    AFTER DELETE ON documents BEGIN
                        INSERT INTO documents_fts(
                            documents_fts, rowid, content, source
                        )
                        VALUES ('delete', old.rowid, old.content, old.source);
                    END;

                    CREATE TRIGGER IF NOT EXISTS documents_au
                    AFTER UPDATE ON documents BEGIN
                        INSERT INTO documents_fts(
                            documents_fts, rowid, content, source
                        )
                        VALUES ('delete', old.rowid, old.content, old.source);
                        INSERT INTO documents_fts(rowid, content, source)
                        VALUES (new.rowid, new.content, new.source);
                    END;
                    """
                )
            self._conn.commit()

    def store(
        self,
        content: str,
        *,
        source: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        embedding: Optional[Sequence[float] | np.ndarray | bytes] = None,
        embedding_model: str = "",
    ) -> str:
        """Persist *content* and return a unique document UUID."""
        doc_id = str(uuid.uuid4())
        meta_json = json.dumps(metadata or {})
        emb_blob = _encode_embedding(embedding)
        now = time.time()

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO documents (
                    id, content, source, metadata,
                    created_at, embedding, embedding_model
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    content,
                    source or "",
                    meta_json,
                    now,
                    emb_blob,
                    embedding_model or "",
                ),
            )
            self._conn.commit()

        bus = get_event_bus()
        bus.publish(
            EventType.MEMORY_STORE,
            {
                "backend": self.backend_id,
                "doc_id": doc_id,
                "source": source,
            },
        )
        return doc_id

    def store_with_embedding(
        self,
        content: str,
        *,
        source: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        embedding: Optional[Sequence[float] | np.ndarray | bytes] = None,
        embedding_model: str = "",
    ) -> str:
        """Explicit helper to store *content* with an optional vector embedding."""
        return self.store(
            content,
            source=source,
            metadata=metadata,
            embedding=embedding,
            embedding_model=embedding_model,
        )

    def replace_source(
        self,
        source: str,
        documents: List[tuple[str, Optional[Dict[str, Any]]]],
        *,
        embeddings: Optional[
            Sequence[Optional[Sequence[float] | np.ndarray | bytes]]
        ] = None,
        embedding_model: str = "",
    ) -> List[str]:
        """Atomically replace all documents associated with *source*."""
        doc_ids: List[str] = []
        now = time.time()
        with self._lock:
            with self._conn:
                self._conn.execute("DELETE FROM documents WHERE source = ?", (source,))
                for idx, (content, metadata) in enumerate(documents):
                    doc_id = str(uuid.uuid4())
                    doc_ids.append(doc_id)
                    meta_json = json.dumps(metadata or {})
                    emb_raw = (
                        embeddings[idx]
                        if embeddings and idx < len(embeddings)
                        else None
                    )
                    emb_blob = _encode_embedding(emb_raw)
                    self._conn.execute(
                        """
                        INSERT INTO documents (
                            id, content, source, metadata,
                            created_at, embedding, embedding_model
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            doc_id,
                            content,
                            source,
                            meta_json,
                            now,
                            emb_blob,
                            embedding_model or "",
                        ),
                    )

        bus = get_event_bus()
        for doc_id in doc_ids:
            bus.publish(
                EventType.MEMORY_STORE,
                {
                    "backend": self.backend_id,
                    "doc_id": doc_id,
                    "source": source,
                },
            )
        return doc_ids

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        **kwargs: Any,
    ) -> List[RetrievalResult]:
        """Search via FTS5 MATCH with small-DB-safe normalized BM25 ranking."""
        if not query or not query.strip():
            return []

        fts_query = _build_fts_query(query)
        if not fts_query:
            return []

        results: List[RetrievalResult] = []
        with self._lock:
            if self._has_fts5:
                try:
                    rows = self._conn.execute(
                        """
                        SELECT
                            d.id,
                            d.content,
                            d.source,
                            d.metadata,
                            bm25(documents_fts) AS rank
                        FROM documents_fts
                        JOIN documents d ON documents_fts.rowid = d.rowid
                        WHERE documents_fts MATCH ?
                        ORDER BY rank ASC
                        LIMIT ?
                        """,
                        (fts_query, max(1, int(top_k))),
                    ).fetchall()
                except sqlite3.OperationalError as exc:
                    if "fts5" in str(exc).lower():
                        rows = []
                    else:
                        raise
            else:
                like_pat = f"%{query.strip()}%"
                rows = self._conn.execute(
                    """
                    SELECT id, content, source, metadata, -1.0 AS rank
                    FROM documents
                    WHERE content LIKE ? OR source LIKE ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (like_pat, like_pat, max(1, int(top_k))),
                ).fetchall()

        for row in rows:
            try:
                meta = json.loads(row["metadata"]) if row["metadata"] else {}
            except (json.JSONDecodeError, TypeError):
                meta = {}
            meta.setdefault("doc_id", row["id"])
            results.append(
                RetrievalResult(
                    content=row["content"],
                    score=_normalize_bm25(row["rank"]),
                    source=row["source"] or "",
                    metadata=meta,
                )
            )

        bus = get_event_bus()
        bus.publish(
            EventType.MEMORY_RETRIEVE,
            {
                "backend": self.backend_id,
                "query": query,
                "num_results": len(results),
            },
        )
        return results

    def search_vector(
        self,
        query_vec: Sequence[float] | np.ndarray,
        *,
        top_k: int = 32,
    ) -> List[RetrievalResult]:
        """Cosine-similarity scan over embedded documents in ``documents``."""
        import numpy as np

        q = np.asarray(query_vec, dtype=np.float32)
        if q.ndim != 1 or q.size == 0:
            return []
        q_norm = float(np.linalg.norm(q))
        if q_norm <= 0.0:
            return []
        q = q / q_norm
        expected_bytes = q.size * 4

        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, content, source, metadata, embedding
                FROM documents
                WHERE embedding IS NOT NULL AND length(embedding) = ?
                """,
                (expected_bytes,),
            ).fetchall()

        if not rows:
            return []

        scored: List[tuple[float, sqlite3.Row]] = []
        for row in rows:
            vec = np.frombuffer(row["embedding"], dtype=np.float32)
            v_norm = float(np.linalg.norm(vec))
            if v_norm <= 0.0:
                continue
            sim = float(np.dot(q, vec) / v_norm)
            scored.append((sim, row))

        scored.sort(key=lambda item: item[0], reverse=True)
        results: List[RetrievalResult] = []
        for sim, row in scored[: max(1, int(top_k))]:
            try:
                meta = json.loads(row["metadata"]) if row["metadata"] else {}
            except (json.JSONDecodeError, TypeError):
                meta = {}
            meta.setdefault("doc_id", row["id"])
            results.append(
                RetrievalResult(
                    content=row["content"],
                    score=max(0.0, min(1.0, (sim + 1.0) / 2.0)),
                    source=row["source"] or "",
                    metadata=meta,
                )
            )
        return results

    def list_recent(self, *, limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
        """Return recent documents for UI inspection and management."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, content, source, metadata, created_at,
                       (embedding IS NOT NULL) AS has_embedding,
                       embedding_model
                FROM documents
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                (max(1, int(limit)), max(0, int(offset))),
            ).fetchall()

        out: List[Dict[str, Any]] = []
        for row in rows:
            try:
                meta = json.loads(row["metadata"]) if row["metadata"] else {}
            except (json.JSONDecodeError, TypeError):
                meta = {}
            out.append(
                {
                    "id": row["id"],
                    "content": row["content"],
                    "source": row["source"] or "",
                    "metadata": meta,
                    "created_at": row["created_at"],
                    "has_embedding": bool(row["has_embedding"]),
                    "embedding_model": row["embedding_model"] or "",
                }
            )
        return out

    def count_embedded(self) -> int:
        """Return the number of documents that have a stored vector embedding."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM documents WHERE embedding IS NOT NULL"
            ).fetchone()
            return int(row[0]) if row else 0

    def delete(self, doc_id: str) -> bool:
        """Delete a document by id. Returns True if a row was removed."""
        with self._lock:
            cur = self._conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def clear(self) -> None:
        """Remove all stored documents."""
        with self._lock:
            with self._conn:
                self._conn.execute("DELETE FROM documents")

    def count(self) -> int:
        """Return the number of stored documents."""
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()
            return int(row[0]) if row else 0

    def close(self) -> None:
        """Close the SQLite connection."""
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass


__all__ = ["SQLiteMemory"]
