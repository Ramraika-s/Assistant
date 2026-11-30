"""Server-side SQLite persistence for Web UI and Telegram conversations."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from openjarvis.core.paths import get_config_dir

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id                    TEXT PRIMARY KEY,
    title                 TEXT NOT NULL DEFAULT 'New chat',
    source                TEXT NOT NULL DEFAULT 'web',
    external_chat_id      TEXT,
    telegram_active       INTEGER NOT NULL DEFAULT 1,
    model_id              TEXT NOT NULL DEFAULT '',
    memory_enabled        INTEGER NOT NULL DEFAULT 1,
    last_extracted_msg_id TEXT,
    last_prompted_msg_id  TEXT,
    last_prompted_at      REAL NOT NULL,
    created_at            REAL NOT NULL,
    updated_at            REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_conv_updated ON conversations(updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_conv_telegram
    ON conversations(source, external_chat_id, telegram_active);

CREATE TABLE IF NOT EXISTS messages (
    id              TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT NOT NULL,
    content         TEXT NOT NULL,
    model_id        TEXT NOT NULL DEFAULT '',
    context_json    TEXT,
    tok_per_sec     REAL,
    latency_ms      REAL,
    created_at      REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_msg_conv_created
    ON messages(conversation_id, created_at ASC);

CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts
USING fts5(
    content,
    content='messages',
    content_rowid='rowid',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts(rowid, content) VALUES (new.rowid, new.content);
END;

CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, content)
    VALUES ('delete', old.rowid, old.content);
END;

CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, content)
    VALUES ('delete', old.rowid, old.content);
    INSERT INTO messages_fts(rowid, content) VALUES (new.rowid, new.content);
END;
"""


def _row_to_conv(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "title": row["title"],
        "source": row["source"],
        "external_chat_id": row["external_chat_id"],
        "telegram_active": bool(row["telegram_active"]),
        "model_id": row["model_id"] or "",
        "memory_enabled": bool(row["memory_enabled"]),
        "last_extracted_msg_id": row["last_extracted_msg_id"],
        "last_prompted_msg_id": row["last_prompted_msg_id"],
        "last_prompted_at": float(row["last_prompted_at"]),
        "created_at": float(row["created_at"]),
        "updated_at": float(row["updated_at"]),
    }


def _row_to_msg(row: sqlite3.Row) -> Dict[str, Any]:
    ctx = None
    if row["context_json"]:
        try:
            ctx = json.loads(row["context_json"])
        except (json.JSONDecodeError, TypeError):
            ctx = None
    return {
        "id": row["id"],
        "conversation_id": row["conversation_id"],
        "role": row["role"],
        "content": row["content"],
        "model_id": row["model_id"] or "",
        "context": ctx,
        "tok_per_sec": row["tok_per_sec"],
        "latency_ms": row["latency_ms"],
        "created_at": float(row["created_at"]),
    }


class ConversationStore:
    """Thread-safe SQLite store for unified Web UI and Telegram conversations."""

    def __init__(self, db_path: str | Path = "") -> None:
        if not db_path:
            db_path = get_config_dir() / "conversations.db"
        self._db_path = str(db_path)
        self._lock = threading.RLock()

        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA busy_timeout=10000;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.execute("PRAGMA recursive_triggers=ON;")
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass

    # -- Conversation CRUD --------------------------------------------------

    def create_conversation(
        self,
        *,
        conv_id: Optional[str] = None,
        title: str = "New chat",
        source: str = "web",
        external_chat_id: Optional[str] = None,
        telegram_active: bool = True,
        model_id: str = "",
        memory_enabled: bool = True,
    ) -> Dict[str, Any]:
        now = time.time()
        cid = conv_id or str(uuid.uuid4())
        ext_id = str(external_chat_id).strip() if external_chat_id is not None else None
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO conversations (
                    id, title, source, external_chat_id, telegram_active,
                    model_id, memory_enabled, last_extracted_msg_id,
                    last_prompted_msg_id, last_prompted_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?, ?)
                """,
                (
                    cid,
                    title or "New chat",
                    source or "web",
                    ext_id,
                    1 if telegram_active else 0,
                    model_id or "",
                    1 if memory_enabled else 0,
                    now,  # initialize last_prompted_at = created_at
                    now,
                    now,
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM conversations WHERE id = ?", (cid,)
            ).fetchone()
        conv = _row_to_conv(row)
        conv["messages"] = []
        return conv

    def list_conversations(self, *, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM conversations
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                c = _row_to_conv(r)
                c["unprompted_turns"] = self.count_unprompted_turns(c["id"])
                out.append(c)
            return out

    def get_conversation(
        self, conv_id: str, *, include_messages: bool = True
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM conversations WHERE id = ?", (conv_id,)
            ).fetchone()
            if row is None:
                return None
            conv = _row_to_conv(row)
            conv["unprompted_turns"] = self.count_unprompted_turns(conv_id)
            if include_messages:
                msg_rows = self._conn.execute(
                    """
                    SELECT * FROM messages
                    WHERE conversation_id = ?
                    ORDER BY created_at ASC, rowid ASC
                    """,
                    (conv_id,),
                ).fetchall()
                conv["messages"] = [_row_to_msg(m) for m in msg_rows]
            return conv

    def update_conversation(
        self,
        conv_id: str,
        *,
        title: Optional[str] = None,
        model_id: Optional[str] = None,
        memory_enabled: Optional[bool] = None,
        telegram_active: Optional[bool] = None,
    ) -> Optional[Dict[str, Any]]:
        sets: List[str] = []
        params: List[Any] = []
        if title is not None:
            sets.append("title = ?")
            params.append(title)
        if model_id is not None:
            sets.append("model_id = ?")
            params.append(model_id)
        if memory_enabled is not None:
            sets.append("memory_enabled = ?")
            params.append(1 if memory_enabled else 0)
        if telegram_active is not None:
            sets.append("telegram_active = ?")
            params.append(1 if telegram_active else 0)

        if not sets:
            return self.get_conversation(conv_id, include_messages=False)

        sets.append("updated_at = ?")
        params.append(time.time())
        params.append(conv_id)

        with self._lock:
            cur = self._conn.execute(
                f"UPDATE conversations SET {', '.join(sets)} WHERE id = ?",
                params,
            )
            self._conn.commit()
            if cur.rowcount == 0:
                return None
            return self.get_conversation(conv_id, include_messages=False)

    def delete_conversation(self, conv_id: str) -> bool:
        """Delete messages explicitly before conversation so messages_fts stays synced."""
        with self._lock:
            with self._conn:
                self._conn.execute(
                    "DELETE FROM messages WHERE conversation_id = ?", (conv_id,)
                )
                cur = self._conn.execute(
                    "DELETE FROM conversations WHERE id = ?", (conv_id,)
                )
            return cur.rowcount > 0

    # -- Messages -----------------------------------------------------------

    def add_message(
        self,
        conv_id: str,
        role: str,
        content: str,
        *,
        msg_id: Optional[str] = None,
        model_id: str = "",
        context: Optional[Dict[str, Any]] = None,
        tok_per_sec: Optional[float] = None,
        latency_ms: Optional[float] = None,
    ) -> Dict[str, Any]:
        now = time.time()
        mid = msg_id or str(uuid.uuid4())
        ctx_json = json.dumps(context) if context is not None else None
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO messages (
                        id, conversation_id, role, content, model_id,
                        context_json, tok_per_sec, latency_ms, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        mid,
                        conv_id,
                        role,
                        content,
                        model_id or "",
                        ctx_json,
                        tok_per_sec,
                        latency_ms,
                        now,
                    ),
                )
                # Auto-title from first user message if still default
                if role == "user" and content.strip():
                    conv_row = self._conn.execute(
                        "SELECT title FROM conversations WHERE id = ?", (conv_id,)
                    ).fetchone()
                    if conv_row and conv_row["title"] in (
                        "New chat",
                        "Telegram chat",
                        "",
                    ):
                        clean_title = " ".join(content.strip().split())[:60]
                        self._conn.execute(
                            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                            (clean_title, now, conv_id),
                        )
                    else:
                        self._conn.execute(
                            "UPDATE conversations SET updated_at = ? WHERE id = ?",
                            (now, conv_id),
                        )
                else:
                    self._conn.execute(
                        "UPDATE conversations SET updated_at = ? WHERE id = ?",
                        (now, conv_id),
                    )
            row = self._conn.execute(
                "SELECT * FROM messages WHERE id = ?", (mid,)
            ).fetchone()
        return _row_to_msg(row)

    # -- Search (FTS5) ------------------------------------------------------

    def search(self, query: str, *, limit: int = 20) -> List[Dict[str, Any]]:
        terms = re.findall(r"\w+", query or "")
        if not terms:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in terms)
        with self._lock:
            try:
                rows = self._conn.execute(
                    """
                    SELECT
                        c.*,
                        m.content AS matched_content,
                        bm25(messages_fts) AS rank
                    FROM messages_fts
                    JOIN messages m ON messages_fts.rowid = m.rowid
                    JOIN conversations c ON m.conversation_id = c.id
                    WHERE messages_fts MATCH ?
                    ORDER BY rank ASC
                    LIMIT ?
                    """,
                    (fts_query, max(1, int(limit)) * 3),
                ).fetchall()
            except sqlite3.OperationalError:
                return []

        seen: set[str] = set()
        results: List[Dict[str, Any]] = []
        for r in rows:
            cid = r["id"]
            if cid in seen:
                continue
            seen.add(cid)
            conv = _row_to_conv(r)
            snippet = " ".join((r["matched_content"] or "").split())[:180]
            conv["snippet"] = snippet
            results.append(conv)
            if len(results) >= limit:
                break
        return results

    # -- Extraction & Snooze Tracking ---------------------------------------

    def _messages_after(
        self, conv_id: str, marker_msg_id: Optional[str]
    ) -> List[Dict[str, Any]]:
        with self._lock:
            if not marker_msg_id:
                rows = self._conn.execute(
                    """
                    SELECT * FROM messages
                    WHERE conversation_id = ?
                    ORDER BY created_at ASC, rowid ASC
                    """,
                    (conv_id,),
                ).fetchall()
                return [_row_to_msg(r) for r in rows]

            marker_row = self._conn.execute(
                "SELECT rowid FROM messages WHERE id = ? AND conversation_id = ?",
                (marker_msg_id, conv_id),
            ).fetchone()
            if marker_row is None:
                rows = self._conn.execute(
                    """
                    SELECT * FROM messages
                    WHERE conversation_id = ?
                    ORDER BY created_at ASC, rowid ASC
                    """,
                    (conv_id,),
                ).fetchall()
                return [_row_to_msg(r) for r in rows]

            rows = self._conn.execute(
                """
                SELECT * FROM messages
                WHERE conversation_id = ? AND rowid > ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (conv_id, marker_row["rowid"]),
            ).fetchall()
            return [_row_to_msg(r) for r in rows]

    def get_unextracted_messages(self, conv_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT last_extracted_msg_id FROM conversations WHERE id = ?",
                (conv_id,),
            ).fetchone()
            if row is None:
                return []
            return self._messages_after(conv_id, row["last_extracted_msg_id"])

    def count_unprompted_turns(self, conv_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT last_prompted_msg_id, last_extracted_msg_id
                FROM conversations WHERE id = ?
                """,
                (conv_id,),
            ).fetchone()
            if row is None:
                return 0
            marker = row["last_prompted_msg_id"] or row["last_extracted_msg_id"]
            msgs = self._messages_after(conv_id, marker)
            return sum(1 for m in msgs if m["role"] == "user")

    def snooze_extraction(self, conv_id: str) -> Optional[Dict[str, Any]]:
        """Update last_prompted_msg_id & last_prompted_at without touching last_extracted_msg_id."""
        now = time.time()
        with self._lock:
            latest = self._conn.execute(
                """
                SELECT id FROM messages
                WHERE conversation_id = ?
                ORDER BY rowid DESC
                LIMIT 1
                """,
                (conv_id,),
            ).fetchone()
            latest_id = latest["id"] if latest else None
            cur = self._conn.execute(
                """
                UPDATE conversations
                SET last_prompted_msg_id = COALESCE(?, last_prompted_msg_id),
                    last_prompted_at = ?
                WHERE id = ?
                """,
                (latest_id, now, conv_id),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                return None
            return self.get_conversation(conv_id, include_messages=False)

    def mark_extracted(
        self, conv_id: str, up_to_msg_id: Optional[str]
    ) -> Optional[Dict[str, Any]]:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE conversations
                SET last_extracted_msg_id = COALESCE(?, last_extracted_msg_id),
                    last_prompted_msg_id = COALESCE(?, last_prompted_msg_id),
                    last_prompted_at = ?
                WHERE id = ?
                """,
                (up_to_msg_id, up_to_msg_id, now, conv_id),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                return None
            return self.get_conversation(conv_id, include_messages=False)

    # -- Telegram Thread Helpers --------------------------------------------

    def get_or_create_active_telegram_thread(
        self, chat_id: str | int, *, default_model_id: str = ""
    ) -> Dict[str, Any]:
        cid_str = str(chat_id).strip()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM conversations
                WHERE source = 'telegram'
                  AND external_chat_id = ?
                  AND telegram_active = 1
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (cid_str,),
            ).fetchone()
            if row is not None:
                return self.get_conversation(row["id"], include_messages=True)  # type: ignore[return-value]
        return self.create_conversation(
            title="Telegram chat",
            source="telegram",
            external_chat_id=cid_str,
            telegram_active=True,
            model_id=default_model_id,
            memory_enabled=True,
        )

    def archive_telegram_thread(
        self, chat_id: str | int, *, default_model_id: str = ""
    ) -> Dict[str, Any]:
        """Flip current active Telegram thread to telegram_active=0 (keeping external_chat_id)
        and open a fresh active thread."""
        cid_str = str(chat_id).strip()
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                UPDATE conversations
                SET telegram_active = 0, updated_at = ?
                WHERE source = 'telegram'
                  AND external_chat_id = ?
                  AND telegram_active = 1
                """,
                (now, cid_str),
            )
            self._conn.commit()
        return self.create_conversation(
            title="Telegram chat",
            source="telegram",
            external_chat_id=cid_str,
            telegram_active=True,
            model_id=default_model_id,
            memory_enabled=True,
        )


__all__ = ["ConversationStore"]
