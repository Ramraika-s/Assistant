"""SQLite WAL cache for web search results and fetched Markdown pages.

Stored at ``<OPENJARVIS_HOME>/web_cache.db`` (default ``.assistant/web_cache.db``).
- ``search_cache``: 15-minute TTL, max 500 rows (never caches empty results).
- ``fetch_cache``: 60-minute TTL, max 200 rows (never caches errors/WAF/empty).
- Every connection configures ``PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;
  PRAGMA busy_timeout=5000;``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from openjarvis.core.paths import get_config_dir

logger = logging.getLogger(__name__)

SEARCH_TTL_SECONDS = 15 * 60
SEARCH_MAX_ROWS = 500
FETCH_TTL_SECONDS = 60 * 60
FETCH_MAX_ROWS = 200

_TRACKING_PARAM_EXACT = frozenset(
    {
        "fbclid",
        "gclid",
        "mc_cid",
        "mc_eid",
    }
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS search_cache (
    cache_key    TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL,
    created_at   REAL NOT NULL,
    expires_at   REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_search_cache_expires ON search_cache(expires_at);
CREATE INDEX IF NOT EXISTS idx_search_cache_created ON search_cache(created_at);

CREATE TABLE IF NOT EXISTS fetch_cache (
    canonical_url TEXT PRIMARY KEY,
    final_url     TEXT NOT NULL,
    title         TEXT NOT NULL DEFAULT '',
    content_md    TEXT NOT NULL,
    content_type  TEXT NOT NULL DEFAULT '',
    tier          TEXT NOT NULL DEFAULT '',
    content_hash  TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at    REAL NOT NULL,
    expires_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_fetch_cache_expires ON fetch_cache(expires_at);
CREATE INDEX IF NOT EXISTS idx_fetch_cache_created ON fetch_cache(created_at);
"""


def canonicalize_url(url: str) -> str:
    """Return a canonical URL suitable as a stable cache and KB deduplication key.

    - Lowercases scheme and hostname.
    - Removes default ports (``:80`` for http, ``:443`` for https).
    - Strips ``#fragment``.
    - Removes tracking parameters (``utm_*``, ``fbclid``, ``gclid``, ``mc_cid``,
      ``mc_eid``) and sorts remaining query parameters while preserving
      meaningful parameters (``?v=``, ``?id=``, ``?page=``, etc.).
    """
    raw = (url or "").strip()
    if not raw:
        return ""
    parsed = urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if not host:
        return raw

    try:
        port = parsed.port
    except ValueError:
        port = None

    if ":" in host and not host.startswith("["):
        host_fmt = f"[{host}]"
    else:
        host_fmt = host

    if (
        port is None
        or (scheme == "http" and port == 80)
        or (scheme == "https" and port == 443)
    ):
        netloc = host_fmt
    else:
        netloc = f"{host_fmt}:{port}"

    # Keep userinfo only if non-empty (rare for public URLs)
    path = parsed.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")

    kept_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_PARAM_EXACT
    ]
    kept_params.sort(key=lambda kv: (kv[0], kv[1]))
    query = urlencode(kept_params, doseq=True)

    return urlunparse((scheme, netloc, path, "", query, ""))


def build_search_cache_key(
    *,
    query: str,
    category: str,
    time_range: Optional[str],
    region: str,
    include_domains: Optional[List[str]],
    exclude_domains: Optional[List[str]],
    filetype: Optional[str],
    page: int,
    max_results: int,
) -> str:
    """Build a deterministic SHA-256 cache key covering every search parameter."""
    normalized_query = " ".join((query or "").strip().lower().split())
    key_obj = {
        "q": normalized_query,
        "cat": (category or "general").lower(),
        "tr": (time_range or "").lower(),
        "reg": (region or "").lower(),
        "inc": sorted(set(include_domains or [])),
        "exc": sorted(set(exclude_domains or [])),
        "ft": (filetype or "").lower(),
        "p": int(page),
        "n": int(max_results),
    }
    raw = json.dumps(key_obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class CachedFetchEntry:
    """A cached fetched page stored in ``fetch_cache``."""

    canonical_url: str
    final_url: str
    title: str
    content_md: str
    content_type: str
    tier: str
    content_hash: str
    metadata: Dict[str, Any]
    created_at: float
    expires_at: float


class WebCache:
    """Thread-safe SQLite WAL cache for search and fetch results."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self._explicit_path = Path(db_path) if db_path is not None else None
        self._lock = threading.RLock()
        self._initialized_path: Optional[Path] = None

    @property
    def db_path(self) -> Path:
        if self._explicit_path is not None:
            return self._explicit_path
        return get_config_dir() / "web_cache.db"

    def _connect(self) -> sqlite3.Connection:
        path = self.db_path
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), timeout=5.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        if self._initialized_path != path:
            conn.executescript(_SCHEMA_SQL)
            conn.commit()
            self._initialized_path = path
        return conn

    # -- Synchronous core operations ----------------------------------------

    def get_search_sync(self, cache_key: str) -> Optional[Dict[str, Any]]:
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT payload_json, expires_at FROM search_cache WHERE cache_key = ?",
                    (cache_key,),
                ).fetchone()
                if row is None:
                    return None
                if float(row["expires_at"]) <= now:
                    conn.execute(
                        "DELETE FROM search_cache WHERE cache_key = ?", (cache_key,)
                    )
                    conn.commit()
                    return None
                return json.loads(row["payload_json"])
            finally:
                conn.close()

    def put_search_sync(
        self,
        cache_key: str,
        payload: Dict[str, Any],
        *,
        ttl_seconds: int = SEARCH_TTL_SECONDS,
    ) -> bool:
        """Persist search results. Refuses to cache empty result lists."""
        results = payload.get("results")
        if not results:
            return False
        now = time.time()
        expires_at = now + ttl_seconds
        serialized = json.dumps(payload, ensure_ascii=False)
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO search_cache
                        (cache_key, payload_json, created_at, expires_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (cache_key, serialized, now, expires_at),
                )
                # Evict expired and enforce LRU cap
                conn.execute("DELETE FROM search_cache WHERE expires_at <= ?", (now,))
                conn.execute(
                    """
                    DELETE FROM search_cache
                    WHERE cache_key IN (
                        SELECT cache_key FROM search_cache
                        ORDER BY created_at DESC
                        LIMIT -1 OFFSET ?
                    )
                    """,
                    (SEARCH_MAX_ROWS,),
                )
                conn.commit()
                return True
            finally:
                conn.close()

    def get_fetch_sync(
        self, url: str, *, allow_expired: bool = False
    ) -> Optional[CachedFetchEntry]:
        canon = canonicalize_url(url)
        if not canon:
            return None
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    """
                    SELECT canonical_url, final_url, title, content_md,
                           content_type, tier, content_hash, metadata_json,
                           created_at, expires_at
                    FROM fetch_cache
                    WHERE canonical_url = ?
                    """,
                    (canon,),
                ).fetchone()
                if row is None:
                    return None
                if not allow_expired and float(row["expires_at"]) <= now:
                    conn.execute(
                        "DELETE FROM fetch_cache WHERE canonical_url = ?", (canon,)
                    )
                    conn.commit()
                    return None
                meta = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
                return CachedFetchEntry(
                    canonical_url=row["canonical_url"],
                    final_url=row["final_url"],
                    title=row["title"],
                    content_md=row["content_md"],
                    content_type=row["content_type"],
                    tier=row["tier"],
                    content_hash=row["content_hash"],
                    metadata=meta,
                    created_at=float(row["created_at"]),
                    expires_at=float(row["expires_at"]),
                )
            finally:
                conn.close()

    def put_fetch_sync(
        self,
        *,
        url: str,
        final_url: str,
        title: str,
        content_md: str,
        content_type: str,
        tier: str,
        content_hash: str,
        metadata: Optional[Dict[str, Any]] = None,
        ttl_seconds: int = FETCH_TTL_SECONDS,
    ) -> bool:
        """Persist extracted Markdown for *url*. Refuses to cache empty content."""
        if not content_md or not content_md.strip():
            return False
        canon = canonicalize_url(url)
        if not canon:
            return False
        now = time.time()
        expires_at = now + ttl_seconds
        meta_json = json.dumps(metadata or {}, ensure_ascii=False)
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO fetch_cache
                        (canonical_url, final_url, title, content_md,
                         content_type, tier, content_hash, metadata_json,
                         created_at, expires_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        canon,
                        final_url or url,
                        title or "",
                        content_md,
                        content_type or "",
                        tier or "",
                        content_hash,
                        meta_json,
                        now,
                        expires_at,
                    ),
                )
                conn.execute("DELETE FROM fetch_cache WHERE expires_at <= ?", (now,))
                conn.execute(
                    """
                    DELETE FROM fetch_cache
                    WHERE canonical_url IN (
                        SELECT canonical_url FROM fetch_cache
                        ORDER BY created_at DESC
                        LIMIT -1 OFFSET ?
                    )
                    """,
                    (FETCH_MAX_ROWS,),
                )
                conn.commit()
                return True
            finally:
                conn.close()

    def clear_all_sync(self) -> Dict[str, int]:
        with self._lock:
            conn = self._connect()
            try:
                s_count = conn.execute("SELECT COUNT(*) FROM search_cache").fetchone()[
                    0
                ]
                f_count = conn.execute("SELECT COUNT(*) FROM fetch_cache").fetchone()[0]
                conn.execute("DELETE FROM search_cache")
                conn.execute("DELETE FROM fetch_cache")
                conn.commit()
                return {
                    "cleared_search": int(s_count),
                    "cleared_fetch": int(f_count),
                    "cleared_total": int(s_count) + int(f_count),
                }
            finally:
                conn.close()

    def get_stats_sync(self) -> Dict[str, int]:
        now = time.time()
        path = self.db_path
        with self._lock:
            if not path.is_file():
                return {
                    "search_entries": 0,
                    "fetch_entries": 0,
                    "total_entries": 0,
                    "db_size_bytes": 0,
                }
            conn = self._connect()
            try:
                s_count = conn.execute(
                    "SELECT COUNT(*) FROM search_cache WHERE expires_at > ?", (now,)
                ).fetchone()[0]
                f_count = conn.execute(
                    "SELECT COUNT(*) FROM fetch_cache WHERE expires_at > ?", (now,)
                ).fetchone()[0]
            finally:
                conn.close()
            try:
                size_bytes = path.stat().st_size
            except OSError:
                size_bytes = 0
            return {
                "search_entries": int(s_count),
                "fetch_entries": int(f_count),
                "total_entries": int(s_count) + int(f_count),
                "db_size_bytes": int(size_bytes),
            }

    # -- Async non-blocking wrappers (asyncio.to_thread) --------------------

    async def get_search(self, cache_key: str) -> Optional[Dict[str, Any]]:
        return await asyncio.to_thread(self.get_search_sync, cache_key)

    async def put_search(
        self,
        cache_key: str,
        payload: Dict[str, Any],
        *,
        ttl_seconds: int = SEARCH_TTL_SECONDS,
    ) -> bool:
        return await asyncio.to_thread(
            self.put_search_sync, cache_key, payload, ttl_seconds=ttl_seconds
        )

    async def get_fetch(
        self, url: str, *, allow_expired: bool = False
    ) -> Optional[CachedFetchEntry]:
        return await asyncio.to_thread(
            self.get_fetch_sync, url, allow_expired=allow_expired
        )

    async def put_fetch(
        self,
        *,
        url: str,
        final_url: str,
        title: str,
        content_md: str,
        content_type: str,
        tier: str,
        content_hash: str,
        metadata: Optional[Dict[str, Any]] = None,
        ttl_seconds: int = FETCH_TTL_SECONDS,
    ) -> bool:
        return await asyncio.to_thread(
            self.put_fetch_sync,
            url=url,
            final_url=final_url,
            title=title,
            content_md=content_md,
            content_type=content_type,
            tier=tier,
            content_hash=content_hash,
            metadata=metadata,
            ttl_seconds=ttl_seconds,
        )

    async def clear_all(self) -> Dict[str, int]:
        return await asyncio.to_thread(self.clear_all_sync)

    async def get_stats(self) -> Dict[str, int]:
        return await asyncio.to_thread(self.get_stats_sync)


if "_DEFAULT_CACHE" not in globals():
    _DEFAULT_CACHE = WebCache()


def get_web_cache() -> WebCache:
    """Return the process-wide ``WebCache`` singleton."""
    return _DEFAULT_CACHE


__all__ = [
    "CachedFetchEntry",
    "FETCH_MAX_ROWS",
    "FETCH_TTL_SECONDS",
    "SEARCH_MAX_ROWS",
    "SEARCH_TTL_SECONDS",
    "WebCache",
    "build_search_cache_key",
    "canonicalize_url",
    "get_web_cache",
]
