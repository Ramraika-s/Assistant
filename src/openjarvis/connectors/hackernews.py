"""Hacker News connector — top stories from the HN Firebase API.

No authentication required. All API calls are in module-level functions
for easy mocking in tests.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional

import httpx

from openjarvis.connectors._stubs import BaseConnector, Document, SyncStatus
from openjarvis.core.registry import ConnectorRegistry

_HN_API_BASE = "https://hacker-news.firebaseio.com/v0"


def _hn_top_story_ids() -> List[int]:
    """Fetch the list of top story IDs."""
    resp = httpx.get(f"{_HN_API_BASE}/topstories.json", timeout=30.0)
    resp.raise_for_status()
    return resp.json()


def _hn_item(item_id: int) -> Dict[str, Any]:
    """Fetch a single HN item by ID."""
    resp = httpx.get(f"{_HN_API_BASE}/item/{item_id}.json", timeout=30.0)
    resp.raise_for_status()
    return resp.json()


@ConnectorRegistry.register("hackernews")
class HackerNewsConnector(BaseConnector):
    """Fetch the current top stories from Hacker News."""

    connector_id = "hackernews"
    display_name = "Hacker News"
    auth_type = "local"

    def __init__(self, *, config_path: Optional[str] = None) -> None:
        from pathlib import Path

        self._config_path_override = Path(config_path) if config_path else None
        self._status = SyncStatus()

    def _config_file(self):
        if self._config_path_override is not None:
            return self._config_path_override
        from openjarvis.core.paths import get_config_dir

        return get_config_dir() / "connectors" / "hackernews.json"

    def connect(self) -> None:
        """Persist opt-in enabled state for Hacker News."""
        from openjarvis.security.file_utils import secure_write_json

        secure_write_json(self._config_file(), {"enabled": True})

    def is_connected(self) -> bool:
        import json

        cfg = self._config_file()
        if not cfg.is_file():
            return False
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
            return bool(data.get("enabled"))
        except Exception:
            return False

    def disconnect(self) -> None:
        cfg = self._config_file()
        if cfg.exists():
            try:
                cfg.unlink()
            except OSError:
                pass

    def sync(
        self, *, since: Optional[datetime] = None, cursor: Optional[str] = None
    ) -> Iterator[Document]:
        """Yield Documents for the top 5 Hacker News stories."""
        top_ids = _hn_top_story_ids()

        for story_id in top_ids[:5]:
            item = _hn_item(story_id)
            if item is None:
                continue

            title = item.get("title", "")
            score = item.get("score", 0)
            descendants = item.get("descendants", 0)
            url = item.get("url", "")
            by = item.get("by", "")
            ts = datetime.now()
            if item.get("time"):
                ts = datetime.fromtimestamp(item["time"])

            yield Document(
                doc_id=f"hn-{story_id}",
                source="hackernews",
                doc_type="story",
                content=f"Score: {score}, Comments: {descendants}",
                title=title,
                author=by,
                timestamp=ts,
                url=url or None,
                metadata={
                    "story_id": story_id,
                    "score": score,
                    "descendants": descendants,
                },
            )

        self._status.state = "idle"
        self._status.last_sync = datetime.now()

    def sync_status(self) -> SyncStatus:
        return self._status
