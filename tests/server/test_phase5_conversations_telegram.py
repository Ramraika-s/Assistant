"""Phase 5 tests: conversations.db, FTS5 delete sync, snooze markers, SSE headers,
and bidirectional Telegram safeguards."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from openjarvis.channels._stubs import ChannelMessage, ChannelStatus
from openjarvis.channels.telegram import (
    TelegramChannel,
    TelegramUnifiedBridge,
    mask_bot_token,
    parse_allowed_chat_ids,
    validate_bot_token,
)
from openjarvis.memory.store import LocalFactStore
from openjarvis.server.conversation_routes import (
    ConversationEventHub,
    conversation_router,
)
from openjarvis.server.conversation_store import ConversationStore


def test_conversation_store_fts5_delete_and_snooze_markers(tmp_path: Path):
    store = ConversationStore(db_path=tmp_path / "conversations.db")
    conv = store.create_conversation(title="New chat", model_id="qwen3-8b")
    cid = conv["id"]

    # last_prompted_at must be initialized to created_at (never 0)
    assert conv["last_prompted_at"] == pytest.approx(conv["created_at"], abs=0.01)
    assert conv["last_prompted_at"] > 0

    m1 = store.add_message(cid, "user", "Hello Fedora Ryzen 8840HS")
    store.add_message(cid, "assistant", "Hi! Ready to help with Vulkan.")
    m3 = store.add_message(cid, "user", "How is the GTT memory limit set?")

    # Search finds the conversation via FTS5
    hits = store.search("Vulkan Ryzen")
    assert len(hits) == 1
    assert hits[0]["id"] == cid

    # Unprompted turns == 2, unextracted messages == 3
    assert store.count_unprompted_turns(cid) == 2
    assert len(store.get_unextracted_messages(cid)) == 3

    # Snooze updates last_prompted_msg_id & last_prompted_at, NOT last_extracted_msg_id
    snoozed = store.snooze_extraction(cid)
    assert snoozed is not None
    assert snoozed["last_prompted_msg_id"] == m3["id"]
    assert snoozed["last_extracted_msg_id"] is None
    assert store.count_unprompted_turns(cid) == 0
    assert len(store.get_unextracted_messages(cid)) == 3  # nothing lost!

    # mark_extracted advances last_extracted_msg_id
    store.mark_extracted(cid, m3["id"])
    assert len(store.get_unextracted_messages(cid)) == 0
    assert m1["id"] != m3["id"]

    # Deleting conversation leaves zero orphan rows in messages_fts
    assert store.delete_conversation(cid) is True
    fts_count = store._conn.execute("SELECT COUNT(*) FROM messages_fts").fetchone()[0]
    assert fts_count == 0
    assert store.search("Vulkan") == []
    store.close()


def test_conversation_routes_and_sse_headers(tmp_path: Path):
    app = FastAPI()
    app.include_router(conversation_router)
    app.state.conversation_store = ConversationStore(db_path=tmp_path / "conv.db")
    app.state.event_hub = ConversationEventHub()

    client = TestClient(app, base_url="http://127.0.0.1")

    r = client.post(
        "/v1/conversations", json={"title": "Test thread", "model_id": "m1"}
    )
    assert r.status_code == 200
    cid = r.json()["id"]

    r = client.patch(
        f"/v1/conversations/{cid}", json={"model_id": "m2", "memory_enabled": False}
    )
    assert r.status_code == 200
    assert r.json()["model_id"] == "m2"
    assert r.json()["memory_enabled"] is False

    # Verify SSE headers on GET /v1/conversations/events
    from openjarvis.server.conversation_routes import conversation_events

    async def _check_sse():
        fake_req = MagicMock()
        fake_req.app = app

        async def _disconnected():
            return True

        fake_req.is_disconnected = _disconnected
        resp = await conversation_events(fake_req)
        assert resp.media_type == "text/event-stream"
        assert "no-cache" in resp.headers.get("cache-control", "")
        assert resp.headers.get("x-accel-buffering") == "no"
        first_chunk = await resp.body_iterator.__anext__()
        assert "connected" in first_chunk

    asyncio.run(_check_sse())

    app.state.conversation_store.close()


def test_telegram_validation_masking_and_flock(tmp_path: Path):
    assert parse_allowed_chat_ids(" 12345 , -100999 ") == ["12345", "-100999"]
    assert parse_allowed_chat_ids([12345, "67890"]) == ["12345", "67890"]

    with pytest.raises(ValueError):
        parse_allowed_chat_ids("")
    with pytest.raises(ValueError):
        parse_allowed_chat_ids("12345,not_numeric")

    assert mask_bot_token("123456789:AAH_secret_token_XYZ") == "123456..._XYZ"

    fake_resp = MagicMock(status_code=200)
    fake_resp.json.return_value = {
        "ok": True,
        "result": {"id": 99, "username": "my_local_bot", "first_name": "Local"},
    }
    with patch("httpx.get", return_value=fake_resp):
        info = validate_bot_token("123456:TOKEN")
        assert info["username"] == "my_local_bot"

    bad_resp = MagicMock(status_code=401, text="Unauthorized")
    with patch("httpx.get", return_value=bad_resp):
        with pytest.raises(ValueError):
            validate_bot_token("bad-token")

    # Exclusive non-blocking flock prevents a second poller on the same lockfile
    lock_file = tmp_path / "telegram.lock"
    ch1 = TelegramChannel("tok", allowed_chat_ids="123", lock_path=lock_file)
    ch2 = TelegramChannel("tok", allowed_chat_ids="123", lock_path=lock_file)
    assert ch1._acquire_poller_lock() is True
    assert ch2._acquire_poller_lock() is False
    ch1._release_poller_lock()
    assert ch2._acquire_poller_lock() is True
    ch2._release_poller_lock()


def test_telegram_bridge_commands_and_archive_mirror_gating(tmp_path: Path):
    app = FastAPI()
    app.include_router(conversation_router)
    store = ConversationStore(db_path=tmp_path / "conv.db")
    hub = ConversationEventHub()
    fstore = LocalFactStore(path=tmp_path / "facts.jsonl")

    mock_engine = MagicMock()
    mock_engine.list_models.return_value = ["qwen3-8b", "nim:llama-3.3-70b"]
    mock_engine.generate.return_value = {"content": "Unified reply from local model"}

    mock_ch = MagicMock(spec=TelegramChannel)
    mock_ch.status.return_value = ChannelStatus.CONNECTED
    mock_ch.send_chunked_sync.return_value = True

    app.state.conversation_store = store
    app.state.event_hub = hub
    app.state.fact_store = fstore
    app.state.engine = mock_engine
    app.state.model = "qwen3-8b"
    app.state.unified_retriever = None
    app.state.telegram_channel = mock_ch

    bridge = TelegramUnifiedBridge(app, mock_ch)

    # Normal Telegram message creates active thread and persists both turns
    reply = asyncio.run(
        bridge.handle_incoming_async(
            ChannelMessage(
                channel="telegram",
                sender="42",
                content="Hello from my phone",
                conversation_id="42",
            )
        )
    )
    assert "Unified reply" in reply
    active = store.get_or_create_active_telegram_thread("42")
    old_id = active["id"]
    assert active["telegram_active"] is True
    assert active["external_chat_id"] == "42"
    assert len(active["messages"]) == 2

    # /model switches persisted model_id on the active thread
    asyncio.run(
        bridge.handle_incoming_async(
            ChannelMessage(
                channel="telegram",
                sender="42",
                content="/model nim:llama-3.3-70b",
                conversation_id="42",
            )
        )
    )
    assert (
        store.get_conversation(old_id, include_messages=False)["model_id"]
        == "nim:llama-3.3-70b"
    )

    # /new flips old thread to telegram_active=0 (keeping external_chat_id) and opens new thread
    asyncio.run(
        bridge.handle_incoming_async(
            ChannelMessage(
                channel="telegram",
                sender="42",
                content="/new",
                conversation_id="42",
            )
        )
    )
    archived = store.get_conversation(old_id, include_messages=False)
    assert archived["telegram_active"] is False
    assert archived["external_chat_id"] == "42"

    new_active = store.get_or_create_active_telegram_thread("42")
    assert new_active["id"] != old_id
    assert new_active["telegram_active"] is True

    # Web UI message on ARCHIVED thread must NOT mirror to Telegram
    mock_ch.send_chunked_sync.reset_mock()
    client = TestClient(app, base_url="http://127.0.0.1")
    r = client.post(
        f"/v1/conversations/{old_id}/messages",
        json={"role": "user", "content": "Note on archived thread"},
    )
    assert r.status_code == 200
    mock_ch.send_chunked_sync.assert_not_called()

    # Web UI message on ACTIVE Telegram thread MUST mirror with 💻 You: prefix
    r = client.post(
        f"/v1/conversations/{new_active['id']}/messages",
        json={"role": "user", "content": "Hello from laptop"},
    )
    assert r.status_code == 200
    mock_ch.send_chunked_sync.assert_called_once_with("42", "💻 You: Hello from laptop")
    store.close()
