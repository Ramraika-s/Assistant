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

    # /new flips old thread to telegram_active=0 and opens a fresh thread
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


def test_llama_stream_gate_and_batch_indexing_progress(tmp_path: Path, monkeypatch):
    import time

    from openjarvis.connectors._stubs import Document
    from openjarvis.connectors.pipeline import IngestionPipeline
    from openjarvis.connectors.store import KnowledgeStore
    from openjarvis.engine.llamacpp_launcher import LlamaStreamGate
    from openjarvis.server.connectors_router import create_connectors_router
    from openjarvis.server.conversation_routes import (
        run_fact_extraction_for_conversation,
    )
    from openjarvis.server.conversation_store import ConversationStore

    # 1. IngestionPipeline batches via embed_batch (never single-chunk embed)
    kdb = tmp_path / "knowledge.db"
    with KnowledgeStore(db_path=str(kdb)) as kstore:
        mock_embedder = MagicMock()
        mock_embedder.model_version = "qwen3-embed:0.6b"
        mock_embedder.embed_batch.return_value = [b"\x00\x00\x80\x3f" * 4]
        pipe = IngestionPipeline(store=kstore, embedder=mock_embedder)
        pipe.ingest(
            [
                Document(
                    doc_id="doc1",
                    title="T",
                    content="hello batched world",
                    source="local_files",
                    doc_type="note",
                )
            ]
        )
        mock_embedder.embed_batch.assert_called_once_with(["hello batched world"])
        mock_embedder.embed.assert_not_called()

    # 2. connectors_router emits indexing_progress onto ConversationEventHub
    hub = ConversationEventHub()
    router_events = []
    monkeypatch.setattr(hub, "publish_threadsafe", lambda ev: router_events.append(ev))
    conn_router = create_connectors_router(event_hub=hub)
    assert conn_router is not None

    # 3. run_fact_extraction_for_conversation uses gate.background_extraction()
    #    and waits while a chat_stream() is active
    monkeypatch.setenv("OPENJARVIS_HOME", str(tmp_path))
    cstore = ConversationStore(tmp_path / "conversations.db")
    conv = cstore.create_conversation(title="Gate test", model_id="qwen3-4b.gguf")
    cstore.add_message(conv["id"], "user", "My name is Shivam.")
    cstore.add_message(conv["id"], "assistant", "Noted.")

    app = FastAPI()
    app.state.conversation_store = cstore
    app.state.event_hub = hub
    mock_engine = MagicMock(engine_id="llamacpp")
    mock_engine.generate.return_value = {
        "content": '[{"op": "ADD", "text": "User name is Shivam"}]'
    }
    app.state.engine = mock_engine
    gate = LlamaStreamGate()
    mock_launcher = MagicMock()
    mock_launcher.stream_gate = gate

    order: list[str] = []

    async def _run_gate_check():
        with patch(
            "openjarvis.engine.llamacpp_launcher.get_llamacpp_launcher",
            return_value=mock_launcher,
        ):

            async def _stream_holder():
                async with gate.chat_stream():
                    order.append("stream_enter")
                    await asyncio.sleep(0.05)
                    order.append("stream_exit")

            async def _extract_runner():
                await asyncio.sleep(0.01)
                res = await run_fact_extraction_for_conversation(app, conv["id"])
                order.append("extract_done")
                return res

            _, ext_res = await asyncio.gather(_stream_holder(), _extract_runner())
            assert ext_res["added"] == 1

    asyncio.run(_run_gate_check())
    assert order == ["stream_enter", "stream_exit", "extract_done"]

    # 4. routes._handle_stream + TelegramUnifiedBridge acquire gate.chat_stream()
    from openjarvis.server.models import ChatCompletionRequest, ChatMessage
    from openjarvis.server.routes import _handle_stream

    stream_gate_calls = []

    class _RecordingGate:
        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def chat_stream(self):
            stream_gate_calls.append("enter")
            try:
                yield
            finally:
                stream_gate_calls.append("exit")

    rec_launcher = MagicMock()
    rec_launcher.stream_gate = _RecordingGate()

    async def _run_bridge_and_stream():
        with patch(
            "openjarvis.engine.llamacpp_launcher.get_llamacpp_launcher",
            return_value=rec_launcher,
        ):
            # a) Telegram bridge turn
            mock_ch2 = MagicMock()
            app.state.unified_retriever = None
            app.state.model = "qwen3-4b.gguf"
            bridge = TelegramUnifiedBridge(app, mock_ch2)
            await bridge.handle_incoming_async(
                ChannelMessage(
                    channel="telegram",
                    sender="99",
                    content="hello gate",
                    conversation_id="99",
                )
            )
            # b) routes._handle_stream local turn
            local_eng = MagicMock(engine_id="llamacpp", is_cloud=False)
            local_eng.list_models.return_value = ["qwen3-4b.gguf"]

            async def _tok_stream(*_a, **_kw):
                yield "hi"

            local_eng.stream = _tok_stream
            req = ChatCompletionRequest(
                model="qwen3-4b.gguf",
                messages=[ChatMessage(role="user", content="ping")],
                stream=True,
            )
            resp = await _handle_stream(local_eng, "qwen3-4b.gguf", req)
            chunks = [chunk async for chunk in resp.body_iterator]
            assert any("hi" in str(c) for c in chunks)

    asyncio.run(_run_bridge_and_stream())
    assert stream_gate_calls == ["enter", "exit", "enter", "exit"]

    # 5. connectors_router /sync pushes indexing_progress onto ConversationEventHub
    conn_app = FastAPI()
    conn_app.include_router(conn_router)
    router_events.clear()
    with (
        patch("openjarvis.connectors.embeddings.default_embedder", return_value=None),
        TestClient(conn_app, base_url="http://127.0.0.1") as tclient,
    ):
        # Connect hackernews (local mocked sync) and verify indexing_progress events
        with patch(
            "openjarvis.connectors.hackernews._hn_top_story_ids", return_value=[]
        ):
            r_conn = tclient.post("/v1/connectors/hackernews/connect", json={})
            assert r_conn.status_code == 200
            for _ in range(40):
                if any(e.get("state") == "complete" for e in router_events):
                    break
                time.sleep(0.05)
    assert any(
        e.get("type") == "indexing_progress" and e.get("connector_id") == "hackernews"
        for e in router_events
    )
    cstore.close()
