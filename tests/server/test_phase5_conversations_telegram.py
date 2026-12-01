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
    format_persisted_reply,
    format_telegram_message,
    mask_bot_token,
    normalize_bot_token,
    parse_allowed_chat_ids,
    split_telegram_final_messages,
    split_think_blocks,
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
    assert parse_allowed_chat_ids("12345 67890; -100111") == [
        "12345",
        "67890",
        "-100111",
    ]
    assert parse_allowed_chat_ids([12345, "67890"]) == ["12345", "67890"]

    with pytest.raises(ValueError):
        parse_allowed_chat_ids("")
    with pytest.raises(ValueError, match="not @usernames"):
        parse_allowed_chat_ids("@myhandle")
    with pytest.raises(ValueError):
        parse_allowed_chat_ids("12345,not_numeric")

    assert normalize_bot_token(' "bot123456:AAH_abc-xyz" ') == "123456:AAH_abc-xyz"
    assert mask_bot_token("123456789:AAH_secret_token_XYZ") == "123456..._XYZ"

    fake_resp = MagicMock(status_code=200)
    fake_resp.json.return_value = {
        "ok": True,
        "result": {"id": 99, "username": "my_local_bot", "first_name": "Local"},
    }
    with patch("httpx.get", return_value=fake_resp) as mock_get:
        info = validate_bot_token("bot123456:TOKEN")
        assert info["username"] == "my_local_bot"
        assert (
            mock_get.call_args.args[0]
            == "https://api.telegram.org/bot123456:TOKEN/getMe"
        )

    bad_resp = MagicMock(status_code=401, text="Unauthorized")
    bad_resp.json.return_value = {"ok": False, "description": "Unauthorized"}
    with patch("httpx.get", return_value=bad_resp):
        with pytest.raises(ValueError, match="Invalid Telegram Bot Token"):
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


def test_bind_telegram_channel_clears_stale_bindings_and_checks_poller_lock(
    tmp_path: Path,
):
    from openjarvis.agents.manager import AgentManager
    from openjarvis.server.agent_manager_routes import create_agent_manager_router

    mgr = AgentManager(db_path=tmp_path / "agents.db")
    old_agent = mgr.create_agent(name="Old", agent_type="orchestrator")
    mgr.bind_channel(
        old_agent["id"],
        channel_type="telegram",
        config={"bot_token": "111:OLD", "allowed_chat_ids": "123"},
    )
    mgr.delete_agent(old_agent["id"])  # archives old_agent
    new_agent = mgr.create_agent(name="New", agent_type="orchestrator")

    app = FastAPI()
    agents_router, *_ = create_agent_manager_router(mgr)
    app.include_router(agents_router)
    old_ch = MagicMock()
    app.state.telegram_channel = old_ch

    created_channels: list[MagicMock] = []

    def _fake_channel_ctor(*args, **kwargs):
        ch = MagicMock()
        ch.status.return_value = ChannelStatus.CONNECTED
        created_channels.append(ch)
        return ch

    with (
        patch(
            "openjarvis.channels.telegram.validate_bot_token",
            return_value={"id": 99, "username": "new_bot", "first_name": "New"},
        ),
        patch(
            "openjarvis.channels.telegram.TelegramChannel",
            side_effect=_fake_channel_ctor,
        ),
        TestClient(app, base_url="http://127.0.0.1") as client,
    ):
        resp = client.post(
            f"/v1/managed-agents/{new_agent['id']}/channels",
            json={
                "channel_type": "telegram",
                "config": {
                    "bot_token": "222:NEW_TOKEN",
                    "allowed_chat_ids": "7316922120",
                },
            },
        )
        assert resp.status_code == 200
        old_ch.disconnect.assert_called_once()
        assert mgr.list_channel_bindings(old_agent["id"]) == []
        assert len(mgr.list_channel_bindings(new_agent["id"])) == 1
        assert app.state.telegram_channel is created_channels[0]

    # When connect() fails with lock contention (ChannelStatus.ERROR), return 409
    def _locked_channel_ctor(*args, **kwargs):
        ch = MagicMock()
        ch.status.return_value = ChannelStatus.ERROR
        return ch

    with (
        patch(
            "openjarvis.channels.telegram.validate_bot_token",
            return_value={"id": 99, "username": "new_bot", "first_name": "New"},
        ),
        patch(
            "openjarvis.channels.telegram.TelegramChannel",
            side_effect=_locked_channel_ctor,
        ),
        TestClient(app, base_url="http://127.0.0.1") as client,
    ):
        resp_conflict = client.post(
            f"/v1/managed-agents/{new_agent['id']}/channels",
            json={
                "channel_type": "telegram",
                "config": {
                    "bot_token": "222:NEW_TOKEN",
                    "allowed_chat_ids": "7316922120",
                },
            },
        )
        assert resp_conflict.status_code == 409
    mgr.close()


def test_telegram_bridge_reply_cleaning_timeout_and_typing(tmp_path: Path):
    assert (
        TelegramUnifiedBridge._clean_reply_text(
            {"content": "<think>internal thought</think>\nFinal answer"}
        )
        == "<think>internal thought</think>\n\nFinal answer"
    )
    assert (
        TelegramUnifiedBridge._clean_reply_text(
            {"content": "", "reasoning": "Reasoning fallback"}
        )
        == "<think>Reasoning fallback</think>"
    )

    app = FastAPI()
    store = ConversationStore(db_path=tmp_path / "conv.db")
    hub = ConversationEventHub()
    app.state.conversation_store = store
    app.state.event_hub = hub
    app.state.model = "moonshotai/kimi-k3.1-pro"

    published: list[dict] = []
    hub.publish_threadsafe = published.append  # type: ignore[method-assign]

    class _SlowEngine:
        engine_id = "nim"

        def list_models(self):
            return ["moonshotai/kimi-k3.1-pro"]

        def generate(self, messages, *, model: str, **kwargs):
            assert kwargs.get("max_tokens") == 4096
            raise asyncio.TimeoutError

    app.state.engine = _SlowEngine()
    mock_ch = MagicMock(spec=TelegramChannel)
    bridge = TelegramUnifiedBridge(app, mock_ch)

    async def _run():
        hub.set_loop(asyncio.get_running_loop())
        with patch(
            "openjarvis.server.assistant_routes.ensure_model_provider_for_request"
        ):
            return await bridge.handle_incoming_async(
                ChannelMessage(
                    channel="telegram",
                    sender="7316922120",
                    content="Hello slow model",
                    conversation_id="7316922120",
                )
            )

    reply = asyncio.run(_run())
    assert "Timed out waiting for response" in reply
    assert any(
        ev.get("type") == "message_created"
        and ev["message"]["role"] == "user"
        and ev["conversation"]["source"] == "telegram"
        for ev in published
    )
    assert any(
        ev.get("type") == "message_created"
        and ev["message"]["role"] == "assistant"
        and "Timed out waiting for response" in ev["message"]["content"]
        for ev in published
    )
    mock_ch.send_chat_action.assert_called_with("7316922120", "typing")
    mock_ch.send_chunked_sync.assert_called_once()
    store.close()


def test_assistant_models_includes_discovered_nim_and_infers_provider(
    monkeypatch,
):
    from openjarvis.engine.multi import MultiEngine
    from openjarvis.server.assistant_routes import _infer_provider
    from openjarvis.server.assistant_routes import (
        router as assistant_router,
    )

    monkeypatch.setenv("NIM_API_KEY", "nvapi-test-global")
    monkeypatch.setenv("NIM_MODEL_KEYS", "{}")

    assert _infer_provider("moonshotai/kimi-k3.1-pro") == "nim"
    assert _infer_provider("Huihui-Qwen3.5-4B-abliterated.Q5_K_M.gguf") == "llamacpp"

    local_eng = MagicMock(engine_id="llamacpp")
    local_eng.list_models.return_value = ["Huihui-Qwen3.5-4B-abliterated.Q5_K_M.gguf"]
    nim_eng = MagicMock(engine_id="nim")
    nim_eng.list_models.return_value = ["moonshotai/kimi-k3.1-pro"]
    multi = MultiEngine([("llamacpp", local_eng), ("nim", nim_eng)])

    app = FastAPI()
    app.include_router(assistant_router)
    app.state.engine = multi

    fake_launcher = MagicMock()
    fake_launcher.status.return_value = {
        "port": 8080,
        "available_models": ["Huihui-Qwen3.5-4B-abliterated.Q5_K_M.gguf"],
        "active_model": "Huihui-Qwen3.5-4B-abliterated.Q5_K_M.gguf",
        "running": True,
        "reloading": False,
        "context_preset": "medium",
        "context_tokens": 8192,
        "idle_seconds": 0,
        "idle_timeout_seconds": 600,
    }

    with (
        patch(
            "openjarvis.server.assistant_routes.get_llamacpp_launcher",
            return_value=fake_launcher,
        ),
        TestClient(app, base_url="http://127.0.0.1") as client,
    ):
        resp = client.get("/v1/assistant/models")
        assert resp.status_code == 200
        body = resp.json()
        assert "moonshotai/kimi-k3.1-pro" in body["cloud"]["models"]
        assert body["cloud"]["model_owners"]["moonshotai/kimi-k3.1-pro"] == "nim"


def test_telegram_think_blockquote_formatting():
    reasoning, answer, is_thinking = split_think_blocks(
        "<think>Compare a < b & c > d</think>\n**Result:** `ok`"
    )
    assert reasoning == "Compare a < b & c > d"
    assert answer == "**Result:** `ok`"
    assert is_thinking is False

    html_text, mode, plain_text = format_telegram_message(
        "<think>Compare a < b & c > d</think>\n**Result:** `ok`", streaming=False
    )
    assert mode == "HTML"
    assert "<blockquote expandable>" in html_text
    assert "Thought process" in html_text
    assert "Compare a &lt; b &amp; c &gt; d" in html_text
    assert "<b>Result:</b> <code>ok</code>" in html_text
    assert "[Thought process]" in plain_text

    streaming_html, stream_mode, _ = format_telegram_message(
        "<think>Thinking step 1", streaming=True
    )
    assert stream_mode == "HTML"
    assert "Thinking..." in streaming_html

    long_answer = "A" * 5000
    segments = split_telegram_final_messages(
        format_persisted_reply("Short thought", long_answer), max_len=4096
    )
    assert len(segments) >= 2
    assert "<blockquote expandable>" in segments[0][0]


def test_telegram_bridge_streams_live_and_preserves_think(tmp_path: Path):
    from openjarvis.engine._stubs import StreamChunk

    app = FastAPI()
    store = ConversationStore(db_path=tmp_path / "conv.db")
    hub = ConversationEventHub()
    app.state.conversation_store = store
    app.state.event_hub = hub
    app.state.model = "Huihui-Qwen3.5-4B-abliterated.Q5_K_M.gguf"

    published: list[dict] = []
    hub.publish_threadsafe = published.append  # type: ignore[method-assign]

    class _StreamingEngine:
        engine_id = "llamacpp"

        def list_models(self):
            return ["Huihui-Qwen3.5-4B-abliterated.Q5_K_M.gguf"]

        async def stream_full(self, messages, *, model: str, **kwargs):
            yield StreamChunk(content="", reasoning="Step 1")
            await asyncio.sleep(0.05)
            yield StreamChunk(content="", reasoning=" & Step 2")
            await asyncio.sleep(0.05)
            yield StreamChunk(content="Final **answer**")

    app.state.engine = _StreamingEngine()
    ch = TelegramChannel(bot_token="123:ABC", allowed_chat_ids="7316922120")
    edits: list[tuple[int, str, str | None]] = []

    ch.send_chat_action = MagicMock(return_value=True)  # type: ignore[method-assign]
    ch.send_with_id = MagicMock(return_value=901)  # type: ignore[method-assign]

    def _fake_edit(channel: str, msg_id: int, content: str, **kwargs):
        edits.append((msg_id, content, kwargs.get("parse_mode")))
        return True, 0.0

    ch.edit_message_text = _fake_edit  # type: ignore[method-assign]
    ch.send_chunked_sync = MagicMock(return_value=True)  # type: ignore[method-assign]

    bridge = TelegramUnifiedBridge(app, ch)

    async def _run():
        hub.set_loop(asyncio.get_running_loop())
        with patch(
            "openjarvis.server.assistant_routes.ensure_model_provider_for_request"
        ):
            return await bridge.handle_incoming_async(
                ChannelMessage(
                    channel="telegram",
                    sender="7316922120",
                    content="Think and answer",
                    conversation_id="7316922120",
                )
            )

    reply = asyncio.run(_run())
    assert reply == "<think>Step 1 & Step 2</think>\n\nFinal **answer**"
    assert any(ev.get("type") == "message_streaming" for ev in published)
    final_created = [
        ev
        for ev in published
        if ev.get("type") == "message_created"
        and ev["message"]["role"] == "assistant"
    ]
    assert final_created
    assert final_created[-1].get("replaces_message_id")
    assert ch.send_with_id.called
    assert edits and "<blockquote expandable>" in edits[-1][1]
    assert "Final <b>answer</b>" in edits[-1][1]
    store.close()


def test_telegram_bridge_stop_command_cancels_stream(tmp_path: Path):
    from openjarvis.engine._stubs import StreamChunk

    app = FastAPI()
    store = ConversationStore(db_path=tmp_path / "conv.db")
    hub = ConversationEventHub()
    app.state.conversation_store = store
    app.state.event_hub = hub
    app.state.model = "moonshotai/kimi-k3.1-pro"

    started = asyncio.Event()

    class _InfiniteStreamEngine:
        engine_id = "nim"

        def list_models(self):
            return ["moonshotai/kimi-k3.1-pro"]

        async def stream_full(self, messages, *, model: str, **kwargs):
            yield StreamChunk(content="", reasoning="Thinking...")
            yield StreamChunk(content="Partial reply")
            await asyncio.sleep(0.05)
            started.set()
            await asyncio.sleep(30.0)
            yield StreamChunk(content=" never reached")

    app.state.engine = _InfiniteStreamEngine()
    ch = TelegramChannel(bot_token="123:ABC", allowed_chat_ids="7316922120")
    sent_texts: list[str] = []
    edits: list[str] = []

    ch.send_chat_action = MagicMock(return_value=True)  # type: ignore[method-assign]
    ch.send_with_id = MagicMock(return_value=777)  # type: ignore[method-assign]

    def _fake_edit(channel: str, msg_id: int, content: str, **kwargs):
        edits.append(content)
        return True, 0.0

    def _fake_chunked(chat_id: str, text: str):
        sent_texts.append(text)
        return True

    ch.edit_message_text = _fake_edit  # type: ignore[method-assign]
    ch.send_chunked_sync = _fake_chunked  # type: ignore[method-assign]

    bridge = TelegramUnifiedBridge(app, ch)

    async def _run():
        hub.set_loop(asyncio.get_running_loop())
        with patch(
            "openjarvis.server.assistant_routes.ensure_model_provider_for_request"
        ):
            gen_task = asyncio.create_task(
                bridge.handle_incoming_async(
                    ChannelMessage(
                        channel="telegram",
                        sender="7316922120",
                        content="Write an essay",
                        conversation_id="7316922120",
                    )
                )
            )
            await asyncio.wait_for(started.wait(), timeout=2.0)
            stop_reply = await bridge.handle_incoming_async(
                ChannelMessage(
                    channel="telegram",
                    sender="7316922120",
                    content="/stop",
                    conversation_id="7316922120",
                )
            )
            gen_reply = await gen_task
            idle_stop = await bridge.handle_incoming_async(
                ChannelMessage(
                    channel="telegram",
                    sender="7316922120",
                    content="/stop",
                    conversation_id="7316922120",
                )
            )
            return stop_reply, gen_reply, idle_stop

    stop_reply, gen_reply, idle_stop = asyncio.run(_run())
    assert stop_reply == "Stopped active generation."
    assert idle_stop == "No active task is currently running."
    assert "<think>Thinking...</think>" in gen_reply
    assert "Partial reply" in gen_reply
    assert "Stopped." in gen_reply
    assert any("No active task is currently running." in t for t in sent_texts)
    assert edits and "Stopped." in edits[-1]
    store.close()
