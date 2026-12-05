"""Tests for /v1/assistant routes and dynamic llamacpp/nim engine wiring."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from openjarvis.core.events import EventBus  # noqa: E402
from openjarvis.engine.llamacpp_launcher import LlamaCppLauncher  # noqa: E402
from openjarvis.engine.multi import MultiEngine  # noqa: E402
from openjarvis.server.app import create_app  # noqa: E402
from openjarvis.telemetry.instrumented_engine import InstrumentedEngine  # noqa: E402


def _make_fake_engine(engine_id: str, models: list[str], reply: str = "ok"):
    engine = MagicMock()
    engine.engine_id = engine_id
    engine.is_cloud = engine_id == "nim"
    engine._host = (
        "http://127.0.0.1:8080" if engine_id == "llamacpp" else "https://nim.test"
    )
    engine.health.return_value = True
    engine.list_models.return_value = list(models)
    engine.generate.return_value = {
        "content": reply,
        "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
        "model": models[0],
        "finish_reason": "stop",
    }
    return engine


def test_select_llamacpp_attaches_engine_through_wrapper(tmp_path: Path) -> None:
    nim_engine = _make_fake_engine("nim", ["z-ai/glm-5.3-flash"], reply="nim-reply")
    llamacpp_engine = _make_fake_engine(
        "llamacpp",
        [str(tmp_path / "local.gguf")],
        reply="local-reply",
    )
    wrapped = InstrumentedEngine(nim_engine, EventBus(record_history=False))
    agent = SimpleNamespace(
        _engine=wrapped,
        _model="z-ai/glm-5.3-flash",
        agent_id="orchestrator",
    )

    app = create_app(wrapped, "z-ai/glm-5.3-flash", agent=agent, engine_name="nim")
    client = TestClient(app, base_url="http://localhost")

    fake_launcher = MagicMock()
    fake_launcher.active_model = "local.gguf"
    fake_launcher.context_preset = "medium"
    fake_launcher.ensure_running.return_value = "http://127.0.0.1:8080"

    with (
        patch(
            "openjarvis.server.assistant_routes.get_llamacpp_launcher",
            return_value=fake_launcher,
        ),
        patch(
            "openjarvis.server.assistant_routes._build_provider_engine",
            return_value=llamacpp_engine,
        ) as build_mock,
    ):
        resp = client.post(
            "/v1/assistant/model/select",
            json={"provider": "llamacpp", "model": "local.gguf"},
        )

    assert resp.status_code == 200
    assert resp.json()["model"] == "local.gguf"
    build_mock.assert_called_once_with("llamacpp", host="http://127.0.0.1:8080")
    assert app.state.engine_name == "multi"
    assert app.state.model == "local.gguf"
    assert agent._model == "local.gguf"
    assert isinstance(wrapped._inner, MultiEngine)
    assert wrapped._inner.engine_key_for("local.gguf") == "llamacpp"
    assert wrapped._inner.engine_key_for("z-ai/glm-5.3-flash") == "nim"
    assert agent._engine._inner._engine_for("local.gguf") is llamacpp_engine


def test_select_nim_attaches_nim_when_started_with_llamacpp() -> None:
    llamacpp_engine = _make_fake_engine(
        "llamacpp", ["local.gguf"], reply="local-reply"
    )
    nim_engine = _make_fake_engine("nim", ["z-ai/glm-5.3-flash"], reply="nim-reply")
    agent = SimpleNamespace(
        _engine=llamacpp_engine,
        _model="local.gguf",
        agent_id="orchestrator",
    )

    app = create_app(llamacpp_engine, "local.gguf", agent=agent, engine_name="llamacpp")
    client = TestClient(app, base_url="http://localhost")

    fake_launcher = MagicMock()
    with (
        patch(
            "openjarvis.server.assistant_routes.get_llamacpp_launcher",
            return_value=fake_launcher,
        ),
        patch(
            "openjarvis.server.assistant_routes._build_provider_engine",
            return_value=nim_engine,
        ) as build_mock,
    ):
        resp = client.post(
            "/v1/assistant/model/select",
            json={"provider": "nim", "model": "z-ai/glm-5.3-flash"},
        )

    assert resp.status_code == 200
    build_mock.assert_called_once_with("nim", host=None)
    assert app.state.engine_name == "multi"
    assert app.state.model == "z-ai/glm-5.3-flash"
    assert agent._model == "z-ai/glm-5.3-flash"
    assert isinstance(app.state.engine, MultiEngine)
    assert agent._engine is app.state.engine
    assert app.state.engine.engine_key_for("z-ai/glm-5.3-flash") == "nim"
    assert app.state.engine.engine_key_for("local.gguf") == "llamacpp"


def test_llamacpp_launcher_passes_alias(tmp_path: Path) -> None:
    model_path = tmp_path / "demo.gguf"
    launcher = LlamaCppLauncher(
        repo_root=tmp_path,
        binary_path=tmp_path / "llama-server",
        models_dir=tmp_path,
    )
    cmd = launcher.build_command(model_path, 8192)
    idx = cmd.index("--alias")
    assert cmd[idx + 1] == "demo.gguf"


def test_select_cloud_keeps_llamacpp_warm_and_lists_all_providers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("GEMINI_API_KEY", "gm-test-key")
    monkeypatch.setenv("NIM_MODEL_KEYS", '{"deepseek-ai/deepseek-r1": "nvapi-test"}')

    llamacpp_engine = _make_fake_engine("llamacpp", ["local.gguf"])
    cloud_engine = _make_fake_engine("cloud", ["gpt-4o", "claude-sonnet-4-6", "gemini-2.5-pro"])
    cloud_engine.is_cloud = True
    agent = SimpleNamespace(_engine=llamacpp_engine, _model="local.gguf", agent_id="orchestrator")
    app = create_app(llamacpp_engine, "local.gguf", agent=agent, engine_name="llamacpp")
    client = TestClient(app, base_url="http://localhost")

    fake_launcher = MagicMock()
    fake_launcher.status.return_value = {
        "running": True,
        "host": "http://127.0.0.1:8080",
        "active_model": "local.gguf",
        "context_preset": "medium",
        "context_tokens": 8192,
        "idle_seconds": 5.0,
        "idle_timeout_seconds": 600,
        "available_models": ["local.gguf"],
    }

    with (
        patch(
            "openjarvis.server.assistant_routes.get_llamacpp_launcher",
            return_value=fake_launcher,
        ),
        patch(
            "openjarvis.server.assistant_routes._build_provider_engine",
            return_value=cloud_engine,
        ) as build_mock,
    ):
        models_resp = client.get("/v1/assistant/models")
        assert models_resp.status_code == 200
        body = models_resp.json()
        assert body["local"]["models"] == ["local.gguf"]
        cloud_ids = body["cloud"]["models"]
        assert "deepseek-ai/deepseek-r1" in cloud_ids
        assert "gpt-4o" in cloud_ids
        assert "claude-sonnet-4-6" in cloud_ids
        assert "gemini-2.5-pro" in cloud_ids
        assert body["cloud"]["model_owners"]["deepseek-ai/deepseek-r1"] == "nim"
        assert body["cloud"]["model_owners"]["gpt-4o"] == "cloud"
        # Key status exposes only booleans, never secret strings
        assert body["cloud"]["key_status"]["OPENAI_API_KEY"] is True
        assert "sk-test-openai" not in models_resp.text

        status_resp = client.get("/v1/assistant/cloud/status")
        assert status_resp.status_code == 200
        assert status_resp.json()["keys"]["ANTHROPIC_API_KEY"] is True

        select_resp = client.post(
            "/v1/assistant/model/select",
            json={"provider": "cloud", "model": "gpt-4o"},
        )
        assert select_resp.status_code == 200
        assert select_resp.json()["provider"] == "cloud"
        assert select_resp.json()["is_cloud"] is True
        build_mock.assert_called_once_with("cloud", host=None)
        fake_launcher.stop.assert_not_called()
        assert app.state.engine_name == "multi"
        assert app.state.model == "gpt-4o"
        assert agent._model == "gpt-4o"


def test_agent_stream_emits_live_tokens_reasoning_and_tool_events() -> None:
    import json

    from openjarvis.agents.orchestrator import OrchestratorAgent
    from openjarvis.core.types import ToolResult
    from openjarvis.engine._stubs import InferenceEngine, StreamChunk
    from openjarvis.tools._stubs import BaseTool, ToolSpec

    class _EchoTool(BaseTool):
        @property
        def spec(self):
            return ToolSpec(
                name="echo_tool",
                description="Echo text",
                parameters={
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                },
            )

        def execute(self, **params):
            return ToolResult(
                tool_name="echo_tool",
                content=f"echoed:{params.get('text', '')}",
                success=True,
            )

    class _StreamingEngine(InferenceEngine):
        engine_id = "llamacpp"
        is_cloud = False

        def __init__(self) -> None:
            self.calls = 0

        def generate(self, messages, *, model, temperature=0.7, max_tokens=1024, **kwargs):
            raise AssertionError("generate() should not be called when live streaming")

        async def stream(self, messages, *, model, temperature=0.7, max_tokens=1024, **kwargs):
            yield "unused"

        async def stream_full(self, messages, *, model, temperature=0.7, max_tokens=1024, **kwargs):
            self.calls += 1
            if self.calls == 1:
                yield StreamChunk(reasoning="Need to call echo_tool.")
                yield StreamChunk(
                    tool_calls=[
                        {
                            "index": 0,
                            "id": "call_1",
                            "function": {"name": "echo_tool", "arguments": '{"text": "hi"}'},
                        }
                    ],
                    finish_reason="tool_calls",
                )
            else:
                yield StreamChunk(content="<think>Double ")
                yield StreamChunk(content="checking</think>Hello ")
                yield StreamChunk(content="from ")
                yield StreamChunk(content="stream!")
                yield StreamChunk(
                    finish_reason="stop",
                    usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                )

        def list_models(self):
            return ["local.gguf"]

        def health(self):
            return True

    bus = EventBus(record_history=False)
    engine = _StreamingEngine()
    agent = OrchestratorAgent(
        engine,
        "local.gguf",
        tools=[_EchoTool()],
        bus=bus,
        max_turns=3,
        temperature=0.7,
        max_tokens=128,
        system_prompt="Use tools when helpful.",
    )
    app = create_app(engine, "local.gguf", agent=agent, bus=bus, engine_name="llamacpp")
    client = TestClient(app, base_url="http://localhost")

    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "local.gguf",
            "messages": [{"role": "user", "content": "Say hi"}],
            "stream": True,
        },
    )
    assert resp.status_code == 200

    named_events: list[str] = []
    content_chunks: list[str] = []
    reasoning_chunks: list[str] = []
    finish_payload = None
    current_event = None
    for line in resp.text.splitlines():
        if line.startswith("event: "):
            current_event = line[7:].strip()
            named_events.append(current_event)
        elif line.startswith("data: "):
            raw = line[6:].strip()
            if raw == "[DONE]":
                break
            if current_event:
                current_event = None
                continue
            payload = json.loads(raw)
            choice = (payload.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content_chunks.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning_chunks.append(delta["reasoning_content"])
            if choice.get("finish_reason") == "stop":
                finish_payload = payload

    assert "tool_call_start" in named_events
    assert "tool_call_end" in named_events
    # True incremental streaming: multiple content chunks rather than one blob
    assert len(content_chunks) >= 3
    assert "".join(content_chunks) == "Hello from stream!"
    assert "Need to call echo_tool." in "".join(reasoning_chunks)
    assert "Double checking" in "".join(reasoning_chunks)
    assert finish_payload is not None
    assert finish_payload["telemetry"]["engine"] == "llamacpp"
    assert engine.calls == 2


def test_mid_chat_switching_between_local_and_cloud_in_same_conversation() -> None:
    import json

    from openjarvis.agents.orchestrator import OrchestratorAgent
    from openjarvis.engine._stubs import InferenceEngine, StreamChunk

    class _NamedStreamEngine(InferenceEngine):
        def __init__(self, engine_id: str, model_id: str, is_cloud: bool, tokens: list[str]):
            self.engine_id = engine_id
            self._model_id = model_id
            self.is_cloud = is_cloud
            self._tokens = tokens
            self.seen_messages: list[list[str]] = []

        def generate(self, messages, *, model, temperature=0.7, max_tokens=1024, **kwargs):
            self.seen_messages.append([m.content for m in messages])
            return {
                "content": "".join(self._tokens),
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
                "model": model,
                "finish_reason": "stop",
            }

        async def stream(self, messages, *, model, temperature=0.7, max_tokens=1024, **kwargs):
            for t in self._tokens:
                yield t

        async def stream_full(self, messages, *, model, temperature=0.7, max_tokens=1024, **kwargs):
            self.seen_messages.append([m.content for m in messages])
            for t in self._tokens:
                yield StreamChunk(content=t)
            yield StreamChunk(
                finish_reason="stop",
                usage={"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            )

        def list_models(self):
            return [self._model_id]

        def health(self):
            return True

    local_eng = _NamedStreamEngine("llamacpp", "local.gguf", False, ["Local ", "reply"])
    nim_eng = _NamedStreamEngine("nim", "deepseek-ai/deepseek-r1", True, ["Cloud ", "reply"])
    multi = MultiEngine([("llamacpp", local_eng), ("nim", nim_eng)])
    bus = EventBus(record_history=False)
    agent = OrchestratorAgent(
        multi,
        "local.gguf",
        tools=[],
        bus=bus,
    )
    # Give agent a dummy tool list so streaming routes through _handle_agent_stream too
    agent._tools = [object()]
    agent._executor = MagicMock()
    agent._executor.get_openai_tools.return_value = []

    app = create_app(multi, "local.gguf", agent=agent, bus=bus, engine_name="multi")
    client = TestClient(app, base_url="http://localhost")

    def _collect_text_and_engine(resp):
        text_parts = []
        eng_label = None
        for line in resp.text.splitlines():
            if not line.startswith("data: "):
                continue
            raw = line[6:].strip()
            if raw == "[DONE]":
                break
            data = json.loads(raw)
            delta = (data.get("choices") or [{}])[0].get("delta") or {}
            if delta.get("content"):
                text_parts.append(delta["content"])
            if data.get("telemetry", {}).get("engine"):
                eng_label = data["telemetry"]["engine"]
        return text_parts, eng_label

    # Turn 1: Local llama.cpp
    r1 = client.post(
        "/v1/chat/completions",
        json={
            "model": "local.gguf",
            "messages": [{"role": "user", "content": "My favorite color is blue."}],
            "stream": True,
        },
    )
    assert r1.status_code == 200
    parts1, eng1 = _collect_text_and_engine(r1)
    assert parts1 == ["Local ", "reply"]
    assert eng1 == "llamacpp"

    # Turn 2: Switch mid-chat to Cloud NIM with full conversation history
    r2 = client.post(
        "/v1/chat/completions",
        json={
            "model": "deepseek-ai/deepseek-r1",
            "messages": [
                {"role": "user", "content": "My favorite color is blue."},
                {"role": "assistant", "content": "Local reply"},
                {"role": "user", "content": "What is my favorite color?"},
            ],
            "stream": True,
        },
    )
    assert r2.status_code == 200
    parts2, eng2 = _collect_text_and_engine(r2)
    assert parts2 == ["Cloud ", "reply"]
    assert eng2 == "nim"
    # Cloud model received the full prior conversation history
    assert any("My favorite color is blue." in m for m in nim_eng.seen_messages[0])


def test_think_tag_splitter_handles_partial_boundaries() -> None:
    from openjarvis.agents._stubs import ThinkTagSplitter

    splitter = ThinkTagSplitter()
    events = []
    for chunk in ["<thi", "nk>plan", "ning</th", "ink>Final ", "answer"]:
        events.extend(splitter.feed(chunk))
    events.extend(splitter.flush())

    reasoning = "".join(t for k, t in events if k == "reasoning")
    tokens = "".join(t for k, t in events if k == "token")
    assert reasoning == "planning"
    assert tokens == "Final answer"


def test_list_assistant_models_filters_non_chat_nim_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NIM_API_KEY", "nvapi-test-key")
    monkeypatch.setenv("NIM_MODEL_KEYS", "{}")

    llamacpp_engine = _make_fake_engine("llamacpp", ["local.gguf"])
    nim_engine = _make_fake_engine(
        "nim",
        [
            "bigcode/starcoder2-15b",
            "fastino/gliner2-pii",
            "nvidia/nemotron-3.5-embed-8b",
            "nvidia/nemotron-3.5-bolt-e4b",
            "minimaxai/minimax-m3.1-flash",
        ],
    )
    multi = MultiEngine([("llamacpp", llamacpp_engine), ("nim", nim_engine)])
    app = create_app(multi, "local.gguf", engine_name="multi")
    client = TestClient(app, base_url="http://localhost")

    fake_launcher = MagicMock()
    fake_launcher.status.return_value = {
        "running": True,
        "host": "http://127.0.0.1:8080",
        "active_model": "local.gguf",
        "context_preset": "medium",
        "context_tokens": 8192,
        "idle_seconds": 5.0,
        "idle_timeout_seconds": 600,
        "available_models": ["local.gguf"],
    }

    with patch(
        "openjarvis.server.assistant_routes.get_llamacpp_launcher",
        return_value=fake_launcher,
    ):
        resp = client.get("/v1/assistant/models")

    assert resp.status_code == 200
    nim_models = resp.json()["cloud"]["providers"]["nim"]["models"]
    assert nim_models == [
        "nvidia/nemotron-3.5-bolt-e4b",
        "minimaxai/minimax-m3.1-flash",
    ]
    assert "bigcode/starcoder2-15b" not in resp.json()["cloud"]["models"]
    assert "fastino/gliner2-pii" not in resp.json()["cloud"]["models"]
    assert "nvidia/nemotron-3.5-embed-8b" not in resp.json()["cloud"]["models"]
