"""Phase 2 tests: cloud key precedence, settings, memory config, launcher."""

from __future__ import annotations

import asyncio
import os
import stat
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from openjarvis.engine.llamacpp_launcher import (
    LlamaCppLauncher,
    LlamaStreamGate,
    check_ttm_gtt_headroom,
)
from openjarvis.server.app import create_app


def _make_app():
    engine = MagicMock()
    engine.engine_id = "mock"
    engine.list_models.return_value = ["mock-model"]
    engine.health.return_value = True
    return create_app(engine=engine, model="mock-model")


def test_launcher_excludes_retrieval_models_and_sets_cors(tmp_path: Path):
    models_dir = tmp_path / "models"
    retrieval_dir = models_dir / "retrieval"
    retrieval_dir.mkdir(parents=True)
    chat_gguf = models_dir / "chat.gguf"
    embed_gguf = retrieval_dir / "Qwen3-Embedding-0.6B-Q8_0.gguf"
    chat_gguf.write_bytes(b"GGUF")
    embed_gguf.write_bytes(b"GGUF")

    launcher = LlamaCppLauncher(repo_root=tmp_path, models_dir=models_dir, port=8080)
    assert launcher.list_local_models() == ["chat.gguf"]
    assert launcher.has_local_model("chat.gguf") is True
    assert launcher.has_local_model("Qwen3-Embedding-0.6B-Q8_0.gguf") is False
    assert launcher.has_local_model("retrieval/Qwen3-Embedding-0.6B-Q8_0.gguf") is False

    cmd = launcher.build_command(chat_gguf, 8192)
    assert "--port" in cmd and cmd[cmd.index("--port") + 1] == "8080"
    assert (
        "--cors-origins" in cmd and cmd[cmd.index("--cors-origins") + 1] == "localhost"
    )


def test_check_ttm_gtt_headroom_warns_below_threshold(tmp_path: Path, caplog):
    p = tmp_path / "pages_limit"
    p.write_text("4012534\n", encoding="utf-8")
    with caplog.at_level("WARNING"):
        pages = check_ttm_gtt_headroom(p)
    assert pages == 4012534
    assert "TTM GTT pages_limit" in caplog.text


@pytest.mark.asyncio
async def test_stream_gate_drains_chat_before_reload_and_extraction():
    gate = LlamaStreamGate()
    events: list[str] = []

    async def chat_task():
        async with gate.chat_stream():
            events.append("chat_start")
            await asyncio.sleep(0.05)
            events.append("chat_end")

    async def reload_task():
        await asyncio.sleep(0.01)
        async with gate.context_reload():
            events.append("reload")

    async def extract_task():
        await asyncio.sleep(0.02)
        async with gate.background_extraction():
            events.append("extract")

    await asyncio.gather(chat_task(), reload_task(), extract_task())
    assert events.index("chat_end") < events.index("reload")
    assert events.index("chat_end") < events.index("extract")


def test_cloud_key_env_precedence_and_file_persistence(tmp_path: Path, monkeypatch):
    # Point repo root and OPENJARVIS_HOME to tmp_path
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-from-dotenv\n", encoding="utf-8")
    assistant_dir = tmp_path / ".assistant"
    assistant_dir.mkdir()
    monkeypatch.setenv("OPENJARVIS_HOME", str(assistant_dir))
    monkeypatch.setattr("openjarvis.core.env_loader.find_repo_root", lambda: tmp_path)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    app = _make_app()
    client = TestClient(app, base_url="http://127.0.0.1")

    # .env-managed key is locked -> HTTP 409 on POST and DELETE
    status_res = client.get("/v1/assistant/cloud/status")
    assert status_res.status_code == 200
    details = status_res.json()["key_details"]
    assert details["OPENAI_API_KEY"]["locked"] is True
    assert details["OPENAI_API_KEY"]["source"] == "env"

    post_locked = client.post(
        "/v1/assistant/cloud/keys",
        json={"key_name": "OPENAI_API_KEY", "key_value": "sk-override"},
    )
    assert post_locked.status_code == 409

    del_locked = client.delete("/v1/assistant/cloud/keys/OPENAI_API_KEY")
    assert del_locked.status_code == 409

    # Non-.env key saves to .assistant/cloud-keys.env with 0o600 and updates os.environ
    post_ok = client.post(
        "/v1/assistant/cloud/keys",
        json={"key_name": "ANTHROPIC_API_KEY", "key_value": "sk-ant-test123"},
    )
    assert post_ok.status_code == 200
    assert os.environ.get("ANTHROPIC_API_KEY") == "sk-ant-test123"
    key_file = assistant_dir / "cloud-keys.env"
    assert key_file.is_file()
    assert stat.S_IMODE(key_file.stat().st_mode) == 0o600

    # Delete removes it cleanly
    del_ok = client.delete("/v1/assistant/cloud/keys/ANTHROPIC_API_KEY")
    assert del_ok.status_code == 200
    assert "ANTHROPIC_API_KEY" not in os.environ


def test_assistant_settings_and_memory_config_patch(tmp_path: Path, monkeypatch):
    assistant_dir = tmp_path / ".assistant"
    assistant_dir.mkdir()
    monkeypatch.setenv("OPENJARVIS_HOME", str(assistant_dir))
    monkeypatch.setattr("openjarvis.core.env_loader.find_repo_root", lambda: tmp_path)

    app = _make_app()
    retriever_mock = MagicMock()
    app.state.unified_retriever = retriever_mock
    client = TestClient(app, base_url="http://127.0.0.1")

    # Assistant settings
    s0 = client.get("/v1/assistant/settings").json()
    assert s0["assistant_dir"] == str(assistant_dir.resolve())
    s1 = client.patch(
        "/v1/assistant/settings",
        json={"telegram_default_model": "Huihui-Qwen3.5-4B.gguf"},
    ).json()
    assert s1["telegram_default_model"] == "Huihui-Qwen3.5-4B.gguf"

    # Memory config live patch + propagation
    m1 = client.patch(
        "/v1/memory/config",
        json={
            "context_from_memory": False,
            "rerank_min_score": 0.35,
            "stage1_top_k": 24,
            "final_top_k": 4,
            "mrl_dim": 512,
            "extract_turn_threshold": 6,
            "extract_minutes_threshold": 10,
        },
    )
    assert m1.status_code == 200
    body = m1.json()
    assert body["context_from_memory"] is False
    assert body["rerank_min_score"] == pytest.approx(0.35)
    assert body["stage1_top_k"] == 24
    assert body["final_top_k"] == 4
    assert body["extract_turn_threshold"] == 6
    assert body["extract_minutes_threshold"] == 10
    retriever_mock.apply_config.assert_called_once()


def test_cold_boot_loads_cloud_keys_env_without_overriding_dotenv(
    tmp_path: Path, monkeypatch
):
    from openjarvis.server.app import create_app

    assistant_dir = tmp_path / ".assistant"
    assistant_dir.mkdir()
    (tmp_path / ".env").write_text("OPENAI_API_KEY=from-dotenv\n", encoding="utf-8")
    (assistant_dir / "cloud-keys.env").write_text(
        "OPENAI_API_KEY=from-cloud-keys\nNIM_API_KEY=nvapi-coldboot\nDEEPSEEK_API_KEY=ds-coldboot\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("OPENJARVIS_HOME", str(assistant_dir))
    monkeypatch.setattr("openjarvis.core.env_loader.find_repo_root", lambda: tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("NIM_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    mock_engine = MagicMock(engine_id="llamacpp")
    mock_engine.list_models.return_value = ["qwen3-4b.gguf"]
    create_app(mock_engine, "qwen3-4b.gguf")

    assert os.environ.get("OPENAI_API_KEY") == "from-dotenv"
    assert os.environ.get("NIM_API_KEY") == "nvapi-coldboot"
    assert os.environ.get("DEEPSEEK_API_KEY") == "ds-coldboot"
