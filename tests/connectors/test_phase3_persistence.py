"""Phase 3 tests: connector persistence, macOS filter, retrieval daemons."""

from __future__ import annotations

import stat
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from openjarvis.connectors.hackernews import HackerNewsConnector
from openjarvis.connectors.obsidian import ObsidianConnector
from openjarvis.connectors.whatsapp import WhatsAppConnector
from openjarvis.engine.retrieval_daemons import (
    Qwen3EmbeddingClient,
    Qwen3RerankerClient,
    build_batches,
    normalize_rerank_scores,
    slice_and_normalize_embedding,
)
from openjarvis.server.app import create_app


def test_whatsapp_defaults_disconnected_and_persists_path(tmp_path: Path):
    cfg = tmp_path / "whatsapp.json"
    # Even when cwd has .txt files (like COMMANDS.txt), unconfigured WhatsApp is False!
    wa = WhatsAppConnector(config_path=cfg)
    assert wa.is_connected() is False

    export_dir = tmp_path / "wa_exports"
    export_dir.mkdir()
    (export_dir / "chat1.txt").write_text(
        "1/15/24, 10:30 AM - Alice: Hello\n", encoding="utf-8"
    )
    wa.connect_path(str(export_dir))
    assert wa.is_connected() is True
    assert cfg.is_file()
    assert stat.S_IMODE(cfg.stat().st_mode) == 0o600

    # Fresh instance restores persisted path across restart
    wa2 = WhatsAppConnector(config_path=cfg)
    assert wa2.is_connected() is True

    wa2.disconnect()
    assert wa2.is_connected() is False
    assert not cfg.exists()


def test_obsidian_persists_vault_path_across_restart(tmp_path: Path):
    cfg = tmp_path / "obsidian.json"
    obs = ObsidianConnector(config_path=cfg)
    assert obs.is_connected() is False

    vault = tmp_path / "my_vault"
    vault.mkdir()
    obs.connect_path(str(vault))
    assert obs.is_connected() is True

    obs2 = ObsidianConnector(config_path=cfg)
    assert obs2.is_connected() is True

    obs2.disconnect()
    assert obs2.is_connected() is False
    assert not cfg.exists()


def test_hackernews_opt_in_persistence(tmp_path: Path):
    cfg = tmp_path / "hackernews.json"
    hn = HackerNewsConnector(config_path=cfg)
    assert hn.is_connected() is False

    hn.connect()
    assert hn.is_connected() is True

    hn2 = HackerNewsConnector(config_path=cfg)
    assert hn2.is_connected() is True

    hn2.disconnect()
    assert hn2.is_connected() is False


def test_connectors_api_hides_macos_and_slack_on_linux(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("OPENJARVIS_HOME", str(tmp_path / ".assistant"))
    engine = MagicMock()
    engine.engine_id = "mock"
    app = create_app(engine=engine, model="mock")
    client = TestClient(app, base_url="http://127.0.0.1")

    resp = client.get("/v1/connectors")
    assert resp.status_code == 200
    ids = {c["connector_id"] for c in resp.json()["connectors"]}
    assert "slack" not in ids
    assert "apple_notes" not in ids
    assert "imessage" not in ids
    assert "whatsapp" in ids
    assert "obsidian" in ids
    assert "hackernews" in ids


def test_embedding_mrl_slice_l2_norm_and_batching(tmp_path: Path):
    raw = [float(i + 1) for i in range(1024)]
    vec = slice_and_normalize_embedding(raw, mrl_dim=512)
    assert vec.shape == (512,)
    assert vec.dtype == np.float32
    assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-5)

    # Batching enforces both max_items (16) and max_tokens (6500)
    batches = build_batches(["short chunk"] * 35)
    assert [len(b) for b in batches] == [16, 16, 3]

    # Auth header forwarded when LLAMA_API_KEY is set
    client = Qwen3EmbeddingClient(
        repo_root=tmp_path, port=8081, api_key="secret-llama-key"
    )
    cmd = client.build_command()
    assert "--port" in cmd and cmd[cmd.index("--port") + 1] == "8081"
    assert "--cache-ram" in cmd and cmd[cmd.index("--cache-ram") + 1] == "0"
    assert (
        "--cors-origins" in cmd and cmd[cmd.index("--cors-origins") + 1] == "localhost"
    )
    assert "--api-key" in cmd and cmd[cmd.index("--api-key") + 1] == "secret-llama-key"
    assert client._auth_headers() == {"Authorization": "Bearer secret-llama-key"}


def test_rerank_batch_level_normalization_and_probe(tmp_path: Path, monkeypatch):
    # Probabilities in [0, 1] remain untouched
    probs = [0.82, 0.04, 0.51]
    assert normalize_rerank_scores(probs) == pytest.approx(probs)

    # Any score outside [0, 1] triggers sigmoid across the whole batch
    logits = [2.5, -3.0, 0.5]
    normed = normalize_rerank_scores(logits)
    assert all(0.0 < s < 1.0 for s in normed)
    assert normed[0] > 0.9 and normed[1] < 0.1

    # Reranker startup probe: passes on good scores, raises on broken scores
    reranker = Qwen3RerankerClient(repo_root=tmp_path, port=8082, api_key="tok")
    monkeypatch.setattr(
        reranker, "ensure_running", lambda timeout=45.0: reranker.base_url
    )

    monkeypatch.setattr(reranker, "_post_rerank", lambda q, docs: [0.91, 0.02])
    out = reranker.rerank("query", ["doc1", "doc2"])
    assert out == [0.91, 0.02]

    reranker2 = Qwen3RerankerClient(repo_root=tmp_path, port=8082)
    monkeypatch.setattr(
        reranker2, "ensure_running", lambda timeout=45.0: reranker2.base_url
    )
    monkeypatch.setattr(reranker2, "_post_rerank", lambda q, docs: [0.2, 0.4])
    with pytest.raises(RuntimeError, match="Reranker startup probe failed"):
        reranker2.rerank("query", ["doc1", "doc2"])
