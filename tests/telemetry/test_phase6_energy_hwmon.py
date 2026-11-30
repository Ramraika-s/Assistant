"""Phase 6 tests: LinuxHwmonEnergyMonitor, RAPL permission skip, leaf-engine skip,
task_type='chat' filtering, and /v1/telemetry/energy."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from openjarvis.core.events import EventBus, EventType
from openjarvis.core.types import Message, Role, TelemetryRecord
from openjarvis.server.api_routes import telemetry_router
from openjarvis.telemetry.energy_hwmon import LinuxHwmonEnergyMonitor
from openjarvis.telemetry.energy_rapl import _discover_domains
from openjarvis.telemetry.instrumented_engine import InstrumentedEngine
from openjarvis.telemetry.store import TelemetryStore


def _make_fake_sysfs(tmp_path: Path):
    hwmon = tmp_path / "hwmon"
    ps = tmp_path / "power_supply"
    hwmon.mkdir()
    ps.mkdir()

    # Deliberately arbitrary indices (hwmon9 for amdgpu, hwmon2 for k10temp)
    amd = hwmon / "hwmon9"
    amd.mkdir()
    (amd / "name").write_text("amdgpu\n")
    (amd / "power1_input").write_text("15000000\n")  # 15.0 W
    (amd / "power1_average").write_text("12500000\n")  # 12.5 W fallback
    (amd / "temp1_input").write_text("54200\n")  # 54.2 °C

    k10 = hwmon / "hwmon2"
    k10.mkdir()
    (k10 / "name").write_text("k10temp\n")
    (k10 / "temp1_input").write_text("61500\n")  # 61.5 °C

    bat = ps / "BAT0"
    bat.mkdir()
    (bat / "status").write_text("Charging\n")
    (bat / "power_now").write_text("22000000\n")

    return hwmon, ps, amd, k10, bat


def test_hwmon_sensor_discovery_fallback_and_battery_gate(tmp_path: Path):
    hwmon, ps, amd, _k10, bat = _make_fake_sysfs(tmp_path)
    mon = LinuxHwmonEnergyMonitor(hwmon_base=hwmon, power_supply_base=ps)

    live = mon.read_live_sensors()
    assert live["current_power_w"] == 15.0
    assert live["cpu_temp_c"] == 61.5
    assert live["gpu_temp_c"] == 54.2
    assert live["sensor_label"] == "APU PPT (hwmon)"

    # Per-read fallback to power1_average when power1_input fails/returns 0
    (amd / "power1_input").write_text("0\n")
    assert mon.read_power_watts() == 12.5

    # When amdgpu has no power reading, BAT0 is ignored while Charging...
    (amd / "power1_average").write_text("0\n")
    assert mon.read_power_watts() is None

    # ...and used ONLY when status == Discharging
    (bat / "status").write_text("Discharging\n")
    assert mon.read_power_watts() == 22.0
    mon.close()


def test_hwmon_short_burst_and_concurrent_refcounted_sampling(tmp_path: Path):
    hwmon, ps, _amd, _k10, _bat = _make_fake_sysfs(tmp_path)
    mon = LinuxHwmonEnergyMonitor(
        poll_interval_ms=50, hwmon_base=hwmon, power_supply_base=ps
    )

    # Short burst (< 50 ms) still captures t=0 and t=end -> energy > 0
    with mon.sample() as s:
        time.sleep(0.02)
    assert s.energy_joules > 0
    assert abs(s.mean_power_watts - 15.0) < 1.0
    assert s.device_name == "APU PPT (hwmon)"
    assert s.energy_method == "hwmon_polling"
    assert s.num_snapshots >= 2

    # Overlapping requests share the ref-counted sampler cleanly
    results = []

    def _run():
        with mon.sample() as sample:
            time.sleep(0.04)
        results.append(sample.energy_joules)

    t1 = threading.Thread(target=_run)
    t2 = threading.Thread(target=_run)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert len(results) == 2 and all(e > 0 for e in results)
    assert mon._ref_count == 0
    mon.close()


def test_rapl_skips_unreadable_energy_uj(tmp_path: Path):
    rapl_base = tmp_path / "intel-rapl"
    dom = rapl_base / "intel-rapl:0"
    dom.mkdir(parents=True)
    (dom / "name").write_text("package-0\n")
    energy_file = dom / "energy_uj"
    energy_file.write_text("1000\n")

    # Simulate 0400 root:root unreadable energy_uj via os.access mock
    with patch("openjarvis.telemetry.energy_rapl.os.access", return_value=False):
        assert _discover_domains(rapl_base) == []

    with patch("openjarvis.telemetry.energy_rapl.os.access", return_value=True):
        assert len(_discover_domains(rapl_base)) == 1


def test_instrumented_engine_leaf_resolution_cloud_skip_and_task_type(tmp_path: Path):
    hwmon, ps, _amd, _k10, _bat = _make_fake_sysfs(tmp_path)
    mon = LinuxHwmonEnergyMonitor(hwmon_base=hwmon, power_supply_base=ps)
    bus = EventBus(record_history=True)

    # Mock MultiEngine resolving local llamacpp vs cloud nim
    local_leaf = MagicMock(engine_id="llamacpp")
    nim_leaf = MagicMock(engine_id="nim")

    multi = MagicMock(engine_id="multi")
    multi._resolve.side_effect = lambda m: (
        nim_leaf if m.startswith("nim:") else local_leaf
    )
    multi.generate.return_value = {
        "content": "ok",
        "usage": {"prompt_tokens": 10, "completion_tokens": 20},
    }

    inst = InstrumentedEngine(multi, bus, energy_monitor=mon)

    # 1. Local chat call measures hwmon energy and resolves leaf engine == "llamacpp"
    inst.generate([Message(role=Role.USER, content="hi")], model="qwen3-8b")
    recs = [
        e.data["record"]
        for e in bus.history
        if e.event_type == EventType.TELEMETRY_RECORD
    ]
    assert len(recs) == 1
    assert recs[0].engine == "llamacpp"
    assert recs[0].task_type == "chat"
    assert recs[0].energy_joules >= 0.0
    assert recs[0].energy_method == "hwmon_polling"

    # 2. Cloud NIM call skips local laptop energy measurement
    inst.generate(
        [Message(role=Role.USER, content="hi")], model="nim:meta/llama-3.3-70b"
    )
    recs = [
        e.data["record"]
        for e in bus.history
        if e.event_type == EventType.TELEMETRY_RECORD
    ]
    assert recs[1].engine == "nim"
    assert recs[1].energy_joules == 0.0
    assert recs[1].energy_method == ""

    # 3. Extraction call tags task_type == "extraction"
    inst.generate(
        [Message(role=Role.USER, content="extract")],
        model="qwen3-8b",
        task_type="extraction",
    )
    recs = [
        e.data["record"]
        for e in bus.history
        if e.event_type == EventType.TELEMETRY_RECORD
    ]
    assert recs[2].task_type == "extraction"
    mon.close()


def test_telemetry_energy_endpoint_filters_chat_and_positive_energy(tmp_path: Path):
    db_path = tmp_path / "telemetry.db"
    store = TelemetryStore(db_path, batch_size=1, flush_interval_seconds=0)
    now = time.time()
    store.record(
        TelemetryRecord(
            timestamp=now,
            model_id="qwen3-8b",
            engine="llamacpp",
            prompt_tokens=20,
            completion_tokens=40,
            total_tokens=60,
            latency_seconds=2.0,
            energy_joules=30.0,
            power_watts=15.0,
            task_type="chat",
        )
    )
    # Extraction row must be excluded from Dashboard chat totals
    store.record(
        TelemetryRecord(
            timestamp=now,
            model_id="qwen3-8b",
            engine="llamacpp",
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
            latency_seconds=1.0,
            energy_joules=99.0,
            power_watts=99.0,
            task_type="extraction",
        )
    )
    # Cloud NIM zero-energy row must be excluded from /energy
    store.record(
        TelemetryRecord(
            timestamp=now,
            model_id="nim:llama",
            engine="nim",
            prompt_tokens=10,
            completion_tokens=10,
            total_tokens=20,
            latency_seconds=1.0,
            energy_joules=0.0,
            power_watts=0.0,
            task_type="chat",
        )
    )
    store.close()

    app = FastAPI()
    app.include_router(telemetry_router)
    cfg = MagicMock()
    cfg.telemetry.db_path = str(db_path)
    app.state.config = cfg
    app.state.session_start = now - 10.0

    hwmon, ps, _amd, _k10, _bat = _make_fake_sysfs(tmp_path)
    app.state._hwmon_sensor_monitor = LinuxHwmonEnergyMonitor(
        hwmon_base=hwmon, power_supply_base=ps
    )

    client = TestClient(app, base_url="http://127.0.0.1")
    r = client.get("/v1/telemetry/energy?scope=session")
    assert r.status_code == 200
    data = r.json()
    assert data["total_energy_j"] == 30.0
    assert data["total_requests"] == 1
    assert len(data["samples"]) == 1
    assert data["current_power_w"] == 15.0
    assert data["cpu_temp_c"] == 61.5
    assert data["gpu_temp_c"] == 54.2
    assert data["sensor_label"] == "APU PPT (hwmon)"


def test_real_multi_engine_leaf_resolution_and_stats_vs_energy(tmp_path: Path):
    from openjarvis.engine.multi import MultiEngine

    hwmon, ps, _amd, _k10, _bat = _make_fake_sysfs(tmp_path)
    mon = LinuxHwmonEnergyMonitor(hwmon_base=hwmon, power_supply_base=ps)
    db_path = tmp_path / "telemetry.db"
    tstore = TelemetryStore(db_path, batch_size=1, flush_interval_seconds=0)
    bus = EventBus(record_history=True)
    bus.subscribe(EventType.TELEMETRY_RECORD, lambda e: tstore.record(e.data["record"]))

    local_leaf = MagicMock(engine_id="llamacpp", is_cloud=False)
    local_leaf.list_models.return_value = ["qwen3-4b.gguf"]
    local_leaf.generate.return_value = {
        "content": "local ok",
        "usage": {"prompt_tokens": 10, "completion_tokens": 20},
    }

    nim_leaf = MagicMock(engine_id="nim", is_cloud=True)
    nim_leaf.list_models.return_value = ["meta/llama-3.3-70b-instruct"]
    nim_leaf.generate.return_value = {
        "content": "nim ok",
        "usage": {"prompt_tokens": 15, "completion_tokens": 25},
    }

    multi = MultiEngine([("llamacpp", local_leaf), ("nim", nim_leaf)])
    inst = InstrumentedEngine(multi, bus, energy_monitor=mon)

    with patch.object(mon, "sample", wraps=mon.sample) as sample_spy:
        inst.generate([Message(role=Role.USER, content="local")], model="qwen3-4b.gguf")
        assert sample_spy.call_count == 1
        inst.generate(
            [Message(role=Role.USER, content="cloud")],
            model="meta/llama-3.3-70b-instruct",
        )
        assert sample_spy.call_count == 1

    recs = [
        e.data["record"]
        for e in bus.history
        if e.event_type == EventType.TELEMETRY_RECORD
    ]
    assert [r.engine for r in recs] == ["llamacpp", "nim"]
    assert recs[0].energy_joules >= 0.0
    assert recs[0].energy_method == "hwmon_polling"
    assert recs[1].energy_joules == 0.0
    assert recs[1].energy_method == ""
    tstore.close()
    mon.close()

    app = FastAPI()
    app.include_router(telemetry_router)
    cfg = MagicMock()
    cfg.telemetry.db_path = str(db_path)
    app.state.config = cfg
    app.state.session_start = time.time() - 60.0

    client = TestClient(app, base_url="http://127.0.0.1")
    stats = client.get("/v1/telemetry/stats").json()
    energy = client.get("/v1/telemetry/energy?scope=all").json()
    assert stats["total_requests"] == 2
    assert stats["total_tokens"] == 70
    assert energy["total_requests"] == 1
