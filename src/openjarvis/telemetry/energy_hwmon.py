"""Linux hwmon energy & thermal monitor (AMD APU PPT via amdgpu + k10temp + BAT fallback).

Discovers sysfs sensors dynamically by ``/sys/class/hwmon/hwmon*/name`` (never
hardcoding hwmon indices):
- ``amdgpu``: ``power1_input`` primary with per-read fallback to ``power1_average``
  (µW → W), plus ``temp1_input`` (m°C → °C, ``gpu_temp_c``).
- ``k10temp``: ``temp1_input`` (m°C → °C, ``cpu_temp_c``).
- ``/sys/class/power_supply/BAT*/power_now`` fallback **only** when
  ``status == "Discharging"`` (µW → W).

Samples immediately at ``t=0`` and ``t=end`` plus periodic 50–100 ms polling
with trapezoidal integration using a thread-safe reference-counted background
sampler so overlapping requests and short bursts (< 150 ms) are measured
accurately.
"""

from __future__ import annotations

import logging
import os
import platform
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

from openjarvis.telemetry.energy_monitor import (
    BASIS_SOC,
    EnergyMonitor,
    EnergySample,
    EnergyVendor,
)

logger = logging.getLogger(__name__)

_DEFAULT_HWMON_BASE = Path("/sys/class/hwmon")
_DEFAULT_POWER_SUPPLY_BASE = Path("/sys/class/power_supply")


def _read_int(path: Optional[Path]) -> Optional[int]:
    if path is None:
        return None
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _read_text(path: Optional[Path]) -> str:
    if path is None:
        return ""
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _is_readable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.R_OK)


class LinuxHwmonEnergyMonitor(EnergyMonitor):
    """Hardware-accurate AMD APU PPT / Linux hwmon energy monitor."""

    def __init__(
        self,
        poll_interval_ms: int = 75,
        *,
        hwmon_base: Path = _DEFAULT_HWMON_BASE,
        power_supply_base: Path = _DEFAULT_POWER_SUPPLY_BASE,
    ) -> None:
        self._poll_interval_s = max(0.05, min(0.10, poll_interval_ms / 1000.0))
        self._hwmon_base = Path(hwmon_base)
        self._power_supply_base = Path(power_supply_base)

        self._amdgpu_dir: Optional[Path] = None
        self._k10temp_dir: Optional[Path] = None
        self._bat_dirs: List[Path] = []
        self._discover_sensors()

        # Reference-counted shared background sampler for overlapping requests
        self._lock = threading.Lock()
        self._ref_count = 0
        self._stop_event = threading.Event()
        self._sampler_thread: Optional[threading.Thread] = None
        # Ring of (monotonic_t, power_w, gpu_temp_c)
        self._history: List[Tuple[float, float, Optional[float]]] = []

    def _discover_sensors(self) -> None:
        if self._hwmon_base.is_dir():
            for entry in sorted(self._hwmon_base.iterdir()):
                if not entry.is_dir():
                    continue
                name = _read_text(entry / "name").lower()
                if name == "amdgpu" and self._amdgpu_dir is None:
                    self._amdgpu_dir = entry
                elif name == "k10temp" and self._k10temp_dir is None:
                    self._k10temp_dir = entry

        if self._power_supply_base.is_dir():
            for entry in sorted(self._power_supply_base.iterdir()):
                if entry.is_dir() and entry.name.upper().startswith("BAT"):
                    if _is_readable(entry / "power_now"):
                        self._bat_dirs.append(entry)

    def _has_power_sensor(self) -> bool:
        if self._amdgpu_dir is not None:
            if _is_readable(self._amdgpu_dir / "power1_input") or _is_readable(
                self._amdgpu_dir / "power1_average"
            ):
                return True
        return bool(self._bat_dirs)

    @staticmethod
    def available(
        *,
        hwmon_base: Path = _DEFAULT_HWMON_BASE,
        power_supply_base: Path = _DEFAULT_POWER_SUPPLY_BASE,
    ) -> bool:
        if platform.system() != "Linux":
            return False
        mon = LinuxHwmonEnergyMonitor(
            hwmon_base=hwmon_base,
            power_supply_base=power_supply_base,
        )
        return mon._has_power_sensor()

    def vendor(self) -> EnergyVendor:
        return EnergyVendor.AMD

    def energy_method(self) -> str:
        return "hwmon_polling"

    # -- Instantaneous sensor reads -----------------------------------------

    def _read_amdgpu_power_w(self) -> Optional[float]:
        if self._amdgpu_dir is None:
            return None
        # Primary: power1_input (µW); per-read fallback: power1_average (µW)
        raw = _read_int(self._amdgpu_dir / "power1_input")
        if raw is None or raw <= 0:
            raw = _read_int(self._amdgpu_dir / "power1_average")
        if raw is not None and raw > 0:
            return raw / 1_000_000.0
        return None

    def _read_battery_power_w(self) -> Optional[float]:
        """Fallback to BAT*/power_now ONLY when actively Discharging."""
        for bat in self._bat_dirs:
            status = _read_text(bat / "status").lower()
            if status != "discharging":
                continue
            raw = _read_int(bat / "power_now")
            if raw is not None and raw > 0:
                return raw / 1_000_000.0
        return None

    def read_power_watts(self) -> Optional[float]:
        w = self._read_amdgpu_power_w()
        if w is not None:
            return w
        return self._read_battery_power_w()

    def read_cpu_temp_c(self) -> Optional[float]:
        if self._k10temp_dir is None:
            return None
        raw = _read_int(self._k10temp_dir / "temp1_input")
        return round(raw / 1000.0, 1) if raw is not None else None

    def read_gpu_temp_c(self) -> Optional[float]:
        if self._amdgpu_dir is None:
            return None
        raw = _read_int(self._amdgpu_dir / "temp1_input")
        return round(raw / 1000.0, 1) if raw is not None else None

    def read_live_sensors(self) -> Dict[str, Any]:
        """Return live power and dual CPU/iGPU temperatures for Dashboard polling."""
        return {
            "current_power_w": (
                round(w, 2) if (w := self.read_power_watts()) is not None else None
            ),
            "cpu_temp_c": self.read_cpu_temp_c(),
            "gpu_temp_c": self.read_gpu_temp_c(),
            "sensor_label": "APU PPT (hwmon)",
            "energy_method": self.energy_method(),
        }

    # -- Reference-counted background sampler -------------------------------

    def _record_point(self) -> Optional[Tuple[float, float, Optional[float]]]:
        w = self.read_power_watts()
        if w is None:
            return None
        pt = (time.monotonic(), w, self.read_gpu_temp_c())
        with self._lock:
            self._history.append(pt)
            if len(self._history) > 4096:
                self._history = self._history[-2048:]
        return pt

    def _sampler_loop(self) -> None:
        while not self._stop_event.wait(self._poll_interval_s):
            self._record_point()

    def _acquire_sampler(self) -> None:
        with self._lock:
            self._ref_count += 1
            if self._ref_count == 1:
                self._stop_event.clear()
                self._history.clear()
                t = threading.Thread(
                    target=self._sampler_loop,
                    name="hwmon-energy-sampler",
                    daemon=True,
                )
                self._sampler_thread = t
                t.start()

    def _release_sampler(self) -> None:
        thread_to_join: Optional[threading.Thread] = None
        with self._lock:
            self._ref_count = max(0, self._ref_count - 1)
            if self._ref_count == 0:
                self._stop_event.set()
                thread_to_join = self._sampler_thread
                self._sampler_thread = None
        if thread_to_join is not None and thread_to_join.is_alive():
            thread_to_join.join(timeout=1.0)

    # -- Bracketed sampling with t=0, t=end & trapezoidal integration -------

    @contextmanager
    def sample(self) -> Generator[EnergySample, None, None]:
        out = EnergySample(
            vendor="amd",
            device_name="APU PPT (hwmon)",
            device_count=1,
            energy_method=self.energy_method(),
            basis=BASIS_SOC,
        )
        self._acquire_sampler()
        t_start = time.monotonic()
        p_start = self._record_point()
        try:
            yield out
        finally:
            p_end = self._record_point()
            t_end = time.monotonic()
            with self._lock:
                pts = [pt for pt in self._history if t_start <= pt[0] <= t_end]
            self._release_sampler()

            if p_start is not None and (not pts or pts[0][0] > p_start[0]):
                pts.insert(0, p_start)
            if p_end is not None and (not pts or pts[-1][0] < p_end[0]):
                pts.append(p_end)

            duration = max(0.0, t_end - t_start)
            out.duration_seconds = duration
            out.num_snapshots = len(pts)

            if len(pts) >= 2:
                joules = 0.0
                for (t0, w0, _), (t1, w1, _) in zip(pts, pts[1:]):
                    dt = max(0.0, t1 - t0)
                    joules += 0.5 * (w0 + w1) * dt
                watts = [p[1] for p in pts]
                out.energy_joules = joules
                out.soc_energy_joules = joules
                out.mean_power_watts = (
                    joules / duration if duration > 0 else sum(watts) / len(watts)
                )
                out.soc_power_watts = out.mean_power_watts
                out.peak_power_watts = max(watts)
            elif len(pts) == 1:
                w = pts[0][1]
                out.energy_joules = w * duration
                out.soc_energy_joules = out.energy_joules
                out.mean_power_watts = w
                out.soc_power_watts = w
                out.peak_power_watts = w

            temps = [p[2] for p in pts if p[2] is not None]
            if temps:
                out.mean_temperature_c = sum(temps) / len(temps)
                out.peak_temperature_c = max(temps)

    def snapshot(self) -> EnergySample:
        w = self.read_power_watts() or 0.0
        temp = self.read_gpu_temp_c() or 0.0
        return EnergySample(
            mean_power_watts=w,
            peak_power_watts=w,
            soc_power_watts=w,
            mean_temperature_c=temp,
            peak_temperature_c=temp,
            vendor="amd",
            device_name="APU PPT (hwmon)",
            device_count=1,
            energy_method=self.energy_method(),
            basis=BASIS_SOC,
            num_snapshots=1 if w > 0 else 0,
        )

    def close(self) -> None:
        with self._lock:
            self._ref_count = 0
            self._stop_event.set()
            t = self._sampler_thread
            self._sampler_thread = None
        if t is not None and t.is_alive():
            t.join(timeout=1.0)


__all__ = ["LinuxHwmonEnergyMonitor"]
