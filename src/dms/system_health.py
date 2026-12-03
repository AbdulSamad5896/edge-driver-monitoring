"""The Pi's health during a drive (update 0.9.7): heat, power, and how busy the CPU is.

Two cameras and a fourth model ask more of the Pi. Before we trust it in the car we
want to SEE that it copes, so a small thread writes one line every 5 seconds:

    t, CPU temperature, throttled flags, 5 V input, load, this program's CPU, ffmpeg's CPU

    vcgencmd get_throttled  -> throttled=0x50000   bits, set by the Pi's firmware:
        bit 0  under-voltage NOW          bit 16  under-voltage has happened since boot
        bit 1  CPU speed capped NOW       bit 17  speed capping has happened
        bit 2  throttled NOW              bit 18  throttling has happened
        bit 3  soft temperature limit NOW bit 19  soft temperature limit has happened
    vcgencmd pmic_read_adc EXT5V_V -> the 5 V input, read by the PMIC (Power Management
                                      Integrated Circuit) with its ADC (Analog-to-Digital
                                      Converter). Healthy: about 5.0 - 5.3 V.

The "has happened" bits stay set until the next boot, so the report compares the end of
the drive with its START: a bit that is new during the drive is a real problem; one that
was already set at the start happened before (on your Pi: at power-on).

Files: recordings/<drive>_health.csv. Costs nothing measurable (two tiny programs every 5 s).
"""

from __future__ import annotations

import csv
import os
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

CPU_TEMPERATURE_FILE = Path("/sys/class/thermal/thermal_zone0/temp")
THROTTLE_NAMES = {
    0: "under-voltage now", 1: "speed capped now", 2: "throttled now", 3: "soft temp limit now",
    16: "under-voltage", 17: "speed capped", 18: "throttled", 19: "soft temp limit",
}  # fmt: skip
CLOCK_TICKS = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


def run_vcgencmd(*args: str, vcgencmd: str | None = None) -> str | None:
    """The output of `vcgencmd ...`, or None where there is no vcgencmd (not a Pi)."""
    program = vcgencmd or shutil.which("vcgencmd")
    if program is None:
        return None
    try:
        result = subprocess.run(
            [program, *args], capture_output=True, text=True, timeout=2, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def parse_throttled(text: str | None) -> int | None:
    """'throttled=0x50000' -> 0x50000."""
    match = re.search(r"0x([0-9a-fA-F]+)", text or "")
    return int(match.group(1), 16) if match else None


def parse_volts(text: str | None) -> float | None:
    """'EXT5V_V volt(24)=5.25816000V' -> 5.258."""
    match = re.search(r"=\s*([0-9.]+)\s*V", text or "")
    return float(match.group(1)) if match else None


def throttle_words(flags: int | None) -> str:
    if flags is None:
        return "unknown"
    if flags == 0:
        return "none"
    return ", ".join(name for bit, name in THROTTLE_NAMES.items() if flags & (1 << bit))


def read_temperature(path: Path = CPU_TEMPERATURE_FILE) -> float | None:
    try:
        return int(path.read_text().strip()) / 1000
    except (OSError, ValueError):
        return None


def process_cpu_seconds(pid: int | None) -> float | None:
    """CPU time used so far by a process (user + system), from /proc/<pid>/stat."""
    if pid is None:
        return None
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None
    # after the ")" field 3 is the state; utime and stime are fields 14 and 15 of the line
    return (int(fields[11]) + int(fields[12])) / CLOCK_TICKS


@dataclass
class HealthSample:
    t: float
    temperature_c: float | None
    throttled: int | None
    volts: float | None
    load1: float | None
    cpu_self_pct: float | None  # this program, all its threads; 100 = one full core
    cpu_ffmpeg_pct: float | None  # the road video's ffmpeg


@dataclass
class HealthMonitor:
    """A thread that samples the health every `every_s` seconds. start(), close()."""

    path: Path | None
    every_s: float = 5.0
    clock: Callable[[], float] = time.monotonic
    ffmpeg_pid: Callable[[], int | None] = lambda: None
    read_throttled: Callable[[], int | None] = field(
        default=lambda: parse_throttled(run_vcgencmd("get_throttled"))
    )
    read_volts: Callable[[], float | None] = field(
        default=lambda: parse_volts(run_vcgencmd("pmic_read_adc", "EXT5V_V"))
    )
    read_temp: Callable[[], float | None] = read_temperature
    samples: list[HealthSample] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._start = self.clock()
        self._last: dict[str, tuple[float, float]] = {}
        self.start_flags: int | None = None

    def start(self) -> None:
        self.start_flags = self.read_throttled()
        self._start = self.clock()
        self._open_file()
        self.sample()  # the first line at once: the state at the start
        self._thread = threading.Thread(target=self._run, name="health", daemon=True)
        self._thread.start()

    def _cpu_pct(self, key: str, pid: int | None, now: float) -> float | None:
        seconds = process_cpu_seconds(pid)
        if seconds is None:
            return None
        before = self._last.get(key)
        self._last[key] = (now, seconds)
        if before is None or now <= before[0]:
            return None
        return 100.0 * (seconds - before[1]) / (now - before[0])

    def sample(self) -> HealthSample:
        now = self.clock()
        try:
            load1 = os.getloadavg()[0]
        except OSError:
            load1 = None
        s = HealthSample(
            round(now - self._start, 1),
            self.read_temp(),
            self.read_throttled(),
            self.read_volts(),
            load1,
            self._cpu_pct("self", os.getpid(), now),
            self._cpu_pct("ffmpeg", self.ffmpeg_pid(), now),
        )
        self.samples.append(s)
        self._write_row(s)
        return s

    # fix 2: every line is written (and flushed) at once - a power cut (the UPS switched
    # off) keeps everything up to the last 5 seconds
    def _open_file(self) -> None:
        self._file = None
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", newline="", encoding="utf-8")
        self._csv = csv.writer(self._file)
        self._csv.writerow(
            ["t", "cpu_temp_c", "throttled", "ext5v_v", "load1", "cpu_dms_pct",
             "cpu_ffmpeg_pct"]
        )  # fmt: skip
        self._file.flush()

    def _write_row(self, s: HealthSample) -> None:
        if getattr(self, "_file", None) is None:
            return
        self._csv.writerow(
            [
                s.t,
                _f(s.temperature_c),
                "" if s.throttled is None else hex(s.throttled),
                _f(s.volts, 3),
                _f(s.load1, 2),
                _f(s.cpu_self_pct),
                _f(s.cpu_ffmpeg_pct),
            ]
        )
        self._file.flush()

    def _run(self) -> None:
        while not self._stop.wait(self.every_s):
            self.sample()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        self.sample()  # the state at the end
        if getattr(self, "_file", None) is not None:
            self._file.close()
            self._file = None

    # --- the summary -----------------------------------------------------------------------

    def new_flags(self) -> int | None:
        """The "has happened" bits that were NOT set at the start (None if unknown)."""
        ends = [s.throttled for s in self.samples if s.throttled is not None]
        if not ends or self.start_flags is None:
            return None
        sticky = 0xF0000
        return (ends[-1] & sticky) & ~(self.start_flags & sticky)

    def max_temperature(self) -> float | None:
        values = [s.temperature_c for s in self.samples if s.temperature_c is not None]
        return max(values) if values else None

    def min_volts(self) -> float | None:
        values = [s.volts for s in self.samples if s.volts is not None]
        return min(values) if values else None

    @staticmethod
    def _mean(values: list[float | None]) -> float | None:
        known = [v for v in values if v is not None]
        return sum(known) / len(known) if known else None

    def summary(self) -> str:
        temp, volts, new = self.max_temperature(), self.min_volts(), self.new_flags()
        cpu = self._mean([s.cpu_self_pct for s in self.samples])
        ffmpeg = self._mean([s.cpu_ffmpeg_pct for s in self.samples])
        parts = [
            f"CPU max {temp:.1f} C" if temp is not None else "CPU temp unknown",
            f"5 V input min {volts:.2f} V" if volts is not None else "5 V input unknown",
            f"power/heat flags new during the drive: {throttle_words(new)}"
            + (f" (already at start: {throttle_words(self.start_flags)})"
               if self.start_flags else ""),
        ]  # fmt: skip
        if cpu is not None:
            parts.append(f"DMS uses {cpu:.0f} % of one core")
        if ffmpeg is not None:
            parts.append(f"road video {ffmpeg:.0f} %")
        return "; ".join(parts)

    def problems(self, max_temp_c: float = 80.0, min_volts: float = 4.8) -> list[str]:
        """What is wrong, in words (empty = healthy)."""
        out = []
        new = self.new_flags()
        if new:
            out.append(f"new during the drive: {throttle_words(new)}")
        temp = self.max_temperature()
        if temp is not None and temp >= max_temp_c:
            out.append(f"CPU reached {temp:.0f} C (limit {max_temp_c:g} C)")
        volts = self.min_volts()
        if volts is not None and volts < min_volts:
            out.append(f"5 V input fell to {volts:.2f} V (below {min_volts} V)")
        return out


def _f(value: float | None, digits: int = 1) -> str:
    return "" if value is None else f"{value:.{digits}f}"
