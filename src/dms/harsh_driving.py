"""Harsh braking and harsh acceleration from the car's own speed (update 0.9.9).

Samsara, Geotab and Motive measure harsh events with an accelerometer, in g (1 g = 9.81
m/s2, the pull of gravity). We have no accelerometer, but we have something every car
gives: its speed, read through the OBD adapter (OBD = On-Board Diagnostics) 3 to 5 times a
second, in whole km/h. How fast the speed changes IS the acceleration:

    acceleration (m/s2) = change of speed (m/s) / time (s)      g = that / 9.81

    55 km/h -> 7 km/h in 3.8 s  =  -12.6 km/h per second  =  -3.5 m/s2  =  -0.36 g

One reading every 0.2-0.6 s, rounded to 1 km/h, is too rough to divide two neighbours
(1 km/h in 0.3 s already looks like 0.09 g). So we fit a straight line through the readings
of the last 1.5 s ("least squares") and take its slope: the rounding averages out.

    speed  |  *  *
    km/h   |        *  *                the slope of this line, over the last 1.5 s,
           |              *  *          is the deceleration
           +---------------------- time

The rules (HarshSettings below):

    harsh brake         slope at or below -0.35 g for 0.5 s or more, from 15 km/h or faster
    harsh acceleration  slope at or above +0.35 g for 0.5 s or more
    an event ends       when the slope is back under 70 % of its limit
    a bad reading       one that would mean more than 1.0 g (no car brakes that hard on a
                        road; a dropped or garbled OBD answer can look like it) is ignored
    a gap               no reading for 2 s (adapter lost, car off): start over

Why 0.35 g. Geotab's passenger-car limits are -0.61 g (brake) and +0.43 g (acceleration),
and GPS Insight recommends 0.38 / 0.37 g for cars up to 6,000 lb - both measured by an
accelerometer, whose short peaks are higher than our 1.5-second average. In your 21 drives
(16 to 41) the strongest stop measured -0.42 g (drive 18, 1650 s: 62 -> 3 km/h),
the next ones -0.30 g; the strongest start +0.32 g (drive 34, 717 s). At 0.35 g that is one
harsh brake in about 9 hours of your driving, and no harsh acceleration.

Every harsh event is INFO for now: written to driveN_road_events.jsonl and the report,
never a sound, never part of the score. They become scored once you have checked them on
your drives (as every road event will).
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import IO

from dms.safe_files import write_safely
from dms.vehicle import VehicleSample, VehicleStatus

G = 9.80665  # one g in m/s2 (standard gravity)
HARSH_BRAKE = "HARSH_BRAKE"
HARSH_ACCEL = "HARSH_ACCELERATION"


@dataclass(frozen=True)
class HarshSettings:
    """The limits of harsh braking and acceleration (see the top of this file)."""

    brake_g: float = 0.35
    accel_g: float = 0.35
    window_s: float = 1.5  # the line is fitted through the readings of this long
    min_span_s: float = 0.8  # ... which must cover at least this long
    min_readings: int = 3  # ... with at least this many readings
    hold_s: float = 0.5  # over the limit this long = an event
    end_ratio: float = 0.7  # the event ends below 70 % of the limit
    brake_min_speed_kmh: float = 15.0  # a harsh brake starts at this speed or faster
    max_plausible_g: float = 1.0  # a reading that would mean more is a bad reading
    gap_s: float = 2.0  # no reading this long: start over
    calm_g: float = 0.10  # below this the car is not braking (accelerating) at all: where
    # the event's "from" speed is taken (a stop 55 -> 3 km/h, not from where it got harsh)

    def __post_init__(self) -> None:
        problems = []
        if not 0 < self.brake_g < self.max_plausible_g:
            problems.append("brake_g must be above 0 and below max_plausible_g")
        if not 0 < self.accel_g < self.max_plausible_g:
            problems.append("accel_g must be above 0 and below max_plausible_g")
        if self.min_span_s <= 0 or self.window_s < self.min_span_s:
            problems.append("window_s must be at least min_span_s, both positive")
        if self.min_readings < 2:
            problems.append("min_readings must be 2 or more")
        if self.hold_s < 0 or not 0 < self.end_ratio <= 1:
            problems.append("hold_s must be 0 or more and end_ratio in (0, 1]")
        if self.gap_s <= 0:
            problems.append("gap_s must be positive")
        if not 0 <= self.calm_g < min(self.brake_g, self.accel_g):
            problems.append("calm_g must be 0 or more and below both limits")
        if problems:
            raise ValueError("harsh driving settings: " + "; ".join(problems))


@dataclass
class HarshEvent:
    """One harsh brake or acceleration."""

    number: int
    kind: str  # HARSH_BRAKE or HARSH_ACCELERATION
    start_s: float
    end_s: float | None = None
    peak_g: float = 0.0  # the strongest slope, as a positive number of g
    speed_start_kmh: float = 0.0  # the speed when the event started
    speed_end_kmh: float = 0.0  # ... and when it ended
    peak_s: float = 0.0  # when the peak was

    def line(self) -> str:
        """One line for the terminal and the report."""
        what = "harsh brake" if self.kind == HARSH_BRAKE else "harsh acceleration"
        return (
            f"{what} {self.peak_g:.2f} g, {self.speed_start_kmh:.0f} -> "
            f"{self.speed_end_kmh:.0f} km/h (recorded only)"
        )

    def record(self, journey_start: datetime | None = None) -> dict[str, object]:
        """The event as JSON-friendly values - the same keys as driveN_events.jsonl, plus
        the measurements, so the portal can read both files the same way later."""
        end = self.end_s
        record: dict[str, object] = {
            "number": self.number,
            "condition": self.kind,
            "severity": "info",
            "first_severity": "info",
            "start_s": round(self.start_s, 3),
            "end_s": None if end is None else round(end, 3),
            "duration_s": None if end is None else round(end - self.start_s, 3),
            "speed_kmh": round(self.speed_start_kmh),
            "alerts": [],
            "escalated": False,
            "notes": [],
            "source": "obd_speed",
            "peak_g": round(self.peak_g, 3),
            "peak_s": round(self.peak_s, 3),
            "speed_end_kmh": round(self.speed_end_kmh),
        }
        if journey_start is not None:
            start = journey_start + timedelta(seconds=self.start_s)
            record["start_time"] = start.isoformat(timespec="milliseconds")
        return record


def slope_g(readings: list[tuple[float, float]]) -> float:
    """The slope of the least-squares line through (time s, speed km/h) readings, in g.

    slope = sum((t - mean t) * (v - mean v)) / sum((t - mean t)^2)   (km/h per second)
    """
    n = len(readings)
    mean_t = sum(t for t, _ in readings) / n
    mean_v = sum(v for _, v in readings) / n
    spread = sum((t - mean_t) ** 2 for t, _ in readings)
    if spread <= 0:
        return 0.0
    kmh_per_s = sum((t - mean_t) * (v - mean_v) for t, v in readings) / spread
    return kmh_per_s / 3.6 / G  # km/h per s -> m/s2 -> g


class HarshDetector:
    """Feed it the speed samples as they come; it finds harsh brakes and accelerations.

    update(t, sample) takes driver_monitor's VehicleSample: a reading is new when its time
    (t - age_s) is new. Several frames see the same reading - it is used once.
    """

    def __init__(self, settings: HarshSettings | None = None) -> None:
        self.settings = settings or HarshSettings()
        self._readings: deque[tuple[float, float]] = deque()
        self._last_time: float | None = None
        self._over: dict[str, float | None] = {HARSH_BRAKE: None, HARSH_ACCEL: None}
        self._open: HarshEvent | None = None
        self._calm: dict[str, tuple[float, float] | None] = {HARSH_BRAKE: None, HARSH_ACCEL: None}
        self.events: list[HarshEvent] = []
        self.bad_readings = 0
        self.readings = 0
        self.strongest_brake_g = 0.0  # for the report: the strongest seen, event or not
        self.strongest_accel_g = 0.0

    # --- input ----------------------------------------------------------------------------

    def update(self, t: float, sample: VehicleSample) -> list[str]:
        """One frame's speed sample. Returns a line for each event that started or ended."""
        if sample.status != VehicleStatus.LIVE or sample.speed_kmh is None:
            if self._last_time is not None and t - self._last_time > self.settings.gap_s:
                return self._reset(t)
            return []
        reading_t = t - (sample.age_s or 0.0)
        if self._last_time is not None and reading_t <= self._last_time + 1e-6:
            return []  # the same reading as before
        return self.reading(reading_t, float(sample.speed_kmh))

    def reading(self, t: float, kmh: float) -> list[str]:
        """One new speed reading at time t (also used by the replay tool)."""
        s = self.settings
        lines: list[str] = []
        if self._last_time is not None and t - self._last_time > s.gap_s:
            lines += self._reset(self._last_time)
        if self._readings and self._jump_g(t, kmh) > s.max_plausible_g:
            self.bad_readings += 1  # a garbled answer: skip it, keep the others
            return lines
        self._readings.append((t, kmh))
        self._last_time = t
        self.readings += 1
        while self._readings and self._readings[0][0] < t - s.window_s - 1e-9:
            self._readings.popleft()
        window = list(self._readings)
        if len(window) < s.min_readings or window[-1][0] - window[0][0] < s.min_span_s:
            return lines
        a = slope_g(window)
        self.strongest_brake_g = max(self.strongest_brake_g, -a)
        self.strongest_accel_g = max(self.strongest_accel_g, a)
        return lines + self._judge(t, a, window)

    # --- the rules ------------------------------------------------------------------------

    def _jump_g(self, t: float, kmh: float) -> float:
        last_t, last_kmh = self._readings[-1]
        dt = max(t - last_t, 0.2)  # two readings very close together: judge over 0.2 s
        return abs(kmh - last_kmh) / 3.6 / dt / G

    def _judge(self, t: float, a: float, window: list[tuple[float, float]]) -> list[str]:
        s = self.settings
        open_event = self._open
        if open_event is not None:
            sign = -1.0 if open_event.kind == HARSH_BRAKE else 1.0
            limit = s.brake_g if open_event.kind == HARSH_BRAKE else s.accel_g
            strength = sign * a
            if strength > open_event.peak_g:
                open_event.peak_g, open_event.peak_s = strength, t
            if strength < limit * s.end_ratio:
                return self._close(t, window[-1][1])
            return []
        for kind, strength, limit in (
            (HARSH_BRAKE, -a, s.brake_g),
            (HARSH_ACCEL, a, s.accel_g),
        ):
            if strength < s.calm_g or self._calm[kind] is None:
                # the latest calm moment: its window's top speed (brake) or lowest (start)
                pick = max if kind == HARSH_BRAKE else min
                self._calm[kind] = (t, pick(v for _, v in window))
            since = self._over[kind]
            if strength < limit:
                self._over[kind] = None
                continue
            if since is None:
                since = self._over[kind] = t
            if kind == HARSH_BRAKE and window[0][1] < s.brake_min_speed_kmh:
                continue  # slowing from walking pace is not a harsh brake
            if t - since >= s.hold_s - 1e-9:
                event = HarshEvent(len(self.events) + 1, kind, since, None, strength)
                event.peak_s = t
                calm = self._calm[kind]
                event.speed_start_kmh = calm[1] if calm is not None else self._speed_at(since)
                self._open = event
                self.events.append(event)
                self._over = {HARSH_BRAKE: None, HARSH_ACCEL: None}
                self._calm = {HARSH_BRAKE: None, HARSH_ACCEL: None}
                return [f"{event.kind} started ({strength:.2f} g, recorded only)"]
        return []

    def _speed_at(self, t: float) -> float:
        """The reading at or just before t (the window still holds it)."""
        best = self._readings[0][1]
        for rt, v in self._readings:
            if rt <= t + 1e-9:
                best = v
        return best

    def _close(self, t: float, kmh: float) -> list[str]:
        event = self._open
        if event is None:
            return []
        event.end_s, event.speed_end_kmh = t, kmh
        self._open = None
        return [event.line()]

    def _reset(self, t: float) -> list[str]:
        lines = []
        if self._open is not None:
            last = self._readings[-1][1] if self._readings else 0.0
            lines = self._close(t, last)
        self._readings.clear()
        self._last_time = None
        self._over = {HARSH_BRAKE: None, HARSH_ACCEL: None}
        self._calm = {HARSH_BRAKE: None, HARSH_ACCEL: None}
        return lines

    def finish(self, t: float) -> list[str]:
        """The drive ends: an event still open ends now."""
        return self._reset(t)

    # --- output ---------------------------------------------------------------------------

    def count(self, kind: str) -> int:
        return sum(1 for e in self.events if e.kind == kind)

    def summary(self) -> str:
        """The report row."""
        if self.readings == 0:
            return "no speed readings - needs the OBD adapter"
        brakes, accels = self.count(HARSH_BRAKE), self.count(HARSH_ACCEL)
        text = (
            f"{brakes} harsh brake{'' if brakes == 1 else 's'}, {accels} harsh "
            f"acceleration{'' if accels == 1 else 's'} (limits {self.settings.brake_g:.2f} / "
            f"{self.settings.accel_g:.2f} g; strongest {self.strongest_brake_g:.2f} / "
            f"{self.strongest_accel_g:.2f} g); recorded only"
        )
        if self.bad_readings:
            text += f"; {self.bad_readings} bad speed reading(s) ignored"
        return text


def write_road_events(
    path: Path, events: list[HarshEvent], journey_start: datetime | None = None
) -> None:
    """driveN_road_events.jsonl: one JSON line per event (power-cut safe)."""

    def write(file: IO[str]) -> None:
        for event in events:
            file.write(json.dumps(event.record(journey_start)) + "\n")

    write_safely(path, write)


@dataclass
class SpeedTrace:
    """Speed readings rebuilt from a signals CSV (for the replay tool and the tests).

    The CSV has one row per camera picture with the speed known at that moment, not the
    time of each OBD answer. A change of value is certainly a new answer; an answer with
    the same value is invisible. That is close enough: the line is fitted through the
    changes, and a steady speed has no slope anyway.
    """

    times: list[float] = field(default_factory=list)
    speeds: list[float] = field(default_factory=list)
    gaps: list[float] = field(default_factory=list)  # where the speed was lost (for resets)


def read_speed_trace(path: Path) -> SpeedTrace:
    import csv

    trace = SpeedTrace()
    last: float | None = None
    lost = True
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            value = row.get("speed_kmh") or ""
            if row.get("vehicle") != "LIVE" or not value:
                if not lost:
                    trace.gaps.append(float(row["t"]))
                lost, last = True, None
                continue
            kmh = float(value)
            if lost or kmh != last:
                trace.times.append(float(row["t"]))
                trace.speeds.append(kmh)
            lost, last = False, kmh
    return trace


def replay(trace: SpeedTrace, settings: HarshSettings | None = None) -> HarshDetector:
    """Run a recorded speed trace through a new detector."""
    detector = HarshDetector(settings)
    gaps = iter(sorted(trace.gaps))
    next_gap = next(gaps, math.inf)
    for t, kmh in zip(trace.times, trace.speeds, strict=True):
        while next_gap < t:
            detector.finish(next_gap)
            next_gap = next(gaps, math.inf)
        detector.reading(t, kmh)
    detector.finish(trace.times[-1] if trace.times else 0.0)
    return detector
