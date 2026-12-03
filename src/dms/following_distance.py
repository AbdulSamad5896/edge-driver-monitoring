"""Following distance: how many SECONDS behind the car in front you drive (update 0.9.9).

Distance alone says little - 20 m is fine at 30 km/h and dangerous at 100. What matters is
the time gap (the "headway"): how long until you reach the spot where the car in front
is now.

    time gap (s) = distance to the car in front (m) / your speed (m/s)

    25 m at 90 km/h (25 m/s)  ->  1.0 s

Samsara's default rule (kb.samsara.com, Following Distance Detection): an event when the
vehicle drives faster than 35 mph (56 km/h) with a following distance under 1.0 s, and it
continues for at least 15 seconds. We start with exactly that (FollowingSettings).

The parts, picture by picture of the road camera:

    vehicles in the picture --(road_geometry)--> the lead car (in our lane, nearest)
        --(LeadTracker)--> its distance, smoothed over 0.5 s, and the same car kept
        --(FollowingRule, with the OBD speed)--> time gap -> events

The horizon. The distance from the ground line (D = f x H / (row of the wheels - horizon
row)) needs the horizon row. Until the tape test measures it, HorizonEstimator measures it
FROM THE TRAFFIC: a car of normal width (1.8 m) whose box is w pixels wide stands where
the road is H x w / 1.8 pixels below the horizon (H = camera height). Every car near the
middle gives one guess; the median of hundreds is the horizon. In drive 40 it gives row
476 of 720 (the middle is 360): your road camera points about 12 degrees up.

Every following-distance event sounds since 0.9.9 part 4 (your choice, 2026-12-01): the
warning tone and "Too close. Keep your distance." once, when the event starts (road_alerts.py).
It is still not in the safety score. Before that it was recorded only.
"""

from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass, field

from dms.road_geometry import (
    TYPICAL_CAR_WIDTH_M,
    VEHICLE_LABELS,
    RoadCalibration,
    is_own_bonnet,
)

FOLLOWING_DISTANCE = "FOLLOWING_DISTANCE"
WIDE_VEHICLES = frozenset({"bus", "truck"})  # about 2.5 m wide, not 1.8
WIDE_VEHICLE_WIDTH_M = 2.5
FUSED_CAR_WIDTH_M = 1.85  # part 6: the average car/SUV/pickup (the 1.8 m guess was a minimum)
FUSE_RATIO = 1.25  # ground and width distances this close: both are trusted


@dataclass(frozen=True)
class FollowingSettings:
    """When a short time gap becomes an event (Samsara's defaults, see above)."""

    min_speed_kmh: float = 56.0  # faster than 35 mph
    max_gap_s: float = 1.0  # a time gap under this is too close ...
    min_duration_s: float = 15.0  # ... for this long = an event
    end_gap_s: float = 1.2  # an event ends when the gap is back over this ...
    end_after_s: float = 2.0  # ... for this long (or the speed drops, or the car is gone)
    speed_margin_kmh: float = 5.0  # an open event stays on down to min_speed - this
    lost_after_s: float = 1.0  # the lead car not seen this long: gap unknown
    smooth_s: float = 0.5  # the lead's distance: median over this long

    def __post_init__(self) -> None:
        problems = []
        if self.min_speed_kmh <= 0 or self.max_gap_s <= 0 or self.min_duration_s <= 0:
            problems.append("min_speed_kmh, max_gap_s and min_duration_s must be positive")
        if self.end_gap_s < self.max_gap_s:
            problems.append("end_gap_s must be at least max_gap_s")
        if self.end_after_s <= 0 or self.lost_after_s <= 0 or self.smooth_s < 0:
            problems.append("end_after_s and lost_after_s must be positive, smooth_s >= 0")
        if problems:
            raise ValueError("following distance settings: " + "; ".join(problems))


# ---------------------------------------------------------------------------------------
# The horizon, measured from the traffic
# ---------------------------------------------------------------------------------------


class HorizonEstimator:
    """The horizon row from the cars the road camera sees (see the top of this file)."""

    def __init__(self, calibration: RoadCalibration, keep: int = 2000, min_cars: int = 50) -> None:
        self.calibration = calibration
        self.keep, self.min_cars = keep, min_cars
        self.guesses: deque[float] = deque(maxlen=keep)

    def add(self, label: str, box: tuple[float, float, float, float]) -> None:
        c = self.calibration
        if label != "car" or c.camera_height_m is None or is_own_bonnet(box, c.width, c.height):
            return  # only cars (trucks and buses vary too much in width); not our bonnet
        x1, _, x2, y2 = box
        width = x2 - x1
        middle = abs((x1 + x2) / 2 - c.center_x) <= 0.2 * c.width
        if width < 30 or not middle or y2 >= c.height - 5:
            return  # too small to measure, at the side (lens edges), or cut off below
        self.guesses.append(y2 - c.camera_height_m * width / TYPICAL_CAR_WIDTH_M)

    @property
    def ready(self) -> bool:
        return len(self.guesses) >= self.min_cars

    def horizon(self) -> float | None:
        return statistics.median(self.guesses) if self.ready else None

    def tilt_deg(self) -> float | None:
        """How far the camera points up (+) or down (-) from level, in degrees."""
        h = self.horizon()
        if h is None:
            return None
        return math.degrees(
            math.atan((h - self.calibration.height / 2) / self.calibration.focal_px)
        )


# ---------------------------------------------------------------------------------------
# The lead car and its distance
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Vehicle:
    """One detected vehicle (from the live road part or a road_objects CSV)."""

    label: str
    score: float
    box: tuple[float, float, float, float]


def vehicle_distance(v: Vehicle, calibration: RoadCalibration) -> float | None:
    """Metres to the vehicle: from the ground line, checked against the box width.

    The ground line does not depend on how wide the car really is - nor on its lights:
    in drive 40 (night) the boxes of cars 60-90 m ahead were as wide as a car at 25 m,
    because the glow of the tail lights is part of the box. The width is only used alone
    when the wheels are not below the horizon (no camera height, or a box cut off oddly).

    Part 6: two measurements are better than one. When the width (a car ~1.85 m, a bus or
    truck ~2.5 m) agrees with the ground line within 25 %, the distance is their geometric
    mean: the ground line wobbles when the car pitches over bumps (1 px of horizon = 4 %
    at 25 m), the width does not; the width is off for an unusually wide or narrow car,
    the ground line is not. When they disagree by more (the night glow, a box cut off),
    the ground line alone (with the horizon road_autocal.py keeps right)."""
    real_width = WIDE_VEHICLE_WIDTH_M if v.label in WIDE_VEHICLES else FUSED_CAR_WIDTH_M
    by_width = calibration.width_distance(v.box[2] - v.box[0], real_width)
    by_ground = calibration.ground_distance(v.box[3])
    if by_ground is None:
        if v.label not in WIDE_VEHICLES:
            return calibration.width_distance(v.box[2] - v.box[0], TYPICAL_CAR_WIDTH_M)
        return by_width
    if by_ground < 0.5 * by_width and v.box[3] >= calibration.height - 3:
        # part 6: a box cut by the picture's bottom edge, much too narrow for a car that
        # close - a reflection on our bonnet (send40 drive112 649 s and 667 s: "a car 2.8 m
        # ahead", 61-102 px wide; a real car at 2.8 m is ~350 px wide). Not a vehicle.
        return None
    if 1 / FUSE_RATIO <= by_ground / by_width <= FUSE_RATIO:
        return math.sqrt(by_ground * by_width)
    return by_ground


def in_our_lane(v: Vehicle, distance_m: float, calibration: RoadCalibration) -> bool:
    """Is the vehicle's bottom centre within 1.6 m of the line straight ahead?"""
    x = (v.box[0] + v.box[2]) / 2
    lateral_m = (x - calibration.center_x) * distance_m / calibration.focal_px
    return abs(lateral_m) <= 1.6


def box_overlap(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Intersection over union of two boxes: 1 = the same box, 0 = apart."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class LeadState:
    distance_m: float  # smoothed
    box: tuple[float, float, float, float]
    label: str
    since_s: float  # when we started following THIS car


class LeadTracker:
    """Picture after picture: the car in front, its smoothed distance, and whether it is
    still the same car (a new car cutting in starts a new smoothing window)."""

    def __init__(
        self, calibration: RoadCalibration, settings: FollowingSettings | None = None
    ) -> None:
        self.calibration = calibration
        self.settings = settings or FollowingSettings()
        self._recent: deque[tuple[float, float]] = deque()
        self._box: tuple[float, float, float, float] | None = None
        self._label = ""
        self._since = 0.0
        self._last_seen: float | None = None
        self.pictures = 0
        self.with_lead = 0

    def update(self, t: float, vehicles: list[Vehicle]) -> LeadState | None:
        """One road picture. Returns the lead (smoothed) or None if there is none now."""
        self.pictures += 1
        best: tuple[float, Vehicle] | None = None
        c = self.calibration
        for v in vehicles:
            if v.label not in VEHICLE_LABELS or is_own_bonnet(v.box, c.width, c.height):
                continue  # 0.9.9: our own bonnet is never the car in front
            d = vehicle_distance(v, self.calibration)
            if d is None or not in_our_lane(v, d, self.calibration):
                continue
            if best is None or d < best[0]:
                best = (d, v)
        if best is None:
            if self._last_seen is not None and t - self._last_seen > self.settings.lost_after_s:
                self._recent.clear()
                self._box = None
            return None
        d, v = best
        same = (
            self._box is not None
            and self._last_seen is not None
            and t - self._last_seen <= self.settings.lost_after_s
            and (box_overlap(self._box, v.box) >= 0.2 or abs(d - self._median()) <= 0.2 * d)
        )
        if not same:
            self._recent.clear()
            self._since = t
            self._label = v.label
        self._box, self._last_seen = v.box, t
        self._recent.append((t, d))
        while self._recent and self._recent[0][0] < t - self.settings.smooth_s - 1e-9:
            self._recent.popleft()
        self.with_lead += 1
        return LeadState(self._median(), v.box, self._label, self._since)

    def _median(self) -> float:
        return statistics.median(d for _, d in self._recent) if self._recent else math.inf


# ---------------------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------------------


@dataclass
class FollowingEvent:
    number: int
    start_s: float
    end_s: float | None = None
    min_gap_s: float = math.inf
    gaps: list[float] = field(default_factory=list)
    speeds: list[float] = field(default_factory=list)
    min_distance_m: float = math.inf
    kind: str = FOLLOWING_DISTANCE  # 0.9.9 part 4: for the road book and the sound
    severity: str = "warning"  # it sounds (0.9.9 part 4; was recorded only)

    @property
    def mean_gap_s(self) -> float:
        return sum(self.gaps) / len(self.gaps) if self.gaps else math.nan

    def line(self) -> str:
        speed = sum(self.speeds) / len(self.speeds) if self.speeds else 0.0
        length = "" if self.end_s is None else f" for {self.end_s - self.start_s:.0f} s"
        return (
            f"following too close{length}: gap {self.mean_gap_s:.2f} s on average, "
            f"{self.min_gap_s:.2f} s at least, {self.min_distance_m:.0f} m, {speed:.0f} km/h"
        )

    def record(self) -> dict[str, object]:
        """The same keys as driveN_events.jsonl, plus the measurements."""
        end = self.end_s
        return {
            "number": self.number,
            "condition": FOLLOWING_DISTANCE,
            "severity": self.severity,  # 0.9.9 part 4: it sounds (was "info")
            "first_severity": self.severity,
            "start_s": round(self.start_s, 3),
            "end_s": None if end is None else round(end, 3),
            "duration_s": None if end is None else round(end - self.start_s, 3),
            "speed_kmh": round(sum(self.speeds) / len(self.speeds)) if self.speeds else None,
            "alerts": ["sound"],
            "escalated": False,
            "notes": [],
            "source": "road_camera",
            "mean_gap_s": round(self.mean_gap_s, 2),
            "min_gap_s": round(self.min_gap_s, 2),
            "min_distance_m": round(self.min_distance_m, 1),
        }


class FollowingRule:
    """Time gap + speed -> following-distance events (see FollowingSettings)."""

    def __init__(self, settings: FollowingSettings | None = None) -> None:
        self.settings = settings or FollowingSettings()
        self.events: list[FollowingEvent] = []
        self._close_since: float | None = None
        self._last_close: float | None = None
        self._open: FollowingEvent | None = None
        self._release_since: float | None = None
        self.seconds_fast = 0.0  # time above the speed limit of the rule ...
        self.seconds_fast_with_lead = 0.0  # ... with a car in front measured
        self.seconds_close = 0.0  # ... with a gap under max_gap_s
        self._last_t: float | None = None

    def update(self, t: float, distance_m: float | None, speed_kmh: float | None) -> list[str]:
        s = self.settings
        dt = 0.0 if self._last_t is None else min(t - self._last_t, 1.0)
        self._last_t = t
        gap = None
        if distance_m is not None and speed_kmh is not None and speed_kmh > 1.0:
            gap = distance_m / (speed_kmh / 3.6)
        fast = speed_kmh is not None and speed_kmh >= s.min_speed_kmh
        close = fast and gap is not None and gap < s.max_gap_s
        if fast:
            self.seconds_fast += dt
            if gap is not None:
                self.seconds_fast_with_lead += dt
            if close:
                self.seconds_close += dt
        if self._open is not None:
            return self._while_open(t, gap, distance_m, speed_kmh)
        if close:
            if self._close_since is None or (
                self._last_close is not None and t - self._last_close > s.lost_after_s
            ):
                self._close_since = t
            self._last_close = t
            if t - self._close_since >= s.min_duration_s - 1e-9:
                event = FollowingEvent(len(self.events) + 1, self._close_since)
                self.events.append(event)
                self._open = event
                self._release_since = None
                self._add(event, gap, distance_m, speed_kmh)
                return [f"{FOLLOWING_DISTANCE} started ({gap:.2f} s gap)"]
        elif gap is not None or not fast:
            self._close_since = None  # measured and not close, or slow: start again
        elif self._last_close is not None and t - self._last_close > s.lost_after_s:
            self._close_since = None  # the car in front not seen for too long
        return []

    def _add(self, e: FollowingEvent, gap: float | None, d: float | None, v: float | None) -> None:
        if gap is not None:
            e.gaps.append(gap)
            e.min_gap_s = min(e.min_gap_s, gap)
        if d is not None:
            e.min_distance_m = min(e.min_distance_m, d)
        if v is not None:
            e.speeds.append(v)

    def _while_open(
        self, t: float, gap: float | None, d: float | None, v: float | None
    ) -> list[str]:
        s, e = self.settings, self._open
        assert e is not None
        slow = v is None or v < s.min_speed_kmh - s.speed_margin_kmh
        released = slow or gap is None or gap >= s.end_gap_s
        if not released:
            self._add(e, gap, d, v)
            self._release_since = None
            return []
        if self._release_since is None:
            self._release_since = t
        if t - self._release_since >= s.end_after_s - 1e-9:
            return self._close(self._release_since)
        return []

    def _close(self, t: float) -> list[str]:
        e = self._open
        if e is None:
            return []
        e.end_s = t
        self._open = None
        self._close_since = self._last_close = self._release_since = None
        return [e.line()]

    def finish(self, t: float) -> list[str]:
        return self._close(t)

    def summary(self) -> str:
        if self.seconds_fast <= 0:
            return f"never above {self.settings.min_speed_kmh:.0f} km/h - nothing to judge"
        seen = 100 * self.seconds_fast_with_lead / self.seconds_fast
        n = len(self.events)
        return (
            f"{n} event{'' if n == 1 else 's'} (gap under {self.settings.max_gap_s:g} s for "
            f"{self.settings.min_duration_s:g} s above {self.settings.min_speed_kmh:.0f} km/h); "
            f"above that speed {self.seconds_fast:.0f} s, a car in front measured "
            f"{seen:.0f} % of it, too close {self.seconds_close:.0f} s; sounds"
        )
