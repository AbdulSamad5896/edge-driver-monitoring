"""Stop signs and rolling stops (0.9.9 part 3): the road model sees a stop sign ahead, the
OBD speed tells whether the car came to a stop before it.

    road run (3-5 a second)   "stop sign" boxes -> SignLook (score, box, colour)
    every driver picture      the OBD speed -> how far the car has gone since each look
    a sign is CONFIRMED       2 looks within 3 s, each: score >= 0.35, on the right half
                              of the road picture, red (not an orange work-zone sign), and
                              the car slower than 60 km/h when it first sees it
    the sign is PASSED        the car has gone the sign's distance + 25 m since the closest
                              look (distance from the sign's size: a stop sign is 75 cm) -
                              or + 5 m when it is already clear: stopped, or speeding up
                              again (8 km/h above the lowest)
    then the verdict          lowest speed since the first look <= 5 km/h -> a full stop
                              (counted, nothing else); above -> ROLLING_STOP (R1, R2 ...)

Measured on your drives before this was written (cloud, ONNX stand-in of the road model on
the live crop; the road video of drive42 checked picture by picture):

    drive42  7 groups of looks. 2 real stop signs for our road: one where you stopped in
             the queue 14 m before it (0 km/h) and then went through at 7-10 km/h (a full
             stop: no event), and one you went through at 7 km/h at the lowest (a real
             rolling stop). The other 5 were not stop signs for us: orange work-zone signs
             (2 in town, 2 on the highway at 77-84 km/h) and a worker's STOP paddle.
             The colour test (red, not orange; colourful enough) and the 60 km/h limit
             remove all 5; the 2 real signs pass every test.
    drives 44, 45, 95  no road video here: the boxes and speeds only (see stop_replay).

Why each number (all in StopSettings):
    score 0.35, 2 looks    single weak looks were mostly far work-zone signs (3 looks until
                           part 5: too many at night - drive106)
    right half             signs on the left were for other roads (drive42 320 s: orange)
    60 km/h                the 2 highway "stop signs" were orange work-zone signs at 77-84;
                           nobody approaches a stop sign at 60+ km/h in town
    red: median hue -8..8  real signs -2..6 (OpenCV hue, 0-180, red wraps at 180); the
    and >= 30 % colourful  orange signs 18 (town) - but 5-7 on the highway at sunset, which
                           is why the speed limit is needed too; far hazy boxes 0-3 %
    5 km/h                 the OBD reads whole km/h and 0-3 at a real stop; your rolling
                           stop went no lower than 7
    75 cm                  the standard stop sign; the distance is rough, and the sign
                           leaves the crop 10-15 m before it
    + 25 m                 on your drives the lowest speed came 15-30 m after the last
                           look's distance: drivers slow down most while entering the
                           crossing, past the sign; drive45 828 s reached 0 km/h 30 m on

The sign leaves the road model's picture (the 640x640 crop) on the right before the car
reaches it, so the verdict cannot wait to "see" the sign go by: the distance comes from the
last good look and the OBD speed adds up how far the car has gone since.

Nothing here touches the driver alarms. A ROLLING_STOP is a road event with a sound (your
choice, 2026-11-30): a tone and "Stop sign. Come to a full stop." (road_alerts.py), a driver
clip + a road clip, and a line in driveN_road_events.jsonl. It is not in the safety score.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

ROLLING_STOP = "ROLLING_STOP"
STOP_SIGN = "stop sign"


@dataclass(frozen=True)
class StopSettings:
    min_score: float = 0.35  # a look counts from this score ...
    # ... and a sign is confirmed after this many looks (2 since part 5, was 3: at night the
    # road model saw a sign only twice at 3.6 looks a second - drive106 235 s, a missed
    # rolling stop; drive42's video check still right with 2) ...
    min_looks: int = 2
    look_gap_s: float = 3.0  # ... less than this apart (a longer gap: a new sign) ...
    confirm_score: float = 0.5  # ... at least one of them this sure - OR (part 6) at least
    # red_looks of them measured RED (send40, drive110 95 s: seen twice at ~30 m, 0.47 and
    # 0.36, both red, you drove through at 30 km/h - never confirmed, no warning)
    red_looks: int = 2
    # part 6b: ... each from 0.30 (send41, drive117 1934 s at night: a real stop sign seen
    # 0.34 / 0.43 / 0.29, all red - one short of two 0.35 looks, missed)
    red_score: float = 0.30
    # part 6: the road model reports stop signs from 0.25 (other objects still from 0.30);
    # a look from 0.25 to min_score counts only when it is measured red - it keeps the sign
    # followed (and its distance) but never confirms one by itself
    faint_score: float = 0.25
    max_approach_kmh: float = 60.0  # seen faster than this: not a stop sign for us
    stopped_kmh: float = 5.0  # the lowest speed at or below this = a full stop
    sign_width_m: float = 0.75  # a standard stop sign (the distance from its size)
    pass_margin_m: float = 5.0  # near the sign: its distance + this - a verdict here only
    #                            when it is already clear (stopped, or speeding up again)
    far_margin_m: float = 25.0  # past the sign and into the crossing: the verdict
    speeding_up_kmh: float = 8.0  # this much above the lowest speed = driving away
    max_wait_s: float = 20.0  # never wait longer than this after the last look
    min_colourful: float = 0.30  # share of the box's pixels that are colourful ...
    max_hue: float = 8.0  # ... with a median hue within +-8 of red (OpenCV hue 0-180)
    cooldown_s: float = 3.0  # after a verdict: looks this soon belong to the same sign


@dataclass(frozen=True)
class SignColour:
    """How red the sign's box is: share of colourful pixels and their median hue (-90..90,
    0 = red; OpenCV hue 0-180 with 150-180 folded to -30..0)."""

    colourful: float
    hue: float

    def is_red(self, s: StopSettings) -> bool:
        return self.colourful >= s.min_colourful and abs(self.hue) <= s.max_hue


def sign_colour(image_bgr: np.ndarray, box: tuple[float, float, float, float]) -> SignColour:
    """The colour inside one box of a BGR picture (the box in that picture's pixels)."""
    import cv2

    h, w = image_bgr.shape[:2]
    x1, y1 = max(int(math.floor(box[0])), 0), max(int(math.floor(box[1])), 0)
    x2, y2 = min(int(math.ceil(box[2])), w), min(int(math.ceil(box[3])), h)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return SignColour(0.0, 99.0)
    hsv = cv2.cvtColor(np.ascontiguousarray(image_bgr[y1:y2, x1:x2]), cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    colourful = (sat >= 90) & (val >= 50)
    count = int(colourful.sum())
    if count == 0:
        return SignColour(0.0, 99.0)
    hues = hue[colourful].astype(np.float32)
    hues = np.where(hues >= 150, hues - 180, hues)
    return SignColour(count / colourful.size, float(np.median(hues)))


@dataclass(frozen=True)
class SignLook:
    t: float
    score: float
    box: tuple[float, float, float, float]  # full road picture (1280x720)
    colour: SignColour | None = None  # None = not measured (replays of old drives)
    cut: bool = False  # the box touches the crop's edge: too narrow for a distance


def sign_distance(look: SignLook, focal_px: float, s: StopSettings) -> float | None:
    width = look.box[2] - look.box[0]
    if look.cut or width < 4:
        return None
    return focal_px * s.sign_width_m / width


def why_not(look: SignLook, center_x: float, s: StopSettings) -> str | None:
    """Why this look does not count (None = it counts)."""
    if look.score < s.faint_score:
        return "weak"
    if look.score < s.min_score and (look.colour is None or not look.colour.is_red(s)):
        return "weak"
    if (look.box[0] + look.box[2]) / 2 < center_x:
        return "left side"
    if look.colour is not None and not look.colour.is_red(s):
        return "not red"
    return None


@dataclass
class StopEvent:
    """One stop sign passed without a full stop (kind ROLLING_STOP)."""

    number: int
    start_s: float  # the first look at the sign
    end_s: float  # the verdict (the sign passed)
    min_speed_kmh: float
    approach_kmh: float
    sign_distance_m: float | None
    looks: int
    max_score: float
    kind: str = ROLLING_STOP
    severity: str = "warning"

    def line(self) -> str:
        far = "" if self.sign_distance_m is None else f", sign ~{self.sign_distance_m:.0f} m"
        return (
            f"{ROLLING_STOP}: no full stop at the stop sign - lowest {self.min_speed_kmh:.0f} "
            f"km/h (from {self.approach_kmh:.0f}{far}, {self.looks} looks, best score "
            f"{self.max_score:.2f})"
        )

    def record(self) -> dict[str, object]:
        """The same keys as driveN_events.jsonl, plus the measurements."""
        return {
            "number": self.number,
            "condition": ROLLING_STOP,
            "severity": self.severity,
            "first_severity": self.severity,
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
            "duration_s": round(self.end_s - self.start_s, 3),
            "speed_kmh": round(self.min_speed_kmh),
            "alerts": ["sound"],
            "escalated": False,
            "notes": [],
            "source": "road_camera",
            "min_speed_kmh": round(self.min_speed_kmh, 1),
            "approach_kmh": round(self.approach_kmh, 1),
            "sign_distance_m": None
            if self.sign_distance_m is None
            else round(self.sign_distance_m, 1),
            "looks": self.looks,
            "max_score": round(self.max_score, 2),
        }


@dataclass
class _Sign:
    """A stop sign being approached."""

    first_t: float
    last_t: float
    looks: list[SignLook] = field(default_factory=list)
    confirmed: bool = False
    approach_kmh: float | None = None
    distance_m: float | None = None  # from the closest uncut look ...
    distance_t: float | None = None  # ... taken at this time
    gone_m: float = 0.0  # since distance_t
    min_speed: float = math.inf  # since the first look
    no_speed: bool = False  # without the OBD speed for over 1 s while passing: no verdict
    missing_s: float = 0.0  # part 6: how long the speed was missing (a blink is fine - the
    #                         OBD link connecting at the start of drive101 made "not judged")


class StopRule:
    """Stop-sign looks + the OBD speed -> full stops and ROLLING_STOP events."""

    def __init__(
        self, focal_px: float, center_x: float, settings: StopSettings | None = None
    ) -> None:
        self.s = settings or StopSettings()
        self.focal_px = focal_px
        self.center_x = center_x
        self.events: list[StopEvent] = []
        self.full_stops = 0
        self.not_judged = 0  # no OBD speed while passing
        self.ignored: dict[str, int] = {}  # looks that did not count, by reason
        self.too_fast = 0  # confirmed-looking signs seen above max_approach_kmh
        self._sign: _Sign | None = None
        self._last_t: float | None = None
        self._last_speed: float | None = None
        self._cool_until = -math.inf
        # part 6: red signs seen but never confirmed (time, looks, best score) - LiveRoad
        # saves a road clip of each to check (STOP_CHECK)
        self.unconfirmed: list[tuple[float, int, float]] = []

    # --- the inputs ----------------------------------------------------------------------
    def look(self, t: float, looks: list[SignLook], speed_kmh: float | None) -> list[str]:
        """One road run's stop-sign looks (maybe none) at road time t."""
        lines = self.speed(t, speed_kmh)
        good = []
        for look in looks:
            why = why_not(look, self.center_x, self.s)
            if why is None:
                good.append(look)
            else:
                self.ignored[why] = self.ignored.get(why, 0) + 1
        if not good:
            return lines
        if t < self._cool_until:
            return lines  # the sign just judged, still in view
        best = max(good, key=lambda x: x.score)
        sign = self._sign
        if sign is not None and not sign.confirmed and t - sign.last_t > self.s.look_gap_s:
            self._forget(sign)
            sign = self._sign = None  # a single look long ago: forget it
        if sign is None:
            sign = self._sign = _Sign(t, t)
            sign.min_speed = math.inf if speed_kmh is None else speed_kmh
        sign.looks.append(best)
        sign.last_t = t
        distance = sign_distance(best, self.focal_px, self.s)
        if distance is not None and (sign.distance_m is None or distance < sign.distance_m):
            sign.distance_m, sign.distance_t, sign.gone_m = distance, t, 0.0
        strong_red = sum(
            x.score >= self.s.red_score and x.colour is not None and x.colour.is_red(self.s)
            for x in sign.looks
        )
        confirm = (
            max(x.score for x in sign.looks) >= self.s.confirm_score
            or strong_red >= self.s.red_looks
        )
        if not sign.confirmed and len(sign.looks) >= self.s.min_looks and confirm:
            approach = speed_kmh if speed_kmh is not None else self._last_speed
            if approach is not None and approach > self.s.max_approach_kmh:
                self.too_fast += 1
                self._sign = None
                self._cool_until = t + self.s.look_gap_s
                return lines
            sign.confirmed = True
            sign.approach_kmh = approach
            far = "" if sign.distance_m is None else f" ~{sign.distance_m:.0f} m ahead"
            lines.append(f"stop sign ahead{far} ({approach or 0:.0f} km/h)")
        return lines

    def speed(self, t: float, speed_kmh: float | None) -> list[str]:
        """The OBD speed at time t (every driver picture): distance gone, lowest speed."""
        dt = 0.0 if self._last_t is None else max(0.0, min(t - self._last_t, 1.0))
        if self._last_t is not None and t <= self._last_t:
            return []
        previous = self._last_speed
        self._last_t, self._last_speed = t, speed_kmh
        sign = self._sign
        if sign is None:
            return []
        if speed_kmh is None:
            if sign.confirmed:  # lost while passing the sign
                sign.missing_s += dt
                sign.no_speed = sign.no_speed or sign.missing_s > 1.0
        else:
            sign.min_speed = min(sign.min_speed, speed_kmh)
            if sign.distance_t is not None and t > sign.distance_t:
                v = speed_kmh if previous is None else (speed_kmh + previous) / 2
                sign.gone_m += v / 3.6 * dt
        if not sign.confirmed:
            if t - sign.last_t > self.s.look_gap_s:
                self._forget(sign)
                self._sign = None  # never confirmed: forgotten
            return []
        if t - sign.last_t > self.s.max_wait_s:
            return self._verdict(t)
        if sign.distance_m is None:
            return []
        if sign.gone_m >= sign.distance_m + self.s.far_margin_m:
            return self._verdict(t)
        if sign.gone_m >= sign.distance_m + self.s.pass_margin_m:
            stopped = sign.min_speed <= self.s.stopped_kmh
            away = speed_kmh is not None and speed_kmh >= sign.min_speed + self.s.speeding_up_kmh
            if stopped or away:
                return self._verdict(t)
        return []

    # --- the verdict ---------------------------------------------------------------------
    def _verdict(self, t: float) -> list[str]:
        sign = self._sign
        assert sign is not None
        self._sign = None
        self._cool_until = t + self.s.cooldown_s
        if sign.no_speed or sign.min_speed == math.inf:
            self.not_judged += 1
            return ["stop sign passed - no OBD speed, not judged"]
        if sign.min_speed <= self.s.stopped_kmh:
            self.full_stops += 1
            return [f"stop sign passed - full stop (lowest {sign.min_speed:.0f} km/h)"]
        event = StopEvent(
            len(self.events) + 1,
            sign.first_t,
            t,
            sign.min_speed,
            sign.approach_kmh if sign.approach_kmh is not None else sign.min_speed,
            sign.distance_m,
            len(sign.looks),
            max(x.score for x in sign.looks),
        )
        self.events.append(event)
        return [event.line()]

    def finish(self, t: float) -> list[str]:
        """The drive ends: a sign being approached gets no verdict."""
        if self._sign is not None and self._sign.confirmed:
            self.not_judged += 1
        self._sign = None
        return []

    def _forget(self, sign: _Sign) -> None:
        red = [x for x in sign.looks if x.colour is not None and x.colour.is_red(self.s)]
        if red:
            self.unconfirmed.append((sign.last_t, len(sign.looks), max(x.score for x in red)))

    def summary(self) -> str:
        judged = self.full_stops + len(self.events)
        seen = judged + self.not_judged
        if seen == 0:
            text = "no stop sign passed"
        else:
            text = (
                f"{seen} passed: {self.full_stops} full stop{'' if self.full_stops == 1 else 's'}, "
                f"{len(self.events)} rolling (ROLLING_STOP, sound)"
            )
            if self.not_judged:
                text += f", {self.not_judged} not judged (no speed)"
        skipped = dict(self.ignored)
        if self.too_fast:
            skipped["seen above 60 km/h"] = self.too_fast
        if skipped:
            text += "; looks not used: " + ", ".join(f"{k} {v}" for k, v in sorted(skipped.items()))
        return text


# ---------------------------------------------------------------------------------------
# Part 6: the stop signs the road model may have MISSED - a road clip of each, to check
# ---------------------------------------------------------------------------------------

STOP_CHECK = "STOP_CHECK"


@dataclass
class StopCheckEvent:
    """Not an alarm: a moment worth a look (recorded only, never a sound, never a score).
    Only alert clips were saved in send40, so the missed signs could not be seen."""

    number: int
    start_s: float
    end_s: float
    min_speed_kmh: float
    reason: str
    kind: str = STOP_CHECK
    severity: str = "info"

    def line(self) -> str:
        return f"{STOP_CHECK}: {self.reason} - a road clip to check (no sound)"

    def record(self) -> dict[str, object]:
        return {
            "number": self.number,
            "condition": STOP_CHECK,
            "severity": self.severity,
            "first_severity": self.severity,
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
            "duration_s": round(self.end_s - self.start_s, 3),
            "speed_kmh": round(self.min_speed_kmh),
            "alerts": [],
            "escalated": False,
            "notes": [self.reason],
            "source": "road_camera",
        }


@dataclass(frozen=True)
class StopCheckSettings:
    slow_kmh: float = 15.0  # slowed below this ...
    from_kmh: float = 25.0  # ... from at least this (in the 15 s before) ...
    go_kmh: float = 20.0  # ... and drove on: back above this
    look_back_s: float = 15.0  # a stop sign this long before: explained
    light_share: float = 0.25  # a traffic light in a quarter of the road looks: explained
    #                            (send40: stops at lights had one in 70-98 % of the looks;
    #                            the 2 unexplained stops in drive112 only 6-9 %)
    cooldown_s: float = 30.0  # one check per 30 s at most
    max_checks: int = 10  # per drive (a road clip is ~19 MB)
    queue_m: float = 12.0  # part 6b: a car this close while slow = waiting in traffic, not a
    #                        sign (send41 drive116 450 s and 637 s: stopped 4-7 m behind a car)


class StopCheck:
    """Slowdowns that no traffic light and no stop sign explain, and red signs that were
    seen but never confirmed -> STOP_CHECK (a road clip; your next send shows them)."""

    def __init__(self, settings: StopCheckSettings | None = None) -> None:
        self.s = settings or StopCheckSettings()
        self.events: list[StopCheckEvent] = []
        self._fast_t = -math.inf  # the last time at from_kmh or more
        self._slow_start: float | None = None
        self._min = math.inf
        self._explained_t = -math.inf  # the last counted stop-sign look
        self._looks: deque[tuple[float, bool]] = deque()  # (time, a traffic light in it)
        self._cool_until = -math.inf
        self._queued_t = -math.inf  # the last time a car was close ahead while slow

    def lead(self, t: float, distance_m: float | None) -> None:
        """The car ahead at time t (part 6b): close while slow = a queue."""
        if distance_m is not None and distance_m <= self.s.queue_m:
            self._queued_t = t

    def explained(self, t: float) -> None:
        """A counted stop-sign look at time t."""
        self._explained_t = t

    def look(self, t: float, light: bool) -> None:
        """Every road look: was there a traffic light in it?"""
        self._looks.append((t, light))
        while self._looks and self._looks[0][0] < t - 120:
            self._looks.popleft()

    def _light_share(self, start: float, end: float) -> float:
        seen = [light for t, light in self._looks if start - 10 <= t <= end]
        return sum(seen) / len(seen) if seen else 0.0

    def speed(self, t: float, speed_kmh: float | None) -> list[str]:
        if speed_kmh is None:
            return []
        if speed_kmh >= self.s.from_kmh and self._slow_start is None:
            self._fast_t = t
        if speed_kmh < self.s.slow_kmh:
            if self._slow_start is None and t - self._fast_t <= self.s.look_back_s:
                self._slow_start, self._min = t, speed_kmh
            elif self._slow_start is not None:
                self._min = min(self._min, speed_kmh)
            return []
        if self._slow_start is None or speed_kmh < self.s.go_kmh:
            return []
        start, low = self._slow_start, self._min
        self._slow_start = None
        self._fast_t = t if speed_kmh >= self.s.from_kmh else self._fast_t
        if self._explained_t >= start - self.s.look_back_s:
            return []  # a stop sign was there (judged by StopRule)
        if self._light_share(start, t) >= self.s.light_share:
            return []  # a traffic light
        if self._queued_t >= start:
            return []  # waiting behind a car (part 6b)
        how = "stopped" if low <= 5 else f"slowed to {low:.0f} km/h"
        return self._add(start, t, low, f"{how} and drove on, no traffic light or stop sign seen")

    def unconfirmed(self, t: float, looks: int, best: float) -> list[str]:
        times = f"{looks} time{'' if looks == 1 else 's'}"
        reason = f"a red sign seen {times} (best {best:.2f}), not confirmed"
        return self._add(t, t, math.nan, reason)

    def _add(self, start: float, t: float, low: float, reason: str) -> list[str]:
        if t < self._cool_until or len(self.events) >= self.s.max_checks:
            return []
        self._cool_until = t + self.s.cooldown_s
        event = StopCheckEvent(
            len(self.events) + 1, start, t, 0.0 if math.isnan(low) else low, reason
        )
        self.events.append(event)
        return [event.line()]

    def summary(self) -> str:
        n = len(self.events)
        return f"{n} clip{'' if n == 1 else 's'} to check (STOP_CHECK, no sound)" if n else "none"
