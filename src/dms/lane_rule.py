"""Lane departure (0.9.9 part 6): a wheel goes over a line of OUR lane at highway speed and
comes back - or stays on it. A lane change is NOT an event.

Your car gives no turn signal over OBD, so the rule cannot ask "was the blinker on?". It
watches where the car is in its lane instead (lane_finder.py gives the two lines):

    offset o = where the camera is in the lane: 0 = the middle, + = right, - = left
               both lines:  o = -(left + right) / 2
               one line:    from that line and the lane's width (the median of the last 40)
    near     = width / 2 - |o|  = how far the nearest line of our lane is from the camera
               (half the car is 0.9 m: near <= 0.75 m = a wheel ~15 cm over the line)

    near > 0.95 m                       in the lane: the rule is "armed"
    armed, near <= 0.75 m               a wheel is on the line - an episode starts
        then near > 0.95 m again (>= 1 s later)  -> LANE_DEPARTURE "drifted over and back"
        or still on the line after 5 s           -> LANE_DEPARTURE "rode the line 5 s"
        or the offset JUMPS by more than half a lane (we are in the next lane now)
                                                 -> a LANE CHANGE: no event, not armed until
                                                    the car is inside its new lane
    only above 70 km/h (OBD speed)

Part 6 (send40, 2026-12-02: 16 lane events checked on their road clips, 7 were false):

    1. Glare. 4 false events were streaks of light (an oncoming car's headlights, a street
       lamp's star) taken for a line: a bright straight stripe pointing at the light.
       Real lane lines are parallel to each other and nearly parallel to the car; the
       streaks were not (slopes 0.07-0.14, the other line 0.00). Now a line is dropped if
       its slope is over 0.08 (4.6 degrees; real drifts and lane changes measured 0.00-0.04)
       or, with both lines, if the two slopes differ by more than 0.065 (the 98th
       percentile of real pairs was 0.09 with the glare in, 0.05 without): the one that
       leans more goes. This needs the top view calibrated - road_autocal.py does that.
    2. Lane changes. 2 false events were lane changes: a slow one (6 s, the old rule said
       "rode the line" after 3 s, before the car got across) and one whose crossing line was
       missed for a moment (the old rule followed "the nearest line" and took the new
       lane's line for a drift). Now: the offset, which jumps by a lane's width when the
       car is in the next lane, and "rode the line" after 5 s (not 3).
    3. One wrong look made an event; now an episode needs 1 s on the line (was 0.5 s).
    4. Both lines found but not one lane apart (a line under the car missed, a wrong one):
       that look says nothing (the old rule guessed which one was wrong).

    Replayed on all 21 send40 road clips (10 minutes, the clips of every event): the 7
    false events are gone, 6 of the 8 real ones (a wheel 20-40 cm over the line for 2-6 s)
    are still found. The rule waits for the verdict (back in the lane, or 5 s) - before
    that it cannot know it is not a lane change.
"""

from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass

from dms.lane_finder import LANE_WIDTH_M, LaneLine, Lanes

LANE_DEPARTURE = "LANE_DEPARTURE"
DEFAULT_LANE_M = 3.75  # until both lines were seen (Ontario highway lanes)


@dataclass(frozen=True)
class LaneSettings:
    # 70 since part 5 (was 60): drive45 1253 s, a curving on-ramp at 60 km/h
    min_speed_kmh: float = 70.0
    on_line_m: float = 0.75  # the nearest line this close: a wheel is over it
    off_line_m: float = 0.95  # back in the lane
    ride_s: float = 5.0  # on the line this long: riding it (part 6: 5, was 3)
    lost_s: float = 1.5  # no line seen this long: the episode is not judged
    cooldown_s: float = 5.0  # after an event
    # shorter: not a wheel on the line (part 6: 1 s, was 0.5; part 6b: 1.5 - drive110 replayed
    # whole: 1248 s and 1413 s, 1.2 s each, were a tar seam and pavement grooves next to the
    # line; the real drifts lasted 1.6-5 s)
    min_drift_s: float = 1.5
    smooth: int = 3  # the median of the last 3 offsets (one wrong look never decides)
    max_slope: float = 0.08  # part 6: a line leaning more than this is glare, not paint
    max_slope_diff: float = 0.065  # part 6: both lines must be this parallel


@dataclass
class LaneEvent:
    number: int
    start_s: float
    end_s: float
    side: str  # "left" / "right"
    how: str  # "drifted over and back" / "rode the line 5 s"
    closest_m: float  # the nearest line's closest distance from the camera's middle
    speed_kmh: float
    kind: str = LANE_DEPARTURE
    severity: str = "info"  # "warning" = it sounds (driver_monitor --lane-alerts)

    def line(self) -> str:
        over = max(0.0, 0.9 - self.closest_m)
        return (
            f"{LANE_DEPARTURE}: {self.how} on the {self.side} - a wheel up to {over * 100:.0f} cm "
            f"over the line, {self.end_s - self.start_s:.1f} s, {self.speed_kmh:.0f} km/h"
        )

    def record(self) -> dict[str, object]:
        return {
            "number": self.number,
            "condition": LANE_DEPARTURE,
            "severity": self.severity,
            "first_severity": self.severity,
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
            "duration_s": round(self.end_s - self.start_s, 3),
            "speed_kmh": round(self.speed_kmh),
            "alerts": ["sound"] if self.severity == "warning" else [],
            "escalated": False,
            "notes": [],
            "source": "road_camera",
            "side": self.side,
            "how": self.how,
            "closest_m": round(self.closest_m, 2),
        }


def nearest(lanes: Lanes) -> float | None:
    lines = [x.at_m for x in (lanes.left, lanes.right) if x is not None]
    return min(lines, key=abs) if lines else None


class LaneRule:
    def __init__(self, settings: LaneSettings | None = None, sound: bool = False) -> None:
        self.s = settings or LaneSettings()
        self.sound = sound
        self.events: list[LaneEvent] = []
        self.lane_changes = 0
        self.looks = 0
        self.looks_fast = 0
        self.seen_fast = 0  # fast looks with a usable line
        self.dropped = 0  # lines dropped as glare (part 6)
        self._widths: deque[float] = deque(maxlen=40)
        self._recent: deque[float] = deque(maxlen=self.s.smooth)
        self._o_last: float | None = None  # the last offset (not smoothed)
        self._last_seen = -math.inf
        self._armed = False
        self._start: float | None = None
        self._side = 0
        self._closest = math.inf
        self._speed = 0.0
        self._cool_until = -math.inf

    @property
    def width_m(self) -> float:
        if len(self._widths) < 5:
            return DEFAULT_LANE_M
        return statistics.median(self._widths)

    def checked(self, lanes: Lanes) -> tuple[LaneLine | None, LaneLine | None]:
        """The lines worth believing (part 6): no glare streaks, one lane apart."""
        left, right = lanes.left, lanes.right
        s = self.s
        if left is not None and abs(left.slope) > s.max_slope:
            left, self.dropped = None, self.dropped + 1
        if right is not None and abs(right.slope) > s.max_slope:
            right, self.dropped = None, self.dropped + 1
        if left is not None and right is not None:
            if abs(left.slope - right.slope) > s.max_slope_diff:
                self.dropped += 1
                if abs(left.slope) > abs(right.slope):
                    left = None
                else:
                    right = None
            elif not (LANE_WIDTH_M[0] <= right.at_m - left.at_m <= LANE_WIDTH_M[1]):
                return None, None  # not one lane: a line under the car missed, or a wrong one
        return left, right

    def update(self, t: float, lanes: Lanes, speed_kmh: float | None) -> list[str]:
        self.looks += 1
        fast = speed_kmh is not None and speed_kmh >= self.s.min_speed_kmh
        if not fast:
            self._reset()
            self._o_last, self._armed = None, False
            self._recent.clear()
            return []
        self.looks_fast += 1
        left, right = self.checked(lanes)
        if left is not None and right is not None:
            width = right.at_m - left.at_m
            self._widths.append(width)
            o = -(left.at_m + right.at_m) / 2
        elif left is not None or right is not None:
            width = self.width_m
            o = -(left.at_m + width / 2) if left is not None else -(right.at_m - width / 2)  # type: ignore[union-attr]
        else:
            if t - self._last_seen > self.s.lost_s:
                self._reset()  # lost the lines: no verdict, and the offset is old
                self._o_last, self._armed = None, False
                self._recent.clear()
            return []
        self.seen_fast += 1
        self._last_seen = t
        lines: list[str] = []
        if self._o_last is not None and abs(o - self._o_last) > width / 2:
            # the offset jumped by about a lane: we are in the next lane
            self.lane_changes += 1
            side = "right" if o < self._o_last else "left"
            lines.append(f"lane change to the {side} (no event)")
            self._reset()
            self._recent.clear()
            self._armed = False
        self._o_last = o
        self._recent.append(o)
        if len(self._recent) < self.s.smooth:
            return lines
        om = statistics.median(self._recent)
        near = width / 2 - abs(om)
        if self._start is None:
            if near >= self.s.off_line_m:
                self._armed = True
            elif near <= self.s.on_line_m and self._armed and t >= self._cool_until:
                self._start, self._side, self._closest = t, (1 if om > 0 else -1), near
                self._speed = float(speed_kmh or 0.0)
            return lines
        self._closest = min(self._closest, near)
        if near >= self.s.off_line_m:
            if t - self._start < self.s.min_drift_s:
                self._reset()  # too short to be a wheel on the line
                return lines
            return lines + self._event(t, "drifted over and back")
        if t - self._start >= self.s.ride_s:
            self._armed = False  # it stays on the line: one event, then wait for the lane
            return lines + self._event(t, f"rode the line {self.s.ride_s:g} s")
        return lines

    def _event(self, t: float, how: str) -> list[str]:
        assert self._start is not None
        event = LaneEvent(
            len(self.events) + 1,
            self._start,
            t,
            "left" if self._side < 0 else "right",
            how,
            self._closest,
            self._speed,
            severity="warning" if self.sound else "info",
        )
        self.events.append(event)
        self._cool_until = t + self.s.cooldown_s
        self._reset()
        return [event.line()]

    def _reset(self) -> None:
        self._start = None
        self._closest = math.inf

    def summary(self) -> str:
        if self.looks_fast == 0:
            return f"never above {self.s.min_speed_kmh:.0f} km/h - nothing to judge"
        seen = 100 * self.seen_fast / self.looks_fast
        n = len(self.events)
        how = "sound" if self.sound else "recorded only"
        return (
            f"{n} lane departure{'' if n == 1 else 's'}, {self.lane_changes} lane change"
            f"{'' if self.lane_changes == 1 else 's'} (no event); a lane line seen in {seen:.0f} "
            f"% of the looks above {self.s.min_speed_kmh:.0f} km/h; {self.dropped} leaning "
            f"line{'' if self.dropped == 1 else 's'} dropped (glare); {how}"
        )
