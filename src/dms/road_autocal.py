"""Automatic road-camera calibration from the lane lines, while you drive (0.9.9 part 6).

Why. send40 (drive110 and drive112, 2026-12-02) showed that the calibration file was wrong
for both drives, and differently: the camera had tilted ~2.3 degrees between them.

    drive110: horizon 12 px too LOW  -> distances too LONG (the UPS truck: 20 m shown,
              ~14 m real; ground and width distances agree once corrected)
    drive112: horizon 10.5 px too HIGH -> distances too SHORT far away
    both:     the column straight ahead 41 px too far right (a 4.3 degree yaw)
              -> "our lane" for the car ahead was 1.5 m off at 20 m; lane lines tilted

A camera that moves (a new mount, a bump, another camera) needs no new calibration: the
lane lines measure it again on every drive.

How. On a flat, straight road the two lines of our lane are PARALLEL. In the top view
(lane_finder.py) each line is fitted as X = a + b Z (a: sideways metres at the car, b: its
slope). Two errors change the slopes in two different ways:

    the horizon row wrong by dh pixels  -> each line's slope grows with its distance from
                                           the camera:  b = b0 + k * a,  k = dh / (f * H)
    the straight-ahead column wrong by dc -> both slopes change the same:  b0 = dc / f

So from one look with both lines:  k = (b_right - b_left) / (a_right - a_left)
                                   b0 = b_left - k * a_left
(b0 also holds the car's heading and the road's curves - they average out over a minute;
the median of hundreds of looks is the camera.) Measured on all 21 send40 road clips:
drive110 dh +12.1 +- 0.4 px, drive112 -10.5 +- 0.5 px, dc -41 +- 2 px in both; after the
correction what is left is 0 +- 2 px and BOTH lines are found in 39 % more looks.

The scale (the camera's height). Sideways metres are proportional to the camera height H
(X = (x - c) * H / (y - h)): if H is 5 % too big, every lane is 5 % too wide. Highway
lanes in Ontario are 3.75 m; ours measured 3.97 m (median, above 80 km/h, both drives) ->
H is ~5.5 % too big. The cars ahead confirm it on their own: the horizon from the car
widths (a car is ~1.85 m wide) agrees with the lane-line horizon within 2-4 px only with
the smaller height (1.21 m instead of 1.28 m). The scale is learned only above 80 km/h
(highways) and never more than 15 % away from the calibration file's height. The tape
test (optional) remains the way to check it.

What it does NOT touch: config/road_calibration.json (the starting point) and
config/dms_settings.json. What it learned is kept in config/road_autocal.json and used from
the start of the next drive - if the calibration file is still the same one.
"""

from __future__ import annotations

import json
import statistics
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from dms.lane_finder import Lanes
from dms.road_geometry import RoadCalibration
from dms.safe_files import write_bytes_safely

AUTOCAL_PATH = Path("config/road_autocal.json")
HIGHWAY_LANE_M = 3.75  # Ontario freeway lanes (MTO)


@dataclass(frozen=True)
class AutoCalSettings:
    min_speed_kmh: float = 50.0  # horizon and straight-ahead column: from this speed
    scale_speed_kmh: float = 80.0  # the scale: highways only (3.75 m lanes)
    min_bands: int = 4  # each line found in at least 4 of the 10 bands (sure lines)
    width_m: tuple[float, float] = (3.0, 4.6)  # both lines one lane apart
    max_slope_diff: float = 0.15  # before calibration the slopes may differ this much
    first_after: int = 60  # looks with both lines before the first correction (~30 s)
    window: int = 400  # the medians of the last 400 such looks (~3-5 minutes of highway)
    dead_px: float = 1.5  # a horizon change smaller than this is not made (no jitter)
    dead_center_px: float = 3.0  # ... a straight-ahead change smaller than this
    max_horizon_px: float = 60.0  # never further than this from the calibration file
    max_center_px: float = 90.0
    scale_range: tuple[float, float] = (0.85, 1.15)  # learned height / file height
    lane_m: float = HIGHWAY_LANE_M
    scale_dead: float = 0.03  # a height change under 3 % is not made (part 6b: 1.5 % made the
    #                           height wobble 1.18-1.23 m in drive112's replay)


@dataclass
class AutoCalState:
    """What was learned, and from which calibration file (so a new tape test or
    road_horizon run starts afresh)."""

    horizon_y: float
    center_x: float
    camera_height_m: float
    base_horizon_y: float
    base_center_x: float
    base_height_m: float
    base_saved: str
    looks: int = 0
    updated: str = ""

    def matches(self, c: RoadCalibration) -> bool:
        return (
            c.camera_height_m is not None
            and abs(self.base_horizon_y - c.horizon_y) < 0.05
            and abs(self.base_center_x - c.center_x) < 0.05
            and abs(self.base_height_m - c.camera_height_m) < 1e-4
            and self.base_saved == c.saved
        )


def load_state(path: Path = AUTOCAL_PATH) -> AutoCalState | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
        known = {k: v for k, v in data.items() if k in AutoCalState.__dataclass_fields__}
        return AutoCalState(**known)
    except (OSError, ValueError, TypeError):
        return None  # a damaged file: learn again (it is only a head start)


class AutoCalibration:
    """Feed it every road look's lane lines (update); it moves the calibration's horizon,
    straight-ahead column and camera height when the lines say so. The calibration object
    is the one everybody reads (distances, our lane, the top view, the stop rule)."""

    def __init__(
        self,
        calibration: RoadCalibration,
        settings: AutoCalSettings | None = None,
        path: Path | None = AUTOCAL_PATH,
    ) -> None:
        self.c = calibration
        self.s = settings or AutoCalSettings()
        self.path = path
        self.base = (calibration.horizon_y, calibration.center_x, calibration.camera_height_m)
        self.base_saved = calibration.saved
        self._h: deque[float] = deque(maxlen=self.s.window)  # each look's horizon row
        self._c: deque[float] = deque(maxlen=self.s.window)  # ... straight-ahead column
        self._H: deque[float] = deque(maxlen=self.s.window)  # ... camera height (highway)
        self.settled = False  # the angles agree with the lines: widths can be trusted
        self.samples = 0  # looks used (both lines, sure, one lane apart)
        self.corrections = 0
        self.started_from = "the calibration file"
        self.enabled = calibration.camera_height_m is not None
        if self.enabled and path is not None:
            state = load_state(path)
            if state is not None and state.matches(calibration):
                self._apply(state.horizon_y, state.center_x, state.camera_height_m)
                self.started_from = f"the last drive's ({state.updated or 'saved'})"

    # --- one look ---------------------------------------------------------------------------
    def update(self, lanes: Lanes | None, speed_kmh: float | None) -> str | None:
        """One road look. Returns a line for the terminal when the calibration moved.

        Each look gives its own ABSOLUTE guess (the row, column and height it says are
        right, whatever the calibration was when it was seen); the medians of the last
        few hundred guesses are the calibration. So a correction never needs to wait for
        new looks, and one odd stretch (a lane change, a wide exit lane) never decides."""
        if not self.enabled or lanes is None or speed_kmh is None:
            return None
        left, right = lanes.left, lanes.right
        if speed_kmh < self.s.min_speed_kmh or left is None or right is None:
            return None
        if min(left.bands, right.bands) < self.s.min_bands:
            return None
        width = right.at_m - left.at_m
        lo, hi = self.s.width_m
        if not (lo <= width <= hi) or abs(right.slope - left.slope) > self.s.max_slope_diff:
            return None
        c = self.c
        assert c.camera_height_m is not None
        k = (right.slope - left.slope) / width
        b0 = left.slope - k * left.at_m
        self._h.append(c.horizon_y - k * c.focal_px * c.camera_height_m)
        self._c.append(c.center_x + b0 * c.focal_px)
        if speed_kmh >= self.s.scale_speed_kmh and self.settled:
            self._H.append(c.camera_height_m * self.s.lane_m / width)
        self.samples += 1
        n = len(self._h)
        if n >= self.s.first_after and (n == self.s.first_after or self.samples % 30 == 0):
            return self._correct()
        return None

    def _correct(self) -> str | None:
        c = self.c
        assert c.camera_height_m is not None
        horizon, center, height = c.horizon_y, c.center_x, c.camera_height_m
        target_h = statistics.median(self._h)
        target_c = statistics.median(self._c)
        moved = []
        if abs(target_h - horizon) >= self.s.dead_px:
            moved.append(f"horizon {horizon:.0f} -> {target_h:.0f}")
            horizon = target_h
        if abs(target_c - center) >= self.s.dead_center_px:
            moved.append(f"straight ahead {center:.0f} -> {target_c:.0f}")
            center = target_c
        big = abs(target_h - c.horizon_y) >= 3 or abs(target_c - c.center_x) >= 6
        if big:  # the angles moved a lot: the widths seen so far were measured crooked
            self._H.clear()
        self.settled = not big
        if len(self._H) >= self.s.first_after:
            target_H = statistics.median(self._H)
            if abs(target_H / height - 1) >= self.s.scale_dead:
                moved.append(f"camera height {height:.2f} -> {target_H:.2f} m")
                height = target_H
        if not moved:
            return None
        self._apply(horizon, center, height)
        self.corrections += 1
        self._save()
        return "auto-calibration: " + ", ".join(moved) + " (from the lane lines)"

    def _apply(self, horizon: float, center: float, height: float) -> None:
        h0, c0, H0 = self.base
        assert H0 is not None
        s = self.s
        horizon = min(max(horizon, h0 - s.max_horizon_px), h0 + s.max_horizon_px)
        center = min(max(center, c0 - s.max_center_px), c0 + s.max_center_px)
        height = min(max(height, H0 * s.scale_range[0]), H0 * s.scale_range[1])
        self.c.horizon_y = round(horizon, 1)
        self.c.center_x = round(center, 1)
        self.c.camera_height_m = round(height, 3)

    def _save(self) -> None:
        if self.path is None:
            return
        h0, c0, H0 = self.base
        assert H0 is not None and self.c.camera_height_m is not None
        state = AutoCalState(
            self.c.horizon_y, self.c.center_x, self.c.camera_height_m, h0, c0, H0,
            self.base_saved, self.samples, datetime.now().isoformat(timespec="seconds"),
        )  # fmt: skip
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            write_bytes_safely(self.path, (json.dumps(state.__dict__, indent=2) + "\n").encode())
        except OSError:
            pass  # only a head start for the next drive: never stops the drive

    # --- the report ---------------------------------------------------------------------------
    def describe(self) -> str:
        if not self.enabled:
            return "off (no camera height in the calibration)"
        h0, c0, H0 = self.base
        c = self.c
        assert H0 is not None and c.camera_height_m is not None
        return (
            f"horizon {c.horizon_y:.0f} (file {h0:.0f}), straight ahead {c.center_x:.0f} "
            f"(file {c0:.0f}), height {c.camera_height_m:.2f} m (file {H0:.2f}); started from "
            f"{self.started_from}; {self.samples} looks with both lines, "
            f"{self.corrections} correction{'' if self.corrections == 1 else 's'}"
        )

    def status(self) -> dict[str, Any]:
        c = self.c
        return {"horizon_y": c.horizon_y, "center_x": c.center_x, "height_m": c.camera_height_m,
                "samples": self.samples, "corrections": self.corrections}  # fmt: skip
