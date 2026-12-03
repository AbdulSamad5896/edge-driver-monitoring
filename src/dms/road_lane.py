"""The road model in the driver monitor's SPARE TIME (0.9.9 part 2, option a).

chip_check on your Pi (2026-11-26, test E) measured the way that works: the road model
(yolov8s on the 640x640 middle of the road picture, a second copy at the lower road
priority 8) is started by the driver loop itself, only when the Hailo chip has nothing
else to do:

    driver picture N arrives -> face models -> (object model in its lane, every 2nd picture)
                                              |
                     right after the face models, the driver loop asks: is there time?
                       * no object model running now        (the chip is free)
                       * no driver picture already waiting   (the loop is not behind)
                       * at least 4 ms before the next picture arrives (fix 1)
                       * at least 0.1 s since the last road run  (at most 10 a second)
                       * a NEWER road picture than last time, at most 0.3 s old
                     yes -> one road run, in its own thread ("road-model"): it never queues,
                            the driver loop never waits for it
                     no  -> nothing; the next picture asks again

chip_check (models only) measured 7.5 road runs a second. In real drives (drive44, benches
b15-b18) each road run makes the driver's models wait on the chip, so the spare time is
smaller: with the 4 ms rule about 4 road runs a second, 0.1 % of driver pictures lost (the
same as with the road model off). The road run takes ~23 ms (10.5 ms alone: the chip loses
time switching between networks); it often ends a little after the next driver picture
arrived - the waiting line of 4 absorbs that.

What happens with each road run's boxes (in the driver loop, ~0.3 ms, never waiting):

    crop boxes + (x0, y0)  -> boxes in the full 1280x720 picture (the same numbers as
                               road_replay's, so every road tool reads them)
    road_objects()         -> distance and "in our lane" (road_geometry.py)
    LeadTracker            -> the car in front, its distance smoothed over 0.5 s
    FollowingRule + OBD    -> time gap -> FOLLOWING_DISTANCE events (INFO: recorded only)
    lane_finder + LaneRule -> lane lines on the same crop -> lane changes, LANE_DEPARTURE
                              (0.9.9 part 5; recorded only unless --lane-alerts sound)
    StopRule + OBD         -> stop signs passed -> full stops, ROLLING_STOP events (0.9.9
                              part 3: these sound; stop_signs.py; colour measured here, on
                              the crop's pixels, so orange work-zone signs never count)
    files                  -> recordings/driveN_road.csv, driveN_road_objects.csv

The horizon (for the distances) is the calibration's when the tape test or road_horizon
measured it; otherwise it is measured from the traffic as the drive goes (as
following_replay --horizon auto): rough, but much better than a guess.
"""

from __future__ import annotations

import csv
import statistics
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dms.following_distance import (
    FollowingRule,
    FollowingSettings,
    HorizonEstimator,
    LeadTracker,
    Vehicle,
)
from dms.lane_finder import Lanes, TopView, find_lanes
from dms.lane_rule import LaneRule
from dms.metrics import RunningStats
from dms.object_detection import ObjectDetection
from dms.road_autocal import AutoCalibration
from dms.road_geometry import VEHICLE_LABELS, RoadCalibration, is_own_bonnet, road_objects
from dms.road_share import CROP, CropInfo, CropShare
from dms.stop_signs import (
    STOP_SIGN,
    SignColour,
    SignLook,
    StopCheck,
    StopRule,
    sign_colour,
    why_not,
)

# The bench gate: the road model must reach this many runs a second. 0.9.9 part 2 fix 1:
# 3, not 7. Measured on your Pi (b16-b18, 2026-11-27): about 4 a second is what the chip
# can spare in a real drive; and on drive42's highway minutes the following rule got the
# same result at 2.3, 4.4 and 10 a second (only the distances were smoother). Below 3,
# the 0.5 s smoothing rarely sees two runs.
MIN_SPARE_RATE = 3.0


@dataclass(frozen=True)
class SpareSettings:
    # start only with this much time left before the next driver picture. Fix 1: 4, not
    # chip_check's 8 - in a drive the check comes before the previous picture's ~4.5 ms of
    # rules and logs. Measured (180 s each): 8 ms -> 2.3 a second, 4 ms -> 4.4 a second with
    # 0.1 % lost (the same as the road model off), 0 ms -> 3.5 a second and 0.2 % lost.
    min_left_ms: float = 4.0
    max_rate: float = 10.0  # road runs a second, at most
    max_age_s: float = 0.3  # a road picture older than this (vs the driver's) is not used

    def __post_init__(self) -> None:
        if not (0 <= self.min_left_ms <= 30 and 1 <= self.max_rate <= 15 and self.max_age_s > 0):
            raise ValueError("spare settings: min_left_ms 0-30, max_rate 1-15, max_age_s > 0")


# ---------------------------------------------------------------------------------------
# From the crop back to the whole picture
# ---------------------------------------------------------------------------------------


def to_picture(detections: Any, info: CropInfo) -> list[ObjectDetection]:
    """Crop pixels -> full-picture pixels; our own bonnet (cut by the crop) left out."""
    out = []
    bottom = info.y0 + CROP
    for d in detections:
        x1, y1, x2, y2 = d.box
        box = (x1 + info.x0, y1 + info.y0, x2 + info.x0, y2 + info.y0)
        if d.label in VEHICLE_LABELS and (
            is_own_bonnet(box, info.width, info.height)
            or (x2 - x1 > 0.5 * CROP and box[3] >= bottom - 3)  # the bonnet, cut by the crop
        ):
            continue
        out.append(ObjectDetection(d.label, d.kind, d.score, box))
    return out


@dataclass
class RoadLook:
    """One road run: which picture, what was found (full-picture pixels), how long."""

    info: CropInfo
    detections: list[ObjectDetection]
    model_ms: float
    total_ms: float  # read the crop + prepare + chip + decode
    # 0.9.9 part 3: each stop sign's colour (red or orange?), measured on the crop's pixels
    sign_colours: dict[tuple[float, ...], SignColour] = field(default_factory=dict)
    # 0.9.9 part 5: the lane lines on the same crop (lane_finder.py); None = not looked
    lanes: Lanes | None = None
    lane_ms: float = 0.0


# ---------------------------------------------------------------------------------------
# The road model's thread
# ---------------------------------------------------------------------------------------


class SpareLane:
    """One road run at a time, in its own thread. start() never waits and never queues."""

    def __init__(
        self, share: CropShare, detector: Any, clock: Callable[[], float] = time.perf_counter
    ) -> None:
        self.share, self.detector, self.clock = share, detector, clock
        # 0.9.9 part 5: (crop picture, crop info) -> Lanes, run right after the road model
        self.lane_finder: Callable[[Any, CropInfo], Lanes] | None = None
        self._busy = False
        self._closed = False
        self._go = False
        self._wake = threading.Condition()
        self._done: deque[RoadLook] = deque()
        self.error: BaseException | None = None
        self.runs = 0
        self.no_picture = 0  # the newest picture was being written both times: skipped
        self.late = 0  # still running when the next driver picture was due
        self._deadline = 0.0
        self._thread = threading.Thread(target=self._work, name="road-model", daemon=True)
        self._thread.start()

    @property
    def busy(self) -> bool:
        return self._busy

    def start(self, deadline: float) -> bool:
        """One road run on the newest road picture; deadline = when the next driver picture
        is due (for the 'late' count). False if a run is still going (or after an error)."""
        if self._busy or self._closed or self.error is not None:
            return False
        self._busy = True
        with self._wake:
            self._deadline = deadline
            self._go = True
            self._wake.notify()
        return True

    def take(self) -> list[RoadLook]:
        out = []
        while self._done:
            out.append(self._done.popleft())
        return out

    def _work(self) -> None:
        while True:
            with self._wake:
                while not self._go and not self._closed:
                    self._wake.wait()
                if not self._go:
                    return
                self._go = False
                deadline = self._deadline
            try:
                t0 = self.clock()
                crop = self.share.read()
                if crop is None:
                    self.no_picture += 1
                else:
                    result = self.detector.detect(crop.image)
                    detections = to_picture(result.detections, crop.info)
                    colours = {}
                    for d in detections:  # 0.9.9 part 3: red stop sign or orange work sign?
                        if d.label == STOP_SIGN:
                            x0, y0 = crop.info.x0, crop.info.y0
                            in_crop = (d.box[0] - x0, d.box[1] - y0, d.box[2] - x0, d.box[3] - y0)
                            colours[tuple(d.box)] = sign_colour(crop.image, in_crop)
                    lanes, lane_ms = None, 0.0
                    if self.lane_finder is not None:  # 0.9.9 part 5
                        l0 = self.clock()
                        lanes = self.lane_finder(crop.image, crop.info)
                        lane_ms = (self.clock() - l0) * 1000
                    end = self.clock()
                    self._done.append(
                        RoadLook(
                            crop.info,
                            detections,
                            result.timings_ms.get("model", 0.0),
                            (end - t0) * 1000,
                            colours,
                            lanes,
                            lane_ms,
                        )
                    )
                    self.runs += 1
                    if end > deadline:
                        self.late += 1
            except BaseException as error:  # the watchdog: the road model goes off, never the
                self.error = error  # driver monitor (LiveRoad reports it)
            self._busy = False

    def close(self) -> None:
        with self._wake:
            self._closed = True
            self._wake.notify()
        self._thread.join(timeout=5)


# ---------------------------------------------------------------------------------------
# The live road model: when to run it, what to do with its boxes
# ---------------------------------------------------------------------------------------


@dataclass
class SpareStats:
    pictures: int = 0  # driver pictures that asked
    free: int = 0  # ... with no object model running and none waiting
    started: int = 0
    no_time: int = 0  # free, but less than min_left_ms before the next picture
    too_soon: int = 0  # free, but less than 1 / max_rate since the last run
    busy: int = 0  # the previous road run still going
    no_new_picture: int = 0  # the road program had nothing newer (or too old)
    left_ms: list[float] = field(default_factory=list)  # spare time after free pictures


class LiveRoad:
    """The road model live, in the spare time. The driver loop calls:

    after_models(...)   right after each picture's face models: maybe start a road run
    take(t, speed)      in finish_frame: the finished runs -> lead car -> following rule
    finish(t)           at the end: the event still open ends
    """

    def __init__(
        self,
        share: CropShare,
        detector: Any,
        calibration: RoadCalibration,
        prefix: Path | None,
        settings: SpareSettings | None = None,
        following: FollowingSettings | None = None,
        clock: Callable[[], float] = time.perf_counter,
        lane_sound: bool = False,
        autocal_path: Path | None = None,
    ) -> None:
        self.share = share
        self.calibration = calibration
        # 0.9.9 part 6: the calibration corrects itself from the lane lines (road_autocal.py);
        # autocal_path keeps what it learned for the next drive (None: nothing kept)
        self.autocal = AutoCalibration(calibration, path=autocal_path)
        self.settings = settings or SpareSettings()
        self.clock = clock
        self.lane = SpareLane(share, detector, clock)
        self.following = following or FollowingSettings()
        self.tracker = LeadTracker(calibration, self.following)
        self.rule = FollowingRule(self.following)
        # 0.9.9 part 3: stop signs -> full stops / ROLLING_STOP (stop_signs.py)
        self.stops = StopRule(calibration.focal_px, calibration.center_x)
        self._stops_seen = 0
        self._stop_csv: Any = None
        # part 6: moments where a stop sign may have been MISSED -> a road clip to check
        self.stop_check = StopCheck()
        self._checks_seen = 0
        self._unconfirmed_seen = 0
        # 0.9.9 part 5: lane lines -> lane changes / LANE_DEPARTURE (lane_finder, lane_rule)
        self.lanes = LaneRule(sound=lane_sound)
        self._lanes_seen = 0
        self._lane_csv: Any = None
        self._views: dict[tuple[float, ...], TopView] = {}
        self.lane_ms = RunningStats()
        self.lane.lane_finder = self._find_lanes
        self.horizon = HorizonEstimator(calibration)
        self.horizon_measured = (
            calibration.fitted
            or calibration.horizon_source == "lanes"
            or self.autocal.started_from != "the calibration file"
        )
        self.horizon_note = (
            "the calibration's (tape test)" if calibration.fitted
            else "the calibration's (lane lines)" if self.horizon_measured
            else f"the calibration's ({calibration.horizon_y:.0f}) until 50 cars measured it"
        )  # fmt: skip
        self.stats = SpareStats()
        self.zero_ns: int | None = None
        self.error: str | None = None
        self.lens_set = False
        self._due: float | None = None  # the next road run is due (chip_check E's rule)
        self._last_number = 0
        self._events_seen = 0
        self.model_ms = RunningStats()
        self.total_ms = RunningStats()
        self.looks = 0
        self.first_t: float | None = None
        self.last_lead: Any = None  # step 5: the car ahead after the newest road run
        self.last_t: float | None = None
        self.with_lead = 0
        self.lead_distances: list[float] = []
        self.labels_seen: dict[str, int] = {}
        self._files: list[Any] = []
        self._road_csv: Any = None
        self._objects_csv: Any = None
        if prefix is not None:
            self._open_logs(prefix)

    # --- the logs (the same columns as road_part / road_replay, plus a few at the end) ----
    def _open_logs(self, prefix: Path) -> None:
        prefix.parent.mkdir(parents=True, exist_ok=True)
        road = prefix.with_name(f"{prefix.name}_road.csv").open("w", newline="", encoding="utf-8")
        objects = prefix.with_name(f"{prefix.name}_road_objects.csv").open(
            "w", newline="", encoding="utf-8"
        )
        stops = prefix.with_name(f"{prefix.name}_stop_signs.csv").open(
            "w", newline="", encoding="utf-8"
        )  # 0.9.9 part 3: each stop-sign look, its colour, and whether it counted
        lanes = prefix.with_name(f"{prefix.name}_lanes.csv").open(
            "w", newline="", encoding="utf-8"
        )  # 0.9.9 part 5: each road run's lane lines
        self._lane_csv = csv.writer(lanes)
        self._lane_csv.writerow(
            [
                "t",
                "picture",
                "left_m",
                "left_bands",
                "right_m",
                "right_bands",
                "width_m",
                "offset_m",
                "speed_kmh",
                "lane_ms",
                "left_slope",
                "right_slope",
                "horizon_y",
                "center_x",
                "height_m",
            ]
        )  # fmt: skip (part 6: the slopes and the calibration used, for replays)
        self._files = [road, objects, stops, lanes]
        self._stop_csv = csv.writer(stops)
        self._stop_csv.writerow(
            ["t", "picture", "score", "x1", "y1", "x2", "y2", "colourful", "hue", "cut",
             "counted"]
        )  # fmt: skip
        self._road_csv = csv.writer(road)
        self._road_csv.writerow(
            ["t", "picture", "model_ms", "vehicles", "people", "lights", "stop_signs",
             "lead", "lead_score", "lead_x1", "lead_y1", "lead_x2", "lead_y2",
             "lead_dist_m", "lead_width_dist_m", "horizon_y", "speed_kmh", "gap_s", "all_ms"]
        )  # fmt: skip
        self._objects_csv = csv.writer(objects)
        self._objects_csv.writerow(
            ["t", "picture", "label", "score", "x1", "y1", "x2", "y2", "dist_m",
             "width_dist_m", "in_lane"]
        )  # fmt: skip

    # --- 1. when to run -------------------------------------------------------------------
    def set_zero(self, timestamp_ns: int) -> None:
        if self.zero_ns is None:
            self.zero_ns = timestamp_ns

    def after_models(
        self, now: float, next_due: float, objects_busy: bool, waiting: int, driver_ns: int
    ) -> bool:
        """Right after a picture's face models: start a road run if there is spare time.

        now / next_due: this moment and when the next driver picture is due (perf_counter
        seconds); objects_busy: the object lane is working; waiting: driver pictures already
        in the waiting line; driver_ns: this driver picture's camera time."""
        st = self.stats
        st.pictures += 1
        if self.error is not None:
            return False
        if self.lane.error is not None:
            self.error = f"{type(self.lane.error).__name__}: {self.lane.error}"
            return False
        if objects_busy or waiting > 0:
            return False
        st.free += 1
        left_ms = (next_due - now) * 1000
        st.left_ms.append(left_ms)
        if len(st.left_ms) > 20000:
            del st.left_ms[:10000]
        if self.lane.busy:
            st.busy += 1
            return False
        if self._due is not None and now < self._due:
            st.too_soon += 1
            return False
        if left_ms < self.settings.min_left_ms:
            st.no_time += 1
            return False
        info = self.share.newest()
        if (
            info is None
            or info.number <= self._last_number
            or abs(driver_ns - info.timestamp_ns) > self.settings.max_age_s * 1e9
        ):
            st.no_new_picture += 1
            return False
        if not self.lane.start(next_due):
            return False
        # due times step by 1 / max_rate (as chip_check E): a run that had to wait for a
        # free picture does not push the next one back - never a burst after a long wait
        period = 1.0 / self.settings.max_rate
        self._due = now + period if self._due is None else self._due + period
        if self._due < now - period:
            self._due = now
        self._last_number = info.number
        st.started += 1
        return True

    # --- 2. what was found -------------------------------------------------------------------
    def take(self, speed_kmh: float | None, t: float | None = None) -> list[str]:
        """The finished road runs -> logs, lead car, following rule. Lines for the terminal.
        t (0.9.9 part 3): the driver picture's time - the stop rule follows the speed with
        it between road runs (how far the car has gone since it saw the sign)."""
        lines: list[str] = []
        for look in self.lane.take():
            lines += self._use(look, speed_kmh)
        if t is not None and self.zero_ns is not None:
            lines += [f"  {t:7.2f} s   road: {x}" for x in self.stops.speed(t, speed_kmh)]
            checks = self.stop_check.speed(t, speed_kmh)  # part 6
            for when, looks, best in self.stops.unconfirmed[self._unconfirmed_seen :]:
                checks += self.stop_check.unconfirmed(when, looks, best)
            self._unconfirmed_seen = len(self.stops.unconfirmed)
            lines += [f"  {t:7.2f} s   road: {x}" for x in checks]
        return lines

    def _use(self, look: RoadLook, speed_kmh: float | None) -> list[str]:
        if self.zero_ns is None:
            return []
        if not self.lens_set:  # the road program put the camera's lens in the header
            self.calibration.use_lens(self.share.lens)
            self.stops.focal_px = self.calibration.focal_px  # 0.9.9 part 3
            self.lens_set = True
        t = (look.info.timestamp_ns - self.zero_ns) / 1e9
        if self.last_t is not None and t <= self.last_t:
            return []  # never older than the last one (cannot happen: numbers rise)
        self.looks += 1
        self.first_t = t if self.first_t is None else self.first_t
        self.last_t = t
        self.model_ms.add(look.model_ms)
        self.total_ms.add(look.total_ms)
        self.stop_check.look(t, any(d.label == "traffic light" for d in look.detections))
        for d in look.detections:
            self.labels_seen[d.label] = self.labels_seen.get(d.label, 0) + 1
            if not self.horizon_measured:
                self.horizon.add(d.label, d.box)
        if not self.horizon_measured and self.horizon.ready and self.looks % 50 == 0:
            measured = self.horizon.horizon()
            if measured is not None:  # measured from the traffic: rough, updated as we go
                self.calibration.horizon_y = measured
                self.horizon_note = f"measured from the traffic ({len(self.horizon.guesses)} cars)"
        vehicles = [Vehicle(d.label, d.score, d.box) for d in look.detections
                    if d.label in VEHICLE_LABELS]  # fmt: skip
        lead = self.tracker.update(t, vehicles)
        self.last_lead = lead  # step 5: the live page shows it
        distance = lead.distance_m if lead is not None else None
        self.stop_check.lead(t, distance)  # part 6b: a queue is not a missed stop sign
        if distance is not None:
            self.with_lead += 1
            if speed_kmh is not None and speed_kmh >= self.following.min_speed_kmh:
                self.lead_distances.append(distance)
        lines = [f"  {t:7.2f} s   road: {x}" for x in self.rule.update(t, distance, speed_kmh)]
        lines += [f"  {t:7.2f} s   road: {x}" for x in self._stop_signs(t, look, speed_kmh)]
        lines += [f"  {t:7.2f} s   road: {x}" for x in self._lanes(t, look, speed_kmh)]
        self._log(t, look, speed_kmh, lead)
        return lines

    def _find_lanes(self, image: Any, info: CropInfo) -> Lanes:
        """In the road-model thread: the lane lines on this crop (0.9.9 part 5)."""
        c = self.calibration
        if c.camera_height_m is None:  # no height: no top view (road_calibrate first)
            return Lanes(None, None)
        key = (info.x0, info.y0, c.focal_px, c.horizon_y, c.center_x, c.camera_height_m)
        view = self._views.get(key)
        if view is None:
            view = TopView(c.focal_px, c.horizon_y - info.y0, c.center_x - info.x0,
                           c.camera_height_m)  # fmt: skip
            self._views = {key: view}
        return find_lanes(image, view)

    def _lanes(self, t: float, look: RoadLook, speed_kmh: float | None) -> list[str]:
        if look.lanes is None:
            return []
        self.lane_ms.add(look.lane_ms)
        lanes = look.lanes
        if self._lane_csv is not None:

            def m(x: Any) -> str:
                return "" if x is None else f"{x:.2f}"

            self._lane_csv.writerow(
                [f"{t:.3f}", look.info.number,
                 m(lanes.left.at_m if lanes.left else None), lanes.left.bands if lanes.left else "",
                 m(lanes.right.at_m if lanes.right else None),
                 lanes.right.bands if lanes.right else "", m(lanes.width_m), m(lanes.offset_m),
                 "" if speed_kmh is None else f"{speed_kmh:.0f}", f"{look.lane_ms:.1f}",
                 f"{lanes.left.slope:.4f}" if lanes.left else "",
                 f"{lanes.right.slope:.4f}" if lanes.right else "",
                 f"{self.calibration.horizon_y:.1f}", f"{self.calibration.center_x:.1f}",
                 m(self.calibration.camera_height_m)]
            )  # fmt: skip
        lines = self.lanes.update(t, lanes, speed_kmh)
        moved = self.autocal.update(lanes, speed_kmh)  # part 6: after the rule (same view)
        if moved is not None:
            self.stops.center_x = self.calibration.center_x
            self.horizon_measured = True  # the lane lines measure it now, not the traffic
            self.horizon_note = "auto-calibrated from the lane lines"
            lines.append(moved)
        return lines

    def _stop_signs(self, t: float, look: RoadLook, speed_kmh: float | None) -> list[str]:
        """0.9.9 part 3: this run's stop signs -> the rolling-stop rule (+ their log)."""
        x0 = look.info.x0
        looks = []
        for d in look.detections:
            if d.label != STOP_SIGN:
                continue
            cut = d.box[0] <= x0 + 2 or d.box[2] >= x0 + CROP - 2
            sign = SignLook(t, d.score, d.box, look.sign_colours.get(tuple(d.box)), cut)
            looks.append(sign)
            if self._stop_csv is not None:
                c = sign.colour
                why = why_not(sign, self.stops.center_x, self.stops.s)
                if why is None:
                    self.stop_check.explained(t)  # part 6
                self._stop_csv.writerow(
                    [f"{t:.3f}", look.info.number, f"{d.score:.2f}",
                     *(f"{v:.0f}" for v in d.box),
                     "" if c is None else f"{c.colourful:.2f}",
                     "" if c is None else f"{c.hue:.1f}", int(cut), why or "yes"]
                )  # fmt: skip
        return self.stops.look(t, looks, speed_kmh)

    def _log(self, t: float, look: RoadLook, speed: float | None, lead: Any) -> None:
        if self._road_csv is None:
            return
        objects = road_objects(look.detections, self.calibration)
        counts = {"vehicles": 0, "people": 0, "lights": 0, "stop_signs": 0}
        for o in objects:
            if o.label in VEHICLE_LABELS:
                counts["vehicles"] += 1
            elif o.label in ("person", "bicycle"):
                counts["people"] += 1
            elif o.label == "traffic light":
                counts["lights"] += 1
            elif o.label == "stop sign":
                counts["stop_signs"] += 1
        lead_cols: list[Any] = [""] * 8
        gap = ""
        if lead is not None:
            width_d = self.calibration.width_distance(lead.box[2] - lead.box[0])
            lead_cols = [lead.label, "", *(f"{v:.0f}" for v in lead.box),
                         f"{lead.distance_m:.1f}", f"{width_d:.1f}"]  # fmt: skip
            if speed is not None and speed > 1.0:
                gap = f"{lead.distance_m / (speed / 3.6):.2f}"
        n = look.info.number
        self._road_csv.writerow(
            [f"{t:.3f}", n, f"{look.model_ms:.1f}", counts["vehicles"], counts["people"],
             counts["lights"], counts["stop_signs"], *lead_cols,
             f"{self.calibration.horizon_y:.0f}", "" if speed is None else f"{speed:.0f}", gap,
             f"{look.total_ms:.1f}"]
        )  # fmt: skip
        for o in objects:
            self._objects_csv.writerow(
                [f"{t:.3f}", n, o.label, f"{o.score:.2f}", *(f"{v:.0f}" for v in o.box),
                 _s(o.distance_m), _s(o.width_distance_m), int(o.in_lane)]
            )  # fmt: skip
        if self.looks % 50 == 0:  # about every 7 s: little is lost at a power cut
            for file in self._files:
                file.flush()

    def new_events(self) -> list[Any]:
        """Following-distance events that started and ROLLING_STOP events (0.9.9 part 3)
        found since the last call (for the road book)."""
        out: list[Any] = list(self.rule.events[self._events_seen :])
        self._events_seen = len(self.rule.events)
        out += self.stops.events[self._stops_seen :]
        self._stops_seen = len(self.stops.events)
        out += self.lanes.events[self._lanes_seen :]  # 0.9.9 part 5
        self._lanes_seen = len(self.lanes.events)
        out += self.stop_check.events[self._checks_seen :]  # part 6
        self._checks_seen = len(self.stop_check.events)
        return out

    # --- 3. the end ---------------------------------------------------------------------------
    def finish(self, t: float) -> list[str]:
        self.stops.finish(t)  # 0.9.9 part 3: a sign being approached: no verdict
        return [f"  {t:7.2f} s   road: {x} (the run stopped)" for x in self.rule.finish(t)]

    def close(self) -> None:
        self.lane.close()
        for file in self._files:
            file.close()
        self._files = []

    # --- the report -----------------------------------------------------------------------------
    def rate(self) -> float | None:
        a, b = self.first_t, self.last_t
        if a is None or b is None or b <= a:
            return None
        return (self.looks - 1) / (b - a)

    def problems(self) -> list[str]:
        """For the Road result: the bench gate (at least 7 road runs a second)."""
        if self.error is not None:
            return [f"road model stopped: {self.error}"]
        rate = self.rate()
        if rate is None or rate < MIN_SPARE_RATE:
            shown = "none" if rate is None else f"{rate:.1f}"
            return [f"road model {shown} a second (needs {MIN_SPARE_RATE:g})"]
        return []

    def report_rows(self) -> list[tuple[str, str]]:
        st = self.stats
        rate = self.rate()
        left = sorted(max(v, 0.0) for v in st.left_ms)
        median = statistics.median(left) if left else 0.0
        late = f", {self.lane.late} ended after the next driver picture was due"
        rows = [
            ("Road model", (
                f"spare time: {self.looks} runs, {rate or 0:.1f} a second (most "
                f"{self.settings.max_rate:g}); chip {self.model_ms.mean:.1f} ms, all "
                f"{self.total_ms.mean:.1f} ms (max {_max(self.total_ms):.1f}){late}"
            )),
            ("Spare time", (
                f"free after {_pct(st.free, st.pictures)} of the driver pictures, median "
                f"{median:.1f} ms left; started {st.started}, not: no time {st.no_time}, "
                f"too soon {st.too_soon}, still running {st.busy}, no new road picture "
                f"{st.no_new_picture}"
            )),
        ]  # fmt: skip
        seen = ", ".join(f"{k} {v}" for k, v in sorted(self.labels_seen.items())) or "nothing"
        rows.append(("Road objects", seen))
        far = ""
        if self.lead_distances:
            d = sorted(self.lead_distances)
            p90 = d[int(0.9 * (len(d) - 1))]
            far = (f"; above {self.following.min_speed_kmh:.0f} km/h at median "
                   f"{statistics.median(d):.0f} m, 90 % within {p90:.0f} m")  # fmt: skip
        rows.append(("Car ahead", (
            f"in {self.with_lead} of {self.looks} road runs ({_pct(self.with_lead, self.looks)})"
            f"{far}; horizon row {self.calibration.horizon_y:.0f}, {self.horizon_note}"
        )))  # fmt: skip
        rows.append(("Road distance", self.calibration.describe()))
        rows.append(("Road calib", self.autocal.describe()))  # part 6
        rows.append(("Following", self.rule.summary()))
        rows.append(("Stop signs", self.stops.summary()))  # 0.9.9 part 3
        rows.append(("Stop checks", self.stop_check.summary()))  # part 6
        lane_ms = f"; {self.lane_ms.mean:.1f} ms a look" if self.lane_ms.count else ""
        rows.append(("Lanes", self.lanes.summary() + lane_ms))  # 0.9.9 part 5
        if self.error is not None:
            rows.append(("Road model", f"STOPPED - {self.error}"))
        return rows

    def status(self) -> dict[str, Any]:
        """For the live page (step 5): the road model's rate and the car ahead now."""
        rate = self.rate()
        out: dict[str, Any] = {"model_fps": None if rate is None else round(rate, 1)}
        lead = self.last_lead
        if lead is not None:
            width = self.calibration.width_distance(lead.box[2] - lead.box[0])
            out["lead"] = {
                "label": lead.label,
                "dist_m": None if lead.distance_m is None else round(lead.distance_m),
                "width_dist_m": None if width is None else round(width),
            }
        if self.total_ms.count:
            out["model_ms"] = round(self.total_ms.mean, 1)
        out["autocal"] = self.autocal.status()  # part 6
        return out


def _s(value: float | None) -> str:
    return "" if value is None else f"{value:.1f}"


def _pct(a: int, b: int) -> str:
    return f"{100 * a / b:.0f} %" if b else "-"


def _max(stats: RunningStats) -> float:
    return stats.maximum if stats.count else 0.0


# ---------------------------------------------------------------------------------------
# --simulated: a scripted road model that answers in crop pixels
# ---------------------------------------------------------------------------------------


def scripted_crop_road_model(fps: float, origin: tuple[int, int] = (320, 40)) -> Any:
    """road_part.road_script (a car ahead coming closer and dropping back, a person, a stop
    sign), moved into the 640x640 crop that starts at `origin` (the default calibration's)."""
    from dms.object_labels import COCO_LABELS
    from dms.road_part import road_script
    from dms.simulated_objects import ScriptedObjectModel

    x0, y0 = origin

    def script(t: float, frame: int) -> list[tuple[str, tuple[float, float, float, float], float]]:
        out = []
        for label, (x1, y1, x2, y2), score in road_script(t, frame):
            box = (max(x1 - x0, 0.0), max(y1 - y0, 0.0), min(x2 - x0, CROP), min(y2 - y0, CROP))
            if box[2] - box[0] > 2 and box[3] - box[1] > 2:
                out.append((label, box, score))
        return out

    class ScriptedCropRoadModel(ScriptedObjectModel):
        def _class_for(self, label: str) -> int | None:
            return self.labels.index(label) if label in self.labels else None

    return ScriptedCropRoadModel(COCO_LABELS, script=script, fps=fps, frame_size=(CROP, CROP))
