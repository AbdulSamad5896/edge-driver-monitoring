"""Does the live road model see further on the 640x640 crop? Measure it on a recorded drive.

    python -m dms.road_crop_check drive42 --segments 11,14
    python -m dms.road_crop_check drive42 --segments 11,14 --horizon 453

0.9.9 part 2 runs the road model live on the middle 640x640 of the road picture, at full
size (road_share.py). Until now the road model (road_replay) saw the WHOLE 1280x720
picture shrunk to 640x360: every car half as wide. This runs both ways on the same road
pictures of a recorded drive and compares what the following-distance rule gets:

    whole picture (shrunk)   the way of road_replay / the 0.9.7 live road part
    middle crop (full size)  EXACTLY the live code of part 2: road_share.crop_origin ->
                             the model -> road_lane.to_picture -> LeadTracker -> FollowingRule

For each way, above the rule's speed (56 km/h):
    Car ahead     how often a car in our lane was measured, and how far (median, 90 %, most)
    Cars          vehicles found per picture; the farthest one in our lane
    Events        following-distance events

The driver monitor must be stopped (one program at a time can use the Hailo-8). It needs
the drive's road video (recordings/<drive>_road/) and speed (recordings/<drive>_signals.csv).
Nothing is written, nothing is changed. Exit code: 0 = done, 1 = a file or the model is
missing, 2 = wrong options.
"""

from __future__ import annotations

import argparse
import bisect
import json
import statistics
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from dms.following_distance import (
    FollowingRule,
    FollowingSettings,
    HorizonEstimator,
    LeadTracker,
    Vehicle,
    in_our_lane,
    vehicle_distance,
)
from dms.harsh_driving import read_speed_trace
from dms.road_geometry import (
    CALIBRATION_PATH,
    VEHICLE_LABELS,
    is_own_bonnet,
    lens_of,
    load_calibration,
)
from dms.road_lane import to_picture
from dms.road_share import CROP, CropInfo, crop_origin


@dataclass
class Way:
    """What one way of looking measured."""

    name: str
    tracker: LeadTracker
    rule: FollowingRule
    pictures: int = 0  # above the rule's speed
    with_lead: int = 0
    distances: list[float] = field(default_factory=list)
    vehicles: int = 0
    farthest: list[float] = field(default_factory=list)  # per picture: farthest car in lane
    model_ms: list[float] = field(default_factory=list)

    def add(self, t: float, boxes: list[Vehicle], speed: float | None, fast: bool) -> None:
        lead = self.tracker.update(t, boxes)
        d = lead.distance_m if lead is not None else None
        self.rule.update(t, d, speed)
        if not fast:
            return
        self.pictures += 1
        self.vehicles += len(boxes)
        if d is not None:
            self.with_lead += 1
            self.distances.append(d)
        c = self.tracker.calibration
        in_lane = [
            dist
            for v in boxes
            if not is_own_bonnet(v.box, c.width, c.height)
            and (dist := vehicle_distance(v, c)) is not None
            and in_our_lane(v, dist, c)
        ]
        if in_lane:
            self.farthest.append(max(in_lane))

    def lines(self) -> list[str]:
        p = max(self.pictures, 1)
        d = sorted(self.distances)
        far = sorted(self.farthest)
        dist = (
            f"median {statistics.median(d):.0f} m, 90 % within {d[int(0.9 * (len(d) - 1))]:.0f} m"
            f", most {d[-1]:.0f} m"
            if d
            else "-"
        )
        return [
            f"{self.name}",
            f"  Car ahead   : measured on {self.with_lead} of {self.pictures} pictures "
            f"({100 * self.with_lead / p:.0f} %); {dist}",
            f"  Cars        : {self.vehicles / p:.1f} per picture; farthest in our lane: median "
            f"{statistics.median(far) if far else 0:.0f} m, most {far[-1] if far else 0:.0f} m",
            f"  Events      : {len(self.rule.events)} following-distance; too close "
            f"{self.rule.seconds_close:.0f} s; model {np.mean(self.model_ms or [0]):.1f} ms",
        ]


def reach(way: Way) -> float:
    """90 % of the measured cars ahead were within this many metres."""
    d = sorted(way.distances)
    return d[int(0.9 * (len(d) - 1))] if d else 0.0


def vehicles(detections: Iterable[Any]) -> list[Vehicle]:
    return [Vehicle(d.label, d.score, d.box) for d in detections if d.label in VEHICLE_LABELS]


def compare(
    pictures: Iterable[tuple[float, int, np.ndarray]],
    detect: Callable[[np.ndarray], Any],
    calibration: Any,
    crop_calibration: tuple[float, float],
    speed_at: Callable[[float], float | None],
    settings: FollowingSettings | None = None,
    fps: float = 10.0,
) -> tuple[Way, Way]:
    """Run both ways on the pictures (t, number, BGR picture), thinned to fps a second.
    crop_calibration: (center_x, horizon_y) the road program cuts the crop with."""
    s = settings or FollowingSettings()
    full = Way("Whole picture, shrunk to 640 (road_replay)", LeadTracker(calibration, s),
               FollowingRule(s))  # fmt: skip
    crop = Way("Middle 640x640 at full size (0.9.9 part 2 live)", LeadTracker(calibration, s),
               FollowingRule(s))  # fmt: skip
    step, next_t = 1.0 / fps, -1e9
    for t, number, picture in pictures:
        if picture is None or t + 1e-6 < next_t:
            continue
        next_t = t + step
        speed = speed_at(t)
        fast = speed is not None and speed >= s.min_speed_kmh
        start = time.perf_counter()
        result = detect(picture)
        full.model_ms.append((time.perf_counter() - start) * 1000)
        full.add(t, vehicles(result.detections), speed, fast)
        height, width = picture.shape[:2]
        x0, y0 = crop_origin(width, height, *crop_calibration)
        info = CropInfo(number, 0, x0, y0, width, height)
        start = time.perf_counter()
        result = detect(np.ascontiguousarray(picture[y0 : y0 + CROP, x0 : x0 + CROP]))
        crop.model_ms.append((time.perf_counter() - start) * 1000)
        crop.add(t, vehicles(to_picture(result.detections, info)), speed, fast)
    return full, crop


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m dms.road_crop_check",
        description="Whole picture vs the 640x640 middle crop: what the road model measures.",
    )
    parser.add_argument("drive", help="the drive's name, e.g. drive42")
    parser.add_argument("--segments", help="which 1-minute road segments, e.g. 11,14 (all)")
    parser.add_argument("--folder", type=Path, default=Path("recordings"), help="(recordings)")
    parser.add_argument("--calibration", type=Path, default=CALIBRATION_PATH)
    parser.add_argument(
        "--horizon",
        default="auto",
        help="for the distances: auto (the calibration's if measured, else from the "
        "traffic), calibration, or a row number",
    )
    parser.add_argument("--fps", type=float, default=10.0, help="road pictures a second (10)")
    parser.add_argument("--model", type=Path, default=Path("models/yolov8s.hef"))
    return parser


def load_detector(path: Path) -> Any:
    """The road model on the Hailo-8 (at the road priority, as live) - a context manager."""
    from contextlib import contextmanager

    from dms.hailo_runtime import PRIORITY_ROAD, HailoDevice
    from dms.object_detection import ObjectDetector
    from dms.object_labels import COCO_LABELS

    @contextmanager
    def opened() -> Any:
        with HailoDevice() as device:
            model = device.load(path, priority=PRIORITY_ROAD)
            yield ObjectDetector(model, COCO_LABELS, score_threshold=0.3, max_objects=40)

    return opened()


def main(argv: list[str] | None = None, detector_context: Any = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.fps <= 0:
        parser.error("--fps must be positive")
    from dms.road_replay import decode, read_frames

    folder = args.folder / f"{args.drive}_road"
    signals = args.folder / f"{args.drive}_signals.csv"
    for needed in (folder / "frames.csv", signals):
        if not needed.is_file():
            print(f"ERROR: {needed} not found", file=sys.stderr)
            return 1
    try:
        calibration = load_calibration(args.calibration)
        crop_calibration = (calibration.center_x, calibration.horizon_y)  # as live
        camera_json = folder / "camera.json"
        if camera_json.is_file():
            calibration.use_lens(lens_of(str(json.loads(camera_json.read_text()).get("model"))))
        frames = read_frames(folder)
        if args.segments:
            wanted = {int(x) for x in args.segments.split(",")}
            frames = [f for f in frames if f[1] in wanted]
        frames = [f for f in frames if (folder / f"seg_{f[1]:05d}.mkv").is_file()]
        trace = read_speed_trace(signals)
    except (OSError, ValueError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    if not frames:
        print("ERROR: no road video for those segments", file=sys.stderr)
        return 1
    if calibration.camera_height_m is None:
        print("ERROR: no camera height - run: python -m dms.road_calibrate --height-cm N")
        return 1
    measured = calibration.fitted or calibration.horizon_source == "lanes"
    if args.horizon not in ("auto", "calibration"):
        try:
            calibration.horizon_y = float(args.horizon)
        except ValueError:
            parser.error("--horizon must be auto, calibration or a row number")
        how = "given with --horizon"
    elif args.horizon == "calibration" or measured:
        how = "the calibration's"
    else:
        how = "measured from the traffic (whole-picture boxes)"

    def speed_at(t: float) -> float | None:
        i = bisect.bisect_right(trace.times, t) - 1
        return trace.speeds[i] if i >= 0 else None

    context = detector_context if detector_context is not None else load_detector(args.model)
    try:
        with context as detector:
            if how.startswith("measured"):  # a first pass: the horizon from the traffic
                estimator = HorizonEstimator(calibration)
                for _t, _, picture in decode(folder, frames[:: max(1, round(15 / args.fps))]):
                    if picture is not None:
                        for d in detector.detect(picture).detections:
                            estimator.add(d.label, d.box)
                horizon = estimator.horizon()
                if horizon is None:
                    how = "the calibration's (not enough cars to measure it)"
                else:
                    calibration.horizon_y = horizon
            print(f"Road video  : {folder} - {len(frames)} pictures, {args.fps:g} a second used")
            print(f"Crop        : 640x640 from column {crop_calibration[0]:.0f}, row "
                  f"{crop_calibration[1]:.0f} (the calibration's, as live)")  # fmt: skip
            print(f"Distances   : horizon row {calibration.horizon_y:.0f} ({how}), "
                  f"{calibration.lens} lens, f {calibration.focal_px:.0f} px")  # fmt: skip
            full, crop = compare(
                decode(folder, frames), detector.detect, calibration, crop_calibration,
                speed_at, fps=args.fps,
            )  # fmt: skip
    except Exception as error:  # noqa: BLE001 - the model or the video: say it, stop
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print()
    for way in (full, crop):
        for line in way.lines():
            print(line)
    print()
    if full.pictures == 0:
        print("Verdict     : never above 56 km/h in these segments - choose highway minutes")
        return 0
    a = 100 * full.with_lead / full.pictures
    b = 100 * crop.with_lead / crop.pictures
    print(f"Verdict     : car ahead measured {a:.0f} % -> {b:.0f} % of the time; 90 % of the "
          f"measured cars within {reach(full):.0f} m -> {reach(crop):.0f} m")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
