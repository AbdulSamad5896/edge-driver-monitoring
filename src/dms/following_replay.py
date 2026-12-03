"""Following distance in a recorded drive (update 0.9.9).

    python -m dms.following_replay drive40
    python -m dms.following_replay drive40 --lens wide --horizon auto
    python -m dms.following_replay drive40 --gap 1.2 --seconds 10

It needs the road model's boxes for the drive (recordings/drive40_road_objects.csv, from
the live road part or from `python -m dms.road_replay drive40`) and the drive's speed
(recordings/drive40_signals.csv). For each road picture it finds the car in front, its
distance and the time gap at your speed, and runs the following-distance rule
(following_distance.py). It prints:

    Horizon    the row used, and the one measured from the traffic - how far the camera
               points up or down
    Lead car   how often a car in front was measured above the rule's speed, how far
    Gaps       how much of that time the gap was under 0.8 / 1.0 / 1.5 / 2.0 s
    Events     each following-distance event: when, how long, the gap, the speed

Nothing is written, nothing is changed. Exit code: 0 = done, 1 = a file is missing or
cannot be read, 2 = wrong options.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from dms.following_distance import (
    FollowingRule,
    FollowingSettings,
    HorizonEstimator,
    LeadTracker,
    Vehicle,
)
from dms.harsh_driving import read_speed_trace
from dms.road_geometry import CALIBRATION_PATH, VEHICLE_LABELS, lens_of, load_calibration


def build_parser() -> argparse.ArgumentParser:
    d = FollowingSettings()
    parser = argparse.ArgumentParser(
        prog="python -m dms.following_replay",
        description="Following distance (time gap) in a recorded drive.",
    )
    parser.add_argument("drive", help="the drive's name, e.g. drive40")
    parser.add_argument("--folder", type=Path, default=Path("recordings"), help="(recordings)")
    parser.add_argument(
        "--objects",
        type=Path,
        default=None,
        help="the road boxes CSV (default: <drive>_road_objects.csv, else ..._live.csv)",
    )
    parser.add_argument("--calibration", type=Path, default=CALIBRATION_PATH)
    parser.add_argument(
        "--lens",
        choices=("auto", "wide", "standard"),
        default="auto",
        help="auto = from <drive>_road/camera.json (fix 2), else the calibration's",
    )
    parser.add_argument(
        "--horizon",
        default="auto",
        help="auto (measured from the traffic unless the tape test measured it), "
        "calibration, or a row number",
    )
    parser.add_argument("--fps", type=float, default=10.0, help="road pictures a second (10)")
    parser.add_argument("--min-speed", type=float, default=d.min_speed_kmh, help="km/h (56)")
    parser.add_argument("--gap", type=float, default=d.max_gap_s, help="seconds (1.0)")
    parser.add_argument("--seconds", type=float, default=d.min_duration_s, help="(15)")
    return parser


def read_boxes(path: Path) -> dict[float, list[Vehicle]]:
    """road_objects CSV -> {t: [vehicles]} (vehicles only)."""
    pictures: dict[float, list[Vehicle]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["label"] not in VEHICLE_LABELS:
                continue
            box = (float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"]))
            pictures[float(row["t"])].append(Vehicle(row["label"], float(row["score"]), box))
    return pictures


def read_picture_times(path: Path) -> list[float]:
    """Every road picture's time from the road CSV (pictures without a box included)."""
    with path.open(newline="", encoding="utf-8") as file:
        return [float(row["t"]) for row in csv.DictReader(file)]


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        settings = FollowingSettings(
            min_speed_kmh=args.min_speed,
            max_gap_s=args.gap,
            min_duration_s=args.seconds,
            end_gap_s=max(args.gap * 1.2, FollowingSettings.end_gap_s * args.gap),
        )
    except ValueError as error:
        parser.error(str(error))
    if args.fps <= 0:
        parser.error("--fps must be positive")
    folder, name = args.folder, args.drive
    objects = args.objects
    if objects is None:
        objects = folder / f"{name}_road_objects.csv"
        if not objects.is_file():
            objects = folder / f"{name}_road_objects_live.csv"
    signals = folder / f"{name}_signals.csv"
    for needed in (objects, signals):
        if not needed.is_file():
            print(f"ERROR: {needed} not found", file=sys.stderr)
            return 1
    try:
        calibration = load_calibration(args.calibration)
        lens = args.lens
        camera_json = folder / f"{name}_road" / "camera.json"
        if lens == "auto" and camera_json.is_file():
            lens = lens_of(str(json.loads(camera_json.read_text()).get("model", "")))
        if lens != "auto":
            calibration.use_lens(lens)
        boxes = read_boxes(objects)
        road_csv = objects.with_name(objects.name.replace("_road_objects", "_road"))
        times = read_picture_times(road_csv) if road_csv.is_file() else sorted(boxes)
        trace = read_speed_trace(signals)
    except (OSError, ValueError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    if calibration.camera_height_m is None:
        print("ERROR: no camera height - run: python -m dms.road_calibrate --height-cm N")
        return 1

    estimator = HorizonEstimator(calibration)
    for vehicles in boxes.values():
        for v in vehicles:
            estimator.add(v.label, v.box)
    measured = estimator.horizon()
    print(f"Calibration : {calibration.describe()}")
    print(f"Boxes       : {objects} ({len(times)} road pictures)")
    if measured is None:
        traffic = f"not enough cars to measure ({len(estimator.guesses)} of 50)"
    else:
        tilt = estimator.tilt_deg() or 0.0
        way = "up" if tilt > 0 else "down"
        cars = len(estimator.guesses)
        traffic = f"row {measured:.0f} from {cars} cars: camera {abs(tilt):.0f} deg {way}"
    measured_well = calibration.fitted or calibration.horizon_source == "lanes"
    if args.horizon == "calibration" or (args.horizon == "auto" and measured_well):
        used = {True: "the calibration's (tape test)", False: "the calibration's"}[
            calibration.fitted
        ]
        if calibration.horizon_source == "lanes" and not calibration.fitted:
            used = "the calibration's (from the lane lines)"
    elif args.horizon == "auto":
        if measured is None:
            used = "the calibration's (not measured: run python -m dms.road_horizon)"
        else:
            calibration.horizon_y = measured
            used = (
                "measured from the traffic - rough, and too high at night (lights make "
                "boxes wider); better: python -m dms.road_horizon " + name + " --save"
            )
    else:
        try:
            calibration.horizon_y, used = float(args.horizon), "given with --horizon"
        except ValueError:
            parser.error("--horizon must be auto, calibration or a row number")
    print(f"Horizon     : row {calibration.horizon_y:.0f} ({used}); traffic: {traffic}")

    tracker, rule = LeadTracker(calibration, settings), FollowingRule(settings)
    gaps: list[float] = []
    distances: list[float] = []
    step, next_t = 1.0 / args.fps, -1e9
    for t in times:
        if t + 1e-6 < next_t:
            continue  # thinned to --fps pictures a second, as live
        next_t = t + step
        i = bisect.bisect_right(trace.times, t) - 1  # the newest speed known at t
        speed = trace.speeds[i] if i >= 0 else None
        lead = tracker.update(t, boxes.get(t, []))
        d = lead.distance_m if lead is not None else None
        for line in rule.update(t, d, speed):
            print(f"  {t:8.1f} s   {line}")
        if d is not None and speed is not None and speed >= settings.min_speed_kmh:
            gaps.append(d / (speed / 3.6))
            distances.append(d)
    for line in rule.finish(times[-1] if times else 0.0):
        print(f"  (end)        {line}")
    print(f"Lead car    : {rule.summary()}")
    if gaps:
        shares = ", ".join(
            f"<{g:g} s {100 * sum(x < g for x in gaps) / len(gaps):.0f} %"
            for g in (0.8, 1.0, 1.5, 2.0)
        )
        far = sorted(distances)[int(0.9 * (len(distances) - 1))]
        print(f"Gaps        : {shares} (of {len(gaps)} pictures); 90 % of cars within {far:.0f} m")
    print(f"Events      : {len(rule.events)}")
    for e in rule.events:
        print(f"  {e.start_s:8.1f} s   {e.line()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
