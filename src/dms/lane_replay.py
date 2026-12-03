"""Lane lines and lane departures in a recorded drive (0.9.9 part 5).

    python -m dms.lane_replay drive95                      the road video, 5 looks a second
    python -m dms.lane_replay drive95 --from 600 --to 900  only those seconds of the drive
    python -m dms.lane_replay drive97 --log                drives from part 5 on: the lanes
                                                           the live drive logged (fast)
    python -m dms.lane_replay drive95 --no-autocal         part 6: the calibration file
                                                           only (default: it corrects itself
                                                           from the lane lines, as live)

It runs the same lane finder and the same rule as a live drive (on the same 640x640 crop,
from your calibration) with the drive's OBD speed, and prints every lane change, every
LANE_DEPARTURE, how often the lines were found, and the time per look. Nothing is written,
nothing is changed. Exit code: 0 = done, 1 = files missing / unreadable, 2 = wrong options.

The road video stays on the Pi (it is not in the send packs), so run this on the Pi.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from dms.lane_finder import LaneLine, Lanes, TopView, find_lanes
from dms.lane_rule import LaneRule, LaneSettings
from dms.road_autocal import AutoCalibration
from dms.road_geometry import CALIBRATION_PATH, lens_of, load_calibration
from dms.road_replay import decode, read_frames
from dms.road_share import CROP, crop_origin
from dms.stop_replay import read_speeds


def speed_at(
    speeds: list[tuple[float, float | None]], times: list[float], t: float
) -> float | None:
    i = min(bisect.bisect_left(times, t), len(times) - 1)
    return speeds[i][1] if speeds else None


def from_log(path: Path) -> list[tuple[float, Lanes]]:
    out = []
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            left = right = None
            # part 6 logs have the slopes too (older logs: 0 - the glare check cannot work)
            if row["left_m"]:
                slope = float(row.get("left_slope") or 0.0)
                left = LaneLine(float(row["left_m"]), slope, int(row["left_bands"] or 0))
            if row["right_m"]:
                slope = float(row.get("right_slope") or 0.0)
                right = LaneLine(float(row["right_m"]), slope, int(row["right_bands"] or 0))
            out.append((float(row["t"]), Lanes(left, right)))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m dms.lane_replay", description="Lane departures in a recorded drive."
    )
    parser.add_argument("drive", help="the drive's name, e.g. drive95")
    parser.add_argument("--folder", type=Path, default=Path("recordings"))
    parser.add_argument("--calibration", type=Path, default=CALIBRATION_PATH)
    parser.add_argument("--from", dest="start", type=float, default=0.0, help="seconds")
    parser.add_argument("--to", dest="end", type=float, default=1e9, help="seconds")
    parser.add_argument("--every", type=int, default=3,
                        help="every Nth road picture (3 = 5 a second, as live)")  # fmt: skip
    parser.add_argument("--log", action="store_true", help="use driveN_lanes.csv, no video")
    parser.add_argument("--min-speed", type=float, default=LaneSettings.min_speed_kmh)
    parser.add_argument(
        "--no-autocal", action="store_true",
        help="part 6: keep the calibration file's values (no self-correction)",
    )  # fmt: skip
    args = parser.parse_args(argv)
    if args.every < 1 or args.end <= args.start:
        parser.error("--every must be 1 or more, --to after --from")
    name, folder = args.drive, args.folder
    signals = folder / f"{name}_signals.csv"
    if not signals.is_file():
        print(f"ERROR: {signals} not found", file=sys.stderr)
        return 1
    speeds = read_speeds(signals)
    times = [t for t, _ in speeds]
    rule = LaneRule(LaneSettings(min_speed_kmh=args.min_speed))
    lines: list[str] = []
    looks: list[tuple[float, Lanes]] = []
    ms: list[float] = []
    autocal: AutoCalibration | None = None
    if args.log:
        log = folder / f"{name}_lanes.csv"
        if not log.is_file():
            print(f"ERROR: {log} not found (drives from 0.9.9 part 5 on)", file=sys.stderr)
            return 1
        looks = [x for x in from_log(log) if args.start <= x[0] <= args.end]
    else:
        video = folder / f"{name}_road"
        try:
            calibration = load_calibration(args.calibration)
            camera = video / "camera.json"
            if camera.is_file():
                calibration.use_lens(lens_of(str(json.loads(camera.read_text()).get("model"))))
            every = read_frames(video)
            inside = [f for f in every if args.start <= f[2] <= args.end]
            # whole segments: the decoder reads a segment from its first picture
            segments = {f[1] for f in inside}
            frames = [f for f in every if f[1] in segments]
        except (OSError, ValueError, KeyError) as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return 1
        if not inside or calibration.camera_height_m is None:
            print("ERROR: no road video in that time, or no camera height in the "
                  "calibration", file=sys.stderr)  # fmt: skip
            return 1
        x0, y0 = crop_origin(calibration.width, calibration.height, calibration.center_x,
                             calibration.horizon_y)  # fmt: skip
        if not args.no_autocal:  # part 6: as live, from the calibration file (not the state)
            autocal = AutoCalibration(calibration, path=None)
        key: tuple[float, ...] = ()
        view = None
        keep = {f[0] for f in inside[:: args.every]}
        print(f"Road video  : {len(inside)} pictures, 1 in {args.every} looked at, crop from "
              f"({x0}, {y0}), {calibration.lens} lens")  # fmt: skip
        for t, number, image in decode(video, frames):
            if image is None or number not in keep:
                continue
            c = calibration
            assert c.camera_height_m is not None
            if (c.horizon_y, c.center_x, c.camera_height_m) != key:  # (auto-)calibration moved
                key = (c.horizon_y, c.center_x, c.camera_height_m)
                view = TopView(c.focal_px, c.horizon_y - y0, c.center_x - x0, c.camera_height_m)
            assert view is not None
            t0 = time.perf_counter()
            lanes = find_lanes(np.ascontiguousarray(image[y0 : y0 + CROP, x0 : x0 + CROP]), view)
            ms.append((time.perf_counter() - t0) * 1000)
            looks.append((t, lanes))
            speed = speed_at(speeds, times, t)
            new = rule.update(t, lanes, speed)
            moved = autocal.update(lanes, speed) if autocal is not None else None
            lines += [f"  {t:7.2f} s   {x}" for x in new + ([moved] if moved else [])]
    if args.log:
        for t, lanes in looks:
            new = rule.update(t, lanes, speed_at(speeds, times, t))
            lines += [f"  {t:7.2f} s   {x}" for x in new]
    for line in lines:
        print(line)
    widths = [x.width_m for _, x in looks if x.offset_m is not None]
    print(f"Looks       : {len(looks)}" + (f", {statistics.median(ms):.1f} ms each" if ms else ""))
    if widths:
        print(f"Lane width  : median {statistics.median(widths):.2f} m (typical lanes 3.0-3.75 m:"
              " a bigger number = the distances are a bit long until the tape test)")  # fmt: skip
    print(f"Lanes       : {rule.summary()}")
    if autocal is not None:
        print(f"Calibration : {autocal.describe()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
