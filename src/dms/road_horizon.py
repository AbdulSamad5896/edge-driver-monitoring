"""Measure the road camera's horizon from the lane lines of a recorded drive (update 0.9.9).

    python -m dms.road_horizon drive40                 measure and print (changes nothing)
    python -m dms.road_horizon drive40 --save          ... and save it in the calibration

Why. Every distance on the road comes from how far below the horizon a car's wheels touch
the road: D = f x H / (wheel row - horizon row). Near the horizon a few pixels are many
metres: with the camera 1.28 m up and the wide lens, a car whose wheels are 35 rows below
the horizon is 20 m away - if the horizon is 15 rows off, it is 14 m or 30 m. So the
horizon must be measured, not guessed.

How. Painted lane lines are parallel on the road. In the picture they meet in one point,
the "vanishing point", and it lies exactly on the horizon (for a flat road) and straight
ahead of the car (so it is also the column of "straight ahead"):

           horizon ----------*----------   <- the lines meet here
                            / \\
                           /   \\
                          /     \\         lane lines (straight lines in the picture)

For one picture every 2 s it finds straight edges in the road part of the picture (Canny
edges + Hough lines, two classic OpenCV tools), pairs each line leaning left with each
line leaning right, and computes where they cross. The median of hundreds of crossings
is the vanishing point; the spread (IQR, the middle half) says how sure it is.

Drive 40 (night, Camera Module 3 Wide): row 487, column 665 of 1280 x 720 - the camera
points 13 degrees up and 3 degrees to the right. The tape test, once done, wins over this.

Exit code: 0 = measured, 1 = no video / not enough lane lines / bad files, 2 = wrong options.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from dms.road_geometry import (
    CALIBRATION_PATH,
    lens_of,
    load_calibration,
    save_calibration,
)

MIN_CROSSINGS = 100
MIN_PICTURES = 10
MAX_SPREAD_PX = 12.0  # the middle half of the crossings within 12 rows: a clear answer


@dataclass(frozen=True)
class VanishingPoint:
    row: float
    column: float
    spread_px: float  # interquartile range of the rows
    crossings: int
    pictures: int  # pictures that gave at least one crossing
    looked_at: int

    @property
    def clear(self) -> bool:
        return (
            self.crossings >= MIN_CROSSINGS
            and self.pictures >= MIN_PICTURES
            and self.spread_px <= MAX_SPREAD_PX
        )


def crossings(image: np.ndarray) -> list[tuple[float, float]]:
    """Where the lines leaning left meet the lines leaning right, in one picture."""
    height, width = image.shape[:2]
    top, bottom = int(0.55 * height), int(0.96 * height)  # the road; not the bonnet
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[top:bottom]
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 60, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 40, minLineLength=40, maxLineGap=20)
    if lines is None:
        return []
    left: list[tuple[float, float, float]] = []  # (x, y, slope) of a point on the line
    right: list[tuple[float, float, float]] = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4).astype(float):
        if x2 == x1:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if 0.3 < abs(slope) < 3.0:  # not flat (shadows, the bonnet), not upright (poles)
            (left if slope < 0 else right).append((x1, y1 + top, slope))
    out = []
    for xa, ya, sa in left:
        for xb, yb, sb in right:
            x = (yb - ya + sa * xa - sb * xb) / (sa - sb)
            y = ya + sa * (x - xa)
            if 0.3 * width < x < 0.7 * width and 0.3 * height < y < 0.8 * height:
                out.append((x, y))
    return out


def measure(pictures: list[np.ndarray]) -> VanishingPoint | None:
    rows: list[float] = []
    columns: list[float] = []
    useful = 0
    for image in pictures:
        found = crossings(image)
        if found:
            useful += 1
        for x, y in found:
            columns.append(x)
            rows.append(y)
    if not rows:
        return None
    q = statistics.quantiles(rows, n=4) if len(rows) >= 2 else [rows[0], rows[0], rows[0]]
    return VanishingPoint(
        statistics.median(rows), statistics.median(columns), q[2] - q[0], len(rows), useful,
        len(pictures),
    )  # fmt: skip


def sample_pictures(folder: Path, every_s: float, limit: int) -> list[np.ndarray]:
    """One picture every `every_s` seconds of the recorded road video (at most `limit`)."""
    pictures: list[np.ndarray] = []
    for segment in sorted(folder.glob("seg_*.mkv")):
        video = cv2.VideoCapture(str(segment))
        fps = video.get(cv2.CAP_PROP_FPS) or 15.0
        step = max(1, round(every_s * fps))
        index = 0
        while len(pictures) < limit:
            ok = video.grab()  # grab without decoding: fast for the pictures we skip
            if not ok:
                break
            if index % step == 0:
                ok, image = video.retrieve()
                if ok and image is not None:
                    pictures.append(image)
            index += 1
        video.release()
        if len(pictures) >= limit:
            break
    return pictures


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m dms.road_horizon",
        description="The road camera's horizon and straight-ahead column, from lane lines.",
    )
    parser.add_argument("drive", help="the drive's name, e.g. drive40")
    parser.add_argument("--folder", type=Path, default=Path("recordings"), help="(recordings)")
    parser.add_argument("--calibration", type=Path, default=CALIBRATION_PATH)
    parser.add_argument("--every", type=float, default=2.0, help="one picture every N s (2)")
    parser.add_argument("--max", type=int, default=600, help="at most this many pictures (600)")
    parser.add_argument(
        "--lens", choices=("auto", "wide", "standard"), default="auto", help="for the angles"
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="save the horizon row and straight-ahead column in the calibration file "
        "(never over a tape test; only a clear measurement)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.every <= 0 or args.max < 1:
        parser.error("--every must be positive and --max at least 1")
    folder = args.folder / f"{args.drive}_road"
    if not any(folder.glob("seg_*.mkv")):
        print(f"ERROR: no road video in {folder} (seg_*.mkv)", file=sys.stderr)
        return 1
    try:
        calibration = load_calibration(args.calibration)
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    lens = args.lens
    camera_json = folder / "camera.json"
    if lens == "auto" and camera_json.is_file():
        lens = lens_of(str(json.loads(camera_json.read_text()).get("model", "")))
    if lens != "auto":
        calibration.use_lens(lens)

    pictures = sample_pictures(folder, args.every, args.max)
    if not pictures:
        print(f"ERROR: could not read the video in {folder}", file=sys.stderr)
        return 1
    height, width = pictures[0].shape[:2]
    point = measure(pictures)
    if point is None:
        print(f"Lane lines : none found in {len(pictures)} pictures - drive on a marked road")
        return 1
    focal = calibration.focal_px * width / calibration.width
    tilt = math.degrees(math.atan((point.row - height / 2) / focal))
    yaw = math.degrees(math.atan((point.column - width / 2) / focal))
    print(f"Pictures   : {len(pictures)} looked at, {point.pictures} with lane lines")
    print(
        f"Horizon    : row {point.row:.0f} of {height} (middle half within "
        f"{point.spread_px:.0f} rows; {point.crossings} line crossings)"
    )
    print(f"Ahead      : column {point.column:.0f} of {width}")
    up = "up" if tilt > 0 else "down"
    side = "right" if yaw > 0 else "left"
    print(
        f"Camera     : points {abs(tilt):.1f} deg {up} and {abs(yaw):.1f} deg to the {side} "
        f"({lens if lens != 'auto' else calibration.lens} lens, f {focal:.0f} px)"
    )
    if abs(tilt) > 5:
        print(
            "Advice     : tilt the road camera so the horizon sits near the middle row "
            f"({height // 2}): more road, less sky, steadier distances"
        )
    print(f"Calibration: now row {calibration.horizon_y:.0f}, column {calibration.center_x:.0f}")
    if not point.clear:
        print(
            f"Result     : NOT CLEAR - need {MIN_CROSSINGS}+ crossings from {MIN_PICTURES}+ "
            f"pictures within {MAX_SPREAD_PX:g} rows; record a drive on a marked road"
        )
        return 1
    if not args.save:
        print("Result     : CLEAR - add --save to put it in the calibration")
        return 0
    if calibration.fitted:
        print("Result     : CLEAR - not saved: the tape test's horizon is kept (it is better)")
        return 0
    if (width, height) != (calibration.width, calibration.height):
        size = f"{calibration.width}x{calibration.height}"
        print(f"ERROR: the video is {width}x{height}, the calibration {size}")
        return 1
    calibration.horizon_y, calibration.center_x = round(point.row, 1), round(point.column, 1)
    calibration.horizon_source = "lanes"
    save_calibration(calibration, args.calibration)
    print(f"Result     : CLEAR - saved in {args.calibration}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
