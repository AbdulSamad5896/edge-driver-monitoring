"""Stop signs in a recorded drive (0.9.9 part 3): the rolling-stop rule on the saved files.

    python -m dms.stop_replay drive95
    python -m dms.stop_replay drive44 --crop-x 320     a drive from before 2026-11-30

It needs the road model's boxes (recordings/driveN_road_objects.csv: the live road model,
or `python -m dms.road_replay driveN`) and the drive's speed (recordings/driveN_signals.csv).
Drives from this update on also have recordings/driveN_stop_signs.csv with each sign's
colour; older drives have no colour, so their orange work-zone signs are not filtered out
(their results say so).

It prints every stop sign the rule judged (full stop / ROLLING_STOP / not judged), the
looks that did not count and why, and a summary. Nothing is written, nothing is changed.
Exit code: 0 = done, 1 = a file is missing or cannot be read, 2 = wrong options.

--crop-x: where the road model's 640x640 crop started (x). A sign box touching the crop's
edge is cut, too narrow for a distance. Default: from the calibration (center_x - 320);
drives before the horizon was saved (2026-11-30) used 320.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from dms.road_geometry import CALIBRATION_PATH, lens_of, load_calibration
from dms.road_share import CROP, crop_origin
from dms.stop_signs import STOP_SIGN, SignColour, SignLook, StopRule, StopSettings


def read_looks(
    objects: Path, colours: dict[tuple[float, float], SignColour], crop_x: int
) -> dict[float, list[SignLook]]:
    """Road time -> the stop-sign looks of that road run (colour if the drive logged it)."""
    out: dict[float, list[SignLook]] = {}
    with objects.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["label"] != STOP_SIGN:
                continue
            t = float(row["t"])
            box = (float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"]))
            cut = box[0] <= crop_x + 2 or box[2] >= crop_x + CROP - 2
            colour = colours.get((round(t, 3), round(box[0])))
            out.setdefault(t, []).append(SignLook(t, float(row["score"]), box, colour, cut))
    return out


def read_colours(path: Path) -> dict[tuple[float, float], SignColour]:
    """driveN_stop_signs.csv (live drives from 0.9.9 part 3): (t, x1) -> colour."""
    out: dict[tuple[float, float], SignColour] = {}
    if not path.is_file():
        return out
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key = (round(float(row["t"]), 3), round(float(row["x1"])))
            out[key] = SignColour(float(row["colourful"]), float(row["hue"]))
    return out


def read_speeds(path: Path) -> list[tuple[float, float | None]]:
    """Every driver picture's time and OBD speed (None when the speed was not LIVE)."""
    out: list[tuple[float, float | None]] = []
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            value = row.get("speed_kmh") or ""
            live = row.get("vehicle") == "LIVE" and value != ""
            out.append((float(row["t"]), float(value) if live else None))
    return out


def run(
    looks: dict[float, list[SignLook]],
    speeds: list[tuple[float, float | None]],
    rule: StopRule,
) -> list[str]:
    """Feed both in time order (as the live drive does) -> the lines."""
    lines: list[str] = []
    timeline: list[tuple[float, int, object]] = [(t, 1, v) for t, v in speeds]
    timeline += [(t, 0, x) for t, x in looks.items()]
    timeline.sort(key=lambda e: (e[0], e[1]))
    speed: float | None = None
    for t, kind, value in timeline:
        if kind == 1:
            speed = value  # type: ignore[assignment]
            new = rule.speed(t, speed)
        else:
            new = rule.look(t, value, speed)  # type: ignore[arg-type]
        lines += [f"  {t:7.2f} s   {x}" for x in new]
    if timeline:
        rule.finish(timeline[-1][0])
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m dms.stop_replay",
        description="Stop signs and rolling stops in a recorded drive.",
    )
    parser.add_argument("drive", help="the drive's name, e.g. drive95")
    parser.add_argument("--folder", type=Path, default=Path("recordings"))
    parser.add_argument("--calibration", type=Path, default=CALIBRATION_PATH)
    parser.add_argument("--crop-x", type=int, default=None, help="the crop's left edge (x)")
    parser.add_argument("--stopped", type=float, default=StopSettings.stopped_kmh,
                        help="a full stop: the lowest speed at or below this (km/h)")  # fmt: skip
    args = parser.parse_args(argv)
    if args.stopped < 0:
        parser.error("--stopped must be 0 or more")
    folder, name = args.folder, args.drive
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
        camera_json = folder / f"{name}_road" / "camera.json"
        if camera_json.is_file():
            calibration.use_lens(lens_of(str(json.loads(camera_json.read_text()).get("model"))))
        crop_x = args.crop_x
        if crop_x is None:
            crop_x = crop_origin(
                calibration.width, calibration.height, calibration.center_x,
                calibration.horizon_y,
            )[0]  # fmt: skip
        colours = read_colours(folder / f"{name}_stop_signs.csv")
        looks = read_looks(objects, colours, crop_x)
        speeds = read_speeds(signals)
    except (OSError, ValueError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    settings = StopSettings(stopped_kmh=args.stopped)
    rule = StopRule(calibration.focal_px, calibration.center_x, settings)
    print(f"Drive       : {name} - {sum(len(v) for v in looks.values())} stop-sign looks, "
          f"{len(speeds)} speed readings")  # fmt: skip
    print(f"Camera      : {calibration.lens} lens, f {calibration.focal_px:.0f} px, middle "
          f"column {calibration.center_x:.0f}, crop from x {crop_x}")  # fmt: skip
    colour_note = (
        "logged (orange work-zone signs filtered)"
        if colours
        else (
            "not logged - this drive is older than 0.9.9 part 3: orange work-zone signs are NOT "
            "filtered"
        )
    )
    print(f"Colour      : {colour_note}")
    for line in run(looks, speeds, rule):
        print(line)
    print(f"Stop signs  : {rule.summary()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
