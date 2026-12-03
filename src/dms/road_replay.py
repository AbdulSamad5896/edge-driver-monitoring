"""Run the road model on a RECORDED drive (0.9.7 fix 2): the road part's work, done later.

Drive 40 showed that running the road model live costs the driver loop too much time
(18.6 % of the driver pictures dropped in the benchmark). Until the driver loop is made
faster (0.9.8), drives record ONLY the road video, and this program runs the model on it
afterwards - at home or parked, with the driver monitor stopped (one program at a time
can use the Hailo-8):

    python -m dms.road_replay drive41              the whole drive, 10 model runs a second
    python -m dms.road_replay drive40 --lens wide  a drive recorded before fix 2

What it does, picture by picture:
    recordings/drive41_road/seg_00000.mkv ...  the video, decoded with OpenCV
    recordings/drive41_road/frames.csv          picture number -> drive time t
    recordings/drive41_road/camera.json         which camera / lens (fix 2 writes it)
    -> the SAME code as the live road part (road_part.RoadPart.detect_picture)
    -> recordings/drive41_road.csv + drive41_road_objects.csv, the same columns as live

A live log that is already there is kept as drive41_road_live.csv (and _objects) - never
overwritten. The distances use config/road_calibration.json with the drive's lens.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from dms.camera import FakeCamera
from dms.inference import ModelError
from dms.object_detection import ObjectDetector
from dms.object_labels import COCO_LABELS
from dms.road_geometry import CALIBRATION_PATH, load_calibration
from dms.road_part import (
    DEFAULT_ROAD_MODEL,
    RoadPart,
    RoadSettings,
    road_camera_settings,
    scripted_road_model,
)


def read_frames(folder: Path) -> list[tuple[int, int, float]]:
    """frames.csv -> [(picture number, segment, t)]."""
    with (folder / "frames.csv").open(newline="", encoding="utf-8") as file:
        return [(int(r["frame"]), int(r["segment"]), float(r["t"])) for r in csv.DictReader(file)]


def decode(
    folder: Path, frames: list[tuple[int, int, float]]
) -> Iterator[tuple[float, int, np.ndarray | None]]:
    """(t, picture number, picture) for every picture in frames.csv, segment by segment.
    A missing or damaged segment gives (t, n, None) for its pictures - skipped, not fatal."""
    by_segment: dict[int, list[tuple[int, float]]] = {}
    for number, segment, t in frames:
        by_segment.setdefault(segment, []).append((number, t))
    for segment in sorted(by_segment):
        path = folder / f"seg_{segment:05d}.mkv"
        capture = cv2.VideoCapture(str(path)) if path.is_file() else None
        for number, t in by_segment[segment]:
            image = None
            if capture is not None and capture.isOpened():
                ok, picture = capture.read()
                image = picture if ok else None
            yield t, number, image
        if capture is not None:
            capture.release()


def keep_old_log(prefix: Path) -> list[str]:
    """A live log already there -> renamed *_live.csv (once). Returns what was renamed."""
    moved = []
    for suffix in ("_road.csv", "_road_objects.csv"):
        path = prefix.with_name(f"{prefix.name}{suffix}")
        live = prefix.with_name(f"{prefix.name}{suffix.replace('.csv', '_live.csv')}")
        if path.is_file() and not live.exists():
            path.rename(live)
            moved.append(f"{path.name} -> {live.name}")
    return moved


@contextmanager
def open_detector(args: argparse.Namespace) -> Iterator[ObjectDetector]:
    if args.simulated:
        yield ObjectDetector(scripted_road_model(args.fps), COCO_LABELS, 0.3, 40)
        return
    from dms.hailo_runtime import HailoDevice

    if not args.model.is_file():
        raise ModelError(f"road model {args.model} not found")
    with HailoDevice() as device:
        yield ObjectDetector(
            device.load(args.model), COCO_LABELS, score_threshold=0.3, max_objects=40
        )


def replay(args: argparse.Namespace) -> int:
    prefix = args.recordings / args.drive
    folder = prefix.with_name(f"{prefix.name}_road")
    if not (folder / "frames.csv").is_file():
        print(f"ERROR: no road video for {args.drive} ({folder}/frames.csv)", file=sys.stderr)
        return 1
    frames = read_frames(folder)
    camera_info = {}
    if (folder / "camera.json").is_file():
        camera_info = json.loads((folder / "camera.json").read_text())
    lens = args.lens or camera_info.get("lens") or "standard"
    calibration = load_calibration(args.calibration)
    calibration.use_lens(lens)
    segments = sorted(folder.glob("seg_*.mkv"))
    print(f"Road video    : {folder}/ - {len(frames)} pictures, {len(segments)} segments")
    source = "--lens" if args.lens else "camera.json" if camera_info else "default"
    print(f"Lens          : {lens} ({source})")
    print(f"Distance      : {calibration.describe()}")
    for line in keep_old_log(prefix):
        print(f"Kept          : {line}")
    with open_detector(args) as detector:
        print(f"Road model    : {detector.describe()}, {args.fps:g} runs per second of video")
        # the live road part, with a camera that is never started: only its model + logs
        part = RoadPart(
            FakeCamera(road_camera_settings()), detector, calibration, prefix,
            RoadSettings(detect_fps=args.fps),
        )  # fmt: skip
        part._open_logs(prefix)
        interval, next_t = 1.0 / args.fps, None
        missing, started, shown = 0, time.monotonic(), 0.0
        try:
            for t, number, image in decode(folder, frames):
                if next_t is not None and t < next_t - 1e-6:
                    continue
                if image is None:
                    missing += 1
                    continue
                part.detect_picture(image, t, number + 1)
                next_t = (next_t or t) + interval
                if next_t < t:  # a gap in the video: catch up
                    next_t = t + interval
                if t - shown >= 60:
                    shown = t
                    print(f"  {t:7.0f} s of video   {part.detections} model runs")
        finally:
            for file in part._files:
                file.close()
    took = time.monotonic() - started
    fps = part.detect_fps()
    print(
        f"Done          : {part.detections} model runs ({fps or 0:.1f} per second of video) "
        f"in {took:.0f} s; model {part.model_ms.mean:.1f} ms each"
    )
    seen = ", ".join(f"{k} {v}" for k, v in sorted(part.labels_seen.items())) or "nothing"
    print(f"Road objects  : {seen}")
    print(f"Car ahead     : in {part.lead_frames} of {part.detections} model runs")
    if missing:
        print(f"Missing       : {missing} pictures (missing or damaged segments) skipped")
    print(f"Files         : {prefix.name}_road.csv, {prefix.name}_road_objects.csv")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="0.9.7 fix 2: the road model on a recorded drive")
    parser.add_argument("drive", help="the drive's name, e.g. drive41")
    parser.add_argument("--fps", type=float, default=10.0, help="model runs per second of video")
    parser.add_argument("--lens", choices=("standard", "wide"), help="override the drive's lens")
    parser.add_argument("--model", type=Path, default=DEFAULT_ROAD_MODEL, help="the road model")
    parser.add_argument("--recordings", type=Path, default=Path("recordings"))
    parser.add_argument("--calibration", type=Path, default=CALIBRATION_PATH)
    parser.add_argument("--simulated", action="store_true", help="a scripted model (tests)")
    args = parser.parse_args(argv)
    if not 1 <= args.fps <= 15:
        parser.error("--fps must be between 1 and 15")
    try:
        return replay(args)
    except (ModelError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        print("Is the driver monitor running? Stop it first: pkill -f dms.driver_monitor")
        return 1


if __name__ == "__main__":
    sys.exit(main())
