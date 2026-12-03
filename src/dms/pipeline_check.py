"""Prove --pipeline on gives the SAME results, and measure how much faster it is (0.9.8).

    python -m dms.pipeline_check                  150 real pictures (driver monitor stopped)
    python -m dms.pipeline_check --pictures 300

What it does, step by step:

1. Takes N pictures from the driver camera into memory (150 pictures = 5 s, 415 MB).
2. Loads your models exactly as start_drive.sh does (scrfd_10g, the landmarks, dms_objects
   and yolov8s by turns, --object-every 2) and runs every picture through them ONE STEP
   AFTER THE OTHER - the way every drive so far worked. It notes every face box, every
   landmark and every object box, and the time.
3. Loads the models again, fresh, and runs the SAME pictures with the object model in its
   own lane (--pipeline on), through the same code driver_monitor uses (ModelSteps).
4. Compares the two, picture by picture, number by number, and prints the times.

    Results     : IDENTICAL - 150 of 150 pictures: every face, landmark and object the same
    One by one  : 30.9 ms per picture (models only)
    Side by side: 22.4 ms per picture (models only)  ->  8.5 ms less

Nothing is written, nothing is changed. Exit code: 0 = identical, 1 = different or an
error (camera, models), 2 = wrong options.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from typing import Any

import numpy as np

from dms import driver_monitor as dm
from dms.camera import CameraError, CameraSettings, Frame, open_camera
from dms.driver_view import DriverView
from dms.object_lane import ModelSteps

WARM_UP = 5


def fingerprint(looked: Any) -> tuple[Any, ...]:
    """Every number the models gave for one picture, exactly (no rounding)."""
    r = looked.result
    faces = tuple((tuple(f.box), float(f.score)) for f in getattr(r, "faces", ()) or ())
    driver = None
    if r.driver is not None:
        keypoints = np.ascontiguousarray(r.driver.keypoints).tobytes()
        driver = (tuple(r.driver.box), float(r.driver.score), keypoints)
    marks = None
    if r.landmarks is not None:
        marks = hashlib.sha256(np.ascontiguousarray(r.landmarks.points).tobytes()).hexdigest()
    objects = None
    if looked.objects is not None:
        objects = tuple(
            (d.label, float(d.score), tuple(float(v) for v in d.box))
            for d in looked.objects.detections
        )
    view = tuple(looked.view) if looked.view is not None else None
    used = tuple(looked.used) if looked.used is not None else None
    return (faces, driver, marks, view, used, objects)


def run_pass(
    frames: list[Frame], args: argparse.Namespace, seat: Any, pipeline: bool
) -> tuple[list[tuple[Any, ...]], float]:
    """All pictures through fresh models; (fingerprints, ms per picture)."""
    prints: list[tuple[Any, ...]] = []
    warm = WARM_UP  # the first pictures are slow (the chip and caches warm up): not timed
    with dm.open_models(args, seat) as (analyzer, detector):  # fresh: nothing remembered
        steps = ModelSteps(analyzer, detector, DriverView(), args.object_every, pipeline)
        try:
            start = time.perf_counter()
            for i, frame in enumerate(frames):
                if i == warm:
                    start = time.perf_counter()
                prints += [fingerprint(x) for x in steps.push(frame)]
            prints += [fingerprint(x) for x in steps.flush()]
            elapsed = time.perf_counter() - start
        finally:
            steps.close()
    return prints, elapsed * 1000 / (len(frames) - warm)


def capture(n: int, fake: bool, settings: CameraSettings) -> list[Frame]:
    frames = []
    camera = open_camera(settings, fake=fake)
    with camera:
        for _ in range(n):
            frame = camera.read()
            frames.append(Frame(frame.image.copy(), frame.timestamp_ns, frame.index))
    return frames


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m dms.pipeline_check",
        description="--pipeline on vs off on the same real pictures: identical? how fast?",
    )
    parser.add_argument("--pictures", type=int, default=150, help="how many (150 = 5 s)")
    parser.add_argument("--simulated", action="store_true", help="FakeCamera + scripted models")
    own = parser.parse_args(argv)
    if not 10 <= own.pictures <= 600:
        parser.error("--pictures must be between 10 and 600")
    dm_argv = ["--object-every", "2", "--no-files"] + (["--simulated"] if own.simulated else [])
    args = dm.build_parser().parse_args(dm_argv)
    settings = dm.MonitorSettings()
    path = dm.settings_choice(args.settings)
    if path is not None:
        try:
            settings, _ = dm.load_settings(path)
        except dm.SettingsError as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return 1
    seat = dm.seat_for(args, settings)
    try:
        print(f"Pictures    : taking {own.pictures} from the driver camera ...")
        camera_settings = CameraSettings(fps=args.fps, lens_position=args.lens_position)
        frames = capture(own.pictures, own.simulated, camera_settings)
        print("One by one  : running the models one step after the other ...")
        before, ms_before = run_pass(frames, args, seat, pipeline=False)
        print("Side by side: running them again with the object model in its own lane ...")
        after, ms_after = run_pass(frames, args, seat, pipeline=True)
    except (CameraError, dm.ModelError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    same = sum(1 for a, b in zip(before, after, strict=False) if a == b)
    total = len(before)
    with_objects = sum(1 for p in before if p[5] is not None)
    with_face = sum(1 for p in before if p[1] is not None)
    print(
        f"Checked     : {total} pictures, a face on {with_face}, the object model on {with_objects}"
    )
    if same == total and len(after) == total:
        print(f"Results     : IDENTICAL - {same} of {total} pictures: every face, landmark and "
              "object the same")  # fmt: skip
        ok = True
    else:
        first = next(i for i, (a, b) in enumerate(zip(before, after, strict=False)) if a != b)
        print(f"Results     : DIFFERENT - {same} of {total} the same; the first difference at "
              f"picture {first}")  # fmt: skip
        ok = False
    print(f"One by one  : {ms_before:.1f} ms per picture (models only)")
    gain = ms_before - ms_after
    print(f"Side by side: {ms_after:.1f} ms per picture (models only)  ->  {gain:.1f} ms less")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
