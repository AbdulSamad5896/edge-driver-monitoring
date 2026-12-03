"""Save camera pictures for labelling: your own training data (Stage 4).

Public datasets are photos from phones and dashcams - colour, other angles, other cars.
Our camera is a NoIR wide-angle lens on the dashboard, often in infrared light. A model sees
best what looks like its training pictures, so the most valuable pictures are ones from THIS
camera in THIS car. This program saves one picture every --every seconds (camera time):

    python -m dms.collect_images --seconds 300 --every 1 --out datasets/own/images
    python -m dms.collect_images --simulated --seconds 3 --out /tmp/test_images

The pictures show faces: they stay in datasets/, which git ignores, and must never be
uploaded to a public website (see the guide, Part 9).
Exit code: 0 = pictures saved, 1 = camera error or nothing saved, 2 = wrong options.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import cv2

from dms.camera import CameraError, CameraSettings, Frame, open_camera
from dms.camera_benchmark import run_benchmark
from dms.face_benchmark import DEFAULT_LENS_POSITION, parse_lens_position

NANOSECONDS_PER_SECOND = 1_000_000_000
JPEG_QUALITY = 95  # high: the pictures are training data, small artefacts matter


class PictureSaver:
    """Called with every frame; saves one every `every_s` seconds of camera time."""

    def __init__(self, folder: Path, every_s: float, prefix: str) -> None:
        self.folder = folder
        self.every_s = every_s
        self.prefix = prefix
        self.saved: list[Path] = []
        self._next_ns: int | None = None

    def __call__(self, frame: Frame) -> None:
        if self._next_ns is not None and frame.timestamp_ns < self._next_ns:
            return
        path = self.folder / f"{self.prefix}_{len(self.saved):05d}.jpg"
        if not cv2.imwrite(str(path), frame.image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
            raise CameraError(f"could not write {path} - is the disk full?")
        self.saved.append(path)
        # The next picture is due one interval after THIS frame's time.
        self._next_ns = frame.timestamp_ns + round(self.every_s * NANOSECONDS_PER_SECOND)

    def progress_text(self) -> str:
        return f"saved {len(self.saved)}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Save camera pictures for labelling.")
    parser.add_argument("--seconds", type=float, default=300.0, help="how long to run (300)")
    parser.add_argument("--every", type=float, default=1.0, help="seconds between pictures (1)")
    parser.add_argument("--out", type=Path, default=Path("datasets/own/images"), help="folder")
    parser.add_argument(
        "--lens-position",
        type=parse_lens_position,
        default=DEFAULT_LENS_POSITION,
        help="fixed focus in dioptres = 1 / metres (1.5), or none",
    )
    parser.add_argument("--simulated", action="store_true", help="FakeCamera, no hardware")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.seconds <= 0 or args.every <= 0:
        parser.error("--seconds and --every must be positive")
    try:
        settings = CameraSettings(lens_position=args.lens_position)
    except ValueError as error:
        parser.error(str(error))

    args.out.mkdir(parents=True, exist_ok=True)
    # The start time in every name: a second session never overwrites the first one.
    saver = PictureSaver(args.out, args.every, f"img_{datetime.now():%Y%m%d-%H%M%S}")
    camera = open_camera(settings, fake=args.simulated)
    try:
        with camera:
            print(f"Camera started: {camera.describe()}")
            print(f"Saving one picture every {args.every:g} s for {args.seconds:g} s ...")
            run_benchmark(camera, args.seconds, on_frame=saver, extra_progress=saver.progress_text)
    except CameraError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    print(f"\nSaved {len(saver.saved)} pictures in {args.out}/")
    return 0 if saver.saved else 1


if __name__ == "__main__":
    sys.exit(main())
