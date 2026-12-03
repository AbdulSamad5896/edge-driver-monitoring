"""Pictures of your chest with the belt ON and OFF - the belt checker's lessons (belt update).

    python -m dms.belt_collect --name white-jacket-night      # about 4 minutes, PARKED
    python -m dms.belt_collect --name white-jacket-night --preview   # follow it on the phone
    python -m dms.belt_collect --simulated --audio none --phase-seconds 3 --rounds 1  # desk

The belt checker (belt_checker.py) learns from examples, and the best examples are pictures
from YOUR camera, in YOUR car, on YOUR clothes. This program takes them - parked, because
you take the belt off. Beeps (and the phone page, with --preview) tell you what to do:

    step      seconds   you                                         pictures
    ready        10     sit as you drive, belt ON                   none
    belt_on      40     belt on; move as when driving               labelled "on"
    belt_off     40     belt OFF, let it roll back; the same moves  labelled "off"
    ... belt_on and belt_off twice more (--rounds 3) - about 4 minutes in all

Moving matters: look at each mirror, hands on the wheel at different places, lean back, lean
forward, reach for the radio. The checker must learn "belt" from "no belt" in every pose you
drive in - not from one pose. The first 4 seconds of each step are not used (you are still
buckling), nor the last second.

Every 0.4 s it saves the chest area (belt_checker.cut_patch) as a small grey picture, and its
label, into recordings/belt/<name>/:

    00001_on.png ... 00512_off.png   128 x 128 grey pictures of the chest
    labels.csv                        file, label, time, step, face box, chest light
    step_02_on.jpg, step_03_off.jpg   one whole camera picture per step, the chest drawn in
    session.json                      what, when, how many

One run = one SESSION: one outfit in one light. The checker is tested on sessions it never
saw (belt_train.py), so make several: different jackets and shirts, by day and by night.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from dms import __version__
from dms.behaviours import ZoneSettings, torso_zone, zone_light
from dms.belt_checker import SAVE_SIZE, chest_box, cut_patch
from dms.camera import Frame
from dms.driver_view import view_box
from dms.face_pipeline import FaceResult

DEFAULT_FOLDER = Path("recordings/belt")
SKIP_START_S = 4.0  # buckling or unbuckling: not a picture of either
SKIP_END_S = 1.0
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$")  # a safe folder name


@dataclass(frozen=True)
class Step:
    name: str
    seconds: float
    prompt: str
    label: str | None  # "on", "off" or None (no pictures)


def plan(rounds: int = 3, phase_s: float = 40.0, ready_s: float = 10.0) -> list[Step]:
    """ready, then belt on / belt off `rounds` times."""
    steps = [Step("ready", ready_s, "Parked. Sit as you drive, belt ON. Starting soon.", None)]
    for _ in range(rounds):
        steps.append(
            Step(
                "belt_on",
                phase_s,
                "Belt ON. Move as when driving: mirrors, hands on the wheel, lean back.",
                "on",
            )
        )
        steps.append(
            Step(
                "belt_off",
                phase_s,
                "Belt OFF - let it roll back. The same moves: mirrors, wheel, lean back.",
                "off",
            )
        )
    return steps


def step_at(steps: list[Step], t: float) -> tuple[int, float, float]:
    """(index, start s, end s) of the step running at t; past the end: the last one."""
    start = 0.0
    for index, step in enumerate(steps):
        if t < start + step.seconds:
            return index, start, start + step.seconds
        start += step.seconds
    return len(steps) - 1, start - steps[-1].seconds, start


class Collector:
    """Turns frames into labelled chest pictures in one session folder.

    Kept apart from the camera, so the tests can feed it made-up frames.
    """

    def __init__(self, folder: Path, steps: list[Step], every_s: float = 0.4) -> None:
        self.folder = folder
        self.steps = steps
        self.every_s = every_s
        self.zones = ZoneSettings()
        self.rows: list[dict[str, Any]] = []
        self.frames = 0
        self.faces = 0
        self._last_saved: float | None = None
        self._step_pictures: set[int] = set()  # steps whose whole picture is saved
        folder.mkdir(parents=True)  # a new folder: never mix two sessions (exists = error)
        (folder / "view").mkdir()  # update 0.7.10: the driver-view squares

    def total_s(self) -> float:
        return sum(step.seconds for step in self.steps)

    def process(self, t: float, image: np.ndarray, result: FaceResult) -> str | None:
        """One frame at t seconds. Returns the saved picture's file name, or None."""
        self.frames += 1
        face = result.driver
        if face is None:
            return None
        self.faces += 1
        index, start, end = step_at(self.steps, t)
        step = self.steps[index]
        if step.label is None or not start + SKIP_START_S <= t < end - SKIP_END_S:
            return None
        box = chest_box(face.box, self.zones)
        if index not in self._step_pictures and t >= (start + end) / 2:  # the middle
            self._step_pictures.add(index)
            whole = image.copy()
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            cv2.rectangle(whole, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.imwrite(str(self.folder / f"step_{index:02d}_{step.label}.jpg"), whole)
        if self._last_saved is not None and t - self._last_saved < self.every_s:
            return None
        self._last_saved = t
        name = f"{len(self.rows) + 1:05d}_{step.label}.png"
        cv2.imwrite(str(self.folder / name), cut_patch(image, box, SAVE_SIZE))
        frame_size = (image.shape[1], image.shape[0])
        # Update 0.7.10: also the driver view (driver_view.py) - the square around the driver
        # at full camera size, in colour: what the new belt network learns from. In it the
        # strap is plainly visible from the shoulder down, in daylight too (drives 16-18).
        x1, y1, x2, y2 = view_box(face.box, frame_size)
        view_name = f"view/{len(self.rows) + 1:05d}_{step.label}.jpg"
        cv2.imwrite(
            str(self.folder / view_name), image[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, 90]
        )
        brightness, contrast = zone_light(image, torso_zone(face, frame_size, self.zones))
        self.rows.append(
            {
                "file": name,
                "label": step.label,
                "t": round(t, 3),
                "step": index,
                "face_x1": round(face.box[0], 1),
                "face_y1": round(face.box[1], 1),
                "face_x2": round(face.box[2], 1),
                "face_y2": round(face.box[3], 1),
                "brightness": round(brightness, 1),
                "contrast": round(contrast, 1),
                "view": view_name,
            }
        )
        return name

    def counts(self) -> dict[str, int]:
        return {label: sum(r["label"] == label for r in self.rows) for label in ("on", "off")}

    def finish(self, about: dict[str, Any]) -> Path:
        """Write labels.csv and session.json. Returns the folder."""
        fields = ["file", "label", "t", "step", "face_x1", "face_y1", "face_x2", "face_y2"]
        fields += ["brightness", "contrast", "view"]  # view: update 0.7.10
        with (self.folder / "labels.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.rows)
        light = [r["brightness"] for r in self.rows]
        session = {
            "name": self.folder.name,
            "made": datetime.now().isoformat(timespec="seconds"),
            "version": __version__,
            "pictures": self.counts(),
            "frames": self.frames,
            "face_found": round(self.faces / self.frames, 3) if self.frames else 0.0,
            "chest_brightness": round(float(np.median(light)), 1) if light else None,
            "steps": [[s.name, s.seconds] for s in self.steps],
            "every_s": self.every_s,
        } | about
        (self.folder / "session.json").write_text(json.dumps(session, indent=2) + "\n")
        return self.folder

    def report(self) -> str:
        on, off = self.counts()["on"], self.counts()["off"]
        found = 100 * self.faces / self.frames if self.frames else 0.0
        light = [r["brightness"] for r in self.rows]
        lines = [
            "",
            f"Session   : {self.folder}",
            f"Pictures  : {on} belt on, {off} belt off",
            f"Face found: {found:.1f} % of {self.frames} frames",
        ]
        if light:
            lines.append(f"Chest     : brightness {float(np.median(light)):.0f} (median, 0-255)")
        enough = on >= 100 and off >= 100
        lines.append(
            "Result    : "
            + (
                "OK - enough pictures of both"
                if enough
                else "TOO FEW - at least 100 of each are needed: was your face in the picture?"
            )
        )
        lines.append(
            "Next      : another outfit or light (a new --name), or train: python -m dms.belt_train"
        )
        return "\n".join(lines)


def step_info(collector: Collector, t: float, result: FaceResult) -> dict[str, Any]:
    """What the phone page shows: the step, its prompt, seconds left (calibrate's layout)."""
    from dms.preview import draw_info

    index, _, end = step_at(collector.steps, t)
    step = collector.steps[index]
    counts = collector.counts()
    return {
        "mode": "calibrate",
        "t": round(t, 1),
        "step": step.name,
        "prompt": f"{step.prompt}  ({counts['on']} on / {counts['off']} off saved)",
        "left_s": round(max(0.0, end - t), 1),
        "step_number": index + 1,
        "steps": len(collector.steps),
        "face": result.driver is not None,
        "conditions": [],
        "draw": draw_info(result, None, (), None),
    }


def run_live(args: argparse.Namespace, collector: Collector) -> None:
    """The camera and the face models; beeps at each step; every frame to the collector."""
    from dms import driver_monitor as dm
    from dms.calibrate import make_cue
    from dms.camera import CameraSettings, open_camera
    from dms.camera_benchmark import run_benchmark

    monitor_args = dm.build_parser().parse_args(
        (["--simulated"] if args.simulated else []) + ["--no-objects"]
    )
    camera_settings = CameraSettings(fps=monitor_args.fps)
    cue: Callable[[], None] = make_cue(args.audio)
    preview = None
    if args.preview is not None:
        from dms.preview import PreviewServer, PreviewSettings

        preview = PreviewServer(PreviewSettings(port=args.preview))
    preview_context: contextlib.AbstractContextManager[object] = (
        preview if preview is not None else contextlib.nullcontext()
    )
    t0: list[int] = []
    shown = [-1]
    with (
        dm.open_models(monitor_args) as (analyzer, _),
        preview_context,
        open_camera(camera_settings, fake=args.simulated) as camera,
    ):
        if preview is not None:
            print(f"Preview: {'  or  '.join(preview.addresses())}  (open it on your phone first)")
            if args.wait_for_phone and not args.simulated:
                input("Open the page on your phone, then press Enter here to start... ")
        total = collector.total_s()
        print(f"Belt pictures: {total:.0f} s, {len(collector.steps)} steps. PARKED only!")

        def process(frame: Frame) -> None:
            if not t0:
                t0.append(frame.timestamp_ns)
            t = (frame.timestamp_ns - t0[0]) / 1e9
            index, _, _ = step_at(collector.steps, t)
            if index != shown[0]:
                shown[0] = index
                cue()
                step = collector.steps[index]
                print(f"\n  [{t:5.1f} s] {step.prompt}  ({step.seconds:g} s)")
            result = analyzer.analyze(frame.image)
            collector.process(t, frame.image, result)
            if preview is not None and preview.wants_frame():
                preview.publish(frame.image, step_info(collector, t, result))

        run_benchmark(camera, total, on_frame=process, progress=lambda _line: None)
    cue()
    print("\n  Done - buckle up again before you drive.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Take labelled chest pictures, belt on and off (parked), for dms.belt_train."
    )
    parser.add_argument(
        "--name",
        default=None,
        help="this session's name, e.g. white-jacket-night (default: the date and time)",
    )
    parser.add_argument(
        "--folder", type=Path, default=DEFAULT_FOLDER, help=f"where (default {DEFAULT_FOLDER})"
    )
    parser.add_argument("--rounds", type=int, default=3, help="belt on + off this often (3)")
    parser.add_argument(
        "--phase-seconds", type=float, default=40.0, help="seconds per belt on / off step (40)"
    )
    parser.add_argument("--ready-seconds", type=float, default=10.0, help="to get ready (10)")
    parser.add_argument(
        "--every", type=float, default=0.4, help="seconds between two pictures (0.4)"
    )
    parser.add_argument(
        "--audio", default="auto", help="beeps: auto, paplay, pw-play, aplay, or none"
    )
    parser.add_argument("--simulated", action="store_true", help="FakeCamera + scripted driver")
    parser.add_argument(
        "--preview",
        type=int,
        nargs="?",
        const=8080,
        default=None,
        metavar="PORT",
        help="show the steps and the camera live on your phone (port 8080)",
    )
    parser.add_argument(
        "--no-wait",
        dest="wait_for_phone",
        action="store_false",
        help="with --preview: start at once, do not wait for Enter",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    name = args.name or datetime.now().strftime("session_%Y%m%d_%H%M%S")
    if not NAME.match(name):
        parser.error("--name: letters, digits, - and _ only (e.g. white-jacket-night)")
    if args.rounds < 1 or args.phase_seconds < SKIP_START_S + SKIP_END_S + 1 or args.every <= 0:
        parser.error("--rounds at least 1, --phase-seconds at least 6, --every above 0")
    folder = args.folder / name
    if folder.exists():
        parser.error(f"{folder} already exists - choose another --name (never mix sessions)")
    from dms.camera import CameraError
    from dms.inference import ModelError
    from dms.preview import PreviewError

    steps = plan(args.rounds, args.phase_seconds, args.ready_seconds)
    collector = Collector(folder, steps, args.every)
    try:
        run_live(args, collector)
    except (CameraError, ModelError, OSError, PreviewError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        collector.finish({"error": str(error)})
        return 1
    collector.finish({"simulated": args.simulated})
    print(collector.report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
