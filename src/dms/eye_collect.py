"""Pictures of your eyes, open and closed, in every pose you drive in (update 0.7.8).

    python -m dms.eye_collect --name day-1                 # about 3.5 minutes, PARKED
    python -m dms.eye_collect --name night-1 --preview     # follow the steps on the phone
    python -m dms.eye_collect --name day-3 --steps down    # looking DOWN vs closed (0.7.16)
    python -m dms.eye_collect --simulated --audio none --rounds 1 --seconds-scale 0.3  # desk

Why: the eye-openness number (EAR) cannot tell closed eyes from lowered ones in your car -
in your calibrations "eyes closed" and "looking at the gauges" measured the same. The fix
is a network that looks at a PICTURE of each eye (eye_state.py). Whether it works on YOUR
eyes, through YOUR camera, in YOUR car's light, can only be tested on pictures of your eyes
with known answers. This program takes them - parked, because you close your eyes.

A beep starts every step; the terminal (and the phone page with --preview) says what to do.
One round of 95 s (--rounds 2, the default: twice - about 3.5 minutes in all):

    step               s   you                                               label
    road_open         15   look at the road, eyes open, blink normally       open
    closed             5   close your eyes                                   closed
    gauges_open       10   look down at the speedometer with your EYES       open
    closed             5   close your eyes                                   closed
    head_back_open    12   rest your head back on the headrest, eyes on road open
    head_back_closed   6   the same, eyes closed                              closed
    chin_down_open    10   chin down, eyes up at the road                    open
    chin_down_closed   6   the same, eyes closed                              closed
    squint_open        8   squint as in bright sun - still seeing            open
    mirrors_open      10   look at each mirror                               open
    slow_blinks        8   blink slowly                                      (none)

--steps down (0.7.16): one round of 92 s (two: about 3 minutes) - looking DOWN with open
eyes, each with a twin step with the eyes CLOSED and the head held the same way:

    step               s   you                                               label
    road_open          8   look at the road                                  open
    hands_down        10   look down at your hands in your lap               open
    hands_closed       6   head the same, eyes closed                        closed
    phone_down        10   read your phone low in your lap                   open
    phone_closed       6   head the same, eyes closed                        closed
    road_closed        5   look at the road, eyes closed                     closed
    chest_down        10   look at the tip of a pen held at your chest       open
    chest_closed       6   head the same, eyes closed                        closed
    console_down       8   look at the gear stick and the cup holder         open
    console_closed     5   head the same, eyes closed                        closed
    glance_down       12   down to your lap and back up, about 1 s each      open
    slow_blinks        6   blink slowly                                      (none)

The first SKIP_START_S of each step are not used (you are still moving into it), nor the
last SKIP_END_S. Every 0.2 s it saves both eyes, 64 x 64 grey pictures, into
recordings/eyes/<name>/:

    00001_open_R.png, 00001_open_L.png    the driver's right / left eye
    labels.csv                            file names, label, time, step, EAR of each eye
    step_03_gauges_open.jpg ...           one whole camera picture per step
    session.json                          what, when, how many

One run = one SESSION. The model is tested on sessions it never saw, so make at least 3:
by day, at night, and one more (glasses, sunglasses, another day).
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
from dms.camera import Frame
from dms.eye_state import eye_crops
from dms.face_metrics import measure_face
from dms.face_pipeline import FaceResult

DEFAULT_FOLDER = Path("recordings/eyes")
SKIP_START_S = 1.5  # moving into the pose / closing the eyes: not yet the step's picture
SKIP_END_S = 0.5  # already opening them for the next step
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$")  # a safe folder name
LABELS = ("open", "closed")


@dataclass(frozen=True)
class Step:
    name: str
    seconds: float
    prompt: str
    label: str | None  # "open", "closed" or None (no pictures)


ROUND: tuple[Step, ...] = (
    Step("road_open", 15, "Look at the ROAD, eyes open. Blink normally.", "open"),
    Step("closed", 5, "CLOSE your eyes. Keep them closed until the beep.", "closed"),
    Step("gauges_open", 10, "Look down at the SPEEDOMETER with your eyes, head still.", "open"),
    Step("closed", 5, "CLOSE your eyes.", "closed"),
    Step("head_back_open", 12, "Rest your head BACK on the headrest, eyes on the road.", "open"),
    Step("head_back_closed", 6, "Head back, CLOSE your eyes.", "closed"),
    Step("chin_down_open", 10, "Chin DOWN, eyes UP at the road.", "open"),
    Step("chin_down_closed", 6, "Chin down, CLOSE your eyes.", "closed"),
    Step("squint_open", 8, "SQUINT as in bright sun - but keep seeing the road.", "open"),
    Step("mirrors_open", 10, "Look at each MIRROR in turn, eyes open.", "open"),
    Step("slow_blinks", 8, "Blink SLOWLY, a few times.", None),
)

# 0.7.16: looking DOWN with open eyes. From the windshield the lowered upper lid hides the
# eye - drive 22's three "microsleeps" were glances at a cigarette in the hand. Every
# looking-down step has a twin with the eyes CLOSED and the head held the same way, so the
# network must learn the eye, not the head. Labels: open / closed, as in the basic round.
DOWN_ROUND: tuple[Step, ...] = (
    Step("road_open", 8, "Look at the ROAD, eyes open. Blink normally.", "open"),
    Step("hands_down", 10, "Look DOWN at your HANDS in your lap, as when lighting up.", "open"),
    Step("hands_closed", 6, "Head as for your hands - now CLOSE your eyes.", "closed"),
    Step("phone_down", 10, "Hold your PHONE low in your lap and READ it.", "open"),
    Step("phone_closed", 6, "Phone in your lap, head the same - CLOSE your eyes.", "closed"),
    Step("road_closed", 5, "Look at the ROAD and CLOSE your eyes.", "closed"),
    Step("chest_down", 10, "Hold a PEN at your CHEST and look at its tip.", "open"),
    Step("chest_closed", 6, "Head the same - CLOSE your eyes.", "closed"),
    Step("console_down", 8, "Look down at the GEAR STICK and the CUP HOLDER.", "open"),
    Step("console_closed", 5, "Head the same - CLOSE your eyes.", "closed"),
    Step("glance_down", 12, "Glance DOWN at your lap, back UP to the road; 1 s each.", "open"),
    Step("slow_blinks", 6, "Blink SLOWLY, a few times.", None),
)

ROUNDS: dict[str, tuple[Step, ...]] = {"basic": ROUND, "down": DOWN_ROUND}


def plan(
    rounds: int = 2, ready_s: float = 8.0, scale: float = 1.0, kind: str = "basic"
) -> list[Step]:
    """ready, then the round `rounds` times. scale shortens every step (tests, desk runs).
    kind: "basic" (the 0.7.8 round) or "down" (looking down vs. eyes closed, 0.7.16)."""
    steps = [
        Step("ready", ready_s, "PARKED. Sit as you drive, face the road. Starting soon.", None)
    ]
    for _ in range(rounds):
        steps += [Step(s.name, s.seconds * scale, s.prompt, s.label) for s in ROUNDS[kind]]
    return steps


def step_at(steps: list[Step], t: float) -> tuple[int, float, float]:
    """(index, start s, end s) of the step running at t; past the end: the last one."""
    start = 0.0
    for index, step in enumerate(steps):
        if t < start + step.seconds:
            return index, start, start + step.seconds
        start += step.seconds
    return len(steps) - 1, start - steps[-1].seconds, start


class EyeCollector:
    """Turns frames into labelled eye pictures in one session folder (no camera inside, so
    the tests can feed it made-up frames)."""

    def __init__(self, folder: Path, steps: list[Step], every_s: float = 0.2) -> None:
        self.folder = folder
        self.steps = steps
        self.every_s = every_s
        self.rows: list[dict[str, Any]] = []
        self.frames = 0
        self.faces = 0
        self._last_saved: float | None = None
        self._step_pictures: set[int] = set()
        folder.mkdir(parents=True)  # a new folder: never mix two sessions (exists = error)

    def total_s(self) -> float:
        return sum(step.seconds for step in self.steps)

    def process(self, t: float, image: np.ndarray, result: FaceResult) -> str | None:
        """One frame at t seconds. Returns the saved sample's number, or None."""
        self.frames += 1
        if result.landmarks is None:
            return None
        self.faces += 1
        index, start, end = step_at(self.steps, t)
        step = self.steps[index]
        if step.label is None or not start + SKIP_START_S <= t < end - SKIP_END_S:
            return None
        crops = eye_crops(image, result.landmarks.points)
        if crops.right is None or crops.left is None:
            return None
        if index not in self._step_pictures and t >= (start + end) / 2:  # mid-step picture
            self._step_pictures.add(index)
            cv2.imwrite(str(self.folder / f"step_{index:02d}_{step.name}.jpg"), image)
        if self._last_saved is not None and t - self._last_saved < self.every_s:
            return None
        self._last_saved = t
        number = f"{len(self.rows) + 1:05d}"
        right = f"{number}_{step.label}_R.png"
        left = f"{number}_{step.label}_L.png"
        cv2.imwrite(str(self.folder / right), crops.right)
        cv2.imwrite(str(self.folder / left), crops.left)
        m = measure_face(result.landmarks)
        self.rows.append(
            {
                "right": right,
                "left": left,
                "label": step.label,
                "t": round(t, 3),
                "step": index,
                "pose": step.name,
                "ear_right": round(m.ear_right, 4),
                "ear_left": round(m.ear_left, 4),
                "eye_width_right": round(m.width_right, 1),
                "eye_width_left": round(m.width_left, 1),
            }
        )
        return number

    def counts(self) -> dict[str, int]:
        return {label: sum(r["label"] == label for r in self.rows) for label in LABELS}

    def finish(self, about: dict[str, Any]) -> Path:
        """Write labels.csv and session.json. Returns the folder."""
        fields = ["right", "left", "label", "t", "step", "pose", "ear_right", "ear_left"]
        fields += ["eye_width_right", "eye_width_left"]
        with (self.folder / "labels.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.rows)
        widths = [r["eye_width_right"] for r in self.rows] + [
            r["eye_width_left"] for r in self.rows
        ]
        session = {
            "name": self.folder.name,
            "made": datetime.now().isoformat(timespec="seconds"),
            "version": __version__,
            "samples": self.counts(),
            "frames": self.frames,
            "face_found": round(self.faces / self.frames, 3) if self.frames else 0.0,
            "eye_width_px": round(float(np.median(widths)), 1) if widths else None,
            "steps": [[s.name, s.seconds] for s in self.steps],
            "every_s": self.every_s,
        } | about
        (self.folder / "session.json").write_text(json.dumps(session, indent=2) + "\n")
        return self.folder

    def report(self) -> str:
        counts = self.counts()
        found = 100 * self.faces / self.frames if self.frames else 0.0
        poses: dict[str, int] = {}
        for row in self.rows:
            poses[row["pose"]] = poses.get(row["pose"], 0) + 1
        lines = [
            "",
            f"Session   : {self.folder}",
            f"Samples   : {counts['open']} open, {counts['closed']} closed (both eyes each)",
            f"Face found: {found:.1f} % of {self.frames} frames",
            "Poses     : " + ", ".join(f"{k} {v}" for k, v in poses.items()),
        ]
        enough = counts["open"] >= 200 and counts["closed"] >= 80
        lines.append(
            "Result    : "
            + (
                "OK - enough of both"
                if enough
                else "TOO FEW - at least 200 open and 80 closed: was your face in the picture?"
            )
        )
        lines.append("Next      : another session (a new --name: day, night, glasses ...)")
        return "\n".join(lines)


def step_info(collector: EyeCollector, t: float, result: FaceResult) -> dict[str, Any]:
    """What the phone page shows (calibrate's layout)."""
    from dms.preview import draw_info

    index, _, end = step_at(collector.steps, t)
    step = collector.steps[index]
    counts = collector.counts()
    return {
        "mode": "calibrate",
        "t": round(t, 1),
        "step": step.name,
        "prompt": f"{step.prompt}  ({counts['open']} open / {counts['closed']} closed saved)",
        "left_s": round(max(0.0, end - t), 1),
        "step_number": index + 1,
        "steps": len(collector.steps),
        "face": result.driver is not None,
        "conditions": [],
        "draw": draw_info(result, None, (), None),
    }


def run_live(args: argparse.Namespace, collector: EyeCollector) -> None:
    """The camera and the face models; a beep at each step; every frame to the collector."""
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
        print(f"Eye pictures: {total:.0f} s, {len(collector.steps)} steps. PARKED only!")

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
    print("\n  Done.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Take labelled eye pictures, open and closed (parked), for the eye model."
    )
    parser.add_argument(
        "--name", default=None, help="this session's name, e.g. day-1 (default: date and time)"
    )
    parser.add_argument(
        "--folder", type=Path, default=DEFAULT_FOLDER, help=f"where (default {DEFAULT_FOLDER})"
    )
    parser.add_argument("--rounds", type=int, default=2, help="the round of steps this often (2)")
    parser.add_argument(
        "--steps",
        choices=tuple(ROUNDS),
        default="basic",
        help="basic (road, gauges, head back, chin down...) or down (looking down vs. closed)",
    )
    parser.add_argument("--ready-seconds", type=float, default=8.0, help="to get ready (8)")
    parser.add_argument(
        "--seconds-scale", type=float, default=1.0, help="shorten every step (desk tests: 0.3)"
    )
    parser.add_argument("--every", type=float, default=0.2, help="seconds between samples (0.2)")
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
    name = args.name or datetime.now().strftime("eyes_%Y%m%d_%H%M%S")
    if not NAME.match(name):
        parser.error("--name: letters, digits, - and _ only (e.g. night-1)")
    if args.rounds < 1 or not 0.1 <= args.seconds_scale <= 3 or args.every <= 0:
        parser.error("--rounds at least 1, --seconds-scale 0.1 to 3, --every above 0")
    folder = args.folder / name
    if folder.exists():
        parser.error(f"{folder} already exists - choose another --name (never mix sessions)")
    from dms.camera import CameraError
    from dms.inference import ModelError
    from dms.preview import PreviewError

    steps = plan(args.rounds, args.ready_seconds, args.seconds_scale, args.steps)
    collector = EyeCollector(folder, steps, args.every)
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
