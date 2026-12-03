"""Cigarette and phone, parked: does the DRIVER VIEW find them better? (update 0.7.9)

    python -m dms.smoke_collect --name day-1 --preview     # about 4 minutes, PARKED
    python -m dms.smoke_collect --simulated --audio none --phase-seconds 8   # desk test

The driver view (driver_view.py) gives the object models a square around the driver at
full size instead of the whole frame shrunk to half. That should make a cigarette twice as
easy to see - but "should" is not proof. This program measures it on YOUR car, with YOUR
cigarette and YOUR phone: both views, on the same steps, by turns, frame after frame.

    step         seconds  you                                                counts as
    ready           10    sit as you drive, nothing in your hands            -
    none_wheel      30    no cigarette: hands on the wheel, look around      nothing
    mouth           30    cigarette at your lips, again and again (puffs)    cigarette
    hand_wheel      30    cigarette between your fingers, hand on the wheel  cigarette
    hand_rest       30    cigarette in the hand at the window / on the knee  cigarette
    none_face       30    no cigarette: touch lips and chin, scratch, drink  nothing
    phone_ear       30    phone at your ear                                  phone
    phone_low       30    phone in your hand, low, as if texting             phone

The cigarette may be UNLIT - the model looks for its shape, not for smoke.

Every object frame runs ONE model on ONE view, by turns:

    frame    0             1               2              3               4 ...
    runs     ours, whole   ours, driver    COCO, whole    COCO, driver    ours, whole

so both views see the same moments. For each step and view it counts the share of frames
in which the driver's cigarette (or phone) was found - "found" in a cigarette step, "false"
in a step without one.

The verdict (choose_view): the driver view is chosen for a model only if it finds clearly
more - at least 1.25 times as often AND 5 points more - and does not see more false
objects (at most 1 point more). It is saved in models/object_view.json; driver_monitor
reads it at the next start (--object-view auto). Not clearly better: the whole frame stays.

It also keeps the driver squares (every 0.5 s, labelled) in recordings/smoke/<name>/ -
pictures of YOUR cigarette in YOUR car, for retraining the cigarette model later.

LOOK-ALIKES (look-alike patch on 0.9.0, from the eye chat): --steps lookalike

    python -m dms.smoke_collect --steps lookalike --name lookalike-day-1 --preview

Drive 28 showed the cigarette model firing on a white PEN and a small folded KNIFE at the
lips: it sees "a thin thing at the mouth", not "a cigarette". The fix is a second look - a
small cigarette CHECK network that sees only the box the model found and says "cigarette"
or "look-alike". To learn that it needs the boxes the model finds on look-alikes, in YOUR
car, in daylight and at night. This session gives them:

    step         seconds  you                                                counts as
    ready           10    sit as you drive, nothing in your hands            -
    cig_mouth       30    a real cigarette at your lips, again and again     cigarette
    pen_mouth       30    a PEN at your lips like a cigarette                pen
    knife_mouth     30    the small folded KNIFE (or a key) at your lips     knife
    stick_mouth     30    a straw, toothpick or lollipop stick at your lips  stick
    fingers         30    fingers at the lips: bite a nail, rub the chin     finger
    eat_drink       30    eat or drink something: bar, bottle, cup           eat
    pen_hand        30    the PEN between your fingers, hand on the wheel    pen
    cig_hand        30    a real cigarette between your fingers, on the wheel cigarette

Only the cigarette model runs (both views by turns, as in the car). Besides the driver
squares it keeps EVERY cigarette box the model finds - cut exactly as a drive cuts them
(drive_pictures.object_crop_box) - in recordings/smoke/<name>/objects/, with objects.csv
(label, step, time, view, score, whether it counted, the box). The table at the end shows
how often the model fires in each look-alike step: today's false alarm rate per object.

A look-alike session NEVER writes models/object_view.json and changes nothing else: no
setting, no calibration, no model. It only records.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from dms import __version__
from dms.behaviours import BehaviourSettings, BehaviourTracker, driver_zone, torso_zone
from dms.belt_collect import NAME, Step, step_at
from dms.camera import Frame
from dms.drive_pictures import PictureSettings, object_crop_box
from dms.driver_view import VIEW_FILE, PixelBox, ViewSettings, save_choice, view_box
from dms.face_pipeline import FaceResult
from dms.object_detection import ObjectDetection, ObjectResult
from dms.object_labels import ObjectKind

DEFAULT_FOLDER = Path("recordings/smoke")
SKIP_START_S = 3.0  # getting into the pose: not counted
SKIP_END_S = 1.0
VIEWS = ("full", "driver")
# The verdict: the driver view must find clearly more, and not see more false objects.
WIN_RATIO = 1.25
WIN_POINTS = 0.05
MAX_EXTRA_FALSE = 0.01
MIN_FRAMES = 30  # per view and kind, in the steps that count - fewer: no verdict


def plan(phase_s: float = 30.0, ready_s: float = 10.0) -> list[Step]:
    """The steps; Step.label is what the driver holds: "none", "cig" or "phone"."""
    return [
        Step("ready", ready_s, "Parked. Sit as you drive, nothing in your hands.", None),
        Step("none_wheel", phase_s, "NO cigarette. Hands on the wheel, look around.", "none"),
        Step("mouth", phase_s, "Cigarette at your LIPS, again and again, like puffs.", "cig"),
        Step("hand_wheel", phase_s, "Cigarette between your fingers, hand on the WHEEL.", "cig"),
        Step("hand_rest", phase_s, "Cigarette in the hand at the WINDOW or on the knee.", "cig"),
        Step("none_face", phase_s, "NO cigarette. Touch lips and chin, scratch, drink.", "none"),
        Step("phone_ear", phase_s, "PHONE at your ear, as in a call.", "phone"),
        Step("phone_low", phase_s, "PHONE in your hand, low, as if texting.", "phone"),
    ]


# Look-alike patch: things that are NOT a cigarette but look like one to the cigarette model.
LOOKALIKE_LABELS = ("pen", "knife", "stick", "finger", "eat")
STEP_SETS = ("views", "lookalike")


def lookalike_plan(phase_s: float = 30.0, ready_s: float = 10.0) -> list[Step]:
    """Real cigarette first and last (same light as the look-alikes), the look-alikes between.
    No object at hand for a step? Hold anything thin and light-coloured - it still teaches."""
    return [
        Step("ready", ready_s, "Parked. Sit as you drive, nothing in your hands.", None),
        Step("cig_mouth", phase_s, "Real CIGARETTE at your LIPS, again and again (puffs).", "cig"),
        Step("pen_mouth", phase_s, "A PEN at your LIPS like a cigarette, again and again.", "pen"),
        Step("knife_mouth", phase_s, "The small folded KNIFE (or a key) at your LIPS.", "knife"),
        Step("stick_mouth", phase_s, "A STRAW, toothpick or lollipop stick at your LIPS.", "stick"),
        Step("fingers", phase_s, "NO object. Fingers at lips: bite a nail, rub chin.", "finger"),
        Step("eat_drink", phase_s, "Eat or drink something: a bar, a bottle, a cup.", "eat"),
        Step("pen_hand", phase_s, "The PEN between your fingers, hand on the WHEEL.", "pen"),
        Step("cig_hand", phase_s, "Real CIGARETTE between your fingers, hand on the WHEEL.", "cig"),
    ]


@dataclass
class Count:
    frames: int = 0
    found: int = 0

    @property
    def share(self) -> float:
        return self.found / self.frames if self.frames else 0.0


# The order in which the models and views take turns (main = ours: cigarette)
TURNS: tuple[tuple[str, str], ...] = (
    ("main", "full"),
    ("main", "driver"),
    ("phone", "full"),
    ("phone", "driver"),
)
KIND_OF_MODEL = {"main": ObjectKind.CIGARETTE, "phone": ObjectKind.PHONE}
LABEL_OF_KIND = {ObjectKind.CIGARETTE: "cig", ObjectKind.PHONE: "phone"}

Detect = Callable[[str, np.ndarray, PixelBox | None], ObjectResult]


class SmokeCollector:
    """Counts what each view finds per step, and keeps labelled driver squares.

    Kept apart from the camera and the models, so the tests can feed it made-up frames and
    a made-up detect function: detect(model, image, view) -> ObjectResult in frame pixels.
    """

    def __init__(
        self,
        folder: Path,
        steps: list[Step],
        models: tuple[str, ...] = ("main", "phone"),
        save_every_s: float = 0.5,
        object_every_s: float = 0.25,
    ) -> None:
        self.folder = folder
        self.steps = steps
        self.turns = tuple(turn for turn in TURNS if turn[0] in models)
        self.save_every_s = save_every_s
        self.settings = BehaviourSettings()
        self.tracker = BehaviourTracker(self.settings)  # only for counts(): who owns it
        self.view_settings = ViewSettings()
        # counts[(model, view, step index)]
        self.counts: dict[tuple[str, str, int], Count] = {}
        self.rows: list[dict[str, Any]] = []
        self.frames = 0
        self.faces = 0
        self._turn = 0
        self._last_saved: float | None = None
        # look-alike patch: every cigarette box the model finds, cut as a drive cuts it (objects/)
        self.object_every_s = object_every_s
        self.picture_settings = PictureSettings()
        self.object_rows: list[dict[str, Any]] = []
        self._last_object: dict[str, float] = {}  # per view: both views get their boxes
        folder.mkdir(parents=True)  # a new folder: never mix two sessions

    def total_s(self) -> float:
        return sum(step.seconds for step in self.steps)

    def process(self, t: float, image: np.ndarray, result: FaceResult, detect: Detect) -> None:
        self.frames += 1
        face = result.driver
        if face is None:
            return
        self.faces += 1
        index, start, end = step_at(self.steps, t)
        step = self.steps[index]
        if step.label is None or not start + SKIP_START_S <= t < end - SKIP_END_S:
            return
        frame_size = (image.shape[1], image.shape[0])
        square = view_box(face.box, frame_size, self.view_settings)
        model, view = self.turns[self._turn % len(self.turns)]
        self._turn += 1
        found = detect(model, image, square if view == "driver" else None)
        kind = KIND_OF_MODEL[model]
        zone = driver_zone(face, frame_size, self.settings.zones)
        torso = torso_zone(face, frame_size, self.settings.zones)
        counted = [
            (d, d.kind == kind and self.tracker.counts(d, zone, torso, frame_size, face.width))
            for d in found.detections
        ]
        mine = any(c for _, c in counted)
        count = self.counts.setdefault((model, view, index), Count())
        count.frames += 1
        count.found += mine
        self._save(t, image, square, step, index)
        if kind == ObjectKind.CIGARETTE:
            self._save_object(t, image, counted, step, view)

    def _save_object(
        self,
        t: float,
        image: np.ndarray,
        counted: list[tuple[ObjectDetection, bool]],
        step: Step,
        view: str,
    ) -> None:
        """Look-alike patch: the best cigarette box of this call, cut as a drive cuts it."""
        cigarettes = [(d, c) for d, c in counted if d.kind == ObjectKind.CIGARETTE]
        if not cigarettes:
            return
        last = self._last_object.get(view)
        if last is not None and t - last < self.object_every_s:
            return
        d, mine = max(cigarettes, key=lambda pair: (pair[1], pair[0].score))
        box = object_crop_box(d.box, image.shape[1], image.shape[0], self.picture_settings)
        if box is None:
            return
        self._last_object[view] = t
        folder = self.folder / "objects"
        folder.mkdir(exist_ok=True)
        x1, y1, x2, y2 = box
        mark = "c" if mine else "u"
        name = f"{len(self.object_rows) + 1:05d}_{step.label}_{step.name}_{d.score:.2f}_{mark}.jpg"
        cv2.imwrite(str(folder / name), image[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, 90])
        bx1, by1, bx2, by2 = (round(v, 1) for v in d.box)
        self.object_rows.append(
            {
                "file": name,
                "label": step.label,
                "step": step.name,
                "t": round(t, 3),
                "view": view,
                "score": round(d.score, 4),
                "counted": int(mine),
                "box_x1": bx1,
                "box_y1": by1,
                "box_x2": bx2,
                "box_y2": by2,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
            }
        )

    def _save(self, t: float, image: np.ndarray, square: PixelBox, step: Step, index: int) -> None:
        if self._last_saved is not None and t - self._last_saved < self.save_every_s:
            return
        self._last_saved = t
        x1, y1, x2, y2 = square
        name = f"{len(self.rows) + 1:05d}_{step.label}_{step.name}.jpg"
        cv2.imwrite(str(self.folder / name), image[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.rows.append(
            {
                "file": name,
                "label": step.label,
                "step": step.name,
                "t": round(t, 3),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
            }
        )

    # -------------------------------------------------------------------------------
    # The numbers and the verdict
    # -------------------------------------------------------------------------------

    def rate(self, model: str, view: str, label: str) -> Count:
        """All counted frames of this model and view, in the steps with this label."""
        total = Count()
        for (m, v, index), count in self.counts.items():
            if m == model and v == view and self.steps[index].label == label:
                total.frames += count.frames
                total.found += count.found
        return total

    def verdict(self, model: str) -> tuple[str, str]:
        """("driver" or "full", why) for one model."""
        label = LABEL_OF_KIND[KIND_OF_MODEL[model]]
        hit = {v: self.rate(model, v, label) for v in VIEWS}
        # "false": the object found in a step where you held nothing (or the other object)
        false = {v: self.false_rate(model, v) for v in VIEWS}
        if min(hit["full"].frames, hit["driver"].frames) < MIN_FRAMES:
            return "full", "too few frames to judge - the whole frame stays"
        return choose_view(hit["full"].share, hit["driver"].share, false["full"], false["driver"])

    def false_rate(self, model: str, view: str) -> float:
        label = LABEL_OF_KIND[KIND_OF_MODEL[model]]
        total = Count()
        for (m, v, index), count in self.counts.items():
            step_label = self.steps[index].label
            if m == model and v == view and step_label is not None and step_label != label:
                total.frames += count.frames
                total.found += count.found
        return total.share

    def table(self) -> str:
        lines = [f"  {'step':<12}{'model':<7}{'whole frame':>14}{'driver view':>14}"]
        for index, step in enumerate(self.steps):
            if step.label is None:
                continue
            for model, _ in self.turns[::2]:
                full = self.counts.get((model, "full", index), Count())
                driver = self.counts.get((model, "driver", index), Count())
                what = "cig" if model == "main" else "phone"
                lines.append(
                    f"  {step.name:<12}{what:<7}{100 * full.share:>9.0f} % of {full.frames:<3}"
                    f"{100 * driver.share:>6.0f} % of {driver.frames:<3}"
                )
        return "\n".join(lines)

    def finish(self, about: dict[str, Any]) -> dict[str, Any]:
        """labels.csv, session.json - and the verdict. Returns the verdict."""
        fields = ["file", "label", "step", "t", "x1", "y1", "x2", "y2"]
        with (self.folder / "labels.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.rows)
        if self.object_rows:
            with (self.folder / "objects.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(self.object_rows[0]))
                writer.writeheader()
                writer.writerows(self.object_rows)
        result: dict[str, Any] = {
            "made": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "version": __version__,
            "session": self.folder.name,
        }
        for model, _ in self.turns[::2]:
            view, why = self.verdict(model)
            label = LABEL_OF_KIND[KIND_OF_MODEL[model]]
            result[model] = view
            result[f"{model}_why"] = why
            for v in VIEWS:
                result[f"{model}_{v}_found"] = round(self.rate(model, v, label).share, 4)
                result[f"{model}_{v}_false"] = round(self.false_rate(model, v), 4)
        session = {
            "name": self.folder.name,
            "made": result["made"],
            "version": __version__,
            "frames": self.frames,
            "face_found": round(self.faces / self.frames, 3) if self.frames else 0.0,
            "pictures": len(self.rows),
            "object_pictures": len(self.object_rows),
            "steps": [[s.name, s.seconds, s.label] for s in self.steps],
            "verdict": result,
        } | about
        (self.folder / "session.json").write_text(json.dumps(session, indent=2) + "\n")
        return result


def choose_view(
    full_found: float, driver_found: float, full_false: float, driver_false: float
) -> tuple[str, str]:
    """The driver view only if it finds CLEARLY more and does not see more false objects."""
    clearly_more = driver_found >= WIN_RATIO * full_found and (
        driver_found - full_found >= WIN_POINTS
    )
    no_more_false = driver_false <= full_false + MAX_EXTRA_FALSE
    numbers = (
        f"found {100 * full_found:.0f} % (whole) vs {100 * driver_found:.0f} % (driver), "
        f"false {100 * full_false:.1f} % vs {100 * driver_false:.1f} %"
    )
    if clearly_more and no_more_false:
        return "driver", f"driver view: {numbers}"
    if not clearly_more:
        return "full", f"whole frame stays - driver view not clearly better: {numbers}"
    return "full", f"whole frame stays - driver view sees more false objects: {numbers}"


def run_live(args: argparse.Namespace, collector: SmokeCollector) -> None:
    """The camera, the face models and both object models; beeps at each step."""
    from dms import driver_monitor as dm
    from dms.calibrate import make_cue
    from dms.camera import CameraSettings, open_camera
    from dms.camera_benchmark import run_benchmark
    from dms.object_models import ObjectModels

    monitor_args = dm.build_parser().parse_args(["--simulated"] if args.simulated else [])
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
        dm.open_models(monitor_args) as (analyzer, objects),
        preview_context,
        open_camera(camera_settings, fake=args.simulated) as camera,
    ):
        if objects is None:
            raise RuntimeError("no object models - smoke_collect needs them")
        models = {"main": objects.main, "phone": objects.phone}
        if objects.phone is None:
            collector.turns = tuple(turn for turn in collector.turns if turn[0] == "main")

        def detect(model: str, image: np.ndarray, view: PixelBox | None) -> ObjectResult:
            detector = models[model]
            assert detector is not None
            return ObjectModels.run(detector, image, view)

        if preview is not None:
            print(f"Preview: {'  or  '.join(preview.addresses())}  (open it on your phone first)")
            if args.wait_for_phone and not args.simulated:
                input("Open the page on your phone, then press Enter here to start... ")
        total = collector.total_s()
        print(f"Smoking session: {total:.0f} s, {len(collector.steps)} steps. PARKED only!")

        def process(frame: Frame) -> None:
            if not t0:
                t0.append(frame.timestamp_ns)
            t = (frame.timestamp_ns - t0[0]) / 1e9
            index, _, end = step_at(collector.steps, t)
            step = collector.steps[index]
            if index != shown[0]:
                shown[0] = index
                cue()
                print(f"\n  [{t:5.1f} s] {step.prompt}  ({step.seconds:g} s)")
            result = analyzer.analyze(frame.image)
            collector.process(t, frame.image, result, detect)
            if preview is not None and preview.wants_frame():
                from dms.preview import draw_info

                preview.publish(
                    frame.image,
                    {
                        "mode": "calibrate",
                        "t": round(t, 1),
                        "step": step.name,
                        "prompt": step.prompt,
                        "left_s": round(max(0.0, end - t), 1),
                        "step_number": index + 1,
                        "steps": len(collector.steps),
                        "face": result.driver is not None,
                        "conditions": [],
                        "draw": draw_info(result, None, (), None),
                    },
                )

        run_benchmark(camera, total, on_frame=process, progress=lambda _line: None)
    cue()
    print("\n  Done.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Parked: cigarette and phone, whole frame vs driver view (0.7.9)."
    )
    parser.add_argument("--name", default=None, help="this session's name, e.g. day-1")
    parser.add_argument(
        "--steps",
        choices=STEP_SETS,
        default="views",
        help="views: whole frame vs driver view (0.7.9, the default); lookalike: pen, knife"
        " and other look-alikes, cigarette model only, never writes object_view.json",
    )
    parser.add_argument(
        "--folder", type=Path, default=DEFAULT_FOLDER, help=f"where (default {DEFAULT_FOLDER})"
    )
    parser.add_argument("--phase-seconds", type=float, default=30.0, help="seconds per step (30)")
    parser.add_argument("--ready-seconds", type=float, default=10.0, help="to get ready (10)")
    parser.add_argument(
        "--audio", default="auto", help="beeps: auto, paplay, pw-play, aplay, or none"
    )
    parser.add_argument("--simulated", action="store_true", help="FakeCamera + scripted models")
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
    parser.add_argument(
        "--dry-run", action="store_true", help=f"measure only, do not write {VIEW_FILE}"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    name = args.name or datetime.now().strftime("session_%Y%m%d_%H%M%S")
    if not NAME.match(name):
        parser.error("--name: letters, digits, - and _ only (e.g. day-1)")
    if args.phase_seconds < SKIP_START_S + SKIP_END_S + 2:
        parser.error("--phase-seconds at least 6")
    folder = args.folder / name
    if folder.exists():
        parser.error(f"{folder} already exists - choose another --name (never mix sessions)")
    from dms.camera import CameraError
    from dms.inference import ModelError
    from dms.preview import PreviewError

    lookalike = args.steps == "lookalike"
    if lookalike:
        steps = lookalike_plan(args.phase_seconds, args.ready_seconds)
        collector = SmokeCollector(folder, steps, models=("main",))
    else:
        collector = SmokeCollector(folder, plan(args.phase_seconds, args.ready_seconds))
    try:
        run_live(args, collector)
    except (CameraError, ModelError, OSError, PreviewError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        collector.finish({"error": str(error)})
        return 1
    result = collector.finish({"simulated": args.simulated, "steps_set": args.steps})
    print(f"\nSession : {folder} ({len(collector.rows)} driver pictures)")
    print("Found   : share of counted frames with the driver's object")
    print(collector.table())
    if lookalike:
        print(f"Objects : {len(collector.object_rows)} cigarette boxes in {folder / 'objects'}")
        print(f"Saved   : nothing to {VIEW_FILE} (a look-alike session only records)")
        return 0
    for model, _ in collector.turns[::2]:
        what = "cigarette model" if model == "main" else "phone model"
        print(f"{what:<16}: {result[f'{model}_why']}")
    if args.dry_run or args.simulated:
        print(f"Saved   : nothing to {VIEW_FILE} ({'--dry-run' if args.dry_run else 'simulated'})")
        return 0
    choice = result | {"phone": result.get("phone", "full")}
    path = save_choice(choice)
    print(f"Saved   : {path} - driver_monitor uses it from the next start")
    return 0


if __name__ == "__main__":
    sys.exit(main())
