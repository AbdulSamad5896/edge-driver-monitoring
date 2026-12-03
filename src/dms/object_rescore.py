"""Run the car's own models over saved driver pictures - a drive's or a parked session's.

Update 0.7.12: drive 20 had two PHONE_USE events with no phone in the picture (549-553 s
and 570-588 s, the second sounding 4 times). The drive kept what the models LOOKED at - the
driver square, every 1 s (0.5 s while a phone or cigarette was about) in
recordings/driveN_view/ - but not what they SAW there. This tool runs the very same models
on those squares again, on the Pi's Hailo chip, and keeps every phone and cigarette box.
It found the cause: a narrow light strip beside the cheek (the jacket's hood against the
headrest) that the phone model took for a phone held at the ear.

Update 0.7.13: it also finds the face in each picture (the car's SCRFD) and applies the
car's phone size check (behaviours.phone_big_enough: a phone box must be at least half a
face width long), and it reads parked sessions (smoke_collect, labels.csv) - so the size
check is tested on pictures where we KNOW whether a phone was there:

    python -m dms.object_rescore recordings/drive20_view [--from S --to S]
    python -m dms.object_rescore recordings/smoke/night-1

    -> <folder>_rescore/  (next to the folder)
        boxes.csv     picture, t, step, model, kind, label, score, x1 y1 x2 y2 (picture
                      pixels), sure (score at or above the alarm's minimum: phone 0.40,
                      cigarette 0.35), face_w (pixels; empty = no face), faces (the box's
                      long side in face widths), counts (sure and, for a phone, big enough)
        marked/       each picture with a box: thick = counts, thin = too unsure,
                      grey = a phone too small for that face
        crops/        each box with a margin around it (the hand): training pictures

For a parked session it prints, step by step, the pictures with a sure phone and how many
the size check keeps, and a verdict: PASS if the phone steps keep at least 95 % and the
phone-free steps are left with at most 2 % of their pictures (an alarm needs a phone in
60 % of 3 s, so a few single pictures cannot sound one).

The squares are the model's own input (cut from the frame before the model); only the JPEG
compression differs, so the boxes are the car's boxes within a few hundredths of a score.
Whether a box was in the driver zone (the last rule before "counted" in the car) needs
where the square sat in the frame, which a drive picture does not keep - drives since
0.7.12 record their boxes themselves (object_log.py).

On a computer without the chip: --simulated runs the scripted models (a desk test only).
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from dms.behaviours import BehaviourSettings, phone_big_enough, phone_size_faces
from dms.drive_pictures import PictureSettings, object_crop_box
from dms.face_detection import FaceDetection, FaceDetector
from dms.face_pipeline import DEFAULT_DETECTOR
from dms.inference import ModelError
from dms.object_detection import ObjectDetection, ObjectDetector
from dms.object_labels import COCO_LABELS, DMS_LABELS, ObjectKind
from dms.object_log import LOGGED_KINDS

DRIVE_NAME = re.compile(r"^(\d+(?:\.\d+)?)_([a-z])\.jpg$")  # 0575.12_p.jpg (drive_pictures.py)
MAIN_MODEL = Path("models/dms_objects.hef")
PHONE_MODEL = Path("models/yolov8s.hef")
COLUMNS = (
    "picture", "t", "step", "model", "kind", "label", "score", "x1", "y1", "x2", "y2",
    "sure", "face_w", "faces", "counts",
)  # fmt: skip
COLOURS = {ObjectKind.PHONE: (0, 0, 255), ObjectKind.CIGARETTE: (0, 200, 255)}  # BGR
GREY = (160, 160, 160)
KEEP_PHONE = 0.95  # PASS: the phone steps keep at least this share of their phone pictures
FREE_LEFT = 0.02  # PASS: the phone-free steps are left with at most this share


@dataclass(frozen=True)
class Picture:
    path: Path
    t: float
    step: str  # a drive: c / p / n (what the car had seen in the last 3 s); a session: the step
    phone: bool | None = None  # a session: was a phone there (labels.csv); a drive: unknown


def drive_pictures(folder: Path) -> list[Picture]:
    found = []
    for path in Path(folder).iterdir():
        m = DRIVE_NAME.match(path.name)
        if m is not None:
            found.append(Picture(path, float(m.group(1)), m.group(2)))
    return found


def session_pictures(folder: Path) -> list[Picture]:
    """A parked session (smoke_collect): labels.csv says each picture's step and label."""
    found = []
    with (Path(folder) / "labels.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            path = Path(folder) / row["file"]
            if path.is_file():
                phone = row["label"] == "phone"
                found.append(Picture(path, float(row["t"]), row["step"], phone))
    return found


def pictures(
    folder: Path, start_s: float | None = None, end_s: float | None = None
) -> list[Picture]:
    """The pictures (optionally only start_s..end_s), sorted by time."""
    is_session = (Path(folder) / "labels.csv").is_file()
    found = session_pictures(folder) if is_session else drive_pictures(folder)
    kept = [
        p for p in found if (start_s is None or p.t >= start_s) and (end_s is None or p.t <= end_s)
    ]
    return sorted(kept, key=lambda p: p.t)


def min_scores(settings: BehaviourSettings | None = None) -> dict[ObjectKind, float]:
    """The score a box needs to count for the alarm (behaviours.py)."""
    s = settings or BehaviourSettings()
    return {ObjectKind.PHONE: s.phone.min_score, ObjectKind.CIGARETTE: s.cigarette.min_score}


@dataclass
class Models:
    objects: list[tuple[str, ObjectDetector]]
    face: FaceDetector | None


@contextmanager
def open_models(
    main: Path, phone: Path | None, face: Path | None, simulated: bool
) -> Iterator[Models]:
    """The car's models: ours (cigarette), COCO's yolov8s (phone), SCRFD (faces) - on the
    Hailo chip; or the scripted ones (simulated)."""
    if simulated:
        from dms.simulated_models import SimulatedDetectorModel
        from dms.simulated_objects import ScriptedObjectModel

        found = [("main", ObjectDetector(ScriptedObjectModel(DMS_LABELS, fps=1.0), DMS_LABELS))]
        if phone is not None:
            model = ScriptedObjectModel(COCO_LABELS, fps=1.0)
            found.append(("phone", ObjectDetector(model, COCO_LABELS)))
        yield Models(found, FaceDetector(SimulatedDetectorModel()) if face is not None else None)
        return
    for path in (main, phone, face):
        if path is not None and not path.is_file():
            raise ModelError(f"model {path} not found - run this in ~/driver-monitoring-system")
    from dms.hailo_runtime import HailoDevice  # only on the Pi

    with HailoDevice() as device:
        found = [("main", ObjectDetector(device.load(main), DMS_LABELS))]
        if phone is not None:
            found.append(("phone", ObjectDetector(device.load(phone), COCO_LABELS)))
        yield Models(found, FaceDetector(device.load(face)) if face is not None else None)


def judges(model: str, kind: ObjectKind | None, two_models: bool) -> bool:
    """With two models, phones are the phone model's job and cigarettes ours (object_models)."""
    if kind not in LOGGED_KINDS:
        return False
    if not two_models:
        return True
    return (kind == ObjectKind.PHONE) == (model == "phone")


def driver_face(faces: list[FaceDetection]) -> FaceDetection | None:
    """The driver square is cut around the driver: the biggest face in it is his."""
    return max(faces, key=lambda f: f.area) if faces else None


@dataclass(frozen=True)
class Judged:
    model: str
    detection: ObjectDetection
    sure: bool
    big_enough: bool  # a phone: long enough for that face; anything else: True
    faces: float | None  # a phone's long side in face widths (None: no face, or not a phone)

    @property
    def counts(self) -> bool:
        return self.sure and self.big_enough


def judge(
    model: str, d: ObjectDetection, face_w: float | None, settings: BehaviourSettings
) -> Judged:
    """As the car judges a box (behaviours.BehaviourTracker.counts), but the zone."""
    sure = d.score >= min_scores(settings).get(d.kind, 1.0)
    if d.kind != ObjectKind.PHONE:
        return Judged(model, d, sure, True, None)
    big = phone_big_enough(d, face_w, settings.phone_min_face_widths)
    faces = phone_size_faces(d, face_w) if face_w else None
    return Judged(model, d, sure, big, faces)


def draw(image: np.ndarray, boxes: list[Judged]) -> np.ndarray:
    marked = image.copy()
    for j in boxes:
        d = j.detection
        colour = COLOURS.get(d.kind, (255, 255, 255)) if j.big_enough else GREY
        x1, y1, x2, y2 = (int(round(v)) for v in d.box)
        cv2.rectangle(marked, (x1, y1), (x2, y2), colour, 3 if j.counts else 1)
        text = f"{d.kind} {d.score:.2f}" + (f" {j.faces:.2f}f" if j.faces is not None else "")
        cv2.putText(marked, text, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
    return marked


@dataclass
class StepCount:
    """One step of a session (or the whole drive): pictures with a sure phone box, and
    those of them that still count after the size check."""

    pictures: int = 0
    phone_sure: int = 0
    phone_counts: int = 0
    no_face: int = 0


@dataclass
class Rescore:
    pictures: int = 0
    boxes: Counter[str] = field(default_factory=Counter)  # per kind
    sure: Counter[str] = field(default_factory=Counter)
    counts: Counter[str] = field(default_factory=Counter)
    steps: dict[str, StepCount] = field(default_factory=dict)
    phone_steps: set[str] = field(default_factory=set)  # sessions: the steps with a phone


def rescore(
    folder: Path,
    out: Path,
    models: Models,
    start_s: float | None = None,
    end_s: float | None = None,
    settings: BehaviourSettings | None = None,
    progress: bool = False,
) -> Rescore:
    """Every model on every picture: boxes.csv, marked/, crops/ and the counts."""
    s = settings or BehaviourSettings()
    found = pictures(folder, start_s, end_s)
    session = any(p.phone is not None for p in found)
    (out / "marked").mkdir(parents=True, exist_ok=True)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    crop_settings = PictureSettings()
    two_models = len(models.objects) > 1
    result = Rescore(pictures=len(found))
    with (out / "boxes.csv").open("w", newline="", encoding="utf-8") as file:
        rows = csv.writer(file)
        rows.writerow(COLUMNS)
        for k, picture in enumerate(found):
            if progress and k and k % 200 == 0:
                print(f"  ... {k} of {len(found)} pictures", file=sys.stderr, flush=True)
            image = cv2.imread(str(picture.path))
            if image is None:
                continue
            face = driver_face(models.face.detect(image)) if models.face is not None else None
            face_w = face.width if face is not None else None
            kept: list[Judged] = []
            for model, detector in models.objects:
                for d in detector.detect(image).detections:
                    if judges(model, d.kind, two_models):
                        kept.append(judge(model, d, face_w, s))
            step = picture.step if session else "drive"
            count = result.steps.setdefault(step, StepCount())
            if picture.phone:
                result.phone_steps.add(step)
            count.pictures += 1
            count.no_face += int(face is None)
            phones = [j for j in kept if j.detection.kind == ObjectKind.PHONE]
            count.phone_sure += int(any(j.sure for j in phones))
            count.phone_counts += int(any(j.counts for j in phones))
            for n, j in enumerate(kept):
                d = j.detection
                x1, y1, x2, y2 = (f"{v:.1f}" for v in d.box)
                rows.writerow(
                    [picture.path.name, f"{picture.t:.2f}", picture.step, j.model, str(d.kind),
                     d.label, f"{d.score:.3f}", x1, y1, x2, y2, int(j.sure),
                     "" if face_w is None else f"{face_w:.1f}",
                     "" if j.faces is None else f"{j.faces:.2f}", int(j.counts)]
                )  # fmt: skip
                result.boxes[str(d.kind)] += 1
                result.sure[str(d.kind)] += int(j.sure)
                result.counts[str(d.kind)] += int(j.counts)
                box = object_crop_box(d.box, image.shape[1], image.shape[0], crop_settings)
                if box is not None:
                    bx1, by1, bx2, by2 = box
                    name = f"{picture.t:07.2f}_{d.kind}_{d.score:.2f}_{n}.jpg"
                    cv2.imwrite(str(out / "crops" / name), image[by1:by2, bx1:bx2])
            if kept:
                cv2.imwrite(str(out / "marked" / picture.path.name), draw(image, kept))
    return result


@dataclass(frozen=True)
class Verdict:
    passed: bool
    lines: tuple[str, ...]


def verdict(result: Rescore) -> Verdict | None:
    """A parked session with phone steps: does the size check keep the phones and drop the
    rest? None for a drive (nobody knows there where a phone really was)."""
    if not result.phone_steps:
        return None
    phone = [c for step, c in result.steps.items() if step in result.phone_steps]
    free = [c for step, c in result.steps.items() if step not in result.phone_steps]
    sure = sum(c.phone_sure for c in phone)
    kept = sum(c.phone_counts for c in phone)
    free_pictures = sum(c.pictures for c in free)
    free_before = sum(c.phone_sure for c in free)
    free_left = sum(c.phone_counts for c in free)
    keep_share = kept / sure if sure else 0.0
    left_share = free_left / free_pictures if free_pictures else 0.0
    ok_keep = sure > 0 and keep_share >= KEEP_PHONE
    ok_free = left_share <= FREE_LEFT
    lines = (
        f"Phone steps    : the size check keeps {kept} of {sure} pictures with a sure phone "
        f"({keep_share:.0%}; needs >= {KEEP_PHONE:.0%}) - {'ok' if ok_keep else 'NOT OK'}",
        f"Phone-free     : a sure phone in {free_before} of {free_pictures} pictures, "
        f"{free_left} after the size check ({left_share:.1%}; needs <= {FREE_LEFT:.0%}) - "
        f"{'ok' if ok_free else 'NOT OK'}",
    )
    return Verdict(ok_keep and ok_free, lines)


def default_out(folder: Path) -> Path:
    """recordings/drive20_view -> recordings/drive20_rescore;
    recordings/smoke/night-1 -> recordings/smoke/night-1_rescore"""
    name = folder.name.removesuffix("_view")
    return folder.with_name(f"{name}_rescore")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the car's models over saved driver pictures (0.7.12, 0.7.13)."
    )
    parser.add_argument(
        "folder", type=Path, help="recordings/driveN_view or a session: recordings/smoke/NAME"
    )
    parser.add_argument("--from", dest="start", type=float, help="only from this second")
    parser.add_argument("--to", dest="end", type=float, help="only up to this second")
    parser.add_argument("--out", type=Path, help="(default: the folder's name + _rescore)")
    parser.add_argument("--objects", type=Path, default=MAIN_MODEL, help=f"({MAIN_MODEL})")
    parser.add_argument(
        "--phone-model", default=str(PHONE_MODEL), help=f"({PHONE_MODEL}; none = without)"
    )
    parser.add_argument(
        "--detector", default=str(DEFAULT_DETECTOR), help="SCRFD .hef (none = no size check)"
    )
    parser.add_argument("--simulated", action="store_true", help="scripted models (desk test)")
    return parser


def report(result: Rescore, session: bool) -> list[str]:
    lines = []
    for kind in (ObjectKind.PHONE, ObjectKind.CIGARETTE):
        k = str(kind)
        lines.append(
            f"{k.capitalize():<15}: {result.boxes[k]} boxes, {result.sure[k]} sure enough, "
            f"{result.counts[k]} counting"
            + (" (after the size check)" if kind == ObjectKind.PHONE else "")
        )
    if session:
        lines.append("Step             pictures   sure phone   after the size check")
        for step, c in result.steps.items():
            mark = "phone" if step in result.phone_steps else "     "
            lines.append(
                f"  {step:<14} {c.pictures:>7}   {c.phone_sure:>10}   {c.phone_counts:>10}   {mark}"
            )
    else:
        c = result.steps.get("drive", StepCount())
        lines.append(
            f"Pictures with a sure phone: {c.phone_sure}, after the size check {c.phone_counts}"
        )
    no_face = sum(c.no_face for c in result.steps.values())
    if no_face:
        lines.append(f"No face found  : {no_face} pictures (there the size check cannot judge)")
    return lines


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.folder.is_dir():
        print(f"ERROR: {args.folder} is not a folder", file=sys.stderr)
        return 1
    phone = None if args.phone_model == "none" else Path(args.phone_model)
    face = None if args.detector == "none" else Path(args.detector)
    out = args.out or default_out(args.folder)
    found = pictures(args.folder, args.start, args.end)
    if not found:
        print(
            f"ERROR: no driver pictures (0603.12_c.jpg, or a session's labels.csv) in "
            f"{args.folder}",
            file=sys.stderr,
        )
        return 1
    session = any(p.phone is not None for p in found)
    kind = "parked session" if session else "drive"
    print(f"Pictures       : {len(found)} ({kind}) - every model on every picture ...", flush=True)
    try:
        with open_models(args.objects, phone, face, args.simulated) as models:
            names = [f"{name} = {d.describe()}" for name, d in models.objects]
            if models.face is not None:
                names.append(f"face = {models.face.model.name}")
            print(f"Models         : {', '.join(names)}", flush=True)
            result = rescore(args.folder, out, models, args.start, args.end, progress=True)
    except ModelError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    for line in report(result, session):
        print(line)
    decided = verdict(result)
    if decided is not None:
        for line in decided.lines:
            print(line)
        print(f"Result         : {'PASS' if decided.passed else 'FAIL'}")
    print(f"Written        : {out}/ (boxes.csv, marked/, crops/)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
