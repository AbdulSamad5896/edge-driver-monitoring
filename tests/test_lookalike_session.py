"""Automated tests for the look-alike patch (eye chat, on 0.9.0): smoke_collect --steps
lookalike records the cigarette model's boxes on a pen, a knife and other look-alikes -
and never touches models/object_view.json."""

import csv
import json

import cv2
import numpy as np

from dms import smoke_collect
from dms.belt_collect import Step
from dms.drive_pictures import PictureSettings, object_crop_box
from dms.face_detection import FaceDetection
from dms.face_pipeline import FaceResult
from dms.object_detection import ObjectDetection, ObjectResult
from dms.object_labels import ObjectKind
from dms.smoke_collect import (
    LOOKALIKE_LABELS,
    SmokeCollector,
    build_parser,
    lookalike_plan,
    plan,
)

CIG, PHONE, BELT = ObjectKind.CIGARETTE, ObjectKind.PHONE, ObjectKind.SEATBELT
FRAME = (1280, 720)
FACE_BOX = (760.0, 170.0, 900.0, 340.0)
CIG_BOX = (820.0, 330.0, 840.0, 345.0)  # at the mouth: in the driver zone


def run(collector, seconds, detect):
    face = FaceDetection(FACE_BOX, 0.9, np.zeros((5, 2)))
    result = FaceResult([face], face, None)
    image = np.full((720, 1280, 3), 90, np.uint8)
    for k in range(int(seconds * 30)):
        collector.process(k / 30, image, result, detect)


def always_cigarette(score=0.6):
    def detect(model, frame, view):
        found = (ObjectDetection("cigarette", CIG, score, CIG_BOX),)
        return ObjectResult(found, frozenset({CIG, BELT}), FRAME)

    return detect


def test_the_lookalike_plan_brackets_the_lookalikes_with_real_cigarettes():
    steps = lookalike_plan(30.0, 10.0)
    assert steps[0].label is None
    labels = [s.label for s in steps[1:]]
    assert labels[0] == "cig" and labels[-1] == "cig"
    assert set(labels[1:-1]) == set(LOOKALIKE_LABELS)
    assert "phone" not in labels and "none" not in labels
    assert len({s.name for s in steps}) == len(steps)  # every step name once
    assert all(len(s.prompt) <= 60 for s in steps)  # fits the phone preview
    assert sum(s.seconds for s in steps) == 10 + 8 * 30


def test_the_default_steps_are_unchanged():
    names = [s.name for s in plan()]
    assert names == [
        "ready",
        "none_wheel",
        "mouth",
        "hand_wheel",
        "hand_rest",
        "none_face",
        "phone_ear",
        "phone_low",
    ]
    assert build_parser().parse_args([]).steps == "views"


def test_every_cigarette_box_is_kept_cut_as_a_drive_cuts_it(tmp_path):
    steps = [Step("ready", 1.0, "r", None), Step("pen_mouth", 10.0, "pen", "pen")]
    collector = SmokeCollector(tmp_path / "s", steps, models=("main",))
    run(collector, 11.0, always_cigarette(0.6))
    collector.finish({})
    rows = list(csv.DictReader((tmp_path / "s" / "objects.csv").open()))
    # counted window 4..10 s (skip 3 s at the start, 1 s at the end), a box per 0.25 s per view
    assert 40 <= len(rows) <= 52
    first = rows[0]
    assert first["label"] == "pen" and first["step"] == "pen_mouth"
    assert first["counted"] == "1" and float(first["score"]) == 0.6
    assert {r["view"] for r in rows} == {"full", "driver"}  # both views, by turns
    crop = cv2.imread(str(tmp_path / "s" / "objects" / first["file"]))
    expected = object_crop_box(CIG_BOX, *FRAME, PictureSettings())
    x1, y1, x2, y2 = expected
    assert crop.shape[:2] == (y2 - y1, x2 - x1)
    assert [int(first[k]) for k in ("x1", "y1", "x2", "y2")] == list(expected)
    assert first["file"].endswith("_pen_pen_mouth_0.60_c.jpg")
    session = json.loads((tmp_path / "s" / "session.json").read_text())
    assert session["object_pictures"] == len(rows)


def test_a_box_too_unsure_to_count_is_kept_and_marked_u(tmp_path):
    steps = [Step("ready", 1.0, "r", None), Step("knife_mouth", 10.0, "k", "knife")]
    collector = SmokeCollector(tmp_path / "s", steps, models=("main",))
    run(collector, 11.0, always_cigarette(0.05))
    collector.finish({})
    rows = list(csv.DictReader((tmp_path / "s" / "objects.csv").open()))
    assert rows and all(r["counted"] == "0" for r in rows)
    assert all(r["file"].endswith("_u.jpg") for r in rows)


def test_no_cigarette_box_no_objects_file(tmp_path):
    steps = [Step("ready", 1.0, "r", None), Step("fingers", 10.0, "f", "finger")]
    collector = SmokeCollector(tmp_path / "s", steps, models=("main",))

    def nothing(model, frame, view):
        return ObjectResult((), frozenset({CIG, BELT}), FRAME)

    run(collector, 11.0, nothing)
    collector.finish({})
    assert not (tmp_path / "s" / "objects.csv").exists()
    assert not (tmp_path / "s" / "objects").exists()
    assert (tmp_path / "s" / "labels.csv").is_file()  # the driver squares as always


def test_phone_boxes_are_not_kept_as_cigarette_boxes(tmp_path):
    steps = [Step("ready", 1.0, "r", None), Step("phone_ear", 10.0, "p", "phone")]
    collector = SmokeCollector(tmp_path / "s", steps, models=("phone",))

    def phone(model, frame, view):
        found = (ObjectDetection("cell phone", PHONE, 0.9, (800.0, 250.0, 900.0, 400.0)),)
        return ObjectResult(found, frozenset({PHONE}), FRAME)

    run(collector, 11.0, phone)
    collector.finish({})
    assert not (tmp_path / "s" / "objects.csv").exists()


def test_a_lookalike_session_never_writes_the_view_choice(tmp_path, monkeypatch, capsys):
    """The car's models/object_view.json must stay exactly as it is."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()
    view_file = tmp_path / "models" / "object_view.json"
    view_file.write_text('{"main": "driver", "phone": "full"}\n')
    before = view_file.read_bytes()
    saved = []
    monkeypatch.setattr(smoke_collect, "save_choice", lambda choice: saved.append(choice))
    seen = {}

    def fake_live(args, collector):
        seen["steps"] = [s.name for s in collector.steps]
        seen["turns"] = collector.turns
        run(collector, 11.0, always_cigarette())

    monkeypatch.setattr(smoke_collect, "run_live", fake_live)
    argv = ["--steps", "lookalike", "--name", "look-1", "--folder", str(tmp_path / "rec")]
    assert smoke_collect.main(argv) == 0
    assert saved == []  # save_choice never called
    assert view_file.read_bytes() == before
    assert seen["steps"][1] == "cig_mouth"
    assert {model for model, _ in seen["turns"]} == {"main"}  # the cigarette model only
    out = capsys.readouterr().out
    assert "a look-alike session only records" in out
    session = json.loads((tmp_path / "rec" / "look-1" / "session.json").read_text())
    assert session["steps_set"] == "lookalike"


def test_the_views_session_still_saves_the_choice(tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr(smoke_collect, "save_choice", lambda choice: saved.append(choice))
    monkeypatch.setattr(smoke_collect, "run_live", lambda args, collector: None)
    argv = ["--name", "day-9", "--folder", str(tmp_path / "rec")]
    assert smoke_collect.main(argv) == 0
    assert len(saved) == 1  # as before the patch
