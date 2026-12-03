"""Update 0.7.13 - drive 20's false phone alarms: a phone must be big enough for the face."""

from __future__ import annotations

import csv

import cv2
import numpy as np
import pytest

from dms.behaviours import (
    BehaviourSettings,
    BehaviourTracker,
    phone_big_enough,
    phone_size_faces,
)
from dms.face_detection import FaceDetection
from dms.object_detection import ObjectDetection, ObjectResult
from dms.object_labels import ObjectKind

FACE = FaceDetection((560.0, 200.0, 714.0, 390.0), 0.9, np.zeros((5, 2)))  # 154 px wide
# drive 20, 580.37 s: the light strip beside the cheek - 0.43, sounded PHONE_USE
STRIP = ObjectDetection("cell phone", ObjectKind.PHONE, 0.43, (528.0, 210.0, 553.0, 266.0))
# drive 20, 409.53 s: the real phone at the ear, the smallest real one - 0.81
AT_EAR = ObjectDetection("cell phone", ObjectKind.PHONE, 0.81, (520.0, 200.0, 599.0, 300.0))
# drive 20, 190.3 s: the real phone in the hand, low
LOW = ObjectDetection("cell phone", ObjectKind.PHONE, 0.55, (560.0, 520.0, 733.0, 658.0))
CIG = ObjectDetection("cigarette", ObjectKind.CIGARETTE, 0.6, (640.0, 360.0, 660.0, 366.0))


def test_the_size_is_the_long_side_in_face_widths():
    assert phone_size_faces(STRIP, FACE.width) == pytest.approx(56 / 154)
    assert phone_size_faces(AT_EAR, FACE.width) == pytest.approx(100 / 154)
    assert phone_size_faces(LOW, FACE.width) == pytest.approx(173 / 154)


def test_drive_20s_strip_is_too_small_and_the_real_phones_are_not():
    s = BehaviourSettings()
    assert s.phone_min_face_widths == 0.45  # 0.7.14 (0.7.13: 0.5)
    assert not phone_big_enough(STRIP, FACE.width, 0.5)
    assert phone_big_enough(AT_EAR, FACE.width, 0.5)
    assert phone_big_enough(LOW, FACE.width, 0.5)


def test_no_face_size_or_a_zero_setting_means_no_check():
    assert phone_big_enough(STRIP, None, 0.5)
    assert phone_big_enough(STRIP, 0.0, 0.5)
    assert phone_big_enough(STRIP, FACE.width, 0.0)


def counted(detections, settings=None):
    tracker = BehaviourTracker(settings or BehaviourSettings())
    kinds = frozenset({ObjectKind.PHONE, ObjectKind.CIGARETTE})
    objects = ObjectResult(tuple(detections), kinds, (1280, 720))
    return tracker.update(1.0, FACE, objects).counted


def test_the_car_no_longer_counts_the_strip():
    assert counted([STRIP, AT_EAR, LOW, CIG]) == (AT_EAR, LOW, CIG)
    old = BehaviourSettings(phone_min_face_widths=0.0)  # 0.7.12 and before
    assert STRIP in counted([STRIP], old)


def test_the_size_check_judges_phones_only():
    tiny_cigarette = ObjectDetection("cigarette", ObjectKind.CIGARETTE, 0.6, (650, 360, 656, 362))
    assert counted([tiny_cigarette]) == (tiny_cigarette,)


# --- object_rescore on a parked session ---------------------------------------------------


def session(tmp_path):
    folder = tmp_path / "smoke" / "night-9"
    folder.mkdir(parents=True)
    rows = []
    for n, (label, step) in enumerate(
        [("none", "none_wheel")] * 3 + [("phone", "phone_ear")] * 3 + [("cig", "mouth")] * 2, 1
    ):
        name = f"{n:05d}_{label}_{step}.jpg"
        cv2.imwrite(str(folder / name), np.full((640, 640, 3), 100, np.uint8))
        rows.append([name, label, step, f"{10 + n * 0.5:.3f}", 500, 40, 1140, 680])
    with (folder / "labels.csv").open("w", newline="") as file:
        w = csv.writer(file)
        w.writerow(["file", "label", "step", "t", "x1", "y1", "x2", "y2"])
        w.writerows(rows)
    return folder


def test_a_parked_session_is_read_with_its_steps(tmp_path):
    from dms.object_rescore import pictures

    found = pictures(session(tmp_path))
    assert [p.step for p in found] == ["none_wheel"] * 3 + ["phone_ear"] * 3 + ["mouth"] * 2
    assert [p.phone for p in found] == [False] * 3 + [True] * 3 + [False] * 2


def test_object_rescore_judges_a_session_step_by_step(tmp_path, capsys):
    from dms import object_rescore

    folder = session(tmp_path)
    assert object_rescore.main([str(folder), "--simulated"]) == 0
    out = capsys.readouterr().out
    assert "Pictures       : 8 (parked session)" in out
    assert "face = simulated SCRFD" in out
    assert "phone_ear" in out and "Result         : " in out
    rows = list(csv.DictReader((tmp_path / "smoke" / "night-9_rescore" / "boxes.csv").open()))
    assert all(r["face_w"] for r in rows)  # the simulated face is always found
    phones = [r for r in rows if r["kind"] == "phone"]
    for r in phones:
        size = max(float(r["x2"]) - float(r["x1"]), float(r["y2"]) - float(r["y1"]))
        assert float(r["faces"]) == pytest.approx(size / float(r["face_w"]), abs=0.01)
        assert r["counts"] == str(int(r["sure"] == "1" and float(r["faces"]) >= 0.45))


def counts(pictures, sure, kept):
    from dms.object_rescore import StepCount

    return StepCount(pictures=pictures, phone_sure=sure, phone_counts=kept)


def test_the_verdict():
    from dms.object_rescore import Rescore, verdict

    def result(ear, free):
        r = Rescore(phone_steps={"phone_ear"})
        r.steps = {"phone_ear": ear, "none_wheel": free}
        return r

    assert verdict(result(counts(48, 40, 39), counts(100, 9, 2))).passed  # 98 %, 2 %
    assert not verdict(result(counts(48, 40, 37), counts(100, 9, 0))).passed  # 92 % kept
    assert not verdict(result(counts(48, 40, 40), counts(100, 9, 3))).passed  # 3 % left
    assert not verdict(result(counts(48, 0, 0), counts(100, 0, 0))).passed  # no phone seen
    assert verdict(Rescore()) is None  # a drive: nobody knows where the phones were


def test_without_a_face_model_no_size_check(tmp_path, capsys):
    from dms import object_rescore

    folder = session(tmp_path)
    assert object_rescore.main([str(folder), "--simulated", "--detector", "none"]) == 0
    rows = list(csv.DictReader((tmp_path / "smoke" / "night-9_rescore" / "boxes.csv").open()))
    assert all(r["face_w"] == "" and r["counts"] == r["sure"] for r in rows)
