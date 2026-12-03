"""Update 0.7.12 - from drive 20 (night, 2026-11-14): smoking flicker, object boxes, timer."""

from __future__ import annotations

import csv

import numpy as np

from dms.behaviours import BehaviourSettings, RepeatSettings, SmokingTracker
from dms.drive_pictures import DrivePictures, PictureSettings, object_crop_box
from dms.object_detection import ObjectDetection, ObjectResult
from dms.object_labels import ObjectKind
from dms.object_log import ObjectLog, model_name

# --- 1. SMOKING no longer flickers when its 60 s hold ends ------------------------------


def track(sightings, seconds, rate=7.5):
    tracker = SmokingTracker(BehaviourSettings().cigarette, RepeatSettings())
    return [
        (k / rate, tracker.update(k / rate, sightings(k / rate)))
        for k in range(int(seconds * rate))
    ]


def switches(states):
    return sum(
        1 for (_, a), (_, b) in zip(states, states[1:], strict=False) if a.active != b.active
    )


def test_smoking_ends_once_when_the_hold_runs_out():
    """Drive 20, 591.7-593.3 s: puffs every ~8 s, then none. 60 s after the last puff the
    event ended, but the puffs still in the 90 s window filled 4 slots of 10 s, so the
    repeat rule switched it back on - on and off every frame until they aged out."""

    def puffs(t):
        return t < 40 and (t % 8) < 0.5  # puffs at 0, 8, ..., 32 s: 5 slots

    states = track(puffs, 140)
    assert switches(states) == 2  # on once, off once
    off_at = next(t for t, s in states if t > 40 and not s.active)
    assert 92 <= off_at <= 93.5  # 60 s after the last puff (32.4 s), not later
    assert not any(s.active for t, s in states if t >= off_at)


def test_the_repeat_rule_still_starts_smoking_with_a_fresh_puff():
    """The fix must not cost the drive-10 catch: puffs again and again, each one fresh."""

    def puffs(t):
        return t >= 20 and (t % 18) < 0.6

    states = track(puffs, 180)
    assert any(s.active for _, s in states)


# --- 2. every phone and cigarette box is recorded --------------------------------------


PHONE = ObjectDetection("cell phone", ObjectKind.PHONE, 0.47, (600.0, 400.0, 660.0, 470.0))
CIG = ObjectDetection("cigarette", ObjectKind.CIGARETTE, 0.62, (700.0, 300.0, 730.0, 310.0))
CUP = ObjectDetection("cup", None, 0.9, (100.0, 100.0, 150.0, 160.0))
BELT = ObjectDetection("seatbelt", ObjectKind.SEATBELT, 0.8, (500.0, 400.0, 600.0, 700.0))


def result(detections, kinds):
    return ObjectResult(tuple(detections), frozenset(kinds), (1280, 720))


def test_the_log_keeps_phone_and_cigarette_boxes_with_where_and_whether_they_counted(tmp_path):
    log = ObjectLog(tmp_path / "d_objects.csv")
    phone_call = result([PHONE, CUP], {ObjectKind.PHONE})
    assert model_name(phone_call) == "phone"
    logged = log.add(12.5, phone_call, (400, 0, 1120, 720), counted=(PHONE,))
    main_call = result([CIG, BELT], {ObjectKind.CIGARETTE, ObjectKind.SEATBELT})
    assert model_name(main_call) == "main"
    log.add(12.6, main_call, None, counted=())
    log.close()
    assert logged == [(PHONE, True)]  # the cup and the belt are not logged
    rows = list(csv.DictReader((tmp_path / "d_objects.csv").open()))
    assert [(r["model"], r["kind"], r["counted"]) for r in rows] == [
        ("phone", "phone", "1"),
        ("main", "cigarette", "0"),
    ]
    assert rows[0]["score"] == "0.470" and rows[0]["x1"] == "600.0" and rows[0]["vx2"] == "1120"
    assert rows[1]["vx1"] == ""  # the whole frame
    assert log.describe().startswith("cigarette 1 (0 counted), phone 1 (1 counted)")


def test_the_log_is_on_disk_line_by_line(tmp_path):
    """A power cut must not lose the boxes: each line is flushed as it is written."""
    log = ObjectLog(tmp_path / "d_objects.csv")
    log.add(1.0, result([PHONE], {ObjectKind.PHONE}), None, counted=())
    assert len((tmp_path / "d_objects.csv").read_text().splitlines()) == 2  # still open
    log.close()


def test_a_picture_of_each_box_at_most_twice_a_second_per_kind(tmp_path):
    pictures = DrivePictures(tmp_path / "c", tmp_path / "v", objects_folder=tmp_path / "o")
    frame = np.full((720, 1280, 3), 128, np.uint8)
    for k in range(10):  # 10 model calls in 1 s: phone and cigarette each time
        pictures.object_boxes(k * 0.1, frame, [(PHONE, True), (CIG, False)])
    pictures.close()
    names = sorted(p.name for p in (tmp_path / "o").iterdir())
    assert names == [
        "0000.00_cigarette_0.62_u.jpg",
        "0000.00_phone_0.47_c.jpg",
        "0000.50_cigarette_0.62_u.jpg",
        "0000.50_phone_0.47_c.jpg",
    ]
    assert "+ 4 object pictures" in pictures.describe()


def test_the_crop_keeps_the_hand_and_stays_in_the_frame():
    s = PictureSettings()
    assert object_crop_box(PHONE.box, 1280, 720, s) == (570, 365, 690, 505)  # +50 % each side
    assert object_crop_box(CIG.box, 1280, 720, s) == (667, 257, 763, 353)  # at least 96 px
    assert object_crop_box((1270.0, 700.0, 1300.0, 740.0), 1280, 720, s) == (1237, 672, 1280, 720)


def test_a_drive_records_its_boxes(tmp_path, capsys):
    import dms.driver_monitor as dm

    prefix = tmp_path / "drive99"
    assert dm.main(["--simulated", "--seconds", "6", "--prefix", str(prefix)]) == 0
    out = capsys.readouterr().out
    assert "Object boxes  : cigarette " in out and "drive99_objects.csv" in out
    rows = list(csv.DictReader((tmp_path / "drive99_objects.csv").open()))
    assert rows and all(r["kind"] in ("phone", "cigarette") for r in rows)
    assert any((tmp_path / "drive99_objects").iterdir())


# --- 3. object_rescore: the car's models over a drive's driver pictures -----------------


def test_object_rescore_writes_boxes_marked_pictures_and_crops(tmp_path, capsys):
    import cv2

    from dms import object_rescore

    view = tmp_path / "drive20_view"
    view.mkdir()
    for t in (547.32, 548.0, 549.5):
        cv2.imwrite(str(view / f"{t:07.2f}_p.jpg"), np.full((665, 665, 3), 90, np.uint8))
    (view / "notes.txt").write_text("not a picture")
    assert object_rescore.main([str(view), "--simulated", "--from", "547.5"]) == 0
    out = tmp_path / "drive20_rescore"
    assert "Pictures       : 2 (drive)" in capsys.readouterr().out
    rows = list(csv.DictReader((out / "boxes.csv").open()))
    assert {r["picture"] for r in rows} <= {"0548.00_p.jpg", "0549.50_p.jpg"}
    assert all(r["kind"] in ("phone", "cigarette") for r in rows)
    assert len(list((out / "crops").iterdir())) == len(rows)
    assert len(list((out / "marked").iterdir())) == len({r["picture"] for r in rows})


def test_object_rescore_says_what_is_wrong(tmp_path, capsys):
    from dms import object_rescore

    assert object_rescore.main([str(tmp_path / "nothing")]) == 1
    (tmp_path / "empty_view").mkdir()
    assert object_rescore.main([str(tmp_path / "empty_view"), "--simulated"]) == 1
    assert object_rescore.main([str(tmp_path / "empty_view"), "--simulated"]) == 1
    (tmp_path / "v").mkdir()
    (tmp_path / "v" / "0001.00_n.jpg").write_bytes(b"x")
    assert object_rescore.main([str(tmp_path / "v"), "--objects", "missing.hef"]) == 1
    assert "not found" in capsys.readouterr().err


def test_with_two_models_each_judges_its_own_kind():
    from dms.object_rescore import judges

    assert judges("phone", ObjectKind.PHONE, True) and not judges("main", ObjectKind.PHONE, True)
    assert judges("main", ObjectKind.CIGARETTE, True)
    assert not judges("phone", ObjectKind.CIGARETTE, True)
    assert judges("main", ObjectKind.PHONE, False)  # one model judges everything
    assert not judges("main", ObjectKind.SEATBELT, False) and not judges("main", None, False)


# --- 4. the preview's timer --------------------------------------------------------------


def test_the_preview_gets_the_time_left(monkeypatch):
    import dms.driver_monitor as dm
    from dms.preview import PAGE_HTML, PreviewServer

    seen = []
    monkeypatch.setattr(PreviewServer, "wants_frame", lambda self: True)
    monkeypatch.setattr(PreviewServer, "publish", lambda self, image, info: seen.append(info))
    assert dm.main(["--simulated", "--seconds", "3", "--no-files", "--preview", "0"]) == 0
    assert seen and all(i["drive_total_s"] == 3.0 for i in seen)
    left = [i["drive_left_s"] for i in seen]
    assert left[0] >= 2.0 and left[-1] <= 1.0 and min(left) >= 0.0  # counts down, never < 0
    assert left == sorted(left, reverse=True)
    assert 'id="tleft"' in PAGE_HTML and "function mmss(sec)" in PAGE_HTML
