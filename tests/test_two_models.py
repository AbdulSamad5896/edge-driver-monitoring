"""Automated tests for the two-models update: two object models taking turns (COCO for the
phone, ours for cigarette and seatbelt), the yawn and looking-down rules, the adapter's
search answer."""

import numpy as np
import pytest

from dms import driver_monitor as dm
from dms.behaviours import BehaviourTracker
from dms.calibrate import CalRow, judged
from dms.distraction import AttentionSettings, AttentionTracker
from dms.driver_state import Condition, MonitorSettings, conditions_of
from dms.drowsiness import EyeClosureTracker, YawnTracker
from dms.elm327 import ReplyKind, parse_pid_reply
from dms.face_detection import FaceDetection
from dms.head_pose import HeadPose
from dms.object_detection import ObjectDetection, ObjectResult
from dms.object_labels import ObjectKind
from dms.object_models import ObjectModels, only

PHONE, CIG, BELT = ObjectKind.PHONE, ObjectKind.CIGARETTE, ObjectKind.SEATBELT
FACE = FaceDetection((560.0, 200.0, 720.0, 400.0), 0.9, np.zeros((5, 2)))
EAR_BOX = (520.0, 260.0, 600.0, 380.0)  # beside the face: in the driver zone
BELT_BOX = (600.0, 420.0, 700.0, 700.0)  # across the chest: in the torso zone


def result(kinds, *found):
    detections = tuple(ObjectDetection(k.value, k, 0.8, box) for k, box in found)
    return ObjectResult(detections, frozenset(kinds), (1280, 720))


class FakeDetector:
    """Returns the same result every time, and counts its calls."""

    def __init__(self, kinds, *found, name="fake"):
        self.kinds, self.found, self.name, self.calls = frozenset(kinds), found, name, 0

    def detect(self, image):
        self.calls += 1
        return result(self.kinds, *self.found)

    def describe(self):
        return self.name


# --- taking turns ----------------------------------------------------------------------------


def test_the_models_take_turns_and_judge_their_own_kinds():
    ours = FakeDetector({PHONE, CIG, BELT}, (PHONE, EAR_BOX), (BELT, BELT_BOX), name="dms")
    coco = FakeDetector({PHONE}, (PHONE, EAR_BOX), name="coco")
    models = ObjectModels(ours, coco)
    first, second, third = (models.detect(None) for _ in range(3))
    assert (ours.calls, coco.calls) == (2, 1)
    assert first.kinds == {CIG, BELT} and [d.kind for d in first.detections] == [BELT]
    assert second.kinds == {PHONE} and third.kinds == {CIG, BELT}
    assert models.kinds == {PHONE, CIG, BELT}
    assert models.describe() == "dms + coco for the phone, by turns"


def test_one_model_is_unchanged():
    ours = FakeDetector({PHONE, CIG, BELT}, (PHONE, EAR_BOX))
    models = ObjectModels(ours)
    assert models.detect(None).kinds == {PHONE, CIG, BELT} and models.kinds == ours.kinds


def test_a_phone_model_must_see_phones():
    with pytest.raises(ValueError, match="cannot see phones"):
        ObjectModels(FakeDetector({PHONE}), FakeDetector({CIG}))


def test_only_keeps_detections_that_mean_nothing_to_the_dms():
    person = ObjectDetection("person", None, 0.9, (0.0, 0.0, 10.0, 10.0))
    res = ObjectResult((person,), frozenset({PHONE, BELT}), (1280, 720))
    assert only(res, frozenset({PHONE})).detections == (person,)


def test_the_tracker_keeps_each_kind_from_its_own_model():
    tracker = BehaviourTracker()
    t = 0.0
    for _ in range(30):  # 4 s: ours (belt worn, no phone), COCO (phone at the ear), ...
        state = tracker.update(t, FACE, result({CIG, BELT}, (BELT, BELT_BOX)))
        t += 1 / 15
        state = tracker.update(t, FACE, result({PHONE}, (PHONE, EAR_BOX)))
        t += 1 / 15
    assert state.phone.available and state.phone.active  # from COCO
    assert state.no_seatbelt.available and not state.no_seatbelt.active  # from ours
    assert state.belt_seen is True  # kept through the COCO frame
    assert {d.kind for d in state.objects} == {PHONE, BELT}  # both models in the picture


# --- the yawn and looking down --------------------------------------------------------------


def pose(yaw=0.0, pitch=0.0):
    return HeadPose(yaw, pitch, 0.0, 65.0, 0.5, np.zeros(3), np.zeros(3))


def run(tracker, start, seconds, head, mar=0.03, fps=30):
    state = None
    for n in range(round(seconds * fps)):
        state = tracker.update(start + n / fps, head, 60.0, mar)
    return state


def distracted(state):
    eyes = EyeClosureTracker().update(0.0, None)
    yawn = YawnTracker().update(0.0, None)
    behaviour = BehaviourTracker().state
    return Condition.DISTRACTED in conditions_of(MonitorSettings(), eyes, yawn, state, behaviour)


CAR = AttentionSettings(start_neutral_yaw_deg=0.0, start_neutral_pitch_deg=0.0,
                        pitch_down_limit_deg=24.0, learn_min_speed_kmh=999.0)  # fmt: skip


def test_drive_5_a_yawn_tips_the_head_back_without_an_alert():
    tracker = AttentionTracker(CAR)
    run(tracker, 0, 1, pose())
    state = run(tracker, 1, 4, pose(pitch=-30), mar=0.6)  # yawning, head 30 degrees back
    assert state.yawn_up_ignored and not state.looking_away and not distracted(state)
    state = run(tracker, 5, 1.5, pose(pitch=-28))  # mouth closed, head still back: held
    assert not state.looking_away


def test_looking_up_without_a_yawn_still_counts():
    tracker = AttentionTracker(CAR)
    run(tracker, 0, 1, pose())
    state = run(tracker, 1, 4, pose(pitch=-30))
    assert state.looking_away and distracted(state)


def test_texting_in_the_lap_is_distraction_after_4_s():
    tracker = AttentionTracker(CAR)  # down limit 24: texting at 21 never crosses it
    assert CAR.down_sustained == 18.0
    run(tracker, 0, 1, pose())
    state = run(tracker, 1, 3.5, pose(pitch=21))
    assert not state.looking_away and not distracted(state)  # not yet: 3.5 s
    state = run(tracker, 4.5, 1.0, pose(pitch=21))  # (the smoothed pitch passes 18 a bit late)
    assert state.down_for_s > 4.0 and distracted(state)


def test_a_speedometer_glance_is_not_distraction():
    tracker = AttentionTracker(CAR)
    run(tracker, 0, 1, pose())
    for k in range(5):  # five glances of 1.2 s at 20 degrees, 3 s apart
        state = run(tracker, 1 + 4.2 * k, 1.2, pose(pitch=20))
        assert not distracted(state)
        run(tracker, 2.2 + 4.2 * k, 3, pose())


def test_wrong_down_settings_are_refused():
    with pytest.raises(ValueError, match="down_sustained_deg"):
        AttentionSettings(down_sustained_deg=30.0)


# --- driver_monitor and calibrate -------------------------------------------------------------


def test_driver_monitor_with_a_simulated_phone_model(capsys):
    argv = ["--simulated", "--seconds", "2", "--no-files", "--phone-model", "simulated"]
    assert dm.main(argv) == 0
    out = capsys.readouterr().out
    assert "for the phone, by turns" in out and "(each model every 2)" in out


def test_the_phone_model_is_automatic(tmp_path, monkeypatch):
    parse = dm.build_parser().parse_args
    monkeypatch.setattr(dm, "DEFAULT_PHONE_MODEL", tmp_path / "yolov8s.hef")
    assert dm.phone_model_choice(parse([])) is None  # not there: off
    (tmp_path / "yolov8s.hef").touch()
    assert dm.phone_model_choice(parse([])) == tmp_path / "yolov8s.hef"
    assert dm.phone_model_choice(parse(["--phone-model", "none"])) is None
    assert dm.phone_model_choice(parse(["--object-labels", "coco"])) is None  # COCO already
    assert dm.phone_model_choice(parse(["--simulated"])) is None


def test_calibration_counts_only_the_frames_that_looked():
    phone_frame = CalRow(0.0, "road", object_frame=True, kinds="phone")
    belt_frame = CalRow(0.0, "road", object_frame=True, kinds="cigarette+seatbelt")
    old = CalRow(0.0, "road", object_frame=True)  # before this update: every kind
    assert judged(phone_frame, "phone") and not judged(belt_frame, "phone")
    assert judged(old, "phone") and judged(old, "cigarette")


def test_the_adapters_search_answer_is_not_an_error():
    reply = parse_pid_reply("4100BE1FB810\r", "010D")  # drive 5
    assert reply.kind == ReplyKind.ERROR and reply.search_probe
    assert not parse_pid_reply("?\r", "010D").search_probe
