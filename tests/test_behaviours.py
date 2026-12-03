"""Automated tests for dms.behaviours: zones, evidence over time, and the three behaviours."""

import numpy as np
import pytest

from dms.behaviours import (
    BehaviourSettings,
    BehaviourTracker,
    EvidenceSettings,
    EvidenceTracker,
    ZoneSettings,
    driver_zone,
    share_inside,
    torso_zone,
)
from dms.face_detection import FaceDetection
from dms.object_detection import ObjectDetection, ObjectResult
from dms.object_labels import COCO_LABELS, DMS_LABELS, ObjectKind, kind_of, kinds_in

FPS = 30
FACE = FaceDetection((600.0, 200.0, 700.0, 330.0), 0.9, np.zeros((5, 2)))  # 100 x 130 px
FRAME_SIZE = (1280, 720)


def thing(label, box, score=0.8):
    return ObjectDetection(label, kind_of(label), score, box)


def scene(*detections, labels=DMS_LABELS):
    return ObjectResult(tuple(detections), kinds_in(labels), FRAME_SIZE)


def run(tracker, seconds, objects, face=FACE, start=0.0):
    """Feed the same scene for `seconds` at 30 fps; return every state."""
    return [tracker.update(start + n / FPS, face, objects) for n in range(round(seconds * FPS))]


def first_active(states, name, start=0.0):
    hits = [i for i, s in enumerate(states) if getattr(s, name).active]
    return start + hits[0] / FPS if hits else None


BELT = thing("seatbelt", (620.0, 330.0, 820.0, 600.0))
PHONE_IN_HAND = thing("phone", (640.0, 420.0, 700.0, 520.0))
PHONE_AT_EAR = thing("phone", (690.0, 230.0, 740.0, 330.0))
PASSENGER_PHONE = thing("phone", (100.0, 420.0, 160.0, 520.0))  # far to the side


def test_zones_are_measured_in_face_sizes():
    z = ZoneSettings()
    assert driver_zone(FACE, FRAME_SIZE, z) == (400.0, 135.0, 900.0, 720.0)
    assert torso_zone(FACE, FRAME_SIZE, z) == (450.0, 297.5, 850.0, 720.0)  # clipped below
    near = FaceDetection((500.0, 100.0, 700.0, 360.0), 0.9, np.zeros((5, 2)))  # twice as big
    x1, y1, x2, y2 = driver_zone(near, FRAME_SIZE, z)
    assert (x2 - x1) == 2 * 500.0  # the zone grows with the face


def test_share_inside():
    zone = (0.0, 0.0, 100.0, 100.0)
    assert share_inside((10, 10, 20, 20), zone) == 1.0
    assert share_inside((90, 0, 110, 10), zone) == pytest.approx(0.5)
    assert share_inside((200, 200, 210, 210), zone) == 0.0
    assert share_inside((5, 5, 5, 9), zone) == 0.0  # a box without area


def test_evidence_tracker_switches_with_hysteresis():
    tracker = EvidenceTracker(EvidenceSettings(3.0, 0.6, 0.3, 1.5, 0.4))
    states = [tracker.update(n / FPS, True) for n in range(FPS)]  # 1 s of evidence
    assert not states[-1].active  # min_valid_s is 1.5 s
    states = [tracker.update(1 + n / FPS, True) for n in range(FPS)]
    assert states[-1].active and states[-1].fraction == pytest.approx(1.0)
    # Evidence stops: still on at 50 % (above the 30 % off-level), off below 30 %.
    states = [tracker.update(2 + n / FPS, False) for n in range(3 * FPS)]
    on = [s.active for s in states]
    assert on[round(1.4 * FPS)] and not on[-1]


def test_unknown_time_counts_for_nothing():
    tracker = EvidenceTracker(EvidenceSettings(3.0, 0.6, 0.3, 1.5, 0.4))
    for n in range(3 * FPS):
        state = tracker.update(n / FPS, None)
    assert state.fraction is None and not state.active


def test_phone_in_hand_or_at_ear_is_phone_use():
    for phone in (PHONE_IN_HAND, PHONE_AT_EAR):
        tracker = BehaviourTracker()
        run(tracker, 3.0, scene(BELT))  # 3 s of driving without a phone fill the window
        states = run(tracker, 3.0, scene(BELT, phone), start=3.0)
        # 60 % of the 3 s window = 1.8 s after the phone appears
        assert first_active(states, "phone", start=3.0) == pytest.approx(4.8, abs=0.05)
        assert states[-1].counted == (BELT, phone)


def test_at_the_start_min_valid_decides():
    states = run(BehaviourTracker(), 3.0, scene(BELT, PHONE_IN_HAND))
    assert first_active(states, "phone") == pytest.approx(1.5, abs=0.05)  # min_valid_s


def test_a_passenger_phone_or_a_weak_detection_does_not_count():
    for phone in (PASSENGER_PHONE, thing("phone", PHONE_IN_HAND.box, score=0.3)):
        states = run(BehaviourTracker(), 5.0, scene(BELT, phone))
        assert first_active(states, "phone") is None
        assert phone not in states[-1].counted and phone in states[-1].objects


def test_a_flickering_detector_still_decides():
    """The detector misses the phone in 1 of every 5 frames: it is still phone use."""
    tracker = BehaviourTracker()
    states = [
        tracker.update(n / FPS, FACE, scene(BELT, PHONE_IN_HAND) if n % 5 else scene(BELT))
        for n in range(6 * FPS)
    ]
    assert first_active(states, "phone") is not None
    assert all(s.phone.active for s in states[-2 * FPS :])  # and it does not flicker


def test_no_belt_in_the_torso_zone_is_no_seatbelt():
    states = run(BehaviourTracker(), 6.0, scene())  # nothing at all detected
    assert first_active(states, "no_seatbelt") == pytest.approx(4.0, abs=0.05)  # min_valid_s
    worn = run(BehaviourTracker(), 6.0, scene(BELT))
    assert first_active(worn, "no_seatbelt") is None
    elsewhere = thing("seatbelt", (40.0, 300.0, 200.0, 600.0))  # the passenger's belt
    states = run(BehaviourTracker(), 6.0, scene(elsewhere))
    assert first_active(states, "no_seatbelt") is not None


def test_buckling_up_ends_no_seatbelt():
    tracker = BehaviourTracker()
    run(tracker, 8.0, scene())
    states = run(tracker, 6.0, scene(BELT), start=8.0)
    assert states[0].no_seatbelt.active
    # missing share falls from 100 % to the 50 % off-level after half the 8 s window
    off = next(i for i, s in enumerate(states) if not s.no_seatbelt.active) / FPS
    assert off == pytest.approx(4.0, abs=0.1)


CIGARETTE = thing("cigarette", (650, 300, 690, 312))


def test_smoking_is_judged_after_twenty_seconds():
    states = run(BehaviourTracker(), 22.0, scene(BELT, CIGARETTE))
    # min_valid_s 20 s: at 20 s the share is 100 %, far above the 6 % on-level (0.7.7)
    assert first_active(states, "cigarette") == pytest.approx(20.0, abs=0.05)


def test_a_cigarette_seen_now_and_then_is_still_smoking():
    """Drive 7: you smoked for minutes, the model saw the cigarette in 2-7 % of frames."""
    tracker = BehaviourTracker()
    states = []
    for second in range(60):  # seen for 1 frame in every 8 (12 %), the rest missed
        for n in range(30):
            seen = (second * 30 + n) % 8 == 0
            objects = scene(BELT, CIGARETTE) if seen else scene(BELT)
            states.append(tracker.update(second + n / 30, FACE, objects))
    assert states[-1].cigarette.active  # 12 % > 6 %: smoking
    for n in range(30 * 70):  # then 70 s without a cigarette
        states.append(tracker.update(60 + n / 30, FACE, scene(BELT)))
    gone = [i for i, s in enumerate(states[1800:]) if not s.cigarette.active]
    # Update 0.7.9: one event per cigarette - it ends 60 s after the last sighting
    # (RepeatSettings.hold_s), no longer 30 s: the pause between two puffs is not the end.
    assert 59 <= gone[0] / 30 <= 61


def test_one_second_of_a_false_cigarette_is_not_smoking():
    tracker = BehaviourTracker()
    states = run(tracker, 15.0, scene(BELT))
    states += run(tracker, 1.0, scene(BELT, CIGARETTE), start=15.0)  # 1 s of 20 s: 5 %
    states += run(tracker, 30.0, scene(BELT), start=16.0)
    assert not any(s.cigarette.active for s in states)


def test_a_coco_model_cannot_judge_smoking_or_seatbelt():
    coco = scene(thing("cell phone", PHONE_IN_HAND.box), labels=COCO_LABELS)
    assert coco.kinds == {ObjectKind.PHONE}
    states = run(BehaviourTracker(), 6.0, coco)
    last = states[-1]
    assert last.phone.available and last.phone.active
    assert not last.cigarette.available and not last.no_seatbelt.available
    assert not last.no_seatbelt.active  # NOT "no seatbelt": it simply cannot tell


def test_no_face_means_unknown_not_absent():
    tracker = BehaviourTracker()
    states = run(tracker, 6.0, scene(), face=None)  # nobody visible, no belt visible
    assert all(s.no_seatbelt.evidence is None for s in states)
    assert not states[-1].no_seatbelt.active and states[-1].driver_zone is None


def test_frames_without_object_detection_keep_the_last_state():
    tracker = BehaviourTracker()
    before = run(tracker, 3.0, scene(BELT, PHONE_IN_HAND))[-1]
    assert tracker.update(3.1, FACE, None) is before


def test_settings_can_be_changed():
    quick = BehaviourSettings(phone=EvidenceSettings(1.0, 0.5, 0.2, 0.5, 0.4))
    states = run(BehaviourTracker(quick), 2.0, scene(BELT, PHONE_IN_HAND))
    assert first_active(states, "phone") == pytest.approx(0.5, abs=0.05)
