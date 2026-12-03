"""Automated tests for the calibration update inside the trackers: learning only on the move,
the calibrated start pose, the eyes judged near the road only, the eye mode, the light check
for the seatbelt and the ignore zones.

Each test is one lesson from the first real drives, acted out with invented numbers.
"""

from dataclasses import replace

import numpy as np
import pytest
from face_samples import INTRINSICS, face_result
from test_behaviours import BELT, FACE, FPS, scene, thing

from dms.behaviours import BehaviourSettings, BehaviourTracker, IgnoreZone, zone_light
from dms.distraction import AttentionSettings, AttentionTracker
from dms.driver_state import Condition, DriverMonitor, MonitorSettings
from dms.drowsiness import EyeClosureTracker, EyeSettings
from dms.face_metrics import FaceMeasurements
from dms.head_pose import HeadPose
from dms.simulated_driver import ScriptPose

FRAME_NS = 1_000_000_000 // FPS


def pose(yaw=0.0, pitch=0.0):
    return HeadPose(yaw, pitch, 0.0, 60.0, 1.0, np.zeros(3), np.zeros(3))


def look(tracker, start, seconds, yaw, speed):
    state = None
    for n in range(round(seconds * FPS)):
        state = tracker.update(start + n / FPS, pose(yaw), speed)
    return state


# --- the neutral pose ---------------------------------------------------------------------


def test_parked_glances_at_a_laptop_are_not_learned_as_the_road():
    """Drive 1: 95 s parked, looking 40 degrees to the side; then driving, looking ahead."""
    tracker = AttentionTracker()
    look(tracker, 0, 95, yaw=-40, speed=0.0)  # parked: nothing is learned
    assert not tracker.calibrated
    state = look(tracker, 95, 30, yaw=0, speed=30.0)  # driving, eyes on the road
    assert state.calibrated and state.neutral_yaw_deg == pytest.approx(0.0, abs=0.5)
    assert not state.looking_away and state.away_for_s == 0.0


def test_the_old_behaviour_learned_the_laptop():
    """The same drive with learning at any speed (Stage 7): 40 degrees 'away' on the road."""
    tracker = AttentionTracker(AttentionSettings(learn_min_speed_kmh=0.0))
    look(tracker, 0, 95, yaw=-40, speed=0.0)
    state = look(tracker, 95, 5, yaw=0, speed=30.0)
    assert state.yaw_deg == pytest.approx(40.0, abs=1.0) and state.looking_away


def test_unknown_speed_still_learns_as_before():
    tracker = AttentionTracker()
    state = look(tracker, 0, 15, yaw=7, speed=None)  # no speed source: the desk
    assert state.calibrated and state.neutral_yaw_deg == pytest.approx(7.0)


def test_a_calibrated_start_pose_judges_from_the_first_frame():
    settings = AttentionSettings(start_neutral_yaw_deg=12.0, start_neutral_pitch_deg=-5.0)
    tracker = AttentionTracker(settings)
    state = tracker.update(0.0, pose(12.0, -5.0), 0.0)
    assert state.calibrated and state.yaw_deg == pytest.approx(0.0)
    # Parked, but turned 55 degrees (parked counts as slow: the limit is 30 + 15 = 45)
    state = look(tracker, 0.1, 4, yaw=12 + 55, speed=0.0)
    assert state.looking_away and state.away_for_s > 3.0


# --- the eyes -----------------------------------------------------------------------------


def test_the_eye_baseline_is_not_learned_when_told_not_to():
    tracker = EyeClosureTracker()
    for n in range(10 * FPS):
        state = tracker.update(n / FPS, 0.36, learn=False)  # parked, head at an odd angle
    assert state.baseline == EyeSettings().default_open_ear  # still the default, not 0.36
    for n in range(10 * FPS):
        state = tracker.update(10 + n / FPS, 0.24)  # driving: learned
    assert state.baseline == pytest.approx(0.24)


def test_eye_modes():
    m = FaceMeasurements(ear_right=0.30, ear_left=0.18, mar=0.0, width_right=40.0, width_left=25)
    assert m.ear_for("both") == pytest.approx(0.24)
    assert m.ear_for("left") == 0.18 and m.ear_for("right") == 0.30
    assert m.ear_for("wider") == 0.30  # the right eye looks wider: it is nearer the camera
    same = replace(m, width_left=38.0)  # both about as wide: the mean
    assert same.ear_for("wider") == pytest.approx(0.24)
    with pytest.raises(ValueError, match="eye_mode"):
        EyeSettings(eye_mode="nearest")


def calibrated_monitor(settings=None):
    monitor = DriverMonitor(INTRINSICS, settings)
    for n in range(12 * FPS):
        monitor.update(n * FRAME_NS, face_result(ScriptPose()))
    return monitor, 12 * FPS


def turned(settings):
    """A calibrated monitor, then one second with the head turned a little."""
    monitor, n = calibrated_monitor(settings)
    for k in range(FPS):  # the scripted face turned a little
        state = monitor.update((n + k) * FRAME_NS, face_result(ScriptPose(yaw_deg=20)))
    return state


def test_eyes_are_judged_only_with_the_head_near_the_road():
    state = turned(None)  # about 13 degrees from the neutral pose: inside the default 15
    assert 5 < state.attention.yaw_deg < 15 and state.eyes.measurable
    strict = MonitorSettings()
    strict = replace(strict, eyes=replace(strict.eyes, head_limit_deg=5.0))
    state = turned(strict)  # outside 5: still on the road for distraction, but no eyes
    assert state.attention.head_on_road and not state.eyes.measurable


def test_closed_eyes_facing_the_road_are_still_a_microsleep():
    monitor, n = calibrated_monitor()
    for k in range(round(1.2 * FPS)):
        state = monitor.update(
            (n + k) * FRAME_NS, face_result(ScriptPose(eye_open=0.2)), speed_kmh=60.0
        )
    assert Condition.MICROSLEEP in state.conditions


# --- the seatbelt in the dark ---------------------------------------------------------------


def picture(level):
    """A picture of one grey level with some texture (contrast about 10)."""
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 10, (720, 1280, 1))
    return np.clip(level + noise, 0, 255).astype(np.uint8).repeat(3, axis=2)


def run(tracker, seconds, objects, image, start=0.0):
    return [
        tracker.update(start + n / FPS, FACE, objects, image) for n in range(round(seconds * FPS))
    ]


def test_zone_light_measures_brightness_and_contrast():
    light, spread = zone_light(picture(120), (100, 100, 500, 400))
    assert light == pytest.approx(120, abs=1) and spread == pytest.approx(10, abs=1)
    assert zone_light(picture(120), (10, 10, 10, 10)) == (0.0, 0.0)  # an empty zone


def test_no_belt_seen_in_the_dark_is_not_no_seatbelt():
    tracker = BehaviourTracker()
    states = run(tracker, 12, scene(), picture(3))  # black chest, nothing detected
    assert not any(s.no_seatbelt.active for s in states)
    assert states[-1].belt_visible is False and states[-1].no_seatbelt.fraction is None
    assert tracker.belt_dark_s == pytest.approx(12, abs=0.1) and tracker.belt_judged_s == 0


def test_no_belt_in_good_light_is_still_no_seatbelt():
    tracker = BehaviourTracker()
    states = run(tracker, 12, scene(), picture(120))
    assert states[-1].no_seatbelt.active and states[-1].belt_visible
    worn = run(BehaviourTracker(), 12, scene(BELT), picture(120))
    assert not worn[-1].no_seatbelt.active and worn[-1].belt_seen


def test_darkness_after_light_switches_no_seatbelt_off():
    tracker = BehaviourTracker()
    run(tracker, 10, scene(), picture(120))
    states = run(tracker, 10, scene(), picture(3), start=10)
    assert not states[-1].no_seatbelt.active  # "can't tell" is not "missing"


# --- fixed objects ------------------------------------------------------------------------


HOLDER_PHONE = thing("phone", (520.0, 420.0, 600.0, 560.0))  # in the driver zone, below left


def test_a_phone_in_its_holder_is_phone_use_without_an_ignore_zone():
    states = run(BehaviourTracker(), 4, scene(HOLDER_PHONE, BELT), picture(120))
    assert states[-1].phone.active


def test_an_ignore_zone_hides_the_phone_in_its_holder():
    zone = IgnoreZone("phone", (500 / 1280, 400 / 720, 620 / 1280, 580 / 720))
    tracker = BehaviourTracker(BehaviourSettings(ignore=(zone,)))
    states = run(tracker, 4, scene(HOLDER_PHONE, BELT), picture(120))
    assert not states[-1].phone.active
    in_hand = thing("phone", (640.0, 420.0, 700.0, 520.0))  # a phone in the hand still counts
    states = run(tracker, 4, scene(HOLDER_PHONE, in_hand, BELT), picture(120), start=4)
    assert states[-1].phone.active


def test_an_ignore_zone_is_for_its_own_kind_only():
    zone = IgnoreZone("cigarette", (500 / 1280, 400 / 720, 620 / 1280, 580 / 720))
    tracker = BehaviourTracker(BehaviourSettings(ignore=(zone,)))
    states = run(tracker, 4, scene(HOLDER_PHONE, BELT), picture(120))
    assert states[-1].phone.active
