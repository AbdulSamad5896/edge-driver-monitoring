"""Automated tests for dms.driver_state: the whole Stage 3 on top of the whole Stage 2."""

from dataclasses import replace

import numpy as np
import pytest
from face_samples import INTRINSICS, face_result

from dms.driver_state import Condition, DriverMonitor, MonitorSettings
from dms.face_detection import FaceDetector
from dms.face_landmarks import LandmarkEstimator
from dms.face_pipeline import FaceAnalyzer
from dms.simulated_driver import ScriptedDriverModel, ScriptPose
from dms.simulated_models import SimulatedDetectorModel

FPS = 30
FRAME_NS = 1_000_000_000 // FPS


def run_script(seconds):
    """The scripted drive through Stage 2's real pipeline and Stage 3. Returns every state."""
    analyzer = FaceAnalyzer(
        FaceDetector(SimulatedDetectorModel()), LandmarkEstimator(ScriptedDriverModel(fps=FPS))
    )
    monitor = DriverMonitor(INTRINSICS)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    start_ns = 5_000_000_000  # the camera clock does not start at 0
    return [
        monitor.update(start_ns + n * FRAME_NS, analyzer.analyze(frame))
        for n in range(round(seconds * FPS))
    ]


def first_time(states, condition):
    return next((s.t for s in states if condition in s.conditions), None)


def test_the_scripted_drive_shows_every_condition_at_the_right_time():
    states = run_script(60)
    expected = {  # condition: when the script makes it start (see simulated_driver.py)
        Condition.MICROSLEEP: 13.0,  # eyes close at 12.0, + 1 s
        Condition.YAWNING: 22.2,  # mouth wide open at about 20.7, + 1.5 s
        Condition.DISTRACTED: 30.3,  # turned past 30 degrees at about 27.3, + 3 s
        Condition.ATTENTION_SHARING: 45.1,  # the fourth glance adds up to 10 s
        Condition.DROWSY: 49.3,  # the slow blinks and closures push PERCLOS over 15 %
        Condition.SLEEP: 51.0,  # eyes close at 48.0, + 3 s
        Condition.FACE_LOST: 55.0,  # face hidden at 53.0, + 2 s
    }
    for condition, when in expected.items():
        assert first_time(states, condition) == pytest.approx(when, abs=0.35), condition
    assert states[0].t == 0.0  # time counts from the first frame
    # The maths is cheap (about 0.2 ms). Judged on the typical and the 99th-percentile
    # frame: one pause of Python's memory clean-up or of the system can make any single
    # frame slow (22-29 ms seen on a busy machine), which says nothing about the maths.
    update_ms = np.array([s.update_ms for s in states[5:]])
    assert np.median(update_ms) < 2 and np.percentile(update_ms, 99) < 10


def calibrated_monitor(settings=None):
    monitor = DriverMonitor(INTRINSICS, settings)
    for n in range(12 * FPS):
        monitor.update(n * FRAME_NS, face_result(ScriptPose()))
    return monitor, 12 * FPS


def test_eyes_are_not_judged_while_looking_down():
    monitor, n = calibrated_monitor()
    for k in range(2 * FPS):  # looking down at a phone; the eyelids LOOK closed
        state = monitor.update((n + k) * FRAME_NS, face_result(ScriptPose(pitch_deg=35)))
    assert state.attention.looking_away
    assert not state.eyes.measurable and not state.eyes.closed
    assert Condition.MICROSLEEP not in state.conditions


def test_closed_eyes_while_facing_the_road_are_judged():
    monitor, n = calibrated_monitor()
    for k in range(round(1.2 * FPS)):
        state = monitor.update((n + k) * FRAME_NS, face_result(ScriptPose(eye_open=0.2)))
    assert state.eyes.closed and state.conditions == {Condition.MICROSLEEP}


def test_no_face_becomes_face_lost_and_nothing_else():
    monitor, n = calibrated_monitor()
    for k in range(round(2.2 * FPS)):
        state = monitor.update((n + k) * FRAME_NS, face_result(None))
    assert state.conditions == {Condition.FACE_LOST}
    assert state.measurements is None and not state.eyes.measurable


def test_settings_change_the_rules():
    quick = MonitorSettings()
    quick = replace(quick, eyes=replace(quick.eyes, microsleep_s=0.5))
    monitor, n = calibrated_monitor(quick)
    for k in range(round(0.6 * FPS)):
        state = monitor.update((n + k) * FRAME_NS, face_result(ScriptPose(eye_open=0.2)))
    assert Condition.MICROSLEEP in state.conditions


def test_conditions_are_also_plain_text():
    assert Condition.SLEEP == "SLEEP"
    assert "+".join(sorted({Condition.SLEEP, Condition.DROWSY})) == "DROWSY+SLEEP"
