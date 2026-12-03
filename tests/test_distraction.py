"""Automated tests for dms.distraction: neutral pose, looking away, time sharing, face lost."""

import numpy as np
import pytest

from dms.distraction import AttentionTracker
from dms.head_pose import HeadPose

FPS = 30


def pose(yaw=0.0, pitch=0.0, roll=0.0):
    return HeadPose(yaw, pitch, roll, 65.0, 0.5, np.zeros(3), np.zeros(3))


class Drive:
    """Feeds the tracker one head pose per frame (None = no face)."""

    def __init__(self):
        self.tracker = AttentionTracker()
        self.t = 0.0
        self.states = []

    def hold(self, seconds, head):
        for _ in range(round(seconds * FPS)):
            self.states.append(self.tracker.update(self.t, head))
            self.t += 1 / FPS
        return self.states[-1]


def test_no_judgement_before_the_neutral_pose_is_learned():
    drive = Drive()
    state = drive.hold(5, pose(yaw=60))  # wildly turned, but only 5 s of face so far
    assert not state.calibrated and not state.looking_away


def test_a_camera_mounted_to_the_side_is_learned_as_neutral():
    """The camera sits on the pillar: looking at the road reads as yaw 25, pitch -8."""
    drive = Drive()
    state = drive.hold(15, pose(yaw=25, pitch=-8))
    assert state.calibrated
    assert (state.neutral_yaw_deg, state.neutral_pitch_deg) == pytest.approx((25, -8))
    assert state.yaw_deg == pytest.approx(0, abs=0.01) and not state.looking_away


def test_looking_away_three_seconds_is_a_long_distraction():
    drive = Drive()
    drive.hold(15, pose())
    state = drive.hold(2.9, pose(yaw=-45))
    assert state.looking_away and state.away_for_s < 3.0
    # The smoothing (0.15 s) delays the start by about 0.17 s: 45 degrees is reached slowly.
    state = drive.hold(0.4, pose(yaw=-45))
    assert state.away_for_s >= 3.0
    state = drive.hold(1, pose())
    assert not state.looking_away and state.away_for_s == 0


def test_looking_down_is_away_but_looking_slightly_down_is_not():
    drive = Drive()
    drive.hold(15, pose())
    assert not drive.hold(1, pose(pitch=12)).looking_away  # the speedometer
    assert drive.hold(1, pose(pitch=30)).looking_away  # the lap: a phone


def test_hysteresis_keeps_the_state_steady_near_the_limit():
    drive = Drive()
    drive.hold(15, pose())
    drive.hold(1, pose(yaw=35))
    states = [drive.hold(0.1, pose(yaw=yaw)).looking_away for yaw in (29, 31, 28, 27, 29)]
    assert all(states)  # stays away until clearly back: below 30 - 5 = 25 degrees
    assert not drive.hold(1, pose(yaw=20)).looking_away


def test_short_glances_add_up_to_attention_sharing():
    drive = Drive()
    drive.hold(15, pose())
    for _ in range(5):  # five glances of 2.2 s - none of them is a long distraction
        drive.hold(2.2, pose(pitch=38))  # well past the down limit (28 since 0.7.7)
        drive.hold(2.5, pose())
    state = drive.states[-1]
    assert max(s.away_for_s for s in drive.states) < 3.0
    assert state.away_in_window_s >= 10.0  # 5 x 2.2 = 11 s inside the last 30 s


def test_glances_spread_out_are_forgotten():
    drive = Drive()
    drive.hold(15, pose())
    for _ in range(5):
        drive.hold(2.0, pose(pitch=38))
        drive.hold(15, pose())  # one glance every 17 s: at most 2 in any 30 s
    assert max(s.away_in_window_s for s in drive.states) < 5


def test_face_lost_is_its_own_state():
    drive = Drive()
    drive.hold(15, pose())
    state = drive.hold(2.5, None)
    assert not state.face_visible and not state.looking_away
    assert state.face_lost_for_s == pytest.approx(2.5, abs=0.05)
    assert drive.hold(0.1, pose()).face_lost_for_s == 0
