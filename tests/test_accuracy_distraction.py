"""Automated tests for the accuracy update of dms.distraction (drive 3's lessons):
each side its own limit, "turned out of view", and wider limits when the car is slow.

Yaw + = the driver's LEFT (head_pose.py). The numbers are drive 3's: left mirror +21,
right mirror -30 (relative to the road), and a left turn that loses the face near +30.
"""

import numpy as np
import pytest

from dms.behaviours import BehaviourState
from dms.distraction import AttentionSettings, AttentionTracker, limits_for
from dms.driver_state import Condition, MonitorSettings, conditions_of
from dms.drowsiness import EyeClosureTracker, YawnTracker
from dms.head_pose import HeadPose

FPS = 30
CAR = AttentionSettings(  # as dms.calibrate now writes it for drive 3's car
    yaw_limit_deg=38.0,
    yaw_left_limit_deg=29.0,
    yaw_right_limit_deg=38.0,
    start_neutral_yaw_deg=0.0,
    start_neutral_pitch_deg=0.0,
)


def pose(yaw=0.0, pitch=0.0):
    return HeadPose(yaw, pitch, 0.0, 65.0, 0.5, np.zeros(3), np.zeros(3))


class Drive:
    def __init__(self, settings=CAR, speed=60.0):
        self.tracker = AttentionTracker(settings)
        self.t, self.speed, self.state = 0.0, speed, None

    def hold(self, seconds, head):
        for _ in range(round(seconds * FPS)):
            self.state = self.tracker.update(self.t, head, self.speed)
            self.t += 1 / FPS
        return self.state


def distracted(state):
    """Would conditions_of() say DISTRACTED for this attention state?"""
    eyes = EyeClosureTracker().update(0.0, None)
    yawn = YawnTracker().update(0.0, None)
    active = conditions_of(MonitorSettings(), eyes, yawn, state, BehaviourState.unavailable())
    return Condition.DISTRACTED in active


def test_each_side_has_its_own_limit():
    drive = Drive()
    drive.hold(1, pose(0))
    left = drive.hold(4, pose(yaw=33))  # 33 to the left: past the left limit 29
    assert left.looking_away and distracted(left)
    drive.hold(2, pose(0))
    right = drive.hold(4, pose(yaw=-33))  # 33 to the right: inside the right limit 38
    assert not right.looking_away and not distracted(right)
    assert (right.yaw_left_limit_deg, right.yaw_right_limit_deg) == (29.0, 38.0)


def test_the_old_single_limit_missed_the_left_look():
    """Stage 7 with drive 3's calibration: one limit, 38, for both sides."""
    drive = Drive(AttentionSettings(yaw_limit_deg=38.0, start_neutral_yaw_deg=0.0))
    drive.hold(1, pose(0))
    assert not drive.hold(4, pose(yaw=33)).looking_away


def test_a_face_lost_after_a_left_turn_is_turned_out_of_view():
    drive = Drive()
    drive.hold(1, pose(0))
    drive.hold(0.5, pose(yaw=25))  # turning left: 25 is past 0.6 x 29 = 17.4 ...
    state = drive.hold(4, None)  # ... and the landmarks are gone
    assert state.out_of_view and state.looking_away and state.face_lost_for_s == 0.0
    assert distracted(state)  # DISTRACTED, not FACE_LOST


def test_a_face_lost_while_looking_at_the_road_is_face_lost():
    """A hand over the face, the camera blocked: the head was not turned."""
    drive = Drive()
    drive.hold(1, pose(0))
    state = drive.hold(4, None)
    assert not state.out_of_view and not state.looking_away
    assert state.face_lost_for_s == pytest.approx(4.0, abs=0.1)


def test_out_of_view_becomes_face_lost_after_ten_seconds():
    drive = Drive()
    drive.hold(1, pose(0))
    drive.hold(0.5, pose(yaw=27))
    assert drive.hold(9.5, None).out_of_view
    state = drive.hold(3, None)  # 12.5 s lost: the camera cannot see the driver at all
    assert not state.out_of_view and not state.looking_away
    assert state.face_lost_for_s == pytest.approx(2.5, abs=0.1)


def test_looking_down_then_lost_is_also_out_of_view():
    drive = Drive()
    drive.hold(1, pose(0))
    drive.hold(0.5, pose(pitch=20))  # down towards the lap: past 0.6 x 28 = 16.8 (0.7.7)
    assert drive.hold(1, None).out_of_view


def test_the_face_comes_back_and_the_away_time_goes_on():
    drive = Drive()
    drive.hold(1, pose(0))
    drive.hold(1, pose(yaw=33))
    drive.hold(1, None)  # out of view for a second
    state = drive.hold(1.5, pose(yaw=33))  # still turned
    # Away in one go since the smoothed yaw passed 29, about 0.33 s into the turn:
    # 0.67 s + 1 s out of view + 1.5 s = about 3.2 s - the loss did not reset the timer
    assert state.away_for_s == pytest.approx(3.17, abs=0.1) and distracted(state)


def test_slow_the_limits_are_wider_and_the_time_is_longer():
    slow = limits_for(CAR, 20.0)
    assert (slow.left, slow.right, slow.distraction_s, slow.slow) == (44.0, 53.0, 5.0, True)
    fast = limits_for(CAR, 30.0)  # from low_speed_kmh: the normal limits
    assert (fast.left, fast.right, fast.distraction_s, fast.slow) == (29.0, 38.0, 3.0, False)
    assert not limits_for(CAR, None).slow  # unknown speed: no widening


def test_a_junction_look_at_20_kmh_is_not_distraction():
    drive = Drive(speed=20.0)
    drive.hold(12, pose(0))  # on the road long enough for the drive's own neutral pose
    state = drive.hold(4, pose(yaw=-40))  # looking right for traffic, 4 s
    assert not state.looking_away and not distracted(state)
    state = drive.hold(6, pose(yaw=-60))  # turned far for 6 s: that is distraction even here
    assert state.looking_away and state.distraction_after_s == 5.0 and distracted(state)


@pytest.mark.parametrize(
    "kwargs",
    [{"yaw_left_limit_deg": 4.0}, {"out_of_view_share": 0.0}, {"low_speed_distraction_s": 0}],
)
def test_wrong_attention_settings_are_refused(kwargs):
    with pytest.raises(ValueError):
        AttentionSettings(**kwargs)
