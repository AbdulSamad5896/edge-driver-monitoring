"""Update 0.7.14 - drive 21 (daylight) and the day-1 parked session."""

from __future__ import annotations

import numpy as np
import pytest

from dms.behaviours import BehaviourSettings, RepeatSettings, SmokingTracker
from dms.distraction import AttentionSettings, AttentionTracker
from dms.head_pose import HeadPose

FPS = 30


def pose(yaw=0.0, pitch=0.0, distance=62.0):
    return HeadPose(yaw, pitch, 0.0, distance, 0.5, np.zeros(3), np.zeros(3))


class Driver:
    """30 s on the road, then the test's head - with face-lost frames where asked."""

    def __init__(self, **settings):
        base = {"start_neutral_yaw_deg": 0.0, "start_neutral_pitch_deg": 0.0} | settings
        self.tracker = AttentionTracker(AttentionSettings(**base))
        self.t = 0.0
        self.state = self.hold(30, pose())

    def hold(self, seconds, head, lost_every_s=None, lost_frames=1):
        """lost_every_s: every this many seconds, lost_frames frames without a face."""
        every = None if lost_every_s is None else round(lost_every_s * FPS)
        for k in range(round(seconds * FPS)):
            seen = every is None or k % every >= lost_frames
            self.state = self.tracker.update(self.t, head if seen else None, 55.0, None, 0.8)
            self.t += 1 / FPS
        return self.state


HEAD_BACK = pose(pitch=-41, distance=78)  # drive 21, 770-811 s: 41 degrees up, 15 cm back


def test_drive_21_head_back_with_lost_frames_still_ends_after_20_s():
    """Drive 21: the face was lost for single frames every few seconds with the head that
    far back; each one restarted the 20 s clock - 41 s at 48-61 km/h without an alarm."""
    driver = Driver()
    assert not driver.hold(18, HEAD_BACK, lost_every_s=3).looking_away  # still resting
    state = driver.hold(4, HEAD_BACK, lost_every_s=3, lost_frames=1)
    assert state.resting == "head back" and state.looking_away
    assert state.away_for_s == pytest.approx(22, abs=0.5)  # the whole rest counts


def test_the_old_restart_is_gone_but_a_long_loss_still_ends_the_rest():
    driver = Driver()
    driver.hold(15, HEAD_BACK)
    driver.hold(4, HEAD_BACK, lost_every_s=4, lost_frames=4 * FPS)  # 4 s without a face
    assert not driver.hold(10, HEAD_BACK).looking_away  # a new rest: 10 s


def test_the_head_back_on_the_road_still_ends_the_rest_at_once():
    """A short rest, the road for a moment, a short rest: two rests, as before."""
    driver = Driver()
    driver.hold(15, HEAD_BACK)
    driver.hold(1, pose())
    assert not driver.hold(15, HEAD_BACK).looking_away


def test_short_rests_are_still_tolerated():
    driver = Driver()
    assert not driver.hold(18, HEAD_BACK, lost_every_s=2).looking_away


# --- phone size line and smoking ------------------------------------------------------------


def test_the_new_lines():
    s = BehaviourSettings()
    assert s.phone_min_face_widths == 0.45
    assert s.smoking_repeat.on_fraction == 0.01
    assert s.smoking_repeat.on_slots == 4  # the slot rule that separates drive 5 is kept


def test_drive_21_a_hanging_cigarette_seen_rarely_in_4_slots_is_smoking():
    """Drive 21, 375-443 s: the cigarette hung from the lips, seen in ~1 % of the model's
    looks but in 4 different 10 s slots - 0.7.13 waited for 2 %."""
    # the drive's own sightings (seconds), one model look each, 7.5 looks a second
    seen_at = [396.0, 396.2, 397.0, 401.0, 420.0, 424.0, 424.2, 425.0, 426.0, 426.2, 435.0]
    looks = {round(t * 7.5) for t in seen_at}

    def run(fraction):
        repeat = RepeatSettings(on_fraction=fraction)
        tracker = SmokingTracker(BehaviourSettings().cigarette, repeat)
        for k in range(340 * 15 // 2, 440 * 15 // 2):
            if tracker.update(k / 7.5, k in looks).active:
                return k / 7.5
        return None

    assert run(0.02) is None  # 0.7.13: not yet by 440 s
    assert run(0.01) == pytest.approx(435.0, abs=0.2)
