"""Distraction: is the driver's head pointing at the road? (Stage 3, calibration and accuracy)

The camera is NOT straight in front of the driver - it sits on the dashboard or the pillar,
so "looking at the road" is some yaw and pitch that depends on the car. The tracker learns
it: the NEUTRAL pose is the median head pose of the last 2 minutes (drivers look at the road
most of the time). Distraction is measured as the difference from that neutral pose.

Calibration update - two lessons from the first real drives:
    1. "Most of the time" is only true WHILE DRIVING. Parked, a driver looks at a phone, a
       laptop, the passenger. Drive 1 learned a laptop 40 degrees to the side as "the road"
       and then gave 12 false distraction alerts. So the neutral pose is now learned only
       while the car moves at least learn_min_speed_kmh (speed unknown = learn, as before).
    2. Learning takes time. dms.calibrate measures the neutral pose once, parked, while you
       look at the road on purpose; start_neutral_yaw_deg / _pitch_deg give the tracker that
       value from the first frame, until the drive's own median takes over.

Accuracy update - three lessons from drive 3 (yaw + = the driver's LEFT, head_pose.py):
    3. The two sides are not alike. With the camera beside the mirror, it sits to the
       driver's right: turning right turns the face TOWARDS the camera, turning left turns
       it away, into a side view. Your left mirror measured +21 degrees, the right one -30,
       and one limit for both (38) meant a left glance almost never counted. Now each side
       has its own limit: yaw_left_limit_deg and yaw_right_limit_deg (from dms.calibrate).
    4. Turned far enough, the face leaves the camera's view: no landmarks, no head pose.
       That used to be FACE_LOST ("the camera cannot see you"), so a long look out of the
       left window was never DISTRACTED - 63 of drive 3's 75 face losses began right after
       a turn to the left. Now a face lost while the head was turned past out_of_view_share
       of a limit is "turned out of view": it counts as looking away, for up to
       out_of_view_max_s. A face lost while looking at the road (a hand over it, the camera
       blocked) is still FACE_LOST.
    5. Below low_speed_kmh - car parks, junctions, roundabouts - looking left and right IS
       the driving. There the yaw limits are low_speed_extra_yaw_deg wider and a long
       distraction takes low_speed_distraction_s. (No alert at all below 10 km/h: motion.py.)

Two-models update - two lessons from drive 5 and the phone tests:
    6. A yawn tips the head back: 26 to 35 degrees UP in drive 5, past the 20-degree "up"
       limit - two DISTRACTED alerts for two yawns. While the mouth is wide open (MAR at
       least yawn_mouth_mar) and for yawn_hold_s after, looking UP does not count.
    7. Texting in the lap: the lap is below the picture, so the phone cannot be seen - but
       the head goes down 17 to 28 degrees, and your "down" limit is 24 (the speedometer
       glance + 8): crossed only half the time. A second, lower down limit counts only when
       it lasts: down past down_sustained_deg (default: the down limit - 6) for
       down_sustained_s (4 s) = DISTRACTED. A speedometer glance lasts about a second.

Update 0.7.8 - resting postures, from drives 8, 9, 11 and 12 (distraction alarms with the
eyes on the road):
    8. HEAD BACK on the headrest: the head tilts UP past the up limit and moves BACK -
       31-43 degrees and 12-16 cm in drives 8-12. Resting, not away, when the head is at
       least rest_back_cm farther than your usual distance and faces forward (yaw within
       rest_max_yaw_deg). Nobody moves the head back onto the headrest to look at
       something above. (The first 0.7.8 also wanted lowered eyelids: at night the EAR
       hardly moves - drive 12's two head-back rests were missed because of it.)
       Tolerated rest_max_s (20 s; your rests in drives 8-13 lasted 5-18 s): asleep with
       the head fallen back looks the same, and the eyes cannot be judged yet. Longer, it
       counts as looking away with its whole time. (0.7.14: single frames without a face -
       common with the head that far back - no longer restart this clock.)
    9. CHIN DOWN with the eyes up at the road: the head 23-31 degrees DOWN and the eyes
       WIDER than usual (looking up from under the brows) - 1.1 to 1.4 x in drive 12.
       Starts at rest_eyes_raised (1.10) x your open-eye EAR, goes on while the eyes stay
       at least rest_eyes_keep (1.0) x, and only without a phone seen in the last 5 s.
       Wide-open eyes are the opposite of sleep, so this rest may last rest_chin_max_s
       (30 s; drive 12's lasted 13 s). Your phone-in-the-lap moments: 0.87-0.95 - not wider.

The time rules follow Euro NCAP's Driver State Monitoring protocol (v1.1):
    long distraction   - looking away for 3 s or more in one go
    attention sharing  - many short glances that add up to 10 s within 30 s
"""

from __future__ import annotations

from dataclasses import dataclass

from dms.head_pose import HeadPose
from dms.signals import DurationTimer, ExponentialSmoother, Latch, RollingPercentile, TimeFraction


@dataclass(frozen=True)
class AttentionSettings:
    yaw_limit_deg: float = 30.0  # turned further than this (either side) = away
    # Drive-7 update (0.7.7): down and up are no longer the same. In drive 7 your head sat
    # 20-24 degrees down for up to 9 s while your eyes were on the road - three false
    # DISTRACTED. Looking down is part of driving (a relaxed posture, the speedometer);
    # looking UP that far is not. Down 28 (the lap rule below: 28 - 6 = 22 for 4 s), up 20.
    pitch_down_limit_deg: float = 28.0  # looking down further than this = away (the lap)
    pitch_up_limit_deg: float = 20.0
    hysteresis_deg: float = 5.0  # back on the road only 5 degrees inside the limits
    smoothing_s: float = 0.15
    neutral_window_s: float = 120.0
    neutral_min_s: float = 10.0  # do not judge distraction before 10 s of face
    # Drive-13 fix (0.7.8): with a calibrated neutral pose, the drive's own neutral may move
    # at most this far from it. Drive 13: the first 10 s on the move were a head-back rest,
    # the learned "road" became 22 degrees UP, and looking at the road read as 30-50
    # degrees DOWN - three distraction alarms and attention sharing at once.
    neutral_max_drift_deg: float = 6.0
    long_distraction_s: float = 3.0
    sharing_window_s: float = 30.0
    sharing_limit_s: float = 10.0
    # 0.9.7 fix 3 (drive 41): attention sharing counts the looking-away time only while the
    # car moves at least this fast - the speed at which the alerts switch on (motion gate).
    # Drive 41: 35 s parked at a stop, head turned left (normal when parked), filled the
    # 30 s window; 2 s after driving off, looking straight ahead, the alarm went off.
    # Unknown speed (None) still counts, as before.
    sharing_min_speed_kmh: float = 10.0
    face_lost_s: float = 2.0  # landmarks missing this long = a state of its own
    learn_min_speed_kmh: float = 15.0  # learn the neutral pose only this fast (None = unknown)
    start_neutral_yaw_deg: float | None = None  # from dms.calibrate; None = learn from zero
    start_neutral_pitch_deg: float | None = None
    # Accuracy update. Each side's own limit; None = yaw_limit_deg for that side.
    yaw_left_limit_deg: float | None = None  # yaw + (the driver's left)
    yaw_right_limit_deg: float | None = None  # yaw - (the driver's right)
    # A face lost while turned past this share of a limit = turned out of view = away ...
    out_of_view_share: float = 0.6
    out_of_view_max_s: float = 10.0  # ... for at most this long; then FACE_LOST after all
    # Slow (a known speed below low_speed_kmh): mirror and shoulder checks are driving.
    low_speed_kmh: float = 30.0
    low_speed_extra_yaw_deg: float = 15.0
    low_speed_distraction_s: float = 5.0
    # Two-models update. A yawn: looking up does not count while the mouth is this wide
    # open (MAR, mouth aspect ratio; about 0.03 closed, 0.6 in a yawn) and this long after.
    yawn_mouth_mar: float = 0.3
    yawn_hold_s: float = 2.0
    # Looking down a long time (texting in the lap): past this many degrees (None = the
    # down limit - 6) for this long = DISTRACTED.
    down_sustained_deg: float | None = None
    down_sustained_s: float = 4.0
    # Update 0.7.8: resting postures (lessons 8 and 9 above). rest_max_s 0 = switched off.
    rest_max_s: float = 20.0  # head back (lesson 8); drives 8-13: rests of 5 to 18 s
    rest_chin_max_s: float = 30.0  # chin down with the eyes wide (lesson 9)
    rest_max_yaw_deg: float = 15.0
    rest_back_cm: float = 4.0
    rest_eyes_raised: float = 1.10  # chin down starts with the eyes this wide ...
    rest_eyes_keep: float = 1.0  # ... and goes on while they stay this wide
    rest_eyes_smoothing_s: float = 0.3  # the eyes' openness, smoothed: one frame is noisy
    # Update 0.7.14: a face lost for at most this long does NOT restart the rest clock.
    # Drive 21, 770-811 s: head 41 degrees back for 41 s at 48-61 km/h, no alarm - with the
    # head that far back the face detector missed single frames (782.99, 784.36, 785.76,
    # 790.72, 793.32, 799.65-800.29 s), and each one restarted the 20 s clock: the longest
    # piece was 12.6 s. The head coming back to the road still ends the rest at once.
    rest_lost_bridge_s: float = 3.0

    def __post_init__(self) -> None:
        limits = (self.yaw_limit_deg, self.pitch_down_limit_deg, self.pitch_up_limit_deg)
        sides = [v for v in (self.yaw_left_limit_deg, self.yaw_right_limit_deg) if v is not None]
        if min(*limits, *sides) <= self.hysteresis_deg:
            raise ValueError("every attention limit must be larger than hysteresis_deg")
        if not 0 < self.out_of_view_share <= 1:
            raise ValueError("attention.out_of_view_share must be above 0 and at most 1")
        if self.low_speed_extra_yaw_deg < 0 or self.low_speed_distraction_s <= 0:
            raise ValueError("attention.low_speed_extra_yaw_deg >= 0, low_speed_distraction_s > 0")
        if self.yawn_hold_s < 0 or self.down_sustained_s <= 0:
            raise ValueError("attention.yawn_hold_s >= 0 and down_sustained_s > 0")
        if self.down_sustained_deg is not None and not (
            0 < self.down_sustained_deg <= self.pitch_down_limit_deg
        ):
            raise ValueError("attention.down_sustained_deg must be above 0, at most the down limit")

    @property
    def left_limit(self) -> float:
        return (
            self.yaw_left_limit_deg if self.yaw_left_limit_deg is not None else self.yaw_limit_deg
        )

    @property
    def down_sustained(self) -> float:
        """The lower down limit that counts only when it lasts (texting in the lap)."""
        if self.down_sustained_deg is not None:
            return self.down_sustained_deg
        return max(self.pitch_down_limit_deg - 6.0, self.hysteresis_deg + 1.0)

    @property
    def right_limit(self) -> float:
        right = self.yaw_right_limit_deg
        return right if right is not None else self.yaw_limit_deg


@dataclass(frozen=True)
class Limits:
    """The limits in force for one frame - the settings, widened when the car is slow."""

    left: float  # yaw + beyond this = away
    right: float  # yaw - beyond this (as a positive number) = away
    down: float
    up: float
    distraction_s: float  # away this long in one go = DISTRACTED
    slow: bool  # the low-speed widening is on

    def outside(self, yaw: float, pitch: float, ignore_up: bool = False) -> bool:
        up = -pitch > self.up and not ignore_up
        return yaw > self.left or -yaw > self.right or pitch > self.down or up

    def inside(self, yaw: float, pitch: float, margin: float, ignore_up: bool = False) -> bool:
        return (
            yaw < self.left - margin
            and -yaw < self.right - margin
            and pitch < self.down - margin
            and (ignore_up or -pitch < self.up - margin)
        )

    def turned_far(self, yaw: float, pitch: float, share: float) -> bool:
        """Turned past `share` of a limit - to the side, or down (a lost face then = away)."""
        return yaw >= share * self.left or -yaw >= share * self.right or pitch >= share * self.down


def limits_for(settings: AttentionSettings, speed_kmh: float | None) -> Limits:
    """The limits for this speed. Unknown speed: no widening (the motion gate decides)."""
    s = settings
    slow = speed_kmh is not None and speed_kmh < s.low_speed_kmh
    extra = s.low_speed_extra_yaw_deg if slow else 0.0
    return Limits(
        left=s.left_limit + extra,
        right=s.right_limit + extra,
        down=s.pitch_down_limit_deg,
        up=s.pitch_up_limit_deg,
        distraction_s=max(s.long_distraction_s, s.low_speed_distraction_s)
        if slow
        else s.long_distraction_s,
        slow=slow,
    )


@dataclass(frozen=True)
class AttentionState:
    face_visible: bool
    pose: HeadPose | None  # this frame's raw pose
    yaw_deg: float | None  # smoothed, RELATIVE to the neutral pose
    pitch_deg: float | None
    roll_deg: float | None  # roll is not relative: a level head is level in any car
    neutral_yaw_deg: float
    neutral_pitch_deg: float
    calibrated: bool  # neutral pose learned; before that, looking_away is never True
    head_on_road: bool  # within the limits (judged even before calibration, with neutral 0)
    looking_away: bool
    away_for_s: float
    away_in_window_s: float  # seconds spent looking away in the last sharing_window_s
    face_lost_for_s: float
    # Accuracy update. Defaults, so code that builds an AttentionState without them works.
    yaw_left_limit_deg: float = 30.0  # the limits in force on this frame
    yaw_right_limit_deg: float = 30.0
    distraction_after_s: float = 3.0  # away this long = DISTRACTED (5 s when slow)
    slow: bool = False  # the low-speed widening is on
    out_of_view: bool = False  # the face is lost because the head turned away: = away
    down_for_s: float = 0.0  # two-models update: down past down_sustained, this long
    yawn_up_ignored: bool = False  # looking up does not count now (a yawn)
    resting: str = ""  # update 0.7.8: "head back", "chin down" or "" (lessons 8 and 9)


class AttentionTracker:
    """Turns each frame's head pose into on-road / away, and the time rules above."""

    def __init__(self, settings: AttentionSettings | None = None) -> None:
        self.settings = settings or AttentionSettings()
        s = self.settings
        self._neutral_yaw = RollingPercentile(s.neutral_window_s, 50, s.neutral_min_s)
        self._neutral_pitch = RollingPercentile(s.neutral_window_s, 50, s.neutral_min_s)
        self._yaw = ExponentialSmoother(s.smoothing_s)
        self._pitch = ExponentialSmoother(s.smoothing_s)
        self._roll = ExponentialSmoother(s.smoothing_s)
        self._away = Latch()
        self._away_timer = DurationTimer()
        self._sharing = TimeFraction(s.sharing_window_s)
        self._lost_timer = DurationTimer()
        self._down_timer = DurationTimer()  # down past the sustained limit, without a break
        self._mouth_until = -1.0  # looking up is ignored until this time (a yawn)
        # The last relative angles seen, and whether the current loss is "out of view"
        self._last_angles: tuple[float, float] | None = None
        self._lost_out_of_view: bool | None = None  # None while the face is visible
        # Update 0.7.8: resting postures
        self._distance = RollingPercentile(s.neutral_window_s, 50, s.neutral_min_s)
        self._eyes = ExponentialSmoother(s.rest_eyes_smoothing_s)
        self._rest_timer = DurationTimer()
        self._resting = ""  # last frame's posture: chin down goes on at rest_eyes_keep

    def update(
        self,
        t: float,
        pose: HeadPose | None,
        speed_kmh: float | None = None,
        mar: float | None = None,
        eye_ratio: float | None = None,
        phone_near: bool = False,
    ) -> AttentionState:
        """One frame. speed_kmh: the car's speed (None = unknown, treated as moving). mar:
        the mouth's openness (None = not measured) - a yawn tips the head back.
        Update 0.7.8: eye_ratio = this frame's EAR / your open-eye EAR (None = not measured)
        and phone_near = a phone was seen in the last seconds - for the resting postures."""
        s = self.settings
        limits = limits_for(s, speed_kmh)
        if mar is not None and mar >= s.yawn_mouth_mar:
            self._mouth_until = t + s.yawn_hold_s
        ignore_up = t <= self._mouth_until
        lost_for = self._lost_timer.update(t, pose is None)
        if pose is None:
            self._down_timer.update(t, False)
            if lost_for > s.rest_lost_bridge_s:  # 0.7.14: a short loss keeps the rest clock
                self._rest_timer.update(t, False)
            self._resting = ""
            self._eyes.reset()
            return self._lost(t, lost_for, limits, speed_kmh)
        self._lost_out_of_view = None

        # Learn the neutral pose only on the move (drive 1), and - drive-13 fix - only from
        # frames that look like the road: inside the limits of the neutral pose so far, and
        # not a resting posture. A rest, a long glance or a turn must not become "the road".
        moving = speed_kmh is None or speed_kmh >= s.learn_min_speed_kmh
        near_road = limits.inside(
            pose.yaw_deg - self.neutral_yaw, pose.pitch_deg - self.neutral_pitch, 0.0
        )
        if moving and near_road and not self._resting:
            self._neutral_yaw.add(t, pose.yaw_deg)
            self._neutral_pitch.add(t, pose.pitch_deg)
        yaw = self._yaw.update(t, pose.yaw_deg) - self.neutral_yaw
        pitch = self._pitch.update(t, pose.pitch_deg) - self.neutral_pitch
        roll = self._roll.update(t, pose.roll_deg)
        self._last_angles = (yaw, pitch)

        # Update 0.7.8: your usual distance (head towards the road, not resting) and the
        # posture. At ANY speed (drive-13 fix): where you sit does not depend on the speed,
        # and drive 13's first head-back rest came before 10 s on the move.
        near = limits.inside(yaw, pitch, 0.0) and not self._resting
        if pose.distance_cm is not None and near:
            self._distance.add(t, pose.distance_cm)
        eyes = self._eyes.update(t, eye_ratio) if eye_ratio is not None else None
        if eye_ratio is None:
            self._eyes.reset()
        resting = self._posture(yaw, pitch, pose.distance_cm, limits, eyes, phone_near)
        rest_for = self._rest_timer.update(t, bool(resting) and self.calibrated)
        limit_s = s.rest_chin_max_s if resting == "chin down" else s.rest_max_s
        tolerated = bool(resting) and rest_for <= limit_s
        self._resting = resting

        away = self._away.update(
            switch_on=limits.outside(yaw, pitch, ignore_up) and not tolerated,
            switch_off=limits.inside(yaw, pitch, s.hysteresis_deg, ignore_up) or tolerated,
        )
        looking_away = away and self.calibrated
        away_for = self._away_timer.update(t, looking_away)
        counts = speed_kmh is None or speed_kmh >= s.sharing_min_speed_kmh  # fix 3
        self._sharing.update(t, looking_away if self.calibrated and counts else None)
        down_for = self._down_timer.update(
            t, self.calibrated and pitch > s.down_sustained and not tolerated
        )
        if resting and not tolerated:  # rested too long: the whole resting time counts
            away_for = max(away_for, rest_for) if looking_away else away_for
            down_for = max(down_for, rest_for) if pitch > s.down_sustained else down_for
        return self._state(
            limits,
            pose=pose,
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            on_road=not away,
            looking_away=looking_away,
            away_for=away_for,
            lost_for=lost_for,
            down_for=down_for,
            ignore_up=ignore_up,
            resting=resting,
        )

    def _posture(
        self,
        yaw: float,
        pitch: float,
        distance_cm: float | None,
        limits: Limits,
        eyes: float | None,
        phone_near: bool,
    ) -> str:
        """ "head back", "chin down" or "" - lessons 8 and 9 at the top of this file."""
        s = self.settings
        if s.rest_max_s <= 0 or abs(yaw) > s.rest_max_yaw_deg:
            return ""
        if -pitch > limits.up:  # head up past the limit
            usual = self._distance.value
            if distance_cm is not None and usual is not None:
                if distance_cm - usual >= s.rest_back_cm:
                    return "head back"
        elif pitch > s.down_sustained and not phone_near and eyes is not None:
            wide = s.rest_eyes_keep if self._resting == "chin down" else s.rest_eyes_raised
            if eyes >= wide:
                return "chin down"
        return ""

    def _lost(
        self, t: float, lost_for: float, limits: Limits, speed_kmh: float | None = None
    ) -> AttentionState:
        """A frame without a head pose: turned out of view (= away), or the face is lost."""
        s = self.settings
        if self._lost_out_of_view is None:  # the first frame of this loss: why was it lost?
            last = self._last_angles
            self._lost_out_of_view = (
                self.calibrated
                and last is not None
                and limits.turned_far(last[0], last[1], s.out_of_view_share)
            )
        for smoother in (self._yaw, self._pitch, self._roll):
            smoother.reset()
        if self._lost_out_of_view and lost_for < s.out_of_view_max_s:
            # Still turned away, as far as we know: the away time goes on, FACE_LOST waits.
            self._away.update(switch_on=True, switch_off=False)
            away_for = self._away_timer.update(t, True)
            moving = speed_kmh is None or speed_kmh >= s.sharing_min_speed_kmh  # fix 3
            self._sharing.update(t, True if moving else None)
            return self._state(
                limits,
                pose=None,
                yaw=None,
                pitch=None,
                roll=None,
                on_road=False,
                looking_away=True,
                away_for=away_for,
                lost_for=0.0,
                out_of_view=True,
            )
        self._away.reset()
        self._away_timer.cancel()
        self._sharing.update(t, None)
        if self._lost_out_of_view:  # out of view for too long: now it is a lost face
            lost_for -= s.out_of_view_max_s
        return self._state(
            limits,
            pose=None,
            yaw=None,
            pitch=None,
            roll=None,
            on_road=False,
            looking_away=False,
            away_for=0.0,
            lost_for=lost_for,
        )

    @property
    def neutral_yaw(self) -> float:
        """The drive's own median once learned, else the calibrated start value, else 0.
        With a calibration, the learned value stays within neutral_max_drift_deg of it."""
        return self._anchored(self._neutral_yaw.value, self.settings.start_neutral_yaw_deg)

    @property
    def neutral_pitch(self) -> float:
        return self._anchored(self._neutral_pitch.value, self.settings.start_neutral_pitch_deg)

    def _anchored(self, learned: float | None, calibrated: float | None) -> float:
        if learned is None or calibrated is None:
            return _first_known(learned, calibrated)
        drift = self.settings.neutral_max_drift_deg
        return min(max(learned, calibrated - drift), calibrated + drift)

    @property
    def calibrated(self) -> bool:
        """True once there is a neutral pose to measure from: learned, or given at start."""
        learned = self._neutral_yaw.value is not None
        return learned or self.settings.start_neutral_yaw_deg is not None

    def _state(
        self,
        limits: Limits,
        *,  # everything after this must be passed by name: _state(limits, pose=..., ...)
        pose: HeadPose | None,
        yaw: float | None,
        pitch: float | None,
        roll: float | None,
        on_road: bool,
        looking_away: bool,
        away_for: float,
        lost_for: float,
        out_of_view: bool = False,
        down_for: float = 0.0,
        ignore_up: bool = False,
        resting: str = "",
    ) -> AttentionState:
        return AttentionState(
            face_visible=pose is not None,
            pose=pose,
            yaw_deg=yaw,
            pitch_deg=pitch,
            roll_deg=roll,
            neutral_yaw_deg=self.neutral_yaw,
            neutral_pitch_deg=self.neutral_pitch,
            calibrated=self.calibrated,
            head_on_road=on_road,
            looking_away=looking_away,
            away_for_s=away_for,
            away_in_window_s=self._sharing.true_s,
            face_lost_for_s=lost_for,
            yaw_left_limit_deg=limits.left,
            yaw_right_limit_deg=limits.right,
            distraction_after_s=limits.distraction_s,
            slow=limits.slow,
            out_of_view=out_of_view,
            down_for_s=down_for,
            yawn_up_ignored=ignore_up,
            resting=resting,
        )


def _first_known(*values: float | None) -> float:
    """The first value that is not None - or 0.0 if all are."""
    for value in values:
        if value is not None:
            return value
    return 0.0
