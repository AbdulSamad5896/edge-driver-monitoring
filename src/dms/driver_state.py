"""The driver's state, frame by frame: drowsy? distracted? phone, cigarette, seatbelt?

    FaceResult (Stage 2) + time                 ObjectResult (Stage 4), on object frames
          |                                           |
          v                                           |
    measure_face()        EAR (eyes) and MAR (mouth)          face_metrics.py
    estimate_head_pose()  yaw, pitch, roll                    head_pose.py
          |                                           |
          v                                           v
    AttentionTracker      on road / away, face lost           distraction.py
    EyeClosureTracker     blinks, microsleep, sleep, PERCLOS  drowsiness.py
    YawnTracker           yawns                               drowsiness.py
    BehaviourTracker      phone, cigarette, seatbelt          behaviours.py   (Stage 4)
          |
          v
    DriverState           numbers + the set of active Conditions --> Stage 5 (events)

This stage only says WHAT IS TRUE NOW. Deciding when to warn, how often, and how loudly is
Stage 5's job (the event engine), and only when the car moves is Stage 6's.

Calibration update: update() also takes the camera picture (to measure the light on the
chest, for the seatbelt) and the car's speed (the neutral head pose and the open-eye EAR are
learned only while the car moves). The eyes are judged only with the head close to the road
direction - within eyes.head_limit_deg - and with the eye that eyes.eye_mode chooses.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

import numpy as np

from dms.behaviours import BehaviourSettings, BehaviourState, BehaviourTracker
from dms.distraction import AttentionSettings, AttentionState, AttentionTracker
from dms.driver_lock import SeatSettings
from dms.drowsiness import (
    EyeClosureTracker,
    EyeSettings,
    EyeState,
    YawnSettings,
    YawnState,
    YawnTracker,
)
from dms.eye_state import EyeCrops, EyeStateModel, eye_crops
from dms.face_metrics import FaceMeasurements, measure_face
from dms.face_pipeline import FaceResult
from dms.head_pose import CameraIntrinsics, estimate_head_pose
from dms.motion import MotionSettings
from dms.object_detection import ObjectResult

if TYPE_CHECKING:  # the type only - driver_state must not need OpenCV's belt code to load
    from dms.belt_checker import BeltChecker

NANOSECONDS_PER_SECOND = 1_000_000_000


EYE_MODEL_EVERY = 2  # drive-12 fix: the eye model on every 2nd frame


class Condition(StrEnum):
    """Everything Stage 3 can say about the driver. A StrEnum member IS its text too."""

    MICROSLEEP = "MICROSLEEP"  # eyes closed 1 s or more (and under 3 s)
    SLEEP = "SLEEP"  # eyes closed 3 s or more
    DROWSY = "DROWSY"  # PERCLOS over the last minute at or above the threshold
    YAWNING = "YAWNING"  # mouth wide open for 1.5 s or more
    DISTRACTED = "DISTRACTED"  # looking away 3 s or more in one go
    ATTENTION_SHARING = "ATTENTION_SHARING"  # 10 s of looking away within 30 s
    FACE_LOST = "FACE_LOST"  # no landmarks for 2 s or more
    PHONE_USE = "PHONE_USE"  # a phone in the driver zone 60 % of the last 3 s (Stage 4)
    SMOKING = "SMOKING"  # a cigarette in the driver zone 30 % of the last 10 s (Stage 4)
    NO_SEATBELT = "NO_SEATBELT"  # no belt across the chest 85 % of the last 8 s (Stage 4)


@dataclass(frozen=True)
class MonitorSettings:
    """Every threshold of Stages 3 and 4 in one place - and in config/dms_settings.json."""

    eyes: EyeSettings = field(default_factory=EyeSettings)
    yawn: YawnSettings = field(default_factory=YawnSettings)
    attention: AttentionSettings = field(default_factory=AttentionSettings)
    behaviours: BehaviourSettings = field(default_factory=BehaviourSettings)
    # Accuracy update: when alerts may play at all (motion.py). Not used by DriverMonitor
    # itself - driver_monitor and drive_replay hand it to the MotionGate.
    motion: MotionSettings = field(default_factory=MotionSettings)
    # Driver-lock update (0.7.8): where the driver's seat is in the picture (driver_lock.py).
    # Used by driver_monitor's FaceAnalyzer, not by DriverMonitor itself.
    seat: SeatSettings = field(default_factory=SeatSettings)


@dataclass(frozen=True)
class DriverState:
    """What Stages 3 and 4 know about the driver at one moment."""

    t: float  # seconds since the first frame
    measurements: FaceMeasurements | None  # raw EAR / MAR of this frame
    eyes: EyeState
    yawn: YawnState
    attention: AttentionState
    conditions: frozenset[Condition]
    update_ms: float  # how long this update took (the maths, not the models)
    # Stage 4. A default, so code that builds a DriverState without objects still works.
    behaviour: BehaviourState = field(default_factory=BehaviourState.unavailable)
    # Driver-lock update: the driver's face box as fractions of the picture (x, y = centre,
    # w = width; None = no driver), how many faces were in the picture, and why this face.
    face_x: float | None = None
    face_y: float | None = None
    face_w: float | None = None
    faces: int = 0
    pick: str = ""
    # Update 0.7.8: the conditions whose evidence was seen just now (fresh_conditions) - the
    # event engine's smoking reminders wait for them. None = not known (all count as fresh).
    fresh: frozenset[Condition] | None = None
    # Update 0.7.8: pictures of both eyes (eye_state.py), and the eye model's P(closed) of
    # each eye - recorded only, not used for alarms yet (None = no model / no eye)
    eye_crops: EyeCrops | None = None
    eye_closed_right: float | None = None
    eye_closed_left: float | None = None


class DriverMonitor:
    """Feed it one FaceResult per frame, in order; it returns the DriverState.

    Add the frame's ObjectResult when the object detector ran on it (Stage 4); leave it out
    (None) on frames where it did not - the object decisions then stay as they were.
    """

    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        settings: MonitorSettings | None = None,
        belt_checker: BeltChecker | None = None,
        eye_model: EyeStateModel | None = None,
    ):
        self.intrinsics = intrinsics
        self.eye_model = eye_model  # update 0.7.8: the eye-state network, if there is one
        self._eye_frames = 0
        self._eye_answer: tuple[float | None, float | None] = (None, None)
        self.settings = settings or MonitorSettings()
        self.eyes = EyeClosureTracker(self.settings.eyes)
        self.yawn = YawnTracker(self.settings.yawn)
        self.attention = AttentionTracker(self.settings.attention)
        # belt update: the belt checker trained in your car, if there is one
        self.behaviours = BehaviourTracker(self.settings.behaviours, belt_checker)
        self._first_ns: int | None = None

    def update(
        self,
        timestamp_ns: int,
        result: FaceResult,
        objects: ObjectResult | None = None,
        image: np.ndarray | None = None,
        speed_kmh: float | None = None,
    ) -> DriverState:
        """One frame. image: the camera picture (for the light on the chest). speed_kmh: the
        car's speed, None = unknown (treated as moving, so the learning goes on as before)."""
        start = time.perf_counter()
        if self._first_ns is None:
            self._first_ns = timestamp_ns
        t = (timestamp_ns - self._first_ns) / NANOSECONDS_PER_SECOND

        measurements = pose = None
        if result.landmarks is not None:
            measurements = measure_face(result.landmarks)
            pose = estimate_head_pose(result.landmarks.points, self.intrinsics)
        mar = measurements.mar if measurements is not None else None
        # Update 0.7.8: the eyes' openness against your open-eye EAR, and a phone seen in the
        # last seconds - the resting postures (distraction.py, lessons 8 and 9)
        e = self.settings.eyes
        ratio = eye_ratio(measurements, e.eye_mode, self.eyes.baseline)
        near = phone_near(self.behaviours.state, self.settings.behaviours)
        attention = self.attention.update(t, pose, speed_kmh, mar, ratio, near)

        # Eyes are only judged while the head points at the road: looking down at a phone
        # makes the eyelids LOOK closed in the picture. That is distraction, not sleep. And
        # the EAR itself changes with the head angle, so "at the road" is strict here:
        # within head_limit_deg (15) of the neutral pose, not just inside the 30 degrees.
        eyes_measurable = (
            measurements is not None
            and attention.head_on_road
            and eyes_facing_road(attention, e.head_limit_deg)
        )
        learn = speed_kmh is None or speed_kmh >= e.learn_min_speed_kmh
        ear = measurements.ear_for(e.eye_mode) if measurements is not None else None
        eyes = self.eyes.update(t, ear if eyes_measurable else None, learn)
        yawn = self.yawn.update(t, measurements.mar if measurements is not None else None)
        # Objects are only attributed to a driver whose face (and landmarks) we see now.
        driver = result.driver if result.landmarks is not None else None
        behaviour = self.behaviours.update(t, driver, objects, image)

        conditions = conditions_of(self.settings, eyes, yawn, attention, behaviour)
        update_ms = (time.perf_counter() - start) * 1000
        crops = closed_right = closed_left = None
        if result.landmarks is not None and image is not None:
            crops = eye_crops(image, result.landmarks.points)
            if self.eye_model is not None:
                # Drive-12 fix: every 2nd frame (15 a second is plenty for a 1 s closure),
                # the frames between keep the last answer - the frame budget is 33 ms
                self._eye_frames += 1
                if self._eye_frames % EYE_MODEL_EVERY == 1 or EYE_MODEL_EVERY == 1:
                    self._eye_answer = self.eye_model.both(crops)
                closed_right, closed_left = self._eye_answer
        face_x = face_y = face_w = None
        if result.driver is not None and result.frame_size is not None:
            width, height = result.frame_size
            cx, cy = result.driver.center
            face_x, face_y, face_w = cx / width, cy / height, result.driver.width / width
        return DriverState(
            t,
            measurements,
            eyes,
            yawn,
            attention,
            conditions,
            update_ms,
            behaviour,
            face_x,
            face_y,
            face_w,
            result.faces_seen or len(result.faces),
            result.pick,
            fresh_conditions(self.settings, behaviour),
            crops,
            closed_right,
            closed_left,
        )


def eyes_facing_road(attention: AttentionState, limit_deg: float) -> bool:
    """Is the head turned less than limit_deg from the road, in yaw and in pitch?"""
    yaw, pitch = attention.yaw_deg, attention.pitch_deg
    return yaw is not None and pitch is not None and abs(yaw) < limit_deg and abs(pitch) < limit_deg


def eye_ratio(
    measurements: FaceMeasurements | None, eye_mode: str, baseline: float
) -> float | None:
    """This frame's EAR as a share of the driver's open-eye EAR (update 0.7.8): about 0.9
    looking at the road, below 0.82 with the eyelids lowered, above 1.1 with the eyes wide."""
    if measurements is None or baseline <= 0:
        return None
    return measurements.ear_for(eye_mode) / baseline


def phone_near(behaviour: BehaviourState, settings: BehaviourSettings) -> bool:
    """A phone seen in the last reminder_fresh_s (5 s): looking down may be at the phone."""
    ago = behaviour.phone.seen_ago_s
    return ago is not None and ago <= settings.reminder_fresh_s


def fresh_conditions(settings: MonitorSettings, behaviour: BehaviourState) -> frozenset[Condition]:
    """Conditions whose evidence was really seen in the last moments (update 0.7.8).

    SMOKING: the cigarette seen in the last reminder_fresh_s (5 s). The SMOKING condition
    itself stays on up to 30 s after the last sighting (its 30 s window) - a reminder in
    that tail sounded after you had already finished. Shared by the car and drive_replay.
    """
    fresh = set()
    ago = behaviour.cigarette.seen_ago_s
    if ago is not None and ago <= settings.behaviours.reminder_fresh_s:
        fresh.add(Condition.SMOKING)
    return frozenset(fresh)


def conditions_of(
    settings: MonitorSettings,
    eyes: EyeState,
    yawn: YawnState,
    attention: AttentionState,
    behaviour: BehaviourState,
) -> frozenset[Condition]:
    """The active Conditions from the trackers' states - shared by the live program and
    dms.drive_replay, so a replay decides exactly as the car did."""
    e, a = settings.eyes, settings.attention
    active = set()
    if eyes.closed_for_s >= e.sleep_s:
        active.add(Condition.SLEEP)
    elif eyes.closed_for_s >= e.microsleep_s:
        active.add(Condition.MICROSLEEP)
    if eyes.perclos is not None and eyes.perclos >= e.perclos_threshold:
        active.add(Condition.DROWSY)
    if yawn.yawning:
        active.add(Condition.YAWNING)
    # The tracker says how long counts on THIS frame: long_distraction_s (3 s), or
    # low_speed_distraction_s (5 s) while the car is slow (accuracy update).
    # Two-models update: OR looking down past the lower limit for down_sustained_s (texting
    # in the lap, which is below the picture).
    long_down = attention.down_for_s >= a.down_sustained_s
    if attention.away_for_s >= attention.distraction_after_s or long_down:
        active.add(Condition.DISTRACTED)
    if attention.away_in_window_s >= a.sharing_limit_s:
        active.add(Condition.ATTENTION_SHARING)
    if attention.face_lost_for_s >= a.face_lost_s:
        active.add(Condition.FACE_LOST)
    if behaviour.phone.active:
        active.add(Condition.PHONE_USE)
    if behaviour.cigarette.active:
        active.add(Condition.SMOKING)
    if behaviour.no_seatbelt.active:
        active.add(Condition.NO_SEATBELT)
    return frozenset(active)
