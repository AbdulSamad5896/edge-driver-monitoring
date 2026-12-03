"""Phone use, smoking and a missing seatbelt, from object detections (Stage 4).

The object detector finds phones, cigarettes and seatbelts ANYWHERE in the picture - also a
passenger's phone, or a cigarette packet on the dashboard. This file decides which objects
belong to the DRIVER, and turns flickering per-frame answers into steady decisions:

    driver's face box (Stage 2)  -->  two zones, measured in face sizes
        driver zone - beside and below the face: ear, mouth, hands, lap
        torso zone  - below the chin: where a worn seatbelt crosses the chest
    objects (object_detection.py) -->  this frame's evidence: True / False / None (can't say)
    EvidenceTracker               -->  share of the last N seconds with evidence, switched
                                       on and off with hysteresis (two thresholds)
    BehaviourState                -->  driver_state.py turns it into PHONE_USE, SMOKING,
                                       NO_SEATBELT

Why zones in FACE SIZES and not in pixels: a driver sitting further back looks smaller, and
so do the objects around them. Measured in face widths and heights, the same zone fits any
seat position and any camera mount.

Why share-of-time and not "seen in this frame": a detector misses a real phone in some
frames (motion blur, a hand covering it) and sometimes sees one that is not there. One frame
proves nothing; 60 % of the last 3 seconds is a decision.

Calibration update - what the first real drives showed:
    - At night, without an infrared light, the chest is black: the night drive's torso
      zone had a brightness of about 3 out of 255. The model cannot see a belt there, and
      "not seen" was counted as "missing": 13 false NO_SEATBELT alerts. Now the torso zone's
      brightness and contrast are measured; below belt_min_brightness or belt_min_contrast
      the belt is "can't tell" (None), never "missing".
    - A phone in a holder on the dashboard can lie inside the driver zone. dms.calibrate
      finds objects that stay in one place while you hold nothing, and saves them as ignore
      zones: a detection of that kind mostly inside one of them is not counted.

Accuracy update - belt memory. In drive 3 the belt was clearly worn, yet an arm across the
chest (the sun visor, the mirror, a turn of the wheel) hid it for 8 s, and "not seen" counted
as "missing": NO_SEATBELT. People almost never unbuckle while driving. So BeltJudge
remembers: once the belt was SEEN in at least 70 % of the normal 8 s window (missing at most
belt_confirm_missing), it counts as worn for this trip, and NO_SEATBELT then needs much
stronger evidence - the belt missing 90 % of the last 30 s (belt_worn_evidence), not 85 % of
8 s. The memory is forgotten only when no driver face was seen for belt_forget_after_s (the
driver left the seat - maybe a new driver).

Belt update (0.7.5) - two changes after drive 6:
    - The memory used to be forgotten as soon as the stronger rule fired. With a model that
      missed the worn belt 77 % of the time, that happened within minutes, and from then on
      the normal 8 s rule alerted again and again. Now the memory stays for the trip: once
      worn, NO_SEATBELT needs BOTH rules (90 % of 30 s AND 85 % of 8 s), and the 30 s rule
      is not latched - a few seconds of belt bring it below 90 % and end the alarm.
    - A BeltChecker (belt_checker.py), trained on pictures of YOUR car, can replace the
      object model's seatbelt as the evidence. Without one, everything is as before.

Drive-7 update (0.7.7): the trusted checker made the long "once worn" rule too slow - you
unbuckled and the 30 s rule could not answer before the drive ended. Once worn it is now
85 % of the last 10 s (see belt_worn_evidence) - still stricter than nothing seen at all,
because it needs BOTH rules.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from dms.face_detection import FaceDetection
from dms.object_detection import ObjectDetection, ObjectResult
from dms.object_labels import ObjectKind
from dms.signals import Latch, TimeFraction

if TYPE_CHECKING:  # only for the type checker: belt_checker.py imports THIS file
    from dms.belt_checker import BeltChecker
    from dms.cigarette_net import CigaretteChecker

Box = tuple[float, float, float, float]  # x1, y1, x2, y2


@dataclass(frozen=True)
class ZoneSettings:
    """The two zones, in face widths and face heights (drawn in the guide, Part 2)."""

    # Driver zone: from half a face height above the face down to the bottom of the frame,
    # 2.5 face widths to each side of the face's centre.
    driver_side_widths: float = 2.5
    driver_above_heights: float = 0.5
    # Torso zone: from a quarter face height above the chin (the shoulders) down to 3 face
    # heights below it, and 1.5 face widths wider than the face on each side.
    torso_side_widths: float = 1.5
    torso_top_heights: float = 0.25
    torso_depth_heights: float = 3.0
    min_inside: float = 0.5  # an object counts if at least half of its box is in the zone


@dataclass(frozen=True)
class EvidenceSettings:
    """One behaviour's rule: on at `on_fraction` of the window, off at `off_fraction`."""

    window_s: float
    on_fraction: float
    off_fraction: float
    min_valid_s: float  # judge only after this much measurable time in the window
    min_score: float  # ignore detections of this kind below this score


@dataclass(frozen=True)
class RepeatSettings:
    """Update 0.7.9: SMOKING from REPEATED sightings - see SmokingTracker.

    Measured on your drives (cigarette sightings, 7.5 per second): in drive 5 (no
    cigarette) the false sightings never fell into more than 2 different 10-second slots of
    any 90 s; while you smoked (drives 6, 7, 10, 11) they fell into 3 to 9 slots - one per
    puff. 4 slots keeps a margin of 2 over the false ones.
    """

    window_s: float = 90.0  # look back this far ...
    slot_s: float = 10.0  # ... in slots of 10 s
    on_slots: int = 4  # seen in at least 4 different slots ...
    # ... and in at least 1 % of the measurable time. Update 0.7.14: was 2 %. Drive 21
    # (daylight): a cigarette hanging from the lips was seen in only 2-7 % of frames;
    # 375-443 s and 833-919 s reached 4 slots by 435 s and 903 s but not 2 % - SMOKING came
    # at 443 s and 920 s. Replayed drives 5-21: drive 5 (no cigarette) still 0; drive 21
    # 8 and 17 s earlier; drive 11 one more reminder (544 s); the rest unchanged.
    on_fraction: float = 0.01
    min_valid_s: float = 45.0  # judged only with half the window measured
    # One cigarette = one event: the pauses between your puffs were 14 s (median), 35 s
    # (75 %), 79 s (90 %). SMOKING ends only after this long without any sighting.
    hold_s: float = 60.0


@dataclass(frozen=True)
class IgnoreZone:
    """A place in the picture where objects of one kind never count (a phone holder).

    The box is in FRACTIONS of the frame (0 to 1), so it still fits if the size changes.
    """

    kind: str  # "phone" or "cigarette" (an ObjectKind value)
    box: Box  # x1, y1, x2, y2 as fractions of the frame's width and height


@dataclass(frozen=True)
class BehaviourSettings:
    zones: ZoneSettings = field(default_factory=ZoneSettings)
    # A phone in the driver zone for 60 % of the last 3 s (1.8 s) = phone use.
    phone: EvidenceSettings = EvidenceSettings(3.0, 0.60, 0.30, 1.5, 0.40)
    # A cigarette is small and often missed. Drive-7 update (0.7.7): you smoked for minutes,
    # but the model saw the cigarette in only 2-7 % of the frames, so "30 % of 10 s" fired
    # twice. Now: seen in 6 % of the last 30 s (1.8 s in all) = smoking, and it stays on
    # until the cigarette is gone below 2 % (about 30 s without it). Measured: drive 5 (no
    # cigarette) never reached 6 %; drive 7 was above it 27 % of the time. Judged only with
    # 20 s measured: in a half-empty window one false second would already be 6 %.
    cigarette: EvidenceSettings = EvidenceSettings(30.0, 0.06, 0.02, 20.0, 0.35)
    # The evidence here is the belt MISSING from the torso zone: 85 % of the last 8 s.
    no_seatbelt: EvidenceSettings = EvidenceSettings(8.0, 0.85, 0.50, 4.0, 0.35)
    # The belt is judged only where the chest can be seen: mean grey level (0 = black, 255 =
    # white) and its spread (standard deviation) in the torso zone.
    belt_min_brightness: float = 25.0
    belt_min_contrast: float = 6.0
    ignore: tuple[IgnoreZone, ...] = ()  # from dms.calibrate
    # Update 0.7.13: a phone box counts only if its long side is at least this many face
    # widths (0 = no check). A phone is about as long as a face (14-16 cm). Drive 20: a
    # narrow light strip beside the cheek (the jacket's hood against the headrest) looked
    # like a phone at the ear - 0.38 face widths typical, 0.62 at most - and sounded
    # PHONE_USE twice (549-553 s, 570-588 s); the chest badge, about 0.4. The real phone
    # (in the hand and at the ear, 66 boxes): 0.68 to 1.8, median 1.0. At 0.5: all 45 real
    # boxes sure enough to count kept; 91 % of the strip and every badge box gone.
    # Update 0.7.14: 0.45. Parked session day-1 (daylight): a real phone held edge-on at the
    # ear measured 0.44-0.50, and 0.5 lost 3 of its 42 phone-at-ear pictures. Pictures with
    # a phone that still count - 0.5 / 0.45: day-1 at the ear 39 / 41 of 42, night-1 phone
    # steps 52 / 53 of 53, drive 20 real phone 44 / 44 of 44; drive 20's false alarms
    # (549-553 s, 570-588 s) 0 and 0 at both.
    phone_min_face_widths: float = 0.45
    # Accuracy update: belt memory (see the top of this file).
    belt_confirm_missing: float = 0.30  # missing at most 30 % of the normal window = worn
    # Once worn: a second rule must agree (its min_score is not used: which belts count is
    # decided by no_seatbelt.min_score, as before).
    # Drive-7 update (0.7.7): 85 % of 10 s, not 90 % of 30 s. You unbuckled 12 s before
    # the end of drive 7: the checker saw it at once (0.81 -> 0.02), the 30 s rule needed
    # about 27 s. On your 11 sessions, unbuckling during a trip: 30 s rule 16 of 33 caught,
    # 10 s rule 31 of 33 (median 12 s) - and still 0 false alarms in 33 belt-on steps.
    # Update 0.7.11: 85 % of 20 s. With the belt network, your arm across the chest (drive
    # 16: 1657 s, 1785 s) hid the strap for 10-15 s - two false alarms with 10 s, none with
    # 20 s; real unbuckles are still caught (drive 17: 1707 s instead of 1701 s; the 16
    # parked sessions: 45 of 48 unbuckled-in-a-trip, as with 10 s).
    belt_worn_evidence: EvidenceSettings = EvidenceSettings(20.0, 0.85, 0.50, 6.0, 0.35)
    belt_forget_after_s: float = 20.0  # no driver face this long: forget that it was worn
    # Belt update: the belt checker looks at most this often (4 times a second: plenty for
    # rules over 8 and 30 s, and about 1 ms per frame on average on the Pi)
    belt_check_every_s: float = 0.25
    # Update 0.7.8. Smoking reminders only while the cigarette is really still there: seen in
    # the last 5 s. Before, the 30 s window kept SMOKING on for up to 30 s after the last
    # puff, and the 25 s reminder sounded inside that tail - in every drive 8 to 11 (21 of
    # 107 smoking alarms came 15-29 s after the cigarette was last seen).
    reminder_fresh_s: float = 5.0
    # Update 0.7.9: the second way to SMOKING (repeated sightings) and one event per cigarette
    smoking_repeat: RepeatSettings = field(default_factory=RepeatSettings)
    # Update 0.7.8. A hand with a cigarette or a phone in front of the chest hides the belt
    # (drive 11, 29 min: 13 s of "missing" with your arm up, smoking). Once the belt was
    # seen worn on the trip: while a cigarette or phone was seen in the last 3 s, the belt
    # reading counts as "can't tell", not missing.
    belt_hidden_by_hand_s: float = 3.0
    # Belt sure-missing update (eye chat, 2026-11-18). Drive 32: the grey belt was clearly
    # worn over a cream jacket, but the belt network was unsure 71 % of the time (scores 0.3
    # to 0.45); its few readings at or below missing_below (0.3) were then most of the
    # "valid" ones - 12 false NO_SEATBELT on the highway. Once the belt was seen worn on the
    # trip, a "missing" reading must now be SURE: a belt score at or below this. A score
    # between this and missing_below counts as "can't tell". None = as before (classic).
    # Your drives 21-32 (the car's own belt scores replayed): false NO_SEATBELT events 16 -> 3
    # (left: drive 21 630 s, drive 23 191 s - the arm, drive 24 746 s); real unbuckles 6 -> 5
    # (missed: drive 28 at 846 s - 9 s unbuckled at night, scores about 0.38).
    # Parked sessions (held out): 0 of 48 false; unbuckled in a trip 44 -> 41 of 48 caught.
    # Before the belt was seen worn (the start of a trip) nothing changes.
    belt_sure_missing_below: float | None = 0.15


# ---------------------------------------------------------------------------------------
# Zones
# ---------------------------------------------------------------------------------------


def driver_zone(face: FaceDetection, frame_size: tuple[int, int], s: ZoneSettings) -> Box:
    """Where the driver's hands, ears and mouth can be: around and below the face."""
    width, height = frame_size
    center_x = (face.box[0] + face.box[2]) / 2
    half = s.driver_side_widths * face.width
    top = face.box[1] - s.driver_above_heights * face.height
    return _clip((center_x - half, top, center_x + half, height), width, height)


def torso_zone(face: FaceDetection, frame_size: tuple[int, int], s: ZoneSettings) -> Box:
    """Where a worn seatbelt crosses the chest: below the chin, a bit wider than the face."""
    width, height = frame_size
    x1, _, x2, chin = face.box
    side = s.torso_side_widths * face.width
    top = chin - s.torso_top_heights * face.height
    bottom = chin + s.torso_depth_heights * face.height
    return _clip((x1 - side, top, x2 + side, bottom), width, height)


def phone_size_faces(detection: ObjectDetection, face_width: float) -> float:
    """The box's long side in face widths (update 0.7.13): a phone in a hand is about 1."""
    x1, y1, x2, y2 = detection.box
    return max(x2 - x1, y2 - y1) / face_width


def phone_big_enough(
    detection: ObjectDetection, face_width: float | None, min_face_widths: float
) -> bool:
    """Big enough to be a phone next to this face? Unknown face size: no check (as before)."""
    if min_face_widths <= 0 or face_width is None or face_width <= 0:
        return True
    return phone_size_faces(detection, face_width) >= min_face_widths


def zone_light(image: np.ndarray, zone: Box, step: int = 4) -> tuple[float, float]:
    """(brightness, contrast) of a zone: the mean and the spread of its grey levels.

    Every `step`-th pixel in both directions is enough for a mean (16 times less work).
    Grey = (blue + green + red) / 3: no colour conversion needed for a rough light level.
    """
    x1, y1, x2, y2 = (int(round(v)) for v in zone)
    patch = image[y1:y2:step, x1:x2:step]
    if patch.size == 0:
        return 0.0, 0.0
    grey = patch.mean(axis=2) if patch.ndim == 3 else patch
    return float(grey.mean()), float(grey.std())


def in_ignore_zone(
    detection: ObjectDetection, frame_size: tuple[int, int], zones: tuple[IgnoreZone, ...]
) -> bool:
    """Is this detection mostly inside an ignore zone of its own kind?"""
    width, height = frame_size
    for zone in zones:
        if detection.kind is None or zone.kind != detection.kind.value:
            continue
        x1, y1, x2, y2 = zone.box
        pixels = (x1 * width, y1 * height, x2 * width, y2 * height)
        if share_inside(detection.box, pixels) >= 0.5:
            return True
    return False


def _clip(box: Box, width: float, height: float) -> Box:
    x1, y1, x2, y2 = box
    return (max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2))


def share_inside(box: Box, zone: Box) -> float:
    """The share of `box`'s area that lies inside `zone`: 0 = outside, 1 = completely inside."""
    overlap_w = min(box[2], zone[2]) - max(box[0], zone[0])
    overlap_h = min(box[3], zone[3]) - max(box[1], zone[1])
    area = (box[2] - box[0]) * (box[3] - box[1])
    if overlap_w <= 0 or overlap_h <= 0 or area <= 0:
        return 0.0
    return overlap_w * overlap_h / area


# ---------------------------------------------------------------------------------------
# Evidence over time
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EvidenceState:
    available: bool  # the model can see this kind of object at all
    evidence: bool | None  # this frame: True / False / None (could not judge)
    fraction: float | None  # share of the window's measurable time with evidence
    active: bool  # the decision, with hysteresis
    # Update 0.7.8: seconds since the evidence was last True (None = never). The smoking
    # reminder needs a FRESH sighting (BehaviourSettings.reminder_fresh_s).
    seen_ago_s: float | None = None


class EvidenceTracker:
    """Share of the last `window_s` seconds with evidence, switched with two thresholds.

    Built from two Stage 3 tools: TimeFraction measures the share (unknown time counts for
    nothing), Latch adds hysteresis so the decision does not flicker around one threshold.
    """

    def __init__(self, settings: EvidenceSettings) -> None:
        self.settings = settings
        self._time = TimeFraction(settings.window_s)
        self._latch = Latch()
        self._last_seen_t: float | None = None

    @property
    def valid_s(self) -> float:
        """Measurable seconds in the window (time with True or False, not None)."""
        return self._time.valid_s

    def update(self, t: float, evidence: bool | None) -> EvidenceState:
        s = self.settings
        self._time.update(t, evidence)
        fraction = self._time.fraction
        enough = self._time.valid_s >= s.min_valid_s
        active = self._latch.update(
            switch_on=enough and fraction is not None and fraction >= s.on_fraction,
            switch_off=fraction is None or fraction <= s.off_fraction,
        )
        if evidence:
            self._last_seen_t = t
        ago = None if self._last_seen_t is None else t - self._last_seen_t
        return EvidenceState(True, evidence, fraction, active, ago)


class SmokingTracker:
    """SMOKING with two ways in, and one event per cigarette (update 0.7.9).

    Drives 8 to 13 showed two problems with "6 % of 30 s" alone:
      - MISSED: a cigarette seen a little at every puff, but never 6 % of one 30 s window
        (drive 10, 33-293 s: 5.2 % at best; drive 11, 1269-1305 s: 5.8 %). Lowering 6 % is
        not possible: drive 5, with NO cigarette, reached 4.9 % once (a few false frames
        bunched together).
      - BROKEN UP: between puffs the cigarette is hidden in the hand; after 30 s the share
        fell below 2 % and SMOKING ended - drive 13 had 9 SMOKING events.

    So:
      on   (a) seen in 6 % of the last 30 s, as before - a clear cigarette, fast; or
           (b) seen AGAIN AND AGAIN: in at least 4 different 10 s slots of the last 90 s,
               and 2 % of it. False sightings come bunched together (drive 5: at most 2
               slots); puffs come again and again (3 to 9 slots).
      off  the 30 s share at 2 % or less (as before) AND no sighting for hold_s (60 s):
           the pause between two puffs no longer ends the event. Reminders still need a
           FRESH sighting (reminder_fresh_s, 0.7.8), so the tail stays silent.
    """

    def __init__(self, share: EvidenceSettings, repeat: RepeatSettings) -> None:
        self.share = EvidenceTracker(share)
        self.repeat = repeat
        self._long = TimeFraction(repeat.window_s)
        self._sightings: deque[float] = deque()
        self._latch = Latch()
        self.by_repeat = 0  # how often (b) started SMOKING before (a) (for the report)

    @property
    def valid_s(self) -> float:
        return self.share.valid_s

    def slots(self, t: float) -> int:
        """Different slot_s slots with a sighting in the last window_s."""
        self._forget(t)
        return len({math.floor(x / self.repeat.slot_s) for x in self._sightings})

    def _forget(self, t: float) -> None:
        """Sightings older than the window go - every update, so the list never grows."""
        while self._sightings and t - self._sightings[0] > self.repeat.window_s:
            self._sightings.popleft()

    def update(self, t: float, evidence: bool | None) -> EvidenceState:
        r = self.repeat
        short = self.share.update(t, evidence)
        self._long.update(t, evidence)
        if evidence:
            self._sightings.append(t)
        self._forget(t)
        long_fraction = self._long.fraction
        repeated = (
            self._long.valid_s >= r.min_valid_s
            and long_fraction is not None
            and long_fraction >= r.on_fraction
            and self.slots(t) >= r.on_slots
        )
        quiet = short.seen_ago_s is None or short.seen_ago_s >= r.hold_s
        was = self._latch.on
        # Update 0.7.12: (b) switches on only with a sighting inside hold_s. Drive 20,
        # 591.7-593.3 s: 60 s after the last puff the event ended (quiet), but the puffs of
        # 30-90 s ago still filled 4 slots, so (b) switched it straight back on - on and off
        # every frame until those slots left the 90 s window. Replayed drives 5-20: SMOKING
        # switched 2,241 times before, 117 after; the 253 smoking alarms are the same.
        active = self._latch.update(
            switch_on=short.active or (repeated and not quiet),
            switch_off=not short.active and quiet,
        )
        if active and not was and not short.active:
            self.by_repeat += 1
        return EvidenceState(True, evidence, short.fraction, active, short.seen_ago_s)


def belt_unsure(score: float | None, settings: BehaviourSettings) -> bool:
    """Belt sure-missing update: a belt score too high for a SURE "missing" (see
    belt_sure_missing_below). No score (no belt checker) or the rule off: never unsure."""
    sure = settings.belt_sure_missing_below
    return score is not None and sure is not None and score > sure


class BeltJudge:
    """NO_SEATBELT with belt memory (accuracy update) - the same in the car and in a replay.

    update() takes this object frame's evidence that the belt is MISSING (True / False /
    None = can't tell) and whether the driver's face is there, and returns the decision.
    """

    def __init__(self, settings: BehaviourSettings) -> None:
        self.settings = settings
        self.normal = EvidenceTracker(settings.no_seatbelt)  # 85 % of 8 s
        self.after_worn = EvidenceTracker(settings.belt_worn_evidence)  # 85 % of 10 s
        self.worn = False  # the belt was seen worn on this trip
        self.times_worn = 0  # how often the memory was set (for the report)
        self._no_face_since: float | None = None
        self._hand_t: float | None = None  # update 0.7.8: a cigarette / phone last seen
        self.hidden_s = 0.0  # time the belt was hidden by a hand (for the report)
        self.unsure_s = 0.0  # time an unsure "missing" counted as can't tell (sure-missing)
        self._last_t: float | None = None

    def update(
        self,
        t: float,
        missing: bool | None,
        face: bool,
        hand: bool | None = None,
        unsure: bool = False,
    ) -> EvidenceState:
        """hand (update 0.7.8): a cigarette or phone held by the driver right now. In front
        of the chest it hides the belt. Once the belt was seen WORN on this trip, a
        "missing" reading up to belt_hidden_by_hand_s after it counts as "can't tell"
        (None): a hand in front of the strap is not an unbuckled belt. Before that (start
        of the trip) nothing changes - an unbuckled driver is still caught as before.

        unsure (belt sure-missing update): this "missing" reading was not sure (a belt score
        above belt_sure_missing_below). Once the belt was seen worn, it counts as "can't
        tell"."""
        s = self.settings
        dt = 0.0 if self._last_t is None else max(0.0, t - self._last_t)
        self._last_t = t
        if self.worn and unsure and missing and s.belt_sure_missing_below is not None:
            self.unsure_s += dt
            missing = None
        if hand:
            self._hand_t = t
        hidden = self._hand_t is not None and t - self._hand_t <= s.belt_hidden_by_hand_s
        if self.worn and hidden:
            if missing is not None:
                self.hidden_s += dt
            missing = None
        if face:
            self._no_face_since = None
        elif self._no_face_since is None:
            self._no_face_since = t
        elif t - self._no_face_since >= s.belt_forget_after_s:
            self.worn = False  # the driver left the seat: the next one may not be buckled
        normal = self.normal.update(t, missing)
        strict = self.after_worn.update(t, missing)
        seen_enough = self.normal.valid_s >= s.no_seatbelt.min_valid_s
        if not self.worn and seen_enough and normal.fraction is not None:
            if normal.fraction <= s.belt_confirm_missing:
                self.worn = True
                self.times_worn += 1
        if not self.worn:
            return normal
        # Belt update: once worn, the memory stays for the trip. NO_SEATBELT = missing in
        # belt_worn_evidence's share of its window right NOW (85 % of 10 s since 0.7.7; not
        # latched: a few seconds of belt end it) AND the 8 s rule on (its latch keeps the
        # alarm steady).
        w = s.belt_worn_evidence
        strict_now = (
            self.after_worn.valid_s >= w.min_valid_s
            and strict.fraction is not None
            and strict.fraction >= w.on_fraction
        )
        return EvidenceState(True, missing, strict.fraction, strict_now and normal.active)


# ---------------------------------------------------------------------------------------
# The tracker
# ---------------------------------------------------------------------------------------

# Update 0.7.8: what a driver holds in front of the chest - it can hide the belt
HAND_KINDS = (ObjectKind.CIGARETTE, ObjectKind.PHONE)

NOT_AVAILABLE = EvidenceState(available=False, evidence=None, fraction=None, active=False)


@dataclass(frozen=True)
class BehaviourState:
    """What the objects say about the driver at one moment."""

    phone: EvidenceState
    cigarette: EvidenceState
    no_seatbelt: EvidenceState  # evidence = the belt is MISSING from the torso zone
    objects: tuple[ObjectDetection, ...]  # everything detected in the latest object frame
    counted: tuple[ObjectDetection, ...]  # the ones attributed to the driver
    driver_zone: Box | None  # None while there is no driver face
    torso_zone: Box | None
    # Calibration update: the light in the torso zone, and what the model saw there
    torso_brightness: float | None = None  # None = not measured (no picture, no face)
    torso_contrast: float | None = None
    belt_seen: bool | None = None  # the model found a belt (before the light check)
    belt_visible: bool | None = None  # light enough to judge the belt at all
    belt_worn: bool = False  # accuracy update: the belt memory - seen worn on this trip
    belt_score: float | None = None  # belt update: the checker's probability of a belt, 0-1
    # Cigarette check update: a cigarette counted for the driver BEFORE the check (the
    # cigarette model alone), and the check's latest P(a real cigarette)
    cigarette_raw: bool | None = None
    cigarette_check: float | None = None

    @classmethod
    def unavailable(cls) -> BehaviourState:
        """No object model at all: nothing can be judged."""
        return cls(NOT_AVAILABLE, NOT_AVAILABLE, NOT_AVAILABLE, (), (), None, None)


class BehaviourTracker:
    """Feed it the driver's face and the objects of each frame; it returns BehaviourState."""

    def __init__(
        self, settings: BehaviourSettings | None = None, belt_checker: BeltChecker | None = None
    ) -> None:
        self.settings = settings or BehaviourSettings()
        # Belt update: with a checker, IT says whether the belt is worn (not the object model)
        self.belt_checker = belt_checker
        self._checked_t: float | None = None  # when the checker last looked
        s = self.settings
        self.rules = {
            ObjectKind.PHONE: s.phone,
            ObjectKind.CIGARETTE: s.cigarette,
            ObjectKind.SEATBELT: s.no_seatbelt,
        }
        self._trackers: dict[ObjectKind, EvidenceTracker | SmokingTracker] = {
            ObjectKind.PHONE: EvidenceTracker(s.phone),
            ObjectKind.CIGARETTE: SmokingTracker(s.cigarette, s.smoking_repeat),  # 0.7.9
        }
        self.belt = BeltJudge(s)  # the seatbelt: with memory (accuracy update)
        self.state = BehaviourState.unavailable()
        self.belt_dark_s = 0.0  # seconds the belt could not be judged: too dark
        self.belt_judged_s = 0.0  # seconds it could
        self._belt_t: float | None = None  # when the belt was last judged
        # Two-models update: each kind's latest decision, and each model's latest
        # detections, kept until the model that judges that kind runs again.
        self._judged: dict[ObjectKind, EvidenceState] = {}
        self._latest: dict[frozenset[ObjectKind], tuple[tuple, tuple]] = {}
        # Cigarette check update: set by driver_monitor (None = every cigarette box counts,
        # as before). A second SmokingTracker follows the OTHER evidence - the cigarette
        # model alone (mode on) or the check (shadow) - to report the SMOKING alarms the
        # check stopped / would have stopped.
        self.cigarette_checker: CigaretteChecker | None = None
        self._other_smoking = SmokingTracker(s.cigarette, s.smoking_repeat)
        self._other_was = False
        self._smoking_was = False
        self.other_starts: list[float] = []  # SMOKING switching on with the other evidence
        self.smoking_spans: list[list[float]] = []  # [start, end] of SMOKING as judged
        self._cigarette_raw: bool | None = None

    def update(
        self,
        t: float,
        face: FaceDetection | None,
        objects: ObjectResult | None,
        image: np.ndarray | None = None,
    ) -> BehaviourState:
        """objects=None means the detector did not run on this frame: keep the last state.

        image: the camera picture, to measure the light in the torso zone. Without it (old
        callers, tests) the belt is always judged, as before.

        Two-models update: a result judges only the kinds in objects.kinds. A kind it does
        not judge keeps its last decision - it belongs to the other model (object_models.py).
        A kind no model has judged yet stays NOT_AVAILABLE.
        """
        if objects is None:
            return self.state
        s = self.settings
        previous = self.state
        zone = torso = None
        counted: list[ObjectDetection] = []
        if face is not None:  # without a driver face, nothing can be attributed to anyone
            zone = driver_zone(face, objects.frame_size, s.zones)
            torso = torso_zone(face, objects.frame_size, s.zones)
            counted = [
                d
                for d in objects.detections
                if self.counts(d, zone, torso, objects.frame_size, face.width)
            ]

        # The light on the chest and the belt: only on frames of the model that sees belts.
        judges_belt = ObjectKind.SEATBELT in objects.kinds
        brightness, contrast = previous.torso_brightness, previous.torso_contrast
        visible, belt_seen = previous.belt_visible, previous.belt_seen
        belt_score = previous.belt_score
        if judges_belt:
            dt = 0.0 if self._belt_t is None else max(0.0, t - self._belt_t)
            self._belt_t = t
            brightness = contrast = visible = belt_seen = belt_score = None
            if face is not None and image is not None:
                brightness, contrast = zone_light(image, torso)
                if self.belt_checker is not None:
                    due = self._checked_t is None or t - self._checked_t >= s.belt_check_every_s
                    if due:  # look again; in between, the last answer stands
                        self._checked_t = t
                        belt_score = self.belt_checker.score(image, face.box, s.zones)
                    else:
                        belt_score = previous.belt_score
            if brightness is not None and contrast is not None:
                visible = brightness >= s.belt_min_brightness and contrast >= s.belt_min_contrast
                if visible:
                    self.belt_judged_s += dt
                else:
                    self.belt_dark_s += dt

        for kind in self.rules:
            if kind not in objects.kinds:  # not this model's job: keep what was decided
                continue
            seen = None if face is None else any(d.kind == kind for d in counted)
            if kind == ObjectKind.CIGARETTE:
                seen = self._check_cigarette(t, seen, counted, image)
            if kind != ObjectKind.SEATBELT:
                self._judged[kind] = self._trackers[kind].update(t, seen)
                if kind == ObjectKind.CIGARETTE and self.cigarette_checker is not None:
                    self._note_smoking(t, self._judged[kind].active)
                continue
            if self.belt_checker is not None:  # belt update: the checker decides
                seen = None if belt_score is None else self.belt_checker.decide(belt_score)
            missing = None
            if seen is not None:
                belt_seen = seen
                # The evidence is the belt's ABSENCE - and only where we could see it at all.
                missing = None if visible is False else not seen
            hand = any(d.kind in HAND_KINDS for d in counted) or any(
                self._judged[k].evidence for k in HAND_KINDS if k in self._judged
            )
            self._judged[kind] = self.belt.update(
                t, missing, face is not None, hand, belt_unsure(belt_score, s)
            )

        # The picture shows the latest detections of every model.
        self._latest[objects.kinds] = (objects.detections, tuple(counted))
        all_objects = tuple(d for found, _ in self._latest.values() for d in found)
        all_counted = tuple(d for _, mine in self._latest.values() for d in mine)
        self.state = BehaviourState(
            phone=self._judged.get(ObjectKind.PHONE, NOT_AVAILABLE),
            cigarette=self._judged.get(ObjectKind.CIGARETTE, NOT_AVAILABLE),
            no_seatbelt=self._judged.get(ObjectKind.SEATBELT, NOT_AVAILABLE),
            objects=all_objects,
            counted=all_counted,
            driver_zone=zone,
            torso_zone=torso,
            torso_brightness=brightness,
            torso_contrast=contrast,
            belt_seen=belt_seen,
            belt_visible=visible,
            belt_worn=self.belt.worn,
            belt_score=belt_score,
            cigarette_raw=self._cigarette_raw,
            cigarette_check=(
                None if self.cigarette_checker is None else self.cigarette_checker.probability(t)
            ),
        )
        return self.state

    def _check_cigarette(
        self,
        t: float,
        seen: bool | None,
        counted: list[ObjectDetection],
        image: np.ndarray | None,
    ) -> bool | None:
        """Cigarette check update: does this frame's cigarette sighting count? The best box
        counted for the driver goes to the check; its answer decides (mode on)."""
        self._cigarette_raw = seen
        checker = self.cigarette_checker
        if checker is None:
            return seen
        counts = seen
        if seen and image is not None:
            best = max(
                (d for d in counted if d.kind == ObjectKind.CIGARETTE), key=lambda d: d.score
            )
            checker.offer(t, image, best.box)
            smoking = self._judged.get(ObjectKind.CIGARETTE)
            counts = checker.counts(t, smoking_on=smoking is not None and smoking.active)
        if checker.mode == "on":
            other = seen  # what the cigarette model alone would have done
        else:
            other = seen and checker.confirmed(t)  # what the check (and its memory) would do
        active = self._other_smoking.update(t, other).active
        if active and not self._other_was:
            self.other_starts.append(t)
        self._other_was = active
        return counts

    def _note_smoking(self, t: float, active: bool) -> None:
        if active and not self._smoking_was:
            self.smoking_spans.append([t, t])
        if active and self.smoking_spans:
            self.smoking_spans[-1][1] = t
        self._smoking_was = active

    def smoking_changed(self, before_s: float = 20.0, after_s: float = 30.0) -> list[float]:
        """Cigarette check update. Mode on: the times the cigarette model alone would have
        switched SMOKING on while SMOKING (with the check) stayed off around then - the
        alarms the check STOPPED. Shadow: the SMOKING alarms that came, where the check
        would have kept SMOKING off - the alarms it WOULD have stopped."""
        checker = self.cigarette_checker
        if checker is None:
            return []
        if checker.mode == "on":
            return [
                start
                for start in self.other_starts
                if not any(a - after_s <= start <= b + before_s for a, b in self.smoking_spans)
            ]
        return [
            a
            for a, b in self.smoking_spans
            if not any(a - before_s <= start <= b + after_s for start in self.other_starts)
        ]

    def counts(
        self,
        detection: ObjectDetection,
        zone: Box,
        torso: Box,
        frame_size: tuple[int, int] | None = None,
        face_width: float | None = None,
    ) -> bool:
        """Does this object belong to the driver? A kind we judge, sure enough, in its zone -
        and not in an ignore zone (frame_size is needed to place those). A phone must also
        be big enough for a phone next to that face (face_width in the same pixels)."""
        rule = self.rules.get(detection.kind)  # None for a cup, a person, ...
        if rule is None or detection.score < rule.min_score:
            return False
        if detection.kind == ObjectKind.PHONE and not phone_big_enough(
            detection, face_width, self.settings.phone_min_face_widths
        ):
            return False
        if frame_size is not None and in_ignore_zone(detection, frame_size, self.settings.ignore):
            return False
        where = torso if detection.kind == ObjectKind.SEATBELT else zone
        return share_inside(detection.box, where) >= self.settings.zones.min_inside
