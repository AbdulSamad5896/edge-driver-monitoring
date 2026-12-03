"""In-car calibration: 97 seconds, parked, and the DMS knows YOUR car and YOUR face.

    python -m dms.calibrate                      # the camera and the models; beeps on the speaker
    python -m dms.calibrate --audio none         # no speaker: read the prompts, count yourself
    python -m dms.calibrate --from recordings/calibration_20261024_170501.csv   # analyse again
    python -m dms.calibrate --simulated --audio none                            # desk test
    python -m dms.calibrate --preview        # follow the steps live on your phone (preview.py)

Every threshold so far was a starting value from a paper or a protocol. A real installation
is different: where the camera sits, how far away the driver is, where the mirrors are, how
open the eyes look from that angle, whether the belt can be seen on today's jacket in
today's light. Professional DMS products have an installation step for exactly that. This is
ours. The program tells you what to do - look at the road, at each mirror, close your eyes,
take the belt off - and measures each one:

    step              what it measures
    road              the neutral head pose (where "the road" is), the open-eye EAR
    mirrors, gauges   how far each glance turns your head -> the distraction limits
    eyes closed (2x)  the closed-eye EAR -> the eye threshold; can the camera see it at all?
    belt off / on     does the model see the belt, and is the chest bright enough?
    (every step)      objects that never move while you hold nothing: a phone in a holder

Then it writes config/dms_settings.json (only the values it measured), which driver_monitor
reads at every start, and prints a report with PASS, WARN or FAIL for each part - and what
to do about a FAIL. Everything it measured is also saved as a CSV, so the analysis can be run
again later (--from) without sitting in the car.

Run it parked, engine off or idling outdoors, in the light you want to check (once by day,
once at night - the night run will tell you whether you need the infrared light).
Exit code: 0 = done (read the report), 1 = no camera / models / readable file, 2 = options.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import json
import statistics
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from dms.alert_sounds import Clip, built_in_tone
from dms.behaviours import Box, IgnoreZone, share_inside, torso_zone, zone_light
from dms.camera import Frame
from dms.driver_lock import DriverLock, SeatSettings
from dms.driver_state import Condition, MonitorSettings
from dms.event_rules import Severity
from dms.face_metrics import FaceMeasurements, measure_face
from dms.face_pipeline import FaceResult
from dms.head_pose import CameraIntrinsics, estimate_head_pose
from dms.object_detection import ObjectResult
from dms.object_labels import ObjectKind
from dms.settings_file import DEFAULT_PATH, save_settings

LABEL_WIDTH = 14
MIN_SEAT_FRAMES = 30  # road frames with a face needed to measure the driver's seat
MARGIN_DEG = 8.0  # the distraction limit goes this far beyond your widest mirror glance
YAW_LIMIT_RANGE = (30.0, 50.0)  # never tighter than the default, never wider than 50
# Accuracy update: each side its own limit. The side turned AWAY from the camera reads
# smaller angles (drive 3: left mirror +21, right -30), so it may be a little tighter.
SIDE_LIMIT_RANGE = (25.0, 50.0)
# Drive-7 update (0.7.7): down and up are different. A relaxed head sits 20-24 degrees down
# with the eyes on the road (drive 7) - the down limit is never below 28; up stays 20 at least.
DOWN_LIMIT_RANGE = (28.0, 40.0)
UP_LIMIT_RANGE = (20.0, 35.0)
# Drive-7 update: the eyes. "Closed" sits just above your CLOSED eyes, not halfway to open.
EYE_CLOSE_RATIO_RANGE = (0.40, 0.65)  # x the open-eye baseline
EYE_REOPEN_GAP = 0.15  # open again only 0.15 x baseline above the closed line
FIXED_OBJECT_SHARE = 0.30  # an object in one place in 30 % of the frames is "fixed"
FIXED_OBJECT_PAD = 0.15  # its ignore zone is 15 % bigger on every side


# ---------------------------------------------------------------------------------------
# The steps
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    name: str
    seconds: float
    prompt: str
    skip_start_s: float = 1.0  # your reaction time: the first second is not measured
    skip_end_s: float = 0.0


STEPS = (
    Step("ready", 6, "Sit as you drive. Belt ON. Phone in its holder or pocket.", 6.0),
    Step("road", 20, "Look at the road ahead, as when driving. Blink normally."),
    Step("left_mirror", 5, "Look at the LEFT mirror and hold."),
    Step("road", 4, "Back to the road."),
    Step("centre_mirror", 5, "Look at the CENTRE mirror and hold."),
    Step("road", 4, "Back to the road."),
    Step("right_mirror", 5, "Look at the RIGHT mirror and hold."),
    Step("road", 4, "Back to the road."),
    Step("gauges", 5, "Look at the SPEEDOMETER and hold."),
    Step("road", 5, "Back to the road. Next: close your eyes at the beep, open at the next."),
    Step("eyes_closed", 4, "Close your eyes now.", 0.8, 0.3),
    Step("road", 5, "Eyes open, look at the road."),
    Step("eyes_closed", 4, "Close your eyes again.", 0.8, 0.3),
    Step("road", 5, "Eyes open, look at the road."),
    Step("belt_off", 10, "Parked only: take the seatbelt OFF and sit normally.", 2.0),
    Step("belt_on", 6, "Put the seatbelt back ON.", 3.0),
)
GLANCES = ("left_mirror", "centre_mirror", "right_mirror", "gauges")


def schedule(steps: Iterable[Step]) -> list[tuple[float, float, Step]]:
    """(start s, end s, step) for every step, one after the other."""
    out, t = [], 0.0
    for step in steps:
        out.append((t, t + step.seconds, step))
        t += step.seconds
    return out


# ---------------------------------------------------------------------------------------
# One frame's measurements
# ---------------------------------------------------------------------------------------


@dataclass
class CalRow:
    """Everything calibration needs from one frame - raw, before any decision."""

    t: float
    step: str
    face: bool = False
    yaw: float | None = None  # raw head pose, as the camera measured it
    pitch: float | None = None
    distance_cm: float | None = None
    face_width_px: float | None = None
    ear_left: float | None = None
    ear_right: float | None = None
    width_left: float | None = None
    width_right: float | None = None
    torso_brightness: float | None = None
    torso_contrast: float | None = None
    object_frame: bool = False  # the object model ran on this frame
    belt_seen: bool | None = None
    belt_score: float | None = None
    phones: list[Box] = field(default_factory=list)  # boxes as fractions of the frame
    cigarettes: list[Box] = field(default_factory=list)
    # Two-models update: which kinds the model of this frame judged ("phone" or
    # "cigarette+seatbelt"); empty in older recordings = every kind.
    kinds: str = ""
    # Driver-lock update (0.7.8): where the driver's face is - centre and width as fractions
    # of the picture. The "road" frames give the driver's seat (driver_lock.py).
    face_x: float | None = None
    face_y: float | None = None
    face_w: float | None = None


def judged(row: CalRow, kind: str) -> bool:
    """Did the object model of this row look for this kind at all?"""
    return row.object_frame and (not row.kinds or kind in row.kinds.split("+"))


def measure_frame(
    t: float,
    step: str,
    result: FaceResult,
    objects: ObjectResult | None,
    image: np.ndarray,
    intrinsics: CameraIntrinsics,
    settings: MonitorSettings,
) -> CalRow:
    """The raw numbers of one frame (no trackers, no smoothing: calibration wants them raw)."""
    row = CalRow(t, step, face=result.landmarks is not None)
    face = result.driver if result.landmarks is not None else None
    if result.landmarks is not None:
        m = measure_face(result.landmarks)
        row.ear_left, row.ear_right = m.ear_left, m.ear_right
        row.width_left, row.width_right = m.width_left, m.width_right
        pose = estimate_head_pose(result.landmarks.points, intrinsics)
        if pose is not None:
            row.yaw, row.pitch, row.distance_cm = pose.yaw_deg, pose.pitch_deg, pose.distance_cm
    if face is not None:
        row.face_width_px = face.width
        height, width = image.shape[:2]
        cx, cy = face.center
        row.face_x, row.face_y, row.face_w = cx / width, cy / height, face.width / width
    if objects is not None:
        row.object_frame = True
        row.kinds = "+".join(sorted(k.value for k in objects.kinds))
        width, height = objects.frame_size
        for d in objects.detections:
            box = (d.box[0] / width, d.box[1] / height, d.box[2] / width, d.box[3] / height)
            if d.kind == ObjectKind.PHONE:
                row.phones.append(box)
            elif d.kind == ObjectKind.CIGARETTE:
                row.cigarettes.append(box)
        if face is not None and ObjectKind.SEATBELT in objects.kinds:
            zones = settings.behaviours.zones
            torso = torso_zone(face, objects.frame_size, zones)
            row.torso_brightness, row.torso_contrast = zone_light(image, torso)
            belts = [
                d
                for d in objects.detections
                if d.kind == ObjectKind.SEATBELT and share_inside(d.box, torso) >= zones.min_inside
            ]
            row.belt_seen = bool(belts)
            row.belt_score = max((d.score for d in belts), default=None)
    return row


# ---------------------------------------------------------------------------------------
# Saving and reading the measurements
# ---------------------------------------------------------------------------------------

LIST_FIELDS = ("phones", "cigarettes")


def write_rows(path: Path, rows: list[CalRow]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = [f.name for f in dataclasses.fields(CalRow)]
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=names)
        writer.writeheader()
        for row in rows:
            cells = {}
            for name in names:
                value = getattr(row, name)
                if name in LIST_FIELDS:
                    cells[name] = json.dumps([[round(v, 4) for v in box] for box in value])
                elif value is None:
                    cells[name] = ""
                elif isinstance(value, float):
                    cells[name] = f"{value:.4f}"
                else:
                    cells[name] = value
            writer.writerow(cells)
    return path


def read_rows(path: Path) -> list[CalRow]:
    """The rows of a calibration CSV (from write_rows)."""
    types = {f.name: f.type for f in dataclasses.fields(CalRow)}
    rows = []
    with path.open(newline="") as file:
        for cells in csv.DictReader(file):
            values: dict[str, object] = {}
            for name, text in cells.items():
                kind = types.get(name, "")
                if name in LIST_FIELDS:
                    values[name] = [tuple(box) for box in json.loads(text or "[]")]
                elif text == "":
                    values[name] = None
                elif "bool" in kind:
                    values[name] = text == "True"
                elif "float" in kind:
                    values[name] = float(text)
                else:
                    values[name] = text
            values["face"] = bool(values.get("face"))
            values["kinds"] = values.get("kinds") or ""
            values["object_frame"] = bool(values.get("object_frame"))
            rows.append(CalRow(**values))
    return rows


# ---------------------------------------------------------------------------------------
# The analysis: pure functions from rows to numbers, verdicts and settings
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Verdict:
    part: str
    grade: str  # "PASS", "WARN" or "FAIL"
    text: str
    todo: str = ""  # what to do about a WARN or FAIL


@dataclass(frozen=True)
class EyeStats:
    mode: str
    open_median: float
    open_p10: float
    closed_median: float
    closed_p90: float
    open_p80: float  # drive-7 update: the open-eye value the car's baseline uses

    @property
    def gap(self) -> float:
        """How far apart open and closed are: > 0 means a threshold can separate them."""
        return self.open_p10 - self.closed_p90

    @property
    def separable(self) -> bool:
        drop = self.open_median - self.closed_median
        return self.gap > 0 and drop >= 0.25 * self.open_median


@dataclass
class Calibration:
    verdicts: list[Verdict]
    settings: MonitorSettings
    measured: dict[str, object]  # the numbers, for the report and the file's "about"


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _pct(values: list[float], p: float) -> float:
    return float(np.percentile(values, p))


def rows_of(rows: list[CalRow], *steps: str) -> list[CalRow]:
    return [r for r in rows if r.step in steps]


def ear_of(row: CalRow, mode: str) -> float | None:
    if row.ear_left is None or row.ear_right is None:
        return None
    m = FaceMeasurements(
        row.ear_right, row.ear_left, 0.0, row.width_right or 0.0, row.width_left or 0.0
    )
    return m.ear_for(mode)


def analyse(rows: list[CalRow], base: MonitorSettings | None = None) -> Calibration:
    """All the measurements -> verdicts, measured numbers and the new settings."""
    base = base or MonitorSettings()
    verdicts: list[Verdict] = []
    measured: dict[str, object] = {}
    attention, eyes, behaviours = base.attention, base.eyes, base.behaviours

    # --- the face ---------------------------------------------------------------------
    road = rows_of(rows, "road")
    found = sum(r.face for r in road) / len(road) if road else 0.0
    width = _median([r.face_width_px for r in road if r.face_width_px])
    distance = _median([r.distance_cm for r in road if r.distance_cm])
    measured.update(face_found=round(found, 3), face_width_px=width, distance_cm=distance)
    if found < 0.6 or width is None:
        verdicts.append(
            Verdict(
                "Face",
                "FAIL",
                f"landmarks on only {found:.0%} of the road frames",
                "point the camera at your face; more light; then run again",
            )
        )
        return Calibration(verdicts, base, measured)
    size_ok = width >= 90
    verdicts.append(
        Verdict(
            "Face",
            "PASS" if size_ok and found >= 0.9 else "WARN",
            f"found on {found:.0%} of road frames, {width:.0f} px wide, "
            f"{distance or 0:.0f} cm away",
            ""
            if size_ok
            else "the face is small in the picture: move the camera closer (40-60 cm)",
        )
    )

    # --- the driver's seat (driver-lock update) --------------------------------------
    seat = seat_of(road, base.seat)
    if seat is None:
        verdicts.append(
            Verdict(
                "Seat",
                "WARN",
                "this recording has no face position (made before 0.7.8): the seat is "
                "learned in the first 20 s of every drive instead",
                "run the calibration again (not --from) to measure the driver's seat",
            )
        )
    else:
        on_side = DriverLock(seat).on_driver_side(seat.center_x or 0.0)
        measured["seat"] = {
            "x": seat.center_x,
            "y": seat.center_y,
            "width": seat.face_width,
        }
        verdicts.append(
            Verdict(
                "Seat",
                "PASS" if on_side else "WARN",
                f"driver's face at x {seat.center_x:.2f}, y {seat.center_y:.2f} of the "
                f"picture, {seat.face_width:.3f} wide (driver side: {seat.driver_side})",
                ""
                if on_side
                else "your face is not on the driver's side of the picture: if you drive a "
                'right-hand-drive car, set "driver_side": "left" in the seat section',
            )
        )
        base = dataclasses.replace(base, seat=seat)

    # --- the road and the glances --------------------------------------------------------
    yaws = [r.yaw for r in road if r.yaw is not None]
    pitches = [r.pitch for r in road if r.pitch is not None]
    neutral_yaw, neutral_pitch = statistics.median(yaws), statistics.median(pitches)
    spread = statistics.pstdev(yaws) if len(yaws) > 1 else 0.0
    measured.update(neutral_yaw=round(neutral_yaw, 1), neutral_pitch=round(neutral_pitch, 1))
    verdicts.append(
        Verdict(
            "Road",
            "PASS" if spread < 4 else "WARN",
            f"neutral pose yaw {neutral_yaw:+.1f}, pitch {neutral_pitch:+.1f} degrees "
            f"(head steady within {spread:.1f})",
            "" if spread < 4 else "keep looking at the road during the road steps, then run again",
        )
    )
    glances: dict[str, tuple[float, float]] = {}
    for name in GLANCES:
        part = [r for r in rows_of(rows, name) if r.yaw is not None and r.pitch is not None]
        if len(part) < 10:
            continue
        glances[name] = (
            statistics.median(r.yaw for r in part) - neutral_yaw,
            statistics.median(r.pitch for r in part) - neutral_pitch,
        )
    measured["glances"] = {k: [round(v[0], 1), round(v[1], 1)] for k, v in glances.items()}
    # Accuracy update: by the SIGN of the yaw, not by the step's name - yaw + is always the
    # driver's left (head_pose.py), whichever mirror you looked at.
    widest_left = max((y for y, _ in glances.values() if y > 0), default=0.0)
    widest_right = max((-y for y, _ in glances.values() if y < 0), default=0.0)
    lowest = max((p for _, p in glances.values()), default=0.0)  # + = down
    highest = max((-p for _, p in glances.values()), default=0.0)
    left_limit = _clamp(widest_left + MARGIN_DEG, *SIDE_LIMIT_RANGE)
    right_limit = _clamp(widest_right + MARGIN_DEG, *SIDE_LIMIT_RANGE)
    yaw_limit = _clamp(max(widest_left, widest_right) + MARGIN_DEG, *YAW_LIMIT_RANGE)
    down_limit = _clamp(lowest + MARGIN_DEG, *DOWN_LIMIT_RANGE)
    up_limit = _clamp(highest + MARGIN_DEG, *UP_LIMIT_RANGE)
    attention = dataclasses.replace(
        attention,
        start_neutral_yaw_deg=round(neutral_yaw, 1),
        start_neutral_pitch_deg=round(neutral_pitch, 1),
        yaw_limit_deg=round(yaw_limit, 1),  # both sides in one: for older programs
        yaw_left_limit_deg=round(left_limit, 1),
        yaw_right_limit_deg=round(right_limit, 1),
        pitch_down_limit_deg=round(down_limit, 1),
        pitch_up_limit_deg=round(up_limit, 1),
    )
    text = ", ".join(f"{k.replace('_', ' ')} {y:+.0f}/{p:+.0f}" for k, (y, p) in glances.items())
    tiny = [k for k, (y, p) in glances.items() if max(abs(y), abs(p)) < 5]
    verdicts.append(
        Verdict(
            "Glances",
            "PASS" if len(glances) == len(GLANCES) and not tiny else "WARN",
            f"yaw/pitch {text or 'none measured'} -> limits left {left_limit:.0f}, "
            f"right {right_limit:.0f}, down {down_limit:.0f}, up {up_limit:.0f} degrees",
            ""
            if not tiny
            else f"hardly any head movement for {', '.join(tiny)}: move your head, "
            "not only your eyes",
        )
    )

    # --- the eyes ----------------------------------------------------------------------
    closed_rows = rows_of(rows, "eyes_closed")
    stats = []
    for mode in ("both", "wider", "left", "right"):
        open_ears = [e for r in road if (e := ear_of(r, mode)) is not None]
        closed_ears = [e for r in closed_rows if (e := ear_of(r, mode)) is not None]
        if len(open_ears) >= 30 and len(closed_ears) >= 15:
            stats.append(
                EyeStats(
                    mode,
                    statistics.median(open_ears),
                    _pct(open_ears, 10),
                    statistics.median(closed_ears),
                    _pct(closed_ears, 90),
                    _pct(open_ears, 80),
                )
            )
    measured["eyes"] = {
        s.mode: {
            "open": round(s.open_median, 3),
            "open_p10": round(s.open_p10, 3),
            "closed": round(s.closed_median, 3),
            "closed_p90": round(s.closed_p90, 3),
            "open_p80": round(s.open_p80, 3),
        }
        for s in stats
    }
    if not stats:
        verdicts.append(
            Verdict(
                "Eyes",
                "FAIL",
                "too few frames with landmarks while eyes closed",
                "run again; keep your face to the camera",
            )
        )
    else:
        best = max(stats, key=lambda s: s.gap / s.open_median)
        if best.separable:
            # Drive-7 update (0.7.7). Up to 0.7.6: halfway between open and closed, as a share
            # of the open MEDIAN - your tilt calibration gave 0.805. But in the car the open
            # baseline is the 80th percentile, and higher when driving (0.29 against 0.245
            # parked), so "closed" became EAR 0.23: 12 false eye alarms in drive 7, every
            # one with open eyes. Now: just above your closed eyes (their 90th percentile),
            # as a share of the open 80th percentile - what the car compares with - at most
            # 0.65. Open again 0.15 higher (it was 0.903: one low frame kept "closed" going).
            # Replayed: drive 7 -> 0 eye alarms; your eyes-closed steps -> both still found.
            close_ratio = _clamp(best.closed_p90 / best.open_p80, *EYE_CLOSE_RATIO_RANGE)
            open_ratio = round(close_ratio + EYE_REOPEN_GAP, 3)
            eyes = dataclasses.replace(
                eyes,
                eye_mode=best.mode,
                close_ratio=round(close_ratio, 3),
                open_ratio=round(open_ratio, 3),
                default_open_ear=round(best.open_median, 3),
            )
            verdicts.append(
                Verdict(
                    "Eyes",
                    "PASS",
                    f"open {best.open_median:.3f}, closed {best.closed_median:.3f} with eye mode "
                    f"'{best.mode}' -> closed below {close_ratio:.2f} x open",
                )
            )
        else:
            verdicts.append(
                Verdict(
                    "Eyes",
                    "FAIL",
                    f"closing your eyes hardly changes the EAR: open {best.open_median:.3f}, "
                    f"closed {best.closed_median:.3f} (best eye mode '{best.mode}')",
                    "the camera cannot see your eyelids from here: mount it lower and in front "
                    "of you (steering column or dashboard, 40-60 cm), add the IR light at night; "
                    "until then microsleep and sleep detection are NOT reliable",
                )
            )

    # --- the seatbelt ------------------------------------------------------------------
    on_rows = [
        r
        for r in rows
        if r.object_frame and r.belt_seen is not None and r.step not in ("ready", "belt_off")
    ]
    off_rows = [
        r for r in rows if r.object_frame and r.belt_seen is not None and r.step == "belt_off"
    ]
    if not on_rows:
        verdicts.append(
            Verdict(
                "Seatbelt",
                "WARN",
                "no object frames with a face - not checked",
                "run with the object model (not --no-objects)",
            )
        )
    else:
        seen_on = sum(r.belt_seen for r in on_rows) / len(on_rows)
        light = _median([r.torso_brightness for r in on_rows if r.torso_brightness is not None])
        contrast = _median([r.torso_contrast for r in on_rows if r.torso_contrast is not None])
        seen_off = sum(r.belt_seen for r in off_rows) / len(off_rows) if off_rows else None
        measured.update(
            belt_seen_on=round(seen_on, 3),
            chest_brightness=light,
            chest_contrast=contrast,
            belt_seen_off=None if seen_off is None else round(seen_off, 3),
        )
        dark = light is not None and (
            light < behaviours.belt_min_brightness or (contrast or 0) < behaviours.belt_min_contrast
        )
        off_text = "" if seen_off is None else f", belt off: seen {seen_off:.0%}"
        if dark:
            grade, todo = (
                "FAIL",
                (
                    "too dark to see a belt: the DMS will now say 'can't tell' instead of "
                    "'no belt' - fit the 850 nm IR light to check belts at night"
                ),
            )
        elif seen_on < 0.8 or (seen_off is not None and seen_off > 0.3):
            grade, todo = (
                "WARN",
                (
                    "the OBJECT model is unsure on these clothes / in this light - in the "
                    "car your belt checker decides (python -m dms.belt_train); only without "
                    "one does this matter"
                ),
            )
        else:
            grade, todo = "PASS", ""
        verdicts.append(
            Verdict(
                "Seatbelt",
                grade,
                f"belt on: seen {seen_on:.0%}{off_text}; chest brightness {light or 0:.0f}, "
                f"contrast {contrast or 0:.0f}",
                todo,
            )
        )

    # --- objects that do not move -------------------------------------------------------------
    zones: list[IgnoreZone] = []
    for kind, attr in (("phone", "phones"), ("cigarette", "cigarettes")):
        # Only the frames whose model looked for this kind (two models take turns)
        object_rows = [r for r in rows if judged(r, kind) and r.step != "ready"]
        for box, share in fixed_objects([getattr(r, attr) for r in object_rows]):
            zones.append(IgnoreZone(kind, padded(box)))
            measured.setdefault("fixed_objects", []).append(
                {"kind": kind, "box": [round(v, 3) for v in box], "share": round(share, 2)}
            )
    behaviours = dataclasses.replace(behaviours, ignore=tuple(zones))
    if zones:
        names = ", ".join(f"{z.kind} at x {z.box[0]:.2f}-{z.box[2]:.2f}" for z in zones)
        verdicts.append(Verdict("Fixed objects", "PASS", f"ignored from now on: {names}"))
    else:
        verdicts.append(Verdict("Fixed objects", "PASS", "none: nothing to ignore"))

    settings = dataclasses.replace(base, attention=attention, eyes=eyes, behaviours=behaviours)
    return Calibration(verdicts, settings, measured)


def seat_of(road: list[CalRow], base: SeatSettings) -> SeatSettings | None:
    """The driver's seat from the road frames: the median face centre and width. None for a
    recording made before 0.7.8 (no face columns) or with too few faces."""
    found = [r for r in road if r.face_x is not None and r.face_y is not None and r.face_w]
    if len(found) < MIN_SEAT_FRAMES:
        return None
    return dataclasses.replace(
        base,
        center_x=round(statistics.median(r.face_x for r in found), 4),  # type: ignore[misc]
        center_y=round(statistics.median(r.face_y for r in found), 4),  # type: ignore[misc]
        face_width=round(statistics.median(r.face_w for r in found), 4),  # type: ignore[misc]
    )


def fixed_objects(frames: list[list[Box]]) -> list[tuple[Box, float]]:
    """Boxes found at (about) the same place in at least FIXED_OBJECT_SHARE of the frames.

    Each frame is a list of boxes. A box joins a group if it overlaps the group's first box
    by half (intersection over union 0.5); a group seen in enough frames is a fixed object.
    """
    if not frames:
        return []
    groups: list[tuple[Box, set[int]]] = []
    for n, boxes in enumerate(frames):
        for box in boxes:
            for anchor, seen in groups:
                if iou(anchor, box) >= 0.5:
                    seen.add(n)
                    break
            else:
                groups.append((box, {n}))
    return [
        (box, len(seen) / len(frames))
        for box, seen in groups
        if len(seen) / len(frames) >= FIXED_OBJECT_SHARE
    ]


def iou(a: Box, b: Box) -> float:
    """Intersection over union: 1 = the same box, 0 = no overlap."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def padded(box: Box) -> Box:
    w, h = box[2] - box[0], box[3] - box[1]
    p = FIXED_OBJECT_PAD
    return (
        max(0.0, box[0] - p * w),
        max(0.0, box[1] - p * h),
        min(1.0, box[2] + p * w),
        min(1.0, box[3] + p * h),
    )


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def format_report(cal: Calibration, written: Path | None) -> str:
    lines = [""]
    for v in cal.verdicts:
        lines.append(f"{v.part:<{LABEL_WIDTH}} : {v.grade} - {v.text}")
        if v.todo:
            lines.append(f"{'':<{LABEL_WIDTH}}   -> {v.todo}")
    fails = sum(v.grade == "FAIL" for v in cal.verdicts)
    warns = sum(v.grade == "WARN" for v in cal.verdicts)
    where = f"written to {written}" if written else "not written (--dry-run)"
    lines.append(f"{'Settings':<{LABEL_WIDTH}} : {where}")
    lines.append(
        f"{'Result':<{LABEL_WIDTH}} : {fails} FAIL, {warns} WARN - "
        + ("read the -> lines above" if fails or warns else "all good")
    )
    return "\n".join(lines)


def save(cal: Calibration, path: Path, source: Path | None) -> Path:
    about = {
        "made_by": "dms.calibrate",
        "date": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M"),
        "recording": str(source) if source else None,
        "verdicts": [f"{v.part}: {v.grade} - {v.text}" for v in cal.verdicts],
        "measured": _jsonable(cal.measured),
    }
    return save_settings(path, cal.settings, about)


def _jsonable(value: object) -> object:
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, float):
        return round(value, 3)
    return value


# ---------------------------------------------------------------------------------------
# The live run
# ---------------------------------------------------------------------------------------


def make_cue(audio: str) -> Callable[[], None]:
    """A short beep at each step change (essential for 'open your eyes')."""
    if audio == "none":
        return lambda: None
    from dms.audio_output import CommandOutput, find_player

    player = find_player() if audio == "auto" else audio
    if player is None:
        print("No sound player found - the prompts are only printed", file=sys.stderr)
        return lambda: None
    output = CommandOutput(player)
    clip = Clip(
        "calibration_beep",
        built_in_tone(Severity.WARNING),
        Severity.WARNING,
        Condition.FACE_LOST,
        "tone",
    )

    def cue() -> None:
        try:
            output.play(clip)
        except Exception as error:  # a missing beep must never stop the calibration
            print(f"(no beep: {error})", file=sys.stderr)

    return cue


def run_live(args: argparse.Namespace) -> list[CalRow]:
    """Show the prompts, run the camera and the models, and measure every frame."""
    from dms import driver_monitor as dm
    from dms.camera import CameraSettings, open_camera
    from dms.camera_benchmark import run_benchmark

    monitor_args = dm.build_parser().parse_args(
        (["--simulated"] if args.simulated else [])
        + ["--object-every", str(args.object_every)]
        + (["--no-objects"] if args.no_objects else [])
        + (["--phone-model", args.phone_model] if args.phone_model else [])
    )
    camera_settings = CameraSettings(fps=monitor_args.fps)
    intrinsics = CameraIntrinsics.from_lens(camera_settings.width, camera_settings.height)
    settings = MonitorSettings()
    plan = schedule(STEPS)
    total = plan[-1][1]
    cue = make_cue(args.audio)
    rows: list[CalRow] = []
    t0: list[float] = []
    shown = [-1]
    preview = None
    if args.preview is not None:
        from dms.preview import PreviewServer, PreviewSettings

        preview = PreviewServer(PreviewSettings(port=args.preview))
    preview_context: contextlib.AbstractContextManager[object] = (
        preview if preview is not None else contextlib.nullcontext()
    )

    with (
        dm.open_models(monitor_args) as (analyzer, detector),
        preview_context,
        open_camera(camera_settings, fake=args.simulated) as camera,
    ):
        if preview is not None:
            print(f"Preview: {'  or  '.join(preview.addresses())}  (open it on your phone first)")
            if args.wait_for_phone and not args.simulated:
                input("Open the page on your phone, then press Enter here to start... ")
        print(f"Calibration: {total:.0f} s, {len(plan)} steps. Parked! Follow the prompts.")

        def process(frame: Frame) -> None:
            if not t0:
                t0.append(frame.timestamp_ns)
            t = (frame.timestamp_ns - t0[0]) / 1e9
            n = next((i for i, (a, b, _) in enumerate(plan) if a <= t < b), len(plan) - 1)
            start, end, step = plan[n]
            if n != shown[0]:
                shown[0] = n
                cue()
                print(f"\n  [{t:5.1f} s] {step.prompt}  ({step.seconds:g} s)")
            result = analyzer.analyze(frame.image)
            objects = None
            if detector is not None and frame.index % args.object_every == 0:
                objects = detector.detect(frame.image)
            measuring = start + step.skip_start_s <= t < end - step.skip_end_s
            name = step.name if measuring else "between"
            row = measure_frame(t, name, result, objects, frame.image, intrinsics, settings)
            rows.append(row)
            if preview is not None and preview.wants_frame():  # only while the phone watches
                from dms.preview import calibration_info

                info = calibration_info(row, result, objects, step, end - t, n + 1, len(plan))
                preview.publish(frame.image, info)

        run_benchmark(camera, total, on_frame=process, progress=lambda _line: None)
    cue()
    print("\n  Done - thank you. You can drive normally again.")
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Calibrate the DMS in your car (parked).")
    parser.add_argument(
        "--from",
        dest="source",
        type=Path,
        default=None,
        help="analyse a saved calibration CSV instead of running the camera",
    )
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_PATH, help=f"settings file to write ({DEFAULT_PATH})"
    )
    parser.add_argument("--dry-run", action="store_true", help="report only, write no settings")
    parser.add_argument(
        "--audio", default="auto", help="beeps: auto, paplay, pw-play, aplay, or none"
    )
    parser.add_argument(
        "--object-every",
        type=int,
        default=2,
        help="run the object model on every Nth frame (2, as in the car)",
    )
    parser.add_argument("--no-objects", action="store_true", help="face models only")
    parser.add_argument(
        "--phone-model",
        default=None,
        help="as in driver_monitor: the COCO model for phones (default: models/yolov8s.hef "
        "if it exists), or none",
    )
    parser.add_argument("--simulated", action="store_true", help="FakeCamera + scripted driver")
    parser.add_argument(
        "--preview",
        type=int,
        nargs="?",
        const=8080,
        default=None,
        metavar="PORT",
        help="show the steps and the camera live on your phone (port 8080)",
    )
    parser.add_argument(
        "--no-wait",
        dest="wait_for_phone",
        action="store_false",
        help="with --preview: start at once, do not wait for Enter",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.object_every < 1:
        build_parser().error("--object-every must be at least 1")
    from dms.camera import CameraError
    from dms.inference import ModelError
    from dms.preview import PreviewError

    source = args.source
    try:
        if source is not None:
            rows = read_rows(source)
        else:
            rows = run_live(args)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            source = write_rows(Path(f"recordings/calibration_{stamp}.csv"), rows)
            print(f"Measurements saved: {source}")
    except (CameraError, ModelError, OSError, ValueError, PreviewError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    cal = analyse(rows)
    written = None if args.dry_run else save(cal, args.out, source)
    print(format_report(cal, written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
