"""Record the driver's signals frame by frame, save them as CSV and draw them as a chart.

Stage 5 adds the alerts to the chart: a small triangle on a condition's row each time the
event engine alerted the driver for it. Stage 6 adds the vehicle: two CSV columns (speed and
vehicle status) and a fifth strip with the speed, the rules' minimum speeds, and grey /
orange shading while the car was off / the speed was unknown.

Thresholds such as "eyes closed below 0.50 x baseline" are only starting values. The
professional way to tune them is to RECORD the raw signals, look at them next to what really
happened, and only then change a number. This module records one row per frame, writes a
CSV file (opens in any spreadsheet) and draws a PNG chart with OpenCV - no plotting library
needed on the Pi.

Accuracy update: four more columns after those - the motion gate's decision, the speed the
event engine got after it, the belt memory and "turned out of view".

Belt update: one more at the very end - belt_score, the belt checker's probability of a belt
(empty without a checker). belt_seen then holds the checker's decision, not the model's.

Calibration update: eleven more columns at the end - the RAW values before any decision
(the head angles as the camera measured them, each eye's EAR and width, the light on the
chest, what the object model saw this frame). dms.drive_replay feeds them through the
trackers again with other settings: change a number, replay the same drive.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO

import cv2
import numpy as np

from dms.driver_state import Condition, DriverState, MonitorSettings
from dms.event_engine import Alert
from dms.event_rules import Severity
from dms.motion import MotionStep
from dms.safe_files import write_image_safely, write_safely
from dms.vehicle import UNKNOWN, VehicleSample, VehicleStatus


@dataclass(frozen=True)
class SignalRow:
    """One frame, as plain numbers (None = not measured)."""

    t: float
    face: bool
    ear: float | None
    close_below: float
    open_above: float
    eyes_closed: bool
    perclos: float | None
    mar: float | None
    yaw: float | None
    pitch: float | None
    roll: float | None
    distance_cm: float | None
    phone: float | None  # Stage 4: share of each behaviour's window with evidence
    cigarette: float | None
    belt_missing: float | None
    objects: int  # objects detected in the latest object frame
    conditions: str  # active conditions joined with "+", empty when none
    # Stage 6: the vehicle. Defaults, so code that makes a row without them still works.
    speed_kmh: float | None = None  # what the event engine got (None = unknown)
    vehicle: str = ""  # the VehicleStatus: LIVE, CAR_OFF, LOST, CONNECTING or NONE
    # Calibration update: the raw values, for dms.drive_replay. Defaults, as above.
    raw_yaw: float | None = None  # head pose as the camera measured it (not relative)
    raw_pitch: float | None = None
    ear_left: float | None = None  # each eye's EAR this frame (before smoothing)
    ear_right: float | None = None
    eye_width_left: float | None = None  # pixels, corner to corner
    eye_width_right: float | None = None
    torso_brightness: float | None = None  # mean grey level in the torso zone, 0 to 255
    torso_contrast: float | None = None
    belt_seen: bool | None = None  # the model found the belt (before the light check)
    phone_seen: bool | None = None  # a phone / cigarette counted for the driver
    cig_seen: bool | None = None
    # Accuracy update: what the motion gate decided, and the speed the event engine got
    motion: str = ""  # MOVING, PARKED, UNKNOWN, STARTING, OFF or NO_SOURCE (motion.py)
    alert_speed_kmh: float | None = None  # after the gate: 0 = no alerts (parked / quiet)
    belt_worn: bool | None = None  # the belt memory (behaviours.py)
    out_of_view: bool | None = None  # the face is lost because the head turned away
    belt_score: float | None = None  # belt update: the belt checker's probability, 0 to 1
    # Driver-lock update (0.7.8): where the driver's face is (fractions of the picture: centre
    # x, y and width), how many faces the camera saw, and why this face is the driver.
    face_x: float | None = None
    face_y: float | None = None
    face_w: float | None = None
    faces: int | None = None
    pick: str = ""
    # Update 0.7.8: the resting posture ("head back", "chin down" or empty) and the eye
    # model's P(closed) of each eye (empty without the model)
    resting: str = ""
    eye_closed_right: float | None = None
    eye_closed_left: float | None = None
    # Update 0.7.9: the conditions whose evidence was FRESH (seen just now) - what the event
    # engine's smoking reminders waited for. Recorded so event_replay can give the engine
    # exactly what the car's engine got (before, it let every reminder through).
    # "*" = not known (every condition counted as fresh), "" = none, "SMOKING" = smoking.
    fresh: str = "*"
    # Cigarette check update: the cigarette model's sighting BEFORE the check (cig_seen is
    # after it), and the check's P(a real cigarette) - empty without the check
    cig_raw: bool | None = None
    cig_check: float | None = None


def row_from_state(
    state: DriverState, vehicle: VehicleSample = UNKNOWN, motion: MotionStep | None = None
) -> SignalRow:
    e, a, b, m = state.eyes, state.attention, state.behaviour, state.measurements
    return SignalRow(
        t=round(state.t, 3),
        face=a.face_visible,
        ear=e.ear if e.measurable else None,
        close_below=e.close_below,
        open_above=e.open_above,
        eyes_closed=e.closed,
        perclos=e.perclos,
        mar=state.yawn.mar,
        yaw=a.yaw_deg,
        pitch=a.pitch_deg,
        roll=a.roll_deg,
        distance_cm=a.pose.distance_cm if a.pose is not None else None,
        phone=b.phone.fraction,
        cigarette=b.cigarette.fraction,
        belt_missing=b.no_seatbelt.fraction,
        objects=len(b.objects),
        conditions="+".join(sorted(state.conditions)),
        speed_kmh=vehicle.engine_speed_kmh,
        vehicle=vehicle.status.value,
        raw_yaw=a.pose.yaw_deg if a.pose is not None else None,
        raw_pitch=a.pose.pitch_deg if a.pose is not None else None,
        ear_left=m.ear_left if m is not None else None,
        ear_right=m.ear_right if m is not None else None,
        eye_width_left=m.width_left if m is not None else None,
        eye_width_right=m.width_right if m is not None else None,
        torso_brightness=b.torso_brightness,
        torso_contrast=b.torso_contrast,
        belt_seen=b.belt_seen,
        phone_seen=b.phone.evidence,
        cig_seen=b.cigarette.evidence,
        motion=motion.motion.value if motion is not None else "",
        alert_speed_kmh=motion.engine_speed_kmh if motion is not None else None,
        belt_worn=b.belt_worn if b.no_seatbelt.available else None,
        out_of_view=a.out_of_view,
        belt_score=b.belt_score,
        face_x=state.face_x,
        face_y=state.face_y,
        face_w=state.face_w,
        faces=state.faces,
        pick=state.pick,
        resting=a.resting,
        eye_closed_right=state.eye_closed_right,
        eye_closed_left=state.eye_closed_left,
        fresh="*" if state.fresh is None else "+".join(sorted(state.fresh)),
        cig_raw=b.cigarette_raw,
        cig_check=None if b.cigarette_check is None else round(b.cigarette_check, 3),
    )


class SignalLog:
    """Collects one SignalRow per frame in memory (30 fps x 10 min = 18,000 small rows)."""

    def __init__(self) -> None:
        self.rows: list[SignalRow] = []

    def record(
        self, state: DriverState, vehicle: VehicleSample = UNKNOWN, motion: MotionStep | None = None
    ) -> None:
        self.rows.append(row_from_state(state, vehicle, motion))

    def write_csv(self, path: Path) -> None:
        """The whole CSV - power-cut safe (safe_files.py): the live copy stays until the
        complete new one replaces it."""
        names = list(SignalRow.__dataclass_fields__)

        def write(file: IO[str]) -> None:
            writer = csv.DictWriter(file, fieldnames=names)
            writer.writeheader()
            for row in self.rows:
                writer.writerow({k: _cell(v) for k, v in asdict(row).items()})

        write_safely(path, write, newline="")  # newline="": the csv module handles it

    def draw_chart(
        self, path: Path, settings: MonitorSettings, alerts: Sequence[Alert] = ()
    ) -> bool:
        """Draw the chart as a PNG. Returns False if there was nothing to draw or saving failed."""
        if len(self.rows) < 2:
            return False
        return write_image_safely(path, render_chart(self.rows, settings, alerts))


def _cell(value: object) -> object:
    """CSV text for one value: empty for None, 4 decimals for floats."""
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return value


# ---------------------------------------------------------------------------------------
# The chart: four strips of signals and one row of bars per condition, over the same time
# ---------------------------------------------------------------------------------------

FONT = cv2.FONT_HERSHEY_SIMPLEX
WIDTH, LEFT, RIGHT = 1400, 160, 20  # LEFT leaves room for the labels
STRIP_HEIGHT, GAP, BAR_HEIGHT = 170, 30, 22
WHITE, FRAME_GREY, TEXT = (255, 255, 255), (170, 170, 170), (40, 40, 40)
BLUE, RED, GREY = (200, 110, 30), (40, 40, 220), (150, 150, 150)
ORANGE, PURPLE = (0, 140, 255), (160, 60, 140)
OFF_GREY, LOST_ORANGE = (215, 215, 215), (170, 215, 255)  # Stage 6: car off / speed unknown
STRIPS = 5
SPEED_LINES = (10, 20, 25, 50)  # the rules' minimum speeds (event_rules.py), as thin lines
MAX_CHART_KMH = 100.0  # the strip grows if the car was faster
# Stage 5: alert triangles, coloured by severity (yellow, orange, black)
ALERT_COLORS = {
    Severity.WARNING: (0, 220, 255),
    Severity.URGENT: (0, 120, 255),
    Severity.CRITICAL: (0, 0, 0),
}


@dataclass(frozen=True)
class Strip:
    """One chart area: a box starting `top` pixels down, showing values from low to high."""

    top: int
    low: float
    high: float

    def y(self, values: np.ndarray) -> np.ndarray:
        """Pixel row of each value: high at the top of the box, low at the bottom."""
        clipped = np.clip(values, self.low, self.high)
        share = (clipped - self.low) / (self.high - self.low)
        return self.top + STRIP_HEIGHT - share * STRIP_HEIGHT


def render_chart(
    rows: list[SignalRow], settings: MonitorSettings, alerts: Sequence[Alert] = ()
) -> np.ndarray:
    conditions = list(Condition)
    height = STRIPS * (STRIP_HEIGHT + GAP) + BAR_HEIGHT * len(conditions) + 3 * GAP
    image = np.full((height, WIDTH, 3), WHITE, dtype=np.uint8)
    t = np.array([r.t for r in rows])
    span = max(t[-1] - t[0], 1e-3)
    x = LEFT + (t - t[0]) / span * (WIDTH - LEFT - RIGHT)  # the pixel column of every row
    a, yawn, n = settings.attention, settings.yawn, len(rows)

    ear = _strip(image, 0, "EAR (blue) - closed below (red) / open above (grey)", 0.0, 0.4)
    _line(image, x, ear.y(_column(rows, "close_below")), RED)
    _line(image, x, ear.y(_column(rows, "open_above")), GREY)
    _line(image, x, ear.y(_column(rows, "ear")), BLUE, 2)

    mar = _strip(image, 1, f"MAR (blue) - yawn above {yawn.open_mar:g} (red)", 0.0, 1.0)
    _line(image, x, mar.y(np.full(n, yawn.open_mar)), RED)
    _line(image, x, mar.y(_column(rows, "mar")), BLUE, 2)

    limit = max(a.left_limit, a.right_limit, a.pitch_down_limit_deg) + 30
    title = "yaw (orange) and pitch (purple), degrees from neutral - limits as thin lines"
    pose = _strip(image, 2, title, -limit, limit)
    for value, color in (
        (a.left_limit, ORANGE),  # + = the driver's left (each side its own limit)
        (-a.right_limit, ORANGE),
        (a.pitch_down_limit_deg, PURPLE),
        (-a.pitch_up_limit_deg, PURPLE),
    ):
        _line(image, x, pose.y(np.full(n, value)), color)
    _line(image, x, pose.y(_column(rows, "yaw")), ORANGE, 2)
    _line(image, x, pose.y(_column(rows, "pitch")), PURPLE, 2)

    # Stage 4: each behaviour's share of its window, with its switch-on level as a thin line.
    b = settings.behaviours
    title = "objects: phone (orange), cigarette (purple), belt missing (blue) - on-levels thin"
    share = _strip(image, 3, title, 0.0, 1.0)
    for column, rule, color in (
        ("phone", b.phone, ORANGE),
        ("cigarette", b.cigarette, PURPLE),
        ("belt_missing", b.no_seatbelt, BLUE),
    ):
        _line(image, x, share.y(np.full(n, rule.on_fraction)), color)
        _line(image, x, share.y(_column(rows, column)), color, 2)

    # Stage 6: the speed the engine got, with shading where the car was off or speed lost.
    title = "speed km/h (blue), rule minimums 10/20/25/50 thin - grey: car off, orange: unknown"
    speeds = _column(rows, "speed_kmh")
    known = speeds[~np.isnan(speeds)]  # ~ = not: the speeds that are numbers
    top_speed = max(MAX_CHART_KMH, float(known.max()) if known.size else 0.0)
    speed = _strip(image, 4, title, 0.0, top_speed)
    columns = x.astype(int)
    unknown = (VehicleStatus.LOST.value, VehicleStatus.CONNECTING.value)
    for shade, color in (((VehicleStatus.CAR_OFF.value,), OFF_GREY), (unknown, LOST_ORANGE)):
        shaded = np.array([r.vehicle in shade for r in rows])
        for i in np.flatnonzero(shaded[:-1]):
            right = max(columns[i + 1], columns[i] + 1)
            cv2.rectangle(
                image, (columns[i], speed.top + 1), (right, speed.top + STRIP_HEIGHT - 1), color, -1
            )
    for kmh in SPEED_LINES:
        _line(image, x, speed.y(np.full(n, float(kmh))), GREY)
    _line(image, x, speed.y(speeds), BLUE, 2)

    # One row per condition, red where it was active.
    top = STRIPS * (STRIP_HEIGHT + GAP) + GAP
    for number, condition in enumerate(conditions):
        y = top + BAR_HEIGHT * number
        cv2.putText(image, condition.value, (8, y + 15), FONT, 0.4, TEXT, 1)
        active = np.array([condition.value in r.conditions.split("+") for r in rows])
        for i in np.flatnonzero(active[:-1]):  # from this row's column to the next one's
            right = max(columns[i + 1], columns[i] + 1)
            cv2.rectangle(image, (columns[i], y + 2), (right, y + 18), RED, -1)

    # Stage 5: a triangle for every alert, on its condition's row, at its time.
    for alert in alerts:
        if not t[0] <= alert.t <= t[-1]:
            continue
        ax = round(LEFT + (alert.t - t[0]) / span * (WIDTH - LEFT - RIGHT))
        y = top + BAR_HEIGHT * conditions.index(alert.condition)
        triangle = np.array([[ax - 6, y + 20], [ax + 6, y + 20], [ax, y + 4]], dtype=np.int32)
        cv2.fillPoly(image, [triangle], ALERT_COLORS.get(alert.severity, TEXT))
        cv2.polylines(image, [triangle], True, TEXT, 1)
    legend = "red = condition active; triangles = alerts: warning yellow, urgent orange, critical"
    legend_y = top + BAR_HEIGHT * len(conditions) + 16
    cv2.putText(image, legend + " black", (LEFT, legend_y), FONT, 0.45, TEXT, 1)
    cv2.putText(image, f"{t[0]:.0f} s", (LEFT, height - 8), FONT, 0.45, TEXT, 1)
    cv2.putText(image, f"{t[-1]:.0f} s", (WIDTH - 70, height - 8), FONT, 0.45, TEXT, 1)
    return image


def _strip(image: np.ndarray, index: int, title: str, low: float, high: float) -> Strip:
    """Draw the empty box, its title and its two scale numbers; return its Strip."""
    strip = Strip(GAP + index * (STRIP_HEIGHT + GAP), low, high)
    bottom = strip.top + STRIP_HEIGHT
    cv2.rectangle(image, (LEFT, strip.top), (WIDTH - RIGHT, bottom), FRAME_GREY, 1)
    cv2.putText(image, title, (LEFT, strip.top - 8), FONT, 0.5, TEXT, 1)
    cv2.putText(image, f"{high:g}", (8, strip.top + 5), FONT, 0.45, TEXT, 1)
    cv2.putText(image, f"{low:g}", (8, bottom + 5), FONT, 0.45, TEXT, 1)
    return strip


def _column(rows: list[SignalRow], name: str) -> np.ndarray:
    """One field of every row as a numpy array; None becomes NaN ("Not a Number")."""
    values = (getattr(row, name) for row in rows)
    return np.array([np.nan if v is None else v for v in values], dtype=np.float64)


def _line(
    image: np.ndarray, x: np.ndarray, y: np.ndarray, color: tuple[int, int, int], thick: int = 1
) -> None:
    """Draw a series as connected lines, with a gap wherever y is NaN (not measured)."""
    known = ~np.isnan(y)
    start = 0
    while start < len(y):
        if not known[start]:
            start += 1
            continue
        end = start
        while end < len(y) and known[end]:
            end += 1
        points = np.column_stack([x[start:end], y[start:end]]).round().astype(np.int32)
        cv2.polylines(image, [points.reshape(-1, 1, 2)], False, color, thick, cv2.LINE_AA)
        start = end
