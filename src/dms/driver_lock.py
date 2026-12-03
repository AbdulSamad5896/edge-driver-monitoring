"""Which face is the driver? The driver lock (driver-lock update, 0.7.8).

Until 0.7.7 the rule was "the largest face is the driver". Drive 10 broke it: the passenger
sat at the edge of the wide-angle picture, where the lens STRETCHES faces, so the
passenger's face looked bigger than the driver's - and every alarm of the drive was about
the passenger. A face's size says little. WHERE it is says a lot: the driver always sits in
the same seat, and the camera never moves. So the lock picks the driver in three layers:

    1. The seat gate. A face counts only if it is where a driver's head can be:
         - on the driver's side of the picture (driver_side, side_limit), and
         - once the seat is known (calibration, or learned in the first 20 s of a trip):
           at most reach_x / reach_y face widths from the seat's centre, and between
           min_size and max_size times the driver's face width. A back-seat passenger is
           smaller; someone leaning in front of the camera is much bigger.
    2. Tracking. If the face we followed last frame is still there (its box overlaps the
       new one), we keep following it - another face in the seat zone cannot steal the
       lock in a single frame.
    3. No fallback. When no face passes the gate, there is NO driver this frame - never the
       passenger "because it is the only face". The driver hid his face or stepped out:
       the attention tracker turns that into FACE_LOST while the car moves, which is right.

Safety valve: if the camera was bumped, the calibrated seat no longer matches. When a face
on the driver's side has been seen for relax_after_s (30 s) while no face passes the seat
gate, the lock falls back to the side rule alone and says so (pick "seat relaxed") until a
face fits the seat again. Recalibrate when you see it.

Positions are FRACTIONS of the picture (0 = left / top edge, 1 = right / bottom edge), so a
change of camera resolution does not break the settings.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from dms.face_detection import FaceDetection

DRIVER_SIDES = ("right", "left", "any")
MIN_LEARN_SAMPLES = 100  # about 3 s of frames: never learn the seat from a few glimpses


@dataclass(frozen=True)
class SeatSettings:
    # Which half of the PICTURE the driver sits in. A camera in the middle of the windscreen
    # looks back at the car: in a left-hand-drive car the driver is on the RIGHT of the
    # picture. Use "left" for a right-hand-drive car, "any" to switch the side rule off.
    driver_side: str = "right"
    # The driver's face centre must be past this fraction of the width: right: x > 0.38,
    # left: x < 0.62. The passenger's face sits near 0.15 in your car.
    side_limit: float = 0.38
    # The seat, measured by dms.calibrate (fractions of the picture). None = not calibrated:
    # the lock then learns it from the first learn_s seconds of the trip.
    center_x: float | None = None
    center_y: float | None = None
    face_width: float | None = None
    reach_x: float = 1.6  # the head may move this many face widths sideways from the seat
    reach_y: float = 1.5  # ... and this many up or down (leaning forward, slouching)
    min_size: float = 0.6  # narrower than 0.6 x the driver's face: a back-seat passenger
    max_size: float = 1.8  # wider than 1.8 x: someone leaning between the camera and driver
    learn_s: float = 20.0  # without calibration: learn the seat from 20 s of a locked face
    keep_iou: float = 0.3  # tracking: the same face if the boxes overlap this much
    relax_after_s: float = 30.0  # the safety valve (see the module docstring)

    def __post_init__(self) -> None:
        if self.driver_side not in DRIVER_SIDES:
            choices = ", ".join(DRIVER_SIDES)
            raise ValueError(f"driver_side must be one of {choices}, not {self.driver_side!r}")
        if not 0 < self.side_limit < 1:
            raise ValueError("side_limit must be between 0 and 1")
        if not 0 < self.min_size < 1 < self.max_size:
            raise ValueError("need 0 < min_size < 1 < max_size")
        calibrated = (self.center_x, self.center_y, self.face_width)
        if any(v is None for v in calibrated) and any(v is not None for v in calibrated):
            raise ValueError("center_x, center_y and face_width come together (calibration)")

    @property
    def calibrated(self) -> bool:
        return self.face_width is not None


@dataclass(frozen=True)
class Seat:
    """Where the driver's face normally is: centre and width, fractions of the picture."""

    x: float
    y: float
    width: float


@dataclass(frozen=True)
class Pick:
    """The lock's answer for one frame."""

    driver: FaceDetection | None
    reason: str  # "seat", "same face", "seat relaxed", "no face in seat", "no face"
    faces: int  # how many faces the detector found (the driver and any passengers)


def box_iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Intersection over union of two boxes x1, y1, x2, y2: 1 = the same box, 0 = apart."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class DriverLock:
    """Call pick() once per frame, in order, with every face the detector found."""

    def __init__(self, settings: SeatSettings | None = None) -> None:
        self.settings = settings or SeatSettings()
        self._last_box: tuple[float, ...] | None = None
        # Without calibration: (time, x, y, width) of the locked face, while learning
        self._samples: deque[tuple[float, float, float, float]] = deque()
        self._learned: Seat | None = None
        self._outside_since: float | None = None  # driver-side face, none in the seat

    @property
    def seat(self) -> Seat | None:
        """The seat in use: the calibrated one, else the learned one, else None (learning)."""
        s = self.settings
        if s.calibrated:
            return Seat(s.center_x, s.center_y, s.face_width)  # type: ignore[arg-type]
        return self._learned

    def on_driver_side(self, x: float) -> bool:
        s = self.settings
        if s.driver_side == "right":
            return x > s.side_limit
        if s.driver_side == "left":
            return x < 1 - s.side_limit
        return True

    def in_seat(self, x: float, y: float, width: float, seat: Seat, aspect: float) -> bool:
        """aspect = picture height / width: x and widths are fractions of the WIDTH, y of the
        HEIGHT - multiplied back, both distances are compared in the same unit."""
        s = self.settings
        return (
            abs(x - seat.x) <= s.reach_x * seat.width
            and abs(y - seat.y) * aspect <= s.reach_y * seat.width
            and s.min_size * seat.width <= width <= s.max_size * seat.width
        )

    def pick(self, faces: list[FaceDetection], frame_w: int, frame_h: int, now: float) -> Pick:
        """The driver among `faces` (or None), and why. now: seconds, any steady clock."""
        if not faces:
            self._last_box = None
            return Pick(None, "no face", 0)

        def where(face: FaceDetection) -> tuple[float, float, float]:
            cx, cy = face.center
            return cx / frame_w, cy / frame_h, face.width / frame_w

        side = [f for f in faces if self.on_driver_side(where(f)[0])]
        seat = self.seat
        aspect = frame_h / frame_w
        candidates = [f for f in side if seat is None or self.in_seat(*where(f), seat, aspect)]
        reason = "seat"
        if seat is not None and side and not candidates:
            # Faces on the driver's side, none where the seat is: bumped camera?
            if self._outside_since is None:
                self._outside_since = now
            if now - self._outside_since >= self.settings.relax_after_s:
                candidates, reason = side, "seat relaxed"
        else:
            self._outside_since = None
        if not candidates:
            self._last_box = None
            return Pick(None, "no face in seat", len(faces))

        driver = None
        if self._last_box is not None:  # tracking: the face we followed, if it is still here
            best = max(candidates, key=lambda f: box_iou(f.box, self._last_box))
            if box_iou(best.box, self._last_box) >= self.settings.keep_iou:
                driver, reason = best, "same face" if reason == "seat" else reason
        if driver is None:
            if seat is not None:  # the face nearest the seat's centre
                driver = min(candidates, key=lambda f: _distance(where(f), seat, aspect))
            else:  # still learning the seat: the largest face on the driver's side
                driver = max(candidates, key=lambda f: f.area)
        self._last_box = driver.box
        if not self.settings.calibrated:
            self._learn(now, *where(driver))
        return Pick(driver, reason, len(faces))

    def _learn(self, now: float, x: float, y: float, width: float) -> None:
        """Without calibration: the seat = the median position of the first learn_s seconds."""
        if self._learned is not None:
            return
        self._samples.append((now, x, y, width))
        enough = len(self._samples) >= MIN_LEARN_SAMPLES
        if enough and now - self._samples[0][0] >= self.settings.learn_s:
            _, xs, ys, ws = (np.array(column) for column in zip(*self._samples, strict=True))
            self._learned = Seat(float(np.median(xs)), float(np.median(ys)), float(np.median(ws)))
            self._samples.clear()


def _distance(where: tuple[float, float, float], seat: Seat, aspect: float) -> float:
    """How far a face is from the seat's centre (in fractions of the picture width)."""
    return float(np.hypot(where[0] - seat.x, (where[1] - seat.y) * aspect))
