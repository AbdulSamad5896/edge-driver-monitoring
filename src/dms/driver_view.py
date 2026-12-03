"""The object models look at the DRIVER, at full size - the driver view (update 0.7.9).

Why: the object model (object_detection.py) shrinks the whole 1280 x 720 frame into its
640 x 640 input - every pixel halved. A cigarette is about 8 mm thick; at the driver's
distance and with the wide lens it is 4 to 6 pixels wide in the frame, and 2 to 3 after
the shrinking. That is at the edge of what a YOLO model can find: in drives 8 to 13 it saw
your cigarette in only 2 to 22 % of the frames, so SMOKING broke up into pieces (drive 13:
9 separate events) and sometimes did not start at all.

The driver view cuts a SQUARE around the driver's face out of the frame - 640 to 720 pixels
on a side - and gives that to the model instead. The model's input is still 640 x 640, so
it costs exactly the same time, but now every frame pixel is (almost) one model pixel: the
cigarette is twice as big. And the passenger, the back seat and the dashboard are simply
not in the picture: their phones and cigarettes cannot be counted for the driver.

    frame 1280 x 720                         square around the driver
    +------------------------------+          +-----------+
    |  passenger      [ driver ]   |   --->   |  [face]   |  640 x 640 -> model (scale 1.0)
    |                 [ hands  ]   |          |  hands    |
    +------------------------------+          +-----------+
    whole frame -> 640 x 360 (scale 0.5)

The square: side = 4.5 face widths, at least 640 pixels, at most the frame's height. It is
centred on the face sideways, its top 0.6 face heights above the face (room for a hand at
the ear), and it is SHIFTED - never shrunk - to stay inside the frame, so no part of it is
padding. The boxes the model finds are moved back into frame pixels, so everything after
(zones, ignore zones, the picture) works exactly as before.

No driver face for a moment (a turn of the head, the hand over the face): the last square
is kept for hold_s (1 s); after that the model sees the whole frame again, as before.

Which view each model uses is decided by YOUR car, not by this text: dms.smoke_collect
runs both views on the same frames, parked, and writes models/object_view.json only when
the driver view really finds more (see choose_view). Without that file: the whole frame,
exactly as in 0.7.8.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from dms.object_detection import ObjectResult

Box = tuple[float, float, float, float]
PixelBox = tuple[int, int, int, int]
VIEW_FILE = Path("models/object_view.json")
VIEWS = ("full", "driver")


@dataclass(frozen=True)
class ViewSettings:
    side_face_widths: float = 4.5  # the square's side, in face widths ...
    min_side: int = 640  # ... but never smaller than the model's input (no enlarging)
    above_heights: float = 0.6  # the square's top: this many face heights above the face
    hold_s: float = 1.0  # no face: keep the last square this long, then the whole frame


def view_box(face_box: Box, frame_size: tuple[int, int], s: ViewSettings | None = None) -> PixelBox:
    """The square around the driver, in whole frame pixels, always inside the frame."""
    s = s or ViewSettings()
    width, height = frame_size
    x1, y1, x2, y2 = face_box
    face_w, face_h = max(1.0, x2 - x1), max(1.0, y2 - y1)
    side = max(float(s.min_side), s.side_face_widths * face_w)
    side = int(round(min(side, width, height)))  # a square that fits in the frame
    left = (x1 + x2) / 2 - side / 2
    top = y1 - s.above_heights * face_h
    left = int(round(min(max(left, 0.0), width - side)))  # shifted inside, never shrunk
    top = int(round(min(max(top, 0.0), height - side)))
    return (left, top, left + side, top + side)


def to_frame(result: ObjectResult, box: PixelBox, frame_size: tuple[int, int]) -> ObjectResult:
    """A result found in the square -> the same objects in whole-frame pixels."""
    dx, dy = box[0], box[1]
    moved = tuple(
        replace(d, box=(d.box[0] + dx, d.box[1] + dy, d.box[2] + dx, d.box[3] + dy))
        for d in result.detections
    )
    return ObjectResult(moved, result.kinds, frame_size, result.timings_ms)


class DriverView:
    """Remembers where the driver is, and says which square the object model should see."""

    def __init__(self, settings: ViewSettings | None = None) -> None:
        self.settings = settings or ViewSettings()
        self._box: PixelBox | None = None
        self._seen_t: float | None = None
        self.used = 0  # object frames that saw the driver view (for the report)
        self.whole = 0  # ... and the whole frame

    def box(self, t: float, face_box: Box | None, frame_size: tuple[int, int]) -> PixelBox | None:
        """The square for this frame, or None = the whole frame."""
        if face_box is not None:
            self._box = view_box(face_box, frame_size, self.settings)
            self._seen_t = t
        elif self._seen_t is None or t - self._seen_t > self.settings.hold_s:
            self._box = None
        return self._box

    def count(self, box: PixelBox | None) -> None:
        if box is None:
            self.whole += 1
        else:
            self.used += 1

    def describe(self) -> str:
        total = self.used + self.whole
        if total == 0:
            return "driver view: not used yet"
        return f"driver view {100 * self.used / total:.0f} % of object frames (else whole frame)"


def crop(image: np.ndarray, box: PixelBox) -> np.ndarray:
    """The square's pixels (a view into the frame, no copy - the letterbox copies anyway)."""
    x1, y1, x2, y2 = box
    return image[y1:y2, x1:x2]


# ---------------------------------------------------------------------------------------
# Which view: decided by dms.smoke_collect on your car, saved in models/object_view.json
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ViewChoice:
    main: str = "full"  # our model (cigarette, seatbelt): "full" or "driver"
    phone: str = "full"  # the COCO phone model
    about: str = "no models/object_view.json - the whole frame, as in 0.7.8"

    def describe(self) -> str:
        return f"cigarette model: {self.main}, phone model: {self.phone} ({self.about})"


def load_choice(path: Path = VIEW_FILE) -> ViewChoice:
    """The views smoke_collect chose; anything missing or damaged = the whole frame."""
    if not path.is_file():
        return ViewChoice()
    try:
        data: dict[str, Any] = json.loads(path.read_text())
    except (OSError, ValueError):
        return ViewChoice(about=f"{path} unreadable - the whole frame")
    main = data.get("main", "full")
    phone = data.get("phone", "full")
    if main not in VIEWS or phone not in VIEWS:
        return ViewChoice(about=f"{path} has an unknown view - the whole frame")
    made = data.get("made", "?")
    return ViewChoice(main, phone, f"chosen by smoke_collect {made}")


def save_choice(choice: dict[str, Any], path: Path = VIEW_FILE) -> Path:
    """Write the choice power-cut safe (tmp, fsync, rename)."""
    from dms.safe_files import write_safely

    text = json.dumps(choice, indent=2) + "\n"
    return write_safely(path, lambda file: file.write(text))
