"""Every phone and cigarette box of a drive, in one CSV (update 0.7.12).

Why: drive 20 had two PHONE_USE events with no phone in the picture (549-553 s, 570-588 s,
the second one sounding 4 times). The CSV said only "phone seen: yes" - not WHERE the model
saw it, or how sure it was. So the cause could not be found from the drive. Now every box
of the two kinds that make alarms is kept:

    <prefix>_objects.csv
        t        seconds since the start (the CSV's clock)
        model    "main" (our dms_objects: cigarette) or "phone" (COCO yolov8s)
        kind     phone / cigarette
        label    the model's own class name ("cell phone", "cigarette")
        score    0 to 1
        x1 y1 x2 y2              the box, in camera-frame pixels
        counted  1 = it counted for the alarm (sure enough, in the driver zone, not ignored)
        vx1 vy1 vx2 vy2          the square the model looked at (driver view), or empty
                                 for the whole frame

and dms.drive_pictures keeps a small picture of each box (<prefix>_objects/), at most two a
second per kind. With both, a false alarm can be explained (which object, where), and the
pictures become training pictures for a check of each box (0.7.13).

The file is written as the drive goes (one line per box, flushed at once), so a power cut
loses nothing that was written. A model call that finds nothing writes nothing: about 7
calls a second, mostly empty - a 30-minute drive makes a few thousand lines (about 0.3 MB).
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import TextIO

from dms.driver_view import PixelBox
from dms.object_detection import ObjectDetection, ObjectResult
from dms.object_labels import ObjectKind

LOGGED_KINDS = frozenset({ObjectKind.PHONE, ObjectKind.CIGARETTE})
COLUMNS = (
    "t", "model", "kind", "label", "score", "x1", "y1", "x2", "y2", "counted",
    "vx1", "vy1", "vx2", "vy2",
)  # fmt: skip


def model_name(objects: ObjectResult) -> str:
    """Which model made this result: the phone model judges phones only (object_models.only)."""
    phone_only = ObjectKind.PHONE in objects.kinds and ObjectKind.CIGARETTE not in objects.kinds
    return "phone" if phone_only else "main"


class ObjectLog:
    """Writes <prefix>_objects.csv during a drive."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file: TextIO | None = self.path.open("w", newline="", encoding="utf-8")
        self._csv = csv.writer(self._file)
        self._csv.writerow(COLUMNS)
        self._file.flush()
        self.boxes: Counter[str] = Counter()  # per kind
        self.counted: Counter[str] = Counter()
        self.failed = False

    def add(
        self,
        t: float,
        objects: ObjectResult,
        view: PixelBox | None,
        counted: tuple[ObjectDetection, ...],
    ) -> list[tuple[ObjectDetection, bool]]:
        """One model call. Returns the logged boxes with "counted" (for their pictures)."""
        logged = [(d, d in counted) for d in objects.detections if d.kind in LOGGED_KINDS]
        if not logged or self._file is None:
            return logged
        model = model_name(objects)
        square = [str(v) for v in view] if view is not None else ["", "", "", ""]
        try:
            for d, used in logged:
                kind = str(d.kind)
                x1, y1, x2, y2 = (f"{v:.1f}" for v in d.box)
                self._csv.writerow(
                    [f"{t:.3f}", model, kind, d.label, f"{d.score:.3f}", x1, y1, x2, y2,
                     int(used), *square]
                )  # fmt: skip
                self.boxes[kind] += 1
                self.counted[kind] += int(used)
            self._file.flush()  # line by line: a power cut keeps everything written
        except OSError:
            self.failed = True  # a full disk never stops a drive
            self.close()
        return logged

    def close(self) -> None:
        if self._file is not None:
            try:
                self._file.close()
            except OSError:
                self.failed = True
            self._file = None

    def describe(self) -> str:
        parts = [
            f"{kind} {self.boxes[kind]} ({self.counted[kind]} counted)"
            for kind in sorted(self.boxes)
        ]
        text = ", ".join(parts) if parts else "none"
        line = f"{text} - {self.path.name}"
        return line + " - WRITING FAILED (disk full?)" if self.failed else line
