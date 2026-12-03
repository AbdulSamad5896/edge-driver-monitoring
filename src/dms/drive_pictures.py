"""Small pictures of the chest and of the driver, saved during every drive (update 0.7.9).

Why: until 0.7.8 a drive kept its numbers (the CSV) and one picture per event - but not
what the belt checker and the cigarette model actually LOOKED at. So a new checker or a
new idea could only be tested parked, never on the drives where the false alarms happened
(drive 12, 580-700 s: your hand on the wheel, the checker said "no belt" for two minutes -
and there was no picture to learn from). Now every drive leaves two folders:

    <prefix>_chest/    0603.12_s0.16.png   the checker's own 128 x 128 grey chest square
                                           (belt_checker.cut_patch - the very picture it
                                           judged), at 603.12 s, belt score 0.16
                       every 1 s; every 0.25 s while the checker is not sure the belt is
                       worn (score below 0.7) - the moments that matter. About 15 MB / 10 min.
    <prefix>_view/     0603.12_c.jpg       the square around the driver (driver_view.py), at
                                           full camera resolution, JPEG quality 90:
                                           "c" = a cigarette was seen in the last 3 s,
                                           "p" = a phone, "n" = neither
                       every 1 s (0.7.10; was 2 s); every 0.5 s while a cigarette or phone is about.
                       About 40 MB / 10 min.
    <prefix>_objects/  0575.12_phone_0.47_c.jpg   (update 0.7.12) one phone or cigarette box
                                           the model found, with a margin around it (the hand
                                           holding it): kind, score, "c" = it counted for the
                                           alarm, "u" = it did not (too unsure, outside the
                                           driver zone). At most every 0.5 s per kind, the
                                           best box. The boxes themselves: object_log.py.

What they are for:
    - python -m dms.belt_rescore recordings/driveN_chest  - runs TODAY's belt checker over
      a drive's chest pictures and through the real belt rule: the honest test of a new
      checker on real driving (hand on the wheel, turns, street lights).
    - the same pictures, with a label, become training pictures (dms.belt_train --extra)
    - the driver squares: to check SMOKING / PHONE_USE events by eye, and later to retrain
      the cigarette model on your own car (accuracy part 3).

The pictures are written by ONE background thread: encoding a 640 x 640 JPEG takes a few
milliseconds on the Pi, and the frame budget is 33 ms. If the writer ever falls behind
(the SSD busy), a picture is skipped and counted - a frame is never late because of it.
Each file appears complete or not at all (written to .tmp, then renamed: safe_files.py).
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from dms.behaviours import Box, ZoneSettings
from dms.belt_checker import SAVE_SIZE, chest_box, cut_patch
from dms.driver_view import PixelBox
from dms.object_detection import ObjectDetection
from dms.safe_files import write_bytes_safely

JPEG_QUALITY = 90


@dataclass(frozen=True)
class PictureSettings:
    chest_every_s: float = 1.0
    chest_unsure_every_s: float = 0.25  # while the belt score is below unsure_below
    unsure_below: float = 0.7  # = belt_checker.CheckerSettings.worn_above
    driver_every_s: float = 1.0  # 0.7.10: was 2 s - these squares train the new belt network
    driver_busy_every_s: float = 0.5  # while a cigarette or phone was seen recently
    object_every_s: float = 0.5  # 0.7.12: a phone / cigarette box, per kind
    object_margin: float = 0.5  # around the box: half its size on each side (the hand)
    object_min_px: int = 96  # a cigarette box is small: at least this square
    queue_size: int = 16  # pictures waiting for the writer; more = skipped (0.7.12: was 8)


def object_crop_box(
    box: tuple[float, float, float, float], width: int, height: int, s: PictureSettings
) -> PixelBox | None:
    """The box with a margin (and at least object_min_px square), inside the frame."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w = max((x2 - x1) * (1 + 2 * s.object_margin), s.object_min_px)
    h = max((y2 - y1) * (1 + 2 * s.object_margin), s.object_min_px)
    left, top = int(max(0, round(cx - w / 2))), int(max(0, round(cy - h / 2)))
    right, bottom = int(min(width, round(cx + w / 2))), int(min(height, round(cy + h / 2)))
    if right - left < 8 or bottom - top < 8:
        return None  # (almost) outside the frame
    return left, top, right, bottom


class _Writer:
    """One background thread that encodes and writes pictures, in order."""

    def __init__(self, size: int) -> None:
        self._queue: queue.Queue[tuple[Path, np.ndarray, list[int]] | None] = queue.Queue(size)
        self.written = 0
        self.skipped = 0
        self.failed = 0
        self._thread = threading.Thread(target=self._run, name="drive-pictures", daemon=True)
        self._thread.start()

    def put(self, path: Path, image: np.ndarray, params: list[int]) -> bool:
        try:
            self._queue.put_nowait((path, image, params))
            return True
        except queue.Full:
            self.skipped += 1
            return False

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return
            path, image, params = job
            try:
                ok, encoded = cv2.imencode(path.suffix, image, params)
                if not ok:
                    raise ValueError("OpenCV could not encode the picture")
                write_bytes_safely(path, encoded.tobytes())
                self.written += 1
            except (OSError, ValueError, cv2.error):
                self.failed += 1  # a full disk or a broken picture never stops a drive

    def close(self, timeout_s: float = 10.0) -> None:
        """Write what is waiting, then stop the thread."""
        if not self._thread.is_alive():
            return
        try:
            self._queue.put(None, timeout=timeout_s)
        except queue.Full:
            return
        self._thread.join(timeout_s)


class DrivePictures:
    """Decides when to save a chest or driver picture, and hands it to the writer."""

    def __init__(
        self,
        chest_folder: Path,
        driver_folder: Path,
        settings: PictureSettings | None = None,
        zones: ZoneSettings | None = None,
        objects_folder: Path | None = None,
    ) -> None:
        self.settings = settings or PictureSettings()
        self.zones = zones or ZoneSettings()
        self.chest_folder = Path(chest_folder)
        self.driver_folder = Path(driver_folder)
        self.objects_folder = Path(objects_folder) if objects_folder is not None else None
        for folder in (self.chest_folder, self.driver_folder, self.objects_folder):
            if folder is not None:
                folder.mkdir(parents=True, exist_ok=True)
        self._writer = _Writer(self.settings.queue_size)
        self._chest_t: float | None = None
        self._driver_t: float | None = None
        self._object_t: dict[str, float] = {}
        self.chest = 0
        self.driver = 0
        self.objects = 0

    def chest_due(self, t: float, belt_score: float | None) -> bool:
        s = self.settings
        unsure = belt_score is not None and belt_score < s.unsure_below
        gap = s.chest_unsure_every_s if unsure else s.chest_every_s
        return self._chest_t is None or t - self._chest_t >= gap

    def driver_due(self, t: float, busy: bool) -> bool:
        s = self.settings
        gap = s.driver_busy_every_s if busy else s.driver_every_s
        return self._driver_t is None or t - self._driver_t >= gap

    def update(
        self,
        t: float,
        image: np.ndarray,
        face_box: Box | None,
        view: PixelBox | None,
        belt_score: float | None,
        holding: str,
    ) -> None:
        """One frame. holding: "c" (cigarette seen lately), "p" (phone) or "n" (neither)."""
        if face_box is None:
            return  # no driver: nothing to learn from
        if self.chest_due(t, belt_score):
            self._chest_t = t
            patch = cut_patch(image, chest_box(face_box, self.zones), SAVE_SIZE)
            score = "na" if belt_score is None else f"{belt_score:.2f}"
            path = self.chest_folder / f"{t:07.2f}_s{score}.png"
            if self._writer.put(path, patch, []):
                self.chest += 1
        if view is not None and self.driver_due(t, holding in ("c", "p")):
            self._driver_t = t
            x1, y1, x2, y2 = view
            square = image[y1:y2, x1:x2].copy()  # a copy: the camera reuses its buffer
            path = self.driver_folder / f"{t:07.2f}_{holding}.jpg"
            if self._writer.put(path, square, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
                self.driver += 1

    def object_boxes(
        self, t: float, image: np.ndarray, logged: list[tuple[ObjectDetection, bool]]
    ) -> None:
        """Update 0.7.12: a picture of the best phone and the best cigarette box of this
        model call (object_log.ObjectLog.add's list), at most every object_every_s per kind."""
        if self.objects_folder is None:
            return
        s = self.settings
        best: dict[str, tuple[ObjectDetection, bool]] = {}
        for d, counted in logged:
            kind = str(d.kind)
            if kind not in best or d.score > best[kind][0].score:
                best[kind] = (d, counted)
        for kind, (d, counted) in best.items():
            last = self._object_t.get(kind)
            if last is not None and t - last < s.object_every_s:
                continue
            box = object_crop_box(d.box, image.shape[1], image.shape[0], s)
            if box is None:
                continue
            self._object_t[kind] = t
            x1, y1, x2, y2 = box
            crop = image[y1:y2, x1:x2].copy()  # a copy: the camera reuses its buffer
            mark = "c" if counted else "u"
            path = self.objects_folder / f"{t:07.2f}_{kind}_{d.score:.2f}_{mark}.jpg"
            if self._writer.put(path, crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
                self.objects += 1

    def close(self) -> None:
        self._writer.close()

    def describe(self) -> str:
        w = self._writer
        line = f"{self.chest} chest + {self.driver} driver"
        folders = [self.chest_folder.name, self.driver_folder.name]
        if self.objects_folder is not None:
            line += f" + {self.objects} object"
            folders.append(self.objects_folder.name)
        line += f" pictures ({', '.join(f'{name}/' for name in folders)})"
        if w.skipped or w.failed:
            line += f" - {w.skipped} skipped (writer busy), {w.failed} failed"
        return line
