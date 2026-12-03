"""Stage 8: a 30-second video clip around every alert - 15 s before, 15 s after.

A fleet manager does not trust an alert, he trusts a clip: "PHONE_USE at 10:42, 52 km/h" is
a claim; the 30 seconds of video around it are the proof (or show the false alarm). You need
them for the same reason: to check an alarm in a minute instead of guessing from a CSV.

    camera loop (30 fps)                 thread "clip-frames"               thread "clip-writer"
    --------------------                 --------------------               --------------------
    frame + what was seen  -- add() -->  shrink to 640 x 360,               ffmpeg, low priority:
      15 times a second                  draw time, speed, boxes,             1. MJPEG .avi - a copy
      (a reference: no work)             JPEG (22 KB), keep the last 15 s     of the JPEGs, 0.1 s,
    an alert  -- event() ------------>   ClipPlanner: 15 s before +           safe at once
                                         15 s after; alerts close             2. H.264 .mp4 for the
                                         together share one clip ---------->  phone, ~1.6 MB, then
                                                                              the .avi is deleted

Why two steps? The Pi 5 has no video encoder chip, so H.264 is made by the CPU (libx264,
"veryfast", one thread, nice 19 - the monitor's threads always come first: about 3 s per
clip on a PC, an estimated 6-8 s on the Pi). The .avi is written first because it costs
nothing: if the power goes during the H.264 step, the clip is still there, and
`python -m dms.clips --convert recordings` makes the .mp4 later. Every file is written to
<name>.tmp and renamed (safe_files.py): complete or not there.

Which alerts get a clip (ClipTrigger): the first alert of each event, and an alert that
raised its severity (escalated, repeat offender). Reminders ("repeat", "still on after
cooldown") do not - a 5-minute cigarette would otherwise fill the disk with the same scene.

Files, next to the drive's other files:

    recordings/drive25_clips/0412.3_PHONE_USE_e7.mp4    the clip (starts 15 s before 412.3 s)
    recordings/drive25_clips/0412.3_PHONE_USE_e7.json   what it shows: events, speeds, times

Disk: at most max_total_mb (4 GB) of clips in recordings/ - the oldest are deleted first -
and at most max_per_drive (100) clips per drive.

    python -m dms.clips --check                    ffmpeg there? how fast? (PASS / FAIL)
    python -m dms.clips --list recordings          every clip, with its events
    python -m dms.clips --convert recordings       .avi left by a power cut -> .mp4
    python -m dms.clips --serve recordings         the clips on your phone: http://<pi>:8080

0.9.9 part 2 - road events (harsh braking, following distance; recorded only) get clips
too, with their own numbers and their own folder, so the driver's clips and the portal
are not touched:

    recordings/drive44_road_clips/0412.3_HARSH_BRAKE_r3.mp4        the driver camera
    recordings/drive44_road_clips/0412.3_HARSH_BRAKE_r3_road.mp4   the road camera
                                                                   (road_clips.py)
The driver clip comes from the same 15 seconds kept here; road events close together
share a clip (as alerts do), but a road event never joins a driver alert's clip.
"""

from __future__ import annotations

import argparse
import collections
import html
import json
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import cv2
import numpy as np

from dms.safe_files import sync_folder, write_safely

TIME_EPSILON = 1e-6
REMINDERS = frozenset({"repeat", "still on after cooldown"})  # = event_engine.REMINDER_REASONS
# e7 = the driver's event 7; r3 = road event R3 (0.9.9 part 2), _road = its road video
CLIP_NAME = re.compile(r"^[0-9]{4,5}\.[0-9]_[A-Z_]+_(e[0-9]+|r[0-9]+(_road)?)\.(mp4|avi|json)$")
KIND_COLOURS = {  # BGR: what the boxes on the clip mean
    "phone": (60, 60, 255),
    "cigarette": (0, 165, 255),
    "seatbelt": (80, 200, 80),
}


class ClipError(Exception):
    """Clips cannot be made (no ffmpeg, ...). The drive goes on without them."""


@dataclass(frozen=True)
class ClipSettings:
    before_s: float = 15.0  # video before the alert
    after_s: float = 15.0  # and after it
    max_clip_s: float = 90.0  # alerts close together share a clip, up to this long
    fps: float = 15.0  # half the camera's 30: smooth enough, half the work
    width: int = 640  # 1280 x 720 shrunk by half: a quarter of the pixels
    height: int = 360
    quality: int = 80  # JPEG quality of the stored frames, 0-100
    crf: int = 26  # H.264 quality: lower = better and bigger (23 is ffmpeg's default)
    preset: str = "veryfast"
    max_per_drive: int = 100
    max_total_mb: float = 4000.0  # every clip in recordings/: the oldest go first
    queue_frames: int = 30  # frames waiting for the frame thread; more = skipped (2 s)

    def __post_init__(self) -> None:
        if not (0 <= self.before_s <= 60 and 0 < self.after_s <= 60):
            raise ClipError("clips: --clip-before 0 to 60 s, --clip-after 1 to 60 s")
        if self.max_clip_s < self.before_s + self.after_s:
            raise ClipError("clips: max_clip_s must be at least before_s + after_s")
        if not 1 <= self.fps <= 30:
            raise ClipError("clips: fps 1 to 30")


# ---------------------------------------------------------------------------------------
# Which alerts, and which seconds: pure logic (tested without any video)
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ClipEvent:
    """One alert, as the clip remembers it."""

    t: float
    number: int  # the event's number in the drive
    condition: str  # "PHONE_USE"
    severity: str  # "warning"
    reason: str  # "first", "escalated: ...", ...
    speed_kmh: float | None
    prefix: str = "e"  # 0.9.9 part 2: "e" = a driver event, "r" = a road event (R1, R2 ...)

    def record(self) -> dict[str, Any]:
        """For the clip's .json - exactly as before for the driver's events."""
        out = asdict(self)
        if self.prefix == "e":
            del out["prefix"]
        return out

    @property
    def label(self) -> str:
        return f"#{'R' if self.prefix == 'r' else ''}{self.number}"


class ClipTrigger:
    """Which alerts deserve a clip: an event's first one, or one that raised its severity."""

    def __init__(self) -> None:
        # (prefix, event number) -> severity value of its clip (0.9.9 part 2: road events
        # have numbers of their own - R1 is not the driver's event 1)
        self._clipped: dict[tuple[str, int], int] = {}

    def wants(self, number: int, severity: int, reason: str, prefix: str = "e") -> bool:
        before = self._clipped.get((prefix, number))
        if before is not None and (severity <= before or reason in REMINDERS):
            return False  # a reminder, or no worse than what the clip already shows
        self._clipped[(prefix, number)] = severity  # the first alert, or it got worse
        return True


@dataclass
class ClipPlan:
    """One clip: the seconds it covers and the alerts it shows."""

    start: float
    end: float
    events: list[ClipEvent] = field(default_factory=list)
    cut_short: bool = False  # the drive ended before `end`

    @property
    def name(self) -> str:
        first = self.events[0]
        return f"{first.t:06.1f}_{first.condition}_{first.prefix}{first.number}"


class ClipPlanner:
    """Feeds on alerts and on time; says when a clip is complete.

    An alert while a clip is still collecting joins it (and keeps it open after_s longer,
    but never past max_clip_s): three alerts in 20 s = one clip, not three overlapping ones.
    """

    def __init__(self, settings: ClipSettings) -> None:
        self.s = settings
        self.open: ClipPlan | None = None
        self.planned = 0
        self.refused = 0  # alerts after max_per_drive

    def event(self, e: ClipEvent) -> str:
        """'new', 'joined' or 'full' (max_per_drive reached)."""
        s = self.s
        if self.open is not None and e.t <= self.open.end + TIME_EPSILON:
            plan = self.open
            plan.end = min(max(plan.end, e.t + s.after_s), plan.start + s.max_clip_s)
            plan.events.append(e)
            return "joined"
        if self.planned >= s.max_per_drive:
            self.refused += 1
            return "full"
        self.open = ClipPlan(max(0.0, e.t - s.before_s), e.t + s.after_s, [e])
        self.planned += 1
        return "new"

    def due(self, t: float) -> ClipPlan | None:
        """The open clip, once its last second has been seen."""
        if self.open is not None and t >= self.open.end - TIME_EPSILON:
            plan, self.open = self.open, None
            return plan
        return None

    def finish(self) -> ClipPlan | None:
        """The drive ends: the clip still collecting, shorter than planned."""
        plan, self.open = self.open, None
        if plan is not None:
            plan.cut_short = True
        return plan

    def keep_after(self, t: float) -> float:
        """Frames older than this are not needed any more."""
        oldest = t - self.s.before_s - 1.0
        return min(oldest, self.open.start) if self.open is not None else oldest


# ---------------------------------------------------------------------------------------
# What is drawn on each frame
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Overlay:
    """What the clip shows on a frame - plain numbers, cheap to hand over."""

    speed_kmh: float | None = None
    conditions: tuple[str, ...] = ()
    face: tuple[float, float, float, float] | None = None  # camera pixels
    boxes: tuple[tuple[str, float, tuple[float, float, float, float]], ...] = ()  # kind,score,box


def draw_frame(image: np.ndarray, overlay: Overlay, wall: str, s: ClipSettings) -> np.ndarray:
    """The camera frame shrunk to the clip's size, with a bar: time, speed, conditions."""
    h, w = image.shape[:2]
    small = cv2.resize(image, (s.width, s.height), interpolation=cv2.INTER_AREA)
    if small.ndim == 2:
        small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    fx, fy = s.width / w, s.height / h

    def rect(box: tuple[float, float, float, float], colour: tuple[int, int, int]) -> None:
        x1, y1, x2, y2 = box
        p1, p2 = (int(x1 * fx), int(y1 * fy)), (int(x2 * fx), int(y2 * fy))
        cv2.rectangle(small, p1, p2, colour, 1, cv2.LINE_AA)

    if overlay.face is not None:
        rect(overlay.face, (200, 200, 200))
    for kind, score, box in overlay.boxes:
        colour = KIND_COLOURS.get(kind, (255, 255, 255))
        rect(box, colour)
        x1, y1 = int(box[0] * fx), int(box[1] * fy)
        cv2.putText(small, f"{kind} {score:.2f}", (x1, max(y1 - 3, 30)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, colour, 1, cv2.LINE_AA)  # fmt: skip
    bar = small[0:22]
    small[0:22] = (bar * 0.35).astype(np.uint8)  # darken: white text stays readable
    speed = "-- km/h" if overlay.speed_kmh is None else f"{overlay.speed_kmh:.0f} km/h"
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(small, f"{wall}   {speed}", (6, 15), font, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    text = " ".join(overlay.conditions)
    if text:
        size = cv2.getTextSize(text, font, 0.45, 1)[0][0]
        cv2.putText(small, text, (s.width - size - 6, 15), font, 0.45, (60, 200, 255), 1,
                    cv2.LINE_AA)  # fmt: skip
    return small


# ---------------------------------------------------------------------------------------
# ffmpeg
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Encoder:
    """The ffmpeg found on this computer."""

    ffmpeg: str
    version: str
    h264: bool  # libx264 there: .mp4 for the phone; else the .avi only (VLC plays it)
    nice: str | None  # the `nice` program: ffmpeg runs at the lowest priority

    def describe(self) -> str:
        what = "H.264 .mp4 (libx264)" if self.h264 else "MJPEG .avi only (no libx264)"
        return f"{what}, ffmpeg {self.version}"

    def command(self, *args: str) -> list[str]:
        head = [self.nice, "-n", "19"] if self.nice else []
        return [*head, self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", *args]


def find_encoder() -> Encoder:
    """ffmpeg and its H.264 encoder - or ClipError with what to install."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ClipError("no ffmpeg - install it: sudo apt install -y ffmpeg")
    try:
        version_text = subprocess.run(
            [ffmpeg, "-version"], capture_output=True, text=True, timeout=10
        ).stdout
        encoders = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=10
        ).stdout
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ClipError(f"ffmpeg does not answer ({error})") from error
    match = re.search(r"ffmpeg version (\S+)", version_text)
    version = match.group(1).split("-")[0] if match else "?"
    return Encoder(ffmpeg, version, " libx264 " in encoders, shutil.which("nice"))


def write_avi(encoder: Encoder, jpegs: list[bytes], fps: float, path: Path) -> None:
    """The JPEGs, as they are, in an .avi (MJPEG): no re-encoding, a tenth of a second."""
    temporary = path.with_name(path.name + ".tmp")
    args = ["-f", "image2pipe", "-framerate", f"{fps:.3f}", "-c:v", "mjpeg", "-i", "-",
            "-c:v", "copy", "-f", "avi", str(temporary)]  # fmt: skip
    done = subprocess.run(encoder.command(*args), input=b"".join(jpegs), capture_output=True)
    if done.returncode != 0 or not temporary.exists():
        temporary.unlink(missing_ok=True)
        raise ClipError(f"ffmpeg (avi): {done.stderr.decode(errors='replace')[-300:]}")
    _fsync(temporary)
    os.replace(temporary, path)
    sync_folder(path.parent)


def avi_to_mp4(encoder: Encoder, avi: Path, mp4: Path, s: ClipSettings) -> None:
    """H.264 for the phone: one thread, lowest priority, then the .avi is deleted."""
    temporary = mp4.with_name(mp4.name + ".tmp")
    args = ["-i", str(avi), "-c:v", "libx264", "-preset", s.preset, "-crf", str(s.crf),
            "-pix_fmt", "yuv420p", "-threads", "1", "-movflags", "+faststart",
            "-f", "mp4", str(temporary)]  # fmt: skip
    done = subprocess.run(encoder.command(*args), capture_output=True, timeout=600)
    if done.returncode != 0 or not temporary.exists():
        temporary.unlink(missing_ok=True)
        raise ClipError(f"ffmpeg (mp4): {done.stderr.decode(errors='replace')[-300:]}")
    _fsync(temporary)
    os.replace(temporary, mp4)
    sync_folder(mp4.parent)
    avi.unlink(missing_ok=True)


def _fsync(path: Path) -> None:
    with path.open("rb") as file:
        os.fsync(file.fileno())


# ---------------------------------------------------------------------------------------
# Disk
# ---------------------------------------------------------------------------------------


def clip_files(root: Path) -> list[Path]:
    """Every clip file (.mp4, .avi, .json) in root's *_clips folders."""
    return sorted(p for p in root.glob("*_clips/*") if CLIP_NAME.match(p.name))


def enforce_limit(root: Path, max_bytes: float, keep: set[Path] | None = None) -> list[Path]:
    """Delete the oldest clips (all their files) until root's clips fit in max_bytes."""
    keep = keep or set()
    groups: dict[Path, list[Path]] = collections.defaultdict(list)
    for p in clip_files(root):
        groups[p.with_suffix("")].append(p)
    size = {stem: sum(p.stat().st_size for p in files) for stem, files in groups.items()}
    total = sum(size.values())
    deleted: list[Path] = []
    oldest_first = sorted(groups, key=lambda stem: min(p.stat().st_mtime for p in groups[stem]))
    for stem in oldest_first:
        if total <= max_bytes:
            break
        if any(p in keep for p in groups[stem]):
            continue
        for p in groups[stem]:
            p.unlink(missing_ok=True)
            deleted.append(p)
        total -= size[stem]
    return deleted


# ---------------------------------------------------------------------------------------
# The recorder: two threads, never in the camera loop's way
# ---------------------------------------------------------------------------------------


@dataclass
class ClipStats:
    offered: int = 0  # frames handed over (15 a second)
    skipped: int = 0  # the frame thread was behind: not in the clips
    saved: int = 0  # clips written
    converted: int = 0  # of those, as .mp4
    failed: int = 0
    bytes: int = 0
    deleted: int = 0  # old clip files removed for space
    road: int = 0  # 0.9.9 part 2: of the saved, clips of road events
    frame_ms: list[float] = field(default_factory=list)  # shrink + draw + JPEG
    write_s: list[float] = field(default_factory=list)  # avi + mp4, per clip


class ClipRecorder:
    """Use it as `with ClipRecorder(folder, encoder) as clips:` - or call close()."""

    def __init__(
        self,
        folder: Path,
        encoder: Encoder,
        settings: ClipSettings | None = None,
        drive: str | None = None,
        road_folder: Path | None = None,
        on_road_plan: Any = None,
    ) -> None:
        self.folder = Path(folder)
        # 0.9.9 part 2: road events' driver clips go to their own folder; on_road_plan(plan)
        # is told about each one (the road program then cuts the road video's clip)
        self.road_folder = Path(road_folder) if road_folder is not None else None
        self.on_road_plan = on_road_plan
        self.encoder = encoder
        self.s = settings or ClipSettings()
        self.drive = drive or self.folder.name.removesuffix("_clips")
        self.stats = ClipStats()
        self.trigger = ClipTrigger()
        # 0.9.0: who drives (driver_id.py sets it once decided; the clip's .json shows it)
        self.driver: dict[str, Any] | None = None
        self._planner = ClipPlanner(self.s)
        self._road_planner = ClipPlanner(self.s)  # 0.9.9 part 2: road events' clips
        self._road_flushed = threading.Event()
        self._wall0: float | None = None  # wall-clock time of t = 0
        self._next_t = -1.0
        self._frames: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._jobs: queue.Queue[tuple[ClipPlan, list[tuple[float, bytes]]] | None] = queue.Queue()
        self._ring: collections.deque[tuple[float, bytes]] = collections.deque()
        self._notices: queue.Queue[str] = queue.Queue()
        self._threads = [
            threading.Thread(target=self._frame_loop, name="clip-frames", daemon=True),
            threading.Thread(target=self._write_loop, name="clip-writer", daemon=True),
        ]
        for thread in self._threads:
            thread.start()
        self._closed = False

    # --- the camera loop's side: cheap, never waits -------------------------------------

    def wants(self, t: float) -> bool:
        """Is a frame wanted at t? (fps times a second.) Build the Overlay only then."""
        return t >= self._next_t

    def add(self, t: float, image: np.ndarray, overlay: Overlay) -> None:
        """The frame (a reference: the camera gives a new array each time) and its overlay."""
        if self._wall0 is None:
            self._wall0 = time.time() - t
        # 0.75 of the gap, not all of it: a 30 fps camera's frames come every 33.3 ms give
        # or take a millisecond - waiting the full 66.7 ms would sometimes skip to the 3rd
        self._next_t = t + 0.75 / self.s.fps
        self.stats.offered += 1
        if self._frames.qsize() >= self.s.queue_frames:
            self.stats.skipped += 1  # behind: this frame is missing from the clip
            return
        self._frames.put(("frame", (t, image, overlay)))

    def event(self, e: ClipEvent, severity_value: int) -> bool:
        """An alert. True if it gets (or joins) a clip."""
        if not self.trigger.wants(e.number, severity_value, e.reason):
            return False
        self._frames.put(("event", e))  # after the frames before it: the order is kept
        return True

    def road_event(self, e: ClipEvent) -> bool:
        """0.9.9 part 2: a road event (e.prefix "r"). Its clip goes to road_folder."""
        if self.road_folder is None or self._closed:
            return False
        if not self.trigger.wants(e.number, 0, e.reason, e.prefix):
            return False
        self._frames.put(("road_event", e))
        return True

    def finish_road(self, timeout_s: float = 5.0) -> None:
        """0.9.9 part 2: the drive ends - the road clip still collecting is planned now
        (shorter), so its road video can still be asked for before the road program stops."""
        if self._closed or self.road_folder is None:
            return
        self._road_flushed.clear()
        self._frames.put(("road_stop", None))
        self._road_flushed.wait(timeout_s)

    def notices(self) -> list[str]:
        """Lines for the terminal since the last call (clips planned, written)."""
        out = []
        while True:
            try:
                out.append(self._notices.get_nowait())
            except queue.Empty:
                return out

    def close(self, timeout_s: float = 120.0) -> list[str]:
        """The drive ends: the clip still collecting is written (shorter), and the writer
        gets up to timeout_s to finish. What is left stays .avi (--convert)."""
        if self._closed:
            return []
        self._closed = True
        self._frames.put(("stop", None))
        self._threads[0].join(timeout=10.0)
        self._jobs.put(None)
        self._threads[1].join(timeout=timeout_s)
        lines = self.notices()
        if self._threads[1].is_alive():
            lines.append("clips: still converting when the drive ended - finish later with "
                         "python -m dms.clips --convert recordings")  # fmt: skip
        return lines

    def __enter__(self) -> ClipRecorder:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # --- thread "clip-frames" -------------------------------------------------------------

    def _frame_loop(self) -> None:
        while True:
            kind, item = self._frames.get()
            if kind == "stop":
                plan = self._planner.finish()
                if plan is not None:
                    self._send(plan)
                self._finish_road()
                return
            if kind == "road_stop":  # 0.9.9 part 2
                self._finish_road()
                self._road_flushed.set()
                continue
            if kind in ("event", "road_event"):
                planner = self._planner if kind == "event" else self._road_planner
                what = planner.event(item)
                e = item
                if what == "new":
                    self._notices.put(
                        f"  {e.t:7.2f} s   clip: {e.condition} ({e.label}) - "
                        f"{self.s.before_s:g} s before + {self.s.after_s:g} s after"
                    )
                elif what == "joined":
                    self._notices.put(f"  {e.t:7.2f} s   clip: {e.condition} ({e.label}) "
                                      "joins the clip being recorded")  # fmt: skip
                else:
                    self._notices.put(f"  {e.t:7.2f} s   clip: none for {e.condition} - "
                                      f"{self.s.max_per_drive} clips this drive")  # fmt: skip
                continue
            t, image, overlay = item
            start = time.perf_counter()
            try:
                small = draw_frame(image, overlay, self._wall_text(t), self.s)
                ok, jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, self.s.quality])
            except cv2.error:
                ok = False
            if ok:
                self._ring.append((t, jpeg.tobytes()))
                self.stats.frame_ms.append((time.perf_counter() - start) * 1000)
                if len(self.stats.frame_ms) > 2000:
                    del self.stats.frame_ms[:1000]
            plan = self._planner.due(t)
            if plan is not None:
                self._send(plan)
            plan = self._road_planner.due(t)  # 0.9.9 part 2
            if plan is not None:
                self._send_road(plan)
            keep = min(self._planner.keep_after(t), self._road_planner.keep_after(t))
            while self._ring and self._ring[0][0] < keep:
                self._ring.popleft()

    def _send(self, plan: ClipPlan, folder: Path | None = None) -> None:
        """The clip's frames (references to the JPEG bytes, no copy) to the writer."""
        lo, hi = plan.start - TIME_EPSILON, plan.end + TIME_EPSILON
        frames = [(t, j) for t, j in self._ring if lo <= t <= hi]
        self._jobs.put((plan, frames, folder or self.folder))

    def _send_road(self, plan: ClipPlan) -> None:
        """0.9.9 part 2: a road event's driver clip, and the road video's clip asked for."""
        self._send(plan, self.road_folder)
        if self.on_road_plan is not None:
            try:
                self.on_road_plan(plan)
            except Exception as error:  # noqa: BLE001 - a road clip never stops the clips
                self._notices.put(f"  road clip {plan.name}: not asked for ({error})")

    def _finish_road(self) -> None:
        plan = self._road_planner.finish()
        if plan is not None:
            self._send_road(plan)

    def _wall_text(self, t: float) -> str:
        wall = (self._wall0 or time.time() - t) + t
        return datetime.fromtimestamp(wall).strftime("%Y-%m-%d %H:%M:%S")

    # --- thread "clip-writer" -------------------------------------------------------------

    def _write_loop(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            plan, frames, folder = job
            try:
                self._write(plan, frames, folder)
            except (ClipError, OSError, subprocess.SubprocessError) as error:
                self.stats.failed += 1
                self._notices.put(f"  clip {plan.name}: FAILED - {error}")

    def _write(
        self, plan: ClipPlan, frames: list[tuple[float, bytes]], folder: Path | None = None
    ) -> None:
        if len(frames) < 2:
            raise ClipError("fewer than 2 frames (the camera stopped?)")
        start = time.perf_counter()
        folder = folder or self.folder
        folder.mkdir(parents=True, exist_ok=True)
        span = frames[-1][0] - frames[0][0]
        fps = (len(frames) - 1) / span if span > 0 else self.s.fps  # real time, not a guess
        info = clip_info(self.drive, plan, frames, fps, self._wall0, self.encoder)
        if self.driver is not None:  # 0.9.0
            info["driver"] = self.driver
        # not Path.with_suffix: the name "0412.3_PHONE_USE_e7" has a dot of its own
        avi, mp4, json_path = (folder / f"{plan.name}{ext}" for ext in (".avi", ".mp4", ".json"))
        write_avi(self.encoder, [j for _, j in frames], fps, avi)
        info["file"] = avi.name
        if self.encoder.h264:
            avi_to_mp4(self.encoder, avi, mp4, self.s)
            info["file"] = mp4.name
            self.stats.converted += 1
        write_safely(json_path, lambda f: json.dump(info, f, indent=1))
        seconds = time.perf_counter() - start
        self.stats.saved += 1
        self.stats.write_s.append(seconds)
        made = folder / info["file"]
        self.stats.bytes += made.stat().st_size
        if folder != self.folder:
            self.stats.road += 1
        deleted = enforce_limit(self.folder.parent, self.s.max_total_mb * 1e6, {made, json_path})
        self.stats.deleted += len(deleted)
        length = frames[-1][0] - frames[0][0]
        self._notices.put(
            f"  {frames[-1][0]:7.2f} s   clip saved: {made.name} ({length:.0f} s, "
            f"{made.stat().st_size / 1e6:.1f} MB, written in {seconds:.1f} s)"
            + (f" - {len(deleted)} old clip files deleted for space" if deleted else "")
        )

    # --- the report --------------------------------------------------------------------------

    def describe_setup(self) -> str:
        s = self.s
        return (f"{s.before_s:g} s before + {s.after_s:g} s after each alert, "
                f"{s.width}x{s.height} at {s.fps:g} fps, {self.encoder.describe()} -> "
                f"{self.folder}/")  # fmt: skip

    def describe_run(self) -> str:
        st = self.stats
        ms = float(np.median(st.frame_ms)) if st.frame_ms else 0.0
        write = f", {float(np.median(st.write_s)):.1f} s to write one" if st.write_s else ""
        parts = [f"{st.saved} saved ({st.bytes / 1e6:.1f} MB{write})"]
        if st.road:
            parts.append(
                f"{st.road} of them for road events ({self.road_folder.name}/)"
                if self.road_folder is not None
                else f"{st.road} for road events"
            )
        if st.failed:
            parts.append(f"{st.failed} FAILED")
        if self._planner.refused:
            parts.append(f"{self._planner.refused} alerts without a clip (limit)")
        parts.append(f"frames: {ms:.1f} ms each in the clip thread, {st.skipped} of "
                     f"{st.offered} skipped")  # fmt: skip
        if st.deleted:
            parts.append(f"{st.deleted} old clip files deleted for space")
        return "; ".join(parts)


def clip_info(
    drive: str,
    plan: ClipPlan,
    frames: list[tuple[float, bytes]],
    fps: float,
    wall0: float | None,
    encoder: Encoder,
) -> dict[str, Any]:
    """The .json next to the clip."""
    start_wall = None if wall0 is None else datetime.fromtimestamp(wall0 + frames[0][0])
    return {
        "drive": drive,
        "start_t": round(frames[0][0], 2),
        "end_t": round(frames[-1][0], 2),
        "start_time": start_wall.astimezone().isoformat(timespec="seconds") if start_wall else None,
        "frames": len(frames),
        "fps": round(fps, 2),
        "cut_short": plan.cut_short,
        "events": [e.record() for e in plan.events],
        "encoder": encoder.describe(),
    }


# ---------------------------------------------------------------------------------------
# Watching clips: a page for the phone (also used by the live preview)
# ---------------------------------------------------------------------------------------


def clip_list(root: Path) -> list[dict[str, Any]]:
    """Every clip in root/*_clips, newest first, with its .json."""
    out = []
    for video in [p for p in clip_files(root) if p.suffix in (".mp4", ".avi")]:
        info: dict[str, Any] = {}
        meta = video.with_suffix(".json")
        if meta.exists():
            try:
                info = json.loads(meta.read_text())
            except (OSError, json.JSONDecodeError):
                info = {}
        out.append({"path": video, "folder": video.parent.name, "info": info,
                    "mtime": video.stat().st_mtime, "bytes": video.stat().st_size})  # fmt: skip
    return sorted(out, key=lambda c: c["mtime"], reverse=True)


def clips_page(root: Path, prefix: str = "/clips/") -> str:
    """An HTML page: one player per clip, newest first."""
    rows = []
    for c in clip_list(root):
        info, p = c["info"], c["path"]
        events = (
            ", ".join(
                f"{e['condition']} {'R' if e.get('prefix') == 'r' else '#'}{e['number']} "
                f"({e['severity']}"
                + (f", {e['speed_kmh']:.0f} km/h" if e.get("speed_kmh") is not None else "")
                + ")"
                for e in info.get("events", [])
            )
            or p.stem
        )
        when = info.get("start_time") or ""
        url = prefix + html.escape(f"{c['folder']}/{p.name}")
        if p.suffix == ".mp4":
            video = f'<video controls preload="metadata" playsinline src="{url}"></video>'
        else:
            video = f'<p class="dim">.avi, not converted yet: <a href="{url}">download</a></p>'
        rows.append(
            f'<div class="clip"><b>{html.escape(events)}</b><br><span class="dim">'
            f"{html.escape(c['folder'])} &middot; {html.escape(when)} &middot; "
            f"{c['bytes'] / 1e6:.1f} MB</span>{video}</div>"
        )
    body = "\n".join(rows) or '<p class="dim">No clips yet.</p>'
    return CLIPS_HTML.replace("{{rows}}", body)


CLIPS_HTML = """<!doctype html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DMS clips</title><style>
body { background:#0b0f13; color:#e8eef3; font:15px -apple-system,Helvetica,sans-serif;
       margin:10px; }
.clip { background:#141b22; border-radius:8px; padding:8px; margin:0 0 12px 0; }
video { width:100%; margin-top:6px; border-radius:4px; background:#000; }
.dim { color:#8a99a8; font-size:13px; } a { color:#7cc4ff; }
</style></head><body><h3>Event clips <a href="/" class="dim">(live)</a></h3>
{{rows}}
</body></html>"""


def serve_clip_file(handler: BaseHTTPRequestHandler, root: Path, rel: str) -> None:
    """GET /clips/<drive>_clips/<name>: the file, with byte ranges (Safari needs them to
    play a video). Only clip files inside root's *_clips folders: nothing else is served."""
    parts = unquote(rel).split("/")
    if len(parts) != 2 or not parts[0].endswith("_clips") or not CLIP_NAME.match(parts[1]):
        _plain(handler, 404, b"not found")
        return
    path = root / parts[0] / parts[1]
    if not path.is_file() or ".." in parts[0] or "/" in parts[0]:
        _plain(handler, 404, b"not found")
        return
    size = path.stat().st_size
    kind = {".mp4": "video/mp4", ".avi": "video/x-msvideo", ".json": "application/json"}[
        path.suffix
    ]
    start, end = 0, size - 1
    ranged = False
    match = re.match(r"bytes=(\d*)-(\d*)$", handler.headers.get("Range", "") or "")
    if match and (match.group(1) or match.group(2)):
        if match.group(1):
            start = int(match.group(1))
            end = int(match.group(2)) if match.group(2) else size - 1
        else:  # the last N bytes
            start, end = max(0, size - int(match.group(2))), size - 1
        end = min(end, size - 1)
        if start > end:
            handler.send_response(416)
            handler.send_header("Content-Range", f"bytes */{size}")
            handler.end_headers()
            return
        ranged = True
    handler.send_response(206 if ranged else 200)
    handler.send_header("Content-Type", kind)
    handler.send_header("Accept-Ranges", "bytes")
    handler.send_header("Content-Length", str(end - start + 1))
    if ranged:
        handler.send_header("Content-Range", f"bytes {start}-{end}/{size}")
    handler.end_headers()
    try:
        with path.open("rb") as file:
            file.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = file.read(min(256 * 1024, left))
                if not chunk:
                    break
                handler.wfile.write(chunk)
                left -= len(chunk)
    except (BrokenPipeError, ConnectionResetError, TimeoutError):
        pass  # the phone stopped the video: normal


def _plain(handler: BaseHTTPRequestHandler, code: int, body: bytes) -> None:
    handler.send_response(code)
    handler.send_header("Content-Type", "text/plain")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


class ClipsHandler(BaseHTTPRequestHandler):
    """python -m dms.clips --serve: the clip page and the files."""

    server_version = "DMSClips/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    def do_GET(self) -> None:  # noqa: N802
        root: Path = self.server.root  # type: ignore[attr-defined]
        path = self.path.split("?")[0]
        if path in ("/", "/clips", "/clips/"):
            body = clips_page(root).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif path.startswith("/clips/"):
            serve_clip_file(self, root, path[len("/clips/") :])
        else:
            _plain(self, 404, b"not found")


# ---------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------


def check(seconds: float = 30.0) -> tuple[bool, list[str]]:
    """A 30-s test clip from drawn frames: ffmpeg there, how fast each step is."""
    lines = []
    try:
        encoder = find_encoder()
    except ClipError as error:
        return False, [f"ffmpeg   : {error}"]
    lines.append(f"ffmpeg   : {encoder.describe()}")
    s = ClipSettings()
    rng = np.random.default_rng(0)
    base = (rng.random((720, 1280, 3)) * 60 + 60).astype(np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 6)
    n = int(seconds * s.fps)
    jpegs, ms = [], []
    for k in range(n):
        image = base.copy()
        cv2.circle(image, (300 + 20 * (k % 30), 360), 80, (200, 180, 160), -1)
        overlay = Overlay(52.0, ("PHONE_USE",), (560.0, 200.0, 760.0, 450.0),
                          (("phone", 0.81, (600.0, 470.0, 730.0, 715.0)),))  # fmt: skip
        start = time.perf_counter()
        small = draw_frame(image, overlay, "2026-11-16 10:42:03", s)
        jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, s.quality])[1].tobytes()
        ms.append((time.perf_counter() - start) * 1000)
        jpegs.append(jpeg)
    frame_ms = float(np.median(ms))
    lines.append(f"Frames   : {n} at {s.width}x{s.height}, {frame_ms:.1f} ms each (shrink, draw, "
                 f"JPEG) - {frame_ms * s.fps / 10:.1f} % of one core at {s.fps:g} fps")  # fmt: skip
    folder = Path(os.environ.get("TMPDIR", "/tmp")) / f"dms_clip_check_{os.getpid()}"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        avi, mp4 = folder / "0001.0_CHECK_e1.avi", folder / "0001.0_CHECK_e1.mp4"
        start = time.perf_counter()
        write_avi(encoder, jpegs, s.fps, avi)
        avi_s = time.perf_counter() - start
        lines.append(f"Step 1   : .avi in {avi_s:.2f} s ({avi.stat().st_size / 1e6:.1f} MB)")
        ok = True
        if encoder.h264:
            start = time.perf_counter()
            avi_to_mp4(encoder, avi, mp4, s)
            mp4_s = time.perf_counter() - start
            lines.append(f"Step 2   : .mp4 in {mp4_s:.1f} s ({mp4.stat().st_size / 1e6:.1f} MB) - "
                         "one core, lowest priority")  # fmt: skip
            ok = mp4_s < 60.0
        else:
            lines.append("Step 2   : no libx264 - clips stay .avi (VLC plays them, Safari not)")
        ok = ok and frame_ms < 20.0
    except ClipError as error:
        lines.append(f"FAILED   : {error}")
        ok = False
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    lines.append(f"Result   : {'PASS' if ok else 'FAIL'}")
    return ok, lines


def convert(root: Path) -> list[str]:
    """Every .avi without its .mp4 (a power cut, a drive stopped early) -> .mp4."""
    encoder = find_encoder()
    if not encoder.h264:
        return ["no libx264: the clips stay .avi"]
    lines = []
    for avi in [p for p in clip_files(root) if p.suffix == ".avi"]:
        mp4 = avi.with_suffix(".mp4")
        start = time.perf_counter()
        try:
            avi_to_mp4(encoder, avi, mp4, ClipSettings())
        except (ClipError, subprocess.SubprocessError) as error:
            lines.append(f"{avi}: FAILED - {error}")
            continue
        meta = avi.with_suffix(".json")
        if meta.exists():
            try:
                info = json.loads(meta.read_text())
                info["file"] = mp4.name
                write_safely(meta, lambda f, info=info: json.dump(info, f, indent=1))
            except (OSError, json.JSONDecodeError):
                pass
        lines.append(f"{mp4} ({time.perf_counter() - start:.1f} s)")
    return lines or ["nothing to convert"]


def list_clips(root: Path) -> list[str]:
    clips = clip_list(root)
    lines = []
    for c in reversed(clips):
        info = c["info"]
        events = ", ".join(
            f"{e['condition']} #{e['number']} at {e['t']:.1f} s" for e in info.get("events", [])
        )
        lines.append(f"{c['folder']}/{c['path'].name}  {c['bytes'] / 1e6:.1f} MB  {events}")
    total = sum(c["bytes"] for c in clips)
    lines.append(f"{len(clips)} clips, {total / 1e6:.1f} MB")
    return lines


def serve(root: Path, port: int) -> None:
    httpd = ThreadingHTTPServer(("0.0.0.0", port), ClipsHandler)
    httpd.daemon_threads = True
    httpd.root = root  # type: ignore[attr-defined]
    host = socket.gethostname()
    print(f"Clips of {root}/ on http://{host}.local:{port}  (phone, same Wi-Fi; Ctrl+C stops)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m dms.clips",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="test ffmpeg and the speed")
    group.add_argument("--list", type=Path, metavar="FOLDER", help="the clips in FOLDER")
    group.add_argument("--convert", type=Path, metavar="FOLDER", help=".avi -> .mp4")
    group.add_argument("--serve", type=Path, metavar="FOLDER", help="a page for the phone")
    parser.add_argument("--port", type=int, default=8080, help="for --serve (8080)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.check:
        ok, lines = check()
        print("\n".join(lines))
        return 0 if ok else 1
    folder = args.list or args.convert or args.serve
    if not folder.is_dir():
        print(f"ERROR: no folder {folder}", file=sys.stderr)
        return 1
    try:
        if args.list:
            print("\n".join(list_clips(folder)))
        elif args.convert:
            print("\n".join(convert(folder)))
        else:
            serve(folder, args.port)
    except (ClipError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
