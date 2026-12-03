"""Continuous road video (update 0.9.7): every road picture, in 1-minute files.

Why record everything? The road events of 0.9.8+ (following distance, rolling stops, ...)
must be tested on YOUR drives before they are trusted - and a test needs the video. Later
it is also what a dashcam is for: the minute before a crash.

    road camera thread                 this module (thread "road-video")      ffmpeg (its own
    ------------------                 ---------------------------------      process, nice 19)
    picture 1280x720, 15 a second  ->  queue (max 2 s)  ->  BGR -> YUV 4:2:0  ->  H.264 ->
      offer(): never waits; a full       (OpenCV, about 2 ms)     pipe            seg_00000.mkv
      queue drops the picture and                                                   seg_00001.mkv
      counts it                                                                     ...

The Pi 5 has no video encoder chip, so H.264 is made by the CPU (libx264). Raspberry Pi
measured 1920x1080 at 30 fps with the fastest preset at about 65 % of ONE core; our
1280x720 at 15 fps is about a fifth of that work: some 15 % of one core, in a separate
process at the lowest priority (nice 19) - the driver monitor's threads always go first.

Files, in recordings/<drive>_road/:
    seg_00000.mkv ...  one minute each (900 pictures). Matroska (.mkv) survives a power cut:
                       everything written before the cut still plays.
    frames.csv         picture number, drive time t, camera timestamp - picture n is in
                       segment n // 900, at position n % 900 (a key picture every second,
                       so each minute starts cleanly)
    segments.csv       ffmpeg's own list of the finished segments

Disk: recordings stop when less than min_free_gb is free, and the oldest road segments
are deleted while all road videos together exceed max_total_gb.
"""

from __future__ import annotations

import csv
import os
import queue
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from dms.metrics import RunningStats

SEGMENT_FRAMES_PER_S = 60  # seconds per segment


@dataclass(frozen=True)
class RecorderSettings:
    width: int = 1280
    height: int = 720
    fps: float = 15.0
    crf: int = 23  # H.264 quality: lower = better and bigger (23 is ffmpeg's default)
    preset: str = "ultrafast"  # the least CPU per picture
    segment_s: int = 60
    queue_s: float = 2.0  # pictures the queue holds before dropping: 2 seconds' worth
    max_total_gb: float = 150.0  # all road videos together (1 TB SSD: plenty left)
    min_free_gb: float = 20.0  # never fill the disk


class RecorderError(RuntimeError):
    """The road video cannot be recorded (no ffmpeg, no disk). The drive goes on."""


def road_folders(recordings: Path) -> list[Path]:
    return sorted(p for p in recordings.glob("*_road") if p.is_dir())


def road_bytes(recordings: Path) -> int:
    return sum(f.stat().st_size for d in road_folders(recordings) for f in d.glob("seg_*.mkv"))


def trim_old_segments(recordings: Path, max_total_gb: float, keep: Path | None = None) -> int:
    """Delete the oldest road segments while all together exceed max_total_gb. Returns how
    many were deleted. The folder `keep` (this drive) is never touched."""
    limit = max_total_gb * 1e9
    total = road_bytes(recordings)
    deleted = 0
    if total <= limit:
        return 0
    segments = sorted(
        (f for d in road_folders(recordings) if d != keep for f in d.glob("seg_*.mkv")),
        key=lambda f: f.stat().st_mtime,
    )
    for segment in segments:
        if total <= limit:
            break
        size = segment.stat().st_size
        segment.unlink(missing_ok=True)
        total -= size
        deleted += 1
    return deleted


def ffmpeg_command(ffmpeg: str, folder: Path, s: RecorderSettings, nice: str | None) -> list[str]:
    """The ffmpeg command line: raw YUV pictures from the pipe -> H.264 -> 1-minute .mkv."""
    gop = round(s.fps)  # a key picture every second
    head = [nice, "-n", "19"] if nice else []
    return [
        *head, ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
        "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{s.width}x{s.height}",
        "-framerate", f"{s.fps:g}", "-i", "pipe:0",
        "-an", "-c:v", "libx264", "-preset", s.preset, "-crf", str(s.crf),
        "-threads", "1", "-g", str(gop), "-keyint_min", str(gop), "-sc_threshold", "0",
        "-f", "segment", "-segment_time", str(s.segment_s), "-segment_format", "matroska",
        "-reset_timestamps", "1",
        "-segment_list", str(folder / "segments.csv"), "-segment_list_type", "csv",
        str(folder / "seg_%05d.mkv"),
    ]  # fmt: skip


class RoadRecorder:
    """Writes the road pictures to video. start(), offer() 15 times a second, close()."""

    def __init__(self, folder: Path, settings: RecorderSettings | None = None) -> None:
        self.folder = Path(folder)
        self.settings = settings or RecorderSettings()
        self.ffmpeg = shutil.which("ffmpeg")
        self.nice = shutil.which("nice")
        self._queue: queue.Queue[tuple[np.ndarray, float, int] | None] = queue.Queue(
            maxsize=max(1, round(self.settings.queue_s * self.settings.fps))
        )
        self._process: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._frames_file = None
        self._frames_csv = None
        self.written = 0
        self.dropped = 0
        self.convert_ms = RunningStats()
        self.error: str | None = None
        self.deleted_old = 0
        self.started_at = 0.0

    @property
    def pid(self) -> int | None:
        return self._process.pid if self._process is not None else None

    def start(self) -> None:
        if self.ffmpeg is None:
            raise RecorderError("no ffmpeg - install it: sudo apt install -y ffmpeg")
        recordings = self.folder.parent
        recordings.mkdir(parents=True, exist_ok=True)
        free_gb = shutil.disk_usage(recordings).free / 1e9
        if free_gb < self.settings.min_free_gb:
            raise RecorderError(
                f"only {free_gb:.0f} GB free (needs {self.settings.min_free_gb:g}) - "
                "road video is off; delete old recordings/*_road folders"
            )
        self.deleted_old = trim_old_segments(recordings, self.settings.max_total_gb, self.folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        command = ffmpeg_command(self.ffmpeg, self.folder, self.settings, self.nice)
        try:
            self._process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
            )
        except OSError as error:
            raise RecorderError(f"could not start ffmpeg ({error})") from error
        self._frames_file = (self.folder / "frames.csv").open("w", newline="", encoding="utf-8")
        self._frames_csv = csv.writer(self._frames_file)
        self._frames_csv.writerow(["frame", "segment", "t", "timestamp_ns"])
        self.started_at = time.monotonic()
        self._thread = threading.Thread(target=self._write, name="road-video", daemon=True)
        self._thread.start()

    def offer(self, image: np.ndarray, t: float, timestamp_ns: int) -> bool:
        """Hand over one picture (a reference). Never waits: full queue = dropped picture."""
        if self.error is not None or self._thread is None:
            return False
        try:
            self._queue.put_nowait((image, t, timestamp_ns))
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def _write(self) -> None:
        s = self.settings
        per_segment = round(s.fps * s.segment_s)
        assert self._process is not None and self._process.stdin is not None
        pipe = self._process.stdin
        while True:
            item = self._queue.get()
            if item is None:
                break
            image, t, timestamp_ns = item
            try:
                start = time.perf_counter()
                if image.shape[1] != s.width or image.shape[0] != s.height:
                    image = cv2.resize(image, (s.width, s.height), interpolation=cv2.INTER_AREA)
                yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV_I420)
                self.convert_ms.add((time.perf_counter() - start) * 1000)
                pipe.write(yuv.tobytes())
            except (BrokenPipeError, OSError, ValueError, cv2.error) as error:
                self.error = f"road video stopped ({error}){self._ffmpeg_message()}"
                break
            assert self._frames_csv is not None
            self._frames_csv.writerow(
                [self.written, self.written // per_segment, f"{t:.3f}", timestamp_ns]
            )
            self.written += 1
            if self.written % round(s.fps) == 0 and self._frames_file is not None:
                self._frames_file.flush()  # at most one second of the list lost at a cut
        # a stopped writer must not block offer(): empty the queue
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def _ffmpeg_message(self) -> str:
        if self._process is None or self._process.poll() is None or self._process.stderr is None:
            return ""
        text = self._process.stderr.read().decode("utf-8", "replace").strip()
        return f": {text.splitlines()[-1]}" if text else ""

    def close(self, timeout_s: float = 15.0) -> None:
        """Write what is queued, finish the last segment, and stop ffmpeg."""
        if self._thread is not None:
            try:
                self._queue.put(None, timeout=timeout_s)
            except queue.Full:
                pass
            self._thread.join(timeout=timeout_s)
            self._thread = None
        if self._process is not None:
            try:
                if self._process.stdin is not None:
                    self._process.stdin.close()
            except OSError:
                pass
            try:
                self._process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=5)
            self._process = None
        if self._frames_file is not None:
            self._frames_file.close()
            self._frames_file = None

    def segments(self) -> list[Path]:
        return sorted(self.folder.glob("seg_*.mkv"))

    def size_mb(self) -> float:
        return sum(f.stat().st_size for f in self.segments()) / 1e6

    def drop_percent(self) -> float:
        offered = self.written + self.dropped
        return 100.0 * self.dropped / offered if offered else 0.0

    def describe(self) -> str:
        s = self.settings
        return (
            f"H.264 {s.width}x{s.height} at {s.fps:g} fps ({s.preset}, crf {s.crf}, 1 thread, "
            f"nice 19), {s.segment_s} s segments -> {self.folder}/"
        )

    def describe_run(self) -> str:
        minutes = self.written / self.settings.fps / 60
        text = (
            f"{self.written} pictures ({minutes:.1f} min) in {len(self.segments())} segments, "
            f"{self.size_mb():.0f} MB; dropped {self.dropped} ({self.drop_percent():.1f} %); "
            f"convert {self.convert_ms.mean:.1f} ms each"
        )
        if self.deleted_old:
            text += f"; {self.deleted_old} old segments deleted (disk limit)"
        if self.error:
            text += f"; ERROR: {self.error}"
        return text


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path if path.exists() else Path(os.getcwd())).free / 1e9
