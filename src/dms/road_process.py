"""The driver monitor's side of the road camera program (0.9.7 fix 3).

driver_monitor talks to `python -m dms.road_record` (a separate program, see that file)
through this small class. It looks like the road part to the rest of the driver monitor
(the live page, the report), but all the road work happens in the other program:

    start()      starts road_record and returns AT ONCE: the driver loop never waits for
                 the road camera. Its "READY" line (or an error) arrives as a notice;
                 no READY within 15 s = the road program is stopped and reported
    set_zero()   sends the drive's time zero (the first driver picture's timestamp)
    status()     LIVE/status.json   (the live page, every second)
    next_jpeg()  LIVE/road.jpg      (the live page's road picture, twice a second)
    close()      "stop", waits for the last segment, reads <drive>_road/summary.json

What the driver loop itself does for the road: nothing, except one line to the other
program at the first picture. So with --road-detect off, the driver monitor's process
works exactly as with --road off.

0.9.9 part 2: with --road-detect spare (the default) the road program also puts the newest
road picture's 640x640 middle into shared memory (share=..., road_share.py) for the road
model, which runs in the driver monitor's spare time (road_lane.py); request_clip() asks
it for a road clip (road_clips.py).
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from dms.road_record import default_live_dir

READY_TIMEOUT_S = 15.0  # the camera and ffmpeg start in about 1-2 s


class RoadProcess:
    def __init__(
        self,
        prefix: Path,
        video: bool = True,
        simulated: bool = False,
        live_dir: Path | None = None,
        calibration: Path | None = None,
        min_free_gb: float | None = None,
        share: str | None = None,
    ) -> None:
        self.prefix = Path(prefix)
        self.folder = self.prefix.with_name(f"{self.prefix.name}_road")
        self.live_dir = live_dir or default_live_dir()
        command = [sys.executable, "-m", "dms.road_record", "--prefix", str(self.prefix)]
        command += ["--live-dir", str(self.live_dir), "--video", "on" if video else "off"]
        if simulated:
            command.append("--simulated")
        if calibration is not None:
            command += ["--calibration", str(calibration)]
        if min_free_gb is not None:  # tests: the Pi's /tmp is a small RAM disk
            command += ["--min-free-gb", f"{min_free_gb:g}"]
        if share is not None:  # 0.9.9 part 2: the road model's picture
            command += ["--share", share]
        self.command = command
        self._write_lock = threading.Lock()  # set_zero (driver loop), request_clip (clips)
        self.clips_asked = 0
        self.model_note = "model off"  # 0.9.9 part 2: driver_monitor says where the model runs
        self.live: Any = None  # step 5: the live road model (road_lane.LiveRoad), for the page
        self._process: subprocess.Popen[str] | None = None
        self._lines: list[str] = []
        self._notices: list[str] = []
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self.error: str | None = None
        self.camera_text = "road camera (separate program)"
        self.video_text = ""
        self.viewers = 0  # the live page counts here; road_record always makes its picture
        self._zero_sent = False
        self._zero_ns = 0
        self._status: dict[str, Any] = {}
        self._status_at = 0.0
        self.summary: dict[str, Any] = {}
        self._closed = False

    # --- start and stop -------------------------------------------------------------------
    def start(self) -> bool:
        """Start the road program. False only if it cannot even be started."""
        try:
            self._process = subprocess.Popen(
                self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, bufsize=1,
            )  # fmt: skip
        except OSError as error:
            self.error = f"could not start the road program ({error})"
            return False
        threading.Thread(target=self._read_output, name="road-output", daemon=True).start()
        threading.Thread(target=self._watch_start, name="road-start", daemon=True).start()
        return True

    def _watch_start(self) -> None:
        """No READY in time: stop the road program (the driver monitor goes on)."""
        if self._ready.wait(READY_TIMEOUT_S) and self.error is None:
            return
        if self.error is None:
            self.error = f"the road program did not start in {READY_TIMEOUT_S:g} s"
        with self._lock:
            self._notices.append(f"ROAD CAMERA OFF - {self.error}. The driver monitor goes on.")
        self._kill()

    def wait_ready(self, timeout_s: float = READY_TIMEOUT_S + 5) -> bool:
        """For tests and tools: True once READY, False on an error or a timeout."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.error is not None:
                return False
            if self._ready.is_set() and self.error is None:
                return True
            time.sleep(0.05)
        return False

    def _kill(self) -> None:
        process = self._process
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)

    def _read_output(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        for raw in self._process.stdout:
            line = raw.rstrip("\n")
            if line.startswith("READY "):
                camera, _, rest = line[6:].partition("\t")
                video, _, cores = rest.partition("\t")
                self.camera_text, self.video_text = camera, video
                self._ready.set()
                where = f"; on {cores}" if cores and cores != "not pinned" else ""
                with self._lock:
                    self._notices.append(f"Road camera ready: {camera}; video {video}{where}")
            elif line.startswith("ERROR: "):
                self.error = line[7:]
                self._ready.set()
                with self._lock:
                    self._notices.append(f"ROAD CAMERA OFF - {self.error}")
            elif line.startswith("NOTICE: "):
                with self._lock:
                    self._notices.append(line[8:])
            elif line.strip():
                with self._lock:
                    self._lines.append(line)
        if not self._ready.is_set():  # it ended before it was ready
            self.error = self.error or "the road program ended at once: " + " / ".join(
                self._lines[-3:]
            )
            self._ready.set()

    def set_zero(self, timestamp_ns: int) -> None:
        if self._zero_sent or self._process is None or self._process.stdin is None:
            return
        self._zero_sent, self._zero_ns = True, timestamp_ns
        self._send(f"{timestamp_ns}")

    def _send(self, line: str) -> bool:
        process = self._process
        if process is None or process.stdin is None or self._closed:
            return False
        with self._write_lock:
            try:
                process.stdin.write(line + "\n")
                process.stdin.flush()
                return True
            except (BrokenPipeError, OSError, ValueError):
                return False

    def request_clip(self, line: str) -> bool:
        """0.9.9 part 2: ask the road program for a road clip (road_clips.ClipJob.line())."""
        sent = self._send(line)
        self.clips_asked += sent
        return sent

    @property
    def zero_ns(self) -> int:
        return self._zero_ns

    def _stop_process(self, timeout_s: float = 20.0) -> None:
        process = self._process
        if process is None or process.poll() is not None:
            return
        with self._write_lock:
            try:
                if process.stdin is not None:
                    process.stdin.write("stop\n")
                    process.stdin.close()
            except (BrokenPipeError, OSError, ValueError):
                pass
        try:
            process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

    def close(self) -> list[str]:
        if not self._closed:
            self._stop_process()
            self._closed = True
            path = self.folder / "summary.json"
            if path.is_file():
                try:
                    self.summary = json.loads(path.read_text())
                except ValueError:
                    self.summary = {}
        return self.notices()

    def notices(self) -> list[str]:
        with self._lock:
            out, self._notices = self._notices, []
        return out

    @property
    def stopping(self) -> bool:
        return self._closed or (self._process is not None and self._process.poll() is not None)

    # --- the live page -------------------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        now = time.monotonic()
        if now - self._status_at >= 0.5:
            self._status_at = now
            try:
                self._status = json.loads((self.live_dir / "status.json").read_text())
            except (OSError, ValueError):
                pass
        out = dict(self._status) or {"on": False}
        if self.error:
            out["on"], out["error"] = False, self.error
        out["model_fps"] = None
        live = self.live
        if live is not None and out.get("on", True):  # step 5: the road model's numbers
            try:
                out.update(live.status())
            except Exception:  # noqa: BLE001 - the page must never stop the drive
                pass
        return out

    def next_jpeg(self, after_id: int, timeout_s: float = 1.0) -> tuple[bytes | None, int]:
        deadline = time.monotonic() + timeout_s
        path = self.live_dir / "road.jpg"
        while time.monotonic() < deadline and not self.stopping:
            try:
                stamp = path.stat().st_mtime_ns
            except OSError:
                stamp = 0
            if stamp and stamp != after_id:
                try:
                    return path.read_bytes(), stamp
                except OSError:
                    pass
            time.sleep(0.1)
        return None, after_id

    # --- the Pi's health ------------------------------------------------------------------------
    @property
    def pid(self) -> int | None:
        return self._process.pid if self._process is not None else None

    def ffmpeg_pid(self) -> int | None:
        value = self.status().get("ffmpeg_pid")
        return int(value) if value else None

    # --- the report -----------------------------------------------------------------------------
    def judge(self, health_problems: list[str] | None = None) -> tuple[bool, str]:
        s = self.summary
        if self.error:
            return False, f"the road program: {self.error}"
        if not s:
            return False, "the road program left no summary (was it killed?)"
        if s.get("error"):
            return False, f"the road camera stopped: {s['error']}"
        if (s.get("frames") or 0) < 2:
            return False, "no road pictures"
        problems = list(health_problems or [])
        if s.get("video_off"):
            problems.append(f"road video off: {s['video_off']}")
        drop = s.get("video_drop_percent")
        if drop is not None and drop > 1.0:
            problems.append(f"road video dropped {drop:.1f} % (max 1 %)")
        if problems:
            return False, "; ".join(problems)
        return True, f"the road camera and its video kept up (own program, {self.model_note})"

    def report_rows(self, health_problems: list[str] | None = None) -> list[tuple[str, str]]:
        s = self.summary
        rows = [("Road camera", f"{self.camera_text} (own program)")]
        fps = s.get("camera_fps")
        frames = s.get("frames", 0)
        rows.append(("Road pictures", f"{frames} at {fps:.1f} fps" if fps else f"{frames}"))
        if s.get("video"):
            rows.append(("Road video", s["video"]))
        elif s.get("video_off"):
            rows.append(("Road video", f"OFF - {s['video_off']}"))
        if s.get("wall_s"):
            share = 100.0 * s.get("cpu_s", 0.0) / s["wall_s"]
            rows.append(("Road program", f"{share:.0f} % of one core (not counting ffmpeg)"))
        clips = s.get("road_clips") or {}
        if self.clips_asked or clips.get("made") or clips.get("failed"):  # 0.9.9 part 2
            rows.append(
                (
                    "Road clips",
                    f"{clips.get('made', 0)} cut of {self.clips_asked} asked"
                    + (f", {clips['failed']} FAILED" if clips.get("failed") else ""),
                )
            )
        passed, reason = self.judge(health_problems)
        rows.append(("Road result", f"{'PASS' if passed else 'FAIL'} - {reason}"))
        return rows
