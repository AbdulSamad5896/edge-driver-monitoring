"""The road camera as its OWN program (0.9.7 fix 3): record the road, never slow the driver.

Benchmark 3 showed that even without the road model, the road camera INSIDE the driver
monitor cost the driver loop 5.7 points of dropped pictures: Python runs one thread at a
time (the GIL, Global Interpreter Lock), so copying 15 road pictures a second waited in
line with the driver's work (the program went from 100 % to 127 % of one core).

A separate program has its own Python and runs on another of the Pi's 4 cores:

    driver_monitor (as with --road off)          road_record (this program, nice 5)
    ----------------------------------           -------------------------------------
    starts road_record, sends it the drive's  -> waits for time zero on its input
    time zero (the first driver picture)         road camera 15 fps -> RoadRecorder
                                                 (video in 1-minute .mkv + frames.csv)
    the live page's road picture          <-    LIVE/road.jpg twice a second
    the report's road lines               <-    LIVE/status.json every second,
                                                 <drive>_road/summary.json at the end
    0.9.9 part 2: the road model's input  <-    the 640x640 middle of every picture, at
      (--share: shared memory, road_share.py)    full size, into shared memory (0.3 ms)
    0.9.9 part 2: "clip ..." lines        ->    road clips cut from the finished segments
                                                 (road_clips.py; ffmpeg copy, no encoding)
    at the end: "stop" (or SIGTERM)       ->    finishes the last segment and the road
                                                 clips still waiting, exits

You normally never run it yourself - driver_monitor starts it. By hand (testing):

    python -m dms.road_record --prefix recordings/test --seconds 20
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2

from dms.camera import CameraError, open_camera
from dms.cpu_cores import ROAD_CORES, online, pin
from dms.road_clips import ClipJob, RoadClipError, cut, plan_pieces, read_frames, ready
from dms.road_geometry import CALIBRATION_PATH, lens_of, load_calibration
from dms.road_part import road_camera_settings
from dms.road_recorder import RecorderError, RecorderSettings, RoadRecorder
from dms.road_share import CropShare, crop_origin

DEFAULT_LIVE_DIR = Path("/dev/shm/dms-road") if Path("/dev/shm").is_dir() else None
PICTURE_EVERY_S = 0.5  # the live page's road picture: twice a second
STATUS_EVERY_S = 1.0
CLIP_CHECK_S = 2.0  # 0.9.9 part 2: how often a waiting road clip looks for its segments
CLIPS_AT_END_S = 12.0  # the most time the road clips still waiting may take at the end


def default_live_dir() -> Path:
    return DEFAULT_LIVE_DIR or Path(tempfile.gettempdir()) / "dms-road"


def write_atomic(path: Path, data: bytes) -> None:
    """Write next to the file, then rename: a reader never sees half a file."""
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


class Recorder:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.stop = threading.Event()
        self.zero_ns: int | None = args.zero_ns
        self.frames = 0
        self.first_t: float | None = None
        self.last_t: float | None = None
        self.picture_id = 0
        self.error: str | None = None
        self.video_off: str | None = None
        self.started = time.monotonic()
        # 0.9.9 part 2: the road model's picture (shared memory) and the road clips
        self.share: CropShare | None = None
        self.share_off: str | None = None
        self.origin: tuple[int, int] | None = None
        self.clip_jobs: list[ClipJob] = []
        self.clip_lock = threading.Lock()
        self.clips_made = 0
        self.clips_failed = 0
        self.recording_done = threading.Event()

    # --- the parent's commands (one per line on the input) ------------------------------
    def listen(self) -> None:
        for line in sys.stdin:
            word = line.strip()
            if word == "stop":
                break
            if word.isdigit() and self.zero_ns is None:
                self.zero_ns = int(word)
            elif word.startswith("clip"):  # 0.9.9 part 2: a road clip to cut
                try:
                    job = ClipJob.parse(line)
                except (RoadClipError, ValueError) as error:
                    print(f"NOTICE: road clip refused: {error}", flush=True)
                else:
                    with self.clip_lock:
                        self.clip_jobs.append(job)
        self.stop.set()  # "stop", or the parent went away (end of input)

    # --- 0.9.9 part 2: the road clips ------------------------------------------------------
    def clip_loop(self, recorder: RoadRecorder | None) -> None:
        """Cut each road clip once the segments it needs are finished (thread "road-clips")."""
        while not self.recording_done.wait(CLIP_CHECK_S):
            self.cut_ready(recorder, done=False)

    def cut_ready(self, recorder: RoadRecorder | None, done: bool, until: float = 0.0) -> None:
        with self.clip_lock:
            jobs = list(self.clip_jobs)
        if not jobs:
            return
        if recorder is None or recorder.ffmpeg is None:
            with self.clip_lock:
                self.clip_jobs = []
            why = self.video_off or "no road video"
            for job in jobs:
                print(f"NOTICE: road clip {job.name}: none - {why}", flush=True)
            return
        folder = recorder.folder
        s = recorder.settings
        per_segment = round(s.fps * s.segment_s)
        frames = read_frames(folder)
        for job in jobs:
            if until and time.monotonic() > until:
                print(f"NOTICE: road clip {job.name}: not cut - out of time at the end of the "
                      f"drive", flush=True)  # fmt: skip
            else:
                pieces = plan_pieces(frames, job.start_t, job.end_t, per_segment)
                if not ready(pieces, folder, done):
                    continue  # its last minute is still being recorded: next time
                try:
                    mp4 = cut(recorder.ffmpeg, recorder.nice, folder, job, frames, s.fps,
                              per_segment)  # fmt: skip
                except (RoadClipError, OSError) as error:
                    self.clips_failed += 1
                    print(f"NOTICE: road clip {job.name}: FAILED - {error}", flush=True)
                else:
                    self.clips_made += 1
                    size = mp4.stat().st_size / 1e6
                    print(f"NOTICE: road clip saved: {mp4.name} ({job.end_t - job.start_t:.0f} s,"
                          f" {size:.1f} MB)", flush=True)  # fmt: skip
            with self.clip_lock:
                self.clip_jobs.remove(job)

    # --- 0.9.9 part 2: the road model's picture -------------------------------------------
    def open_share(self, lens: str) -> None:
        if self.args.share is None:
            return
        try:
            self.share = CropShare.attach(self.args.share)
            self.share.set_lens(lens)
        except (OSError, ValueError) as error:
            self.share_off = f"cannot open the shared memory ({error})"
            print(f"NOTICE: road model picture off: {self.share_off}", flush=True)
            self.share = None

    def share_picture(self, image, timestamp_ns: int, center: tuple[float, float]) -> None:
        if self.share is None:
            return
        try:
            if self.origin is None:
                height, width = image.shape[:2]
                self.origin = crop_origin(width, height, *center)
            self.share.write(image, self.frames, timestamp_ns, *self.origin)
        except (ValueError, OSError, BufferError) as error:
            self.share_off = str(error)
            print(f"NOTICE: road model picture off: {error}", flush=True)
            self.share.close()
            self.share = None

    def run(self) -> int:
        a = self.args
        calibration = load_calibration(a.calibration)
        camera = open_camera(road_camera_settings(rotate_180=calibration.rotate_180), a.simulated)
        live = a.live_dir
        live.mkdir(parents=True, exist_ok=True)
        for old in (live / "road.jpg", live / "status.json"):
            old.unlink(missing_ok=True)
        folder = a.prefix.with_name(f"{a.prefix.name}_road")
        try:
            camera.start()
        except CameraError as error:
            print(f"ERROR: road camera: {error}", flush=True)
            return 1
        model = getattr(camera, "model_name", "")
        lens = lens_of(model) if model and model != "unknown camera" else calibration.lens
        recorder = None
        if a.video == "on":
            recorder = RoadRecorder(folder, RecorderSettings(min_free_gb=a.min_free_gb))
            try:
                recorder.start()
            except RecorderError as error:
                self.video_off = str(error)
                recorder = None
                print(f"NOTICE: Road video off: {error}", flush=True)
            else:
                rs = recorder.settings
                info = {
                    "model": model or camera.describe(),
                    "lens": lens,
                    "width": rs.width,
                    "height": rs.height,
                    "fps": rs.fps,
                    "rotate_180": calibration.rotate_180,
                }
                (folder / "camera.json").write_text(json.dumps(info, indent=2) + "\n")
        if recorder is not None:
            video = recorder.describe()
        else:
            video = f"off ({self.video_off or '--video off'})"
        self.open_share(lens)  # 0.9.9 part 2
        clip_thread = threading.Thread(
            target=self.clip_loop, args=(recorder,), name="road-clips", daemon=True
        )
        clip_thread.start()
        center = (calibration.center_x, calibration.horizon_y)
        print(f"READY {camera.describe()}\t{video}\t{a.cores}", flush=True)
        next_picture = next_status = 0.0
        deadline = None if a.seconds is None else time.monotonic() + a.seconds
        try:
            while not self.stop.is_set():
                if deadline is not None and time.monotonic() >= deadline:
                    break
                frame = camera.read()
                if self.zero_ns is None:
                    continue  # the driver loop has not started yet
                t = (frame.timestamp_ns - self.zero_ns) / 1e9
                self.frames += 1
                self.first_t = t if self.first_t is None else self.first_t
                self.last_t = t
                if recorder is not None:
                    recorder.offer(frame.image, t, frame.timestamp_ns)
                    if recorder.error is not None:
                        self.video_off = recorder.error
                        print(f"NOTICE: Road video off: {recorder.error}", flush=True)
                        recorder.close()
                        recorder = None
                self.share_picture(frame.image, frame.timestamp_ns, center)  # 0.9.9 part 2
                now = time.monotonic()
                if now >= next_picture:
                    next_picture = now + PICTURE_EVERY_S
                    small = cv2.resize(frame.image, (640, 360), interpolation=cv2.INTER_AREA)
                    ok, jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    if ok:
                        write_atomic(live / "road.jpg", jpeg.tobytes())
                        self.picture_id += 1
                if now >= next_status:
                    next_status = now + STATUS_EVERY_S
                    self.write_status(live, recorder)
        except CameraError as error:
            self.error = f"road camera: {error}"
            print(f"NOTICE: ROAD CAMERA OFF - {error}", flush=True)
        finally:
            camera.stop()
            if recorder is not None:
                recorder.close()
            self.recording_done.set()  # 0.9.9 part 2: every segment is finished now
            clip_thread.join(timeout=CLIP_CHECK_S + 5)
            self.cut_ready(recorder, done=True, until=time.monotonic() + CLIPS_AT_END_S)
            if self.share is not None:
                self.share.close()
            self.write_status(live, recorder, final=True)
            self.write_summary(folder, recorder, camera.describe())
        return 0

    def camera_fps(self) -> float | None:
        if self.first_t is None or self.last_t is None or self.last_t <= self.first_t:
            return None
        return (self.frames - 1) / (self.last_t - self.first_t)

    def write_status(self, live: Path, recorder: RoadRecorder | None, final: bool = False) -> None:
        fps = self.camera_fps()
        status = {
            "on": self.error is None and not final,
            "error": self.error,
            "camera_fps": None if fps is None else round(fps, 1),
            "model_fps": None,
            "calibrated": None,
            "picture_id": self.picture_id,
            "frames": self.frames,
            "video_error": self.video_off,
            "ffmpeg_pid": recorder.pid if recorder is not None else None,
        }
        if recorder is not None:
            status["video_mb"] = round(recorder.size_mb())
            status["video_dropped"] = recorder.dropped
        write_atomic(live / "status.json", json.dumps(status).encode())

    def write_summary(self, folder: Path, recorder: RoadRecorder | None, camera: str) -> None:
        # 0.9.9 part 2: also when the video is off (no disk space): the report needs it
        folder.mkdir(parents=True, exist_ok=True)
        fps = self.camera_fps()
        summary = {
            "camera": camera,
            "frames": self.frames,
            "camera_fps": fps,
            "video": recorder.describe_run() if recorder is not None else None,
            "video_drop_percent": recorder.drop_percent() if recorder is not None else None,
            "video_off": self.video_off,
            "error": self.error,
            "model_picture": None
            if self.share is None and self.share_off is None
            else {
                "written": self.share.written if self.share is not None else None,
                "off": self.share_off,
                "crop_origin": list(self.origin) if self.origin is not None else None,
            },
            "road_clips": {"made": self.clips_made, "failed": self.clips_failed},
            "cpu_s": time.process_time(),
            "wall_s": time.monotonic() - self.started,
        }
        (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="0.9.7 fix 3: the road camera's own program")
    parser.add_argument("--prefix", type=Path, required=True, help="e.g. recordings/drive42")
    parser.add_argument("--video", choices=("on", "off"), default="on")
    parser.add_argument("--zero-ns", type=int, help="time zero now (else read from the input)")
    parser.add_argument("--seconds", type=float, help="stop after this long (testing)")
    parser.add_argument("--live-dir", type=Path, default=default_live_dir())
    parser.add_argument("--calibration", type=Path, default=CALIBRATION_PATH)
    parser.add_argument("--simulated", action="store_true", help="FakeCamera (tests)")
    parser.add_argument("--nice", type=int, default=5, help="lower priority than the driver")
    parser.add_argument("--min-free-gb", type=float, default=20.0, help=argparse.SUPPRESS)
    parser.add_argument("--no-pin", dest="pin", action="store_false", help="any CPU core")
    parser.add_argument(
        "--share", help="0.9.9 part 2: shared memory for the road model's picture (road_share)"
    )
    args = parser.parse_args(argv)
    if args.nice:
        try:
            os.nice(args.nice)
        except OSError:
            pass
    args.cores = "not pinned"
    if args.pin and len(online()) >= 2:  # fix 4: core 0, before any thread or ffmpeg starts
        args.cores = pin(ROAD_CORES)
    if args.seconds is not None and args.zero_ns is None:
        args.zero_ns = time.monotonic_ns()  # by hand: start the clock now
    recorder = Recorder(args)
    signal.signal(signal.SIGTERM, lambda *_: recorder.stop.set())
    signal.signal(signal.SIGINT, lambda *_: recorder.stop.set())
    if args.seconds is None:
        threading.Thread(target=recorder.listen, name="commands", daemon=True).start()
    try:
        return recorder.run()
    except (ValueError, OSError) as error:
        print(f"ERROR: {error}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
