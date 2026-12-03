"""The road camera inside the driver monitor (update 0.9.7): see, measure, record - no alarms.

Samsara's dual-facing dash cams watch the driver AND the road. Ours now does too:

    driver camera (30 fps) --> the driver loop, exactly as before (face, objects, events, ...)

    road camera (15 fps) --> thread "road-camera" --+--> RoadRecorder: every picture to video
                                                    |
                                                    +--> the newest picture only
                                                           |
                            thread "road-model" <----------+   up to 10 a second:
                              yolov8s on the Hailo-8 (the same COCO model as the phone check,
                              a second copy, at a LOWER priority than the driver's models)
                              -> cars, trucks, buses, motorcycles, people, bicycles,
                                 traffic lights, stop signs
                              -> distance (road_geometry.py) and "in our lane"
                              -> recordings/<drive>_road.csv + _road_objects.csv
                              -> the live page's road picture (only while you watch it)

Why threads inside the driver monitor, not a second program? HailoRT lets ONE program own
the Hailo-8 (hailo_runtime.py opens one "virtual device" with a scheduler); a second
program would need HailoRT's multi-process service - a system change. In one program the
scheduler simply takes turns between all the models.

The safety rule - the road part must never hurt the driver part:
    * every road thread runs inside a watchdog: ANY error switches the road part off, prints
      one line, and the driver monitor goes on as if there were no road camera
    * the road model has a lower scheduler priority (hailo_runtime.PRIORITY_ROAD)
    * the video is encoded by ffmpeg in its own process at the lowest priority (nice 19)
    * the road picture for the live page is only drawn while someone watches it
    * nothing here raises an alarm in 0.9.7: the road events come in 0.9.8, after they
      have been tested on your recorded drives

Time: every road picture gets the same drive time t as the driver camera's pictures (both
cameras stamp their pictures with the same clock), so the two can be lined up later.
"""

from __future__ import annotations

import csv
import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from dms.camera import CameraError, FrameSource
from dms.metrics import RunningStats
from dms.object_detection import ObjectDetector
from dms.road_geometry import (
    VEHICLE_LABELS,
    RoadCalibration,
    RoadObject,
    lead_vehicle,
    lens_of,
    road_objects,
)
from dms.road_recorder import RecorderError, RoadRecorder

DEFAULT_ROAD_MODEL = Path("models/yolov8s.hef")


@dataclass(frozen=True)
class RoadSettings:
    camera_fps: float = 15.0
    detect_fps: float = 10.0  # the most model runs per second (fewer if the chip is busy)
    score_threshold: float = 0.30
    preview_fps: float = 5.0
    preview_width: int = 640
    min_detect_fps: float = 9.0  # the 0.9.7 gate: the model must keep up this rate


class RoadPart:
    """The road camera, its model, its video and its log. start(), set_zero(), close()."""

    def __init__(
        self,
        camera: FrameSource,
        detector: ObjectDetector | None,
        calibration: RoadCalibration,
        prefix: Path | None,
        settings: RoadSettings | None = None,
        recorder: RoadRecorder | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.camera = camera
        self.detector = detector
        self.calibration = calibration
        self.prefix = prefix
        self.settings = settings or RoadSettings()
        self.recorder = recorder
        self.clock = clock
        self.error: str | None = None
        self.video_off: str | None = None  # fix 1: why the asked-for road video is not recorded
        self.running = False
        self.viewers = 0  # open /road.mjpg connections (the live page)
        self._zero_ns: int | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._new_frame = threading.Condition(self._lock)
        self._latest: tuple[np.ndarray, float, int, int] | None = None  # image, t, ns, number
        self._latest_number = 0
        self._last: dict[str, Any] = {}
        self._jpeg: bytes | None = None
        self._jpeg_id = 0
        self._jpeg_ready = threading.Condition(threading.Lock())
        self._last_jpeg_at = 0.0
        self._notices: list[str] = []
        self._threads: list[threading.Thread] = []
        self._files: list[Any] = []
        self._frames_csv: Any = None
        self._objects_csv: Any = None
        # what is measured
        self.frames = 0  # road pictures received (after the drive's time zero)
        self.first_t: float | None = None
        self.last_t: float | None = None
        self.detections = 0  # model runs
        self.first_detect_t: float | None = None
        self.last_detect_t: float | None = None
        self.model_ms = RunningStats()
        self.total_ms = RunningStats()
        self.vehicles_seen = 0
        self.lead_frames = 0
        self.labels_seen: dict[str, int] = {}

    # --- start and stop -------------------------------------------------------------------

    def start(self) -> bool:
        """Open the road camera and start the threads. False (and a notice) if it cannot."""
        try:
            self.camera.start()
        except CameraError as error:
            self.error = f"road camera: {error}"
            return False
        model = getattr(self.camera, "model_name", "")  # fix 2: the lens from the name
        if model and model != "unknown camera":
            self.calibration.use_lens(lens_of(model))
        if self.recorder is not None:
            try:
                self.recorder.start()
            except RecorderError as error:
                self.video_off = str(error)
                self._notice(f"Road video off: {error}")
                self.recorder = None
            else:
                self._write_camera_file(model)
        if self.prefix is not None and self.detector is not None:  # fix 2: no model, no log
            self._open_logs(self.prefix)
        self.running = True
        targets = [("road-camera", self._capture_loop)]
        if self.detector is not None:
            targets.append(("road-model", self._detect_loop))
        for name, target in targets:
            thread = threading.Thread(target=self._guarded, args=(target,), name=name, daemon=True)
            thread.start()
            self._threads.append(thread)
        return True

    def _write_camera_file(self, model: str) -> None:
        """Fix 2: <drive>_road/camera.json - which camera and lens made this video, so that
        road_replay (the model run later) measures with the right lens."""
        assert self.recorder is not None
        info = {
            "model": model or self.camera.describe(),
            "lens": self.calibration.lens,
            "width": self.recorder.settings.width,
            "height": self.recorder.settings.height,
            "fps": self.recorder.settings.fps,
            "rotate_180": self.calibration.rotate_180,
        }
        (self.recorder.folder / "camera.json").write_text(json.dumps(info, indent=2) + "\n")

    def _open_logs(self, prefix: Path) -> None:
        prefix.parent.mkdir(parents=True, exist_ok=True)
        frames = prefix.with_name(f"{prefix.name}_road.csv").open("w", newline="", encoding="utf-8")
        objects = prefix.with_name(f"{prefix.name}_road_objects.csv").open(
            "w", newline="", encoding="utf-8"
        )
        self._files = [frames, objects]
        self._frames_csv = csv.writer(frames)
        self._frames_csv.writerow(
            ["t", "picture", "model_ms", "vehicles", "people", "lights", "stop_signs",
             "lead", "lead_score", "lead_x1", "lead_y1", "lead_x2", "lead_y2",
             "lead_dist_m", "lead_width_dist_m"]
        )  # fmt: skip
        self._objects_csv = csv.writer(objects)
        self._objects_csv.writerow(
            ["t", "picture", "label", "score", "x1", "y1", "x2", "y2", "dist_m",
             "width_dist_m", "in_lane"]
        )  # fmt: skip

    @property
    def zero_ns(self) -> int:
        """The drive's time zero (camera clock, ns); 0 until set_zero()."""
        return self._zero_ns or 0

    def set_zero(self, timestamp_ns: int) -> None:
        """The driver camera's first picture: drive time 0 for the road pictures too."""
        if self._zero_ns is None:
            self._zero_ns = timestamp_ns

    def close(self) -> list[str]:
        """Stop everything, write the last lines. Returns the notices not printed yet."""
        self._stop.set()
        with self._new_frame:
            self._new_frame.notify_all()
        with self._jpeg_ready:
            self._jpeg_ready.notify_all()
        try:
            self.camera.stop()  # also wakes a capture thread waiting for a picture
        except Exception as error:  # stopping must never fail the drive
            self._notice(f"Road camera: could not stop cleanly ({error})")
        for thread in self._threads:
            thread.join(timeout=5)
        self._threads = []
        if self.recorder is not None:
            self.recorder.close()
        for file in self._files:
            file.close()
        self._files = []
        self.running = False
        return self.notices()

    # --- the watchdog ---------------------------------------------------------------------

    def _guarded(self, target: Callable[[], None]) -> None:
        """Run one road thread; any error switches the WHOLE road part off - never the driver."""
        try:
            target()
        except Exception as error:  # the watchdog: really every error
            if self._stop.is_set():
                return  # an error while stopping (camera closed under us) is not news
            name = threading.current_thread().name
            self.error = f"{name}: {type(error).__name__}: {error}"
            self._notice(f"ROAD PART OFF - {self.error}. The driver monitor goes on.")
            self._stop.set()
            with self._new_frame:
                self._new_frame.notify_all()

    def _notice(self, line: str) -> None:
        with self._lock:
            self._notices.append(line)

    def notices(self) -> list[str]:
        """Lines for the driver loop to print (it owns the terminal)."""
        with self._lock:
            out, self._notices = self._notices, []
        return out

    # --- thread 1: the camera ---------------------------------------------------------------

    def _capture_loop(self) -> None:
        number = 0
        while not self._stop.is_set():
            frame = self.camera.read()
            if self._zero_ns is None:
                continue  # the driver loop has not started yet: no drive time
            t = (frame.timestamp_ns - self._zero_ns) / 1e9
            number += 1
            self.frames += 1
            if self.first_t is None:
                self.first_t = t
            self.last_t = t
            if self.recorder is not None:
                self.recorder.offer(frame.image, t, frame.timestamp_ns)
                if self.recorder.error is not None:
                    self.video_off = self.recorder.error
                    self._notice(f"Road video off: {self.recorder.error}")
                    self.recorder.close()
                    self.recorder = None
            with self._new_frame:
                self._latest = (frame.image, t, frame.timestamp_ns, number)
                self._new_frame.notify_all()
            if self.detector is None and self.viewers > 0:  # fix 2: no model, still a picture
                if self.clock() - self._last_jpeg_at >= 1.0 / self.settings.preview_fps:
                    self._last_jpeg_at = self.clock()
                    self._make_jpeg(frame.image, [], None)

    # --- thread 2: the model -------------------------------------------------------------------

    def _detect_loop(self) -> None:
        assert self.detector is not None
        interval = 1.0 / self.settings.detect_fps
        seen = 0
        next_at = self.clock()
        while not self._stop.is_set():
            with self._new_frame:
                while not self._stop.is_set() and (self._latest is None or self._latest[3] == seen):
                    self._new_frame.wait(timeout=0.5)
                if self._stop.is_set() or self._latest is None:
                    return
                image, t, _ns, number = self._latest
            seen = number
            now = self.clock()
            if now < next_at:  # at most detect_fps model runs a second
                time.sleep(next_at - now)
            next_at = max(next_at + interval, self.clock())
            self.detect_picture(image, t, number)

    def detect_picture(self, image: np.ndarray, t: float, number: int) -> None:
        """Run the model on one road picture, log it, update the status (also used by
        road_replay, fix 2)."""
        assert self.detector is not None
        result = self.detector.detect(image)
        self.detections += 1
        if self.first_detect_t is None:
            self.first_detect_t = t
        self.last_detect_t = t
        self.model_ms.add(result.timings_ms.get("model", 0.0))
        self.total_ms.add(result.timings_ms.get("total", 0.0))
        objects = road_objects(result.detections, self.calibration)
        lead = lead_vehicle(objects)
        counts = {"vehicles": 0, "people": 0, "lights": 0, "stop_signs": 0}
        for o in objects:
            self.labels_seen[o.label] = self.labels_seen.get(o.label, 0) + 1
            if o.label in VEHICLE_LABELS:
                counts["vehicles"] += 1
            elif o.label in ("person", "bicycle"):
                counts["people"] += 1
            elif o.label == "traffic light":
                counts["lights"] += 1
            elif o.label == "stop sign":
                counts["stop_signs"] += 1
        if counts["vehicles"]:
            self.vehicles_seen += 1
        if lead is not None:
            self.lead_frames += 1
        self._log(t, number, result.timings_ms.get("model", 0.0), counts, objects, lead)
        status = {
            "t": round(t, 2),
            "model_ms": round(result.timings_ms.get("model", 0.0), 1),
            **counts,
            "lead": None
            if lead is None
            else {
                "label": lead.label,
                "dist_m": _r(lead.distance_m),
                "width_dist_m": _r(lead.width_distance_m),
            },
        }
        with self._lock:
            self._last = status
        if (
            self.viewers > 0
            and self.clock() - self._last_jpeg_at >= 1.0 / self.settings.preview_fps
        ):
            self._last_jpeg_at = self.clock()
            self._make_jpeg(image, objects, lead)

    def _log(
        self,
        t: float,
        number: int,
        model_ms: float,
        counts: dict[str, int],
        objects: list[RoadObject],
        lead: RoadObject | None,
    ) -> None:
        if self._frames_csv is None:
            return
        lead_cols: list[Any] = [""] * 8
        if lead is not None:
            lead_cols = [
                lead.label, f"{lead.score:.2f}", *(f"{v:.0f}" for v in lead.box),
                _s(lead.distance_m), _s(lead.width_distance_m),
            ]  # fmt: skip
        self._frames_csv.writerow(
            [f"{t:.3f}", number, f"{model_ms:.1f}", counts["vehicles"], counts["people"],
             counts["lights"], counts["stop_signs"], *lead_cols]
        )  # fmt: skip
        for o in objects:
            self._objects_csv.writerow(
                [f"{t:.3f}", number, o.label, f"{o.score:.2f}", *(f"{v:.0f}" for v in o.box),
                 _s(o.distance_m), _s(o.width_distance_m), int(o.in_lane)]
            )  # fmt: skip
        if self.detections % 50 == 0:  # about every 5 s: little is lost at a power cut
            for file in self._files:
                file.flush()

    # --- the live page ----------------------------------------------------------------------

    def _make_jpeg(
        self, image: np.ndarray, objects: list[RoadObject], lead: RoadObject | None
    ) -> None:
        small = draw_road(image, objects, lead, self.calibration, self.settings.preview_width)
        ok, buffer = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ok:
            return
        with self._jpeg_ready:
            self._jpeg = buffer.tobytes()
            self._jpeg_id += 1
            self._jpeg_ready.notify_all()

    def next_jpeg(self, after_id: int, timeout_s: float = 1.0) -> tuple[bytes | None, int]:
        """The newest road JPEG once it is newer than after_id - for /road.mjpg."""
        with self._jpeg_ready:
            if self._jpeg_id <= after_id and not self._stop.is_set():
                self._jpeg_ready.wait(timeout=timeout_s)
            if self._jpeg is None or self._jpeg_id <= after_id:
                return None, after_id
            return self._jpeg, self._jpeg_id

    @property
    def stopping(self) -> bool:
        return self._stop.is_set()

    def status(self) -> dict[str, Any]:
        """The road numbers for /status.json."""
        with self._lock:
            last = dict(self._last)
        out: dict[str, Any] = {
            "on": self.running and self.error is None,
            "error": self.error,
            "camera_fps": _r(self.camera_fps()),
            "model_fps": _r(self.detect_fps()),
            "calibrated": self.calibration.camera_height_m is not None,
            **last,
        }
        if self.recorder is not None:
            out["video_mb"] = round(self.recorder.size_mb())
            out["video_dropped"] = self.recorder.dropped
        if self.video_off is not None:
            out["video_error"] = self.video_off
        return out

    # --- what was measured --------------------------------------------------------------------

    def camera_fps(self) -> float | None:
        if self.first_t is None or self.last_t is None or self.last_t <= self.first_t:
            return None
        return (self.frames - 1) / (self.last_t - self.first_t)

    def detect_fps(self) -> float | None:
        a, b = self.first_detect_t, self.last_detect_t
        if a is None or b is None or b <= a:
            return None
        return (self.detections - 1) / (b - a)

    def judge(self, health_problems: list[str] | None = None) -> tuple[bool, str]:
        """The 0.9.7 gate for the road part itself (the driver part is compared separately
        with python -m dms.road_report)."""
        if self.error is not None:
            return False, f"the road part stopped: {self.error}"
        if self.frames < 2:
            return False, "no road pictures"
        problems = list(health_problems or [])
        fps = self.detect_fps()
        if self.detector is not None and (fps is None or fps < self.settings.min_detect_fps):
            shown = "none" if fps is None else f"{fps:.1f}"
            problems.append(
                f"road model {shown} times a second (needs {self.settings.min_detect_fps:g})"
            )
        if self.video_off is not None:  # fix 1: video asked for but not recorded = not PASS
            problems.append(f"road video off: {self.video_off}")
        if self.recorder is not None and self.recorder.drop_percent() > 1.0:
            problems.append(f"road video dropped {self.recorder.drop_percent():.1f} % (max 1 %)")
        if problems:
            return False, "; ".join(problems)
        if self.detector is None:  # fix 2: the video only
            return True, "the road camera and its video kept up (model off)"
        return True, "the road camera, its model and its video kept up"

    def report_rows(self, health_problems: list[str] | None = None) -> list[tuple[str, str]]:
        cam_fps = self.camera_fps()
        rows = [("Road camera", self.camera.describe())]
        rows.append(
            (
                "Road pictures",
                f"{self.frames} at {cam_fps:.1f} fps" if cam_fps else f"{self.frames}",
            )
        )
        if self.detector is not None:
            fps = self.detect_fps()
            seen = ", ".join(f"{k} {v}" for k, v in sorted(self.labels_seen.items())) or "nothing"
            rows += [
                (
                    "Road model",
                    f"{self.detections} runs ({fps or 0:.1f} a second); "
                    f"chip {self.model_ms.mean:.1f} ms, all {self.total_ms.mean:.1f} ms "
                    f"(max {_max(self.total_ms):.1f} ms)",
                ),
                ("Road objects", seen),
                (
                    "Car ahead",
                    f"in {self.lead_frames} of {self.detections} model runs; "
                    + self.calibration.describe(),
                ),
            ]
        if self.recorder is not None:
            rows.append(("Road video", self.recorder.describe_run()))
        elif self.video_off is not None:
            rows.append(("Road video", f"OFF - {self.video_off}"))
        passed, reason = self.judge(health_problems)
        rows.append(("Road result", f"{'PASS' if passed else 'FAIL'} - {reason}"))
        return rows


# ---------------------------------------------------------------------------------------
# The road picture for the live page
# ---------------------------------------------------------------------------------------

COLOURS = {  # BGR
    "lead": (60, 220, 120),
    "vehicle": (255, 170, 60),
    "person": (60, 200, 255),
    "traffic light": (200, 120, 255),
    "stop sign": (60, 60, 255),
}


def draw_road(
    image: np.ndarray,
    objects: list[RoadObject],
    lead: RoadObject | None,
    calibration: RoadCalibration,
    width: int,
) -> np.ndarray:
    """A small copy of the road picture with the boxes, the horizon and our lane."""
    scale = width / image.shape[1]
    small = cv2.resize(image, (width, round(image.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    h = small.shape[0]
    if calibration.camera_height_m is not None:
        y = round(calibration.horizon_y * scale)
        cv2.line(small, (0, y), (width, y), (120, 120, 120), 1)
        # our lane at 10 m and 40 m: where its edges are in the picture
        for d in (10.0, 40.0):
            row = calibration.horizon_y + calibration.focal_px * calibration.camera_height_m / d
            half = calibration.focal_px * 1.6 / d
            for side in (-1, 1):
                x = round((calibration.center_x + side * half) * scale)
                cv2.circle(small, (x, round(row * scale)), 2, (120, 120, 120), -1)
    for o in objects:
        is_lead = lead is not None and o is lead
        key = "lead" if is_lead else ("vehicle" if o.label in VEHICLE_LABELS else o.label)
        colour = COLOURS.get(key, (200, 200, 200))
        x1, y1, x2, y2 = (round(v * scale) for v in o.box)
        cv2.rectangle(small, (x1, y1), (x2, y2), colour, 2 if is_lead else 1)
        text = o.label
        if o.distance_m is not None:
            text += f" {o.distance_m:.0f} m"
        elif o.width_distance_m is not None:
            text += f" ~{o.width_distance_m:.0f} m"
        cv2.putText(
            small, text, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1,
            cv2.LINE_AA,
        )  # fmt: skip
    cv2.putText(
        small, "ROAD", (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA
    )
    return small


def _r(value: float | None, digits: int = 1) -> float | None:
    return None if value is None else round(value, digits)


def _s(value: float | None) -> str:
    return "" if value is None else f"{value:.1f}"


def _max(stats: RunningStats) -> float:
    return stats.maximum if stats.count else 0.0


# ---------------------------------------------------------------------------------------
# Setting it up (driver_monitor calls these)
# ---------------------------------------------------------------------------------------

ROAD_CAMERA_FPS = 15.0
SIMULATED_CAR_DISTANCE_M: float | None = None  # set by road_calibrate --simulated
ROAD_FOCUS = 0.0  # dioptres: 0 = infinity - the road is far away, and focus must not hunt


def road_camera_settings(fps: float = ROAD_CAMERA_FPS, rotate_180: bool = False) -> Any:
    from dms.camera import CameraSettings

    return CameraSettings(
        fps=fps, camera_role="road", lens_position=ROAD_FOCUS, rotate_180=rotate_180
    )


def road_camera_present() -> tuple[bool, str]:
    """Is a road camera plugged in? (True, its name) or (False, why not)."""
    try:
        from picamera2 import Picamera2
    except ImportError:
        return False, "picamera2 not available"
    from dms.camera import choose_camera, describe_cameras

    try:
        cameras = list(Picamera2.global_camera_info())
        number = choose_camera(cameras, "road")
    except CameraError as error:
        return False, str(error)
    except Exception as error:  # libcamera trouble: no road part, the driver part decides
        return False, f"cannot list the cameras ({error})"
    if number is None:
        return False, f"none found (cameras: {describe_cameras(cameras)})"
    return True, f"camera {number}"


def scripted_road_model(fps: float) -> Any:
    """--simulated: a pretend COCO model that acts out road_script (labels matched exactly)."""
    from dms.object_labels import COCO_LABELS
    from dms.simulated_objects import ScriptedObjectModel

    class ScriptedRoadModel(ScriptedObjectModel):
        def _class_for(self, label: str) -> int | None:
            return self.labels.index(label) if label in self.labels else None

    return ScriptedRoadModel(COCO_LABELS, script=road_script, fps=fps)


def road_script(t: float, frame: int) -> list[tuple[str, tuple[float, float, float, float], float]]:
    """--simulated: a car ahead that comes closer and drops back (every 40 s), a person on
    the pavement, and a stop sign from 20 to 26 s of every minute."""
    t = t % 60.0
    phase = (t % 40.0) / 40.0
    dist = 12.0 + 18.0 * abs(1.0 - 2.0 * phase)  # 30 m -> 12 m -> 30 m
    if SIMULATED_CAR_DISTANCE_M is not None:  # road_calibrate --simulated: a parked car
        dist = SIMULATED_CAR_DISTANCE_M
    f, cam_h, horizon = 940.5, 1.3, 360.0
    bottom = horizon + f * cam_h / dist
    half = f * 0.9 / dist
    objects = [("car", (640.0 - half, bottom - 1.3 * half, 640.0 + half, bottom), 0.85)]
    objects.append(("person", (1100.0, 300.0, 1140.0, 420.0), 0.6))
    if 20.0 <= t < 26.0:
        objects.append(("stop sign", (1000.0, 250.0, 1040.0, 290.0), 0.7))
    return objects
