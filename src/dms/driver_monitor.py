"""Driver monitor for the DMS (Stages 3 to 7): drowsiness, distraction, phone, smoking and
seatbelt, live - the events they cause, the vehicle speed that gates them, and the alerts
the driver hears.

Run it on the Pi, inside the project folder, with the virtual environment active:

    python -m dms.driver_monitor                        # camera + 3 models on the Hailo-8
    python -m dms.driver_monitor --vehicle obd          # ... and the real speed (Veepeak)
    python -m dms.driver_monitor --vehicle obd-usb      # ... from the wired USB adapter
    python -m dms.driver_monitor --objects models/yolov8s.hef --object-labels coco
    python -m dms.driver_monitor --no-objects           # Stage 3 only: face models
    python -m dms.driver_monitor --simulated            # FakeCamera + a scripted driver
    python -m dms.driver_monitor --simulated --vehicle scripted   # ... and a scripted trip
    python -m dms.driver_monitor --simulated --speed 15 # pretend the car drives 15 km/h
    python -m dms.driver_monitor --vehicle obd --audio auto       # ... and the alerts heard
    python -m dms.driver_monitor --simulated --vehicle scripted --audio silent  # no speaker
    python -m dms.driver_monitor --settings config/dms_settings.json  # your calibration
    python -m dms.driver_monitor --vehicle obd --preview  # live page: http://<pi>.local:8080
    python -m dms.driver_monitor --vehicle obd-usb --belt-alerts on   # belt alert sounds now
    python -m dms.driver_monitor --vehicle obd-usb --road off  # 0.9.7: no road camera
    python -m dms.driver_monitor --vehicle obd-usb --road-detect off  # 0.9.9: no road model

Every frame goes through Stage 2's face pipeline, Stage 4's object detector, the
DriverMonitor and Stage 5's event engine while the Stage 1 benchmark loop measures frame
rate and dropped frames. Stage 6's speed source says, at every frame, how fast the car goes
and whether it is on. Stage 7's alert player plays each alert on the speaker, in its own
thread. Accuracy update: the motion gate (motion.py) decides between the speed and the
event engine whether alerts may play at all (not below 10 km/h, not while the speed is
unknown), and --preview serves a live page for your phone (preview.py).
Each condition prints a line when it starts and ends (+ / -), the vehicle and the gate when
they change (~), each event when it starts and ends, each alert (#), and each sound (!).
At the end it saves the signals (CSV and a chart), the events (JSON Lines), the sounds the
driver heard (a WAV soundtrack), snapshots, and prints a report ending in PASS or FAIL.
Exit code: 0 = PASS, 1 = FAIL or a camera, model or audio error, 2 = wrong options.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from dms.alert_player import (
    AlertPlayer,
    NoAudio,
    render_soundtrack,
    sound_line,
    sound_summary,
)
from dms.alert_sounds import DEFAULT_FOLDER, AlertStyle, SoundPack
from dms.audio_output import (
    PLAYERS,
    AudioError,
    AudioOutput,
    CommandOutput,
    SilentOutput,
    find_player,
)
from dms.behaviours import BehaviourSettings, BehaviourState
from dms.belt_checker import DEFAULT_PATH as BELT_CHECKER_PATH
from dms.belt_checker import BeltChecker, BeltCheckerError
from dms.belt_net import NET_PATH as BELT_NET_PATH
from dms.belt_net import BeltNetChecker
from dms.camera import CameraError, CameraSettings, Frame, FrameSource, open_camera
from dms.camera_benchmark import BenchmarkResult, judge, read_cpu_temperature, run_benchmark
from dms.cigarette_net import MODES as CIGARETTE_CHECK_MODES
from dms.cigarette_net import CigaretteChecker
from dms.cigarette_net import load_checker as load_cigarette_checker
from dms.clips import ClipError, ClipEvent, ClipRecorder, ClipSettings, Overlay, find_encoder
from dms.cpu_cores import driver_cores, pin
from dms.drive_pictures import DrivePictures
from dms.driver_id import DriverIdSession, driver_id_choice, start_driver_id
from dms.driver_lock import DriverLock, SeatSettings
from dms.driver_state import (
    Condition,
    DriverMonitor,
    DriverState,
    MonitorSettings,
    eyes_facing_road,
)
from dms.driver_view import VIEW_FILE, DriverView, PixelBox, ViewChoice, load_choice
from dms.event_engine import Alert, EventEngine, alert_line, plural, step_lines, summary_counts
from dms.event_log import write_jsonl
from dms.event_rules import EventSettings
from dms.eye_net import NET_PATH as EYE_NET_PATH
from dms.eye_net import EyeNetChecker, EyeNetError, ShadowLog, near_eye
from dms.eye_state import DEFAULT_PATH as EYE_MODEL_PATH
from dms.eye_state import EyeModelError, EyePictureSaver, EyeStateModel, load_eye_model
from dms.face_benchmark import DEFAULT_LENS_POSITION, parse_lens_position
from dms.face_detection import FaceDetector
from dms.face_id import SIMULATED_FINGERPRINT, FaceEmbedder, SimulatedFaceModel, load_embedder
from dms.face_landmarks import LandmarkEstimator
from dms.face_pipeline import DEFAULT_DETECTOR, DEFAULT_LANDMARKS, FaceAnalyzer, FaceResult
from dms.frame_queue import ReadAheadSource
from dms.hailo_runtime import PRIORITY_ROAD, HailoDevice
from dms.harsh_driving import HarshDetector, HarshSettings
from dms.head_pose import CameraIntrinsics
from dms.inference import ModelError
from dms.live_files import LiveSaver, stop_like_ctrl_c
from dms.metrics import RunningStats
from dms.motion import Motion, MotionGate, MotionStep
from dms.object_detection import ObjectDetector, ObjectResult
from dms.object_labels import COCO_LABELS, LABEL_SETS, ObjectKind
from dms.object_lane import ModelSteps, ObjectLane
from dms.object_log import ObjectLog
from dms.object_models import ObjectModels
from dms.preview import DEFAULT_PORT, PreviewError, PreviewServer, PreviewSettings, monitor_info
from dms.road_alerts import FOLLOWING_DISTANCE, LANE_DEPARTURE, SOUNDED, RoadAlertSound
from dms.road_autocal import AUTOCAL_PATH
from dms.road_clips import ClipJob
from dms.road_events import RoadEventBook
from dms.road_geometry import CALIBRATION_PATH as ROAD_CALIBRATION_PATH
from dms.road_geometry import load_calibration as load_road_calibration
from dms.road_lane import LiveRoad, SpareSettings, scripted_crop_road_model
from dms.road_part import DEFAULT_ROAD_MODEL, road_camera_present
from dms.road_process import RoadProcess
from dms.road_share import CropShare
from dms.safe_files import write_image_safely
from dms.serial_link import open_serial_elm327, saved_port
from dms.settings_file import DEFAULT_PATH as SETTINGS_PATH
from dms.settings_file import SettingsError, load_settings
from dms.settings_file import describe as describe_settings
from dms.signal_log import SignalLog
from dms.simulated_driver import ScriptedDriverModel
from dms.simulated_models import SimulatedDetectorModel
from dms.simulated_obd import open_simulated_elm327
from dms.simulated_objects import ScriptedObjectModel
from dms.speed_source import (
    FixedSpeed,
    NoSpeed,
    ObdSpeedSource,
    ScriptedVehicle,
    SpeedSource,
    saved_device,
)
from dms.state_drawing import draw_driver_state
from dms.system_health import HealthMonitor
from dms.trips import build_trip, write_trip
from dms.vehicle import UNKNOWN, VehicleLog, VehicleSample, VehicleStatus
from dms.voice import choose_engine
from dms.wav_audio import Sound, write_wav

DEFAULT_OBJECTS = Path("models/dms_objects.hef")
# Two-models update: Hailo's COCO model finds the phone (object_models.py)
DEFAULT_PHONE_MODEL = Path("models/yolov8s.hef")
DEFAULT_PREFIX = Path("recordings/driver_monitor")
# 0.9.9 part 6: the road model reports stop signs from 0.25 (the stop rule checks they are red)
ROAD_MIN_SCORES = {"stop sign": 0.25}
MINIMUM_FACE_PERCENT = 50.0
LABEL_WIDTH = 17  # report labels are padded to this many characters


@dataclass
class Episode:
    """One condition from start to end."""

    condition: Condition
    start: float
    end: float | None = None  # None while still active


class ConditionLog:
    """Turns the set of active conditions, frame after frame, into start/end episodes."""

    def __init__(self) -> None:
        self.episodes: list[Episode] = []
        self._open: dict[Condition, Episode] = {}

    def update(self, t: float, active: frozenset[Condition]) -> list[str]:
        """Compare with the previous frame; return one text line per start and end."""
        lines = []
        for condition in sorted(active - self._open.keys()):
            episode = Episode(condition, t)
            self._open[condition] = episode
            self.episodes.append(episode)
            lines.append(f"  {t:7.2f} s   + {condition}")
        for condition in sorted(self._open.keys() - active):
            episode = self._open.pop(condition)
            episode.end = t
            lines.append(f"  {t:7.2f} s   - {condition}  ({t - episode.start:.1f} s)")
        return lines

    def summary(self, now: float) -> dict[Condition, tuple[int, float]]:
        """For each condition: (number of episodes, total seconds), open episodes up to now."""
        totals: dict[Condition, tuple[int, float]] = {}
        for e in self.episodes:
            count, seconds = totals.get(e.condition, (0, 0.0))
            end = e.end if e.end is not None else now
            totals[e.condition] = (count + 1, seconds + end - e.start)
        return totals


@dataclass
class MonitorRun:
    """Everything one run of the program collected, frame after frame."""

    frames: int = 0
    with_face: int = 0
    pipeline_ms: RunningStats = field(default_factory=RunningStats)  # Stage 2's models
    object_ms: RunningStats = field(default_factory=RunningStats)  # Stage 4's model
    state_ms: RunningStats = field(default_factory=RunningStats)  # the maths of Stages 3-4
    object_frames: int = 0  # frames the object detector ran on
    # object frames on which the driver had a phone / cigarette / seatbelt
    counted: dict[ObjectKind, int] = field(default_factory=dict)
    conditions: ConditionLog = field(default_factory=ConditionLog)
    signals: SignalLog = field(default_factory=SignalLog)
    engine: EventEngine = field(default_factory=EventEngine)  # Stage 5: events and alerts
    vehicle: VehicleLog = field(default_factory=VehicleLog)  # Stage 6: speed, car on / off
    last_vehicle: VehicleSample = UNKNOWN
    motion: MotionGate = field(default_factory=MotionGate)  # accuracy update: alerts at all?
    last_motion: MotionStep | None = None
    journey_start: datetime | None = None  # wall-clock time of the first frame
    alert: Alert | None = None  # the alert of the latest frame, if it had one (Stage 7)
    last_state: DriverState | None = None
    # The frame on which each condition first started, to save as a snapshot at the end.
    first_seen: dict[Condition, tuple[Frame, FaceResult, DriverState]] = field(default_factory=dict)
    snapshot: tuple[Frame, FaceResult, DriverState] | None = None  # latest frame with a face
    # Update 0.7.8: conditions seen for the first time, whose picture is not saved yet
    new_firsts: list[Condition] = field(default_factory=list)
    # 0.9.9: harsh braking / acceleration from the OBD speed (recorded only; None = off)
    harsh: HarshDetector | None = None
    # 0.9.8: the time of every step of the models ("face detect.model", "objects prepare")
    steps: dict[str, RunningStats] = field(default_factory=dict)
    # 0.9.9 part 2: every road event with its own number R1, R2 ... and those just started
    road_book: RoadEventBook = field(default_factory=RoadEventBook)
    new_road: list[Any] = field(default_factory=list)

    def add_road_events(self, events: list[Any], t: float) -> list[str]:
        """0.9.9 part 2: road events that just started get their road number (R1 ...)."""
        lines = []
        for event in events:
            number = self.road_book.add(event)
            self.new_road.append(event)
            kind = getattr(event, "kind", "FOLLOWING_DISTANCE")
            heard = kind in SOUNDED and getattr(event, "severity", "info") == "warning"
            how = "sound" if heard else "recorded only"  # 0.9.9 part 3/4/5
            lines.append(f"  {t:7.2f} s   road: R{number} = {kind} ({how})")
        return lines

    def record(
        self,
        frame: Frame,
        result: FaceResult,
        state: DriverState,
        objects: ObjectResult | None = None,
        vehicle: VehicleSample = UNKNOWN,
    ) -> list[str]:
        if self.frames == 0:
            self.journey_start = datetime.now().astimezone()  # date, time and time zone
        self.frames += 1
        self.pipeline_ms.add(result.timings_ms.get("total", 0.0))
        for key, ms in result.timings_ms.items():  # 0.9.8: where the time goes
            if key != "total":
                self.steps.setdefault(f"face {key}", RunningStats()).add(ms)
        if objects is not None:
            self.object_frames += 1
            self.object_ms.add(objects.timings_ms.get("total", 0.0))
            for key, ms in objects.timings_ms.items():
                if key != "total":
                    self.steps.setdefault(f"objects {key}", RunningStats()).add(ms)
            for kind in {d.kind for d in state.behaviour.counted if d.kind is not None}:
                self.counted[kind] = self.counted.get(kind, 0) + 1
        self.state_ms.add(state.update_ms)
        if result.landmarks is not None:
            self.with_face += 1
            self.snapshot = (frame, result, state)
        for condition in state.conditions:
            if condition not in self.first_seen:
                self.first_seen[condition] = (frame, result, state)
                self.new_firsts.append(condition)
        before = self.last_motion
        motion = self.motion.update(state.t, vehicle)  # moving, parked, unknown ... ?
        self.signals.record(state, vehicle, motion)
        self.last_state, self.last_vehicle, self.last_motion = state, vehicle, motion
        lines = self.vehicle.update(state.t, vehicle)  # ~ lines: the speed status changed
        lines += motion_lines(state.t, before, motion)
        if self.harsh is not None:  # 0.9.9: never changes an alarm - it only records
            before = len(self.harsh.events)
            lines += [
                f"  {state.t:7.2f} s   road: {x}" for x in self.harsh.update(state.t, vehicle)
            ]
            lines += self.add_road_events(self.harsh.events[before:], state.t)  # part 2
        lines += self.conditions.update(state.t, state.conditions)
        running = vehicle.status == VehicleStatus.LIVE  # drive-12 fix: the engine answers
        step = self.engine.update(
            state.t,
            state.conditions,
            motion.engine_speed_kmh,
            motion.car_on,
            state.fresh,
            running,
        )
        self.alert = step.alert
        return lines + step_lines(step)

    def finish(self) -> list[str]:
        """The run stops: end the events still open, one line each."""
        if self.last_state is None:
            return []
        t = self.last_state.t
        lines = [
            f"  {t:7.2f} s   # {e.number} {e.condition} ended after {e.duration_s(t):.1f} s, "
            f"{plural(e.alerts, 'alert')} (the run stopped)"
            for e in self.engine.close(t)
        ]
        if self.harsh is not None:  # 0.9.9
            lines += [f"  {t:7.2f} s   road: {x} (the run stopped)" for x in self.harsh.finish(t)]
        return lines

    @property
    def face_percent(self) -> float:
        return 100.0 * self.with_face / self.frames if self.frames else 0.0

    def progress_text(self) -> str:
        s = self.last_state
        if s is None:
            return ""
        active = " ".join(sorted(s.conditions)) or "ok"
        if self.last_vehicle.status == VehicleStatus.NONE or self.last_motion is None:
            return f"face {self.face_percent:5.1f} %   {active}"
        return f"face {self.face_percent:5.1f} %   {self.last_motion.describe():>13}   {active}"


def motion_lines(t: float, before: MotionStep | None, now: MotionStep) -> list[str]:
    """A ~ line when the motion gate changes its mind: may alerts play now, or not?"""
    if now.motion == Motion.NO_SOURCE:
        return []  # no speed source: nothing to say, as in Stage 5
    if before is not None and before.alerts_allowed == now.alerts_allowed:
        return []
    if now.alerts_allowed:
        why = "alerts on"
    elif now.motion == Motion.UNKNOWN:
        why = "alerts off until the speed is known again (motion.unknown_speed quiet)"
    else:
        why = "alerts off"
    return [f"  {t:7.2f} s   ~ {now.describe()}: {why}"]


def judge_run(camera_result: BenchmarkResult, run: MonitorRun) -> tuple[bool, str]:
    """PASS = Stage 1's rules (no frame drops) AND a face in most frames.

    It does NOT judge whether drowsiness was detected correctly - that needs recordings
    where we know the truth (Stage 11).
    """
    passed, reason = judge(camera_result)
    if not passed:
        return False, reason
    if run.face_percent < MINIMUM_FACE_PERCENT:
        return False, (
            f"landmarks on only {run.face_percent:.0f} % of frames - sit 0.5 to 1 m in front "
            "of the camera, facing it, with light on your face"
        )
    return True, "the driver state is measured on every frame, within the time budget"


def format_report(
    camera_result: BenchmarkResult,
    run: MonitorRun,
    camera_line: str,
    models_line: str,
    files: list[Path],
    temperature: float | None,
    objects_line: str = "off (--no-objects)",
    speed_line: str = "none - speed unknown, treated as moving",
    audio_line: str = "none - alerts are only printed (--audio auto plays them)",
    sounds_line: str = "none asked for",
    settings_line: str = "built-in defaults (no settings file)",
    belt_line: str = "",
    preview_line: str = "",
    checker_line: str = "",
    eye_line: str = "",
    extra_rows: list[tuple[str, str]] | None = None,
) -> str:
    """The final report as text (separate from printing, so tests can check it).

    extra_rows (update 0.9.7): the road part's and the Pi's health rows, before "CPU temp".
    """
    passed, reason = judge_run(camera_result, run)
    budget = 1000 / camera_result.target_fps
    rows = [
        ("Camera", camera_line),
        ("Models", models_line),
        ("Object model", objects_line),
        ("Settings", settings_line),
        ("Speed", speed_line),
        ("Vehicle", run.vehicle.summary()),
        ("Motion", run.motion.summary()),
        ("Measured over", f"{camera_result.span_s:.1f} s of camera time"),
        (
            "Frames",
            f"{camera_result.frames} received, {camera_result.dropped} dropped "
            f"({camera_result.drop_percent:.1f} %)",
        ),
        (
            "Face found",
            f"landmarks on {run.with_face} of {run.frames} frames ({run.face_percent:.1f} %)",
        ),
        (
            "Face pipeline",
            f"mean {run.pipeline_ms.mean:.1f} ms, max {_max(run.pipeline_ms):.1f} ms",
        ),
        ("Object detection", object_timing(run)),
        ("Driver state", f"mean {run.state_ms.mean:.2f} ms, max {_max(run.state_ms):.2f} ms"),
        (
            "Work per frame",
            f"mean {camera_result.work_ms.mean:.1f} ms, max {camera_result.work_ms.maximum:.1f} ms"
            f"  (budget {budget:.1f} ms)",
        ),
    ]
    s = run.last_state
    if s is not None:
        e, a = s.eyes, s.attention
        blink_ms = "--" if e.mean_blink_ms is None else f"{e.mean_blink_ms:.0f} ms"
        perclos = (
            "not enough eye time yet"
            if e.perclos is None
            else f"{100 * e.perclos:.1f} % of the last minute"
        )
        neutral = (
            f"yaw {a.neutral_yaw_deg:+.1f}, pitch {a.neutral_pitch_deg:+.1f} degrees"
            if a.calibrated
            else "not learned yet (needs 10 s of face)"
        )
        rows += [
            ("Open-eye EAR", f"{e.baseline:.3f}  (eyes closed below {e.close_below:.3f})"),
            ("Neutral pose", neutral),
            ("Head distance", head_distance(run)),
            ("Blinks", f"{e.blinks} ({e.blinks_per_min:.0f} in the last minute), mean {blink_ms}"),
            ("PERCLOS", perclos),
            ("Yawns", str(s.yawn.yawns)),
            ("Driver's objects", driver_objects(run, s)),
        ]
        if belt_line:
            rows.append(("Belt light", belt_line))
        if checker_line:
            rows.append(("Belt checker", checker_line))
        if eye_line:
            rows.append(("Eye alarms", eye_line))
        rows.append(("Driver lock", driver_lock_line(run)))
    summary = run.conditions.summary(s.t if s is not None else 0.0)
    events = summary_counts(run.engine.events)
    for condition in Condition:
        count, seconds = summary.get(condition, (0, 0.0))
        n_events, n_alerts = events.get(condition, (0, 0))
        rows.append(
            (
                condition.value.title().replace("_", " "),
                f"{count} x, active {seconds:.1f} s in total; "
                f"{plural(n_events, 'event')}, {plural(n_alerts, 'alert')}",
            )
        )
    rows += [
        ("Events", event_line(run)),
        ("Alerts", alert_line(run.engine.alerts)),
        ("Audio", audio_line),
        ("Sounds", sounds_line),
        *([("Preview", preview_line)] if preview_line else []),
        *(extra_rows or []),
        ("CPU temp", f"{temperature:.1f} C" if temperature is not None else "not available"),
        ("Files", ("\n" + " " * (LABEL_WIDTH + 3)).join(map(str, files)) or "not saved"),
        ("Result", f"{'PASS' if passed else 'FAIL'} - {reason}"),
    ]
    return "\n".join([""] + [f"{label:<{LABEL_WIDTH}} : {value}" for label, value in rows])


def event_line(run: MonitorRun) -> str:
    """'11 - 9 with an alert, 2 silent' (silent = info, cooldown or once-per-trip)."""
    events = run.engine.events
    alerted = sum(1 for e in events if e.alerts > 0)
    return f"{len(events)} - {alerted} with an alert, {len(events) - alerted} silent"


def object_timing(run: MonitorRun) -> str:
    """How long the object model took, and on how many frames it ran."""
    if run.object_frames == 0:
        return "not run"
    return (
        f"mean {run.object_ms.mean:.1f} ms, max {_max(run.object_ms):.1f} ms, "
        f"on {run.object_frames} of {run.frames} frames"
    )


def driver_objects(run: MonitorRun, state: DriverState) -> str:
    """For each kind: on how many object frames the driver had one, or n/a if unseeable."""
    b = state.behaviour
    parts = []
    for kind, evidence in (
        (ObjectKind.PHONE, b.phone),
        (ObjectKind.CIGARETTE, b.cigarette),
        (ObjectKind.SEATBELT, b.no_seatbelt),
    ):
        count = "n/a" if not evidence.available else f"{run.counted.get(kind, 0)} frames"
        parts.append(f"{kind} {count}")
    return ", ".join(parts)


def driver_lock_line(run: MonitorRun) -> str:
    """How the driver was picked (update 0.7.8): 'seat 98 %, no face in seat 1 %, ...' and
    how often someone else was in the picture too."""
    rows = run.signals.rows
    if not rows:
        return "no frames"
    counts: dict[str, int] = {}
    for row in rows:
        reason = "same face" if row.pick == "seat" else row.pick or "no face"
        counts[reason] = counts.get(reason, 0) + 1
    parts = [
        f"{'locked on the driver' if k == 'same face' else k} {100 * n / len(rows):.0f} %"
        for k, n in sorted(counts.items(), key=lambda kv: -kv[1])
    ]
    others = sum(1 for row in rows if (row.faces or 0) > 1)
    parts.append(f"another face in the picture {100 * others / len(rows):.0f} % of the time")
    return ", ".join(parts)


def head_distance(run: MonitorRun) -> str:
    """Median camera-to-head distance of the run: Step 8 checks it with a tape measure."""
    distances = [r.distance_cm for r in run.signals.rows if r.distance_cm is not None]
    if not distances:
        return "no head pose measured"
    return f"median {statistics.median(distances):.0f} cm (to the middle of the head)"


def _max(stats: RunningStats) -> float:
    return stats.maximum if stats.count else 0.0


CAR_OFF_CHECKPOINT_S = 15.0  # car off this long: save everything (the Pi may lose power)


class CarOffCheckpoint:
    """Update 0.7.8 - drive 91: the car was switched off at 843 s and the Pi lost power at
    898 s, before the end-of-drive files were written. Now, once the car has been off for
    CAR_OFF_CHECKPOINT_S, everything is saved at once (CSV, events, chart, pictures) - one
    time per car-off; the drive goes on as before if the car starts again."""

    def __init__(self, after_s: float = CAR_OFF_CHECKPOINT_S) -> None:
        self.after_s = after_s
        self._off_since: float | None = None
        self._done = False

    def due(self, t: float, vehicle: VehicleSample) -> bool:
        if vehicle.status != VehicleStatus.CAR_OFF:
            self._off_since, self._done = None, False
            return False
        if self._off_since is None:
            self._off_since = t
        if self._done or t - self._off_since < self.after_s:
            return False
        self._done = True
        return True


def picture_path(prefix: Path, name: str) -> Path:
    return prefix.with_name(f"{prefix.name}_{name}.jpg")


def save_new_snapshots(run: MonitorRun, prefix: Path, intrinsics: CameraIntrinsics) -> list[str]:
    """Update 0.7.8: each condition's first picture, written power-cut safe the moment the
    condition first starts - not only at the end (drive 91's pictures were all 0 bytes)."""
    lines = []
    while run.new_firsts:
        condition = run.new_firsts.pop(0)
        frame, result, state = run.first_seen[condition]
        path = picture_path(prefix, condition.value.lower())
        if write_image_safely(path, draw_driver_state(frame.image, result, state, intrinsics)):
            lines.append(f"  {state.t:7.2f} s   picture saved: {path.name}")
    return lines


def save_checkpoint(
    run: MonitorRun,
    saver: LiveSaver,
    prefix: Path,
    intrinsics: CameraIntrinsics,
    settings: MonitorSettings,
) -> None:
    """Everything so far, power-cut safe: CSV rows and events, the chart, the driver."""
    if run.last_state is None:
        return
    saver.save(run.last_state.t, run.signals.rows, run.engine.events, run.journey_start)
    run.signals.draw_chart(
        prefix.with_name(f"{prefix.name}_signals.png"), settings, run.engine.alerts
    )
    if run.snapshot is not None:
        frame, result, state = run.snapshot
        picture = draw_driver_state(frame.image, result, state, intrinsics)
        write_image_safely(picture_path(prefix, "driver"), picture)


def save_files(
    run: MonitorRun,
    prefix: Path,
    intrinsics: CameraIntrinsics,
    settings: MonitorSettings,
    soundtrack: Sound | None = None,
) -> list[Path]:
    """CSV, chart, events, the soundtrack, the last face frame and each condition's first."""
    written: list[Path] = []
    if not run.signals.rows:
        return written
    csv_path = prefix.with_name(f"{prefix.name}_signals.csv")
    run.signals.write_csv(csv_path)
    written.append(csv_path)
    chart_path = prefix.with_name(f"{prefix.name}_signals.png")
    if run.signals.draw_chart(chart_path, settings, run.engine.alerts):
        written.append(chart_path)
    if run.engine.events:
        events_path = prefix.with_name(f"{prefix.name}_events.jsonl")
        write_jsonl(events_path, run.engine.events, run.journey_start)
        written.append(events_path)
    if soundtrack is not None:
        written.append(write_wav(prefix.with_name(f"{prefix.name}_alerts.wav"), soundtrack))
    pictures = {"driver": run.snapshot} | {c.value.lower(): v for c, v in run.first_seen.items()}
    for name, item in pictures.items():
        if item is None:
            continue
        frame, result, state = item
        path = picture_path(prefix, name)
        if write_image_safely(path, draw_driver_state(frame.image, result, state, intrinsics)):
            written.append(path)
    return written


def save_trip(run: MonitorRun, prefix: Path, driver_id: DriverIdSession | None) -> Path | None:
    """0.9.0: the trip summary (trips.py) - who drove, how long and far, alerts heard."""
    if not run.signals.rows:
        return None
    from dms.event_log import event_record

    rows = run.signals.rows
    trip = build_trip(
        prefix.name,
        run.journey_start,
        [r.t for r in rows],
        [r.speed_kmh for r in rows],
        [event_record(e, run.journey_start) for e in run.engine.events],
        driver_id.record() if driver_id is not None else None,
    )
    return write_trip(prefix, trip)


def step_rows(
    run: MonitorRun, work_ms: float, pipeline: str, lane: ObjectLane | None
) -> list[tuple[str, str]]:
    """0.9.8: where each picture's time goes - per model: prepare (processor), model (the
    Hailo chip, with the transfer and any wait for another model), decode (processor)."""

    def three(prefix: str) -> str:
        parts = []
        for step, name in (("prepare", "prepare"), ("model", "chip"), ("decode", "decode")):
            stats = run.steps.get(f"{prefix}{step}")
            parts.append(f"{name} {stats.mean:.1f}" if stats is not None else f"{name} -")
        return " / ".join(parts) + " ms"

    rows: list[tuple[str, str]] = []
    if "face detect.model" in run.steps:
        rows.append(("Face steps", f"find: {three('face detect.')}; landmarks: "
                     f"{three('face landmarks.')}"))  # fmt: skip
    if "objects model" in run.steps:
        rows.append(("Object steps", three("objects ")))
    share = run.object_frames / run.frames if run.frames else 0.0
    models = run.pipeline_ms.mean + run.object_ms.mean * share + run.state_ms.mean
    if pipeline == "on" and lane is not None:
        rows.append(("Pipeline", lane.describe_run()))
        rows.append(
            ("Overlap", f"the models' own time {models:.1f} ms per picture, the loop needed "
             f"{work_ms:.1f} ms: {models - work_ms:+.1f} ms gained by working side by side")
        )  # fmt: skip
    else:
        rows.append(("Pipeline", "off - one step after the other (--pipeline on to overlap)"))
        rows.append(
            ("Rest of loop", f"{work_ms - models:.1f} ms per picture besides the models and "
             "the driver state (files, clips, preview, sounds, Python)")
        )  # fmt: skip
    return rows


def save_road_events(run: MonitorRun, prefix: Path) -> Path | None:
    """0.9.9: driveN_road_events.jsonl - the road events (recorded only): harsh brakes and
    accelerations, and (part 2) following too close - numbered R1, R2 ... in the order they
    started. Written once the car has given a speed, even with no event (= checked, none
    found), or as soon as there is a road event."""
    harsh_checked = run.harsh is not None and run.harsh.readings > 0
    if run.harsh is not None:  # harsh events found outside record() (tools, tests)
        known = {id(e) for e in run.road_book.events}
        for event in run.harsh.events:
            if id(event) not in known:
                run.road_book.add(event)
    if not harsh_checked and not run.road_book.events:
        return None
    path = prefix.with_name(f"{prefix.name}_road_events.jsonl")
    run.road_book.write(path, run.journey_start)
    return path


def make_harsh(args: argparse.Namespace) -> HarshDetector | None:
    """0.9.9: the harsh-driving detector, or None with --harsh off."""
    if args.harsh == "off":
        return None
    return HarshDetector(HarshSettings(brake_g=args.harsh_brake_g, accel_g=args.harsh_accel_g))


def phone_model_choice(args: argparse.Namespace) -> Path | None:
    """--phone-model: a .hef for phones, or None (off).

    Not given: models/yolov8s.hef if it exists and the main model is ours (two-models
    update) - with --simulated, off. "none": off. A path: that model (it must exist; with
    --simulated, a scripted COCO model stands in for it).
    """
    if args.no_objects or args.phone_model == "none":
        return None
    if args.phone_model is None:  # automatic
        if args.simulated or args.object_labels != "dms":
            return None
        return DEFAULT_PHONE_MODEL if DEFAULT_PHONE_MODEL.is_file() else None
    return Path(args.phone_model)


@contextmanager
def open_models(
    args: argparse.Namespace,
    seat: SeatSettings | None = None,
    road: list[ObjectDetector] | None = None,
) -> Iterator[tuple[FaceAnalyzer, ObjectModels | None]]:
    """The face analyzer and the object models (None with --no-objects).

    On the Hailo-8, all the models share ONE device: HailoRT's scheduler switches the chip
    between them. --simulated uses the scripted models instead: no chip, no .hef files.
    With a phone model (two-models update) the two object models take turns.
    """
    labels = LABEL_SETS[args.object_labels]
    phone = phone_model_choice(args)
    if not args.simulated and not args.no_objects and not args.objects.is_file():
        raise ModelError(
            f"object model {args.objects} not found - train and compile it (Stage 4 guide, "
            "Parts 6-8), or use --objects models/yolov8s.hef --object-labels coco, "
            "or --no-objects"
        )
    if not args.simulated and phone is not None and not phone.is_file():
        raise ModelError(f"phone model {phone} not found - or use --phone-model none")
    if args.simulated:
        analyzer = FaceAnalyzer(
            FaceDetector(SimulatedDetectorModel(), score_threshold=args.score_threshold),
            LandmarkEstimator(ScriptedDriverModel(fps=args.fps)),
            lock=DriverLock(seat),
        )
        objects = None
        if not args.no_objects:
            turns = 2 if phone is not None else 1  # each model runs every 2nd object frame
            fps = args.fps / args.object_every / turns
            main = ObjectDetector(ScriptedObjectModel(labels, fps=fps), labels)
            phone_detector = None
            if phone is not None:
                model = ScriptedObjectModel(COCO_LABELS, fps=fps)
                phone_detector = ObjectDetector(model, COCO_LABELS)
            objects = ObjectModels(main, phone_detector, view_choice(args))
        attach_embedder(args, analyzer, None)  # 0.9.0
        if road is not None:  # a scripted road scene (in the 640x640 crop) stands in for it
            model = scripted_crop_road_model(args.road_fps)
            road.append(
                ObjectDetector(
                    model,
                    COCO_LABELS,
                    score_threshold=0.3,
                    max_objects=40,
                    label_min_scores=ROAD_MIN_SCORES,
                )
            )
        yield analyzer, objects
        return
    with HailoDevice() as device:
        analyzer = FaceAnalyzer(
            FaceDetector(device.load(args.detector), score_threshold=args.score_threshold),
            LandmarkEstimator(device.load(args.landmarks)),
            lock=DriverLock(seat),
        )
        objects = None
        if not args.no_objects:
            main = ObjectDetector(device.load(args.objects), labels)
            phone_detector = None
            if phone is not None:
                phone_detector = ObjectDetector(device.load(phone), COCO_LABELS)
            objects = ObjectModels(main, phone_detector, view_choice(args))
        attach_embedder(args, analyzer, device)  # 0.9.0
        if road is not None:  # 0.9.7: the road model, at a lower priority than the driver's
            if not args.road_model.is_file():
                raise ModelError(f"road model {args.road_model} not found - or use --road off")
            model = device.load(args.road_model, priority=PRIORITY_ROAD)
            road.append(
                ObjectDetector(
                    model,
                    COCO_LABELS,
                    score_threshold=0.3,
                    max_objects=40,
                    label_min_scores=ROAD_MIN_SCORES,
                )
            )
        yield analyzer, objects


def attach_embedder(args: argparse.Namespace, analyzer: FaceAnalyzer, device: object) -> None:
    """0.9.0: the driver-ID face model on the same Hailo device - or None and why. A missing
    or broken model never stops a drive: Driver ID is then simply off."""
    analyzer.embedder, analyzer.embedder_note = None, "off (--driver-id off)"
    path = driver_id_choice(args)
    if path is None:
        if getattr(args, "driver_id", "off") == "auto":
            analyzer.embedder_note = (
                "off (models/arcface_mobilefacenet.hef not found - ./scripts/get_face_id_model.sh)"
            )
        return
    if args.simulated:
        analyzer.embedder = FaceEmbedder(SimulatedFaceModel(), SIMULATED_FINGERPRINT)
        return
    try:
        analyzer.embedder = load_embedder(device, path)
    except ModelError as error:
        analyzer.embedder_note = f"off ({error})"


def make_speed_source(args: argparse.Namespace) -> SpeedSource:
    """The speed source the options ask for (Stage 6)."""
    if args.speed is not None:
        return FixedSpeed(args.speed)
    if args.vehicle == "scripted":
        return ScriptedVehicle()
    if args.vehicle == "obd":
        return ObdSpeedSource(args.obd_device or saved_device())
    if args.vehicle == "obd-usb":  # wired OBD update: the same reader, a serial cable
        return ObdSpeedSource(
            args.obd_port or saved_port(), opener=open_serial_elm327, name="USB OBD adapter"
        )
    if args.vehicle == "simulated-obd":
        return ObdSpeedSource("simulated", opener=lambda _device: open_simulated_elm327())
    return NoSpeed()


def make_player(args: argparse.Namespace) -> AlertPlayer | NoAudio:
    """The alert player the options ask for (Stage 7) - NoAudio for --audio none."""
    if args.audio == "none":
        return NoAudio()
    pack = SoundPack.load(args.sounds, AlertStyle(args.alert_sound), args.lead_in)
    if args.audio == "silent":
        output: AudioOutput = SilentOutput()
    else:
        player = find_player() if args.audio == "auto" else args.audio
        if player is None:
            raise AudioError(
                f"no player installed ({', '.join(PLAYERS)}) - sudo apt install "
                "pulseaudio-utils, or use --audio silent or none"
            )
        output = CommandOutput(player, args.audio_device)
    return AlertPlayer(output, pack)


def soundtrack_of(
    player: AlertPlayer | NoAudio, zero: float | None, run: MonitorRun
) -> Sound | None:
    """What the driver heard, from the first frame (zero, on the player's clock) to the end."""
    records = player.history
    if zero is None or not records or run.last_state is None:
        return None
    last_end = max((r.end_t or r.start_t + r.request.clip.duration_s) for r in records)
    length = max(run.last_state.t, last_end - zero) + 0.5
    return render_soundtrack(records, zero, length)


def belt_light_line(monitor: DriverMonitor, detector: ObjectModels | None) -> str:
    """How long the belt could be judged, and how long the chest was too dark to tell."""
    if detector is None or ObjectKind.SEATBELT not in detector.kinds:
        return ""
    b = monitor.behaviours
    s = monitor.settings.behaviours
    memory = "seen worn" if b.belt.times_worn else "never seen worn"
    sure = ""
    if s.belt_sure_missing_below is not None:  # belt sure-missing update
        sure = f"; unsure 'missing' readings ignored {b.belt.unsure_s:.0f} s (belt rule: sure)"
    return (
        f"judged {b.belt_judged_s:.0f} s, too dark {b.belt_dark_s:.0f} s "
        f"(chest brightness below {s.belt_min_brightness:g} or contrast below "
        f"{s.belt_min_contrast:g} - an IR light fixes that); belt memory: {memory}{sure}"
    )


def belt_rule_line(s: BehaviourSettings) -> str:
    """Belt sure-missing update: the start-up line."""
    if s.belt_sure_missing_below is None:
        return "classic (--belt-rule classic): a belt score at or below 0.3 = missing"
    return (
        f"sure - once the belt was seen worn, 'missing' needs a belt score at or below "
        f"{s.belt_sure_missing_below:g} (0.3 before it was seen worn)"
    )


# ---------------------------------------------------------------------------------------
# Belt update (0.7.5): the belt checker, and whether NO_SEATBELT may make a sound
# ---------------------------------------------------------------------------------------


def belt_checker_choice(args: argparse.Namespace) -> Path | None:
    """--belt-checker: a file, 'none', or (not given) models/belt_checker.npz if it exists.
    Never without an object model (the belt is judged on its frames) or with --simulated
    (the scripted driver's belt needs no checker) - unless a file is named."""
    if args.belt_checker == "none" or args.no_objects:
        return None
    if args.belt_checker is not None:
        return Path(args.belt_checker)
    if args.simulated:
        return None
    return BELT_CHECKER_PATH if BELT_CHECKER_PATH.is_file() else None


def load_belt_checker(args: argparse.Namespace) -> BeltChecker | BeltNetChecker | None:
    """Update 0.7.11: the belt NETWORK (models/belt_net.npz, belt_net.py) comes first when
    it is there - unless --belt-checker names a file or none. If it cannot be loaded (no
    ONNX Runtime, a file missing), the drive goes on with the HOG checker and says why on
    the Belt checker line - a belt checker never stops a drive."""
    global BELT_NET_PROBLEM
    BELT_NET_PROBLEM = ""
    if args.belt_checker is None and not args.simulated and not args.no_objects:
        if BELT_NET_PATH.is_file():
            try:
                return BeltNetChecker.load(BELT_NET_PATH)
            except BeltCheckerError as error:
                BELT_NET_PROBLEM = f"belt network NOT used ({error}) - the HOG checker instead"
    path = belt_checker_choice(args)
    if path is None:
        return None
    if path.suffix == ".npz" and path.name.startswith("belt_net"):
        return BeltNetChecker.load(path)  # named on purpose: an error stops the start
    return BeltChecker.load(path)


BELT_NET_PROBLEM = ""  # why the belt network was not used (for the Belt checker line)


def load_eye_net(args: argparse.Namespace) -> tuple[EyeNetChecker | None, str]:
    """Update 0.7.15: the eye network in SHADOW mode - its closures are recorded, never
    sounded. auto (default): models/eye_net.npz in the car (not --simulated); none; or a
    file. In auto, a problem never stops a drive - the line says why it is not used."""
    if args.eye_net == "none" or (args.simulated and args.eye_net == "auto"):
        return None, "none"
    path = EYE_NET_PATH if args.eye_net == "auto" else Path(args.eye_net)
    if args.eye_net == "auto" and not path.is_file():
        return None, f"none ({path} not found - it comes with update 0.7.15)"
    try:
        checker = EyeNetChecker.load(path)
    except EyeNetError as error:
        if args.eye_net != "auto":
            raise
        return None, f"NOT used ({error})"
    return checker, f"{checker.describe()}; SHADOW mode: recorded, never sounds"


def load_eye_model_choice(args: argparse.Namespace) -> tuple[EyeStateModel | None, str]:
    """--eye-model: none, a path, or (not given) models/open_closed_eye.onnx if it exists.
    Returns the model (or None) and the start-up line.

    The eye model is only RECORDED in 0.7.8: a missing or broken default file must never
    stop a drive (drive 12: a 1061-byte error page saved as the model did). Only a file
    named with --eye-model on purpose is an error when it cannot be read."""
    if args.eye_model == "none" or args.simulated and args.eye_model is None:
        return None, "none"
    if args.eye_model is not None:
        model = EyeStateModel(Path(args.eye_model))  # asked for: an error if unusable
        return model, eye_model_line(model)
    try:
        model = load_eye_model(EYE_MODEL_PATH)
    except EyeModelError as error:
        return None, f"NOT USED - {error}; the drive runs without it"
    return model, eye_model_line(model)


def eye_model_line(model: EyeStateModel | None) -> str:
    if model is None:
        return f"none ({EYE_MODEL_PATH} not found: bash scripts/get_eye_model.sh)"
    return f"{model.path} - recorded only (eye_closed_left / _right in the CSV)"


def belt_alerts_sound(
    args: argparse.Namespace, checker: BeltChecker | BeltNetChecker | None
) -> bool:
    """--belt-alerts: on, off, or auto = sound only with a checker that PASSED its
    unseen-outfit test (dms.belt_train) - or with --simulated, whose scripted belt is never
    wrong. Drive 6: the object model alone was wrong 77 % of the time."""
    if args.belt_alerts != "auto":
        return args.belt_alerts == "on"
    if args.simulated and checker is None:
        return True
    return checker is not None and checker.model.passed


def event_engine(belt_sound: bool, eye_sound: bool = True) -> EventEngine:
    """The journey's event engine - NO_SEATBELT recorded only (INFO) when it may not sound,
    and (update 0.7.8) MICROSLEEP and DROWSY too until the eyes can be trusted."""
    settings = EventSettings()
    if not belt_sound:
        settings = settings.recorded_only(Condition.NO_SEATBELT)
    if not eye_sound:
        settings = settings.quiet_eyes()
    return EventEngine(settings)


def seat_for(args: argparse.Namespace, settings: MonitorSettings) -> SeatSettings:
    """The driver's seat for the lock. --simulated: the default seat (driver side right,
    learned in 20 s) - the scripted driver sits in the MIDDLE of the test picture, not in
    your calibrated seat (on the Pi, with your settings file, the desk runs found no
    driver at all: 10 tests failed)."""
    if args.simulated:
        return SeatSettings(driver_side=settings.seat.driver_side)
    return settings.seat


def eye_alerts_sound(args: argparse.Namespace) -> bool:
    """--eye-alerts (update 0.7.8): on, off, or auto = MICROSLEEP and DROWSY silent (recorded
    only) in the car - the eye measure is not good enough yet (event_rules.quiet_eyes) - but
    sounding with --simulated, whose scripted eyes are never wrong."""
    if args.eye_alerts != "auto":
        return args.eye_alerts == "on"
    return bool(args.simulated)


def eye_alerts_line(args: argparse.Namespace, sound: bool) -> str:
    if sound:
        why = "--eye-alerts on" if args.eye_alerts == "on" else "simulated"
        return f"microsleep and drowsy SOUND ({why}); sleep (3 s) sounds"
    return (
        "microsleep and drowsy recorded only, silent - until the eye model passes its test "
        "(update 0.7.9); sleep (eyes closed 3 s) still sounds"
    )


def belt_checker_line(
    args: argparse.Namespace, checker: BeltChecker | BeltNetChecker | None, sound: bool
) -> str:
    """One line for the start and the report: which checker, and what the belt alert does."""
    what = checker.describe() if checker is not None else "none - the object model's seatbelt"
    if BELT_NET_PROBLEM:
        what = f"{BELT_NET_PROBLEM}: {what}"
    if sound:
        why = "--belt-alerts on" if args.belt_alerts == "on" else "the checker passed"
        if args.belt_alerts == "auto" and checker is None:
            why = "simulated"
        return f"{what}; belt alerts SOUND ({why})"
    if args.belt_alerts == "off":
        return f"{what}; belt alerts recorded only (--belt-alerts off)"
    return (
        f"{what}; belt alerts recorded only, silent - until a checker passes its test, "
        "including 1 h of real driving (update 0.7.10; --belt-alerts on to force them)"
    )


def settings_choice(value: str | None) -> Path | None:
    """--settings: a file, 'none' for the built-in defaults, or (not given) the default file
    if it exists - so after dms.calibrate, every run uses your calibration."""
    if value == "none":
        return None
    if value is not None:
        return Path(value)
    return SETTINGS_PATH if SETTINGS_PATH.is_file() else None


def describe_objects(detector: ObjectModels | None, args: argparse.Namespace) -> str:
    """One line: which object model(s), which labels, and what they can (not) see."""
    if detector is None:
        return "off (--no-objects)"
    seen = [kind.value for kind in ObjectKind if kind in detector.kinds]
    missing = [kind.value for kind in ObjectKind if kind not in detector.kinds]
    line = f"{detector.describe()}, labels {args.object_labels}: sees {', '.join(seen) or 'none'}"
    if missing:
        line += f" - not {', '.join(missing)}"
    if args.object_every > 1:
        line += f", every {args.object_every} frames"
    if detector.phone is not None:
        line += " (each model every " + str(2 * args.object_every) + ")"
    return line


# ---------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Watch the driver: drowsiness, distraction, phone, smoking and seatbelt."
    )
    parser.add_argument("--seconds", type=float, default=60.0, help="how long to run (60)")
    parser.add_argument("--fps", type=float, default=30.0, help="frames per second (30)")
    parser.add_argument(
        "--lens-position",
        type=parse_lens_position,
        default=DEFAULT_LENS_POSITION,
        help="fixed focus in dioptres = 1 / metres (1.5), or none",
    )
    parser.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR, help="SCRFD .hef")
    parser.add_argument("--landmarks", type=Path, default=DEFAULT_LANDMARKS, help="landmark .hef")
    parser.add_argument(
        "--score-threshold", type=float, default=0.5, help="minimum face score, 0 to 1 (0.5)"
    )
    parser.add_argument(
        "--objects", type=Path, default=DEFAULT_OBJECTS, help="object detector .hef (YOLO + NMS)"
    )
    parser.add_argument(
        "--object-labels",
        choices=sorted(LABEL_SETS),
        default="dms",
        help="class names of that model: dms (ours: phone, cigarette, seatbelt) or coco",
    )
    parser.add_argument(
        "--object-every", type=int, default=1, help="run the object model on every Nth frame (1)"
    )
    parser.add_argument("--no-objects", action="store_true", help="face models only (Stage 3)")
    parser.add_argument(
        "--phone-model",
        default=None,
        help=f"a COCO .hef for the phone, taking turns with --objects (default: "
        f"{DEFAULT_PHONE_MODEL} if it exists), or none",
    )
    parser.add_argument(
        "--vehicle",
        choices=("none", "scripted", "obd", "obd-usb", "simulated-obd"),
        default="none",
        help="where the speed comes from: none (unknown), scripted (a scripted trip), "
        "obd (the Veepeak over Bluetooth), obd-usb (a wired USB adapter), "
        "simulated-obd (a pretend adapter)",
    )
    parser.add_argument(
        "--obd-port",
        default=None,
        help="with --vehicle obd-usb: the serial port, e.g. /dev/obd (default: $DMS_OBD_PORT, "
        "else /dev/obd, /dev/serial/by-id/..., /dev/ttyUSB0)",
    )
    parser.add_argument(
        "--obd-device",
        default=None,
        help="with --vehicle obd: the adapter's address AA:BB:CC:DD:EE:FF or exact name "
        "(default: $DMS_OBD_DEVICE, else the first that looks like an OBD adapter)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=None,
        help="pretend vehicle speed in km/h for the whole run (instead of --vehicle)",
    )
    parser.add_argument(
        "--audio",
        choices=("none", "auto", *PLAYERS, "silent"),
        default="none",
        help="how alerts are heard: none (printed only), auto (the first installed player), "
        f"{', '.join(PLAYERS)}, or silent (a pretend speaker: real timing, no sound)",
    )
    parser.add_argument(
        "--audio-device", default=None, help="an output name from python -m dms.audio_check --list"
    )
    parser.add_argument(
        "--sounds", type=Path, default=DEFAULT_FOLDER, help="the folder with your WAV files"
    )
    parser.add_argument(
        "--alert-sound",
        choices=[style.value for style in AlertStyle],
        default=AlertStyle.TONE_AND_VOICE.value,
        help="what an alert is made of (tone+voice)",
    )
    parser.add_argument(
        "--lead-in",
        type=float,
        default=0.0,
        help="seconds of silence before every alert (0; about 0.5 for Bluetooth)",
    )
    parser.add_argument(
        "--settings",
        default=None,
        help=f"your settings file (default: {SETTINGS_PATH} if it exists), or none for the "
        "built-in defaults",
    )
    parser.add_argument(
        "--simulated", action="store_true", help="FakeCamera + a scripted driver, no hardware"
    )
    parser.add_argument(
        "--prefix", type=Path, default=DEFAULT_PREFIX, help="start of the saved files' names"
    )
    parser.add_argument("--no-files", action="store_true", help="save no CSV, chart or pictures")
    parser.add_argument(
        "--preview",
        type=int,
        nargs="?",
        const=DEFAULT_PORT,
        default=None,
        metavar="PORT",
        help=f"serve a live page for your phone's browser (port {DEFAULT_PORT}); see preview.py",
    )
    parser.add_argument(
        "--preview-fps", type=float, default=8.0, help="pictures a second on that page (8)"
    )
    parser.add_argument(
        "--belt-checker",
        default=None,
        help=f"the belt checker trained in your car (default: {BELT_CHECKER_PATH} if it "
        "exists), or none",
    )
    parser.add_argument(
        "--belt-alerts",
        choices=("auto", "on", "off"),
        default="auto",
        help="NO_SEATBELT sound: auto = only with a checker that passed its test (default), "
        "on, or off (recorded only)",
    )
    parser.add_argument(
        "--eye-model",
        default=None,
        help=f"the eye-state model (default: {EYE_MODEL_PATH} if it exists), or none - "
        "update 0.7.8: its answer is recorded, not used for alarms yet",
    )
    parser.add_argument(
        "--eye-net",
        default="auto",
        help=f"update 0.7.15: the eye network, SHADOW mode (recorded, never sounds): auto = "
        f"{EYE_NET_PATH} in the car (default), none, or a file",
    )
    parser.add_argument(
        "--belt-rule",
        choices=("sure", "classic"),
        default="sure",
        help="belt sure-missing update - sure (default): once the belt was seen worn, 'missing'"
        " needs a belt score at or below 0.15; classic: as before (0.3)",
    )
    parser.add_argument(
        "--cigarette-check",
        choices=CIGARETTE_CHECK_MODES,
        default="on",
        help="cigarette check update: a second look at every cigarette box - on (default):"
        " a pen, knife or toothpick no longer counts for SMOKING; shadow: recorded only; off",
    )
    parser.add_argument(
        "--no-eye-pictures",
        action="store_true",
        help="do not save the small eye pictures (<prefix>_eyes/, about 2 MB per 10 min)",
    )
    parser.add_argument(
        "--eye-alerts",
        choices=("auto", "on", "off"),
        default="auto",
        help="MICROSLEEP and DROWSY sound: auto = recorded only in the car until the eye "
        "model passes (default; with --simulated they sound), on, or off",
    )
    parser.add_argument(
        "--object-view",
        choices=("auto", "full", "driver"),
        default="auto",
        help="update 0.7.9: what the object models look at - auto = what dms.smoke_collect "
        f"chose on your car ({VIEW_FILE}; without it the whole frame), full, or driver "
        "(a square around the driver, at full size)",
    )
    parser.add_argument(
        "--no-drive-pictures",
        action="store_true",
        help="update 0.7.9: do not save the chest and driver pictures (<prefix>_chest/, "
        "<prefix>_view/, about 35 MB per 10 min)",
    )
    parser.add_argument(
        "--clips",
        choices=("auto", "off"),
        default="auto",
        help="Stage 8: a video clip around every alert in <prefix>_clips/ (about 1.6 MB "
        "each): auto = on whenever files are saved (default), off",
    )
    parser.add_argument(
        "--clip-before", type=float, default=15.0, help="Stage 8: seconds before the alert (15)"
    )
    parser.add_argument(
        "--clip-after", type=float, default=15.0, help="Stage 8: seconds after the alert (15)"
    )
    parser.add_argument(
        "--driver-id",
        default="auto",
        help="0.9.0: recognise the driver - auto (models/arcface_mobilefacenet.hef if it is "
        "there; simulated with --simulated), off, or a .hef / .onnx file",
    )
    parser.add_argument(
        "--drivers", type=Path, default=Path("data/drivers"), help="0.9.0: the enrolled drivers"
    )
    parser.add_argument(
        "--voice",
        choices=("auto", "piper", "espeak", "none"),
        default="auto",
        help="0.9.0: the greeting's voice - auto (Piper if installed, else espeak-ng), none",
    )
    parser.add_argument(
        "--road",
        choices=("auto", "on", "off"),
        default="auto",
        help="0.9.7: the road camera - auto (on when a road camera is plugged in; off with "
        "--simulated), on, off",
    )
    parser.add_argument(
        "--road-fps",
        type=float,
        default=10.0,
        help="the road model's runs a second, at most (10) - fewer when there is no spare time",
    )
    parser.add_argument(
        "--road-video",
        choices=("on", "off"),
        default="on",
        help="0.9.7: record the road video in <prefix>_road/ (on)",
    )
    parser.add_argument(
        "--road-model", type=Path, default=DEFAULT_ROAD_MODEL, help="0.9.7: the road model (.hef)"
    )
    parser.add_argument("--road-min-free-gb", type=float, help=argparse.SUPPRESS)  # tests
    parser.add_argument(
        "--read-ahead",
        type=int,
        default=4,
        help="0.9.7 fix 4: pictures that may wait for the driver loop (4 = 0.13 s; 0 = off, "
        "the old way: one picture, the older one thrown away)",
    )
    parser.add_argument(
        "--pipeline",
        choices=("on", "off"),
        default="on",
        help="0.9.8: the object model works in its own lane while the face models look at "
        "the next picture - the same results, one picture later (0.9.9 part 2: on; off = "
        "one step after the other, as before)",
    )
    parser.add_argument(
        "--harsh",
        choices=("on", "off"),
        default="on",
        help="0.9.9: find harsh braking and acceleration in the OBD speed (recorded only: "
        "no sound, no score; on)",
    )
    parser.add_argument(
        "--harsh-brake-g",
        type=float,
        default=HarshSettings.brake_g,
        help=f"0.9.9: a harsh brake from this deceleration in g ({HarshSettings.brake_g:g})",
    )
    parser.add_argument(
        "--harsh-accel-g",
        type=float,
        default=HarshSettings.accel_g,
        help=f"0.9.9: a harsh acceleration from this in g ({HarshSettings.accel_g:g})",
    )
    parser.add_argument(
        "--road-detect",
        choices=("spare", "off"),
        default="spare",
        help="0.9.9 part 2: the road model - spare (default): live, in the driver loop's "
        "spare time, on the middle 640x640 of the road picture (up to --road-fps a second); "
        "off: only the road video (run the model later: python -m dms.road_replay DRIVE)",
    )
    parser.add_argument(
        "--road-spare-ms",
        type=float,
        default=SpareSettings.min_left_ms,
        help=f"0.9.9 part 2: start a road run only with this many ms left before the next "
        f"driver picture ({SpareSettings.min_left_ms:g})",
    )
    parser.add_argument(
        "--lane-alerts",
        choices=("record", "sound"),
        default="sound",
        help="LANE_DEPARTURE with a sound (default since 0.9.9 part 6, your choice after "
        "send40) or recorded only",
    )
    return parser


def road_choice(args: argparse.Namespace) -> tuple[bool, str]:
    """0.9.7: (use the road camera?, the line for the terminal)."""
    if args.road == "off":
        return False, "off (--road off)"
    if args.simulated:
        if args.road == "on":
            return True, "simulated (FakeCamera + a scripted road)"
        return False, "off (--simulated; --road on simulates one)"
    present, why = road_camera_present()
    if present:
        return True, why
    if args.road == "on":
        return True, f"asked for, but {why}"  # starting it reports the error
    return False, f"off - {why}"


def make_road_process(
    args: argparse.Namespace, share: CropShare | None = None, model_line: str = ""
) -> tuple[RoadProcess | None, str]:
    """0.9.7 fix 3: the road camera and its video in their OWN program (dms.road_record),
    so the road camera never slows this program. Never stops the driver monitor.
    0.9.9 part 2: with a share, it also hands over the road model's picture."""
    prefix = args.prefix
    if args.no_files:  # nothing is kept: the video goes to a throw-away place
        prefix = Path(tempfile.gettempdir()) / "dms-road-nofiles" / "drive"
    road = RoadProcess(
        prefix,
        video=args.road_video == "on" and not args.no_files,
        simulated=args.simulated,
        calibration=ROAD_CALIBRATION_PATH,
        min_free_gb=args.road_min_free_gb,
        share=share.name if share is not None else None,
    )
    if not road.start():
        return None, f"off - {road.error}"
    lines = [
        "starting in its own program (dms.road_record) - the driver monitor does not wait",
        model_line
        or "model off - only the video (--road-detect off); later: python -m dms.road_replay",
    ]
    return road, ("\n" + " " * 16).join(lines)


def road_model_choice(args: argparse.Namespace, use_road: bool) -> tuple[bool, str]:
    """0.9.9 part 2: (run the road model live?, why not). On whenever the road camera is on,
    unless --road-detect off - or its .hef is missing (then the drive goes on without it)."""
    if not use_road:
        return False, ""
    if args.road_detect == "off":
        return (
            False,
            "model off - only the video (--road-detect off); later: python -m dms.road_replay",
        )
    if not args.simulated and not args.road_model.is_file():
        return False, f"model off - {args.road_model} not found (the video is still recorded)"
    return True, ""


def road_model_line(detector: ObjectDetector, args: argparse.Namespace) -> str:
    """0.9.9 part 2: the start-up line (the distances' lens is known once the road camera
    has started: the report's "Road distance" row shows what was used)."""
    priority = getattr(detector.model, "priority_note", "")
    return (
        f"model {detector.describe()}{', ' + priority if priority else ''} - in the spare "
        f"time, up to {args.road_fps:g} a second, on the middle 640x640 at full size"
    )


def holding(behaviour: BehaviourState, recent_s: float = 3.0) -> str:
    """For the driver pictures' names: "c" a cigarette seen in the last 3 s, "p" a phone,
    "n" neither."""
    for kind, letter in ((behaviour.cigarette, "c"), (behaviour.phone, "p")):
        if kind.seen_ago_s is not None and kind.seen_ago_s <= recent_s:
            return letter
    return "n"


def view_choice(args: argparse.Namespace) -> ViewChoice:
    """--object-view: the file's choice (auto), or the same view for both models.

    Update 0.7.10: with --simulated, auto ignores models/object_view.json - a desk run must
    not depend on the car's settings (as the calibrated seat since 0.7.8). On the Pi the
    smoking session had written that file, and a desk test failed because of it."""
    if args.object_view == "auto" and args.simulated:
        return ViewChoice(about="--simulated: the whole frame (the car's choice is ignored)")
    if args.object_view == "auto":
        return load_choice(VIEW_FILE)
    return ViewChoice(args.object_view, args.object_view, f"--object-view {args.object_view}")


def preview_summary(preview: PreviewServer | None) -> str:
    """'port 8080, 412 pictures sent' - or '' without --preview."""
    if preview is None:
        return ""
    return f"port {preview.port}, {preview.frames_sent} pictures sent"


def make_clips(args: argparse.Namespace) -> tuple[ClipRecorder | None, str]:
    """Stage 8: the clip recorder, or None and why. Never stops a drive: without ffmpeg
    the drive goes on, without clips."""
    if args.no_files:
        return None, "off (--no-files)"
    if args.clips == "off":
        return None, "off (--clips off)"
    try:
        settings = ClipSettings(before_s=args.clip_before, after_s=args.clip_after)
        encoder = find_encoder()
    except ClipError as error:
        return None, f"NOT recorded ({error})"
    folder = args.prefix.with_name(f"{args.prefix.name}_clips")
    recorder = ClipRecorder(folder, encoder, settings, drive=args.prefix.name)
    return recorder, recorder.describe_setup()


def clip_overlay(
    state: DriverState, face_box: tuple[float, float, float, float] | None, speed: float | None
) -> Overlay:
    """Stage 8: what a clip frame shows - speed, conditions, the face, the counted boxes."""
    boxes = tuple(
        (str(d.kind), d.score, d.box) for d in state.behaviour.counted if d.kind is not None
    )
    return Overlay(speed, tuple(sorted(str(c) for c in state.conditions)), face_box, boxes)


def make_preview(args: argparse.Namespace) -> PreviewServer | None:
    """The live preview, if --preview asks for it (accuracy update)."""
    if args.preview is None:
        return None
    return PreviewServer(PreviewSettings(port=args.preview, fps=args.preview_fps))


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point. Returns the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    speed_bad = args.speed is not None and args.speed < 0
    if args.seconds <= 0 or not 0 < args.score_threshold < 1 or args.object_every < 1 or speed_bad:
        parser.error(
            "--seconds must be positive, --score-threshold between 0 and 1, "
            "--object-every at least 1 and --speed 0 or more"
        )
    if args.speed is not None and args.vehicle != "none":
        parser.error("use --speed (pretend) or --vehicle (a source), not both")
    if args.obd_device is not None and args.vehicle != "obd":
        parser.error("--obd-device only works with --vehicle obd")
    if args.obd_port is not None and args.vehicle != "obd-usb":
        parser.error("--obd-port only works with --vehicle obd-usb")
    if args.lead_in < 0:
        parser.error("--lead-in must be 0 or more")
    if not 1 <= args.road_fps <= 15:
        parser.error("--road-fps must be between 1 and 15")
    if not 0 <= args.read_ahead <= 15:
        parser.error("--read-ahead must be between 0 and 15")
    try:
        spare_settings = SpareSettings(min_left_ms=args.road_spare_ms, max_rate=args.road_fps)
    except ValueError as error:
        parser.error(str(error))
    # fix 4: the road camera's program gets core 0, this program cores 1-3 - set FIRST, so
    # every thread started from here on inherits it (a real drive only: not --simulated)
    cores_line = ""
    if args.road != "off" and not args.simulated:
        cores_line = pin(driver_cores())
    if args.audio_device is not None and args.audio not in ("auto", *PLAYERS):
        parser.error("--audio-device needs --audio auto, paplay, pw-play or aplay")
    try:
        settings = CameraSettings(fps=args.fps, lens_position=args.lens_position)
    except ValueError as error:
        parser.error(str(error))

    intrinsics = CameraIntrinsics.from_lens(settings.width, settings.height)
    settings_path = settings_choice(args.settings)
    about: dict[str, object] = {}
    monitor_settings = MonitorSettings()
    if settings_path is not None:
        try:
            monitor_settings, about = load_settings(settings_path)
        except SettingsError as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return 1
    settings_line = describe_settings(settings_path, about)
    try:
        checker = load_belt_checker(args)
    except BeltCheckerError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    belt_sound = belt_alerts_sound(args, checker)
    checker_line = belt_checker_line(args, checker, belt_sound)
    try:
        eye_model, model_line = load_eye_model_choice(args)
    except EyeModelError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    try:
        eye_net, eye_net_line = load_eye_net(args)
    except EyeNetError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    shadow = None
    if eye_net is not None:
        where = None if args.no_files else args.prefix.with_name(f"{args.prefix.name}_eyenet.csv")
        shadow = ShadowLog(where)
    if args.belt_rule == "classic":  # belt sure-missing update: the rule as before
        monitor_settings = replace(
            monitor_settings,
            behaviours=replace(monitor_settings.behaviours, belt_sure_missing_below=None),
        )
    monitor = DriverMonitor(intrinsics, monitor_settings, checker, eye_model)
    # Cigarette check update: not with --simulated (its scripted cigarette is not a picture)
    cigarette_check: CigaretteChecker | None = None
    cigarette_line = "none (--simulated or --no-objects)"
    if not args.simulated and not args.no_objects:
        cigarette_check, cigarette_line = load_cigarette_checker(args.cigarette_check)
    monitor.behaviours.cigarette_checker = cigarette_check
    eye_pictures = None
    if not args.no_files and not args.no_eye_pictures:
        eye_pictures = EyePictureSaver(args.prefix.with_name(f"{args.prefix.name}_eyes"))
    drive_pictures = None  # update 0.7.9: the chest and the driver, for testing on real drives
    if not args.no_files and not args.no_drive_pictures:
        drive_pictures = DrivePictures(
            args.prefix.with_name(f"{args.prefix.name}_chest"),
            args.prefix.with_name(f"{args.prefix.name}_view"),
            objects_folder=args.prefix.with_name(f"{args.prefix.name}_objects"),
        )
    # Update 0.7.12: every phone and cigarette box (where, how sure) - drive 20's false
    # phone alarms could not be explained without it
    object_log = None
    if not args.no_files and not args.no_objects:
        object_log = ObjectLog(args.prefix.with_name(f"{args.prefix.name}_objects.csv"))
    driver_view = DriverView()
    clips, clips_line = make_clips(args)  # Stage 8: started here, closed in `finally`
    road_ref: list[RoadProcess | None] = [None]  # 0.9.9 part 2: for the road clips (below)
    if clips is not None:  # 0.9.9 part 2: road events' clips (their own folder)
        clips.road_folder = args.prefix.with_name(f"{args.prefix.name}_road_clips")

        def ask_road_clip(plan: Any) -> None:
            road_program = road_ref[0]
            if road_program is not None:
                road_program.request_clip(ClipJob(
                    plan.name, plan.start, plan.end, clips.road_folder).line())  # fmt: skip

        clips.on_road_plan = ask_road_clip
    camera = open_camera(settings, fake=args.simulated)
    if args.read_ahead > 0 and isinstance(camera, FrameSource):  # fix 4: a short waiting
        camera = ReadAheadSource(camera, args.read_ahead)  # line: a delay loses no picture
    speed = make_speed_source(args)
    eye_sound = eye_alerts_sound(args)
    eye_line = eye_alerts_line(args, eye_sound)
    try:
        harsh = make_harsh(args)  # 0.9.9
    except ValueError as error:
        parser.error(str(error))
    run = MonitorRun(
        motion=MotionGate(monitor_settings.motion),
        engine=event_engine(belt_sound, eye_sound),
        harsh=harsh,
    )
    try:
        preview = make_preview(args)
    except PreviewError as error:
        parser.error(str(error))
    preview_context: AbstractContextManager[object] = (
        preview if preview is not None else nullcontext()
    )
    if preview is not None and clips is not None:
        preview.clips_root = args.prefix.parent  # Stage 8: /clips on the phone
    sound_zero: float | None = None  # the player's clock at the first frame: soundtrack 0 s
    # Update 0.7.6: the CSV and the events saved every 30 s while running (drive 7 was lost)
    saver = None if args.no_files else LiveSaver(args.prefix)
    checkpoint = CarOffCheckpoint()
    sessions: list[DriverIdSession | None] = []  # 0.9.0: filled once the models are loaded
    # 0.9.7: the road camera (its model loads with the others) and the Pi's health
    use_road, road_line = road_choice(args)
    # 0.9.9 part 2: the road model, live in the spare time - on whenever the road camera is
    live_road_model, road_model_note = road_model_choice(args, use_road)
    road_detectors: list[ObjectDetector] | None = [] if live_road_model else None
    road: RoadProcess | None = None
    live_road: LiveRoad | None = None
    road_sound: RoadAlertSound | None = None  # 0.9.9 part 3: the ROLLING_STOP sound
    share: CropShare | None = None
    road_rows: list[tuple[str, str]] = []
    lane: ObjectLane | None = None  # 0.9.8: set below with --pipeline on

    def video_pid() -> int | None:
        return road.ffmpeg_pid() if road is not None else None  # fix 3: the road's ffmpeg

    health_path = None if args.no_files else args.prefix.with_name(f"{args.prefix.name}_health.csv")
    health = HealthMonitor(health_path, ffmpeg_pid=video_pid)
    health.start()
    try:
        player = make_player(args)
        # Models first, then the speed source, the player and the camera: if a model cannot
        # load, the camera is never opened. The speed source and the player each start their
        # own thread and return at once.
        # stop_like_ctrl_c: pkill and a shutdown end the run like Ctrl+C - files written
        with (
            stop_like_ctrl_c(),
            open_models(args, seat_for(args, monitor_settings), road_detectors) as (
                analyzer,
                detector,
            ),
            speed,
            player,
            preview_context,
            camera,
        ):
            objects_line = describe_objects(detector, args)
            print(f"Camera started: {camera.describe()}")
            print(f"Models loaded : {analyzer.describe()}")
            print(f"Object model  : {objects_line}")
            print(f"Speed source  : {speed.describe()}")
            print(f"Audio         : {player.describe()}")
            print(f"Settings      : {settings_line}")
            print(f"Belt checker  : {checker_line}")
            print(f"Belt rule     : {belt_rule_line(monitor_settings.behaviours)}")
            print(f"Eye alarms    : {eye_line}")
            print(f"Eye model     : {model_line}")
            print(f"Eye network   : {eye_net_line}")
            print(f"Cigarette chk : {cigarette_line}")
            print(f"Event clips   : {clips_line}")
            if use_road:  # fix 3: the road camera's own program
                model_line = road_model_note
                if live_road_model and road_detectors:  # 0.9.9 part 2
                    try:
                        calibration = load_road_calibration(ROAD_CALIBRATION_PATH)
                        share = CropShare.create()
                    except (ValueError, OSError) as error:
                        model_line = f"model off - {error}"
                    else:
                        live_road = LiveRoad(
                            share, road_detectors[0], calibration,
                            None if args.no_files else args.prefix, spare_settings,
                            lane_sound=args.lane_alerts == "sound",
                            autocal_path=None if args.no_files or args.simulated else AUTOCAL_PATH,
                        )  # fmt: skip
                        model_line = road_model_line(road_detectors[0], args)
                road, road_line = make_road_process(args, share, model_line)
                road_ref[0] = road
                if road is not None and live_road is not None:
                    road.model_note = "model in the spare time"
                    road.live = live_road  # step 5: model rate + car ahead on the live page
                if road is not None and preview is not None:  # step 5: the road picture on
                    preview.road = road  # the phone again (lost when it got its own program)
            print(f"Road camera   : {road_line}")
            if live_road is not None:  # 0.9.9 part 3: the first road event you hear
                road_sound = RoadAlertSound(
                    "none" if args.audio == "none" else choose_engine(args.voice)[0]
                )
                print(f"Stop signs    : ROLLING_STOP sounds - {road_sound.describe()}")
                print(  # 0.9.9 part 4
                    "Tailgating    : FOLLOWING_DISTANCE sounds - "
                    f"{road_sound.describe(FOLLOWING_DISTANCE)}"
                )
                lane_how = (  # 0.9.9 part 5
                    f"sounds - {road_sound.describe(LANE_DEPARTURE)}"
                    if args.lane_alerts == "sound"
                    else "recorded only (--lane-alerts sound to hear it)"
                )
                print(f"Lanes         : LANE_DEPARTURE {lane_how}; lane changes: no event")
                print(f"Road calib    : auto from the lane lines - {live_road.autocal.describe()}")
            if cores_line and cores_line != "not pinned":  # fix 4
                print(f"CPU cores     : this program on {cores_line} (the road camera: core 0)")
            driver_id, driver_id_line = start_driver_id(  # 0.9.0
                args, analyzer.embedder, analyzer.embedder_note
            )
            sessions.append(driver_id)
            print(f"Driver ID     : {driver_id_line}")
            if saver is not None:
                print(f"Saving        : {saver.describe()}")
            if preview is not None:
                print(f"Preview       : {'  or  '.join(preview.addresses())}  (phone, same Wi-Fi)")
            print(f"Watching for {args.seconds:g} s - face the camera (Ctrl+C stops early)...")

            # 0.9.8: the models of each picture; --pipeline on: the object model in its own
            # lane while the face models look at the next picture (object_lane.py)
            steps = ModelSteps(
                analyzer, detector, driver_view, args.object_every, args.pipeline == "on"
            )
            lane = steps.lane

            period_s = 1.0 / args.fps
            waiting_line = camera if isinstance(camera, ReadAheadSource) else None

            def process(frame: Frame) -> None:
                nonlocal sound_zero  # assign to main()'s variable, not a new local one
                arrived = time.perf_counter()
                if sound_zero is None:
                    sound_zero = time.monotonic()
                if road is not None:  # 0.9.7: the drive's time zero, and the road's news
                    road.set_zero(frame.timestamp_ns)
                    for line in road.notices():
                        print(f"  {(frame.timestamp_ns - road.zero_ns) / 1e9:7.2f} s   {line}")
                done = steps.push(frame)  # 0.9.8: one picture, or the one before
                if live_road is not None:  # 0.9.9 part 2: the chip's spare time - a road run?
                    live_road.set_zero(frame.timestamp_ns)
                    if waiting_line is not None:
                        due, waiting = waiting_line.last_arrival + period_s, waiting_line.waiting
                    else:
                        due, waiting = arrived + period_s, 0
                    live_road.after_models(
                        time.perf_counter(), due, lane is not None and lane.busy, waiting,
                        frame.timestamp_ns,
                    )  # fmt: skip
                for looked in done:
                    finish_frame(
                        looked.frame, looked.result, looked.view, looked.used, looked.objects
                    )

            def finish_frame(
                frame: Frame,
                result: FaceResult,
                view: PixelBox | None,
                used: PixelBox | None,
                objects: ObjectResult | None,
            ) -> None:
                """Everything after the models, for one picture (unchanged by 0.9.8)."""
                face_box = result.driver.box if result.driver is not None else None
                # The picture (the light on the chest) and the speed of the previous frame
                # (learning only on the move, wider limits when slow): 33 ms old, which
                # changes nothing. The motion gate's speed: live, or held for a few seconds.
                speed_kmh = run.last_motion.speed_kmh if run.last_motion is not None else None
                state = monitor.update(frame.timestamp_ns, result, objects, frame.image, speed_kmh)
                if object_log is not None and objects is not None:  # update 0.7.12
                    logged = object_log.add(state.t, objects, used, state.behaviour.counted)
                    if logged and drive_pictures is not None:
                        drive_pictures.object_boxes(state.t, frame.image, logged)
                if eye_net is not None and shadow is not None:  # update 0.7.15: SHADOW mode
                    crops = state.eye_crops
                    facing = eyes_facing_road(state.attention, monitor_settings.eyes.head_limit_deg)
                    eye = near_eye(crops.right, crops.left) if crops and facing else None
                    eye_net.offer(state.t, eye)  # never waits: its own thread looks
                    shadow.add(eye_net.take(), speed_kmh)
                if clips is not None and clips.wants(state.t):  # Stage 8: 15 a second
                    overlay = clip_overlay(state, face_box, speed_kmh)
                    clips.add(state.t, frame.image, overlay)  # a reference: the work is
                    # done in the clip thread (0.03 ms here)
                if driver_id is not None:  # 0.9.0: who drives, then the greeting
                    id_lines = driver_id.update(
                        state.t, frame.image, result.driver, speed_kmh, player
                    )
                    for line in id_lines:
                        print(line)
                    if id_lines and clips is not None:
                        clips.driver = driver_id.record()
                vehicle = speed.sample(state.t)  # never waits: the latest known, right now
                for line in run.record(frame, result, state, objects, vehicle):
                    print(line)
                if live_road is not None:  # 0.9.9 part 2: the road runs finished meanwhile
                    live = vehicle.status == VehicleStatus.LIVE
                    road_speed = vehicle.speed_kmh if live else None
                    for line in live_road.take(road_speed, state.t):
                        print(line)
                    new_road = live_road.new_events()
                    for line in run.add_road_events(new_road, state.t):
                        print(line)
                    for event in new_road:  # 0.9.9 part 3/4: ROLLING_STOP, FOLLOWING_DISTANCE
                        kind = getattr(event, "kind", "")
                        loud = getattr(event, "severity", "info") == "warning"
                        if road_sound is not None and kind in SOUNDED and loud:
                            player.say(road_sound.message(kind))
                if clips is not None:
                    while run.new_road:  # 0.9.9 part 2: a driver clip (+ road clip) each
                        event = run.new_road.pop(0)
                        kind = getattr(event, "kind", "FOLLOWING_DISTANCE")
                        severity = getattr(event, "severity", "info")  # 0.9.9 part 3
                        clips.road_event(ClipEvent(
                            state.t, event.number, kind, severity, "first", speed_kmh, "r"
                        ))  # fmt: skip
                    alert = run.alert
                    if alert is not None:
                        clips.event(
                            ClipEvent(
                                state.t, alert.event, str(alert.condition),
                                str(alert.severity), alert.reason, speed_kmh,
                            ),
                            int(alert.severity),
                        )  # fmt: skip
                    for line in clips.notices():
                        print(line)
                if saver is not None and saver.due(state.t):
                    saver.save(state.t, run.signals.rows, run.engine.events, run.journey_start)
                    save_road_events(run, args.prefix)  # 0.9.9: every 30 s too
                if not args.no_files:  # update 0.7.8: pictures saved the moment they happen
                    for line in save_new_snapshots(run, args.prefix, intrinsics):
                        print(line)
                    if eye_pictures is not None:
                        eye_pictures.maybe_save(state.t, state.eye_crops, state.eyes.closed)
                    if drive_pictures is not None:
                        b = state.behaviour
                        drive_pictures.update(
                            state.t, frame.image, face_box, view, b.belt_score, holding(b)
                        )
                if saver is not None and checkpoint.due(state.t, vehicle):
                    print(f"  {state.t:7.2f} s   car off {CAR_OFF_CHECKPOINT_S:g} s: saving now")
                    save_checkpoint(run, saver, args.prefix, intrinsics, monitor_settings)
                    save_trip(run, args.prefix, driver_id)  # 0.9.0
                if preview is not None and preview.wants_frame():  # only while watched
                    left = args.seconds - (time.monotonic() - sound_zero)  # 0.7.12: the timer
                    info = monitor_info(
                        state, result, run.last_motion, vehicle, monitor_settings,
                        drive_total_s=args.seconds, drive_left_s=left,
                    )  # fmt: skip
                    if driver_id is not None:  # 0.9.0
                        info["driver"] = driver_id.status_text()
                    preview.publish(frame.image, info)
                if run.alert is not None:
                    player.play(run.alert)  # never waits: a queue.put
                for notice in player.notices():  # what the player did since the last frame
                    print(sound_line(state.t, notice))

            try:
                result = run_benchmark(
                    camera, args.seconds, on_frame=process, extra_progress=run.progress_text
                )
                for looked in steps.flush():  # 0.9.8: the last picture, if still waiting
                    finish_frame(
                        looked.frame, looked.result, looked.view, looked.used, looked.objects
                    )
            finally:  # 0.9.7: the road part stops BEFORE its model is released
                steps.close()
                if live_road is not None:  # 0.9.9 part 2: the last road run, then the files
                    live_road.lane.close()
                    for line in live_road.take(None):
                        print(line)
                    live_road.close()
                if clips is not None and road is not None:  # the last road clip: asked for
                    clips.finish_road()  # while the road program still runs
                if road is not None:
                    for line in road.close():
                        print(line)
            camera_line, models_line = camera.describe(), analyzer.describe()
    except (CameraError, ModelError, AudioError, PreviewError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    finally:
        if share is not None:  # 0.9.9 part 2: the shared memory is removed (also on errors)
            share.close()
        health.close()  # 0.9.7: the last health line, and the CSV
        if drive_pictures is not None:
            drive_pictures.close()  # the last pictures written before the report
        if object_log is not None:
            object_log.close()
        if eye_net is not None and shadow is not None:
            eye_net.close()
            shadow.add(eye_net.take())
            shadow.close()
        if cigarette_check is not None:
            cigarette_check.close()
        if clips is not None:  # Stage 8: the clip still recording, and the writer's queue
            for line in clips.close():
                print(line)

    end_t = run.last_state.t if run.last_state is not None else 0.0
    for line in run.finish():
        print(line)
    if live_road is not None:  # 0.9.9 part 2: a following event still open ends now
        last_road_t = live_road.last_t if live_road.last_t is not None else end_t
        for line in live_road.finish(last_road_t):
            print(line)
    if drive_pictures is not None:
        print(f"Drive pictures: {drive_pictures.describe()}")
    if object_log is not None:
        print(f"Object boxes  : {object_log.describe()}")
    if isinstance(checker, BeltNetChecker):  # update 0.7.11
        checker.close()
        print(f"Belt network  : {checker.describe_run()}")
    if eye_net is not None and shadow is not None:  # update 0.7.15
        print(f"Eye network   : {eye_net.describe_run()}")
        print(f"Eye shadow    : {shadow.describe()}")
    if cigarette_check is not None:  # cigarette check update
        print(f"Cigarette chk : {cigarette_check.describe_run()}")
        changed = monitor.behaviours.smoking_changed()
        when = ", ".join(f"{t:.0f} s" for t in changed) or "none"
        if cigarette_check.mode == "on":
            print(f"Cigarette chk : SMOKING alarms stopped (look-alikes): {len(changed)} - {when}")
        else:
            print(f"Cigarette chk : SHADOW - SMOKING alarms it would have stopped: {when}")
    if clips is not None:  # Stage 8
        print(f"Event clips   : {clips.describe_run()}")
    problems = health.problems()  # 0.9.7
    if road is not None:
        road_problems = problems + (live_road.problems() if live_road is not None else [])
        road_rows = road.report_rows(road_problems)
        if live_road is not None:  # 0.9.9 part 2: the road model's rows before the result
            road_rows[-1:-1] = live_road.report_rows()
    elif use_road:
        road_rows = [("Road result", f"FAIL - {road_line}")]
    if isinstance(camera, ReadAheadSource):  # fix 4
        road_rows.insert(0, ("Waiting line", camera.describe_run()))
    road_rows[0:0] = step_rows(run, result.work_ms.mean, args.pipeline, lane)  # 0.9.8
    if run.harsh is not None:  # 0.9.9
        road_rows.append(("Harsh driving", run.harsh.summary()))
    if run.road_book.events or live_road is not None or run.harsh is not None:  # part 2
        road_rows.append(("Road events", run.road_book.summary()))
    road_rows.append(("Pi health", health.summary()))
    driver_id = sessions[0] if sessions else None
    if driver_id is not None:  # 0.9.0
        print(f"Driver ID     : {driver_id.describe_run()}")
    if detector is not None and driver_view.used:
        print(f"Object view   : {driver_view.describe()}")
    for notice in player.notices():  # the last sound, which finished after the last frame
        print(sound_line(end_t, notice))
    soundtrack = soundtrack_of(player, sound_zero, run)
    files = (
        []
        if args.no_files
        else save_files(run, args.prefix, intrinsics, monitor_settings, soundtrack)
    )
    if not args.no_files:  # 0.9.0: the trip summary, after the last events are closed
        trip = save_trip(run, args.prefix, driver_id)
        if trip is not None:
            files.append(trip)
        road_events = save_road_events(run, args.prefix)  # 0.9.9
        if road_events is not None:
            files.append(road_events)
    temperature = read_cpu_temperature()
    report = format_report(
        result,
        run,
        camera_line,
        models_line,
        files,
        temperature,
        objects_line,
        speed.describe(),
        player.describe(),
        sound_summary(player),
        settings_line,
        belt_light_line(monitor, detector),
        preview_summary(preview),
        checker_line,
        eye_line,
        road_rows,
    )
    print(report)
    passed, _ = judge_run(result, run)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
