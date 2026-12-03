"""The eye NETWORK - a pretrained network looks at the eye (update 0.7.15).

Why: the car judged "eyes closed" from six landmark points per eye (the EAR, drowsiness.py).
At your camera's distance an eye is only 26-34 pixels wide and those points hardly move:
on your parked eye sessions the EAR separates open from closed eyes barely better than a
coin (AUC 0.59-0.75; 1.0 = perfect, 0.5 = a coin). That is why MICROSLEEP and DROWSY have
been silent since 0.7.8, and why SLEEP still rests on a weak measure.

What it is - the same recipe as the belt network (belt_net.py):

    the eye picture (eye_state.eye_crop: level, 64 x 64 grey) of the eye NEARER the camera
    (your right eye - the wider one in 91-98 % of frames; the far eye is seen from the side)
      |  light check: washed out (> 2 % pure white) or too dark/bright -> "can't judge"
      v
    MobileNetV2 (ImageNet, the cut file of the belt network), input 128 x 128
      -> 1,280 maps: average + strongest value                          = 2,560 numbers
      +-> scaled, weighted, summed -> logistic -> probability the eye is HIDDEN

0.8.1 - what it answers: is the eye HIDDEN - closed, or looking down so far that the lid
covers it. From the windshield those two look the same (your day-3/4/5 sessions: "chest_down"
and "chest_closed" pictures cannot be told apart, by the network or by a person), so there is
one eye alert: EYES OFF THE ROAD, the eye hidden 2 s or more without a break.

The exam (python -m dms.eye_net_train) judges every parked eye session and every drive with
a network that never saw it, at the ALARM level: EYES OFF THE ROAD = hidden 2 s or more.

Night: without its own infrared light your camera sees one eye washed out white and the
other nearly black - nobody (no network, no person) can tell open from closed in those
pictures. The light check says so ("can't judge - needs infrared light") instead of
guessing. Night eyes come with an 850 nm illuminator.

Cost: about 3 ms per look on one core of a fast PC (13 ms or so on the Pi - measure it with
python -m dms.eye_net --check). It runs in a background thread, one look whenever the last
one is done (up to 15 a second); a frame never waits.

It runs in SHADOW MODE (0.7.15 on): what it sees is recorded (driveN_eyenet.csv, the
report) but never sounds, until it has passed on your real drives.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from dms.belt_checker import BeltCheckerError, BeltModel
from dms.onnx_surgery import MNV2_FILE, MNV2_OUTPUT, set_input_size

NET_PATH = Path("models/eye_net.npz")
NET_FEATURES = 2560
EYE_SIZE = 128  # the network's input (the 64 x 64 eye picture, enlarged)
MNV2_FILE_SIZE = 224  # the cut MobileNetV2 file's own input size
MIN_DRIVE_HOURS = 1.0  # real driving the network must be tested on (as the belt's)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


class EyeNetError(BeltCheckerError):
    """The eye network cannot be used - the message says what to do."""


# ---------------------------------------------------------------------------------------
# Can this picture be judged at all?
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LightSettings:
    """Measured on your pictures (eye sessions and drives 12-21, the near eye):
    daylight: brightness 41-178 (1st-99th percentile), pure white 0.0-0.2 %;
    night without infrared light: brightness 89-214 and 21 % pure white (median) - the
    near eye lit by the dashboard and street lights, washed out. Day drives 92-100 % of
    pictures pass; night drives 8-24 %; the night eye session 0-3 %."""

    max_white: float = 0.02  # share of pixels at 245 or more
    min_brightness: float = 30.0
    max_brightness: float = 160.0


def light_problem(eye: np.ndarray, s: LightSettings | None = None) -> str:
    """'' = can be judged; otherwise why not."""
    s = s or LightSettings()
    if float((eye >= 245).mean()) > s.max_white:
        return "washed out"
    mean = float(eye.mean())
    if mean < s.min_brightness:
        return "too dark"
    if mean > s.max_brightness:
        return "too bright"
    return ""


def near_eye(right: np.ndarray | None, left: np.ndarray | None, which: str = "right"):
    """The eye the network judges. Trained on the RIGHT eye; a left eye is mirrored so it
    looks like one (for a car where the camera sits on the driver's other side)."""
    if which == "left":
        return None if left is None else cv2.flip(left, 1)
    return right


# ---------------------------------------------------------------------------------------
# The network
# ---------------------------------------------------------------------------------------


def eye_input(eye: np.ndarray) -> np.ndarray:
    """Grey 64 x 64 -> (1, 3, 128, 128), ImageNet-normalised."""
    img = cv2.resize(eye, (EYE_SIZE, EYE_SIZE), interpolation=cv2.INTER_LINEAR)
    x = np.repeat(img[None].astype(np.float32) / 255.0, 3, axis=0)
    return ((x - IMAGENET_MEAN) / IMAGENET_STD)[None]


class EyeExtractor:
    """The belt network's MobileNetV2 file, opened at 128 x 128: eye -> 2,560 features."""

    def __init__(self, mnv2: Path = MNV2_FILE, threads: int = 1):
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise EyeNetError(
                "the eye network needs ONNX Runtime: pip install onnxruntime"
            ) from error
        if not mnv2.is_file():
            raise EyeNetError(f"{mnv2} not found - it came with update 0.7.11's zip")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads  # one core: the frame loop keeps the others
        options.log_severity_level = 3
        try:
            model = set_input_size(mnv2.read_bytes(), EYE_SIZE, old=MNV2_FILE_SIZE)
            self.session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
        except Exception as error:  # ONNX Runtime raises its own error types
            raise EyeNetError(f"cannot load the eye network: {error}") from error
        self.input = self.session.get_inputs()[0].name

    def features(self, eye: np.ndarray) -> np.ndarray:
        (m,) = self.session.run([MNV2_OUTPUT], {self.input: eye_input(eye)})
        return np.concatenate([m.mean((2, 3))[0], m.max((2, 3))[0]]).astype(np.float32)

    def features_batch(self, eyes: list[np.ndarray]) -> np.ndarray:
        """Many eyes at once (the trainer)."""
        if not eyes:
            return np.zeros((0, NET_FEATURES), np.float32)
        x = np.concatenate([eye_input(e) for e in eyes])
        (m,) = self.session.run([MNV2_OUTPUT], {self.input: x})
        return np.concatenate([m.mean((2, 3)), m.max((2, 3))], axis=1).astype(np.float32)


def eye_model_passed(model: BeltModel) -> bool:
    a = model.about
    return bool(a.get("passed")) and float(a.get("drive_hours", 0.0)) >= MIN_DRIVE_HOURS


def load_model(path: Path = NET_PATH) -> BeltModel:
    if not Path(path).is_file():
        raise EyeNetError(f"{path} not found - it comes in update 0.7.15's zip")
    try:
        model = BeltModel.load(path, features=NET_FEATURES)
    except BeltCheckerError as error:  # damaged, or the wrong size: never stop a drive
        raise EyeNetError(f"{path} cannot be read: {error}") from error
    if model.about.get("kind") != "eye_net":
        raise EyeNetError(f"{path} is not an eye network (dms.eye_net_train)")
    return model


# ---------------------------------------------------------------------------------------
# Closures: looks -> closed / open -> microsleep, sleep
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ClosureSettings:
    """0.8.1: ONE eye alert - EYES OFF THE ROAD: the eye HIDDEN (closed, or looking down so
    far that the lid hides it) for alert_s seconds. From the windshield a look down at the
    hands and a closed eye look the same (day-3/4/5 sessions): one alert for both is what
    this camera can measure reliably - and both are dangerous at speed.

    hidden_above 0.7 and alert_s 2.0: chosen on the held-out exam of 2026-11-16 (sessions
    day-1..5 and 14 drives, each judged by a network that never saw it): 33 of 43 hidden
    steps caught, 0 alerts on quick glances down, 0 alerts in 1.72 h of driving."""

    closed_above: float = 0.7  # P(eye hidden) at or above = hidden
    alert_s: float = 2.0  # hidden this long, without a break: EYES OFF THE ROAD
    bridge_s: float = 0.35  # looks that cannot be judged, up to this long, do not end it
    keep_s: float = 0.5  # stretches this long or longer are written down (shadow log)


@dataclass(frozen=True)
class Closure:
    """One stretch with the eye hidden: from its first hidden look to the first visible look
    after it (end); `last` = its last hidden look."""

    start: float
    end: float
    last: float | None = None

    @property
    def seconds(self) -> float:
        return self.end - self.start

    @property
    def hidden_s(self) -> float:
        """How long the alert's clock ran: start to the last hidden look (in the car the
        alert sounds at a hidden look alert_s after the start)."""
        return (self.end if self.last is None else self.last) - self.start

    def kind(self, s: ClosureSettings) -> str:
        return "EYES_OFF_ROAD" if self.hidden_s >= s.alert_s - 1e-6 else "short"

    def fires_at(self, s: ClosureSettings) -> float | None:
        """When the alert would sound, or None."""
        return self.start + s.alert_s if self.kind(s) == "EYES_OFF_ROAD" else None


@dataclass
class ClosureTracker:
    """One look at a time: (t, P(closed)) or (t, None) = this look could not judge the eye.

    A closure lasts from its first closed look to the first open look after it (an upper
    bound by one look - 0.07 s in the car at 15 looks a second, 0.5 s on the drives' saved
    pictures, which makes the exam on drives stricter, not kinder). Looks that cannot
    judge (light, head turned) for up to bridge_s do not end it; longer, it ends at the
    last closed look."""

    settings: ClosureSettings = field(default_factory=ClosureSettings)
    closures: list[Closure] = field(default_factory=list)  # all ended, >= keep_s
    _start: float | None = None
    _last_closed: float | None = None

    def update(self, t: float, p: float | None) -> float:
        """Returns how long the eyes have been closed now (0 = open or unknown)."""
        s = self.settings
        if p is None:
            if self._start is not None and t - self._last_closed > s.bridge_s:
                self._end(self._last_closed)
            return 0.0 if self._start is None else t - self._start
        if p >= s.closed_above:
            if self._start is None:
                self._start = t
            self._last_closed = t
            return t - self._start
        if self._start is not None:
            self._end(t)
        return 0.0

    def finish(self) -> None:
        if self._start is not None:
            self._end(self._last_closed)

    def _end(self, end: float) -> None:
        closure = Closure(self._start, end, self._last_closed)
        self._start = self._last_closed = None
        if closure.seconds >= self.settings.keep_s:
            self.closures.append(closure)

    def count(self, kind: str) -> int:
        return sum(1 for c in self.closures if c.kind(self.settings) == kind)


# ---------------------------------------------------------------------------------------
# In the car: a background thread, shadow mode
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Look:
    t: float  # the frame's time (seconds of the drive)
    probability: float | None  # None = could not be judged (light)
    ms: float


class EyeNetChecker:
    """Hand it the near eye of each frame (offer); it looks whenever the last look is done
    and keeps the answers for the tracker (take). A frame never waits."""

    def __init__(
        self,
        model: BeltModel,
        extractor: EyeExtractor | Any,
        light: LightSettings | None = None,
        background: bool = True,
        min_gap_s: float = 1 / 15,
    ) -> None:
        self.model = model
        self.extractor = extractor
        self.light = light or LightSettings()
        self.background = background
        self.min_gap_s = min_gap_s  # at most 15 looks a second (frame time)
        self.looks = 0
        self.unjudged: dict[str, int] = {}  # why pictures could not be judged
        self.skipped = 0
        self.failed = 0
        self.last_error = ""
        self.last_ms = 0.0
        self._answers: list[Look] = []
        self._pending: tuple[float, np.ndarray] | None = None
        self._busy = False
        self._last_t: float | None = None
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = False
        self._thread: threading.Thread | None = None
        if background:
            self._thread = threading.Thread(target=self._run, name="eye-net", daemon=True)
            self._thread.start()

    @classmethod
    def load(cls, path: Path = NET_PATH, **kwargs: Any) -> EyeNetChecker:
        return cls(load_model(path), EyeExtractor(), **kwargs)

    def look(self, t: float, eye: np.ndarray) -> Look:
        """One look, here and now (the thread, the tests, --check)."""
        start = time.perf_counter()
        problem = light_problem(eye, self.light)
        p = None if problem else float(self.model.probability(self.extractor.features(eye)))
        look = Look(t, p, 1000 * (time.perf_counter() - start))
        with self._lock:
            self._answers.append(look)
            if problem:
                self.unjudged[problem] = self.unjudged.get(problem, 0) + 1
            else:
                self.looks += 1
                self.last_ms = look.ms
        return look

    def _run(self) -> None:
        while True:
            self._wake.wait()
            with self._lock:
                self._wake.clear()
                if self._stop:
                    return
                job, self._pending = self._pending, None
                self._busy = job is not None
            if job is None:
                continue
            try:
                self.look(*job)
            except Exception as error:  # the eyes never stop a drive
                with self._lock:
                    self.failed += 1
                    self.last_error = str(error)
            finally:
                with self._lock:
                    self._busy = False

    def offer(self, t: float, eye: np.ndarray | None) -> None:
        """This frame's near eye (None = no eye / head turned: an unknown look)."""
        if eye is None:
            with self._lock:
                self._answers.append(Look(t, None, 0.0))
            return
        if self._last_t is not None and t - self._last_t < self.min_gap_s - 1e-6:  # rounding
            return
        self._last_t = t
        if not self.background:
            self.look(t, eye)
            return
        with self._lock:
            if self._busy or self._pending is not None:
                self.skipped += 1
                return
            self._pending = (t, eye.copy())
            self._wake.set()

    def take(self) -> list[Look]:
        """The answers since the last take(), in time order."""
        with self._lock:
            answers, self._answers = self._answers, []
        return sorted(answers, key=lambda a: a.t)

    def close(self) -> None:
        if self._thread is not None:
            with self._lock:
                self._stop = True
                self._wake.set()
            self._thread.join(5.0)

    def describe(self) -> str:
        a = self.model.about
        verdict = "PASSED" if eye_model_passed(self.model) else "NOT PASSED"
        return (
            f"eye NETWORK trained {a.get('trained', '?')} on {a.get('pictures', '?')} pictures "
            f"({len(a.get('sessions', []))} sessions + {len(a.get('drives', []))} drives); "
            f"exam: {a.get('closed_caught', '?')}/{a.get('closed_steps', '?')} "
            f"{'eye-hidden steps' if a.get('target') == 'hidden' else 'closures'} caught, "
            f"{a.get('session_false', '?')} false in the sessions, "
            f"{a.get('drive_false', '?')} false in {a.get('drive_hours', 0):.1f} h of real "
            f"driving - {verdict}"
        )

    def describe_run(self) -> str:
        with self._lock:
            unjudged = sum(self.unjudged.values())
            why = ", ".join(f"{k} {v}" for k, v in sorted(self.unjudged.items()))
            line = f"eye network: {self.looks} looks, last look {self.last_ms:.0f} ms"
            if unjudged:
                line += f"; {unjudged} pictures could not be judged ({why})"
            if self.skipped or self.failed:
                line += f"; {self.skipped} skipped (busy), {self.failed} failed"
            if self.last_error:
                line += f"; last error: {self.last_error}"
        return line


class ShadowLog:
    """driveN_eyenet.csv: every stretch of 0.5 s or more with the eye hidden - recorded only.
    kind EYES_OFF_ROAD = hidden alert_s (2 s) or more; would_sound() counts those at 20 km/h+."""

    def __init__(self, path: Path | None, settings: ClosureSettings | None = None) -> None:
        self.path = Path(path) if path is not None else None  # None: count only (--no-files)
        self.tracker = ClosureTracker(settings or ClosureSettings())
        self._file = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.path.open("w", encoding="utf-8")
            self._file.write("start,end,seconds,kind,speed_kmh\n")
            self._file.flush()
        self._written = 0
        self._speed: float | None = None  # the speed when the open closure began
        self._speeds: list[float | None] = []  # the speed at the start of each closure
        self.alarm_speed_kmh = 20.0  # the eye alerts sound only this fast (event_rules)

    def add(self, looks: list[Look], speed_kmh: float | None = None) -> None:
        for look in looks:
            was_open = self.tracker._start is None
            self.tracker.update(look.t, look.probability)
            if was_open and self.tracker._start is not None:
                self._speed = speed_kmh
            self._write_new()

    def close(self) -> None:
        self.tracker.finish()
        self._write_new()
        if self._file is not None:
            self._file.close()
            self._file = None

    def _write_new(self) -> None:
        s = self.tracker.settings
        for c in self.tracker.closures[self._written :]:
            speed = "" if self._speed is None else f"{self._speed:.0f}"
            self._speeds.append(self._speed)
            if self._file is not None:
                line = f"{c.start:.2f},{c.end:.2f},{c.hidden_s:.2f},{c.kind(s)},{speed}\n"
                self._file.write(line)
                self._file.flush()  # a power cut keeps every closure written
        self._written = len(self.tracker.closures)

    def would_sound(self) -> int:
        """EYES OFF THE ROAD at alarm speed - the alerts it WOULD have sounded."""
        s = self.tracker.settings
        return sum(
            1
            for c, v in zip(self.tracker.closures, self._speeds, strict=False)
            if c.kind(s) == "EYES_OFF_ROAD" and v is not None and v >= self.alarm_speed_kmh
        )

    def describe(self) -> str:
        t = self.tracker
        where = f" - {self.path.name}" if self.path is not None else ""
        return (
            f"SHADOW (recorded, never sounds): eyes off the road {t.count('EYES_OFF_ROAD')} "
            f"times ({t.settings.alert_s:g} s+, closed or looking down), {t.count('short')} "
            f"shorter (0.5-{t.settings.alert_s:g} s); {self.would_sound()} would have sounded "
            f"(at {self.alarm_speed_kmh:.0f} km/h+)" + where
        )


# ---------------------------------------------------------------------------------------
# python -m dms.eye_net --check
# ---------------------------------------------------------------------------------------


def check(path: Path = NET_PATH, rounds: int = 20) -> tuple[bool, list[str]]:
    """Load, compare the answers on the reference eyes saved by the trainer, time a look."""
    lines: list[str] = []
    try:
        checker = EyeNetChecker.load(path, background=False)
    except EyeNetError as error:
        return False, [f"ERROR: {error}"]
    lines.append(checker.describe())
    golden = checker.model.about.get("golden", [])
    worst = 0.0
    for item in golden:
        eye = np.array(item["eye"], np.uint8)
        worst = max(worst, abs((checker.look(0.0, eye).probability or 0) - item["probability"]))
    same = worst < 1e-3
    lines.append(
        f"Reference eyes: {len(golden)}, largest difference {worst:.6f} - "
        + ("the same answers as in the exam" if same else "DIFFERENT from the exam")
    )
    eye = np.full((64, 64), 100, np.uint8)
    times = []
    for _ in range(rounds):
        start = time.perf_counter()
        checker.look(0.0, eye)
        times.append(1000 * (time.perf_counter() - start))
    ms = float(np.median(times))
    fast = ms < 50
    lines.append(
        f"One look: {ms:.1f} ms (median of {rounds}) on one core - "
        + ("fine for up to 15 looks a second" if fast else "TOO SLOW (needs < 50 ms)")
    )
    return same and fast and bool(golden), lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The eye network: check it on this computer.")
    parser.add_argument("--check", action="store_true", help="load, compare, time")
    parser.add_argument("--net", type=Path, default=NET_PATH, help=f"({NET_PATH})")
    args = parser.parse_args(argv)
    ok, lines = check(args.net)
    for line in lines:
        print(line)
    print("Result: " + ("PASS" if ok else "NOT OK - see above"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
