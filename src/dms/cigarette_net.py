"""The cigarette CHECK - a second look at every cigarette box (cigarette check update).

Why: the cigarette model (dms_objects on the Hailo-8) learned "a thin light thing at the
mouth". Drive 28 sounded SMOKING for a white PEN (185 s) and a small folded KNIFE (508 s,
1026 s); drive 29 (night) sounded it 7 times for a TOOTHPICK. In your look-alike sessions it
was as sure of the pen (median 0.73) as of a real cigarette (0.66) - its own score cannot
tell them apart, so no threshold can.

What it is - the same recipe as the belt and eye networks (belt_net.py, eye_net.py):

    the box the cigarette model found (the best one counted for the driver)
      |  a 96 x 96 window around the box's centre, AT CAMERA SCALE - never shrunk or
      |  stretched to fit, so a toothpick stays thin and a cigarette stays thick
      v  enlarged x 2 to 192 x 192
    MobileNetV2 (ImageNet, the cut file of the belt network)
      -> 1,280 maps: average + strongest value                          = 2,560 numbers
      +-> scaled, weighted, summed -> logistic -> P(a real cigarette)
    the picture and its mirror image are both judged; the two answers are averaged.

Trained on your look-alike sessions (night-1, day-1, day-2: pen, knife, key, toothpick,
straw, fingers, food) and every cigarette box of drives 21 to 31 (version 2: drive 31 added).

THE MEMORY (version 2). Drive 31, with version 1 in the car: the check called the toothpick
and the pen a look-alike 211 times out of 238 - and SMOKING still sounded 3 times. Two leaks:
(1) a sighting with no answer yet counted as before, and a toothpick that comes and goes gets
a fresh "no answer yet" every time it comes back; (2) the smoking rule's puff test (sightings
in 4 different 10 s slots of 90 s) needs only ONE sighting per slot - so a few leaked
sightings were enough. Now a sighting counts only while the memory confirms a real cigarette:

    the answers of the last 60 s:  at least 3 said "real cigarette" (P >= 0.5)
                                   AND they are at least 40 % of all the answers
    no answer yet, or not confirmed: the sighting does NOT count

VERSION 3 adds: at least one of the 2 latest answers must say "real" (a pen picked up
right after a cigarette stops counting at once - drive 33), and is retrained with your
lookalike-night-2 session and drive 33 (3,157 pictures). Exam, drives 21-33 held out: real
alarms 47 of 49, look-alike alarms 0 of 13; session look-alike steps 1 of 19 sound (a pen the
check had never seen while held out); drive 33's clear pen: 13 sightings counted -> 1.

A toothpick gets a stray "real" now and then (2-5 % of its answers) - never 40 %. A real
cigarette gets 3 answers in about one second (3 checks a second).

The exam - one session or drive held out at a time, every sighting checked as in the car,
the SMOKING alarms replayed with the car's own SmokingTracker:
    real smoking alarms           41 of 43 still sound (median delay 0.5 s; missed: drive 23
                                  at 553 s - only 6 sightings in 80 s - and at 733 s - fingers
                                  at the lips in bright sun, no cigarette visible)
    look-alike alarms (drives)    13 of 13 stopped (drive 28: pen, knife, knife; drive 29: 7
                                  toothpick; drive 31: toothpick, pen, toothpick)
    look-alike steps (sessions)   0 of 14 sound (5 sounded before); real steps 4 of 4 sound
    drive 31, the check's OWN answers in the car (version 1 had never seen drive 31) with
    the memory: only the real cigarette at 99 s sounds; the 3 look-alike alarms do not.

How it works in the car: the cigarette model still finds the boxes; the check judges the
best one in its own thread, at most 3 times a second, and adds the answer to the memory.

--cigarette-check on (default): look-alikes no longer sound. shadow: it judges and records
(the report, signals.csv cig_check), but every sighting counts as before. off: not loaded.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from dms.belt_checker import BeltCheckerError, BeltModel
from dms.onnx_surgery import MNV2_FILE, MNV2_OUTPUT, set_input_size

NET_PATH = Path("models/cigarette_net.npz")
NET_FEATURES = 2560
WINDOW = 96  # pixels of the camera picture around the box's centre (at camera scale)
INPUT_SIZE = 192  # the network's input: the window enlarged x 2
MNV2_FILE_SIZE = 224  # the cut MobileNetV2 file's own input size
MODES = ("on", "shadow", "off")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]

Box = tuple[float, float, float, float]


class CigaretteNetError(Exception):
    """The cigarette check cannot be used (missing or damaged file, no ONNX Runtime)."""


def window(image: np.ndarray, box: Box, size: int = WINDOW) -> np.ndarray:
    """size x size pixels of the picture centred on the box - at camera scale. Beyond the
    picture's edge the border pixels are repeated (as in training)."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    shift = np.float32([[1, 0, size / 2 - cx], [0, 1, size / 2 - cy]])
    return cv2.warpAffine(image, shift, (size, size), borderMode=cv2.BORDER_REPLICATE)


def net_input(patch: np.ndarray) -> np.ndarray:
    """BGR window -> (1, 3, 192, 192), RGB, ImageNet-normalised."""
    img = cv2.resize(patch, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_CUBIC)
    x = img[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return ((x - IMAGENET_MEAN) / IMAGENET_STD)[None]


class CigaretteExtractor:
    """The belt network's MobileNetV2 file, opened at 192 x 192: window -> 2 x 2,560 numbers
    (the picture and its mirror image, in one run)."""

    def __init__(self, mnv2: Path = MNV2_FILE, threads: int = 1) -> None:
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise CigaretteNetError("the cigarette check needs ONNX Runtime") from error
        if not mnv2.is_file():
            raise CigaretteNetError(f"{mnv2} not found - it came with update 0.7.11's zip")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads  # one core: the frame loop keeps the others
        options.log_severity_level = 3
        try:
            model = set_input_size(mnv2.read_bytes(), INPUT_SIZE, old=MNV2_FILE_SIZE)
            self.session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
        except Exception as error:  # ONNX Runtime raises its own error types
            raise CigaretteNetError(f"cannot load the network: {error}") from error
        self.input = self.session.get_inputs()[0].name

    def features(self, patch: np.ndarray) -> np.ndarray:
        x = np.concatenate([net_input(patch), net_input(cv2.flip(patch, 1))])
        (m,) = self.session.run([MNV2_OUTPUT], {self.input: x})
        return np.concatenate([m.mean((2, 3)), m.max((2, 3))], axis=1).astype(np.float32)


def load_model(path: Path = NET_PATH) -> BeltModel:
    if not Path(path).is_file():
        raise CigaretteNetError(f"{path} not found - it comes with the cigarette check update")
    try:
        model = BeltModel.load(path, features=NET_FEATURES)
    except BeltCheckerError as error:
        raise CigaretteNetError(f"{path} cannot be read: {error}") from error
    if model.about.get("kind") != "cigarette_net":
        raise CigaretteNetError(f"{path} is not a cigarette check")
    return model


@dataclass(frozen=True)
class Answer:
    t: float  # when the box was seen (the frame's time)
    p: float  # probability of a real cigarette
    ms: float  # how long the check took


class CigaretteChecker:
    """Offer it the best cigarette box of each cigarette-model frame; ask it for a verdict.
    A frame never waits: the check runs in its own thread on the latest box."""

    def __init__(
        self,
        model: BeltModel,
        extractor: CigaretteExtractor | Any,
        mode: str = "on",
        background: bool = True,
        every_s: float = 0.33,
        valid_s: float = 1.0,
    ) -> None:
        if mode not in ("on", "shadow"):
            raise ValueError(f"mode must be on or shadow, not {mode!r}")
        self.model = model
        self.extractor = extractor
        self.mode = mode
        self.threshold = float(model.about.get("threshold", 0.6))
        self.background = background
        self.every_s = every_s  # at most 3 checks a second
        self.valid_s = valid_s  # an answer stands this long
        # The MEMORY (version 2): the answers of the last memory_s seconds. A sighting counts
        # only while at least memory_yes of them said "real cigarette" AND they are at least
        # memory_share of all answers - never on one answer, never without an answer.
        about = model.about
        self.memory_s = float(about.get("memory_s", 60.0))
        self.memory_yes = int(about.get("memory_yes", 3))
        self.memory_share = float(about.get("memory_share", 0.4))
        # Version 3: and at least one of the LATEST memory_recent answers said real - so a
        # look-alike right after a real cigarette stops counting at once (drive 33: a clear
        # pen at 1106 s, 6 s after a cigarette, was still counted on the minute-old memory)
        self.memory_recent = int(about.get("memory_recent", 0))
        self._memory: deque[tuple[float, float]] = deque()
        self.confirmations = 0  # times the memory switched to "a real cigarette"
        self._was_confirmed = False
        self.checks = 0
        self.lookalikes = 0  # answers below the threshold
        self.ignored = 0  # sightings that did not count because of the check (mode on)
        self.would_ignore = 0  # the same in shadow mode
        self.failed = 0
        self.last_error = ""
        self.total_ms = 0.0
        self.last: Answer | None = None
        self._offered_t: float | None = None
        self._pending: tuple[float, np.ndarray] | None = None
        self._busy = False
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = False
        self._thread: threading.Thread | None = None
        if background:
            self._thread = threading.Thread(target=self._run, name="cig-check", daemon=True)
            self._thread.start()

    @classmethod
    def load(cls, path: Path = NET_PATH, **kwargs: Any) -> CigaretteChecker:
        return cls(load_model(path), CigaretteExtractor(), **kwargs)

    def judge(self, t: float, patch: np.ndarray) -> Answer:
        """One check, here and now (the thread, the tests)."""
        start = time.perf_counter()
        p = float(np.mean(self.model.probability(self.extractor.features(patch))))
        answer = Answer(t, p, 1000 * (time.perf_counter() - start))
        with self._lock:
            self.checks += 1
            self.lookalikes += p < self.threshold
            self.total_ms += answer.ms
            if self.last is None or answer.t >= self.last.t:
                self.last = answer
            self._memory.append((answer.t, answer.p))
        return answer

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
                self.judge(*job)
            except Exception as error:  # the check never stops a drive
                with self._lock:
                    self.failed += 1
                    self.last_error = str(error)
            finally:
                with self._lock:
                    self._busy = False

    def offer(self, t: float, image: np.ndarray, box: Box) -> None:
        """The best cigarette box of this frame. Cut here (a small copy), judged in the
        thread - or at once without one (tests)."""
        if self._offered_t is not None and t - self._offered_t < self.every_s - 1e-6:
            return
        if not self.background:
            self._offered_t = t
            self.judge(t, window(image, box))
            return
        with self._lock:
            if self._busy or self._pending is not None:
                return  # still judging the last one: try again on the next frame
            self._offered_t = t
            self._pending = (t, window(image, box))
            self._wake.set()

    def verdict(self, t: float) -> bool | None:
        """True = a real cigarette, False = a look-alike, None = no fresh answer yet."""
        with self._lock:
            last = self.last
        if last is None or abs(t - last.t) > self.valid_s:
            return None
        return last.p >= self.threshold

    def probability(self, t: float) -> float | None:
        with self._lock:
            last = self.last
        return None if last is None or abs(t - last.t) > self.valid_s else last.p

    def memory(self, t: float) -> tuple[int, int]:
        """(answers that said real, all answers) in the last memory_s seconds."""
        with self._lock:
            while self._memory and t - self._memory[0][0] > self.memory_s:
                self._memory.popleft()
            yes = sum(p >= self.threshold for _, p in self._memory)
            return yes, len(self._memory)

    def confirmed(self, t: float) -> bool:
        """The memory says: a REAL cigarette (several answers, most of them recent enough)."""
        yes, total = self.memory(t)
        ok = yes >= self.memory_yes and yes >= self.memory_share * total
        if ok and self.memory_recent:
            with self._lock:
                recent = list(self._memory)[-self.memory_recent :]
            ok = any(p >= self.threshold for _, p in recent)
        if ok and not self._was_confirmed:
            self.confirmations += 1
        self._was_confirmed = ok
        return ok

    def latest_real(self, t: float, fresh_s: float = 0.7) -> bool:
        """The very latest answer said "real cigarette" - and it is about THIS sighting (at
        most fresh_s old; the check answers about 3 times a second while something is seen).
        An object that just came back has no fresh answer yet: it waits for one."""
        with self._lock:
            if not self._memory:
                return False
            at, p = self._memory[-1]
        return t - at <= fresh_s and p >= self.threshold

    def counts(self, t: float, smoking_on: bool = False) -> bool:
        """Does this frame's cigarette sighting count for SMOKING? Only once the memory has
        confirmed a real cigarette (mode on). Shadow: always, but noted.

        smoking_on (version 3): SMOKING has already sounded. Then the memory is not enough:
        the LATEST answer must say real too - a pen after a cigarette counts not even once,
        so it can never bring a reminder (drive 33, 1145 s). The latest answer must also be
        fresh (about this sighting): the first moment the pen appears, before its own answer,
        the cigarette's last answer does not speak for it."""
        if self.confirmed(t) and (not smoking_on or self.latest_real(t)):
            return True
        if self.mode == "shadow":
            self.would_ignore += 1
            return True
        self.ignored += 1
        return False

    def close(self) -> None:
        if self._thread is not None:
            with self._lock:
                self._stop = True
                self._wake.set()
            self._thread.join(5.0)

    def describe(self) -> str:
        a = self.model.about
        what = (
            f"a sighting counts only after {self.memory_yes} real-cigarette answers in "
            f"{self.memory_s:.0f} s (and {self.memory_share:.0%} of all answers)"
            if self.mode == "on"
            else "SHADOW mode: recorded, every sighting still counts"
        )
        return (
            f"cigarette CHECK trained {a.get('trained', '?')} on {a.get('pictures', '?')} "
            f"pictures ({len(a.get('sessions', []))} sessions + {len(a.get('drives', []))} "
            f"drives); exam: real alarms {a.get('exam_real_alarms_kept', '?')} kept, "
            f"look-alike alarms {a.get('exam_lookalike_alarms_stopped', '?')} stopped; {what}"
        )

    def describe_run(self) -> str:
        with self._lock:
            mean_ms = self.total_ms / self.checks if self.checks else 0.0
            line = (
                f"cigarette check: {self.checks} checks ({mean_ms:.0f} ms each), "
                f"{self.lookalikes} said look-alike; "
            )
            if self.mode == "on":
                line += (
                    f"memory confirmed a real cigarette {self.confirmations} times; "
                    f"{self.ignored} cigarette sightings did not count"
                )
            else:
                line += f"SHADOW: {self.would_ignore} sightings would not have counted"
            if self.failed:
                line += f"; {self.failed} failed (last error: {self.last_error})"
        return line


def load_checker(mode: str, path: Path = NET_PATH) -> tuple[CigaretteChecker | None, str]:
    """For driver_monitor: (checker or None, the start-up line). A missing or damaged file
    never stops a drive - the line says why there is no check."""
    if mode == "off":
        return None, "off (--cigarette-check off): every cigarette box counts, as before"
    try:
        checker = CigaretteChecker.load(path, mode=mode)
    except CigaretteNetError as error:
        return None, f"none ({error}) - every cigarette box counts, as before"
    return checker, checker.describe()


def main(argv: list[str] | None = None) -> int:
    """python -m dms.cigarette_net --check: load it, time it, judge a picture."""
    parser = argparse.ArgumentParser(description="The cigarette check: load it and time it.")
    parser.add_argument("--model", type=Path, default=NET_PATH)
    parser.add_argument("--rounds", type=int, default=10, help="timed checks (10)")
    parser.add_argument("--picture", type=Path, help="judge this picture's centre")
    args = parser.parse_args(argv)
    try:
        checker = CigaretteChecker.load(args.model, background=False)
    except CigaretteNetError as error:
        print(f"FAIL: {error}")
        return 1
    print(checker.describe())
    if args.picture is not None:
        image = cv2.imread(str(args.picture))
        if image is None:
            print(f"FAIL: cannot read {args.picture}")
            return 1
        h, w = image.shape[:2]
        answer = checker.judge(0.0, window(image, (w / 2, h / 2, w / 2, h / 2)))
        kind = "a real cigarette" if answer.p >= checker.threshold else "a LOOK-ALIKE"
        print(f"{args.picture}: P(cigarette) {answer.p:.2f} -> {kind}")
    rng = np.random.default_rng(0)
    patch = rng.integers(0, 255, (WINDOW, WINDOW, 3), dtype=np.uint8)
    times = [checker.judge(0.0, patch).ms for _ in range(args.rounds)]
    print(f"PASS: one check {np.median(times):.0f} ms (median of {args.rounds})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
