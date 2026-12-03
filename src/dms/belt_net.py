"""The belt NETWORK checker - pretrained networks look at the chest (update 0.7.11).

Why: the HOG checker (belt_checker.py: edges counted in a grid, then a straight-line vote)
passed every parked test, but in daylight it was sure of the belt in only 2-15 % of the
pictures while you wore it: 42 false NO_SEATBELT per hour of driving in drives 16-19. In
sun your NoIR camera makes the strap LIGHT on a light jacket, with hard shadows - simple
edge counts cannot tell that from a jacket's edge.

What it is: two networks that already learned to SEE, from millions of pictures, turn the
chest square into 3,840 numbers ("features"); a vote learned on YOUR car turns those into
the probability of a belt - the same vote as before (belt_checker.fit), on better numbers.

    chest square 128 x 128 grey (belt_checker.cut_patch - the same square as before)
      |-> your YOLOv8 (best.onnx: phone, cigarette, SEATBELT), only its backbone, 384 x 384
      |      -> 512 maps: average + strongest value, 256 maps: average     = 1,280 numbers
      |-> MobileNetV2 (ImageNet), 224 x 224 (the black rows below the picture cut off)
      |      -> 1,280 maps: average + strongest value                       = 2,560 numbers
      +-> scaled, weighted, summed -> logistic -> probability of a belt (0 to 1)

The exam (python -m dms.belt_net_train, on your files of 2026-11-14) - every session and
every drive judged by a checker that never saw it, with the real alarm rule:
    16 parked sessions (12 old + 4 daytime): 0 false alarms in a trip, 46 of 48 never-
      buckled and 45 of 48 unbuckled-in-a-trip caught - PASS
    drives 16, 17, 18 (day) and the night drive, belt worn, 1.8 h: 1 false alarm (0.55/h;
      the HOG checker: 42/h); both real unbuckles caught (drive 17 at 1707 s, night 401 s)

Cost: about 62 ms per look on one core of a fast PC - on the Pi measure it with
python -m dms.belt_net --check. So it does not run in the frame loop: score() hands the
square to a background thread at most once a second (the belt rule judges over 8-20 s;
one look a second is plenty) and returns the newest answer. A frame never waits.

Runs with ONNX Runtime (pip install onnxruntime): the Pi's OpenCV 4.10 reads ONNX files
too, but it could not be tested here - ONNX Runtime was, number for number.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from dms.belt_checker import BeltCheckerError, BeltModel, CheckerSettings, chest_box, cut_patch
from dms.onnx_surgery import MNV2_FILE, MNV2_OUTPUT, YOLO_FILE, YOLO_OUTPUTS

if TYPE_CHECKING:
    from dms.behaviours import Box, ZoneSettings

NET_PATH = Path("models/belt_net.npz")  # the learned vote (+ the exam results in "about")
NET_FEATURES = 1280 + 2560
YOLO_SIZE = 384
MNV2_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


def yolo_input(patch: np.ndarray) -> np.ndarray:
    """Grey 128 x 128 -> (1, 3, 384, 384), 0-1 - as the YOLO was trained (RGB, /255)."""
    img = cv2.resize(patch, (YOLO_SIZE, YOLO_SIZE), interpolation=cv2.INTER_LINEAR)
    return np.repeat(img[None, None].astype(np.float32) / 255.0, 3, axis=1)


def mnv2_input(patch: np.ndarray) -> np.ndarray:
    """Grey 128 x 128 -> (1, 3, 224, 224), ImageNet-normalised. The black rows at the bottom
    (the chest box below the picture's edge) are cut off first: in the exam that kept the
    network from looking at nothing (false alarms on drives 2.7/h -> 1.3/h)."""
    rows = np.flatnonzero(patch.mean(axis=1) > 3)
    if len(rows) > 16:
        patch = patch[: rows[-1] + 1]
    img = cv2.resize(patch, (MNV2_SIZE, MNV2_SIZE), interpolation=cv2.INTER_LINEAR)
    x = np.repeat(img[None].astype(np.float32) / 255.0, 3, axis=0)
    return ((x - IMAGENET_MEAN) / IMAGENET_STD)[None]


class Extractor:
    """The two cut networks (onnx_surgery.py): chest square -> 3,840 features."""

    def __init__(self, yolo: Path = YOLO_FILE, mnv2: Path = MNV2_FILE, threads: int = 1):
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise BeltCheckerError(
                "the belt network needs ONNX Runtime: pip install onnxruntime"
            ) from error
        for path in (yolo, mnv2):
            if not path.is_file():
                raise BeltCheckerError(
                    f"{path} not found - it comes in the update's zip, or: "
                    "python -m dms.onnx_surgery --yolo best.onnx --mnv2 mobilenetv2-12.onnx"
                )
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads  # one core: the frame loop keeps the others
        options.log_severity_level = 3  # errors only
        try:
            self.yolo = ort.InferenceSession(str(yolo), options, providers=["CPUExecutionProvider"])
            self.mnv2 = ort.InferenceSession(str(mnv2), options, providers=["CPUExecutionProvider"])
        except Exception as error:  # ONNX Runtime raises its own error types
            raise BeltCheckerError(f"cannot load the belt network: {error}") from error
        self.paths = (yolo, mnv2)

    def features(self, patch: np.ndarray) -> np.ndarray:
        a, b = self.yolo.run(list(YOLO_OUTPUTS), {"images": yolo_input(patch)})
        (m,) = self.mnv2.run([MNV2_OUTPUT], {"input": mnv2_input(patch)})
        return np.concatenate(
            [
                a.mean((2, 3))[0],
                a.max((2, 3))[0],
                b.mean((2, 3))[0],
                m.mean((2, 3))[0],
                m.max((2, 3))[0],
            ]
        ).astype(np.float32)


@dataclass
class Look:
    t: float  # time.monotonic() when the answer was ready
    probability: float
    ms: float  # how long the look took


class BeltNetChecker:
    """The same face as belt_checker.BeltChecker (score, decide, describe, model), so
    behaviours.py and driver_monitor.py use either - but the work is done in the background.
    """

    def __init__(
        self,
        model: BeltModel,
        extractor: Extractor | Any,
        settings: CheckerSettings | None = None,
        every_s: float = 1.0,
        background: bool = True,
        stale_s: float = 3.0,
    ) -> None:
        self.model = model
        self.extractor = extractor
        self.settings = settings or CheckerSettings()
        self.every_s = every_s
        self.stale_s = stale_s  # an answer older than this is not used (the thread stopped?)
        self.background = background
        self.checks = 0  # looks finished
        self.skipped = 0  # squares not looked at: the last look was still running
        self.failed = 0
        self.last_error = ""
        self._latest: Look | None = None
        self._sent_t: float | None = None
        self._pending: np.ndarray | None = None
        self._busy = False
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = False
        self._thread: threading.Thread | None = None
        if background:
            self._thread = threading.Thread(target=self._run, name="belt-net", daemon=True)
            self._thread.start()

    @classmethod
    def load(cls, path: Path = NET_PATH, **kwargs: Any) -> BeltNetChecker:
        model = BeltModel.load(path, features=NET_FEATURES)
        if model.about.get("kind") != "belt_net":
            raise BeltCheckerError(f"{path} is not a belt network (dms.belt_net_train)")
        return cls(model, Extractor(), **kwargs)

    # --- the work -----------------------------------------------------------------------

    def look(self, patch: np.ndarray) -> float:
        """One look, here and now (the thread, the tests, --check)."""
        start = time.perf_counter()
        p = float(self.model.probability(self.extractor.features(patch)))
        with self._lock:
            self._latest = Look(time.monotonic(), p, 1000 * (time.perf_counter() - start))
            self.checks += 1
        return p

    def _run(self) -> None:
        while True:
            self._wake.wait()
            with self._lock:
                self._wake.clear()
                if self._stop:
                    return
                patch, self._pending = self._pending, None
                self._busy = patch is not None
            if patch is None:
                continue
            try:
                self.look(patch)
            except Exception as error:  # never let the belt stop a drive
                with self._lock:
                    self.failed += 1
                    self.last_error = str(error)
            finally:
                with self._lock:
                    self._busy = False

    def score(
        self, image: np.ndarray, face_box: Box, zones: ZoneSettings | None = None
    ) -> float | None:
        """The newest probability of a belt (None until the first look). At most once every
        every_s the chest square is cut and handed to the background thread."""
        now = time.monotonic()
        if self._sent_t is None or now - self._sent_t >= self.every_s:
            self._sent_t = now
            patch = cut_patch(image, chest_box(face_box, zones))
            if not self.background:
                return self.look(patch)
            with self._lock:
                if self._busy or self._pending is not None:
                    self.skipped += 1
                else:
                    self._pending = patch
                    self._wake.set()
        with self._lock:
            latest = self._latest
        if latest is None or now - latest.t > self.stale_s:
            return None
        return latest.probability

    def decide(self, probability: float | None) -> bool | None:
        """True = worn, False = missing, None = can't tell."""
        if probability is None:
            return None
        if probability >= self.settings.worn_above:
            return True
        if probability <= self.settings.missing_below:
            return False
        return None

    def close(self) -> None:
        if self._thread is not None:
            with self._lock:
                self._stop = True
                self._wake.set()
            self._thread.join(5.0)

    # --- the report ---------------------------------------------------------------------

    def describe(self) -> str:
        a = self.model.about
        verdict = "PASSED" if self.model.passed else "NOT PASSED"
        return (
            f"belt NETWORK trained {a.get('trained', '?')} on {a.get('pictures', '?')} pictures "
            f"({a.get('sessions', '?')} sessions + {len(a.get('drives', []))} drives); exam: "
            f"{a.get('trip_false_alarms', '?')} false alarms in {a.get('on_steps', '?')} belt-on "
            f"steps, {a.get('caught', '?')}/{a.get('trip_caught', '?')} of "
            f"{a.get('off_steps', '?')} unbuckles caught, "
            f"{a.get('drive_false_alarms', '?')} false alarms in "
            f"{a.get('drive_hours', 0):.1f} h of real driving - {verdict}"
        )

    def describe_run(self) -> str:
        with self._lock:
            latest = self._latest
        speed = f", last look {latest.ms:.0f} ms" if latest is not None else ""
        line = f"belt network: {self.checks} looks{speed}"
        if self.skipped or self.failed:
            line += f"; {self.skipped} skipped (still busy), {self.failed} failed"
        if self.last_error:
            line += f"; last error: {self.last_error}"
        return line


# ---------------------------------------------------------------------------------------
# python -m dms.belt_net --check: on the Pi, after copying the files
# ---------------------------------------------------------------------------------------


def check(path: Path = NET_PATH, rounds: int = 10) -> tuple[bool, list[str]]:
    """Load everything, compare the answers on the reference squares saved by the trainer
    (same numbers as in the exam?), and time a look."""
    lines: list[str] = []
    try:
        checker = BeltNetChecker.load(path, background=False)
    except BeltCheckerError as error:
        return False, [f"ERROR: {error}"]
    lines.append(checker.describe())
    golden = checker.model.about.get("golden", [])
    worst = 0.0
    for item in golden:
        patch = np.array(item["patch"], np.uint8)
        worst = max(worst, abs(checker.look(patch) - float(item["probability"])))
    same = worst < 1e-3
    lines.append(
        f"Reference squares: {len(golden)}, largest difference {worst:.6f} - "
        + ("the same answers as in the exam" if same else "DIFFERENT from the exam")
    )
    patch = np.full((128, 128), 120, np.uint8)
    times = []
    for _ in range(rounds):
        start = time.perf_counter()
        checker.look(patch)
        times.append(1000 * (time.perf_counter() - start))
    ms = float(np.median(times))
    fast = ms < 600
    lines.append(
        f"One look: {ms:.0f} ms (median of {rounds}) on one core - "
        + ("fine for one look a second" if fast else "TOO SLOW for one look a second")
    )
    return same and fast and bool(golden), lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The belt network: check it on this computer.")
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
