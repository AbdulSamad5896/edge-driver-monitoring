"""The seatbelt checker: belt ON or OFF, learned from pictures of YOUR car (belt update).

Why a second way to see the belt? Drive 6 (30 minutes, belt worn the whole time, a white
jacket) showed that the object model's "seatbelt" (dms_objects.hef, Stage 4) saw the belt
only 23 % of the time - and every NO_SEATBELT alert was false. That model learned from
photos off the internet: other cars, other clothes, other light. It never saw your car.

This checker answers one narrow question - "is a belt across this chest?" - and it learns
from pictures taken in your car, with your camera, on your clothes (dms.belt_collect takes
them, dms.belt_train teaches it). Narrow and local beats general and foreign: the camera
never moves, the belt always crosses the chest at the same place and angle, so a small model
is enough.

How it looks at the chest - four steps, all with OpenCV and NumPy (nothing to install):

    1. cut_patch    the chest area (the torso zone of behaviours.py, measured in face sizes)
                    cut out and shrunk to a 128 x 128 grey square. Parts outside the
                    picture stay black, so the square always means the same place.
    2. CLAHE        Contrast Limited Adaptive Histogram Equalization: evens out the light
                    in each part of the square, so day, night, white and black jackets look
                    alike in brightness - what is left is the SHAPES.
    3. HOG          Histogram of Oriented Gradients: in each 8 x 8 cell, how much of the
                    picture's edges run in each of 9 directions. A belt is a long band with
                    two parallel edges at one fixed slant - exactly what HOG describes.
                    96 x 96 pixels -> 4,356 numbers.
    4. a weighted vote   logistic regression: each of the 4,356 numbers has a weight
                    (learned), they are added up, and the sum is squeezed into a
                    probability between 0 (no belt) and 1 (belt) by the logistic function.

The answer is a probability, and the checker only decides when it is sure:

    probability >= worn_above (0.7)    belt worn       -> evidence "not missing"
    probability <= missing_below (0.3) belt missing    -> evidence "missing"
    in between                         can't tell      -> counts for nothing (like the dark)

The file it learns into: models/belt_checker.npz (NumPy's archive: the weights, plus what
it was trained on and how well it did on an outfit it had never seen - see belt_train.py).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from dms.behaviours import Box, ZoneSettings

SAVE_SIZE = 128  # pixels: the square dms.belt_collect saves (a little more than needed)
PATCH_SIZE = 96  # pixels: the square HOG looks at
MIN_DRIVE_HOURS = 1.0  # update 0.7.10: real driving a checker must be tested on to sound
DEFAULT_PATH = Path("models/belt_checker.npz")
# A trained checker must reach these on outfits it never saw (belt_train.py) before the belt
# alert sounds by itself (driver_monitor --belt-alerts auto). Update 0.7.6: they judge the
# ALARM - the real BeltJudge run over every belt-on and belt-off step - not single pictures
# (a picture with your arm across the belt cannot show it; the alarm needs 8-30 seconds).
PASS_TRIP_FALSE_ALARMS = 0.03  # belt ON, seen buckled first: at most 3 % of steps alarm
PASS_CAUGHT = 0.90  # belt OFF: at least 90 % of the steps alarm
PASS_MIN_SESSIONS = 3  # outfits / lights - fewer cannot show that it works on a new one


class BeltCheckerError(Exception):
    """The checker file is missing, damaged or made for another version."""


# ---------------------------------------------------------------------------------------
# 1-3: from the camera picture to 4,356 numbers
# ---------------------------------------------------------------------------------------


def chest_box(face_box: Box, zones: ZoneSettings | None = None) -> Box:
    """The torso zone of behaviours.py - but NOT clipped to the picture: always the same
    shape around the same part of the body, even when part of it is below the frame."""
    s = zones or ZoneSettings()
    x1, y1, x2, chin = face_box
    width, height = x2 - x1, chin - y1
    side = s.torso_side_widths * width
    top = chin - s.torso_top_heights * height
    return (x1 - side, top, x2 + side, chin + s.torso_depth_heights * height)


def cut_patch(image: np.ndarray, box: Box, size: int = SAVE_SIZE) -> np.ndarray:
    """The box, shrunk to a size x size grey square; where the box leaves the picture: black.

    Only the part inside the picture is converted and resized (INTER_AREA: averages the
    pixels it merges, no jagged edges), then pasted where it belongs in a black square.
    """
    frame_h, frame_w = image.shape[:2]
    x1, y1, x2, y2 = box
    if x2 - x1 <= 1 or y2 - y1 <= 1:
        raise ValueError(f"the chest box {box} is empty")
    scale_x, scale_y = size / (x2 - x1), size / (y2 - y1)
    # The part of the box inside the picture, in picture pixels ...
    ix1, iy1 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
    ix2, iy2 = min(frame_w, int(np.ceil(x2))), min(frame_h, int(np.ceil(y2)))
    patch = np.zeros((size, size), np.uint8)
    if ix2 <= ix1 or iy2 <= iy1:
        return patch  # the box is completely outside the picture
    # ... and where it lands in the square.
    px1, py1 = round((ix1 - x1) * scale_x), round((iy1 - y1) * scale_y)
    px2, py2 = round((ix2 - x1) * scale_x), round((iy2 - y1) * scale_y)
    px1, py1 = max(0, min(size - 1, px1)), max(0, min(size - 1, py1))
    px2, py2 = max(px1 + 1, min(size, px2)), max(py1 + 1, min(size, py2))
    piece = image[iy1:iy2, ix1:ix2]
    if piece.ndim == 3:
        piece = cv2.cvtColor(piece, cv2.COLOR_BGR2GRAY)
    shrunk = cv2.resize(piece, (px2 - px1, py2 - py1), interpolation=cv2.INTER_AREA)
    patch[py1:py2, px1:px2] = shrunk
    return patch


_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
CELL = 8  # pixels: one cell is 8 x 8
BINS = 9  # directions: 0, 20, 40 ... 160 degrees (an edge at 10 and at 190 degrees is the same)
CELLS = PATCH_SIZE // CELL  # 12 x 12 cells
# Blocks of 2 x 2 cells, moved one cell at a time: 11 x 11 blocks x 4 cells x 9 directions.
FEATURES = (CELLS - 1) ** 2 * 4 * BINS  # 4,356


def hog(image: np.ndarray) -> np.ndarray:
    """Histogram of Oriented Gradients of a 96 x 96 grey square -> 4,356 numbers.

    Written out in NumPy (not cv2.HOGDescriptor: some OpenCV builds leave it out), the
    classic recipe of Dalal and Triggs (2005):
      1. gradient: how fast the brightness changes to the right (gx) and downwards (gy)
      2. each pixel's edge strength (magnitude) and direction (0 to 180 degrees)
      3. per 8 x 8 cell, the strengths added up per direction: a 9-bar histogram
         (a pixel between two directions is shared between their bars)
      4. per 2 x 2 cells (a block), the 36 bars scaled to length 1, so a bright and a dark
         picture of the same shape give the same numbers ("L2-Hys": capped at 0.2, rescaled)
    """
    if image.shape != (PATCH_SIZE, PATCH_SIZE):
        raise ValueError(f"hog() needs a {PATCH_SIZE} x {PATCH_SIZE} grey square - use features()")
    img = image.astype(np.float32)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=1)  # ksize=1: the simple [-1, 0, 1] filter
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=1)
    magnitude = np.hypot(gx, gy)
    direction = np.rad2deg(np.arctan2(gy, gx)) % 180.0
    position = direction / (180.0 / BINS) - 0.5  # 0.0 = the middle of bar 0 (10 degrees)
    low = np.floor(position)
    share_high = position - low  # how much goes to the next bar up
    low_bar = low.astype(int) % BINS
    high_bar = (low_bar + 1) % BINS
    cells = np.empty((CELLS, CELLS, BINS), np.float32)
    for bar in range(BINS):
        weight = magnitude * ((low_bar == bar) * (1 - share_high) + (high_bar == bar) * share_high)
        cells[:, :, bar] = weight.reshape(CELLS, CELL, CELLS, CELL).sum(axis=(1, 3))
    blocks = np.concatenate(
        [cells[:-1, :-1], cells[:-1, 1:], cells[1:, :-1], cells[1:, 1:]], axis=2
    )  # (11, 11, 36)
    blocks /= np.sqrt((blocks**2).sum(axis=2, keepdims=True) + 1e-6)
    blocks = np.minimum(blocks, 0.2)
    blocks /= np.sqrt((blocks**2).sum(axis=2, keepdims=True) + 1e-6)
    return blocks.reshape(-1)


def features(patch: np.ndarray) -> np.ndarray:
    """A saved grey square (any size) -> the 4,356 HOG numbers (float32)."""
    if patch.ndim == 3:
        patch = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    if patch.shape != (PATCH_SIZE, PATCH_SIZE):
        patch = cv2.resize(patch, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_AREA)
    return hog(_CLAHE.apply(patch))


# ---------------------------------------------------------------------------------------
# 4: the weighted vote
# ---------------------------------------------------------------------------------------


def logistic(z: np.ndarray) -> np.ndarray:
    """1 / (1 + e^-z): any number -> between 0 and 1 (clipped, so e^-z never overflows)."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


@dataclass
class BeltModel:
    """What belt_train learned: a weight per HOG number, and how to scale the numbers."""

    weights: np.ndarray  # (4356,)
    bias: float
    mean: np.ndarray  # each HOG number's average in the training pictures ...
    scale: np.ndarray  # ... and its spread: (x - mean) / scale gives every number one size
    about: dict[str, Any] = field(default_factory=dict)  # what, when, how well (belt_train)

    def probability(self, x: np.ndarray) -> np.ndarray:
        """Feature rows (n, 4356) or one row (4356,) -> probability of a belt."""
        z = ((x - self.mean) / self.scale) @ self.weights + self.bias
        return logistic(z)

    @property
    def passed(self) -> bool:
        """Did it pass the unseen-outfit ALARM test (belt_train 0.7.7)? An older file never
        counts: 0.7.5 judged single pictures, 0.7.6 did not test unbuckling in a trip.

        Update 0.7.10 - drives 16 to 18 (daylight): a checker that passed every parked test
        was sure of the belt in only 2 to 15 % of the pictures while you wore it - 1060 s of
        NO_SEATBELT in drive 18. Parked tests are not enough. "Passed" now also needs at
        least MIN_DRIVE_HOURS of real driving with the belt worn, held out, inside the
        false-alarm limit (belt_train --worn-drive). Until then belt alarms are recorded
        only - silent."""
        return (
            bool(self.about.get("passed", False))
            and "trip_caught" in self.about
            and float(self.about.get("drive_hours", 0.0)) >= MIN_DRIVE_HOURS
        )

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            weights=self.weights.astype(np.float32),
            bias=np.float32(self.bias),
            mean=self.mean.astype(np.float32),
            scale=self.scale.astype(np.float32),
            about=np.array(json.dumps(self.about)),  # text, so no pickle is ever needed
        )
        return path

    @classmethod
    def load(cls, path: Path, features: int = 0) -> BeltModel:
        """features: how many numbers per picture the file must have (0 = this file's HOG,
        4356; update 0.7.11: the belt network's head has 3840 - belt_net.py)."""
        features = features or FEATURES
        if not path.is_file():
            raise BeltCheckerError(f"{path} not found - train one: python -m dms.belt_train")
        try:
            with np.load(path, allow_pickle=False) as data:  # never run code from a file
                model = cls(
                    data["weights"].astype(np.float64),
                    float(data["bias"]),
                    data["mean"].astype(np.float64),
                    data["scale"].astype(np.float64),
                    json.loads(str(data["about"])),
                )
        except (OSError, KeyError, ValueError) as error:
            raise BeltCheckerError(f"{path} is not a belt checker: {error}") from error
        if model.weights.shape != (features,) or model.mean.shape != (features,):
            raise BeltCheckerError(f"{path} was made for another picture size - train again")
        return model


def fit(
    x: np.ndarray,
    y: np.ndarray,
    strength: float = 0.2,
    steps: int = 150,
) -> BeltModel:
    """Learn the weights: logistic regression, by Nesterov's accelerated gradient descent.

    x: (n, 4356) features, y: (n,) 1 = belt on, 0 = belt off.
    strength: the L2 penalty - big weights cost extra, so the vote cannot lean on a few
    numbers that happened to fit the training pictures (overfitting).
    Each class counts half, however many pictures it has (a "balanced" loss).

    Update 0.7.6: 0.7.5 used the Adam method with a fixed step size. On your 5,342 pictures
    it never settled - its error went UP with more steps (0.40 after 400 steps, 0.57 after
    1,500). Now the step size comes from the data itself, so it can never be too big:
      1. curvature: how sharply the error can bend at most (lip, the "Lipschitz constant"),
         measured by 30 rounds of power iteration on the standardized pictures
      2. every step: move against the gradient by gradient / lip - never overshoots
      3. momentum: "look ahead" where the last step was going (Nesterov) - this reaches the
         lowest error in about 100-150 steps; on your pictures exactly the answer of
         scikit-learn's solver (0.23639), checked.
    float32 numbers: half the memory and about twice as fast on the Pi, same answer.
    """
    if len(set(y.tolist())) != 2:
        raise ValueError("training needs pictures with the belt ON and with it OFF")
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-3)
    xs = ((x - mean) / scale).astype(np.float32)
    d = xs.shape[1]
    # Balanced: each picture's share of the loss, so both classes weigh 50 %.
    on = y == 1
    sample = np.where(on, 0.5 / on.sum(), 0.5 / (~on).sum()).astype(np.float32)
    target = y.astype(np.float32)
    # 1. The biggest curvature of the error: power iteration finds the strongest direction
    #    of xs^T (sample * xs) - multiply, rescale, repeat; its length is the curvature.
    direction = np.full(d, 1 / np.sqrt(d), np.float32)
    top = 1.0
    for _ in range(30):
        bent = xs.T @ (sample * (xs @ direction))
        top = float(np.linalg.norm(bent))
        direction = bent / top
    # The logistic function bends at most 1/4; + strength (the penalty); + 1/4 (the bias).
    lip = top / 4 + strength + 0.25
    # 3. How much of the last step to carry on (for an error with curvature >= strength).
    q = np.sqrt(strength / lip)
    momentum = (1 - q) / (1 + q)
    w = np.zeros(d, np.float32)
    w_before = w.copy()
    b = b_before = 0.0
    for _ in range(steps):
        ahead_w = w + momentum * (w - w_before)  # where the last step was going
        ahead_b = b + momentum * (b - b_before)
        error = ((logistic(xs @ ahead_w + ahead_b) - target) * sample).astype(np.float32)
        grad_w = xs.T @ error + strength * ahead_w
        grad_b = float(error.sum())
        w_before, b_before = w, b
        w = ahead_w - grad_w / lip  # 2. a step that can never overshoot
        b = ahead_b - grad_b / lip
    return BeltModel(w.astype(np.float64), float(b), mean, scale)


# ---------------------------------------------------------------------------------------
# In the car
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckerSettings:
    worn_above: float = 0.7  # this sure, or surer: the belt is worn
    missing_below: float = 0.3  # this unsure, or less: the belt is missing


class BeltChecker:
    """Gives behaviours.BehaviourTracker its belt evidence, from the trained model."""

    def __init__(self, model: BeltModel, settings: CheckerSettings | None = None) -> None:
        self.model = model
        self.settings = settings or CheckerSettings()
        self.checks = 0

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> BeltChecker:
        return cls(BeltModel.load(path))

    def score(self, image: np.ndarray, face_box: Box, zones: ZoneSettings | None = None) -> float:
        """The probability that a belt crosses this driver's chest, 0 to 1."""
        self.checks += 1
        patch = cut_patch(image, chest_box(face_box, zones))
        return float(self.model.probability(features(patch)))

    def decide(self, probability: float) -> bool | None:
        """True = worn, False = missing, None = can't tell."""
        if probability >= self.settings.worn_above:
            return True
        if probability <= self.settings.missing_below:
            return False
        return None

    def describe(self) -> str:
        a = self.model.about
        if not a:
            return "belt checker (untested)"
        verdict = "PASSED" if self.model.passed else "NOT PASSED"
        parked_ok = bool(a.get("passed", False)) and "trip_caught" in a
        if parked_ok and not self.model.passed:  # update 0.7.10
            hours = float(a.get("drive_hours", 0.0))
            verdict = (
                f"passed parked, but tested on {hours:.1f} h of real driving "
                f"(needs {MIN_DRIVE_HOURS:g} h) - NOT PASSED"
            )
        if "trip_caught" not in a:  # a 0.7.5 or 0.7.6 file: an older test - train again
            return (
                f"belt checker trained {a.get('trained', '?')} with an older test "
                f"(version {a.get('version', '0.7.5')}) - {verdict}: run dms.belt_train"
            )
        return (
            f"belt checker trained {a.get('trained', '?')} on {a.get('pictures', '?')} "
            f"pictures from {a.get('sessions', '?')} sessions; unseen-outfit alarm test: "
            f"{a.get('trip_false_alarms', '?')} false alarms in {a.get('on_steps', '?')} "
            f"belt-on steps, {a.get('caught', '?')} of {a.get('off_steps', '?')} belt-off "
            f"steps caught, {a.get('trip_caught', '?')} when unbuckled in a trip - {verdict}"
        )


def main(argv: list[str] | None = None) -> int:
    """python -m dms.belt_checker [FILE]: which checker is installed, and did it pass?
    (Update 0.7.9: one short command to check after copying or training a checker.)"""
    import sys

    args = sys.argv[1:] if argv is None else argv
    path = Path(args[0]) if args else DEFAULT_PATH
    try:
        checker = BeltChecker.load(path)
    except BeltCheckerError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"{path}: {checker.describe()}")
    reason = checker.model.about.get("reason")
    if reason:
        print(f"Why: {reason}")
    return 0 if checker.model.passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
