"""Is each eye open or closed? A picture of the eye, not the eyelid points (update 0.7.8).

Why: the Eye Aspect Ratio (EAR, drowsiness.py) comes from six landmark points per eye. At
your camera's distance an eye is only 26 to 30 pixels wide, and the landmark model hardly
moves its eyelid points: in your calibrations closed eyes measured 0.166 and looking at the
gauges 0.165. No threshold can separate those - drives 8, 9 and 11 had 18 false microsleeps.

What commercial systems do: cut out a small picture of each eye and let a small neural
network decide "open" or "closed" from the picture itself. This module does the cutting
and runs such a network:

    landmarks (frame pixels)
        |  eye corners p1 and p4 of each eye (face_landmarks.RIGHT_EYE / LEFT_EYE)
        v
    eye_crop()        a square around the eye, turned level, EYE_CROP_SCALE x its width,
        |             grey - 64 x 64 for saving, 32 x 32 for the network
        v
    EyeStateModel     open-closed-eye-0001 (Intel's Open Model Zoo, Apache 2.0 licence):
                      trained on the MRL Eye Dataset - 84,898 INFRARED eye pictures of
                      37 people, drivers among them. 11,300 numbers, about 0.1 ms a picture
                      on the Pi's own processor (OpenCV's dnn module; no Hailo needed).
                      Input 1 x 3 x 32 x 32 BGR, (pixel - 127) / 255; output [open, closed].

Update 0.7.8 only RECORDS the network's answer (CSV columns eye_closed_left / _right) and
saves eye pictures. Whether it may decide the microsleep alarm is decided by a test on your
own eye sessions (dms.eye_collect), the same way the belt checker earned its place.

Get the model on the Pi with scripts/get_eye_model.sh, then check it:

    python -m dms.eye_state --check
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from dms.face_landmarks import LEFT_EYE, RIGHT_EYE

DEFAULT_PATH = Path("models/open_closed_eye.onnx")
MODEL_SIZE = 32  # the network's input: 32 x 32 pixels
SAVE_SIZE = 64  # eye pictures saved for training and checking: 64 x 64 grey
EYE_CROP_SCALE = 1.6  # the square is 1.6 x the eye's width (corner to corner): lids, brow
# Which of the network's two outputs means "closed". Intel's description says [open,
# closed] - drive 12 is checked against your labelled eye session in 0.7.9.
CLOSED_INDEX = 1
MIN_EYE_PX = 6.0  # an eye narrower than this cannot be judged (face far away / turned)


class EyeModelError(RuntimeError):
    """The eye model cannot be used - the message says what to do."""


@dataclass(frozen=True)
class EyeCrops:
    """Both eyes of one frame, as SAVE_SIZE x SAVE_SIZE grey pictures (None = not cut)."""

    right: np.ndarray | None  # the DRIVER's right eye (image left)
    left: np.ndarray | None


def eye_crop(image: np.ndarray, points_xy: np.ndarray, eye: tuple[int, ...]) -> np.ndarray | None:
    """A level, square, grey picture of one eye (SAVE_SIZE pixels), or None if too small.

    eye: the six landmark numbers p1 ... p6 (p1 and p4 are the corners). The square is
    centred between the corners and turned so the corners are level: the same eye looks
    the same whatever the head's roll.
    """
    corner_a, corner_b = points_xy[eye[0]], points_xy[eye[3]]
    width = float(np.hypot(*(corner_b - corner_a)))
    if not math.isfinite(width) or width < MIN_EYE_PX:
        return None
    centre = (corner_a + corner_b) / 2
    angle = math.degrees(math.atan2(corner_b[1] - corner_a[1], corner_b[0] - corner_a[0]))
    if abs(angle) > 90:  # corners in the other order: the same line, turned half a circle
        angle -= math.copysign(180.0, angle)
    side = EYE_CROP_SCALE * width
    # One affine matrix: turn around the eye's centre, scale `side` pixels to SAVE_SIZE,
    # and move the centre to the middle of the output picture.
    scale = SAVE_SIZE / side
    matrix = cv2.getRotationMatrix2D((float(centre[0]), float(centre[1])), angle, scale)
    matrix[0, 2] += SAVE_SIZE / 2 - centre[0]
    matrix[1, 2] += SAVE_SIZE / 2 - centre[1]
    # Cut first, THEN make it grey: the 64 x 64 crop, not the whole 1280 x 720 picture
    # (drive-12 fix - converting the whole picture twice a frame cost the frame budget)
    crop = cv2.warpAffine(
        image,
        matrix,
        (SAVE_SIZE, SAVE_SIZE),
        flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)


def eye_crops(image: np.ndarray, points: np.ndarray) -> EyeCrops:
    """Both eyes, from the 468 landmarks in frame pixels (FaceLandmarks.points)."""
    xy = np.asarray(points)[:, :2]
    return EyeCrops(eye_crop(image, xy, RIGHT_EYE), eye_crop(image, xy, LEFT_EYE))


def side_by_side(crops: EyeCrops) -> np.ndarray | None:
    """Both eyes in one picture, as the driver sees them in a mirror: image left = the
    driver's right eye. A missing eye is grey."""
    if crops.right is None and crops.left is None:
        return None
    blank = np.full((SAVE_SIZE, SAVE_SIZE), 128, dtype=np.uint8)
    right = crops.right if crops.right is not None else blank
    left = crops.left if crops.left is not None else blank
    return np.hstack([right, left])


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = np.exp(values - np.max(values))
    return shifted / shifted.sum()


class EyeStateModel:
    """open-closed-eye-0001 through OpenCV's dnn module. closed() = P(closed), 0 to 1."""

    def __init__(self, path: Path = DEFAULT_PATH) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise EyeModelError(
                f"{self.path} not found - get it on the Pi with: bash scripts/get_eye_model.sh"
            )
        try:
            self.net = cv2.dnn.readNetFromONNX(str(self.path))
        except cv2.error as error:
            raise EyeModelError(f"{self.path} is not a model OpenCV can read: {error}") from None

    def closed_many(self, crops: list[np.ndarray]) -> list[float]:
        """P(closed) for several eye pictures in ONE run of the network (drive-12 fix: one
        run per eye cost the frame budget; a batch of two costs about the same as one)."""
        if not crops:
            return []
        smalls = []
        for crop in crops:
            small = cv2.resize(crop, (MODEL_SIZE, MODEL_SIZE), interpolation=cv2.INTER_AREA)
            if small.ndim == 2:  # trained on 3 channels (infrared: all three equal)
                small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
            smalls.append(small)
        # (pixel - 127) x (1 / 255), as Intel's model description says
        blob = cv2.dnn.blobFromImages(
            smalls, 1 / 255, (MODEL_SIZE, MODEL_SIZE), (127, 127, 127), swapRB=False
        )
        self.net.setInput(blob)
        out = np.asarray(self.net.forward(), dtype=np.float64).reshape(len(crops), -1)
        if out.shape[1] != 2:
            raise EyeModelError(f"{self.path}: expected 2 outputs, got {out.shape[1]}")
        answers = []
        for row in out:
            if np.any(row < 0) or abs(row.sum() - 1.0) > 1e-3:  # raw scores: probabilities
                row = softmax(row)
            answers.append(float(row[CLOSED_INDEX]))
        return answers

    def closed(self, crop: np.ndarray) -> float:
        """P(closed) for one eye picture (grey or BGR, any size)."""
        return self.closed_many([crop])[0]

    def both(self, crops: EyeCrops) -> tuple[float | None, float | None]:
        """(P(closed) right eye, left eye); None where the eye could not be cut."""
        present = [c for c in (crops.right, crops.left) if c is not None]
        answers = iter(self.closed_many(present))
        right = next(answers) if crops.right is not None else None
        left = next(answers) if crops.left is not None else None
        return right, left


def load_eye_model(path: Path | None) -> EyeStateModel | None:
    """The model if the file exists, else None (the monitor runs without it)."""
    if path is None or not Path(path).is_file():
        return None
    return EyeStateModel(path)


class EyePictureSaver:
    """Saves both eyes, side by side (128 x 64 grey PNG), while the monitor runs.

    Every every_s (0.2 s - update 0.7.15, was 0.5 s: a 1 s closure needs 5 pictures to be
    replayed at the alarm level), and every closed_every_s (0.1 s) while the EAR says "closed" -
    so each alarm of a drive can be checked later against what the eyes really looked
    like, and the eye model tested on real driving. File names hold the drive's time and
    the EAR's verdict: 0368.33_c.png = 368.33 s, EAR said closed ("o" = open).
    About 5 MB per 10 minutes.
    """

    def __init__(self, folder: Path, every_s: float = 0.2, closed_every_s: float = 0.1) -> None:
        self.folder = Path(folder)
        self.every_s = every_s
        self.closed_every_s = closed_every_s
        self.saved = 0
        self._last_t: float | None = None

    def maybe_save(self, t: float, crops: EyeCrops | None, closed: bool) -> Path | None:
        if crops is None:
            return None
        gap = self.closed_every_s if closed else self.every_s
        if self._last_t is not None and t - self._last_t < gap - 1e-6:  # 6 frames = 0.2 s
            return None
        picture = side_by_side(crops)
        if picture is None:
            return None
        self._last_t = t
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{t:07.2f}_{'c' if closed else 'o'}.png"
        if not cv2.imwrite(str(path), picture):
            return None
        self.saved += 1
        return path


def test_pictures() -> tuple[np.ndarray, np.ndarray]:
    """Two drawn eyes for --check: one open (dark iris between the lids), one closed (a
    lid line). Not a real test of accuracy - only that the model loads, runs and answers."""
    open_eye = np.full((SAVE_SIZE, SAVE_SIZE), 170, dtype=np.uint8)
    cv2.ellipse(open_eye, (32, 32), (24, 12), 0, 0, 360, 230, -1)  # the white of the eye
    cv2.circle(open_eye, (32, 32), 9, 40, -1)  # iris and pupil
    cv2.ellipse(open_eye, (32, 32), (24, 12), 0, 0, 360, 90, 2)  # the lids' edges
    closed_eye = np.full((SAVE_SIZE, SAVE_SIZE), 170, dtype=np.uint8)
    cv2.ellipse(closed_eye, (32, 30), (24, 6), 0, 0, 180, 80, 2)  # a closed lid: one curve
    return open_eye, closed_eye


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the eye-state model (update 0.7.8).")
    parser.add_argument("--check", action="store_true", help="load the model and run it once")
    parser.add_argument("--model", type=Path, default=DEFAULT_PATH, help=f"({DEFAULT_PATH})")
    args = parser.parse_args(argv)
    if not args.check:
        parser.print_help()
        return 2
    try:
        model = EyeStateModel(args.model)
        open_eye, closed_eye = test_pictures()
        p_open, p_closed = model.closed(open_eye), model.closed(closed_eye)
    except EyeModelError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    size_kb = args.model.stat().st_size / 1024
    print(f"Model     : {args.model} ({size_kb:.0f} KB) - loads and runs")
    print(f"Drawn eyes: open -> P(closed) {p_open:.2f}, closed -> P(closed) {p_closed:.2f}")
    print("Result    : OK - the monitor records its answer (eye_closed_left / _right)")
    print("            The real test is on YOUR eyes: python -m dms.eye_collect (3 sessions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
