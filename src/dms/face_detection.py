"""Face detection with SCRFD (Stage 2).

SCRFD is InsightFace's fast face detector. It looks at a 640x640 RGB picture and, for 16,800
fixed points spread over the picture ("anchors"), answers three questions:

    score      - how sure am I that a face is centred near this point?   (0 to 1)
    box        - how far are the face's left, top, right and bottom edges from the point?
    keypoints  - where are the 2 eyes, the nose tip and the 2 mouth corners?

The anchors sit on three grids, one per stride (the distance between neighbouring points):

    stride  8 -> 80 x 80 grid, small faces      stride 16 -> 40 x 40 grid, medium faces
    stride 32 -> 20 x 20 grid, large faces      2 anchors per grid point

    80*80*2 + 40*40*2 + 20*20*2 = 16,800 anchors

Box and keypoint distances come out in units of the stride, so they are multiplied by it.
One face lights up several neighbouring anchors, so the duplicates are removed at the end
with Non-Maximum Suppression (NMS).

This file holds only the maths: it never talks to the Hailo chip. FaceDetector gets an
InferenceModel and does not care whether it is real or simulated.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from dms.inference import InferenceModel, ModelError

STRIDES = (8, 16, 32)
ANCHORS_PER_CELL = 2
# Channels per anchor in each output: 1 score, 4 box distances, 5 keypoints x (x, y).
SCORE_CHANNELS, BOX_CHANNELS, KEYPOINT_CHANNELS = 1, 4, 10
# The 5 keypoints, in SCRFD's order. The camera FACES the driver, so the eye on the LEFT of
# the image is the driver's RIGHT eye.
KEYPOINT_NAMES = (
    "image-left eye (driver's right)",
    "image-right eye (driver's left)",
    "nose tip",
    "image-left mouth corner",
    "image-right mouth corner",
)


@dataclass(frozen=True)
class FaceDetection:
    """One face, in the pixel coordinates of the camera frame."""

    box: tuple[float, float, float, float]  # x1, y1 (top-left), x2, y2 (bottom-right)
    score: float  # 0 to 1: how sure the detector is
    keypoints: np.ndarray  # shape (5, 2): x, y of each point in KEYPOINT_NAMES

    @property
    def width(self) -> float:
        return self.box[2] - self.box[0]

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2


# ---------------------------------------------------------------------------------------
# Before the model: fit the camera frame into the model's square input
# ---------------------------------------------------------------------------------------


def letterbox(frame_bgr: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    """Shrink the frame to fit a size x size square, keeping its shape, and convert to RGB.

    The picture goes in the top-left corner; the rest stays black. Nothing is stretched, so
    faces keep their real proportions, which is how SCRFD was trained. Returns the square
    and the scale: model pixel = frame pixel * scale.
    """
    height, width = frame_bgr.shape[:2]
    scale = min(size / width, size / height)
    new_width, new_height = round(width * scale), round(height * scale)
    resized = cv2.resize(frame_bgr, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)  # SCRFD was trained on Red-Green-Blue
    # Add black (0, 0, 0) rows at the bottom and columns on the right to fill the square.
    square = cv2.copyMakeBorder(
        rgb, 0, size - new_height, 0, size - new_width, cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )
    return square, scale


# ---------------------------------------------------------------------------------------
# After the model: turn 16,800 raw guesses into a few faces
# ---------------------------------------------------------------------------------------


@lru_cache(maxsize=8)
def anchor_centers(input_size: int, stride: int) -> np.ndarray:
    """The (x, y) of every anchor on one grid, in the order SCRFD outputs them.

    Row by row, left to right, and each grid point twice (2 anchors per cell). Computed once
    per grid and remembered by lru_cache, because it never changes.
    """
    cells = input_size // stride
    rows, columns = np.mgrid[:cells, :cells]  # two grids: row numbers, column numbers
    centers = np.stack([columns, rows], axis=-1).reshape(-1, 2) * stride  # (x, y) pairs
    return np.repeat(centers, ANCHORS_PER_CELL, axis=0).astype(np.float32)


def outputs_by_stride(
    outputs: dict[str, np.ndarray], input_size: int
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Find (scores, boxes, keypoints) for each stride by the SHAPE of each output.

    Output names differ between SCRFD versions (scrfd_10g/conv41, scrfd_2_5g/conv42, ...);
    shapes do not. For stride 8 on a 640 input we look for 80x80x2, 80x80x8 and 80x80x20.
    """
    by_shape = {tuple(array.shape): array for array in outputs.values()}
    grouped = {}
    for stride in STRIDES:
        cells = input_size // stride
        wanted = [
            (cells, cells, ANCHORS_PER_CELL * channels)
            for channels in (SCORE_CHANNELS, BOX_CHANNELS, KEYPOINT_CHANNELS)
        ]
        missing = [shape for shape in wanted if shape not in by_shape]
        if missing:
            raise ModelError(
                f"this does not look like SCRFD: no output of shape {missing[0]} "
                f"(outputs: {sorted(by_shape)})"
            )
        grouped[stride] = tuple(by_shape[shape] for shape in wanted)
    return grouped


def decode_scrfd(
    outputs: dict[str, np.ndarray], input_size: int, score_threshold: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Turn SCRFD's raw outputs into boxes (N, 4), scores (N,) and keypoints (N, 5, 2).

    Coordinates are pixels of the model's input square. Only anchors whose score reaches
    `score_threshold` are decoded - usually a few dozen of the 16,800.
    """
    all_boxes, all_scores, all_keypoints = [], [], []
    for stride, (scores, boxes, keypoints) in outputs_by_stride(outputs, input_size).items():
        scores = scores.reshape(-1)  # one score per anchor
        keep = np.flatnonzero(scores >= score_threshold)  # positions of the confident ones
        if keep.size == 0:
            continue
        centers = anchor_centers(input_size, stride)[keep]  # (k, 2)
        distances = boxes.reshape(-1, 4)[keep] * stride  # left, top, right, bottom
        all_boxes.append(
            np.column_stack(
                [
                    centers[:, 0] - distances[:, 0],  # x1
                    centers[:, 1] - distances[:, 1],  # y1
                    centers[:, 0] + distances[:, 2],  # x2
                    centers[:, 1] + distances[:, 3],  # y2
                ]
            )
        )
        offsets = keypoints.reshape(-1, 5, 2)[keep] * stride
        all_keypoints.append(centers[:, np.newaxis, :] + offsets)  # (k, 5, 2)
        all_scores.append(scores[keep])
    if not all_scores:
        return np.zeros((0, 4)), np.zeros(0), np.zeros((0, 5, 2))
    return np.concatenate(all_boxes), np.concatenate(all_scores), np.concatenate(all_keypoints)


def box_iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Intersection over Union of one box with each of the others: 0 = apart, 1 = identical."""
    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])
    overlap = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    other_areas = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    return overlap / np.maximum(area + other_areas - overlap, 1e-9)


def non_max_suppression(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Keep the best box of every group of overlapping boxes. Returns the kept indices.

    Repeat: take the highest-scoring box left, keep it, and throw away every remaining box
    that overlaps it by more than iou_threshold (they are the same face).
    """
    order = np.argsort(scores)[::-1]  # indices, best score first
    kept = []
    while order.size > 0:
        best, rest = order[0], order[1:]
        kept.append(int(best))
        order = rest[box_iou(boxes[best], boxes[rest]) <= iou_threshold]
    return kept


# ---------------------------------------------------------------------------------------
# The detector: preprocessing + model + decoding
# ---------------------------------------------------------------------------------------


class FaceDetector:
    """Finds faces in a camera frame with an SCRFD model (real or simulated)."""

    def __init__(
        self,
        model: InferenceModel,
        score_threshold: float = 0.5,
        iou_threshold: float = 0.4,
        max_faces: int = 10,
    ) -> None:
        height, width, _ = model.input_shape
        if height != width:
            raise ModelError(f"SCRFD expects a square input, {model.name} has {width}x{height}")
        self.model = model
        self.input_size = height
        self.score_threshold = score_threshold
        self.iou_threshold = iou_threshold
        self.max_faces = max_faces
        self.timings_ms: dict[str, float] = {}  # how long the last detect() spent on each step

    def detect(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        """All faces in the frame, best score first, in frame pixel coordinates."""
        start = time.perf_counter()
        square, scale = letterbox(frame_bgr, self.input_size)
        prepared = time.perf_counter()
        outputs = self.model.infer(square)
        inferred = time.perf_counter()

        boxes, scores, keypoints = decode_scrfd(outputs, self.input_size, self.score_threshold)
        kept = non_max_suppression(boxes, scores, self.iou_threshold)[: self.max_faces]
        frame_height, frame_width = frame_bgr.shape[:2]
        faces = []
        for i in kept:
            # Back from the model's square to the frame: divide by the letterbox scale, and
            # keep the box inside the frame (a face at the edge can stick out a little).
            x1, y1, x2, y2 = boxes[i] / scale
            box = (
                float(np.clip(x1, 0, frame_width)),
                float(np.clip(y1, 0, frame_height)),
                float(np.clip(x2, 0, frame_width)),
                float(np.clip(y2, 0, frame_height)),
            )
            faces.append(FaceDetection(box, float(scores[i]), keypoints[i] / scale))
        decoded = time.perf_counter()

        self.timings_ms = {
            "prepare": (prepared - start) * 1000,
            "model": (inferred - prepared) * 1000,
            "decode": (decoded - inferred) * 1000,
        }
        return faces
