"""Pretend models that behave like SCRFD and face_landmarks_lite, without any hardware.

They ignore the picture they are given and answer with outputs that have exactly the real
models' shapes and meaning: one face that drifts slowly left and right, and a face mesh
with the eyes in the right places. So the whole Stage 2 pipeline - decoding, cropping,
drawing, the benchmark - can be tested and tried on any computer.

encode_scrfd_face() is the decoder in face_detection.py run backwards: it writes one face
into SCRFD-shaped outputs. If encoding and decoding agree, the decoder is right.
"""

from __future__ import annotations

import math

import numpy as np

from dms.face_detection import ANCHORS_PER_CELL, STRIDES
from dms.face_landmarks import LEFT_EYE, NUM_LANDMARKS, RIGHT_EYE
from dms.inference import InferenceModel


def encode_scrfd_face(
    box: tuple[float, float, float, float],
    keypoints: np.ndarray,
    score: float,
    input_size: int = 640,
) -> dict[str, np.ndarray]:
    """SCRFD outputs (all 9) in which exactly one anchor reports this face."""
    outputs = {}
    for stride in STRIDES:
        cells = input_size // stride
        outputs[f"simulated/scores_{stride}"] = np.zeros((cells, cells, ANCHORS_PER_CELL))
        outputs[f"simulated/boxes_{stride}"] = np.zeros((cells, cells, ANCHORS_PER_CELL * 4))
        outputs[f"simulated/keypoints_{stride}"] = np.zeros((cells, cells, ANCHORS_PER_CELL * 10))

    x1, y1, x2, y2 = box
    # Pick the grid whose stride suits the face size, and the grid point nearest its centre.
    longest = max(x2 - x1, y2 - y1)
    stride = 8 if longest < 64 else 16 if longest < 256 else 32
    column = round((x1 + x2) / 2 / stride)
    row = round((y1 + y2) / 2 / stride)
    anchor_x, anchor_y = column * stride, row * stride
    # Anchor 0 of that grid point gets the face. Distances are in units of the stride.
    outputs[f"simulated/scores_{stride}"][row, column, 0] = score
    outputs[f"simulated/boxes_{stride}"][row, column, 0:4] = [
        (anchor_x - x1) / stride,
        (anchor_y - y1) / stride,
        (x2 - anchor_x) / stride,
        (y2 - anchor_y) / stride,
    ]
    offsets = (np.asarray(keypoints, dtype=np.float64) - [anchor_x, anchor_y]) / stride
    outputs[f"simulated/keypoints_{stride}"][row, column, 0:10] = offsets.reshape(-1)
    return {name: array.astype(np.float32) for name, array in outputs.items()}


def keypoints_for_box(box: tuple[float, float, float, float]) -> np.ndarray:
    """Plausible eye, nose and mouth positions for a face filling this box."""
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    relative = [(0.32, 0.40), (0.68, 0.40), (0.50, 0.58), (0.36, 0.76), (0.64, 0.76)]
    return np.array([(x1 + rx * width, y1 + ry * height) for rx, ry in relative])


class SimulatedDetectorModel(InferenceModel):
    """Pretends to be SCRFD: one face, 140x180 model pixels, swaying left and right."""

    def __init__(self, input_size: int = 640, score: float = 0.9) -> None:
        super().__init__("simulated SCRFD", (input_size, input_size, 3))
        self.score = score
        self.calls = 0

    def _run(self, image: np.ndarray) -> dict[str, np.ndarray]:
        sway = 60 * math.sin(self.calls / 15)  # one full sway about every 3 s at 30 fps
        self.calls += 1
        box = (250 + sway, 80.0, 390 + sway, 260.0)  # inside the frame's 640x360 part
        return encode_scrfd_face(box, keypoints_for_box(box), self.score, self.input_shape[0])


def simulated_mesh(crop_size: int = 192) -> np.ndarray:
    """468 (x, y, z) points shaped like a face, in crop pixels.

    Points spread over an oval (a "sunflower" spiral spreads them evenly), and the 12 eye
    points of Stage 3 placed on two small open eyes.
    """
    scale = crop_size / 192
    golden_angle = math.pi * (3 - math.sqrt(5))
    n = np.arange(NUM_LANDMARKS)
    radius = np.sqrt((n + 0.5) / NUM_LANDMARKS)
    x = 96 + 44 * radius * np.cos(n * golden_angle)
    y = 100 + 58 * radius * np.sin(n * golden_angle)
    mesh = np.column_stack([x, y, -10 * (1 - radius)]) * scale
    # Corner, upper lid, upper lid, corner, lower lid, lower lid (the order of RIGHT_EYE)
    eye_shape = [(-12, 0), (-4, -5), (4, -5), (12, 0), (4, 5), (-4, 5)]
    for indices, center_x in ((RIGHT_EYE, 74), (LEFT_EYE, 118)):
        for index, (dx, dy) in zip(indices, eye_shape, strict=True):
            mesh[index, :2] = np.array([center_x + dx, 84 + dy]) * scale
    return mesh


class SimulatedLandmarkModel(InferenceModel):
    """Pretends to be face_landmarks_lite: always the same face mesh, always present."""

    def __init__(self, crop_size: int = 192, presence: float = 0.98) -> None:
        super().__init__("simulated face_landmarks_lite", (crop_size, crop_size, 3))
        self.presence = presence
        self._mesh = simulated_mesh(crop_size)

    def _run(self, image: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "simulated/landmarks": self._mesh.reshape(1, 1, -1).astype(np.float32),
            "simulated/presence": np.array([[[self.presence]]], dtype=np.float32),
        }
