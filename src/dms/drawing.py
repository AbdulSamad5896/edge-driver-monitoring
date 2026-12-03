"""Draw face results onto pictures, for snapshots and debugging (Stage 2).

Colours are written Blue, Green, Red - OpenCV's order, the same as our frames.
"""

from __future__ import annotations

import cv2
import numpy as np

from dms.face_landmarks import LEFT_EYE, RIGHT_EYE, FaceLandmarks
from dms.face_pipeline import FaceResult

GREEN = (0, 220, 0)
YELLOW = (0, 220, 255)
RED = (0, 0, 255)
CYAN = (255, 220, 0)
EYE_POINTS = RIGHT_EYE + LEFT_EYE


def _pixel(x: float, y: float) -> tuple[int, int]:
    """OpenCV draws at whole pixels."""
    return round(float(x)), round(float(y))


def draw_face_result(frame_bgr: np.ndarray, result: FaceResult) -> np.ndarray:
    """A copy of the frame with every face box, the driver's keypoints and landmarks."""
    image = frame_bgr.copy()  # never draw on the camera's frame itself
    for face in result.faces:
        is_driver = face is result.driver
        color = GREEN if is_driver else YELLOW
        x1, y1, x2, y2 = face.box
        cv2.rectangle(image, _pixel(x1, y1), _pixel(x2, y2), color, 2)
        label = f"{'driver ' if is_driver else ''}{face.score:.2f}"
        cv2.putText(image, label, _pixel(x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    if result.landmarks is not None:
        draw_points(image, result.landmarks.points[:, :2], radius=1)
    if result.driver is not None:
        for x, y in result.driver.keypoints:
            cv2.circle(image, _pixel(x, y), 4, RED, -1)  # -1 = filled
    return image


def draw_points(image: np.ndarray, points_xy: np.ndarray, radius: int) -> None:
    """Every landmark as a small cyan dot, and the 12 eye points of Stage 3 in red."""
    for index, (x, y) in enumerate(points_xy):
        if index in EYE_POINTS:
            cv2.circle(image, _pixel(x, y), radius + 1, RED, -1)
        else:
            cv2.circle(image, _pixel(x, y), radius, CYAN, -1)


def draw_landmark_crop(landmarks: FaceLandmarks, zoom: int = 2) -> np.ndarray:
    """The 192x192 picture the landmark model saw, enlarged, with its points on it."""
    size = landmarks.crop.shape[0] * zoom
    image = cv2.resize(landmarks.crop, (size, size), interpolation=cv2.INTER_NEAREST)
    draw_points(image, landmarks.crop_points * zoom, radius=1)
    return image
