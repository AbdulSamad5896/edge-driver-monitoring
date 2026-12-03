"""Face landmarks: 468 points on the driver's face (Stage 2).

The model is MediaPipe's Face Landmarks "lite" model, compiled for Hailo-8 by Hailo's Model
Zoo (face_landmarks_lite.hef). It does NOT search the whole frame: it needs a 192x192 picture
of one face, cut out ("cropped") from the frame where SCRFD found it. It answers with:

    468 points  - (x, y, z) of each point of a face mesh, in pixels of the 192x192 crop
    presence    - 0 to 1: is there really a face in this crop?

How the crop is cut (the same way MediaPipe does it):

    centre  = the centre of SCRFD's face box
    size    = the longer side of the box x 1.5, so the whole face and some margin fit
    angle   = the angle of the line between the two eyes, so the face is upright in the crop
              even when the driver tilts the head

One 2x3 matrix describes the cut: it turns crop pixels into frame pixels. OpenCV uses it to
cut the crop out, and we use the SAME matrix to put the 468 points back onto the frame.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

from dms.face_detection import FaceDetection
from dms.inference import InferenceModel, ModelError

NUM_LANDMARKS = 468
ROI_SCALE = 1.5  # crop side = 1.5 x the longer side of the face box

# Face-mesh point numbers that Stage 3 will use for eye closure: 6 points around each eye
# (2 corners, 2 on the upper lid, 2 on the lower lid). "Right" means the DRIVER's right.
RIGHT_EYE = (33, 160, 158, 133, 153, 144)
LEFT_EYE = (362, 385, 387, 263, 373, 380)


@dataclass(frozen=True)
class FaceROI:
    """The Region Of Interest to crop: a square that may be rotated."""

    center: tuple[float, float]  # x, y in frame pixels
    size: float  # side length in frame pixels
    angle: float  # rotation in radians; positive = clockwise on screen (y points down)


@dataclass(frozen=True)
class FaceLandmarks:
    """The 468 face-mesh points on one face, plus what is needed to check them."""

    points: np.ndarray  # (468, 3): x, y in frame pixels; z = depth, same scale, 0 = face centre
    presence: float  # 0 to 1, from the model
    roi: FaceROI
    crop: np.ndarray  # the 192x192 BGR picture the model saw (for debugging and snapshots)
    crop_points: np.ndarray  # (468, 2): the points in crop pixels


def roi_from_detection(face: FaceDetection, scale: float = ROI_SCALE) -> FaceROI:
    """Where to cut the landmark crop for one SCRFD face."""
    eye_a, eye_b = face.keypoints[0], face.keypoints[1]  # image-left eye, image-right eye
    angle = math.atan2(eye_b[1] - eye_a[1], eye_b[0] - eye_a[0])
    return FaceROI(face.center, max(face.width, face.height) * scale, angle)


def crop_matrix(roi: FaceROI, crop_size: int) -> np.ndarray:
    """The 2x3 affine matrix that turns crop pixels (u, v) into frame pixels (x, y).

        [x]   [k*cos  -k*sin  tx]   [u]
        [y] = [k*sin   k*cos  ty] @ [v]
                                    [1]

    k = roi.size / crop_size zooms, cos/sin rotate, (tx, ty) moves. tx and ty are chosen so
    the crop's centre lands exactly on the ROI's centre.
    """
    k = roi.size / crop_size
    cos, sin = math.cos(roi.angle), math.sin(roi.angle)
    half = roi.size / 2
    tx = roi.center[0] - half * (cos - sin)
    ty = roi.center[1] - half * (sin + cos)
    return np.array([[k * cos, -k * sin, tx], [k * sin, k * cos, ty]], dtype=np.float64)


def crop_face(frame_bgr: np.ndarray, matrix: np.ndarray, crop_size: int) -> np.ndarray:
    """Cut the rotated square out of the frame and scale it to crop_size x crop_size.

    WARP_INVERSE_MAP tells OpenCV that our matrix goes from crop to frame: for each crop
    pixel it looks up where in the frame to take the colour from. Parts of the square that
    fall outside the frame become black.
    """
    return cv2.warpAffine(
        frame_bgr,
        matrix,
        (crop_size, crop_size),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def project_points(points_xy: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply the 2x3 matrix to many (x, y) points at once: crop pixels -> frame pixels."""
    return points_xy @ matrix[:, :2].T + matrix[:, 2]


def split_landmark_outputs(outputs: dict[str, np.ndarray]) -> tuple[np.ndarray, float]:
    """Find the two outputs by their SIZE: 468 x 3 = 1404 numbers, and 1 number."""
    points = presence = None
    for array in outputs.values():
        if array.size == NUM_LANDMARKS * 3:
            points = array.reshape(NUM_LANDMARKS, 3)
        elif array.size == 1:
            presence = float(array.reshape(-1)[0])
    if points is None or presence is None:
        sizes = sorted(array.size for array in outputs.values())
        raise ModelError(f"this does not look like face_landmarks_lite (output sizes {sizes})")
    return points, presence


class LandmarkEstimator:
    """Finds the 468 face-mesh points on one detected face (real or simulated model)."""

    def __init__(self, model: InferenceModel, presence_threshold: float = 0.5) -> None:
        height, width, _ = model.input_shape
        if height != width:
            raise ModelError(f"expected a square landmark model, {model.name} is {width}x{height}")
        self.model = model
        self.crop_size = height
        self.presence_threshold = presence_threshold
        self.timings_ms: dict[str, float] = {}

    def estimate(self, frame_bgr: np.ndarray, face: FaceDetection) -> FaceLandmarks | None:
        """The landmarks of `face`, or None if the model says the crop holds no face."""
        start = time.perf_counter()
        roi = roi_from_detection(face)
        matrix = crop_matrix(roi, self.crop_size)
        crop = crop_face(frame_bgr, matrix, self.crop_size)
        prepared = time.perf_counter()
        outputs = self.model.infer(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))  # trained on RGB
        inferred = time.perf_counter()

        raw_points, presence = split_landmark_outputs(outputs)
        landmarks = None
        if presence >= self.presence_threshold:
            crop_points = raw_points[:, :2].copy()
            points = np.empty((NUM_LANDMARKS, 3))
            points[:, :2] = project_points(crop_points, matrix)
            points[:, 2] = raw_points[:, 2] * roi.size / self.crop_size  # same zoom as x, y
            landmarks = FaceLandmarks(points, presence, roi, crop, crop_points)
        decoded = time.perf_counter()

        self.timings_ms = {
            "prepare": (prepared - start) * 1000,
            "model": (inferred - prepared) * 1000,
            "decode": (decoded - inferred) * 1000,
        }
        return landmarks
