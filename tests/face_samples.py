"""Shared helpers for the Stage 3 tests: faces whose true pose and shape we know.

Not a test file itself (its name does not start with test_). pytest puts the tests folder on
Python's import path, so test files can say `from face_samples import ...`.
"""

import math

import cv2
import numpy as np

from dms.face_detection import FaceDetection
from dms.face_landmarks import FaceLandmarks, FaceROI
from dms.face_model import FACE_MODEL_CM
from dms.face_pipeline import FaceResult
from dms.head_pose import CameraIntrinsics
from dms.simulated_driver import ScriptPose, render_face

INTRINSICS = CameraIntrinsics.from_lens(1280, 720)


def rotation_vector(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0):
    """OpenCV rotation vector for a head turned by yaw, then pitch, then roll (our signs)."""
    y, p, r = (math.radians(a) for a in (yaw_deg, pitch_deg, roll_deg))
    turn = np.array([[math.cos(-y), 0, math.sin(-y)], [0, 1, 0], [-math.sin(-y), 0, math.cos(-y)]])
    nod = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    tilt = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    rvec, _ = cv2.Rodrigues(turn @ nod @ tilt)
    return rvec


def photographed_face(
    yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, position_cm=(0.0, 0.0, 65.0), noise_px=0.0, seed=0
):
    """468 image points (frame pixels): the 3D model face, posed and seen through INTRINSICS.

    Only the 27 model points are real; the rest stay at 0 - Stage 3 never reads them.
    """
    indices = list(FACE_MODEL_CM)
    model = np.array([FACE_MODEL_CM[i] for i in indices], dtype=np.float64)
    rvec = rotation_vector(yaw_deg, pitch_deg, roll_deg)
    image, _ = cv2.projectPoints(
        model, rvec, np.array(position_cm, dtype=np.float64), INTRINSICS.matrix, None
    )
    points = np.zeros((468, 2))
    points[indices] = image.reshape(-1, 2)
    if noise_px:
        points[indices] += np.random.default_rng(seed).normal(0, noise_px, (len(indices), 2))
    return points


def landmarks_for(pose: ScriptPose, scale=3.0, offset=(400.0, 100.0)) -> FaceLandmarks:
    """FaceLandmarks drawn by the scripted model, scaled from crop pixels into the frame."""
    mesh = render_face(pose)
    points = mesh.copy()
    points[:, 0] = mesh[:, 0] * scale + offset[0]
    points[:, 1] = mesh[:, 1] * scale + offset[1]
    points[:, 2] = mesh[:, 2] * scale
    roi = FaceROI((offset[0] + 96 * scale, offset[1] + 96 * scale), 192 * scale, 0.0)
    crop = np.zeros((192, 192, 3), dtype=np.uint8)
    return FaceLandmarks(points, 0.98, roi, crop, mesh[:, :2].copy())


def face_result(pose: ScriptPose | None) -> FaceResult:
    """A Stage 2 result for one frame: a driver with landmarks, or nobody."""
    if pose is None or not pose.present:
        return FaceResult([], None, None, {"total": 1.0})
    driver = FaceDetection((500, 200, 780, 520), 0.9, np.zeros((5, 2)))
    return FaceResult([driver], driver, landmarks_for(pose), {"total": 1.0})
