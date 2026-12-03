"""Head pose: which way is the driver's head pointing? (Stage 3)

The landmark model gives 2D points in the picture. We also know where the same points sit
on an average 3D face (face_model.py). Finding the rotation and position of that 3D face
that, seen through our camera, lands on the 2D points is the classic "Perspective-n-Point"
problem (PnP). OpenCV solves it with cv2.solvePnP. To do that it must know the camera:

    fx, fy - focal length in pixels: how many pixels one unit of sideways offset at one unit
             of distance covers. Big = zoomed in, small = wide angle.
    cx, cy - the picture's centre, where the lens axis meets the sensor.

The answer is three angles, in degrees:

    yaw   - turning left/right.   + = face turned towards the image right (driver's left)
    pitch - nodding up/down.      + = looking DOWN (towards the lap: the phone direction)
    roll  - tilting ear to shoulder. + = clockwise on screen (as Stage 2's crop angle)

plus the distance from the camera to the face, in cm - a free sanity check of fx and fy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from dms.face_model import RIGID_POINTS, model_points

# Camera Module 3 Wide (Raspberry Pi camera documentation, hardware specification table).
LENS_FOCAL_MM = 2.75
SENSOR_WIDTH_MM = 6.45


@dataclass(frozen=True)
class CameraIntrinsics:
    """What solvePnP must know about the camera. "Intrinsic" = inside the camera."""

    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_lens(
        cls,
        width: int,
        height: int,
        focal_mm: float = LENS_FOCAL_MM,
        sensor_width_mm: float = SENSOR_WIDTH_MM,
    ) -> CameraIntrinsics:
        """Focal length in pixels = focal length in mm x pixels per mm on the sensor.

        Only valid when the output picture shows the WHOLE sensor width - true for the
        2304x1296 sensor mode Stage 1 chose, scaled to 1280x720. The pixels are square, so
        fx = fy.
        """
        f = focal_mm * width / sensor_width_mm
        return cls(fx=f, fy=f, cx=width / 2, cy=height / 2)

    @property
    def matrix(self) -> np.ndarray:
        """The 3x3 camera matrix in the layout OpenCV expects."""
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class HeadPose:
    """Where the head points, and where it is, in camera terms."""

    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    distance_cm: float  # camera to the face model's origin (about the middle of the head)
    error_px: float  # mean distance between the measured points and the fitted face's points
    rvec: np.ndarray  # rotation as OpenCV's 3-number "Rodrigues" vector (for drawing)
    tvec: np.ndarray  # position of the face model's origin, in cm, camera coordinates


def angles_from_rotation(rotation: np.ndarray) -> tuple[float, float, float]:
    """(yaw, pitch, roll) in degrees from a 3x3 rotation matrix (face -> camera).

    Instead of a textbook Euler-angle formula, we ask two plain questions:
    where does the nose point (the face's "forward"), and where does the line from the
    driver's right ear to the left ear point (the face's "sideways")?
    """
    forward = -rotation[:, 2]  # out of the face: (0, 0, -1) in face coordinates
    sideways = rotation[:, 0]  # towards the driver's left: (1, 0, 0) in face coordinates
    # Looking straight at the camera, forward = (0, 0, -1): x = 0, y = 0, z = -1.
    yaw = math.atan2(forward[0], -forward[2])
    pitch = math.atan2(forward[1], math.hypot(forward[0], forward[2]))
    roll = math.atan2(sideways[1], sideways[0])
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def estimate_head_pose(
    points_xy: np.ndarray, intrinsics: CameraIntrinsics, indices: tuple[int, ...] = RIGID_POINTS
) -> HeadPose | None:
    """Fit the 3D average face to the 2D landmarks. None if OpenCV finds no solution."""
    object_points = model_points(indices)
    image_points = np.ascontiguousarray(points_xy[list(indices), :2], dtype=np.float64)
    # SQPnP finds the best fit directly, with no starting guess and no hidden state, so every
    # frame is solved on its own. No lens distortion is given (None): see the guide, Part 6.
    found, rvec, tvec = cv2.solvePnP(
        object_points, image_points, intrinsics.matrix, None, flags=cv2.SOLVEPNP_SQPNP
    )
    if not found or tvec[2, 0] <= 0:  # a face behind the camera is not a solution
        return None
    projected, _ = cv2.projectPoints(object_points, rvec, tvec, intrinsics.matrix, None)
    error = float(np.mean(np.linalg.norm(projected.reshape(-1, 2) - image_points, axis=1)))
    rotation, _ = cv2.Rodrigues(rvec)
    yaw, pitch, roll = angles_from_rotation(rotation)
    distance = float(np.linalg.norm(tvec))
    return HeadPose(yaw, pitch, roll, distance, error, rvec.reshape(3), tvec.reshape(3))


def project_model(
    pose: HeadPose, points_cm: np.ndarray, intrinsics: CameraIntrinsics
) -> np.ndarray:
    """Where 3D points fixed to the head appear in the picture: (N, 3) cm -> (N, 2) pixels."""
    projected, _ = cv2.projectPoints(
        np.asarray(points_cm, dtype=np.float64), pose.rvec, pose.tvec, intrinsics.matrix, None
    )
    return projected.reshape(-1, 2)
