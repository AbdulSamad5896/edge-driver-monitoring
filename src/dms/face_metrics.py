"""Turn 468 landmarks into two numbers: how open are the eyes, how open is the mouth (Stage 3).

Eye Aspect Ratio (EAR) - Soukupova and Cech, "Real-Time Eye Blink Detection using Facial
Landmarks", 2016. Six points around one eye:

          p2    p3
    p1                p4         EAR = (|p2 - p6| + |p3 - p5|) / (2 * |p1 - p4|)
          p6    p5

Two eyelid heights divided by twice the eye width. Open eye: about 0.25 to 0.35, closed:
near 0.1 (the lashes and the model's own limits keep it above 0). Because it is a RATIO of
distances, it does not change when the face is nearer, farther, or tilted sideways.

Mouth Aspect Ratio (MAR) is the same idea for the inner lips: the mean of three lip gaps
divided by the mouth width. Closed: about 0 to 0.15, talking: up to about 0.4, yawning:
0.6 and more.

Calibration update: the width of each eye in pixels is kept too. With the camera in the
middle of the car, the far eye is seen from the side - narrower, and its EAR less reliable.
`ear_for("wider")` uses the eye that looks wider, the one nearer the camera.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dms.face_landmarks import LEFT_EYE, RIGHT_EYE, FaceLandmarks

# Inner lips: the two corners, and three (upper, lower) pairs from left to right in the image.
MOUTH_CORNERS = (78, 308)
MOUTH_PAIRS = ((82, 87), (13, 14), (312, 317))


@dataclass(frozen=True)
class FaceMeasurements:
    """The face-shape numbers of one frame."""

    ear_right: float  # the DRIVER's right eye (image left)
    ear_left: float
    mar: float
    width_right: float = 0.0  # eye width in pixels, corner to corner (0 = not measured)
    width_left: float = 0.0

    @property
    def ear(self) -> float:
        """Both eyes together. People blink with both eyes, so the mean halves the noise."""
        return (self.ear_right + self.ear_left) / 2

    def ear_for(self, mode: str) -> float:
        """The EAR that eye_mode asks for: 'both', 'left', 'right' or 'wider'."""
        if mode == "left":
            return self.ear_left
        if mode == "right":
            return self.ear_right
        if mode == "wider":
            narrow, wide = sorted((self.width_left, self.width_right))
            if wide > 0 and narrow < WIDER_BY * wide:  # one eye clearly narrower: the other
                return self.ear_left if self.width_left > self.width_right else self.ear_right
        return self.ear  # "both", or two eyes of about the same width


WIDER_BY = 0.85  # "wider" picks one eye only if the other is less than 85 % of its width


def _distance(points_xy: np.ndarray, a: int, b: int) -> float:
    return float(np.linalg.norm(points_xy[a] - points_xy[b]))


def eye_aspect_ratio(points_xy: np.ndarray, eye: tuple[int, ...]) -> float:
    """EAR of one eye. `eye` lists the 6 point numbers in the order p1 ... p6."""
    p1, p2, p3, p4, p5, p6 = eye
    width = _distance(points_xy, p1, p4)
    height = _distance(points_xy, p2, p6) + _distance(points_xy, p3, p5)
    return height / (2 * width) if width > 1e-6 else 0.0


def mouth_aspect_ratio(points_xy: np.ndarray) -> float:
    """MAR: the mean inner-lip gap divided by the inner mouth width."""
    width = _distance(points_xy, *MOUTH_CORNERS)
    gaps = [_distance(points_xy, upper, lower) for upper, lower in MOUTH_PAIRS]
    return float(np.mean(gaps)) / width if width > 1e-6 else 0.0


def measure_face(landmarks: FaceLandmarks) -> FaceMeasurements:
    """EAR of both eyes and MAR, from the landmarks in frame pixels."""
    points_xy = landmarks.points[:, :2]
    return FaceMeasurements(
        ear_right=eye_aspect_ratio(points_xy, RIGHT_EYE),
        ear_left=eye_aspect_ratio(points_xy, LEFT_EYE),
        mar=mouth_aspect_ratio(points_xy),
        width_right=_distance(points_xy, RIGHT_EYE[0], RIGHT_EYE[3]),
        width_left=_distance(points_xy, LEFT_EYE[0], LEFT_EYE[3]),
    )
