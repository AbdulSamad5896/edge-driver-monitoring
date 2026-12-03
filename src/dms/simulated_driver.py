"""A pretend landmark model that acts out a scripted drive (Stage 3).

Stage 2's SimulatedLandmarkModel always returns the same face. To try Stage 3 without a
camera, the face must DO things: blink, fall asleep, yawn, look away. ScriptedDriverModel
plays a one-minute script, frame by frame, and draws the 27 points Stage 3 uses from the 3D
average face (face_model.py) - turned, with eyelids and lips moved - on top of Stage 2's
simulated mesh. Everything after the model (EAR, head pose, trackers) runs for real.

One minute of script, repeated:

    0 - 30 s  alert: a short blink (0.15 s) every 4 s     12.0 s  eyes closed 1.6 s
                                                          20.0 s  a 4 s yawn
                                                          27.0 s  looks to the side for 4 s
    30 - 60 s tired: a slow blink (0.4 s) every 2.5 s     34.0 s  looks down 2.8 s, twice,
                                                                  then to the other side 2.8 s
                                                          48.0 s  eyes closed 3.5 s
                                                          53.0 s  face hidden for 2.5 s
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from dms.face_model import FACE_MODEL_CM
from dms.inference import InferenceModel
from dms.simulated_models import simulated_mesh

EYELIDS = {  # eye: (upper and lower lid points) - corners stay where they are
    "right": (160, 158, 153, 144),
    "left": (385, 387, 373, 380),
}
LOWER_LIP = (87, 14, 317)
PIXELS_PER_CM = 6.5  # size of the drawn face in the 192x192 crop
CROP_CENTRE = (96.0, 100.0)


@dataclass(frozen=True)
class ScriptPose:
    """What the simulated driver does at one moment."""

    eye_open: float = 1.0  # 1 = normally open, 0.2 = closed (lashes keep EAR above 0)
    mouth_open: float = 0.0  # 0 = relaxed, 1 = wide yawn
    yaw_deg: float = 0.0  # + = turned to the image right (driver's left)
    pitch_deg: float = 0.0  # + = looking down
    present: bool = True  # False = the landmark model sees no face (hand, scarf, ...)


def _window(t: float, start: float, end: float, ramp: float = 0.0) -> float:
    """0 outside [start, end], 1 inside, with straight ramps of `ramp` seconds at both ends."""
    if t <= start or t >= end:
        return 0.0
    if ramp <= 0:
        return 1.0
    return min(1.0, (t - start) / ramp, (end - t) / ramp)


def default_script(t: float) -> ScriptPose:
    """The one-minute drive described at the top of this file."""
    t = t % 60.0
    period, length = (4.0, 0.15) if t < 30 else (2.5, 0.4)
    blink = (t - 2.0) % period < length and t >= 2.0
    closed = blink or 12.0 <= t < 13.6 or 48.0 <= t < 51.5
    yaw = 45.0 * _window(t, 27.0, 31.0, 0.3) - 50.0 * _window(t, 43.0, 45.8, 0.3)
    # 38 degrees: well past the down limit (28 since 0.7.7, when it was 20 the script said 30)
    pitch = 38.0 * (_window(t, 34.0, 36.8, 0.3) + _window(t, 38.5, 41.3, 0.3))
    return ScriptPose(
        eye_open=0.2 if closed else 1.0,
        mouth_open=_window(t, 20.0, 24.0, 0.8),
        yaw_deg=yaw,
        pitch_deg=pitch,
        present=not 53.0 <= t < 55.5,
    )


def rotation(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """The 3x3 rotation that turns the face by yaw, then nods it by pitch (head_pose.py's signs)."""
    a, b = math.radians(-yaw_deg), math.radians(pitch_deg)
    turn = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    nod = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    return turn @ nod


def render_face(pose: ScriptPose, crop_size: int = 192) -> np.ndarray:
    """468 (x, y, z) points in crop pixels: Stage 2's mesh with the 27 model points drawn in."""
    points = {i: np.array(p, dtype=np.float64) for i, p in FACE_MODEL_CM.items()}
    for lids in EYELIDS.values():
        middle = np.mean([points[i][1] for i in lids])
        for i in lids:  # move each lid towards the middle line of the eye
            points[i][1] = middle + (points[i][1] - middle) * pose.eye_open
    for i in LOWER_LIP:
        points[i][1] += 3.0 * pose.mouth_open  # the jaw drops up to 3 cm
    turn = rotation(pose.yaw_deg, pose.pitch_deg)
    mesh = simulated_mesh(crop_size)
    scale = PIXELS_PER_CM * crop_size / 192
    centre_x, centre_y = (c * crop_size / 192 for c in CROP_CENTRE)
    for i, p in points.items():
        x, y, z = turn @ p
        # Orthographic drawing: x and y are kept, depth does not make anything smaller.
        # Simple, and close enough for a face that fills a 192x192 crop.
        mesh[i] = (centre_x + scale * x, centre_y + scale * y, scale * z)
    return mesh


class ScriptedDriverModel(InferenceModel):
    """Pretends to be face_landmarks_lite, acting out `script` at `fps` frames per second."""

    def __init__(
        self,
        script: Callable[[float], ScriptPose] = default_script,
        fps: float = 30.0,
        crop_size: int = 192,
    ) -> None:
        super().__init__("scripted face_landmarks_lite", (crop_size, crop_size, 3))
        self.script = script
        self.fps = fps
        self.calls = 0

    def _run(self, image: np.ndarray) -> dict[str, np.ndarray]:
        pose = self.script(self.calls / self.fps)  # time from the frame count, not the clock
        self.calls += 1
        mesh = render_face(pose, self.input_shape[0])
        return {
            "simulated/landmarks": mesh.reshape(1, 1, -1).astype(np.float32),
            "simulated/presence": np.array([[[0.98 if pose.present else 0.05]]], np.float32),
        }
