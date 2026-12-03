"""Draw the driver's state onto a frame, for snapshots and debugging (Stages 3 and 4).

Stage 2's drawing (boxes, keypoints, landmarks) plus: an arrow from the nose in the
direction the head points, a text panel with the numbers and the active conditions, and
(Stage 4) the object boxes with the two zones that decide whose objects they are.
Colours are Blue-Green-Red, as everywhere in OpenCV.
"""

from __future__ import annotations

import cv2
import numpy as np

from dms.behaviours import BehaviourState, EvidenceState
from dms.drawing import draw_face_result
from dms.driver_state import DriverState
from dms.face_model import FACE_MODEL_CM
from dms.face_pipeline import FaceResult
from dms.head_pose import CameraIntrinsics, project_model

WHITE = (255, 255, 255)
GREEN = (0, 220, 0)
RED = (0, 0, 255)
ORANGE = (0, 140, 255)
YELLOW = (0, 220, 255)
BLUE = (255, 120, 0)
GREY = (160, 160, 160)
FONT = cv2.FONT_HERSHEY_SIMPLEX
ARROW_CM = 10.0  # length of the head-direction arrow, in cm in front of the nose
PANEL_WIDTH = 560


def _signed(value: float | None, digits: int = 0) -> str:
    return "--" if value is None else f"{value:+.{digits}f}"


def state_lines(state: DriverState) -> list[str]:
    """The numbers of the text panel, one string per line (tested without any picture)."""
    e, y, a, b = state.eyes, state.yawn, state.attention, state.behaviour
    if not e.measurable:
        eyes = "--"
    else:
        eyes = "CLOSED" if e.closed else "open"
    ear = "--" if e.ear is None else f"{e.ear:.2f}"
    perclos = "--" if e.perclos is None else f"{100 * e.perclos:.1f} %"
    mar = "--" if y.mar is None else f"{y.mar:.2f}"
    distance = "--" if a.pose is None else f"{a.pose.distance_cm:.0f} cm"
    lines = [
        f"t {state.t:6.1f} s",
        f"EAR {ear} (closed < {e.close_below:.2f})  eyes {eyes}",
        f"PERCLOS {perclos}  blinks {e.blinks_per_min:.0f}/min",
        f"MAR {mar}  yawns {y.yawns}",
        f"yaw {_signed(a.yaw_deg)}  pitch {_signed(a.pitch_deg)}  roll {_signed(a.roll_deg)}",
        f"distance {distance}" + ("" if a.calibrated else "  (calibrating)"),
        f"phone {_share(b.phone)}  cig {_share(b.cigarette)}  belt missing {_share(b.no_seatbelt)}",
    ]
    return lines


def _share(evidence: EvidenceState) -> str:
    """A behaviour's share of its window as text: n/a = the model cannot see this kind."""
    if not evidence.available:
        return "n/a"
    return "--" if evidence.fraction is None else f"{100 * evidence.fraction:.0f} %"


def draw_driver_state(
    frame_bgr: np.ndarray,
    result: FaceResult,
    state: DriverState,
    intrinsics: CameraIntrinsics,
) -> np.ndarray:
    """A copy of the frame with Stage 2's drawing, the head arrow, objects and the panel."""
    image = draw_face_result(frame_bgr, result)  # already a copy
    draw_objects(image, state.behaviour)
    pose = state.attention.pose
    if pose is not None:
        nose = np.array(FACE_MODEL_CM[1])
        tip = nose + (0.0, 0.0, -ARROW_CM)  # straight out of the face (face coordinates)
        start, end = project_model(pose, np.array([nose, tip]), intrinsics)
        cv2.arrowedLine(image, _pixel(start), _pixel(end), ORANGE, 3, tipLength=0.2)

    lines = state_lines(state)
    conditions = sorted(state.conditions)
    lines.append("  ".join(conditions) if conditions else "OK")
    height = 24 * len(lines) + 12
    panel = image[0:height, 0:PANEL_WIDTH]
    panel[:] = (panel * 0.35).astype(np.uint8)  # darken the corner so the text is readable
    for row, text in enumerate(lines):
        last = row == len(lines) - 1
        color = (RED if conditions else GREEN) if last else WHITE
        cv2.putText(image, text, (10, 26 + 24 * row), FONT, 0.6, color, 2 if last else 1)
    return image


def draw_objects(image: np.ndarray, behaviour: BehaviourState) -> None:
    """The two zones as thin lines, and every object: thick red if it counts for the driver.

    Phones and cigarettes count inside the driver zone (yellow), seatbelts inside the torso
    zone (blue). Everything else is drawn thin and grey, so a snapshot shows at a glance why
    an object was or was not attributed to the driver.
    """
    zones = ((behaviour.driver_zone, "driver zone", YELLOW), (behaviour.torso_zone, "torso", BLUE))
    for zone, name, color in zones:
        if zone is not None:
            cv2.rectangle(image, _pixel(zone[:2]), _pixel(zone[2:]), color, 1)
            cv2.putText(image, name, _pixel((zone[0] + 4, zone[3] - 6)), FONT, 0.45, color, 1)
    for detection in behaviour.objects:
        counts = detection in behaviour.counted
        color, thick = (RED, 3) if counts else (GREY, 1)
        x1, y1, x2, y2 = detection.box
        cv2.rectangle(image, _pixel((x1, y1)), _pixel((x2, y2)), color, thick)
        label = f"{detection.label} {detection.score:.2f}"
        cv2.putText(image, label, _pixel((x1, y1 - 6)), FONT, 0.5, color, 2 if counts else 1)


def _pixel(point: np.ndarray) -> tuple[int, int]:
    return round(float(point[0])), round(float(point[1]))
