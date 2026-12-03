"""Automated tests for dms.face_landmarks (crop geometry and decoding). No Hailo chip needed."""

import math

import numpy as np
import pytest

from dms.face_detection import FaceDetection
from dms.face_landmarks import (
    LEFT_EYE,
    RIGHT_EYE,
    FaceROI,
    LandmarkEstimator,
    crop_face,
    crop_matrix,
    project_points,
    roi_from_detection,
    split_landmark_outputs,
)
from dms.inference import ModelError
from dms.simulated_models import SimulatedLandmarkModel, keypoints_for_box


def make_face(box=(500, 200, 700, 460), tilt_degrees=0.0):
    """A detection whose eyes are tilted by tilt_degrees around the box centre."""
    keypoints = keypoints_for_box(box)
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    a = math.radians(tilt_degrees)
    rotation = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    keypoints = (keypoints - [cx, cy]) @ rotation.T + [cx, cy]
    return FaceDetection(box, 0.9, keypoints)


# --- where to crop ----------------------------------------------------------------------------


def test_roi_of_a_level_face():
    roi = roi_from_detection(make_face())
    assert roi.center == (600, 330)
    assert roi.size == pytest.approx(260 * 1.5)  # longer side (height 260) x 1.5
    assert roi.angle == pytest.approx(0.0)


def test_roi_follows_a_tilted_head():
    roi = roi_from_detection(make_face(tilt_degrees=20))
    assert math.degrees(roi.angle) == pytest.approx(20.0)


def test_crop_matrix_maps_the_crop_centre_and_corner():
    roi = FaceROI(center=(640, 360), size=300, angle=math.radians(90))
    matrix = crop_matrix(roi, 192)
    corners = project_points(np.array([[96.0, 96.0], [0.0, 0.0]]), matrix)
    assert corners[0] == pytest.approx([640, 360])  # crop centre -> ROI centre
    # top-left of the crop: 150 px left and 150 px up from the centre, turned by 90 degrees
    assert corners[1] == pytest.approx([640 + 150, 360 - 150])


@pytest.mark.parametrize("angle_degrees", [0, 30, -45])
def test_crop_matrix_only_zooms_and_turns(angle_degrees):
    """No stretching, no mirroring: the 2x2 part is k times a rotation matrix."""
    roi = FaceROI(center=(640, 360), size=300, angle=math.radians(angle_degrees))
    part = crop_matrix(roi, 192)[:, :2]
    k = 300 / 192
    assert part @ part.T == pytest.approx(k * k * np.eye(2))  # lengths and right angles kept
    assert np.linalg.det(part) > 0  # positive: turned, not mirrored


@pytest.mark.parametrize("angle_degrees", [0, 30, -45])
def test_a_dot_survives_the_round_trip(angle_degrees):
    """Crop with OpenCV, find the dot in the crop, map it back: it must land where it was."""
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    dot_x, dot_y = 690, 330
    frame[dot_y - 1 : dot_y + 2, dot_x - 1 : dot_x + 2] = 255  # a 3x3 white dot
    matrix = crop_matrix(FaceROI((640, 360), 300, math.radians(angle_degrees)), 192)
    crop = crop_face(frame, matrix, 192)
    v, u = np.unravel_index(np.argmax(crop[:, :, 0]), crop.shape[:2])  # row, column
    back = project_points(np.array([[u, v]], dtype=float), matrix)[0]
    assert back == pytest.approx([dot_x, dot_y], abs=2.5)  # 1 crop pixel = 1.6 frame pixels


# --- decoding ---------------------------------------------------------------------------------


def test_split_landmark_outputs_by_size():
    outputs = {"a": np.arange(1404, dtype=np.float32).reshape(1, 1, 1404), "b": np.array([[0.7]])}
    points, presence = split_landmark_outputs(outputs)
    assert points.shape == (468, 3)
    assert points[1].tolist() == [3, 4, 5]
    assert presence == pytest.approx(0.7)


def test_split_rejects_outputs_of_another_model():
    with pytest.raises(ModelError, match="face_landmarks_lite"):
        split_landmark_outputs({"a": np.zeros((80, 80, 2))})


def test_estimator_puts_points_on_the_face():
    face = make_face()
    estimator = LandmarkEstimator(SimulatedLandmarkModel())
    landmarks = estimator.estimate(np.zeros((720, 1280, 3), dtype=np.uint8), face)
    assert landmarks is not None
    assert landmarks.points.shape == (468, 3)
    assert landmarks.crop.shape == (192, 192, 3)
    x1, y1, x2, y2 = face.box
    inside = (
        (landmarks.points[:, 0] > x1 - 40)
        & (landmarks.points[:, 0] < x2 + 40)
        & (landmarks.points[:, 1] > y1 - 40)
        & (landmarks.points[:, 1] < y2 + 40)
    )
    assert inside.all()
    # the driver's right eye is on the LEFT of the image
    assert landmarks.points[list(RIGHT_EYE), 0].mean() < landmarks.points[list(LEFT_EYE), 0].mean()
    assert set(estimator.timings_ms) == {"prepare", "model", "decode"}


def test_estimator_turns_points_with_the_head():
    estimator = LandmarkEstimator(SimulatedLandmarkModel())
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    landmarks = estimator.estimate(frame, make_face(tilt_degrees=25))
    right = landmarks.points[list(RIGHT_EYE), :2].mean(axis=0)
    left = landmarks.points[list(LEFT_EYE), :2].mean(axis=0)
    eye_angle = math.degrees(math.atan2(left[1] - right[1], left[0] - right[0]))
    assert eye_angle == pytest.approx(25, abs=0.5)


def test_estimator_reports_no_face_when_presence_is_low():
    estimator = LandmarkEstimator(SimulatedLandmarkModel(presence=0.2))
    assert estimator.estimate(np.zeros((720, 1280, 3), dtype=np.uint8), make_face()) is None
