"""Automated tests for dms.head_pose: camera model, PnP round trips, and what the signs MEAN."""

import cv2
import numpy as np
import pytest
from face_samples import INTRINSICS, photographed_face, rotation_vector

from dms.face_model import FACE_MODEL_CM, RIGID_POINTS
from dms.head_pose import CameraIntrinsics, angles_from_rotation, estimate_head_pose


def test_focal_length_from_the_lens_data():
    camera = CameraIntrinsics.from_lens(1280, 720)
    # 2.75 mm lens, 6.45 mm wide sensor shown on 1280 pixels: 2.75 * 1280 / 6.45
    assert camera.fx == pytest.approx(545.74, abs=0.01)
    assert camera.fx == camera.fy
    assert (camera.cx, camera.cy) == (640, 360)


def test_a_face_looking_into_the_camera_has_no_rotation():
    pose = estimate_head_pose(photographed_face(), INTRINSICS)
    assert pose is not None
    assert (pose.yaw_deg, pose.pitch_deg, pose.roll_deg) == pytest.approx((0, 0, 0), abs=0.01)
    assert pose.error_px < 0.01


@pytest.mark.parametrize(
    "yaw, pitch, roll",
    [(30, 0, 0), (-45, 0, 0), (0, 25, 0), (0, -20, 0), (0, 0, 15), (20, 15, -10), (-35, -10, 5)],
)
def test_round_trip_finds_the_pose_it_was_given(yaw, pitch, roll):
    pose = estimate_head_pose(photographed_face(yaw, pitch, roll), INTRINSICS)
    rotation, _ = cv2.Rodrigues(rotation_vector(yaw, pitch, roll))
    assert (pose.yaw_deg, pose.pitch_deg, pose.roll_deg) == pytest.approx(
        angles_from_rotation(rotation), abs=0.05
    )
    assert pose.yaw_deg == pytest.approx(yaw, abs=0.05)  # yaw and pitch are exact here
    assert pose.pitch_deg == pytest.approx(pitch, abs=0.05)


def test_distance_is_measured_in_cm():
    pose = estimate_head_pose(photographed_face(position_cm=(5, -3, 80)), INTRINSICS)
    assert pose.distance_cm == pytest.approx(np.linalg.norm([5, -3, 80]), abs=0.1)


# --- what the signs mean: checked against the picture, not against our own formula ---------


def nose_offset(points):
    """Where the nose tip is, relative to the middle of the four eye corners (pixels)."""
    eyes = points[[33, 133, 362, 263]].mean(axis=0)
    return points[1] - eyes


def test_positive_yaw_means_the_nose_points_to_the_image_right():
    points = photographed_face(yaw_deg=30)
    assert nose_offset(points)[0] > 5  # the nose moved right in the picture
    assert estimate_head_pose(points, INTRINSICS).yaw_deg > 25


def test_positive_pitch_means_looking_down():
    level, down = photographed_face(), photographed_face(pitch_deg=25)
    assert nose_offset(down)[1] > nose_offset(level)[1] + 5  # nose lower, closer to the mouth
    assert estimate_head_pose(down, INTRINSICS).pitch_deg > 20


def test_positive_roll_is_clockwise_on_screen_like_the_stage2_crop_angle():
    points = photographed_face(roll_deg=20)
    right_eye, left_eye = points[33], points[263]  # image-left and image-right eye corners
    eye_line = np.degrees(np.arctan2(*(left_eye - right_eye)[::-1]))
    assert eye_line == pytest.approx(20, abs=0.5)  # Stage 2 measures the same angle this way
    assert estimate_head_pose(points, INTRINSICS).roll_deg == pytest.approx(eye_line, abs=0.5)


def test_noisy_landmarks_still_give_a_close_answer():
    """Real landmarks wobble by a pixel or so; the answer may wobble too, but not much."""
    for seed in range(5):
        points = photographed_face(20, 10, 0, noise_px=1.0, seed=seed)
        pose = estimate_head_pose(points, INTRINSICS)
        assert pose.yaw_deg == pytest.approx(20, abs=4)
        assert pose.pitch_deg == pytest.approx(10, abs=4)
        assert pose.error_px < 2


def test_a_wrong_focal_length_shows_up_as_a_wrong_distance():
    """The sanity check of Step 13: with half the focal length, the face seems twice as close."""
    half = CameraIntrinsics(INTRINSICS.fx / 2, INTRINSICS.fy / 2, 640, 360)
    pose = estimate_head_pose(photographed_face(position_cm=(0, 0, 70)), half)
    # The face surface comes out at half its real distance; the model's origin sits about
    # 5 cm behind the face, so the reported distance is a little more than half of 70.
    assert pose.distance_cm == pytest.approx(35, abs=3)


def test_the_model_uses_only_rigid_points():
    moving = {13, 14, 82, 87, 312, 317, 144, 153, 158, 160, 373, 380, 385, 387}
    assert not moving & set(RIGID_POINTS)
    assert set(RIGID_POINTS) <= set(FACE_MODEL_CM)
