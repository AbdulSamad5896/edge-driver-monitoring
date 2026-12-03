"""Automated tests for dms.face_metrics: Eye and Mouth Aspect Ratios."""

import math

import numpy as np
import pytest
from face_samples import landmarks_for

from dms.face_landmarks import RIGHT_EYE
from dms.face_metrics import eye_aspect_ratio, measure_face, mouth_aspect_ratio
from dms.simulated_driver import ScriptPose


def drawn_eye(width=30.0, height=9.0):
    """468 points with only RIGHT_EYE filled in: an eye `width` wide, lids `height` apart."""
    points = np.zeros((468, 2))
    p1, p2, p3, p4, p5, p6 = RIGHT_EYE
    points[p1], points[p4] = (0, 0), (width, 0)  # corners
    points[p2], points[p6] = (10, -height / 2), (10, height / 2)  # lids, one third along
    points[p3], points[p5] = (20, -height / 2), (20, height / 2)  # lids, two thirds along
    return points


def test_ear_by_hand():
    # (9 + 9) / (2 * 30) = 0.3
    assert eye_aspect_ratio(drawn_eye(), RIGHT_EYE) == pytest.approx(0.3)


def test_ear_ignores_size_position_and_tilt():
    points = drawn_eye()
    a = math.radians(25)
    turn = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    moved = points @ turn.T * 2.5 + (640, 360)  # turned 25 degrees, 2.5x bigger, shifted
    assert eye_aspect_ratio(moved, RIGHT_EYE) == pytest.approx(0.3)


def test_a_closing_eye_lowers_the_ear():
    values = [eye_aspect_ratio(drawn_eye(height=h), RIGHT_EYE) for h in (9, 6, 3, 0)]
    assert values == sorted(values, reverse=True)
    assert values[-1] == 0.0


def test_the_average_face_has_realistic_values():
    m = measure_face(landmarks_for(ScriptPose()))
    assert m.ear_right == pytest.approx(m.ear_left)  # the model face is symmetric
    assert 0.2 < m.ear < 0.3  # an open eye
    assert m.mar < 0.2  # a relaxed mouth


def test_closed_eyes_and_a_yawn():
    closed = measure_face(landmarks_for(ScriptPose(eye_open=0.2)))
    yawn = measure_face(landmarks_for(ScriptPose(mouth_open=1.0)))
    assert closed.ear < 0.06
    assert yawn.mar > 0.75


def test_mar_of_a_drawn_mouth():
    points = np.zeros((468, 2))
    points[78], points[308] = (0, 0), (40, 0)  # mouth 40 px wide
    for upper, lower, x in ((82, 87, 10), (13, 14, 20), (312, 317, 30)):
        points[upper], points[lower] = (x, -6), (x, 6)  # 12 px open
    assert mouth_aspect_ratio(points) == pytest.approx(12 / 40)
