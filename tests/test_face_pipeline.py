"""Automated tests for dms.face_pipeline and dms.drawing, with the simulated models."""

import numpy as np
import pytest

from dms.drawing import draw_face_result, draw_landmark_crop
from dms.face_detection import FaceDetection, FaceDetector
from dms.face_landmarks import LandmarkEstimator
from dms.face_pipeline import FaceAnalyzer, open_face_analyzer
from dms.simulated_models import SimulatedDetectorModel, SimulatedLandmarkModel

FRAME = np.zeros((720, 1280, 3), dtype=np.uint8)


def face(box, score=0.9):
    return FaceDetection(box, score, np.zeros((5, 2)))


def test_the_driver_is_the_face_in_the_drivers_seat_not_the_largest():
    """Drive 10: the lens stretched the passenger's face at the left edge - bigger than
    the driver's. The driver lock (driver_lock.py) picks the face in the driver's seat."""
    passenger = face((105, 120, 258, 310), score=0.95)  # left of the picture, larger
    driver = face((750, 165, 882, 343), score=0.89)  # right of the picture
    analyzer = FaceAnalyzer(
        FaceDetector(SimulatedDetectorModel()), LandmarkEstimator(SimulatedLandmarkModel())
    )
    pick = analyzer.lock.pick([passenger, driver], 1280, 720, now=0.0)
    assert pick.driver is driver and pick.faces == 2


def test_analyzer_finds_the_driver_and_landmarks():
    with open_face_analyzer(simulated=True) as analyzer:
        result = analyzer.analyze(FRAME)
    assert len(result.faces) == 1
    assert result.driver is result.faces[0]
    assert result.pick == "seat" and result.faces_seen == 1
    assert result.frame_size == (1280, 720)
    assert result.landmarks is not None and result.landmarks.points.shape == (468, 3)
    steps = ("prepare", "model", "decode")
    expected = {f"{part}.{step}" for part in ("detect", "landmarks") for step in steps}
    assert set(result.timings_ms) == expected | {"total"}


def test_no_face_means_no_landmarks():
    analyzer = FaceAnalyzer(
        FaceDetector(SimulatedDetectorModel(score=0.1)),  # below the 0.5 threshold
        LandmarkEstimator(SimulatedLandmarkModel()),
    )
    result = analyzer.analyze(FRAME)
    assert result.faces == [] and result.driver is None and result.landmarks is None
    assert not any(step.startswith("landmarks.") for step in result.timings_ms)


def test_total_time_uses_the_injected_clock():
    ticks = iter([10.0, 10.025])  # the analyzer reads the clock twice: 25 ms apart
    analyzer = FaceAnalyzer(
        FaceDetector(SimulatedDetectorModel()),
        LandmarkEstimator(SimulatedLandmarkModel()),
        clock=lambda: next(ticks),
    )
    assert analyzer.analyze(FRAME).timings_ms["total"] == pytest.approx(25.0)


def test_drawing_marks_the_face_but_leaves_the_frame_alone():
    with open_face_analyzer(simulated=True) as analyzer:
        result = analyzer.analyze(FRAME)
    drawn = draw_face_result(FRAME, result)
    assert drawn.shape == FRAME.shape
    assert drawn.any()  # something was drawn
    assert not FRAME.any()  # ...but not on the original
    crop = draw_landmark_crop(result.landmarks)
    assert crop.shape == (384, 384, 3)
