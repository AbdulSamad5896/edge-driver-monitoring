"""Tests that need the REAL Hailo-8 and the two downloaded models. Skipped everywhere else.

Run only the hardware tests:   pytest -m hardware
"""

import importlib.util
import time
from pathlib import Path

import numpy as np
import pytest

from dms.face_detection import FaceDetector
from dms.face_landmarks import split_landmark_outputs
from dms.hailo_runtime import HailoDevice

MODELS = Path(__file__).parent.parent / "models"  # the project's models folder
DETECTOR = MODELS / "scrfd_10g.hef"
LANDMARKS = MODELS / "face_landmarks_lite.hef"


def hailo_ready() -> bool:
    """hailo_platform installed, the chip visible to Linux, and both models downloaded."""
    return (
        importlib.util.find_spec("hailo_platform") is not None
        and Path("/dev/hailo0").exists()
        and DETECTOR.is_file()
        and LANDMARKS.is_file()
    )


pytestmark = [
    pytest.mark.hardware,
    pytest.mark.skipif(not hailo_ready(), reason="no Hailo-8, or models not downloaded"),
]


def test_scrfd_runs_on_the_chip_and_is_fast():
    with HailoDevice() as device:
        model = device.load(DETECTOR)
        assert model.input_shape == (640, 640, 3)
        assert len(model.output_shapes) == 9
        detector = FaceDetector(model)
        black = np.zeros((720, 1280, 3), dtype=np.uint8)
        assert detector.detect(black) == []  # no face in a black picture
        start = time.perf_counter()
        for _ in range(20):
            model.infer(np.zeros((640, 640, 3), dtype=np.uint8))
        mean_ms = (time.perf_counter() - start) / 20 * 1000
    assert mean_ms < 20, f"SCRFD took {mean_ms:.1f} ms per image on the Hailo-8"


def test_landmark_model_runs_on_the_chip():
    with HailoDevice() as device:
        model = device.load(LANDMARKS)
        assert model.input_shape == (192, 192, 3)
        points, presence = split_landmark_outputs(model.infer(np.zeros((192, 192, 3), np.uint8)))
    assert points.shape == (468, 3)
    assert 0.0 <= presence <= 1.0  # the HEF ends in a sigmoid: a probability
