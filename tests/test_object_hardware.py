"""Stage 4 tests that need the REAL Hailo-8 and an object model. Skipped everywhere else.

Run only the hardware tests:   pytest -m hardware
"""

import importlib.util
import time
from pathlib import Path

import numpy as np
import pytest

from dms.hailo_runtime import HailoDevice
from dms.object_detection import ObjectDetector, find_nms_output, nms_layout
from dms.object_labels import COCO_LABELS, DMS_LABELS

MODELS = Path(__file__).parent.parent / "models"  # the project's models folder


def ready(model: Path) -> bool:
    """hailo_platform installed, the chip visible to Linux, and this model downloaded."""
    return (
        importlib.util.find_spec("hailo_platform") is not None
        and Path("/dev/hailo0").exists()
        and model.is_file()
    )


pytestmark = pytest.mark.hardware


@pytest.mark.parametrize(
    ("file_name", "labels"),
    [("yolov8s.hef", COCO_LABELS), ("dms_objects.hef", DMS_LABELS)],
)
def test_object_model_on_the_chip(file_name, labels):
    path = MODELS / file_name
    if not ready(path):
        pytest.skip(f"no Hailo-8, or models/{file_name} not there yet")
    with HailoDevice() as device:
        model = device.load(path)
        assert model.input_shape == (640, 640, 3)
        flat = find_nms_output(model.infer(np.zeros((640, 640, 3), dtype=np.uint8)))
        assert nms_layout(flat.size, len(labels)) == 100  # Hailo's yolov8 NMS: 100 per class
        detector = ObjectDetector(model, labels)
        grey = np.full((720, 1280, 3), 114, dtype=np.uint8)
        assert detector.detect(grey).detections == ()  # nothing in a plain grey picture
        start = time.perf_counter()
        for _ in range(20):
            detector.detect(grey)
        mean_ms = (time.perf_counter() - start) / 20 * 1000
    assert mean_ms < 25, f"{file_name} took {mean_ms:.1f} ms per frame, letterbox included"
