"""Tests that need the REAL camera. They run on the Pi and are skipped everywhere else.

Run only these:      pytest -m hardware
Run all but these:   pytest -m "not hardware"
"""

from itertools import pairwise

import pytest

from dms.camera import CameraSettings, PiCamera


def camera_is_connected() -> bool:
    try:
        from picamera2 import Picamera2

        return len(Picamera2.global_camera_info()) > 0
    except Exception:  # library missing, or libcamera not working: either way, no camera
        return False


pytestmark = [
    pytest.mark.hardware,
    pytest.mark.skipif(not camera_is_connected(), reason="no Raspberry Pi camera connected"),
]


def test_real_camera_delivers_steady_frames():
    settings = CameraSettings()
    with PiCamera(settings) as camera:
        frames = [camera.read() for _ in range(30)]

    assert frames[0].image.shape == (settings.height, settings.width, 3)
    assert "SensorTimestamp" in frames[0].metadata
    # Ignore the first few frames while the camera settles, then check the rhythm:
    # every gap must be close to one frame interval (33.3 ms at 30 fps).
    gaps = [later.timestamp_ns - earlier.timestamp_ns for earlier, later in pairwise(frames[5:])]
    interval = settings.frame_interval_ns
    assert all(0.5 * interval < gap < 1.5 * interval for gap in gaps)
