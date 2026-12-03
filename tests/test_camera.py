"""Automated tests for dms.camera. None of them needs camera hardware."""

import sys
import types
from itertools import pairwise

import numpy as np
import pytest

from dms.camera import (
    CameraError,
    CameraSettings,
    FakeCamera,
    PiCamera,
    build_picamera2_options,
)
from dms.metrics import DropCounter

# --- CameraSettings ----------------------------------------------------------------------


def test_default_settings():
    settings = CameraSettings()
    assert (settings.width, settings.height, settings.fps) == (1280, 720, 30.0)
    assert settings.frame_interval_ns == 33_333_333
    assert settings.frame_duration_us == 33_333


@pytest.mark.parametrize(
    "bad",
    [
        {"width": 1279},  # odd width
        {"height": 0},  # not positive
        {"fps": 0},  # too slow
        {"fps": 500},  # too fast
        {"lens_position": -1},  # focus behind infinity
    ],
)
def test_impossible_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        CameraSettings(**bad)


def test_picamera2_options():
    options = build_picamera2_options(CameraSettings())
    assert options["main"] == {"size": (1280, 720), "format": "RGB888"}
    assert options["controls"] == {"FrameDurationLimits": (33_333, 33_333)}
    assert options["sensor"] == {"output_size": (2304, 1296), "bit_depth": 10}


def test_picamera2_options_without_sensor_mode():
    options = build_picamera2_options(CameraSettings(sensor_size=None))
    assert "sensor" not in options


def test_picamera2_options_with_manual_focus():
    options = build_picamera2_options(CameraSettings(lens_position=1.5))
    assert options["controls"]["AfMode"] == 0  # Manual
    assert options["controls"]["LensPosition"] == 1.5


# --- FakeCamera ----------------------------------------------------------------------------


def make_fake_camera(fake_clock, **settings):
    return FakeCamera(CameraSettings(**settings), fake_clock.monotonic_ns, fake_clock.sleep)


def test_read_before_start_is_an_error(fake_clock):
    with pytest.raises(CameraError):
        make_fake_camera(fake_clock).read()


def test_fake_frames_have_the_right_shape_and_numbers(fake_clock):
    with make_fake_camera(fake_clock, width=640, height=480) as camera:
        frames = [camera.read() for _ in range(3)]
    assert frames[0].image.shape == (480, 640, 3)
    assert frames[0].image.dtype == np.uint8
    assert [frame.index for frame in frames] == [0, 1, 2]


def test_fake_camera_keeps_a_steady_rhythm(fake_clock):
    with make_fake_camera(fake_clock) as camera:
        times = [camera.read().timestamp_ns for _ in range(10)]
    gaps = {later - earlier for earlier, later in pairwise(times)}
    assert gaps == {CameraSettings().frame_interval_ns}


def test_slow_reader_loses_frames(fake_clock):
    camera = make_fake_camera(fake_clock)
    interval = camera.settings.frame_interval_ns
    counter = DropCounter()
    with camera:
        counter.update(camera.read().timestamp_ns, interval)
        fake_clock.sleep(0.1)  # "work" for 100 ms = 3 frame times at 30 fps
        counter.update(camera.read().timestamp_ns, interval)
    assert counter.total_dropped == 2


def test_with_block_stops_the_camera_even_after_an_error(fake_clock):
    camera = make_fake_camera(fake_clock)
    with pytest.raises(RuntimeError, match="something went wrong"):
        with camera:
            assert camera.is_running
            raise RuntimeError("something went wrong")
    assert not camera.is_running


# --- PiCamera, with a fake picamera2 library -------------------------------------------------
# A "test double" stands in for the real library and records what our code did with it.


class FakeRequest:
    def __init__(self, library, timestamp_ns):
        self.library = library
        self.timestamp_ns = timestamp_ns

    def make_array(self, name):
        assert name == "main"
        width, height = self.library.config["main"]["size"]
        return np.zeros((height, width, 3), dtype=np.uint8)

    def get_metadata(self):
        return {"SensorTimestamp": self.timestamp_ns, "ExposureTime": 10_000}

    def release(self):
        self.library.released += 1


class FakePicamera2:
    cameras = [{"Model": "imx708_wide_noir", "Num": 0}]
    fail_on_start = False

    def __init__(self, camera_num):
        self.config = None
        self.released = 0
        self.captured = 0
        self.closed = False
        FakePicamera2.last = self

    @staticmethod
    def global_camera_info():
        return FakePicamera2.cameras

    def create_video_configuration(self, **options):
        return dict(options)

    def configure(self, config):
        self.config = config

    def start(self):
        if FakePicamera2.fail_on_start:
            raise RuntimeError("Device or resource busy")

    def camera_configuration(self):
        return {**self.config, "sensor": {"output_size": (2304, 1296), "bit_depth": 10}}

    def capture_request(self, wait=None):
        assert wait == PiCamera.READ_TIMEOUT_S
        self.captured += 1
        return FakeRequest(self, self.captured * 33_333_333)

    def stop(self):
        pass

    def close(self):
        self.closed = True


@pytest.fixture
def fake_picamera2(monkeypatch):
    """Install the fake library under the name 'picamera2' for one test only."""
    module = types.ModuleType("picamera2")
    module.Picamera2 = FakePicamera2
    monkeypatch.setitem(sys.modules, "picamera2", module)
    monkeypatch.setattr(FakePicamera2, "cameras", [{"Model": "imx708_wide_noir", "Num": 0}])
    monkeypatch.setattr(FakePicamera2, "fail_on_start", False)
    return FakePicamera2


def test_picamera_reads_frames_and_releases_every_request(fake_picamera2):
    camera = PiCamera(CameraSettings())
    with camera:
        frames = [camera.read() for _ in range(3)]
        library = fake_picamera2.last
        assert "imx708_wide_noir" in camera.describe()
        assert "2304x1296 10-bit" in camera.describe()
    assert frames[2].image.shape == (720, 1280, 3)
    assert frames[1].timestamp_ns - frames[0].timestamp_ns == 33_333_333
    assert library.released == 3  # every buffer went back to the camera
    assert library.closed


def test_picamera_reports_a_missing_camera(fake_picamera2):
    fake_picamera2.cameras = []
    with pytest.raises(CameraError, match="no camera detected"):
        PiCamera(CameraSettings()).start()


def test_picamera_cleans_up_when_start_fails(fake_picamera2):
    fake_picamera2.fail_on_start = True
    camera = PiCamera(CameraSettings())
    with pytest.raises(CameraError, match="another program"):
        camera.start()
    assert fake_picamera2.last.closed
    assert not camera.is_running


def test_picamera_without_the_library(monkeypatch):
    monkeypatch.setitem(sys.modules, "picamera2", None)  # makes `import picamera2` fail
    with pytest.raises(CameraError, match="python3-picamera2"):
        PiCamera(CameraSettings()).start()
