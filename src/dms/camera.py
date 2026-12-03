"""Camera access for the DMS (Stage 1, manual focus added in Stage 2).

The rest of the program never talks to the camera library directly. It talks to a
FrameSource, which has only three jobs: start(), read() one Frame, stop().

Two kinds of FrameSource exist:

    PiCamera    - the real Raspberry Pi camera, through the picamera2 library
    FakeCamera  - a synthetic camera that draws a moving test pattern, for automated tests
                  and for trying the program without camera hardware

Because both look the same from the outside, every later stage (face detection, event
clips, ...) can be tested with FakeCamera and then run unchanged with PiCamera.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from dms.metrics import NANOSECONDS_PER_SECOND

# Update 0.9.7 (road camera): with TWO cameras on the Pi 5, "camera 0" can be either of them,
# so each camera is chosen by its job (its "role") and the model name libcamera reports:
#     driver  - the infrared-sensitive camera: a model name with "noir" (imx708_wide_noir)
#     road    - the other camera, with the normal infrared filter (imx708)
#     index   - the old way: camera number `camera_num`
# With ONE camera, "driver" is that camera, as before - nothing changes until a second one is
# plugged in.
CAMERA_ROLES = ("driver", "road", "index")

# The Camera Module 3 (IMX708) sensor mode that keeps the FULL field of view at up to 56 fps.
# The faster 1536x864 mode crops the middle of the sensor, which would cut off the cabin edges.
DEFAULT_SENSOR_SIZE = (2304, 1296)


class CameraError(RuntimeError):
    """The camera could not be opened or stopped delivering frames.

    The message always says what to do next, because the person reading it is usually
    standing next to a car, not reading the source code.
    """


@dataclass(frozen=True)
class CameraSettings:
    """What we ask the camera for. frozen=True means the values cannot change later."""

    width: int = 1280
    height: int = 720
    fps: float = 30.0
    sensor_size: tuple[int, int] | None = DEFAULT_SENSOR_SIZE  # None = let picamera2 choose
    camera_num: int = 0
    camera_role: str = "driver"  # update 0.9.7: which camera - see CAMERA_ROLES
    # Manual focus in dioptres (1 / distance in metres): 1.5 = sharp at about 0.67 m.
    # None = leave the camera's default focus alone.
    lens_position: float | None = None
    # Update 0.9.7: turn the picture upside down (a camera mounted with its cable on top)
    rotate_180: bool = False

    def __post_init__(self) -> None:
        """Runs right after the dataclass sets the fields: reject impossible settings early."""
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"image size must be positive, got {self.width}x{self.height}")
        if self.width % 2 or self.height % 2:
            raise ValueError(f"image width and height must be even, got {self.width}x{self.height}")
        if not 1 <= self.fps <= 120:
            raise ValueError(f"fps must be between 1 and 120, got {self.fps}")
        if self.camera_role not in CAMERA_ROLES:
            raise ValueError(f"camera_role must be one of {CAMERA_ROLES}, got {self.camera_role}")
        if self.lens_position is not None and not 0 <= self.lens_position <= 15:
            raise ValueError(f"lens_position must be between 0 and 15, got {self.lens_position}")

    @property
    def frame_interval_ns(self) -> int:
        """Time between two frames, in nanoseconds (30 fps -> 33_333_333 ns)."""
        return round(NANOSECONDS_PER_SECOND / self.fps)

    @property
    def frame_duration_us(self) -> int:
        """Time between two frames, in microseconds - the unit libcamera expects."""
        return round(1_000_000 / self.fps)


@dataclass
class Frame:
    """One picture from the camera, plus the facts we know about it."""

    image: np.ndarray  # height x width x 3, uint8, colour order Blue-Green-Red (as OpenCV uses)
    timestamp_ns: int  # when the sensor captured it (nanoseconds, monotonic clock)
    index: int  # 0, 1, 2, ... in the order this program received the frames
    metadata: dict[str, Any] = field(default_factory=dict)  # exposure, gain, ... if known


class FrameSource(ABC):
    """The common shape of every camera. ABC = Abstract Base Class: a template, not a camera.

    Public methods (start, read, stop) hold the shared logic. Each real camera fills in
    the four abstract methods below them.
    """

    def __init__(self, settings: CameraSettings) -> None:
        self.settings = settings
        self.is_running = False
        self._frames_read = 0

    # --- the public interface, the same for every camera --------------------------------

    def start(self) -> None:
        """Open the camera and begin streaming. Calling it twice does nothing extra."""
        if self.is_running:
            return
        self._open()
        self.is_running = True
        self._frames_read = 0

    def read(self) -> Frame:
        """Wait for the next frame and return it."""
        if not self.is_running:
            raise CameraError("camera is not running - call start() first")
        image, timestamp_ns, metadata = self._capture()
        frame = Frame(image, timestamp_ns, self._frames_read, metadata)
        self._frames_read += 1
        return frame

    def stop(self) -> None:
        """Stop streaming and release the camera. Safe to call more than once."""
        if not self.is_running:
            return
        self.is_running = False
        self._close()

    # `with camera:` calls __enter__ at the start and __exit__ at the end of the block -
    # even when an error or Ctrl+C ends the block early. So the camera is always released.
    def __enter__(self) -> FrameSource:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.stop()

    # --- what each kind of camera must provide ---------------------------------------------

    @abstractmethod
    def _open(self) -> None:
        """Open and start the hardware. Must clean up after itself if it fails."""

    @abstractmethod
    def _capture(self) -> tuple[np.ndarray, int, dict[str, Any]]:
        """Return (image, timestamp_ns, metadata) for the next frame."""

    @abstractmethod
    def _close(self) -> None:
        """Stop and release the hardware."""

    @abstractmethod
    def describe(self) -> str:
        """One human-readable line about this camera and its mode."""


# ---------------------------------------------------------------------------------------
# Which camera? (update 0.9.7)
# ---------------------------------------------------------------------------------------


def camera_number(info: dict[str, Any], position: int) -> int:
    """The number picamera2 wants for one entry of global_camera_info() ("Num" if given)."""
    number = info.get("Num")
    return int(number) if number is not None else position


def is_noir(info: dict[str, Any]) -> bool:
    """An infrared-sensitive camera (no infrared filter): "noir" in its model name."""
    return "noir" in str(info.get("Model", "")).lower()


def describe_cameras(cameras: list[dict[str, Any]]) -> str:
    """'0: imx708_wide_noir, 1: imx708' - for error messages."""
    if not cameras:
        return "none"
    return ", ".join(f"{camera_number(c, i)}: {c.get('Model', '?')}" for i, c in enumerate(cameras))


def choose_camera(cameras: list[dict[str, Any]], role: str, num: int = 0) -> int | None:
    """The camera number for a role, or None when there is no such camera.

    driver: the only camera, or else the ONE NoIR camera (CameraError if that is unclear).
    road  : None with fewer than two cameras; else the one camera that is not the driver's
            and not NoIR (None if there is none, CameraError if there are several).
    index : camera number `num` (the old way), None if it does not exist.
    """
    numbers = [camera_number(c, i) for i, c in enumerate(cameras)]
    if role == "index":
        return num if num in numbers else None
    if not cameras:
        return None
    if len(cameras) == 1:
        return numbers[0] if role == "driver" else None
    noir = [n for n, c in zip(numbers, cameras, strict=True) if is_noir(c)]
    if len(noir) != 1:
        raise CameraError(
            f"{len(cameras)} cameras ({describe_cameras(cameras)}) and {len(noir)} of them NoIR "
            "- the DMS needs exactly one NoIR camera (the driver camera) to tell them apart"
        )
    driver = noir[0]
    if role == "driver":
        return driver
    others = [n for n, c in zip(numbers, cameras, strict=True) if n != driver and not is_noir(c)]
    if len(others) > 1:
        raise CameraError(
            f"{len(others)} road cameras ({describe_cameras(cameras)}) - plug in only one"
        )
    return others[0] if others else None


# ---------------------------------------------------------------------------------------
# The real camera
# ---------------------------------------------------------------------------------------


def build_picamera2_options(settings: CameraSettings) -> dict[str, Any]:
    """Translate our settings into the arguments of Picamera2.create_video_configuration().

    Kept as a separate, pure function so tests can check it without any camera.
    """
    frame_us = settings.frame_duration_us
    # Fixed frame rate: the shortest and longest allowed frame time are the same value.
    controls: dict[str, Any] = {"FrameDurationLimits": (frame_us, frame_us)}
    if settings.lens_position is not None:
        # Fixed focus: AfMode 0 is libcamera's "Manual" (no autofocus), LensPosition is in
        # dioptres. A DMS must not refocus while driving - every refocus blurs the face.
        controls["AfMode"] = 0
        controls["LensPosition"] = settings.lens_position
    options: dict[str, Any] = {
        # "RGB888" is libcamera's name for 3 bytes per pixel stored as Blue, Green, Red -
        # exactly the order OpenCV expects. (The name describes a 24-bit word, not byte order.)
        "main": {"size": (settings.width, settings.height), "format": "RGB888"},
        "controls": controls,
    }
    if settings.sensor_size is not None:
        options["sensor"] = {"output_size": settings.sensor_size, "bit_depth": 10}
    if settings.rotate_180:  # 0.9.7: made into a libcamera Transform when the camera opens
        options["transform"] = ROTATE_180
    return options


ROTATE_180 = "rotate_180"


def libcamera_transform(options: dict[str, Any]) -> dict[str, Any]:
    """Replace our ROTATE_180 marker by libcamera's Transform (flip both ways = turn 180)."""
    if options.get("transform") != ROTATE_180:
        return options
    from libcamera import Transform  # on the Pi, installed with picamera2

    return {**options, "transform": Transform(hflip=1, vflip=1)}


class PiCamera(FrameSource):
    """The Raspberry Pi camera, through picamera2 (installed with apt, not pip)."""

    READ_TIMEOUT_S = 2.0  # if no frame arrives for this long, the camera has stalled

    def __init__(self, settings: CameraSettings) -> None:
        super().__init__(settings)
        self._picam2: Any = None
        self.camera_number: int | None = None  # update 0.9.7: the one really opened
        self._model = "unknown camera"
        self._sensor_mode = "unknown"

    def _open(self) -> None:
        # Imported here, not at the top of the file, so the rest of the project (and its
        # tests) still works on computers where picamera2 does not exist.
        try:
            from picamera2 import Picamera2
        except ImportError as error:
            raise CameraError(
                "picamera2 is not available - run: sudo apt install -y python3-picamera2 "
                "(and create the venv with --system-site-packages)"
            ) from error

        cameras = list(Picamera2.global_camera_info())
        if not cameras:
            raise CameraError(
                "no camera detected - check the ribbon cable, then run: rpicam-hello --list-cameras"
            )
        role = self.settings.camera_role
        number = choose_camera(cameras, role, self.settings.camera_num)  # update 0.9.7
        if number is None:
            what = "road camera" if role == "road" else f"camera {self.settings.camera_num}"
            raise CameraError(
                f"no {what} found (cameras: {describe_cameras(cameras)}) - power off, check "
                "the ribbon cable, then run: rpicam-hello --list-cameras"
            )
        self.camera_number = number
        info = next((c for i, c in enumerate(cameras) if camera_number(c, i) == number), cameras[0])
        self._model = info.get("Model", "unknown camera")

        try:
            self._picam2 = Picamera2(number)
            config = self._picam2.create_video_configuration(
                **libcamera_transform(build_picamera2_options(self.settings))
            )
            self._picam2.configure(config)
            self._picam2.start()
        except Exception as error:  # libcamera can raise several types; all mean "failed"
            self._release()
            raise CameraError(
                f"could not start the camera ({error}) - is another program using it?"
            ) from error

        sensor = self._picam2.camera_configuration().get("sensor") or {}
        size = sensor.get("output_size")
        if size:
            self._sensor_mode = f"{size[0]}x{size[1]} {sensor.get('bit_depth', '?')}-bit"

    def _capture(self) -> tuple[np.ndarray, int, dict[str, Any]]:
        try:
            request = self._picam2.capture_request(wait=self.READ_TIMEOUT_S)
        except TimeoutError as error:
            raise CameraError(
                f"no frame for {self.READ_TIMEOUT_S:.0f} s - the camera stopped responding"
            ) from error
        # A request owns one of the camera's few buffers. It MUST be released, or the camera
        # runs out of buffers and freezes - so release it in `finally`, which always runs.
        try:
            image = request.make_array("main")  # a copy, safe to keep after release()
            metadata = request.get_metadata()
        finally:
            request.release()
        timestamp_ns = metadata.get("SensorTimestamp") or time.monotonic_ns()
        return image, timestamp_ns, metadata

    def _close(self) -> None:
        self._release()

    def _release(self) -> None:
        """Stop and close picamera2, ignoring errors - we are shutting down anyway."""
        if self._picam2 is None:
            return
        try:
            self._picam2.stop()
            self._picam2.close()
        except Exception:  # nothing useful can be done with an error at this point
            pass
        self._picam2 = None

    @property
    def model_name(self) -> str:
        """Fix 2: libcamera's name for the camera, e.g. imx708_wide ("unknown camera" before
        start())."""
        return self._model

    def describe(self) -> str:
        s = self.settings
        focus = "" if s.lens_position is None else f", focus {s.lens_position:g} dioptres"
        turned = ", turned 180 degrees" if s.rotate_180 else ""  # 0.9.7
        return (
            f"{self._model}, sensor mode {self._sensor_mode}, "
            f"output {s.width}x{s.height} BGR, {s.fps:g} fps{focus}{turned}"
        )


# ---------------------------------------------------------------------------------------
# The fake camera
# ---------------------------------------------------------------------------------------


def make_test_pattern(width: int, height: int) -> np.ndarray:
    """A colour gradient (blue grows to the right, green grows downward) in BGR order."""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :, 0] = np.linspace(0, 255, width).astype(np.uint8)[np.newaxis, :]  # blue
    image[:, :, 1] = np.linspace(0, 255, height).astype(np.uint8)[:, np.newaxis]  # green
    image[:, :, 2] = 128  # red, constant
    return image


class FakeCamera(FrameSource):
    """A pretend camera that behaves like the real one in the ways that matter for timing.

    Like a real sensor, it produces frames on a fixed timeline (one every frame interval)
    whether or not anybody reads them. read() waits for the next frame on that timeline.
    If the program is too slow, the frames it missed are simply gone - exactly the
    dropped frames a real camera produces.

    The clock and the sleep function can be replaced, so tests run instantly with a
    fake clock instead of waiting in real time.
    """

    BAR_WIDTH = 16  # pixels: the white bar that moves 8 pixels per frame

    def __init__(
        self,
        settings: CameraSettings,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(settings)
        self._clock_ns = clock_ns
        self._sleep = sleep
        self._start_ns = 0
        self._next_number = 0  # position on the timeline of the next frame we may return
        self._background = make_test_pattern(settings.width, settings.height)

    def _open(self) -> None:
        self._start_ns = self._clock_ns()
        self._next_number = 0

    def _capture(self) -> tuple[np.ndarray, int, dict[str, Any]]:
        interval = self.settings.frame_interval_ns
        now = self._clock_ns()
        # The newest frame that already exists on the timeline...
        newest = (now - self._start_ns) // interval
        # ...but never go backwards: each frame is delivered at most once.
        number = max(self._next_number, newest)
        frame_time = self._start_ns + number * interval
        if frame_time > now:  # not captured yet - wait for it, like a real camera
            self._sleep((frame_time - now) / NANOSECONDS_PER_SECOND)
        self._next_number = number + 1

        image = self._background.copy()
        x = (number * 8) % self.settings.width
        image[:, x : x + self.BAR_WIDTH] = 255  # the moving white bar
        metadata = {"FrameDuration": interval // 1000, "Fake": True}
        return image, frame_time, metadata

    def _close(self) -> None:
        pass  # nothing to release

    def describe(self) -> str:
        s = self.settings
        return f"FakeCamera (test pattern), output {s.width}x{s.height} BGR, {s.fps:g} fps"


def open_camera(settings: CameraSettings, fake: bool = False) -> FrameSource:
    """Create the right kind of camera. It is not started yet - use `with` or start()."""
    return FakeCamera(settings) if fake else PiCamera(settings)
