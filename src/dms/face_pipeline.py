"""The face pipeline: frame in, driver's face and its 468 landmarks out (Stage 2).

    camera frame (1280x720 BGR)
        |
        v
    FaceDetector (SCRFD, 640x640)          -> every face in the frame
        |
        v
    DriverLock.pick()                      -> the face in the DRIVER'S SEAT (driver_lock.py)
        |
        v
    LandmarkEstimator (192x192 crop)       -> 468 points on the driver's face
        |
        v
    FaceResult                             -> what Stage 3 (drowsiness, distraction) reads

Landmarks are computed for the driver only: passengers do not matter to a DMS, and each
extra face would cost another trip to the Hailo chip.

Driver-lock update (0.7.8): the driver used to be "the largest face". In drive 10 the lens
stretched the passenger's face at the edge of the picture and the passenger became the
"driver" for the whole drive. Now a DriverLock picks the face in the driver's seat and
follows it; with no face in the seat there is no driver - never the passenger.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from dms.driver_lock import DriverLock
from dms.face_detection import FaceDetection, FaceDetector
from dms.face_landmarks import FaceLandmarks, LandmarkEstimator
from dms.hailo_runtime import HailoDevice
from dms.simulated_models import SimulatedDetectorModel, SimulatedLandmarkModel

DEFAULT_DETECTOR = Path("models/scrfd_10g.hef")
DEFAULT_LANDMARKS = Path("models/face_landmarks_lite.hef")


@dataclass
class FaceResult:
    """Everything the face pipeline found in one frame."""

    faces: list[FaceDetection]  # every face, best score first
    driver: FaceDetection | None  # the face we follow, or None if no face was found
    landmarks: FaceLandmarks | None  # the driver's 468 points, or None
    timings_ms: dict[str, float] = field(default_factory=dict)  # time per step, and "total"
    # Driver-lock update: why this face is the driver (see driver_lock.Pick.reason)
    pick: str = ""
    faces_seen: int = 0  # every face the detector found: the driver and any passengers
    frame_size: tuple[int, int] | None = None  # width, height of the picture


class FaceAnalyzer:
    """Runs detection, driver selection and landmarks on one frame at a time."""

    def __init__(
        self,
        detector: FaceDetector,
        landmarks: LandmarkEstimator,
        clock: Callable[[], float] = time.perf_counter,
        lock: DriverLock | None = None,
    ) -> None:
        self.detector = detector
        self.landmarks = landmarks
        self._clock = clock
        # Driver-lock update: which face is the driver. No settings = the default seat
        # (driver on the right of the picture, seat learned in the first 20 s).
        self.lock = lock or DriverLock()
        # 0.9.0: the driver-ID face model (driver_monitor.attach_embedder fills these)
        self.embedder: object = None
        self.embedder_note = "off"

    def describe(self) -> str:
        return f"{self.detector.model.name} + {self.landmarks.model.name}"

    def analyze(self, frame_bgr: np.ndarray) -> FaceResult:
        start = self._clock()
        faces = self.detector.detect(frame_bgr)
        timings = {f"detect.{step}": ms for step, ms in self.detector.timings_ms.items()}

        height, width = frame_bgr.shape[:2]
        pick = self.lock.pick(faces, width, height, start)
        driver = pick.driver
        landmarks = None
        if driver is not None:
            landmarks = self.landmarks.estimate(frame_bgr, driver)
            timings |= {f"landmarks.{step}": ms for step, ms in self.landmarks.timings_ms.items()}

        timings["total"] = (self._clock() - start) * 1000
        return FaceResult(
            faces, driver, landmarks, timings, pick.reason, pick.faces, (width, height)
        )


@contextmanager
def open_face_analyzer(
    detector_path: Path = DEFAULT_DETECTOR,
    landmarks_path: Path = DEFAULT_LANDMARKS,
    simulated: bool = False,
    score_threshold: float = 0.5,
) -> Iterator[FaceAnalyzer]:
    """Build a FaceAnalyzer, hand it to a `with` block, and release the hardware after.

        with open_face_analyzer() as analyzer:
            result = analyzer.analyze(frame)

    simulated=True uses the pretend models: no Hailo chip, no .hef files needed.
    """
    if simulated:
        yield FaceAnalyzer(
            FaceDetector(SimulatedDetectorModel(), score_threshold=score_threshold),
            LandmarkEstimator(SimulatedLandmarkModel()),
        )
        return
    with HailoDevice() as device:
        detector = FaceDetector(device.load(detector_path), score_threshold=score_threshold)
        landmarks = LandmarkEstimator(device.load(landmarks_path))
        yield FaceAnalyzer(detector, landmarks)
