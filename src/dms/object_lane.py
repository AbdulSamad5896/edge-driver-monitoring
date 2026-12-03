"""The object model in its own lane (update 0.9.8): it works while the face models work.

Until 0.9.7 every picture went through the steps one after the other:

    picture N:   face models (18 ms) -> object model (21.5 ms) -> the rest (2 ms)   = 41 ms
    picture N+1: face models (18 ms) ----------------------------> the rest (2 ms)   = 20 ms

The Hailo chip and the processor (CPU) took turns waiting for each other, and on the
pictures with the object model the loop needed 41 ms of a 33 ms budget.

With --pipeline on the object model of picture N runs in this lane (a second thread)
while the main thread already runs the face models of picture N+1:

    main thread:  face N | rest N-1 | face N+1 | wait for objects N, rest N | face N+2 ...
    object lane:            objects N --------->|

Every picture still gets ITS OWN face result, ITS OWN driver square and ITS OWN objects,
and the steps that remember things (the driver lock, the driver square, the model turns,
the driver state) see them in the same order as before. So the alarms get exactly the
same inputs - only the rest of each picture's work happens one picture (33 ms) later.
pipeline_check.py proves that on your Pi with the real models.

Why two threads help in Python: the slow parts release Python's global lock (the GIL) -
HailoRT while the chip works, OpenCV while it resizes, NumPy on big arrays - so the two
lanes really run at the same time.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from dms.metrics import RunningStats


class Detector(Protocol):
    def detect(self, frame_bgr: np.ndarray, view: Any = None) -> Any: ...


@dataclass
class LaneStats:
    jobs: int = 0
    wait_ms: RunningStats = field(default_factory=RunningStats)  # main thread waited


class ObjectLane:
    """One object job at a time, in one thread. submit() never waits; result() does.

    Only one job may be open: result() must be called before the next submit(). That is
    what keeps the model turns (ObjectModels.calls) in their order.
    """

    def __init__(self, detector: Detector, clock=time.perf_counter) -> None:
        self.detector = detector
        self._clock = clock
        self._job: tuple[np.ndarray, Any] | None = None
        self._result: Any = None
        self._error: BaseException | None = None
        self._open = False
        self._closed = False
        self._has_job = threading.Condition()
        self._done = threading.Event()
        self.stats = LaneStats()
        # 0.9.9 part 2, chip_check F: work done in this lane right AFTER each job's result
        # is handed over (the main thread does not wait for it). None = nothing, as before.
        self.follow_up: Any = None
        self.follow_up_error: BaseException | None = None
        self._thread = threading.Thread(target=self._work, name="object-lane", daemon=True)
        self._thread.start()

    def submit(self, frame_bgr: np.ndarray, view: Any = None) -> None:
        if self._open:
            raise RuntimeError("ObjectLane: result() of the previous job was not taken")
        if self._closed:
            raise RuntimeError("ObjectLane: closed")
        self._open = True
        self._done.clear()
        with self._has_job:
            self._job = (frame_bgr, view)
            self._has_job.notify()

    @property
    def busy(self) -> bool:
        return self._open

    def result(self) -> Any:
        """The objects of the job submitted last (waits for them)."""
        if not self._open:
            raise RuntimeError("ObjectLane: no job submitted")
        start = self._clock()
        self._done.wait()
        self.stats.wait_ms.add((self._clock() - start) * 1000)
        self._open = False
        self.stats.jobs += 1
        if self._error is not None:  # the same error the model would have raised in place
            error, self._error = self._error, None
            raise error
        result, self._result = self._result, None
        return result

    def _work(self) -> None:
        while True:
            with self._has_job:
                while self._job is None and not self._closed:
                    self._has_job.wait()
                if self._closed and self._job is None:
                    return
                frame, view = self._job  # type: ignore[misc]
                self._job = None
            try:
                self._result = self.detector.detect(frame, view)
            except BaseException as error:  # handed to the main thread in result()
                self._error = error
            self._done.set()
            follow_up = self.follow_up
            if follow_up is not None and self.follow_up_error is None:
                try:  # never the driver's job: an error only stops the follow-up
                    follow_up()
                except BaseException as error:
                    self.follow_up_error = error

    def close(self) -> None:
        """Stop the thread (a job still running finishes first)."""
        with self._has_job:
            self._closed = True
            self._has_job.notify()
        self._thread.join(timeout=5)

    def describe_run(self) -> str:
        s = self.stats
        return (
            f"on: the object model ran in its own lane {s.jobs} times; the main thread "
            f"waited for it {s.wait_ms.mean:.1f} ms on average (max "
            f"{s.wait_ms.maximum if s.wait_ms.count else 0:.1f} ms)"
        )


@dataclass
class Looked:
    """One picture after the models: what finish_frame() needs."""

    frame: Any  # camera.Frame
    result: Any  # face_pipeline.FaceResult
    view: Any  # driver_view.PixelBox | None: the square around the driver
    used: Any  # the square, if the object model looked at it (else None)
    objects: Any  # object_detection.ObjectResult | None


class ModelSteps:
    """The models of each picture, in driver_monitor and pipeline_check alike:

        face models -> the driver square -> the object model (every `object_every` pictures)

    pipeline False: one after the other; push() returns the same picture, done.
    pipeline True:  the object model in an ObjectLane; push(N) returns picture N-1 (its
                    objects were found while the face models looked at N); flush() the last.
    The calls to the face models, the driver square and the model turns happen in the same
    order either way - that is what keeps the results identical.
    """

    def __init__(
        self, analyzer: Any, detector: Any, driver_view: Any, object_every: int, pipeline: bool
    ) -> None:
        self.analyzer, self.detector, self.driver_view = analyzer, detector, driver_view
        self.object_every = object_every
        self.lane = ObjectLane(detector) if pipeline and detector is not None else None
        self._waiting: tuple[Any, Any, Any, Any, bool] | None = None

    def push(self, frame: Any) -> list[Looked]:
        result = self.analyzer.analyze(frame.image)
        t_now = frame.timestamp_ns / 1e9
        frame_size = (frame.image.shape[1], frame.image.shape[0])
        face_box = result.driver.box if result.driver is not None else None
        # Update 0.7.9: the square around the driver (used if object_view.json says so)
        view = self.driver_view.box(t_now, face_box, frame_size)
        wants = self.detector is not None and frame.index % self.object_every == 0
        if self.lane is None:  # one step after the other, as before 0.9.8
            objects, used = None, None
            if wants:
                used = view if self.detector.wants_view() else None
                self.driver_view.count(used)
                objects = self.detector.detect(frame.image, view)
            return [Looked(frame, result, view, used, objects)]
        done = self.flush()  # the previous picture: its objects were found meanwhile
        used = None
        if wants:
            used = view if self.detector.wants_view() else None
            self.driver_view.count(used)
            self.lane.submit(frame.image, view)  # never waits
        self._waiting = (frame, result, view, used, wants)
        return done

    def flush(self) -> list[Looked]:
        """The picture still waiting for its objects, finished (pipeline only)."""
        if self._waiting is None:
            return []
        frame, result, view, used, wants = self._waiting
        self._waiting = None
        objects = self.lane.result() if wants and self.lane is not None else None
        return [Looked(frame, result, view, used, objects)]

    def close(self) -> None:
        if self.lane is not None:
            self.lane.close()
