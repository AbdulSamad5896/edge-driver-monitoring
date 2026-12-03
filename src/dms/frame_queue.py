"""A short waiting line for the driver camera's pictures (0.9.7 fix 4).

Why pictures were lost although the driver loop is fast enough ON AVERAGE (30.7 of 33.3 ms):

    picture:   1      2      3      4      5      6          the camera: one every 33.3 ms
    work:     19 ms  40 ms  19 ms  40 ms  19 ms  40 ms       every 2nd picture also runs
                                                             the object model
The loop falls 7 ms behind on each 40 ms picture and catches up on the next. But the
camera library keeps only ONE finished picture waiting: a little extra delay (the two
cameras share the Pi's image processor) and the next picture arrives while the waiting one
is still there - the older one is thrown away. Benchmarks 4 and 7: 0.9 % and 3.7 % lost.

The fix: a small thread takes every picture from the camera AT ONCE and puts it in a line
of up to `depth` pictures (4 = 0.13 s). The driver loop takes them in order. A short
delay now costs a few milliseconds of waiting, not a picture. If the line is full (the
loop really is too slow for a while), the OLDEST picture is thrown away - so the loop is
never more than 0.13 s behind the camera - and counted as dropped, exactly as before.

    camera -> [reader thread] -> line: [p4][p5][p6] -> driver loop (read())

What changes for the alarms: nothing in the rules. Every picture keeps its own camera time,
so every timer counts the same seconds; sounds can start up to 0.13 s later at most.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any

import numpy as np

from dms.camera import CameraError, Frame, FrameSource

READ_TIMEOUT_S = 3.0  # no picture for this long = the camera stopped


class ReadAheadSource(FrameSource):
    """Wraps a camera; read() returns its pictures in order from a short line."""

    def __init__(self, inner: FrameSource, depth: int = 4) -> None:
        if depth < 1:
            raise ValueError("depth must be 1 or more")
        self.inner = inner
        super().__init__(inner.settings)
        self.depth = depth
        self._line: deque[Frame] = deque()
        self._ready = threading.Condition()
        self._stop = threading.Event()
        self._error: Exception | None = None
        self._thread: threading.Thread | None = None
        self.thrown_away = 0  # the line was full: the oldest picture went
        self.most_waiting = 0  # the longest the line ever was
        # 0.9.9 part 2: when the newest picture arrived (time.perf_counter seconds) - the
        # road model's spare-time rule needs to know when the next one is due
        self.last_arrival = 0.0

    def __getattr__(self, name: str) -> Any:
        """Anything else (model_name, camera_number ...) is the real camera's."""
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)

    def _open(self) -> None:
        self.inner.start()
        self._stop.clear()
        self._error = None
        self._thread = threading.Thread(target=self._take, name="camera-reader", daemon=True)
        self._thread.start()

    def _take(self) -> None:
        while not self._stop.is_set():
            try:
                frame = self.inner.read()
            except Exception as error:  # the camera failed: read() reports it
                if not self._stop.is_set():
                    with self._ready:
                        self._error = error
                        self._ready.notify_all()
                return
            with self._ready:
                if len(self._line) >= self.depth:
                    self._line.popleft()
                    self.thrown_away += 1
                self._line.append(frame)
                self.last_arrival = time.perf_counter()
                self.most_waiting = max(self.most_waiting, len(self._line))
                self._ready.notify_all()

    def _capture(self) -> tuple[np.ndarray, int, dict[str, Any]]:
        with self._ready:
            if not self._line and self._error is None:
                self._ready.wait_for(lambda: self._line or self._error is not None, READ_TIMEOUT_S)
            if self._line:
                frame = self._line.popleft()
                return frame.image, frame.timestamp_ns, frame.metadata
            if self._error is not None:
                if isinstance(self._error, CameraError):
                    raise self._error
                raise CameraError(f"camera failed: {self._error}") from self._error
        raise CameraError(f"no picture from the camera for {READ_TIMEOUT_S:g} s")

    @property
    def waiting(self) -> int:
        """0.9.9 part 2: pictures in the line now (0 = the driver loop is not behind)."""
        return len(self._line)

    def _close(self) -> None:
        self._stop.set()
        self.inner.stop()  # also wakes a reader waiting for the next picture
        if self._thread is not None:
            self._thread.join(timeout=READ_TIMEOUT_S + 2)
            self._thread = None
        with self._ready:
            self._line.clear()
            self._ready.notify_all()

    def describe(self) -> str:
        return f"{self.inner.describe()}, waiting line of {self.depth} pictures"

    def describe_run(self) -> str:
        return (
            f"at most {self.most_waiting} of {self.depth} pictures waiting; "
            f"{self.thrown_away} thrown away because the line was full"
        )
