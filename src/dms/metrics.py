"""Performance measurement tools for the DMS (Stage 1).

Three small classes, each with one job:

    FpsMeter       - how many frames per second, over the last few frames
    DropCounter    - how many frames the camera made that we never received
    RunningStats   - count, average, smallest and largest of a stream of numbers

None of them knows anything about cameras, so they are easy to test and later stages
(face detection, the event engine) can reuse them to measure their own speed.
"""

from __future__ import annotations

from collections import deque

NANOSECONDS_PER_SECOND = 1_000_000_000


class FpsMeter:
    """Frames per second over a sliding window of the most recent frames.

    A sliding window means the number reacts to changes within about a second, instead of
    being an average since the program started (which would hide a slow-down).
    """

    def __init__(self, window: int = 30) -> None:
        if window < 2:
            raise ValueError("window must be at least 2 frames")
        # A deque ("deck", double-ended queue) with maxlen forgets the oldest item by itself
        # whenever a new one is added and it is full.
        self._times: deque[float] = deque(maxlen=window)

    def tick(self, timestamp_s: float) -> None:
        """Record that one frame arrived at time `timestamp_s` (in seconds)."""
        self._times.append(timestamp_s)

    @property
    def fps(self) -> float:
        """Frames per second across the window, or 0.0 until there are two frames."""
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        if elapsed <= 0:
            return 0.0
        # N timestamps contain N - 1 gaps between frames.
        return (len(self._times) - 1) / elapsed


class DropCounter:
    """Counts frames the camera produced but our program never received.

    Every frame carries the time the sensor captured it. If the gap since the previous
    frame is much longer than one frame interval, the frames in between were dropped.
    """

    # A gap above 1.5 frame intervals means at least one frame is missing. The 0.5 margin
    # absorbs small timing jitter so that normal frames are never counted as drops.
    GAP_TOLERANCE = 1.5

    def __init__(self) -> None:
        self.total_dropped = 0
        self._previous_ns: int | None = None

    def update(self, timestamp_ns: int, expected_interval_ns: int) -> int:
        """Record one received frame. Returns how many frames were dropped just before it."""
        if expected_interval_ns <= 0:
            raise ValueError("expected_interval_ns must be positive")
        dropped = 0
        if self._previous_ns is not None:
            gap = timestamp_ns - self._previous_ns
            if gap > self.GAP_TOLERANCE * expected_interval_ns:
                # A gap of 3 intervals means 2 frames are missing between the two we have.
                dropped = round(gap / expected_interval_ns) - 1
        self._previous_ns = timestamp_ns
        self.total_dropped += dropped
        return dropped


class RunningStats:
    """Count, mean, minimum and maximum of numbers added one at a time.

    It keeps only four numbers, never the whole list, so it can run for days in the car
    without using more memory.
    """

    def __init__(self) -> None:
        self.count = 0
        self.total = 0.0
        self.minimum = float("inf")
        self.maximum = float("-inf")

    def add(self, value: float) -> None:
        """Include one more value."""
        self.count += 1
        self.total += value
        self.minimum = min(self.minimum, value)
        self.maximum = max(self.maximum, value)

    @property
    def mean(self) -> float:
        """The average, or 0.0 if nothing was added yet."""
        return self.total / self.count if self.count else 0.0
