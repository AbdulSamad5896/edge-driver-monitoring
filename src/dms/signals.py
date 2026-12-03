"""Small building blocks for signals that arrive once per frame (Stage 3).

Every measurement the DMS makes - eye opening, mouth opening, head angle - is a noisy number
that arrives about 30 times a second. These classes turn such numbers into decisions:

    ExponentialSmoother  - removes jitter, with a delay you choose in seconds
    Latch                - an on/off state that only flips at clearly different levels
    DurationTimer        - how long has something been true without a break?
    TimeFraction         - what share of the last N seconds was something true?
    RollingPercentile    - a slowly updated "typical value" of the last N seconds

All of them work with TIME (seconds), never with frame counts. Frames can be dropped and the
camera rate can change; a rule written in seconds stays correct, one written in frames does
not. Times come from the camera's own clock (Frame.timestamp_ns), so tests can feed
invented times and run in microseconds.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np


class ExponentialSmoother:
    """Exponential moving average whose strength is a time constant `tau_s`, in seconds.

    Each new value pulls the average towards itself by `alpha`, where
    alpha = 1 - exp(-dt / tau). After tau seconds a sudden step has moved the average
    63 % of the way; after 3 tau, 95 %. Bigger tau = smoother but later.
    """

    def __init__(self, tau_s: float) -> None:
        if tau_s < 0:
            raise ValueError(f"tau_s must be zero or positive, got {tau_s}")
        self.tau_s = tau_s
        self.value: float | None = None
        self._last_t: float | None = None

    def update(self, t: float, value: float) -> float:
        if self.value is None or self._last_t is None or self.tau_s == 0:
            self.value = value  # the first value has nothing to be averaged with
        else:
            dt = t - self._last_t
            if dt > 0:
                alpha = 1.0 - math.exp(-dt / self.tau_s)
                self.value += alpha * (value - self.value)
        self._last_t = t
        return self.value

    def reset(self) -> None:
        """Forget the past: the next value starts a new average."""
        self.value = None
        self._last_t = None


class Latch:
    """An on/off state with two separate conditions: one to switch on, one to switch off.

    Example: eyes count as closed when the eye opening falls BELOW 0.15, and as open again
    only when it rises ABOVE 0.18. A value wobbling around 0.16 changes nothing. One single
    threshold would flip on and off on every wobble (engineers call the fix "hysteresis";
    a Schmitt trigger does it in electronics).
    """

    def __init__(self) -> None:
        self.on = False

    def update(self, switch_on: bool, switch_off: bool) -> bool:
        if self.on and switch_off:
            self.on = False
        elif not self.on and switch_on:
            self.on = True
        return self.on

    def reset(self) -> None:
        self.on = False


class DurationTimer:
    """Measures how long a condition has been true without a break.

    update() returns the length of the current run in seconds (0 while false). On the
    update where a run ends, `ended_s` holds its length; on every other update it is None.
    """

    def __init__(self) -> None:
        self._started_at: float | None = None
        self.ended_s: float | None = None

    def update(self, t: float, active: bool) -> float:
        self.ended_s = None
        if active:
            if self._started_at is None:
                self._started_at = t
            return t - self._started_at
        if self._started_at is not None:
            self.ended_s = t - self._started_at
            self._started_at = None
        return 0.0

    def cancel(self) -> None:
        """Drop the current run without reporting it as ended."""
        self._started_at = None
        self.ended_s = None


class TimeFraction:
    """What share of the last `window_s` seconds was a flag True? Weighted by time.

    Each update says how things are NOW: True, False, or None ("unknown" - for example no
    face). The time since the previous update is credited to the PREVIOUS state, because
    that is what was true during it. Unknown time counts for nothing: neither true nor false.
    A gap longer than `max_gap_s` (lost frames) also counts as unknown - we did not see it.

    This is the measuring tape behind PERCLOS (share of time with eyes closed) and behind
    attention time-sharing (seconds spent looking away).
    """

    def __init__(self, window_s: float, max_gap_s: float = 0.5) -> None:
        self.window_s = window_s
        self.max_gap_s = max_gap_s
        self._pieces: deque[tuple[float, float, bool]] = deque()  # (start, end, flag)
        self._last: tuple[float, bool | None] | None = None
        self.true_s = 0.0  # seconds with flag True inside the window
        self.valid_s = 0.0  # seconds with flag True or False inside the window

    def update(self, t: float, flag: bool | None) -> None:
        if self._last is not None:
            last_t, last_flag = self._last
            if last_flag is not None and 0 < t - last_t <= self.max_gap_s:
                self._pieces.append((last_t, t, last_flag))
                self.valid_s += t - last_t
                self.true_s += (t - last_t) if last_flag else 0.0
        self._last = (t, flag)
        self._forget_before(t - self.window_s)

    def _forget_before(self, cutoff: float) -> None:
        """Remove time older than the window; cut the oldest piece if it straddles it."""
        while self._pieces and self._pieces[0][0] < cutoff:
            start, end, flag = self._pieces.popleft()
            removed = min(end, cutoff) - start
            self.valid_s -= removed
            self.true_s -= removed if flag else 0.0
            if end > cutoff:
                self._pieces.appendleft((cutoff, end, flag))
                break

    @property
    def fraction(self) -> float | None:
        """true_s / valid_s, or None before any valid time was seen."""
        return self.true_s / self.valid_s if self.valid_s > 1e-9 else None


class RollingPercentile:
    """The p-th percentile of the values seen in the last `window_s` seconds.

    p = 50 is the median: the typical value, unmoved by a few odd ones. Sorting thousands
    of values costs time, so the answer is recomputed at most every `update_every_s`
    seconds - the "typical value" of a minute does not change from one frame to the next.
    `value` stays None until the values collected cover at least `min_span_s` seconds.
    """

    def __init__(
        self,
        window_s: float,
        percentile: float,
        min_span_s: float = 0.0,
        update_every_s: float = 1.0,
    ) -> None:
        self.window_s = window_s
        self.percentile = percentile
        self.min_span_s = min_span_s
        self.update_every_s = update_every_s
        self._samples: deque[tuple[float, float]] = deque()
        self._computed_at: float | None = None
        self.value: float | None = None

    def add(self, t: float, value: float) -> None:
        self._samples.append((t, value))
        while self._samples[0][0] < t - self.window_s:
            self._samples.popleft()
        due = self._computed_at is None or t - self._computed_at >= self.update_every_s
        if due and t - self._samples[0][0] >= self.min_span_s:
            values = np.fromiter((v for _, v in self._samples), dtype=np.float64)
            self.value = float(np.percentile(values, self.percentile))
            self._computed_at = t

    def __len__(self) -> int:
        return len(self._samples)
