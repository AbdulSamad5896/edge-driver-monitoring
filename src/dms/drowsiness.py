"""Drowsiness: eye closure (blinks, microsleep, sleep, PERCLOS) and yawning (Stage 3).

Each tracker gets ONE number per frame - the eye opening (EAR) or the mouth opening (MAR) -
or None when it cannot be measured (no face, or the head turned too far to judge the eyes).
It returns what it concluded, as a small frozen dataclass.

The time rules follow Euro NCAP's Driver State Monitoring protocol (Safe Driving - Driver
Engagement, v1.1): a microsleep is an eye closure of 1 to 2 seconds, sleep a closure of 3
seconds or more. PERCLOS (PERcentage of eyelid CLOSure) is the share of the last minute with
the eyes (almost) closed - FHWA tech brief FHWA-MCRT-98-006 (1998).

Calibration update - what the first real drives showed:
    - The open-eye EAR changes with the head angle: 0.22 looking at the road, 0.32 with the
      head turned 15 degrees (your 3-minute test). Learned at the wrong angle, the baseline
      came out too high, a normal open eye looked "closed", and drive 1 got a false
      microsleep. So the eyes are now judged only with the head within head_limit_deg of
      the road (see driver_state.py), and the baseline is learned only while the car moves.
    - eye_mode chooses which eye counts: "both" (the mean, as before), "left", "right", or
      "wider" - the eye that looks wider in the picture, i.e. the one nearer the camera.
      With the camera in the middle of the car, the far eye is seen from the side and
      looks narrower than it is. dms.calibrate measures which mode works on your face.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from dms.signals import DurationTimer, ExponentialSmoother, Latch, RollingPercentile, TimeFraction


@dataclass(frozen=True)
class EyeSettings:
    # Eyes count as CLOSED below close_ratio x the driver's own open-eye EAR, and as open
    # again above open_ratio x it. Starting values - Step 13 checks them on your face.
    close_ratio: float = 0.50
    open_ratio: float = 0.65
    # The driver's open-eye EAR ("baseline"): a high percentile of the last 2 minutes, so it
    # still describes OPEN eyes even if they were closed a fifth of the time.
    baseline_percentile: float = 80.0
    baseline_window_s: float = 120.0
    baseline_min_s: float = 5.0  # collect 5 s of EAR before trusting the baseline
    default_open_ear: float = 0.28  # used until then
    smoothing_s: float = 0.03  # very light: a blink lasts only 3 to 10 frames
    microsleep_s: float = 1.0  # closed this long = microsleep (shorter = a blink)
    sleep_s: float = 3.0  # closed this long = sleep
    perclos_window_s: float = 60.0
    perclos_threshold: float = 0.15  # 15 % of the last minute with eyes closed = drowsy
    perclos_min_valid_s: float = 30.0  # judge PERCLOS only after 30 s of measurable eyes
    head_limit_deg: float = 15.0  # judge the eyes only with yaw AND pitch within this
    learn_min_speed_kmh: float = 15.0  # learn the open-eye baseline only this fast
    eye_mode: str = "both"  # "both", "left", "right" or "wider"

    def __post_init__(self) -> None:
        if self.eye_mode not in EYE_MODES:
            choices = ", ".join(EYE_MODES)
            raise ValueError(f"eye_mode must be one of {choices}, not {self.eye_mode!r}")
        if not 0 < self.close_ratio < self.open_ratio < 1:
            raise ValueError("need 0 < close_ratio < open_ratio < 1")


EYE_MODES = ("both", "left", "right", "wider")


@dataclass(frozen=True)
class EyeState:
    measurable: bool  # False: no EAR this frame (no face, or head turned away)
    ear: float | None  # smoothed EAR
    baseline: float  # the driver's open-eye EAR in use
    close_below: float  # current thresholds, for drawing and plotting
    open_above: float
    closed: bool
    closed_for_s: float  # how long the current closure has lasted (0 if open)
    perclos: float | None  # None until perclos_min_valid_s of measurable time
    blinks: int  # completed closures shorter than microsleep_s
    blinks_per_min: float  # in the last 60 s
    mean_blink_ms: float | None  # mean duration of the last 20 blinks
    microsleeps: int  # completed closures from microsleep_s up to sleep_s
    sleeps: int  # completed closures of sleep_s or more


class EyeClosureTracker:
    """Turns the EAR of each frame into open/closed, blinks, closures and PERCLOS."""

    def __init__(self, settings: EyeSettings | None = None) -> None:
        self.settings = settings or EyeSettings()
        s = self.settings
        self._smoother = ExponentialSmoother(s.smoothing_s)
        self._baseline = RollingPercentile(
            s.baseline_window_s, s.baseline_percentile, min_span_s=s.baseline_min_s
        )
        self._closed = Latch()
        self._closure = DurationTimer()
        self._perclos = TimeFraction(s.perclos_window_s)
        self._blink_times: deque[float] = deque()  # end time of each blink, last 60 s
        self._blink_durations: deque[float] = deque(maxlen=20)
        self.blinks = self.microsleeps = self.sleeps = 0

    @property
    def baseline(self) -> float:
        learned = self._baseline.value
        # Clamp: a learned value outside a human range means the measurement went wrong.
        if learned is None or not 0.15 <= learned <= 0.45:
            return self.settings.default_open_ear
        return learned

    def update(self, t: float, ear: float | None, learn: bool = True) -> EyeState:
        """One frame's EAR (None = not measurable). learn=False: judge, but do not let this
        frame change the open-eye baseline (the car is parked)."""
        s = self.settings
        if ear is None:
            # Unknown is NOT closed. A closure we stopped seeing is dropped, not counted.
            self._smoother.reset()
            self._closed.reset()
            self._closure.cancel()
            self._perclos.update(t, None)
            return self._state(t, measurable=False, closed_for=0.0)

        smooth = self._smoother.update(t, ear)
        if learn:
            self._baseline.add(t, smooth)
        close_below = s.close_ratio * self.baseline
        open_above = s.open_ratio * self.baseline
        closed = self._closed.update(switch_on=smooth < close_below, switch_off=smooth > open_above)
        closed_for = self._closure.update(t, closed)
        if self._closure.ended_s is not None:
            self._count_closure(t, self._closure.ended_s)
        self._perclos.update(t, closed)
        return self._state(t, measurable=True, closed_for=closed_for)

    def _count_closure(self, t: float, duration: float) -> None:
        s = self.settings
        if duration >= s.sleep_s:
            self.sleeps += 1
        elif duration >= s.microsleep_s:
            self.microsleeps += 1
        else:
            self.blinks += 1
            self._blink_times.append(t)
            self._blink_durations.append(duration)

    def _state(self, t: float, measurable: bool, closed_for: float) -> EyeState:
        s = self.settings
        while self._blink_times and self._blink_times[0] < t - 60.0:
            self._blink_times.popleft()
        perclos = self._perclos.fraction if self._perclos.valid_s >= s.perclos_min_valid_s else None
        durations = self._blink_durations
        return EyeState(
            measurable=measurable,
            ear=self._smoother.value,
            baseline=self.baseline,
            close_below=s.close_ratio * self.baseline,
            open_above=s.open_ratio * self.baseline,
            closed=self._closed.on,
            closed_for_s=closed_for,
            perclos=perclos,
            blinks=self.blinks,
            blinks_per_min=float(len(self._blink_times)),
            mean_blink_ms=1000 * sum(durations) / len(durations) if durations else None,
            microsleeps=self.microsleeps,
            sleeps=self.sleeps,
        )


@dataclass(frozen=True)
class YawnSettings:
    open_mar: float = 0.60  # mouth counts as wide open above this...
    close_mar: float = 0.45  # ...and as closing again below this
    min_duration_s: float = 1.5  # wide open this long = a yawn, not a word or a laugh
    smoothing_s: float = 0.15


@dataclass(frozen=True)
class YawnState:
    measurable: bool
    mar: float | None  # smoothed MAR
    mouth_open: bool
    open_for_s: float
    yawning: bool  # the mouth has been wide open for at least min_duration_s
    yawns: int  # yawns so far, counted the moment each one is recognised


class YawnTracker:
    """Turns the MAR of each frame into yawns."""

    def __init__(self, settings: YawnSettings | None = None) -> None:
        self.settings = settings or YawnSettings()
        self._smoother = ExponentialSmoother(self.settings.smoothing_s)
        self._open = Latch()
        self._timer = DurationTimer()
        self._counted = False  # has the current wide opening been counted already?
        self.yawns = 0

    def update(self, t: float, mar: float | None) -> YawnState:
        s = self.settings
        if mar is None:
            self._smoother.reset()
            self._open.reset()
            self._timer.cancel()
            self._counted = False
            return YawnState(False, None, False, 0.0, False, self.yawns)

        smooth = self._smoother.update(t, mar)
        mouth_open = self._open.update(
            switch_on=smooth > s.open_mar, switch_off=smooth < s.close_mar
        )
        open_for = self._timer.update(t, mouth_open)
        yawning = open_for >= s.min_duration_s
        if yawning and not self._counted:
            self.yawns += 1
            self._counted = True
        if not mouth_open:
            self._counted = False
        return YawnState(True, smooth, mouth_open, open_for, yawning, self.yawns)
