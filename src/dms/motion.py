"""Moving or not? The speed gate between the vehicle and the event engine (accuracy update).

Stage 6 gave the event engine the car's speed, and every rule has a minimum speed. Drive 3
showed two holes in that:

    1. When the OBD adapter never answers, the speed is UNKNOWN - and Stage 5 treated
       unknown as moving. In drive 3 the adapter failed for all 20 minutes, so all 30
       alerts played, parked or not.
    2. A speed is a number that wobbles. Creeping through a car park at 9, 11, 9 km/h, or
       slowing into a junction at 21, 19, 22 km/h, switches a rule on and off with every
       wobble.

MotionGate sits between VehicleSample (vehicle.py) and EventEngine (event_engine.py) and
decides, frame by frame, ONE thing: may alerts play at all? Then the engine's own minimum
speeds decide which rules count, as before.

    vehicle status / speed        what the gate does                       motion state
    ---------------------------   ---------------------------------------  ------------
    no source (desk testing)      unknown, treated as moving (Stage 5)     NO_SOURCE
    car off                       no events at all (Stage 6)               OFF
    just started, no answer yet   parked                                   STARTING
    a speed below floor_kmh       parked: no alert at all                  PARKED
    a speed at floor_kmh or more  moving, once it lasted start_s           MOVING
      ... then below stop_kmh     parked again (hysteresis: 10 on, 7 off)
    no answer for a while         the last speed, for up to hold_s         (held)
    no answer for longer          unknown_speed: "quiet" = no alerts       UNKNOWN
                                                 "moving" = as Stage 5

Two thresholds (on at 10, off below 7) are the same idea as the Latch of Stage 3: a value
near one threshold must not flicker the decision. The start time (2 s above 10 km/h) keeps
a short roll forward in a car park silent.

Like the event engine, the gate never reads a clock: times come in with every update, so
every rule here is tested with invented times, and dms.drive_replay can replay a recording.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from dms.vehicle import VehicleSample, VehicleStatus

UNKNOWN_SPEED_CHOICES = ("quiet", "moving")


class Motion(StrEnum):
    NO_SOURCE = "NO_SOURCE"  # no speed source at all: desk testing, treated as moving
    OFF = "OFF"  # the car is switched off
    STARTING = "STARTING"  # the source just started and has not answered yet: parked
    PARKED = "PARKED"  # a known speed below the floor (or not above it for long enough)
    MOVING = "MOVING"  # a known speed at or above the floor, for long enough
    UNKNOWN = "UNKNOWN"  # a source that stopped answering, for longer than hold_s


@dataclass(frozen=True)
class MotionSettings:
    """The gate's numbers. In the settings file as the "motion" section."""

    floor_kmh: float = 10.0  # no alert at all below this speed - parking, walking pace
    stop_kmh: float = 7.0  # once moving, parked again only below this (hysteresis)
    start_s: float = 2.0  # the speed must stay at floor_kmh or more this long first
    hold_s: float = 10.0  # the adapter stops answering: keep the last speed this long
    # A source that answers no more (after hold_s): "quiet" = no alerts until it answers
    # again, "moving" = alert as if driving (Stage 5's choice, safer for a real fleet
    # with a working GPS, noisy with a broken adapter).
    unknown_speed: str = "quiet"

    def __post_init__(self) -> None:
        if self.floor_kmh < 0 or self.stop_kmh < 0:
            raise ValueError("motion.floor_kmh and motion.stop_kmh must be 0 or more")
        if self.stop_kmh > self.floor_kmh:
            raise ValueError("motion.stop_kmh must not be above motion.floor_kmh")
        if self.start_s < 0 or self.hold_s < 0:
            raise ValueError("motion.start_s and motion.hold_s must be 0 or more")
        if self.unknown_speed not in UNKNOWN_SPEED_CHOICES:
            raise ValueError(
                f"motion.unknown_speed must be one of {', '.join(UNKNOWN_SPEED_CHOICES)}, "
                f"not {self.unknown_speed!r}"
            )


@dataclass(frozen=True)
class MotionStep:
    """What the gate decided for one frame."""

    motion: Motion
    engine_speed_kmh: float | None  # for EventEngine.update: a number, or None = "moving"
    car_on: bool  # for EventEngine.update
    speed_kmh: float | None  # the best known speed (live or held); None = unknown
    held: bool = False  # speed_kmh is the last known one, kept for hold_s

    @property
    def alerts_allowed(self) -> bool:
        """May any rule alert now? (Each rule still needs its own minimum speed.)"""
        return self.motion in (Motion.MOVING, Motion.NO_SOURCE) or (
            self.motion == Motion.UNKNOWN and self.engine_speed_kmh is None
        )

    def describe(self) -> str:
        """A few words for the terminal and the preview: '42 km/h', 'parked 6 km/h' ..."""
        speed = "" if self.speed_kmh is None else f" {self.speed_kmh:g} km/h"
        held = " (held)" if self.held else ""
        return {
            Motion.NO_SOURCE: "no speed source",
            Motion.OFF: "car off",
            Motion.STARTING: "starting",
            Motion.PARKED: f"parked{speed}{held}",
            Motion.MOVING: f"moving{speed}{held}",
            Motion.UNKNOWN: "speed unknown" + (" - quiet" if self.engine_speed_kmh == 0 else ""),
        }[self.motion]


class MotionGate:
    """Feed it every frame's VehicleSample in time order; it returns a MotionStep.

    One gate = one journey, like the event engine.
    """

    def __init__(self, settings: MotionSettings | None = None) -> None:
        self.settings = settings or MotionSettings()
        self.moving = False  # the hysteresis state: True between "on" and "off"
        self._above_since: float | None = None  # when the speed reached floor_kmh
        self._last_speed: tuple[float, float] | None = None  # (t, km/h) of the last LIVE
        self._last_t: float | None = None
        self.seconds: dict[Motion, float] = {}  # time per state, for the report
        self.step = MotionStep(Motion.NO_SOURCE, None, True, None)

    def update(self, t: float, sample: VehicleSample) -> MotionStep:
        if self._last_t is not None:  # the time since the last frame belongs to its state
            state = self.step.motion
            self.seconds[state] = self.seconds.get(state, 0.0) + max(0.0, t - self._last_t)
        self._last_t = t
        self.step = self._decide(t, sample)
        return self.step

    def _decide(self, t: float, sample: VehicleSample) -> MotionStep:
        s = self.settings
        status = sample.status
        if status == VehicleStatus.NONE:
            return MotionStep(Motion.NO_SOURCE, None, True, None)
        if status == VehicleStatus.CAR_OFF:
            self._park()
            return MotionStep(Motion.OFF, 0.0, False, 0.0)
        if status == VehicleStatus.LIVE and sample.speed_kmh is not None:
            self._last_speed = (t, sample.speed_kmh)
            return self._known(t, sample.speed_kmh, held=False)
        if status == VehicleStatus.CONNECTING and sample.starting:
            self._park()
            return MotionStep(Motion.STARTING, 0.0, True, 0.0)  # almost certainly parked
        # CONNECTING after the grace time, or LOST: no answer for a while.
        last = self._last_speed
        if last is not None and t - last[0] <= s.hold_s:
            return self._known(t, last[1], held=True)
        self._park()
        quiet = s.unknown_speed == "quiet"
        return MotionStep(Motion.UNKNOWN, 0.0 if quiet else None, True, None)

    def _known(self, t: float, kmh: float, held: bool) -> MotionStep:
        """A known speed (live or held) through the two thresholds and the start time."""
        s = self.settings
        if self.moving:
            if kmh < s.stop_kmh:
                self._park()
        elif kmh >= s.floor_kmh:
            if self._above_since is None:
                self._above_since = t
            if t - self._above_since >= s.start_s - 1e-6:
                self.moving = True
        else:
            self._above_since = None
        if not self.moving:
            return MotionStep(Motion.PARKED, 0.0, True, kmh, held)
        # Moving, maybe in the hysteresis band (7 to 10 km/h): count as at least the floor,
        # so a rule with a 10 km/h minimum stays on while the gate is open.
        return MotionStep(Motion.MOVING, max(kmh, s.floor_kmh), True, kmh, held)

    def _park(self) -> None:
        self.moving = False
        self._above_since = None

    def summary(self) -> str:
        """'moving 812.0 s, parked 301.5 s, unknown 30.2 s' - time per state, longest first."""
        parts = [
            f"{state.value.lower().replace('_', ' ')} {seconds:.1f} s"
            for state, seconds in sorted(self.seconds.items(), key=lambda kv: -kv[1])
            if seconds > 0
        ]
        return ", ".join(parts) or "no time measured"
