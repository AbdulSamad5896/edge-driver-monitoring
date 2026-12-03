"""What the DMS knows about the car: moving, parked, switched off - or not known (Stage 6).

The speed comes from the car (through the OBD adapter) a few times a second, on its own
schedule; the camera asks 30 times a second. In between, readings get OLD - and an old
reading is not the speed now. VehicleTracker turns "what the adapter said, and when" into
one VehicleSample with one of five statuses:

    NONE        no speed source at all              -> unknown: treated as moving (Stage 5)
    CONNECTING  a source, but no answer from the car yet
                  - in the first connect_grace_s    -> treated as parked (just started)
                  - after that                      -> unknown
    LIVE        a speed reading at most max_age_s old              -> that speed
    CAR_OFF     the adapter answers, the car's computers do not     -> the car is off
    LOST        we had answers, but none for more than max_age_s    -> unknown again

Accuracy update: what "unknown" means for the alerts is decided by the motion gate
(motion.py): the last speed for a few seconds, then quiet - not "moving" any more.

The event engine gets two plain values from a sample (engine_speed_kmh and car_on), so it
never needs to know about adapters. Like the engine, the tracker never reads a clock: times
come in from outside, so every rule here is tested with invented times.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

TIME_EPSILON = 1e-6  # the same float allowance as event_engine.py


class VehicleStatus(StrEnum):
    NONE = "NONE"
    CONNECTING = "CONNECTING"
    LIVE = "LIVE"
    CAR_OFF = "CAR_OFF"
    LOST = "LOST"


@dataclass(frozen=True)
class VehicleSample:
    """What is known about the car at one moment."""

    status: VehicleStatus
    speed_kmh: float | None = None  # the reading, only while LIVE
    age_s: float | None = None  # how old the newest answer is (CONNECTING: time since start)
    starting: bool = False  # CONNECTING within connect_grace_s of the start

    @property
    def engine_speed_kmh(self) -> float | None:
        """The speed the event engine gets: a number, or None = unknown (treated as moving)."""
        if self.status == VehicleStatus.LIVE:
            return self.speed_kmh
        if self.status == VehicleStatus.CAR_OFF:
            return 0.0  # a switched-off car does not move
        if self.status == VehicleStatus.CONNECTING and self.starting:
            return 0.0  # just switched on: the car is almost certainly still parked
        return None

    @property
    def car_on(self) -> bool:
        """False only when we KNOW the car is off. Unknown is not off (see the lesson)."""
        return self.status != VehicleStatus.CAR_OFF

    def describe(self) -> str:
        """A few words for the terminal: '42 km/h', 'car off', 'speed lost' ..."""
        if self.status == VehicleStatus.LIVE:
            return f"{self.speed_kmh:g} km/h"
        return {
            VehicleStatus.NONE: "speed unknown",
            VehicleStatus.CONNECTING: "connecting",
            VehicleStatus.CAR_OFF: "car off",
            VehicleStatus.LOST: "speed lost",
        }[self.status]


UNKNOWN = VehicleSample(VehicleStatus.NONE)


@dataclass(frozen=True)
class VehicleSettings:
    """How old a reading may be, how many silences mean "off", how long to wait. Starting values."""

    # A reading older than this is not "now" any more. The adapter answers 5 to 10 times a
    # second, so 2 s means about 10 missed answers in a row - never one slow answer.
    max_age_s: float = 2.0
    # This many "no answer" replies in a row (and no speed in between) = the car is off.
    # One NO DATA can be a hiccup; three in a row, about 0.6 s, is the ignition.
    car_off_after: int = 3
    # Finding and setting up the adapter takes 2 to 10 s after power-up. Until the first
    # answer, but at most this long, the car counts as parked: a DMS that just started must
    # not nag a driver who is still buckling up. After that, unknown = moving (it failed).
    connect_grace_s: float = 20.0
    # Update 0.7.10 - drive 17: with the car off, each request takes about 3 s (the adapter
    # searches every protocol before it says UNABLE TO CONNECT), longer than max_age_s - so
    # "car off" flipped to "speed lost" and back 769 times in 40 minutes. Once the car is
    # known to be off, the last "no answer" counts for this long.
    off_hold_s: float = 8.0

    def __post_init__(self) -> None:
        if self.max_age_s <= 0:
            raise ValueError("max_age_s must be positive")
        if self.car_off_after < 1:
            raise ValueError("car_off_after must be 1 or more")
        if self.connect_grace_s < 0:
            raise ValueError("connect_grace_s must be 0 or more")


class VehicleTracker:
    """Collects what the adapter said, and when; sample(t) says what that means at time t.

    Not thread-safe by itself: ObdSpeedSource (speed_source.py) guards it with a lock.
    """

    def __init__(self, settings: VehicleSettings | None = None) -> None:
        self.settings = settings or VehicleSettings()
        self._start_t: float | None = None  # when the source started (for the grace)
        self._speed_kmh: float | None = None
        self._speed_t: float | None = None  # when the newest speed arrived
        self._silent_t: float | None = None  # when the newest "no answer" arrived
        self._silences = 0  # "no answer" replies in a row
        # Counters for the report and for obd_check
        self.readings = 0
        self.no_answers = 0
        self.connections = 0
        self.problems = 0
        self.last_problem = ""
        self.resets = 0  # update 0.7.10: adapter resets while the car was silent

    # --- facts, as they happen -----------------------------------------------------------

    def begin(self, t: float) -> None:
        """The source started at t: the grace period runs from here."""
        self._start_t = t

    def connected(self) -> None:
        self.connections += 1

    def speed(self, t: float, kmh: float) -> None:
        self._speed_kmh, self._speed_t = kmh, t
        self._silences = 0  # the car answered: it is on
        self.readings += 1

    def no_answer(self, t: float) -> None:
        self._silent_t = t
        self._silences += 1
        self.no_answers += 1

    def still_silent(self, t: float) -> None:
        """Update 0.7.10: the adapter was reset while the car was off - the car has still not
        answered, so "off" holds through the reset (no "lost" flicker, no new count)."""
        if self._silences >= self.settings.car_off_after:
            self._silent_t = t

    def problem(self, text: str) -> None:
        """Something went wrong (a timeout, a disconnect): remembered for the report.

        It changes no status by itself: the missing readings do that, through max_age_s.
        """
        self.problems += 1
        self.last_problem = text

    # --- what it means now ---------------------------------------------------------------

    def sample(self, t: float) -> VehicleSample:
        max_age = self.settings.max_age_s + TIME_EPSILON
        silent = self._silent_t
        if self._silences >= self.settings.car_off_after and silent is not None:
            hold = max(self.settings.off_hold_s, self.settings.max_age_s)  # 0.7.10: no flicker
            if t - silent <= hold + TIME_EPSILON:
                return VehicleSample(VehicleStatus.CAR_OFF, None, t - silent)
        if self._speed_t is not None and t - self._speed_t <= max_age:
            return VehicleSample(VehicleStatus.LIVE, self._speed_kmh, t - self._speed_t)
        if self._speed_t is None and self._silences < self.settings.car_off_after:
            # Nothing decisive heard yet. Just started, or has it been too long?
            since = None if self._start_t is None else t - self._start_t
            starting = since is not None and since < self.settings.connect_grace_s
            return VehicleSample(VehicleStatus.CONNECTING, None, since, starting)
        newest = max(x for x in (self._speed_t, silent) if x is not None)
        return VehicleSample(VehicleStatus.LOST, None, t - newest)


class VehicleLog:
    """Frame after frame: a line when the status changes, and time per status for the report."""

    def __init__(self) -> None:
        self.status: VehicleStatus | None = None
        self.starting = False
        self.seconds: dict[VehicleStatus, float] = {}
        self.times: dict[VehicleStatus, int] = {}  # how often each status began
        self.max_speed_kmh: float | None = None
        self._last_t: float | None = None

    def update(self, t: float, sample: VehicleSample) -> list[str]:
        if self._last_t is not None and self.status is not None:
            # The time since the previous frame belongs to the status of the previous frame.
            self.seconds[self.status] = self.seconds.get(self.status, 0.0) + t - self._last_t
        lines = []
        if (sample.status, sample.starting) != (self.status, self.starting):
            if sample.status != self.status:
                self.times[sample.status] = self.times.get(sample.status, 0) + 1
            if sample.status != VehicleStatus.NONE:  # no source: say nothing, as in Stage 5
                lines.append(f"  {t:7.2f} s   ~ {status_text(sample)}")
        if sample.speed_kmh is not None:
            self.max_speed_kmh = max(self.max_speed_kmh or 0.0, sample.speed_kmh)
        self.status, self.starting, self._last_t = sample.status, sample.starting, t
        return lines

    def summary(self) -> str:
        """'live 41.9 s (up to 60 km/h), car off 8.4 s, lost 2.0 s (1 x)' - or 'no source'."""
        parts = []
        for status in VehicleStatus:
            if status == VehicleStatus.NONE or status not in self.times:
                continue
            part = f"{status.value.lower().replace('_', ' ')} {self.seconds.get(status, 0.0):.1f} s"
            if status == VehicleStatus.LIVE and self.max_speed_kmh is not None:
                part += f" (up to {self.max_speed_kmh:g} km/h)"
            if status == VehicleStatus.LOST:
                part += f" ({self.times[status]} x)"
            parts.append(part)
        return ", ".join(parts) or "no source - speed unknown"


def status_text(sample: VehicleSample) -> str:
    """The text after ~ in the terminal when the status changes."""
    s = sample.status
    if s == VehicleStatus.LIVE:
        return f"speed LIVE: {sample.speed_kmh:g} km/h"
    if s == VehicleStatus.CAR_OFF:
        return "speed CAR_OFF: the adapter answers, the car does not (ignition off)"
    if s == VehicleStatus.LOST:
        age = 0.0 if sample.age_s is None else sample.age_s
        return f"speed LOST: no answer for {age:.1f} s"  # what it means: motion.py
    if s == VehicleStatus.CONNECTING and sample.starting:
        return "speed CONNECTING: no answer from the car yet - treated as parked for now"
    if s == VehicleStatus.CONNECTING:
        return "speed CONNECTING: still no answer from the car"  # what it means: motion.py
    return "speed NONE"
