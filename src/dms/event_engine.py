"""The event engine: turns conditions into events and alerts, with rules (Stages 5 and 6).

    DriverState.conditions (Stages 3-4), speed and car on/off (Stage 6, from the OBD port)
          |
          v
    EventEngine.update(t, conditions, speed_kmh, car_on)
          |   for each rule: is it "on"?  = the car is on, its condition is active, the car
          |                                 is fast enough, and no better explanation is active
          v
    RuleMachine, one per rule - a small STATE MACHINE with three phases:

            on                       off                        clear_s passed
      IDLE ------> ACTIVE  <-------------------->  CLEARING  ------------------> IDLE
      (no event)   (event open:  on (same event)   (waiting: did it really end?)  (event
                    alerts due)                                                    closed)

          |   each machine says which alert it WANTS now (first, repeat, escalated)
          v
    the arbiter: at most ONE alert per moment - the most severe - and at least
    min_alert_gap_s between two alerts (a MORE severe alert, or a CRITICAL one, never waits)
          |
          v
    EngineStep: events started, events ended, the alert to play --> Stage 7 (sound),
                                                                  Stage 8 (video clips)

A state machine is the professional answer to "it depends on what happened before": the
same input (phone seen) means "start an event" in IDLE, "nothing new" in ACTIVE and "it
came back - same event" in CLEARING. Every phase and every move between phases is
written down, so every behaviour can be tested.

The engine never reads a clock: time comes in with every update. Tests feed invented times,
and event_replay.py can replay a recorded drive in a fraction of a second.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum

from dms.driver_state import Condition
from dms.event_rules import EventRule, EventSettings, Severity

TIME_EPSILON = 1e-6  # frame times are floats: 6.0 - 4.0 may come out as 1.9999999999


class Phase(StrEnum):
    IDLE = "idle"  # no event
    ACTIVE = "active"  # an event is open and its condition is on
    CLEARING = "clearing"  # the condition went off; waiting clear_s before ending the event


@dataclass
class Event:
    """One event, from start to end. The engine creates and updates it: read, don't change."""

    number: int  # 1, 2, 3 ... in order of starting, for this whole run
    condition: Condition
    start_t: float  # seconds since the first frame
    first_severity: Severity  # at the start (already raised for a repeat offender)
    severity: Severity  # now (raised again if it escalated while it lasted)
    speed_kmh: float | None  # at the start; None = unknown (no source, or lost)
    notes: list[str] = field(default_factory=list)  # why it is as it is, in words
    escalated: bool = False  # True once it went up a level while it lasted
    end_t: float | None = None  # when the condition went off for good; None = still open
    alert_times: list[float] = field(default_factory=list)
    alert_reasons: list[str] = field(default_factory=list)

    @property
    def is_open(self) -> bool:
        return self.end_t is None

    def duration_s(self, now: float) -> float:
        """How long it lasted - or has lasted so far, if it is still open."""
        end = self.end_t if self.end_t is not None else now
        return end - self.start_t

    @property
    def alerts(self) -> int:
        return len(self.alert_times)


@dataclass(frozen=True)
class Alert:
    """One alert to give the driver now. Stage 7 turns it into a sound."""

    t: float
    event: int  # the event's number
    condition: Condition
    severity: Severity
    reason: str  # "first", "repeat", "escalated: ...", ...


@dataclass(frozen=True)
class EngineStep:
    """What changed in one update."""

    t: float
    started: tuple[Event, ...] = ()
    ended: tuple[Event, ...] = ()
    alert: Alert | None = None

    @property
    def quiet(self) -> bool:
        return not (self.started or self.ended or self.alert)


# The alerts that REMIND of an event already announced (or silenced by its cooldown)
REMINDER_REASONS = frozenset({"repeat", "still on after cooldown"})


class RuleMachine:
    """The state machine of ONE rule (see the diagram at the top of this file)."""

    def __init__(self, rule: EventRule) -> None:
        self.rule = rule
        self.phase = Phase.IDLE
        self.event: Event | None = None
        self._off_since: float | None = None  # when the condition went off (CLEARING)
        self._last_alert_t: float | None = None  # the last alert of this rule, any event
        self._starts: deque[float] = deque()  # start times inside repeat_window_s
        self._due_t: float | None = None  # when the next alert of this event is due
        self._due_reason = ""

    # --- the moves between phases --------------------------------------------------

    def step(
        self, t: float, on: bool, speed_kmh: float | None, number: int
    ) -> tuple[Event | None, Event | None]:
        """Move the machine for this moment. Returns (started event, ended event).

        `number` is the number a new event would get (the engine counts for all rules).
        """
        started = ended = None
        if self.phase == Phase.IDLE:
            if on:
                started = self._start(t, speed_kmh, number)
                self.phase = Phase.ACTIVE
        elif self.phase == Phase.ACTIVE:
            if not on:
                self._off_since = t
                self.phase = Phase.CLEARING
        elif self.phase == Phase.CLEARING:
            assert self._off_since is not None
            if on:  # it came back before clear_s: the SAME event goes on
                self._off_since = None
                self.phase = Phase.ACTIVE
            elif t - self._off_since >= self.rule.clear_s - TIME_EPSILON:
                ended = self._end(self._off_since)
        if self.phase == Phase.ACTIVE:
            self._maybe_escalate(t)
        return started, ended

    def _start(self, t: float, speed_kmh: float | None, number: int) -> Event:
        rule = self.rule
        severity, notes = rule.severity, []
        # Repeat offender: count this event together with the recent ones of this rule.
        self._starts.append(t)
        while self._starts[0] < t - rule.repeat_window_s:
            self._starts.popleft()
        offender = rule.repeat_count is not None and len(self._starts) >= rule.repeat_count
        if offender:
            severity = severity.raised()
            minutes = rule.repeat_window_s / 60
            notes.append(f"repeat offender: {len(self._starts)} in {minutes:g} min")
        self.event = Event(number, rule.condition, t, severity, severity, speed_kmh, notes)

        # Plan the first alert: now, later (cooldown), or never (INFO).
        self._due_t, self._due_reason = None, ""
        if severity == Severity.INFO:
            notes.append("recorded only (info)")
        elif self._in_cooldown(t) and not offender:
            how_long = "once per trip" if math.isinf(rule.cooldown_s) else f"{rule.cooldown_s:g} s"
            notes.append(f"cooldown: start alert silenced ({how_long})")
            if rule.repeat_s is not None:  # still going later: then it does alert
                self._due_t, self._due_reason = t + rule.repeat_s, "still on after cooldown"
        else:
            self._due_t, self._due_reason = t, "repeat offender" if offender else "first"
        return self.event

    def _end(self, end_t: float) -> Event:
        assert self.event is not None
        event = self.event
        event.end_t = end_t  # when the condition really went off, not clear_s later
        self.event, self._off_since, self._due_t = None, None, None
        self.phase = Phase.IDLE
        return event

    def _in_cooldown(self, t: float) -> bool:
        last = self._last_alert_t
        return last is not None and t - last < self.rule.cooldown_s - TIME_EPSILON

    def _maybe_escalate(self, t: float) -> None:
        """Still on escalate_after_s after the start: one level up, and alert at once."""
        event, after = self.event, self.rule.escalate_after_s
        if event is None or after is None or event.escalated:  # at most once per event
            return
        if t - event.start_t >= after - TIME_EPSILON:
            event.escalated = True
            event.severity = event.severity.raised()
            event.notes.append(f"escalated: still on after {after:g} s")
            self._due_t, self._due_reason = t, f"escalated: still on after {after:g} s"

    # --- alerts --------------------------------------------------------------------

    def wanted_alert(self, t: float, fresh: frozenset[Condition] | None = None) -> Alert | None:
        """The alert this rule wants to give now, or None. Only while the condition is on.

        fresh (update 0.7.8): the conditions whose evidence was seen just now (None = not
        known: every condition counts as fresh, as before 0.7.8). A rule with
        reminders_need_fresh keeps a reminder WAITING until its condition is fresh again -
        the event goes on, the reminder sounds at the next real sighting.
        """
        event = self.event
        if self.phase != Phase.ACTIVE or event is None or self._due_t is None:
            return None
        if t < self._due_t - TIME_EPSILON or event.severity == Severity.INFO:
            return None
        reminder = self._due_reason in REMINDER_REASONS
        if reminder and self.rule.reminders_need_fresh and fresh is not None:
            if self.rule.condition not in fresh:
                return None
        return Alert(t, event.number, event.condition, event.severity, self._due_reason)

    def alert_given(self, alert: Alert) -> None:
        """The arbiter played our alert: remember it and plan the next repeat."""
        assert self.event is not None
        self.event.alert_times.append(alert.t)
        self.event.alert_reasons.append(alert.reason)
        self._last_alert_t = alert.t
        repeat = self.rule.repeat_s
        self._due_t = None if repeat is None else alert.t + repeat
        self._due_reason = "repeat"

    def close(self, t: float) -> Event | None:
        """The run stops: end an open event now (or when its condition went off)."""
        if self.event is None:
            return None
        return self._end(self._off_since if self._off_since is not None else t)


class EventEngine:
    """Feed it the active conditions of every frame, in time order; it returns an EngineStep.

    One engine = one journey: cooldowns, "once per trip" and repeat-offender counts all
    start from zero with a new engine.
    """

    def __init__(self, settings: EventSettings | None = None) -> None:
        self.settings = settings or EventSettings()
        self.machines = [RuleMachine(rule) for rule in self.settings.rules]
        self.events: list[Event] = []  # every event of the journey, in starting order
        self.alerts: list[Alert] = []  # every alert given
        self._last_alert: Alert | None = None
        self._last_t: float | None = None

    def update(
        self,
        t: float,
        conditions: frozenset[Condition],
        speed_kmh: float | None = None,
        car_on: bool = True,
        fresh: frozenset[Condition] | None = None,
        engine_running: bool = False,
    ) -> EngineStep:
        """speed_kmh None = unknown. car_on False = we KNOW the car is off (Stage 6).
        fresh (update 0.7.8): conditions seen just now; None = unknown (all fresh).
        engine_running (drive-12 fix): the car ANSWERS with a speed - its engine runs, even
        standing still. Rules with when_stopped count then below their minimum speed."""
        if self._last_t is not None and t < self._last_t:
            raise ValueError(f"time went backwards: {t} after {self._last_t}")
        self._last_t = t
        started, ended = [], []
        for machine in self.machines:
            # An event already open stays on down to speed_margin_kmh below its minimum: a
            # speed wobbling around 20 km/h must not end and restart a distraction event.
            going = machine.phase != Phase.IDLE
            on = self.is_on(machine.rule, conditions, speed_kmh, car_on, going, engine_running)
            new, old = machine.step(t, on, speed_kmh, len(self.events) + 1)
            if new is not None:
                self.events.append(new)
                started.append(new)
            if old is not None:
                ended.append(old)
        alert = self._arbitrate(t, fresh)
        return EngineStep(t, tuple(started), tuple(ended), alert)

    def is_on(
        self,
        rule: EventRule,
        conditions: frozenset[Condition],
        speed_kmh: float | None,
        car_on: bool = True,
        going: bool = False,
        engine_running: bool = False,
    ) -> bool:
        """Does this rule's condition count right now? going = its event is already open."""
        if not car_on:  # Stage 6: a switched-off car makes no events at all, at any speed
            return False
        if rule.condition not in conditions:
            return False
        if rule.quiet_while & conditions:  # a better explanation is active
            return False
        if speed_kmh is None:
            return self.settings.unknown_speed_is_moving
        if rule.when_stopped and engine_running:  # drive-12 fix: engine on, any speed
            return True
        if speed_kmh <= 0.0 and rule.min_speed_kmh > 0.0:
            return False  # parked (the motion gate says 0): never, not even with the margin
        margin = self.settings.speed_margin_kmh if going else 0.0
        return speed_kmh >= rule.min_speed_kmh - margin

    def _arbitrate(self, t: float, fresh: frozenset[Condition] | None = None) -> Alert | None:
        """Pick at most one alert: the most severe wanted one, if the gap allows it.

        The gap only holds back alerts that are not more serious than the last one: a
        microsleep warning must never wait because a smoking reminder just played.
        """
        wanted = [(m, a) for m in self.machines if (a := m.wanted_alert(t, fresh)) is not None]
        if not wanted:
            return None
        # Most severe first; on a tie, the older event (smaller number) first.
        machine, alert = max(wanted, key=lambda pair: (pair[1].severity, -pair[1].event))
        last = self._last_alert
        gap_ok = last is None or t - last.t >= self.settings.min_alert_gap_s - TIME_EPSILON
        more_serious = last is None or alert.severity > last.severity
        if not (gap_ok or more_serious or alert.severity == Severity.CRITICAL):
            return None  # it stays wanted and plays as soon as the gap allows
        machine.alert_given(alert)
        self.alerts.append(alert)
        self._last_alert = alert
        return alert

    def open_events(self) -> list[Event]:
        return [event for event in self.events if event.is_open]

    def close(self, t: float) -> list[Event]:
        """End every open event (the run stops at t). Returns the events it ended."""
        return [event for m in self.machines if (event := m.close(t)) is not None]


# ---------------------------------------------------------------------------------------
# Text, for the terminal and the report
# ---------------------------------------------------------------------------------------


def step_lines(step: EngineStep) -> list[str]:
    """One line per thing that happened in this step (empty list if nothing did)."""
    lines = []
    for e in step.started:
        lines.append(f"  {step.t:7.2f} s   # {e.number} {e.condition} started ({e.severity})")
    if step.alert is not None:
        a = step.alert
        lines.append(f"  {step.t:7.2f} s   # {a.event} ALERT {a.severity} - {a.reason}")
    for e in step.ended:
        lines.append(
            f"  {step.t:7.2f} s   # {e.number} {e.condition} ended after "
            f"{e.duration_s(step.t):.1f} s, {plural(e.alerts, 'alert')}"
        )
    return lines


def plural(count: int, word: str) -> str:
    """'1 event', '2 events', '0 events'."""
    return f"{count} {word}" + ("" if count == 1 else "s")


def summary_counts(events: list[Event]) -> dict[Condition, tuple[int, int]]:
    """For each condition with events: (number of events, number of alerts)."""
    counts: dict[Condition, tuple[int, int]] = {}
    for e in events:
        n, alerts = counts.get(e.condition, (0, 0))
        counts[e.condition] = (n + 1, alerts + e.alerts)
    return counts


def alert_line(alerts: list[Alert]) -> str:
    """'7 - warning 4, urgent 1, critical 2' (only the severities that occurred)."""
    if not alerts:
        return "none"
    parts = []
    for severity in Severity:
        n = sum(1 for a in alerts if a.severity == severity)
        if n:
            parts.append(f"{severity} {n}")
    return f"{len(alerts)} - " + ", ".join(parts)
