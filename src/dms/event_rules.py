"""The rules of the event engine: when a condition becomes an event, and how loudly (Stage 5).

Stages 3 and 4 say WHAT IS TRUE NOW ("the driver is on the phone"). Stage 5 decides what to
DO about it, and this file holds every decision as data, one EventRule per Condition:

    severity        how serious: INFO (record only), WARNING, URGENT, CRITICAL
    min_speed_kmh   only while the car moves at least this fast (speed arrives in Stage 6)
    clear_s         the condition must be gone this long before its event ends
    cooldown_s      after an alert, the next event of this kind starts silently for this long
    repeat_s        while the event lasts, alert again every repeat_s seconds
    escalate_after_s  still going this long after it started: one severity level up
    repeat_count    the Nth event within repeat_window_s ("repeat offender"): one level up
    quiet_while     no event while one of these conditions explains it better

Where the starting values come from:

    Euro NCAP, Safe Driving - Driver Engagement protocol v1.2 (sections 1.3 to 1.4):
        warnings from 20 km/h for distraction, phone use, microsleep and sleep; from
        50 km/h for drowsiness; microsleep and sleep warnings more urgent than others;
        "unresponsive" = gaze not back on the road 3 s after a distraction warning;
        "system not working" (face lost) told to the driver audibly once per journey;
        transient interventions end 2 s or more after the state ends.
    EU Regulation 2023/2590 (ADDW, Advanced Driver Distraction Warning):
        active from 20 km/h; the warning continues while the distraction lasts and may
        escalate.
    UN Regulation No. 16 (seat-belt reminder): the audible warning must start by 25 km/h
        at the latest and last at least 30 s.
    Samsara's Distracted Driving Detection settings: only one event when phone use and
        inattention happen together; a single yawn is not an alert.

They are starting values, like Stage 3's thresholds. Stage 9 loads them from a file.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from enum import IntEnum

from dms.driver_state import Condition


class Severity(IntEnum):
    """How serious an event is. An IntEnum member IS a number, so severities compare: <, max."""

    INFO = 0  # recorded for the fleet manager, never a sound in the cab
    WARNING = 1  # a warning sound
    URGENT = 2  # a louder, more insistent warning
    CRITICAL = 3  # the driver may be asleep or not responding: the strongest alarm

    def raised(self) -> Severity:
        """One level higher, but never above CRITICAL."""
        return Severity(min(self + 1, Severity.CRITICAL))

    def __str__(self) -> str:
        return self.name.lower()


@dataclass(frozen=True)
class EventRule:
    """How one Condition turns into events and alerts (see the top of this file)."""

    condition: Condition
    severity: Severity
    min_speed_kmh: float = 0.0
    clear_s: float = 2.0
    cooldown_s: float = 0.0
    repeat_s: float | None = None  # None = one alert per event
    escalate_after_s: float | None = None  # None = never escalates while it lasts
    repeat_count: int | None = None  # None = no repeat-offender rule
    repeat_window_s: float = 600.0
    quiet_while: frozenset[Condition] = frozenset()
    # Update 0.7.8: reminders (repeats) only while the evidence is FRESH - the engine is
    # told which conditions were really seen just now (EventEngine.update's `fresh`). The
    # first alert of an event is unchanged.
    reminders_need_fresh: bool = False
    # Drive-12 fix: also below min_speed_kmh - stopped, idling - while the car ANSWERS with
    # a speed (its engine runs). Never with the car off or its speed unknown.
    when_stopped: bool = False

    def __post_init__(self) -> None:
        """Refuse impossible values at once, with a clear message (fail fast)."""
        problems = []
        if self.min_speed_kmh < 0:
            problems.append("min_speed_kmh must be 0 or more")
        if self.clear_s < 0 or self.cooldown_s < 0:
            problems.append("clear_s and cooldown_s must be 0 or more")
        if self.repeat_s is not None and self.repeat_s <= 0:
            problems.append("repeat_s must be positive (or None)")
        if self.escalate_after_s is not None and self.escalate_after_s <= 0:
            problems.append("escalate_after_s must be positive (or None)")
        if self.repeat_count is not None and self.repeat_count < 2:
            problems.append("repeat_count must be 2 or more (or None)")
        if self.repeat_window_s <= 0:
            problems.append("repeat_window_s must be positive")
        if self.condition in self.quiet_while:
            problems.append("a condition cannot be quiet while itself")
        if problems:
            raise ValueError(f"rule for {self.condition}: " + "; ".join(problems))


ONCE_PER_TRIP = math.inf  # a cooldown that never runs out: one audible alert per journey

DEFAULT_RULES: tuple[EventRule, ...] = (
    # Eyes closed 3 s or more: the most dangerous state. Repeat the alarm until they open.
    EventRule(Condition.SLEEP, Severity.CRITICAL, min_speed_kmh=20, repeat_s=2.0),
    # Eyes closed 1 to 3 s. The second one within 10 minutes is critical.
    EventRule(
        Condition.MICROSLEEP,
        Severity.URGENT,
        min_speed_kmh=20,
        repeat_count=2,
        quiet_while=frozenset({Condition.SLEEP}),
    ),
    # PERCLOS too high: tired. A reminder to take a break, at most every 10 minutes.
    EventRule(
        Condition.DROWSY,
        Severity.WARNING,
        min_speed_kmh=50,
        clear_s=10.0,
        cooldown_s=600.0,
        repeat_s=300.0,
    ),
    # One yawn is only recorded. The third within 10 minutes is a fatigue warning.
    EventRule(Condition.YAWNING, Severity.INFO, min_speed_kmh=20, repeat_count=3),
    # Looking away 3 s: warn, repeat while it lasts, and escalate if the driver does not
    # look back within 3 s of the warning (Euro NCAP's "unresponsive"). Drive-7 update
    # (0.7.7): repeat every 6 s, not 3 - 4 alerts in 9 s was more noise than help (now 3:
    # the warning, the louder one at 3 s, a reminder at 9 s).
    EventRule(
        Condition.DISTRACTED,
        Severity.WARNING,
        min_speed_kmh=20,
        cooldown_s=10.0,
        repeat_s=6.0,
        escalate_after_s=3.0,
        repeat_count=3,
        quiet_while=frozenset({Condition.PHONE_USE}),
    ),
    # Many short glances. Not a second event while a long distraction or the phone runs.
    EventRule(
        Condition.ATTENTION_SHARING,
        Severity.WARNING,
        min_speed_kmh=20,
        cooldown_s=30.0,
        repeat_count=3,
        quiet_while=frozenset({Condition.DISTRACTED, Condition.PHONE_USE}),
    ),
    # A phone in the hand: warn, repeat every 5 s, louder after 10 s. The 3rd in 10 min: urgent.
    EventRule(
        Condition.PHONE_USE,
        Severity.WARNING,
        min_speed_kmh=20,
        cooldown_s=30.0,
        repeat_s=5.0,
        escalate_after_s=10.0,
        repeat_count=3,
    ),
    # Company policy. Drive-12 fix (0.7.8): whenever the ENGINE RUNS - also at a red light
    # or idling (when_stopped); never with the car switched off or its speed unknown.
    # Smoke in the cab is the same at 0 km/h: the policy is about the cab, not the speed.
    # Drive-7 update (0.7.7), your choice: a reminder every 25 s while you are still
    # smoking. The SMOKING condition itself now lasts as long as the cigarette keeps
    # showing up (behaviours.py: 6 % of 30 s on, below 2 % off), so clear_s 10 is enough.
    EventRule(
        Condition.SMOKING,
        Severity.WARNING,
        min_speed_kmh=10,
        when_stopped=True,
        clear_s=10.0,
        cooldown_s=25.0,
        repeat_s=25.0,
        # Update 0.7.8: a reminder only if the cigarette was seen in the last 5 s. Before,
        # the 25 s reminder often sounded 15-29 s after the last puff (drives 8 to 11).
        reminders_need_fresh=True,
    ),
    # A seatbelt reminder: from 25 km/h, every 30 s, louder after a minute.
    EventRule(
        Condition.NO_SEATBELT,
        Severity.WARNING,
        min_speed_kmh=25,
        clear_s=3.0,
        cooldown_s=60.0,
        repeat_s=30.0,
        escalate_after_s=60.0,
    ),
    # The DMS cannot see the driver: say so once per journey, record every time.
    EventRule(Condition.FACE_LOST, Severity.WARNING, min_speed_kmh=10, cooldown_s=ONCE_PER_TRIP),
)


@dataclass(frozen=True)
class EventSettings:
    """All rules, plus the two settings that concern every rule at once."""

    rules: tuple[EventRule, ...] = DEFAULT_RULES
    # Two alerts at least this far apart, so the driver can tell them apart. A MORE serious
    # alert never waits, nor does a CRITICAL one. A waiting alert plays as soon as the gap
    # allows - unless its condition has ended by then.
    min_alert_gap_s: float = 2.0
    # Until Stage 6 reads the real speed, the speed is unknown. True = behave as if moving.
    # (Accuracy update: with a speed source, the motion gate decides what unknown means -
    # it hands the engine 0 km/h for "quiet". None reaches the engine only without one.)
    unknown_speed_is_moving: bool = True
    # Accuracy update: an event already open stays on down to this far below its rule's
    # minimum speed - so 21, 19, 22 km/h is one event, not three.
    speed_margin_kmh: float = 3.0

    def __post_init__(self) -> None:
        conditions = [rule.condition for rule in self.rules]
        repeated = sorted({c for c in conditions if conditions.count(c) > 1})
        if repeated:
            raise ValueError(f"more than one rule for {', '.join(repeated)}")
        if self.min_alert_gap_s < 0:
            raise ValueError("min_alert_gap_s must be 0 or more")
        if self.speed_margin_kmh < 0:
            raise ValueError("speed_margin_kmh must be 0 or more")

    def recorded_only(self, condition: Condition) -> EventSettings:
        """The same settings, with this condition's rule turned into INFO: its events are
        still recorded (CSV, events file, chart) but never make a sound. Belt update: what
        driver_monitor does to NO_SEATBELT until a belt checker has passed its test.
        No escalation and no repeat offender either: either would raise INFO to WARNING."""
        quiet = {"severity": Severity.INFO, "escalate_after_s": None, "repeat_count": None}
        rules = tuple(
            dataclasses.replace(rule, **quiet)  # ** hands the dict over as keyword arguments
            if rule.condition == condition
            else rule
            for rule in self.rules
        )
        return dataclasses.replace(self, rules=rules)

    def quiet_eyes(self) -> EventSettings:
        """MICROSLEEP and DROWSY recorded only (update 0.7.8). The eye-openness measure
        (EAR) cannot tell closed eyes from lowered or squinting ones in your car: in your
        calibrations, eyes closed gave 0.166 and looking at the gauges 0.165. Drives 8, 9
        and 11 had 18 false microsleep alarms. SLEEP (closed 3 s and more) still sounds -
        it never fired falsely. The eye model (0.7.9) brings the other two back."""
        return self.recorded_only(Condition.MICROSLEEP).recorded_only(Condition.DROWSY)

    def rule_for(self, condition: Condition) -> EventRule | None:
        """The rule of this condition, or None if it has none (then it makes no events)."""
        for rule in self.rules:
            if rule.condition == condition:
                return rule
        return None
