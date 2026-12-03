"""Automated tests for dms.event_engine: the state machine and the arbiter (Stage 5).

Stage 6 added the car_on gate: the last three tests of "what counts as on".

Every test invents its own times and conditions, so each behaviour is checked on its own,
in microseconds, with no camera and no models.
"""

import pytest

from dms.driver_state import Condition
from dms.event_engine import (
    EventEngine,
    Phase,
    alert_line,
    plural,
    step_lines,
    summary_counts,
)
from dms.event_rules import ONCE_PER_TRIP, EventRule, EventSettings, Severity

PHONE, SMOKE, SLEEP = Condition.PHONE_USE, Condition.SMOKING, Condition.SLEEP
NONE = frozenset()


def engine_with(*rules, gap=0.0, unknown_moving=True):
    return EventEngine(EventSettings(rules, gap, unknown_moving))


def drive(engine, timeline, until, dt=0.1, speed=None):
    """Feed the engine every dt seconds. timeline(t) -> the active conditions at time t."""
    steps = []
    for n in range(round(until / dt) + 1):
        t = round(n * dt, 6)
        steps.append(engine.update(t, frozenset(timeline(t)), speed))
    return steps


def alerts_of(steps):
    return [(round(s.alert.t, 3), s.alert.reason) for s in steps if s.alert is not None]


def phone_between(*spans):
    return lambda t: {PHONE} if any(a <= t < b for a, b in spans) else set()


# --- the phases ----------------------------------------------------------------------


def test_an_event_starts_alerts_and_ends_through_the_three_phases():
    engine = engine_with(EventRule(PHONE, Severity.WARNING, clear_s=1.0))
    machine = engine.machines[0]
    assert machine.phase == Phase.IDLE
    step = engine.update(1.0, frozenset({PHONE}))
    assert machine.phase == Phase.ACTIVE
    assert [e.number for e in step.started] == [1] and step.alert.reason == "first"
    engine.update(2.0, NONE)
    assert machine.phase == Phase.CLEARING
    assert engine.update(2.5, NONE).quiet  # 0.5 s of the 1 s clear time: nothing yet
    step = engine.update(3.0, NONE)
    assert machine.phase == Phase.IDLE
    (event,) = step.ended
    # The event ends when the phone went away (2.0 s), not when we were sure (3.0 s).
    assert (event.start_t, event.end_t, event.alerts) == (1.0, 2.0, 1)
    assert not event.is_open and event.duration_s(now=99) == 1.0


def test_a_short_gap_keeps_one_event_instead_of_two():
    engine = engine_with(EventRule(PHONE, Severity.WARNING, clear_s=2.0))
    drive(engine, phone_between((1, 4), (5, 8)), until=12)  # off for 1 s only
    assert len(engine.events) == 1
    assert (engine.events[0].start_t, engine.events[0].end_t) == (1.0, 8.0)


def test_a_long_gap_makes_two_events():
    engine = engine_with(EventRule(PHONE, Severity.WARNING, clear_s=2.0))
    drive(engine, phone_between((1, 4), (7, 8)), until=12)
    assert [(e.start_t, e.end_t) for e in engine.events] == [(1.0, 4.0), (7.0, 8.0)]


# --- alerts of one rule -----------------------------------------------------------------


def test_repeat_while_it_lasts():
    engine = engine_with(EventRule(PHONE, Severity.WARNING, repeat_s=3.0))
    steps = drive(engine, phone_between((1, 8)), until=10)
    assert alerts_of(steps) == [(1.0, "first"), (4.0, "repeat"), (7.0, "repeat")]


def test_no_repeat_alerts_while_clearing():
    engine = engine_with(EventRule(PHONE, Severity.WARNING, repeat_s=1.0, clear_s=5.0))
    steps = drive(engine, phone_between((1, 2.5)), until=6)
    assert alerts_of(steps) == [(1.0, "first"), (2.0, "repeat")]


def test_cooldown_silences_the_start_of_the_next_event():
    rule = EventRule(PHONE, Severity.WARNING, clear_s=1.0, cooldown_s=30.0)
    engine = engine_with(rule)
    steps = drive(engine, phone_between((1, 2), (10, 11), (40, 41)), until=45)
    assert alerts_of(steps) == [(1.0, "first"), (40.0, "first")]
    silent = engine.events[1]
    assert silent.alerts == 0 and "cooldown: start alert silenced (30 s)" in silent.notes


def test_still_on_after_a_silent_start_it_alerts_after_repeat_s():
    rule = EventRule(PHONE, Severity.WARNING, clear_s=1.0, cooldown_s=30.0, repeat_s=5.0)
    steps = drive(engine_with(rule), phone_between((1, 2), (10, 20)), until=22)
    assert alerts_of(steps) == [(1.0, "first"), (15.0, "still on after cooldown")]


def test_once_per_trip():
    rule = EventRule(Condition.FACE_LOST, Severity.WARNING, cooldown_s=ONCE_PER_TRIP)
    engine = engine_with(rule)
    lost = {Condition.FACE_LOST}
    steps = drive(engine, lambda t: lost if int(t) % 100 < 2 else set(), until=450, dt=0.5)
    assert len(engine.events) == 5 and alerts_of(steps) == [(0.0, "first")]
    assert "cooldown: start alert silenced (once per trip)" in engine.events[1].notes


def test_escalation_when_it_lasts_too_long_happens_once():
    rule = EventRule(PHONE, Severity.WARNING, repeat_s=4.0, escalate_after_s=3.0)
    engine = engine_with(rule)
    steps = drive(engine, phone_between((1, 12)), until=14)
    assert alerts_of(steps) == [
        (1.0, "first"),
        (4.0, "escalated: still on after 3 s"),  # at once, not at the next repeat
        (8.0, "repeat"),  # repeats now count from the escalated alert
    ]
    event = engine.events[0]
    assert event.escalated and event.first_severity == Severity.WARNING
    assert event.severity == Severity.URGENT
    severities = [s.alert.severity for s in steps if s.alert is not None]
    assert severities == [Severity.WARNING, Severity.URGENT, Severity.URGENT]


def test_repeat_offender_raises_severity_and_ignores_the_cooldown():
    rule = EventRule(PHONE, Severity.WARNING, clear_s=1, cooldown_s=60, repeat_count=3)
    engine = engine_with(rule)
    steps = drive(engine, phone_between((1, 2), (10, 11), (20, 21), (30, 31)), until=35)
    # 10 s: the 2nd event is silenced by the cooldown. 20 s: the 3rd is a repeat
    # offender, and that alerts even inside the cooldown. So is the 4th (4 in 10 min).
    assert alerts_of(steps) == [
        (1.0, "first"),
        (20.0, "repeat offender"),
        (30.0, "repeat offender"),
    ]
    third = engine.events[2]
    assert third.first_severity == Severity.URGENT
    assert third.notes == ["repeat offender: 3 in 10 min"]
    assert engine.events[1].notes == ["cooldown: start alert silenced (60 s)"]
    assert engine.events[3].notes == ["repeat offender: 4 in 10 min"]


def test_old_events_drop_out_of_the_repeat_window():
    rule = EventRule(PHONE, Severity.WARNING, clear_s=1, repeat_count=2, repeat_window_s=60)
    engine = engine_with(rule)
    drive(engine, phone_between((1, 2), (100, 101), (130, 131)), until=135, dt=0.5)
    firsts = [e.first_severity for e in engine.events]
    assert firsts == [Severity.WARNING, Severity.WARNING, Severity.URGENT]


def test_info_is_recorded_without_a_sound_until_it_repeats():
    yawn = Condition.YAWNING
    engine = engine_with(EventRule(yawn, Severity.INFO, clear_s=1, repeat_count=3))
    steps = drive(engine, lambda t: {yawn} if int(t) % 10 == 0 else set(), until=25, dt=0.5)
    assert [e.first_severity for e in engine.events] == [
        Severity.INFO,
        Severity.INFO,
        Severity.WARNING,
    ]
    assert alerts_of(steps) == [(20.0, "repeat offender")]
    assert engine.events[0].notes == ["recorded only (info)"]


# --- what counts as "on" ---------------------------------------------------------------


def test_quiet_while_a_better_explanation_is_active():
    distracted = Condition.DISTRACTED
    rules = (
        EventRule(PHONE, Severity.WARNING),
        EventRule(distracted, Severity.WARNING, quiet_while=frozenset({PHONE})),
    )
    engine = engine_with(*rules)
    drive(engine, lambda t: {PHONE, distracted} if t < 5 else {distracted}, until=8)
    assert [(e.condition, e.start_t) for e in engine.events] == [(PHONE, 0.0), (distracted, 5.0)]


def test_speed_below_the_rule_minimum_makes_no_event():
    rule = EventRule(PHONE, Severity.WARNING, min_speed_kmh=20)
    slow, fast = engine_with(rule), engine_with(rule)
    drive(slow, phone_between((1, 3)), until=4, speed=15.0)
    drive(fast, phone_between((1, 3)), until=4, speed=20.0)  # the minimum itself counts
    assert slow.events == []
    assert len(fast.events) == 1 and fast.events[0].speed_kmh == 20.0


def test_unknown_speed_follows_the_setting():
    rule = EventRule(PHONE, Severity.WARNING, min_speed_kmh=20)
    moving, parked = engine_with(rule), engine_with(rule, unknown_moving=False)
    drive(moving, phone_between((1, 3)), until=4)
    drive(parked, phone_between((1, 3)), until=4)
    assert len(moving.events) == 1 and moving.events[0].speed_kmh is None
    assert parked.events == []


def test_slowing_down_ends_the_event():
    engine = engine_with(EventRule(PHONE, Severity.WARNING, min_speed_kmh=20, clear_s=1))
    for n in range(100):
        t = n * 0.1
        engine.update(t, frozenset({PHONE}), 30.0 if t < 5 else 10.0)
    (event,) = engine.events
    assert event.end_t == pytest.approx(5.0)


def test_a_switched_off_car_makes_no_events_at_any_speed():
    engine = engine_with(EventRule(SMOKE, Severity.WARNING))  # min_speed_kmh 0: any speed
    for n in range(50):
        engine.update(n * 0.1, frozenset({SMOKE}), 0.0, car_on=False)
    assert engine.events == []
    assert engine.update(5.0, frozenset({SMOKE}), 0.0, car_on=True).alert is not None


def test_switching_the_car_off_ends_the_open_event():
    engine = engine_with(EventRule(SMOKE, Severity.WARNING, clear_s=1))
    for n in range(100):
        t = n * 0.1
        engine.update(t, frozenset({SMOKE}), 0.0, car_on=t < 5)
    (event,) = engine.events
    assert event.end_t == pytest.approx(5.0)  # off at 5 s: the event ends then


def test_car_on_is_the_default_so_stage_5_calls_still_work():
    engine = engine_with(EventRule(PHONE, Severity.WARNING))
    rule = engine.machines[0].rule
    assert engine.is_on(rule, frozenset({PHONE}), None)
    assert not engine.is_on(rule, frozenset({PHONE}), None, car_on=False)


# --- the arbiter: one alert at a time ----------------------------------------------------


def test_one_alert_per_moment_the_most_severe_first():
    rules = (EventRule(SMOKE, Severity.WARNING), EventRule(SLEEP, Severity.CRITICAL))
    engine = engine_with(*rules, gap=2.0)
    step = engine.update(1.0, frozenset({SMOKE, SLEEP}))
    assert len(step.started) == 2 and step.alert.condition == SLEEP
    assert engine.update(2.0, frozenset({SMOKE, SLEEP})).alert is None  # gap: 1 s only
    later = engine.update(3.0, frozenset({SMOKE, SLEEP}))
    assert later.alert.condition == SMOKE and later.alert.t == 3.0  # it waited, not lost


def test_a_more_serious_alert_does_not_wait_for_the_gap():
    rules = (
        EventRule(SMOKE, Severity.WARNING),
        EventRule(Condition.MICROSLEEP, Severity.URGENT),
        EventRule(PHONE, Severity.WARNING),
    )
    engine = engine_with(*rules, gap=5.0)
    assert engine.update(0.0, frozenset({SMOKE})).alert.condition == SMOKE
    assert engine.update(1.0, frozenset({SMOKE, PHONE})).alert is None  # same level: waits
    urgent = engine.update(2.0, frozenset({SMOKE, PHONE, Condition.MICROSLEEP})).alert
    assert urgent.condition == Condition.MICROSLEEP  # more serious: at once


def test_critical_never_waits():
    engine = engine_with(EventRule(SLEEP, Severity.CRITICAL, repeat_s=1.0), gap=10.0)
    steps = drive(engine, lambda t: {SLEEP}, until=3)
    assert [a for a, _ in alerts_of(steps)] == [0.0, 1.0, 2.0, 3.0]


def test_an_alert_still_waiting_when_its_event_ends_is_dropped():
    rules = (EventRule(SMOKE, Severity.WARNING), EventRule(PHONE, Severity.WARNING))
    engine = engine_with(*rules, gap=5.0)
    engine.update(0.0, frozenset({SMOKE}))
    steps = [engine.update(t, frozenset({PHONE} if t < 2 else set())) for t in (1, 2, 6)]
    assert all(step.alert is None for step in steps)  # phone off at 2 s, before the gap ends
    assert engine.events[1].alerts == 0


# --- odds and ends -----------------------------------------------------------------------


def test_time_must_not_go_backwards():
    engine = engine_with(EventRule(PHONE, Severity.WARNING))
    engine.update(5.0, NONE)
    with pytest.raises(ValueError, match="time went backwards"):
        engine.update(4.0, NONE)


def test_close_ends_the_open_events():
    engine = engine_with(EventRule(PHONE, Severity.WARNING), EventRule(SMOKE, Severity.WARNING))
    engine.update(1.0, frozenset({PHONE, SMOKE}))
    engine.update(2.0, frozenset({SMOKE}))  # phone off: clearing since 2.0
    assert len(engine.open_events()) == 2
    ended = engine.close(3.0)
    assert {(e.condition, e.end_t) for e in ended} == {(PHONE, 2.0), (SMOKE, 3.0)}
    assert engine.open_events() == [] and engine.close(4.0) == []


def test_a_condition_without_a_rule_is_ignored():
    engine = engine_with(EventRule(SMOKE, Severity.WARNING))
    assert engine.update(0.0, frozenset({SLEEP})).quiet and engine.events == []


def test_text_for_the_terminal():
    engine = engine_with(EventRule(PHONE, Severity.WARNING, clear_s=0.5))
    start = engine.update(1.0, frozenset({PHONE}))
    assert step_lines(start) == [
        "     1.00 s   # 1 PHONE_USE started (warning)",
        "     1.00 s   # 1 ALERT warning - first",
    ]
    engine.update(2.0, NONE)
    end = engine.update(2.5, NONE)
    assert step_lines(end) == ["     2.50 s   # 1 PHONE_USE ended after 1.0 s, 1 alert"]
    assert summary_counts(engine.events) == {PHONE: (1, 1)}
    assert alert_line(engine.alerts) == "1 - warning 1" and alert_line([]) == "none"
    assert (plural(1, "event"), plural(0, "alert")) == ("1 event", "0 alerts")
