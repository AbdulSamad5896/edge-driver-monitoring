"""Automated tests for dms.motion: the speed gate between the vehicle and the event engine.

Every test feeds invented VehicleSamples at invented times, frame by frame (10 a second is
enough here), and checks what the gate decided.
"""

import pytest

from dms.driver_state import Condition
from dms.event_engine import EventEngine
from dms.motion import Motion, MotionGate, MotionSettings
from dms.vehicle import VehicleSample, VehicleStatus

LIVE, LOST = VehicleStatus.LIVE, VehicleStatus.LOST


def live(kmh):
    return VehicleSample(LIVE, kmh, 0.0)


def drive(gate, start, seconds, sample, fps=10):
    """Feed the same sample for `seconds`; return the last step."""
    step = None
    for n in range(round(seconds * fps)):
        step = gate.update(start + n / fps, sample)
    return step


def test_no_source_is_treated_as_moving_as_in_stage_5():
    step = MotionGate().update(0.0, VehicleSample(VehicleStatus.NONE))
    assert step.motion == Motion.NO_SOURCE and step.engine_speed_kmh is None
    assert step.alerts_allowed


def test_below_the_floor_no_alert_at_all():
    gate = MotionGate()
    step = drive(gate, 0, 10, live(9))  # creeping through a car park
    assert step.motion == Motion.PARKED and step.engine_speed_kmh == 0.0
    assert step.speed_kmh == 9 and not step.alerts_allowed


def test_the_gate_opens_after_two_seconds_at_the_floor():
    gate = MotionGate()
    assert drive(gate, 0, 1.9, live(12)).motion == Motion.PARKED  # not yet: 1.8 s
    step = drive(gate, 1.9, 0.2, live(12))
    assert step.motion == Motion.MOVING and step.engine_speed_kmh == 12


def test_a_short_roll_forward_stays_parked():
    gate = MotionGate()
    drive(gate, 0, 1.5, live(11))
    drive(gate, 1.5, 0.5, live(5))  # stopped again before 2 s: the timer starts over
    assert drive(gate, 2.0, 1.5, live(11)).motion == Motion.PARKED


def test_hysteresis_moving_down_to_seven():
    gate = MotionGate()
    drive(gate, 0, 3, live(30))
    step = drive(gate, 3, 2, live(8))  # slowing down for a junction: still moving
    assert step.motion == Motion.MOVING
    assert step.engine_speed_kmh == 10  # at least the floor while the gate is open
    step = drive(gate, 5, 1, live(6))
    assert step.motion == Motion.PARKED and step.engine_speed_kmh == 0.0


def test_a_lost_speed_is_held_then_quiet():
    gate = MotionGate()
    drive(gate, 0, 5, live(50))
    step = drive(gate, 5, 9.9, VehicleSample(LOST))  # up to hold_s: the last speed
    assert step.motion == Motion.MOVING and step.held and step.speed_kmh == 50
    assert "(held)" in step.describe()
    step = drive(gate, 15, 1, VehicleSample(LOST))
    assert step.motion == Motion.UNKNOWN and step.engine_speed_kmh == 0.0  # quiet
    assert step.speed_kmh is None and not step.alerts_allowed
    assert step.describe() == "speed unknown - quiet"


def test_unknown_can_mean_moving_if_you_choose_it():
    gate = MotionGate(MotionSettings(unknown_speed="moving"))
    step = gate.update(30.0, VehicleSample(VehicleStatus.CONNECTING, None, 30.0, False))
    assert step.motion == Motion.UNKNOWN and step.engine_speed_kmh is None
    assert step.alerts_allowed


def test_drive_3_a_source_that_never_answers_is_quiet():
    """The adapter failed for the whole drive: 20 s of grace, then unknown - quiet."""
    gate = MotionGate()
    starting = VehicleSample(VehicleStatus.CONNECTING, None, 1.0, True)
    assert gate.update(1.0, starting).motion == Motion.STARTING
    failed = VehicleSample(VehicleStatus.CONNECTING, None, 25.0, False)
    step = drive(gate, 25, 60, failed)
    assert step.motion == Motion.UNKNOWN and step.engine_speed_kmh == 0.0
    # ... and the event engine, given that, starts no event at all
    engine = EventEngine()
    engine.update(0.0, frozenset({Condition.DISTRACTED}), step.engine_speed_kmh, step.car_on)
    assert engine.events == []


def test_car_off():
    step = MotionGate().update(0.0, VehicleSample(VehicleStatus.CAR_OFF))
    assert step.motion == Motion.OFF and not step.car_on and not step.alerts_allowed


def test_the_summary_adds_up_the_time():
    gate = MotionGate()
    drive(gate, 0, 4, live(0))
    drive(gate, 4, 6, live(40))
    # parked: the 4 s at 0 km/h + the 2 s at 40 before the gate opened. Longest first.
    assert gate.summary() == "parked 6.0 s, moving 3.9 s"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"floor_kmh": -1}, "0 or more"),
        ({"stop_kmh": 12}, "not be above"),
        ({"hold_s": -1}, "0 or more"),
        ({"unknown_speed": "loud"}, "quiet, moving"),
    ],
)
def test_wrong_settings_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        MotionSettings(**kwargs)


def test_the_engine_keeps_an_open_event_through_a_speed_wobble():
    """21, 19, 22 km/h around a 20 km/h rule: ONE distraction event (speed_margin_kmh 3)."""
    engine = EventEngine()
    away = frozenset({Condition.DISTRACTED})
    t = 0.0
    for kmh in [21] * 10 + [19] * 10 + [22] * 10 + [18] * 10:
        engine.update(t, away, kmh)
        t += 0.1
    assert len(engine.events) == 1 and engine.events[0].is_open
    for _ in range(40):  # 16 km/h: more than 3 below 20 - the event ends after clear_s
        engine.update(t, away, 16)
        t += 0.1
    assert not engine.events[0].is_open
