"""Automated tests for dms.vehicle: what "LIVE", "CAR_OFF" and "LOST" mean, with invented times."""

import pytest

from dms.vehicle import (
    UNKNOWN,
    VehicleLog,
    VehicleSample,
    VehicleSettings,
    VehicleStatus,
    VehicleTracker,
    status_text,
)

LIVE, OFF, LOST = VehicleStatus.LIVE, VehicleStatus.CAR_OFF, VehicleStatus.LOST


def test_before_any_answer_it_is_connecting():
    tracker = VehicleTracker()
    assert tracker.sample(5.0).status == VehicleStatus.CONNECTING
    tracker.no_answer(5.0)  # one NO DATA is not decisive yet
    assert tracker.sample(5.1).status == VehicleStatus.CONNECTING


def test_just_started_counts_as_parked_but_only_for_the_grace_period():
    tracker = VehicleTracker(VehicleSettings(connect_grace_s=20.0))
    tracker.begin(100.0)
    early = tracker.sample(105.0)
    assert (early.status, early.starting, early.age_s) == (VehicleStatus.CONNECTING, True, 5.0)
    assert early.engine_speed_kmh == 0.0  # parked: no "moving" rules while buckling up
    late = tracker.sample(120.0)
    assert (late.status, late.starting) == (VehicleStatus.CONNECTING, False)
    assert late.engine_speed_kmh is None  # 20 s and still nothing: the source failed


def test_a_reading_is_live_for_max_age_then_lost():
    tracker = VehicleTracker(VehicleSettings(max_age_s=2.0))
    tracker.speed(10.0, 42)
    assert tracker.sample(10.5) == VehicleSample(LIVE, 42, 0.5)
    assert tracker.sample(12.0).status == LIVE  # exactly max_age still counts
    lost = tracker.sample(12.1)
    assert lost.status == LOST and lost.speed_kmh is None
    assert lost.age_s == pytest.approx(2.1)


def test_three_silences_in_a_row_mean_the_car_is_off():
    tracker = VehicleTracker()
    tracker.speed(0.0, 30)
    tracker.no_answer(0.2)
    tracker.no_answer(0.4)
    assert tracker.sample(0.5).status == LIVE  # 2 silences: the speed of 0.0 s still holds
    tracker.no_answer(0.6)
    assert tracker.sample(0.7).status == OFF
    assert tracker.sample(2.6).status == OFF  # the newest silence is 2.0 s old
    # Update 0.7.10: once off, "off" holds 8 s (off_hold_s) - a request to a sleeping car can
    # take 3 s (drive 17 flickered 769 times); after that, no answer at all = lost
    assert tracker.sample(8.6).status == OFF
    assert tracker.sample(8.7).status == LOST


def test_a_speed_ends_car_off_and_resets_the_count():
    tracker = VehicleTracker()
    for t in (0.0, 1.0, 2.0):
        tracker.no_answer(t)
    assert tracker.sample(2.0).status == OFF
    tracker.speed(3.0, 0)  # ignition on: the car answers, still parked
    assert tracker.sample(3.0) == VehicleSample(LIVE, 0, 0.0)
    tracker.no_answer(3.2)
    assert tracker.sample(3.3).status == LIVE  # one silence after a speed is a hiccup


def test_counters_and_problems():
    tracker = VehicleTracker()
    tracker.connected()
    tracker.speed(1.0, 10)
    tracker.no_answer(1.2)
    tracker.problem("TimeoutError: no answer")
    assert (tracker.connections, tracker.readings, tracker.no_answers, tracker.problems) == (
        1,
        1,
        1,
        1,
    )
    assert tracker.last_problem == "TimeoutError: no answer"
    assert tracker.sample(1.3).status == LIVE  # a problem alone changes no status


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"max_age_s": 0}, "max_age_s"),
        ({"car_off_after": 0}, "car_off_after"),
        ({"connect_grace_s": -1}, "connect_grace_s"),
    ],
)
def test_settings_refuse_impossible_values(changes, message):
    with pytest.raises(ValueError, match=message):
        VehicleSettings(**changes)


def test_what_the_engine_gets_from_each_status():
    assert VehicleSample(LIVE, 42).engine_speed_kmh == 42
    assert VehicleSample(OFF).engine_speed_kmh == 0.0
    for status in (VehicleStatus.NONE, VehicleStatus.CONNECTING, LOST):
        assert VehicleSample(status).engine_speed_kmh is None  # unknown: treated as moving
        assert VehicleSample(status).car_on  # unknown is NOT off
    assert not VehicleSample(OFF).car_on
    assert UNKNOWN.status == VehicleStatus.NONE


def test_short_and_long_texts():
    assert VehicleSample(LIVE, 42).describe() == "42 km/h"
    assert VehicleSample(OFF).describe() == "car off"
    assert status_text(VehicleSample(LOST, None, 2.04)) == ("speed LOST: no answer for 2.0 s")
    assert status_text(VehicleSample(LIVE, 0)) == "speed LIVE: 0 km/h"


def test_the_log_prints_changes_and_adds_up_time():
    log = VehicleLog()
    samples = [(0.0, VehicleSample(OFF)), (1.0, VehicleSample(OFF)), (2.0, VehicleSample(LIVE, 5))]
    samples += [(3.0, VehicleSample(LIVE, 50)), (4.0, VehicleSample(LOST, None, 2.0))]
    samples += [(6.0, VehicleSample(LIVE, 60))]
    lines = [line for t, s in samples for line in log.update(t, s)]
    assert lines == [
        "     0.00 s   ~ speed CAR_OFF: the adapter answers, the car does not (ignition off)",
        "     2.00 s   ~ speed LIVE: 5 km/h",
        "     4.00 s   ~ speed LOST: no answer for 2.0 s",
        "     6.00 s   ~ speed LIVE: 60 km/h",
    ]
    assert log.summary() == "live 2.0 s (up to 60 km/h), car off 2.0 s, lost 2.0 s (1 x)"


def test_the_end_of_the_grace_period_is_printed():
    log = VehicleLog()
    connecting = VehicleStatus.CONNECTING
    lines = log.update(0.0, VehicleSample(connecting, None, 0.0, True))
    lines += log.update(10.0, VehicleSample(connecting, None, 10.0, True))
    lines += log.update(20.0, VehicleSample(connecting, None, 20.0, False))
    assert lines == [
        "     0.00 s   ~ speed CONNECTING: no answer from the car yet - treated as parked for now",
        "    20.00 s   ~ speed CONNECTING: still no answer from the car",
    ]
    assert log.times == {connecting: 1}  # one CONNECTING, even with two lines


def test_no_source_prints_nothing():
    log = VehicleLog()
    assert log.update(0.0, UNKNOWN) == [] and log.update(1.0, UNKNOWN) == []
    assert log.summary() == "no source - speed unknown"
