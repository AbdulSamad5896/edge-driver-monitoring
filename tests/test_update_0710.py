"""Automated tests for update 0.7.10: the car switched off and on again during a drive.

A cheap ELM327 can stay stuck after the car's computers sleep: NO DATA forever, even with the
engine running again. The pretend adapter can now do the same (FakeElm327Adapter sticks=True),
so the reader thread is tested against exactly that - for real, threads and all.
"""

import math
import time

import pytest

from dms.simulated_obd import FakeElm327Adapter, open_simulated_elm327
from dms.speed_source import ObdSettings, ObdSpeedSource
from dms.vehicle import VehicleSettings, VehicleStatus, VehicleTracker

LIVE, OFF, LOST = VehicleStatus.LIVE, VehicleStatus.CAR_OFF, VehicleStatus.LOST
FAST = dict(poll_s=0.02, off_poll_s=0.05, retry_s=0.05, retry_max_s=0.1)
NEVER = dict(off_volts_every=10**9, off_reset_s=math.inf)  # the 0.7.9 behaviour


def source_for(car, **settings):
    return ObdSpeedSource(
        None,
        opener=lambda _d: open_simulated_elm327(lambda t: car["speed"], delay_s=0.003, sticks=True),
        settings=ObdSettings(**FAST, **settings),
    )


def wait_for(source, status, seconds=3.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        sample = source.sample(0.0)
        if sample.status == status:
            return sample
        time.sleep(0.01)
    return None


def drive_stop_restart(source, car):
    """Driving, the car switched off, then started and driving again."""
    car["speed"] = 50.0
    assert wait_for(source, LIVE) is not None
    car["speed"] = None
    assert wait_for(source, OFF) is not None
    time.sleep(0.2)
    car["speed"] = 42.0  # the engine runs again, the car moves


def test_the_stuck_adapter_reproduces_the_bug():
    """0.7.9: nothing resets the adapter - "car off" while the car drives at 42 km/h."""
    car = {"speed": None}
    source = source_for(car, **NEVER)
    with source:
        drive_stop_restart(source, car)
        assert wait_for(source, LIVE, seconds=1.0) is None
        assert source.sample(0.0).status == OFF


def test_the_engine_voltage_resets_a_stuck_adapter_at_once():
    car = {"speed": None}
    source = source_for(car, off_volts_every=1, off_reset_s=math.inf)
    with source:
        drive_stop_restart(source, car)
        assert wait_for(source, LIVE, seconds=2.0).speed_kmh == 42
    assert source.tracker.resets >= 1
    assert "14.1 V (engine running)" in source.tracker.last_problem
    assert "adapter reset" in source.describe()


def test_a_reset_every_few_seconds_catches_it_without_the_voltage():
    """Some cars charge below 13.2 V: the timed reset is the safety net."""
    car = {"speed": None}
    source = source_for(car, off_volts_every=10**9, off_reset_s=0.3)
    with source:
        drive_stop_restart(source, car)
        assert wait_for(source, LIVE, seconds=2.0).speed_kmh == 42


def test_a_car_really_off_stays_off_through_the_resets():
    """Parked, ignition off: resets every 0.1 s, and "car off" never flickers."""
    car = {"speed": None}
    source = source_for(car, off_volts_every=10**9, off_reset_s=0.1)
    with source:
        assert wait_for(source, OFF) is not None
        seen = set()
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            seen.add(source.sample(0.0).status)
            time.sleep(0.005)
    assert seen == {OFF} and source.tracker.resets >= 3


def test_off_holds_while_each_request_takes_three_seconds():
    """Drive 17: with the car off each request took ~3 s - "off" flipped to "lost" 769 times."""
    tracker = VehicleTracker(VehicleSettings())
    for k in range(3):
        tracker.no_answer(10.0 + 3.1 * k)
    t = 10.0 + 3.1 * 2
    assert tracker.sample(t + 3.0).status == OFF  # 3 s after the last answer: still off
    assert tracker.sample(t + 9.0).status == LOST  # nothing at all for 9 s: really lost


def test_a_speed_ends_off_at_once():
    tracker = VehicleTracker(VehicleSettings())
    for k in range(3):
        tracker.no_answer(float(k))
    tracker.speed(3.0, 20.0)
    assert tracker.sample(3.1).status == LIVE


def test_the_pretend_adapter_sticks_only_after_the_car_was_on():
    car = {"speed": 30.0}
    adapter = FakeElm327Adapter(lambda t: car["speed"], sticks=True)
    for command in ("ATZ", "ATE0", "ATSP0"):
        adapter.answer(command)
    assert "410D1E" in adapter.answer("010D")
    car["speed"] = None
    assert "NO DATA" in adapter.answer("010D")
    car["speed"] = 30.0
    assert "NO DATA" in adapter.answer("010D")  # stuck
    adapter.answer("ATPC")
    assert "410D1E" in adapter.answer("010D")  # ATPC frees it


@pytest.mark.parametrize("reset", ["ATZ", "ATPC"])
def test_either_reset_frees_the_stuck_adapter(reset):
    car = {"speed": 30.0}
    adapter = FakeElm327Adapter(lambda t: car["speed"], sticks=True)
    adapter.answer("ATE0")
    adapter.answer("010D")
    car["speed"] = None
    adapter.answer("010D")
    car["speed"] = 30.0
    adapter.answer(reset)
    assert "410D1E" in adapter.answer("010D")


# --- belt alarms: a checker must be tested on real driving to sound -------------------------


def belt_model(**about):
    import numpy as np

    from dms.belt_checker import FEATURES, BeltModel

    zeros = np.zeros(FEATURES)
    base = {"passed": True, "trip_caught": 34}
    return BeltModel(zeros, 0.0, zeros, np.ones(FEATURES), base | about)


def test_a_checker_that_only_passed_parked_tests_does_not_sound():
    """The 0.7.9 checker: PASSED parked - and wrong for 1060 s of drive 18 in daylight."""
    assert not belt_model().passed
    assert not belt_model(drive_hours=0.5).passed
    assert belt_model(drive_hours=1.0).passed
    assert not belt_model(drive_hours=2.0, passed=False).passed


# --- desk runs do not depend on the car's models/object_view.json ---------------------------


def test_simulated_runs_ignore_the_cars_view_choice(tmp_path, monkeypatch):
    """On the Pi, smoke_collect had written models/object_view.json - a desk test failed."""
    import json

    from dms import driver_monitor as dm

    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()
    choice = {"main": "driver", "phone": "driver", "made": "2026-11-09 23:40"}
    (tmp_path / "models" / "object_view.json").write_text(json.dumps(choice))
    desk = dm.view_choice(dm.build_parser().parse_args(["--simulated"]))
    assert (desk.main, desk.phone) == ("full", "full")
    car = dm.view_choice(dm.build_parser().parse_args([]))
    assert (car.main, car.phone) == ("driver", "driver")  # in the car: the file decides
    forced_args = ["--simulated", "--object-view", "driver"]
    forced = dm.view_choice(dm.build_parser().parse_args(forced_args))
    assert forced.main == "driver"  # asked for explicitly: still possible on a desk
