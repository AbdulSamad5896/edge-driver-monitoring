"""Automated tests for dms.speed_source: the scripted trip, and the reader thread.

The ObdSpeedSource tests run the REAL thread and event loop against the pretend adapter
(simulated_obd.py) - about 2 seconds in total, the price of testing the threading for real.
"""

import time
from contextlib import asynccontextmanager

import pytest

from dms.elm327 import Elm327
from dms.simulated_obd import FakeElm327Adapter, open_simulated_elm327
from dms.speed_source import (
    DEFAULT_TRIP,
    FixedSpeed,
    NoSpeed,
    ObdSettings,
    ObdSpeedSource,
    ScriptedVehicle,
    TripPart,
)
from dms.vehicle import VehicleStatus

LIVE, OFF, LOST = VehicleStatus.LIVE, VehicleStatus.CAR_OFF, VehicleStatus.LOST


def test_no_speed_and_fixed_speed():
    with NoSpeed() as none:
        assert none.sample(1.0).status == VehicleStatus.NONE
    fixed = FixedSpeed(15.0)
    assert (fixed.sample(1.0).status, fixed.sample(1.0).speed_kmh) == (LIVE, 15.0)
    assert fixed.describe() == "15 km/h (pretend, --speed)"
    with pytest.raises(ValueError, match="0 or more"):
        FixedSpeed(-1)


def walk(source, times):
    """Sample a scripted source at these times, in order (as the camera loop does)."""
    return {t: source.sample(t) for t in times}


def test_the_default_trip():
    times = [0.0, 1.0, 9.0, 16.9, 17.0, 30.0, 33.7, 33.9, 36.0, 37.2, 50.0, 61.0]
    s = walk(ScriptedVehicle(), times)
    assert s[0.0].status == VehicleStatus.CONNECTING  # one NO DATA is not decisive yet
    assert s[1.0].status == OFF  # three NO DATA in a row: ignition off
    assert (s[9.0].status, s[9.0].speed_kmh) == (LIVE, 0)  # engine on, parked
    assert s[16.9].speed_kmh == 24 and s[17.0].speed_kmh == 25  # the belt rule's minimum
    assert s[30.0].speed_kmh == 48
    # Silent from 32.0 s; the last answer came at the poll of 31.8 s. 2.0 s later: LOST.
    assert (s[33.7].status, s[33.7].speed_kmh) == (LIVE, 50)  # 1.9 s old: still the speed
    assert s[33.9].status == LOST and s[36.0].status == LOST
    assert (s[37.2].status, s[37.2].speed_kmh) == (LIVE, 50)  # back, 50 km/h again
    assert s[50.0].speed_kmh == 60
    assert s[61.0].status == OFF  # the minute repeats: off again


def test_the_trip_is_the_same_every_time():
    times = [n / 30 for n in range(60 * 30)]
    first, second = walk(ScriptedVehicle(), times), walk(ScriptedVehicle(), times)
    assert first == second


def test_a_trip_must_start_at_zero():
    with pytest.raises(ValueError, match="start at 0 s"):
        ScriptedVehicle((TripPart(1.0, "off"),))
    assert DEFAULT_TRIP[0].start_s == 0.0


# --- the reader thread ----------------------------------------------------------------------

FAST = ObdSettings(poll_s=0.02, off_poll_s=0.05, retry_s=0.05, retry_max_s=0.1)


def wait_for(source, status, seconds=3.0):
    """Sample until the status appears (the thread works in real time)."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        sample = source.sample(0.0)
        if sample.status == status:
            return sample
        time.sleep(0.01)
    pytest.fail(f"no {status} within {seconds} s - last: {source.sample(0.0)}")


def test_the_thread_reads_the_speed_and_sees_the_ignition():
    car = {"speed": None}  # the test switches the pretend car on and off
    source = ObdSpeedSource(
        None,
        opener=lambda _device: open_simulated_elm327(lambda t: car["speed"], delay_s=0.005),
        settings=FAST,
    )
    with source:
        wait_for(source, OFF)
        car["speed"] = 37.0
        assert wait_for(source, LIVE).speed_kmh == 37
        car["speed"] = None
        wait_for(source, OFF)
        assert "ELM327 v1.5" in source.describe() and "1 connection" in source.describe()
    assert source._thread is None  # stopped


@asynccontextmanager
async def broken_opener(_device):
    raise OSError("adapter out of range")
    yield  # never reached: makes this an async generator


def test_a_failing_link_is_retried_and_reported():
    source = ObdSpeedSource("AA:BB:CC:DD:EE:FF", opener=broken_opener, settings=FAST)
    assert source.describe() == "OBD adapter (AA:BB:CC:DD:EE:FF): not connected yet"
    with source:
        time.sleep(0.3)
        assert source.sample(0.0).status == VehicleStatus.CONNECTING  # never any answer
    assert source.tracker.problems >= 2  # it kept trying
    text = source.describe()  # accuracy update: and how many tries failed
    assert "last problem: OSError: adapter out of range (" in text and "failed tries)" in text


def test_confused_answers_make_it_reconnect():
    class Confused(FakeElm327Adapter):
        def _body(self, command):
            return "?" if command == "010D" else super()._body(command)

    opens = []

    @asynccontextmanager
    async def opener(_device):
        opens.append(1)
        async with open_simulated_elm327(delay_s=0.001) as elm:
            adapter = Confused()

            async def write(data):
                for piece in adapter.pieces(data.decode()):
                    elm.received(piece)

            elm._write = write  # swap in the confused adapter
            yield elm

    source = ObdSpeedSource(None, opener=opener, settings=FAST)
    with source:
        time.sleep(0.6)
    # 5 "?" answers in a row: it gave up on that link and opened a new one, again and again
    assert len(opens) >= 2 and source.tracker.problems >= 6


def test_stop_does_not_wait_for_a_hanging_request():
    @asynccontextmanager
    async def silent(_device):
        async def write(data):
            pass  # the adapter never answers: read_speed would wait 10 s

        elm = Elm327(write)
        elm.version = "ELM327 v1.5"

        async def setup():
            return elm.version

        elm.setup = setup
        yield elm

    source = ObdSpeedSource(None, opener=silent, settings=FAST)
    source.start()
    time.sleep(0.1)  # now inside read_speed()
    began = time.monotonic()
    source.stop()
    assert time.monotonic() - began < 1.0
