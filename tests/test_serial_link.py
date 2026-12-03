"""Automated tests for dms.serial_link: the wired ELM327 on a USB serial port.

Two kinds of pretend hardware:
    PtyAdapter (fake_serial_adapter.py) - a REAL serial port (a pseudo-terminal) with a
        pretend ELM327 behind it: the real pyserial, the real reader thread, real bytes.
    FakeSerialModule (below) - a pretend pyserial, for what a pseudo-terminal cannot do:
        answer only at one baud rate, or refuse to open.
"""

import asyncio
import time

import pytest
from fake_serial_adapter import PtyAdapter

from dms import driver_monitor as dm
from dms import obd_check
from dms.ble_link import LinkError
from dms.elm327 import Elm327Error, ReplyKind, speed_from
from dms.serial_link import (
    PORT_VARIABLE,
    choose_port,
    detect_baud,
    find_ports,
    open_serial_elm327,
)
from dms.speed_source import ObdSettings, ObdSpeedSource, problem_hint
from dms.vehicle import VehicleStatus

serial = pytest.importorskip("serial")


@pytest.fixture
def adapter():
    pty = PtyAdapter(car=lambda t: 42.0)
    yield pty
    pty.close()


def run(coroutine):
    return asyncio.run(coroutine)


# --- the whole chain on a real (virtual) serial port ----------------------------------------


def test_setup_and_speed_over_a_serial_port(adapter):
    async def go():
        async with open_serial_elm327(adapter.path, rates=(38400,)) as elm:
            version = await elm.setup()
            reply = await elm.read_speed()
            return elm.link, version, reply

    link, version, reply = run(go())
    assert version == "ELM327 v1.5"
    assert reply.kind == ReplyKind.DATA and speed_from(reply) == 42
    assert link.startswith(f"USB {adapter.path} at 38400 baud (ELM327 v1.5)")
    assert adapter.adapter.commands[:2] == ["ATZ", "ATE0"]  # after ATI (the probe): setup


def test_a_pulled_cable_ends_the_link(adapter):
    async def go():
        async with open_serial_elm327(adapter.path, rates=(38400,)) as elm:
            await elm.setup()
            adapter.unplug()
            await asyncio.sleep(0.3)  # the reader thread notices
            with pytest.raises(Elm327Error, match="the USB adapter is gone|link is gone"):
                await elm.read_speed()

    run(go())


def test_no_elm327_behind_the_usb_chip():
    """The CH340 is powered by USB, the ELM327 by the car: out of the car, nobody answers."""
    pty = PtyAdapter(answers=False)
    try:
        with pytest.raises(LinkError, match="no ELM327 answered .* OBD port"):
            run(open_serial_elm327(pty.path, rates=(38400, 9600)).__aenter__())
    finally:
        pty.close()


def test_the_speed_source_reads_the_car_through_the_cable(adapter):
    source = ObdSpeedSource(
        adapter.path,
        opener=lambda port: open_serial_elm327(port, rates=(38400,)),
        name="USB OBD adapter",
    )
    with source:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            sample = source.sample(0.0)
            if sample.status == VehicleStatus.LIVE:
                break
            time.sleep(0.05)
    assert sample.status == VehicleStatus.LIVE and sample.speed_kmh == 42
    assert source.describe().startswith("USB OBD adapter, ELM327 v1.5, USB ")


def test_obd_check_passes_on_the_cable(adapter, capsys):
    assert obd_check.main(["--port", adapter.path, "--seconds", "1"]) == 0
    out = capsys.readouterr().out
    assert "Result         : PASS" in out and "baud" in out


# --- the baud rate and the port, with a pretend pyserial --------------------------------------


class FakeSerialModule:
    """A pretend pyserial whose adapter answers only at `rate` baud."""

    class SerialException(OSError):
        pass

    def __init__(self, rate=9600, refuse=None):
        self.rate, self.refuse, self.opened = rate, refuse, []

    def Serial(self, port, baud, **kwargs):  # noqa: N802 - pyserial's name
        if self.refuse:
            raise self.SerialException(self.refuse)
        self.opened.append(baud)
        return FakePort(baud == self.rate)


class FakePort:
    def __init__(self, right_rate):
        self.right_rate, self.out, self.closed = right_rate, b"", False

    @property
    def in_waiting(self):
        return len(self.out)

    def read(self, n):
        data, self.out = self.out[:n], self.out[n:]
        if not data:
            time.sleep(0.01)
        return data

    def write(self, data):
        if data == b"ATI\r":
            self.out += b"ATI\rELM327 v2.1\r\r>" if self.right_rate else b"\x87?\xf3>"

    def reset_input_buffer(self):
        self.out = b""

    def close(self):
        self.closed = True


def test_the_baud_rate_is_found():
    module = FakeSerialModule(rate=9600)
    ser, baud, name = detect_baud(module, "/dev/obd", timeout_s=0.2)
    assert (baud, name) == (9600, "ELM327 v2.1")
    assert module.opened == [38400, 9600]  # the most common rate first, then the next


@pytest.mark.parametrize(
    ("error", "message"),
    [
        ("[Errno 13] could not open port /dev/obd: Permission denied", "dialout"),
        ("[Errno 2] could not open port /dev/obd: No such file or directory", "--list-ports"),
        ("[Errno 16] Device or resource busy", "another program"),
    ],
)
def test_opening_errors_say_what_to_do(error, message):
    with pytest.raises(LinkError, match=message):
        detect_baud(FakeSerialModule(refuse=error), "/dev/obd", timeout_s=0.1)


def test_ports_are_found_most_stable_first(tmp_path, monkeypatch):
    udev = tmp_path / "obd"
    udev.touch()
    by_id = tmp_path / "by-id"
    by_id.mkdir()
    (by_id / "usb-1a86_USB_Serial-if00-port0").touch()
    found = find_ports(udev, by_id)
    assert found[:2] == [str(udev), str(by_id / "usb-1a86_USB_Serial-if00-port0")]
    monkeypatch.setenv(PORT_VARIABLE, "/dev/my-adapter")
    assert choose_port(None) == "/dev/my-adapter" and choose_port("/dev/x") == "/dev/x"


def test_the_hints():
    assert "HS" in problem_hint("LinkError: no ELM327 answered on /dev/obd at ...", None)
    assert ObdSettings().running_volts == 13.2


def test_obd_check_says_hs_when_the_engine_runs_but_the_car_is_silent():
    result = obd_check.CheckResult(volts=14.1, no_answers=20, seconds=2.0)
    passed, reason = obd_check.judge(result)
    assert not passed and "HS/MS switch to HS" in reason


def test_obd_check_lists_ports(capsys, monkeypatch):
    monkeypatch.setattr(obd_check, "find_ports", lambda: ["/dev/obd"])
    assert obd_check.main(["--list-ports"]) == 0
    assert "Next: python -m dms.obd_check --port /dev/obd" in capsys.readouterr().out


# --- driver_monitor's options -------------------------------------------------------------


def test_driver_monitor_makes_the_usb_source(monkeypatch):
    monkeypatch.delenv(PORT_VARIABLE, raising=False)
    args = dm.build_parser().parse_args(["--vehicle", "obd-usb", "--obd-port", "/dev/obd"])
    source = dm.make_speed_source(args)
    assert source.device == "/dev/obd" and source.name == "USB OBD adapter"
    assert "USB OBD adapter (/dev/obd): not connected yet" in source.describe()


def test_obd_port_needs_obd_usb():
    with pytest.raises(SystemExit) as stop:
        dm.main(["--simulated", "--obd-port", "/dev/obd"])
    assert stop.value.code == 2
