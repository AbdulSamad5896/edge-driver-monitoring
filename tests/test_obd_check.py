"""Automated tests for dms.obd_check, with the pretend adapter and pretend bleak objects."""

import asyncio

import pytest

from dms import ble_link, obd_check
from dms.ble_link import FoundDevice, LinkError
from dms.obd_check import CheckResult, battery_text, judge, measure
from dms.simulated_obd import open_simulated_elm327


def test_measure_with_the_pretend_adapter():
    async def scenario():
        async with open_simulated_elm327(car=lambda t: 30.0, delay_s=0.01) as elm:
            return await measure(elm, 0.5, raw=True, progress=lines.append)

    lines = []
    result = asyncio.run(scenario())
    assert result.adapter == "ELM327 v1.5" and result.volts == 14.1
    assert set(result.speeds) == {30} and result.no_answers == result.errors == 0
    assert result.rate > 20  # 10 ms per answer here; a real adapter manages about 10
    assert lines[0] == "Adapter ready : ELM327 v1.5"
    assert "data       410D1E" in lines[1]  # --raw: every answer


def result_with(speeds=(), no_answers=0, errors=0, seconds=10.0):
    return CheckResult(speeds=list(speeds), no_answers=no_answers, errors=errors, seconds=seconds)


@pytest.mark.parametrize(
    ("result", "passed", "words"),
    [
        (result_with([0] * 80), True, "arrives 8.0 times a second"),
        (result_with(no_answers=12), False, "switch the ignition on"),
        (result_with(errors=3), False, "no speed at all"),
        (result_with([50] * 15), False, "only 1.5 answers per second"),
    ],
)
def test_judge(result, passed, words):
    ok, reason = judge(result)
    assert ok is passed and words in reason


def test_battery_text():
    assert battery_text(14.2) == "14.2 V - engine running (the alternator charges)"
    assert battery_text(12.4).startswith("12.4 V - engine off")
    assert battery_text(None) == "not reported"


def test_main_simulated_passes(capsys):
    assert obd_check.main(["--simulated", "--seconds", "4"]) == 0
    out = capsys.readouterr().out
    assert "Connected     : simulated adapter (no Bluetooth)" in out
    assert "Result         : PASS" in out and "no answer" in out


def test_main_reports_link_errors(monkeypatch, capsys):
    def no_adapter(device):
        raise LinkError("no OBD adapter within 10 s - ignition on?")

    monkeypatch.setattr(obd_check, "open_elm327", no_adapter)
    assert obd_check.main([]) == 1
    assert "ERROR: LinkError: no OBD adapter within 10 s" in capsys.readouterr().err


def test_main_uses_the_saved_device(monkeypatch, capsys):
    asked = []

    def no_adapter(device):
        asked.append(device)
        raise LinkError("not in range")

    monkeypatch.setattr(obd_check, "open_elm327", no_adapter)
    monkeypatch.setenv("DMS_OBD_DEVICE", "AA:BB:CC:DD:EE:FF")
    assert obd_check.main([]) == 1
    assert obd_check.main(["--device", "11:22:33:44:55:66"]) == 1  # --device wins
    assert asked == ["AA:BB:CC:DD:EE:FF", "11:22:33:44:55:66"]
    assert "Looking for AA:BB:CC:DD:EE:FF" in capsys.readouterr().out


def test_main_scan(monkeypatch, capsys):
    async def scan(seconds):
        assert seconds == 10.0  # --scan's own default
        return [
            FoundDevice("AA:BB:CC:DD:EE:FF", "VEEPEAK", -48, ()),
            FoundDevice("11:22:33:44:55:66", "", -80, ()),
        ]

    monkeypatch.setattr(obd_check, "scan", scan)
    assert obd_check.main(["--scan"]) == 0
    out = capsys.readouterr().out
    assert "AA:BB:CC:DD:EE:FF    -48 dBm   VEEPEAK   <- looks like an OBD adapter" in out
    assert "(no name)" in out
    assert "Next: python -m dms.obd_check --device AA:BB:CC:DD:EE:FF" in out


def test_main_scan_without_an_adapter(monkeypatch, capsys):
    async def scan(seconds):
        return []

    monkeypatch.setattr(obd_check, "scan", scan)
    assert obd_check.main(["--scan", "--seconds", "3"]) == 1
    assert "None looks like an OBD adapter" in capsys.readouterr().out


def test_bluetooth_errors_from_bleak_are_link_errors():
    errors = ble_link.link_errors()
    pytest.importorskip("bleak")
    from bleak.exc import BleakError

    assert BleakError in errors


def test_main_rejects_bad_options():
    with pytest.raises(SystemExit) as stop:
        obd_check.main(["--seconds", "0"])
    assert stop.value.code == 2
