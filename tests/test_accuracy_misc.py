"""Automated tests for the smaller parts of the accuracy update: the OBD hint, the settings
file's new section, the new CSV columns, and drive_replay with a pretend speed."""

import json

import pytest
from face_samples import INTRINSICS
from test_driver_monitor_events import scripted_drive

from dms import drive_replay
from dms import driver_monitor as dm
from dms.driver_state import MonitorSettings
from dms.settings_file import SettingsError, load_settings
from dms.speed_source import SpeedSource, problem_hint
from dms.vehicle import VehicleSample, VehicleStatus


def test_drive_3s_bluetooth_error_gets_a_hint():
    problem = "BleakGATTProtocolError: (<BleakGATTProtocolErrorCode.INVALID_PDU: 4>, ...)"
    hint = problem_hint(problem, "66:1E:87:01:3F:40")
    assert "unplug it" in hint and "bluetoothctl remove 66:1E:87:01:3F:40" in hint
    assert problem_hint("TimeoutError: no details", None) == ""


def test_the_motion_section_of_the_settings_file(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"motion": {"floor_kmh": 15, "unknown_speed": "moving"}}))
    settings, _ = load_settings(path)
    assert settings.motion.floor_kmh == 15 and settings.motion.unknown_speed == "moving"
    path.write_text(json.dumps({"motion": {"unknown_speed": "loud"}}))
    with pytest.raises(SettingsError, match="quiet, moving"):
        load_settings(path)


def test_the_new_attention_settings_in_the_file(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"attention": {"yaw_left_limit_deg": 28, "low_speed_kmh": 25}}))
    settings, _ = load_settings(path)
    assert settings.attention.left_limit == 28 and settings.attention.right_limit == 30


class NeverAnswers(SpeedSource):
    """An OBD adapter that never answers, as in drive 3: 20 s of grace, then unknown."""

    def sample(self, t):
        return VehicleSample(VehicleStatus.CONNECTING, None, t, t < 20.0)

    def describe(self):
        return "never answers"


@pytest.fixture(scope="module")
def unknown_speed_drive(tmp_path_factory):
    """40 s of the scripted driver with that adapter, saved as a signals CSV."""
    run, _ = scripted_drive(seconds=40, source=NeverAnswers())
    folder = tmp_path_factory.mktemp("drive")
    dm.save_files(run, folder / "d", INTRINSICS, MonitorSettings())
    return run, folder / "d_signals.csv"


def test_an_adapter_that_never_answers_gives_no_alert(unknown_speed_drive, capsys):
    run, csv_path = unknown_speed_drive
    assert run.engine.alerts == []  # live: not one alert
    assert drive_replay.main([str(csv_path), "--settings", "none"]) == 0
    out = capsys.readouterr().out
    assert "Motion (replayed)  : starting 20.0 s, unknown 19.9 s" in out
    assert out.strip().endswith("(+0)")
    frames = drive_replay.read_frames(csv_path)[0]
    assert {f.motion for f in frames} == {"STARTING", "UNKNOWN"}
    assert all(f.alert_speed_kmh == 0.0 for f in frames)  # quiet: 0 km/h for the engine


def test_a_pretend_speed_shows_the_other_fixes(unknown_speed_drive, capsys):
    _, csv_path = unknown_speed_drive
    assert drive_replay.main([str(csv_path), "--settings", "none", "--speed", "60"]) == 0
    out = capsys.readouterr().out
    assert "Speed              : 60 km/h (pretend)" in out and "moving 38.0 s" in out
    total = [line for line in out.splitlines() if line.startswith("All alerts")][0]
    assert int(total.split("|")[1].split()[0]) > 0  # at 60 km/h the scripted driver alerts
