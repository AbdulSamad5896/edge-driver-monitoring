"""Automated tests for Stage 6 inside dms.driver_monitor and dms.event_replay, without hardware.

The scripted driver of Stages 3 and 4 drives the scripted trip of speed_source.py: ignition
off, parked, driving, 5 s without speed, braking. Every frame goes through the real
pipeline, the real VehicleTracker and the real event engine.
"""

import csv

import numpy as np
import pytest
from face_samples import INTRINSICS
from test_driver_monitor import passing_camera_result
from test_driver_monitor_events import scripted_drive

from dms import driver_monitor as dm
from dms import event_replay
from dms.driver_state import Condition, MonitorSettings
from dms.event_log import read_jsonl
from dms.event_rules import EventSettings
from dms.signal_log import OFF_GREY, render_chart
from dms.speed_source import ScriptedVehicle


@pytest.fixture(scope="module")
def trip():
    """The scripted minute with the scripted trip (a few seconds, shared by the tests)."""
    return scripted_drive(source=ScriptedVehicle())


def test_the_trip_makes_these_events(trip):
    run, _ = trip
    got = [(e.condition, round(e.start_t, 2), e.speed_kmh, e.alerts) for e in run.engine.events]
    assert got == [
        # Accuracy update: not at 8 s (parked, 0 km/h): every rule needs 10 km/h, and the
        # motion gate opens only after 2 s at 10 km/h or more - 14 s + 2 s, at 20 km/h
        (Condition.NO_SEATBELT, 17.03, 25, 1),  # not at 4 s: the belt rule needs 25 km/h
        (Condition.SMOKING, 20.03, 40, 1),  # 0.7.7: judged once 20 s are measured
        (Condition.YAWNING, 22.23, 42, 0),
        (Condition.DISTRACTED, 30.33, 48, 1),
        (Condition.PHONE_USE, 35.8, 50, 2),  # the speed was lost: the last one (50) is held
        (Condition.ATTENTION_SHARING, 45.3, 58, 1),
        (Condition.MICROSLEEP, 49.03, 60, 1),  # urgent "first": the 13 s one was at 5 km/h
        (Condition.DROWSY, 49.13, 60, 1),  # calibration update: eyes judged within 15 deg
        (Condition.SLEEP, 51.03, 60, 1),
        (Condition.FACE_LOST, 55.03, 60, 1),
    ]
    microsleep = run.engine.events[6]
    assert microsleep.notes == []  # not a repeat offender: the first one never was an event


def test_the_terminal_shows_the_vehicle(trip):
    _, lines = trip
    vehicle = [line for line in lines if "~" in line]
    assert vehicle == [
        "     0.00 s   ~ speed CONNECTING: no answer from the car yet - treated as parked for now",
        "     0.00 s   ~ starting: alerts off",  # accuracy update: the motion gate's lines
        "     0.43 s   ~ speed CAR_OFF: the adapter answers, the car does not (ignition off)",
        "     8.03 s   ~ speed LIVE: 0 km/h",
        "    16.03 s   ~ moving 20 km/h: alerts on",
        "    33.83 s   ~ speed LOST: no answer for 2.0 s",  # held: the gate stays open
        "    37.03 s   ~ speed LIVE: 50 km/h",
        "    59.63 s   ~ parked 5 km/h: alerts off",  # below 7 km/h
    ]
    # The gate's line comes first, then the event it allowed
    start = lines.index("    16.03 s   ~ moving 20 km/h: alerts on")
    assert lines[start + 1] == "    17.03 s   # 1 NO_SEATBELT started (warning)"


def test_slowing_down_ends_drowsy(trip):
    run, _ = trip
    drowsy = run.engine.events[7]
    # DROWSY needs 50 km/h; the car brakes from 55 s. An open event stays on down to 3 km/h
    # below (accuracy update: EventSettings.speed_margin_kmh) - 47 km/h, at about 56.2 s
    assert drowsy.end_t == pytest.approx(56.23, abs=0.05)


def test_the_report_has_the_vehicle_line(trip):
    run, _ = trip
    report = dm.format_report(
        passing_camera_result(), run, "camera", "models", [], None, speed_line="scripted"
    )
    assert "Speed             : scripted" in report
    assert (
        "Vehicle           : connecting 0.4 s, live 48.7 s (up to 60 km/h), car off 7.6 s, "
        "lost 3.2 s (1 x)"
    ) in report
    assert "Events            : 10 - 9 with an alert, 1 silent" in report
    assert "Alerts            : 10 - warning 8, urgent 1, critical 1" in report


def test_the_csv_holds_the_speed_and_the_replay_uses_it(trip, tmp_path, capsys):
    run, _ = trip
    dm.save_files(run, tmp_path / "trip", INTRINSICS, MonitorSettings())
    with (tmp_path / "trip_signals.csv").open() as file:
        rows = list(csv.DictReader(file))
    names = list(rows[0])
    at = names.index("conditions")
    assert names[at : at + 3] == ["conditions", "speed_kmh", "vehicle"]
    belt_update = ["motion", "alert_speed_kmh", "belt_worn", "out_of_view", "belt_score"]
    at = names.index("motion")
    assert names[at : at + 5] == belt_update
    # Update 0.7.8: the driver lock, the resting posture and the eye model
    assert names[at + 5 :] == [
        "face_x",
        "face_y",
        "face_w",
        "faces",
        "pick",
        "resting",
        "eye_closed_right",
        "eye_closed_left",
        "fresh",  # update 0.7.9: what the smoking reminders waited for
        "cig_raw",  # cigarette check update: the sighting before the check
        "cig_check",  # ... and the check's P(a real cigarette)
    ]
    assert (rows[100]["speed_kmh"], rows[100]["vehicle"]) == ("0.0000", "CAR_OFF")
    assert (rows[1080]["speed_kmh"], rows[1080]["vehicle"]) == ("", "LOST")  # at 36 s

    replay_rows = event_replay.read_rows(tmp_path / "trip_signals.csv")
    replayed = event_replay.replay(replay_rows, EventSettings(), show=False)
    key = [(e.condition, round(e.start_t, 2), e.alerts) for e in replayed.events]
    live = read_jsonl(tmp_path / "trip_events.jsonl")
    assert key == [
        (Condition(r["condition"]), round(r["start_s"], 2), len(r["alerts"])) for r in live
    ]
    assert live[4]["speed_kmh"] == 50 and live[0]["speed_kmh"] == 25  # held / gate open

    assert event_replay.main([str(tmp_path / "trip_signals.csv"), "--summary"]) == 0
    out = capsys.readouterr().out
    assert "Speed              : as recorded: connecting 0.4 s, live 48.7 s" in out
    assert "Events             : 10" in out


def test_replay_with_a_pretend_speed_ignores_the_recorded_one(trip, tmp_path, capsys):
    run, _ = trip
    dm.save_files(run, tmp_path / "trip", INTRINSICS, MonitorSettings())
    assert event_replay.main([str(tmp_path / "trip_signals.csv"), "--speed", "15"]) == 0
    out = capsys.readouterr().out
    assert "Speed              : 15 km/h (pretend, --speed)" in out
    # At 15 km/h with the car on all the time: smoking from 6 s, face lost - as in Stage 5
    assert "# 1 SMOKING started (warning)" in out and "# 2 FACE_LOST started" in out
    assert "Events             : 2" in out


def test_replay_of_an_old_csv_and_a_bad_vehicle_value(tmp_path, capsys):
    old = tmp_path / "old.csv"
    old.write_text("t,conditions\n0.0,SMOKING\n1.0,SMOKING\n")
    rows = event_replay.read_rows(old)
    assert rows[0].speed_kmh is None and rows[0].car_on  # before Stage 6: unknown
    assert event_replay.main([str(old), "--summary"]) == 0
    assert "unknown - treated as moving (no vehicle in this recording)" in capsys.readouterr().out
    bad = tmp_path / "bad.csv"
    bad.write_text("t,conditions,speed_kmh,vehicle\n0.0,,12.0,PARKED\n")
    assert event_replay.main([str(bad)]) == 1
    assert "line 2: 'PARKED' is not a valid VehicleStatus" in capsys.readouterr().err


def test_the_chart_has_the_speed_strip(trip):
    run, _ = trip
    image = render_chart(run.signals.rows, MonitorSettings())
    grey = np.all(image == OFF_GREY, axis=2).sum()
    assert grey > 5_000  # the 8 s of ignition off, shaded across the speed strip


def test_main_with_the_scripted_trip(tmp_path, capsys):
    prefix = tmp_path / "run"
    args = ["--simulated", "--seconds", "1", "--vehicle", "scripted", "--prefix", str(prefix)]
    assert dm.main(args) == 0
    output = capsys.readouterr().out
    assert "Speed source  : scripted trip" in output
    assert "~ speed CAR_OFF" in output and "Vehicle           : connecting 0.4 s" in output


def test_main_with_the_simulated_adapter_thread(capsys):
    # The whole chain on a desk: reader thread + event loop + pretend ELM327 + camera loop
    args = ["--simulated", "--seconds", "2", "--vehicle", "simulated-obd", "--no-files"]
    assert dm.main(args) == 0
    output = capsys.readouterr().out
    assert "Speed source  : OBD adapter" in output  # connected yet or not: a race, fine
    assert "~ speed CAR_OFF" in output  # the pretend car starts with the ignition off
    assert "Speed             : OBD adapter, ELM327 v1.5, simulated adapter" in output


def test_the_obd_source_takes_the_saved_device(monkeypatch):
    args = dm.build_parser().parse_args(["--vehicle", "obd"])
    monkeypatch.delenv("DMS_OBD_DEVICE", raising=False)
    assert dm.make_speed_source(args).device is None  # find the first likely adapter
    monkeypatch.setenv("DMS_OBD_DEVICE", "AA:BB:CC:DD:EE:FF")
    assert dm.make_speed_source(args).device == "AA:BB:CC:DD:EE:FF"
    given = dm.build_parser().parse_args(["--vehicle", "obd", "--obd-device", "VEEPEAK"])
    assert dm.make_speed_source(given).device == "VEEPEAK"


@pytest.mark.parametrize(
    "bad",
    [
        ["--speed", "20", "--vehicle", "scripted"],
        ["--obd-device", "AA:BB:CC:DD:EE:FF"],
        ["--vehicle", "fast"],
    ],
)
def test_main_rejects_options_that_do_not_fit(bad):
    with pytest.raises(SystemExit) as stop:
        dm.main(["--simulated", *bad])
    assert stop.value.code == 2
