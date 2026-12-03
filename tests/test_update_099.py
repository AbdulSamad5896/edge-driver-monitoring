"""Tests for update 0.9.9 part 1: harsh braking and acceleration from the OBD speed."""

import json

import pytest
from test_driver_monitor_events import scripted_drive

from dms import driver_monitor as dm
from dms import harsh_replay
from dms.harsh_driving import (
    HARSH_ACCEL,
    HARSH_BRAKE,
    HarshDetector,
    HarshSettings,
    read_speed_trace,
    replay,
    slope_g,
    write_road_events,
)
from dms.speed_source import ScriptedVehicle, TripPart
from dms.vehicle import VehicleSample, VehicleStatus

# Drive 18, 1640-1655 s: your strongest stop in 21 drives (as the OBD adapter said it)
DRIVE18_STOP = [
    (1644.13, 63), (1645.57, 62), (1646.0, 61), (1646.57, 60), (1647.0, 58),
    (1647.37, 55), (1647.97, 51), (1648.4, 46), (1648.8, 40), (1649.4, 34),
    (1649.8, 26), (1650.4, 19), (1650.83, 12), (1651.2, 7), (1651.83, 4),
    (1652.23, 3), (1654.63, 0),
]  # fmt: skip


def feed(readings, settings=None):
    detector = HarshDetector(settings)
    lines = []
    for t, kmh in readings:
        lines += detector.reading(t, kmh)
    lines += detector.finish(readings[-1][0])
    return detector, lines


def even(t0, t1, v0, v1, step=0.3):
    """Readings every `step` s, the speed changing evenly from v0 to v1 (whole km/h)."""
    out, t = [], t0
    while t <= t1 + 1e-9:
        out.append((round(t, 3), round(v0 + (v1 - v0) * (t - t0) / (t1 - t0))))
        t += step
    return out


def test_the_slope_of_a_straight_line_is_its_acceleration():
    # 36 km/h per second = 10 m/s2 = 1.02 g
    assert slope_g([(0, 0), (1, 36), (2, 72)]) == pytest.approx(10 / 9.80665)
    assert slope_g([(0, 50), (0.5, 50), (1, 50)]) == 0.0
    assert slope_g([(1, 10), (1, 20)]) == 0.0  # no time between: no slope


def test_your_strongest_stop_is_one_harsh_brake_from_62_kmh():
    detector, lines = feed(DRIVE18_STOP)
    assert [e.kind for e in detector.events] == [HARSH_BRAKE]
    e = detector.events[0]
    assert e.peak_g == pytest.approx(0.42, abs=0.01)
    assert (e.speed_start_kmh, e.speed_end_kmh) == (62, 3)
    assert 1649 < e.start_s < 1650.5 and e.end_s is not None and e.end_s > e.start_s
    assert lines[0].startswith("HARSH_BRAKE started") and "62 -> 3 km/h" in lines[-1]


def test_a_normal_stop_is_not_harsh():
    detector, _ = feed(even(0, 8, 60, 0))  # 60 -> 0 in 8 s: 0.21 g
    assert detector.events == []
    assert detector.strongest_brake_g == pytest.approx(0.21, abs=0.02)


def test_a_harsh_start_is_a_harsh_acceleration():
    detector, _ = feed(even(0, 2, 0, 0) + even(2.3, 5.8, 1, 50))  # 50 km/h in 3.5 s: 0.40 g
    assert [e.kind for e in detector.events] == [HARSH_ACCEL]
    assert detector.events[0].speed_start_kmh <= 1


def test_braking_hard_at_walking_pace_is_not_a_harsh_brake():
    detector, _ = feed(even(0, 2, 12, 12) + even(2.3, 3.5, 12, 0))
    assert detector.events == []


def test_a_garbled_reading_is_ignored():
    readings = even(0, 3, 60, 60) + [(3.3, 0)] + even(3.6, 6, 60, 60)
    detector, _ = feed(readings)
    assert detector.events == [] and detector.bad_readings == 1


def test_a_gap_in_the_speed_closes_the_event_and_starts_over():
    detector = HarshDetector()
    for t, kmh in even(0, 2, 80, 80) + even(2.3, 4.1, 79, 50):
        detector.reading(t, kmh)
    assert detector._open is not None  # braking hard when the adapter went quiet
    lines = detector.reading(8.0, 20)  # 3.9 s later
    assert detector._open is None and detector.events[0].end_s == pytest.approx(4.1)
    assert any("harsh brake" in line for line in lines)


def test_frames_seeing_the_same_reading_use_it_once():
    detector = HarshDetector()
    live = VehicleStatus.LIVE
    detector.update(1.00, VehicleSample(live, 50, 0.00))
    detector.update(1.03, VehicleSample(live, 50, 0.03))  # the same answer, 1 frame later
    detector.update(1.06, VehicleSample(live, 50, 0.06))
    detector.update(1.20, VehicleSample(live, 49, 0.00))  # a new answer
    assert detector.readings == 2
    detector.update(1.30, VehicleSample(VehicleStatus.LOST, None, 2.5))
    assert detector.readings == 2  # no speed, nothing to add


def test_impossible_settings_are_refused():
    for bad in ({"brake_g": 0}, {"accel_g": 1.5}, {"window_s": 0.5}, {"min_readings": 1}):
        with pytest.raises(ValueError):
            HarshSettings(**bad)


def test_the_events_file_has_the_keys_of_the_driver_events_file(tmp_path):
    detector, _ = feed(DRIVE18_STOP)
    path = tmp_path / "drive18_road_events.jsonl"
    write_road_events(path, detector.events)
    [record] = [json.loads(line) for line in path.read_text().splitlines()]
    for key in ("number", "condition", "severity", "start_s", "end_s", "duration_s", "alerts"):
        assert key in record
    assert record["condition"] == "HARSH_BRAKE" and record["severity"] == "info"
    assert record["alerts"] == [] and record["peak_g"] == pytest.approx(0.42, abs=0.01)


def write_signals(path, readings, lost_at=()):
    lines = ["t,speed_kmh,vehicle"]
    for t, kmh in readings:
        status = "LOST" if any(a <= t < b for a, b in lost_at) else "LIVE"
        lines.append(f"{t},{'' if status == 'LOST' else kmh},{status}")
    path.write_text("\n".join(lines) + "\n")


def test_the_replay_reads_a_signals_csv(tmp_path, capsys):
    path = tmp_path / "drive18_signals.csv"
    # one row per camera picture (30 a second), each with the speed known then
    rows, i = [], 0
    for t10 in range(16400, 16560, 1):
        t = t10 / 10
        while i + 1 < len(DRIVE18_STOP) and DRIVE18_STOP[i + 1][0] <= t:
            i += 1
        rows.append((t, DRIVE18_STOP[i][1]))
    write_signals(path, rows)
    trace = read_speed_trace(path)
    assert len(trace.times) < len(rows)  # only the changes are kept
    assert [e.kind for e in replay(trace).events] == [HARSH_BRAKE]
    assert harsh_replay.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "drive18: 1 harsh brake" in out and "Total: 1 harsh brake(s)" in out
    assert harsh_replay.main([str(path), "--brake-g", "0.5"]) == 0
    assert "drive18: 0 harsh brakes" in capsys.readouterr().out
    assert harsh_replay.main([str(tmp_path / "missing_signals.csv")]) == 1
    with pytest.raises(SystemExit) as stop:
        harsh_replay.main([str(path), "--brake-g", "0"])
    assert stop.value.code == 2


def test_the_replay_starts_over_where_the_speed_was_lost(tmp_path):
    path = tmp_path / "d_signals.csv"
    readings = [(i * 0.1, 80) for i in range(30)] + [(3 + i * 0.1, 80 - 3 * i) for i in range(40)]
    write_signals(path, readings, lost_at=[(3.4, 6.0)])
    trace = read_speed_trace(path)
    assert trace.gaps == [pytest.approx(3.4)]
    replay(trace)  # must not join the readings across the gap (no crash, no false slope)


def test_the_driver_alarms_are_the_same_with_harsh_driving_on():
    trip = (
        TripPart(0.0, "drive", 0, 60),
        TripPart(20.0, "drive", 60, 60),
        TripPart(40.0, "drive", 60, 0),  # 60 -> 0 in 3 s: 0.57 g, a harsh brake
        TripPart(43.0, "drive", 0, 0),
    )
    run_off, lines_off = scripted_drive(60, ScriptedVehicle(trip))

    original = dm.MonitorRun

    def with_harsh(**kwargs):
        return original(harsh=HarshDetector(), **kwargs)

    dm.MonitorRun = with_harsh
    try:
        run_on, lines_on = scripted_drive(60, ScriptedVehicle(trip))
    finally:
        dm.MonitorRun = original
    key = [(a.condition, a.severity, a.reason, a.t) for a in run_off.engine.alerts]
    assert [(a.condition, a.severity, a.reason, a.t) for a in run_on.engine.alerts] == key
    assert [x for x in lines_on if " road: " not in x] == lines_off
    assert [e.kind for e in run_on.harsh.events] == [HARSH_BRAKE]
    assert sum(" road: " in x for x in lines_on) == 3  # started, R1 (0.9.9 part 2), ended


def test_driver_monitor_has_the_harsh_options():
    args = dm.build_parser().parse_args([])
    assert (args.harsh, args.harsh_brake_g, args.harsh_accel_g) == ("on", 0.35, 0.35)
    assert dm.make_harsh(dm.build_parser().parse_args(["--harsh", "off"])) is None
    detector = dm.make_harsh(dm.build_parser().parse_args(["--harsh-brake-g", "0.3"]))
    assert detector is not None and detector.settings.brake_g == 0.3


def test_the_road_events_file_is_written_once_a_speed_was_read(tmp_path):
    run = dm.MonitorRun(harsh=HarshDetector())
    assert dm.save_road_events(run, tmp_path / "drive9") is None  # no speed yet
    for t, kmh in DRIVE18_STOP:
        run.harsh.reading(t, kmh)
    path = dm.save_road_events(run, tmp_path / "drive9")
    assert path == tmp_path / "drive9_road_events.jsonl"
    assert json.loads(path.read_text().splitlines()[0])["condition"] == "HARSH_BRAKE"
    assert dm.save_road_events(dm.MonitorRun(), tmp_path / "drive10") is None  # off
