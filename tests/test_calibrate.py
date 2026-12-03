"""Automated tests for dms.calibrate: the analysis with invented measurements, the files,
and one simulated run of the whole tool.

A "session" below is a list of CalRows as the live tool would record them: 30 frames a
second, a step name on each, every second frame with objects. The numbers are chosen to look
like the real car: neutral yaw +3, pitch -9; mirrors at -23, -10 (up) and +16; the gauges 20
degrees down; open EAR about 0.24.
"""

import json
from dataclasses import replace

import numpy as np
import pytest

from dms.calibrate import (
    STEPS,
    CalRow,
    analyse,
    fixed_objects,
    format_report,
    iou,
    main,
    read_rows,
    schedule,
    write_rows,
)
from dms.settings_file import load_settings

FPS = 30
GLANCE_ANGLES = {
    "left_mirror": (23.0, 3.0),
    "centre_mirror": (-8.0, -12.0),
    "right_mirror": (-16.0, 2.0),
    "gauges": (0.0, 20.0),
}
HOLDER = (0.08, 0.62, 0.20, 0.92)  # a phone in its holder, low on the left


def session(
    open_ear=0.24,
    closed_ear=0.08,
    light=110.0,
    belt_on=0.97,
    belt_off=0.05,
    holder=True,
    seed=3,
    seat=True,
):
    rng = np.random.default_rng(seed)
    seat_rng = np.random.default_rng(seed + 100)  # its own numbers: the others stay the same
    rows = []
    t = 0.0
    for _start, _end, step in schedule(STEPS):
        for _ in range(round(step.seconds * FPS)):
            name = step.name
            yaw, pitch = 3.0, -9.0
            if name in GLANCE_ANGLES:
                dy, dp = GLANCE_ANGLES[name]
                yaw, pitch = yaw + dy, pitch + dp
            ear = closed_ear if name == "eyes_closed" else open_ear
            n = len(rows)
            obj = n % 2 == 0
            belt = rng.random() < (belt_off if name == "belt_off" else belt_on)
            rows.append(
                CalRow(
                    t,
                    name,
                    face=True,
                    yaw=yaw + rng.normal(0, 1.0),
                    pitch=pitch + rng.normal(0, 1.0),
                    distance_cm=62.0,
                    face_width_px=130.0,
                    ear_left=ear + rng.normal(0, 0.012),
                    # the far eye: narrower, and it hardly seems to close (seen from the side)
                    ear_right=(0.17 if name == "eyes_closed" else ear * 0.8) + rng.normal(0, 0.012),
                    width_left=30.0,
                    width_right=22.0,
                    torso_brightness=light if obj else None,
                    torso_contrast=20.0 if obj else None,
                    object_frame=obj,
                    belt_seen=belt if obj else None,
                    belt_score=0.8 if obj and belt else None,
                    phones=[HOLDER] if obj and holder and rng.random() < 0.6 else [],
                    # driver-lock update: the driver's face, right of the picture
                    face_x=0.66 + seat_rng.normal(0, 0.005) if seat else None,
                    face_y=0.33 + seat_rng.normal(0, 0.005) if seat else None,
                    face_w=0.106 if seat else None,
                )
            )
            t += 1 / FPS
    return rows


def verdict(cal, part):
    return next(v for v in cal.verdicts if v.part == part)


def test_the_drivers_seat_is_measured_on_the_road_frames():
    """Driver-lock update: the median face position of the road steps becomes the seat."""
    cal = analyse(session())
    seat = cal.settings.seat
    assert seat.center_x == pytest.approx(0.66, abs=0.003)
    assert seat.center_y == pytest.approx(0.33, abs=0.003)
    assert seat.face_width == pytest.approx(0.106)
    assert verdict(cal, "Seat").grade == "PASS"
    assert cal.measured["seat"]["x"] == seat.center_x


def test_an_old_recording_has_no_seat_and_says_so():
    """A recording made before 0.7.8 (dms.calibrate --from) has no face position."""
    cal = analyse(session(seat=False))
    seat_verdict = verdict(cal, "Seat")
    assert seat_verdict.grade == "WARN" and "learned in the first 20 s" in seat_verdict.text
    assert not cal.settings.seat.calibrated


def test_a_face_on_the_passenger_side_is_a_warning():
    rows = [replace(r, face_x=0.2) if r.face_x is not None else r for r in session()]
    seat_verdict = verdict(analyse(rows), "Seat")
    assert seat_verdict.grade == "WARN" and "driver_side" in seat_verdict.todo


def test_the_steps_take_about_a_minute_and_a_half():
    plan = schedule(STEPS)
    assert plan[0][0] == 0 and 80 <= plan[-1][1] <= 110
    assert [s.name for s in STEPS].count("eyes_closed") == 2


def test_a_good_session_passes_and_sets_every_value():
    cal = analyse(session())
    assert [v.grade for v in cal.verdicts] == ["PASS"] * 7, format_report(cal, None)
    a, e, b = cal.settings.attention, cal.settings.eyes, cal.settings.behaviours
    assert a.start_neutral_yaw_deg == pytest.approx(3.0, abs=0.3)
    assert a.start_neutral_pitch_deg == pytest.approx(-9.0, abs=0.3)
    assert a.yaw_limit_deg == pytest.approx(31.0, abs=0.5)  # left mirror 23 + 8
    assert a.yaw_left_limit_deg == pytest.approx(31.0, abs=0.5)  # accuracy update: each side
    assert a.yaw_right_limit_deg == pytest.approx(25.0, abs=0.5)  # 16 + 8 = 24: the minimum 25
    assert a.pitch_down_limit_deg == pytest.approx(28.0, abs=0.5)  # gauges 20 + 8
    assert a.pitch_up_limit_deg == pytest.approx(20.0, abs=0.5)  # 12 up + 8: the minimum 20
    assert e.eye_mode == "wider"  # the left eye looks wider and separates best
    assert 0.3 < e.close_ratio < e.open_ratio < 1
    assert e.default_open_ear == pytest.approx(0.24, abs=0.01)
    assert len(b.ignore) == 1 and b.ignore[0].kind == "phone"
    zone = b.ignore[0].box  # the holder's box, a little bigger on every side
    assert (
        zone[0] < HOLDER[0] and zone[1] < HOLDER[1] and zone[2] > HOLDER[2] and zone[3] > HOLDER[3]
    )
    assert iou(zone, HOLDER) > 0.5


def test_eyes_that_do_not_change_fail_and_keep_the_defaults():
    cal = analyse(session(closed_ear=0.22))  # the camera cannot see the eyelids
    eyes = verdict(cal, "Eyes")
    assert eyes.grade == "FAIL" and "NOT reliable" in eyes.todo
    assert cal.settings.eyes.eye_mode == "both" and cal.settings.eyes.close_ratio == 0.5


def test_drive_7_the_closed_line_sits_just_above_closed_eyes():
    """0.7.7: your tilt calibration (open 0.245, closed 0.159) gave 0.805 - "closed" at EAR
    0.23 in the car, 12 false eye alarms. Now: closed eyes' 90th percentile / open eyes' 80th,
    at most 0.65; open again 0.15 higher."""
    e = analyse(session(open_ear=0.245, closed_ear=0.159)).settings.eyes
    assert e.close_ratio == pytest.approx(0.65)  # 0.159 / 0.245 = 0.65 (the cap)
    assert e.open_ratio == pytest.approx(0.80)
    e = analyse(session(open_ear=0.30, closed_ear=0.12)).settings.eyes
    assert 0.40 <= e.close_ratio < 0.5  # clearly closed eyes: well below the cap


def test_a_dark_chest_fails_the_seatbelt_check():
    belt = verdict(analyse(session(light=4.0, belt_on=0.2)), "Seatbelt")
    assert belt.grade == "FAIL" and "IR light" in belt.todo


def test_a_belt_the_model_misses_is_a_warning():
    belt = verdict(analyse(session(belt_on=0.5)), "Seatbelt")
    assert belt.grade == "WARN" and "seen 50%" in belt.text


def test_nothing_fixed_nothing_ignored():
    cal = analyse(session(holder=False))
    assert cal.settings.behaviours.ignore == ()


def test_no_face_fails_early():
    rows = session()
    for r in rows:
        r.face, r.face_width_px = False, None
    cal = analyse(rows)
    assert [v.part for v in cal.verdicts] == ["Face"] and cal.verdicts[0].grade == "FAIL"


def test_fixed_objects_groups_boxes_in_one_place():
    a, b = (0.1, 0.1, 0.2, 0.2), (0.6, 0.6, 0.7, 0.7)
    frames = [[a], [a], [a, b], [], [(0.101, 0.1, 0.2, 0.201)]]
    found = fixed_objects(frames)
    assert len(found) == 1 and found[0][1] == pytest.approx(0.8)
    assert fixed_objects([]) == []


def test_rows_round_trip_through_a_csv(tmp_path):
    rows = session()[:200]
    again = read_rows(write_rows(tmp_path / "cal.csv", rows))
    assert len(again) == 200
    assert again[10].step == rows[10].step and again[10].face is True
    assert again[0].phones == [pytest.approx(HOLDER)] or again[0].phones == []
    assert again[1].object_frame is False and again[1].belt_seen is None


def test_main_from_a_saved_session_writes_settings_driver_monitor_can_read(tmp_path, capsys):
    source = write_rows(tmp_path / "cal.csv", session())
    out = tmp_path / "config" / "dms_settings.json"
    assert main(["--from", str(source), "--out", str(out)]) == 0
    report = capsys.readouterr().out
    assert "Eyes           : PASS" in report and "0 FAIL, 0 WARN" in report
    settings, about = load_settings(out)
    assert settings.eyes.eye_mode == "wider" and about["made_by"] == "dms.calibrate"
    assert about["recording"] == str(source)
    assert json.loads(out.read_text())["attention"]["yaw_limit_deg"] == pytest.approx(31, abs=1)


def test_dry_run_writes_nothing(tmp_path, capsys):
    source = write_rows(tmp_path / "cal.csv", session())
    out = tmp_path / "s.json"
    assert main(["--from", str(source), "--out", str(out), "--dry-run"]) == 0
    assert not out.exists() and "not written (--dry-run)" in capsys.readouterr().out


def test_a_simulated_calibration_runs_end_to_end(tmp_path, monkeypatch, capsys):
    """The real tool with FakeCamera and the scripted driver - steps 4 x shorter, to be quick
    (the scripted driver does not follow the prompts, so the report itself means nothing)."""
    import dms.calibrate as calibrate

    short = tuple(
        replace(s, seconds=s.seconds / 4, skip_start_s=0.2, skip_end_s=0.0) for s in STEPS
    )
    monkeypatch.setattr(calibrate, "STEPS", short)
    monkeypatch.chdir(tmp_path)
    assert main(["--simulated", "--audio", "none", "--out", "s.json"]) == 0
    out = capsys.readouterr().out
    assert "Close your eyes now." in out and "Measurements saved: recordings/calibration_" in out
    assert (tmp_path / "s.json").is_file()
    saved = list((tmp_path / "recordings").glob("calibration_*.csv"))
    assert len(saved) == 1 and len(read_rows(saved[0])) > 600  # about 24 s at 30 fps
