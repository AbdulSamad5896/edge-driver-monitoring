"""Automated tests for dms.drive_replay: the same drive, through the trackers again.

The strongest test of a replay tool: replay a recording with the SAME settings the car used,
and the result must be what the car decided. Then change one setting and see the change.
"""

import csv
import json

import pytest

from dms import driver_monitor as dm
from dms.distraction import AttentionSettings
from dms.drive_replay import main, read_frames, reconstruct_raw


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    """36 s of the scripted driver at a pretend 60 km/h, with every file saved."""
    folder = tmp_path_factory.mktemp("drive")
    code = dm.main(
        ["--simulated", "--seconds", "36", "--speed", "60", "--settings", "none",
         "--prefix", str(folder / "drive")]
    )  # fmt: skip
    assert code == 0
    return folder / "drive_signals.csv"


def table(out):
    """{condition: (recorded alerts, replayed alerts)} from the printed table."""
    result = {}
    for line in out.splitlines():
        parts = line.replace("|", " ").split()
        if len(parts) >= 7 and parts[0].isupper() and parts[1][0].isdigit():
            result[parts[0]] = (int(parts[3]), int(parts[6]))
    return result


def test_the_same_settings_give_the_same_alerts(recording, capsys):
    # The scripted drive's eye alarms sounded (--simulated): replay them sounding too
    assert main([str(recording), "--settings", "none", "--eye-alerts", "on"]) == 0
    out = capsys.readouterr().out
    assert "Columns            : new (raw values)" in out
    rows = table(out)
    assert rows and all(before == after for before, after in rows.values()), out


def test_the_replay_quiets_the_eye_alarms_as_the_car_does_since_0_7_8(recording, capsys):
    assert main([str(recording), "--settings", "none"]) == 0
    rows = table(capsys.readouterr().out)
    recorded, replayed = rows["MICROSLEEP"]
    assert recorded >= 1 and replayed == 0  # recorded only (INFO): no sound


def test_one_changed_setting_changes_the_replay(recording, tmp_path, capsys):
    strict = tmp_path / "strict.json"
    strict.write_text(json.dumps({"attention": {"long_distraction_s": 10.0}}))
    assert main([str(recording), "--settings", str(strict), "--alerts"]) == 0
    out = capsys.readouterr().out
    recorded, replayed = table(out)["DISTRACTED"]
    assert recorded >= 1 and replayed == 0  # nobody looks away 10 s in the scripted minute
    assert "(-" in out and "Settings           : " in out


def test_an_older_recording_is_rebuilt_from_its_relative_angles(recording, tmp_path, capsys):
    """Drop the raw columns, as in a recording from before the calibration update."""
    old = tmp_path / "old_signals.csv"
    with recording.open(newline="") as src, old.open("w", newline="") as dst:
        reader = csv.DictReader(src)
        keep = reader.fieldnames[: reader.fieldnames.index("vehicle") + 1]
        writer = csv.DictWriter(dst, fieldnames=keep)
        writer.writeheader()
        for row in reader:
            writer.writerow({k: row[k] for k in keep})
    frames, raw = read_frames(old)
    assert not raw
    reconstruct_raw(frames, AttentionSettings())
    real, _ = read_frames(recording)
    pairs = [(a.values["raw_yaw"], b.values["raw_yaw"]) for a, b in zip(frames, real, strict=True)
             if a.values["raw_yaw"] is not None and b.values["raw_yaw"] is not None]  # fmt: skip
    errors = sorted(abs(x - y) for x, y in pairs)
    # The car smoothed the angles before saving them; the raw column is unsmoothed. So the
    # rebuilt angle is a smoothed one: a few degrees off while the head moves, close at rest.
    assert errors[len(errors) // 2] < 3.0
    assert main([str(old), "--settings", "none", "--eye-alerts", "on"]) == 0
    out = capsys.readouterr().out
    assert "older (raw angles rebuilt" in out
    rows = table(out)
    assert all(before == after for before, after in rows.values()), out  # the same alerts


def test_a_missing_file_is_an_error(tmp_path, capsys):
    assert main([str(tmp_path / "none.csv"), "--settings", "none"]) == 1
    assert "not found" in capsys.readouterr().err
