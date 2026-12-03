"""Automated tests for dms.driver_monitor: the Stage 3 program, without hardware.

Stage 5 changed one test: the files saved now include the events (s3_events.jsonl).
"""

import csv
import sys

import cv2
import numpy as np
import pytest
from face_samples import INTRINSICS, face_result

from dms import driver_monitor as dm
from dms.camera import Frame
from dms.camera_benchmark import BenchmarkResult
from dms.driver_state import Condition, DriverMonitor, MonitorSettings
from dms.simulated_driver import ScriptPose

FRAME_NS = 1_000_000_000 // 30


def passing_camera_result():
    """A Stage 1 result that passes on its own: 30 fps, no drops."""
    result = BenchmarkResult(target_fps=30.0, frames=31, last_timestamp_ns=1_000_000_000)
    result.work_ms.add(8.0)
    return result


def recorded_run(poses):
    """A MonitorRun after one frame per entry of `poses` (None = no face)."""
    run, monitor = dm.MonitorRun(), DriverMonitor(INTRINSICS)
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    for n, pose in enumerate(poses):
        result = face_result(pose)
        run.record(Frame(image, n * FRAME_NS, n), result, monitor.update(n * FRAME_NS, result))
    return run


def test_condition_log_reports_starts_and_ends():
    log = dm.ConditionLog()
    assert log.update(1.0, frozenset()) == []
    started = log.update(2.0, frozenset({Condition.YAWNING}))
    assert started == ["     2.00 s   + YAWNING"]
    assert log.update(2.5, frozenset({Condition.YAWNING})) == []
    ended = log.update(4.0, frozenset())
    assert ended == ["     4.00 s   - YAWNING  (2.0 s)"]
    log.update(5.0, frozenset({Condition.YAWNING}))
    assert log.summary(now=6.0) == {Condition.YAWNING: (2, pytest.approx(3.0))}


def test_run_counts_faces_and_remembers_the_first_frame_of_each_condition():
    poses = [ScriptPose()] * 360 + [ScriptPose(eye_open=0.2)] * 40 + [None] * 10
    run = recorded_run(poses)
    assert (run.frames, run.with_face) == (410, 400)
    assert Condition.MICROSLEEP in run.first_seen
    frame, _, state = run.first_seen[Condition.MICROSLEEP]
    assert 390 <= frame.index <= 391  # 1 s (30 frames) after frame 360, +- smoothing
    assert len(run.signals.rows) == 410


def test_judge_needs_a_face_in_most_frames():
    good = recorded_run([ScriptPose()] * 20)
    bad = recorded_run([None] * 20)
    assert dm.judge_run(passing_camera_result(), good)[0]
    passed, reason = dm.judge_run(passing_camera_result(), bad)
    assert not passed and "sit 0.5 to 1 m" in reason


def test_report_lists_every_condition():
    report = dm.format_report(
        passing_camera_result(), recorded_run([ScriptPose()] * 60), "camera", "models", [], 51.0
    )
    for condition in Condition:
        assert condition.value.title().replace("_", " ") in report
    assert "Open-eye EAR" in report and "Head distance     : median" in report
    assert "51.0 C" in report and "Result            : PASS" in report


def test_files_are_written_and_readable(tmp_path):
    poses = [ScriptPose()] * 360 + [ScriptPose(eye_open=0.2)] * 40
    run = recorded_run(poses)
    written = dm.save_files(run, tmp_path / "s3", INTRINSICS, MonitorSettings())
    names = [p.name for p in written]
    # Stage 5 adds the events file (the microsleep made one event)
    assert names == [
        "s3_signals.csv",
        "s3_signals.png",
        "s3_events.jsonl",
        "s3_driver.jpg",
        "s3_microsleep.jpg",
    ]
    with (tmp_path / "s3_signals.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 400 and rows[-1]["conditions"] == "MICROSLEEP"
    assert rows[0]["ear"] != "" and float(rows[0]["ear"]) == pytest.approx(0.234, abs=0.01)
    assert float(rows[0]["distance_cm"]) > 0
    assert cv2.imread(str(tmp_path / "s3_signals.png")) is not None


def test_main_simulated_end_to_end(tmp_path, capsys):
    prefix = tmp_path / "run"
    exit_code = dm.main(["--simulated", "--seconds", "0.5", "--prefix", str(prefix)])
    output = capsys.readouterr().out
    assert exit_code == 0, output
    assert "scripted face_landmarks_lite" in output and "Result            : PASS" in output
    assert (tmp_path / "run_signals.csv").exists() and (tmp_path / "run_driver.jpg").exists()


class CameraThatMustNotStart:
    def __enter__(self):
        pytest.fail("the camera was started although the models failed to load")


def test_models_load_before_the_camera_starts(capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "hailo_platform", None)  # as if Hailo were not installed
    monkeypatch.setattr(dm, "open_camera", lambda settings, fake: CameraThatMustNotStart())
    # --no-objects: this test is about the face models (Stage 4 tests the object model)
    assert dm.main(["--no-files", "--no-objects"]) == 1
    assert "ERROR: hailo_platform is not available" in capsys.readouterr().err


def test_main_rejects_bad_options():
    with pytest.raises(SystemExit) as stop:
        dm.main(["--simulated", "--seconds", "0"])
    assert stop.value.code == 2
