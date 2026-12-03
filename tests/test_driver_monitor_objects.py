"""Automated tests for Stage 4 in dms.driver_state and dms.driver_monitor, without hardware."""

import sys

import cv2
import numpy as np
import pytest
from face_samples import INTRINSICS
from test_driver_monitor import passing_camera_result

from dms import driver_monitor as dm
from dms.camera import Frame
from dms.driver_state import Condition, DriverMonitor, MonitorSettings
from dms.face_detection import FaceDetector
from dms.face_landmarks import LandmarkEstimator
from dms.face_pipeline import FaceAnalyzer
from dms.object_detection import ObjectDetector
from dms.object_labels import COCO_LABELS, DMS_LABELS
from dms.signal_log import SignalLog, render_chart
from dms.simulated_driver import ScriptedDriverModel
from dms.simulated_models import SimulatedDetectorModel
from dms.simulated_objects import ScriptedObjectModel
from dms.state_drawing import state_lines

FPS = 30
FRAME_NS = 1_000_000_000 // FPS
IMAGE = np.zeros((720, 1280, 3), dtype=np.uint8)


def scripted_minute(labels=DMS_LABELS, every=1, seconds=60):
    """Stage 3's scripted driver and Stage 4's scripted objects, through the real pipeline."""
    analyzer = FaceAnalyzer(
        FaceDetector(SimulatedDetectorModel()), LandmarkEstimator(ScriptedDriverModel(fps=FPS))
    )
    detector = ObjectDetector(ScriptedObjectModel(labels, fps=FPS / every), labels)
    monitor, run = DriverMonitor(INTRINSICS), dm.MonitorRun()
    start_ns = 5_000_000_000
    for n in range(round(seconds * FPS)):
        frame = Frame(IMAGE, start_ns + n * FRAME_NS, n)
        result = analyzer.analyze(IMAGE)
        objects = detector.detect(IMAGE) if n % every == 0 else None
        state = monitor.update(frame.timestamp_ns, result, objects)
        run.record(frame, result, state, objects)
    return run


def starts(run):
    """The time each condition FIRST started."""
    first = {}
    for episode in run.conditions.episodes:
        first.setdefault(episode.condition, episode.start)
    return first


def test_the_scripted_minute_with_objects():
    run = scripted_minute()
    expected = {  # condition: when the scripts make it start (see simulated_objects.py)
        Condition.NO_SEATBELT: 4.0,  # no belt from the start; min_valid_s = 4 s
        # cigarette from 3 s (60 % of frames); 0.7.7: judged once 20 s are measured
        Condition.SMOKING: 20.0,
        Condition.PHONE_USE: 35.8,  # phone from 33.5 s (80 % of frames): 60 % of 3 s
        # Stage 3's conditions are unchanged by Stage 4:
        Condition.MICROSLEEP: 13.0,
        Condition.YAWNING: 22.2,
        Condition.DISTRACTED: 30.3,
        Condition.ATTENTION_SHARING: 45.3,  # 0.7.7: the down limit 28, the script 38 degrees
        Condition.SLEEP: 51.0,
        Condition.FACE_LOST: 55.0,
    }
    first = starts(run)
    for condition, when in expected.items():
        assert first[condition] == pytest.approx(when, abs=0.35), condition
    ends = {e.condition: e.end for e in run.conditions.episodes}
    assert ends[Condition.NO_SEATBELT] == pytest.approx(19.0, abs=0.35)  # belt on at 15 s
    assert ends[Condition.PHONE_USE] == pytest.approx(43.4, abs=0.35)  # phone gone at 41.5 s
    assert run.object_frames == 60 * FPS
    assert run.counted["seatbelt"] > 40 * FPS and run.counted["phone"] > 5 * FPS


def test_running_the_object_model_on_every_second_frame():
    run = scripted_minute(every=2, seconds=37)
    first = starts(run)
    assert first[Condition.PHONE_USE] == pytest.approx(35.8, abs=0.35)
    assert first[Condition.NO_SEATBELT] == pytest.approx(4.0, abs=0.35)
    assert run.object_frames == round(37 * FPS / 2)


def test_a_coco_model_reports_phone_use_only():
    run = scripted_minute(COCO_LABELS, seconds=37)
    first = starts(run)
    assert Condition.PHONE_USE in first
    assert Condition.NO_SEATBELT not in first and Condition.SMOKING not in first
    state = run.last_state
    assert dm.driver_objects(run, state).endswith("cigarette n/a, seatbelt n/a")
    panel = state_lines(state)[-1]
    assert panel.startswith("phone ") and panel.endswith("belt missing n/a")


def test_without_objects_nothing_changes():
    analyzer = FaceAnalyzer(
        FaceDetector(SimulatedDetectorModel()), LandmarkEstimator(ScriptedDriverModel())
    )
    state = DriverMonitor(INTRINSICS).update(0, analyzer.analyze(IMAGE))
    assert not state.behaviour.phone.available and state.behaviour.objects == ()
    assert "n/a" in state_lines(state)[-1]


def test_report_and_chart_show_the_objects(tmp_path):
    run = scripted_minute(seconds=21)  # 0.7.7: smoking is judged once 20 s are measured
    report = dm.format_report(
        passing_camera_result(), run, "camera", "models", [], None, "scripted yolov8s"
    )
    assert "Object model      : scripted yolov8s" in report
    assert "Object detection  : mean" in report and "on 630 of 630 frames" in report
    assert "Driver's objects  : phone 0 frames, cigarette " in report
    assert "No Seatbelt       : 1 x" in report and "Smoking           : 1 x" in report
    chart = render_chart(run.signals.rows, MonitorSettings())
    assert chart.shape[1] == 1400 and chart.shape[0] > 4 * 170
    written = dm.save_files(run, tmp_path / "s4", INTRINSICS, MonitorSettings())
    names = [p.name for p in written]
    assert "s4_no_seatbelt.jpg" in names and "s4_smoking.jpg" in names
    assert cv2.imread(str(tmp_path / "s4_smoking.jpg")) is not None
    header = (tmp_path / "s4_signals.csv").read_text().splitlines()[0]
    assert "phone,cigarette,belt_missing,objects,conditions" in header


def test_main_simulated_with_objects(tmp_path, capsys):
    prefix = tmp_path / "run"
    assert dm.main(["--simulated", "--seconds", "0.5", "--prefix", str(prefix)]) == 0
    output = capsys.readouterr().out
    sees = "Object model  : scripted yolov8s (3 classes), labels dms: sees phone, cigarette, "
    assert sees in output
    assert "Result            : PASS" in output
    quick = ["--simulated", "--seconds", "0.3", "--no-files"]
    assert dm.main([*quick, "--object-labels", "coco"]) == 0
    assert "labels coco: sees phone - not cigarette, seatbelt" in capsys.readouterr().out
    assert dm.main([*quick, "--no-objects"]) == 0
    assert "Object model  : off (--no-objects)" in capsys.readouterr().out


def test_object_every_must_be_at_least_one():
    with pytest.raises(SystemExit) as stop:
        dm.main(["--simulated", "--object-every", "0"])
    assert stop.value.code == 2


class CameraThatMustNotStart:
    def __enter__(self):
        pytest.fail("the camera was started although a model was missing")


def test_a_missing_object_model_stops_before_the_chip_and_camera(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "hailo_platform", None)  # the chip is never opened
    monkeypatch.setattr(dm, "open_camera", lambda settings, fake: CameraThatMustNotStart())
    assert dm.main(["--no-files", "--objects", "models/no_such_model.hef"]) == 1
    error = capsys.readouterr().err
    assert "object model models/no_such_model.hef not found" in error
    assert "--object-labels coco" in error and "--no-objects" in error


def test_signal_rows_have_object_columns():
    log = SignalLog()
    run = scripted_minute(seconds=6)
    log.record(run.last_state)
    row = log.rows[0]
    assert row.belt_missing == pytest.approx(1.0) and row.objects >= 1
    assert "NO_SEATBELT" in row.conditions
