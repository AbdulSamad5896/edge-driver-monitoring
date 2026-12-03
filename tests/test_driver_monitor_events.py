"""Automated tests for Stage 5 inside dms.driver_monitor and dms.event_replay, without hardware.

The scripted drive of Stages 3 and 4 runs through the real pipeline and the real event
engine; the replay program must then find exactly the same events in the saved CSV.
Stage 6: the speed now comes from a SpeedSource (here: none, or FixedSpeed for --speed).
"""

import numpy as np
import pytest
from face_samples import INTRINSICS
from test_driver_monitor import passing_camera_result

from dms import driver_monitor as dm
from dms import event_replay
from dms.camera import Frame
from dms.driver_state import Condition, DriverMonitor, MonitorSettings
from dms.event_log import read_jsonl
from dms.event_rules import EventSettings, Severity
from dms.face_detection import FaceDetector
from dms.face_landmarks import LandmarkEstimator
from dms.face_pipeline import FaceAnalyzer
from dms.object_detection import ObjectDetector
from dms.object_labels import DMS_LABELS
from dms.signal_log import ALERT_COLORS, render_chart
from dms.simulated_driver import ScriptedDriverModel
from dms.simulated_models import SimulatedDetectorModel
from dms.simulated_objects import ScriptedObjectModel
from dms.speed_source import FixedSpeed, NoSpeed

FPS = 30
FRAME_NS = 1_000_000_000 // FPS
IMAGE = np.zeros((720, 1280, 3), dtype=np.uint8)


def scripted_drive(seconds=60, source=None):
    """Stages 3 and 4's scripted driver and objects, Stage 6's speed source (none by
    default), then Stage 5's engine - frame by frame, as driver_monitor.main() does."""
    analyzer = FaceAnalyzer(
        FaceDetector(SimulatedDetectorModel()), LandmarkEstimator(ScriptedDriverModel(fps=FPS))
    )
    detector = ObjectDetector(ScriptedObjectModel(DMS_LABELS, fps=FPS), DMS_LABELS)
    monitor, run = DriverMonitor(INTRINSICS), dm.MonitorRun()
    source = source or NoSpeed()
    lines = []
    for n in range(round(seconds * FPS)):
        frame = Frame(IMAGE, 5_000_000_000 + n * FRAME_NS, n)
        result = analyzer.analyze(IMAGE)
        objects = detector.detect(IMAGE)
        state = monitor.update(frame.timestamp_ns, result, objects)
        lines += run.record(frame, result, state, objects, source.sample(state.t))
    lines += run.finish()
    return run, lines


@pytest.fixture(scope="module")
def minute():
    """One scripted minute, shared by the tests below (it takes a few seconds to run)."""
    return scripted_drive()


def test_the_scripted_minute_makes_these_alerts(minute):
    run, _ = minute
    got = [(a.condition, a.severity, a.reason, a.t) for a in run.engine.alerts]
    expected = [
        (Condition.NO_SEATBELT, Severity.WARNING, "first", 4.03),
        (Condition.MICROSLEEP, Severity.URGENT, "first", 13.03),
        # 0.7.7: smoking is judged once 20 s are measured (6 % of 30 s), then holds
        (Condition.SMOKING, Severity.WARNING, "first", 20.03),
        (Condition.DISTRACTED, Severity.WARNING, "first", 30.33),
        (Condition.PHONE_USE, Severity.WARNING, "first", 35.80),
        (Condition.PHONE_USE, Severity.WARNING, "repeat", 40.80),
        (Condition.ATTENTION_SHARING, Severity.WARNING, "first", 45.30),
        (Condition.MICROSLEEP, Severity.CRITICAL, "repeat offender", 49.03),
        (Condition.SLEEP, Severity.CRITICAL, "first", 51.03),  # before DROWSY: more severe
        (Condition.DROWSY, Severity.WARNING, "first", 53.03),
        (Condition.FACE_LOST, Severity.WARNING, "first", 55.03),
    ]
    assert len(got) == len(expected)
    for (c, s, r, t), (ec, es, er, et) in zip(got, expected, strict=True):
        assert (c, s, r) == (ec, es, er)
        assert t == pytest.approx(et, abs=0.1), c


def test_the_yawn_is_an_event_without_an_alert(minute):
    run, _ = minute
    (yawn,) = [e for e in run.engine.events if e.condition == Condition.YAWNING]
    assert yawn.alerts == 0 and yawn.severity == Severity.INFO
    assert len(run.engine.events) == 11 and not run.engine.open_events()


def test_the_terminal_shows_events_alerts_and_the_end(minute):
    _, lines = minute
    text = "\n".join(lines)
    assert "     4.03 s   # 1 NO_SEATBELT started (warning)" in text
    assert "# 8 ALERT critical - repeat offender" in text
    assert "    22.03 s   # 1 NO_SEATBELT ended after 15.0 s, 1 alert" in text
    assert "    59.77 s   # 7 ATTENTION_SHARING ended after 12.5 s, 1 alert" in text
    # Update 0.7.9: SMOKING ends 60 s after the last sighting (one event per cigarette) -
    # in this one-minute run it lasts until the run stops
    assert lines[-2:] == [
        "    59.97 s   # 9 DROWSY ended after 10.8 s, 1 alert (the run stopped)",
        "    59.97 s   # 3 SMOKING ended after 39.9 s, 1 alert (the run stopped)",
    ]


def test_the_report_counts_events_and_alerts(minute):
    run, _ = minute
    report = dm.format_report(passing_camera_result(), run, "camera", "models", [], None)
    assert "Speed             : none - speed unknown, treated as moving" in report
    assert "Vehicle           : no source - speed unknown" in report
    assert "Phone Use         : 1 x, active 7.6 s in total; 1 event, 2 alerts" in report
    assert "Microsleep        : 2 x, active 2.6 s in total; 2 events, 2 alerts" in report
    assert "Events            : 11 - 10 with an alert, 1 silent" in report
    assert "Alerts            : 11 - warning 8, urgent 1, critical 2" in report


def test_the_chart_shows_the_alert_triangles(minute):
    run, _ = minute
    settings = MonitorSettings()
    plain = render_chart(run.signals.rows, settings)
    marked = render_chart(run.signals.rows, settings, run.engine.alerts)
    assert plain.shape == marked.shape
    yellow = np.all(marked == ALERT_COLORS[Severity.WARNING], axis=2).sum()
    assert yellow > 8 * 20  # 8 warning triangles, each dozens of pixels
    assert np.all(plain == ALERT_COLORS[Severity.WARNING], axis=2).sum() == 0


def test_at_15_kmh_only_smoking_and_face_lost_make_events():
    run, _ = scripted_drive(seconds=60, source=FixedSpeed(15.0))
    conditions = [e.condition for e in run.engine.events]
    # Smoking counts at any speed, face lost from 10 km/h; everything else needs 20 or more.
    assert conditions == [Condition.SMOKING, Condition.FACE_LOST]
    assert run.engine.events[0].speed_kmh == 15.0


def test_the_replay_of_the_saved_csv_finds_the_same_events(minute, tmp_path, capsys):
    run, _ = minute
    written = dm.save_files(run, tmp_path / "run", INTRINSICS, MonitorSettings())
    assert tmp_path / "run_events.jsonl" in written
    live = read_jsonl(tmp_path / "run_events.jsonl")
    assert live[0]["start_time"].startswith("20")  # a real date and time

    rows = event_replay.read_rows(tmp_path / "run_signals.csv")
    replayed = event_replay.replay(rows, EventSettings(), show=False)
    key = [(e.condition, e.severity, round(e.start_t, 2), e.alerts) for e in replayed.events]
    live_key = [
        (Condition(r["condition"]), Severity[r["severity"].upper()], round(r["start_s"], 2),
         len(r["alerts"]))
        for r in live
    ]  # fmt: skip
    assert key == live_key

    assert event_replay.main([str(tmp_path / "run_signals.csv"), "--summary"]) == 0
    out = capsys.readouterr().out
    assert "Events             : 11" in out and "# 1" not in out  # --summary: no event lines


def test_main_with_a_pretend_speed(tmp_path, capsys):
    prefix = tmp_path / "run"
    assert (
        dm.main(["--simulated", "--seconds", "0.5", "--speed", "30", "--prefix", str(prefix)]) == 0
    )
    output = capsys.readouterr().out
    assert "Speed             : 30 km/h (pretend, --speed)" in output
    assert "Events            : 0 - 0 with an alert, 0 silent" in output
    with pytest.raises(SystemExit) as stop:
        dm.main(["--simulated", "--speed", "-5"])
    assert stop.value.code == 2


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("t,face\n0.0,True\n", "has no column conditions"),
        ("t,conditions\n0.0,\n0.5,TEXTING\n", "line 3"),
        ("t,conditions\nzero,\n", "line 2"),
    ],
)
def test_replay_explains_files_it_cannot_read(tmp_path, capsys, content, message):
    path = tmp_path / "bad.csv"
    path.write_text(content)
    assert event_replay.main([str(path)]) == 1
    assert message in capsys.readouterr().err


def test_replay_options(tmp_path, capsys):
    path = tmp_path / "s.csv"
    path.write_text("t,conditions\n0.0,SMOKING\n1.0,SMOKING\n9.0,\n")
    assert event_replay.main([str(path), "--speed", "40", "--out", str(tmp_path / "e.jsonl")]) == 0
    out = capsys.readouterr().out
    assert "# 1 SMOKING started (warning)" in out and "Saved" in out
    assert read_jsonl(tmp_path / "e.jsonl")[0]["speed_kmh"] == 40.0
    assert event_replay.main([str(tmp_path / "missing.csv")]) == 1
    assert "not found - run python -m dms.driver_monitor first" in capsys.readouterr().err
    for bad in (["--speed", "-1"], ["--min-gap", "-1"]):
        with pytest.raises(SystemExit) as stop:
            event_replay.main([str(path), *bad])
        assert stop.value.code == 2
