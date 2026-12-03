"""Automated tests for dms.face_benchmark: simulated camera and models, no hardware."""

import argparse
import sys

import cv2
import numpy as np
import pytest

from dms import face_benchmark as fb
from dms.camera import Frame
from dms.camera_benchmark import BenchmarkResult
from dms.face_pipeline import FaceResult, open_face_analyzer


def passing_camera_result():
    """A Stage 1 result that passes on its own: 30 fps, no drops."""
    result = BenchmarkResult(target_fps=30.0, frames=31, last_timestamp_ns=1_000_000_000)
    result.work_ms.add(8.0)
    return result


def stats_with_faces(faces, frames):
    """FaceStats after `frames` frames, `faces` of them with the driver found."""
    stats = fb.FaceStats()
    with open_face_analyzer(simulated=True) as analyzer:
        with_face = analyzer.analyze(np.zeros((720, 1280, 3), dtype=np.uint8))
    without_face = FaceResult([], None, None, {"detect.model": 4.0, "total": 5.0})
    for number in range(frames):
        frame = Frame(np.zeros((720, 1280, 3), dtype=np.uint8), number, number)
        stats.record(frame, with_face if number < faces else without_face)
    return stats


def test_stats_count_faces_and_steps():
    stats = stats_with_faces(faces=3, frames=4)
    assert (stats.frames, stats.with_face, stats.with_landmarks) == (4, 3, 3)
    assert stats.face_percent == pytest.approx(75.0)
    assert stats.timings_ms["total"].count == 4
    assert stats.timings_ms["landmarks.model"].count == 3  # only frames with a face
    assert "face  75.0 %" in stats.progress_text()


def test_judge_passes_with_a_face_in_most_frames():
    passed, reason = fb.judge_face(passing_camera_result(), stats_with_faces(9, 10))
    assert passed, reason


def test_judge_fails_without_a_face():
    passed, reason = fb.judge_face(passing_camera_result(), stats_with_faces(1, 10))
    assert not passed
    assert "sit 0.5 to 1 m" in reason


def test_judge_fails_first_on_dropped_frames():
    camera = passing_camera_result()
    camera.dropped = 10
    passed, reason = fb.judge_face(camera, stats_with_faces(10, 10))
    assert not passed and "dropped" in reason


def test_report_shows_each_step():
    report = fb.format_face_report(
        passing_camera_result(), stats_with_faces(9, 10), "camera", "models", [], 48.0
    )
    assert "Detection      : prepare" in report
    assert "Landmarks      : prepare" in report
    assert "48.0 C" in report and "Result         : PASS" in report


def test_report_when_no_face_was_ever_seen():
    report = fb.format_face_report(
        passing_camera_result(), stats_with_faces(0, 5), "camera", "models", [], None
    )
    assert "Landmarks      : not run (no face found)" in report
    assert "FAIL" in report


def test_snapshots_are_saved_in_bgr(tmp_path):
    stats = stats_with_faces(faces=2, frames=3)
    written = fb.save_snapshots(stats, tmp_path / "face.jpg")
    assert [path.name for path in written] == ["face.jpg", "face_crop.jpg"]
    assert cv2.imread(str(written[0])).shape == (720, 1280, 3)
    assert cv2.imread(str(written[1])).shape == (384, 384, 3)


def test_parse_lens_position():
    assert fb.parse_lens_position("1.5") == 1.5
    assert fb.parse_lens_position("none") is None
    with pytest.raises(argparse.ArgumentTypeError):
        fb.parse_lens_position("near")


def test_main_simulated_end_to_end(tmp_path, capsys):
    snapshot = tmp_path / "face.jpg"
    exit_code = fb.main(["--simulated", "--seconds", "0.5", "--snapshot", str(snapshot)])
    output = capsys.readouterr().out
    assert exit_code == 0, output
    assert "Result         : PASS" in output
    assert "simulated SCRFD + simulated face_landmarks_lite" in output
    assert snapshot.exists() and (tmp_path / "face_crop.jpg").exists()


class CameraThatMustNotStart:
    def __enter__(self):
        pytest.fail("the camera was started although the models failed to load")


def test_models_load_before_the_camera_starts(capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "hailo_platform", None)  # as if Hailo were not installed
    monkeypatch.setattr(fb, "open_camera", lambda settings, fake: CameraThatMustNotStart())
    assert fb.main(["--no-snapshot"]) == 1
    assert "ERROR: hailo_platform is not available" in capsys.readouterr().err


def test_main_rejects_a_bad_threshold():
    with pytest.raises(SystemExit) as stop:
        fb.main(["--simulated", "--score-threshold", "1.5"])
    assert stop.value.code == 2
