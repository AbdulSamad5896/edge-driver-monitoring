"""Tests for update 0.9.8: the object model in its own lane (--pipeline), step times."""

import time

import numpy as np
import pytest

from dms import driver_monitor as dm
from dms import pipeline_check
from dms.camera import Frame
from dms.driver_view import DriverView, ViewChoice
from dms.face_detection import FaceDetector
from dms.face_landmarks import LandmarkEstimator
from dms.face_pipeline import FaceAnalyzer
from dms.object_detection import ObjectDetector
from dms.object_labels import COCO_LABELS, DMS_LABELS
from dms.object_lane import ModelSteps, ObjectLane
from dms.object_models import ObjectModels
from dms.simulated_driver import ScriptedDriverModel
from dms.simulated_models import SimulatedDetectorModel
from dms.simulated_objects import ScriptedObjectModel

FPS = 30
IMAGE = np.zeros((720, 1280, 3), dtype=np.uint8)


def frames(n):
    return [Frame(IMAGE, 5_000_000_000 + i * 1_000_000_000 // FPS, i) for i in range(n)]


def models():
    """The scripted driver, and two object models taking turns (as in your car)."""
    analyzer = FaceAnalyzer(
        FaceDetector(SimulatedDetectorModel()), LandmarkEstimator(ScriptedDriverModel(fps=FPS))
    )
    main = ObjectDetector(ScriptedObjectModel(DMS_LABELS, fps=FPS / 4), DMS_LABELS)
    phone = ObjectDetector(ScriptedObjectModel(COCO_LABELS, fps=FPS / 4), COCO_LABELS)
    return analyzer, ObjectModels(main, phone, ViewChoice(main="full", phone="driver"))


def looked_all(pipeline, n=600, object_every=2):
    analyzer, detector = models()
    steps = ModelSteps(analyzer, detector, DriverView(), object_every, pipeline)
    out = []
    try:
        for frame in frames(n):
            out += steps.push(frame)
        out += steps.flush()
    finally:
        steps.close()
    return out


def test_the_lane_gives_back_what_the_model_found():
    class Doubler:
        def detect(self, image, view=None):
            return image * 2, view

    lane = ObjectLane(Doubler())
    try:
        lane.submit(np.array([1, 2]), "v")
        assert lane.busy
        result, view = lane.result()
        assert result.tolist() == [2, 4] and view == "v" and not lane.busy
        with pytest.raises(RuntimeError):
            lane.result()  # nothing submitted
        lane.submit(np.array([1]))
        with pytest.raises(RuntimeError):
            lane.submit(np.array([2]))  # the first one's result not taken
        lane.result()
    finally:
        lane.close()
    assert lane.stats.jobs == 2


def test_a_model_error_comes_out_of_the_lane_unchanged():
    class Broken:
        def detect(self, image, view=None):
            raise ValueError("chip gone")

    lane = ObjectLane(Broken())
    try:
        lane.submit(IMAGE)
        with pytest.raises(ValueError, match="chip gone"):
            lane.result()
    finally:
        lane.close()


def test_side_by_side_gives_exactly_the_same_results():
    one_by_one = looked_all(pipeline=False)
    side_by_side = looked_all(pipeline=True)
    assert len(one_by_one) == len(side_by_side) == 600
    for a, b in zip(one_by_one, side_by_side, strict=True):
        assert a.frame.index == b.frame.index
        assert pipeline_check.fingerprint(a) == pipeline_check.fingerprint(b)
    assert sum(x.objects is not None for x in one_by_one) == 300  # every 2nd picture
    assert any(x.used is not None for x in one_by_one)  # the phone model's driver view


def test_each_picture_comes_out_one_later_and_the_last_on_flush():
    analyzer, detector = models()
    steps = ModelSteps(analyzer, detector, DriverView(), 2, pipeline=True)
    try:
        first, second, third = frames(3)
        assert steps.push(first) == []
        assert [x.frame.index for x in steps.push(second)] == [0]
        assert [x.frame.index for x in steps.push(third)] == [1]
        assert [x.frame.index for x in steps.flush()] == [2]
        assert steps.flush() == []
    finally:
        steps.close()


class SlowFace:
    """Stands in for the face models: 12 ms, mostly waiting for the chip (no GIL)."""

    def analyze(self, image):
        time.sleep(0.012)
        return pipeline_check_result()


class SlowObjects:
    def wants_view(self):
        return False

    def detect(self, image, view=None):
        time.sleep(0.012)
        return None


def pipeline_check_result():
    class R:
        driver = None
        faces = ()
        landmarks = None

    return R()


def test_side_by_side_is_faster_when_the_models_wait_for_the_chip():
    def run(pipeline):
        steps = ModelSteps(SlowFace(), SlowObjects(), DriverView(), 1, pipeline)
        start = time.perf_counter()
        for frame in frames(40):
            steps.push(frame)
        steps.flush()
        steps.close()
        return time.perf_counter() - start

    one_by_one, side_by_side = run(False), run(True)
    assert one_by_one > 0.9  # 40 x 24 ms
    assert side_by_side < 0.75 * one_by_one  # about 40 x 12 ms


def test_pipeline_check_says_identical_with_the_scripted_models(capsys):
    assert pipeline_check.main(["--simulated", "--pictures", "40"]) == 0
    out = capsys.readouterr().out
    assert "IDENTICAL - 40 of 40" in out and "ms per picture" in out


def test_pipeline_check_says_different_when_they_differ(capsys, monkeypatch):
    calls = []

    def fake_pass(frames, args, seat, pipeline):
        calls.append(pipeline)
        prints = [((), None, None, None, None, None)] * len(frames)
        if pipeline:
            prints = prints[:-1] + [((), ("x",), None, None, None, None)]
        return prints, 10.0

    monkeypatch.setattr(pipeline_check, "run_pass", fake_pass)
    assert pipeline_check.main(["--simulated", "--pictures", "20"]) == 1
    assert "DIFFERENT - 19 of 20" in capsys.readouterr().out and calls == [False, True]
    with pytest.raises(SystemExit):
        pipeline_check.main(["--pictures", "5"])


def test_driver_monitor_pipeline_option_and_report_rows():
    assert dm.build_parser().parse_args([]).pipeline == "on"  # 0.9.9 part 2: the default
    assert dm.build_parser().parse_args(["--pipeline", "off"]).pipeline == "off"
    assert dm.build_parser().parse_args(["--pipeline", "on"]).pipeline == "on"
    run = dm.MonitorRun()
    for _ in range(4):
        run.pipeline_ms.add(18.0)
        run.state_ms.add(1.0)
    run.frames, run.object_frames = 4, 2
    run.object_ms.add(20.0)
    run.object_ms.add(20.0)
    for key, ms in (("face detect.prepare", 2.0), ("face detect.model", 9.0),
                    ("face detect.decode", 3.0), ("objects model", 15.0)):  # fmt: skip
        run.steps.setdefault(key, dm.RunningStats()).add(ms)
    rows = dict(dm.step_rows(run, 31.0, "off", None))
    assert rows["Face steps"].startswith("find: prepare 2.0 / chip 9.0 / decode 3.0 ms")
    assert rows["Object steps"] == "prepare - / chip 15.0 / decode - ms"
    assert rows["Pipeline"].startswith("off")
    assert rows["Rest of loop"].startswith("2.0 ms per picture")  # 31 - (18 + 10 + 1)
    analyzer, detector = models()
    steps = ModelSteps(analyzer, detector, DriverView(), 2, pipeline=True)
    steps.close()
    rows = dict(dm.step_rows(run, 21.0, "on", steps.lane))
    assert rows["Pipeline"].startswith("on: the object model ran in its own lane 0 times")
    assert "+8.0 ms gained" in rows["Overlap"]
