"""Automated tests for the cigarette check (dms.cigarette_net) and how it gates SMOKING."""

import time
from pathlib import Path

import numpy as np
import pytest

from dms.behaviours import BehaviourTracker
from dms.cigarette_net import (
    INPUT_SIZE,
    NET_PATH,
    WINDOW,
    CigaretteChecker,
    CigaretteNetError,
    load_checker,
    load_model,
    net_input,
    window,
)
from dms.driver_monitor import build_parser
from dms.face_detection import FaceDetection
from dms.object_detection import ObjectDetection, ObjectResult
from dms.object_labels import DMS_LABELS, kind_of, kinds_in
from dms.onnx_surgery import MNV2_FILE
from dms.signal_log import SignalRow

FPS = 30
FACE = FaceDetection((600.0, 200.0, 700.0, 330.0), 0.9, np.zeros((5, 2)))
FRAME = (1280, 720)
CIGARETTE = ObjectDetection("cigarette", kind_of("cigarette"), 0.7, (650.0, 300.0, 690.0, 312.0))
BELT = ObjectDetection("seatbelt", kind_of("seatbelt"), 0.8, (620.0, 330.0, 820.0, 600.0))
IMAGE = np.full((720, 1280, 3), 100, np.uint8)


class FakeModel:
    """Says the same probability for every picture - or the next one of a list, in turn."""

    def __init__(self, p, threshold: float = 0.5) -> None:
        self.ps = list(p) if isinstance(p, (list, tuple)) else [p]
        self.n = 0
        self.about = {"threshold": threshold, "trained": "test", "pictures": 1}

    def probability(self, x):
        p = self.ps[self.n % len(self.ps)]
        self.n += 1
        return np.full(len(x), p)


class FakeExtractor:
    def __init__(self) -> None:
        self.patches = []

    def features(self, patch):
        self.patches.append(patch)
        return np.zeros((2, 4), np.float32)


def checker(p: float, mode: str = "on", **kwargs) -> CigaretteChecker:
    return CigaretteChecker(FakeModel(p), FakeExtractor(), mode=mode, background=False, **kwargs)


def scene(*detections):
    return ObjectResult(tuple(detections), kinds_in(DMS_LABELS), FRAME)


def run(tracker, seconds, objects, start=0.0):
    return [
        tracker.update(start + n / FPS, FACE, objects, IMAGE) for n in range(round(seconds * FPS))
    ]


def first_on(states):
    hits = [i for i, s in enumerate(states) if s.cigarette.active]
    return hits[0] / FPS if hits else None


def test_the_window_is_cut_at_camera_scale_around_the_box():
    image = np.zeros((720, 1280, 3), np.uint8)
    image[300:310, 600:700] = 255  # a white bar
    patch = window(image, (600.0, 300.0, 700.0, 310.0))
    assert patch.shape == (WINDOW, WINDOW, 3)
    assert patch[WINDOW // 2, WINDOW // 2].tolist() == [255, 255, 255]
    rows = np.flatnonzero(patch[:, WINDOW // 2, 0] == 255)
    assert len(rows) == 10  # 10 pixels thick, as in the picture: never stretched
    edge = window(image, (0.0, 0.0, 4.0, 4.0))  # beyond the edge: border pixels repeated
    assert edge.shape == (WINDOW, WINDOW, 3)


def test_the_network_input_is_the_window_enlarged_and_normalised():
    x = net_input(np.full((WINDOW, WINDOW, 3), 128, np.uint8))
    assert x.shape == (1, 3, INPUT_SIZE, INPUT_SIZE) and x.dtype == np.float32


def test_a_verdict_needs_a_fresh_answer():
    c = checker(0.9)
    assert c.verdict(1.0) is None  # nothing judged yet: the sighting counts as before
    c.offer(1.0, IMAGE, CIGARETTE.box)
    assert c.verdict(1.2) is True
    assert c.verdict(2.5) is None  # older than 1 s: no longer stands
    assert c.probability(1.2) == pytest.approx(0.9)


def test_a_lookalike_does_not_count_in_mode_on():
    c = checker(0.1)
    c.offer(1.0, IMAGE, CIGARETTE.box)
    assert c.verdict(1.0) is False
    assert c.counts(1.0) is False and c.ignored == 1


def test_no_answer_yet_does_not_count():
    """Version 2: drive 31's leak - a sighting before any answer no longer counts."""
    c = checker(0.95)
    assert c.counts(1.0) is False


def test_the_memory_needs_three_real_answers():
    c = checker(0.95)
    for t in (1.0, 1.4, 1.8):
        assert c.counts(t) is False or t == 1.8
        c.offer(t, IMAGE, CIGARETTE.box)
    assert c.memory(1.8) == (3, 3)
    assert c.counts(1.8) is True and c.confirmations == 1


def test_a_stray_real_answer_never_confirms_a_toothpick():
    """Drive 31: 211 of 238 answers said look-alike; a few said real. One in 10 here."""
    c = checker([0.9] + [0.05] * 9)
    counted = []
    for n in range(300):  # 100 s of a toothpick, 3 checks a second
        t = n / 3
        c.offer(t, IMAGE, CIGARETTE.box)
        counted.append(c.counts(t))
    yes, total = c.memory(299 / 3)
    assert yes >= 3 and yes < 0.4 * total  # enough strays, never 40 %
    assert not any(counted)


def test_a_pen_right_after_a_cigarette_stops_counting_at_once():
    """Version 3 (drive 33): 10 real answers, then a pen - the 2 latest answers decide."""
    c = CigaretteChecker(FakeModel([0.95] * 10 + [0.02] * 10), FakeExtractor(), background=False)
    c.memory_recent = 2
    for n in range(10):
        c.offer(n / 3, IMAGE, CIGARETTE.box)
    assert c.counts(10 / 3)
    c.offer(11 / 3, IMAGE, CIGARETTE.box)  # the first pen answer: the one before said real
    assert c.counts(11 / 3)
    c.offer(12 / 3, IMAGE, CIGARETTE.box)  # two pen answers in a row
    assert not c.counts(12 / 3)
    assert c.memory(12 / 3)[0] == 10  # the minute-old memory alone would still say yes


def test_once_smoking_sounded_the_latest_answer_must_say_real():
    """A pen after the cigarette never brings a reminder: not even its first sighting."""
    c = CigaretteChecker(FakeModel([0.95] * 10 + [0.02] * 5), FakeExtractor(), background=False)
    c.memory_recent = 2
    for n in range(11):  # 10 real answers, then the first pen answer
        c.offer(n / 3, IMAGE, CIGARETTE.box)
    assert c.counts(11 / 3)  # deciding a NEW alarm: the 2 latest answers hold a real one
    assert not c.counts(11 / 3, smoking_on=True)  # SMOKING already on: the pen does not count


def test_once_smoking_sounded_an_old_answer_does_not_speak_for_a_new_sighting():
    c = CigaretteChecker(FakeModel(0.95), FakeExtractor(), background=False)
    for n in range(5):
        c.offer(n / 3, IMAGE, CIGARETTE.box)
    assert c.counts(4 / 3 + 0.3, smoking_on=True)  # its own fresh answer: counts
    assert not c.counts(4 / 3 + 5.0, smoking_on=True)  # back after 5 s: waits for an answer
    assert c.counts(4 / 3 + 5.0)  # a NEW alarm is still decided by the memory


def test_the_memory_forgets_after_a_minute():
    c = checker(0.95)
    for t in (0.0, 0.4, 0.8):
        c.offer(t, IMAGE, CIGARETTE.box)
    assert c.confirmed(1.0)
    assert not c.confirmed(61.0)  # 60 s later: nothing left in the memory
    assert c.memory(61.0) == (0, 0)


def test_shadow_mode_records_but_every_sighting_counts():
    c = checker(0.1, mode="shadow")
    c.offer(1.0, IMAGE, CIGARETTE.box)
    assert c.counts(1.0) is True and c.would_ignore == 1 and c.ignored == 0


def test_at_most_three_checks_a_second():
    c = checker(0.9)
    for n in range(30):  # one second of frames
        c.offer(n / FPS, IMAGE, CIGARETTE.box)
    assert c.checks == 3  # at 0, 0.33 and 0.67 s - not 30
    assert len(c.extractor.patches) == 3
    assert c.extractor.patches[0].shape == (WINDOW, WINDOW, 3)


def test_the_thread_judges_and_a_frame_never_waits():
    c = CigaretteChecker(FakeModel(0.2), FakeExtractor(), background=True)
    try:
        c.offer(5.0, IMAGE, CIGARETTE.box)
        for _ in range(100):
            if c.checks:
                break
            time.sleep(0.01)
        assert c.checks == 1 and c.verdict(5.1) is False
    finally:
        c.close()


def test_without_a_check_smoking_is_as_before():
    states = run(BehaviourTracker(), 22.0, scene(BELT, CIGARETTE))
    assert first_on(states) == pytest.approx(20.0, abs=0.05)
    assert states[-1].cigarette_raw is True and states[-1].cigarette_check is None


def test_a_real_cigarette_still_sounds_on_time():
    tracker = BehaviourTracker()
    tracker.cigarette_checker = checker(0.95)
    states = run(tracker, 22.0, scene(BELT, CIGARETTE))
    assert first_on(states) == pytest.approx(20.0, abs=0.05)  # not one frame later
    assert tracker.cigarette_checker.confirmations == 1
    assert states[-1].cigarette_check == pytest.approx(0.95)
    assert tracker.smoking_changed() == []


def test_a_lookalike_never_switches_smoking_on():
    tracker = BehaviourTracker()
    tracker.cigarette_checker = checker(0.05)
    states = run(tracker, 60.0, scene(BELT, CIGARETTE))
    assert first_on(states) is None
    assert states[-1].cigarette_raw is True  # the cigarette model still saw it
    assert states[-1].cigarette.evidence is False  # ... but it did not count
    stopped = tracker.smoking_changed()
    assert stopped == [pytest.approx(20.0, abs=0.05)]  # the alarm the check stopped


def test_shadow_mode_sounds_as_before_and_reports_what_it_would_stop():
    tracker = BehaviourTracker()
    tracker.cigarette_checker = checker(0.05, mode="shadow")
    states = run(tracker, 30.0, scene(BELT, CIGARETTE))
    assert first_on(states) == pytest.approx(20.0, abs=0.05)
    assert tracker.smoking_changed() == [pytest.approx(20.0, abs=0.05)]


def test_without_a_picture_the_box_is_not_judged():
    tracker = BehaviourTracker()
    tracker.cigarette_checker = checker(0.05)
    for n in range(22 * FPS):
        state = tracker.update(n / FPS, FACE, scene(BELT, CIGARETTE))  # no image
    assert state.cigarette.active  # counted as before
    assert tracker.cigarette_checker.checks == 0


def test_load_checker_never_stops_a_drive(tmp_path):
    none, line = load_checker("on", tmp_path / "missing.npz")
    assert none is None and "not found" in line and "as before" in line
    off, line = load_checker("off")
    assert off is None and line.startswith("off")
    with pytest.raises(CigaretteNetError):
        load_model(tmp_path / "missing.npz")


def test_the_signals_csv_keeps_the_raw_sighting_and_the_check():
    names = list(SignalRow.__dataclass_fields__)
    assert names[-2:] == ["cig_raw", "cig_check"]  # new columns at the end only
    assert names.index("cig_seen") < names.index("cig_raw")


def test_driver_monitor_has_the_check_on_by_default():
    assert build_parser().parse_args([]).cigarette_check == "on"
    assert build_parser().parse_args(["--cigarette-check", "shadow"]).cigarette_check == "shadow"


@pytest.mark.skipif(
    not (Path(NET_PATH).is_file() and Path(MNV2_FILE).is_file()),
    reason="needs models/cigarette_net.npz and the belt network's MobileNetV2 file",
)
def test_the_real_check_loads_and_judges():
    real = CigaretteChecker.load(background=False)
    assert real.threshold == pytest.approx(0.5)
    assert (real.memory_yes, real.memory_s, real.memory_share) == (3, 60.0, 0.4)
    assert real.memory_recent == 2 and real.model.about["version"] == 3
    assert real.model.about["kind"] == "cigarette_net"
    answer = real.judge(0.0, np.full((WINDOW, WINDOW, 3), 90, np.uint8))
    assert 0.0 <= answer.p <= 1.0
