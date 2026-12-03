"""Automated tests for update 0.7.11: the belt network (belt_net.py), its trainer and exam
(belt_net_train.py), the ONNX surgery (onnx_surgery.py) and how driver_monitor picks it."""

import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import tiny_onnx as tiny

from dms import belt_net_train as bnt
from dms import onnx_surgery as surgery
from dms.belt_checker import BeltCheckerError, BeltModel, CheckerSettings
from dms.belt_net import (
    NET_FEATURES,
    BeltNetChecker,
    Extractor,
    mnv2_input,
    yolo_input,
)

ort = pytest.importorskip("onnxruntime")

# --- ONNX surgery ------------------------------------------------------------------------


def tiny_model(size: int = 32) -> bytes:
    """input 1x3xSIZExSIZE -> GlobalAveragePool "pooled" -> Conv -> Softmax "19"."""
    model = tiny.eye_model_bytes()
    if size != 32:
        model = surgery.set_input_size(model, size, old=32)
    return model


def run(model: bytes, output: str, size: int, tmp_path: Path) -> np.ndarray:
    path = tmp_path / "m.onnx"
    path.write_bytes(model)
    options = ort.SessionOptions()
    options.log_severity_level = 3
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    x = np.linspace(0, 1, 3 * size * size, dtype=np.float32).reshape(1, 3, size, size)
    return session.run([output], {"input.1": x})[0]


def test_keep_only_cuts_the_head_and_its_weights(tmp_path):
    cut = surgery.keep_only(tiny_model(), ("pooled",))
    assert b"Softmax" not in cut and b"Conv" not in cut  # the head is gone ...
    assert len(cut) < len(tiny_model()) - 24  # ... and so are its weights W and B
    pooled = run(cut, "pooled", 32, tmp_path)
    x = np.linspace(0, 1, 3 * 32 * 32, dtype=np.float32).reshape(1, 3, 32, 32)
    assert np.allclose(pooled[0, :, 0, 0], x.mean(axis=(2, 3))[0], atol=1e-6)


def test_set_input_size_changes_the_picture_size(tmp_path):
    bigger = surgery.keep_only(surgery.set_input_size(tiny_model(), 64, old=32), ("pooled",))
    assert run(bigger, "pooled", 64, tmp_path).shape == (1, 3, 1, 1)


def test_an_unknown_tensor_is_an_error():
    with pytest.raises(ValueError, match="no tensor"):
        surgery.keep_only(tiny_model(), ("nothing_called_this",))


def test_not_an_onnx_file_is_an_error():
    with pytest.raises((ValueError, IndexError)):
        list(surgery.fields(b"\xff\xff\xff\x0f"))


# --- the inputs: exactly as in the exam ------------------------------------------------


def test_yolo_input_is_a_384_rgb_square_from_0_to_1():
    patch = np.full((128, 128), 255, np.uint8)
    x = yolo_input(patch)
    assert x.shape == (1, 3, 384, 384) and x.dtype == np.float32 and float(x.max()) == 1.0


def test_mnv2_input_cuts_the_black_rows_below_the_picture():
    chest = np.random.default_rng(1).integers(40, 200, (80, 128)).astype(np.uint8)
    with_black = np.vstack([chest, np.zeros((48, 128), np.uint8)])  # the box left the frame
    assert np.array_equal(mnv2_input(with_black), mnv2_input(chest))
    assert mnv2_input(chest).shape == (1, 3, 224, 224)


# --- the checker: the work happens in the background -------------------------------------


class FakeExtractor:
    """Features = the patch's mean brightness, repeated: bright = belt (for the fake vote)."""

    def __init__(self, delay_s: float = 0.0):
        self.delay_s, self.calls = delay_s, 0

    def features(self, patch):
        self.calls += 1
        time.sleep(self.delay_s)
        return np.full(NET_FEATURES, patch.mean() / 255.0, np.float32)


def fake_model(**about):
    weights = np.full(NET_FEATURES, 10.0 / NET_FEATURES)
    base = {"kind": "belt_net", "passed": True, "trip_caught": 45, "drive_hours": 1.8}
    return BeltModel(
        weights * 100, -5.0, np.zeros(NET_FEATURES), np.ones(NET_FEATURES), base | about
    )


FACE = (760.0, 170.0, 900.0, 340.0)


def wait_for_answer(checker, image, seconds=2.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        p = checker.score(image, FACE)
        if p is not None:
            return p
        time.sleep(0.01)
    return None


def test_the_first_answer_comes_from_the_background_thread():
    checker = BeltNetChecker(fake_model(), FakeExtractor(), every_s=0.0)
    bright = np.full((720, 1280, 3), 230, np.uint8)
    try:
        p = wait_for_answer(checker, bright)
        assert p is not None and p > 0.9 and checker.decide(p) is True
    finally:
        checker.close()


def test_a_frame_never_waits_for_a_slow_look():
    checker = BeltNetChecker(fake_model(), FakeExtractor(delay_s=0.3), every_s=0.0)
    image = np.full((720, 1280, 3), 230, np.uint8)
    try:
        start = time.perf_counter()
        for _ in range(20):
            checker.score(image, FACE)
        assert time.perf_counter() - start < 0.25  # 20 frames, no 0.3 s look waited for
        assert checker.skipped >= 15  # still busy: squares skipped, not queued
    finally:
        checker.close()


def test_at_most_one_look_a_second():
    extractor = FakeExtractor()
    checker = BeltNetChecker(fake_model(), extractor, every_s=1.0, background=False)
    image = np.full((720, 1280, 3), 100, np.uint8)
    for _ in range(30):
        checker.score(image, FACE)
    assert extractor.calls == 1


def test_no_answer_is_cant_tell():
    checker = BeltNetChecker(fake_model(), FakeExtractor(), background=False)
    assert checker.decide(None) is None
    assert checker.decide(0.1) is False and checker.decide(0.9) is True


def test_a_failing_look_never_stops_the_drive():
    class Broken:
        def features(self, patch):
            raise RuntimeError("the network fell over")

    checker = BeltNetChecker(fake_model(), Broken(), every_s=0.0)
    image = np.full((720, 1280, 3), 100, np.uint8)
    try:
        assert wait_for_answer(checker, image, 0.5) is None
        assert checker.failed >= 1 and "fell over" in checker.describe_run()
    finally:
        checker.close()


def test_the_report_lines():
    checker = BeltNetChecker(fake_model(drive_false_alarms=1), FakeExtractor(), background=False)
    assert "belt NETWORK" in checker.describe() and "PASSED" in checker.describe()
    unproven = BeltNetChecker(fake_model(drive_hours=0.2), FakeExtractor(), background=False)
    assert not unproven.model.passed


def test_missing_network_files_say_how_to_get_them(tmp_path):
    with pytest.raises(BeltCheckerError, match="onnx_surgery"):
        Extractor(tmp_path / "no.onnx", tmp_path / "no2.onnx")


def test_a_hog_file_is_not_a_belt_network(tmp_path, monkeypatch):
    from dms import belt_net

    model = fake_model(kind="hog")
    path = model.save(tmp_path / "x.npz")
    monkeypatch.setattr(belt_net, "Extractor", lambda: FakeExtractor())
    with pytest.raises(BeltCheckerError, match="not a belt network"):
        BeltNetChecker.load(path)


# --- the trainer's exam ----------------------------------------------------------------


def synthetic_groups(looks_off: tuple[float, float] | None = None) -> list[bnt.Group]:
    """4 sessions (40 s on / 40 s off, three times) and one drive (worn 600 s, then off)."""
    rng = np.random.default_rng(7)
    groups = []
    for k in range(4):
        t = np.arange(0, 240, 0.5)
        step = (t // 40).astype(int) + 1
        y = (step % 2 == 1).astype(float)
        x = (y[:, None] * 2 - 1) + rng.normal(0, 0.3, (len(t), 8))
        groups.append(bnt.Group(f"s{k}", "session", y, t, step, [], x.astype(np.float32)))
    t = np.arange(0, 700, 1.0)
    y = (t < 600).astype(float)
    seen = y.copy()
    if looks_off is not None:  # worn, but it LOOKS missing (an arm across the chest)
        seen[(t >= looks_off[0]) & (t < looks_off[1])] = 0.0
    x = (seen[:, None] * 2 - 1) + rng.normal(0, 0.3, (len(t), 8))
    groups.append(bnt.Group("drive20_chest", "drive", y, t, np.full(len(t), -1), [], x))
    return groups


def test_the_exam_passes_a_good_checker():
    sessions, drives = bnt.exam(synthetic_groups(), 0.2, CheckerSettings())
    ok, why = bnt.drive_verdict(drives)
    assert ok, why
    assert drives[0].off_caught == drives[0].off_stretches == 1
    assert sum(r.trip_caught for r in sessions) == 12


def test_the_exam_fails_a_checker_that_cries_wolf_on_drives():
    sessions, drives = bnt.exam(synthetic_groups(looks_off=(200, 260)), 0.2, CheckerSettings())
    ok, why = bnt.drive_verdict(drives)
    assert not ok and "false alarms" in why


def test_the_exam_fails_a_missed_unbuckling():
    drives = [bnt.DriveExam("d", 2.0, (), off_stretches=2, off_caught=1)]
    ok, why = bnt.drive_verdict(drives)
    assert not ok and "MISSED" in why


def test_drive_specs_pick_the_stretches(tmp_path):
    folder = tmp_path / "drive20_chest"
    folder.mkdir()
    for t in range(0, 100):
        cv2.imwrite(str(folder / f"{t:07.2f}_s0.50.png"), np.zeros((8, 8), np.uint8))
    (groups,) = bnt.drive_groups([f"{folder}@10-49"], [f"{folder}@60-69"], every=4)
    assert (groups.y == 1).sum() == 10 and (groups.y == 0).sum() == 10
    with pytest.raises(ValueError, match="FOLDER@FROM-TO"):
        bnt.drive_groups([str(folder)], [], 4)


# --- with the real networks (when the files are there: on the Pi after the update) -------


REAL = Path("models/belt_net.npz")


@pytest.mark.skipif(not REAL.is_file(), reason="models/belt_net.npz not there")
def test_the_real_network_gives_the_exam_answers():
    from dms.belt_net import check

    ok, lines = check(REAL, rounds=2)
    assert "the same answers as in the exam" in "\n".join(lines), lines


# --- driver_monitor picks the network ---------------------------------------------------


def test_driver_monitor_prefers_the_belt_network(tmp_path, monkeypatch):
    from dms import driver_monitor as dm

    net = tmp_path / "belt_net.npz"
    net.write_bytes(b"x")
    monkeypatch.setattr(dm, "BELT_NET_PATH", net)
    made = BeltNetChecker(fake_model(), FakeExtractor(), background=False)
    monkeypatch.setattr(dm.BeltNetChecker, "load", classmethod(lambda cls, path: made))
    assert dm.load_belt_checker(dm.build_parser().parse_args([])) is made
    # a desk run never uses it; a checker named on purpose wins
    assert dm.load_belt_checker(dm.build_parser().parse_args(["--simulated"])) is None
    assert dm.load_belt_checker(dm.build_parser().parse_args(["--belt-checker", "none"])) is None


def test_a_broken_belt_network_never_stops_a_drive(tmp_path, monkeypatch):
    from dms import driver_monitor as dm

    net = tmp_path / "belt_net.npz"
    net.write_bytes(b"x")
    monkeypatch.setattr(dm, "BELT_NET_PATH", net)
    monkeypatch.setattr(dm, "BELT_CHECKER_PATH", tmp_path / "no_hog.npz")

    def broken(cls, path):
        raise BeltCheckerError("the belt network needs ONNX Runtime: pip install onnxruntime")

    monkeypatch.setattr(dm.BeltNetChecker, "load", classmethod(broken))
    args = dm.build_parser().parse_args([])
    checker = dm.load_belt_checker(args)
    assert checker is None  # no HOG file either here: the object model's seatbelt
    line = dm.belt_checker_line(args, checker, dm.belt_alerts_sound(args, checker))
    assert "belt network NOT used" in line and "pip install onnxruntime" in line


# --- belt_rescore replays a drive with the network (0.7.11) ----------------------------


def chest_folder(tmp_path, dark=None):
    """A drive's chest pictures, one a second for 120 s; bright = belt, dark (from, to) = none."""
    folder = tmp_path / "drive20_chest"
    folder.mkdir()
    for t in range(120):
        off = dark is not None and dark[0] <= t < dark[1]
        cv2.imwrite(
            str(folder / f"{t:07.2f}_s0.50.png"), np.full((128, 128), 0 if off else 200, np.uint8)
        )
    return folder


def test_rescore_replays_a_drive_with_the_network(tmp_path, monkeypatch, capsys):
    from dms import belt_net, belt_rescore

    monkeypatch.setattr(belt_net, "Extractor", lambda: FakeExtractor())
    net = fake_model().save(tmp_path / "belt_net.npz")
    assert belt_rescore.main([str(chest_folder(tmp_path)), "--checker", str(net)]) == 0
    out = capsys.readouterr().out
    assert "worn 100 %" in out and "NO_SEATBELT now: 0" in out and "send me this drive" in out
    other = tmp_path / "b"
    other.mkdir()
    assert belt_rescore.main([str(chest_folder(other, dark=(40, 90))), "--checker", str(net)]) == 0
    assert "NO_SEATBELT now: 1" in capsys.readouterr().out


def test_rescore_still_replays_the_old_checker(tmp_path):
    from dms.belt_checker import FEATURES
    from dms.belt_rescore import load_checker

    hog = BeltModel(np.zeros(FEATURES), 0.0, np.zeros(FEATURES), np.ones(FEATURES), {})
    model, describe, network = load_checker(hog.save(tmp_path / "old.npz"))
    assert not network and len(describe(np.zeros((128, 128), np.uint8))) == FEATURES


def test_rescore_refuses_a_file_that_is_neither(tmp_path, monkeypatch):
    from dms import belt_net
    from dms.belt_rescore import load_checker

    monkeypatch.setattr(belt_net, "Extractor", lambda: FakeExtractor())
    with pytest.raises(BeltCheckerError, match="neither"):
        load_checker(fake_model(kind="other").save(tmp_path / "x.npz"))
    with pytest.raises(BeltCheckerError, match="not found"):
        load_checker(tmp_path / "missing.npz")


def test_rescore_uses_what_the_car_uses(tmp_path, monkeypatch):
    from dms.belt_checker import DEFAULT_PATH
    from dms.belt_net import NET_PATH
    from dms.belt_rescore import default_checker

    monkeypatch.chdir(tmp_path)
    assert default_checker() == DEFAULT_PATH  # no network yet: the old checker
    (tmp_path / "models").mkdir()
    (tmp_path / NET_PATH).write_bytes(b"x")
    assert default_checker() == NET_PATH
