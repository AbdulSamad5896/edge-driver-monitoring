"""Update 0.7.15 - the eye network (eye_net.py), its trainer and exam (eye_net_train.py), and
its SHADOW mode in the monitor. A fake network stands in (dark eye = closed) so the tests run
without ONNX Runtime; one test runs the real one when models/eye_net.npz is there."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from dms.belt_checker import BeltModel
from dms.eye_net import (
    NET_FEATURES,
    ClosureSettings,
    ClosureTracker,
    EyeNetChecker,
    EyeNetError,
    LightSettings,
    ShadowLog,
    eye_model_passed,
    light_problem,
    near_eye,
)

CLOSED = np.full((64, 64), 60, np.uint8)  # the fake network: dark = closed
OPEN = np.full((64, 64), 120, np.uint8)


class FakeExtractor:
    def features(self, eye):
        return np.full(NET_FEATURES, eye.mean() / 255, np.float32)

    def features_batch(self, eyes):
        return np.vstack([self.features(e) for e in eyes]) if eyes else np.zeros((0, NET_FEATURES))


def fake_model(**about) -> BeltModel:
    """P(closed) = logistic(4 - 10 x brightness): 60 -> 0.84, 120 -> 0.33."""
    w = np.full(NET_FEATURES, -10 / NET_FEATURES)
    info = {"kind": "eye_net", "passed": True, "drive_hours": 1.2} | about
    return BeltModel(w, 4.0, np.zeros(NET_FEATURES), np.ones(NET_FEATURES), info)


def checker(**kwargs) -> EyeNetChecker:
    return EyeNetChecker(fake_model(), FakeExtractor(), background=False, **kwargs)


# --- can the eye be judged? ------------------------------------------------------------


def test_the_light_check():
    assert light_problem(OPEN) == ""
    night = OPEN.copy()
    night[:12] = 255  # 19 % pure white: the night eye without infrared light
    assert light_problem(night) == "washed out"
    assert light_problem(np.full((64, 64), 20, np.uint8)) == "too dark"
    assert light_problem(np.full((64, 64), 200, np.uint8)) == "too bright"
    assert light_problem(night, LightSettings(max_white=0.5)) == ""


def test_the_near_eye_is_the_right_one_or_the_left_mirrored():
    right, left = np.zeros((64, 64), np.uint8), np.zeros((64, 64), np.uint8)
    left[:, :10] = 255
    assert near_eye(right, left) is right
    assert (near_eye(right, left, "left")[:, -10:] == 255).all()  # mirrored
    assert near_eye(None, left) is None


def test_passed_needs_an_hour_of_driving():
    assert eye_model_passed(fake_model())
    assert not eye_model_passed(fake_model(drive_hours=0.87))
    assert not eye_model_passed(fake_model(passed=False))


# --- closures ------------------------------------------------------------------------------


def track(pattern, rate=15.0):
    """pattern: list of (seconds, p) - p = P(closed) or None (cannot judge)."""
    tracker = ClosureTracker()
    t = 0.0
    for seconds, p in pattern:
        for _ in range(round(seconds * rate)):
            tracker.update(t, p)
            t += 1 / rate
    tracker.finish()
    return tracker


def test_a_blink_is_not_kept_2_s_hidden_is_eyes_off_the_road():
    t = track([(5, 0.1), (0.3, 0.9), (5, 0.1), (1.3, 0.9), (2, 0.1), (3.4, 0.9), (2, 0.1)])
    s = ClosureSettings()
    assert [c.kind(s) for c in t.closures] == ["short", "EYES_OFF_ROAD"]
    assert t.closures[0].seconds == pytest.approx(1.3, abs=0.07)
    assert t.count("short") == 1 and t.count("EYES_OFF_ROAD") == 1


def test_a_long_blink_is_written_down_but_is_no_alert():
    t = track([(2, 0.1), (0.7, 0.9), (2, 0.1)])
    assert [c.kind(ClosureSettings()) for c in t.closures] == ["short"]


def test_a_moment_that_cannot_be_judged_does_not_end_a_closure():
    t = track([(2, 0.1), (0.6, 0.9), (0.2, None), (0.6, 0.9), (2, 0.1)])
    assert len(t.closures) == 1 and t.closures[0].seconds == pytest.approx(1.4, abs=0.1)


def test_a_long_unknown_ends_it_at_the_last_closed_look():
    t = track([(2, 0.1), (0.8, 0.9), (2, None), (2, 0.1)])
    assert len(t.closures) == 1 and t.closures[0].seconds == pytest.approx(0.73, abs=0.07)


def test_while_closed_the_tracker_says_how_long():
    tracker = ClosureTracker()
    tracker.update(0.0, 0.9)
    assert tracker.update(0.8, 0.9) == pytest.approx(0.8)
    assert tracker.update(0.9, 0.1) == 0.0


# --- the checker in the car -----------------------------------------------------------------


def test_the_checker_judges_skips_dark_light_and_paces_itself():
    c = checker()
    c.offer(0.00, CLOSED)
    c.offer(0.03, OPEN)  # too soon: at most 15 looks a second
    c.offer(0.10, OPEN)
    night = OPEN.copy()
    night[:12] = 255
    c.offer(0.20, night)
    c.offer(0.30, None)  # head turned / no eye
    looks = c.take()
    assert [round(x.t, 2) for x in looks] == [0.0, 0.1, 0.2, 0.3]
    assert looks[0].probability == pytest.approx(0.84, abs=0.01)
    assert looks[1].probability == pytest.approx(0.33, abs=0.01)
    assert looks[2].probability is None and looks[3].probability is None
    assert c.take() == []
    assert c.looks == 2 and c.unjudged == {"washed out": 1}
    assert "2 looks" in c.describe_run() and "washed out 1" in c.describe_run()


def test_the_background_thread_never_makes_a_frame_wait():
    c = EyeNetChecker(fake_model(), FakeExtractor(), background=True)
    try:
        for k in range(30):
            c.offer(k / 15, CLOSED)
            for _ in range(200):
                if not c._busy and c._pending is None:
                    break
                __import__("time").sleep(0.001)
        looks = c.take()
        assert len(looks) >= 25 and all(x.probability > 0.5 for x in looks)
    finally:
        c.close()


def test_the_shadow_log_writes_every_closure_and_what_would_have_sounded(tmp_path):
    log = ShadowLog(tmp_path / "d_eyenet.csv")
    c = checker()
    t = 0.0
    for seconds, eye, speed in [
        (2, OPEN, 50),
        (2.4, CLOSED, 50),
        (2, OPEN, 50),
        (2.4, CLOSED, 5),
        (2, OPEN, 5),
    ]:
        for _ in range(round(seconds * 15)):
            c.offer(t, eye)
            log.add(c.take(), speed)
            t += 1 / 15
    log.close()
    rows = list(csv.DictReader((tmp_path / "d_eyenet.csv").open()))
    assert [(r["kind"], r["speed_kmh"]) for r in rows] == [
        ("EYES_OFF_ROAD", "50"),
        ("EYES_OFF_ROAD", "5"),
    ]
    assert log.would_sound() == 1  # parked (5 km/h) it would not sound
    text = log.describe()
    assert "SHADOW" in text and "eyes off the road 2 times" in text
    assert "1 would have sounded" in text


def test_a_shadow_log_without_a_file_still_counts():
    log = ShadowLog(None)
    log.add([], 50)
    log.close()
    assert "eyes off the road 0 times" in log.describe()


def test_a_missing_network_says_what_to_do(tmp_path):
    with pytest.raises(EyeNetError, match="not found"):
        EyeNetChecker.load(tmp_path / "eye_net.npz")
    other = fake_model(kind="belt_net").save(tmp_path / "x.npz")
    with pytest.raises(EyeNetError, match="not an eye network"):
        EyeNetChecker.load(other)


# --- the trainer and its exam -------------------------------------------------------------


def make_session(folder: Path, closed_steps=(2, 4), down_steps=()):
    """Six steps of 3 s, 5 pictures a second; the steps in closed_steps have the eyes shut,
    those in down_steps are looking-down steps (eye_collect --steps down): labelled open by
    the collector, but the lid hides the eye - drawn hidden, as the camera sees it."""
    folder.mkdir(parents=True)
    rows = []
    n = 0
    for step in range(1, 7):
        label = "closed" if step in closed_steps else "open"
        for k in range(15):
            n += 1
            eye = CLOSED if label == "closed" or step in down_steps else OPEN
            for side in ("R", "L"):
                cv2.imwrite(str(folder / f"{n:05d}_{label}_{side}.png"), eye)
            t = 10 + (step - 1) * 3 + k * 0.2
            pose = "closed" if label == "closed" else "road_open"
            pose = "hands_down" if step in down_steps else pose
            names = [f"{n:05d}_{label}_R.png", f"{n:05d}_{label}_L.png"]
            rows.append([*names, label, f"{t:.3f}", step, pose, 0.2, 0.2, 30, 26])
    with (folder / "labels.csv").open("w", newline="") as file:
        w = csv.writer(file)
        w.writerow(["right", "left", "label", "t", "step", "pose", "ear_right", "ear_left",
                    "eye_width_right", "eye_width_left"])  # fmt: skip
        w.writerows(rows)


def make_drive(
    rec: Path, name: str, seconds=200, blink_at=(), speed=50.0, closed_from=None, step=0.5
):
    """A drive: eye pictures every step s (both eyes side by side) + its signals CSV."""
    folder = rec / f"{name}_eyes"
    folder.mkdir(parents=True)
    times = [k * step for k in range(int(seconds / step))]
    for t in times:
        shut = any(abs(t - b) < 0.01 for b in blink_at) or (closed_from and t >= closed_from)
        eye = CLOSED if shut else OPEN
        cv2.imwrite(str(folder / f"{t:07.2f}_o.png"), np.hstack([eye, eye]))
    with (rec / f"{name}_signals.csv").open("w", newline="") as file:
        w = csv.writer(file)
        w.writerow(["t", "yaw", "pitch", "speed_kmh"])
        for k in range(int(seconds * 2)):
            w.writerow([f"{k / 2:.3f}", 1.0, -2.0, speed])
    return folder


def test_a_session_is_read_with_its_steps_and_the_reaction_time_left_out(tmp_path):
    from dms.eye_net_train import load_session

    make_session(tmp_path / "day-9")
    s = load_session(tmp_path / "day-9", "right", LightSettings())
    assert len(s.t) == 90 and s.judged.all()
    assert (s.label[:4] == -1).all() and s.label[4] == 0  # the first 0.8 s: not learned
    assert set(s.step.tolist()) == {1, 2, 3, 4, 5, 6}


def test_a_drive_is_read_with_its_head_speed_and_labels(tmp_path):
    from dms.eye_net_train import load_drive

    rec = tmp_path / "recordings"
    make_drive(rec, "drive99", seconds=10, blink_at=(4.0,))
    labels = tmp_path / "labels"
    labels.mkdir()
    (labels / "drive99.csv").write_text(
        "picture,label\n0004.00_o.png,closed\n0006.00_o.png,exclude\n"
    )
    d = load_drive(rec / "drive99_eyes", "right", LightSettings(), labels)
    assert d.name == "drive99" and len(d.t) == 20 and d.judged.all() and d.moving.all()
    assert d.label[8] == 1 and d.label[12] == -1 and d.label[0] == 0
    assert d.hours() == pytest.approx(20 * 0.5 / 3600)


def test_the_head_gate_and_the_speed_count(tmp_path):
    from dms.eye_net_train import load_drive

    rec = tmp_path / "recordings"
    make_drive(rec, "drive98", seconds=10, speed=5.0)
    d = load_drive(rec / "drive98_eyes", "right", LightSettings(), tmp_path)
    assert d.judged.all() and not d.moving.any() and d.hours() == 0.0  # parked: no alarm hours


def run_trainer(tmp_path, monkeypatch, drives):
    from dms import eye_net_train

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(eye_net_train, "EyeExtractor", lambda **kwargs: FakeExtractor())
    for n in (1, 2):
        make_session(tmp_path / "recordings" / "eyes" / f"day-{n}", down_steps=(3,) * (n == 2))
    for name, kwargs in drives.items():
        make_drive(tmp_path / "recordings", name, **kwargs)
    return eye_net_train.main(["--cache", str(tmp_path / "cache.npz")])


def test_the_trainer_examines_and_saves_with_its_reference_eyes(tmp_path, monkeypatch, capsys):
    drives = {f"drive{n}": {"seconds": 1300, "step": 5.0} for n in (90, 91, 92)}  # 3 x 0.36 h
    assert run_trainer(tmp_path, monkeypatch, drives) == 0
    out = capsys.readouterr().out
    assert "day-1      eye-hidden steps caught 2/2, false alerts 0" in out
    assert "day-2      eye-hidden steps caught 3/3, false alerts 0" in out  # + its look down
    assert "Result   : PASS" in out
    model = BeltModel.load(tmp_path / "models" / "eye_net.npz", features=NET_FEATURES)
    a = model.about
    assert a["kind"] == "eye_net" and a["passed"] and a["drive_hours"] >= 1.0
    assert a["target"] == "hidden"
    assert len(a["golden"]) == 3 and eye_model_passed(model)


def test_the_trainer_fails_without_enough_driving(tmp_path, monkeypatch, capsys):
    assert run_trainer(tmp_path, monkeypatch, {"drive90": {"seconds": 600, "step": 5.0}}) == 0
    out = capsys.readouterr().out
    assert "only 0.17 h of judged driving" in out and "NOT PASSED" in out


def test_a_closure_while_driving_awake_fails_the_drive(tmp_path, monkeypatch, capsys):
    drives = {f"drive{n}": {"seconds": 1300, "step": 5.0} for n in (90, 91)}
    drives["drive92"] = {"seconds": 1300, "closed_from": 1280.0, "step": 5.0}  # 20 s shut
    run_trainer(tmp_path, monkeypatch, drives)
    out = capsys.readouterr().out
    assert "drive92" in out and "false alerts 1 [1280.0]" in out


def test_replay_lists_a_drives_closures(tmp_path, monkeypatch, capsys):
    from dms import eye_net_train

    monkeypatch.setattr(eye_net_train, "EyeExtractor", lambda **kwargs: FakeExtractor())
    fake_model().save(tmp_path / "eye_net.npz")
    make_drive(tmp_path / "recordings", "drive97", seconds=20, closed_from=15.0)
    code = eye_net_train.main(
        [
            "--replay",
            str(tmp_path / "recordings" / "drive97_eyes"),
            "--net",
            str(tmp_path / "eye_net.npz"),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "15.00 s  hidden 4.50 s  EYES_OFF_ROAD" in out
    assert "eyes off the road 1 times (2 s+)" in out


# --- the monitor: shadow mode ---------------------------------------------------------------


def test_the_monitor_runs_the_eye_network_in_shadow_mode(tmp_path, monkeypatch, capsys):
    import dms.driver_monitor as dm

    monkeypatch.setattr(dm.EyeNetChecker, "load", classmethod(lambda cls, path: checker()))
    prefix = tmp_path / "drive96"
    assert (
        dm.main(["--simulated", "--seconds", "4", "--prefix", str(prefix), "--eye-net", "x.npz"])
        == 0
    )
    out = capsys.readouterr().out
    assert "Eye network   : eye NETWORK" in out and "SHADOW mode: recorded, never sounds" in out
    assert "Eye shadow    : SHADOW (recorded, never sounds)" in out
    assert (tmp_path / "drive96_eyenet.csv").read_text().startswith("start,end,seconds,kind")
    assert len(list((tmp_path / "drive96_eyes").iterdir())) >= 15  # 5 a second (was 2)


def test_auto_never_stops_a_drive_and_simulated_leaves_it_out(tmp_path, monkeypatch):
    import argparse

    import dms.driver_monitor as dm

    args = argparse.Namespace(eye_net="auto", simulated=True)
    assert dm.load_eye_net(args) == (None, "none")
    monkeypatch.chdir(tmp_path)
    args.simulated = False
    net, line = dm.load_eye_net(args)
    assert net is None and "not found" in line
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "eye_net.npz").write_bytes(b"broken")
    net, line = dm.load_eye_net(args)
    assert net is None and line.startswith("NOT used")
    args.eye_net = "missing.npz"
    with pytest.raises(EyeNetError):
        dm.load_eye_net(args)


# --- the real network (only where it has been copied) ---------------------------------------


@pytest.mark.skipif(not Path("models/eye_net.npz").is_file(), reason="models/eye_net.npz not here")
def test_the_real_network_gives_the_exams_answers():
    pytest.importorskip("onnxruntime")
    from dms.eye_net import check

    ok, lines = check()
    assert ok, lines
