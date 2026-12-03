"""Update 0.8.1: ONE eye alert - EYES OFF THE ROAD (the eye hidden: closed or looking down).

From the windshield a look down at the hands and a closed eye look the same (day-3/4/5
sessions), so the network answers "is the eye hidden?" and one alert covers both.
"""

from __future__ import annotations

import csv

import numpy as np
import pytest

from dms.eye_net import Closure, ClosureSettings, ClosureTracker, LightSettings
from tests.test_eye_net import CLOSED, OPEN, make_session


def write_down_session(folder, steps):
    """A --steps down style session: (pose, label, eye) per 3-s step, 5 pictures a second."""
    import cv2

    folder.mkdir(parents=True)
    rows, n = [], 0
    for step, (pose, label, eye) in enumerate(steps, start=1):
        for k in range(15):
            n += 1
            for side in ("R", "L"):
                cv2.imwrite(str(folder / f"{n:05d}_{label}_{side}.png"), eye)
            t = 10 + (step - 1) * 3 + k * 0.2
            names = [f"{n:05d}_{label}_R.png", f"{n:05d}_{label}_L.png"]
            rows.append([*names, label, f"{t:.3f}", step, pose, 0.2, 0.2, 30, 26])
    with (folder / "labels.csv").open("w", newline="") as file:
        w = csv.writer(file)
        w.writerow(["right", "left", "label", "t", "step", "pose", "ear_right", "ear_left",
                    "eye_width_right", "eye_width_left"])  # fmt: skip
        w.writerows(rows)


def test_looking_down_steps_are_learned_as_hidden_glances_not_at_all(tmp_path):
    from dms.eye_net_train import load_session

    write_down_session(tmp_path / "day-9", [
        ("road_open", "open", OPEN), ("hands_down", "open", CLOSED),
        ("hands_closed", "closed", CLOSED), ("glance_down", "open", OPEN),
    ])  # fmt: skip
    s = load_session(tmp_path / "day-9", "right", LightSettings())
    by_step = {k: set(s.label[s.step == k].tolist()) for k in (1, 2, 3, 4)}
    assert by_step[1] == {-1, 0}  # road: visible (the first 0.8 s: not learned)
    assert by_step[2] == {-1, 1}  # hands_down: HIDDEN, though the collector wrote "open"
    assert by_step[3] == {-1, 1}  # closed: hidden
    assert by_step[4] == {-1}  # glances: never learned


def test_the_alert_clock_runs_to_the_last_hidden_look():
    c = Closure(10.0, 12.6, 12.4)  # hidden 10.0-12.4, the first visible look at 12.6
    s = ClosureSettings()
    assert c.hidden_s == pytest.approx(2.4) and c.seconds == pytest.approx(2.6)
    assert c.kind(s) == "EYES_OFF_ROAD" and c.fires_at(s) == pytest.approx(12.0)
    short = Closure(10.0, 12.1, 11.9)  # 2.1 s to the first visible look, 1.9 s hidden
    assert short.kind(s) == "short" and short.fires_at(s) is None


def test_at_15_looks_a_second_the_alert_comes_after_2_s():
    tracker = ClosureTracker()
    said = []
    for k in range(60):  # 4 s hidden
        said.append(tracker.update(k / 15, 0.75))  # 0.75: above the 0.7 line
    assert said[30] == pytest.approx(2.0)  # 2 s after the first hidden look
    tracker.update(4.1, 0.2)
    assert tracker.closures[0].kind(tracker.settings) == "EYES_OFF_ROAD"
    tracker = ClosureTracker()
    for k in range(60):
        tracker.update(k / 15, 0.65)  # below the line: visible
    tracker.finish()
    assert tracker.closures == []


def test_a_session_exam_catches_hidden_steps_and_counts_alerts_on_glances_as_false(tmp_path):
    from dms.eye_net_train import exam_session, load_session

    write_down_session(tmp_path / "day-9", [
        ("road_open", "open", OPEN), ("hands_down", "open", CLOSED),
        ("road_open", "open", OPEN), ("glance_down", "open", OPEN),
        ("road_open", "open", OPEN), ("phone_closed", "closed", CLOSED),
    ])  # fmt: skip
    s = load_session(tmp_path / "day-9", "right", LightSettings())
    truth = [0.9 if s.step[k] in (2, 6) else 0.1 for k in range(len(s.t))]
    e = exam_session(s, truth, ClosureSettings())
    assert (e.closed_steps, e.caught, e.false, e.down_steps) == (2, 2, (), 1)
    glance = [0.9 if s.step[k] in (2, 4, 6) else 0.1 for k in range(len(s.t))]
    e = exam_session(s, glance, ClosureSettings())
    assert e.false == ("glance_down@21s",)  # hidden 3 s in the glance step: an alert there


def test_the_shadow_csv_says_how_long_the_eye_was_hidden(tmp_path):
    from dms.eye_net import Look, ShadowLog

    log = ShadowLog(tmp_path / "d_eyenet.csv")
    looks = [Look(k / 15, 0.9 if 30 <= k < 66 else 0.1, 3.0) for k in range(90)]
    log.add(looks, 60.0)
    log.close()
    rows = list(csv.DictReader((tmp_path / "d_eyenet.csv").open()))
    assert len(rows) == 1 and rows[0]["kind"] == "EYES_OFF_ROAD"
    assert float(rows[0]["seconds"]) == pytest.approx(35 / 15, abs=0.01)  # 2.33 s hidden
    assert log.would_sound() == 1


def test_the_basic_session_still_passes_the_exam_with_its_closed_steps(tmp_path):
    from dms.eye_net_train import exam_session, load_session

    make_session(tmp_path / "day-8")  # closed steps 2 and 4, no look down
    s = load_session(tmp_path / "day-8", "right", LightSettings())
    truth = [0.95 if s.label[k] == 1 or s.step[k] in (2, 4) else 0.05 for k in range(len(s.t))]
    e = exam_session(s, truth, ClosureSettings())
    assert (e.closed_steps, e.caught, e.false, e.down_steps) == (2, 2, (), 0)
    assert np.isclose(ClosureSettings().alert_s, 2.0)
