"""Update 0.7.16: looking DOWN with open eyes is not a closed eye.

Drive 22's three would-be microsleeps were glances at a cigarette in the hand. These tests
cover the new parked steps (eye_collect --steps down) and the "down" label of the trainer.
"""

from __future__ import annotations

import numpy as np
import pytest

from dms import eye_collect
from dms.eye_net import ClosureSettings, LightSettings
from tests.test_eye_net import make_drive


def test_the_down_round_pairs_every_look_down_with_closed_eyes():
    steps = eye_collect.plan(rounds=1, ready_s=8.0, kind="down")
    assert steps[0].name == "ready"
    names = [s.name for s in steps[1:]]
    for look in ("hands", "phone", "chest", "console"):
        down, closed = names.index(f"{look}_down"), names.index(f"{look}_closed")
        assert closed == down + 1  # the twin comes right after: the head stays the same
        assert steps[1 + down].label == "open" and steps[1 + closed].label == "closed"
    assert "glance_down" in names and "road_closed" in names
    assert sum(s.seconds for s in steps[1:]) == pytest.approx(92.0)
    assert all(s.label in ("open", "closed", None) for s in steps)


def test_the_basic_round_is_unchanged_and_the_default():
    assert eye_collect.plan(rounds=1) == eye_collect.plan(rounds=1, kind="basic")
    names = [s.name for s in eye_collect.plan(rounds=1)[1:]]
    assert names[:3] == ["road_open", "closed", "gauges_open"] and "hands_down" not in names


def test_two_down_rounds_and_the_desk_scale():
    steps = eye_collect.plan(rounds=2, ready_s=8.0, scale=0.5, kind="down")
    assert len(steps) == 1 + 2 * len(eye_collect.DOWN_ROUND)
    assert sum(s.seconds for s in steps[1:]) == pytest.approx(92.0)


def test_the_command_line_takes_steps_down():
    args = eye_collect.build_parser().parse_args(["--name", "day-3", "--steps", "down"])
    assert args.steps == "down"
    assert eye_collect.build_parser().parse_args([]).steps == "basic"
    with pytest.raises(SystemExit):
        eye_collect.build_parser().parse_args(["--steps", "sideways"])


def test_a_down_label_is_learned_as_hidden_and_remembered(tmp_path):
    """0.8.1: looking down = the eye hidden (it was "open" in 0.7.16)."""
    from dms.eye_net_train import load_drive

    rec = tmp_path / "recordings"
    make_drive(rec, "drive99", seconds=10, blink_at=(4.0, 4.5))
    labels = tmp_path / "labels"
    labels.mkdir()
    (labels / "drive99.csv").write_text(
        "picture,label\n0004.00_o.png,down\n0004.50_o.png,down\n0006.00_o.png,closed\n"
    )
    d = load_drive(rec / "drive99_eyes", "right", LightSettings(), labels)
    k4, k45, k6 = (int(np.flatnonzero(np.isclose(d.t, x))[0]) for x in (4.0, 4.5, 6.0))
    assert d.label[k4] == 1 and d.label[k45] == 1 and d.label[k6] == 1
    assert d.pose[k4] == "down" and d.pose[k45] == "down" and d.pose[k6] == ""


def test_the_exam_says_which_alerts_were_real_looks_down(tmp_path):
    """0.8.1: an alert on pictures checked 'down' is REAL - the eyes were off the road."""
    from dms.eye_net_train import exam_drive, load_drive

    rec = tmp_path / "recordings"
    # dark (hidden-looking) pictures 20.0-22.5 s and 40.0-42.5 s: two 2.5 s stretches
    shut = [20.0 + 0.5 * k for k in range(6)] + [40.0 + 0.5 * k for k in range(6)]
    make_drive(rec, "drive98", seconds=60, blink_at=shut)
    labels = tmp_path / "labels"
    labels.mkdir()
    rows = "".join(f"{t:07.2f}_o.png,down\n" for t in shut[:6])  # the first: a look down
    (labels / "drive98.csv").write_text("picture,label\n" + rows)
    d = load_drive(rec / "drive98_eyes", "right", LightSettings(), labels)
    answers = [0.9 if any(abs(t - x) < 0.01 for x in shut) else 0.1 for t in d.t]
    e = exam_drive(d, answers, ClosureSettings())
    assert e.real == (20.0,) and e.down == (20.0,) and e.false == (40.0,)


def test_the_report_line_names_the_looks_down():
    from dms.eye_net_train import DriveExam, Verdict, describe

    v = Verdict(0.002, (), (DriveExam("drive22", 0.18, (), (788.6, 859.7), (788.6, 859.7)),))
    text = "\n".join(describe(v))
    assert "false alerts 0 [], real 2 [788.6, 859.7] (2 looking down)" in text


def test_no_pass_without_a_looking_down_session(tmp_path, monkeypatch, capsys):
    from dms import eye_net_train
    from tests.test_eye_net import FakeExtractor, make_session

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(eye_net_train, "EyeExtractor", lambda **kwargs: FakeExtractor())
    for n in (1, 2):
        make_session(tmp_path / "recordings" / "eyes" / f"day-{n}")  # the basic steps only
    for n in (90, 91, 92):
        make_drive(tmp_path / "recordings", f"drive{n}", seconds=1300, step=5.0)
    assert eye_net_train.main(["--cache", str(tmp_path / "cache.npz")]) == 0
    out = capsys.readouterr().out
    assert "no parked session with the looking-down steps (eye_collect --steps down)" in out
    assert "NOT PASSED" in out


def test_the_hidden_line_is_70_percent_and_the_alert_2_s():  # 0.8.1 (0.7.16: 0.8, 1 s)
    s = ClosureSettings()
    assert s.closed_above == 0.7 and s.alert_s == 2.0
