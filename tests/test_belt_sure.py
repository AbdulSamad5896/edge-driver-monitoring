"""Automated tests for the belt sure-missing update (eye chat, 2026-11-18): once the belt was
seen worn on a trip, a 'missing' reading must be SURE (belt score <= 0.15)."""

from dataclasses import replace

import numpy as np

from dms import belt_train
from dms.behaviours import BehaviourSettings, BeltJudge, belt_unsure
from dms.belt_rescore import replay_alarms
from dms.driver_monitor import belt_rule_line, build_parser

FPS = 7.5
CLASSIC = replace(BehaviourSettings(), belt_sure_missing_below=None)


def drive(judge, seconds, missing, unsure=False, start=0.0):
    """Feed the judge; return the first time NO_SEATBELT was on (or None)."""
    first = None
    for n in range(round(seconds * FPS)):
        t = start + n / FPS
        if judge.update(t, missing, True, None, unsure).active and first is None:
            first = t
    return first


def worn_judge(settings=None):
    judge = BeltJudge(settings or BehaviourSettings())
    assert drive(judge, 15.0, False) is None
    assert judge.worn  # the memory: the belt was seen worn
    return judge


def test_the_default_is_sure_at_015():
    s = BehaviourSettings()
    assert s.belt_sure_missing_below == 0.15
    assert belt_unsure(0.25, s) and belt_unsure(0.16, s)
    assert not belt_unsure(0.15, s) and not belt_unsure(0.02, s)
    assert not belt_unsure(None, s)  # no checker score: never unsure
    assert not belt_unsure(0.25, CLASSIC)  # the rule off


def test_once_worn_an_unsure_missing_never_alarms():
    """Drive 32: the belt worn over a cream jacket, scores 0.3 and below but not sure."""
    judge = worn_judge()
    assert drive(judge, 60.0, True, unsure=True, start=15.0) is None
    assert judge.unsure_s > 59.0


def test_once_worn_a_sure_missing_still_alarms():
    judge = worn_judge()
    first = drive(judge, 40.0, True, unsure=False, start=15.0)
    assert first is not None and first < 15.0 + 25.0  # a real unbuckle: caught as before


def test_classic_rule_alarms_on_unsure_readings_as_before():
    judge = worn_judge(CLASSIC)
    assert drive(judge, 40.0, True, unsure=True, start=15.0) is not None


def test_before_the_belt_was_seen_worn_nothing_changes():
    """The start of a trip: an unbuckled driver with unsure low scores is still caught."""
    sure = BeltJudge(BehaviourSettings())
    classic = BeltJudge(CLASSIC)
    assert drive(sure, 30.0, True, unsure=True) == drive(classic, 30.0, True, unsure=True)
    assert drive(BeltJudge(BehaviourSettings()), 30.0, True, unsure=True) is not None


def test_the_drive_replay_follows_the_car():
    """belt_rescore: worn (0.9) for 20 s, then 60 s of unsure scores (0.25) - no alarm;
    then 30 s of sure 'missing' (0.05) - the alarm."""
    t = np.arange(0.0, 110.0, 0.5)
    p = np.where(t < 20, 0.9, np.where(t < 80, 0.25, 0.05))
    alarms = replay_alarms(t, p)
    assert len(alarms) == 1 and alarms[0].start_s >= 80.0
    classic = replay_alarms(t, p, settings=CLASSIC)
    assert classic and classic[0].start_s < 80.0  # as before: the unsure stretch alarmed


def test_the_session_exam_uses_the_same_rule():
    times = np.arange(0.0, 30.0, 0.4)
    missing = [True] * len(times)
    unsure = [True] * len(times)
    # in a trip (the belt seen worn first): unsure readings do not alarm, sure ones do
    assert belt_train.run_alarm(times, missing, True, unsure=unsure) is None
    assert belt_train.run_alarm(times, missing, True) is not None
    # at the start (not yet seen worn): unchanged
    assert belt_train.run_alarm(times, missing, unsure=unsure) is not None


def test_driver_monitor_switch_and_start_line():
    assert build_parser().parse_args([]).belt_rule == "sure"
    assert build_parser().parse_args(["--belt-rule", "classic"]).belt_rule == "classic"
    assert "0.15" in belt_rule_line(BehaviourSettings())
    assert belt_rule_line(CLASSIC).startswith("classic")
