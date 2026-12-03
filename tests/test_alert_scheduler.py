"""Tests for AlertScheduler: the speaker's five rules, with invented times (no thread, no sound)."""

import pytest

from dms.alert_player import AlertScheduler, NoticeKind, Request
from dms.alert_sounds import SoundPack
from dms.driver_state import Condition
from dms.event_engine import Alert
from dms.event_rules import Severity


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    return SoundPack.load(tmp_path_factory.mktemp("no_files"))


@pytest.fixture
def ask(pack):
    """ask(t, condition, severity) -> a Request, as AlertPlayer.play() makes one."""

    def make(t, condition, severity=Severity.WARNING):
        alert = Alert(t, 1, condition, severity, "first")
        return Request(alert, pack.clip(condition, severity), t)

    return make


def kinds(step):
    return [(n.kind, n.request.alert.condition) for n in step.notices]


def test_rule_1_nothing_playing_plays_now(ask):
    s = AlertScheduler()
    step = s.step(10.0, [ask(10.0, Condition.PHONE_USE)])
    assert step.start.alert.condition == Condition.PHONE_USE and not step.cut
    assert kinds(step) == [(NoticeKind.PLAYING, Condition.PHONE_USE)]
    assert s.history[0].start_t == 10.0 and s.history[0].end_t is None


def test_rule_3_not_more_severe_waits_then_plays(ask):
    s = AlertScheduler()
    s.step(10.0, [ask(10.0, Condition.PHONE_USE)])
    step = s.step(10.5, [ask(10.5, Condition.SMOKING)])  # same severity: waits
    assert step.start is None and [p.alert.condition for p in s.pending] == [Condition.SMOKING]
    step = s.step(11.2, finished=True)  # the phone sound ended
    assert step.start.alert.condition == Condition.SMOKING
    assert s.history[0].end_t == 11.2 and s.history[1].waited_s == pytest.approx(0.7)


def test_rule_2_more_severe_cuts_the_sound_short(ask):
    s = AlertScheduler()
    s.step(10.0, [ask(10.0, Condition.NO_SEATBELT)])
    step = s.step(10.8, [ask(10.8, Condition.SLEEP, Severity.CRITICAL)])
    assert step.cut and step.start.alert.condition == Condition.SLEEP
    assert kinds(step) == [
        (NoticeKind.CUT, Condition.NO_SEATBELT),
        (NoticeKind.PLAYING, Condition.SLEEP),
    ]
    assert step.notices[0].detail == "after 0.8 s, for critical SLEEP"
    assert s.history[0].cut and s.history[0].end_t == 10.8


def test_rule_3_waiting_too_long_drops_the_alert(ask):
    s = AlertScheduler(max_wait_s=2.0)
    s.step(10.0, [ask(10.0, Condition.SLEEP, Severity.CRITICAL)])
    s.step(10.1, [ask(10.1, Condition.PHONE_USE)])
    assert s.step(12.1).notices == ()  # 2.0 s: still allowed
    step = s.step(12.2)
    assert kinds(step) == [(NoticeKind.DROPPED, Condition.PHONE_USE)]
    assert step.notices[0].detail == "waited 2.1 s behind SLEEP"
    assert s.pending == [] and len(s.dropped) == 1
    assert s.step(12.5, finished=True).start is None  # nothing left to play


def test_rule_4_a_newer_alert_of_the_same_condition_replaces_the_older(ask):
    s = AlertScheduler()
    s.step(10.0, [ask(10.0, Condition.SLEEP, Severity.CRITICAL)])
    s.step(10.2, [ask(10.2, Condition.PHONE_USE)])
    s.step(10.9, [ask(10.9, Condition.PHONE_USE, Severity.URGENT)])  # escalated meanwhile
    assert [(p.alert.severity, p.t) for p in s.pending] == [(Severity.URGENT, 10.9)]


def test_rule_5_the_most_severe_waiting_plays_first_then_the_oldest(ask):
    s = AlertScheduler(max_wait_s=10.0)
    s.step(10.0, [ask(10.0, Condition.SLEEP, Severity.CRITICAL)])
    s.step(
        10.1,
        [
            ask(10.1, Condition.SMOKING),
            ask(10.2, Condition.MICROSLEEP, Severity.URGENT),
            ask(10.3, Condition.PHONE_USE),
        ],
    )
    order = []
    t = 11.0
    while s.pending:
        step = s.step(t, finished=True)
        order.append(step.start.alert.condition)
        t += 1.0
    assert order == [Condition.MICROSLEEP, Condition.SMOKING, Condition.PHONE_USE]


def test_a_failed_sound_is_recorded_and_the_next_one_can_play(ask):
    s = AlertScheduler()
    s.step(10.0, [ask(10.0, Condition.PHONE_USE)])
    step = s.step(10.4, finished=True, failure="exit code 1: Connection refused")
    assert kinds(step) == [(NoticeKind.FAILED, Condition.PHONE_USE)]
    assert s.history[0].failed == "exit code 1: Connection refused"
    s.step(11.0, [ask(11.0, Condition.SMOKING)])
    notice = s.could_not_start(11.0, "paplay would not start")
    assert notice.kind == NoticeKind.FAILED and s.idle


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        AlertScheduler(max_wait_s=-1)
