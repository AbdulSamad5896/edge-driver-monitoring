"""Automated tests for dms.event_rules: severities, rules and their safety checks (Stage 5)."""

import math

import pytest

from dms.driver_state import Condition
from dms.event_rules import DEFAULT_RULES, EventRule, EventSettings, Severity


def test_severities_compare_and_rise_but_never_above_critical():
    assert Severity.INFO < Severity.WARNING < Severity.URGENT < Severity.CRITICAL
    assert Severity.INFO.raised() == Severity.WARNING
    assert Severity.URGENT.raised() == Severity.CRITICAL
    assert Severity.CRITICAL.raised() == Severity.CRITICAL
    assert str(Severity.URGENT) == "urgent"
    assert max(Severity.WARNING, Severity.CRITICAL) == Severity.CRITICAL


def test_every_condition_has_exactly_one_default_rule():
    conditions = [rule.condition for rule in DEFAULT_RULES]
    assert sorted(conditions) == sorted(Condition)
    settings = EventSettings()
    for condition in Condition:
        assert settings.rule_for(condition).condition == condition


def test_the_defaults_follow_their_sources():
    s = EventSettings()
    # Euro NCAP: sleep is the most urgent state; distraction family from 20 km/h,
    # drowsiness from 50 km/h; "unresponsive" 3 s after a distraction warning.
    assert s.rule_for(Condition.SLEEP).severity == Severity.CRITICAL
    assert s.rule_for(Condition.MICROSLEEP).severity > s.rule_for(Condition.DISTRACTED).severity
    for c in (Condition.DISTRACTED, Condition.PHONE_USE, Condition.SLEEP, Condition.MICROSLEEP):
        assert s.rule_for(c).min_speed_kmh == 20
    assert s.rule_for(Condition.DROWSY).min_speed_kmh == 50
    assert s.rule_for(Condition.DISTRACTED).escalate_after_s == 3.0
    # Face lost: told audibly once per journey.
    assert math.isinf(s.rule_for(Condition.FACE_LOST).cooldown_s)
    # UN R16: the seatbelt warning by 25 km/h. Samsara: one yawn is not an alert.
    assert s.rule_for(Condition.NO_SEATBELT).min_speed_kmh == 25
    assert s.rule_for(Condition.YAWNING).severity == Severity.INFO
    # Samsara: only one event when phone use and inattention happen together.
    assert Condition.PHONE_USE in s.rule_for(Condition.DISTRACTED).quiet_while


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"min_speed_kmh": -1}, "min_speed_kmh"),
        ({"clear_s": -0.1}, "clear_s"),
        ({"repeat_s": 0}, "repeat_s"),
        ({"escalate_after_s": -2}, "escalate_after_s"),
        ({"repeat_count": 1}, "repeat_count"),
        ({"repeat_window_s": 0}, "repeat_window_s"),
        ({"quiet_while": frozenset({Condition.SMOKING})}, "itself"),
    ],
)
def test_impossible_rules_are_refused_at_once(changes, message):
    with pytest.raises(ValueError, match=message):
        EventRule(Condition.SMOKING, Severity.WARNING, **changes)


def test_settings_refuse_two_rules_for_one_condition():
    rule = EventRule(Condition.SMOKING, Severity.WARNING)
    with pytest.raises(ValueError, match="more than one rule for SMOKING"):
        EventSettings(rules=(rule, rule))
    with pytest.raises(ValueError, match="min_alert_gap_s"):
        EventSettings(min_alert_gap_s=-1)


def test_a_condition_without_a_rule_has_none():
    settings = EventSettings(rules=(EventRule(Condition.SMOKING, Severity.WARNING),))
    assert settings.rule_for(Condition.SLEEP) is None
