"""Automated tests for dms.signals: smoothing, latch, timers and time windows."""

import math

import pytest

from dms.signals import DurationTimer, ExponentialSmoother, Latch, RollingPercentile, TimeFraction

# --- ExponentialSmoother -----------------------------------------------------------------


def test_smoother_reaches_63_percent_after_one_time_constant():
    smoother = ExponentialSmoother(tau_s=0.2)
    smoother.update(0.0, 0.0)
    t = 0.0
    for _ in range(6):  # 6 frames of 1/30 s = 0.2 s = one time constant
        t += 1 / 30
        value = smoother.update(t, 1.0)
    assert value == pytest.approx(1 - math.exp(-1), abs=1e-9)


def test_smoother_does_not_care_how_the_time_is_cut():
    """One step of 0.2 s or six of 1/30 s: the same result. Frame drops cannot change it."""
    steps, single = ExponentialSmoother(0.2), ExponentialSmoother(0.2)
    steps.update(0.0, 0.0)
    single.update(0.0, 0.0)
    for n in range(1, 7):
        steps.update(n / 30, 1.0)
    assert single.update(0.2, 1.0) == pytest.approx(steps.value)


def test_smoother_starts_with_the_first_value_and_can_forget():
    smoother = ExponentialSmoother(0.5)
    assert smoother.update(10.0, 0.3) == 0.3
    smoother.reset()
    assert smoother.update(11.0, 0.9) == 0.9


# --- Latch ---------------------------------------------------------------------------------


def test_latch_ignores_wobbling_between_the_two_levels():
    latch = Latch()
    values = [0.30, 0.16, 0.14, 0.16, 0.17, 0.16, 0.19, 0.16]
    states = [latch.update(switch_on=v < 0.15, switch_off=v > 0.18) for v in values]
    assert states == [False, False, True, True, True, True, False, False]


# --- DurationTimer ------------------------------------------------------------------------


def test_timer_measures_a_run_and_reports_its_end_once():
    timer = DurationTimer()
    assert timer.update(1.0, False) == 0.0
    assert timer.update(2.0, True) == 0.0
    assert timer.update(2.5, True) == pytest.approx(0.5)
    assert timer.update(3.0, False) == 0.0
    assert timer.ended_s == pytest.approx(1.0)
    timer.update(3.1, False)
    assert timer.ended_s is None


def test_cancelled_run_is_not_reported():
    timer = DurationTimer()
    timer.update(0.0, True)
    timer.cancel()
    timer.update(1.0, False)
    assert timer.ended_s is None


# --- TimeFraction -------------------------------------------------------------------------


def feed(window, seconds, flag, start, step=0.1):
    """Report `flag` every `step` seconds for `seconds`, starting at `start`. Returns the end."""
    t = start
    for _ in range(round(seconds / step)):
        window.update(t, flag)
        t += step
    return t


def test_fraction_is_weighted_by_time():
    window = TimeFraction(window_s=60)
    t = feed(window, 3.0, True, 0.0)
    t = feed(window, 7.0, False, t)
    window.update(t, False)
    assert window.valid_s == pytest.approx(10.0)
    assert window.true_s == pytest.approx(3.0)
    assert window.fraction == pytest.approx(0.3)


def test_unknown_time_counts_for_nothing():
    window = TimeFraction(window_s=60)
    t = feed(window, 2.0, True, 0.0)
    t = feed(window, 5.0, None, t)  # no face for 5 s
    t = feed(window, 2.0, False, t)
    window.update(t, False)
    assert window.valid_s == pytest.approx(4.0, abs=0.11)  # the None->False step is unknown
    assert window.true_s == pytest.approx(2.0)


def test_old_time_leaves_the_window_exactly():
    window = TimeFraction(window_s=10)
    t = feed(window, 5.0, True, 0.0)
    t = feed(window, 12.0, False, t)
    window.update(t, False)
    assert window.valid_s == pytest.approx(10.0)
    assert window.true_s == pytest.approx(0.0, abs=1e-9)


def test_a_long_gap_is_not_invented():
    window = TimeFraction(window_s=60, max_gap_s=0.5)
    window.update(0.0, True)
    window.update(3.0, True)  # 3 s without frames: we did not see them
    assert window.valid_s == 0.0
    assert window.fraction is None


# --- RollingPercentile --------------------------------------------------------------------


def test_percentile_waits_for_enough_time_then_follows_the_window():
    rolling = RollingPercentile(window_s=10, percentile=50, min_span_s=2, update_every_s=0)
    for n in range(10):  # 0.0 ... 0.9 s
        rolling.add(n / 10, 1.0)
    assert rolling.value is None  # less than 2 s collected
    for n in range(10, 30):
        rolling.add(n / 10, 1.0)
    assert rolling.value == 1.0
    for n in range(30, 200):  # 17 s of 5.0: the old 1.0 values leave the 10 s window
        rolling.add(n / 10, 5.0)
    assert rolling.value == 5.0


def test_percentile_80_ignores_a_fifth_of_low_values():
    rolling = RollingPercentile(window_s=100, percentile=80, update_every_s=0)
    for n in range(100):
        rolling.add(n / 10, 0.1 if n % 5 == 0 else 0.3)  # 20 % "closed", 80 % "open"
    assert rolling.value == pytest.approx(0.3)
