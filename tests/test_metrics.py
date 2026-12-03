"""Automated tests for dms.metrics."""

import pytest

from dms.metrics import DropCounter, FpsMeter, RunningStats

INTERVAL_30FPS_NS = 33_333_333


def test_fps_is_zero_until_two_frames():
    meter = FpsMeter()
    assert meter.fps == 0.0
    meter.tick(10.0)
    assert meter.fps == 0.0


def test_fps_of_a_steady_30fps_stream():
    meter = FpsMeter(window=30)
    for number in range(30):
        meter.tick(number / 30)
    assert meter.fps == pytest.approx(30.0)


def test_fps_window_forgets_old_frames():
    meter = FpsMeter(window=5)
    for number in range(10):  # slow: 10 fps
        meter.tick(number * 0.1)
    for number in range(1, 6):  # then fast: 20 fps
        meter.tick(0.9 + number * 0.05)
    assert meter.fps == pytest.approx(20.0)  # only the last 5 frames count


def test_fps_window_must_be_at_least_two():
    with pytest.raises(ValueError):
        FpsMeter(window=1)


def test_steady_stream_has_no_drops():
    counter = DropCounter()
    for number in range(100):
        assert counter.update(number * INTERVAL_30FPS_NS, INTERVAL_30FPS_NS) == 0
    assert counter.total_dropped == 0


def test_gap_of_three_intervals_means_two_dropped():
    counter = DropCounter()
    counter.update(0, INTERVAL_30FPS_NS)
    assert counter.update(3 * INTERVAL_30FPS_NS, INTERVAL_30FPS_NS) == 2
    assert counter.total_dropped == 2


def test_small_jitter_is_not_a_drop():
    counter = DropCounter()
    counter.update(0, INTERVAL_30FPS_NS)
    assert counter.update(round(1.3 * INTERVAL_30FPS_NS), INTERVAL_30FPS_NS) == 0


def test_drop_counter_rejects_a_zero_interval():
    with pytest.raises(ValueError):
        DropCounter().update(0, 0)


def test_running_stats():
    stats = RunningStats()
    assert stats.mean == 0.0
    for value in (4.0, 1.0, 7.0):
        stats.add(value)
    assert stats.count == 3
    assert stats.mean == pytest.approx(4.0)
    assert stats.minimum == 1.0
    assert stats.maximum == 7.0
