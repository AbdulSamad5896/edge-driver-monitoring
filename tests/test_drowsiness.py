"""Automated tests for dms.drowsiness: blinks, microsleep, sleep, PERCLOS and yawns.

The trackers only see numbers and times, so each test writes a little "film" of EAR or MAR
values at 30 frames per second and checks what the tracker made of it.
"""

import pytest

from dms.drowsiness import EyeClosureTracker, EyeSettings, YawnTracker

FPS = 30
OPEN, CLOSED = 0.30, 0.08


class Film:
    """Feeds a tracker one value per frame and keeps the time running between scenes."""

    def __init__(self, tracker):
        self.tracker = tracker
        self.t = 0.0
        self.states = []

    def play(self, seconds, value):
        for _ in range(round(seconds * FPS)):
            self.states.append(self.tracker.update(self.t, value))
            self.t += 1 / FPS
        return self.states[-1]


def calibrated_eyes(settings=None):
    """A tracker that has already seen 10 s of open eyes."""
    film = Film(EyeClosureTracker(settings))
    film.play(10, OPEN)
    return film


# --- eyes -------------------------------------------------------------------------------


def test_the_baseline_is_learned_from_the_drivers_own_eyes():
    film = Film(EyeClosureTracker())
    assert film.play(1, 0.22).baseline == EyeSettings().default_open_ear  # not enough yet
    state = film.play(9, 0.22)  # a driver whose open eyes measure only 0.22
    assert state.baseline == pytest.approx(0.22, abs=0.005)
    assert state.close_below == pytest.approx(0.11, abs=0.005)


def test_a_blink_is_counted_and_timed():
    film = calibrated_eyes()
    film.play(0.2, CLOSED)
    state = film.play(1, OPEN)
    assert (state.blinks, state.microsleeps, state.sleeps) == (1, 0, 0)
    assert state.mean_blink_ms == pytest.approx(200, abs=40)  # within about one frame
    assert state.blinks_per_min == 1


def test_eyes_closed_for_a_while_become_microsleep_then_sleep():
    film = calibrated_eyes()
    assert film.play(0.9, CLOSED).closed_for_s < 1.0
    assert film.play(0.2, CLOSED).closed_for_s >= 1.0
    state = film.play(2.5, CLOSED)
    assert state.closed and state.closed_for_s == pytest.approx(3.6, abs=0.1)  # +- 2 frames
    state = film.play(1, OPEN)
    assert (state.blinks, state.microsleeps, state.sleeps) == (0, 0, 1)


def test_values_between_the_two_thresholds_change_nothing():
    film = calibrated_eyes()  # baseline 0.30: closed below 0.15, open above 0.195
    film.play(0.5, CLOSED)
    assert film.play(0.5, 0.17).closed  # 0.17 is not "open" yet
    assert not film.play(0.5, 0.21).closed


def test_unknown_eyes_end_a_closure_without_counting_it():
    """Looking down at a phone: the eyes were not 'closed', we just could not judge them."""
    film = calibrated_eyes()
    film.play(0.6, CLOSED)
    state = film.play(1, None)
    assert not state.measurable and not state.closed and state.closed_for_s == 0
    state = film.play(1, OPEN)
    assert (state.blinks, state.microsleeps, state.sleeps) == (0, 0, 0)


def test_perclos_measures_the_share_of_closed_time():
    film = calibrated_eyes()  # 10 s open
    for _ in range(10):  # 50 s: each 5 s = 4 s open + 1 s closed (20 % closed)
        film.play(4, OPEN)
        film.play(1, CLOSED)
    state = film.states[-1]
    # 10 closed seconds in the last 60 s; the smoothing and the latch shift each edge by
    # about a frame, so allow a little either way.
    assert state.perclos == pytest.approx(10 / 60, abs=0.01)


def test_perclos_waits_for_enough_measurable_time():
    film = Film(EyeClosureTracker())
    assert film.play(20, OPEN).perclos is None
    assert film.play(20, None).perclos is None  # unknown time does not count
    assert film.play(15, OPEN).perclos == pytest.approx(0.0)


# --- yawns ------------------------------------------------------------------------------


def test_a_long_wide_opening_is_one_yawn():
    film = Film(YawnTracker())
    film.play(1, 0.1)
    assert not film.play(1.4, 0.8).yawning
    state = film.play(0.5, 0.8)
    assert state.yawning and state.yawns == 1
    state = film.play(2, 0.8)  # still the same yawn
    assert state.yawns == 1
    state = film.play(1, 0.1)
    assert not state.yawning and state.yawns == 1


def test_talking_is_not_yawning():
    film = Film(YawnTracker())
    for _ in range(20):  # mouth opening and closing every 0.3 s, never above 0.6
        film.play(0.15, 0.35)
        film.play(0.15, 0.05)
    assert film.states[-1].yawns == 0
    assert not any(state.mouth_open for state in film.states)


def test_a_wide_but_short_opening_is_not_a_yawn():
    film = Film(YawnTracker())
    film.play(1, 0.1)
    film.play(0.8, 0.9)  # a laugh
    assert film.play(1, 0.1).yawns == 0
