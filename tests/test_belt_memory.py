"""Automated tests for the belt memory (accuracy update, behaviours.BeltJudge).

The evidence fed in is the belt MISSING: True = not seen (with light enough to judge),
False = seen, None = can't tell. 15 object frames a second (--object-every 2 at 30 fps).
"""

from dms.behaviours import BehaviourSettings, BeltJudge

FPS = 15


class Belt:
    def __init__(self):
        self.judge = BeltJudge(BehaviourSettings())
        self.t, self.state = 0.0, None

    def hold(self, seconds, missing, face=True):
        for _ in range(round(seconds * FPS)):
            self.state = self.judge.update(self.t, missing, face)
            self.t += 1 / FPS
        return self.state


def test_without_memory_a_missing_belt_alerts_as_before():
    belt = Belt()
    state = belt.hold(10, True)  # never seen: 85 % of 8 s missing
    assert state.active and not belt.judge.worn


def test_drive_3_an_arm_across_the_chest_is_not_a_missing_belt():
    belt = Belt()
    belt.hold(10, False)  # seen, worn
    assert belt.judge.worn
    # The arm covers it for 8 s (the sun visor, a turn). Since 0.7.7 the "once worn" rule is
    # 85 % of 10 s (it was 90 % of 30 s): with the belt checker, an arm across the belt is
    # mostly "can't tell" - 0 false alarms in your 33 belt-on steps (belt_train).
    state = belt.hold(8, True)
    assert not state.active  # the old rule would have fired after about 7 s
    assert belt.judge.normal.update(belt.t, True).active  # ... look: it would have


def test_a_belt_really_taken_off_is_still_found():
    belt = Belt()
    belt.hold(10, False)
    state = belt.hold(14, True)
    # 14 s: not yet 85 % of 20 s (0.7.11: 20 s - an arm across the chest lasted 10-15 s in
    # drive 16; 0.7.7-0.7.10: 85 % of 10 s; before: 90 % of 30 s)
    assert not state.active
    state = belt.hold(4, True)  # 18 s: caught
    # Belt update: the alarm - and the memory stays (it used to be forgotten here, and
    # in drive 6 that let the 8 s rule fire again and again on a worn belt)
    assert state.active and belt.judge.worn


def test_dark_frames_count_for_nothing():
    belt = Belt()
    belt.hold(10, False)
    state = belt.hold(60, None)  # night, no IR light: can't tell
    assert not state.active and belt.judge.worn


def test_the_driver_leaves_the_seat_the_memory_is_forgotten():
    belt = Belt()
    belt.hold(10, False)
    belt.hold(21, None, face=False)  # no driver face for 21 s
    assert not belt.judge.worn
    state = belt.hold(10, True)  # the new driver is not buckled: the normal rule, 85 % of 8 s
    assert state.active


def test_a_flickering_belt_is_confirmed_worn():
    belt = Belt()
    for _ in range(20):  # 5.3 s, seen 3 of every 4 frames: 25 % missing, at most 30 %
        belt.hold(1 / FPS, True)
        belt.hold(3 / FPS, False)
    assert belt.judge.worn and belt.judge.times_worn == 1
