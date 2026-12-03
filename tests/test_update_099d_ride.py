"""0.9.9 part 2, chip_check update 3: test F - the road crop riding along on the phone
model's own network, in the object lane (ObjectLane.follow_up)."""

from __future__ import annotations

import threading
import time

import numpy as np

from dms import chip_check as cc
from dms.object_lane import ObjectLane


class SlowDetector:
    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.calls = 0

    def detect(self, frame, view=None):
        self.calls += 1
        time.sleep(self.seconds)
        return self.calls


def test_the_follow_up_runs_after_the_result_is_handed_over():
    lane = ObjectLane(SlowDetector(0.01))
    started = threading.Event()
    release = threading.Event()
    done = []

    def follow_up():
        started.set()
        release.wait(2)
        done.append(1)

    lane.follow_up = follow_up
    try:
        lane.submit(np.zeros((2, 2, 3), np.uint8))
        t0 = time.perf_counter()
        assert lane.result() == 1  # handed over before the follow-up ends
        assert started.wait(1) and time.perf_counter() - t0 < 0.5 and not done
        lane.submit(np.zeros((2, 2, 3), np.uint8))  # never waits, even now
        release.set()
        assert lane.result() == 2 and len(done) >= 1  # the next job ran after the follow-up
    finally:
        release.set()
        lane.close()


def test_a_follow_up_error_stops_only_the_follow_up():
    lane = ObjectLane(SlowDetector(0.0))
    calls = []

    def broken():
        calls.append(1)
        raise RuntimeError("road says no")

    lane.follow_up = broken
    try:
        for expected in (1, 2, 3):
            lane.submit(np.zeros((2, 2, 3), np.uint8))
            assert lane.result() == expected  # the driver's objects go on
        time.sleep(0.05)
        assert calls == [1] and "road says no" in str(lane.follow_up_error)
    finally:
        lane.close()


def test_without_a_follow_up_the_lane_is_as_before():
    lane = ObjectLane(SlowDetector(0.0))
    try:
        assert lane.follow_up is None
        lane.submit(np.zeros((2, 2, 3), np.uint8))
        assert lane.result() == 1 and lane.follow_up_error is None
    finally:
        lane.close()


class FakeObjects:
    """ObjectModels' shape: main and phone take turns, calls counts the turns."""

    def __init__(self, phone: bool = True) -> None:
        self.main = SlowDetector(0.0)
        self.phone = SlowDetector(0.0) if phone else None
        self.calls = 0

    def detect(self, frame, view=None):
        turn = self.calls
        self.calls += 1
        model = self.phone if self.phone is not None and turn % 2 == 1 else self.main
        return model.detect(frame)


def test_the_road_rides_only_after_the_phone_turns():
    objects = FakeObjects()
    run = cc.RoadRun(7.5)
    ride = cc.RideAlong(objects, [np.zeros((640, 640, 3), np.uint8)], run)
    for _ in range(8):  # main, phone, main, phone ...
        objects.detect(None)
        ride()
    assert run.runs == 4 and len(run.ms) == 4
    assert objects.phone.calls == 4 + 4 and objects.main.calls == 4  # the phone's own network
    no_phone = FakeObjects(phone=False)
    run2 = cc.RoadRun(15.0)
    ride2 = cc.RideAlong(no_phone, [np.zeros((640, 640, 3), np.uint8)], run2)
    for _ in range(4):
        no_phone.detect(None)
        ride2()
    assert run2.runs == 4


def test_the_ride_rate():
    assert cc.ride_rate(30.0, 2, True) == 7.5
    assert cc.ride_rate(30.0, 2, False) == 15.0


def test_the_f_verdict():
    e = cc.DriveResult("E", 600, 600, 0, [22.0], 50.0, cc.RoadRun(10.0, 46, 20.0))
    ok = cc.DriveResult("F", 600, 600, 0, [21.0], 50.0, cc.RoadRun(7.5, 150, 20.0), 4.2)
    text, code = cc.ride_verdict(ok, e)
    assert code == 0 and "FITS - riding along, the road model 7.5 a second" in text
    assert "(E: 2.3 a second)" in text
    slow = cc.DriveResult("F", 600, 600, 0, [21.0], 50.0, cc.RoadRun(7.5, 100, 20.0), 4.2)
    text, code = cc.ride_verdict(slow, e)
    assert code == 1 and "road model below 6.75 a second" in text


def test_simulated_run_has_b2_and_f(capsys):
    code = cc.main(["--simulated", "--seconds", "5", "--pictures", "30"])
    out = capsys.readouterr().out
    assert code == 0
    for text in ("loaded again WITHOUT the road's own yolov8s",
                 "B2 driver models only, no 2nd yolov8s on the chip",
                 "F  + road crop riding along on the phone's yolov8s",
                 "(riding along on the phone's network)", "vs B2)",
                 "Verdict F   : FITS - riding along"):  # fmt: skip
        assert text in out
