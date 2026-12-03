"""0.9.9 part 2, step A: chip_check - room on the Hailo chip for the live road model?"""

from __future__ import annotations

import csv
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from dms import chip_check as cc
from dms.camera import Frame


# --- helpers ---------------------------------------------------------------------------------
def test_percentile_nearest_rank():
    assert cc.percentile([], 0.95) == 0.0
    assert cc.percentile([5.0], 0.95) == 5.0
    values = [float(v) for v in range(1, 101)]  # 1..100
    assert cc.percentile(values, 0.95) == 95.0
    assert cc.percentile(values, 0.5) == 50.0


def test_centre_crop_stays_inside_the_picture_at_full_size():
    picture = np.arange(720 * 1280 * 3, dtype=np.uint32).reshape(720, 1280, 3).astype(np.uint8)
    crop = cc.centre_crop(picture, center_x=640.0, horizon_y=360.0)
    assert crop.shape == (640, 640, 3)
    assert np.array_equal(crop, picture[40:680, 320:960])  # horizon in the middle, no shrink
    low = cc.centre_crop(picture, center_x=640.0, horizon_y=700.0)  # horizon low: crop at bottom
    assert np.array_equal(low, picture[80:720, 320:960])
    left = cc.centre_crop(picture, center_x=100.0, horizon_y=450.0)  # road far left: x from 0
    assert np.array_equal(left, picture[80:720, 0:640])
    assert crop.flags["C_CONTIGUOUS"]  # the chip wants one block of memory


def test_centre_crop_refuses_a_small_picture():
    with pytest.raises(ValueError):
        cc.centre_crop(np.zeros((480, 640, 3), np.uint8), 320.0, 240.0)


# --- the miniature drive -----------------------------------------------------------------------
class SleepySteps:
    """Stands in for ModelSteps: each push takes `ms` milliseconds (of a shared 'chip')."""

    def __init__(self, ms: float, chip: threading.Lock | None = None) -> None:
        self.ms, self.chip, self.indexes = ms, chip, []

    def push(self, frame):
        self.indexes.append(frame.index)
        if self.chip is None:
            time.sleep(self.ms / 1000)
        else:
            with self.chip:
                time.sleep(self.ms / 1000)
        return []

    def flush(self):
        return []


def frames(n=10):
    return [Frame(np.zeros((8, 8, 3), np.uint8), i, i) for i in range(n)]


def test_a_fast_loop_takes_every_picture():
    steps = SleepySteps(5)
    result = cc.paced_drive("fast", steps, frames(), seconds=2.0, fps=30.0)
    assert result.pictures == 60
    assert result.thrown == 0 and result.taken == 60
    assert steps.indexes == list(range(60))  # every picture, in order (object turns!)
    assert result.passed()


def test_a_slow_loop_throws_pictures_away_like_the_waiting_line():
    # 50 ms a picture at 30 fps: the loop keeps up with 2 of every 3 -> about 1/3 thrown
    steps = SleepySteps(50)
    result = cc.paced_drive("slow", steps, frames(), seconds=3.0, fps=30.0)
    assert result.taken + result.thrown == result.pictures == 90
    assert 20.0 <= result.thrown_percent <= 45.0
    assert not result.passed()
    assert steps.indexes == sorted(steps.indexes)  # never backwards


def test_the_road_model_squeezing_a_shared_chip_is_caught():
    """One pretend chip, one model at a time. Driver 28 ms a picture at 30 fps = 840 ms of
    every second; B fits. Road 25 ms at 10 a second adds 250 ms -> 1090 ms a second:
    more than the chip has -> C must FAIL (pictures thrown away or the road rate missed)."""
    chip = threading.Lock()

    def road(_crop):
        with chip:
            time.sleep(0.025)

    crops = [np.zeros((640, 640, 3), np.uint8)]
    b = cc.paced_drive("B", SleepySteps(28, chip), frames(), 3.0, 30.0, road, crops, 0.0)
    c = cc.paced_drive("C", SleepySteps(28, chip), frames(), 3.0, 30.0, road, crops, 10.0)
    assert b.thrown_percent <= 2.0
    assert c.road.runs > 0
    assert not c.passed()
    assert c.thrown_percent > b.thrown_percent or c.road.reached < 9.0


def test_a_road_model_with_room_passes_and_reaches_its_rate():
    chip = threading.Lock()

    def road(_crop):
        with chip:
            time.sleep(0.008)

    crops = [np.zeros((640, 640, 3), np.uint8)]
    c = cc.paced_drive("C", SleepySteps(10, chip), frames(), 3.0, 30.0, road, crops, 10.0)
    assert c.thrown == 0
    assert 9.0 <= c.road.reached <= 11.0
    assert len(c.road.ms) == c.road.runs
    assert c.passed()


def test_a_road_model_error_is_reported_and_the_driver_part_goes_on():
    def broken(_crop):
        raise RuntimeError("chip says no")

    crops = [np.zeros((640, 640, 3), np.uint8)]
    result = cc.paced_drive("C", SleepySteps(2), frames(), 1.0, 30.0, broken, crops, 10.0)
    assert result.taken == 30  # the driver pictures were all handled
    assert isinstance(result.road.error, RuntimeError)
    assert not result.passed()
    assert any("ERROR - chip says no" in line for line in cc.drive_lines(result))


def test_verdict_lines():
    ok = cc.DriveResult("C", 600, 600, 0, [20.0], 50.0, cc.RoadRun(10.0, 200, 20.0))
    slow = cc.DriveResult("C", 600, 590, 10, [30.0], 50.0, cc.RoadRun(10.0, 200, 20.0))
    half = cc.DriveResult("D", 600, 600, 0, [25.0], 50.0, cc.RoadRun(5.0, 100, 20.0))
    assert cc.verdict_line(ok, half)[1] == 0 and "FITS at 10" in cc.verdict_line(ok, half)[0]
    assert (
        cc.verdict_line(slow, half)[1] == 1 and "5 a second only" in cc.verdict_line(slow, half)[0]
    )
    bad_d = cc.DriveResult("D", 600, 590, 10, [30.0], 50.0, cc.RoadRun(5.0, 100, 20.0))
    assert "does NOT fit" in cc.verdict_line(slow, bad_d)[0]
    assert slow.thrown_percent == pytest.approx(1.6667, abs=1e-3)
    assert any("thrown away above" in line for line in cc.drive_lines(slow))


# --- the road pictures from a recorded drive -----------------------------------------------
def make_road_drive(root: Path, segments: int = 3, per_segment: int = 15) -> Path:
    folder = root / "drive99_road"
    folder.mkdir(parents=True)
    rows = []
    number = 0
    for seg in range(segments):
        pattern = folder / f"seg_{seg:05d}.mkv"
        command = ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                   f"color=c=gray:s=1280x720:r=15:d={per_segment / 15}", "-c:v", "libx264",
                   "-pix_fmt", "yuv420p", str(pattern)]  # fmt: skip
        subprocess.run(command, check=True)
        for _ in range(per_segment):
            rows.append({"frame": number, "segment": seg, "t": number / 15})
            number += 1
    with (folder / "frames.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["frame", "segment", "t"])
        writer.writeheader()
        writer.writerows(rows)
    return folder


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


@needs_ffmpeg
def test_road_pictures_come_from_the_middle_segment(tmp_path):
    folder = make_road_drive(tmp_path / "recordings")
    assert cc.newest_road_folder(tmp_path / "recordings") == folder
    pictures, segment = cc.road_pictures(folder, None, 10)
    assert segment == 1 and len(pictures) == 10
    assert pictures[0].shape == (720, 1280, 3)
    pictures, segment = cc.road_pictures(folder, 2, 100)  # fewer there than asked: all of them
    assert segment == 2 and len(pictures) == 15
    with pytest.raises(ValueError, match="segment 7 is not in drive99_road"):
        cc.road_pictures(folder, 7, 10)


def test_no_road_video_is_a_clear_error(tmp_path, capsys):
    (tmp_path / "recordings").mkdir()
    code = cc.main(["--recordings", str(tmp_path / "recordings")])
    assert code == 1
    assert "no recorded road video" in capsys.readouterr().err


def test_wrong_options(capsys):
    with pytest.raises(SystemExit) as stop:
        cc.main(["--seconds", "2"])
    assert stop.value.code == 2
    with pytest.raises(SystemExit) as stop:
        cc.main(["--pictures", "5"])
    assert stop.value.code == 2


# --- update 2: the whole loop's budget, test E (road in the spare time) ---------------------
class PretendChip:
    """One model at a time, timed like his Pi (chip_check 2026-11-26): face 17.4 ms a
    picture, the object model 21.0 ms every 2nd picture, the road model 10.6 ms."""

    def __init__(self) -> None:
        self.lock = threading.Lock()

    def use(self, ms: float) -> None:
        with self.lock:
            time.sleep(ms / 1000)


def pretend_steps(chip: PretendChip):
    from types import SimpleNamespace

    from dms.driver_view import DriverView
    from dms.object_lane import ModelSteps

    class Analyzer:
        def analyze(self, image):
            chip.use(17.4)
            return SimpleNamespace(driver=None)

    class Objects:
        calls = 0

        def wants_view(self):
            return False

        def detect(self, image, view=None):
            self.calls += 1
            chip.use(21.0)

    return ModelSteps(Analyzer(), Objects(), DriverView(), 2, True)


def run_pretend(rate: float, spare: bool, seconds: float = 4.0) -> cc.DriveResult:
    chip = PretendChip()
    steps = pretend_steps(chip)
    crops = [np.zeros((640, 640, 3), np.uint8)]
    try:
        return cc.paced_drive(
            "x", steps, frames(), seconds, 30.0, lambda _c: chip.use(10.6), crops, rate,
            spare=spare, rest_ms=cc.REST_MS,
        )  # fmt: skip
    finally:
        steps.close()


def test_the_whole_loop_budget_is_judged():
    r = cc.DriveResult("C", 600, 600, 0, [27.5], 60.0, cc.RoadRun(10.0, 200, 20.0), 4.2)
    assert r.loop_ms == pytest.approx(31.7)
    assert r.budget_share == pytest.approx(31.7 / 33.333, abs=1e-3)  # 95 %: his test C
    assert not r.passed() and "the whole loop above 85% of the budget" in r.problems()
    d = cc.DriveResult("D", 600, 600, 0, [22.3], 60.0, cc.RoadRun(5.0, 100, 20.0), 4.2)
    assert d.passed()  # 80 %: his test D
    assert any("Whole loop       : 22.3 + rest 4.2 = 26.5 ms = 80%" in x for x in cc.drive_lines(d))


def test_in_the_spare_time_the_road_model_stops_cutting_into_the_face_models():
    """His Pi's timings on a pretend chip: C (road whenever due) pushes the loop over 85 %;
    E (road only in the spare time) keeps 10 a second near B's time."""
    b = run_pretend(0.0, False)
    c = run_pretend(10.0, False)
    e = run_pretend(10.0, True)
    assert b.passed() and b.budget_share < 0.80
    assert c.road.reached >= 9.0  # C reaches the rate, but at a cost to the driver loop:
    assert e.passed(), e.problems()
    assert e.road.reached >= 9.0 and e.road.spare
    assert e.models_ms < c.models_ms  # (unloaded: C ~25.5 ms, 89 %; E ~21.2 ms, 76 %)
    assert e.budget_share < c.budget_share
    # the free slices: after every 2nd picture (no object model running), ~10 ms left
    assert 40 <= 100 * len(b.spare_ms) / b.taken <= 60
    assert 7.0 <= cc.percentile(b.spare_ms, 0.5) <= 13.0
    assert any("Spare time       : after" in x for x in cc.drive_lines(b))
    assert any("still running when the next picture came" in x for x in cc.drive_lines(e))
    assert cc.verdict_line(c, c, e)[1] == 0
    assert "IN THE SPARE TIME" in cc.verdict_line(c, c, e)[0]


def test_e_with_no_spare_time_never_starts_the_road_model():
    """A 12 ms rule on his timings (free slices ~10 ms): the road model never gets a turn -
    reported as below the rate, not hidden."""
    chip = PretendChip()
    steps = pretend_steps(chip)
    crops = [np.zeros((640, 640, 3), np.uint8)]
    try:
        e = cc.paced_drive(
            "E", steps, frames(), 3.0, 30.0, lambda _c: chip.use(10.6), crops, 10.0,
            spare=True, spare_ms=12.0,
        )  # fmt: skip
    finally:
        steps.close()
    assert e.road.reached < 5.0
    assert "road model below 9 a second" in e.problems()


def test_the_spare_lane_runs_one_at_a_time():
    done = threading.Event()
    release = threading.Event()

    def slow(_crop):
        release.wait(2)
        done.set()

    run = cc.RoadRun(10.0, spare=True)
    lane = cc.SpareRoadLane(slow, run)
    crop = np.zeros((4, 4, 3), np.uint8)
    try:
        assert lane.start_one(crop, deadline=time.perf_counter() + 10)
        assert lane.busy
        assert not lane.start_one(crop, deadline=time.perf_counter() + 10)  # never queues
        release.set()
        assert done.wait(2)
        for _ in range(100):
            if not lane.busy:
                break
            time.sleep(0.01)
        assert not lane.busy and run.runs == 1 and run.late == 0
    finally:
        lane.close()


def test_simulated_run_end_to_end(capsys):
    code = cc.main(["--simulated", "--seconds", "5", "--pictures", "30"])
    out = capsys.readouterr().out
    assert code == 0
    for text in ("Alone       :", "face (find + landmarks)", "road: yolov8s, 640 crop",
                 "B  driver models only", "C  + road model 10 a second",
                 "D  + road model 5 a second", "E  + road model 10 a second, in the spare time",
                 "Whole loop       :", "Spare time       :",
                 "Verdict     : FITS at 10 a second IN THE SPARE TIME"):  # fmt: skip
        assert text in out
    assert "WARNING" not in out
