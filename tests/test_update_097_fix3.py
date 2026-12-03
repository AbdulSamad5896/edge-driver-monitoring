"""Tests for 0.9.7 fix 3: the road camera in its own program (the driver loop as with
--road off), and attention sharing counted only while the car moves (drive 41: a stop
with the head turned left filled the 30 s window; the alarm came 2 s after driving off)."""

import json
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest

from dms import driver_monitor, road_record
from dms.distraction import AttentionSettings, AttentionTracker
from dms.head_pose import HeadPose
from dms.road_process import RoadProcess

FPS = 30
HAS_FFMPEG = shutil.which("ffmpeg") is not None


# --- attention sharing only on the move ------------------------------------------------------


def pose(yaw=0.0, pitch=0.0):
    return HeadPose(yaw, pitch, 0.0, 65.0, 0.5, np.zeros(3), np.zeros(3))


class Drive:
    def __init__(self, settings=None):
        self.tracker = AttentionTracker(settings)
        self.t = 0.0
        self.states = []

    def hold(self, seconds, head, kmh):
        for _ in range(round(seconds * FPS)):
            self.states.append(self.tracker.update(self.t, head, speed_kmh=kmh))
            self.t += 1 / FPS
        return self.states[-1]


def test_drive_41_a_stop_with_the_head_turned_no_longer_fills_the_window():
    drive = Drive()
    drive.hold(20, pose(), 40)  # driving, looking ahead: the neutral pose is learned
    parked = drive.hold(35, pose(yaw=-55), 0)  # parked at a stop, head turned left
    assert parked.looking_away  # still SEEN as looking away (DISTRACTED is gated elsewhere)
    assert parked.away_in_window_s == 0.0  # ... but not counted for attention sharing
    moving = drive.hold(5, pose(), 22)  # off again, looking ahead
    assert moving.away_in_window_s < 1.0  # no ATTENTION_SHARING (10 s needed)


def test_the_old_way_would_have_counted_it():
    old = AttentionSettings(sharing_min_speed_kmh=0.0)  # every speed counts, as before
    drive = Drive(old)
    drive.hold(20, pose(), 40)
    drive.hold(35, pose(yaw=-55), 0)
    assert drive.hold(2, pose(), 22).away_in_window_s >= 10.0  # the drive-41 false alarm


def test_glances_while_driving_still_add_up():
    drive = Drive()
    drive.hold(20, pose(), 40)
    for _ in range(5):  # five 2.2 s glances down at 40 km/h - none a long distraction
        drive.hold(2.2, pose(pitch=38), 40)
        drive.hold(2.5, pose(), 40)
    assert drive.states[-1].away_in_window_s >= 10.0


def test_unknown_speed_counts_as_before():
    drive = Drive()
    drive.hold(20, pose(), None)
    for _ in range(5):
        drive.hold(2.2, pose(pitch=38), None)
        drive.hold(2.5, pose(), None)
    assert drive.states[-1].away_in_window_s >= 10.0


def test_slow_crawling_below_10_kmh_does_not_count():
    drive = Drive()
    drive.hold(20, pose(), 40)
    assert drive.hold(15, pose(yaw=-55), 6).away_in_window_s == 0.0  # parking, 6 km/h
    assert drive.hold(2, pose(yaw=-55), 12).away_in_window_s > 1.5  # 12 km/h counts


def test_turned_out_of_view_while_parked_does_not_count():
    drive = Drive()
    drive.hold(20, pose(), 40)
    drive.hold(1, pose(yaw=-60), 0)
    state = drive.hold(3, None, 0)  # the face turned out of the picture, parked
    assert state.away_in_window_s == 0.0


def test_his_settings_file_gets_the_new_default(tmp_path):
    assert AttentionSettings().sharing_min_speed_kmh == 10.0


# --- the road camera's own program ------------------------------------------------------------


@pytest.mark.skipif(not HAS_FFMPEG, reason="no ffmpeg")
def test_road_record_by_hand_records_and_shares_its_picture(tmp_path):
    live = tmp_path / "live"
    code = road_record.main(
        ["--prefix", str(tmp_path / "rec" / "t1"), "--simulated", "--seconds", "2",
         "--live-dir", str(live), "--min-free-gb", "0", "--nice", "0"]
    )  # fmt: skip
    assert code == 0
    folder = tmp_path / "rec" / "t1_road"
    assert list(folder.glob("seg_*.mkv")) and (folder / "camera.json").is_file()
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["frames"] >= 25 and summary["error"] is None
    assert summary["camera_fps"] == pytest.approx(15, abs=1)
    assert (live / "road.jpg").read_bytes()[:2] == b"\xff\xd8"
    assert json.loads((live / "status.json").read_text())["frames"] == summary["frames"]


@pytest.mark.skipif(not HAS_FFMPEG, reason="no ffmpeg")
def test_the_road_program_waits_for_time_zero_and_stops_on_request(tmp_path):
    road = RoadProcess(tmp_path / "rec" / "d2", simulated=True, live_dir=tmp_path / "live",
                       min_free_gb=0)  # fmt: skip
    assert road.start()
    assert road.wait_ready(), road.error
    time.sleep(0.6)
    assert road.status().get("frames", 0) == 0  # no time zero yet: nothing recorded
    zero = time.monotonic_ns()
    road.set_zero(zero)
    time.sleep(1.6)
    jpeg, stamp = road.next_jpeg(0, timeout_s=2)
    assert jpeg is not None and jpeg[:2] == b"\xff\xd8" and stamp
    assert road.status()["on"] is True and road.ffmpeg_pid()
    road.close()
    assert road.stopping
    rows = dict(road.report_rows())
    assert rows["Road result"].startswith("PASS"), rows
    frames = (tmp_path / "rec" / "d2_road" / "frames.csv").read_text().splitlines()
    first_t = float(frames[1].split(",")[2])
    assert -0.1 <= first_t <= 0.3  # drive time starts at the driver's zero


def test_a_road_program_that_fails_is_reported_not_raised(tmp_path):
    road = RoadProcess(tmp_path / "rec" / "d3", live_dir=tmp_path / "live")
    road.command = [sys.executable, "-c", "print('ERROR: road camera: no road camera found')"]
    assert road.start()  # returns at once - the driver monitor never waits
    assert road.wait_ready() is False
    assert road.error == "road camera: no road camera found"
    assert "ROAD CAMERA OFF - road camera: no road camera found" in road.notices()
    passed, reason = road.judge()
    assert not passed and "no road camera found" in reason


def test_a_road_program_that_never_gets_ready_times_out(tmp_path, monkeypatch):
    from dms import road_process

    monkeypatch.setattr(road_process, "READY_TIMEOUT_S", 0.5)
    road = RoadProcess(tmp_path / "rec" / "d4", live_dir=tmp_path / "live")
    road.command = [sys.executable, "-c", "import time; time.sleep(30)"]
    started = time.monotonic()
    assert road.start()
    assert road.wait_ready() is False and "did not start in 0.5 s" in road.error
    deadline = time.monotonic() + 8
    while road._process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.1)
    assert road._process.poll() is not None  # the hanging program was stopped
    assert time.monotonic() - started < 10


def monitor(tmp_path, *extra, seconds="8"):
    prefix = tmp_path / "rec" / "drive9"
    code = driver_monitor.main(
        ["--simulated", "--vehicle", "scripted", "--audio", "none", "--seconds", seconds,
         "--prefix", str(prefix), "--road-min-free-gb", "0", *extra]
    )  # fmt: skip
    return code, prefix


@pytest.mark.skipif(not HAS_FFMPEG, reason="no ffmpeg")
def test_the_driver_monitor_runs_the_road_camera_as_its_own_program(tmp_path, capsys):
    code, prefix = monitor(tmp_path, "--road", "on", "--road-detect", "off")
    out = capsys.readouterr().out
    assert code in (0, 1)
    assert "starting in its own program (dms.road_record)" in out
    assert "Road camera ready: FakeCamera" in out
    assert "Road result       : PASS - the road camera and its video kept up (own program" in out
    assert "Road program      :" in out
    folder = prefix.with_name("drive9_road")
    assert list(folder.glob("seg_*.mkv")) and (folder / "summary.json").is_file()
    children = subprocess.run(["pgrep", "-f", f"dms.road_record --prefix {prefix}"],
                              capture_output=True, text=True).stdout  # fmt: skip
    assert children.strip() == ""  # the road program has ended with the drive


def test_the_road_program_changes_no_driver_event(tmp_path, capsys):
    # 18 s, not 20: SMOKING starts at 20.03 s of the script - at the very end of a 20 s run
    # it was in or out by a few milliseconds (0.9.9 part 2: a timing flake, not an event)
    _, off = monitor(tmp_path / "a", "--road", "off", seconds="18")
    _, on = monitor(tmp_path / "b", "--road", "on", "--road-detect", "off", seconds="18")
    capsys.readouterr()

    def events(prefix):
        lines = prefix.with_name("drive9_events.jsonl").read_text().splitlines()
        return [(e["condition"], e["severity"]) for e in map(json.loads, lines)]

    assert events(off) == events(on) and events(off)
