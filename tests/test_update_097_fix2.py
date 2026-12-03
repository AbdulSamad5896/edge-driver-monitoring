"""Tests for 0.9.7 fix 2: the road video without the live model (the driver loop keeps its
speed), the model run later on the recording (road_replay), the Camera Module 3 WIDE lens,
and the health file written as it goes (drive 40 was ended by switching the UPS off)."""

import csv
import json
import shutil
import time

import pytest

from dms import driver_monitor, road_recorder, road_replay
from dms.camera import FakeCamera
from dms.road_geometry import (
    CALIBRATION_PATH,
    DistanceSample,
    RoadCalibration,
    fit_samples,
    lens_of,
    load_calibration,
    nominal_focal_px,
)
from dms.road_part import RoadPart, road_camera_settings
from dms.road_recorder import RecorderSettings, RoadRecorder
from dms.system_health import HealthMonitor

HAS_FFMPEG = shutil.which("ffmpeg") is not None


class Usage:
    def __init__(self, free_gb):
        self.total, self.used, self.free = 1e12, 1e12 - free_gb * 1e9, free_gb * 1e9


@pytest.fixture(autouse=True)
def plenty_of_disk(monkeypatch):
    monkeypatch.setattr(road_recorder.shutil, "disk_usage", lambda path: Usage(500))


# --- the wide lens ----------------------------------------------------------------------------


def test_the_wide_lens_is_known_by_its_name():
    assert lens_of("imx708_wide") == "wide"
    assert lens_of("imx708_wide_noir") == "wide"
    assert lens_of("imx708") == "standard"
    assert nominal_focal_px(1280, "wide") == pytest.approx(545.6, abs=0.5)
    assert nominal_focal_px(1280) == pytest.approx(940.5, abs=0.5)


def test_the_lens_sets_the_focal_length_until_the_tape_test_measures_it():
    c = RoadCalibration(camera_height_m=1.28)  # his file: 940 px saved, not fitted
    c.use_lens("wide")
    assert c.focal_px == pytest.approx(545.6, abs=0.5) and "wide lens" in c.describe()
    measured = RoadCalibration(camera_height_m=1.28, focal_px=560.0, fitted=True)
    measured.use_lens("wide")
    assert measured.focal_px == 560.0  # a measured focal length is the truth


def test_a_car_30_m_ahead_is_measured_right_with_the_wide_lens():
    c = RoadCalibration(camera_height_m=1.28)
    c.use_lens("wide")
    f = c.focal_px
    assert c.ground_distance(360 + f * 1.28 / 30) == pytest.approx(30.0)
    assert c.width_distance(f * 1.8 / 30) == pytest.approx(30.0)


def test_the_tape_test_checks_the_wide_lens_against_its_own_focal_length():
    f, h = 550.0, 1.28
    samples = [DistanceSample(d, 400 + f * h / d, f * 1.8 / d, 60) for d in (5, 10, 15, 20, 30)]
    assert fit_samples(samples, h, lens="wide").passed
    assert not fit_samples(samples, h).passed  # judged against the standard lens: wrong


class WideFakeCamera(FakeCamera):
    model_name = "imx708_wide"


def test_the_road_part_takes_the_lens_from_the_camera_and_writes_camera_json(tmp_path):
    recorder = RoadRecorder(tmp_path / "drive5_road", RecorderSettings(min_free_gb=0))
    calibration = RoadCalibration(camera_height_m=1.28)
    part = RoadPart(WideFakeCamera(road_camera_settings()), None, calibration, tmp_path / "drive5",
                    recorder=recorder)  # fmt: skip
    if not HAS_FFMPEG:
        pytest.skip("no ffmpeg")
    assert part.start()
    part.close()
    assert calibration.lens == "wide" and calibration.focal_px == pytest.approx(545.6, abs=0.5)
    info = json.loads((tmp_path / "drive5_road" / "camera.json").read_text())
    assert info["model"] == "imx708_wide" and info["lens"] == "wide" and info["fps"] == 15


# --- the road video without the live model -----------------------------------------------------


def test_without_the_model_the_live_page_still_gets_a_road_picture(tmp_path):
    part = RoadPart(FakeCamera(road_camera_settings()), None, RoadCalibration(), tmp_path / "d")
    part.viewers = 1
    assert part.start()
    part.set_zero(time.monotonic_ns())
    jpeg, number = part.next_jpeg(0, timeout_s=2.0)
    part.close()
    assert jpeg is not None and jpeg[:2] == b"\xff\xd8" and number >= 1
    assert not (tmp_path / "d_road.csv").exists()  # no model, no road log


def monitor(tmp_path, *extra, seconds="8"):
    prefix = tmp_path / "rec" / "drive8"
    code = driver_monitor.main(
        ["--simulated", "--vehicle", "scripted", "--audio", "none", "--seconds", seconds,
         "--prefix", str(prefix), "--road", "on", "--road-min-free-gb", "0", *extra]
    )  # fmt: skip
    return code, prefix


@pytest.mark.skipif(not HAS_FFMPEG, reason="no ffmpeg")
def test_drives_record_only_the_road_video_with_road_detect_off(tmp_path, capsys):
    code, prefix = monitor(tmp_path, "--road-detect", "off")  # 0.9.9 part 2: model on by default
    out = capsys.readouterr().out
    assert code in (0, 1)  # ended normally; 1 = the driver loop's own timing verdict
    assert "model off - only the video (--road-detect off)" in out
    assert "Road result       : PASS - the road camera and its video kept up (own program" in out
    assert "Road model" not in out
    assert list(prefix.with_name("drive8_road").glob("seg_*.mkv"))
    assert (prefix.with_name("drive8_road") / "camera.json").is_file()
    assert not prefix.with_name("drive8_road.csv").exists()


# --- the model run later -----------------------------------------------------------------------


@pytest.mark.skipif(not HAS_FFMPEG, reason="no ffmpeg")
def test_road_replay_runs_the_model_on_the_recorded_video(tmp_path, capsys):
    _, prefix = monitor(tmp_path, "--road-detect", "off", seconds="8")
    capsys.readouterr()
    rec = prefix.parent
    code = road_replay.main(["drive8", "--simulated", "--recordings", str(rec),
                             "--calibration", str(tmp_path / "none.json")])  # fmt: skip
    out = capsys.readouterr().out
    # 0.9.9 part 3: a simulated camera has no model name, so the road program takes the lens
    # from config/road_calibration.json - "wide" on the Pi since road_horizon --save
    lens = load_calibration(CALIBRATION_PATH).lens
    assert code == 0 and f"Lens          : {lens} (camera.json)" in out
    rows = list(csv.DictReader(prefix.with_name("drive8_road.csv").open()))
    frames = list(csv.DictReader((rec / "drive8_road" / "frames.csv").open()))
    seconds = float(frames[-1]["t"]) - float(frames[0]["t"])
    assert len(rows) == pytest.approx(seconds * 10, abs=3)  # 10 model runs a second
    times = {f"{float(f['t']):.3f}" for f in frames}
    assert all(r["t"] in times for r in rows)  # every run is at a real picture's time
    assert prefix.with_name("drive8_road_objects.csv").read_text().count(",car,") == len(rows)


@pytest.mark.skipif(not HAS_FFMPEG, reason="no ffmpeg")
def test_road_replay_keeps_a_live_log_and_skips_a_missing_segment(tmp_path, capsys):
    _, prefix = monitor(tmp_path, "--object-every", "2", seconds="8")  # the live log (spare)
    rec = prefix.parent
    live = prefix.with_name("drive8_road.csv").read_text()
    folder = rec / "drive8_road"
    with (folder / "frames.csv").open("a") as f:  # pretend a 2nd minute whose file is lost
        f.write("999999,7,999.000,1\n")
    capsys.readouterr()
    assert road_replay.main(["drive8", "--simulated", "--lens", "wide",
                             "--recordings", str(rec)]) == 0  # fmt: skip
    out = capsys.readouterr().out
    assert "Lens          : wide (--lens)" in out and "Missing       : 1 pictures" in out
    assert prefix.with_name("drive8_road_live.csv").read_text() == live
    assert "drive8_road.csv -> drive8_road_live.csv" in out


def test_road_replay_without_video_says_so(tmp_path, capsys):
    assert road_replay.main(["drive9", "--simulated", "--recordings", str(tmp_path)]) == 1
    assert "no road video for drive9" in capsys.readouterr().err


# --- the health file survives a power cut ---------------------------------------------------------


def test_health_lines_are_on_disk_before_the_drive_ends(tmp_path):
    path = tmp_path / "d_health.csv"
    h = HealthMonitor(path, every_s=3600, read_throttled=lambda: 0x50000,
                      read_volts=lambda: 5.2, read_temp=lambda: 50.0)  # fmt: skip
    h.start()
    h.sample()
    lines = path.read_text().splitlines()  # read BEFORE close: as after the UPS is switched off
    assert len(lines) == 3 and lines[0].startswith("t,cpu_temp_c") and "0x50000" in lines[1]
    h.close()
    assert len(path.read_text().splitlines()) == 4


def test_the_tape_test_uses_the_wide_lens_of_the_camera(tmp_path, monkeypatch, capsys):
    from dms import road_calibrate

    monkeypatch.setattr(road_calibrate, "open_camera", lambda s, fake=False: WideFakeCamera(s))
    args = ["--calibration", str(tmp_path / "rc.json"), "--picture", str(tmp_path / "c.jpg")]
    assert road_calibrate.main(["--height-cm", "130", *args]) == 0
    road_calibrate.main(["--distance", "10", "--simulated", "--seconds", "1", *args])
    road_calibrate.main(["--distance", "20", "--simulated", "--seconds", "1", *args])
    out = capsys.readouterr().out
    assert "(lens: 546 px)" in out
    saved = json.loads((tmp_path / "rc.json").read_text())
    assert saved["lens"] == "wide"
