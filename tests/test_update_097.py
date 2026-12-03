"""Tests for update 0.9.7: the road camera - which camera, distances, video, health, the
road part's watchdog, the live page, the tape test and the with/without comparison."""

import json
import shutil
import subprocess
import sys
import threading
import time
import types
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import test_hailo_runtime as th

from dms import driver_monitor, road_calibrate, road_recorder, road_report
from dms.camera import CameraError, CameraSettings, FakeCamera, PiCamera, choose_camera
from dms.hailo_runtime import PRIORITY_ROAD, HailoDevice
from dms.object_detection import ObjectDetection, ObjectDetector
from dms.object_labels import COCO_LABELS
from dms.preview import PreviewServer, PreviewSettings
from dms.road_geometry import (
    DistanceSample,
    RoadCalibration,
    fit_samples,
    lead_vehicle,
    load_calibration,
    nominal_focal_px,
    road_objects,
    save_calibration,
)
from dms.road_part import RoadPart, RoadSettings, road_camera_settings, scripted_road_model
from dms.road_recorder import RecorderSettings, RoadRecorder, trim_old_segments
from dms.system_health import (
    HealthMonitor,
    parse_throttled,
    parse_volts,
    process_cpu_seconds,
    throttle_words,
)

ROOT = Path(__file__).resolve().parents[1]
NOIR = {"Model": "imx708_wide_noir", "Num": 0}
ROAD = {"Model": "imx708", "Num": 1}
HAS_FFMPEG = shutil.which("ffmpeg") is not None


# --- which camera --------------------------------------------------------------------------


def test_one_camera_is_the_driver_camera_as_before():
    assert choose_camera([NOIR], "driver") == 0
    assert choose_camera([{"Model": "imx708"}], "driver") == 0  # whatever it is
    assert choose_camera([NOIR], "road") is None


def test_two_cameras_are_told_apart_by_noir_whatever_their_order():
    assert choose_camera([NOIR, ROAD], "driver") == 0
    assert choose_camera([NOIR, ROAD], "road") == 1
    swapped = [{"Model": "imx708", "Num": 0}, {"Model": "imx708_wide_noir", "Num": 1}]
    assert choose_camera(swapped, "driver") == 1
    assert choose_camera(swapped, "road") == 0


def test_two_noir_cameras_or_none_cannot_be_told_apart():
    with pytest.raises(CameraError, match="exactly one NoIR"):
        choose_camera([NOIR, {"Model": "imx708_noir", "Num": 1}], "driver")
    with pytest.raises(CameraError, match="exactly one NoIR"):
        choose_camera([{"Model": "imx708"}, {"Model": "imx708"}], "road")


def test_the_old_index_way_still_works():
    assert choose_camera([NOIR, ROAD], "index", 1) == 1
    assert choose_camera([NOIR], "index", 3) is None


def test_a_wrong_role_is_refused():
    with pytest.raises(ValueError, match="camera_role"):
        CameraSettings(camera_role="rear")
    assert CameraSettings().camera_role == "driver"  # the default: every old program


class TwoCameraPicamera2:
    cameras = [ROAD, NOIR]  # the road camera listed FIRST: the dangerous order
    opened: list = []

    def __init__(self, number):
        self.number = number
        TwoCameraPicamera2.opened.append(number)
        self.config = None

    @staticmethod
    def global_camera_info():
        return TwoCameraPicamera2.cameras

    def create_video_configuration(self, **options):
        return dict(options)

    def configure(self, config):
        self.config = config

    def start(self):
        pass

    def camera_configuration(self):
        return {**self.config, "sensor": {"output_size": (2304, 1296), "bit_depth": 10}}

    def stop(self):
        pass

    def close(self):
        pass


@pytest.fixture
def two_cameras(monkeypatch):
    module = types.ModuleType("picamera2")
    module.Picamera2 = TwoCameraPicamera2
    monkeypatch.setitem(sys.modules, "picamera2", module)
    monkeypatch.setattr(TwoCameraPicamera2, "cameras", [dict(ROAD, Num=0), dict(NOIR, Num=1)])
    monkeypatch.setattr(TwoCameraPicamera2, "opened", [])
    return TwoCameraPicamera2


def test_picamera_opens_the_driver_camera_even_when_it_is_listed_second(two_cameras):
    driver = PiCamera(CameraSettings())
    driver.start()
    assert two_cameras.opened == [1] and driver.camera_number == 1
    assert "imx708_wide_noir" in driver.describe()
    driver.stop()
    road = PiCamera(road_camera_settings())
    road.start()
    assert two_cameras.opened == [1, 0]
    assert road.describe().startswith("imx708,")
    options = road._picam2.config
    assert options["controls"]["LensPosition"] == 0.0  # focus at infinity
    assert options["controls"]["FrameDurationLimits"] == (66667, 66667)  # 15 fps
    road.stop()


def test_road_camera_missing_is_a_clear_error(two_cameras):
    two_cameras.cameras = [NOIR]
    with pytest.raises(CameraError, match="no road camera found"):
        PiCamera(road_camera_settings()).start()


def test_road_camera_present_says_why_not(two_cameras):
    from dms.road_part import road_camera_present

    assert road_camera_present() == (True, "camera 0")
    two_cameras.cameras = [NOIR]
    present, why = road_camera_present()
    assert not present and "none found" in why


# --- the Hailo priority -----------------------------------------------------------------------


def test_the_road_model_gets_a_lower_priority(th_hailo):
    calls = []
    th.FakeConfigured.set_scheduler_priority = lambda self, p: calls.append(p)
    try:
        with HailoDevice() as device:
            model = device.load(th_hailo / "yolov8s.hef", priority=PRIORITY_ROAD)
            plain = device.load(th_hailo / "yolov8s.hef")
    finally:
        del th.FakeConfigured.set_scheduler_priority
    assert calls == [PRIORITY_ROAD] and PRIORITY_ROAD < 16
    assert model.priority_note == f"priority {PRIORITY_ROAD}"
    assert plain.priority_note == "default priority"


def test_an_old_hailort_without_priorities_keeps_the_default(th_hailo):
    with HailoDevice() as device:
        model = device.load(th_hailo / "yolov8s.hef", priority=PRIORITY_ROAD)
    assert "cannot set one" in model.priority_note


@pytest.fixture
def th_hailo(monkeypatch, tmp_path):
    module = types.ModuleType("hailo_platform")
    module.VDevice = th.FakeVDevice
    module.FormatType = types.SimpleNamespace(UINT8="UINT8", FLOAT32="FLOAT32")
    module.HailoSchedulingAlgorithm = types.SimpleNamespace(ROUND_ROBIN="ROUND_ROBIN")
    monkeypatch.setitem(sys.modules, "hailo_platform", module)
    monkeypatch.setattr(th.FakeHailo, "fail_on_open", False)
    monkeypatch.setattr(th.FakeHailo, "fail_on_run", False)
    monkeypatch.setattr(th.FakeHailo, "events", [])
    for name in th.FAKE_MODELS:
        (tmp_path / name).write_bytes(b"not a real hef")
    return tmp_path


# --- distances --------------------------------------------------------------------------------


def calibrated(height=1.30):
    return RoadCalibration(camera_height_m=height)


def test_the_lens_focal_length_in_pixels():
    assert nominal_focal_px(1280) == pytest.approx(940.5, abs=0.5)


def test_ground_distance_from_the_wheels():
    c = calibrated()
    f = c.focal_px
    assert c.ground_distance(360 + f * 1.3 / 20) == pytest.approx(20.0)
    assert c.ground_distance(361) is None  # at the horizon: unknown, not "infinity"
    assert RoadCalibration().ground_distance(600) is None  # no height: no distance


def test_width_distance_and_our_lane():
    c = calibrated()
    f = c.focal_px
    half = f * 0.9 / 15  # a 1.8 m car at 15 m
    bottom = 360 + f * 1.3 / 15
    ahead = (640 - half, bottom - 80, 640 + half, bottom)
    assert c.width_distance(2 * half) == pytest.approx(15.0)
    assert c.in_lane(ahead)
    shift = f * 3.5 / 15  # the next lane: 3.5 m to the left
    beside = (ahead[0] - shift, ahead[1], ahead[2] - shift, ahead[3])
    assert not c.in_lane(beside)


def det(label, box, score=0.8):
    return ObjectDetection(label, None, score, box)


def test_the_lead_vehicle_is_the_nearest_in_our_lane():
    c = calibrated()
    f = c.focal_px

    def car(d, x_m=0.0, label="car"):
        half, bottom, cx = f * 0.9 / d, 360 + f * 1.3 / d, 640 + f * x_m / d
        return det(label, (cx - half, bottom - half, cx + half, bottom))

    objects = road_objects(
        [car(30), car(12, x_m=3.5), car(18, label="truck"), det("cup", (0, 0, 9, 9))], c
    )
    assert [o.label for o in objects] == ["car", "car", "truck"]  # the cup is dropped
    lead = lead_vehicle(objects)
    assert lead.label == "truck" and lead.distance_m == pytest.approx(18.0, rel=0.01)


def tape_samples(height=1.30, horizon=352.0, focal=935.0, noise=(0, 2, -2, 1, -1)):
    out = []
    for d, n in zip((5, 10, 15, 20, 30), noise, strict=True):
        out.append(DistanceSample(d, horizon + focal * height / d + n, focal * 1.8 / d, 60))
    return out


def test_the_tape_test_fits_the_horizon_and_checks_each_distance_honestly():
    fit = fit_samples(tape_samples(), 1.30)
    assert fit.horizon_y == pytest.approx(352.0, abs=1.5)
    assert fit.focal_px == pytest.approx(935.0, rel=0.02)
    assert fit.passed and max(abs(e) for e in fit.errors_pct) < 10
    assert all(w == pytest.approx(1.8, rel=0.03) for w in fit.width_m)


def test_a_wrong_camera_height_fails_the_tape_test():
    fit = fit_samples(tape_samples(), 1.00)  # measured 100 cm, really 130 cm
    assert not fit.passed and "focal length" in fit.reason


def test_a_badly_measured_distance_fails_the_tape_test():
    samples = tape_samples()
    samples[2] = DistanceSample(15, samples[2].bottom_y - 9, samples[2].width_px, 60)
    samples[4] = DistanceSample(30, samples[4].bottom_y + 6, samples[4].width_px, 60)
    fit = fit_samples(samples, 1.30)
    assert not fit.passed and "distance error" in fit.reason


def test_the_tape_test_needs_two_distances():
    with pytest.raises(ValueError, match="at least two"):
        fit_samples(tape_samples()[:1], 1.3)


def test_the_calibration_file_round_trip(tmp_path):
    path = tmp_path / "config" / "road_calibration.json"
    assert load_calibration(path).camera_height_m is None  # no file: defaults
    c = calibrated()
    c.samples = tape_samples()
    save_calibration(c, path)
    back = load_calibration(path)
    assert back.camera_height_m == 1.3 and back.samples == c.samples and back.saved
    path.write_text("{broken")
    with pytest.raises(ValueError, match="damaged"):
        load_calibration(path)


# --- the road video ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_FFMPEG, reason="no ffmpeg")
def test_the_road_video_is_written_in_segments_with_a_frame_list(tmp_path):
    settings = RecorderSettings(width=320, height=180, segment_s=1, min_free_gb=0)
    recorder = RoadRecorder(tmp_path / "drive9_road", settings)
    recorder.start()
    image = np.zeros((180, 320, 3), np.uint8)
    for i in range(40):  # 2.7 s at 15 fps
        image[:, : (i * 8) % 320] = 200
        assert recorder.offer(image.copy(), i / 15, 1000 + i)
        time.sleep(0.01)
    recorder.close()
    assert recorder.written == 40 and recorder.dropped == 0 and recorder.error is None
    segments = recorder.segments()
    assert len(segments) == 3  # 15 + 15 + 10 pictures
    lines = (tmp_path / "drive9_road" / "frames.csv").read_text().splitlines()
    assert lines[0] == "frame,segment,t,timestamp_ns" and len(lines) == 41
    assert lines[16].split(",")[:2] == ["15", "1"]  # picture 15 starts the 2nd segment
    probe = shutil.which("ffprobe")
    if probe:
        out = subprocess.run(
            [probe, "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
             "stream=nb_read_frames,width", "-of", "csv=p=0", str(segments[0])],
            capture_output=True, text=True, check=True,
        )  # fmt: skip
        assert out.stdout.strip() == "320,15"
    assert "40 pictures" in recorder.describe_run()


def test_a_full_queue_drops_pictures_instead_of_waiting(tmp_path):
    recorder = RoadRecorder(tmp_path / "x_road", RecorderSettings(fps=1, queue_s=1))
    image = np.zeros((4, 4, 3), np.uint8)
    assert not recorder.offer(image, 0, 0)  # not started: refused, not counted
    recorder._thread = threading.Thread()  # pretend started, but nobody takes pictures
    assert recorder.offer(image, 0, 0)
    assert not recorder.offer(image, 1, 1)
    assert recorder.dropped == 1 and recorder.drop_percent() == 100.0  # 0 written, 1 dropped


def test_old_road_segments_are_deleted_oldest_first_but_never_this_drives(tmp_path):
    for drive, age in (("drive1", 300), ("drive2", 200), ("drive3", 100)):
        folder = tmp_path / f"{drive}_road"
        folder.mkdir()
        for k in range(2):
            f = folder / f"seg_0000{k}.mkv"
            f.write_bytes(b"x" * 1000)
            stamp = time.time() - age + k
            import os

            os.utime(f, (stamp, stamp))
    deleted = trim_old_segments(tmp_path, 3500 / 1e9, keep=tmp_path / "drive1_road")
    assert deleted == 3  # 6000 bytes -> 3000: drive2's two, then drive3's oldest
    assert len(list((tmp_path / "drive1_road").glob("*.mkv"))) == 2
    assert [f.name for f in (tmp_path / "drive3_road").glob("*.mkv")] == ["seg_00001.mkv"]


# --- the Pi's health --------------------------------------------------------------------------


def test_parsing_vcgencmd():
    assert parse_throttled("throttled=0x50000") == 0x50000
    assert parse_volts("EXT5V_V volt(24)=5.25816000V") == pytest.approx(5.258, abs=1e-3)
    assert parse_throttled(None) is None and parse_volts("") is None
    assert throttle_words(0x50000) == "under-voltage, throttled"
    assert throttle_words(0) == "none"
    assert process_cpu_seconds(1_000_000_000) is None


def health(flags, temps=(55.0,), volts=(5.2,), path=None):
    flags, temps, volts = iter(flags), iter(temps), iter(volts)
    last = {}

    def take(it, key):
        try:
            last[key] = next(it)
        except StopIteration:
            pass
        return last.get(key)

    return HealthMonitor(
        path,
        every_s=3600,
        read_throttled=lambda: take(flags, "f"),
        read_volts=lambda: take(volts, "v"),
        read_temp=lambda: take(temps, "t"),
    )


def test_flags_set_before_the_drive_are_not_blamed_on_it(tmp_path):
    h = health([0x50000, 0x50000, 0x50000], path=tmp_path / "d_health.csv")
    h.start()
    h.close()
    assert h.new_flags() == 0 and h.problems() == []
    assert "new during the drive: none (already at start: under-voltage, throttled)" in h.summary()
    rows = (tmp_path / "d_health.csv").read_text().splitlines()
    assert rows[0].startswith("t,cpu_temp_c,throttled,ext5v_v") and "0x50000" in rows[1]


def test_new_flags_heat_and_low_voltage_are_problems():
    h = health([0x50000, 0x50000, 0x70005], temps=(60, 82), volts=(5.2, 4.7))
    h.start()
    h.close()
    assert throttle_words(h.new_flags()) == "speed capped"  # the NOW bits are not counted
    problems = " | ".join(h.problems())
    assert "speed capped" in problems and "82 C" in problems and "4.70 V" in problems


# --- the road part ----------------------------------------------------------------------------


def make_road(tmp_path, detector=None, record=False, settings=None):
    camera = FakeCamera(road_camera_settings())
    detector = detector or ObjectDetector(scripted_road_model(10.0), COCO_LABELS, 0.3, 40)
    recorder = (
        RoadRecorder(tmp_path / "drive5_road", RecorderSettings(min_free_gb=0)) if record else None
    )
    return RoadPart(camera, detector, calibrated(), tmp_path / "drive5", settings, recorder)


def run_for(road, seconds):
    assert road.start()
    road.set_zero(time.monotonic_ns())
    time.sleep(seconds)
    return road.close()


def test_the_road_part_sees_measures_and_logs(tmp_path):
    road = make_road(tmp_path, record=HAS_FFMPEG)
    notices = run_for(road, 1.6)
    assert notices == [] and road.error is None
    assert road.camera_fps() == pytest.approx(15, abs=1.5)
    assert road.detect_fps() == pytest.approx(10, abs=1.5)
    passed, reason = road.judge()
    assert passed, reason
    status = road.status()
    assert status["on"] is False  # closed now
    assert status["lead"]["label"] == "car" and 12 <= status["lead"]["dist_m"] <= 31
    rows = (tmp_path / "drive5_road.csv").read_text().splitlines()
    assert rows[0].startswith("t,picture,model_ms,vehicles") and len(rows) > 10
    objects = (tmp_path / "drive5_road_objects.csv").read_text()
    assert ",car," in objects and ",person," in objects
    labels = dict(road.report_rows())
    assert labels["Road result"].startswith("PASS")
    if HAS_FFMPEG:
        assert road.recorder.written > 15 and "Road video" in labels


def test_no_road_pictures_before_the_drive_starts(tmp_path):
    road = make_road(tmp_path)
    assert road.start()
    time.sleep(0.4)  # no set_zero yet: the driver loop has not started
    assert road.frames == 0
    road.close()


class BrokenModel:
    name, input_shape = "broken", (640, 640, 3)

    def __init__(self):
        self.calls = 0

    def infer(self, image):
        self.calls += 1
        if self.calls >= 3:
            raise RuntimeError("HAILO_TIMEOUT")
        return scripted_road_model(10).infer(image)


def test_any_road_error_switches_only_the_road_part_off(tmp_path):
    road = make_road(tmp_path, detector=ObjectDetector(BrokenModel(), COCO_LABELS))
    assert road.start()
    road.set_zero(time.monotonic_ns())
    time.sleep(0.8)
    notices = road.notices()
    assert any("ROAD PART OFF" in n and "HAILO_TIMEOUT" in n for n in notices)
    assert road.stopping
    road.close()
    passed, reason = road.judge()
    assert not passed and "stopped" in reason


class FailingCamera(FakeCamera):
    def _open(self):
        raise CameraError("no road camera found (cameras: 0: imx708_wide_noir)")


def test_a_road_camera_that_cannot_start_is_reported_not_raised(tmp_path):
    road = RoadPart(FailingCamera(road_camera_settings()), None, calibrated(), None)
    assert road.start() is False and "no road camera found" in road.error


def test_a_slow_road_model_fails_the_road_gate(tmp_path):
    road = make_road(tmp_path, settings=RoadSettings(detect_fps=3))
    run_for(road, 1.2)
    passed, reason = road.judge()
    assert not passed and "needs 9" in reason


def test_health_problems_fail_the_road_gate(tmp_path):
    road = make_road(tmp_path)
    run_for(road, 1.2)
    passed, reason = road.judge(["CPU reached 83 C (limit 80 C)"])
    assert not passed and "83 C" in reason


# --- the live page ----------------------------------------------------------------------------


def test_the_live_page_shows_the_road(tmp_path):
    road = make_road(tmp_path)
    preview = PreviewServer(PreviewSettings(port=0))
    preview.road = road
    with preview:
        assert road.start()
        road.set_zero(time.monotonic_ns())
        base = f"http://127.0.0.1:{preview.port}"
        page = urllib.request.urlopen(base + "/", timeout=5).read().decode()
        assert 'id="roadimg"' in page and "/road.mjpg" in page
        time.sleep(0.5)
        status = json.loads(urllib.request.urlopen(base + "/status.json", timeout=5).read())
        assert status["road"]["on"] is True and status["road"]["lead"]["label"] == "car"
        with urllib.request.urlopen(base + "/road.mjpg", timeout=5) as stream:
            head = stream.read(400)
        assert b"Content-Type: image/jpeg" in head
        road.close()


# --- the driver monitor with the road part ----------------------------------------------------


def monitor(tmp_path, *extra, seconds="6"):
    prefix = tmp_path / "rec" / "drive7"
    code = driver_monitor.main(
        ["--simulated", "--vehicle", "scripted", "--audio", "none", "--seconds", seconds,
         "--prefix", str(prefix), *extra]
    )  # fmt: skip
    return code, prefix


class Usage:
    def __init__(self, free_gb):
        self.total, self.used, self.free = 1e12, 1e12 - free_gb * 1e9, free_gb * 1e9


@pytest.fixture
def disk_free(monkeypatch):
    """Fix 1: the free space the road video sees - not the real /tmp (on a newer Raspberry Pi
    OS /tmp is a 4 GB RAM disk, below the 20 GB the road video needs)."""

    def set_free(gb):
        monkeypatch.setattr(road_recorder.shutil, "disk_usage", lambda path: Usage(gb))

    set_free(500)
    return set_free


def test_simulated_drive_with_the_road_part(tmp_path, capsys, disk_free):
    # 0.9.9 part 2: the in-process road part is retired - the road model runs in the spare
    # time (object model every 2nd picture, as in a drive) on the road program's pictures
    code, prefix = monitor(tmp_path, "--road", "on", "--object-every", "2",
                           "--road-min-free-gb", "0")  # fmt: skip
    out = capsys.readouterr().out
    assert code in (0, 1)  # ended normally; 1 = the driver loop's own timing verdict
    assert "Road camera ready: FakeCamera" in out
    assert "Road result       : PASS" in out and "Pi health" in out
    assert prefix.with_name("drive7_road.csv").is_file()
    assert prefix.with_name("drive7_health.csv").is_file()
    if HAS_FFMPEG:
        assert list(prefix.with_name("drive7_road").glob("seg_*.mkv"))


def test_too_little_disk_turns_the_video_off_and_says_so(tmp_path, capsys, disk_free):
    # the road program checks the disk itself: ask for more free space than any disk has
    code, prefix = monitor(tmp_path, "--road", "on", "--object-every", "2",
                           "--road-min-free-gb", "99999")  # fmt: skip
    out = capsys.readouterr().out
    assert code in (0, 1)  # the drive itself goes on (1 = its own timing verdict)
    assert "Road video        : OFF - only" in out and "(needs 99999)" in out
    assert "Road result       : FAIL - road video off: only" in out
    assert not list(prefix.with_name("drive7_road").glob("seg_*.mkv"))  # no video
    assert prefix.with_name("drive7_road.csv").is_file()  # the model still ran and logged


def test_simulated_drive_without_the_road_part_has_no_road_files(tmp_path, capsys):
    code, prefix = monitor(tmp_path)  # auto + --simulated = off
    out = capsys.readouterr().out
    assert code in (0, 1) and "Road camera   : off (--simulated" in out
    assert "Road result" not in out
    assert not prefix.with_name("drive7_road.csv").exists()


def test_the_road_part_changes_no_driver_event(tmp_path, capsys, disk_free):
    # 18 s: SMOKING starts at 20.03 s, too close to the end of a 20 s run (timing flake)
    _, off = monitor(tmp_path / "a", "--road", "off", "--object-every", "2", seconds="18")
    _, on = monitor(tmp_path / "b", "--road", "on", "--object-every", "2",
                    "--road-min-free-gb", "0", seconds="18")  # fmt: skip
    capsys.readouterr()

    def events(prefix):
        lines = prefix.with_name("drive7_events.jsonl").read_text().splitlines()
        return [(e["condition"], e["severity"]) for e in map(json.loads, lines)]

    assert events(off) == events(on) and events(off)


def test_road_fps_must_be_sensible(tmp_path):
    with pytest.raises(SystemExit):
        monitor(tmp_path, "--road-fps", "40")


# --- the tape test and the check --------------------------------------------------------------


def calib(tmp_path, *args):
    return road_calibrate.main(
        [*args, "--calibration", str(tmp_path / "rc.json"), "--picture", str(tmp_path / "c.jpg")]
    )


def test_road_check_simulated(tmp_path, capsys):
    assert calib(tmp_path, "--check", "--simulated", "--seconds", "1") == 0
    out = capsys.readouterr().out
    assert "Result        : PASS" in out and (tmp_path / "c.jpg").is_file()


def test_the_tape_test_end_to_end(tmp_path, capsys):
    assert calib(tmp_path, "--distance", "10", "--simulated", "--seconds", "1") == 0
    assert "needs the camera height first" in capsys.readouterr().out
    assert calib(tmp_path, "--height-cm", "130") == 0
    for d in ("5", "15", "30"):
        calib(tmp_path, "--distance", d, "--simulated", "--seconds", "1")
    out = capsys.readouterr().out
    assert "Result        : PASS" in out
    saved = load_calibration(tmp_path / "rc.json")
    assert saved.fitted and saved.horizon_y == pytest.approx(360, abs=2)
    assert len(saved.samples) == 4
    assert calib(tmp_path, "--clear-samples") == 0
    assert load_calibration(tmp_path / "rc.json").samples == []
    assert load_calibration(tmp_path / "rc.json").camera_height_m == 1.3


def test_the_tape_test_refuses_silly_numbers(tmp_path):
    assert calib(tmp_path, "--height-cm", "20") == 2
    assert calib(tmp_path, "--distance", "100", "--simulated") == 2


def test_the_tape_test_never_touches_the_drive_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = tmp_path / "config" / "dms_settings.json"
    settings.parent.mkdir()
    settings.write_text('{"mine": 1}')
    assert road_calibrate.main(["--height-cm", "125"]) == 0
    assert settings.read_text() == '{"mine": 1}'
    assert json.loads((tmp_path / "config" / "road_calibration.json").read_text())[
        "camera_height_m"
    ] == pytest.approx(1.25)


# --- with and without the road part -----------------------------------------------------------


REPORT = """Camera started: x
Frames            : {received} received, {dropped} dropped ({pct} %)
Face pipeline     : mean 18.0 ms, max 41.2 ms
Object detection  : mean 21.6 ms, max 42.0 ms, on 19242 of 38483 frames
Work per frame    : mean {work} ms, max 128.1 ms  (budget 33.3 ms)
{road}Pi health         : CPU max 60.0 C
"""


def write_log(folder, name, pct, work, road=""):
    received = 9000
    dropped = round(received * pct / (100 - pct))
    text = REPORT.format(received=received, dropped=dropped, pct=pct, work=work, road=road)
    (folder / f"{name}.txt").write_text(text)


def test_the_comparison_passes_when_the_driver_loop_is_unchanged(tmp_path, capsys):
    write_log(tmp_path, "b1", 1.3, 31.0)
    write_log(tmp_path, "b2", 1.6, 31.9, "Road result       : PASS - kept up\n")
    assert road_report.main(["b1", "b2", "--logs", str(tmp_path)]) == 0
    assert "Result: PASS" in capsys.readouterr().out


def test_the_comparison_fails_when_the_driver_loop_suffers(tmp_path, capsys):
    write_log(tmp_path, "b1", 1.3, 31.0)
    write_log(tmp_path, "b2", 2.5, 33.0, "Road result       : PASS - kept up\n")
    assert road_report.main(["b1", "b2", "--logs", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "1.2 points more" in out and "2.0 ms more" in out


def test_the_comparison_needs_the_road_off_then_on(tmp_path, capsys):
    write_log(tmp_path, "b1", 1.3, 31.0, "Road result       : PASS - kept up\n")
    write_log(tmp_path, "b2", 1.3, 31.0)
    assert road_report.main(["b1", "b2", "--logs", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "--road off" in out and "no road part" in out


# --- the scripts ------------------------------------------------------------------------------


def project_copy(tmp_path):
    project = tmp_path / "driver-monitoring-system"
    (project / "scripts").mkdir(parents=True)
    for name in ("pack_send.sh", "pack_road.sh"):
        shutil.copy(ROOT / "scripts" / name, project / "scripts" / name)
    (project / "config").mkdir()
    (project / "config" / "dms_settings.json").write_text("{}")
    (project / "logs").mkdir()
    (project / "logs" / "drive40.txt").write_text("log")
    rec = project / "recordings"
    (rec / "drive40_road").mkdir(parents=True)
    (rec / "drive40_road" / "seg_00000.mkv").write_bytes(b"v" * 100)
    (rec / "drive40_road" / "frames.csv").write_text("frame")
    (rec / "drive40_signals.csv").write_text("t")
    (rec / "drive40_road.csv").write_text("t")
    return project


def test_pack_send_leaves_the_road_video_out_and_pack_road_takes_it(tmp_path):
    project = project_copy(tmp_path)
    env = {"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"}
    subprocess.run(["bash", "scripts/pack_send.sh", "s1", "drive40"], cwd=project, env=env,
                   check=True, capture_output=True)  # fmt: skip
    names = subprocess.run(["tar", "-tzf", str(tmp_path / "s1.tar.gz")], capture_output=True,
                           text=True, check=True).stdout  # fmt: skip
    assert "recordings/drive40_road/frames.csv" in names and "seg_00000.mkv" not in names
    subprocess.run(["bash", "scripts/pack_road.sh", "r1", "drive40"], cwd=project, env=env,
                   check=True, capture_output=True)  # fmt: skip
    names = subprocess.run(["tar", "-tf", str(tmp_path / "r1.tar")], capture_output=True,
                           text=True, check=True).stdout  # fmt: skip
    assert "recordings/drive40_road/seg_00000.mkv" in names
    assert "recordings/drive40_signals.csv" in names and "config/dms_settings.json" in names


def test_pack_road_without_road_video_says_so(tmp_path):
    project = project_copy(tmp_path)
    run = subprocess.run(["bash", "scripts/pack_road.sh", "r2", "drive41"], cwd=project,
                         env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"},
                         capture_output=True, text=True)  # fmt: skip
    assert run.returncode == 1 and "no road video for drive41" in run.stderr


# --- an upside-down road camera ---------------------------------------------------------------


def test_a_camera_mounted_upside_down_is_turned_by_libcamera(two_cameras, monkeypatch):
    from dms.camera import build_picamera2_options

    assert "transform" not in build_picamera2_options(CameraSettings())
    made = []
    libcamera = types.ModuleType("libcamera")
    libcamera.Transform = lambda **kw: made.append(kw) or ("T", kw)
    monkeypatch.setitem(sys.modules, "libcamera", libcamera)
    road = PiCamera(road_camera_settings(rotate_180=True))
    road.start()
    assert made == [{"hflip": 1, "vflip": 1}]
    assert road._picam2.config["transform"] == ("T", {"hflip": 1, "vflip": 1})
    assert road.describe().endswith("turned 180 degrees")
    road.stop()


def test_rotate_is_saved_and_clears_an_old_tape_test(tmp_path, capsys):
    calib(tmp_path, "--height-cm", "130")
    for d in ("5", "15"):
        calib(tmp_path, "--distance", d, "--simulated", "--seconds", "1")
    assert load_calibration(tmp_path / "rc.json").fitted
    assert calib(tmp_path, "--rotate", "180") == 0
    saved = load_calibration(tmp_path / "rc.json")
    assert saved.rotate_180 and saved.samples == [] and not saved.fitted
    assert saved.camera_height_m == 1.3
    assert "measure the distances again" in capsys.readouterr().out
