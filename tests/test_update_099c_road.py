"""Tests for 0.9.9 part 2: the road model live in the spare time (option a), the road
picture handed over in shared memory, the road events' own numbers, and their clips."""

import csv
import json
import shutil
import subprocess
import time
from datetime import UTC

import numpy as np
import pytest

from dms import chip_check, clips, driver_monitor, following_replay, road_record
from dms.camera import CameraSettings, FakeCamera
from dms.clips import CLIP_NAME, ClipEvent, ClipRecorder, ClipTrigger, find_encoder
from dms.following_distance import FollowingEvent
from dms.frame_queue import ReadAheadSource
from dms.harsh_driving import HARSH_BRAKE, HarshEvent
from dms.object_detection import ObjectDetection, ObjectDetector
from dms.object_labels import COCO_LABELS, kind_of
from dms.road_clips import ClipJob, RoadClipError, concat_list, cut, plan_pieces, ready
from dms.road_events import RoadEventBook
from dms.road_geometry import RoadCalibration
from dms.road_lane import LiveRoad, SpareLane, SpareSettings, scripted_crop_road_model, to_picture
from dms.road_process import RoadProcess
from dms.road_recorder import RecorderSettings, RoadRecorder
from dms.road_share import CROP, CropInfo, CropShare, crop_origin

HAS_FFMPEG = shutil.which("ffmpeg") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="no ffmpeg")


def picture(seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)


@pytest.fixture
def share():
    s = CropShare.create()
    yield s
    s.close()


# --- the shared memory ------------------------------------------------------------------------


def test_the_crop_is_where_chip_check_measured_it():
    for center, horizon in ((640, 360), (667, 453), (0, 0), (1280, 720), (500.4, 200.6)):
        x0, y0 = crop_origin(1280, 720, center, horizon)
        p = picture()
        assert np.array_equal(p[y0 : y0 + CROP, x0 : x0 + CROP],
                              chip_check.centre_crop(p, center, horizon))  # fmt: skip
    assert crop_origin(1280, 720, 640, 360) == (320, 40)
    with pytest.raises(ValueError):
        crop_origin(320, 240, 160, 120)


def test_the_road_program_writes_the_driver_monitor_reads_the_same_pixels(share):
    reader = CropShare.attach(share.name)
    assert reader.newest() is None and reader.read() is None
    p = picture(1)
    share.set_lens("wide")
    share.write(p, 7, 123_456_789, 320, 80)
    info = reader.newest()
    assert info == CropInfo(7, 123_456_789, 320, 80, 1280, 720)
    got = reader.read()
    assert got is not None and got.info == info
    assert np.array_equal(got.image, p[80:720, 320:960]) and reader.lens == "wide"
    share.write(picture(2), 8, 2, 320, 80)  # the other slot: the newest moves on
    assert reader.read().info.number == 8 and reader.newest().number == 8
    got.image[:] = 0  # a private copy: the shared picture is untouched
    assert reader.read().image.any()
    reader.close()


def test_a_picture_being_written_is_never_read_half(share):
    share.write(picture(1), 1, 1, 320, 40)
    share.write(picture(2), 2, 2, 320, 40)
    reader = CropShare.attach(share.name)
    buf = share._memory.buf
    from dms.road_share import _HEAD, _SLOT

    newest = _HEAD.unpack_from(buf, 0)[2]
    where = _HEAD.size + newest * _SLOT.size
    values = list(_SLOT.unpack_from(buf, where))
    _SLOT.pack_into(buf, where, values[0] + 1, *values[1:])  # "being written" (odd)
    got = reader.read()
    assert got is not None and got.info.number == 1  # the older whole picture instead
    assert reader.newest() is None  # being written: no facts either
    reader.close()


def test_the_owner_removes_the_memory_and_a_stranger_is_refused():
    s = CropShare.create()
    name = s.name
    s.close()
    with pytest.raises(FileNotFoundError):
        CropShare.attach(name)
    from multiprocessing import shared_memory

    other = shared_memory.SharedMemory(create=True, size=4096)
    try:
        with pytest.raises(ValueError):
            CropShare.attach(other.name)
    finally:
        other.close()
        other.unlink()


@needs_ffmpeg
def test_road_record_shares_its_picture(tmp_path, share):
    code = road_record.main(
        ["--prefix", str(tmp_path / "rec" / "t1"), "--simulated", "--seconds", "1.5",
         "--live-dir", str(tmp_path / "live"), "--min-free-gb", "0", "--nice", "0",
         "--share", share.name, "--calibration", str(tmp_path / "none.json")]
    )  # fmt: skip
    assert code == 0
    info = share.newest()
    assert info is not None and info.number >= 15 and (info.x0, info.y0) == (320, 40)
    summary = json.loads((tmp_path / "rec" / "t1_road" / "summary.json").read_text())
    assert summary["model_picture"]["written"] == info.number
    assert summary["model_picture"]["crop_origin"] == [320, 40]


def test_road_record_without_the_memory_still_records(tmp_path, capsys):
    code = road_record.main(
        ["--prefix", str(tmp_path / "rec" / "t2"), "--simulated", "--seconds", "1",
         "--live-dir", str(tmp_path / "live"), "--min-free-gb", "0", "--nice", "0",
         "--video", "off", "--share", "dms_road_not_there"]
    )  # fmt: skip
    assert code == 0
    assert "road model picture off" in capsys.readouterr().out


# --- the waiting line knows when the next picture is due ---------------------------------------


def test_the_waiting_line_says_when_the_last_picture_came_and_how_many_wait():
    line = ReadAheadSource(FakeCamera(CameraSettings(fps=30)), depth=4)
    with line:
        line.read()
        assert line.last_arrival > 0
        time.sleep(0.12)
        assert line.waiting >= 2  # 30 a second, nobody read them
        assert abs(time.perf_counter() - line.last_arrival) < 0.1


# --- from the crop back to the picture -------------------------------------------------------


def det(label, box, score=0.8):
    return ObjectDetection(label, kind_of(label), score, box)


def test_crop_boxes_go_back_to_the_whole_picture_and_the_bonnet_is_dropped():
    info = CropInfo(1, 0, 320, 40, 1280, 720)
    out = to_picture(
        [det("car", (300, 400, 340, 430)),       # a car ahead
         det("car", (0, 590, 640, 640)),         # our bonnet, cut by the crop's bottom
         det("person", (0, 590, 640, 640)),      # not a vehicle: kept
         det("truck", (100, 500, 300, 600))],    # a truck, not at the bottom: kept
        info,
    )  # fmt: skip
    assert [d.label for d in out] == ["car", "person", "truck"]
    assert out[0].box == (620, 440, 660, 470)


# --- the road model's own thread --------------------------------------------------------------


class SlowDetector:
    def __init__(self, seconds=0.05, boxes=()):
        self.seconds, self.boxes, self.calls = seconds, list(boxes), 0

    def detect(self, image):
        self.calls += 1
        time.sleep(self.seconds)

        class R:
            detections = self.boxes
            timings_ms = {"model": 10.0, "total": 12.0}

        return R()


def test_the_spare_lane_never_queues_and_hands_back_full_picture_boxes(share):
    share.write(picture(), 1, 5, 320, 40)
    lane = SpareLane(share, SlowDetector(0.05, [det("car", (300, 400, 340, 430))]))
    assert lane.start(time.perf_counter() + 0.033)
    assert lane.busy and not lane.start(0.0)  # a run is going: refused, not queued
    time.sleep(0.15)
    looks = lane.take()
    assert len(looks) == 1 and looks[0].detections[0].box == (620, 440, 660, 470)
    assert lane.late == 1 and not lane.busy
    lane.close()


def test_an_error_in_the_road_model_switches_only_the_road_model_off(share):
    class Broken:
        def detect(self, image):
            raise RuntimeError("chip said no")

    share.write(picture(), 1, 5, 320, 40)
    live = LiveRoad(share, Broken(), RoadCalibration(camera_height_m=1.28), None)
    live.set_zero(0)
    assert live.after_models(1.0, 1.03, False, 0, 5)
    time.sleep(0.1)
    assert not live.after_models(1.2, 1.23, False, 0, 5)
    assert "chip said no" in live.error and "road model stopped" in live.problems()[0]
    live.close()


# --- when to run it (option a, chip_check E's rule) -----------------------------------------


def test_the_spare_time_rule(share):
    live = LiveRoad(share, SlowDetector(0.0), RoadCalibration(camera_height_m=1.28), None)
    live.set_zero(0)
    ns = 1_000_000_000
    now = 10.0
    assert not live.after_models(now, now + 0.03, False, 0, ns)  # no road picture yet
    share.write(picture(), 1, ns, 320, 40)
    assert not live.after_models(now, now + 0.03, True, 0, ns)  # the object model is busy
    assert not live.after_models(now, now + 0.03, False, 1, ns)  # a driver picture waits
    assert not live.after_models(now, now + 0.003, False, 0, ns)  # 3 ms left: no time
    assert not live.after_models(now, now + 0.03, False, 0, ns + 400_000_000)  # road too old
    assert live.after_models(now, now + 0.03, False, 0, ns)  # free, 30 ms, new: GO
    time.sleep(0.05)
    assert not live.after_models(now + 0.067, now + 0.1, False, 0, ns)  # 0.1 s not over
    share.write(picture(), 2, ns, 320, 40)
    assert live.after_models(now + 0.1, now + 0.13, False, 0, ns)  # due again
    time.sleep(0.05)
    assert not live.after_models(now + 0.25, now + 0.28, False, 0, ns)  # no NEWER picture
    st = live.stats
    assert (st.started, st.no_time, st.too_soon, st.no_new_picture) == (2, 1, 1, 3)
    assert st.free == 7 and st.pictures == 9
    live.close()


def test_runs_do_not_drift_when_a_free_picture_comes_late(share):
    """chip_check E's due times: 10 a second when every 2nd picture is free (15 a second)."""
    live = LiveRoad(share, SlowDetector(0.0), RoadCalibration(camera_height_m=1.28), None)
    live.set_zero(0)
    started = 0
    pictures = [picture(i) for i in range(3)]
    for k in range(150):  # 5 s of 30 pictures a second, every 2nd one free
        now = k / 30
        share.write(pictures[k % 3], k + 1, 0, 320, 40)
        if live.after_models(now, now + 0.03, k % 2 == 1, 0, 0):
            started += 1
        live.lane.take()
        time.sleep(0.01)
    assert 47 <= started <= 51  # ~10 a second, not 7.5
    live.close()


def test_spare_settings_are_checked():
    with pytest.raises(ValueError):
        SpareSettings(min_left_ms=-1)
    with pytest.raises(ValueError):
        SpareSettings(max_rate=40)


# --- what it does with the boxes: the same as following_replay -----------------------------


def car_at(distance_m, calibration):
    """A car straight ahead at this distance, in full-picture pixels."""
    f, h = calibration.focal_px, calibration.camera_height_m
    bottom = calibration.horizon_y + f * h / distance_m
    half = f * 0.9 / distance_m
    return (640 - half, bottom - 1.3 * half, 640 + half, bottom)


def test_a_car_too_close_for_15_s_is_a_following_event_with_files_following_replay_reads(
    share, tmp_path
):
    calibration = RoadCalibration(camera_height_m=1.28, horizon_y=360.0, fitted=True)
    calibration.use_lens("wide")
    x0, y0 = 320, 40

    class Scripted:
        def detect(self, image):
            class R:
                detections = [det("car", tuple(v - o for v, o in zip(
                    car_at(20.0, calibration), (x0, y0, x0, y0), strict=True)))]  # fmt: skip
                timings_ms = {"model": 10.0}

            return R()

    prefix = tmp_path / "rec" / "drive5"
    live = LiveRoad(share, Scripted(), calibration, prefix)
    share.set_lens("wide")
    live.set_zero(0)
    lines = []
    pictures = [picture(0), picture(1)]
    for k in range(200):  # 20 s at 10 a second, 90 km/h: 20 m = 0.8 s gap
        share.write(pictures[k % 2], k + 1, int(k * 1e8), x0, y0)
        now = k * 0.1001
        assert live.after_models(now, now + 0.03, False, 0, int(k * 1e8))
        deadline = time.monotonic() + 2
        while live.lane.busy and time.monotonic() < deadline:
            time.sleep(0.001)
        lines += live.take(90.0)
    events = live.new_events()
    assert len(events) == 1 and live.new_events() == []
    assert any("FOLLOWING_DISTANCE started" in x for x in lines)
    status = live.status()  # step 5: what the phone's live page shows
    assert status["lead"]["label"] == "car" and status["lead"]["dist_m"] == 20
    assert status["model_fps"] == pytest.approx(10.0, abs=0.3) and status["model_ms"] > 0
    lines += live.finish(20.0)
    live.close()
    assert events[0].min_distance_m == pytest.approx(20.0, rel=0.02)
    rows = dict(live.report_rows())
    assert rows["Car ahead"].startswith("in 200 of 200 road runs (100 %)")
    assert "1 event" in rows["Following"]
    # the logs: the road tools read them as they read road_replay's
    road_rows = list(csv.DictReader(prefix.with_name("drive5_road.csv").open()))
    assert len(road_rows) == 200 and road_rows[5]["lead"] == "car"
    assert float(road_rows[5]["lead_dist_m"]) == pytest.approx(20.0, rel=0.02)
    with prefix.with_name("drive5_signals.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "speed_kmh", "vehicle"])
        for k in range(210):
            w.writerow([f"{k * 0.1:.3f}", "90", "LIVE"])
    calibration_file = tmp_path / "cal.json"
    calibration_file.write_text(json.dumps(calibration.to_json()))
    assert following_replay.main(["drive5", "--folder", str(prefix.parent), "--calibration",
                                  str(calibration_file), "--lens", "wide"]) == 0  # fmt: skip


def test_without_a_measured_horizon_it_is_measured_from_the_traffic(share):
    calibration = RoadCalibration(camera_height_m=1.28, horizon_y=360.0)
    calibration.use_lens("wide")
    truth = RoadCalibration(camera_height_m=1.28, horizon_y=450.0)
    truth.use_lens("wide")

    class Traffic:
        k = 0

        def detect(self, image):
            Traffic.k += 1
            d = 15 + Traffic.k % 30

            class R:
                detections = [det("car", tuple(v - o for v, o in zip(
                    car_at(d, truth), (320, 40, 320, 40), strict=True)))]  # fmt: skip
                timings_ms = {"model": 10.0}

            return R()

    live = LiveRoad(share, Traffic(), calibration, None)
    live.set_zero(0)
    image = picture(0)
    for k in range(120):
        share.write(image, k + 1, int(k * 1e8), 320, 40)
        live.after_models(k * 0.1001, k * 0.1001 + 0.03, False, 0, int(k * 1e8))
        while live.lane.busy:
            time.sleep(0.001)
        live.take(80.0)
    assert calibration.horizon_y == pytest.approx(450.0, abs=3)
    assert "measured from the traffic" in live.horizon_note
    live.close()


def test_the_scripted_crop_model_puts_the_car_inside_the_crop():
    detector = ObjectDetector(scripted_crop_road_model(10.0), COCO_LABELS, 0.3, 40)
    result = detector.detect(np.zeros((CROP, CROP, 3), np.uint8))
    car = next(d for d in result.detections if d.label == "car")
    full = to_picture([car], CropInfo(1, 0, 320, 40, 1280, 720))[0]
    assert 600 < (full.box[0] + full.box[2]) / 2 < 680  # straight ahead again


# --- the road events' own numbers -------------------------------------------------------------


def test_road_events_are_numbered_r1_r2_in_the_order_they_start(tmp_path):
    from datetime import datetime

    book = RoadEventBook()
    harsh = HarshEvent(1, HARSH_BRAKE, 10.0, 11.0, 0.4, 60, 20, 10.5)
    follow = FollowingEvent(1, 30.0, 50.0, 0.7, [0.7, 0.8], [90.0], 17.0)
    harsh2 = HarshEvent(2, HARSH_BRAKE, 80.0, 81.0, 0.5, 70, 10, 80.2)
    assert [book.add(e) for e in (harsh, follow, harsh2)] == [1, 2, 3]
    path = tmp_path / "drive5_road_events.jsonl"
    start = datetime(2026, 11, 27, 8, 0, tzinfo=UTC)
    book.write(path, start)
    records = [json.loads(x) for x in path.read_text().splitlines()]
    assert [r["number"] for r in records] == [1, 2, 3]
    assert [r["condition"] for r in records] == [HARSH_BRAKE, "FOLLOWING_DISTANCE", HARSH_BRAKE]
    assert records[1]["start_time"].startswith("2026-11-27T08:00:30")
    harsh_records = [records[0], records[2]]  # 0.9.9 part 4: following sounds now
    assert all(r["severity"] == "info" and r["alerts"] == [] for r in harsh_records)
    assert records[1]["severity"] == "warning" and records[1]["alerts"] == ["sound"]
    assert "FOLLOWING_DISTANCE 1" in book.summary() and "R1-R3" in book.summary()


# --- clips ---------------------------------------------------------------------------------------


def test_clip_names_old_and_new():
    for name in ("0412.3_PHONE_USE_e7.mp4", "0412.3_PHONE_USE_e7.json",
                 "0056.4_HARSH_BRAKE_r1.mp4", "0056.4_HARSH_BRAKE_r1_road.mp4",
                 "0056.4_FOLLOWING_DISTANCE_r12_road.json"):  # fmt: skip
        assert CLIP_NAME.match(name), name
    for name in ("0412.3_PHONE_USE_e7_road.mp4", "x.mp4", "0412.3_PHONE_USE_7.mp4"):
        assert not CLIP_NAME.match(name), name


def test_a_driver_events_clip_record_is_unchanged_and_road_numbers_are_their_own():
    e = ClipEvent(12.0, 3, "PHONE_USE", "warning", "first", 50.0)
    assert set(e.record()) == {"t", "number", "condition", "severity", "reason", "speed_kmh"}
    assert e.label == "#3"
    r = ClipEvent(12.0, 3, "HARSH_BRAKE", "info", "first", 50.0, "r")
    assert r.record()["prefix"] == "r" and r.label == "#R3"
    trigger = ClipTrigger()
    assert trigger.wants(3, 2, "first")
    assert trigger.wants(3, 0, "first", "r")  # R3 is not the driver's event 3
    assert not trigger.wants(3, 0, "first", "r")


@needs_ffmpeg
def test_a_road_event_gets_its_driver_clip_in_its_own_folder(tmp_path):
    asked = []
    rec = ClipRecorder(
        tmp_path / "drive5_clips", find_encoder(),
        clips.ClipSettings(before_s=1.0, after_s=1.0), road_folder=tmp_path / "drive5_road_clips",
        on_road_plan=asked.append,
    )  # fmt: skip
    frame = np.full((720, 1280, 3), 90, np.uint8)
    overlay = clips.Overlay()
    for k in range(60):  # 4 s at 15 a second
        t = k / 15
        if k == 20:
            assert rec.road_event(ClipEvent(t, 1, "HARSH_BRAKE", "info", "first", 40.0, "r"))
            assert not rec.road_event(ClipEvent(t, 1, "HARSH_BRAKE", "info", "first", 40.0, "r"))
        rec.add(t, frame, overlay)
        time.sleep(0.002)
    rec.close()
    road = sorted(p.name for p in (tmp_path / "drive5_road_clips").iterdir())
    assert road[0].startswith("0001.3_HARSH_BRAKE_r1") and any(n.endswith(".mp4") for n in road)
    assert not (tmp_path / "drive5_clips").exists()  # the driver's clips: untouched
    assert len(asked) == 1 and asked[0].name == "0001.3_HARSH_BRAKE_r1"
    info = json.loads(next((tmp_path / "drive5_road_clips").glob("*.json")).read_text())
    assert info["events"][0]["prefix"] == "r"
    assert "1 of them for road events" in rec.describe_run()


# --- road clips from the recording ------------------------------------------------------------


def test_the_road_clip_command_line_goes_there_and_back(tmp_path):
    job = ClipJob("0412.3_HARSH_BRAKE_r3", 397.25, 427.25, tmp_path / "drive5 road_clips")
    assert ClipJob.parse(job.line()) == job
    for bad in ("clip\tx\t1\t2\t/tmp", "clip\t0412.3_HARSH_BRAKE_r3\t5\t2\t/tmp", "stop"):
        with pytest.raises(RoadClipError):
            ClipJob.parse(bad)


def test_which_pictures_and_when_they_can_be_cut(tmp_path):
    frames = [(n, n // 900, n / 15) for n in range(2000)]
    pieces = plan_pieces(frames, 55.0, 65.0)
    assert [(p.segment, p.first, p.last) for p in pieces] == [(0, 825, 899), (1, 0, 75)]
    assert not ready(pieces, tmp_path, recording_done=False)
    (tmp_path / "segments.csv").write_text("seg_00000.mkv,0.0,60.0\n")
    assert not ready(pieces, tmp_path, recording_done=False)  # seg 1 is still recording
    assert ready(pieces, tmp_path, recording_done=True)
    (tmp_path / "segments.csv").write_text("seg_00000.mkv,0,60\nseg_00001.mkv,60,120\n")
    assert ready(pieces, tmp_path, recording_done=False)
    text = concat_list(tmp_path, pieces, 15.0)
    assert "inpoint 55.000" in text and "outpoint 60.000" in text and "outpoint 5.067" in text


@needs_ffmpeg
def test_a_road_clip_is_copied_out_of_the_segments(tmp_path, monkeypatch):
    from dms import road_recorder

    monkeypatch.setattr(road_recorder, "trim_old_segments", lambda *a, **k: 0)
    rec = RoadRecorder(tmp_path / "d_road", RecorderSettings(segment_s=2, min_free_gb=0))
    rec.start()
    for k in range(75):  # 5 s at 15 a second: segments 0, 1, 2
        image = np.full((720, 1280, 3), (k * 3) % 255, np.uint8)
        rec.offer(image, k / 15, k)
        time.sleep(1 / 60)
    rec.close()
    frames = [(int(r["frame"]), int(r["segment"]), float(r["t"]))
              for r in csv.DictReader((tmp_path / "d_road" / "frames.csv").open())]  # fmt: skip
    job = ClipJob("0002.0_HARSH_BRAKE_r1", 1.0, 3.5, tmp_path / "d_road_clips")
    mp4 = cut(shutil.which("ffmpeg"), None, tmp_path / "d_road", job, frames, 15.0, 30)
    assert mp4.name == "0002.0_HARSH_BRAKE_r1_road.mp4"
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=nb_read_frames",
         "-of", "csv=p=0", str(mp4)], capture_output=True, text=True,
    )  # fmt: skip
    assert 36 <= int(probe.stdout.strip()) <= 40 + 15  # 38 asked; up to 1 s earlier (key)
    info = json.loads((tmp_path / "d_road_clips" / "0002.0_HARSH_BRAKE_r1_road.json").read_text())
    assert info["camera"] == "road" and len(info["segments"]) == 2
    assert not list((tmp_path / "d_road_clips").glob(".*.txt"))  # the list file is gone


def test_no_road_video_no_clip(tmp_path):
    job = ClipJob("0002.0_HARSH_BRAKE_r1", 1.0, 3.5, tmp_path / "c")
    with pytest.raises(RoadClipError):
        cut("ffmpeg", None, tmp_path, job, [(0, 0, 1.0)], 15.0)


# --- the driver monitor -----------------------------------------------------------------------


def test_the_new_defaults():
    args = driver_monitor.build_parser().parse_args([])
    assert args.pipeline == "on" and args.road_detect == "spare"
    assert args.road_spare_ms == 4.0 and args.road_fps == 10.0  # fix 1: 4 ms
    with pytest.raises(SystemExit):
        driver_monitor.build_parser().parse_args(["--road-detect", "on"])  # retired


def test_a_missing_road_model_never_stops_a_drive(tmp_path):
    args = driver_monitor.build_parser().parse_args(["--road-model", str(tmp_path / "no.hef")])
    on, why = driver_monitor.road_model_choice(args, True)
    assert not on and "not found" in why and "video is still recorded" in why
    args = driver_monitor.build_parser().parse_args(["--road-detect", "off"])
    assert driver_monitor.road_model_choice(args, True)[0] is False
    assert driver_monitor.road_model_choice(args, False) == (False, "")


def monitor(tmp_path, *extra, seconds="10"):
    prefix = tmp_path / "rec" / "drive9"
    code = driver_monitor.main(
        ["--simulated", "--vehicle", "scripted", "--audio", "none", "--seconds", seconds,
         "--prefix", str(prefix), "--road-min-free-gb", "0", "--object-every", "2", *extra]
    )  # fmt: skip
    return code, prefix


@needs_ffmpeg
def test_a_simulated_drive_runs_the_road_model_in_the_spare_time(tmp_path, capsys):
    code, prefix = monitor(tmp_path, "--road", "on")
    out = capsys.readouterr().out
    assert code in (0, 1)
    assert "in the spare time, up to 10 a second, on the middle 640x640" in out
    assert "Road model        : spare time:" in out and "Spare time        : free after" in out
    assert "Road result       : PASS" in out and "model in the spare time" in out
    rows = list(csv.DictReader(prefix.with_name("drive9_road.csv").open()))
    assert len(rows) >= 50 and rows[10]["lead"] == "car"
    times = [float(r["t"]) for r in rows]
    assert times == sorted(times) and len(set(times)) == len(times)
    frames = {f"{float(r['t']):.3f}" for r in
              csv.DictReader((prefix.with_name("drive9_road") / "frames.csv").open())}  # fmt: skip
    assert sum(r["t"] in frames for r in rows) >= 0.9 * len(rows)  # real road pictures' times
    leftovers = subprocess.run(["ls", "/dev/shm"], capture_output=True, text=True).stdout
    assert "dms_road_" + str(__import__("os").getpid()) not in leftovers  # memory removed


@needs_ffmpeg
def test_a_harsh_brake_gets_a_driver_clip_and_a_road_clip(tmp_path, capsys):
    code, prefix = monitor(
        tmp_path, "--road", "on", "--harsh-accel-g", "0.12", "--clip-before", "2",
        "--clip-after", "2", seconds="24",
    )  # fmt: skip
    out = capsys.readouterr().out
    assert code in (0, 1)
    assert "road: R1 = HARSH_ACCELERATION (recorded only)" in out
    assert "clip: HARSH_ACCELERATION (#R1)" in out
    folder = prefix.with_name("drive9_road_clips")
    names = sorted(p.name for p in folder.iterdir())
    driver = [n for n in names if n.endswith(".mp4") and "_road" not in n]
    road = [n for n in names if n.endswith("_road.mp4")]
    assert driver and road and driver[0].replace(".mp4", "_road.mp4") == road[0]
    assert "Road clips        : 1 cut of 1 asked" in out
    records = [json.loads(x) for x in
               prefix.with_name("drive9_road_events.jsonl").read_text().splitlines()]  # fmt: skip
    assert records[0]["number"] == 1 and records[0]["condition"] == "HARSH_ACCELERATION"


def test_the_road_model_changes_no_driver_event(tmp_path, capsys):
    # 18 s: SMOKING starts at 20.03 s of the script - too close to the end of a 20 s run
    _, off = monitor(tmp_path / "a", "--road", "off", seconds="18")
    _, on = monitor(tmp_path / "b", "--road", "on", seconds="18")
    capsys.readouterr()

    def events(prefix):
        lines = prefix.with_name("drive9_events.jsonl").read_text().splitlines()
        return [(e["condition"], e["severity"], e["number"]) for e in map(json.loads, lines)]

    assert events(off) == events(on) and events(off)


def test_road_process_asks_for_clips_on_its_input(tmp_path):
    road = RoadProcess(tmp_path / "rec" / "d", live_dir=tmp_path / "live")
    road.command = ["cat"]  # echoes what it is sent
    assert road.start()
    job = ClipJob("0412.3_HARSH_BRAKE_r3", 1.0, 2.0, tmp_path)
    assert road.request_clip(job.line()) and road.clips_asked == 1
    road.close()
    assert not road.request_clip(job.line())  # closed: nothing sent
    assert road.clips_asked == 1


def test_fix1_the_measured_defaults():
    """Fix 1 (b16-b18 on the Pi): the 4 ms rule, and the gate at 3 road runs a second."""
    from dms import road_lane

    assert road_lane.SpareSettings().min_left_ms == 4.0
    assert road_lane.MIN_SPARE_RATE == 3.0
    live = object.__new__(road_lane.LiveRoad)
    live.error, live.first_t, live.last_t, live.looks = None, 0.0, 10.0, 36  # 3.5 a second
    assert live.problems() == []
    live.looks = 26  # 2.5 a second
    assert live.problems() == ["road model 2.5 a second (needs 3)"]
