"""Tests for update 0.9.9 part 1: following distance, and the horizon from lane lines."""

import csv
import json
import math

import cv2
import numpy as np
import pytest

from dms import following_replay, road_horizon
from dms.following_distance import (
    FollowingRule,
    FollowingSettings,
    HorizonEstimator,
    LeadTracker,
    Vehicle,
    box_overlap,
    in_our_lane,
    vehicle_distance,
)
from dms.road_geometry import RoadCalibration, load_calibration, save_calibration

F, H = 545.6, 1.28  # the wide lens at 1280, your camera height


def calibration(horizon=487.0, center=665.0, height=H):
    return RoadCalibration(
        focal_px=F, horizon_y=horizon, center_x=center, camera_height_m=height, lens="wide"
    )


def car_at(distance_m, c, lateral_m=0.0, width_m=1.85, label="car"):
    """The box a car `distance_m` ahead makes in the picture (a pinhole camera)."""
    bottom = c.horizon_y + F * c.camera_height_m / distance_m
    width = F * width_m / distance_m
    x = c.center_x + F * lateral_m / distance_m
    return Vehicle(label, 0.8, (x - width / 2, bottom - 0.8 * width, x + width / 2, bottom))


def test_the_distance_comes_from_the_ground_line():
    c = calibration()
    for d in (8.0, 20.0, 45.0):
        assert vehicle_distance(car_at(d, c), c) == pytest.approx(d, rel=1e-6)
    # night: the glow makes the box twice as wide - the ground line does not care
    glowing = car_at(60.0, c, width_m=3.6)
    assert vehicle_distance(glowing, c) == pytest.approx(60.0)
    # no camera height: only the width is left
    c0 = calibration(height=None)
    assert vehicle_distance(car_at(20.0, c, width_m=1.8), c0) == pytest.approx(20.0, rel=0.01)


def test_our_lane_is_1_6_m_either_side():
    c = calibration()
    assert in_our_lane(car_at(20, c, 1.0), 20, c)
    assert not in_our_lane(car_at(20, c, 3.5), 20, c)  # the next lane


def test_boxes_overlap():
    assert box_overlap((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert box_overlap((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert box_overlap((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_the_lead_is_the_nearest_car_in_our_lane_smoothed():
    c = calibration()
    tracker = LeadTracker(c)
    lead = None
    for i, d in enumerate((20.0, 20.4, 30.0, 20.2, 19.8)):  # one bad picture (30 m)
        others = [car_at(12, c, 3.5), car_at(40, c)]  # one closer in the next lane
        lead = tracker.update(i * 0.1, [car_at(d, c), *others])
    assert lead is not None and lead.distance_m == pytest.approx(20.2, abs=0.05)
    assert tracker.update(0.6, []) is None  # not seen now
    assert tracker.update(2.0, []) is None and tracker._box is None  # lost: forgotten


def feed(rule, seconds, gap_s, speed=90.0, fps=10, start=0.0, distance=None):
    lines, t = [], start
    for _ in range(round(seconds * fps)):
        d = distance if distance is not None else gap_s * speed / 3.6
        lines += rule.update(t, d, speed)
        t += 1 / fps
    return lines, t


def test_too_close_for_15_s_is_one_event():
    rule = FollowingRule()
    lines, t = feed(rule, 20, 0.8)
    lines += feed(rule, 5, 2.0, start=t)[0]
    assert len(rule.events) == 1
    e = rule.events[0]
    assert e.start_s == 0.0 and e.end_s == pytest.approx(20.0, abs=0.11)
    assert e.mean_gap_s == pytest.approx(0.8) and e.min_distance_m == pytest.approx(20.0)
    assert lines[0].startswith("FOLLOWING_DISTANCE started")
    assert "following too close for 20 s" in lines[-1]
    record = e.record()
    # 0.9.9 part 4: it sounds now (was "info", recorded only)
    assert record["condition"] == "FOLLOWING_DISTANCE" and record["severity"] == "warning"
    assert record["alerts"] == ["sound"]


def test_short_slow_or_safe_is_not_an_event():
    for seconds, gap, speed in ((14, 0.8, 90), (30, 0.8, 50), (30, 1.1, 90)):
        rule = FollowingRule()
        feed(rule, seconds, gap, speed=speed)
        rule.finish(seconds)
        assert rule.events == [], (seconds, gap, speed)


def test_a_moment_without_the_car_does_not_restart_the_count():
    rule = FollowingRule()
    _, t = feed(rule, 10, 0.8)
    for i in range(5):  # 0.5 s: the car in front not found
        rule.update(t + i * 0.1, None, 90)
    feed(rule, 6, 0.8, start=t + 0.5)
    assert len(rule.events) == 1 and rule.events[0].start_s == 0.0
    rule2 = FollowingRule()
    _, t = feed(rule2, 10, 0.8)
    for i in range(20):  # 2 s without it: start again
        rule2.update(t + i * 0.1, None, 90)
    feed(rule2, 6, 0.8, start=t + 2)
    assert rule2.events == []


def test_the_report_line_says_how_much_was_measured():
    rule = FollowingRule()
    _, t = feed(rule, 10, 0.8)
    for i in range(100):  # 10 s more, no car in front
        rule.update(t + i * 0.1, None, 90)
    text = rule.summary()
    assert "0 events" in text and "too close 10 s" in text
    assert "above that speed 20 s, a car in front measured 50 %" in text
    assert "nothing to judge" in FollowingRule().summary()


def test_impossible_following_settings_are_refused():
    with pytest.raises(ValueError):
        FollowingSettings(end_gap_s=0.5)
    with pytest.raises(ValueError):
        FollowingSettings(min_duration_s=0)


def test_the_traffic_gives_the_horizon():
    c = calibration(horizon=360.0)  # the calibration does not know it yet
    truth = calibration(horizon=470.0)
    estimator = HorizonEstimator(c)
    rng = np.random.default_rng(1)
    for _ in range(200):
        v = car_at(float(rng.uniform(6, 25)), truth, float(rng.uniform(-1, 1)), 1.8)
        estimator.add(v.label, v.box)
    estimator.add("truck", car_at(10.0, truth).box)  # trucks are not used
    assert estimator.horizon() == pytest.approx(470.0, abs=0.5)
    assert estimator.tilt_deg() == pytest.approx(math.degrees(math.atan(110 / F)), abs=0.1)


# --- the horizon from lane lines ------------------------------------------------------


def road_picture(vp=(660, 480), size=(1280, 720)):
    """A dark road with two lane lines and a dashed middle line meeting at vp."""
    image = np.full((size[1], size[0], 3), 40, np.uint8)
    for bottom_x in (200, 1150, 620):
        cv2.line(image, (bottom_x, 700), vp, (230, 230, 230), 6)
    image[: vp[1] + 2] = 15  # the sky: nothing above the horizon
    for y in range(500, 700, 40):  # gaps in the middle line (dashes)
        image[y : y + 12, 600:680] = 40
    return image


def test_the_lane_lines_meet_on_the_horizon():
    point = road_horizon.measure([road_picture() for _ in range(12)])
    assert point is not None and point.clear
    assert point.row == pytest.approx(480, abs=3) and point.column == pytest.approx(660, abs=5)
    assert road_horizon.measure([np.full((720, 1280, 3), 40, np.uint8)]) is None


def write_video(folder, pictures):
    folder.mkdir(parents=True)
    path = folder / "seg_00000.mkv"
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 15, (1280, 720))
    if not video.isOpened():
        pytest.skip("this OpenCV cannot write a test video")
    for p in pictures:
        video.write(p)
    video.release()


def test_road_horizon_measures_and_saves_only_when_asked(tmp_path, capsys):
    rec = tmp_path / "recordings"
    write_video(rec / "drive9_road", [road_picture() for _ in range(15 * 30)])
    (rec / "drive9_road" / "camera.json").write_text(json.dumps({"model": "imx708_wide"}))
    cal_path = tmp_path / "road_calibration.json"
    save_calibration(RoadCalibration(camera_height_m=1.28), cal_path)
    before = cal_path.read_text()
    args = ["drive9", "--folder", str(rec), "--calibration", str(cal_path), "--every", "1"]
    assert road_horizon.main(args) == 0
    out = capsys.readouterr().out
    assert "Horizon    : row 480" in out and "CLEAR - add --save" in out
    assert cal_path.read_text() == before  # nothing changed without --save
    assert road_horizon.main([*args, "--save"]) == 0
    saved = load_calibration(cal_path)
    assert saved.horizon_y == pytest.approx(480, abs=3) and saved.horizon_source == "lanes"
    assert saved.center_x == pytest.approx(660, abs=5)
    assert "lane lines" in saved.describe()
    taped = RoadCalibration(camera_height_m=1.28, horizon_y=400.0, fitted=True)
    save_calibration(taped, cal_path)
    assert road_horizon.main([*args, "--save"]) == 0
    assert load_calibration(cal_path).horizon_y == 400.0  # the tape test is kept
    assert road_horizon.main(["drive8", "--folder", str(rec)]) == 1  # no video


# --- the replay tool ----------------------------------------------------------------


def write_drive(rec, c, seconds=30, gap=0.8, speed=90):
    rec.mkdir(parents=True, exist_ok=True)
    with (rec / "drive9_signals.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "speed_kmh", "vehicle"])
        for i in range(seconds * 30):
            w.writerow([f"{i / 30:.4f}", speed, "LIVE"])
    with (
        (rec / "drive9_road.csv").open("w", newline="") as fr,
        (rec / "drive9_road_objects.csv").open("w", newline="") as fo,
    ):
        road, objects = csv.writer(fr), csv.writer(fo)
        road.writerow(["t", "picture"])
        objects.writerow(["t", "picture", "label", "score", "x1", "y1", "x2", "y2"])
        for n in range(seconds * 10):
            t = round(n / 10, 3)
            road.writerow([t, n])
            v = car_at(gap * speed / 3.6, c)
            objects.writerow([t, n, "car", 0.8, *(round(x, 1) for x in v.box)])
            objects.writerow([t, n, "person", 0.9, 0, 0, 10, 10])


def test_following_replay_finds_the_event(tmp_path, capsys):
    c = calibration()
    rec = tmp_path / "recordings"
    write_drive(rec, c)
    cal_path = tmp_path / "road_calibration.json"
    c.horizon_source = "lanes"
    save_calibration(c, cal_path)
    args = ["drive9", "--folder", str(rec), "--calibration", str(cal_path), "--lens", "wide"]
    assert following_replay.main(args) == 0
    out = capsys.readouterr().out
    assert "from the lane lines" in out and "Events      : 1" in out
    assert "following too close for 30 s" in out
    assert following_replay.main([*args, "--gap", "0.7"]) == 0
    assert "Events      : 0" in capsys.readouterr().out
    assert following_replay.main([*args, "--horizon", "500"]) == 0
    assert "given with --horizon" in capsys.readouterr().out
    assert following_replay.main(["drive8", "--folder", str(rec)]) == 1
    with pytest.raises(SystemExit):
        following_replay.main([*args, "--horizon", "sky"])


def test_our_own_bonnet_is_never_the_car_in_front():
    from dms.road_geometry import is_own_bonnet, road_objects

    c = calibration()
    bonnet = Vehicle("car", 0.34, (24.0, 621.0, 1269.0, 712.0))  # drive 42, 1636 s
    assert is_own_bonnet(bonnet.box, 1280, 720)
    assert not is_own_bonnet(car_at(5.0, c).box, 1280, 720)  # a real car 5 m ahead
    tracker = LeadTracker(c)
    assert tracker.update(0.0, [bonnet]) is None
    lead = tracker.update(0.1, [bonnet, car_at(20.0, c)])
    assert lead is not None and lead.distance_m == pytest.approx(20.0)

    class D:
        def __init__(self, label, box):
            self.label, self.score, self.box = label, 0.5, box

    kept = road_objects([D("car", bonnet.box), D("car", car_at(20.0, c).box)], c)
    assert len(kept) == 1 and kept[0].box[2] < 1000
    estimator = HorizonEstimator(c)
    estimator.add("car", bonnet.box)
    assert len(estimator.guesses) == 0
