"""0.9.9 part 6 (send40 review): automatic calibration from the lane lines, the lane rule's
glare and lane-change checks, stop signs confirmed by colour, the STOP_CHECK clips, and the
car-ahead distance from two measurements. The lane sequences are send40's own (the lane
finder on the road clips, the calibration corrected), every 4th picture as live."""

import csv
import json
import math
import time

import numpy as np
import pytest

from dms import driver_monitor
from dms.following_distance import (
    FollowingRule,
    LeadTracker,
    Vehicle,
    vehicle_distance,
)
from dms.lane_finder import LaneLine, Lanes
from dms.lane_rule import LaneRule
from dms.object_detection import ObjectDetector
from dms.road_autocal import AutoCalibration, AutoCalSettings, load_state
from dms.road_geometry import RoadCalibration
from dms.road_lane import LiveRoad
from dms.road_share import CropShare
from dms.stop_signs import (
    STOP_CHECK,
    SignColour,
    SignLook,
    StopCheck,
    StopCheckSettings,
    StopRule,
)

F, H = 545.63, 1.28
RED = SignColour(0.7, 2.0)

SLOW_LANE_CHANGE_112 = [
    (0.14, (-2.08, 0.005), (1.81, -0.0)), (0.41, (-2.09, 0.003), (1.74, -0.001)),
    (0.68, (-2.1, -0.002), (1.7, -0.003)), (0.94, (-2.19, -0.004), (1.69, -0.007)),
    (1.21, (-2.26, -0.002), (1.65, -0.013)), (1.48, (-2.4, 0.0), (1.57, -0.018)),
    (1.74, (-2.49, -0.003), (1.45, -0.02)), (2.01, (-2.63, 0.001), (1.31, -0.019)),
    (2.28, (-2.72, 0.001), (1.2, -0.016)), (2.54, (-2.7, -0.005), (1.08, -0.013)),
    (2.81, (-2.76, -0.008), (1.0, -0.012)), (3.08, (-3.0, -0.003), (0.9, -0.011)),
    (3.34, (-3.03, 0.001), (0.81, -0.012)), (3.61, (-3.16, 0.01), (0.71, -0.009)),
    (3.88, (-3.16, 0.007), (0.64, -0.006)), (4.14, (-3.26, 0.02), (0.57, -0.001)),
    (4.41, (-3.24, 0.012), (0.52, 0.003)), (4.68, (-3.32, 0.013), (0.58, 0.001)),
    (4.94, (-3.27, 0.014), (0.58, 0.001)), (5.21, (-3.2, 0.009), (0.57, 0.003)),
    (5.48, (-3.17, 0.005), (0.59, 0.002)), (5.74, (-3.17, 0.01), (0.59, 0.003)),
    (6.01, (-2.88, -0.015), (0.59, 0.003)), (6.28, (-3.17, 0.01), (0.6, 0.001)),
    (6.54, (-3.19, 0.016), (0.61, 0.006)), (6.81, (-3.08, 0.019), (0.59, 0.015)),
    (7.08, (-3.08, 0.03), (4.19, -0.02)), (7.34, (-2.92, 0.026), (4.12, 0.0)),
    (7.61, (-2.79, 0.03), (3.97, -0.0)), (7.88, (-2.61, 0.027), (4.09, 0.003)),
    (8.14, (-2.46, 0.032), (4.04, 0.003)), (8.41, (-2.3, 0.033), (3.93, 0.009)),
    (8.68, (-0.98, -0.075), (4.03, 0.007)), (8.94, (-1.99, 0.031), (4.08, 0.005)),
    (9.21, (-1.81, 0.03), (3.99, -0.004)), (9.48, (-1.7, 0.03), (3.96, -0.009)),
    (9.74, (-1.54, 0.027), (3.81, -0.006)), (10.01, (-1.43, 0.02), (3.84, -0.022)),
    (10.28, (-1.26, 0.015), (3.47, 0.002)), (10.54, (-1.22, 0.013), (3.16, 0.016)),
    (10.81, (-1.16, 0.01), (3.28, -0.01)), (11.08, (-1.11, 0.007), (3.16, -0.009)),
    (11.34, (-1.16, 0.005), (2.94, 0.001)), (11.61, (-1.17, -0.004), (2.93, 0.01)),
    (11.88, (-1.23, 0.002), (2.84, -0.006)), (12.14, (-1.24, -0.001), (2.73, 0.001)),
    (12.41, (-1.34, 0.001), (2.69, 0.002)), (12.68, (-1.37, 0.003), (2.63, -0.0)),
    (12.94, (-1.39, 0.003), (2.66, -0.003)),
]  # fmt: skip

DRIFT_110 = [
    (0.24, (-1.85, 0.002), (2.08, -0.006)), (0.5, (-1.83, -0.002), (2.08, -0.008)),
    (0.77, (-1.81, -0.003), (2.05, -0.009)), (1.04, (-1.85, -0.005), (2.0, -0.004)),
    (1.3, (-1.91, -0.002), (1.98, -0.003)), (1.57, (-1.87, -0.002), (2.0, -0.006)),
    (1.84, (-1.94, -0.001), (1.98, -0.002)), (2.1, (-1.96, -0.002), (1.97, -0.003)),
    (2.37, (-1.98, -0.005), (1.97, -0.005)), (2.64, (-2.01, -0.007), (1.96, -0.009)),
    (2.9, (-2.08, -0.005), (2.0, -0.018)), (3.17, (-2.13, -0.007), (1.87, -0.019)),
    (3.44, (-2.21, -0.013), (1.74, -0.021)), (3.7, (-2.29, -0.017), (1.54, -0.021)),
    (3.97, (-2.52, -0.015), (1.38, -0.021)), (4.24, (-2.65, -0.015), (1.28, -0.025)),
    (4.5, (-2.76, -0.016), (0.9, -0.006)), (4.77, (-2.95, -0.012), (1.0, -0.017)),
    (5.04, (-3.01, -0.012), (0.93, -0.019)), (5.3, (-3.17, -0.008), (0.83, -0.019)),
    (5.57, (-3.01, -0.02), (0.85, -0.024)), (5.84, (-3.25, -0.007), (0.53, -0.008)),
    (6.1, (-3.34, -0.002), (0.52, -0.006)), (6.37, (-3.34, 0.0), (0.73, -0.017)),
    (6.64, (-3.36, 0.004), (0.93, -0.03)), (6.9, (-3.45, 0.008), (0.48, -0.0)),
    (7.17, (-3.34, 0.007), (0.66, -0.006)), (7.44, (-3.31, 0.003), (0.55, 0.002)),
    (7.7, (-3.14, -0.008), (0.74, -0.006)), (7.97, (-3.32, 0.011), (0.99, -0.018)),
    (8.24, (-3.34, 0.013), (0.66, -0.002)), (8.5, (-3.26, 0.007), (0.63, -0.001)),
    (8.77, (-3.19, 0.005), (0.66, -0.002)), (9.04, (-3.14, 0.001), (0.72, -0.004)),
    (9.3, (-3.17, 0.005), (1.01, -0.02)), (9.57, (-3.16, 0.006), (0.67, 0.002)),
    (9.84, (-3.11, 0.001), (0.81, -0.006)), (10.1, (-3.18, 0.007), (0.75, -0.003)),
    (10.37, (-2.68, -0.023), (0.78, -0.002)), (10.64, (-3.07, -0.0), (0.81, -0.004)),
    (10.9, None, (0.79, -0.003)), (11.17, (-3.12, 0.01), (0.82, -0.004)),
    (11.44, (-3.07, 0.012), (0.81, -0.001)), (11.7, (-2.99, 0.01), (0.85, 0.002)),
    (11.97, (-2.89, 0.007), (0.85, 0.01)), (12.24, (-2.89, 0.014), (0.96, 0.013)),
    (12.5, (-2.78, 0.021), (1.08, 0.015)), (12.77, (-2.6, 0.024), (1.21, 0.021)),
    (13.04, (-2.33, 0.016), (1.44, 0.018)), (13.3, (-2.33, 0.027), (1.53, 0.019)),
    (13.57, (-0.44, -0.123), (1.73, 0.019)), (13.84, (-2.06, 0.024), (1.88, 0.013)),
    (14.1, (-1.89, 0.019), (1.98, 0.011)), (14.37, (-1.76, 0.014), (2.07, 0.011)),
    (14.64, (-1.67, 0.011), (2.17, 0.008)), (14.9, (-1.64, 0.011), (2.23, 0.005)),
    (15.17, (-1.59, 0.008), (2.38, -0.004)), (15.44, (-1.56, 0.004), (2.35, -0.005)),
    (15.7, (-1.55, 0.002), (2.38, -0.011)), (15.97, (-1.54, 0.0), (2.29, -0.007)),
]  # fmt: skip

GLARE_112 = [
    (0.08, (-1.76, 0.001), (2.21, 0.002)), (0.35, (-1.81, 0.007), (2.26, -0.007)),
    (0.62, (-1.75, 0.002), (1.93, 0.011)), (0.88, (-2.97, 0.118), (2.12, 0.002)),
    (1.15, (-1.55, -0.015), (2.09, 0.008)), (1.42, (-1.75, 0.004), (2.13, 0.001)),
    (1.68, (-1.71, -0.001), (2.19, -0.0)), (1.95, (-1.67, -0.004), (1.2, 0.119)),
    (2.22, (-3.08, 0.107), (2.2, 0.014)), (2.48, (-1.51, 0.004), (2.25, 0.007)),
    (2.75, (-1.72, 0.01), (2.33, 0.005)), (3.02, (-1.69, 0.004), (2.34, 0.004)),
    (3.28, (-1.69, 0.026), (2.29, 0.017)), (3.55, (-2.07, 0.042), (2.26, 0.026)),
    (3.82, (-1.13, -0.005), (2.43, 0.013)), (4.08, (-1.59, 0.017), (2.56, 0.01)),
    (4.35, (0.03, -0.081), (2.49, 0.013)), (4.62, (-0.96, -0.024), (2.56, 0.018)),
    (4.88, (-1.39, 0.006), (2.37, 0.033)), (5.15, (-1.38, 0.011), (2.73, 0.006)),
    (5.42, (-1.32, 0.009), (2.72, 0.011)), (5.68, None, (2.88, -0.002)),
    (5.95, (-1.21, 0.005), (2.76, 0.008)), (6.22, (-1.18, -0.003), (2.74, 0.017)),
    (6.48, (-1.26, -0.004), (2.87, 0.001)), (6.75, (-1.49, 0.009), (2.67, -0.0)),
    (7.02, (-1.49, 0.006), (2.77, -0.005)), (7.28, (-1.45, 0.007), (1.18, 0.086)),
    (7.55, (-1.33, -0.002), (2.66, -0.01)), (7.82, (-1.33, -0.003), (2.64, -0.008)),
    (8.08, (-1.41, -0.001), (2.58, 0.001)), (8.35, (-1.41, -0.001), (2.63, -0.003)),
    (8.62, (-1.44, 0.005), (2.56, 0.004)), (8.88, (-0.22, -0.148), (2.64, 0.001)),
    (9.15, (-0.54, -0.096), (2.58, 0.008)), (9.42, (-1.07, -0.083), (2.65, 0.003)),
    (9.68, (-0.56, -0.108), (1.87, 0.051)), (9.95, (-1.37, 0.005), (2.62, 0.006)),
]  # fmt: skip


def lanes_of(left, right, bands=5):
    return Lanes(None if left is None else LaneLine(left[0], left[1], bands),
                 None if right is None else LaneLine(right[0], right[1], bands))  # fmt: skip


def run_rule(seq, speed=95.0):
    rule, out = LaneRule(), []
    for t, left, right in seq:
        out += rule.update(t, lanes_of(left, right), speed)
    return rule, out


# --- the lane rule -----------------------------------------------------------------------


def test_a_slow_lane_change_is_not_riding_the_line():
    """drive112 1289 s: 6 s on the way across - part 5 said "rode the line 3 s"."""
    rule, _ = run_rule(SLOW_LANE_CHANGE_112)
    assert rule.events == []


def test_a_real_drift_over_the_line_and_back_is_still_found():
    """drive110 728 s (night, 98 km/h): the right wheels ~35 cm over the line, then back."""
    rule, out = run_rule(DRIFT_110)
    assert len(rule.events) == 1
    e = rule.events[0]
    assert e.side == "right" and e.how == "drifted over and back"
    assert 1.5 <= e.end_s - e.start_s <= 10 and e.closest_m == pytest.approx(0.55, abs=0.1)


def test_headlight_glare_is_not_a_lane_line():
    """drive112 886 s: streaks of light leaning 0.07-0.15 - part 5 made LANE_DEPARTURE."""
    rule, _ = run_rule(GLARE_112)
    assert rule.events == [] and rule.dropped >= 5
    assert "dropped (glare)" in rule.summary()


def test_a_line_must_be_parallel_to_the_other_one():
    rule = LaneRule()
    left, right = rule.checked(lanes_of((-0.3, -0.07), (2.5, 0.01)))
    assert left is None and right is not None  # the leaning one goes
    left, right = rule.checked(lanes_of((-1.8, 0.03), (1.9, 0.02)))
    assert left is not None and right is not None  # a heading: both lean the same
    assert rule.checked(lanes_of((-3.9, 0.0), (3.8, 0.0))) == (None, None)  # two lanes apart


def test_a_lane_change_is_counted_when_the_offset_jumps():
    rule = LaneRule()
    seq = [(0.27 * i, (-1.8 - 0.1 * i, 0.0), (1.9 - 0.1 * i, 0.0)) for i in range(16)]
    seq += [(4.3 + 0.27 * i, (-0.2 - 0.1 * i, 0.0), (3.5 - 0.1 * i, 0.0)) for i in range(10)]
    out = []
    for t, a, b in seq:
        out += rule.update(t, lanes_of(a, b), 100.0)
    assert rule.lane_changes == 1 and rule.events == []
    assert out == ["lane change to the right (no event)"]


# --- the automatic calibration -------------------------------------------------------------


def wrong_lines(dh, dc, left=-1.8, right=1.95, height=H):
    """The lines a calibration dh px too low / dc px too far left measures (see the file)."""
    k, b0 = dh / (F * height), dc / F
    return Lanes(LaneLine(left, b0 + k * left, 8), LaneLine(right, b0 + k * right, 8))


def calibration(horizon=466.6, center=708.4, height=H):
    return RoadCalibration(focal_px=F, horizon_y=horizon, center_x=center,
                           camera_height_m=height, lens="wide")  # fmt: skip


def test_the_horizon_and_the_straight_ahead_column_correct_themselves():
    c = calibration()
    auto = AutoCalibration(c, path=None)
    lines = [auto.update(wrong_lines(12.0, -41.0), 95.0) for _ in range(59)]
    assert lines == [None] * 59 and c.horizon_y == 466.6  # 60 looks first
    line = auto.update(wrong_lines(12.0, -41.0), 95.0)
    assert line is not None and "horizon 467 -> 455" in line and "straight ahead 708 -> 667" in line
    assert c.horizon_y == pytest.approx(454.6, abs=0.2)
    assert c.center_x == pytest.approx(667.4, abs=0.2)


def test_slow_one_line_or_unsure_looks_teach_nothing():
    c = calibration()
    auto = AutoCalibration(c, path=None)
    lone = Lanes(LaneLine(-1.8, 0.1, 8), None)
    unsure = Lanes(LaneLine(-1.8, 0.0, 2), LaneLine(1.9, 0.0, 8))
    for _ in range(100):
        auto.update(wrong_lines(12.0, 0.0), 40.0)  # town speed
        auto.update(lone, 95.0)
        auto.update(unsure, 95.0)
        auto.update(None, 95.0)
    assert auto.samples == 0 and c.horizon_y == 466.6


def test_the_scale_comes_from_highway_lanes_once_the_angles_are_right():
    c = calibration(454.6, 667.4)
    auto = AutoCalibration(c, path=None)
    for _ in range(150):
        auto.update(Lanes(LaneLine(-1.95, 0.0, 8), LaneLine(2.02, 0.0, 8)), 100.0)  # 3.97 m
    assert c.camera_height_m == pytest.approx(H * 3.75 / 3.97, abs=0.01)
    assert c.horizon_y == 454.6  # nothing else moved


def test_never_further_than_the_limits():
    c = calibration()
    auto = AutoCalibration(c, AutoCalSettings(max_horizon_px=20), path=None)
    for _ in range(60):
        auto.update(wrong_lines(25.0, 0.0), 95.0)  # it says 441.6: kept at 446.6
    assert c.horizon_y == pytest.approx(446.6)


def test_what_it_learned_is_kept_for_the_next_drive_with_the_same_file(tmp_path):
    path = tmp_path / "road_autocal.json"
    c = calibration()
    c.saved = "2026-11-30T10:00:00"
    auto = AutoCalibration(c, path=path)
    for _ in range(60):
        auto.update(wrong_lines(-10.5, -41.0), 95.0)
    state = load_state(path)
    assert state is not None and state.horizon_y == pytest.approx(477.1, abs=0.3)
    again = calibration()
    again.saved = "2026-11-30T10:00:00"
    auto2 = AutoCalibration(again, path=path)
    assert again.horizon_y == pytest.approx(477.1, abs=0.3)
    assert "last drive" in auto2.describe()
    redone = calibration(470.0)  # a new calibration (tape test / road_horizon): start afresh
    redone.saved = "2026-12-05T10:00:00"
    AutoCalibration(redone, path=path)
    assert redone.horizon_y == 470.0
    path.write_text("{ damaged")
    assert load_state(path) is None


# --- the car ahead -------------------------------------------------------------------------


def car(distance, c, width=1.85, label="car", bottom_cut=False):
    bottom = c.horizon_y + F * c.camera_height_m / distance
    w = F * width / distance
    x = c.center_x
    y2 = min(bottom, c.height) if bottom_cut else bottom
    return Vehicle(label, 0.8, (x - w / 2, y2 - 0.8 * w, x + w / 2, y2))


def test_two_measurements_agree_their_mean_is_used():
    c = calibration(455.0, 664.0, 1.19)
    assert vehicle_distance(car(20.0, c), c) == pytest.approx(20.0)
    wide = car(20.0, c, width=2.0)  # a pickup: the width says 18.5 m, the ground 20 m
    assert vehicle_distance(wide, c) == pytest.approx(math.sqrt(20.0 * 20.0 * 1.85 / 2.0))
    glow = car(60.0, c, width=3.6)  # night glow: they disagree - the ground line alone
    assert vehicle_distance(glow, c) == pytest.approx(60.0)
    truck = car(14.0, c, width=2.5, label="truck")  # the UPS truck, drive110 920 s
    assert vehicle_distance(truck, c) == pytest.approx(14.0)


def test_a_reflection_on_the_bonnet_is_not_a_car_2_8_m_ahead():
    """drive112 667 s: a 102 px box cut by the picture's bottom, "2.8 m" at 96 km/h."""
    c = calibration()
    reflection = Vehicle("car", 0.6, (389.0, 684.0, 491.0, 720.0))
    assert vehicle_distance(reflection, c) is None
    tracker, rule = LeadTracker(c), FollowingRule()
    for i in range(100):
        lead = tracker.update(i * 0.25, [reflection])
        rule.update(i * 0.25, None if lead is None else lead.distance_m, 96.0)
    assert rule.events == []


# --- stop signs ----------------------------------------------------------------------------


def test_the_sign_you_drove_through_at_30_kmh_now_warns():
    """drive110 95 s: two looks, 0.47 and 0.36, both red, ~30 m - part 5 never confirmed it."""
    rule = StopRule(F, 664.0)
    looks = [
        (95.42, 0.47, (740.0, 421.0, 753.0, 435.0)),
        (96.02, 0.36, (757.0, 413.0, 771.0, 428.0)),
    ]
    lines = []
    for i in range(int(15 / 0.1)):
        t = 94.0 + i * 0.1
        for lt, score, box in looks:
            if abs(lt - t) < 0.05:
                lines += rule.look(lt, [SignLook(lt, score, box, RED)], 31.0)
        lines += rule.speed(t, 31.0)
    assert any("stop sign ahead" in x for x in lines)
    assert len(rule.events) == 1 and rule.events[0].min_speed_kmh == 31.0


def test_faint_red_looks_follow_a_sign_but_never_confirm_one():
    rule = StopRule(F, 664.0)
    for i in range(6):
        t = i * 0.3
        rule.look(t, [SignLook(t, 0.27, (900.0, 400.0, 920.0, 420.0), RED)], 25.0)
        rule.speed(t, 25.0)
    assert rule._sign is not None and not rule._sign.confirmed  # followed, not confirmed


def test_unexplained_stops_and_unconfirmed_red_signs_get_a_clip_to_check():
    check = StopCheck()
    out = []
    for i in range(400):  # 30 km/h, slows to 0, stops 5 s, drives on (no light seen)
        t = i * 0.1
        v = 30.0 if t < 10 else max(0.0, 30 - 6 * (t - 10)) if t < 20 else min(30.0, 6 * (t - 20))
        check.look(t, False)
        out += check.speed(t, v)
    assert len(check.events) == 1 and check.events[0].kind == STOP_CHECK
    assert "stopped and drove on" in out[0] and check.events[0].severity == "info"
    lit = StopCheck()
    for i in range(400):  # the same at a traffic light
        t = i * 0.1
        v = 30.0 if t < 10 else max(0.0, 30 - 6 * (t - 10)) if t < 20 else min(30.0, 6 * (t - 20))
        lit.look(t, True)
        lit.speed(t, v)
    assert lit.events == []
    few = StopCheck(StopCheckSettings(max_checks=2, cooldown_s=0))
    for k in range(5):
        few.unconfirmed(k * 1.0, 2, 0.45)
    assert len(few.events) == 2 and "a red sign seen 2 times (best 0.45)" in few.events[0].reason


def test_the_road_model_reports_stop_signs_from_0_25_and_the_rest_from_0_30():
    class Model:
        name, input_shape = "m", (640, 640, 3)

        def infer(self, image):
            return {}

    det = ObjectDetector(Model(), ("car", "stop sign"), 0.3, 40, {"stop sign": 0.25})
    assert det._lowest == 0.25 and det.label_min_scores == {"stop sign": 0.25}


# --- the drive -------------------------------------------------------------------------------


def test_lane_sound_is_the_default_now():
    assert driver_monitor.build_parser().parse_args([]).lane_alerts == "sound"


def test_the_live_road_corrects_its_calibration_and_logs_it(tmp_path):
    share = CropShare.create()
    c = calibration()

    class Nothing:
        def detect(self, image):
            class R:
                detections = []
                timings_ms = {"model": 5.0}

            return R()

    prefix = tmp_path / "rec" / "drive8"
    live = LiveRoad(share, Nothing(), c, prefix, autocal_path=tmp_path / "auto.json")
    live.lane.lane_finder = lambda image, info: wrong_lines(12.0, -41.0)
    share.set_lens("wide")
    live.set_zero(0)
    image = np.full((720, 1280, 3), 80, np.uint8)
    out = []
    for k in range(70):
        t = k * 0.25
        share.write(image, k + 1, int(t * 1e9), 388, 80)
        assert live.after_models(k * 0.2502, k * 0.2502 + 0.03, False, 0, int(t * 1e9))
        deadline = time.monotonic() + 2
        while live.lane.busy and time.monotonic() < deadline:
            time.sleep(0.001)
        out += live.take(95.0, t + 0.05)
    live.finish(20.0)
    live.close()
    share.close()
    assert any("auto-calibration: horizon 467 -> 455" in x for x in out)
    assert live.stops.center_x == c.center_x == pytest.approx(667.4, abs=0.3)
    rows = list(csv.DictReader(prefix.with_name("drive8_lanes.csv").open()))
    assert rows[0]["left_slope"] != "" and float(rows[-1]["horizon_y"]) == pytest.approx(
        454.6, abs=0.3
    )
    report = dict(live.report_rows())
    assert "horizon 455 (file 467)" in report["Road calib"]
    assert report["Stop checks"] == "none"
    assert json.loads((tmp_path / "auto.json").read_text())["base_horizon_y"] == 466.6


# --- part 6b (send41) ----------------------------------------------------------------------


def test_the_night_sign_of_drive117_is_confirmed_now():
    """drive117 1933 s: 0.34 / 0.43 / 0.29, all red - part 6 needed two of 0.35."""
    rule = StopRule(F, 671.0)
    looks = [(1933.173, 0.34, (670.0, 451.0, 685.0, 468.0)),
             (1933.906, 0.43, (706.0, 433.0, 726.0, 452.0)),
             (1935.039, 0.29, (803.0, 405.0, 834.0, 431.0))]  # fmt: skip
    for t, score, box in looks:
        rule.look(t, [SignLook(t, score, box, RED)], 20.0)
        rule.speed(t, 20.0)
    assert rule._sign is not None and rule._sign.confirmed


def test_waiting_behind_a_car_is_not_a_missed_stop_sign():
    """drive116 450 s and 637 s: stopped 4-7 m behind a car - part 6 saved a check clip."""
    check = StopCheck()
    for i in range(400):
        t = i * 0.1
        v = 30.0 if t < 10 else max(0.0, 30 - 6 * (t - 10)) if t < 20 else min(30.0, 6 * (t - 20))
        check.look(t, False)
        check.lead(t, 6.0 if 12 <= t <= 22 else None)
        check.speed(t, v)
    assert check.events == []


def test_a_short_touch_of_the_line_is_not_a_departure():
    """drive110 replayed whole: 1248 s / 1413 s, 1.2 s each - a tar seam and grooves."""
    rule = LaneRule()
    seq = [(0.27 * i, (-1.9, 0.0), (1.85, 0.0)) for i in range(12)]
    seq += [(3.3 + 0.27 * i, (-3.0, 0.0), (0.7, 0.0)) for i in range(4)]  # ~1.1 s on it
    seq += [(4.4 + 0.27 * i, (-1.9, 0.0), (1.85, 0.0)) for i in range(12)]
    for t, a, b in seq:
        rule.update(t, lanes_of(a, b), 90.0)
    assert rule.events == []
