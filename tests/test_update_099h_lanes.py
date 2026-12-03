"""0.9.9 part 5: lane lines and lane departure - the finder (top view of the road), the rule
(drift over and back / ride the line = LANE_DEPARTURE; a lane change = nothing), the live
road model, the replay, and the drive's start lines."""

import csv
import json
import time

import cv2
import numpy as np
import pytest

from dms import driver_monitor, lane_replay, road_lane
from dms.lane_finder import LaneLine, Lanes, TopView, find_lanes
from dms.lane_rule import LANE_DEPARTURE, LaneEvent, LaneRule, nearest
from dms.road_alerts import LANE_PHRASE, RoadAlertSound
from dms.road_events import RoadEventBook
from dms.road_geometry import RoadCalibration
from dms.road_lane import LiveRoad
from dms.road_share import CropShare

F, H, HORIZON, CENTER = 546.0, 1.28, 467.0, 708.0  # your camera (wide lens, saved horizon)


def road_picture(lines_m, dashed=False, width=1280, height=720):
    """A grey road with white lane lines X metres to the side (+ = right), 12 cm wide, drawn
    with the camera's own geometry - what the finder must measure back."""
    image = np.full((height, width, 3), 70, np.uint8)
    image[: int(HORIZON)] = 150  # sky
    for x_m in lines_m:
        for z in np.arange(4.0, 40.0, 0.05):
            if dashed and (z % 12.0) > 3.0:  # 3 m of paint, 9 m of gap
                continue
            y = int(HORIZON + F * H / z)
            xa = int(CENTER + F * (x_m - 0.06) / z)
            xb = int(CENTER + F * (x_m + 0.06) / z)
            if 0 <= y < height:
                image[y, max(xa, 0) : max(xb + 1, 1)] = 230
    return image


@pytest.fixture(scope="module")
def view():
    return TopView(F, HORIZON, CENTER, H)


def test_the_finder_measures_both_lines(view):
    lanes = find_lanes(road_picture([-1.6, 2.1]), view)
    assert lanes.left.at_m == pytest.approx(-1.6, abs=0.08)
    assert lanes.right.at_m == pytest.approx(2.1, abs=0.08)
    assert lanes.width_m == pytest.approx(3.7, abs=0.1)
    assert lanes.offset_m == pytest.approx(-0.25, abs=0.08)  # the car is left of the middle


def test_a_dashed_line_is_found_too(view):
    lanes = find_lanes(road_picture([-1.8, 1.9], dashed=True), view)
    assert lanes.left is not None and lanes.right is not None
    assert lanes.right.at_m == pytest.approx(1.9, abs=0.1)


def test_no_lines_no_lanes_and_a_wheel_on_one_line(view):
    empty = find_lanes(road_picture([]), view)
    assert empty.left is None and empty.right is None and empty.offset_m is None
    on = find_lanes(road_picture([-0.2]), view)  # the car sits on a line
    assert (on.left is None) != (on.right is None)
    assert nearest(on) == pytest.approx(-0.2, abs=0.1)


def test_the_finder_works_on_the_crop_as_live(view):
    image = road_picture([-1.6, 2.1])
    x0, y0 = 388, 80  # your crop (calibration 708 / 467)
    crop_view = TopView(F, HORIZON - y0, CENTER - x0, H)
    lanes = find_lanes(np.ascontiguousarray(image[y0 : y0 + 640, x0 : x0 + 640]), crop_view)
    assert lanes.left.at_m == pytest.approx(-1.6, abs=0.08)
    assert lanes.right.at_m == pytest.approx(2.1, abs=0.08)


# --- the rule, on what the finder measured on drive42 ---------------------------------------

# drive42 372-377 s (the road video: a lane change to the left): (s, left, right) in metres
LANE_CHANGE = [(0.16, -1.96, None), (0.56, -2.12, None), (0.96, -2.75, None),
               (1.36, -2.70, None), (1.76, -2.38, None), (2.16, -1.93, None),
               (2.36, -1.68, None), (2.56, -1.47, None), (2.76, -1.30, None),
               (2.96, -1.18, None), (3.16, -1.07, None), (3.36, -0.95, None),
               (3.56, -0.84, None), (3.76, -0.64, None), (3.96, -0.48, None),
               (4.16, -4.20, -0.32), (4.36, -4.03, -0.17), (4.56, -3.91, 0.01),
               (4.76, -3.81, 0.14), (4.96, -3.48, 0.30), (5.16, -3.59, 0.46),
               (5.36, -3.38, 0.64), (5.56, -3.17, 0.77), (5.76, -3.00, 0.90),
               (5.96, -2.93, 1.04), (6.16, -2.82, 1.21), (6.36, -2.69, 1.39),
               (6.56, -2.57, 1.50), (6.96, -2.39, 1.72), (7.56, -2.15, 1.80)]  # fmt: skip


def lanes(left, right):
    return Lanes(None if left is None else LaneLine(left, 0.0, 5),
                 None if right is None else LaneLine(right, 0.0, 5))  # fmt: skip


def feed(rule, seq, speed=90.0, start=0.0):
    out = []
    for t, left, right in seq:
        out += rule.update(start + t, lanes(left, right), speed)
    return out


def steady(seconds, left=-1.9, right=1.9, step=0.2):
    return [(i * step, left, right) for i in range(int(seconds / step))]


def test_a_lane_change_is_not_an_event():
    rule = LaneRule()
    out = feed(rule, steady(2) + [(2 + t, a, b) for t, a, b in LANE_CHANGE])
    assert rule.events == [] and rule.lane_changes == 1
    assert out == ["lane change to the left (no event)"]


def test_a_drift_over_the_line_and_back_is_a_lane_departure():
    rule = LaneRule()
    drift = [
        -1.6,
        -1.2,
        -0.9,
        -0.7,
        -0.6,
        -0.55,
        -0.55,
        -0.6,
        -0.6,
        -0.65,
        -0.7,
        -0.75,
        -0.9,
        -1.1,
        -1.4,
        -1.7,
    ]  # fmt: skip (part 6b: on the line 1.5 s or more)
    seq = (
        steady(2)
        + [(2 + 0.2 * i, x, x + 3.8) for i, x in enumerate(drift)]
        + [(6 + t, a, b) for t, a, b in steady(2)]
    )
    out = feed(rule, seq)
    assert len(rule.events) == 1 and rule.lane_changes == 0
    e = rule.events[0]
    assert e.kind == LANE_DEPARTURE and e.side == "left" and e.how == "drifted over and back"
    assert (
        e.severity == "info" and "a wheel up to 35 cm over the line" in e.line()
    )  # the median of 3: 0.55 m
    assert any(LANE_DEPARTURE in x for x in out)


def test_riding_the_line_for_5_seconds_is_a_lane_departure():
    """Part 6: 5 s (was 3): send40 drive112 1289 s, a slow lane change, was 3-4 s on it."""
    rule = LaneRule(sound=True)
    approach = [(1 + 0.2 * i, -2.6 - 0.2 * i, 1.9 - 0.2 * i) for i in range(8)]  # 1.9 -> 0.5
    ride = [(2.6 + 0.2 * i, -3.3, 0.5) for i in range(30)]  # then sits on it for 6 s
    feed(rule, steady(1) + approach + ride)
    assert len(rule.events) == 1 and rule.events[0].how == "rode the line 5 s"
    assert rule.events[0].side == "right" and rule.events[0].severity == "warning"


# drive45 1744.8-1749.0 s at 103 km/h (the road video: a lane change to the left). The
# crossing line and the old right line are not a lane's width apart while it happens.
LANE_CHANGE_45 = [(0.0, -1.71, 2.10), (0.2, -1.57, 2.09), (0.4, -1.41, 2.07), (0.6, -1.24, 2.15),
                  (0.8, -1.04, 2.23), (1.0, -0.83, 2.31), (1.2, -0.65, 2.37), (1.4, -0.43, 2.30),
                  (1.6, -0.26, 2.31), (1.8, -0.05, 2.29), (2.0, 0.12, 2.26), (2.2, 0.28, 2.22),
                  (2.4, 0.47, 2.21), (2.6, None, 0.62), (2.8, -3.11, 0.74), (3.0, -3.00, 0.88),
                  (3.2, -2.92, 0.48), (3.4, -2.75, 0.72), (3.6, -2.59, 1.72), (3.8, -2.64, 1.77),
                  (4.0, -2.59, 1.84), (4.2, -2.46, 1.86)]  # fmt: skip


def test_a_lane_change_at_highway_speed_is_not_an_event():
    """Part 4 called this LANE_DEPARTURE: its width check dropped the crossing line."""
    rule = LaneRule()
    out = feed(rule, steady(2, -1.8, 2.1) + [(2 + t, a, b) for t, a, b in LANE_CHANGE_45], 103.0)
    assert rule.events == [] and rule.lane_changes == 1
    assert out == ["lane change to the left (no event)"]


def test_one_wrong_look_never_makes_an_event():
    """drive42 1541 s: the right line jumped to 0.45 m for one look (a car's edge)."""
    rule = LaneRule()
    jumps = [(2.0, -1.86, 0.45), (2.2, -1.90, 1.98), (2.4, -1.81, 0.93), (2.6, -1.80, 2.26)]
    seq = steady(2, -1.8, 2.0) + jumps + [(3 + t, a, b) for t, a, b in steady(2)]
    feed(rule, seq)
    assert rule.events == []


def test_slow_or_without_speed_nothing_is_judged():
    drift = [(2 + 0.2 * i, x, x + 3.8) for i, x in enumerate([-1.6, -1.0, -0.6, -0.6, -1.0, -1.6])]
    for speed in (65.0, None):  # 70 km/h since the drive45 check (an on-ramp at 60)
        rule = LaneRule()
        for t, a, b in steady(2) + drift:
            rule.update(t, lanes(a, b), speed)
        assert rule.events == []
    assert "never above 70 km/h" in LaneRule().summary()


def test_the_event_record_and_the_book():
    e = LaneEvent(1, 10.0, 11.6, "left", "drifted over and back", 0.55, 95.0)
    r = e.record()
    assert r["condition"] == LANE_DEPARTURE and r["severity"] == "info" and r["alerts"] == []
    book = RoadEventBook()
    book.add(e)
    assert book.summary() == "LANE_DEPARTURE 1 (R1-R1, recorded only)"
    loud = LaneEvent(2, 20.0, 21.0, "right", "drifted over and back", 0.6, 95.0, severity="warning")
    book.add(loud)
    assert "LANE_DEPARTURE sounds" in book.summary()


# --- live: the crop, the log, the report; the replay; the drive -----------------------------


def test_the_live_road_model_finds_the_lanes(tmp_path):
    share = CropShare.create()
    calibration = RoadCalibration(camera_height_m=H, horizon_y=HORIZON, center_x=CENTER)

    class Nothing:
        def detect(self, image):
            class R:
                detections = []
                timings_ms = {"model": 5.0}

            return R()

    prefix = tmp_path / "rec" / "drive8"
    live = LiveRoad(share, Nothing(), calibration, prefix)
    share.set_lens("wide")
    live.set_zero(0)
    image = road_picture([-1.7, 2.0])
    for k in range(10):
        t = k * 0.25
        share.write(image, k + 1, int(t * 1e9), 388, 80)
        assert live.after_models(k * 0.2502, k * 0.2502 + 0.03, False, 0, int(t * 1e9))
        deadline = time.monotonic() + 2
        while live.lane.busy and time.monotonic() < deadline:
            time.sleep(0.001)
        live.take(95.0, t + 0.05)
    live.finish(3.0)
    live.close()
    share.close()
    rows = list(csv.DictReader(prefix.with_name("drive8_lanes.csv").open()))
    assert len(rows) == 10
    assert float(rows[0]["left_m"]) == pytest.approx(-1.7, abs=0.1)
    assert float(rows[0]["width_m"]) == pytest.approx(3.7, abs=0.15)
    report = dict(live.report_rows())
    assert report["Lanes"].startswith("0 lane departures, 0 lane changes")
    assert "a lane line seen in 100 %" in report["Lanes"] and "ms a look" in report["Lanes"]
    # the replay of the live log gives the same
    with prefix.with_name("drive8_signals.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "speed_kmh", "vehicle"])
        w.writerows([[f"{k / 30:.3f}", 95, "LIVE"] for k in range(120)])
    assert lane_replay.main(["drive8", "--folder", str(prefix.parent), "--log"]) == 0


def test_the_replay_on_a_recorded_road_video(tmp_path, capsys):
    folder = tmp_path / "rec"
    video = folder / "drive6_road"
    video.mkdir(parents=True)
    out = cv2.VideoWriter(str(video / "seg_00000.mkv"), cv2.VideoWriter_fourcc(*"MJPG"), 15,
                          (1280, 720))  # fmt: skip
    if not out.isOpened():
        pytest.skip("no video writer here")
    image = road_picture([-1.7, 2.0])
    for _ in range(45):
        out.write(image)
    out.release()
    with (video / "frames.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "segment", "t"])
        w.writerows([[k, 0, f"{k / 15:.3f}"] for k in range(45)])
    (video / "camera.json").write_text(json.dumps({"model": "imx708_wide"}))
    with (folder / "drive6_signals.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "speed_kmh", "vehicle"])
        w.writerows([[f"{k / 30:.3f}", 95, "LIVE"] for k in range(90)])
    cal = tmp_path / "cal.json"
    c = RoadCalibration(camera_height_m=H, horizon_y=HORIZON, center_x=CENTER)
    c.use_lens("wide")
    cal.write_text(json.dumps(c.to_json()))
    code = lane_replay.main(["drive6", "--folder", str(folder), "--calibration", str(cal)])
    text = capsys.readouterr().out
    width = float(text.split("Lane width  : median ")[1].split(" m")[0])
    assert code == 0 and 3.55 <= width <= 3.85
    assert "0 lane departures" in text
    assert lane_replay.main(["drive5", "--folder", str(folder)]) == 1


def test_the_lane_sound_has_its_words():
    assert RoadAlertSound("none").message(LANE_DEPARTURE).text == LANE_PHRASE


@pytest.mark.parametrize("choice", ["record", "sound"])
def test_a_lane_departure_in_a_drive(tmp_path, capsys, monkeypatch, choice):
    said = []
    monkeypatch.setattr(RoadAlertSound, "message", lambda self, kind="": said.append(kind))
    real = road_lane.LiveRoad.take

    def take(self, speed, t=None):
        lines = real(self, speed, t)
        if t is not None and t > 6.0 and not self.lanes.events:
            severity = "warning" if self.lanes.sound else "info"
            self.lanes.events.append(
                LaneEvent(
                    1, t - 1, t, "left", "drifted over and back", 0.5, 95.0, severity=severity
                )
            )
        return lines

    monkeypatch.setattr(road_lane.LiveRoad, "take", take)
    prefix = tmp_path / "rec" / "drive9"
    args = ["--simulated", "--vehicle", "scripted", "--audio", "none", "--seconds", "14",
            "--prefix", str(prefix), "--road", "on", "--road-min-free-gb", "0",
            "--clip-before", "2", "--clip-after", "2", "--lane-alerts", choice]  # fmt: skip
    assert driver_monitor.main(args) in (0, 1)
    out = capsys.readouterr().out
    if choice == "record":
        assert (
            "Lanes         : LANE_DEPARTURE recorded only (--lane-alerts sound to hear it)" in out
        )
        assert "road: R1 = LANE_DEPARTURE (recorded only)" in out and said == []
    else:
        assert "Lanes         : LANE_DEPARTURE sounds - tone (tone only)" in out
        assert "road: R1 = LANE_DEPARTURE (sound)" in out and said == [LANE_DEPARTURE]
    assert "clip: LANE_DEPARTURE (#R1)" in out
    assert "Lanes             : " in out
