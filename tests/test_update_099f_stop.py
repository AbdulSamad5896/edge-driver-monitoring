"""0.9.9 part 3: stop signs and rolling stops (with a sound), and the small fixes - no second
greeting for the same driver, "Driving for" on the live page in car mode, the safe shutdown
by hand, and a test that no longer reads the Pi's own road calibration."""

import csv
import json
import time

import numpy as np
import pytest

from dms import driver_monitor, stop_replay
from dms import ups_watch as uw
from dms.driver_id import DriverIdSession
from dms.face_id import Identity, IdSettings, IdStatus
from dms.object_detection import ObjectDetection
from dms.object_labels import kind_of
from dms.preview import PAGE_HTML
from dms.road_alerts import STOP_PHRASE, RoadAlertSound
from dms.road_events import RoadEventBook
from dms.road_geometry import RoadCalibration
from dms.road_lane import LiveRoad, SpareLane
from dms.road_share import CropShare
from dms.stop_signs import (
    ROLLING_STOP,
    SignColour,
    SignLook,
    StopEvent,
    StopRule,
    StopSettings,
    sign_colour,
    sign_distance,
    why_not,
)

RED = SignColour(0.7, 2.0)
ORANGE = SignColour(0.9, 18.0)
F, CENTER = 546.0, 708.0  # the wide lens; the middle column of the saved calibration


def box_at(distance_m, x=900.0):
    """A 75 cm stop sign this far ahead (its width in pixels from the distance)."""
    w = F * 0.75 / distance_m
    return (x, 400.0, x + w, 400.0 + w)


def approach(rule, speeds, sign_from=0.0, sign_for=3.0, start_m=30.0, colour=RED, score=0.8,
             x=900.0, step=0.2):  # fmt: skip
    """Drive past one stop sign: speeds = km/h each second (the measured shape); the sign is
    seen from sign_from for sign_for seconds, 5 looks a second. Returns the lines."""
    lines = []
    gone = 0.0
    for i in range(int(len(speeds) / step)):
        t = i * step
        v = speeds[min(int(t), len(speeds) - 1)]
        if sign_from <= t < sign_from + sign_for:
            ahead = start_m - gone
            if ahead > 4:
                look = SignLook(t, score, box_at(ahead, x), colour)
                lines += rule.look(t, [look], v)
        lines += rule.speed(t + 0.01, v)
        gone += v / 3.6 * step
    return lines


# --- the rule, on the boxes and speeds measured on your drives ----------------------------------

# (seconds, score, x1, x2) of each stop-sign look, and the OBD speed each second, from 2 s
# before the first look. drive42 345 s: the road video shows the sign; lowest speed 7 km/h.
DRIVE42_345 = [22, 22, 22, 24, 24, 23, 23, 21, 16, 11, 8, 7, 10, 14, 14, 19, 21, 23, 23, 25]
LOOKS42 = [(1.97, 0.34, 766, 778), (2.17, 0.35, 770, 781), (2.57, 0.59, 775, 786),
           (3.17, 0.35, 774, 787), (3.57, 0.58, 768, 782), (3.77, 0.58, 763, 778),
           (3.97, 0.65, 759, 775), (4.17, 0.73, 757, 774), (4.37, 0.74, 756, 774),
           (4.57, 0.77, 757, 776), (4.77, 0.91, 761, 781), (4.97, 0.81, 767, 789),
           (5.17, 0.73, 777, 801), (5.37, 0.82, 791, 817), (5.57, 0.82, 809, 837),
           (5.77, 0.82, 829, 861), (5.97, 0.83, 854, 890), (6.17, 0.89, 886, 929),
           (6.37, 0.83, 924, 975), (6.57, 0.63, 976, 986)]  # fmt: skip
# drive45 828 s: slowing down all the way, 0 km/h about 30 m after the last good look.
DRIVE45_828 = [18, 20, 20, 22, 21, 22, 21, 21, 21, 19, 16, 12, 8, 4, 3, 3, 0, 6, 8, 8, 10]
LOOKS45 = [(1.47, 0.48, 521, 529), (2.07, 0.43, 545, 554), (3.27, 0.44, 604, 614),
           (4.2, 0.49, 660, 672), (4.4, 0.58, 671, 684), (4.54, 0.7, 679, 692),
           (5.27, 0.67, 723, 739), (5.47, 0.61, 734, 752), (5.6, 0.68, 743, 761),
           (6.34, 0.65, 788, 812), (6.47, 0.67, 796, 822), (6.67, 0.76, 810, 838),
           (6.87, 0.75, 827, 857), (7.4, 0.77, 885, 931), (7.6, 0.73, 923, 960)]  # fmt: skip


def replay(rule, speeds, looks, crop_x, colour=RED, step=1 / 30):
    """Feed the looks and a speed each driver picture (30 a second), in time order."""
    lines, pending = [], list(looks)
    for i in range(int(len(speeds) / step)):
        t = i * step
        while pending and pending[0][0] <= t:
            lt, score, x1, x2 = pending.pop(0)
            box = (float(x1), 400.0, float(x2), 400.0 + x2 - x1)
            cut = x1 <= crop_x + 2 or x2 >= crop_x + 640 - 2
            lines += rule.look(lt, [SignLook(lt, score, box, colour, cut)], speeds[int(lt)])
        lines += rule.speed(t, speeds[int(t)])
    return lines


def test_the_rolling_stop_seen_on_the_road_video_is_a_rolling_stop():
    rule = StopRule(F, 667.0)  # drive42's calibration: middle column 667, crop from 347
    lines = replay(rule, DRIVE42_345, LOOKS42, 347)
    assert any("stop sign ahead" in x for x in lines)
    assert len(rule.events) == 1 and rule.full_stops == 0
    e = rule.events[0]
    assert e.kind == ROLLING_STOP and e.min_speed_kmh == 7 and e.approach_kmh == 22
    assert "lowest 7 km/h" in e.line()


def test_a_slow_approach_that_ends_at_0_is_a_full_stop():
    """drive45 828 s: still slowing down near the sign - the rule waits for the stop."""
    rule = StopRule(F, 640.0)  # before 2026-11-30: middle column 640, crop from 320
    replay(rule, DRIVE45_828, LOOKS45, 320)
    assert rule.events == [] and rule.full_stops == 1
    assert rule.ignored.get("left side", 0) >= 3  # its first looks were left of the middle


def test_stopped_in_the_queue_before_the_sign_is_a_full_stop():
    """drive42 303 s: stopped 14 m before the sign behind other cars, then went through."""
    speeds = [26, 25, 22, 15, 6, 3, 3, 0, 3, 5, 7, 7, 9, 9, 9, 10, 10, 12, 14, 18, 21, 25]
    rule = StopRule(F, CENTER)
    approach(rule, speeds, start_m=38.0, sign_for=12.0)
    assert rule.events == [] and rule.full_stops == 1


def test_looks_that_do_not_count():
    s = StopSettings()
    assert why_not(SignLook(0, 0.2, box_at(20), RED), CENTER, s) == "weak"
    # part 6: 0.25-0.35 counts only when measured red (it follows the sign, never confirms)
    assert why_not(SignLook(0, 0.3, box_at(20), RED), CENTER, s) is None
    assert why_not(SignLook(0, 0.3, box_at(20), None), CENTER, s) == "weak"
    assert why_not(SignLook(0, 0.3, box_at(20), ORANGE), CENTER, s) == "weak"
    assert why_not(SignLook(0, 0.8, box_at(20, x=300.0), RED), CENTER, s) == "left side"
    assert why_not(SignLook(0, 0.8, box_at(20), ORANGE), CENTER, s) == "not red"
    assert why_not(SignLook(0, 0.8, box_at(20), SignColour(0.02, 1.0)), CENTER, s) == "not red"
    assert why_not(SignLook(0, 0.8, box_at(20), None), CENTER, s) is None  # old drives


@pytest.mark.parametrize("colour", [ORANGE, SignColour(0.01, 0.0)])
def test_orange_work_signs_and_hazy_far_boxes_never_sound(colour):
    rule = StopRule(F, 667.0)
    replay(rule, DRIVE42_345, LOOKS42, 347, colour=colour)
    assert rule.events == [] and rule.ignored["not red"] >= 10


def test_a_sign_seen_at_highway_speed_is_not_ours():
    """drive42 593 s: an orange work-zone sign at 77 km/h that looked red at sunset."""
    rule = StopRule(F, CENTER)
    approach(rule, [77] * 15, start_m=30.0, sign_for=2.0)
    assert rule.events == [] and rule.too_fast == 1
    assert "seen above 60 km/h 1" in rule.summary()


def test_two_looks_or_a_weak_sign_are_not_enough():
    rule = StopRule(F, 667.0)
    replay(rule, DRIVE42_345, LOOKS42[6:7], 347)  # 1 look only (2 are enough since part 5)
    assert rule.events == [] and rule.full_stops == 0
    rule = StopRule(F, 667.0)
    weak = [(t, min(score, 0.45), x1, x2) for t, score, x1, x2 in LOOKS42]
    replay(rule, DRIVE42_345, weak, 347, colour=None)  # never 0.5, colour not measured
    assert rule.events == []  # (part 6: measured red, two such looks are enough)


def test_no_speed_no_verdict():
    rule = StopRule(F, CENTER)
    lines = []
    for i in range(150):
        t = i * 0.2
        if t < 3:
            lines += rule.look(t, [SignLook(t, 0.8, box_at(20 - t), RED)], None)
        lines += rule.speed(t + 0.01, None)
    assert rule.events == [] and rule.not_judged == 1
    assert any("not judged" in x for x in lines)


def test_one_sign_one_verdict():
    rule = StopRule(F, 667.0)
    replay(rule, DRIVE42_345 + [25] * 10, LOOKS42, 347)
    # still in view right after the verdict (the cooldown): not a second sign
    t = rule._last_t
    rule.look(t + 0.5, [SignLook(t + 0.5, 0.9, box_at(6.0), RED)], 25.0)
    rule.speed(t + 1.0, 25.0)
    assert len(rule.events) == 1


def test_the_sign_distance_from_its_size():
    s = StopSettings()
    assert sign_distance(SignLook(0, 0.8, box_at(20.0)), F, s) == pytest.approx(20.0)
    assert sign_distance(SignLook(0, 0.8, box_at(20.0), cut=True), F, s) is None


def test_the_colour_of_a_box():
    image = np.full((100, 200, 3), 128, np.uint8)
    image[10:50, 10:50] = (0, 0, 200)  # BGR red
    image[10:50, 110:150] = (0, 140, 255)  # BGR orange
    red = sign_colour(image, (10, 10, 50, 50))
    orange = sign_colour(image, (110, 10, 150, 50))
    grey = sign_colour(image, (60, 60, 100, 90))
    s = StopSettings()
    assert red.is_red(s) and abs(red.hue) <= 2
    assert not orange.is_red(s) and orange.hue > 10
    assert grey.colourful == 0 and not grey.is_red(s)
    assert sign_colour(image, (5, 5, 6, 6)).colourful == 0  # too small to say


def test_the_event_record_and_the_road_book():
    e = StopEvent(1, 100.0, 108.0, 7.0, 22.0, 8.0, 18, 0.91)
    r = e.record()
    assert r["condition"] == ROLLING_STOP and r["severity"] == "warning"
    assert r["min_speed_kmh"] == 7.0 and r["alerts"] == ["sound"]
    book = RoadEventBook()
    book.add(e)
    text = "ROLLING_STOP 1 (R1-R1, - ROLLING_STOP sounds, the others recorded only)"
    assert book.summary() == text


# --- the live road model: colour measured on the crop, the log, the report --------------------


def test_the_live_road_model_judges_a_stop_sign(tmp_path):
    share = CropShare.create()
    calibration = RoadCalibration(camera_height_m=1.28, horizon_y=467.0, center_x=708.0)
    x0, y0 = 388, 80
    distances = iter([30, 28, 26, 24, 22, 20, 18, 16, 14, 12] + [0] * 1000)
    state = {"box": None}

    class Signs:
        def detect(self, image):
            d = next(distances)
            box = box_at(d, 900.0) if d else None
            state["box"] = box

            class R:
                detections = [] if box is None else [ObjectDetection(
                    "stop sign", kind_of("stop sign"), 0.8,
                    (box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0))]  # fmt: skip
                timings_ms = {"model": 10.0}

            return R()

    prefix = tmp_path / "rec" / "drive7"
    live = LiveRoad(share, Signs(), calibration, prefix)
    share.set_lens("wide")
    live.set_zero(0)
    lines = []
    image = np.full((720, 1280, 3), 90, np.uint8)
    image[380:520, 880:1000] = (0, 0, 210)  # the red sign, wherever its box is
    speeds = DRIVE42_345 + [25] * 10
    for k in range(len(speeds) * 5):
        t = k * 0.2
        share.write(image, k + 1, int(t * 1e9), x0, y0)
        assert live.after_models(k * 0.2002, k * 0.2002 + 0.03, False, 0, int(t * 1e9))
        deadline = time.monotonic() + 2
        while live.lane.busy and time.monotonic() < deadline:
            time.sleep(0.001)
        lines += live.take(float(speeds[k // 5]), t + 0.05)
    events = live.new_events()
    live.finish(t)
    live.close()
    share.close()
    assert [e.kind for e in events] == [ROLLING_STOP]
    assert any("road: ROLLING_STOP" in x for x in lines)
    rows = list(csv.DictReader(prefix.with_name("drive7_stop_signs.csv").open()))
    assert len(rows) == 10 and float(rows[0]["colourful"]) > 0.5
    assert all(r["counted"] == "yes" for r in rows) and abs(float(rows[0]["hue"])) <= 2
    report = dict(live.report_rows())
    assert report["Stop signs"].startswith("1 passed: 0 full stops, 1 rolling")
    # the replay reads the same files (+ the speeds) and finds the same
    with prefix.with_name("drive7_signals.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "speed_kmh", "vehicle"])
        for k in range(len(speeds) * 30):
            w.writerow([f"{k / 30:.3f}", speeds[k // 30], "LIVE"])
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps(calibration.to_json()))
    assert stop_replay.main(["drive7", "--folder", str(prefix.parent), "--calibration",
                             str(cal)]) == 0  # fmt: skip


def test_the_replay_says_when_a_drive_has_no_colours(tmp_path, capsys):
    folder = tmp_path / "rec"
    folder.mkdir()
    with (folder / "drive3_road_objects.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "picture", "label", "score", "x1", "y1", "x2", "y2", "dist_m",
                    "width_dist_m", "in_lane"])  # fmt: skip
        gone = 0.0
        for k in range(25):
            t = k * 0.2
            b = box_at(40.0 - gone)
            w.writerow([f"{t:.3f}", k, "stop sign", "0.80", *(f"{v:.0f}" for v in b), "", "", 0])
            gone += DRIVE42_345[int(t)] / 3.6 * 0.2
    with (folder / "drive3_signals.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "speed_kmh", "vehicle"])
        for k in range(len(DRIVE42_345) * 30):
            w.writerow([f"{k / 30:.3f}", DRIVE42_345[k // 30], "LIVE"])
    cal = tmp_path / "cal.json"
    calibration = RoadCalibration(camera_height_m=1.28, center_x=708.0)
    calibration.use_lens("wide")
    cal.write_text(json.dumps(calibration.to_json()))
    assert stop_replay.main(["drive3", "--folder", str(folder), "--calibration", str(cal),
                             "--crop-x", "388"]) == 0  # fmt: skip
    out = capsys.readouterr().out
    assert "not logged - this drive is older" in out
    assert "ROLLING_STOP: no full stop at the stop sign - lowest 7 km/h" in out
    assert stop_replay.main(["drive4", "--folder", str(folder)]) == 1


def test_the_spare_lane_measures_the_colour_of_stop_signs():
    share = CropShare.create()
    image = np.full((720, 1280, 3), 90, np.uint8)
    image[400:440, 900:940] = (0, 0, 210)

    class One:
        def detect(self, crop):
            class R:
                detections = [
                    ObjectDetection(
                        "stop sign",
                        kind_of("stop sign"),
                        0.8,
                        (900 - 388, 400 - 80, 940 - 388, 440 - 80),
                    )
                ]
                timings_ms = {"model": 1.0}  # fmt: skip

            return R()

    lane = SpareLane(share, One())
    share.write(image, 1, 0, 388, 80)
    assert lane.start(time.perf_counter() + 1)
    deadline = time.monotonic() + 2
    while lane.busy and time.monotonic() < deadline:
        time.sleep(0.001)
    (look,) = lane.take()
    lane.close()
    share.close()
    colour = look.sign_colours[(900.0, 400.0, 940.0, 440.0)]
    assert colour.is_red(StopSettings())


# --- the sound ---------------------------------------------------------------------------------


def test_the_stop_sound_without_a_voice_is_the_tone(tmp_path):
    sound = RoadAlertSound("none", folder=tmp_path)
    m = sound.message()
    assert m.text == STOP_PHRASE and 0.3 < m.duration_s < 0.6
    assert sound.describe() == "tone (tone only)"


def test_your_own_recording_is_used_first(tmp_path):
    from dms.wav_audio import RATE, Sound, write_wav

    write_wav(tmp_path / "voice_rolling_stop.wav", Sound(np.full(RATE, 0.3, np.float32)))
    sound = RoadAlertSound("espeak", folder=tmp_path)
    assert sound.message().duration_s > 1.4  # tone + gap + 1 s of voice
    assert "your recording" in sound.describe()


def test_a_rolling_stop_in_a_drive_sounds_and_gets_its_clips(tmp_path, capsys, monkeypatch):
    """A simulated drive has no real stop sign: one is decided at 6 s, then everything that
    follows is the real code - the road number, the sound, the clips, the files."""
    from dms import stop_signs

    said = []
    monkeypatch.setattr(RoadAlertSound, "message",
                        lambda self, kind="": said.append(1) or "message")  # fmt: skip
    real = stop_signs.StopRule.speed

    def speed(self, t, v):
        lines = real(self, t, v)
        if t > 6.0 and not self.events:
            self.events.append(StopEvent(1, 5.0, t, 9.0, 24.0, 10.0, 6, 0.9))
            lines.append(self.events[-1].line())
        return lines

    monkeypatch.setattr(stop_signs.StopRule, "speed", speed)
    prefix = tmp_path / "rec" / "drive9"
    code = driver_monitor.main(
        ["--simulated", "--vehicle", "scripted", "--audio", "none", "--seconds", "14",
         "--prefix", str(prefix), "--road", "on", "--road-min-free-gb", "0",
         "--clip-before", "2", "--clip-after", "2"]
    )  # fmt: skip
    out = capsys.readouterr().out
    assert code in (0, 1)
    assert "Stop signs    : ROLLING_STOP sounds - tone (tone only)" in out
    assert "road: R1 = ROLLING_STOP (sound)" in out and said == [1]
    assert "clip: ROLLING_STOP (#R1)" in out
    records = [json.loads(x) for x in
               prefix.with_name("drive9_road_events.jsonl").read_text().splitlines()]  # fmt: skip
    assert records[0]["condition"] == ROLLING_STOP and records[0]["severity"] == "warning"
    assert "Stop signs        : " in out
    assert "ROLLING_STOP sounds" in out.split("Road events")[-1]


# --- the small fixes -----------------------------------------------------------------------------


class FakeIdentifier:
    def __init__(self, decisions):
        self.decisions = []
        self._next = list(decisions)

    def offer(self, t, image, face, speed):
        if self._next:
            d = self._next.pop(0)
            self.decisions.append(d)
            return d
        return None

    def best_faces(self):
        return []


class FakeSpeaker:
    engine = "none"

    def __init__(self):
        self.said = []

    def say(self, text):
        self.said.append(text)

    def ready(self):
        return []


def test_the_same_driver_found_again_is_not_greeted_again(tmp_path):
    abdul = Identity(IdStatus.KNOWN, "d1", "Abdul", "Abdul", 0.88, 0.25, 1.0, 5, 1.3, 1.3)
    again = Identity(IdStatus.KNOWN, "d1", "Abdul", "Abdul", 0.88, 0.25, 1.0, 5, 4.8, 173.4)
    nouman = Identity(IdStatus.KNOWN, "d2", "Nouman", "Nouman", 0.8, 0.2, 1.0, 5, 2.0, 300.0)
    speaker = FakeSpeaker()
    session = DriverIdSession(FakeIdentifier([abdul, again, nouman]), speaker, None, tmp_path)
    lines = []
    for t in (1.3, 173.4, 300.0):
        lines += session.update(t, None, None, 0.0, None)
    assert len(speaker.said) == 2  # Abdul once, then Nouman (a real new driver)
    assert "Abdul" in speaker.said[0] and "Nouman" in speaker.said[1]
    assert any("the same driver again - not greeted a second time" in x for x in lines)


def test_the_seat_must_look_empty_for_a_minute():
    assert IdSettings().swap_empty_s == 60.0


def test_the_live_page_shows_driving_for_in_car_mode():
    assert "const CAR_MODE_S = 6 * 3600;" in PAGE_HTML
    assert '"Driving for"' in PAGE_HTML and 'id="tlabel"' in PAGE_HTML


class Bus:
    def __init__(self, powered):
        self.regs = {0x03: 0x03, 0x02: 0x20 if powered else 0}
        v = 5100 if powered else 0
        ma = 250 if powered else (-600 & 0xFFFF)
        for i, value in enumerate((v, 0, 0)):
            self.regs[0x10 + 2 * i], self.regs[0x11 + 2 * i] = value & 0xFF, value >> 8
        for i, value in enumerate((15800, ma, 60)):
            self.regs[0x20 + 2 * i], self.regs[0x21 + 2 * i] = value & 0xFF, value >> 8

    def read(self, register, count):
        return bytes(self.regs.get(register + i, 0) for i in range(count))


def test_the_safe_shutdown_by_hand_only_on_batteries():
    said, acted = [], []
    assert uw.shutdown_now(Bus(True), said.append, act=lambda: acted.append(1)) == 1
    assert not acted and any("NOT shut down: car power is ON" in s for s in said)
    assert uw.shutdown_now(Bus(False), said.append, act=lambda: acted.append(1)) == 0
    assert acted == [1]


def test_the_safe_shutdown_by_hand_needs_root(capsys, monkeypatch):
    monkeypatch.setattr(uw, "I2cBus", lambda bus: type("B", (), {"close": lambda self: None})())
    monkeypatch.setattr(uw.os, "geteuid", lambda: 1000)
    assert uw.main(["--shutdown"]) == 1
    assert "--shutdown must run as root (sudo)" in capsys.readouterr().err
