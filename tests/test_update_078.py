"""Automated tests for update 0.7.8 (drives 8 to 11 and 91), except the driver lock
(test_driver_lock.py) and the calibrated seat (test_calibrate.py):

    smoking reminders    only with a cigarette seen in the last 5 s
    belt and hand        a cigarette / phone in front of the chest is not an unbuckled belt
    resting postures     head back on the headrest, chin down with the eyes up
    eye alarms           microsleep and drowsy recorded only (silent) in the car
    eye pictures         cutting, the eye model through OpenCV, saving them while driving
    eye_collect          the labelled eye sessions
    power-cut safety     safe files, pictures at once, a checkpoint when the car is off
"""

import csv
import json

import cv2
import numpy as np
import pytest
from tiny_onnx import eye_model_bytes

from dms import driver_monitor as dm
from dms import eye_collect, eye_state
from dms.behaviours import (
    NOT_AVAILABLE,
    BehaviourSettings,
    BehaviourState,
    BeltJudge,
    EvidenceSettings,
    EvidenceTracker,
)
from dms.distraction import AttentionSettings, AttentionTracker
from dms.driver_state import Condition, MonitorSettings, eye_ratio, fresh_conditions, phone_near
from dms.event_engine import EventEngine
from dms.event_rules import EventSettings, Severity
from dms.eye_state import (
    SAVE_SIZE,
    EyeCrops,
    EyeModelError,
    EyePictureSaver,
    EyeStateModel,
    eye_crop,
    load_eye_model,
    side_by_side,
)
from dms.face_landmarks import LEFT_EYE, RIGHT_EYE
from dms.face_metrics import FaceMeasurements
from dms.head_pose import HeadPose
from dms.safe_files import write_bytes_safely, write_image_safely, write_safely
from dms.vehicle import VehicleSample, VehicleStatus

FPS = 30


# --- smoking reminders -------------------------------------------------------------------


def test_the_evidence_says_how_long_ago_it_was_seen():
    tracker = EvidenceTracker(EvidenceSettings(30.0, 0.06, 0.02, 20.0, 0.35))
    assert tracker.update(0.0, False).seen_ago_s is None  # never seen
    assert tracker.update(1.0, True).seen_ago_s == 0.0
    assert tracker.update(4.5, False).seen_ago_s == pytest.approx(3.5)
    assert tracker.update(5.0, None).seen_ago_s == pytest.approx(4.0)  # can't tell: ages on


def smoking(ago):
    cigarette = (
        NOT_AVAILABLE if ago is None else NOT_AVAILABLE.__class__(True, False, 0.1, True, ago)
    )
    return BehaviourState(NOT_AVAILABLE, cigarette, NOT_AVAILABLE, (), (), None, None)


def test_smoking_is_fresh_only_with_a_cigarette_in_the_last_5_s():
    settings = MonitorSettings()
    assert fresh_conditions(settings, smoking(2.0)) == {Condition.SMOKING}
    assert fresh_conditions(settings, smoking(5.0)) == {Condition.SMOKING}
    assert fresh_conditions(settings, smoking(6.0)) == frozenset()
    assert fresh_conditions(settings, smoking(None)) == frozenset()


def run_smoking(fresh_until, end=60.0, fresh=True):
    """SMOKING on from 0 to `end` at 50 km/h; the cigarette seen until `fresh_until`."""
    engine = EventEngine()
    t = 0.0
    while t < end:
        seen = frozenset({Condition.SMOKING}) if t <= fresh_until else frozenset()
        engine.update(t, frozenset({Condition.SMOKING}), 50.0, fresh=seen if fresh else None)
        t += 1 / FPS
    return [round(a.t) for a in engine.alerts]


def test_drive_8_no_smoking_reminder_after_the_last_puff():
    """The cigarette was last seen at 30 s; the 30 s window kept SMOKING on to 60 s."""
    assert run_smoking(30.0, fresh=False) == [0, 25, 50]  # before: a reminder at 50 s
    assert run_smoking(30.0) == [0, 25]  # now: none in the tail


def test_a_reminder_waits_for_the_next_sighting():
    engine = EventEngine()
    alerts = []
    for n in range(round(60 * FPS)):
        t = n / FPS
        seen = 15 <= t <= 20 or t >= 40  # not seen from 20 to 40 s: between puffs
        fresh = frozenset({Condition.SMOKING}) if seen else frozenset()
        step = engine.update(t, frozenset({Condition.SMOKING}), 50.0, fresh=fresh)
        if step.alert:
            alerts.append((round(step.alert.t), step.alert.reason))
    assert alerts == [(0, "first"), (40, "repeat")]  # due at 25 s, sounded at the sighting


def test_reminders_without_fresh_information_work_as_before():
    """event_replay of an old recording: fresh=None = everything counts as fresh."""
    assert run_smoking(0.0, fresh=False) == [0, 25, 50]


# --- the belt and the hand ------------------------------------------------------------------


class Belt:
    def __init__(self):
        self.judge = BeltJudge(BehaviourSettings())
        self.t, self.state = 0.0, None

    def hold(self, seconds, missing, hand=False):
        for _ in range(round(seconds * 15)):
            self.state = self.judge.update(self.t, missing, True, hand)
            self.t += 1 / 15
        return self.state


def test_drive_11_a_smoking_arm_in_front_of_a_worn_belt_is_not_an_alarm():
    belt = Belt()
    belt.hold(10, False)
    assert belt.judge.worn
    state = belt.hold(14, True, hand=True)  # 13 s of "missing" with the arm up, smoking
    assert not state.active and belt.judge.hidden_s == pytest.approx(14, abs=0.2)


def test_the_hand_gone_a_missing_belt_is_caught_again():
    belt = Belt()
    belt.hold(10, False)
    belt.hold(5, True, hand=True)
    assert not belt.hold(3, True).active  # 3 s after the hand: still "can't tell"
    assert belt.hold(20, True).active  # then 20 s missing: unbuckled - caught (0.7.11: 20 s)


def test_at_the_start_of_a_trip_the_hand_changes_nothing():
    belt = Belt()
    assert belt.hold(10, True, hand=True).active  # never buckled: caught as before


# --- resting postures ---------------------------------------------------------------------


def pose(yaw=0.0, pitch=0.0, distance=62.0):
    return HeadPose(yaw, pitch, 0.0, distance, 0.5, np.zeros(3), np.zeros(3))


class Driver:
    """30 s on the road (neutral and usual distance learned), then the test's posture."""

    def __init__(self, **settings):
        base = {"start_neutral_yaw_deg": 0.0, "start_neutral_pitch_deg": 0.0} | settings
        self.tracker = AttentionTracker(AttentionSettings(**base))
        self.t = 0.0
        self.state = self.hold(30, pose(), eyes=0.92)

    def hold(self, seconds, head, eyes=0.92, phone=False):
        for _ in range(round(seconds * FPS)):
            self.state = self.tracker.update(self.t, head, 60.0, None, eyes, phone)
            self.t += 1 / FPS
        return self.state


def test_drive_9_head_back_on_the_headrest_is_resting_not_distracted():
    driver = Driver()
    state = driver.hold(8, pose(pitch=-38, distance=76), eyes=0.65)  # up 38, 14 cm back
    assert state.resting == "head back" and not state.looking_away and state.away_for_s == 0


def test_looking_up_without_leaning_back_is_still_away():
    driver = Driver()
    state = driver.hold(4, pose(pitch=-30, distance=63), eyes=0.65)  # not back: the visor?
    assert state.resting == "" and state.looking_away and state.away_for_s > 3


def test_drive_12_head_back_is_resting_whatever_the_night_eyelids_say():
    """Drive 12, 86 s: up 37 degrees, 16 cm back - the EAR at night (0.8 to 1.16 x) says
    nothing about the eyelids. The posture alone decides."""
    driver = Driver()
    state = driver.hold(6, pose(pitch=-37, distance=78), eyes=1.1)
    assert state.resting == "head back" and not state.looking_away


def test_drive_12_a_small_lean_back_is_resting_too():
    """Drive 12, 426 s: up 21-26 degrees, 5 cm back."""
    driver = Driver()
    assert driver.hold(5, pose(pitch=-24, distance=67), eyes=0.85).resting == "head back"


def test_a_rest_longer_than_20_s_counts_with_its_whole_time():
    """Asleep with the head fallen back looks the same: a rest is limited (20 s - drive 13's
    rests lasted 17 and 18 s)."""
    driver = Driver()
    assert not driver.hold(18, pose(pitch=-38, distance=76), eyes=0.65).looking_away
    driver.hold(2, pose(pitch=-38, distance=76), eyes=0.65)
    state = driver.hold(0.5, pose(pitch=-38, distance=76), eyes=0.65)
    # 20.5 s, less the smoothing's fraction of a second before the posture is recognised
    assert state.looking_away and state.away_for_s == pytest.approx(20.5, abs=0.3)


def test_drive_8_chin_down_with_the_eyes_up_is_resting():
    driver = Driver()
    state = driver.hold(6, pose(pitch=25, distance=56), eyes=1.2)
    assert state.resting == "chin down" and state.down_for_s == 0 and not state.looking_away


def test_drive_12_chin_down_with_wide_eyes_may_last_30_s():
    """Drive 12, 433-447 s: chin down 13 s with the eyes 1.1-1.4 x - the 10 s limit gave a
    false alarm. Wide-open eyes are the opposite of sleep: 30 s."""
    driver = Driver()
    state = driver.hold(13, pose(pitch=25, distance=58), eyes=1.2)  # drive 12's 13 s
    assert state.resting == "chin down" and state.down_for_s == 0
    short = Driver(rest_chin_max_s=5.0)  # the limit itself, made short for the test
    state = short.hold(6, pose(pitch=25, distance=58), eyes=1.2)
    assert state.down_for_s > 5  # past the limit: the lap rule, with the whole time


def test_chin_down_goes_on_while_the_eyes_stay_open_wide():
    """Starts at 1.10 x, goes on down to 1.0 x: a dip to 1.05 does not end it."""
    driver = Driver()
    driver.hold(3, pose(pitch=25), eyes=1.2)
    assert driver.hold(3, pose(pitch=25), eyes=1.05).resting == "chin down"
    assert driver.hold(1, pose(pitch=25), eyes=0.9).resting == ""


def test_chin_down_with_a_phone_or_lowered_eyes_is_the_lap():
    driver = Driver()
    assert driver.hold(5, pose(pitch=25), eyes=1.2, phone=True).down_for_s > 4  # a phone
    driver = Driver()
    assert driver.hold(5, pose(pitch=25), eyes=0.92).down_for_s > 4  # eyes at the phone


def test_a_head_turned_to_the_side_never_rests():
    driver = Driver()
    state = driver.hold(4, pose(yaw=20, pitch=-35, distance=76), eyes=0.65)
    assert state.resting == "" and state.looking_away


def test_rest_max_s_0_switches_the_postures_off():
    driver = Driver(rest_max_s=0.0)
    assert driver.hold(4, pose(pitch=-38, distance=76), eyes=0.65).looking_away


def test_eye_ratio_and_phone_near():
    m = FaceMeasurements(0.2, 0.2, 0.0, 30.0, 30.0)
    assert eye_ratio(m, "both", 0.25) == pytest.approx(0.8)
    assert eye_ratio(None, "both", 0.25) is None
    phone = NOT_AVAILABLE.__class__(True, False, 0.5, True, 3.0)
    state = BehaviourState(phone, NOT_AVAILABLE, NOT_AVAILABLE, (), (), None, None)
    assert phone_near(state, BehaviourSettings())
    assert not phone_near(BehaviourState.unavailable(), BehaviourSettings())


# --- eye alarms in the car ---------------------------------------------------------------


def test_microsleep_and_drowsy_are_recorded_only_sleep_still_sounds():
    settings = EventSettings().quiet_eyes()
    assert settings.rule_for(Condition.MICROSLEEP).severity == Severity.INFO
    assert settings.rule_for(Condition.DROWSY).severity == Severity.INFO
    assert settings.rule_for(Condition.SLEEP).severity == Severity.CRITICAL


@pytest.mark.parametrize(
    ("options", "sound"),
    [([], False), (["--simulated"], True), (["--eye-alerts", "on"], True)],
)
def test_eye_alerts_option(options, sound):
    args = dm.build_parser().parse_args(options)
    assert dm.eye_alerts_sound(args) is sound


# --- eye pictures and the eye model ------------------------------------------------------


def eye_points(cx=640.0, cy=300.0, width=28.0, angle_deg=0.0):
    """468 landmarks with only the 12 eye points placed: two eyes, `width` apart corners."""
    points = np.zeros((468, 3))
    a = np.radians(angle_deg)
    direction = np.array([np.cos(a), np.sin(a)])
    for eye, offset in ((RIGHT_EYE, -40.0), (LEFT_EYE, 40.0)):
        centre = np.array([cx, cy]) + offset * direction
        corners = (centre - width / 2 * direction, centre + width / 2 * direction)
        points[eye[0], :2], points[eye[3], :2] = corners
        for i in (1, 2, 4, 5):
            points[eye[i], :2] = centre
    return points


def drawn_eye_image(angle_deg=0.0):
    """A picture with a dark horizontal bar through each eye, turned by angle_deg."""
    image = np.full((720, 1280, 3), 200, dtype=np.uint8)
    pts = eye_points(angle_deg=angle_deg)
    for eye in (RIGHT_EYE, LEFT_EYE):
        a, b = pts[eye[0], :2], pts[eye[3], :2]
        cv2.line(image, tuple(int(v) for v in a), tuple(int(v) for v in b), (0, 0, 0), 3)
    return image, pts


@pytest.mark.parametrize("angle", [0.0, 20.0, -25.0])
def test_an_eye_picture_is_level_whatever_the_head_roll(angle):
    image, pts = drawn_eye_image(angle)
    crop = eye_crop(image, pts[:, :2], RIGHT_EYE)
    assert crop.shape == (SAVE_SIZE, SAVE_SIZE)
    dark_rows = np.where((crop < 100).sum(axis=1) > 10)[0]
    assert dark_rows.size and abs(dark_rows.mean() - SAVE_SIZE / 2) < 3  # level, centred
    assert dark_rows.max() - dark_rows.min() < 10  # one thin horizontal bar


def test_a_tiny_eye_is_not_cut():
    pts = eye_points(width=4.0)
    assert eye_crop(np.zeros((720, 1280), np.uint8), pts[:, :2], LEFT_EYE) is None


def test_side_by_side_puts_the_drivers_right_eye_on_the_left():
    right = np.zeros((SAVE_SIZE, SAVE_SIZE), np.uint8)
    both = side_by_side(EyeCrops(right, None))
    assert both.shape == (SAVE_SIZE, 2 * SAVE_SIZE)
    assert both[:, :SAVE_SIZE].max() == 0 and both[:, SAVE_SIZE:].min() == 128
    assert side_by_side(EyeCrops(None, None)) is None


@pytest.fixture
def model_file(tmp_path):
    path = tmp_path / "tiny_eye.onnx"
    path.write_bytes(eye_model_bytes())
    return path


def test_the_eye_model_runs_through_opencv(model_file):
    model = EyeStateModel(model_file)
    bright = np.full((SAVE_SIZE, SAVE_SIZE), 230, np.uint8)  # the tiny model: dark = closed
    dark = np.full((SAVE_SIZE, SAVE_SIZE), 20, np.uint8)
    assert model.closed(bright) < 0.1 and model.closed(dark) > 0.9
    assert model.closed(cv2.cvtColor(dark, cv2.COLOR_GRAY2BGR)) > 0.9  # BGR works too
    right, left = model.both(EyeCrops(bright, None))
    assert right < 0.1 and left is None


def test_a_missing_or_broken_model_says_what_to_do(tmp_path):
    with pytest.raises(EyeModelError, match="get_eye_model.sh"):
        EyeStateModel(tmp_path / "missing.onnx")
    broken = tmp_path / "broken.onnx"
    broken.write_bytes(b"not a model")
    with pytest.raises(EyeModelError, match="not a model"):
        EyeStateModel(broken)
    assert load_eye_model(tmp_path / "missing.onnx") is None and load_eye_model(None) is None


def test_eye_state_check(model_file, capsys):
    assert eye_state.main(["--check", "--model", str(model_file)]) == 0
    assert "loads and runs" in capsys.readouterr().out
    assert eye_state.main(["--check", "--model", "nowhere.onnx"]) == 1


def test_eye_pictures_while_driving(tmp_path):
    saver = EyePictureSaver(tmp_path / "eyes")
    crops = EyeCrops(np.zeros((SAVE_SIZE, SAVE_SIZE), np.uint8), None)
    saved = [saver.maybe_save(n / FPS, crops, closed=False) for n in range(FPS * 2)]
    assert sum(p is not None for p in saved) == 10  # every 0.2 s (0.7.15; was 0.5 s)
    saved = [saver.maybe_save(2 + n / FPS, crops, closed=True) for n in range(FPS)]
    assert sum(p is not None for p in saved) == 10  # every 0.1 s while "closed"
    names = sorted(p.name for p in (tmp_path / "eyes").iterdir())
    assert names[0] == "0000.00_o.png" and names[-1].endswith("_c.png")
    assert saver.maybe_save(9.0, None, False) is None


# --- eye_collect ---------------------------------------------------------------------------


def test_eye_collect_plan_takes_about_three_and_a_half_minutes():
    steps = eye_collect.plan()
    total = sum(s.seconds for s in steps)
    assert 190 <= total <= 210
    labels = {s.label for s in steps}
    assert labels == {None, "open", "closed"}
    poses = {s.name for s in steps if s.label == "closed"}
    assert {"closed", "head_back_closed", "chin_down_closed"} <= poses


class Landmarks:
    def __init__(self, points):
        self.points = points


class Result:
    def __init__(self, points):
        self.landmarks = Landmarks(points) if points is not None else None
        self.driver = object() if points is not None else None


def test_eye_collector_saves_labelled_pairs(tmp_path):
    steps = [
        eye_collect.Step("ready", 2, "ready", None),
        eye_collect.Step("road_open", 4, "open", "open"),
        eye_collect.Step("closed", 4, "closed", "closed"),
    ]
    collector = eye_collect.EyeCollector(tmp_path / "s1", steps, every_s=0.2)
    image, pts = drawn_eye_image()
    for n in range(10 * FPS):
        collector.process(n / FPS, image, Result(pts if n % 10 else None))  # some no-face
    counts = collector.counts()
    # each labelled step: 4 s - 1.5 s - 0.5 s = 2 s, one sample every 0.2 s
    assert counts["open"] == pytest.approx(10, abs=1) and counts["closed"] == pytest.approx(
        10, abs=1
    )
    folder = collector.finish({"simulated": True})
    rows = list(csv.DictReader((folder / "labels.csv").open()))
    assert {r["label"] for r in rows} == {"open", "closed"}
    assert (folder / rows[0]["right"]).is_file() and (folder / rows[0]["left"]).is_file()
    assert json.loads((folder / "session.json").read_text())["samples"] == counts
    assert any(p.name.startswith("step_01_road_open") for p in folder.iterdir())
    assert "TOO FEW" in collector.report()
    with pytest.raises(FileExistsError):  # never mix two sessions
        eye_collect.EyeCollector(tmp_path / "s1", steps)


def test_eye_collect_refuses_a_bad_name(tmp_path, capsys):
    with pytest.raises(SystemExit):
        eye_collect.main(["--name", "../x", "--folder", str(tmp_path)])


# --- power-cut safety -----------------------------------------------------------------------


def test_safe_files_leave_no_temporary_file(tmp_path):
    path = write_safely(tmp_path / "a" / "x.txt", lambda f: f.write("hello"))
    assert path.read_text() == "hello"
    write_bytes_safely(tmp_path / "a" / "y.bin", b"\x00\x01")
    assert write_image_safely(tmp_path / "a" / "z.jpg", np.zeros((8, 8, 3), np.uint8))
    assert cv2.imread(str(tmp_path / "a" / "z.jpg")) is not None
    assert sorted(p.name for p in (tmp_path / "a").iterdir()) == ["x.txt", "y.bin", "z.jpg"]


def test_a_car_off_for_15_s_saves_once():
    checkpoint = dm.CarOffCheckpoint()
    off, live = VehicleSample(VehicleStatus.CAR_OFF, None), VehicleSample(VehicleStatus.LIVE, 40)
    assert not checkpoint.due(0.0, off) and not checkpoint.due(14.9, off)
    assert checkpoint.due(15.0, off)
    assert not checkpoint.due(40.0, off)  # once per car-off
    assert not checkpoint.due(41.0, live)
    assert not checkpoint.due(42.0, off) and checkpoint.due(57.0, off)  # off again: again


def test_a_conditions_picture_is_saved_the_moment_it_starts(tmp_path):
    from test_driver_monitor_events import scripted_drive

    run, _ = scripted_drive(seconds=14)  # the microsleep starts at 13 s
    assert Condition.MICROSLEEP in run.new_firsts
    lines = dm.save_new_snapshots(run, tmp_path / "trip", dm.CameraIntrinsics.from_lens(1280, 720))
    assert run.new_firsts == [] and any("trip_microsleep.jpg" in line for line in lines)
    assert (tmp_path / "trip_microsleep.jpg").stat().st_size > 1000
    assert dm.save_new_snapshots(run, tmp_path / "trip", None) == []  # nothing new


def test_the_report_says_how_the_driver_was_picked():
    from test_driver_monitor_events import scripted_drive

    run, _ = scripted_drive(seconds=3)
    line = dm.driver_lock_line(run)
    assert line.startswith("locked on the driver 100 %") and "another face" in line


def test_a_broken_default_eye_model_never_stops_a_drive(tmp_path, monkeypatch):
    """Drive 12's start: a 1061-byte error page saved as models/open_closed_eye.onnx made
    the monitor refuse to start. The default model is only recorded: run without it."""
    broken = tmp_path / "open_closed_eye.onnx"
    broken.write_bytes(b"<html>not found</html>")
    monkeypatch.setattr(dm, "EYE_MODEL_PATH", broken)
    args = dm.build_parser().parse_args([])
    model, line = dm.load_eye_model_choice(args)
    assert model is None and line.startswith("NOT USED") and "runs without it" in line
    asked = dm.build_parser().parse_args(["--eye-model", str(broken)])
    with pytest.raises(EyeModelError):  # named on purpose: an error
        dm.load_eye_model_choice(asked)


def test_a_good_default_eye_model_is_used(model_file, monkeypatch):
    monkeypatch.setattr(dm, "EYE_MODEL_PATH", model_file)
    model, line = dm.load_eye_model_choice(dm.build_parser().parse_args([]))
    assert model is not None and "recorded only" in line
    assert (
        dm.load_eye_model_choice(dm.build_parser().parse_args(["--eye-model", "none"]))[0] is None
    )


def test_drive_12_smoking_alerts_at_a_red_light_with_the_engine_running():
    engine = EventEngine()
    smoking = frozenset({Condition.SMOKING})
    step = engine.update(0.0, smoking, 0.0, True, None, engine_running=True)
    assert step.alert is not None and step.alert.condition == Condition.SMOKING


def test_smoking_stays_silent_with_the_speed_unknown_or_the_car_off():
    smoking = frozenset({Condition.SMOKING})
    assert EventEngine().update(0.0, smoking, 0.0, True, None).alert is None  # unknown: 0
    assert EventEngine().update(0.0, smoking, 0.0, False, None, True).alert is None  # off
    other = frozenset({Condition.DISTRACTED})  # not a when_stopped rule
    assert EventEngine().update(0.0, other, 0.0, True, None, True).alert is None


def test_a_desk_run_ignores_your_calibrated_seat(tmp_path, capsys):
    """On the Pi, config/dms_settings.json holds YOUR seat (x 0.65, 0.11 wide); the scripted
    driver sits in the middle of the test picture, 0.22 wide. --simulated must still find
    it - the drive-12 patch's 10 desk tests failed on the Pi without this."""
    settings = tmp_path / "dms_settings.json"
    seat = {"center_x": 0.647, "center_y": 0.333, "face_width": 0.112}
    settings.write_text(json.dumps({"seat": seat}))
    args = ["--simulated", "--seconds", "1", "--no-files", "--settings", str(settings)]
    assert dm.main(args) == 0
    out = capsys.readouterr().out
    assert "locked on the driver" in out and "no face in seat 100" not in out
    parsed = dm.build_parser().parse_args(["--settings", str(settings)])
    assert dm.seat_for(parsed, dm.MonitorSettings()) == dm.MonitorSettings().seat


def test_drive_13_a_rest_never_becomes_the_road():
    """Drive 13: the first 10 s on the move were a head-back rest (22 degrees up). The drive
    learned that as "the road", and looking at the road read as 30-50 degrees DOWN: three
    distraction alarms and attention sharing at once. Now a rest is not learned, and the
    learned road stays within 6 degrees of the calibration."""
    tracker = AttentionTracker(
        AttentionSettings(start_neutral_yaw_deg=-4.8, start_neutral_pitch_deg=11.1)
    )
    t = 0.0
    for _ in range(30 * FPS):  # parked at first: the usual distance is learned anyway
        tracker.update(t, pose(yaw=-4.8, pitch=11.1, distance=63), 0.0, None, 0.92)
        t += 1 / FPS
    for _ in range(18 * FPS):  # then on the move, head back on the headrest
        state = tracker.update(t, pose(yaw=-2, pitch=-23, distance=74), 28.0, None, 0.92)
        t += 1 / FPS
    assert state.resting == "head back" and not state.looking_away
    assert tracker.neutral_pitch == pytest.approx(11.1, abs=0.5)  # not learned from a rest
    for _ in range(5 * FPS):  # back to the road
        state = tracker.update(t, pose(yaw=-4.8, pitch=11.1, distance=63), 30.0, None, 0.92)
        t += 1 / FPS
    assert not state.looking_away and abs(state.pitch_deg) < 3


def test_the_learned_road_stays_near_the_calibration():
    tracker = AttentionTracker(
        AttentionSettings(start_neutral_yaw_deg=0.0, start_neutral_pitch_deg=10.0)
    )
    t = 0.0
    for _ in range(60 * FPS):  # a minute of driving with the head 9 degrees lower
        tracker.update(t, pose(pitch=19.0, distance=63), 50.0, None, 0.92)
        t += 1 / FPS
    assert tracker.neutral_pitch == pytest.approx(16.0)  # 10 + at most 6
    free = AttentionTracker(AttentionSettings())  # no calibration: learned freely, as before
    for n in range(60 * FPS):
        free.update(n / FPS, pose(pitch=19.0, distance=63), 50.0, None, 0.92)
    assert free.neutral_pitch == pytest.approx(19.0)
