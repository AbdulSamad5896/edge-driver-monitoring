"""Automated tests for the belt update (0.7.5): the belt checker, its pictures, its training,
the belt memory, the silent belt alert until a checker passes, and smoking reminders.

The checker is taught here with made-up chest pictures (belt_pictures.py) - that proves the
machinery works. Whether it works in YOUR car only your own pictures can show (belt_train).
"""

import csv
import json

import cv2
import numpy as np
import pytest
from belt_pictures import FACE, OUTFITS, chest_frame, pictures

from dms import belt_collect, belt_train
from dms import driver_monitor as dm
from dms.behaviours import BehaviourSettings, BehaviourTracker, BeltJudge, ZoneSettings, torso_zone
from dms.belt_checker import (
    FEATURES,
    SAVE_SIZE,
    BeltChecker,
    BeltCheckerError,
    BeltModel,
    chest_box,
    cut_patch,
    features,
    fit,
    hog,
)
from dms.driver_state import Condition
from dms.event_engine import EventEngine
from dms.event_rules import EventSettings, Severity
from dms.face_detection import FaceDetection
from dms.face_pipeline import FaceResult
from dms.object_detection import ObjectDetection, ObjectResult
from dms.object_labels import ObjectKind

# --- shared pictures: made once for the whole file (drawing them takes a few seconds) -------


@pytest.fixture(scope="module")
def outfit_features():
    """{outfit: (features, labels)} - 40 pictures each, half with the belt."""
    rng = np.random.default_rng(7)
    out = {}
    for outfit in OUTFITS:
        rows = pictures(outfit, 40, rng)
        x = np.array([features(cut_patch(frame, chest_box(face))) for frame, face, _ in rows])
        y = np.array([1.0 if on else 0.0 for _, _, on in rows])
        out[outfit] = (x, y)
    return out


@pytest.fixture(scope="module")
def trained(outfit_features):
    """A checker taught on every made-up outfit."""
    x = np.vstack([v[0] for v in outfit_features.values()])
    y = np.concatenate([v[1] for v in outfit_features.values()])
    model = fit(x, y, strength=0.1)
    model.about = {"passed": True, "trained": "test", "pictures": len(y), "sessions": 4}
    model.about |= {"accuracy": 0.99, "on_steps": 33, "trip_false_alarms": 0, "caught": 33}
    model.about |= {"off_steps": 33, "trip_caught": 31}
    model.about |= {"drive_hours": 1.5, "drive_false_alarms": 0}  # 0.7.10: tested on real drives
    return model


def face_at(box=FACE):
    return FaceDetection(box, 0.9, np.zeros((5, 2)))


def result_with(face):
    return FaceResult([face] if face else [], face, None)


# --- 1. the chest picture --------------------------------------------------------------------


def test_the_chest_box_is_the_torso_zone_not_clipped():
    face = face_at()
    zone = torso_zone(face, (1280, 720), ZoneSettings())
    box = chest_box(face.box)
    assert box[:3] == pytest.approx(zone[:3])  # the same left, top and right ...
    assert box[3] > 720 == zone[3]  # ... but it goes on below the picture


def test_outside_the_picture_is_black_and_the_square_keeps_its_shape():
    image = np.full((720, 1280, 3), 200, np.uint8)
    patch = cut_patch(image, (1080, 520, 1480, 920), 100)  # right half and bottom half outside
    assert patch.shape == (100, 100)
    assert patch[:50, :50].min() == 200  # inside the picture: its grey
    assert patch[60:, :].max() == 0 and patch[:, 60:].max() == 0  # outside: black
    assert cut_patch(image, (2000, 900, 2100, 1000), 64).max() == 0  # entirely outside


def test_hog_has_4356_numbers_and_ignores_the_brightness():
    rng = np.random.default_rng(1)
    frame, face = chest_frame("white_jacket", True, rng)
    patch = cut_patch(frame, chest_box(face))
    assert features(patch).shape == (FEATURES,) == (4356,)
    darker = (patch * 0.5).astype(np.uint8)  # the same chest at night: half as bright
    a, b = features(patch), features(darker)
    assert np.corrcoef(a, b)[0, 1] > 0.95  # the shapes are what count


def test_hog_sees_the_slant_of_a_band():
    steep = np.zeros((96, 96), np.uint8)
    flat = np.zeros((96, 96), np.uint8)
    for i in range(96):
        steep[i, max(0, 60 - i // 3) : max(0, 60 - i // 3) + 8] = 200  # nearly upright
        flat[max(0, 60 - i // 3) : max(0, 60 - i // 3) + 8, i] = 200  # nearly lying
    assert np.corrcoef(hog(steep), hog(flat))[0, 1] < 0.5


# --- 2. learning and deciding ----------------------------------------------------------------


@pytest.mark.parametrize("unseen", ["olive_open", "grey_sweater"])
def test_it_recognises_the_belt_on_an_outfit_it_never_saw(outfit_features, unseen):
    train = [v for k, v in outfit_features.items() if k != unseen]
    model = fit(np.vstack([v[0] for v in train]), np.concatenate([v[1] for v in train]), 0.1)
    x, y = outfit_features[unseen]
    p = model.probability(x)
    assert ((p >= 0.5) == (y == 1)).mean() >= 0.9


def test_both_kinds_of_picture_are_needed():
    with pytest.raises(ValueError, match="ON and with it OFF"):
        fit(np.zeros((4, FEATURES)), np.ones(4))


def test_save_and_load_give_the_same_answers(tmp_path, trained, outfit_features):
    path = trained.save(tmp_path / "models" / "belt_checker.npz")
    loaded = BeltModel.load(path)
    x = outfit_features["white_jacket"][0][:5]
    assert loaded.probability(x) == pytest.approx(trained.probability(x), abs=1e-4)
    assert loaded.passed and loaded.about["pictures"] == 160


def test_a_missing_or_wrong_file_is_a_clear_error(tmp_path):
    with pytest.raises(BeltCheckerError, match="belt_train"):
        BeltModel.load(tmp_path / "nothing.npz")
    np.savez(
        tmp_path / "small.npz",
        weights=np.zeros(10),
        bias=0.0,
        mean=np.zeros(10),
        scale=np.ones(10),
        about=np.array("{}"),
    )
    with pytest.raises(BeltCheckerError, match="another picture size"):
        BeltModel.load(tmp_path / "small.npz")


def test_the_checker_decides_only_when_sure(trained):
    checker = BeltChecker(trained)
    assert checker.decide(0.9) is True and checker.decide(0.1) is False
    assert checker.decide(0.5) is None  # can't tell: counts for nothing
    on, face = chest_frame("dark_hoodie", True, np.random.default_rng(3))
    off, _ = chest_frame("dark_hoodie", False, np.random.default_rng(3))
    assert checker.score(on, face) > checker.score(off, face)
    assert "PASSED" in checker.describe()


# --- 3. in the tracker: the checker replaces the model's seatbelt ----------------------------


class ScriptedChecker(BeltChecker):
    """A checker whose answer the test sets: the same probability every time."""

    def __init__(self, probability):
        blank = BeltModel(np.zeros(FEATURES), 0.0, np.zeros(FEATURES), np.ones(FEATURES))
        super().__init__(blank)
        self.probability = probability

    def score(self, image, face_box, zones=None):
        self.checks += 1
        return self.probability


def run_tracker(checker, seconds, belt_box_seen=False):
    tracker = BehaviourTracker(BehaviourSettings(), checker)
    rng = np.random.default_rng(0)
    image = rng.integers(60, 200, (720, 1280, 3), dtype=np.uint8)  # light enough to judge
    face = face_at()
    kinds = frozenset({ObjectKind.CIGARETTE, ObjectKind.SEATBELT})
    belt = ObjectDetection("seatbelt", ObjectKind.SEATBELT, 0.9, (820.0, 400.0, 900.0, 700.0))
    states = []
    for i in range(round(seconds * 7.5)):  # the main model's frames: 7.5 a second
        found = (belt,) if belt_box_seen else ()
        objects = ObjectResult(found, kinds, (1280, 720), {})
        states.append(tracker.update(i / 7.5, face, objects, image))
    return states


def test_with_a_checker_its_answer_is_the_belt_evidence():
    worn = run_tracker(ScriptedChecker(0.95), 12, belt_box_seen=False)  # the model sees none
    assert worn[-1].belt_seen is True and worn[-1].belt_score == 0.95
    assert not worn[-1].no_seatbelt.active  # the checker wins: no false alarm
    missing = run_tracker(ScriptedChecker(0.05), 12, belt_box_seen=True)  # the model "sees" one
    assert missing[-1].belt_seen is False and missing[-1].no_seatbelt.active


def test_the_checker_looks_four_times_a_second_at_most():
    checker = ScriptedChecker(0.95)
    run_tracker(checker, 12)  # 90 frames of the belt model in 12 s (7.5 a second)
    assert checker.checks == 45  # 0.25 s or more apart: every 2nd frame (0.27 s) here


def test_cant_tell_counts_for_nothing():
    states = run_tracker(ScriptedChecker(0.5), 12)
    assert states[-1].belt_seen is None and not states[-1].no_seatbelt.active


def test_without_a_checker_nothing_changes():
    states = run_tracker(None, 12, belt_box_seen=True)
    assert states[-1].belt_seen is True and states[-1].belt_score is None


# --- 4. the belt memory stays for the trip ---------------------------------------------------


def judge_hold(judge, t, seconds, missing, fps=7.5):
    state = None
    for _ in range(round(seconds * fps)):
        state = judge.update(t[0], missing, True)
        t[0] += 1 / fps
    return state


def test_drive_6_the_memory_is_not_lost_when_the_alarm_fires():
    judge, t = BeltJudge(BehaviourSettings()), [0.0]
    judge_hold(judge, t, 10, False)  # seen worn
    state = judge_hold(judge, t, 30, True)  # missed for 30 s
    assert state.active and judge.worn  # the alarm - but the memory stays
    state = judge_hold(judge, t, 5, False)  # the belt seen again for 5 s
    assert not state.active  # ... and the alarm ends at once (the 8 s rule let go)
    state = judge_hold(judge, t, 7, True)  # missed again for 7 s
    assert not state.active  # the old code alerted here: memory gone, the 8 s rule
    assert judge.times_worn == 1


# --- 5. the belt alert stays silent until a checker passes -----------------------------------


def args_for(*extra):
    return dm.build_parser().parse_args(list(extra))


def test_belt_alerts_auto_needs_a_checker_that_passed(trained):
    auto = args_for()
    assert not dm.belt_alerts_sound(auto, None)  # no checker: silent
    assert dm.belt_alerts_sound(auto, BeltChecker(trained))  # passed: sound
    failed = BeltModel(trained.weights, trained.bias, trained.mean, trained.scale, {})
    assert not dm.belt_alerts_sound(auto, BeltChecker(failed))
    assert dm.belt_alerts_sound(args_for("--belt-alerts", "on"), None)
    assert not dm.belt_alerts_sound(args_for("--belt-alerts", "off"), BeltChecker(trained))
    assert dm.belt_alerts_sound(args_for("--simulated"), None)  # the scripted belt is true


def test_recorded_only_never_sounds_not_even_escalated():
    engine = dm.event_engine(belt_sound=False)
    rule = engine.settings.rule_for(Condition.NO_SEATBELT)
    assert rule.severity == Severity.INFO and rule.escalate_after_s is None
    for i in range(30 * 120):  # two minutes without the belt, at 50 km/h
        engine.update(i / 30, frozenset({Condition.NO_SEATBELT}), 50.0)
    assert engine.events and not engine.alerts
    assert dm.event_engine(belt_sound=True).settings == EventSettings()


def test_the_checker_file_is_found_and_named(tmp_path, trained, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert dm.belt_checker_choice(args_for()) is None  # no file: none
    trained.save(tmp_path / "models" / "belt_checker.npz")
    assert dm.belt_checker_choice(args_for()).name == "belt_checker.npz"
    assert dm.belt_checker_choice(args_for("--belt-checker", "none")) is None
    assert dm.belt_checker_choice(args_for("--simulated")) is None
    line = dm.belt_checker_line(args_for(), None, False)
    assert "recorded only" in line and "real driving" in line  # 0.7.10


def test_a_simulated_run_with_a_checker(tmp_path, trained, capsys):
    path = trained.save(tmp_path / "belt_checker.npz")
    code = dm.main(["--simulated", "--seconds", "2", "--no-files", "--belt-checker", str(path)])
    out = capsys.readouterr().out
    assert code == 0
    assert "Belt checker  : belt checker trained test" in out
    assert "0 false alarms in 33 belt-on steps, 33 of 33 belt-off steps caught, 31 when " in out
    assert "belt alerts SOUND (the checker passed)" in out


def test_an_older_checker_file_never_sounds(trained):
    """0.7.5 judged single pictures, 0.7.6 never tested unbuckling in a trip: train again."""
    old = BeltModel(trained.weights, trained.bias, trained.mean, trained.scale)
    old.about = {"passed": True, "trained": "x", "accuracy": 0.98}  # 0.7.5
    assert not old.passed and "run dms.belt_train" in BeltChecker(old).describe()
    old.about |= {"version": "0.7.6", "caught": 33, "off_steps": 33}  # 0.7.6
    assert not old.passed and "older test (version 0.7.6)" in BeltChecker(old).describe()


def test_the_trainer_settles_on_the_lowest_error(outfit_features):
    """0.7.5's Adam got WORSE with more steps on your pictures; the new one settles."""
    x = np.vstack([v[0] for v in outfit_features.values()])
    y = np.concatenate([v[1] for v in outfit_features.values()])

    def error(model, strength=0.2):
        p = np.clip(model.probability(x), 1e-9, 1 - 1e-9)
        on = y == 1
        w = np.where(on, 0.5 / on.sum(), 0.5 / (~on).sum())
        loss = -(w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum()
        return loss + strength / 2 * (model.weights**2).sum()

    short, normal, long = (error(fit(x, y, 0.2, steps)) for steps in (20, 150, 400))
    assert short > normal >= long  # more steps: never worse
    # 160 drawn pictures with 4,356 numbers each settle more slowly than your 5,342 (there
    # 100 steps were within 0.02 % of scikit-learn's optimum); 150 steps: within 10 % here
    assert normal - long < 0.1 * normal


# --- 6. smoking: a reminder every 45 s while it goes on --------------------------------------


def test_smoking_reminds_every_25_s_while_it_lasts():
    """0.7.7, your choice after drive 7: every 25 s (behaviours.py keeps SMOKING on while
    the cigarette keeps showing up, so the condition no longer flickers)."""
    engine = EventEngine()
    t = 0.0
    while t < 190:  # 190 s of smoking at 60 km/h
        engine.update(t, frozenset({Condition.SMOKING}), 60.0)
        t += 1 / 30
    events = [e for e in engine.events if e.condition == Condition.SMOKING]
    alerts = [a.t for a in engine.alerts if a.condition == Condition.SMOKING]
    assert len(events) == 1
    gaps = [b - a for a, b in zip(alerts, alerts[1:], strict=False)]
    assert len(alerts) == 8 and all(abs(g - 25) < 0.1 for g in gaps)  # 0, 25 ... 175 s


# --- 7. collecting pictures ------------------------------------------------------------------


def test_the_plan_alternates_belt_on_and_off():
    steps = belt_collect.plan(rounds=2, phase_s=40, ready_s=10)
    assert [s.label for s in steps] == [None, "on", "off", "on", "off"]
    assert belt_collect.step_at(steps, 55.0) == (2, 50.0, 90.0)


def test_the_collector_saves_labelled_pictures_only_when_settled(tmp_path):
    steps = belt_collect.plan(rounds=1, phase_s=10, ready_s=2)
    collector = belt_collect.Collector(tmp_path / "white-jacket", steps, every_s=0.5)
    rng = np.random.default_rng(0)
    saved = []
    t = 0.0
    while t < 22:
        on = t < 12
        frame, face = chest_frame("white_jacket", on, rng)
        saved.append((t, collector.process(t, frame, result_with(face_at(face)))))
        t += 0.25
    times = [t for t, name in saved if name]
    assert all(6 <= t < 11 or 16 <= t < 21 for t in times)  # 4 s settling, last 1 s
    assert collector.counts() == {"on": 10, "off": 10}  # every 0.5 s
    assert collector.process(30.0, frame, result_with(None)) is None  # no face: no picture
    collector.finish({"simulated": True})
    with (tmp_path / "white-jacket" / "labels.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert rows[0]["file"] == "00001_on.png" and rows[-1]["label"] == "off"
    session = json.loads((tmp_path / "white-jacket" / "session.json").read_text())
    assert session["pictures"] == {"on": 10, "off": 10}
    assert (tmp_path / "white-jacket" / "step_01_on.jpg").is_file()
    assert "TOO FEW" in collector.report()
    # Update 0.7.10: every chest picture has its driver-view square, full camera size
    views = sorted((tmp_path / "white-jacket" / "view").iterdir())
    assert len(views) == 20 and all(r["view"].startswith("view/") for r in rows)
    square = cv2.imread(str(tmp_path / "white-jacket" / rows[0]["view"]))
    assert square.shape[0] == square.shape[1] >= 640


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--name", "my jacket!"], "letters, digits"),
        (["--phase-seconds", "3"], "at least 6"),
    ],
)
def test_collect_refuses_bad_options(argv, message, capsys):
    with pytest.raises(SystemExit):
        belt_collect.main(argv)
    assert message in capsys.readouterr().err


def test_collect_never_mixes_two_sessions(tmp_path, capsys):
    (tmp_path / "white-jacket").mkdir()
    with pytest.raises(SystemExit):
        belt_collect.main(["--folder", str(tmp_path), "--name", "white-jacket"])
    assert "already exists" in capsys.readouterr().err


# --- 8. training and the honest test ---------------------------------------------------------


def make_session(folder, outfit, count, rng):
    """A drawn session: `count` pictures, half belt on (one step), half off (the next)."""
    steps = belt_collect.plan(rounds=1, phase_s=40, ready_s=0)
    collector = belt_collect.Collector(folder / outfit, steps, every_s=0.0001)
    for on, start in ((True, 4.5), (False, 44.5)):  # inside the on step, then the off step
        for i in range(count // 2):
            frame, face = chest_frame(outfit, on, rng)
            collector.process(start + i * 0.4, frame, result_with(face_at(face)))
    collector.finish({})


def test_train_tests_the_alarm_on_each_unseen_session_and_saves(tmp_path, capsys):
    rng = np.random.default_rng(11)
    for outfit in ("white_jacket", "olive_open", "grey_sweater"):
        make_session(tmp_path / "belt", outfit, 60, rng)  # 12 s of each
    out_path = tmp_path / "models" / "belt_checker.npz"
    code = belt_train.main(["--folder", str(tmp_path / "belt"), "--out", str(out_path)])
    out = capsys.readouterr().out
    assert code == 0 and "Testing the ALARM: leave one session out" in out
    for outfit in ("white_jacket", "olive_open", "grey_sweater"):
        assert outfit in out
    model = BeltModel.load(out_path)
    assert model.about["sessions"] == 3 and model.about["pictures"] == 180
    assert model.about["on_steps"] == 3 and model.about["off_steps"] == 3
    assert model.about["strength"] in belt_train.STRENGTHS


def test_train_needs_two_sessions(tmp_path, capsys):
    make_session(tmp_path, "white_jacket", 50, np.random.default_rng(1))
    assert belt_train.main(["--folder", str(tmp_path), "--dry-run"]) == 1
    assert "at least 2 sessions" in capsys.readouterr().err


def test_the_alarm_rule_as_in_the_car():
    times = np.arange(0, 20, 0.4)  # 20 s of answers, every 0.4 s
    gone = [True] * len(times)
    worn = [False] * len(times)
    delay = belt_train.run_alarm(times, gone)
    assert delay is not None and delay < 10  # a missing belt: caught within seconds
    assert belt_train.run_alarm(times, worn) is None  # a worn belt: never
    assert belt_train.run_alarm(times, [None] * len(times)) is None  # can't tell: never
    # Unbuckled in a trip - caught within about 17 s (0.7.11: 85 % of 20 s; it was 10 s) ...
    longer = np.arange(0, 30, 0.4)
    unbuckled = belt_train.run_alarm(longer, [True] * len(longer), seen_buckled_first=True)
    assert unbuckled is not None and unbuckled <= 18.5
    # ... but a 5-second gap (an arm across the belt) in a trip is not enough
    short = np.arange(0, 5, 0.4)
    assert belt_train.run_alarm(short, [True] * len(short), seen_buckled_first=True) is None


def result(name, trip=0, caught=3, start=0, unbuckled=3):
    return belt_train.SessionResult(
        name, 100, 90, 85, 3, trip, start, 3, caught, (5.0,) * caught, unbuckled
    )


def test_the_verdict():
    good = [result("a"), result("b"), result("c", start=1)]
    assert belt_train.verdict(good)[0]  # a false alarm at the START only: still a pass
    assert "at least 3" in belt_train.verdict(good[:2])[1]
    noisy = [result("a"), result("b"), result("c", trip=1)]  # 1 of 9 belt-on steps
    assert "false alarms in 1 of 9" in belt_train.verdict(noisy)[1]
    blind = [result("a"), result("b", caught=1), result("c")]  # 7 of 9 caught
    assert "only 7 of 9" in belt_train.verdict(blind)[1] and "b" in belt_train.verdict(blind)[1]
    slow = [result("a"), result("b"), result("c", unbuckled=1)]  # unbuckled: 7 of 9
    assert "unbuckled in a trip: only 7 of 9" in belt_train.verdict(slow)[1]


def test_a_saved_picture_is_the_size_the_checker_cuts(tmp_path):
    make_session(tmp_path, "olive_open", 4, np.random.default_rng(2))
    import cv2

    picture = cv2.imread(str(tmp_path / "olive_open" / "00001_on.png"), cv2.IMREAD_GRAYSCALE)
    assert picture.shape == (SAVE_SIZE, SAVE_SIZE)
