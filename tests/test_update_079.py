"""Automated tests for update 0.7.9: the belt trainer's choice, the drive pictures, the belt
rescore and worn drives, the driver view, the smoking tracker and the smoking session."""

import json
import time

import cv2
import numpy as np
import pytest

from dms.behaviours import BehaviourSettings, RepeatSettings, SmokingTracker
from dms.belt_checker import SAVE_SIZE, CheckerSettings
from dms.belt_collect import Step
from dms.belt_rescore import read_drive, replay_alarms
from dms.belt_train import (
    DRIVE_SPEC,
    Candidate,
    DriveResult,
    Totals,
    choose,
    drive_alarms_per_hour,
    verdict,
)
from dms.drive_pictures import DrivePictures, PictureSettings
from dms.driver_monitor import holding
from dms.driver_view import DriverView, ViewChoice, load_choice, save_choice, to_frame, view_box
from dms.face_detection import FaceDetection
from dms.face_pipeline import FaceResult
from dms.object_detection import ObjectDetection, ObjectResult
from dms.object_labels import ObjectKind
from dms.object_models import ObjectModels
from dms.smoke_collect import SmokeCollector, choose_view

CIG, PHONE, BELT = ObjectKind.CIGARETTE, ObjectKind.PHONE, ObjectKind.SEATBELT
FRAME = (1280, 720)
FACE_BOX = (760.0, 170.0, 900.0, 340.0)  # the driver, right of the picture (face x ~0.65)


# --- 1. the belt trainer chooses among the strengths that PASS ---------------------------


def totals(trip_false, caught, trip_caught, on=36, off=36):
    return Totals(on, trip_false, 0, off, caught, 5.0, 0.9, trip_caught)


def test_a_failing_strength_is_never_chosen_over_a_passing_one():
    """Your 12 sessions: 1.0 had 0 false alarms but failed; 0.2 passed - 0.2 must win."""
    tried = [
        Candidate(0.05, totals(1, 34, 33), [], True),
        Candidate(0.2, totals(1, 35, 34), [], True),
        Candidate(1.0, totals(0, 35, 30), [], False),
    ]
    assert choose(tried).strength == 0.2


def test_with_no_passing_strength_the_best_ranked_is_kept():
    tried = [
        Candidate(0.2, totals(2, 30, 30), [], False),
        Candidate(1.0, totals(0, 30, 28), [], False),
    ]
    assert choose(tried).strength == 1.0  # fewest false alarms first, as before


def test_worn_drives_with_false_alarms_fail_the_verdict():
    drives = [DriveResult("drive15_chest", 0.5, 2, (600.0, 650.0))]
    assert drive_alarms_per_hour(drives) == pytest.approx(4.0)
    ok, why = verdict([], drives)  # no sessions: fails earlier anyway
    assert not ok and "sessions" in why


def test_the_worn_drive_spec_takes_an_optional_time_range():
    assert DRIVE_SPEC.match("recordings/drive15_chest")["start"] is None
    m = DRIVE_SPEC.match("recordings/drive16_chest@0-640.5")
    assert (m["path"], m["start"], m["end"]) == ("recordings/drive16_chest", "0", "640.5")


# --- 2. drive pictures ----------------------------------------------------------------


def wait_for(folder, count, timeout_s=5.0):
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        files = [p for p in folder.iterdir() if not p.name.endswith(".tmp")]
        if len(files) >= count:
            return files
        time.sleep(0.02)
    return [p for p in folder.iterdir() if not p.name.endswith(".tmp")]


def test_drive_pictures_save_the_chest_and_the_driver(tmp_path):
    image = np.full((720, 1280, 3), 120, np.uint8)
    pictures = DrivePictures(tmp_path / "d_chest", tmp_path / "d_view")
    view = view_box(FACE_BOX, FRAME)
    for k in range(31):  # 1 s at 30 frames a second
        pictures.update(k / 30, image, FACE_BOX, view, 0.95, "n")
    pictures.close()
    chest = sorted(p.name for p in (tmp_path / "d_chest").iterdir())
    driver = sorted(p.name for p in (tmp_path / "d_view").iterdir())
    assert chest == ["0000.00_s0.95.png", "0001.00_s0.95.png"]  # every 1 s while worn
    assert driver == ["0000.00_n.jpg", "0001.00_n.jpg"]  # every 1 s (0.7.10; was 2 s)
    patch = cv2.imread(str(tmp_path / "d_chest" / chest[0]), cv2.IMREAD_GRAYSCALE)
    assert patch.shape == (SAVE_SIZE, SAVE_SIZE)  # the checker's own square
    square = cv2.imread(str(tmp_path / "d_view" / driver[0]))
    assert square.shape[:2] == (view[3] - view[1], view[2] - view[0])


def test_unsure_belt_and_a_cigarette_save_more_often(tmp_path):
    image = np.zeros((720, 1280, 3), np.uint8)
    pictures = DrivePictures(tmp_path / "c", tmp_path / "d")
    view = view_box(FACE_BOX, FRAME)
    for k in range(31):
        pictures.update(k / 30, image, FACE_BOX, view, 0.4, "c")  # unsure, cigarette
    pictures.close()
    assert len(list((tmp_path / "c").iterdir())) == 4  # every 0.25 s (0, 0.27, 0.53, 0.8)
    assert len(list((tmp_path / "d").iterdir())) == 3  # every 0.5 s


def test_no_driver_no_picture(tmp_path):
    pictures = DrivePictures(tmp_path / "c", tmp_path / "d")
    pictures.update(0.0, np.zeros((720, 1280, 3), np.uint8), None, None, None, "n")
    pictures.close()
    assert not list((tmp_path / "c").iterdir()) and pictures.chest == 0


def test_a_busy_writer_skips_pictures_and_never_waits(tmp_path):
    settings = PictureSettings(chest_every_s=0.0, queue_size=1)
    pictures = DrivePictures(tmp_path / "c", tmp_path / "d", settings)
    image = np.zeros((720, 1280, 3), np.uint8)
    start = time.perf_counter()
    for k in range(200):
        pictures.update(k * 0.01, image, FACE_BOX, None, 0.9, "n")
    elapsed = time.perf_counter() - start
    pictures.close()
    assert elapsed < 2.0  # the frames never wait for the disk
    assert pictures.chest + pictures._writer.skipped == 200


def test_holding_names_the_object_in_the_hand():
    from dms.behaviours import BehaviourState, EvidenceState

    def ev(ago):
        return EvidenceState(True, None, 0.0, False, ago)

    def state(cig, phone):
        return BehaviourState(ev(phone), ev(cig), ev(None), (), (), None, None)

    assert holding(state(1.0, None)) == "c"
    assert holding(state(None, 2.0)) == "p"
    assert holding(state(10.0, None)) == "n"


# --- 3. belt rescore -------------------------------------------------------------------


def write_patch(folder, t, score, value):
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{t:07.2f}_s{'na' if score is None else f'{score:.2f}'}.png"
    cv2.imwrite(str(folder / name), np.full((SAVE_SIZE, SAVE_SIZE), value, np.uint8))


def test_read_drive_reads_times_scores_and_a_range(tmp_path):
    folder = tmp_path / "drive15_chest"
    write_patch(folder, 3.0, 0.5, 10)
    write_patch(folder, 1.0, None, 20)
    write_patch(folder, 2.0, 0.95, 30)
    (folder / "notes.txt").write_text("not a picture")
    drive = read_drive(folder)
    assert list(drive.t) == [1.0, 2.0, 3.0]
    assert np.isnan(drive.car_score[0]) and drive.car_score[1] == pytest.approx(0.95)
    assert drive.x.shape == (3, 4356)
    assert list(read_drive(folder, 1.5, 2.5).t) == [2.0]


def test_replay_alarms_catches_a_long_missing_belt_but_not_a_short_one():
    times = np.arange(0.0, 120.0, 1.0)
    p = np.full(len(times), 0.95)  # worn ...
    p[(times >= 30) & (times < 35)] = 0.1  # ... 5 s missing: no alarm (hand, a turn)
    p[(times >= 60) & (times < 90)] = 0.1  # ... 30 s missing: unbuckled
    alarms = replay_alarms(times, p, CheckerSettings())
    assert len(alarms) == 1
    # 0.7.11: once worn, 85 % of 20 s - caught about 17 s after the unbuckling, and over
    # about 3 s after the belt is back (the 20 s window must fall to 50 % missing)
    assert 60 < alarms[0].start_s < 80 and 90 <= alarms[0].end_s <= 95


def test_replay_alarms_a_long_gap_is_no_driver():
    """98 s between two pictures: the driver was not seen - no alarm runs through it."""
    times = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 100.0])
    p = np.full(len(times), 0.1)
    alarms = replay_alarms(times, p, CheckerSettings())
    assert alarms and all(a.end_s < 20 for a in alarms)


# --- 4. the driver view ----------------------------------------------------------------


def test_the_view_is_a_full_size_square_around_the_driver_inside_the_frame():
    x1, y1, x2, y2 = view_box(FACE_BOX, FRAME)
    assert x2 - x1 == y2 - y1 == 640  # 4.5 x 140 = 630 -> at least 640: no enlarging
    assert 0 <= x1 and x2 <= 1280 and 0 <= y1 and y2 <= 720
    assert x1 < FACE_BOX[0] and FACE_BOX[2] < x2 and y1 < FACE_BOX[1]  # the face inside
    near = view_box((900.0, 100.0, 1100.0, 350.0), FRAME)  # a big face at the edge
    assert near[2] - near[0] == 720 and near[2] == 1280  # at most the height, shifted in


def test_found_boxes_move_back_to_frame_pixels():
    found = ObjectResult(
        (ObjectDetection("cigarette", CIG, 0.7, (10.0, 20.0, 30.0, 40.0)),),
        frozenset({CIG}),
        (640, 640),
    )
    moved = to_frame(found, (500, 60, 1140, 700), FRAME)
    assert moved.detections[0].box == (510.0, 80.0, 530.0, 100.0)
    assert moved.frame_size == FRAME


def test_without_a_face_the_view_is_kept_one_second_then_the_whole_frame():
    view = DriverView()
    box = view.box(0.0, FACE_BOX, FRAME)
    assert box is not None
    assert view.box(0.9, None, FRAME) == box
    assert view.box(1.2, None, FRAME) is None


class SizeDetector:
    """Remembers the size of each picture it was given."""

    def __init__(self, kinds):
        self.kinds, self.sizes = frozenset(kinds), []

    def detect(self, image):
        self.sizes.append(image.shape[:2])
        box = (5.0, 5.0, 15.0, 15.0)
        detections = tuple(ObjectDetection(k.value, k, 0.8, box) for k in self.kinds)
        return ObjectResult(detections, self.kinds, (image.shape[1], image.shape[0]))

    def describe(self):
        return "size"


def test_each_model_uses_the_view_its_choice_says():
    image = np.zeros((720, 1280, 3), np.uint8)
    view = view_box(FACE_BOX, FRAME)
    ours, coco = SizeDetector({CIG, BELT}), SizeDetector({PHONE})
    models = ObjectModels(ours, coco, ViewChoice(main="driver", phone="full"))
    assert models.wants_view()
    first = models.detect(image, view)  # ours: the driver view
    assert not models.wants_view()
    models.detect(image, view)  # coco: the whole frame
    assert ours.sizes == [(640, 640)] and coco.sizes == [(720, 1280)]
    assert first.frame_size == FRAME and first.detections[0].box[0] == view[0] + 5.0


def test_without_a_choice_file_everything_is_as_before(tmp_path):
    choice = load_choice(tmp_path / "missing.json")
    assert (choice.main, choice.phone) == ("full", "full")
    image = np.zeros((720, 1280, 3), np.uint8)
    ours = SizeDetector({CIG, BELT})
    ObjectModels(ours, None, choice).detect(image, view_box(FACE_BOX, FRAME))
    assert ours.sizes == [(720, 1280)]


def test_the_choice_file_round_trip_and_damage(tmp_path):
    chosen = {"main": "driver", "phone": "full", "made": "2026-11-10"}
    path = save_choice(chosen, tmp_path / "v.json")
    choice = load_choice(path)
    assert (choice.main, choice.phone) == ("driver", "full") and "2026-11-10" in choice.about
    path.write_text("{ broken")
    assert load_choice(path).main == "full"
    path.write_text(json.dumps({"main": "zoom"}))
    assert load_choice(path).main == "full"


# --- 5. the smoking tracker ------------------------------------------------------------


def track(sightings, seconds, rate=7.5):
    """Feed sightings (a function of t -> bool) at the object model's rate."""
    tracker = SmokingTracker(BehaviourSettings().cigarette, RepeatSettings())
    states = []
    for k in range(int(seconds * rate)):
        t = k / rate
        states.append((t, tracker.update(t, sightings(t))))
    return tracker, states


def first_on(states):
    return next((t for t, s in states if s.active), None)


def test_puffs_again_and_again_are_smoking_even_below_six_percent():
    """Drive 10, 33-293 s: a puff every ~18 s, seen for ~0.6 s each - 3.5 % of 30 s."""
    # from 20 s on (a half-empty first window would let the 6 % rule in): 4 % of 30 s
    tracker, states = track(lambda t: t >= 20 and (t % 18) < 0.6, 180)
    assert first_on(states) is not None and first_on(states) < 120
    assert tracker.by_repeat == 1  # it was the repeat rule, not the 6 % rule


def test_false_sightings_bunched_together_are_not_smoking():
    """Drive 5 (no cigarette): false frames came in at most 2 slots of 10 s."""
    # 1.4 s in all: 4.7 % of 30 s (drive 5's worst: 4.9 %), in 2 slots of 10 s
    _, states = track(lambda t: 40 <= t < 41 or 52 <= t < 52.4, 200)
    assert first_on(states) is None


def test_one_cigarette_is_one_event_across_the_pauses():
    """A clear cigarette, then puffs 45 s apart: SMOKING stays on between them."""

    def seen(t):
        return t < 25 or any(p <= t < p + 1 for p in (70, 115, 160))

    _, states = track(seen, 260)
    on = [s.active for t, s in states if 20 <= t <= 220]
    assert all(on)  # never off from 20 s to 60 s after the last puff (161 + 60)
    assert not states[-1][1].active  # and off after that


def test_a_clear_cigarette_is_still_found_in_twenty_seconds():
    _, states = track(lambda t: True, 25)
    assert first_on(states) == pytest.approx(20.0, abs=0.2)


# --- 6. the smoking session ------------------------------------------------------------


def test_choose_view_needs_clearly_more_and_no_more_false():
    assert choose_view(0.10, 0.30, 0.01, 0.01)[0] == "driver"
    assert choose_view(0.30, 0.34, 0.01, 0.01)[0] == "full"  # not clearly more
    assert choose_view(0.10, 0.30, 0.01, 0.05)[0] == "full"  # more false objects


def test_the_session_counts_each_view_and_chooses_the_better_one(tmp_path):
    steps = [
        Step("ready", 1.0, "ready", None),
        Step("none_wheel", 10.0, "none", "none"),
        Step("mouth", 10.0, "mouth", "cig"),
    ]
    collector = SmokeCollector(tmp_path / "s1", steps, models=("main",))
    face = FaceDetection(FACE_BOX, 0.9, np.zeros((5, 2)))
    result = FaceResult([face], face, None)
    image = np.zeros((720, 1280, 3), np.uint8)
    cig_box = (820.0, 330.0, 840.0, 345.0)  # at the mouth: in the driver zone

    def detect(model, frame, view):
        index = 2 if t >= 11.0 else 1
        found = index == 2 and (view is not None or int(t * 30) % 3 == 0)  # driver view: always
        detections = (ObjectDetection("cigarette", CIG, 0.8, cig_box),) if found else ()
        return ObjectResult(detections, frozenset({CIG, BELT}), FRAME)

    for k in range(21 * 30):
        t = k / 30
        collector.process(t, image, result, detect)
    view, why = collector.verdict("main")
    assert view == "driver", why
    verdict_ = collector.finish({})
    assert verdict_["main"] == "driver"
    assert verdict_["main_driver_found"] > verdict_["main_full_found"]
    assert (tmp_path / "s1" / "labels.csv").is_file()
    assert any(p.suffix == ".jpg" for p in (tmp_path / "s1").iterdir())


def test_the_smoking_tracker_forgets_old_sightings():
    """A whole drive of sightings: only the last 90 s are kept (memory stays small)."""
    tracker, _ = track(lambda t: True, 600)
    assert len(tracker._sightings) <= 90 * 7.5 + 2


def test_belt_checker_command_says_whether_it_passed(tmp_path, capsys):
    from dms.belt_checker import FEATURES, BeltModel
    from dms.belt_checker import main as checker_main

    zeros = np.zeros(FEATURES)
    about = {"passed": True, "trip_caught": 34, "drive_hours": 1.2}  # 0.7.10: real drives too
    model = BeltModel(zeros, 0.0, zeros, np.ones(FEATURES), about)
    path = model.save(tmp_path / "belt.npz")
    assert checker_main([str(path)]) == 0
    assert "PASSED" in capsys.readouterr().out
    assert checker_main([str(tmp_path / "missing.npz")]) == 1
