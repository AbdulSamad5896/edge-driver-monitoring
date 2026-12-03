"""Driver ID (0.9.0): alignment, look checks, the driver store and the decision rules."""

from __future__ import annotations

import os
import stat

import cv2
import numpy as np
import pytest

from dms.face_detection import FaceDetection
from dms.face_id import (
    ARCFACE_POINTS,
    SIMULATED_FINGERPRINT,
    DriverIdentifier,
    DriverStore,
    FaceEmbedder,
    FaceIdError,
    IdSettings,
    IdStatus,
    LookSettings,
    SimulatedFaceModel,
    align_face,
    face_geometry,
    judge_look,
    unit,
)
from dms.inference import InferenceModel, ModelError

RNG = np.random.default_rng(3)


def direction(seed: int) -> np.ndarray:
    return unit(np.random.default_rng(seed).normal(size=512))


def near(base: np.ndarray, noise: float, seed: int) -> np.ndarray:
    """A vector about cos = 1 / sqrt(1 + noise^2 * 512 / 512) from base (same person)."""
    wobble = np.random.default_rng(seed).normal(size=512) / np.sqrt(512)
    return unit(base + noise * wobble)


class ScriptModel(InferenceModel):
    """Returns the given vectors in turn, whatever the picture."""

    def __init__(self, vectors: list[np.ndarray]) -> None:
        super().__init__("script", (112, 112, 3))
        self.vectors = list(vectors)
        self.calls = 0

    def _run(self, image: np.ndarray) -> dict[str, np.ndarray]:
        v = self.vectors[min(self.calls, len(self.vectors) - 1)]
        self.calls += 1
        return {"fc1": v}


def textured_face(scale: float = 3.0, turn_px: float = 0.0):
    """A sharp, mid-grey picture and a face whose 5 points are the template x scale."""
    image = RNG.integers(60, 200, (480, 640, 3), dtype=np.uint8)
    image = cv2.GaussianBlur(image, (3, 3), 0)
    points = ARCFACE_POINTS * scale + [200, 80]
    points[2, 0] += turn_px
    box = (float(points[:, 0].min() - 40), 60.0, float(points[:, 0].max() + 40), 420.0)
    return image, FaceDetection(box, 0.9, points.astype(np.float32))


# --- one look -----------------------------------------------------------------------------


def test_alignment_puts_the_five_points_on_the_template():
    image = np.zeros((400, 400, 3), np.uint8)
    points = ARCFACE_POINTS * 2.5 + [60, 40]
    for x, y in points:
        cv2.circle(image, (int(round(x)), int(round(y))), 3, (255, 255, 255), -1)
    face = align_face(image, points)
    assert face.shape == (112, 112, 3)
    for x, y in ARCFACE_POINTS:
        assert face[int(round(y)), int(round(x))].max() > 100  # a white dot landed there


def test_alignment_undoes_a_tilted_head():
    angle = np.deg2rad(20)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    points = (ARCFACE_POINTS - 56) @ rotation.T * 2 + 200
    image = np.zeros((400, 400, 3), np.uint8)
    for x, y in points:
        cv2.circle(image, (int(round(x)), int(round(y))), 3, (255, 255, 255), -1)
    face = align_face(image, points)
    left_eye, right_eye = ARCFACE_POINTS[0], ARCFACE_POINTS[1]
    assert face[int(left_eye[1]), int(left_eye[0])].max() > 100
    assert face[int(right_eye[1]), int(right_eye[0])].max() > 100


def test_coinciding_points_cannot_be_aligned():
    with pytest.raises(FaceIdError):
        align_face(np.zeros((50, 50, 3), np.uint8), np.ones((5, 2)) * 10)


def test_face_geometry_front_and_turned():
    eye_px, turn, nose = face_geometry(ARCFACE_POINTS)
    assert eye_px == pytest.approx(35.24, abs=0.05)
    assert abs(turn) < 0.05
    assert 0.4 < nose < 0.6
    turned = ARCFACE_POINTS.copy()
    turned[2, 0] += 14  # nose 14 px towards one eye = 0.4 eye distances
    assert face_geometry(turned)[1] == pytest.approx(0.4, abs=0.02)


def test_judge_look_accepts_a_good_face_and_says_why_not_otherwise():
    image, face = textured_face()
    look = judge_look(image, face)
    assert look.ok and look.face is not None and look.face.shape == (112, 112, 3)
    _, turned = textured_face(turn_px=40)
    assert judge_look(image, turned).reason == "turned"
    _, small = textured_face(scale=0.5)
    assert judge_look(image, small).reason == "too small"
    unsure = FaceDetection(face.box, 0.3, face.keypoints)
    assert judge_look(image, unsure).reason == "unsure face"
    dark = (image // 8).astype(np.uint8)
    assert judge_look(dark, face).reason == "too dark"
    flat = np.full_like(image, 120)
    assert judge_look(flat, face).reason == "blurred"


# --- the network wrapper ------------------------------------------------------------------


def test_the_embedder_gives_length_one_and_counts_its_time():
    embedder = FaceEmbedder(ScriptModel([np.arange(512, dtype=np.float32)]), "x")
    v = embedder.embed(np.zeros((112, 112, 3), np.uint8))
    assert v.shape == (512,) and np.linalg.norm(v) == pytest.approx(1.0)
    assert embedder.looks == 1 and embedder.total_ms >= 0


def test_a_model_of_the_wrong_size_is_refused():
    class Wrong(ScriptModel):
        def __init__(self):
            InferenceModel.__init__(self, "wrong", (128, 128, 3))

    with pytest.raises(ModelError):
        FaceEmbedder(Wrong(), "x")


def test_the_simulated_model_is_one_stable_person():
    embedder = FaceEmbedder(SimulatedFaceModel(), SIMULATED_FINGERPRINT)
    a = embedder.embed(np.full((112, 112, 3), 90, np.uint8))
    b = embedder.embed(np.full((112, 112, 3), 160, np.uint8))
    assert 0.98 < float(a @ b) < 1.0


# --- the store ----------------------------------------------------------------------------


def test_the_store_saves_privately_and_reads_back(tmp_path):
    folder = tmp_path / "drivers"
    store = DriverStore(folder)
    looks = np.stack([near(direction(1), 0.3, s) for s in range(20)])
    store.add("Abdul", looks, "model-a", {"looks": 20})
    assert stat.S_IMODE(os.stat(folder).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(folder / "d1.npz").st_mode) == 0o600
    assert stat.S_IMODE(os.stat(folder / "drivers.json").st_mode) == 0o600
    again = DriverStore(folder)
    assert [p.name for p in again.profiles] == ["Abdul"]
    assert again.profiles[0].embeddings.shape == (20, 512)
    assert "photo" not in (folder / "drivers.json").read_text().lower().replace("photos", "")


def test_adding_looks_keeps_one_driver_and_ids_are_never_reused(tmp_path):
    store = DriverStore(tmp_path)
    store.add("Abdul", [direction(1)] * 3, "m", {})
    store.add("abdul", [direction(1)] * 2, "m", {}, say_as="Ab-dool")
    assert len(store.profiles) == 1 and len(store.profiles[0].embeddings) == 5
    assert store.profiles[0].say_as == "Ab-dool"
    store.add("Sara", [direction(2)], "m", {})
    assert store.forget("Sara") and not (tmp_path / "d2.npz").exists()
    store.add("Omar", [direction(3)], "m", {})
    assert store.find("Omar").id == "d3"  # d2 stays retired
    assert not store.forget("Nobody")


def test_another_models_numbers_are_never_compared(tmp_path):
    store = DriverStore(tmp_path)
    store.add("Abdul", [direction(1)], "model-a", {})
    assert store.usable("model-b") == []
    assert store.scores(direction(1), "model-b") == []
    with pytest.raises(FaceIdError, match="another model"):
        store.add("Abdul", [direction(1)], "model-b", {})


def test_scores_use_the_mean_of_the_three_best_matches(tmp_path):
    store = DriverStore(tmp_path)
    base = direction(1)
    store.add("A", [base, base, base, -base], "m", {})
    ((driver_id, score),) = store.scores(base, "m")
    assert driver_id == "d1" and score == pytest.approx(1.0, abs=1e-5)


def test_a_broken_index_is_an_error_not_a_crash(tmp_path):
    (tmp_path / "drivers.json").write_text("{broken")
    with pytest.raises(FaceIdError):
        DriverStore(tmp_path)


# --- deciding -----------------------------------------------------------------------------


def identifier_for(tmp_path, probes, enrolled=(("Abdul", 1),), settings=None):
    store = DriverStore(tmp_path)
    for name, seed in enrolled:
        store.add(name, np.stack([near(direction(seed), 0.6, s) for s in range(30)]), "m", {})
    embedder = FaceEmbedder(ScriptModel(probes), "m")
    return DriverIdentifier(embedder, store, settings or IdSettings())


def drive(identifier, seconds, face=True, speed=None, start=0.0, fps=10):
    image, detection = textured_face()
    decisions = []
    for i in range(int(seconds * fps)):
        t = start + i / fps
        decided = identifier.offer(t, image, detection if face else None, speed)
        if decided is not None:
            decisions.append(decided)
    return decisions


def test_the_enrolled_driver_is_known_after_five_good_looks(tmp_path):
    probes = [near(direction(1), 0.6, 100 + s) for s in range(40)]
    identifier = identifier_for(tmp_path, probes)
    (decided,) = drive(identifier, 5)
    assert decided.status == IdStatus.KNOWN and decided.name == "Abdul"
    assert decided.looks == 5 and decided.seconds == pytest.approx(1.2, abs=0.11)
    assert decided.score > 0.6 and decided.agree == 1.0
    assert not identifier.looking
    assert "Abdul" in decided.describe() and decided.record()["status"] == "known"


def test_it_stops_looking_once_it_knows(tmp_path):
    probes = [near(direction(1), 0.6, 100 + s) for s in range(40)]
    identifier = identifier_for(tmp_path, probes)
    drive(identifier, 20)
    assert identifier.embedder.looks == 5  # no more work for the Hailo


def test_a_stranger_is_unknown_after_eight_looks(tmp_path):
    probes = [near(direction(9), 0.6, 200 + s) for s in range(40)]
    identifier = identifier_for(tmp_path, probes)
    (decided,) = drive(identifier, 10)
    assert decided.status == IdStatus.UNKNOWN and decided.name is None
    assert decided.looks == 8
    assert len(identifier.best_faces()) == 5


def test_a_face_between_the_thresholds_is_unverified_after_the_time_limit(tmp_path):
    middle = unit(direction(1) * 0.25 + direction(9) * 0.97)  # score ~0.38 with his looks
    identifier = identifier_for(tmp_path, [middle], settings=IdSettings(give_up_s=20))
    (decided,) = drive(identifier, 25)
    assert decided.status == IdStatus.UNVERIFIED
    assert decided.t == pytest.approx(20.0, abs=0.11)
    assert "between" in decided.reason


def test_no_good_look_at_all_is_unverified_with_the_reason(tmp_path):
    identifier = identifier_for(tmp_path, [direction(1)], settings=IdSettings(give_up_s=5))
    image = np.full((480, 640, 3), 10, np.uint8)  # far too dark
    _, detection = textured_face()
    decided = [identifier.offer(i / 10, image, detection) for i in range(80)]
    (last,) = [d for d in decided if d is not None]
    assert last.status == IdStatus.UNVERIFIED and "too dark" in last.reason


def test_two_lookalike_drivers_need_a_clear_margin(tmp_path):
    a, b = direction(1), unit(direction(1) + 0.15 * direction(2))  # nearly the same face
    store = DriverStore(tmp_path)
    store.add("A", [a] * 5, "m", {})
    store.add("B", [b] * 5, "m", {})
    identifier = DriverIdentifier(FaceEmbedder(ScriptModel([a]), "m"), store,
                                  IdSettings(give_up_s=10))  # fmt: skip
    (decided,) = drive(identifier, 12)
    assert decided.status == IdStatus.UNVERIFIED  # never a coin toss between A and B


def test_the_right_one_of_two_drivers(tmp_path):
    probes = [near(direction(2), 0.6, 300 + s) for s in range(40)]
    identifier = identifier_for(tmp_path, probes, enrolled=(("Abdul", 1), ("Sara", 2)))
    (decided,) = drive(identifier, 5)
    assert decided.name == "Sara" and decided.second < 0.3


def test_an_empty_seat_while_parked_starts_a_new_identification(tmp_path):
    probes = [near(direction(1), 0.6, 100 + s) for s in range(5)]
    probes += [near(direction(9), 0.6, 400 + s) for s in range(40)]
    identifier = identifier_for(tmp_path, probes)
    first = drive(identifier, 3)
    drive(identifier, 20, face=False, speed=50.0, start=3)  # face lost while DRIVING: nothing
    assert identifier.looking is False
    drive(identifier, 59, face=False, speed=0.0, start=23)  # 59 s no face, parked: wait
    assert identifier.looking is False  # 0.9.9 part 3: 60 s (was 30: looking down is no face)
    drive(identifier, 2, face=False, speed=0.0, start=82)  # 61 s empty seat, parked
    assert identifier.looking is True
    second = drive(identifier, 10, start=90)
    assert first[0].name == "Abdul" and second[0].status == IdStatus.UNKNOWN
    assert len(identifier.decisions) == 2


def test_looks_are_taken_at_most_every_0_3_s(tmp_path):
    probes = [near(direction(1), 0.6, 100 + s) for s in range(40)]
    identifier = identifier_for(tmp_path, probes)
    drive(identifier, 1.0, fps=30)
    assert identifier.embedder.looks == 4  # 0.0, 0.3, 0.6, 0.9 s


def test_rejected_looks_are_counted_for_the_report(tmp_path):
    identifier = identifier_for(tmp_path, [direction(1)])
    image, detection = textured_face()
    shift = np.zeros((5, 2), np.float32)
    shift[2, 0] = 40  # the nose far to one side
    turned = FaceDetection(detection.box, 0.9, detection.keypoints + shift)
    for i in range(10):
        identifier.offer(i / 3, image, turned)
    assert identifier.rejected == {"turned": 10}
    assert identifier.describe_run().startswith("no decision")


def test_look_settings_can_be_relaxed(tmp_path):
    flat = np.full((480, 640, 3), 120, np.uint8)
    _, face = textured_face()
    assert not judge_look(flat, face).ok
    assert judge_look(flat, face, LookSettings(min_sharpness=0)).ok
