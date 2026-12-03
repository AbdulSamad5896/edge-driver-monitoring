"""Driver ID (0.9.0): WHO is in the driver's seat - face recognition on the Hailo-8.

    camera frame
        |  SCRFD (already running): the driver's box + 5 points (eyes, nose, mouth corners)
        v
    align_face()        -> 112 x 112 face, eyes and mouth always in the same place
        |
        v
    judge_look()        -> only good looks: facing forward, big, sharp, not too dark
        |
        v
    FaceEmbedder        -> 512 numbers (the "embedding"), length 1
        |  arcface_mobilefacenet.hef on the Hailo-8 (~2 ms), or the same network as ONNX
        |  on the CPU (tests, and the check that the Hailo gives the same answers)
        v
    DriverStore.scores()-> how close to each enrolled driver (cosine similarity, -1 to 1)
        |
        v
    DriverIdentifier    -> KNOWN Abdul / UNKNOWN driver / UNVERIFIED (could not decide)

Why an embedding: ArcFace was trained on millions of faces so that pictures of the SAME
person give nearly the same 512 numbers, and different people different ones. "Nearly the
same" is measured with the cosine similarity: the dot product of two length-1 vectors,
1.0 = identical, around 0 = unrelated. Enrolment (driver_enrol.py) stores about 40 of
your embeddings; recognising = comparing a few new looks with them.

Privacy: only the embeddings are stored (data/drivers/, readable by you only), never a
photo of an enrolled driver, and nothing here ever leaves the Pi.

Commands (on the Pi, in the project folder, venv active):

    python -m dms.face_id --check                       # model, timing, Hailo vs ONNX
    python -m dms.face_id --rescore recordings/drive27_view   # who is in each picture
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from dms.face_detection import FaceDetection
from dms.inference import InferenceModel, ModelError
from dms.safe_files import write_bytes_safely, write_safely

DEFAULT_MODEL = Path("models/arcface_mobilefacenet.hef")
DEFAULT_ONNX = Path("models/arcface_mobilefacenet.onnx")  # the same network, for the CPU
DEFAULT_DRIVERS = Path("data/drivers")
FACE_SIZE = 112
EMBEDDING_SIZE = 512

# Where ArcFace wants the 5 points in its 112 x 112 input (InsightFace's standard template).
# Same order as SCRFD's keypoints: image-left eye, image-right eye, nose, image-left mouth
# corner, image-right mouth corner.
ARCFACE_POINTS = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


class FaceIdError(RuntimeError):
    """Driver ID cannot work (no model, a broken store...). The message says what to do."""


# ---------------------------------------------------------------------------------------
# One look: straighten the face, decide whether it is good enough
# ---------------------------------------------------------------------------------------


def align_face(image_bgr: np.ndarray, keypoints: np.ndarray, size: int = FACE_SIZE) -> np.ndarray:
    """The face turned, scaled and moved so its 5 points sit on ArcFace's template.

    A "similarity transform" (rotation + one scale + shift, no stretching) is fitted from
    the 5 detected points to the 5 template points with least squares; warpAffine then
    draws the 112 x 112 face. Without this the network sees a tilted, off-centre face and
    its numbers are much less reliable.
    """
    points = np.asarray(keypoints, dtype=np.float32).reshape(5, 2)
    template = ARCFACE_POINTS * (size / FACE_SIZE)
    matrix, _ = cv2.estimateAffinePartial2D(points, template, method=cv2.LMEDS)
    if matrix is None:  # the 5 points are degenerate (all on one spot)
        raise FaceIdError("cannot align a face whose 5 points coincide")
    return cv2.warpAffine(image_bgr, matrix, (size, size), borderValue=(0, 0, 0))


@dataclass(frozen=True)
class LookSettings:
    """What makes a look good enough to recognise a face from."""

    min_score: float = 0.60  # SCRFD's confidence
    min_eye_px: float = 24.0  # eye centre to eye centre in the camera picture
    max_turn: float = 0.30  # nose off the eyes' middle, in eye distances (~ +-30 degrees)
    nose_low: float = 0.25  # nose height between the eyes (0) and the mouth (1)
    nose_high: float = 0.80
    min_sharpness: float = 15.0  # variance of the Laplacian of the 112 x 112 face
    min_brightness: float = 35.0  # mean grey of the 112 x 112 face
    max_brightness: float = 225.0


@dataclass(frozen=True)
class Look:
    """One face picture judged for recognition."""

    ok: bool
    reason: str  # "" when ok, else why not ("turned", "too small", "blurred"...)
    face: np.ndarray | None  # the 112 x 112 aligned face (BGR), when it could be made
    sharpness: float = 0.0
    brightness: float = 0.0
    turn: float = 0.0


def face_geometry(keypoints: np.ndarray) -> tuple[float, float, float]:
    """(eye distance px, turn, nose height) from SCRFD's 5 points.

    turn: how far the nose is beside the middle of the eyes, along the eye line, in eye
    distances - about 0 facing the camera, +-0.3 at about 30 degrees.
    nose height: where the nose sits between the eye line (0) and the mouth (1) - about
    0.5 facing the camera, lower when the head is bowed, higher when it is raised.
    """
    k = np.asarray(keypoints, dtype=np.float64).reshape(5, 2)
    eyes_mid = (k[0] + k[1]) / 2
    mouth_mid = (k[3] + k[4]) / 2
    along = k[1] - k[0]
    eye_px = float(np.hypot(*along))
    if eye_px < 1e-6:
        return 0.0, 0.0, 0.0
    unit = along / eye_px
    down = np.array([-unit[1], unit[0]])  # 90 degrees from the eye line, towards the mouth
    turn = float((k[2] - eyes_mid) @ unit) / eye_px
    mouth_depth = float((mouth_mid - eyes_mid) @ down)
    nose_height = float((k[2] - eyes_mid) @ down) / mouth_depth if mouth_depth > 1e-6 else 0.0
    return eye_px, turn, nose_height


LOOKS = LookSettings()
# --simulated: the pretend camera's picture is smooth, so sharpness and light are not judged
SIMULATED_LOOKS = LookSettings(min_sharpness=0.0, min_brightness=0.0, max_brightness=255.0)


def judge_look(image_bgr: np.ndarray, face: FaceDetection, settings: LookSettings = LOOKS) -> Look:
    """Is this face good enough to recognise? The cheap checks first, the picture last."""
    s = settings
    if face.score < s.min_score:
        return Look(False, "unsure face", None)
    eye_px, turn, nose = face_geometry(face.keypoints)
    if eye_px < s.min_eye_px:
        return Look(False, "too small", None, turn=turn)
    if abs(turn) > s.max_turn:
        return Look(False, "turned", None, turn=turn)
    if not s.nose_low <= nose <= s.nose_high:
        return Look(False, "head up or down", None, turn=turn)
    aligned = align_face(image_bgr, face.keypoints)
    grey = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    centre = grey[16:104, 16:96]  # the face itself, not the black corners
    brightness = float(centre.mean())
    sharpness = float(cv2.Laplacian(centre, cv2.CV_64F).var())
    reason = ""
    if brightness < s.min_brightness:
        reason = "too dark"
    elif brightness > s.max_brightness:
        reason = "too bright"
    elif sharpness < s.min_sharpness:
        reason = "blurred"
    return Look(not reason, reason, aligned, sharpness, brightness, turn)


# ---------------------------------------------------------------------------------------
# The network: face in, 512 numbers out
# ---------------------------------------------------------------------------------------


def unit(vector: np.ndarray) -> np.ndarray:
    """The vector scaled to length 1 (a zero vector stays zero)."""
    v = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 0 else v


class FaceEmbedder:
    """Any face model (Hailo, ONNX on the CPU, simulated) -> a length-1 embedding."""

    def __init__(self, model: InferenceModel, fingerprint: str) -> None:
        height, width, channels = model.input_shape
        if (height, width, channels) != (FACE_SIZE, FACE_SIZE, 3):
            raise ModelError(
                f"{model.name} is not a 112x112 face model (input {model.input_shape})"
            )
        self.model = model
        self.fingerprint = fingerprint  # which model made the numbers (DriverStore checks it)
        self.last_ms = 0.0
        self.looks = 0
        self.total_ms = 0.0

    def embed(self, face_bgr: np.ndarray) -> np.ndarray:
        """The aligned 112 x 112 BGR face -> 512 numbers of total length 1."""
        start = time.perf_counter()
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)  # ArcFace was trained on RGB
        outputs = self.model.infer(rgb)
        vector = unit(next(iter(outputs.values())))
        self.last_ms = (time.perf_counter() - start) * 1000
        self.looks += 1
        self.total_ms += self.last_ms
        return vector

    def describe(self) -> str:
        return f"{self.model.name} ({self.fingerprint[:12]})"


class OnnxFaceModel(InferenceModel):
    """The same ArcFace network as an .onnx file, on the CPU with ONNX Runtime.

    Input: a 112 x 112 RGB picture (uint8, as the Hailo model takes it). The Hailo model has
    the normalisation (pixel - 127.5) / 127.5 built in; here it is done in numpy.
    """

    def __init__(self, path: Path, mean: float = 127.5, std: float = 127.5) -> None:
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise ModelError("onnxruntime is missing - pip install onnxruntime") from error
        if not Path(path).is_file():
            raise ModelError(f"{path} not found - scripts/get_face_id_model.sh downloads it")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self._session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        first = self._session.get_inputs()[0]
        self._input = first.name
        shape = [d if isinstance(d, int) else 1 for d in first.shape]
        self._channels_first = len(shape) == 4 and shape[1] == 3
        self.mean, self.std = mean, std
        super().__init__(Path(path).stem, (FACE_SIZE, FACE_SIZE, 3))

    def _run(self, image: np.ndarray) -> dict[str, np.ndarray]:
        x = (image.astype(np.float32) - self.mean) / self.std
        x = x.transpose(2, 0, 1)[None] if self._channels_first else x[None]
        outputs = self._session.run(None, {self._input: np.ascontiguousarray(x)})
        return {"embedding": np.asarray(outputs[0], dtype=np.float32).reshape(-1)}


class SimulatedFaceModel(InferenceModel):
    """For --simulated: every face is the same pretend person, with a little variation.

    The pretend camera has no real face, so the embedding is a fixed direction plus a small
    part that follows the picture's brightness - enrol it once and a simulated drive
    recognises it, which tests everything around the model.
    """

    def __init__(self, person: int = 0) -> None:
        super().__init__("simulated_arcface", (FACE_SIZE, FACE_SIZE, 3))
        rng = np.random.default_rng(1000 + person)
        self._base = unit(rng.normal(size=EMBEDDING_SIZE))
        self._wobble = unit(np.random.default_rng(7).normal(size=EMBEDDING_SIZE))

    def _run(self, image: np.ndarray) -> dict[str, np.ndarray]:
        shade = float(image.mean()) / 255.0 - 0.5
        return {"embedding": self._base + 0.15 * shade * self._wobble}


def file_fingerprint(path: Path) -> str:
    """A short, stable name for one model file: the first 16 hex digits of its SHA-1."""
    digest = hashlib.sha1()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


SIMULATED_FINGERPRINT = "simulated"


def load_embedder(device: Any, path: Path) -> FaceEmbedder:
    """The face model on an open HailoDevice (.hef), or on the CPU (.onnx)."""
    path = Path(path)
    if not path.is_file():
        raise ModelError(f"{path} not found - run: ./scripts/get_face_id_model.sh")
    model = OnnxFaceModel(path) if path.suffix == ".onnx" else device.load(path)
    return FaceEmbedder(model, file_fingerprint(path))


# ---------------------------------------------------------------------------------------
# The enrolled drivers: data/drivers/
# ---------------------------------------------------------------------------------------


@dataclass
class DriverProfile:
    """One enrolled driver. The embeddings live in <id>.npz next to drivers.json."""

    id: str  # "d1", "d2"... never reused
    name: str  # as written: "Abdul"
    say_as: str  # as the voice should say it (usually the same)
    model: str  # fingerprint of the model that made the embeddings
    created: str
    sessions: list[dict[str, Any]] = field(default_factory=list)
    embeddings: np.ndarray = field(
        default_factory=lambda: np.zeros((0, EMBEDDING_SIZE), np.float32), repr=False
    )


class DriverStore:
    """The enrolled drivers in one folder: drivers.json (names) + one .npz per driver.

    The folder is readable by its owner only (chmod 700) and every file 600. Files are
    written power-cut safe (temporary file + rename, safe_files.py).
    """

    def __init__(self, folder: Path = DEFAULT_DRIVERS) -> None:
        self.folder = Path(folder)
        self.profiles: list[DriverProfile] = []
        self.next_number = 1
        self.problems: list[str] = []
        self._load()

    # --- reading -----------------------------------------------------------------------

    def _load(self) -> None:
        index = self.folder / "drivers.json"
        if not index.is_file():
            return
        try:
            data = json.loads(index.read_text())
        except (OSError, json.JSONDecodeError) as error:
            raise FaceIdError(f"{index} cannot be read ({error})") from error
        self.next_number = int(data.get("next_number", 1))
        for entry in data.get("drivers", []):
            profile = DriverProfile(
                entry["id"],
                entry["name"],
                entry.get("say_as") or entry["name"],
                entry.get("model", ""),
                entry.get("created", ""),
                list(entry.get("sessions", [])),
            )
            npz = self.folder / f"{profile.id}.npz"
            try:
                with np.load(npz) as saved:
                    profile.embeddings = np.asarray(saved["embeddings"], dtype=np.float32)
            except (OSError, KeyError, ValueError) as error:
                self.problems.append(f"{profile.name}: {npz.name} cannot be read ({error})")
                continue
            self.profiles.append(profile)

    def find(self, name: str) -> DriverProfile | None:
        wanted = name.strip().lower()
        return next((p for p in self.profiles if p.name.lower() == wanted), None)

    def usable(self, fingerprint: str) -> list[DriverProfile]:
        """The drivers enrolled with THIS model (another model's numbers mean nothing)."""
        return [p for p in self.profiles if p.model == fingerprint and len(p.embeddings)]

    def scores(self, probe: np.ndarray, fingerprint: str, top: int = 3) -> list[tuple[str, float]]:
        """(driver id, score) for each usable driver, best first.

        Score = the mean of the `top` highest cosine similarities between the probe and the
        driver's stored embeddings: one stored look from the same angle and light counts,
        but a single lucky look cannot carry it alone.
        """
        out = []
        p = unit(probe)
        for profile in self.usable(fingerprint):
            sims = profile.embeddings @ p
            best = np.sort(sims)[-min(top, len(sims)) :]
            out.append((profile.id, float(best.mean())))
        return sorted(out, key=lambda pair: -pair[1])

    def by_id(self, driver_id: str) -> DriverProfile | None:
        return next((p for p in self.profiles if p.id == driver_id), None)

    # --- writing -----------------------------------------------------------------------

    def _private_folder(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        os.chmod(self.folder, 0o700)  # rwx for you, nothing for anyone else

    def save(self) -> None:
        self._private_folder()
        for profile in self.profiles:
            buffer = io.BytesIO()
            np.savez(buffer, embeddings=profile.embeddings.astype(np.float32))
            path = write_bytes_safely(self.folder / f"{profile.id}.npz", buffer.getvalue())
            os.chmod(path, 0o600)
        data = {
            "about": "dms driver ID - embeddings only, never photos; never uploaded",
            "next_number": self.next_number,
            "drivers": [
                {k: v for k, v in asdict(p).items() if k != "embeddings"} for p in self.profiles
            ],
        }
        index = write_safely(self.folder / "drivers.json", lambda f: json.dump(data, f, indent=1))
        os.chmod(index, 0o600)

    def add(
        self,
        name: str,
        embeddings: np.ndarray,
        fingerprint: str,
        session: dict[str, Any],
        say_as: str | None = None,
    ) -> DriverProfile:
        """A new driver, or more looks for one already enrolled (same model only)."""
        vectors = np.stack([unit(v) for v in embeddings]).astype(np.float32)
        profile = self.find(name)
        if profile is not None and profile.model != fingerprint:
            raise FaceIdError(
                f"{profile.name} was enrolled with another model ({profile.model}) - "
                f"forget them first: python -m dms.driver_enrol --forget {profile.name}"
            )
        if profile is None:
            profile = DriverProfile(
                f"d{self.next_number}",
                name.strip(),
                (say_as or name).strip(),
                fingerprint,
                datetime.now().astimezone().isoformat(timespec="seconds"),
            )
            self.next_number += 1
            self.profiles.append(profile)
            profile.embeddings = vectors
        else:
            profile.embeddings = np.vstack([profile.embeddings, vectors])
            if say_as:
                profile.say_as = say_as.strip()
        profile.sessions.append(session)
        self.save()
        return profile

    def forget(self, name: str) -> bool:
        """Delete a driver and their embeddings. False if there is no such driver."""
        profile = self.find(name)
        if profile is None:
            return False
        self.profiles.remove(profile)
        (self.folder / f"{profile.id}.npz").unlink(missing_ok=True)
        self.save()
        return True


# ---------------------------------------------------------------------------------------
# Deciding who it is
# ---------------------------------------------------------------------------------------


class IdStatus(StrEnum):
    LOOKING = "looking"
    KNOWN = "known"
    UNKNOWN = "unknown"  # clearly nobody enrolled
    UNVERIFIED = "unverified"  # no clear decision in time (dark, turned away, in between)


@dataclass(frozen=True)
class IdSettings:
    """When a few looks are enough. The thresholds come from your own pictures (0.9.0):
    enrolled from the first minute of drive 26 (day) and drive 25 (night), single looks of
    YOU on the 12 drives scored median 0.74-0.88 (98.8 % of looks at 0.35 or more), while
    1,727 faces of OTHER people (fleet.zip, cig.zip, passengers) scored at most 0.33."""

    look_every_s: float = 0.3  # at most ~3 looks a second (each ~2 ms on the Hailo)
    decide_after: int = 5  # good looks before any decision
    keep_looks: int = 20  # the newest looks used for the decision
    accept: float = 0.45  # the probe's score must reach this (others: at most 0.33) ...
    margin: float = 0.10  # ... beat the 2nd best driver by this much ...
    agree: float = 0.60  # ... and this share of single looks must pick the same driver
    look_accept: float = 0.35  # a single look "picks" a driver at this score
    reject: float = 0.30  # all clearly below this = unknown driver (others: median 0.14) ...
    unknown_after: int = 8  # ... once this many good looks agree on that
    give_up_s: float = 90.0  # no decision by then = unverified
    # seat empty this long while parked: look again (a new driver?). 60 s since 0.9.9 part 3
    # (was 30): drive95, parked, the driver looked down for over 30 s - no face, so the seat
    # looked empty and he was greeted a second time. The same driver found again is no
    # longer greeted again either (driver_id.py).
    swap_empty_s: float = 60.0
    parked_kmh: float = 3.0


@dataclass(frozen=True)
class Identity:
    """The decision (or the state while looking)."""

    status: IdStatus
    driver_id: str | None = None
    name: str | None = None
    say_as: str | None = None
    score: float | None = None  # the probe's score for the best driver
    second: float | None = None  # ... and for the 2nd best (None with one driver)
    agree: float | None = None  # share of single looks that picked the best driver
    looks: int = 0
    seconds: float = 0.0  # from the first face to the decision
    t: float = 0.0  # when decided (drive seconds)
    reason: str = ""

    def describe(self) -> str:
        if self.status == IdStatus.LOOKING:
            return f"looking ({self.looks} good looks)"
        score = f"score {self.score:.2f}" if self.score is not None else "no score"
        if self.second is not None:
            score += f", next {self.second:.2f}"
        if self.agree is not None:
            score += f", {100 * self.agree:.0f} % of looks agree"
        what = {
            IdStatus.KNOWN: f"{self.name}",
            IdStatus.UNKNOWN: "UNKNOWN driver (nobody enrolled)",
            IdStatus.UNVERIFIED: "UNVERIFIED (could not decide)",
        }[self.status]
        why = f" - {self.reason}" if self.reason else ""
        return f"{what} at {self.t:.1f} s: {score}; {self.looks} looks in {self.seconds:.1f} s{why}"

    def record(self) -> dict[str, Any]:
        """For the trip file and the clips' .json."""
        return {
            "status": str(self.status),
            "id": self.driver_id,
            "name": self.name,
            "score": None if self.score is None else round(self.score, 3),
            "second": None if self.second is None else round(self.second, 3),
            "agree": None if self.agree is None else round(self.agree, 2),
            "looks": self.looks,
            "seconds": round(self.seconds, 1),
            "t": round(self.t, 1),
        }


class DriverIdentifier:
    """Looks at the driver until it can say who it is, then stops (no more Hailo work).

    Feed it every frame with offer(); it returns an Identity on the frame it DECIDES (once
    per driver), else None. It looks again after the seat was empty for swap_empty_s while
    parked - a new driver may have sat down.
    """

    def __init__(
        self,
        embedder: FaceEmbedder,
        store: DriverStore,
        settings: IdSettings | None = None,
        looks: LookSettings = LOOKS,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.s = settings or IdSettings()
        self.look_settings = looks
        self.drivers = store.usable(embedder.fingerprint)
        self.decisions: list[Identity] = []
        self.rejected: dict[str, int] = {}  # why looks were not good enough, for the report
        self._start()

    def _start(self) -> None:
        self.status = IdStatus.LOOKING
        self._first_t: float | None = None
        self._last_look_t: float | None = None
        self._vectors: list[np.ndarray] = []
        self._faces: list[tuple[float, np.ndarray]] = []  # (sharpness, face) best 5
        self._empty_since: float | None = None

    @property
    def identity(self) -> Identity | None:
        return self.decisions[-1] if self.decisions else None

    @property
    def looking(self) -> bool:
        return self.status == IdStatus.LOOKING

    def best_faces(self) -> list[np.ndarray]:
        """Up to 5 of the sharpest aligned faces of this driver (kept for unknown drivers)."""
        return [face for _, face in self._faces]

    def offer(
        self,
        t: float,
        image_bgr: np.ndarray,
        face: FaceDetection | None,
        speed_kmh: float | None = None,
    ) -> Identity | None:
        if not self.looking:
            self._watch_seat(t, face, speed_kmh)
            return None
        if face is None:
            return self._give_up(t)
        if self._first_t is None:
            self._first_t = t
        if self._last_look_t is not None and t - self._last_look_t < self.s.look_every_s:
            return self._give_up(t)
        self._last_look_t = t
        look = judge_look(image_bgr, face, self.look_settings)
        if not look.ok or look.face is None:
            self.rejected[look.reason] = self.rejected.get(look.reason, 0) + 1
            return self._give_up(t)
        self._vectors.append(self.embedder.embed(look.face))
        self._faces = sorted([*self._faces, (look.sharpness, look.face)], key=lambda f: -f[0])[:5]
        return self._decide(t) or self._give_up(t)

    def _watch_seat(self, t: float, face: FaceDetection | None, speed: float | None) -> None:
        parked = speed is None or speed < self.s.parked_kmh
        if face is not None or not parked:
            self._empty_since = None
            return
        if self._empty_since is None:
            self._empty_since = t
        elif t - self._empty_since >= self.s.swap_empty_s:
            self._start()  # someone may sit down: look again

    def _scores(self, vectors: list[np.ndarray]) -> tuple[list[tuple[str, float]], float]:
        """The probe's scores per driver, and the share of single looks picking the best."""
        probe = unit(np.mean(vectors, axis=0))
        ranked = self.store.scores(probe, self.embedder.fingerprint)
        if not ranked:
            return ranked, 0.0
        best_id = ranked[0][0]
        votes = 0
        for v in vectors:
            single = self.store.scores(v, self.embedder.fingerprint)
            if single and single[0][0] == best_id and single[0][1] >= self.s.look_accept:
                votes += 1
        return ranked, votes / len(vectors)

    def _decide(self, t: float) -> Identity | None:
        vectors = self._vectors[-self.s.keep_looks :]
        if len(vectors) < self.s.decide_after:
            return None
        ranked, agree = self._scores(vectors)
        best = ranked[0][1] if ranked else -1.0
        second = ranked[1][1] if len(ranked) > 1 else None
        clear = second is None or best - second >= self.s.margin
        if ranked and best >= self.s.accept and clear and agree >= self.s.agree:
            return self._finish(t, IdStatus.KNOWN, ranked, agree)
        if len(vectors) >= self.s.unknown_after and best < self.s.reject:
            return self._finish(t, IdStatus.UNKNOWN, ranked, agree)
        return None

    def _give_up(self, t: float) -> Identity | None:
        if self._first_t is None or t - self._first_t < self.s.give_up_s:
            return None
        vectors = self._vectors[-self.s.keep_looks :]
        if not vectors:
            reason = "no good look at the face"
            if self.rejected:
                worst = max(self.rejected, key=lambda k: self.rejected[k])
                reason += f" (mostly: {worst})"
            return self._finish(t, IdStatus.UNVERIFIED, [], None, reason)
        ranked, agree = self._scores(vectors)
        if len(vectors) < self.s.decide_after:
            why = f"only {len(vectors)} good looks"
        else:
            why = "between the thresholds"
        return self._finish(t, IdStatus.UNVERIFIED, ranked, agree, why)

    def _finish(
        self,
        t: float,
        status: IdStatus,
        ranked: list[tuple[str, float]],
        agree: float | None,
        reason: str = "",
    ) -> Identity:
        best = self.store.by_id(ranked[0][0]) if ranked else None
        known = status == IdStatus.KNOWN and best is not None
        identity = Identity(
            status,
            best.id if known else None,
            best.name if known else None,
            best.say_as if known else None,
            ranked[0][1] if ranked else None,
            ranked[1][1] if len(ranked) > 1 else None,
            agree,
            len(self._vectors),
            t - (self._first_t if self._first_t is not None else t),
            t,
            reason,
        )
        self.status = status
        self.decisions.append(identity)
        return identity

    def describe_run(self) -> str:
        """The report line."""
        if not self.decisions:
            return f"no decision ({len(self._vectors)} good looks)"
        e = self.embedder
        ms = e.total_ms / e.looks if e.looks else 0.0
        text = "; ".join(d.describe() for d in self.decisions)
        return f"{text}; {e.looks} looks, {ms:.1f} ms each"


# ---------------------------------------------------------------------------------------
# Command line: --check and --rescore (on the Pi)
# ---------------------------------------------------------------------------------------


def cosine_table(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity of each row of a with the same row of b."""
    return np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def pictures_in(folder: Path) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".jpg", ".png"))


def check(args: argparse.Namespace) -> int:
    """The model loads, one look's time, and (with the .onnx) that the Hailo agrees."""
    from dms.face_detection import FaceDetector
    from dms.hailo_runtime import HailoDevice

    store = DriverStore(args.drivers)
    with HailoDevice() as device:
        embedder = load_embedder(device, args.model)
        detector = FaceDetector(device.load(args.detector))
        print(f"Face ID model : {args.model} ({embedder.model.input_shape}, {embedder.describe()})")
        rng = np.random.default_rng(0)
        faces = [rng.integers(0, 255, (FACE_SIZE, FACE_SIZE, 3), dtype=np.uint8)]
        if args.pictures is not None:  # real faces: aligned from the pictures
            faces = []
            for path in pictures_in(args.pictures)[:: max(1, args.every)][:40]:
                image = cv2.imread(str(path))
                found = detector.detect(image) if image is not None else []
                if found:
                    faces.append(align_face(image, found[0].keypoints))
        vectors = [embedder.embed(face) for face in faces]
        times = []
        for _ in range(30):
            embedder.embed(faces[0])
            times.append(embedder.last_ms)
        print(f"One look      : median {np.median(times):.2f} ms, max {max(times):.2f} ms")
        verdict = 0
        if Path(args.onnx).is_file() and args.pictures is not None and faces:
            cpu = FaceEmbedder(OnnxFaceModel(args.onnx), "onnx")
            reference = np.stack([cpu.embed(face) for face in faces])
            agree = cosine_table(np.stack(vectors), reference)
            ok = float(agree.min()) >= 0.95
            print(
                f"Hailo vs ONNX : {len(faces)} faces, cosine min {agree.min():.3f}, median "
                f"{np.median(agree):.3f} - {'PASS' if ok else 'FAIL (preprocessing?)'}"
            )
            verdict = 0 if ok else 1
        else:
            print("Hailo vs ONNX : skipped (needs --pictures FOLDER and the .onnx file)")
    usable = store.usable(embedder.fingerprint)
    names = ", ".join(f"{p.name} ({len(p.embeddings)} looks)" for p in usable) or "nobody yet"
    print(f"Enrolled      : {names}")
    other = [p.name for p in store.profiles if p not in usable]
    if other:
        print(f"Other model   : {', '.join(other)} - enrol them again")
    return verdict


def rescore(args: argparse.Namespace) -> int:
    """Who is in each picture of a folder (e.g. recordings/drive27_view)."""
    from dms.face_detection import FaceDetector
    from dms.hailo_runtime import HailoDevice

    store = DriverStore(args.drivers)
    rows = []
    with HailoDevice() as device:
        embedder = load_embedder(device, args.model)
        detector = FaceDetector(device.load(args.detector))
        if not store.usable(embedder.fingerprint):
            print("Nobody is enrolled with this model - python -m dms.driver_enrol first")
            return 1
        for path in pictures_in(args.rescore)[:: max(1, args.every)]:
            image = cv2.imread(str(path))
            faces = detector.detect(image) if image is not None else []
            if not faces:
                rows.append((path.name, "no face", None))
                continue
            look = judge_look(image, faces[0])
            if not look.ok or look.face is None:
                rows.append((path.name, look.reason, None))
                continue
            ranked = store.scores(embedder.embed(look.face), embedder.fingerprint)
            name = store.by_id(ranked[0][0]).name if ranked else "?"  # type: ignore[union-attr]
            rows.append((path.name, name, ranked[0][1] if ranked else None))
    scored = [r for r in rows if r[2] is not None]
    for name, who, score in rows if args.list else []:
        print(f"  {name:28s} {who:16s} {'' if score is None else f'{score:.3f}'}")
    if scored:
        values = np.array([r[2] for r in scored])
        print(
            f"Pictures      : {len(rows)}, good looks {len(scored)}; score median "
            f"{np.median(values):.3f}, 10th percentile {np.percentile(values, 10):.3f}"
        )
    skipped: dict[str, int] = {}
    for _, why, score in rows:
        if score is None:
            skipped[why] = skipped.get(why, 0) + 1
    if skipped:
        print("Not used      : " + ", ".join(f"{k} {v}" for k, v in sorted(skipped.items())))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Driver ID: check the face model, rescore.")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--check", action="store_true", help="model, timing, Hailo vs ONNX")
    what.add_argument("--rescore", type=Path, help="a folder of pictures: who is in each")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="the face model .hef")
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX, help="the same, as .onnx")
    parser.add_argument("--detector", type=Path, default=Path("models/scrfd_10g.hef"))
    parser.add_argument("--drivers", type=Path, default=DEFAULT_DRIVERS)
    parser.add_argument("--pictures", type=Path, help="--check: faces from this folder")
    parser.add_argument("--every", type=int, default=1, help="use every Nth picture")
    parser.add_argument("--list", action="store_true", help="--rescore: one line per picture")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(None if argv is None else list(argv))
    try:
        return check(args) if args.check else rescore(args)
    except (ModelError, FaceIdError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
