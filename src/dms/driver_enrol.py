"""Enrol a driver for Driver ID (0.9.0): about a minute, PARKED, once by day + once at night.

    python -m dms.driver_enrol --name Abdul --preview        # enrol (or add looks to) Abdul
    python -m dms.driver_enrol --name Abdul --from recordings/drive27_view   # from pictures
    python -m dms.driver_enrol --list                        # who is enrolled
    python -m dms.driver_enrol --test                        # who is in the seat now? (30 s)
    python -m dms.driver_enrol --forget Abdul                # delete Abdul's embeddings
    python -m dms.driver_enrol --name Desk --simulated --drivers data/drivers_desk  # desk

A voice (or a beep, without a TTS) starts each step; the terminal and the phone page
(--preview) say what to do. Every 0.3 s a good look (facing forward, sharp, not too dark -
face_id.judge_look) becomes 512 numbers. At the end the session is checked:

    looks       at least MIN_LOOKS good ones
    agreement   each look vs the session's average (cosine): median at least MIN_AGREE -
                a passenger leaning in, or two people, would pull it down
    others      not too close to a driver already enrolled (warns, does not refuse)

Only the numbers are saved (data/drivers/, readable by you only) - never a photo.
Enrol again at NIGHT with the same --name: the NoIR picture at night looks very
different, and the night looks are added to the day ones.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from dms import __version__
from dms.face_detection import FaceDetection
from dms.face_id import (
    DEFAULT_DRIVERS,
    DEFAULT_MODEL,
    LOOKS,
    SIMULATED_LOOKS,
    DriverIdentifier,
    DriverStore,
    FaceEmbedder,
    FaceIdError,
    IdSettings,
    LookSettings,
    judge_look,
    pictures_in,
    unit,
)
from dms.inference import ModelError

MIN_LOOKS = 15
MIN_AGREE = 0.55
MAX_LOOKS = 60  # kept per session: spread evenly over the session
LOOK_EVERY_S = 0.3


@dataclass(frozen=True)
class Step:
    name: str
    seconds: float
    prompt: str
    looks: bool  # take looks in this step?


STEPS: tuple[Step, ...] = (
    Step("ready", 6, "Parked. Sit as you drive, and look at the road.", False),
    Step("road", 12, "Look at the road ahead. Blink normally.", True),
    Step("left_mirror", 6, "Now look at the left mirror.", True),
    Step("centre_mirror", 6, "Now the centre mirror.", True),
    Step("right_mirror", 6, "Now the right mirror.", True),
    Step("gauges", 6, "Now look down at the speedometer.", True),
    Step("turns", 10, "Look at the road, and turn your head slowly a little left and right.", True),
    Step("done", 2, "Thank you. Saving.", False),
)


def step_at(steps: tuple[Step, ...], t: float) -> int:
    start = 0.0
    for index, step in enumerate(steps):
        start += step.seconds
        if t < start:
            return index
    return len(steps) - 1


class Enrolment:
    """Collects looks (no camera inside: the tests and --from feed it pictures)."""

    def __init__(
        self, embedder: FaceEmbedder, every_s: float = LOOK_EVERY_S, looks: LookSettings = LOOKS
    ) -> None:
        self.embedder = embedder
        self.looks = looks
        self.every_s = every_s
        self.vectors: list[np.ndarray] = []
        self.steps: list[str] = []
        self.brightness: list[float] = []
        self.frames = 0
        self.rejected: dict[str, int] = {}
        self._last_t: float | None = None

    def offer(self, t: float, image: np.ndarray, face: FaceDetection | None, step: str) -> bool:
        self.frames += 1
        if face is None:
            self.rejected["no face"] = self.rejected.get("no face", 0) + 1
            return False
        if self._last_t is not None and t - self._last_t < self.every_s:
            return False
        self._last_t = t
        look = judge_look(image, face, self.looks)
        if not look.ok or look.face is None:
            self.rejected[look.reason] = self.rejected.get(look.reason, 0) + 1
            return False
        self.vectors.append(self.embedder.embed(look.face))
        self.steps.append(step)
        self.brightness.append(look.brightness)
        return True

    def kept(self) -> np.ndarray:
        """At most MAX_LOOKS, spread evenly over the session (every pose keeps its share)."""
        vectors = np.stack(self.vectors)
        if len(vectors) <= MAX_LOOKS:
            return vectors
        index = np.linspace(0, len(vectors) - 1, MAX_LOOKS).round().astype(int)
        return vectors[index]

    def agreement(self) -> np.ndarray:
        """Each look's cosine similarity with the session's average look."""
        vectors = np.stack(self.vectors)
        return vectors @ unit(vectors.mean(axis=0))

    def verdict(self, store: DriverStore, name: str) -> tuple[bool, list[str]]:
        lines = []
        n = len(self.vectors)
        lines.append(f"Good looks : {n} (at least {MIN_LOOKS})")
        if self.rejected:
            why = ", ".join(f"{k} {v}" for k, v in sorted(self.rejected.items()))
            lines.append(f"Not used   : {why}")
        if n < MIN_LOOKS:
            lines.append("Result     : NOT SAVED - too few good looks (face the camera, light)")
            return False, lines
        agree = self.agreement()
        lines.append(
            f"Agreement  : median {np.median(agree):.2f}, lowest {agree.min():.2f} "
            f"(at least {MIN_AGREE} - one person, one face)"
        )
        if np.median(agree) < MIN_AGREE:
            lines.append("Result     : NOT SAVED - the looks disagree (two people? the passenger?)")
            return False, lines
        probe = unit(np.stack(self.vectors).mean(axis=0))
        for driver_id, score in store.scores(probe, self.embedder.fingerprint):
            profile = store.by_id(driver_id)
            if profile is None or profile.name.lower() == name.lower():
                continue
            note = " - TOO CLOSE: is this really someone else?" if score >= 0.35 else ""
            lines.append(f"vs {profile.name:8s}: score {score:.2f}{note}")
        lines.append(f"Light      : face brightness {np.median(self.brightness):.0f} of 255")
        return True, lines


def session_record(enrolment: Enrolment, source: str) -> dict[str, Any]:
    agree = enrolment.agreement()
    return {
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": source,
        "looks": len(enrolment.vectors),
        "kept": int(min(len(enrolment.vectors), MAX_LOOKS)),
        "agreement_median": round(float(np.median(agree)), 3),
        "brightness": round(float(np.median(enrolment.brightness)), 1),
        "version": __version__,
    }


# ---------------------------------------------------------------------------------------
# Live (camera) and from pictures
# ---------------------------------------------------------------------------------------


def monitor_args(args: argparse.Namespace) -> argparse.Namespace:
    from dms import driver_monitor as dm

    options = ["--no-objects", "--driver-id", str(args.model)]
    if args.simulated:
        options = ["--simulated", "--no-objects", "--driver-id", "auto"]
    return dm.build_parser().parse_args(options)


def prompt_player(args: argparse.Namespace) -> Callable[[Step], None]:
    """Says each step's prompt (a TTS voice), or beeps when there is no voice."""
    from dms.calibrate import make_cue
    from dms.voice import Message, Speaker, choose_engine

    beep = make_cue(args.audio)
    engine, line = choose_engine(args.voice) if args.audio != "none" else ("none", "off")
    print(f"Voice      : {line}")
    sentences: dict[str, Message] = {}
    if engine != "none":
        speaker = Speaker(engine)
        for step in STEPS:
            speaker.say(step.prompt)
        speaker.wait()
        made = [m for m in speaker.ready() if isinstance(m, Message)]
        sentences = {m.text: m for m in made}
    output = None
    if sentences:
        from dms.audio_output import CommandOutput, find_player

        player = find_player() if args.audio == "auto" else args.audio
        if player is not None:
            output = CommandOutput(player)
            output.start()

    def play(step: Step) -> None:
        message = sentences.get(step.prompt)
        if output is None or message is None:
            beep()
            return
        try:
            output.play(message)
        except Exception as error:  # a missing prompt must never stop the enrolment
            print(f"(no voice: {error})", file=sys.stderr)
            beep()

    return play


def run_live(args: argparse.Namespace, enrolment_factory) -> Enrolment:
    from dms import driver_monitor as dm
    from dms.camera import CameraSettings, open_camera
    from dms.camera_benchmark import run_benchmark

    m_args = monitor_args(args)
    play = prompt_player(args)
    preview = None
    if args.preview is not None:
        from dms.preview import PreviewServer, PreviewSettings

        preview = PreviewServer(PreviewSettings(port=args.preview))
    preview_context: contextlib.AbstractContextManager[object] = (
        preview if preview is not None else contextlib.nullcontext()
    )
    t0: list[int] = []
    shown = [-1]
    total = sum(s.seconds for s in STEPS) * args.seconds_scale
    holder: list[Enrolment] = []
    with (
        dm.open_models(m_args) as (analyzer, _),
        preview_context,
        open_camera(CameraSettings(fps=m_args.fps), fake=args.simulated) as camera,
    ):
        if analyzer.embedder is None:
            raise ModelError(f"the face model is not loaded: {analyzer.embedder_note}")
        looks = SIMULATED_LOOKS if args.simulated else LOOKS
        enrolment = enrolment_factory(analyzer.embedder, LOOK_EVERY_S, looks)
        holder.append(enrolment)
        if preview is not None:
            print(f"Preview    : {'  or  '.join(preview.addresses())}  (open it on your phone)")
            if args.wait_for_phone and not args.simulated:
                input("Open the page on your phone, then press Enter here to start... ")
        print(f"Enrolment  : {total:.0f} s, PARKED. Follow the voice.")

        def process(frame) -> None:
            if not t0:
                t0.append(frame.timestamp_ns)
            t = (frame.timestamp_ns - t0[0]) / 1e9
            index = step_at(STEPS, t / args.seconds_scale)
            step = STEPS[index]
            if index != shown[0]:
                shown[0] = index
                play(step)
                print(f"\n  [{t:5.1f} s] {step.prompt}")
            result = analyzer.analyze(frame.image)
            if step.looks:
                enrolment.offer(t, frame.image, result.driver, step.name)
            if preview is not None and preview.wants_frame():
                from dms.preview import draw_info

                preview.publish(
                    frame.image,
                    {
                        "mode": "calibrate",
                        "t": round(t, 1),
                        "step": step.name,
                        "prompt": f"{step.prompt}  ({len(enrolment.vectors)} looks)",
                        "left_s": 0,
                        "step_number": index + 1,
                        "steps": len(STEPS),
                        "face": result.driver is not None,
                        "conditions": [],
                        "draw": draw_info(result, None, (), None),
                    },
                )

        run_benchmark(camera, total, on_frame=process, progress=lambda _line: None)
    return holder[0]


def run_pictures(args: argparse.Namespace) -> Enrolment:
    """--from FOLDER: enrol from saved pictures (e.g. recordings/drive27_view)."""
    from dms import driver_monitor as dm

    m_args = monitor_args(args)
    with dm.open_models(m_args) as (analyzer, _):
        if analyzer.embedder is None:
            raise ModelError(f"the face model is not loaded: {analyzer.embedder_note}")
        enrolment = Enrolment(analyzer.embedder, every_s=0.0)
        paths = pictures_in(args.from_folder)[:: max(1, args.every)]
        for number, path in enumerate(paths):
            image = cv2.imread(str(path))
            if image is None:
                continue
            faces = analyzer.detector.detect(image)  # the biggest face (the view square's)
            face = max(faces, key=lambda f: f.area) if faces else None
            enrolment.offer(float(number), image, face, "pictures")
    return enrolment


def test_live(args: argparse.Namespace) -> int:
    """--test: who is in the seat now? The car's own decision rules, for --seconds."""
    from dms import driver_monitor as dm
    from dms.camera import CameraSettings, open_camera
    from dms.camera_benchmark import run_benchmark

    m_args = monitor_args(args)
    store = DriverStore(args.drivers)
    with (
        dm.open_models(m_args) as (analyzer, _),
        open_camera(CameraSettings(fps=m_args.fps), fake=args.simulated) as camera,
    ):
        if analyzer.embedder is None:
            raise ModelError(f"the face model is not loaded: {analyzer.embedder_note}")
        settings = IdSettings(give_up_s=args.seconds)
        looks = SIMULATED_LOOKS if args.simulated else LOOKS
        identifier = DriverIdentifier(analyzer.embedder, store, settings, looks)
        start = time.monotonic()
        t0: list[int] = []

        def process(frame) -> None:
            if not t0:
                t0.append(frame.timestamp_ns)
            t = (frame.timestamp_ns - t0[0]) / 1e9
            result = analyzer.analyze(frame.image)
            decided = identifier.offer(t, frame.image, result.driver, None)
            if decided is not None:
                print(f"  {t:6.1f} s  {decided.describe()}")
                identifier._start()  # noqa: SLF001 - keep deciding, for the test

        run_benchmark(camera, args.seconds + 1, on_frame=process, progress=lambda _l: None)
    print(f"Tested {time.monotonic() - start:.0f} s - {identifier.describe_run()}")
    return 0


# ---------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Driver ID: enrol, list, test, forget.")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--name", help="enrol this driver (again: adds looks)")
    what.add_argument("--list", action="store_true", help="who is enrolled")
    what.add_argument("--test", action="store_true", help="who is in the seat now?")
    what.add_argument("--forget", metavar="NAME", help="delete this driver's embeddings")
    parser.add_argument("--say-as", help="how the voice should say the name (e.g. Ab-dool)")
    parser.add_argument("--from", dest="from_folder", type=Path, help="enrol from pictures")
    parser.add_argument("--every", type=int, default=1, help="--from: every Nth picture")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="the face model")
    parser.add_argument("--drivers", type=Path, default=DEFAULT_DRIVERS)
    parser.add_argument("--seconds", type=float, default=30.0, help="--test: how long (30)")
    parser.add_argument("--seconds-scale", type=float, default=1.0, help="shorten (desk: 0.3)")
    parser.add_argument("--audio", default="auto", help="auto, paplay, pw-play, aplay, none")
    parser.add_argument("--voice", choices=("auto", "piper", "espeak", "none"), default="auto")
    parser.add_argument("--simulated", action="store_true", help="FakeCamera, no Hailo")
    parser.add_argument("--preview", type=int, nargs="?", const=8080, default=None)
    parser.add_argument("--no-wait", dest="wait_for_phone", action="store_false")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    from dms.camera import CameraError
    from dms.preview import PreviewError

    try:
        store = DriverStore(args.drivers)
        if args.list:
            if not store.profiles:
                print("Nobody is enrolled yet.")
            for p in store.profiles:
                sessions = ", ".join(
                    f"{s.get('date', '?')[:16]} ({s.get('looks', '?')} looks)" for s in p.sessions
                )
                print(f"  {p.name:12s} {len(p.embeddings):4d} looks  model {p.model}  {sessions}")
            return 0
        if args.forget:
            if store.forget(args.forget):
                print(f"{args.forget}: embeddings deleted.")
                return 0
            print(f"ERROR: nobody called {args.forget} is enrolled", file=sys.stderr)
            return 1
        if args.test:
            return test_live(args)
        if not args.name.strip() or len(args.name) > 40:
            parser.error("--name: 1 to 40 characters")
        if not 0.1 <= args.seconds_scale <= 3:
            parser.error("--seconds-scale: 0.1 to 3")
        if args.from_folder is not None:
            enrolment = run_pictures(args)
            source = f"pictures {args.from_folder}"
        else:
            enrolment = run_live(args, Enrolment)
            source = "simulated" if args.simulated else "camera"
        ok, lines = enrolment.verdict(store, args.name)
        print("\n" + "\n".join(lines))
        if not ok:
            return 1
        profile = store.add(
            args.name,
            enrolment.kept(),
            enrolment.embedder.fingerprint,
            session_record(enrolment, source),
            args.say_as,
        )
        print(
            f"Result     : SAVED - {profile.name} now has {len(profile.embeddings)} looks "
            f"({len(profile.sessions)} sessions) in {store.folder}/"
        )
        if len(profile.sessions) == 1:
            print("Next       : enrol once more in the other light (night, or day) - same --name")
        return 0
    except (FaceIdError, ModelError, CameraError, PreviewError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
