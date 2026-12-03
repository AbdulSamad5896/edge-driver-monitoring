"""Train and EXAM the eye network (0.7.15; 0.8.1: EYES OFF THE ROAD) - sessions and drives.

    python -m dms.eye_net_train                      (everything in recordings/)
    python -m dms.eye_net_train --replay recordings/drive22_eyes    (a drive, the net)

What it does, in order:

1. The pictures - always the eye NEARER the camera (--eye, default your right eye):
   parked eye sessions (recordings/eyes/NAME/labels.csv: open / closed per step, from
   dms.eye_collect) and real drives (recordings/driveN_eyes/, both eyes side by side, every
   0.5 s - 0.2 s from 0.7.15 on), with the drive's signals CSV next to them for the head
   angles. A picture is JUDGED only if the car would judge it: the light check passes
   (eye_net.light_problem) and, on a drive, the head is within 15 degrees of the road.
2. The labels - 0.8.1: is the eye HIDDEN (closed, or looking down so far the lid covers
   it)? Sessions: the step's label, without its first 0.8 s (still reacting); the
   looking-down steps of --steps down (hands, phone, chest, console) count as hidden, the
   quick glances (glance_down) are not learned from - but must never make an alert.
   Drives: visible - you were driving - except the pictures in data/eye_labels/driveN.csv,
   each checked by eye WITH the driver picture of the same moment:
       closed   eyes shut: hidden
       down     LOOKING DOWN (hands, phone, cigarette, lap): hidden - from the windshield
                it looks like a closed eye (0.7.16 learned it as open: that failed on the
                day-3/4/5 sessions)
       exclude  left out: the truth unknown (no driver picture close enough, a hand
                at the face, a picture between a blink and a glance)
3. The features: every picture through the network (eye_net.EyeExtractor), cached (--cache).
4. The exam - every session and every drive judged by a network that NEVER SAW IT, at the
   alert level (eye_net.ClosureTracker: EYES OFF THE ROAD = hidden 2 s without a break):
     sessions  every eye-hidden step caught (the alert fires in it); none in an eye-visible
               step (road, gauges, mirrors, squint, head back, chin down) or on the glances
     drives    an alert at 20 km/h+ is real if its pictures were checked closed or down,
               false otherwise
   PASS = >= 90 % of the judgeable hidden steps caught, at most 1 false alert in the
   sessions, at most 1 per hour of judged driving, >= 1 hour of it, and a session with the
   looking-down steps.
5. The final network: learned from everything, saved with its exam (models/eye_net.npz)
   and three reference eyes, so the Pi can prove it gets the same numbers.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from dms.belt_checker import BeltModel, fit
from dms.eye_net import (
    NET_FEATURES,
    NET_PATH,
    ClosureSettings,
    ClosureTracker,
    EyeExtractor,
    EyeNetError,
    LightSettings,
    eye_model_passed,
    light_problem,
    load_model,
)

STRENGTHS = (0.001, 0.01)  # the L2 penalty (belt_checker.fit): the exam picks one
HIDDEN_POSES = frozenset({"hands_down", "phone_down", "chest_down", "console_down"})
GLANCE_POSES = frozenset({"glance_down"})  # down and up, ~1 s each: never an alert
LABELS = Path("data/eye_labels")
REACT_S = 0.8  # the first 0.8 s of a step: still reacting - not learned
OPEN_GRACE_S = 1.0  # closures starting this soon after an open step began: the last step's
HEAD_LIMIT_DEG = 15.0  # drowsiness.EyeSettings.head_limit_deg: the car judges eyes only here
ALARM_SPEED_KMH = 20.0  # the eye alerts sound only this fast - the exam counts a drive's
#                         false alerts (and its hours) only there too
DRIVE_NAME = re.compile(r"^(\d+(?:\.\d+)?)_([a-z])\.png$")
KEEP_CLOSED = 0.90  # PASS: eye-hidden steps caught
MAX_SESSION_FALSE = 1
MAX_FALSE_PER_HOUR = 1.0
MIN_DRIVE_HOURS = 1.0


@dataclass
class Source:
    """One session or drive: its pictures in time order."""

    name: str
    kind: str  # "session" or "drive"
    paths: list[Path]
    t: np.ndarray
    label: np.ndarray  # 1 closed, 0 open, -1 not learned (reacting / excluded)
    judged: np.ndarray  # would the car judge this picture (light, head)?
    step: np.ndarray  # sessions: the step number; drives: 0
    pose: list[str]
    eyes: list[np.ndarray] = field(default_factory=list)
    moving: np.ndarray | None = None  # drives: at alarm speed (None = sessions: always)
    x: np.ndarray | None = None  # features of the judged pictures, in their order

    @property
    def learn(self) -> np.ndarray:
        return self.judged & (self.label >= 0)

    def hours(self) -> float:
        """Judged time at alarm speed."""
        if len(self.t) < 2:
            return 0.0
        gap = float(np.median(np.diff(self.t)))
        counted = self.judged if self.moving is None else self.judged & self.moving
        return float(counted.sum()) * gap / 3600

    def moving_at(self, when: float) -> bool:
        if self.moving is None:
            return True
        k = int(np.clip(np.searchsorted(self.t, when), 0, len(self.t) - 1))
        return bool(self.moving[k])


def pick_eye(picture: np.ndarray, which: str) -> np.ndarray:
    """A drive picture holds both eyes (image left = the driver's right eye)."""
    if which == "left":
        return cv2.flip(picture[:, 64:128], 1)
    return picture[:, :64]


def load_session(folder: Path, which: str, light: LightSettings) -> Source:
    rows = list(csv.DictReader((folder / "labels.csv").open(encoding="utf-8")))
    paths, t, label, step, pose, eyes = [], [], [], [], [], []
    starts: dict[str, float] = {}
    for row in rows:
        starts.setdefault(row["step"], float(row["t"]))
    for row in rows:
        path = folder / (row["right"] if which == "right" else row["left"])
        eye = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if eye is None:
            continue
        if which == "left":
            eye = cv2.flip(eye, 1)
        since = float(row["t"]) - starts[row["step"]]
        paths.append(path)
        t.append(float(row["t"]))
        hidden = row["label"] == "closed" or row["pose"] in HIDDEN_POSES
        unsure = since < REACT_S or row["pose"] in GLANCE_POSES
        label.append(-1 if unsure else int(hidden))
        step.append(int(row["step"]))
        pose.append(row["pose"])
        eyes.append(eye)
    judged = np.array([not light_problem(e, light) for e in eyes], bool)
    return Source(
        folder.name, "session", paths, np.array(t), np.array(label), judged,
        np.array(step), pose, eyes,
    )  # fmt: skip


def head_angles(signals: Path) -> tuple[np.ndarray, ...]:
    """t, yaw, pitch (relative to the road, as recorded), speed from a drive's signals CSV."""
    t, yaw, pitch, speed = [], [], [], []

    def number(text: str | None) -> float:
        return float(text) if text else np.nan

    with signals.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            try:
                t.append(float(row["t"]))
                yaw.append(number(row.get("yaw")))
                pitch.append(number(row.get("pitch")))
                speed.append(number(row.get("speed_kmh")))
            except ValueError:
                continue
    return np.array(t), np.array(yaw), np.array(pitch), np.array(speed)


def drive_labels(folder: Path, labels: Path) -> dict[str, str]:
    name = folder.name.removesuffix("_eyes")
    path = labels / f"{name}.csv"
    if not path.is_file():
        return {}
    return {row["picture"]: row["label"] for row in csv.DictReader(path.open(encoding="utf-8"))}


def load_drive(folder: Path, which: str, light: LightSettings, labels: Path) -> Source:
    found = sorted(
        (float(m.group(1)), p) for p in folder.iterdir() if (m := DRIVE_NAME.match(p.name))
    )
    signals = folder.with_name(folder.name.removesuffix("_eyes") + "_signals.csv")
    st, yaw, pitch, speed = head_angles(signals) if signals.is_file() else (np.zeros(0),) * 4
    marks = drive_labels(folder, labels)
    paths, t, label, eyes, ok, moving, pose = [], [], [], [], [], [], []
    for when, path in found:
        picture = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if picture is None or picture.shape[1] < 128:
            continue
        eye = pick_eye(picture, which)
        head_ok = fast = False
        if len(st):
            k = int(np.clip(np.searchsorted(st, when), 0, len(st) - 1))
            near = min((k - 1, k), key=lambda i: abs(st[max(i, 0)] - when))
            near = max(near, 0)
            if abs(st[near] - when) <= 0.2:
                y, p = yaw[near], pitch[near]
                head_ok = bool(abs(y) <= HEAD_LIMIT_DEG and abs(p) <= HEAD_LIMIT_DEG)
                fast = bool(speed[near] >= ALARM_SPEED_KMH)  # NaN (unknown) -> False
        mark = marks.get(path.name, "open")
        paths.append(path)
        t.append(when)
        label.append({"closed": 1, "down": 1, "exclude": -1}.get(mark, 0))  # down = hidden
        pose.append("down" if mark == "down" else "")
        eyes.append(eye)
        ok.append(head_ok and not light_problem(eye, light))
        moving.append(fast)
    n = len(paths)
    return Source(
        folder.name.removesuffix("_eyes"), "drive", paths, np.array(t), np.array(label),
        np.array(ok, bool), np.zeros(n, int), pose, eyes, np.array(moving, bool),
    )  # fmt: skip


def add_features(
    sources: list[Source], extractor: EyeExtractor, cache: Path | None, which: str
) -> None:
    stored: dict[str, np.ndarray] = {}
    if cache is not None and cache.is_file():
        with np.load(cache, allow_pickle=False) as data:
            stored = {key: data[key] for key in data.files}
    fresh = 0
    for source in sources:
        keys, todo = [], []
        for k in np.flatnonzero(source.judged):
            key = hashlib.sha1(source.eyes[k].tobytes()).hexdigest() + which
            keys.append(key)
            if key not in stored:
                todo.append((key, source.eyes[k]))
        for i in range(0, len(todo), 64):
            batch = todo[i : i + 64]
            for (key, _), f in zip(
                batch, extractor.features_batch([e for _, e in batch]), strict=True
            ):
                stored[key] = f
            fresh += len(batch)
            if fresh and fresh % 1024 < 64:
                print(f"  ... {fresh} new pictures through the network", flush=True)
        source.x = np.vstack([stored[k] for k in keys]) if keys else np.zeros((0, NET_FEATURES))
    if cache is not None and fresh:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **stored)


def training_set(sources: list[Source]) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for s in sources:
        judged_label = s.label[s.judged]
        keep = judged_label >= 0
        xs.append(s.x[keep])
        ys.append(judged_label[keep])
    return np.vstack(xs), np.concatenate(ys)


def probabilities(model: BeltModel, source: Source) -> list[float | None]:
    """One answer per picture: P(closed), or None where the car would not judge."""
    p = model.probability(source.x) if len(source.x) else np.zeros(0)
    out: list[float | None] = [None] * len(source.t)
    for k, value in zip(np.flatnonzero(source.judged), p, strict=True):
        out[k] = float(value)
    return out


def closures(source: Source, answers: list[float | None], s: ClosureSettings) -> ClosureTracker:
    tracker = ClosureTracker(s)
    for when, p in zip(source.t, answers, strict=True):
        tracker.update(float(when), p)
    tracker.finish()
    return tracker


@dataclass(frozen=True)
class SessionExam:
    name: str
    closed_steps: int  # judgeable eye-HIDDEN steps (closed, or looking down - 0.8.1)
    caught: int  # of those, steps the alert fired in
    false: tuple[str, ...]  # alerts in eye-visible steps and on the glances
    unjudged: int  # pictures the light check refused
    down_steps: int = 0  # judgeable LOOKING-DOWN steps (eye_collect --steps down, 0.7.16)


@dataclass(frozen=True)
class DriveExam:
    name: str
    hours: float
    false: tuple[float, ...]  # alerts at 20 km/h+ on pictures checked VISIBLE: the errors
    real: tuple[float, ...] = ()  # alerts with a picture checked closed or down: real ones
    down: tuple[float, ...] = ()  # of the real ones: while LOOKING DOWN (not closed)


def alerts(found: list, s: ClosureSettings) -> list:
    """The stretches that make an EYES OFF THE ROAD alert (hidden alert_s or more)."""
    return [c for c in found if c.kind(s) == "EYES_OFF_ROAD"]


def exam_session(source: Source, answers: list[float | None], s: ClosureSettings) -> SessionExam:
    found = alerts(closures(source, answers, s).closures, s)
    closed_steps = caught = down_steps = 0
    false: list[str] = []
    for step in sorted(set(source.step.tolist())):
        rows = np.flatnonzero(source.step == step)
        start, end = source.t[rows[0]], source.t[rows[-1]]
        pose = source.pose[rows[0]]
        judgeable = source.judged[rows].mean() >= 0.6
        fires = [(c.fires_at(s), c) for c in found]
        if pose in HIDDEN_POSES and judgeable:
            down_steps += 1
        if pose in GLANCE_POSES:  # quick looks down and up: never an alert
            false += [f"{pose}@{f:.0f}s" for f, _ in fires if start <= f <= end + 0.2]
            continue
        labels = source.label[rows]
        if (labels == 1).sum() > (labels == 0).sum():  # an eye-hidden step
            if judgeable:
                closed_steps += 1
                caught += any(f <= end + 0.2 and c.hidden_s + c.start >= start + REACT_S
                              for f, c in fires)  # fmt: skip
        else:
            false += [
                f"{pose}@{f:.0f}s" for f, _ in fires if start + OPEN_GRACE_S <= f <= end + 0.2
            ]
    return SessionExam(
        source.name, closed_steps, caught, tuple(false), int((~source.judged).sum()), down_steps
    )


def exam_drive(source: Source, answers: list[float | None], s: ClosureSettings) -> DriveExam:
    """Pictures left out of the labels (a hand, a maybe-blink: the truth unknown) count as
    'cannot judge' here. An alert whose pictures hold one checked closed or looking down is
    a real one - the eyes WERE off the road; every other alert at 20 km/h+ is false."""
    answers = [None if source.label[k] < 0 else a for k, a in enumerate(answers)]
    false, real, down = [], [], []
    for c in alerts(closures(source, answers, s).closures, s):
        if not source.moving_at(c.fires_at(s)):
            continue
        inside = (source.t >= c.start) & (source.t <= c.end)
        if (source.label[inside] == 1).any():
            real.append(round(c.start, 1))
            if any(source.pose[k] == "down" for k in np.flatnonzero(inside)):
                down.append(round(c.start, 1))
        else:
            false.append(round(c.start, 1))
    return DriveExam(source.name, source.hours(), tuple(false), tuple(real), tuple(down))


@dataclass(frozen=True)
class Verdict:
    strength: float
    sessions: tuple[SessionExam, ...]
    drives: tuple[DriveExam, ...]

    @property
    def closed_steps(self) -> int:
        return sum(e.closed_steps for e in self.sessions)

    @property
    def caught(self) -> int:
        return sum(e.caught for e in self.sessions)

    @property
    def session_false(self) -> int:
        return sum(len(e.false) for e in self.sessions)

    @property
    def drive_false(self) -> int:
        return sum(len(e.false) for e in self.drives)

    @property
    def drive_hours(self) -> float:
        return sum(e.hours for e in self.drives)

    def reasons(self) -> list[str]:
        why = []
        if not self.closed_steps or self.caught < KEEP_CLOSED * self.closed_steps:
            why.append(f"eye-hidden steps caught {self.caught}/{self.closed_steps} (needs >= 90 %)")
        if self.session_false > MAX_SESSION_FALSE:
            why.append(f"{self.session_false} false alerts in the sessions (max 1)")
        if not any(e.down_steps for e in self.sessions):  # 0.7.16: the hardest look-alike
            why.append("no parked session with the looking-down steps (eye_collect --steps down)")
        hours = self.drive_hours
        if hours < MIN_DRIVE_HOURS:
            why.append(f"only {hours:.2f} h of judged driving (needs >= 1 h)")
        elif self.drive_false > MAX_FALSE_PER_HOUR * hours:
            why.append(f"{self.drive_false} false alerts in {hours:.2f} h of driving")
        return why

    @property
    def passed(self) -> bool:
        return not self.reasons()


def exam(sources: list[Source], strength: float, s: ClosureSettings) -> Verdict:
    """Every source judged by a network trained on all the others."""
    sessions, drives = [], []
    for held in sources:
        x, y = training_set([o for o in sources if o is not held])
        model = fit(x, y, strength)
        answers = probabilities(model, held)
        if held.kind == "session":
            sessions.append(exam_session(held, answers, s))
        else:
            drives.append(exam_drive(held, answers, s))
    return Verdict(strength, tuple(sessions), tuple(drives))


def describe(v: Verdict) -> list[str]:
    lines = [f"strength {v.strength}:"]
    for e in v.sessions:
        if e.closed_steps == 0:
            lines.append(
                f"  {e.name:<10} not judgeable ({e.unjudged} pictures refused by the light check)"
            )
            continue
        lines.append(
            f"  {e.name:<10} eye-hidden steps caught {e.caught}/{e.closed_steps}, "
            f"false alerts {len(e.false)} {list(e.false)[:4]}"
        )
    for e in v.drives:
        lines.append(
            f"  {e.name:<10} {e.hours:4.2f} h judged, "
            f"false alerts {len(e.false)} {list(e.false)[:4]}"
            + (f", real {len(e.real)} {list(e.real)[:4]}" if e.real else "")
            + (f" ({len(e.down)} looking down)" if e.down else "")
        )
    verdict = "PASS" if v.passed else "FAIL: " + "; ".join(v.reasons())
    lines.append(
        f"  total: {v.caught}/{v.closed_steps} caught, {v.session_false} false in sessions, "
        f"{v.drive_false} false in {v.drive_hours:.2f} h of driving - {verdict}"
    )
    return lines


def find_sources(args: argparse.Namespace) -> tuple[list[Path], list[Path]]:
    sessions = args.session or sorted(
        p for p in Path("recordings/eyes").glob("*") if (p / "labels.csv").is_file()
    )
    drives = args.drive or sorted(Path("recordings").glob("drive*_eyes"))
    return sessions, drives


def golden(model: BeltModel, sources: list[Source]) -> list[dict]:
    """Three judged eyes - a closed one, an open one, a doubtful one - and their answers."""
    items = []
    for s in sources:
        if s.kind != "session" or not s.judged.any():
            continue
        p = probabilities(model, s)
        idx = [k for k in np.flatnonzero(s.judged)]
        closed = [k for k in idx if s.label[k] == 1]
        opened = [k for k in idx if s.label[k] == 0]
        for k in closed[:1] + opened[:1] + opened[len(opened) // 2 : len(opened) // 2 + 1]:
            items.append({"eye": s.eyes[k].tolist(), "probability": p[k]})
        break
    return items


def replay(folder: Path, args: argparse.Namespace) -> int:
    """The installed network over one drive's eye pictures: every hidden stretch of 0.5 s+."""
    try:
        model = load_model(args.net)
        source = load_drive(folder, args.eye, LightSettings(), args.labels)
        add_features([source], EyeExtractor(), None, args.eye)
    except (EyeNetError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    s = ClosureSettings()
    tracker = closures(source, probabilities(model, source), s)
    gap = float(np.median(np.diff(source.t))) if len(source.t) > 1 else 0.0
    print(
        f"Drive    : {source.name}, {len(source.t)} pictures (one every {gap:.1f} s), "
        f"{source.hours():.2f} h judged at alarm speed"
    )
    if gap > 0.3:
        print("           (with a picture every 0.5 s, a stretch is measured to 0.5 s only)")
    for c in tracker.closures:
        fire = c.fires_at(s)
        slow = "" if fire is None or source.moving_at(fire) else "  (below 20 km/h: no alert)"
        print(f"  {c.start:8.2f} s  hidden {c.hidden_s:4.2f} s  {c.kind(s)}{slow}")
    print(
        f"Hidden   : eyes off the road {tracker.count('EYES_OFF_ROAD')} times "
        f"({s.alert_s:g} s+), {tracker.count('short')} shorter (0.5-{s.alert_s:g} s)"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and exam the eye network (0.8.1).")
    parser.add_argument("--session", type=Path, action="append", help="recordings/eyes/NAME (all)")
    parser.add_argument("--drive", type=Path, action="append", help="recordings/driveN_eyes (all)")
    parser.add_argument("--labels", type=Path, default=LABELS, help=f"({LABELS})")
    parser.add_argument("--eye", choices=("right", "left"), default="right")
    parser.add_argument("--cache", type=Path, default=Path("models/eye_net_cache.npz"))
    parser.add_argument("--out", type=Path, default=NET_PATH, help=f"({NET_PATH})")
    parser.add_argument("--net", type=Path, default=NET_PATH, help="(--replay) the network")
    parser.add_argument("--replay", type=Path, help="a drive's eye pictures: run the network")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.replay is not None:
        return replay(args.replay, args)
    session_paths, drive_paths = find_sources(args)
    light = LightSettings()
    sources = [load_session(p, args.eye, light) for p in session_paths]
    sources += [load_drive(p, args.eye, light, args.labels) for p in drive_paths]
    sources = [s for s in sources if len(s.t)]
    if not any(s.kind == "session" for s in sources):
        print("ERROR: no eye sessions (recordings/eyes/NAME/labels.csv)", file=sys.stderr)
        return 1
    print(
        f"Pictures : {sum(len(s.t) for s in sources)} - "
        f"{sum(s.kind == 'session' for s in sources)} sessions, "
        f"{sum(s.kind == 'drive' for s in sources)} drives; "
        f"{sum(int(s.judged.sum()) for s in sources)} judged",
        flush=True,
    )
    try:
        add_features(sources, EyeExtractor(threads=4), args.cache, args.eye)
    except EyeNetError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    s = ClosureSettings()
    verdicts = []
    for strength in STRENGTHS:
        v = exam(sources, strength, s)
        verdicts.append(v)
        for line in describe(v):
            print(line, flush=True)
    best = max(verdicts, key=lambda v: (v.passed, -(v.session_false + v.drive_false), v.caught))
    x, y = training_set(sources)
    model = fit(x, y, best.strength)
    model.about = {
        "kind": "eye_net",
        "target": "hidden",  # 0.8.1: closed OR looking down - one EYES OFF THE ROAD alert
        "trained": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "eye": args.eye,
        "strength": best.strength,
        "pictures": int(len(y)),
        "sessions": [e.name for e in best.sessions],
        "drives": [e.name for e in best.drives],
        "closed_steps": best.closed_steps,
        "closed_caught": best.caught,
        "session_false": best.session_false,
        "drive_false": best.drive_false,
        "drive_hours": round(best.drive_hours, 3),
        "passed": best.passed,
        "reasons": best.reasons(),
        "golden": [],
    }
    model.about["golden"] = golden(model, sources)
    model.save(args.out)
    print(f"Result   : {'PASS' if best.passed else 'FAIL'} at strength {best.strength}")
    print(f"Saved    : {args.out} - {'PASSED' if eye_model_passed(model) else 'NOT PASSED'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
