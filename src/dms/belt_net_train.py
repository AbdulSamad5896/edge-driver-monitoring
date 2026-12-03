"""Train and EXAM the belt network (update 0.7.11) - parked sessions and real drives.

    python -m dms.belt_net_train \\
        --worn-drive recordings/drive16_chest@40-2400 \\
        --off-drive recordings/drive17_chest@1660-2056 ...

(long: put it in a script, or use scripts/train_belt_net.sh, which holds the drives that
are labelled so far). What it does, in order:

1. The pictures. Parked sessions (recordings/belt/*/labels.csv: belt on / off per step),
   every 2nd picture. Real drives, chest squares (driveN_chest/): a stretch where you KNOW
   the belt was on (--worn-drive FOLDER@FROM-TO) - every 4th picture - or off
   (--off-drive FOLDER@FROM-TO) - every picture (they are rare). Labelled by looking at the
   driveN_view/ pictures, never by guessing.
2. The features: every square through the two networks (belt_net.Extractor), kept in a
   cache (--cache) so a second run takes seconds, not minutes.
3. The exam - every session and every drive judged by a checker that NEVER SAW IT:
     sessions  the alarm test of belt_train (false alarms in belt-on steps, belt-off steps
               caught, unbuckling in a trip caught)
     drives    the real belt rule over the drive (belt_rescore.replay_alarms): false
               alarms per hour while worn; every unbuckled stretch must be caught
   PASS = belt_train's session verdict AND at most 1 false alarm per hour of real driving
   AND every --off-drive stretch caught.
4. The final checker: learned from everything, saved with its exam (models/belt_net.npz),
   plus three reference squares and their answers, so the Pi can prove it gets the same
   numbers (python -m dms.belt_net --check).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from dms import __version__
from dms.belt_checker import BeltCheckerError, CheckerSettings, fit
from dms.belt_collect import DEFAULT_FOLDER
from dms.belt_net import NET_PATH, Extractor
from dms.belt_rescore import NAME as CHEST_NAME
from dms.belt_rescore import replay_alarms
from dms.belt_train import (
    PASS_DRIVE_ALARMS_PER_H,
    Session,
    SessionResult,
    judge_session,
    totals,
    verdict,
)

STRENGTHS = (0.2, 1.0)
SPEC = re.compile(r"^(?P<path>.+?)@(?P<start>\d+(?:\.\d+)?)-(?P<end>\d+(?:\.\d+)?)$")
DRIVE_GAP_S = 6.0  # every 4th drive picture: answers up to ~4 s apart are one stretch


@dataclass
class Group:
    """One session or one drive: what the exam holds out together."""

    name: str
    kind: str  # "session" or "drive"
    y: np.ndarray
    t: np.ndarray
    step: np.ndarray
    paths: list[Path]
    x: np.ndarray | None = None


def session_groups(folder: Path, every: int) -> list[Group]:
    groups = []
    for sub in sorted(p for p in folder.iterdir() if (p / "labels.csv").is_file()):
        with (sub / "labels.csv").open() as file:
            rows = [r for r in csv.DictReader(file) if r["label"] in ("on", "off")][::every]
        if not rows:
            continue
        groups.append(
            Group(
                sub.name,
                "session",
                np.array([1.0 if r["label"] == "on" else 0.0 for r in rows]),
                np.array([float(r["t"]) for r in rows]),
                np.array([int(r["step"]) for r in rows]),
                [sub / r["file"] for r in rows],
            )
        )
    return groups


def drive_groups(worn: list[str], off: list[str], every: int) -> list[Group]:
    """--worn-drive / --off-drive stretches, one group per drive folder."""
    found: dict[Path, list[tuple[float, float, Path]]] = {}
    for label, specs in ((1.0, worn), (0.0, off)):
        for spec in specs:
            match = SPEC.match(spec)
            if match is None:
                raise ValueError(
                    f"{spec}: write FOLDER@FROM-TO, e.g. recordings/drive16_chest@40-2400"
                )
            folder, start, end = Path(match["path"]), float(match["start"]), float(match["end"])
            if not folder.is_dir():
                raise ValueError(f"{folder} is not a folder")
            pictures = sorted(
                (float(m.group(1)), folder / name)
                for name in (p.name for p in folder.iterdir())
                if (m := CHEST_NAME.match(name)) and start <= float(m.group(1)) <= end
            )
            keep = pictures if label == 0.0 else pictures[every - 1 :: every]
            found.setdefault(folder, []).extend((t, label, path) for t, path in keep)
    groups = []
    for folder, rows in found.items():
        rows.sort()
        groups.append(
            Group(
                folder.name,
                "drive",
                np.array([r[1] for r in rows]),
                np.array([r[0] for r in rows]),
                np.full(len(rows), -1),
                [r[2] for r in rows],
            )
        )
    return groups


def add_features(groups: list[Group], extractor: Extractor, cache: Path | None) -> None:
    """Every picture through the networks - from the cache when it was done before."""
    stored: dict[str, np.ndarray] = {}
    if cache is not None and cache.is_file():
        with np.load(cache, allow_pickle=False) as data:
            stored = {key: data[key] for key in data.files}
    fresh = 0
    for group in groups:
        rows = []
        for path in group.paths:
            key = hashlib.sha1(path.read_bytes()).hexdigest()  # the picture, not its name
            if key not in stored:
                patch = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if patch is None:
                    raise ValueError(f"{path} is not a picture")
                stored[key] = extractor.features(patch)
                fresh += 1
                if fresh % 500 == 0:
                    print(f"  ... {fresh} new pictures through the networks", flush=True)
            rows.append(stored[key])
        group.x = np.vstack(rows)
    if cache is not None and fresh:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **stored)


@dataclass(frozen=True)
class DriveExam:
    name: str
    hours: float
    false_alarms: tuple[float, ...]  # when, in the drive
    off_stretches: int
    off_caught: int


def stretches(t: np.ndarray, y: np.ndarray, label: float) -> list[np.ndarray]:
    """Index runs with this label, split where pictures are more than 60 s apart."""
    idx = np.flatnonzero(y == label)
    if not len(idx):
        return []
    cut = np.flatnonzero((np.diff(idx) > 1) | (np.diff(t[idx]) > 60)) + 1
    return [s for s in np.split(idx, cut) if len(s) >= 2]


def exam(
    groups: list[Group], strength: float, s: CheckerSettings
) -> tuple[list[SessionResult], list[DriveExam]]:
    sessions, drives = [], []
    for test in groups:
        train = [g for g in groups if g is not test]
        model = fit(np.vstack([g.x for g in train]), np.concatenate([g.y for g in train]), strength)
        p = model.probability(test.x)
        if test.kind == "session":
            sessions.append(
                judge_session(p, Session(test.name, test.x, test.y, test.t, test.step), s)
            )
            continue
        false: list[float] = []
        hours = 0.0
        for run in stretches(test.t, test.y, 1.0):
            alarms = replay_alarms(test.t[run], p[run], s, max_gap_s=DRIVE_GAP_S)
            false += [a.start_s for a in alarms]
            hours += (test.t[run[-1]] - test.t[run[0]]) / 3600
        off = [r for r in stretches(test.t, test.y, 0.0) if test.t[r[-1]] - test.t[r[0]] >= 15]
        caught = sum(bool(replay_alarms(test.t[r], p[r], s, max_gap_s=DRIVE_GAP_S)) for r in off)
        drives.append(DriveExam(test.name, hours, tuple(false), len(off), caught))
    return sessions, drives


def drive_verdict(drives: list[DriveExam]) -> tuple[bool, str]:
    hours = sum(d.hours for d in drives)
    false = sum(len(d.false_alarms) for d in drives)
    per_hour = false / hours if hours else 0.0
    missed = sum(d.off_stretches - d.off_caught for d in drives)
    text = f"{false} false alarms in {hours:.2f} h of real driving ({per_hour:.2f}/h)"
    if missed:
        return False, f"{text}; {missed} real unbuckling(s) MISSED"
    if per_hour > PASS_DRIVE_ALARMS_PER_H:
        return False, f"{text} - above {PASS_DRIVE_ALARMS_PER_H:g}/h"
    return True, text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and exam the belt network (0.7.11).")
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER, help=f"({DEFAULT_FOLDER})")
    parser.add_argument("--worn-drive", action="append", default=[], metavar="FOLDER@FROM-TO")
    parser.add_argument("--off-drive", action="append", default=[], metavar="FOLDER@FROM-TO")
    parser.add_argument("--session-every", type=int, default=2, help="every Nth picture (2)")
    parser.add_argument("--drive-every", type=int, default=4, help="every Nth worn picture (4)")
    parser.add_argument("--cache", type=Path, default=Path("models/belt_net_cache.npz"))
    parser.add_argument("--out", type=Path, default=NET_PATH, help=f"({NET_PATH})")
    parser.add_argument("--dry-run", action="store_true", help="exam only, save nothing")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        groups = session_groups(args.folder, args.session_every)
        groups += drive_groups(args.worn_drive, args.off_drive, args.drive_every)
        if sum(g.kind == "session" for g in groups) < 2:
            raise ValueError(f"fewer than 2 sessions in {args.folder}")
        if not any(g.kind == "drive" for g in groups):
            raise ValueError("no --worn-drive: a checker must be tested on real driving")
        print(
            f"Pictures: {sum(len(g.y) for g in groups)} from "
            f"{sum(g.kind == 'session' for g in groups)} sessions and "
            f"{sum(g.kind == 'drive' for g in groups)} drives",
            flush=True,
        )
        add_features(groups, Extractor(threads=2), args.cache)
    except (ValueError, OSError, BeltCheckerError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    s = CheckerSettings()
    best = None
    for strength in STRENGTHS:
        sessions, drives = exam(groups, strength, s)
        ok_s, why_s = verdict(sessions)
        ok_d, why_d = drive_verdict(drives)
        t = totals(sessions)
        print(
            f"  strength {strength}: sessions {'PASS' if ok_s else 'not passed'} ({why_s}); "
            f"drives {'PASS' if ok_d else 'not passed'} ({why_d})",
            flush=True,
        )
        for d in drives:
            when = ", ".join(f"{a:.0f}" for a in d.false_alarms) or "none"
            print(
                f"      {d.name}: false alarms at {when} s; unbuckled caught "
                f"{d.off_caught} of {d.off_stretches}"
            )
        # Fewest false alarms first (parked and real, as belt_train), then most caught
        false_alarms = t.trip_false_alarms + sum(len(d.false_alarms) for d in drives)
        rank = (ok_s and ok_d, -false_alarms, t.trip_caught, t.caught)
        if best is None or rank > best[0]:
            best = (rank, strength, sessions, drives, ok_s and ok_d, why_s, why_d)
    assert best is not None
    _, strength, sessions, drives, passed, why_s, why_d = best
    t = totals(sessions)
    print(f"Result  : {'PASS' if passed else 'NOT PASSED'} at strength {strength}")
    if args.dry_run:
        return 0 if passed else 2
    model = fit(np.vstack([g.x for g in groups]), np.concatenate([g.y for g in groups]), strength)
    golden = []
    for group in groups[:3]:  # three reference squares: the Pi must give the same answers
        patch = cv2.imread(str(group.paths[0]), cv2.IMREAD_GRAYSCALE)
        golden.append(
            {"patch": patch.tolist(), "probability": float(model.probability(group.x[0]))}
        )
    model.about = {
        "kind": "belt_net",
        "trained": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "version": __version__,
        "strength": strength,
        "pictures": int(sum(len(g.y) for g in groups)),
        "sessions": int(sum(g.kind == "session" for g in groups)),
        "drives": [g.name for g in groups if g.kind == "drive"],
        "on_steps": t.on_steps,
        "trip_false_alarms": t.trip_false_alarms,
        "start_false_alarms": t.start_false_alarms,
        "off_steps": t.off_steps,
        "caught": t.caught,
        "trip_caught": t.trip_caught,
        "drive_hours": round(sum(d.hours for d in drives), 2),
        "drive_false_alarms": int(sum(len(d.false_alarms) for d in drives)),
        "passed": bool(passed),
        "reason": f"sessions: {why_s}; drives: {why_d}",
        "golden": golden,
    }
    path = model.save(args.out)
    print(f"Saved   : {path}")
    return 0 if passed else 2


if __name__ == "__main__":
    sys.exit(main())
