"""Today's belt checker on a REAL drive's chest pictures - the honest drive test (0.7.9).

    python -m dms.belt_rescore recordings/drive15_chest
    python -m dms.belt_rescore recordings/drive15_chest --checker models/belt_checker_old.npz
    python -m dms.belt_rescore recordings/drive15_chest --from 560 --to 720 --list

Every drive since 0.7.9 keeps the chest squares the checker judged (drive_pictures.py:
<prefix>_chest/0603.12_s0.16.png = 603.12 s, belt score 0.16 in the car). This program
gives them to any checker - today's, an old one, a new one - and runs its answers through
the real belt rule (behaviours.BeltJudge), exactly as the car would have. Since 0.7.11 the
default checker is the belt network (models/belt_net.npz) when it is there - what the car uses;
--checker models/belt_checker.npz replays the old one:

    pictures   ->  checker  ->  worn / missing / can't tell  ->  BeltJudge  ->  NO_SEATBELT?

and prints every NO_SEATBELT the checker WOULD have given on that drive, next to what the
car's checker scored. A drive where you know the belt was worn the whole time must give
none: that is the test the parked sessions cannot do (drive 12, 580-700 s: hand on the
wheel while driving - the parked hands session never showed it).

What it cannot replay: the hand rule (a cigarette or phone seen in the last 3 s makes a
"missing" belt "can't tell") - the pictures do not say what was in your hand. So a replay
can only give MORE alarms than the car, never fewer: an honest, strict test.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from dms.behaviours import BehaviourSettings, BeltJudge, belt_unsure
from dms.belt_checker import DEFAULT_PATH, BeltCheckerError, BeltModel, CheckerSettings, features

NAME = re.compile(r"^(\d+(?:\.\d+)?)_s(na|\d(?:\.\d+)?)\.png$")
FRAMES_PER_S = 7.5  # the belt rule's rate in the car (belt_train.FRAMES_PER_S)
MAX_GAP_S = 2.0  # pictures further apart: the driver was not seen in between


@dataclass
class DriveChest:
    name: str
    t: np.ndarray  # (n,) seconds of the drive
    car_score: np.ndarray  # (n,) the score in the car (nan = not known)
    x: np.ndarray  # (n, 4356) features


def read_drive(
    folder: Path,
    start_s: float | None = None,
    end_s: float | None = None,
    describe: Callable[[np.ndarray], np.ndarray] = features,
    progress: bool = False,
) -> DriveChest:
    """A drive's chest pictures (optionally only start_s..end_s), sorted by time.

    describe turns one chest square into the checker's numbers: the old checker's
    features (default) or the belt network's (0.7.11: Extractor().features).
    """
    found: list[tuple[float, float, Path]] = []
    for path in folder.iterdir():
        match = NAME.match(path.name)
        if match is None:
            continue
        t = float(match.group(1))
        if (start_s is not None and t < start_s) or (end_s is not None and t > end_s):
            continue
        score = float("nan") if match.group(2) == "na" else float(match.group(2))
        found.append((t, score, path))
    found.sort()
    rows, times, scores = [], [], []
    for k, (t, score, path) in enumerate(found):
        if progress and k and k % 200 == 0:
            print(f"  ... {k} of {len(found)} pictures", file=sys.stderr, flush=True)
        picture = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if picture is None:  # a broken file: skip it, never stop
            continue
        rows.append(describe(picture))
        times.append(t)
        scores.append(score)
    x = np.array(rows) if rows else np.zeros((0, 0))
    return DriveChest(folder.name, np.array(times), np.array(scores), x)


@dataclass(frozen=True)
class Alarm:
    start_s: float
    end_s: float

    @property
    def length_s(self) -> float:
        return self.end_s - self.start_s


def replay_alarms(
    times: np.ndarray,
    probability: np.ndarray,
    checker: CheckerSettings | None = None,
    settings: BehaviourSettings | None = None,
    max_gap_s: float = MAX_GAP_S,
) -> list[Alarm]:
    """The real belt rule over a drive: every NO_SEATBELT it would give (start, end).

    Each picture's answer holds until the next picture, at the rule's 7.5 frames a second;
    a gap longer than MAX_GAP_S counts as "no driver face" (the rule may forget the belt
    after belt_forget_after_s, exactly as in the car).
    """
    c = checker or CheckerSettings()
    judge = BeltJudge(settings or BehaviourSettings())
    alarms: list[Alarm] = []
    started: float | None = None
    t = float(times[0]) if len(times) else 0.0
    for k in range(len(times)):
        worn = probability[k] >= c.worn_above
        gone = probability[k] <= c.missing_below
        missing: bool | None = True if gone else False if worn else None
        unsure = belt_unsure(float(probability[k]), judge.settings)  # sure-missing update
        end = float(times[k + 1]) if k + 1 < len(times) else float(times[k]) + 1 / FRAMES_PER_S
        face_until = float(times[k]) + max_gap_s
        t = max(t, float(times[k]))
        while t < end:
            face = t <= face_until
            active = judge.update(t, missing if face else None, face, None, unsure).active
            if active and started is None:
                started = t
            elif not active and started is not None:
                alarms.append(Alarm(started, t))
                started = None
            t += 1 / FRAMES_PER_S
    if started is not None:
        alarms.append(Alarm(started, t))
    return alarms


def load_checker(path: Path) -> tuple[BeltModel, Callable[[np.ndarray], np.ndarray], bool]:
    """The file's checker - the old one (HOG) or the belt network (0.7.11) - with the
    function that turns a chest square into its numbers, and True for the network."""
    try:
        return BeltModel.load(path), features, False
    except BeltCheckerError as hog_error:
        try:
            from dms.belt_net import NET_FEATURES, Extractor  # needs onnxruntime: only here

            model = BeltModel.load(path, features=NET_FEATURES)
        except BeltCheckerError:
            raise hog_error from None  # neither: the old checker's message is the clearer one
        if model.about.get("kind") != "belt_net":
            raise BeltCheckerError(f"{path} is neither a belt checker nor a belt network") from None
        return model, Extractor().features, True


def default_checker() -> Path:
    """What the car uses: the belt network when it is there (0.7.11), else the old one."""
    from dms.belt_net import NET_PATH

    return NET_PATH if NET_PATH.is_file() else DEFAULT_PATH


def summary(probability: np.ndarray, c: CheckerSettings) -> str:
    n = max(1, len(probability))
    worn = int((probability >= c.worn_above).sum())
    gone = int((probability <= c.missing_below).sum())
    return (
        f"worn {100 * worn / n:.0f} %, missing {100 * gone / n:.0f} %, "
        f"can't tell {100 * (n - worn - gone) / n:.0f} %"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Today's belt checker on a drive's chest pictures."
    )
    parser.add_argument("folder", type=Path, help="recordings/driveN_chest")
    parser.add_argument(
        "--checker", type=Path, default=None, help="(models/belt_net.npz, else the old one)"
    )
    parser.add_argument("--from", dest="start", type=float, default=None, help="from this second")
    parser.add_argument("--to", dest="end", type=float, default=None, help="to this second")
    parser.add_argument("--list", action="store_true", help="every 5 s: car score vs new score")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.folder.is_dir():
        print(
            f"ERROR: {args.folder} is not a folder (a drive since 0.7.9 has one)", file=sys.stderr
        )
        return 1
    args.checker = args.checker or default_checker()
    try:
        model, describe, network = load_checker(args.checker)
    except BeltCheckerError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    if network:  # about 0.05-0.3 s a picture: say so, a 30-minute drive takes minutes
        print("The belt network looks at every picture - this takes a few minutes ...", flush=True)
    drive = read_drive(args.folder, args.start, args.end, describe, progress=network)
    if len(drive.t) == 0:
        print(f"ERROR: no chest pictures in {args.folder}", file=sys.stderr)
        return 1
    c = CheckerSettings()
    new = model.probability(drive.x)
    span = drive.t[-1] - drive.t[0]
    print(f"Drive    : {drive.name}, {len(drive.t)} pictures, {drive.t[0]:.0f}-{drive.t[-1]:.0f} s")
    print(f"Checker  : {args.checker} (trained {model.about.get('trained', '?')})")
    known = ~np.isnan(drive.car_score)
    if known.any():
        print(f"In the car: {summary(drive.car_score[known], c)}")
    print(f"Now      : {summary(new, c)}")
    if args.list:
        last = -1e9
        for t, old, now in zip(drive.t, drive.car_score, new, strict=True):
            if t - last >= 5:
                last = t
                car = "  -  " if np.isnan(old) else f"{old:.2f}"
                print(f"  {t:7.1f} s   car {car}   now {now:.2f}")
    alarms = replay_alarms(drive.t, new, c)
    per_hour = 3600 * len(alarms) / max(span, 1.0)
    print(f"NO_SEATBELT now: {len(alarms)} ({per_hour:.1f} per hour of driving)")
    for alarm in alarms:
        print(f"  {alarm.start_s:7.1f} s - {alarm.end_s:7.1f} s  ({alarm.length_s:.0f} s)")
    if network:
        print(
            "Belt worn the whole time? Then every alarm above is false - send me this drive\n"
            "(./scripts/pack_send.sh) with the times you were NOT buckled, if any."
        )
    else:
        print(
            "Belt worn the whole time? Then every alarm above is false - train with this drive:\n"
            f"  python -m dms.belt_train --worn-drive {args.folder}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
