"""Teach the belt checker from your pictures - and test the ALARM honestly (belt update).

    python -m dms.belt_train              # every session in recordings/belt -> the checker
    python -m dms.belt_train --dry-run    # only the test, nothing saved

What it does, in order:

    1. reads every session dms.belt_collect made (recordings/belt/<name>/labels.csv)
    2. turns each picture into its 4,356 HOG numbers (belt_checker.features)
    3. THE HONEST TEST - "leave one session out": for each session, learn from all the
       OTHER sessions and test on this one. A session is one outfit in one light, so every
       test is a jacket or a light the checker has never seen.
    4. THE ALARM TEST (update 0.7.6): the held-out session's answers go through the REAL
       belt rule (behaviours.BeltJudge), step by step, exactly as in the car:
         - every belt-ON step twice: as at the start of a trip (nothing seen yet), and as
           in a trip (seen buckled before the step) - any NO_SEATBELT = a false alarm
         - every belt-OFF step twice: never buckled (nothing seen yet), and UNBUCKLED in a
           trip (seen buckled before the step; drive-7 update 0.7.7) - NO_SEATBELT = caught
    5. PASS or NOT PASSED: at least 3 sessions; false alarms in at most 3 % of the belt-on
       steps of a trip; at least 90 % of the belt-off steps caught - both when never
       buckled and when unbuckled in a trip.
    6. learns once more from ALL pictures and saves models/belt_checker.npz, with the test
       results inside - driver_monitor reads them: the belt alert only SOUNDS by itself
       (--belt-alerts auto) when the checker passed.

Why the alarm and not single pictures (the 0.7.5 test): many single pictures CANNOT show
the belt - your arm across it while reaching for the radio. The alarm never acts on one
picture: it needs "missing" for 85 % of 8 s, and once you were seen buckled, for 90 % of
30 s. On your 11 sessions the 0.7.5 test said 82.8 % (NOT PASSED); the same pictures
through the real alarm rule: no false alarm in a trip, every belt-off step caught.

Update 0.7.9 - real drives (--worn-drive). Parked sessions cannot show everything: in drive
12 your hand on the wheel WHILE DRIVING made the checker say "no belt" for two minutes, yet
the parked hands session was judged perfectly. Since 0.7.9 every drive keeps its chest
pictures (drive_pictures.py). A drive in which you KNOW the belt was worn the whole time:

    python -m dms.belt_train --worn-drive recordings/drive15_chest
    python -m dms.belt_train --worn-drive recordings/drive16_chest@0-640   (only 0-640 s)

Its pictures are learned as "belt on" - the hard cases of real driving - and the drive is
tested too, honestly: a checker that never saw THAT drive runs over it with the real belt
rule (belt_rescore.replay_alarms). PASS then also needs at most PASS_DRIVE_ALARMS_PER_H
false NO_SEATBELT per hour of those drives.

A note on honesty: the L2 strength is chosen with the same leave-one-session-out results
it is judged by, which flatters the score a little. With three candidates the effect is
small; the next drives (Stage 8's clips) are the final judge.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from dms import __version__
from dms.behaviours import BehaviourSettings, BeltJudge
from dms.belt_checker import (
    DEFAULT_PATH,
    PASS_CAUGHT,
    PASS_MIN_SESSIONS,
    PASS_TRIP_FALSE_ALARMS,
    CheckerSettings,
    features,
    fit,
)
from dms.belt_collect import DEFAULT_FOLDER
from dms.belt_rescore import DriveChest, read_drive, replay_alarms

STRENGTHS = (0.05, 0.2, 1.0)  # the L2 penalties tried (weak, middle, strong)
MIN_PER_LABEL = 20  # a session needs at least this many pictures of each label
FRAMES_PER_S = 7.5  # the belt model's frames in the car (every 4th of 30)
TRIP_LEAD_S = 12.0  # "seen buckled before": 12 s of belt seen, then the step
# Update 0.7.9: on held-out drives with the belt worn, at most this many false NO_SEATBELT
# per hour of driving (one in an hour - and a parked replay is stricter than the car: it
# cannot use the hand rule, see belt_rescore.py)
PASS_DRIVE_ALARMS_PER_H = 1.0
DRIVE_SPEC = re.compile(r"^(?P<path>.+?)(?:@(?P<start>\d+(?:\.\d+)?)-(?P<end>\d+(?:\.\d+)?))?$")


@dataclass
class Session:
    name: str
    x: np.ndarray  # (n, 4356) features
    y: np.ndarray  # (n,) 1 = belt on, 0 = off
    t: np.ndarray  # (n,) seconds since the session's start
    step: np.ndarray  # (n,) which belt_collect step (one belt-on or belt-off stretch)


@dataclass(frozen=True)
class SessionResult:
    """How the checker - and the alarm - did on ONE session it never saw."""

    name: str
    pictures: int
    decided: int  # pictures not "can't tell"
    right: int  # right among the decided
    on_steps: int  # belt-on stretches
    trip_false_alarms: int  # ... with a NO_SEATBELT although seen buckled before
    start_false_alarms: int  # ... with a NO_SEATBELT at the start of a trip
    off_steps: int  # belt-off stretches
    caught: int  # ... with a NO_SEATBELT (never buckled)
    delays: tuple[float, ...]  # seconds from the step's first picture to the alarm
    trip_caught: int = 0  # ... with a NO_SEATBELT when UNBUCKLED in a trip (0.7.7)

    @property
    def accuracy(self) -> float:
        return self.right / self.decided if self.decided else 0.0


def load_session(folder: Path) -> Session | None:
    """One session's pictures as features, or None if it has no usable labels.csv."""
    labels = folder / "labels.csv"
    if not labels.is_file():
        return None
    x, y, t, step = [], [], [], []
    with labels.open(newline="") as file:
        for row in csv.DictReader(file):
            if row.get("label") not in ("on", "off"):
                continue
            picture = cv2.imread(str(folder / row["file"]), cv2.IMREAD_GRAYSCALE)
            if picture is None:  # a missing or broken file: skip it, never stop
                continue
            x.append(features(picture))
            y.append(1.0 if row["label"] == "on" else 0.0)
            t.append(float(row["t"]))
            step.append(int(row["step"]))
    if not x:
        return None
    return Session(folder.name, np.array(x), np.array(y), np.array(t), np.array(step))


def load_sessions(folder: Path) -> tuple[list[Session], list[str]]:
    """Every usable session under folder, and a note for each one left out."""
    sessions: list[Session] = []
    notes: list[str] = []
    if not folder.is_dir():
        return sessions, [f"{folder} does not exist - run python -m dms.belt_collect first"]
    for path in sorted(p for p in folder.iterdir() if p.is_dir()):
        session = load_session(path)
        if session is None:
            notes.append(f"{path.name}: no pictures - left out")
            continue
        on = int(session.y.sum())
        off = len(session.y) - on
        if min(on, off) < MIN_PER_LABEL:
            notes.append(f"{path.name}: only {on} on / {off} off - left out")
            continue
        sessions.append(session)
    return sessions, notes


def run_alarm(
    times: np.ndarray,
    missing: list[bool | None],
    seen_buckled_first: bool = False,
    settings: BehaviourSettings | None = None,
    unsure: list[bool] | None = None,
) -> float | None:
    """The real belt rule over one stretch. Returns the seconds until NO_SEATBELT, or None.

    The checker answered at `times` (every 0.4 s in belt_collect); in the car the rule sees
    7.5 frames a second, each holding the latest answer - so each answer is repeated until
    the next one. seen_buckled_first: 12 s of "belt seen" before, as in a trip.
    unsure (belt sure-missing update): per answer, a "missing" that was not sure.
    """
    judge = BeltJudge(settings or BehaviourSettings())
    start = float(times[0])
    t = start - TRIP_LEAD_S
    if seen_buckled_first:
        while t < start:
            judge.update(t, False, True)
            t += 1 / FRAMES_PER_S
    for k, answer in enumerate(missing):
        end = float(times[k + 1]) if k + 1 < len(times) else float(times[k]) + 0.4
        t = max(t, float(times[k]))
        while t < end:
            if judge.update(t, answer, True, None, bool(unsure and unsure[k])).active:
                return t - start
            t += 1 / FRAMES_PER_S
    return None


def judge_session(probability: np.ndarray, session: Session, s: CheckerSettings) -> SessionResult:
    """Count the pictures, then run the alarm over every belt-on and belt-off step."""
    worn = probability >= s.worn_above
    gone = probability <= s.missing_below
    on = session.y == 1
    answers: list[bool | None] = [
        True if g else False if w else None for g, w in zip(gone, worn, strict=True)
    ]
    sure = BehaviourSettings().belt_sure_missing_below  # belt sure-missing update
    weak = [
        bool(g and sure is not None and q > sure) for g, q in zip(gone, probability, strict=True)
    ]
    on_steps = trip = start = off_steps = caught = trip_caught = 0
    delays: list[float] = []
    for step in sorted(set(session.step.tolist())):
        idx = np.flatnonzero(session.step == step)
        times = session.t[idx]
        missing = [answers[i] for i in idx]
        unsure = [weak[i] for i in idx]
        if on[idx[0]]:
            on_steps += 1
            trip += run_alarm(times, missing, True, unsure=unsure) is not None
            start += run_alarm(times, missing, unsure=unsure) is not None
        else:
            off_steps += 1
            delay = run_alarm(times, missing, unsure=unsure)
            if delay is not None:
                caught += 1
                delays.append(delay)
            trip_caught += run_alarm(times, missing, True, unsure=unsure) is not None
    return SessionResult(
        name=session.name,
        pictures=len(on),
        decided=int((worn | gone).sum()),
        right=int((worn & on).sum() + (gone & ~on).sum()),
        on_steps=on_steps,
        trip_false_alarms=trip,
        start_false_alarms=start,
        off_steps=off_steps,
        caught=caught,
        delays=tuple(delays),
        trip_caught=trip_caught,
    )


def training_set(
    sessions: list[Session],
    drives: list[DriveChest] = (),  # type: ignore[assignment]
) -> tuple[np.ndarray, np.ndarray]:
    """Sessions (labelled on / off) + worn-belt drives (all "on") as one training set."""
    xs = [o.x for o in sessions] + [d.x for d in drives if len(d.x)]
    ys = [o.y for o in sessions] + [np.ones(len(d.x)) for d in drives if len(d.x)]
    return np.vstack(xs), np.concatenate(ys)


def leave_one_out(
    sessions: list[Session],
    strength: float,
    s: CheckerSettings,
    drives: list[DriveChest] = (),  # type: ignore[assignment]
) -> list[SessionResult]:
    """Each session tested by a checker that learned from all the others (and the drives)."""
    results = []
    for test in sessions:
        train = [other for other in sessions if other is not test]
        model = fit(*training_set(train, drives), strength)
        results.append(judge_session(model.probability(test.x), test, s))
    return results


@dataclass(frozen=True)
class DriveResult:
    """A worn-belt drive, judged by a checker that never saw it."""

    name: str
    hours: float
    alarms: int
    first_alarms_s: tuple[float, ...]  # when (the first few), to look at the pictures


def drive_test(
    sessions: list[Session], drives: list[DriveChest], strength: float, s: CheckerSettings
) -> list[DriveResult]:
    """Each worn-belt drive tested by a checker that learned from everything else."""
    results = []
    for test in drives:
        if len(test.t) < 2:
            continue
        others = [d for d in drives if d is not test]
        model = fit(*training_set(sessions, others), strength)
        alarms = replay_alarms(test.t, model.probability(test.x), s)
        hours = max(float(test.t[-1] - test.t[0]), 1.0) / 3600
        results.append(
            DriveResult(test.name, hours, len(alarms), tuple(a.start_s for a in alarms[:5]))
        )
    return results


def drive_alarms_per_hour(results: list[DriveResult]) -> float:
    hours = sum(r.hours for r in results)
    return sum(r.alarms for r in results) / hours if hours else 0.0


def load_drives(specs: list[str]) -> tuple[list[DriveChest], list[str]]:
    """--worn-drive PATH or PATH@START-END -> the drives' chest pictures, and notes."""
    drives, notes = [], []
    for spec in specs:
        match = DRIVE_SPEC.match(spec)
        if match is None:
            notes.append(f"{spec}: not PATH or PATH@START-END - left out")
            continue
        path = Path(match["path"])
        if not path.is_dir():
            notes.append(f"{path}: not a folder - left out")
            continue
        start = float(match["start"]) if match["start"] else None
        end = float(match["end"]) if match["end"] else None
        drive = read_drive(path, start, end)
        if len(drive.t) < 10:
            notes.append(f"{path}: only {len(drive.t)} pictures - left out")
            continue
        drives.append(drive)
    return drives, notes


@dataclass(frozen=True)
class Totals:
    on_steps: int
    trip_false_alarms: int
    start_false_alarms: int
    off_steps: int
    caught: int
    median_delay_s: float | None
    accuracy: float  # single pictures, for information
    trip_caught: int = 0  # unbuckled in a trip, caught

    def ranking(self) -> tuple[float, float, float]:
        """Fewer trip false alarms first, then more caught, then fewer at the start."""
        return (
            -self.trip_false_alarms / max(1, self.on_steps),
            (self.caught + self.trip_caught) / max(1, 2 * self.off_steps),
            -self.start_false_alarms / max(1, self.on_steps),
        )


def totals(results: list[SessionResult]) -> Totals:
    delays = [d for r in results for d in r.delays]
    decided = sum(r.decided for r in results)
    return Totals(
        on_steps=sum(r.on_steps for r in results),
        trip_false_alarms=sum(r.trip_false_alarms for r in results),
        start_false_alarms=sum(r.start_false_alarms for r in results),
        off_steps=sum(r.off_steps for r in results),
        caught=sum(r.caught for r in results),
        median_delay_s=float(np.median(delays)) if delays else None,
        accuracy=sum(r.right for r in results) / decided if decided else 0.0,
        trip_caught=sum(r.trip_caught for r in results),
    )


def verdict(
    results: list[SessionResult],
    drives: list[DriveResult] = (),  # type: ignore[assignment]
) -> tuple[bool, str]:
    """PASS or not, and why."""
    total = totals(results)
    if len(results) < PASS_MIN_SESSIONS:
        return False, (
            f"only {len(results)} sessions - at least {PASS_MIN_SESSIONS} are needed to show "
            "that it works on an outfit it never saw: collect another"
        )
    if total.on_steps == 0 or total.off_steps == 0:
        return False, "no belt-on or no belt-off steps to test"
    false_share = total.trip_false_alarms / total.on_steps
    if false_share > PASS_TRIP_FALSE_ALARMS:
        worst = max(results, key=lambda r: r.trip_false_alarms)
        return False, (
            f"false alarms in {total.trip_false_alarms} of {total.on_steps} belt-on steps "
            f"(above {100 * PASS_TRIP_FALSE_ALARMS:.0f} %) - most in {worst.name}"
        )
    caught_share = total.caught / total.off_steps
    if caught_share < PASS_CAUGHT:
        worst = min(results, key=lambda r: r.caught / max(1, r.off_steps))
        return False, (
            f"only {total.caught} of {total.off_steps} belt-off steps caught (below "
            f"{100 * PASS_CAUGHT:.0f} %) - fewest in {worst.name}"
        )
    if total.trip_caught / total.off_steps < PASS_CAUGHT:
        worst = min(results, key=lambda r: r.trip_caught / max(1, r.off_steps))
        return False, (
            f"unbuckled in a trip: only {total.trip_caught} of {total.off_steps} caught (below "
            f"{100 * PASS_CAUGHT:.0f} %) - fewest in {worst.name}"
        )
    per_hour = drive_alarms_per_hour(drives)
    if drives and per_hour > PASS_DRIVE_ALARMS_PER_H:
        worst = max(drives, key=lambda r: r.alarms / r.hours)
        return False, (
            f"real drives, belt worn: {per_hour:.1f} false alarms per hour (above "
            f"{PASS_DRIVE_ALARMS_PER_H:g}) - most in {worst.name}"
        )
    drive_text = (
        f"; {sum(r.alarms for r in drives)} false alarms in "
        f"{sum(r.hours for r in drives):.1f} h of real driving"
        if drives
        else ""
    )
    return True, (
        f"{total.trip_false_alarms} false alarms in {total.on_steps} belt-on steps, "
        f"{total.caught} of {total.off_steps} belt-off steps caught "
        f"({total.trip_caught} when unbuckled in a trip) - on outfits it never saw" + drive_text
    )


@dataclass(frozen=True)
class Candidate:
    """One L2 strength, with its leave-one-session-out results."""

    strength: float
    total: Totals
    results: list[SessionResult]
    passed: bool
    drives: list[DriveResult] = field(default_factory=list)


def choose(candidates: list[Candidate]) -> Candidate:
    """The strength to keep: the best-ranked among those that PASS the alarm test.

    Update 0.7.9. Before, the ranking alone decided, and it puts "fewest false alarms"
    first. Your 12 sessions (2026-11-09): strength 1.0 had 0 false alarms but caught only
    30 of 36 unbucklings - NOT PASSED - and was chosen over 0.2, which passed (1 false
    alarm, 35 and 34 of 36 caught). The belt alarm went silent for no good reason. Now a
    strength that fails can only be chosen when none passes. A tie: the stronger one.
    """
    if not candidates:
        raise ValueError("no strengths were tried")
    pool = [c for c in candidates if c.passed] or candidates
    best = pool[0]
    for c in pool[1:]:
        if (c.total.ranking(), c.strength) >= (best.total.ranking(), best.strength):
            best = c
    return best


def table(results: list[SessionResult]) -> str:
    head = (
        f"  {'session':<24}{'pictures':>9}{'right':>8}   {'false alarms (trip/start)':<26}"
        f"{'caught (never/unbuckled)':>25}"
    )
    lines = [head]
    for r in results:
        lines.append(
            f"  {r.name[:23]:<24}{r.pictures:>9}{100 * r.accuracy:>7.1f}%   "
            f"{r.trip_false_alarms:>3} / {r.start_false_alarms:<3} of {r.on_steps:<13}"
            f"{r.caught:>9} / {r.trip_caught} of {r.off_steps}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the belt checker and test its alarm.")
    parser.add_argument(
        "--folder", type=Path, default=DEFAULT_FOLDER, help=f"sessions ({DEFAULT_FOLDER})"
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH, help=f"({DEFAULT_PATH})")
    parser.add_argument("--dry-run", action="store_true", help="test only, save nothing")
    parser.add_argument(
        "--worn-drive",
        action="append",
        default=[],
        metavar="FOLDER[@FROM-TO]",
        help="update 0.7.9: a drive's chest pictures (recordings/driveN_chest) with the belt "
        "WORN the whole time (or from FROM to TO seconds) - learned as belt on, and tested",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = CheckerSettings()
    print(f"Reading the sessions in {args.folder} ...")
    sessions, notes = load_sessions(args.folder)
    for note in notes:
        print(f"  {note}")
    for session in sessions:
        on = int(session.y.sum())
        print(f"  {session.name}: {on} on, {len(session.y) - on} off")
    drives, drive_notes = load_drives(args.worn_drive)
    for note in drive_notes:
        print(f"  {note}")
    for drive in drives:
        print(f"  {drive.name}: {len(drive.t)} pictures, belt worn (real drive)")
    if len(sessions) < 2:
        print(
            "ERROR: at least 2 sessions with both belt on and off are needed (3 to pass) - "
            "python -m dms.belt_collect --name <outfit-and-light>",
            file=sys.stderr,
        )
        return 1

    print(
        f"\nTesting the ALARM: leave one session out, L2 strengths "
        f"{', '.join(map(str, STRENGTHS))} (a few minutes)"
    )
    tried: list[Candidate] = []
    for strength in STRENGTHS:
        results = leave_one_out(sessions, strength, settings, drives)
        drive_results = drive_test(sessions, drives, strength, settings) if drives else []
        total = totals(results)
        passed_here = verdict(results, drive_results)[0]
        print(
            f"  strength {strength:<5}: false alarms {total.trip_false_alarms} (trip) / "
            f"{total.start_false_alarms} (start) of {total.on_steps}, caught {total.caught} "
            f"/ {total.trip_caught} (unbuckled) of {total.off_steps}; single pictures "
            f"{100 * total.accuracy:.1f} % right - {'PASS' if passed_here else 'not passed'}",
            flush=True,
        )
        for d in drive_results:
            when = ", ".join(f"{t:.0f} s" for t in d.first_alarms_s)
            print(f"      {d.name}: {d.alarms} false alarms in {60 * d.hours:.0f} min {when}")
        tried.append(Candidate(strength, total, results, passed_here, drive_results))
    chosen = choose(tried)
    total, strength, results = chosen.total, chosen.strength, chosen.results
    passed, reason = verdict(results, chosen.drives)
    print(f"\nEach session, tested by a checker that never saw it (strength {strength}):")
    print(table(results))
    if total.median_delay_s is not None:
        print(f"  a missing belt was caught after {total.median_delay_s:.1f} s (median)")

    pictures = sum(len(s.y) for s in sessions) + sum(len(d.t) for d in drives)
    model = fit(*training_set(sessions, drives), strength)
    model.about = {
        "trained": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "version": __version__,
        "pictures": pictures,
        "sessions": len(sessions),
        "session_names": [s.name for s in sessions],
        "strength": strength,
        "accuracy": round(total.accuracy, 4),
        "on_steps": total.on_steps,
        "trip_false_alarms": total.trip_false_alarms,
        "start_false_alarms": total.start_false_alarms,
        "off_steps": total.off_steps,
        "caught": total.caught,
        "trip_caught": total.trip_caught,
        "median_delay_s": total.median_delay_s,
        "worn_drives": [d.name for d in drives],
        "drive_hours": round(sum(d.hours for d in chosen.drives), 2),
        "drive_false_alarms": sum(d.alarms for d in chosen.drives),
        "passed": passed,
        "reason": reason,
    }
    print(f"\nResult : {'PASS' if passed else 'NOT PASSED'} - {reason}")
    if args.dry_run:
        print("Saved  : nothing (--dry-run)")
        return 0
    path = model.save(args.out)
    print(f"Saved  : {path} ({pictures} pictures, {len(sessions)} sessions)")
    if passed:
        print("Next   : drive - the belt alert sounds again (driver_monitor finds the checker)")
    else:
        print("Next   : the checker is used, but the belt alert stays silent until it passes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
