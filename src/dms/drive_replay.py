"""Replay a recorded drive through the trackers with other settings (calibration update).

    python -m dms.drive_replay recordings/drive3_signals.csv
    python -m dms.drive_replay recordings/drive3_signals.csv --settings config/dms_settings.json
    python -m dms.drive_replay recordings/drive3_signals.csv --settings none --alerts
    python -m dms.drive_replay recordings/drive3_signals.csv --speed 40   # pretend speed

Stage 5's event_replay replays the CONDITIONS of a drive through the event engine: it can
try another cooldown, but not another eye threshold - the conditions were already decided.
This tool goes one step further back. Since the calibration update, driver_monitor saves
the RAW values of every frame (head angles as measured, each eye's EAR and width, the light
on the chest, what the object model saw), and this tool feeds them through NEW trackers -
AttentionTracker, EyeClosureTracker, YawnTracker, the evidence of phone, cigarette and belt -
with the settings you give it, then through the event engine. It prints, per condition,
what happened in the car and what would have happened with these settings:

    Condition           recorded: s  events alerts  |  replayed: s  events alerts
    DISTRACTED               82.7       3     12     |        33.2       0      0

Same recording, same rules = same answer every time. So you can try a number at your desk,
see how many false alerts it removes - and how many true ones it would lose - before you
drive with it.

Older recordings (before the calibration update) have no raw columns. They still work, with
two limits: the raw head angles are RECONSTRUCTED from the relative ones (closely - the
tracker's neutral pose can be computed again from them, see reconstruct_raw), and the eyes use
the recorded mean EAR; phone, smoking and seatbelt are taken as they were recorded.
What a replay can never change: the ignore zones (the objects were already filtered), and
anything the camera did not see.

Accuracy update: the replayed side goes through the motion gate (motion.py) with the
settings' "motion" section, as the car does now - and the belt through BeltJudge (belt
memory). The recorded side is what the car did: through the gate it had (the motion column),
or, in an older recording, without one (unknown speed = moving, as then). --speed pretends
one speed for the whole drive on both sides - for a drive whose adapter never answered
(drive 3), so the other fixes can still be compared.
Exit code: 0 = done, 1 = the file cannot be read or the settings are wrong, 2 = wrong options.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path

from dms.behaviours import (
    NOT_AVAILABLE,
    BehaviourState,
    BeltJudge,
    EvidenceTracker,
    SmokingTracker,
    belt_unsure,
)
from dms.distraction import AttentionSettings, AttentionTracker
from dms.driver_state import (
    Condition,
    MonitorSettings,
    conditions_of,
    eye_ratio,
    eyes_facing_road,
    fresh_conditions,
    phone_near,
)
from dms.drowsiness import EyeClosureTracker, YawnTracker
from dms.event_engine import EventEngine, alert_line, plural, summary_counts
from dms.event_replay import ReplayError, ReplayRow, replay
from dms.event_rules import EventSettings
from dms.face_metrics import FaceMeasurements
from dms.motion import MotionGate, MotionSettings, MotionStep
from dms.settings_file import SettingsError, load_settings
from dms.settings_file import describe as describe_settings
from dms.signals import RollingPercentile
from dms.vehicle import VehicleSample, VehicleStatus

# The behaviour conditions: replayed from the raw columns, or kept as recorded
OBJECT_CONDITIONS = frozenset({Condition.PHONE_USE, Condition.SMOKING, Condition.NO_SEATBELT})
LABEL_WIDTH = 18


@dataclass(frozen=True)
class Pose:
    """The part of a HeadPose the AttentionTracker needs."""

    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    distance_cm: float | None = None


@dataclass
class Frame:
    """One CSV row, as numbers (None = empty cell)."""

    t: float
    face: bool
    speed_kmh: float | None
    vehicle: VehicleStatus
    conditions: frozenset[Condition]
    values: dict[str, float | None] = field(default_factory=dict)
    flags: dict[str, bool | None] = field(default_factory=dict)
    motion: str = ""  # accuracy update: the car's motion gate ("" = older recording)
    alert_speed_kmh: float | None = None  # ... and the speed its event engine got

    def sample(self) -> VehicleSample:
        """The VehicleSample the car had, rebuilt from the two vehicle columns."""
        if self.vehicle == VehicleStatus.LIVE:
            return VehicleSample(self.vehicle, self.speed_kmh)
        starting = self.vehicle == VehicleStatus.CONNECTING and self.speed_kmh == 0.0
        return VehicleSample(self.vehicle, None, None, starting)


NUMBERS = (
    "ear",
    "mar",
    "yaw",
    "pitch",
    "roll",
    "distance_cm",
    "raw_yaw",
    "raw_pitch",
    "ear_left",
    "ear_right",
    "eye_width_left",
    "eye_width_right",
    "torso_brightness",
    "torso_contrast",
    "belt_score",  # belt sure-missing update: the checker's score (empty in old drives)
)
FLAGS = ("belt_seen", "phone_seen", "cig_seen")


def read_frames(path: Path) -> tuple[list[Frame], bool]:
    """The rows of a signals CSV, and whether it has the raw columns (new recording)."""
    if not path.is_file():
        raise ReplayError(f"{path} not found - record a drive with python -m dms.driver_monitor")
    frames = []
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        columns = set(reader.fieldnames or [])
        missing = {"t", "face", "yaw", "pitch", "conditions"} - columns
        if missing:
            raise ReplayError(f"{path} has no column {', '.join(sorted(missing))}")
        raw = {"raw_yaw", "ear_left", "belt_seen"} <= columns
        for line, row in enumerate(reader, start=2):
            try:
                frames.append(
                    Frame(
                        t=float(row["t"]),
                        face=row["face"] == "True",
                        speed_kmh=_number(row.get("speed_kmh")),
                        vehicle=VehicleStatus(row.get("vehicle") or VehicleStatus.NONE.value),
                        conditions=frozenset(
                            Condition(n) for n in row["conditions"].split("+") if n
                        ),
                        values={name: _number(row.get(name)) for name in NUMBERS},
                        flags={name: _flag(row.get(name)) for name in FLAGS},
                        motion=row.get("motion") or "",
                        alert_speed_kmh=_number(row.get("alert_speed_kmh")),
                    )
                )
            except ValueError as error:
                raise ReplayError(f"{path} line {line}: {error}") from error
    return frames, raw


def _number(text: str | None) -> float | None:
    return float(text) if text not in (None, "") else None


def _flag(text: str | None) -> bool | None:
    return {"True": True, "False": False}.get(text or "")


def reconstruct_raw(frames: list[Frame], settings: AttentionSettings) -> None:
    """Old recordings: rebuild the raw head angles from the relative ones.

    The live tracker saved yaw = raw - neutral, where neutral was the median of the raw yaw
    of the last 2 minutes (0 before 10 s of face). Going forward in time we know every raw
    value before this frame, so we can compute that same median - and add it back.
    """
    yaw_median = RollingPercentile(settings.neutral_window_s, 50, settings.neutral_min_s)
    pitch_median = RollingPercentile(settings.neutral_window_s, 50, settings.neutral_min_s)
    for f in frames:
        yaw, pitch = f.values["yaw"], f.values["pitch"]
        if yaw is None or pitch is None:
            continue
        # The car added this frame's raw value first, then (once a second) took the median
        # - so this frame's own value can be in it. Add our estimate, then read the median.
        yaw_median.add(f.t, yaw + (yaw_median.value or 0.0))
        pitch_median.add(f.t, pitch + (pitch_median.value or 0.0))
        f.values["raw_yaw"] = yaw + (yaw_median.value or 0.0)
        f.values["raw_pitch"] = pitch + (pitch_median.value or 0.0)


def gate_steps(
    frames: list[Frame], settings: MotionSettings, speed_kmh: float | None = None
) -> tuple[list[MotionStep], MotionGate]:
    """The motion gate's decision for every frame - from the recorded vehicle, or with a
    pretend speed (the car on, at that speed, the whole time). And the gate, for its summary."""
    gate = MotionGate(settings)
    pretend = None if speed_kmh is None else VehicleSample(VehicleStatus.LIVE, speed_kmh)
    return [gate.update(f.t, pretend or f.sample()) for f in frames], gate


def replay_conditions(
    frames: list[Frame],
    settings: MonitorSettings,
    raw: bool,
    steps: list[MotionStep] | None = None,
    fresh_out: list[frozenset[Condition] | None] | None = None,
) -> list[frozenset[Condition]]:
    """Each frame's Conditions with these settings - the same trackers as in the car.

    steps: the motion gate's decisions (gate_steps); its speed is the speed the trackers
    get (learning, wider limits when slow). None = each frame's recorded speed.
    fresh_out (update 0.7.8): a list to fill with each frame's fresh conditions (what the
    event engine's smoking reminders wait for).
    """
    attention = AttentionTracker(settings.attention)
    eyes = EyeClosureTracker(settings.eyes)
    yawn = YawnTracker(settings.yawn)
    b = settings.behaviours
    evidence = {
        "phone_seen": EvidenceTracker(b.phone),
        "cig_seen": SmokingTracker(b.cigarette, b.smoking_repeat),  # update 0.7.9
    }
    belt_judge = BeltJudge(b)
    has = {name: any(f.flags[name] is not None for f in frames) for name in FLAGS}
    out = []
    last = BehaviourState.unavailable()  # the previous frame's objects (as in the car)
    for n, f in enumerate(frames):
        v = f.values
        pose = None
        if f.face and v["raw_yaw"] is not None and v["raw_pitch"] is not None:
            pose = Pose(v["raw_yaw"], v["raw_pitch"], v["roll"] or 0.0, v["distance_cm"])
        # As in the car: the speed of the previous frame (the first frame: its own)
        speed = f.speed_kmh if steps is None else steps[max(0, n - 1)].speed_kmh
        # Update 0.7.8: the eyes' openness and a recent phone, for the resting postures
        measured = None
        if raw and v["ear_left"] is not None and v["ear_right"] is not None:
            measured = FaceMeasurements(
                v["ear_right"],
                v["ear_left"],
                v["mar"] or 0.0,
                v["eye_width_right"] or 0.0,
                v["eye_width_left"] or 0.0,
            )
        ratio = eye_ratio(measured, settings.eyes.eye_mode, eyes.baseline)
        a = attention.update(f.t, pose, speed, v["mar"], ratio, phone_near(last, b))

        e_settings = settings.eyes
        ear = None
        if raw and v["ear_left"] is not None and v["ear_right"] is not None:
            m = FaceMeasurements(
                v["ear_right"],
                v["ear_left"],
                v["mar"] or 0.0,
                v["eye_width_right"] or 0.0,
                v["eye_width_left"] or 0.0,
            )
            ear = m.ear_for(e_settings.eye_mode)
        elif not raw:
            ear = v["ear"]  # the recorded (mean) EAR: only where the car measured it
        measurable = (
            ear is not None and a.head_on_road and eyes_facing_road(a, e_settings.head_limit_deg)
        )
        learn = speed is None or speed >= e_settings.learn_min_speed_kmh
        eye_state = eyes.update(f.t, ear if measurable else None, learn)
        yawn_state = yawn.update(f.t, v["mar"])

        behaviour = BehaviourState.unavailable()
        if raw:
            states = {}
            for name in ("phone_seen", "cig_seen"):
                states[name] = (
                    evidence[name].update(f.t, f.flags[name]) if has[name] else NOT_AVAILABLE
                )
            belt = NOT_AVAILABLE
            if has["belt_seen"]:
                seen = f.flags["belt_seen"]
                light, spread = v["torso_brightness"], v["torso_contrast"]
                dark = (
                    light is not None
                    and spread is not None
                    and (light < b.belt_min_brightness or spread < b.belt_min_contrast)
                )
                missing = None if seen is None or dark else not seen
                # Update 0.7.8: a cigarette or phone in the hand can hide the belt
                hand = bool(f.flags["cig_seen"]) or bool(f.flags["phone_seen"])
                # Belt sure-missing update: an unsure "missing" (as in the car)
                unsure = belt_unsure(v["belt_score"], b)
                belt = belt_judge.update(f.t, missing, f.face, hand, unsure)
            behaviour = BehaviourState(
                states["phone_seen"], states["cig_seen"], belt, (), (), None, None
            )
            last = behaviour
        conditions = conditions_of(settings, eye_state, yawn_state, a, behaviour)
        if fresh_out is not None:
            fresh_out.append(fresh_conditions(settings, behaviour) if raw else None)
        if not raw:  # old recording: the objects' conditions as they were recorded
            conditions = (conditions - OBJECT_CONDITIONS) | (f.conditions & OBJECT_CONDITIONS)
        out.append(conditions)
    return out


@dataclass(frozen=True)
class Outcome:
    """Per condition: seconds active, events, alerts."""

    seconds: dict[Condition, float]
    engine: EventEngine


def outcome(
    frames: list[Frame],
    conditions: list[frozenset[Condition]],
    events: EventSettings,
    steps: list[MotionStep] | None = None,
    fresh: list[frozenset[Condition] | None] | None = None,
) -> Outcome:
    """Seconds per condition, and the event engine's events and alerts.

    steps: the motion gate's decisions, given to the engine. None = what the car's engine
    got, as recorded (after its gate, or - older recordings - the speed itself).
    fresh (update 0.7.8): each frame's fresh conditions; None = unknown (as recorded).
    """
    fresh = fresh if fresh is not None else [None] * len(frames)
    seconds = {c: 0.0 for c in Condition}
    for this, following, active in zip(frames, frames[1:], conditions, strict=False):
        for c in active:
            seconds[c] += following.t - this.t
    if steps is None:
        rows = [
            ReplayRow(f.t, c, f.speed_kmh, f.vehicle, bool(f.motion), f.alert_speed_kmh, n)
            for f, c, n in zip(frames, conditions, fresh, strict=True)
        ]
    else:
        rows = [
            ReplayRow(f.t, c, s.speed_kmh, f.vehicle, True, s.engine_speed_kmh, n)
            for f, c, s, n in zip(frames, conditions, steps, fresh, strict=True)
        ]
    return Outcome(seconds, replay(rows, events, show=False))


def format_table(recorded: Outcome, replayed: Outcome) -> str:
    head = f"{'Condition':<18} {'recorded: s':>12} {'events':>7} {'alerts':>7}  |"
    head += f" {'replayed: s':>12} {'events':>7} {'alerts':>7}"
    lines = [head, "-" * len(head)]
    before, after = summary_counts(recorded.engine.events), summary_counts(replayed.engine.events)
    for c in Condition:
        e1, a1 = before.get(c, (0, 0))
        e2, a2 = after.get(c, (0, 0))
        s1, s2 = recorded.seconds[c], replayed.seconds[c]
        if not (s1 or s2 or e1 or e2):
            continue
        lines.append(
            f"{c.value:<18} {s1:12.1f} {e1:7d} {a1:7d}  | {s2:12.1f} {e2:7d} {a2:7d}"
            + ("" if a1 == a2 else f"   ({a2 - a1:+d} alerts)")
        )
    total1, total2 = len(recorded.engine.alerts), len(replayed.engine.alerts)
    lines.append("-" * len(head))
    lines.append(f"{'All alerts':<18} {total1:28d}  | {total2:28d}   ({total2 - total1:+d})")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Replay a drive through the trackers.")
    parser.add_argument("csv", type=Path, help="a driver_monitor signals CSV")
    parser.add_argument(
        "--settings",
        default=None,
        help="settings file (default: config/dms_settings.json if it exists), or none",
    )
    parser.add_argument("--alerts", action="store_true", help="also list every replayed alert")
    parser.add_argument(
        "--eye-alerts",
        choices=("auto", "on"),
        default="auto",
        help="replayed side: auto = microsleep and drowsy recorded only, as in the car since "
        "0.7.8 (default); on = they sound, as before",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=None,
        help="pretend this speed in km/h for the whole drive, on both sides (drive 3: the "
        "adapter never answered)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    from dms.driver_monitor import settings_choice  # here: driver_monitor imports a lot

    parser = build_parser()
    args = parser.parse_args(argv)
    if args.speed is not None and args.speed < 0:
        parser.error("--speed must be 0 or more")
    path = settings_choice(args.settings)
    about: dict[str, object] = {}
    settings = MonitorSettings()
    try:
        if path is not None:
            settings, about = load_settings(path)
        frames, raw = read_frames(args.csv)
    except (SettingsError, ReplayError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    if not frames:
        print(f"ERROR: {args.csv} has no rows", file=sys.stderr)
        return 1
    if not raw:
        reconstruct_raw(frames, AttentionSettings())  # the settings the car used then
    events = EventSettings()
    steps, gate = gate_steps(frames, settings.motion, args.speed)
    if args.speed is None:  # what the car's own engine got
        recorded = outcome(frames, [f.conditions for f in frames], events)
    else:  # the same pretend speed, through the car's settings' gate
        recorded = outcome(frames, [f.conditions for f in frames], events, steps)
    fresh: list[frozenset[Condition] | None] = []
    replayed_conditions = replay_conditions(frames, settings, raw, steps, fresh)
    new_events = events if args.eye_alerts == "on" else events.quiet_eyes()  # as in the car
    replayed = outcome(frames, replayed_conditions, new_events, steps, fresh)
    kind = "new (raw values)" if raw else "older (raw angles rebuilt; objects as recorded)"
    rows = [
        ("Recording", f"{args.csv} - {frames[-1].t:.0f} s, {plural(len(frames), 'frame')}"),
        ("Columns", kind),
        ("Settings", describe_settings(path, about)),
        ("Speed", "as recorded" if args.speed is None else f"{args.speed:g} km/h (pretend)"),
        ("Motion (replayed)", gate.summary()),
    ]
    print("\n".join(f"{label:<{LABEL_WIDTH}} : {value}" for label, value in rows))
    print()
    print(format_table(recorded, replayed))
    if args.alerts:
        print()
        for alert in replayed.engine.alerts:
            print(
                f"  {alert.t:7.2f} s   # {alert.event} {alert.condition} {alert.severity}"
                f" - {alert.reason}"
            )
        print(f"  {alert_line(replayed.engine.alerts)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
