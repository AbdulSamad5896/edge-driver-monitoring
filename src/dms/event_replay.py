"""Replay a recorded drive through the event engine - no camera, no chip, no car (Stage 5).

    python -m dms.event_replay recordings/driver_monitor_signals.csv
    python -m dms.event_replay recordings/driver_monitor_signals.csv --speed 15
    python -m dms.event_replay recordings/driver_monitor_signals.csv --min-gap 5 --summary

driver_monitor saves every frame's active conditions in its signals CSV (the column
`conditions`, for example "PHONE_USE+SMOKING") and, since Stage 6, the vehicle (the columns
`speed_kmh` and `vehicle`). This program feeds those rows to a fresh EventEngine, exactly as
the live program did - with the recorded speed, or with --speed instead - and prints the
events and alerts. A CSV from before Stage 6 has no vehicle columns: its speed is unknown.
Accuracy update: a CSV with the `motion` column also holds the speed the engine REALLY got,
after the motion gate (`alert_speed_kmh`, 0 = parked or quiet) - the replay uses that one,
so it decides as the car did. --speed pretends a speed WITHOUT the gate, as in Stage 5.

Why it matters: to try a different cooldown or alert gap you do not have to act out the
drive again - change the setting and replay the SAME recording. Same input, same rules =
same result, every time: that is what makes tuning (and fixing a bug report) possible.
Exit code: 0 = done, 1 = the file cannot be read, 2 = wrong options.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

from dms.driver_state import Condition
from dms.event_engine import EventEngine, alert_line, plural, step_lines, summary_counts
from dms.event_log import write_jsonl
from dms.event_rules import EventSettings
from dms.vehicle import VehicleLog, VehicleSample, VehicleStatus


class ReplayError(Exception):
    """The recording cannot be replayed (missing file, wrong columns, unknown condition)."""


class ReplayRow(NamedTuple):
    """One frame of a recording: what the engine needs, and nothing else.

    A NamedTuple is a tuple with names: row.t and row[0] are the same thing.
    """

    t: float
    conditions: frozenset[Condition]
    speed_kmh: float | None = None  # the vehicle's speed (None = unknown)
    vehicle: VehicleStatus = VehicleStatus.NONE
    gated: bool = False  # accuracy update: the car had a motion gate (the motion column)
    alert_speed_kmh: float | None = None  # ... and this is what its engine got
    fresh: frozenset[Condition] | None = None  # update 0.7.8: seen just now (None = unknown)

    @property
    def engine_speed_kmh(self) -> float | None:
        """What the live engine got: after the gate if there was one, else the speed."""
        return self.alert_speed_kmh if self.gated else self.speed_kmh

    @property
    def car_on(self) -> bool:
        return self.vehicle != VehicleStatus.CAR_OFF

    @property
    def engine_running(self) -> bool:
        """Drive-12 fix: the car answered with a speed - its engine runs."""
        return self.vehicle == VehicleStatus.LIVE


def read_rows(path: Path) -> list[ReplayRow]:
    """One ReplayRow for every row of a driver_monitor signals CSV."""
    if not path.is_file():
        raise ReplayError(f"{path} not found - run python -m dms.driver_monitor first")
    rows = []
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        missing = {"t", "conditions"} - set(reader.fieldnames or [])
        if missing:
            raise ReplayError(f"{path} has no column {', '.join(sorted(missing))}")
        for line, row in enumerate(reader, start=2):  # line 1 is the header
            try:
                t = float(row["t"])
                names = [n for n in row["conditions"].split("+") if n]
                speed = row.get("speed_kmh") or ""  # .get: the column is missing before Stage 6
                vehicle = row.get("vehicle") or VehicleStatus.NONE.value
                gated = bool(row.get("motion"))  # accuracy update and later
                alert = row.get("alert_speed_kmh") or ""
                # Update 0.7.9: the engine's fresh conditions, recorded since 0.7.9 - before,
                # unknown (None: every reminder allowed, as the old engine did)
                fresh_cell = row.get("fresh")
                fresh = (
                    None
                    if fresh_cell is None or fresh_cell == "*"
                    else frozenset(Condition(n) for n in fresh_cell.split("+") if n)
                )
                rows.append(
                    ReplayRow(
                        t,
                        frozenset(Condition(n) for n in names),
                        float(speed) if speed else None,
                        VehicleStatus(vehicle),
                        gated,
                        float(alert) if alert else None,
                        fresh,
                    )
                )
            except ValueError as error:
                raise ReplayError(f"{path}, line {line}: {error}") from error
    return rows


def replay(
    rows: list[ReplayRow],
    settings: EventSettings,
    speed_kmh: float | None = None,
    show: bool = True,
) -> EventEngine:
    """Run the rows through a new engine; print the event lines if `show`.

    speed_kmh None = use each row's recorded speed and car on/off; a number = pretend that
    speed for the whole recording, with the car on.
    """
    engine = EventEngine(settings)
    for row in rows:
        if speed_kmh is None:
            step = engine.update(
                row.t,
                row.conditions,
                row.engine_speed_kmh,
                row.car_on,
                row.fresh,
                row.engine_running,
            )
        else:
            step = engine.update(row.t, row.conditions, speed_kmh, fresh=row.fresh)
        for line in step_lines(step):
            if show:
                print(line)
    if rows:
        engine.close(rows[-1].t)
    return engine


def vehicle_line(rows: list[ReplayRow], speed_kmh: float | None = None) -> str:
    """How the speed was replayed, in one line for the summary."""
    if speed_kmh is not None:
        return f"{speed_kmh:g} km/h (pretend, --speed)"
    if all(row.vehicle == VehicleStatus.NONE for row in rows):
        return "unknown - treated as moving (no vehicle in this recording)"
    log = VehicleLog()
    for row in rows:
        log.update(row.t, VehicleSample(row.vehicle, row.speed_kmh))
    return f"as recorded: {log.summary()}"


def summary(engine: EventEngine, duration_s: float, speed_line: str = "") -> str:
    lines = [
        "",
        f"Replayed           : {duration_s:.1f} s",
    ]
    if speed_line:
        lines.append(f"Speed              : {speed_line}")
    lines += [
        f"Events             : {len(engine.events)}",
        f"Alerts             : {alert_line(engine.alerts)}",
    ]
    for condition, (events, alerts) in summary_counts(engine.events).items():
        lines.append(f"  {condition:<17}: {plural(events, 'event')}, {plural(alerts, 'alert')}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Replay a signals CSV through the event engine.")
    parser.add_argument("csv", type=Path, help="a *_signals.csv saved by dms.driver_monitor")
    parser.add_argument(
        "--speed",
        type=float,
        default=None,
        help="pretend speed in km/h (default: the recorded speed, or unknown)",
    )
    parser.add_argument(
        "--min-gap", type=float, default=None, help="seconds between two alerts (default 2)"
    )
    parser.add_argument("--out", type=Path, default=None, help="also save the events (.jsonl)")
    parser.add_argument("--summary", action="store_true", help="print only the summary")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = EventSettings()
    try:
        if args.min_gap is not None:
            settings = replace(settings, min_alert_gap_s=args.min_gap)
        if args.speed is not None and args.speed < 0:
            raise ValueError("--speed must be 0 or more")
    except ValueError as error:
        parser.error(str(error))
    try:
        rows = read_rows(args.csv)
    except ReplayError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    engine = replay(rows, settings, args.speed, show=not args.summary)
    duration = rows[-1].t - rows[0].t if rows else 0.0
    print(summary(engine, duration, vehicle_line(rows, args.speed)))
    if args.out is not None:
        write_jsonl(args.out, engine.events)
        print(f"Saved              : {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
