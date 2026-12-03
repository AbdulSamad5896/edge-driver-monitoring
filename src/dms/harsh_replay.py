"""Find harsh braking and acceleration in recorded drives (update 0.9.9).

    python -m dms.harsh_replay recordings/drive18_signals.csv
    python -m dms.harsh_replay recordings/drive*_signals.csv
    python -m dms.harsh_replay recordings/drive*_signals.csv --brake-g 0.30 --accel-g 0.30

It reads the speed column of each drive's signals CSV, runs it through a NEW harsh-driving
detector (harsh_driving.py) with the limits you give, and prints every harsh brake and
acceleration it finds, one drive per block, then a total. Nothing is written, nothing is
changed: try a limit at your desk, see what it would catch, then drive with it.

Exit code: 0 = done, 1 = a file cannot be read, 2 = wrong options.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dms.harsh_driving import HarshSettings, read_speed_trace, replay


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m dms.harsh_replay",
        description="Harsh braking and acceleration in recorded drives (signals CSVs).",
    )
    parser.add_argument("csv", nargs="+", type=Path, help="driveN_signals.csv files")
    parser.add_argument(
        "--brake-g", type=float, default=HarshSettings.brake_g, help="harsh brake limit in g"
    )
    parser.add_argument(
        "--accel-g", type=float, default=HarshSettings.accel_g, help="harsh acceleration in g"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        settings = HarshSettings(brake_g=args.brake_g, accel_g=args.accel_g)
    except ValueError as error:
        parser.error(str(error))
    total_s = 0.0
    totals = {"brakes": 0, "accels": 0}
    for path in args.csv:
        try:
            trace = read_speed_trace(path)
        except (OSError, KeyError, ValueError) as error:
            print(f"ERROR: cannot read {path} ({error})", file=sys.stderr)
            return 1
        detector = replay(trace, settings)
        name = path.name.removesuffix("_signals.csv")
        print(f"{name}: {detector.summary()}")
        for e in detector.events:
            print(f"    {e.start_s:8.1f} s  {e.line()}")
        if trace.times:
            total_s += trace.times[-1] - trace.times[0]
        totals["brakes"] += detector.count("HARSH_BRAKE")
        totals["accels"] += detector.count("HARSH_ACCELERATION")
    print(
        f"Total: {totals['brakes']} harsh brake(s), {totals['accels']} harsh acceleration(s) "
        f"in {total_s / 3600:.1f} h with a speed, {len(args.csv)} drive(s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
