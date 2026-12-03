"""Does the road camera slow the driver monitor down? (update 0.9.7)

The road part must never hurt the driver part. To KNOW, run the same test twice - once
without the road camera, once with it - and compare the driver loop's numbers:

    ./scripts/start_drive.sh bench1 300 --vehicle scripted --audio none --road off
    ./scripts/start_drive.sh bench2 300 --vehicle scripted --audio none --road on
    python -m dms.road_report bench1 bench2

It reads the two reports at the end of logs/bench1.txt and logs/bench2.txt:

    Frames          : 8990 received, 12 dropped (0.1 %)      <- frames the driver loop missed
    Work per frame  : mean 30.1 ms, max 88.0 ms              <- time per driver picture
    Road result     : PASS - ...                             <- the road part's own gate

PASS = the road run's own result is PASS, AND the driver loop drops at most 0.5 percentage
points more frames and needs at most 1.5 ms more work per frame than without the road.

    python -m dms.road_report drive35        one drive: just its road and health lines
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

MAX_EXTRA_DROP_POINTS = 0.5
MAX_EXTRA_WORK_MS = 1.5


@dataclass
class RunNumbers:
    name: str
    received: int | None = None
    dropped: int | None = None
    drop_pct: float | None = None
    work_ms: float | None = None
    face_ms: float | None = None
    object_ms: float | None = None
    road_result: str | None = None
    lines: list[str] | None = None


def _value(text: str, label: str) -> str | None:
    """The value of the LAST report line '<label> : value' (the final report)."""
    found = re.findall(rf"^{re.escape(label)}\s*: (.*)$", text, flags=re.MULTILINE)
    return found[-1].strip() if found else None


def _number(pattern: str, text: str | None) -> float | None:
    if text is None:
        return None
    match = re.search(pattern, text)
    return float(match.group(1)) if match else None


def read_log(path: Path) -> RunNumbers:
    text = path.read_text(encoding="utf-8", errors="replace")
    run = RunNumbers(path.stem)
    frames = _value(text, "Frames")
    if frames is not None:
        match = re.search(r"(\d+) received, (\d+) dropped \(([\d.]+) %\)", frames)
        if match:
            run.received, run.dropped = int(match.group(1)), int(match.group(2))
            run.drop_pct = float(match.group(3))
    run.work_ms = _number(r"mean ([\d.]+) ms", _value(text, "Work per frame"))
    run.face_ms = _number(r"mean ([\d.]+) ms", _value(text, "Face pipeline"))
    run.object_ms = _number(r"mean ([\d.]+) ms", _value(text, "Object detection"))
    run.road_result = _value(text, "Road result")
    labels = ("Road camera", "Road pictures", "Road model", "Road objects", "Car ahead",
              "Road video", "Road result", "Pi health")  # fmt: skip
    run.lines = []
    for label in labels:
        value = _value(text, label)
        if value is not None and not (label == "Road camera" and value.startswith(("off", "none"))):
            run.lines.append(f"{label:<17} : {value}")
    return run


def log_path(name: str, logs: Path) -> Path:
    path = Path(name)
    return path if path.suffix == ".txt" else logs / f"{name}.txt"


def compare(off: RunNumbers, on: RunNumbers) -> tuple[bool, list[str]]:
    lines = [
        f"{'':26}{'without road':>14}{'with road':>12}{'change':>10}",
    ]

    def row(label: str, a: float | None, b: float | None, unit: str) -> None:
        if a is None or b is None:
            lines.append(f"{label:<26}{'?':>14}{'?':>12}")
            return
        lines.append(f"{label:<26}{a:>12.1f}{unit:>2}{b:>10.1f}{unit:>2}{b - a:>+8.1f}{unit:>2}")

    row("Driver frames dropped", off.drop_pct, on.drop_pct, " %")
    row("Driver work per frame", off.work_ms, on.work_ms, "ms")
    row("  face models", off.face_ms, on.face_ms, "ms")
    row("  object models", off.object_ms, on.object_ms, "ms")
    problems = []
    if off.road_result is not None:
        problems.append(f"{off.name} ran WITH the road part - run it with --road off")
    if on.road_result is None:
        problems.append(f"{on.name} has no road part - plug the road camera in, use --road on")
    elif not on.road_result.startswith("PASS"):
        problems.append(f"the road part: {on.road_result}")
    if None in (off.drop_pct, on.drop_pct, off.work_ms, on.work_ms):
        problems.append("a report is missing - did both runs finish? (look at the end of the logs)")
    else:
        extra_drop = on.drop_pct - off.drop_pct  # type: ignore[operator]
        extra_work = on.work_ms - off.work_ms  # type: ignore[operator]
        if extra_drop > MAX_EXTRA_DROP_POINTS:
            problems.append(
                f"the driver loop dropped {extra_drop:.1f} points more frames "
                f"(max {MAX_EXTRA_DROP_POINTS:g})"
            )
        if extra_work > MAX_EXTRA_WORK_MS:
            problems.append(
                f"the driver loop needed {extra_work:.1f} ms more per frame "
                f"(max {MAX_EXTRA_WORK_MS:g})"
            )
    if problems:
        lines.append("Result: FAIL - " + "; ".join(problems))
        lines.append(
            "        Send me both logs; try again with --road-fps 6 to see the difference."
        )
        return False, lines
    lines.append("Result: PASS - the road camera does not slow the driver monitor down")
    return True, lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="0.9.7: the road part's effect on the driver loop")
    parser.add_argument("names", nargs="+", help="one drive, or WITHOUT-road and WITH-road runs")
    parser.add_argument("--logs", type=Path, default=Path("logs"), help="where the logs are")
    args = parser.parse_args(argv)
    if len(args.names) > 2:
        parser.error("give one name, or two (without road, with road)")
    runs = []
    for name in args.names:
        path = log_path(name, args.logs)
        if not path.is_file():
            print(f"ERROR: {path} not found", file=sys.stderr)
            return 1
        runs.append(read_log(path))
    for run in runs:
        print(f"== {run.name}")
        for line in run.lines or ["(no road part in this run)"]:
            print(line)
    if len(runs) == 1:
        return 0
    print()
    passed, lines = compare(runs[0], runs[1])
    for line in lines:
        print(line)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
