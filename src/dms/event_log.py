"""Save events to a file and read them back: JSON Lines, one event per line (Stage 5).

    {"number": 1, "condition": "NO_SEATBELT", "severity": "warning", "start_s": 4.033, ...}
    {"number": 2, "condition": "SMOKING", ...}

JSON (JavaScript Object Notation) is the text format every web service speaks - Stage 10
uploads these same records to the dashboard. "JSON Lines" (.jsonl) puts one complete JSON
object on each line, so a file can grow one line at a time, and a crash can never leave
the earlier lines half-written.

Times are stored twice: `start_s` (seconds since the first frame - exact, for maths) and
`start_time` (date and clock time - for people, and for Stage 8's video overlay).
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import IO

from dms.event_engine import Event
from dms.safe_files import write_safely


def event_record(event: Event, journey_start: datetime | None = None) -> dict[str, object]:
    """One event as a plain dict of JSON-friendly values (text, numbers, lists, None)."""
    record: dict[str, object] = {
        "number": event.number,
        "condition": event.condition.value,
        "severity": str(event.severity),
        "first_severity": str(event.first_severity),
        "start_s": round(event.start_t, 3),
        "end_s": None if event.end_t is None else round(event.end_t, 3),
        "duration_s": None if event.end_t is None else round(event.end_t - event.start_t, 3),
        "speed_kmh": event.speed_kmh,
        "alerts": [
            {"t": round(t, 3), "reason": reason}
            for t, reason in zip(event.alert_times, event.alert_reasons, strict=True)
        ],
        "escalated": event.escalated,
        "notes": list(event.notes),
    }
    if journey_start is not None:
        start = journey_start + timedelta(seconds=event.start_t)
        record["start_time"] = start.isoformat(timespec="milliseconds")
    return record


def write_jsonl(path: Path, events: list[Event], journey_start: datetime | None = None) -> None:
    """Write every event as one line of JSON (the folder is created if needed)."""

    def write(file: IO[str]) -> None:
        for event in events:
            file.write(json.dumps(event_record(event, journey_start)) + "\n")

    write_safely(path, write)  # power-cut safe (update 0.7.8)


def read_jsonl(path: Path) -> list[dict[str, object]]:
    """Read the records back (empty lines are skipped)."""
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]
