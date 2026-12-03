"""The road events of one drive, with their own numbers (0.9.9 part 2).

These parts find road events:

    harsh_driving.py        HARSH_BRAKE, HARSH_ACCELERATION   (from the OBD speed)
    following_distance.py   FOLLOWING_DISTANCE                (road model + OBD speed)
    stop_signs.py           ROLLING_STOP (0.9.9 part 3)       (road model + OBD speed)
    lane_rule.py            LANE_DEPARTURE (0.9.9 part 5)     (lane lines + OBD speed)

Each part counted its own events from 1, so "event 1" could be two different events.
The road book gives every road event ONE number in the order they start: R1, R2, R3 ...
That number is in recordings/driveN_road_events.jsonl ("number") and in the clip names
(0412.3_HARSH_BRAKE_r3.mp4). The driver's own events (driveN_events.jsonl, 1, 2, 3 ...)
and their clips are not touched: road events are INFO - recorded only, no sound, no score -
except ROLLING_STOP (0.9.9 part 3), FOLLOWING_DISTANCE (part 4) and - with --lane-alerts
sound - LANE_DEPARTURE (part 5), your choice: they sound, but are not in the score either.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import IO, Any

from dms.harsh_driving import HarshEvent
from dms.safe_files import write_safely


class RoadEventBook:
    def __init__(self) -> None:
        self.events: list[Any] = []  # HarshEvent or FollowingEvent, in the order they started

    def add(self, event: Any) -> int:
        """A road event just started: give it the next road number (R1, R2 ...)."""
        number = len(self.events) + 1
        event.number = number
        self.events.append(event)
        return number

    def records(self, journey_start: datetime | None) -> list[dict[str, object]]:
        out = []
        for e in self.events:
            if isinstance(e, HarshEvent):
                record = e.record(journey_start)
            else:
                record = e.record()
                if journey_start is not None:
                    start = journey_start + timedelta(seconds=e.start_s)
                    record["start_time"] = start.isoformat(timespec="milliseconds")
            out.append(record)
        return out

    def write(self, path: Path, journey_start: datetime | None) -> None:
        """driveN_road_events.jsonl: one JSON line per road event (power-cut safe)."""
        records = self.records(journey_start)

        def write(file: IO[str]) -> None:
            for record in records:
                file.write(json.dumps(record) + "\n")

        write_safely(path, write)

    def summary(self) -> str:
        if not self.events:
            return "none"
        kinds: dict[str, int] = {}
        for e in self.events:
            kind = getattr(e, "kind", "FOLLOWING_DISTANCE")
            kinds[kind] = kinds.get(kind, 0) + 1
        loud_kinds = {getattr(e, "kind", "") for e in self.events
                      if getattr(e, "severity", "info") == "warning"}  # fmt: skip
        loud = sorted(k for k in kinds if k in loud_kinds)  # part 3/4/5
        heard = (
            f" - {' and '.join(loud)} sound{'s' if len(loud) == 1 else ''}, the others"
            if (loud)
            else ""
        )
        return (
            ", ".join(f"{k} {v}" for k, v in sorted(kinds.items()))
            + " (R1-R"
            + str(len(self.events))
            + f",{heard} recorded only)"
        )
