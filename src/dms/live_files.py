"""Save the drive WHILE it runs - not only at the end (update 0.7.6).

Up to 0.7.5, driver_monitor wrote its files (the signals CSV, the events, the chart, the
snapshots) only when the run was over. A drive cut short - the Pi switched off with the car,
`pkill`, a crash - left nothing at all. Now:

    every 30 s     the new CSV rows are ADDED to <prefix>_signals.csv, and the events so far
                   replace <prefix>_events.jsonl - each time pushed to the SSD (fsync)
    pkill / stop   SIGTERM - "please terminate", what pkill and a shutdown send - now ends
                   the run like Ctrl+C: the report and every file are written
    power cut      at most the last 30 s are lost

Two careful details:
    - appending: only the rows since the last save are written (a 30-minute drive is
      54,000 rows; rewriting them all every 30 s would cost more and more time)
    - the events file is written to a temporary name first and then RENAMED over the old
      one (os.replace): a rename is all-or-nothing, so a power cut in the middle never
      leaves half a file
"""

from __future__ import annotations

import csv
import json
import os
import signal
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from types import FrameType

from dms.event_engine import Event
from dms.event_log import event_record
from dms.signal_log import SignalRow, _cell

SAVE_EVERY_S = 30.0
COLUMNS = list(SignalRow.__dataclass_fields__)


class LiveSaver:
    """Writes the rows and events of a running drive to disk every `every_s` seconds."""

    def __init__(self, prefix: Path, every_s: float = SAVE_EVERY_S) -> None:
        self.csv_path = prefix.with_name(f"{prefix.name}_signals.csv")
        self.events_path = prefix.with_name(f"{prefix.name}_events.jsonl")
        self.every_s = every_s
        self.rows_saved = 0  # rows already in the CSV
        self.saves = 0
        self._last_t: float | None = None

    def due(self, t: float) -> bool:
        """Is it time to save? (t = the drive's seconds; the first frame starts the clock)"""
        if self._last_t is None:
            self._last_t = t
            return False
        return t - self._last_t >= self.every_s

    def save(
        self, t: float, rows: list[SignalRow], events: list[Event], start: datetime | None
    ) -> None:
        """Append the new rows; replace the events file. Both pushed to the disk."""
        self._last_t = t
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        new = rows[self.rows_saved :]
        with self.csv_path.open("a" if self.rows_saved else "w", newline="") as file:
            writer = csv.writer(file)
            if not self.rows_saved:
                writer.writerow(COLUMNS)  # a new file starts with its header
            for row in new:
                writer.writerow([_cell(getattr(row, name)) for name in COLUMNS])
            file.flush()
            os.fsync(file.fileno())  # from the operating system's memory to the SSD
        self.rows_saved += len(new)
        if events:
            temporary = self.events_path.with_name(self.events_path.name + ".tmp")
            with temporary.open("w", encoding="utf-8") as file:
                for event in events:
                    file.write(json.dumps(event_record(event, start)) + "\n")
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, self.events_path)  # all or nothing
        self.saves += 1

    def describe(self) -> str:
        return (
            f"{self.csv_path.parent}/{self.csv_path.name.rsplit('_', 1)[0]}_* every "
            f"{self.every_s:g} s while running (and on Ctrl+C or pkill)"
        )


def _terminate(signum: int, frame: FrameType | None) -> None:
    raise KeyboardInterrupt  # end the run exactly like Ctrl+C


@contextmanager
def stop_like_ctrl_c() -> Iterator[None]:
    """While inside: SIGTERM (pkill, shutdown) stops the run like Ctrl+C. Afterwards the
    old handler is back - a program (or a test) that uses this stays as it was."""
    try:
        before: Callable[[int, FrameType | None], object] | int | None = signal.signal(
            signal.SIGTERM, _terminate
        )
    except ValueError:  # not the main thread: signals cannot be caught there
        yield
        return
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, before)
