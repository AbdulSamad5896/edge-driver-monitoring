"""Trips (0.9.0): one small summary file per drive - who drove, how long, how far, alerts.

    recordings/drive28_trip.json
    {
      "drive": "drive28", "start_time": "2026-11-17T08:12:03-05:00", "minutes": 23.4,
      "moving_minutes": 19.8, "distance_km": 14.2, "max_kmh": 71.0,
      "driver": {"status": "known", "id": "d1", "name": "Abdul", "score": 0.61, ...},
      "heard": {"PHONE_USE": 2, "SMOKING": 5},   alerts the driver HEARD, per condition
      "events": {"PHONE_USE": 1, "SMOKING": 3, "YAWNING": 4},   every event, heard or not
      "safe": false, ...
    }

Written power-cut safe at the 15-s car-off checkpoint and at the end of the drive. The
greeting (greeting.py) reads the recent trips of the driver it recognised; the driver
portal (step 3) will read them too.

"Safe drive": at least SAFE_MIN_MOVING_S of driving and no HEARD alert for a safety
condition (SAFETY below). Smoking is reported on its own and does not break a streak;
FACE_LOST (the camera lost the face) and YAWNING (never heard) do not count either.

    python -m dms.trips --list                       # every trip, newest first
    python -m dms.trips --rebuild --driver Abdul     # trip files for older drives
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from dms import __version__
from dms.safe_files import write_safely

DEFAULT_FOLDER = Path("recordings")
MOVING_KMH = 5.0  # faster than this = driving
SAFE_MIN_MOVING_S = 300.0  # a drive needs 5 minutes of driving to count for a streak
MAX_GAP_S = 2.0  # speed samples further apart than this are not joined (car off, lost)
SAFETY = frozenset(
    {
        "PHONE_USE",
        "DISTRACTED",
        "ATTENTION_SHARING",
        "SLEEP",
        "MICROSLEEP",
        "DROWSY",
        "EYES_OFF_ROAD",
        "NO_SEATBELT",
    }
)


@dataclass
class Trip:
    """One drive's summary (what the trip file holds)."""

    drive: str
    start_time: str | None  # ISO date and time with the time zone, None if unknown
    seconds: float
    moving_s: float
    distance_km: float
    max_kmh: float | None
    heard: dict[str, int] = field(default_factory=dict)
    events: dict[str, int] = field(default_factory=dict)
    driver: dict[str, Any] | None = None
    version: str = __version__
    rebuilt: bool = False  # made later by --rebuild, not by the car

    @property
    def safe(self) -> bool:
        if self.moving_s < SAFE_MIN_MOVING_S:
            return False
        return not any(self.heard.get(c, 0) for c in SAFETY)

    @property
    def counts(self) -> bool:
        """Long enough to count for streaks (short hops in the driveway do not)."""
        return self.moving_s >= SAFE_MIN_MOVING_S

    def heard_safety(self) -> int:
        return sum(n for c, n in self.heard.items() if c in SAFETY)

    def start(self) -> datetime | None:
        try:
            return datetime.fromisoformat(self.start_time) if self.start_time else None
        except ValueError:
            return None

    def record(self) -> dict[str, Any]:
        return {
            "drive": self.drive,
            "start_time": self.start_time,
            "minutes": round(self.seconds / 60, 1),
            "moving_minutes": round(self.moving_s / 60, 1),
            "distance_km": round(self.distance_km, 2),
            "max_kmh": None if self.max_kmh is None else round(self.max_kmh, 1),
            "driver": self.driver,
            "heard": self.heard,
            "events": self.events,
            "safe": self.safe,
            "version": self.version,
            "rebuilt": self.rebuilt,
        }

    @classmethod
    def from_record(cls, data: dict[str, Any]) -> Trip:
        return cls(
            str(data["drive"]),
            data.get("start_time"),
            float(data.get("minutes", 0)) * 60,
            float(data.get("moving_minutes", 0)) * 60,
            float(data.get("distance_km", 0)),
            data.get("max_kmh"),
            dict(data.get("heard", {})),
            dict(data.get("events", {})),
            data.get("driver"),
            str(data.get("version", "")),
            bool(data.get("rebuilt", False)),
        )


def driving(times: list[float], speeds: list[float | None]) -> tuple[float, float, float | None]:
    """(moving seconds, distance km, top speed) from the speed column.

    Distance = speed x time between neighbouring samples (the trapezoid rule), only where
    both speeds are known and the samples are close (a lost or switched-off car adds
    nothing). km/h x s / 3600 = km.
    """
    moving, distance, top = 0.0, 0.0, None
    for i in range(1, len(times)):
        a, b = speeds[i - 1], speeds[i]
        dt = times[i] - times[i - 1]
        if a is None or b is None or not 0 < dt <= MAX_GAP_S:
            continue
        distance += (a + b) / 2 * dt / 3600
        if (a + b) / 2 >= MOVING_KMH:
            moving += dt
    known = [s for s in speeds if s is not None]
    if known:
        top = max(known)
    return moving, distance, top


def alert_counts(records: Iterable[dict[str, Any]]) -> tuple[dict[str, int], dict[str, int]]:
    """(heard alerts per condition, events per condition) from event records (event_log)."""
    heard: dict[str, int] = {}
    events: dict[str, int] = {}
    for r in records:
        condition = str(r["condition"])
        events[condition] = events.get(condition, 0) + 1
        if str(r.get("severity", "info")) != "info":
            heard[condition] = heard.get(condition, 0) + len(r.get("alerts", []))
    return heard, events


def build_trip(
    drive: str,
    start: datetime | None,
    times: list[float],
    speeds: list[float | None],
    event_records: list[dict[str, Any]],
    driver: dict[str, Any] | None,
) -> Trip:
    moving, distance, top = driving(times, speeds)
    heard, events = alert_counts(event_records)
    seconds = times[-1] - times[0] if len(times) > 1 else 0.0
    when = start.isoformat(timespec="seconds") if start is not None else None
    return Trip(drive, when, seconds, moving, distance, top, heard, events, driver)


def trip_path(prefix: Path) -> Path:
    return prefix.with_name(f"{prefix.name}_trip.json")


def write_trip(prefix: Path, trip: Trip) -> Path:
    record = trip.record()
    return write_safely(trip_path(prefix), lambda f: json.dump(record, f, indent=1))


def load_trips(folder: Path = DEFAULT_FOLDER) -> list[Trip]:
    """Every trip file in the folder, newest first (by start time, then by name)."""
    trips = []
    for path in Path(folder).glob("*_trip.json"):
        try:
            trips.append(Trip.from_record(json.loads(path.read_text())))
        except (OSError, json.JSONDecodeError, KeyError, ValueError, TypeError):
            continue  # a broken file never stops a greeting
    far_past = datetime(1970, 1, 1).astimezone()

    def key(trip: Trip) -> tuple[datetime, str]:
        when = trip.start()
        return ((when or far_past).astimezone(), trip.drive)

    return sorted(trips, key=key, reverse=True)


def trips_of(trips: list[Trip], driver_id: str, before: str | None = None) -> list[Trip]:
    """The driver's trips, newest first, without the drive named `before` (the current)."""
    return [t for t in trips if t.driver and t.driver.get("id") == driver_id and t.drive != before]


# ---------------------------------------------------------------------------------------
# --rebuild: trip files for drives recorded before 0.9.0
# ---------------------------------------------------------------------------------------


def _float(text: str | None) -> float | None:
    try:
        value = float(text) if text not in (None, "") else None
    except ValueError:
        return None
    return None if value is None or math.isnan(value) else value


def rebuild_one(csv_path: Path, driver: dict[str, Any] | None) -> Trip | None:
    """A trip from an old drive's signals CSV and events.jsonl."""
    times: list[float] = []
    speeds: list[float | None] = []
    with csv_path.open(newline="") as file:
        for row in csv.DictReader(file):
            t = _float(row.get("t"))
            if t is None:
                continue
            times.append(t)
            speeds.append(_float(row.get("speed_kmh")))
    if len(times) < 2:
        return None
    drive = csv_path.name.removesuffix("_signals.csv")
    events_path = csv_path.with_name(f"{drive}_events.jsonl")
    records: list[dict[str, Any]] = []
    if events_path.is_file():
        records = [json.loads(x) for x in events_path.read_text().splitlines() if x.strip()]
    start = None
    for r in records:  # the first event's clock time minus its seconds = the start
        if r.get("start_time"):
            start = datetime.fromisoformat(r["start_time"]) - timedelta(seconds=float(r["start_s"]))
            break
    if start is None:  # no events: the CSV was last written at the end of the drive
        end = datetime.fromtimestamp(csv_path.stat().st_mtime).astimezone()
        start = end - timedelta(seconds=times[-1] - times[0])
    trip = build_trip(drive, start.replace(microsecond=0), times, speeds, records, driver)
    trip.rebuilt = True
    return trip


def rebuild(folder: Path, driver: dict[str, Any] | None, force: bool = False) -> list[str]:
    lines = []
    for csv_path in sorted(Path(folder).glob("*_signals.csv")):
        drive = csv_path.name.removesuffix("_signals.csv")
        out = trip_path(csv_path.with_name(drive))
        if out.exists() and not force:
            continue
        trip = rebuild_one(csv_path, driver)
        if trip is None:
            continue
        write_trip(csv_path.with_name(drive), trip)
        lines.append(describe(trip))
    return lines


def describe(trip: Trip) -> str:
    when = trip.start()
    day = when.strftime("%Y-%m-%d %H:%M") if when else "unknown time    "
    who = (trip.driver or {}).get("name") or (trip.driver or {}).get("status") or "-"
    heard = ", ".join(f"{c} {n}" for c, n in sorted(trip.heard.items())) or "no alerts heard"
    flag = "SAFE" if trip.safe else ("short" if not trip.counts else "    ")
    return (
        f"  {trip.drive:14s} {day}  {trip.seconds / 60:5.1f} min  {trip.distance_km:6.1f} km  "
        f"{who:10s} {flag:5s} {heard}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Trip summaries: list them, or rebuild old ones.")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--list", action="store_true", help="every trip, newest first")
    what.add_argument("--rebuild", action="store_true", help="trip files for older drives")
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument("--driver", help="--rebuild: the enrolled driver who drove them")
    parser.add_argument("--drivers", type=Path, default=Path("data/drivers"))
    parser.add_argument("--force", action="store_true", help="--rebuild: replace trip files")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list:
        trips = load_trips(args.folder)
        for trip in trips:
            print(describe(trip))
        print(f"{len(trips)} trips")
        return 0
    driver = None
    if args.driver:
        from dms.face_id import DriverStore, FaceIdError

        try:
            profile = DriverStore(args.drivers).find(args.driver)
        except FaceIdError as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return 1
        if profile is None:
            print(f"ERROR: nobody called {args.driver} is enrolled", file=sys.stderr)
            return 1
        driver = {"status": "assigned", "id": profile.id, "name": profile.name}
    lines = rebuild(args.folder, driver, args.force)
    print("\n".join(lines) if lines else "Nothing to rebuild (every drive has its trip file)")
    print(f"{len(lines)} trip files written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
