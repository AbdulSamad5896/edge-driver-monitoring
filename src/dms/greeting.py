"""What the DMS says when it recognises the driver (0.9.0).

    "Good morning, Abdul. Your last 3 drives were safe ones. Keep it going."
     |-- time of day --| |----------- one positive line from recent trips -----------|

The positive line is chosen from the driver's recent trips (trips.py), newest first. The
FIRST rule that applies wins - so the best news is said, and only ever good news: a
greeting that starts a drive with a reproach makes drivers switch the system off.

    1. safe streak >= 2          "Your last 3 drives were safe ones. Keep it going."
    2. the last drive was safe   "Your last drive was a safe one. Let's do it again."
    3. no phone, >= 3 drives     "No phone use in your last 4 drives. Nice."
    4. belt on, >= 3 drives      "Seatbelt on for your last 5 drives. Thank you."
    5. fewer alerts than usual   "Your last drive had fewer alerts than usual. Nice work."
    6. anything else             "Buckle up, and have a safe drive."

Only trips long enough to count (5 minutes of driving, trips.SAFE_MIN_MOVING_S) are used,
and a streak stops at the first trip that breaks it. An unknown driver hears a short,
neutral line - never "I don't know you" twice in a row on the same drive.
"""

from __future__ import annotations

import shutil
import statistics
import subprocess
from datetime import datetime

from dms.face_id import Identity, IdStatus
from dms.trips import Trip

STREAK_MIN = 2  # rule 1
CATEGORY_MIN = 3  # rules 3 and 4
FEWER_PREVIOUS = 5  # rule 5: the last drive vs the median of the 5 before it
FEWER_MIN_MOVING_S = 600.0  # rule 5: only a drive of 10 minutes or more

UNKNOWN_LINE = "Hello. I don't recognise you yet. Please drive safely."
UNVERIFIED_LINE = "Hello. Have a safe drive."
FALLBACK_LINE = "Buckle up, and have a safe drive."


def clock_is_set(now: datetime, run=subprocess.run) -> bool:
    """Is the Pi's clock right? The Pi 5 has no clock battery unless you add one: without
    the internet it starts at the time it was switched off. timedatectl says whether the
    time was synced (NTP = Network Time Protocol) - only then is "morning" trusted. Where
    there is no timedatectl (not Linux), a year before 2026 means "not set"."""
    if shutil.which("timedatectl"):
        try:
            done = run(
                ["timedatectl", "show", "-p", "NTPSynchronized", "--value"],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if done.returncode == 0 and done.stdout.strip() in ("yes", "no"):
                return done.stdout.strip() == "yes"
        except (OSError, subprocess.TimeoutExpired):
            pass
    return now.year >= 2026


def part_of_day(now: datetime, clock_ok: bool = True) -> str:
    if not clock_ok:
        return "Hello"
    hour = now.hour
    if 5 <= hour < 12:
        return "Good morning"
    if 12 <= hour < 17:
        return "Good afternoon"
    if 17 <= hour < 23:
        return "Good evening"
    return "Hello"  # late at night "good night" sounds like goodbye


def plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def _streak(trips: list[Trip], ok) -> int:
    count = 0
    for trip in trips:
        if not ok(trip):
            break
        count += 1
    return count


def positive_line(trips: list[Trip]) -> tuple[str, str]:
    """(line, rule) from the driver's trips, newest first."""
    counted = [t for t in trips if t.counts]
    if not counted:
        return FALLBACK_LINE, "no earlier drives"
    safe = _streak(counted, lambda t: t.safe)
    if safe >= STREAK_MIN:
        return f"Your last {safe} drives were safe ones. Keep it going.", "safe streak"
    if safe == 1:
        return "Your last drive was a safe one. Let's do it again.", "last drive safe"
    phone_free = _streak(counted, lambda t: not t.heard.get("PHONE_USE"))
    if phone_free >= CATEGORY_MIN:
        return f"No phone use in your last {phone_free} drives. Nice.", "phone-free streak"
    belt = _streak(counted, lambda t: not t.heard.get("NO_SEATBELT"))
    if belt >= CATEGORY_MIN:
        return f"Seatbelt on for your last {belt} drives. Thank you.", "seatbelt streak"
    last, before = counted[0], counted[1 : 1 + FEWER_PREVIOUS]
    if last.moving_s >= FEWER_MIN_MOVING_S and len(before) >= 2:

        def rate(t: Trip) -> float:
            return t.heard_safety() / max(t.moving_s / 3600, 1e-6)

        if rate(last) < 0.75 * statistics.median(rate(t) for t in before):
            return "Your last drive had fewer alerts than usual. Nice work.", "fewer alerts"
    return FALLBACK_LINE, "nothing to praise yet"


def greeting(
    identity: Identity, trips: list[Trip], now: datetime, clock_ok: bool = True
) -> tuple[str, str]:
    """(the sentence, which rule chose it)."""
    if identity.status == IdStatus.UNKNOWN:
        return UNKNOWN_LINE, "unknown driver"
    if identity.status != IdStatus.KNOWN:
        return UNVERIFIED_LINE, "unverified driver"
    hello = part_of_day(now, clock_ok)
    name = identity.say_as or identity.name or ""
    line, rule = positive_line(trips)
    return f"{hello}, {name}. {line}", rule
