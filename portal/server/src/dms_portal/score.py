"""Trip score and coaching numbers (0.9.4) - the formula approved with the mockups.

    trip score = 100 x e^(-(points per moving hour) / 150)

Points come from the trip's alerts (each alert once, however often it repeated), minus
the alerts a driver or owner marked "false alarm" in the review inbox. A trip that never
moved (a desk test, a car that only idled) has no score.

    drive 27: smoking 5 x 2 + seatbelt 2 x 8 + distracted 1 x 5 = 31 points in 15.0 moving
              minutes -> 124 points an hour -> 100 x e^(-124/150) = 44

Change the formula here, in one place: POINTS and SCALE.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

# points per alert - the approved list; the three drowsiness alerts were added in 0.9.4
# (only alarms that sounded count: see recorded_only(), 0.9.5)
POINTS: dict[str, int] = {
    "PHONE_USE": 10,
    "EYES_OFF_ROAD": 10,
    "NO_SEATBELT": 8,
    "DISTRACTED": 5,
    "ATTENTION_SHARING": 3,
    "SMOKING": 2,
    "SLEEP": 15,
    "MICROSLEEP": 10,
    "DROWSY": 8,
}
SCALE = 150.0  # points per moving hour that bring the score down to 37 (100 / e)
MIN_MOVING_MINUTES = 1.0  # below this it was not a trip: no score, hidden from the trip list

# words people see
NAMES: dict[str, str] = {
    "PHONE_USE": "Phone",
    "EYES_OFF_ROAD": "Eyes off road",
    "NO_SEATBELT": "Seatbelt",
    "DISTRACTED": "Distracted",
    "ATTENTION_SHARING": "Attention",
    "SMOKING": "Smoking",
    "SLEEP": "Asleep",
    "MICROSLEEP": "Microsleep",
    "DROWSY": "Drowsy",
    "FACE_LOST": "Camera lost the face",
    "YAWNING": "Yawning",
}

# coaching: what to aim for, and one tip each (the coaching screen of the mockups)
GOALS: dict[str, tuple[int, str]] = {
    "DISTRACTED": (3, "Check mirrors in short glances. At a junction, slow down first, then look."),
    "PHONE_USE": (7, "Put the phone in the holder before you start."),
    "NO_SEATBELT": (5, "Buckle last, right before you shift into drive."),
    "ATTENTION_SHARING": (3, "Keep both eyes on the road while you talk."),
    "EYES_OFF_ROAD": (3, "Look down only when the car is stopped."),
    "DROWSY": (3, "Tired? Stop for 15 minutes before you go on."),
    "MICROSLEEP": (3, "Tired? Stop for 15 minutes before you go on."),
    "SLEEP": (3, "Do not drive tired: stop somewhere safe and rest."),
}
NOT_A_STREAK_BREAKER = {"SMOKING"}
RECORDED_ONLY = "info"  # severity of events the car writes down without an alarm  # decided in step 2: smoking does not break a safe streak


def recorded_only(severity: str | None) -> bool:
    """0.9.5: an event the car only RECORDED (severity "info", e.g. the eye network's shadow
    microsleep on drive 28) sounded no alarm, so it is not an alert: no points, no review."""
    return severity == RECORDED_ONLY


def reviewable(condition: str) -> bool:
    """Alerts that count for the score are the ones worth a "real or false?" look."""
    return condition in POINTS


def trip_points(conditions: Iterable[str]) -> int:
    return sum(POINTS.get(c, 0) for c in conditions)


def trip_score(conditions: Iterable[str], moving_minutes: float | None) -> int | None:
    """The score of one trip from the conditions of its alerts that still count."""
    if not moving_minutes or moving_minutes < MIN_MOVING_MINUTES:
        return None
    per_hour = trip_points(conditions) / (moving_minutes / 60.0)
    return int(round(100.0 * math.exp(-per_hour / SCALE)))


def name(condition: str) -> str:
    return NAMES.get(condition, condition.replace("_", " ").capitalize())
