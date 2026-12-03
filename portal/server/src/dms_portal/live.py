"""Live state of each car while it drives (0.9.6) - feeds the app's driving mode.

The Pi sends a small heartbeat every few seconds while the monitor runs:
    POST /api/v1/live  (car token)  {"kmh": 41, "moving": true, "drive": "drive32",
                                     "driver": "Abdul", "state": "watching", "lan": "172.20.10.5"}
The app asks GET /api/v1/live and switches to the driving screen while a car it may see
moves. Kept in memory only: a live speed is worthless a minute later, and a server restart
simply waits for the next heartbeat. "lan" is the Pi's address on the phone's hotspot: in
the car, where the Mac is out of reach, the app asks the Pi itself (dms.portal_live, :8801).
"""

from __future__ import annotations

import threading
import time
from typing import Any

FRESH_S = 20.0  # older than this: the car is not live (engine off, out of reach)
FIELDS = {
    "kmh": float,
    "moving": bool,
    "drive": str,
    "driver": str,  # the name face ID gave, e.g. "Abdul"
    "driver_id": str,  # the car's profile, e.g. "d1": the app's "you" flag comes from it
    "state": str,
    "lan": str,
    "started": str,  # when this drive began (ISO time)
}


class Live:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cars: dict[str, dict[str, Any]] = {}

    def update(self, vehicle_id: str, name: str, beat: dict[str, Any], now: float | None = None) -> None:
        clean: dict[str, Any] = {}
        for key, kind in FIELDS.items():
            value = beat.get(key)
            if value is None:
                continue
            try:
                clean[key] = kind(value) if kind is not str else str(value)[:80]
            except (TypeError, ValueError):
                continue
        clean.update(vehicle_id=vehicle_id, name=name, at=time.time() if now is None else now)
        with self._lock:
            self._cars[vehicle_id] = clean

    def visible(self, vehicle_ids: set[str] | None, now: float | None = None) -> list[dict[str, Any]]:
        """Fresh heartbeats of these vehicles (None: every vehicle, for the owner)."""
        now = time.time() if now is None else now
        with self._lock:
            cars = [dict(c) for c in self._cars.values()]
        out = []
        for c in cars:
            if vehicle_ids is not None and c["vehicle_id"] not in vehicle_ids:
                continue
            age = now - c.pop("at")
            if age > FRESH_S:
                continue
            c["age_s"] = round(age, 1)
            out.append(c)
        return sorted(out, key=lambda c: c["vehicle_id"])
