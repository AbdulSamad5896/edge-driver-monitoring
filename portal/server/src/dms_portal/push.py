"""Phone notifications through Expo's free push service (0.9.6).

The app registers its push token (POST /api/v1/push) with three switches from the You
screen: alerts to review (once after each trip), weekly coaching (Monday morning), and for
owners every alert of a trip. Every 30 s a background thread looks for trips whose files
stopped arriving 90 s ago (the car parked and finished uploading) and sends ONE message per
trip and phone - never while driving: a trip is only "done" once the car has parked.

Expo's service: POST https://exp.host/--/api/v2/push/send, a JSON list of messages. It
answers a "ticket" per message; "DeviceNotRegistered" means the app was removed, and the
token is dropped. Nothing is retried forever: after 5 failed tries a trip is skipped.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from typing import Any, Callable

from dms_portal import score
from dms_portal.portal import Portal, PortalError

EXPO_URL = os.environ.get("DMS_PUSH_URL", "https://exp.host/--/api/v2/push/send")
SETTLE_S = 90.0  # no new file of a trip for this long: the upload is finished
TICK_S = 30.0
WEEKLY_HOUR = 8  # Monday, 8 in the morning (this computer's time)
MAX_TRIES = 5
TOKEN = re.compile(r"^(ExponentPushToken|ExpoPushToken)\[[A-Za-z0-9_\-]{10,}\]$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS push_tokens (
    token TEXT PRIMARY KEY, user_id INTEGER NOT NULL, platform TEXT NOT NULL DEFAULT '',
    review INTEGER NOT NULL DEFAULT 1, weekly INTEGER NOT NULL DEFAULT 1,
    every_alert INTEGER NOT NULL DEFAULT 0, updated REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS push_sent (kind TEXT NOT NULL, key TEXT NOT NULL, at REAL NOT NULL,
    PRIMARY KEY (kind, key));
"""

Sender = Callable[[list[dict[str, Any]]], list[dict[str, Any]]]


def post_to_expo(messages: list[dict[str, Any]], url: str = EXPO_URL) -> list[dict[str, Any]]:
    """Send up to 100 messages at a time; returns Expo's tickets in the same order."""
    tickets: list[dict[str, Any]] = []
    for i in range(0, len(messages), 100):
        body = json.dumps(messages[i : i + 100]).encode()
        req = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            tickets += json.loads(r.read()).get("data", [])
    return tickets


class Notifier:
    def __init__(self, portal: Portal, send: Sender = post_to_expo) -> None:
        self.portal = portal
        self.db = portal.db
        self.lock = portal.lock
        self.send = send
        self.tries: dict[str, int] = {}
        self._stop = threading.Event()
        with self.lock:
            self.db.executescript(SCHEMA)
            seeded = self.db.execute(
                "SELECT 1 FROM push_sent WHERE kind='seeded'"
            ).fetchone()
            if not seeded:  # first start: the trips already here are old news
                now = time.time()
                for r in self.db.execute("SELECT vehicle_id, drive FROM trips").fetchall():
                    self.db.execute(
                        "INSERT OR IGNORE INTO push_sent VALUES ('trip', ?, ?)",
                        (f"{r['vehicle_id']}/{r['drive']}", now),
                    )
                self.db.execute("INSERT INTO push_sent VALUES ('seeded', '1', ?)", (now,))

    # ---- the phone's switches ----------------------------------------------------------------
    def register(self, user: dict[str, Any], token: str, platform: str, prefs: dict[str, Any]) -> dict:
        if not TOKEN.match(token or ""):
            raise PortalError(400, "not an Expo push token")
        review = 1 if prefs.get("review", True) else 0
        weekly = 1 if prefs.get("weekly", True) else 0
        every = 1 if prefs.get("every_alert", False) and user["role"] == "owner" else 0
        with self.lock:
            self.db.execute(
                "INSERT OR REPLACE INTO push_tokens VALUES (?, ?, ?, ?, ?, ?, ?)",
                (token, user["id"], str(platform)[:20], review, weekly, every, time.time()),
            )
        return {"review": bool(review), "weekly": bool(weekly), "every_alert": bool(every)}

    def unregister(self, token: str) -> None:
        with self.lock:
            self.db.execute("DELETE FROM push_tokens WHERE token=?", (token,))

    def prefs(self, user: dict[str, Any], token: str) -> dict[str, Any] | None:
        with self.lock:
            row = self.db.execute(
                "SELECT * FROM push_tokens WHERE token=? AND user_id=?", (token, user["id"])
            ).fetchone()
        if row is None:
            return None
        return {"review": bool(row["review"]), "weekly": bool(row["weekly"]), "every_alert": bool(row["every_alert"])}

    # ---- sending -----------------------------------------------------------------------------
    def _deliver(self, messages: list[dict[str, Any]]) -> None:
        if not messages:
            return
        tickets = self.send(messages)
        for message, ticket in zip(messages, tickets):
            details = (ticket or {}).get("details") or {}
            if ticket.get("status") == "error" and details.get("error") == "DeviceNotRegistered":
                self.unregister(message["to"])

    def test(self, user: dict[str, Any]) -> int:
        """ "Send me a test" from the You screen / admin push-test."""
        with self.lock:
            tokens = [r["token"] for r in self.db.execute(
                "SELECT token FROM push_tokens WHERE user_id=?", (user["id"],))]
        self._deliver(
            [
                {"to": t, "title": "DMS notifications work", "body": "You will hear from the car after each trip.", "sound": "default"}
                for t in tokens
            ]
        )
        return len(tokens)

    def trip_messages(self, vehicle_id: str, drive: str) -> list[dict[str, Any]]:
        owner_view = {"id": 0, "role": "owner"}
        trip = self.portal.trip(owner_view, vehicle_id, drive)
        with self.lock:
            car_driver = self.db.execute(
                "SELECT car_driver_id FROM trips WHERE vehicle_id=? AND drive=?", (vehicle_id, drive)
            ).fetchone()["car_driver_id"]
            rows = self.db.execute(
                "SELECT p.*, u.role FROM push_tokens p JOIN users u ON u.id=p.user_id WHERE "
                "u.role='owner' OR EXISTS (SELECT 1 FROM driver_links l WHERE l.user_id=u.id "
                "AND l.vehicle_id=? AND l.car_driver_id=?)",
                (vehicle_id, car_driver or ""),
            ).fetchall()
        title = f"{_drive_title(drive)}: score {trip['score'] if trip['score'] is not None else '–'}"
        review = (
            f"{trip['to_review']} {'alert' if trip['to_review'] == 1 else 'alerts'} to review, "
            f"about {max(1, round(trip['to_review'] * 0.5))} min."
            if trip["to_review"]
            else "Nothing to review."
        )
        messages = []
        for r in rows:
            lines = []
            if r["review"]:
                lines.append(review)
            if r["every_alert"] and r["role"] == "owner":
                lines.append(countsentence(trip["counts"]))
            if lines:
                messages.append(
                    {
                        "to": r["token"],
                        "title": title,
                        "body": " ".join(lines),
                        "sound": "default",
                        "data": {"url": f"/trip/{vehicle_id}/{drive}"},
                    }
                )
        return messages

    def tick(self, now: float | None = None) -> int:
        """One look for finished trips (and Monday's coaching). Returns messages sent."""
        now = time.time() if now is None else now
        sent = 0
        with self.lock:
            rows = self.db.execute(
                "SELECT t.vehicle_id, t.drive, t.moving_minutes, MAX(f.stored) AS last FROM trips t"
                " JOIN files f ON f.vehicle_id=t.vehicle_id AND f.drive=t.drive"
                " WHERE NOT EXISTS (SELECT 1 FROM push_sent s WHERE s.kind='trip'"
                " AND s.key=t.vehicle_id || '/' || t.drive)"
                " GROUP BY t.vehicle_id, t.drive"
            ).fetchall()
            busy = {
                (u["vehicle_id"], u["drive"])
                for u in self.db.execute("SELECT vehicle_id, drive FROM uploads WHERE created>?", (now - 3600,))
            }
        for r in rows:
            key = f"{r['vehicle_id']}/{r['drive']}"
            if r["last"] > now - SETTLE_S or (r["vehicle_id"], r["drive"]) in busy:
                continue  # still arriving
            try:
                if (r["moving_minutes"] or 0) >= score.MIN_MOVING_MINUTES:  # desk tests: silent
                    messages = self.trip_messages(r["vehicle_id"], r["drive"])
                    self._deliver(messages)
                    sent += len(messages)
            except (OSError, urllib.error.URLError, ValueError, PortalError) as error:
                self.tries[key] = self.tries.get(key, 0) + 1
                print(f"push for {key} failed ({self.tries[key]}/{MAX_TRIES}): {error}")
                if self.tries[key] < MAX_TRIES:
                    continue
            with self.lock:
                self.db.execute("INSERT OR IGNORE INTO push_sent VALUES ('trip', ?, ?)", (key, now))
        return sent + self.weekly(now)

    def weekly(self, now: float) -> int:
        local = datetime.fromtimestamp(now)
        if local.weekday() != 0 or local.hour < WEEKLY_HOUR:
            return 0
        week = f"{local.isocalendar()[0]}-W{local.isocalendar()[1]:02d}"
        with self.lock:
            if self.db.execute("SELECT 1 FROM push_sent WHERE kind='weekly' AND key=?", (week,)).fetchone():
                return 0
            rows = self.db.execute(
                "SELECT p.token, u.* FROM push_tokens p JOIN users u ON u.id=p.user_id WHERE p.weekly=1"
            ).fetchall()
        messages = []
        for r in rows:
            focus = self.portal.coaching(dict(r))["focus"]
            body = (
                f"{focus['tip']} ({focus['name']} cost {focus['points']} points in your last trips.)"
                if focus
                else "No habit to work on this week. Keep it up."
            )
            messages.append({"to": r["token"], "title": "This week's focus", "body": body,
                             "sound": "default", "data": {"url": "/coaching"}})
        try:
            self._deliver(messages)
        except (OSError, urllib.error.URLError, ValueError) as error:
            print(f"weekly push failed: {error}")
            return 0
        with self.lock:
            self.db.execute("INSERT OR IGNORE INTO push_sent VALUES ('weekly', ?, ?)", (week, now))
        return len(messages)

    # ---- the background thread ---------------------------------------------------------------
    def start(self) -> threading.Thread:
        def loop() -> None:
            while not self._stop.wait(TICK_S):
                try:
                    self.tick()
                except Exception as error:  # the server must keep serving whatever happens here
                    print(f"notifier: {error}")

        thread = threading.Thread(target=loop, name="notifier", daemon=True)
        thread.start()
        return thread

    def stop(self) -> None:
        self._stop.set()


def countsentence(counts: list[dict[str, Any]]) -> str:
    """[{name: Phone, count: 2}, {name: Smoking, count: 4}] -> "Phone 2, smoking 4." """
    if not counts:
        return "No alerts."
    words = [f"{c['name'] if i == 0 else c['name'].lower()} {c['count']}" for i, c in enumerate(counts)]
    return ", ".join(words) + "."


def _drive_title(drive: str) -> str:
    return f"Drive {drive[5:]}" if drive.startswith("drive") and drive[5:].isdigit() else drive.replace("_", " ").capitalize()
