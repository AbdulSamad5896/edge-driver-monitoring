"""The portal's data (0.9.4): people, trips, alerts, clips, reviews - and what each screen shows.

The car uploads files (store.py). As each one arrives, this module reads it into tables:

    driveN_trip.json      -> trips      (one row a drive: when, how long, how far, who)
    driveN_events.jsonl   -> events     (one row an alert: what, when, how fast)
    driveN_clips/*.json   -> clips      (one row a clip, and which alerts it shows)

At start-up every stored file is read again, so tables and files can never disagree (and
files uploaded by 0.9.2/0.9.3, before these tables existed, are read too).

People: an OWNER sees every vehicle, driver and trip and invites drivers. A DRIVER sees
only his own trips - the trips whose car-side driver profile (face ID, e.g. "d1" on
vehicle v1) is linked to his account. Passwords are kept only as PBKDF2-SHA256 hashes
(600 000 rounds, the OWASP advice); a sign-in gives a session token that is kept only as a
SHA-256 fingerprint and lasts 30 days.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from dms_portal import score
from dms_portal.store import Store, Vehicle

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY, email TEXT NOT NULL UNIQUE, name TEXT NOT NULL,
    role TEXT NOT NULL,                     -- owner or driver
    password TEXT NOT NULL, created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_sha256 TEXT PRIMARY KEY, user_id INTEGER NOT NULL, created REAL NOT NULL,
    expires REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS driver_links (   -- account <-> the car's face-ID profile
    vehicle_id TEXT NOT NULL, car_driver_id TEXT NOT NULL, user_id INTEGER NOT NULL,
    PRIMARY KEY (vehicle_id, car_driver_id)
);
CREATE TABLE IF NOT EXISTS invites (
    code_sha256 TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL,
    created REAL NOT NULL, expires REAL NOT NULL, created_by INTEGER NOT NULL,
    used_by INTEGER, used REAL
);
CREATE TABLE IF NOT EXISTS trips (
    vehicle_id TEXT NOT NULL, drive TEXT NOT NULL, start_time TEXT, minutes REAL,
    moving_minutes REAL, distance_km REAL, max_kmh REAL, car_driver_id TEXT,
    driver_name TEXT, driver_status TEXT, version TEXT,
    PRIMARY KEY (vehicle_id, drive)
);
CREATE TABLE IF NOT EXISTS events (
    vehicle_id TEXT NOT NULL, drive TEXT NOT NULL, number INTEGER NOT NULL,
    condition TEXT NOT NULL, severity TEXT, start_s REAL, end_s REAL, duration_s REAL,
    speed_kmh REAL, start_time TEXT, heard INTEGER,
    PRIMARY KEY (vehicle_id, drive, number)
);
CREATE TABLE IF NOT EXISTS clips (
    vehicle_id TEXT NOT NULL, key TEXT NOT NULL, drive TEXT NOT NULL, video_key TEXT,
    start_t REAL, end_t REAL, numbers TEXT NOT NULL,   -- the alert numbers it shows: "1,2"
    PRIMARY KEY (vehicle_id, key)
);
CREATE TABLE IF NOT EXISTS reviews (
    vehicle_id TEXT NOT NULL, drive TEXT NOT NULL, number INTEGER NOT NULL,
    verdict TEXT NOT NULL,                  -- real or false
    reason TEXT NOT NULL DEFAULT '', user_id INTEGER NOT NULL, at REAL NOT NULL,
    PRIMARY KEY (vehicle_id, drive, number)
);
"""

PBKDF2_ROUNDS = 600_000
CLIP_LINK_S = 3600  # a clip link works for 1-2 hours (rounded to the hour: the phone can cache)
SESSION_DAYS = 30
INVITE_DAYS = 7
REASONS = ("pen", "straw", "food", "knife", "hand", "glasses", "shadow", "passenger", "other")


class PortalError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def hash_password(password: str, salt: bytes | None = None, rounds: int = PBKDF2_ROUNDS) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, rounds)
    return f"pbkdf2_sha256${rounds}${salt.hex()}${digest.hex()}"


def check_password(password: str, stored: str) -> bool:
    try:
        method, rounds, salt, digest = stored.split("$")
        expected = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt), int(rounds)
        ).hex()
    except (ValueError, TypeError):
        return False
    return method == "pbkdf2_sha256" and hmac.compare_digest(expected, digest)


def fingerprint(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def clean_email(email: str) -> str:
    email = (email or "").strip().lower()
    if "@" not in email or "." not in email.split("@")[-1] or " " in email or len(email) > 200:
        raise PortalError(400, "that is not an email address")
    return email


def check_new_password(password: str) -> None:
    if len(password or "") < 8:
        raise PortalError(400, "the password needs at least 8 characters")


def parse_time(text: str | None) -> datetime | None:
    """ISO time from the car; one without a time zone is taken as this computer's local time."""
    try:
        moment = datetime.fromisoformat(text) if text else None
    except ValueError:
        return None
    if moment is not None and moment.tzinfo is None:
        moment = moment.astimezone()
    return moment


def drive_number(drive: str) -> int:
    digits = "".join(ch for ch in drive if ch.isdigit())
    return int(digits) if digits else 0


class Portal:
    """Everything the app asks for. Shares the store's database and lock."""

    def __init__(self, store: Store, rounds: int = PBKDF2_ROUNDS) -> None:
        self.store = store
        self.db: sqlite3.Connection = store.db
        self.lock = store.lock
        self.rounds = rounds
        with self.lock:
            self.db.executescript(SCHEMA)
        store.on_file = self.read_file
        self.clip_secret = self._clip_secret()
        self.rebuild()

    # ==== clip links (0.9.5) ==================================================================
    # A video player cannot send "Authorization: Bearer ...", so the app gets each clip as a
    # signed link: /api/v1/clips/v1/drive28_clips/x.mp4?exp=<unix time>&sig=<HMAC>. Only this
    # server knows the secret, so only it can make a link, and a link stops working at exp.
    def _clip_secret(self) -> bytes:
        path = self.store.root / "clip_secret"
        if not path.exists():
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as f:
                f.write(secrets.token_hex(32))
        return bytes.fromhex(path.read_text().strip())

    def _clip_sig(self, vehicle_id: str, key: str, expires: int) -> str:
        message = f"{vehicle_id}/{key}:{expires}".encode()
        return hmac.new(self.clip_secret, message, hashlib.sha256).hexdigest()

    def clip_url(self, vehicle_id: str, key: str, now: float | None = None) -> str:
        now = time.time() if now is None else now
        expires = (int(now) // CLIP_LINK_S + 2) * CLIP_LINK_S
        sig = self._clip_sig(vehicle_id, key, expires)
        return f"/api/v1/clips/{vehicle_id}/{key}?exp={expires}&sig={sig}"

    def clip_link_ok(self, vehicle_id: str, key: str, exp: str, sig: str) -> bool:
        if not exp.isdigit() or int(exp) < time.time():
            return False
        return hmac.compare_digest(self._clip_sig(vehicle_id, key, int(exp)), sig)

    # ==== reading what the car sent ===========================================================
    def read_file(self, vehicle_id: str, key: str, kind: str, drive: str, path: Path) -> None:
        with self.lock:
            if kind == "trip":
                self._read_trip(vehicle_id, drive, json.loads(Path(path).read_text()))
            elif kind == "events":
                self._read_events(vehicle_id, drive, Path(path))
            elif kind == "clipinfo":
                self._read_clip(vehicle_id, key, drive, json.loads(Path(path).read_text()))

    def rebuild(self) -> int:
        """Read every stored trip, alert list and clip description again."""
        count = 0
        for row in self.store.stored_files():
            if row["kind"] not in ("trip", "events", "clipinfo"):
                continue
            path = self.store.path_of(row["vehicle_id"], row["key"])
            try:
                self.read_file(row["vehicle_id"], row["key"], row["kind"], row["drive"], path)
                count += 1
            except (OSError, ValueError, KeyError, TypeError) as error:
                print(f"could not read {row['key']}: {error}")
        return count

    def _read_trip(self, vehicle_id: str, drive: str, trip: dict[str, Any]) -> None:
        driver = trip.get("driver") or {}
        self.db.execute(
            "INSERT OR REPLACE INTO trips VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                vehicle_id,
                drive,
                trip.get("start_time"),
                trip.get("minutes"),
                trip.get("moving_minutes"),
                trip.get("distance_km"),
                trip.get("max_kmh"),
                driver.get("id"),
                driver.get("name"),
                driver.get("status"),
                trip.get("version"),
            ),
        )

    def _read_events(self, vehicle_id: str, drive: str, path: Path) -> None:
        rows = []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            e = json.loads(line)
            rows.append(
                (
                    vehicle_id,
                    drive,
                    int(e["number"]),
                    str(e["condition"]),
                    e.get("severity"),
                    e.get("start_s"),
                    e.get("end_s"),
                    e.get("duration_s"),
                    e.get("speed_kmh"),
                    e.get("start_time"),
                    len(e.get("alerts") or []),
                )
            )
        self.db.execute("DELETE FROM events WHERE vehicle_id=? AND drive=?", (vehicle_id, drive))
        self.db.executemany(
            "INSERT OR REPLACE INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows
        )

    def _read_clip(self, vehicle_id: str, key: str, drive: str, info: dict[str, Any]) -> None:
        folder = key.split("/")[0]
        video = f"{folder}/{info['file']}" if info.get("file") else None
        numbers = ",".join(str(int(e["number"])) for e in info.get("events") or [] if "number" in e)
        self.db.execute(
            "INSERT OR REPLACE INTO clips VALUES (?, ?, ?, ?, ?, ?, ?)",
            (vehicle_id, key, drive, video, info.get("start_t"), info.get("end_t"), numbers),
        )

    # ==== people ============================================================================
    def add_user(self, email: str, name: str, role: str, password: str) -> int:
        if role not in ("owner", "driver"):
            raise PortalError(400, "role must be owner or driver")
        email = clean_email(email)
        check_new_password(password)
        if not name.strip():
            raise PortalError(400, "a name is needed")
        with self.lock:
            if self.db.execute("SELECT 1 FROM users WHERE email=?", (email,)).fetchone():
                raise PortalError(409, "there is already an account with this email")
            cur = self.db.execute(
                "INSERT INTO users (email, name, role, password, created) VALUES (?, ?, ?, ?, ?)",
                (
                    email,
                    name.strip(),
                    role,
                    hash_password(password, rounds=self.rounds),
                    time.time(),
                ),
            )
            return int(cur.lastrowid)

    def set_password(self, email: str, password: str) -> None:
        check_new_password(password)
        with self.lock:
            cur = self.db.execute(
                "UPDATE users SET password=? WHERE email=?",
                (hash_password(password, rounds=self.rounds), clean_email(email)),
            )
            if cur.rowcount == 0:
                raise PortalError(404, "no such account")
            uid = self.db.execute(
                "SELECT id FROM users WHERE email=?", (clean_email(email),)
            ).fetchone()[0]
            self.db.execute("DELETE FROM sessions WHERE user_id=?", (uid,))  # sign out everywhere

    def users(self) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.db.execute("SELECT id, email, name, role FROM users ORDER BY id").fetchall()
            links = self.db.execute("SELECT * FROM driver_links").fetchall()
        result = []
        for r in rows:
            item = dict(r)
            item["links"] = [
                f"{x['vehicle_id']}:{x['car_driver_id']}" for x in links if x["user_id"] == r["id"]
            ]
            result.append(item)
        return result

    def link_driver(self, email: str, vehicle_id: str, car_driver_id: str) -> None:
        """This account is the person the car knows as car_driver_id (face ID profile)."""
        with self.lock:
            row = self.db.execute(
                "SELECT id FROM users WHERE email=?", (clean_email(email),)
            ).fetchone()
            if row is None:
                raise PortalError(404, "no such account")
            if not self.db.execute("SELECT 1 FROM vehicles WHERE id=?", (vehicle_id,)).fetchone():
                raise PortalError(404, f"no vehicle {vehicle_id}")
            self.db.execute(
                "INSERT OR REPLACE INTO driver_links VALUES (?, ?, ?)",
                (vehicle_id, car_driver_id, row["id"]),
            )

    def car_profiles(self) -> list[dict[str, Any]]:
        """Every driver the cars have recognised, and whose account it is linked to."""
        with self.lock:
            rows = self.db.execute(
                "SELECT t.vehicle_id, t.car_driver_id, MAX(t.driver_name) AS name,"
                " COUNT(*) AS trips, u.email FROM trips t LEFT JOIN driver_links l"
                " ON l.vehicle_id=t.vehicle_id AND l.car_driver_id=t.car_driver_id"
                " LEFT JOIN users u ON u.id=l.user_id WHERE "
                "t.car_driver_id IS NOT NULL GROUP BY t.vehicle_id, t.car_driver_id"
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- signing in --------------------------------------------------------------------------
    def sign_in(self, email: str, password: str) -> dict[str, Any]:
        try:
            email = clean_email(email)
        except PortalError:
            raise PortalError(401, "wrong email or password") from None
        with self.lock:
            row = self.db.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        if row is None or not check_password(password or "", row["password"]):
            raise PortalError(401, "wrong email or password")  # never say which one
        token = secrets.token_urlsafe(32)
        now = time.time()
        with self.lock:
            self.db.execute(
                "INSERT INTO sessions VALUES (?, ?, ?, ?)",
                (fingerprint(token), row["id"], now, now + SESSION_DAYS * 86400),
            )
            self.db.execute("DELETE FROM sessions WHERE expires<?", (now,))
        return {"token": token, "user": self._public(row)}

    def sign_out(self, token: str) -> None:
        with self.lock:
            self.db.execute("DELETE FROM sessions WHERE token_sha256=?", (fingerprint(token),))

    def user_for_token(self, token: str) -> dict[str, Any] | None:
        if not token:
            return None
        with self.lock:
            row = self.db.execute(
                "SELECT u.* FROM sessions s JOIN users u ON u.id=s.user_id "
                "WHERE s.token_sha256=? AND s.expires>?",
                (fingerprint(token), time.time()),
            ).fetchone()
        return dict(row) if row else None

    @staticmethod
    def _public(row: Any) -> dict[str, Any]:
        return {"id": row["id"], "email": row["email"], "name": row["name"], "role": row["role"]}

    # ---- invites ------------------------------------------------------------------------------
    def invite(self, owner: dict[str, Any], name: str, email: str) -> dict[str, Any]:
        """A code the owner sends the driver (text message, WhatsApp...). No e-mail server
        is needed. The code is shown once and works for 7 days."""
        self._owner_only(owner)
        email = clean_email(email)
        if not name.strip():
            raise PortalError(400, "a name is needed")
        alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0/O, 1/I: easy to read aloud
        code = "".join(secrets.choice(alphabet) for _ in range(8))
        now = time.time()
        with self.lock:
            self.db.execute(
                "INSERT INTO invites VALUES (?, ?, ?, ?, ?, ?, NULL, NULL)",
                (
                    fingerprint(code),
                    name.strip(),
                    email,
                    now,
                    now + INVITE_DAYS * 86400,
                    owner["id"],
                ),
            )
        return {
            "code": f"{code[:4]}-{code[4:]}",
            "name": name.strip(),
            "email": email,
            "expires_days": INVITE_DAYS,
        }

    def invites(self, owner: dict[str, Any]) -> list[dict[str, Any]]:
        self._owner_only(owner)
        now = time.time()
        with self.lock:
            rows = self.db.execute("SELECT * FROM invites ORDER BY created DESC").fetchall()
        result = []
        for r in rows:
            state = "joined" if r["used_by"] else ("expired" if r["expires"] < now else "waiting")
            result.append(
                {
                    "name": r["name"],
                    "email": r["email"],
                    "state": state,
                    "sent": datetime.fromtimestamp(r["created"], UTC).isoformat(),
                }
            )
        return result

    def invite_info(self, code: str) -> dict[str, Any]:
        """What the Join screen shows before the account is made (0.9.5): who invited whom.
        The code is not used up here."""
        code = (code or "").upper().replace("-", "").replace(" ", "")
        with self.lock:
            row = self.db.execute(
                "SELECT i.*, u.name AS owner FROM invites i LEFT JOIN users u ON u.id=i.created_by"
                " WHERE i.code_sha256=?",
                (fingerprint(code),),
            ).fetchone()
        if row is None or row["used_by"] or row["expires"] < time.time():
            raise PortalError(400, "this invite code is not valid (used, expired or mistyped)")
        return {"name": row["name"], "email": row["email"], "invited_by": row["owner"] or ""}

    def join(self, code: str, name: str, email: str, password: str) -> dict[str, Any]:
        code = (code or "").upper().replace("-", "").replace(" ", "")
        with self.lock:
            row = self.db.execute(
                "SELECT * FROM invites WHERE code_sha256=?", (fingerprint(code),)
            ).fetchone()
            if row is None or row["used_by"] or row["expires"] < time.time():
                raise PortalError(400, "this invite code is not valid (used, expired or mistyped)")
            uid = self.add_user(email, name or row["name"], "driver", password)
            self.db.execute(
                "UPDATE invites SET used_by=?, used=? WHERE code_sha256=?",
                (uid, time.time(), fingerprint(code)),
            )
        return self.sign_in(email, password)

    @staticmethod
    def _owner_only(user: dict[str, Any]) -> None:
        if user.get("role") != "owner":
            raise PortalError(403, "only the owner can do this")

    # ==== what each person may see ============================================================
    def _trip_filter(self, user: dict[str, Any]) -> tuple[str, tuple]:
        if user["role"] == "owner":
            return "1=1", ()
        return (
            "EXISTS (SELECT 1 FROM driver_links l WHERE l.vehicle_id=t.vehicle_id AND "
            "l.car_driver_id=t.car_driver_id AND l.user_id=?)",
            (user["id"],),
        )

    def _trips(self, user: dict[str, Any], include_tests: bool = False) -> list[dict[str, Any]]:
        where, args = self._trip_filter(user)
        if not include_tests:
            where += " AND COALESCE(t.moving_minutes, 0) >= ?"
            args = args + (score.MIN_MOVING_MINUTES,)
        with self.lock:
            trips = [dict(r) for r in self.db.execute(f"SELECT * FROM trips t WHERE {where}", args)]
            events = self.db.execute("SELECT * FROM events").fetchall()
            reviews = {
                (r["vehicle_id"], r["drive"], r["number"]): dict(r)
                for r in self.db.execute("SELECT * FROM reviews")
            }
            clips = self.db.execute(
                "SELECT vehicle_id, drive, video_key, numbers, start_t FROM clips"
            ).fetchall()
            have = {
                (r["vehicle_id"], r["key"])
                for r in self.db.execute("SELECT vehicle_id, key FROM files WHERE kind='clip'")
            }
        by_trip: dict[tuple, list] = {}
        for e in events:
            by_trip.setdefault((e["vehicle_id"], e["drive"]), []).append(dict(e))
        clip_of: dict[tuple, str] = {}
        clip_start: dict[tuple, float | None] = {}
        for c in clips:
            if c["video_key"] and (c["vehicle_id"], c["video_key"]) in have:
                for n in filter(None, c["numbers"].split(",")):
                    k = (c["vehicle_id"], c["drive"], int(n))
                    if k not in clip_of:
                        clip_of[k], clip_start[k] = c["video_key"], c["start_t"]
        for t in trips:
            evs = sorted(by_trip.get((t["vehicle_id"], t["drive"]), []), key=lambda e: e["number"])
            for e in evs:
                k = (t["vehicle_id"], t["drive"], e["number"])
                e["review"] = reviews.get(k)
                e["clip"] = clip_of.get(k)
                start = clip_start.get(k)  # where the alert begins in its clip (0.9.5)
                e["clip_offset_s"] = (
                    round(max(0.0, e["start_s"] - start), 1)
                    if start is not None and e["start_s"] is not None
                    else None
                )
                e["name"] = score.name(e["condition"])
                e["recorded_only"] = score.recorded_only(e["severity"])
                e["points"] = 0 if e["recorded_only"] else score.POINTS.get(e["condition"], 0)
                e["reviewable"] = score.reviewable(e["condition"]) and not e["recorded_only"]
                # an alert counts unless the car only recorded it or a person said "false"
                e["counts"] = not e["recorded_only"] and not (
                    e["review"] and e["review"]["verdict"] == "false"
                )
            counting = [e["condition"] for e in evs if e["counts"]]
            t["events"] = evs
            t["score"] = score.trip_score(counting, t["moving_minutes"])
            t["score_before_review"] = score.trip_score(
                [e["condition"] for e in evs if not e["recorded_only"]], t["moving_minutes"]
            )
            t["to_review"] = sum(1 for e in evs if e["reviewable"] and e["clip"] and not e["review"])
            t["start"] = parse_time(t["start_time"])
        trips.sort(
            key=lambda t: (
                t["start"] or datetime.min.replace(tzinfo=UTC),
                drive_number(t["drive"]),
            ),
            reverse=True,
        )
        return trips

    @staticmethod
    def _counts(evs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        counts: dict[str, int] = {}
        for e in evs:
            if not e["counts"]:
                continue
            counts[e["condition"]] = counts.get(e["condition"], 0) + 1
        return [
            {"condition": c, "name": score.name(c), "count": n}
            for c, n in sorted(counts.items(), key=lambda x: (-score.POINTS.get(x[0], 0), x[0]))
        ]

    def _trip_card(self, t: dict[str, Any]) -> dict[str, Any]:
        return {
            "vehicle_id": t["vehicle_id"],
            "drive": t["drive"],
            "start_time": t["start_time"],
            "minutes": t["minutes"],
            "moving_minutes": t["moving_minutes"],
            "distance_km": t["distance_km"],
            "max_kmh": t["max_kmh"],
            "driver": t["driver_name"],
            "score": t["score"],
            "score_before_review": t["score_before_review"],
            "to_review": t["to_review"],
            "counts": self._counts(t["events"]),
        }

    # ==== the screens ==========================================================================
    def trips(
        self, user: dict[str, Any], days: int | None = None, include_tests: bool = False
    ) -> list[dict[str, Any]]:
        trips = self._trips(user, include_tests)
        if days:
            since = datetime.now(UTC) - timedelta(days=days)
            trips = [t for t in trips if t["start"] and t["start"] >= since]
        return [self._trip_card(t) for t in trips]

    def trip(self, user: dict[str, Any], vehicle_id: str, drive: str) -> dict[str, Any]:
        for t in self._trips(user, include_tests=True):
            if t["vehicle_id"] == vehicle_id and t["drive"] == drive:
                card = self._trip_card(t)
                card["events"] = [self._event(t, e) for e in t["events"]]
                card["track"] = self._track(vehicle_id, drive)
                return card
        raise PortalError(404, "no such trip")

    def _track(self, vehicle_id: str, drive: str) -> dict[str, Any] | None:
        path = self.store.path_of(vehicle_id, f"{drive}_track.json")
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            return None

    def _event(self, t: dict[str, Any], e: dict[str, Any]) -> dict[str, Any]:
        return {
            "vehicle_id": t["vehicle_id"],
            "drive": t["drive"],
            "number": e["number"],
            "condition": e["condition"],
            "name": e["name"],
            "severity": e["severity"],
            "start_s": e["start_s"],
            "duration_s": e["duration_s"],
            "speed_kmh": e["speed_kmh"],
            "start_time": e["start_time"],
            "points": e["points"],
            "clip": e["clip"],
            "clip_url": self.clip_url(t["vehicle_id"], e["clip"]) if e["clip"] else None,
            "clip_offset_s": e["clip_offset_s"],
            "reviewable": e["reviewable"],
            "recorded_only": e["recorded_only"],
            "review": (
                {"verdict": e["review"]["verdict"], "reason": e["review"]["reason"]}
                if e["review"]
                else None
            ),
        }

    def review_queue(self, user: dict[str, Any]) -> list[dict[str, Any]]:
        """Alerts that count for the score, have a clip, and nobody has judged yet;
        newest trip first, in the order they happened."""
        queue = []
        for t in self._trips(user):
            for e in t["events"]:
                if e["reviewable"] and e["clip"] and not e["review"]:
                    queue.append(self._event(t, e))
        return queue

    def review(
        self,
        user: dict[str, Any],
        vehicle_id: str,
        drive: str,
        number: int,
        verdict: str,
        reason: str = "",
    ) -> dict[str, Any]:
        if verdict not in ("real", "false"):
            raise PortalError(400, "verdict must be real or false")
        reason = reason if verdict == "false" and reason in REASONS else ""
        trip = self.trip(user, vehicle_id, drive)  # 404 if this person may not see it
        if not any(e["number"] == number for e in trip["events"]):
            raise PortalError(404, "no such alert")
        with self.lock:
            self.db.execute(
                "INSERT OR REPLACE INTO reviews VALUES (?, ?, ?, ?, ?, ?, ?)",
                (vehicle_id, drive, number, verdict, reason, user["id"], time.time()),
            )
        after = self.trip(user, vehicle_id, drive)
        return {"score": after["score"], "to_review": after["to_review"]}

    def summary(self, user: dict[str, Any]) -> dict[str, Any]:
        """The home screen."""
        trips = self._trips(user)
        week_since = datetime.now(UTC) - timedelta(days=7)
        week = [t for t in trips if t["start"] and t["start"] >= week_since]
        last = trips[0] if trips else None
        before = [t["score"] for t in trips[1:4] if t["score"] is not None]
        change = (
            last["score"] - round(sum(before) / len(before))
            if last and last["score"] is not None and before
            else None
        )
        return {
            "user": {"name": user["name"], "role": user["role"]},
            "last_trip": self._trip_card(last) if last else None,
            "change_vs_last_3": change,
            "week": {
                "trips": len(week),
                "km": round(sum(t["distance_km"] or 0 for t in week), 1),
                "minutes": round(sum(t["minutes"] or 0 for t in week)),
                "long_looks_away": sum(
                    1
                    for t in week
                    for e in t["events"]
                    if e["condition"] == "DISTRACTED" and e["counts"]
                ),
            },
            "to_review": sum(t["to_review"] for t in trips),
            "focus": self.coaching(user, trips)["focus"],
            "vehicles": self.vehicles_online() if user["role"] == "owner" else None,
        }

    def coaching(
        self, user: dict[str, Any], trips: list[dict[str, Any]] | None = None, last_n: int = 8
    ) -> dict[str, Any]:
        trips = (trips if trips is not None else self._trips(user))[:last_n]
        per: dict[str, dict[str, Any]] = {}
        for t in trips:
            for e in t["events"]:
                if not e["counts"]:
                    continue
                item = per.setdefault(
                    e["condition"],
                    {
                        "condition": e["condition"],
                        "name": score.name(e["condition"]),
                        "count": 0,
                        "points": 0,
                    },
                )
                item["count"] += 1
                item["points"] += score.POINTS.get(e["condition"], 0)
        goals = []
        for condition, item in per.items():
            if condition not in score.GOALS:
                continue
            need, tip = score.GOALS[condition]
            streak = 0
            for t in trips:  # newest first: trips in a row without this alert
                if any(
                    e["condition"] == condition and e["counts"] for e in t["events"]
                ):
                    break
                streak += 1
            goals.append({**item, "tip": tip, "goal": need, "have": min(streak, need)})
        goals.sort(key=lambda g: -g["points"])
        focus = goals[0] if goals else None
        side = [per[c] for c in score.NOT_A_STREAK_BREAKER if c in per]
        return {"trips": len(trips), "focus": focus, "goals": goals[:3], "separate": side}

    def vehicles_online(self) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.db.execute(
                "SELECT v.id, v.name, MAX(f.stored) AS last_upload FROM vehicles v "
                "LEFT JOIN files f ON f.vehicle_id=v.id GROUP BY v.id ORDER BY v.id"
            ).fetchall()
            versions = {
                r["vehicle_id"]: r["version"]
                for r in self.db.execute(
                    "SELECT vehicle_id, version, MAX(start_time) FROM trips GROUP BY vehicle_id"
                )
            }
        return [
            {
                "id": r["id"],
                "name": r["name"],
                "software": versions.get(r["id"]),
                "last_upload": (
                    datetime.fromtimestamp(r["last_upload"], UTC).isoformat()
                    if r["last_upload"]
                    else None
                ),
            }
            for r in rows
        ]

    def fleet(self, owner: dict[str, Any]) -> dict[str, Any]:
        """The owner's fleet screen."""
        self._owner_only(owner)
        trips = self._trips(owner)
        week_since = datetime.now(UTC) - timedelta(days=7)
        week = [t for t in trips if t["start"] and t["start"] >= week_since]
        drivers: dict[tuple, dict[str, Any]] = {}
        for t in trips:
            d = drivers.setdefault(
                (t["vehicle_id"], t["car_driver_id"]),
                {
                    "vehicle_id": t["vehicle_id"],
                    "car_driver_id": t["car_driver_id"],
                    "name": t["driver_name"] or "Not recognised",
                    "trips": 0,
                    "km": 0.0,
                    "scores": [],
                    "alerts": 0,
                },
            )
            d["trips"] += 1
            d["km"] += t["distance_km"] or 0
            d["alerts"] += sum(1 for e in t["events"] if e["counts"])
            if t["score"] is not None:
                d["scores"].append(t["score"])
        people = []
        for d in drivers.values():
            people.append(
                {k: v for k, v in d.items() if k != "scores"}
                | {
                    "km": round(d["km"], 1),
                    "average_score": round(sum(d["scores"]) / len(d["scores"]))
                    if d["scores"]
                    else None,
                    "alerts_per_100_km": round(d["alerts"] / d["km"] * 100) if d["km"] else None,
                }
            )
        week_scores = [t["score"] for t in week if t["score"] is not None]
        return {
            "week": {
                "trips": len(week),
                "km": round(sum(t["distance_km"] or 0 for t in week), 1),
                "average_score": (
                    round(sum(week_scores) / len(week_scores)) if week_scores else None
                ),
            },
            "to_review": sum(t["to_review"] for t in trips),
            "drivers": sorted(people, key=lambda p: -p["trips"]),
            "invites": [i for i in self.invites(owner) if i["state"] != "joined"],
            "vehicles": self.vehicles_online(),
        }

    def labels(self) -> list[dict[str, Any]]:
        """Every judged alert, for retraining (the eye chat's look-alike check)."""
        with self.lock:
            rows = self.db.execute(
                "SELECT r.*, e.condition, e.start_s, e.start_time FROM reviews r JOIN events e "
                "ON e.vehicle_id=r.vehicle_id AND e.drive=r.drive AND e.number=r.number "
                "ORDER BY r.vehicle_id, r.drive, r.number"
            ).fetchall()
            clips = self.db.execute(
                "SELECT vehicle_id, drive, video_key, numbers FROM clips"
            ).fetchall()
        clip_of = {}
        for c in clips:
            for n in filter(None, c["numbers"].split(",")):
                clip_of.setdefault((c["vehicle_id"], c["drive"], int(n)), c["video_key"])
        return [
            {
                "vehicle_id": r["vehicle_id"],
                "drive": r["drive"],
                "number": r["number"],
                "condition": r["condition"],
                "start_s": r["start_s"],
                "start_time": r["start_time"],
                "verdict": r["verdict"],
                "reason": r["reason"],
                "clip": clip_of.get((r["vehicle_id"], r["drive"], r["number"])),
            }
            for r in rows
        ]

    def vehicles_of(self, user: dict[str, Any]) -> set[str]:
        """The vehicles a driver is linked to (0.9.6: whose live state he may see)."""
        with self.lock:
            rows = self.db.execute(
                "SELECT DISTINCT vehicle_id FROM driver_links WHERE user_id=?", (user["id"],)
            ).fetchall()
        return {r["vehicle_id"] for r in rows}

    def profiles_of(self, user: dict[str, Any]) -> set[tuple[str, str]]:
        """(vehicle, car profile) pairs that are this person."""
        with self.lock:
            rows = self.db.execute(
                "SELECT vehicle_id, car_driver_id FROM driver_links WHERE user_id=?", (user["id"],)
            ).fetchall()
        return {(r["vehicle_id"], r["car_driver_id"]) for r in rows}

    def vehicle(self, vehicle_id: str) -> Vehicle | None:
        return next((v for v in self.store.vehicles() if v.id == vehicle_id), None)
