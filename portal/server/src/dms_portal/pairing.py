"""Pairing a car by a spoken code (0.9.6) - no token typing on the Pi any more.

    the Pi                         the server                       the owner's phone
    POST /pair/start      ->  makes a pairing: id, secret, 6-digit code
    speaks "4, 8, 1, 9, 0, 2" twice
                                                              <-  POST /pair/claim {code, name}
                               makes the vehicle and its token
    GET /pair/<id> (secret) ->  hands the token over ONCE
    saves it like --link did

The code works 10 minutes and once; the Pi asks for a new one when it runs out. Only a
signed-in owner can claim, and 5 wrong codes in 5 minutes pause that owner (app.py), so
guessing 6 digits is hopeless. The token travels to the Pi exactly once and is then wiped
from this table; afterwards only its SHA-256 remains (store.py, as for --link).
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from typing import Any

from dms_portal.portal import PortalError
from dms_portal.store import Store

CODE_S = 600  # a code lives 10 minutes
MAX_WAITING = 20  # pairings waiting at once (a stuck Pi cannot fill the table)

SCHEMA = """
CREATE TABLE IF NOT EXISTS pairings (
    id TEXT PRIMARY KEY, secret_sha256 TEXT NOT NULL, code_sha256 TEXT NOT NULL,
    created REAL NOT NULL, expires REAL NOT NULL,
    state TEXT NOT NULL,                 -- waiting, paired (token ready), collected
    vehicle_id TEXT, name TEXT, token TEXT, claimed_by INTEGER, say_again INTEGER DEFAULT 0
);
"""


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class Pairing:
    def __init__(self, store: Store) -> None:
        self.store = store
        self.db = store.db
        self.lock = store.lock
        with self.lock:
            self.db.executescript(SCHEMA)

    def start(self, now: float | None = None) -> dict[str, Any]:
        """The Pi asks for a code."""
        now = time.time() if now is None else now
        with self.lock:
            self.db.execute(
                "DELETE FROM pairings WHERE state='waiting' AND expires<?", (now - 3600,)
            )
            waiting = self.db.execute(
                "SELECT COUNT(*) FROM pairings WHERE state='waiting' AND expires>=?", (now,)
            ).fetchone()[0]
            if waiting >= MAX_WAITING:
                raise PortalError(429, "too many cars are pairing right now: try in 10 minutes")
            busy = {
                r[0]
                for r in self.db.execute(
                    "SELECT code_sha256 FROM pairings WHERE state='waiting' AND expires>=?", (now,)
                )
            }
            while True:  # two cars pairing at once never get the same code
                code = f"{secrets.randbelow(1_000_000):06d}"
                if _sha(code) not in busy:
                    break
            pair_id, secret = secrets.token_urlsafe(12), secrets.token_urlsafe(24)
            self.db.execute(
                "INSERT INTO pairings (id, secret_sha256, code_sha256, created, expires, state)"
                " VALUES (?, ?, ?, ?, ?, 'waiting')",
                (pair_id, _sha(secret), _sha(code), now, now + CODE_S),
            )
        return {"pair_id": pair_id, "secret": secret, "code": code, "expires_in": CODE_S}

    def status(self, pair_id: str, secret: str, now: float | None = None) -> dict[str, Any]:
        """The Pi asks every few seconds: paired yet? The token comes back once."""
        now = time.time() if now is None else now
        with self.lock:
            row = self.db.execute("SELECT * FROM pairings WHERE id=?", (pair_id,)).fetchone()
            if row is None or not hmac.compare_digest(row["secret_sha256"], _sha(secret or "")):
                raise PortalError(404, "no such pairing")
            if row["state"] == "paired":
                self.db.execute(
                    "UPDATE pairings SET state='collected', token=NULL WHERE id=?", (pair_id,)
                )
                return {
                    "state": "paired",
                    "vehicle_id": row["vehicle_id"],
                    "name": row["name"],
                    "token": row["token"],
                }
            if row["state"] == "collected":
                return {"state": "collected", "vehicle_id": row["vehicle_id"]}
            if row["expires"] < now:
                return {"state": "expired"}
            say_again = bool(row["say_again"])
            if say_again:
                self.db.execute("UPDATE pairings SET say_again=0 WHERE id=?", (pair_id,))
            return {
                "state": "waiting",
                "expires_in": round(row["expires"] - now),
                "say_again": say_again,
            }

    def claim(self, owner: dict[str, Any], code: str, name: str, now: float | None = None) -> dict:
        """The owner typed the code the car said: make the vehicle."""
        if owner.get("role") != "owner":
            raise PortalError(403, "only the owner can do this")
        now = time.time() if now is None else now
        code = "".join(ch for ch in str(code) if ch.isdigit())
        name = (name or "").strip()[:60]
        if len(code) != 6:
            raise PortalError(400, "the code has 6 digits")
        if not name:
            raise PortalError(400, "give the vehicle a name")
        with self.lock:
            row = self.db.execute(
                "SELECT * FROM pairings WHERE code_sha256=? AND state='waiting' AND expires>=?",
                (_sha(code), now),
            ).fetchone()
            if row is None:
                raise PortalError(400, "wrong or expired code: listen again, the car repeats it")
        vehicle, token = self.store.add_vehicle(name)
        with self.lock:
            self.db.execute(
                "UPDATE pairings SET state='paired', vehicle_id=?, name=?, token=?, claimed_by=?"
                " WHERE id=?",
                (vehicle.id, vehicle.name, token, owner["id"], row["id"]),
            )
        return {"vehicle_id": vehicle.id, "name": vehicle.name}

    def say_again(self, owner: dict[str, Any], now: float | None = None) -> int:
        """ "Ask the car to say it again": every car waiting to pair repeats its code."""
        if owner.get("role") != "owner":
            raise PortalError(403, "only the owner can do this")
        now = time.time() if now is None else now
        with self.lock:
            cur = self.db.execute(
                "UPDATE pairings SET say_again=1 WHERE state='waiting' AND expires>=?", (now,)
            )
        return cur.rowcount
