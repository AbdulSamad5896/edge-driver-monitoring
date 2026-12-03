"""Where the portal keeps what the cars send (0.9.2): a folder of files + a small database.

    ~/dms-portal-data/
        portal.db                      SQLite: vehicles, received files, uploads in progress
        files/<vehicle>/<key>          every received file, e.g. files/v1/drive28_trip.json
        parts/<upload id>.part         a file still arriving (grows piece by piece)

How a file arrives (the car's side is dms/portal_upload.py):

    1. start  : the car says "drive28_clips/0412.3_PHONE_USE_e7.mp4, 1 612 334 bytes,
                SHA-256 9f2c...". We answer with an upload id and how many bytes we already
                have (0, or more if an earlier try was cut off).
    2. pieces : the car sends the next piece (1 MB) and the offset it starts at. We append
                it to the .part file and push it to the disk (fsync) BEFORE answering, so a
                byte we said we have is really on the disk, even if the Mac loses power.
    3. finish : the last piece makes the .part as long as promised. We compute its SHA-256
                (a fingerprint of the whole file): equal -> rename it into files/ (all or
                nothing) and note it in the database; different -> throw it away and the
                car starts the file again.

The .part file's own length is the truth about how much has arrived - not a number in the
database - so nothing can disagree after a crash. Sending the same file twice is harmless:
a file whose fingerprint we already have is answered with "done" at once.
"""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

KEY_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}(/[A-Za-z0-9][A-Za-z0-9._-]{0,120})?$")
KINDS = ("trip", "events", "track", "clipinfo", "clip")
MAX_FILE_BYTES = 300 * 1024 * 1024  # far above a 30-second clip (about 2 MB)
MAX_PIECE_BYTES = 4 * 1024 * 1024
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS vehicles (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, token_sha256 TEXT NOT NULL UNIQUE,
    created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS files (
    vehicle_id TEXT NOT NULL, key TEXT NOT NULL, kind TEXT NOT NULL, drive TEXT NOT NULL,
    size INTEGER NOT NULL, sha256 TEXT NOT NULL, stored REAL NOT NULL,
    versions INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (vehicle_id, key)
);
CREATE TABLE IF NOT EXISTS uploads (
    id TEXT PRIMARY KEY, vehicle_id TEXT NOT NULL, key TEXT NOT NULL, kind TEXT NOT NULL,
    drive TEXT NOT NULL, size INTEGER NOT NULL, sha256 TEXT NOT NULL, created REAL NOT NULL
);
"""


class UploadError(Exception):
    """A refused request: `status` is the HTTP status, `offset` where the car should resume."""

    def __init__(self, status: int, message: str, offset: int | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.offset = offset


@dataclass(frozen=True)
class Vehicle:
    id: str
    name: str


def full_sync(descriptor: int) -> None:
    """Push a file's bytes to the disk itself. On a Mac, plain fsync only reaches the disk's
    own cache; F_FULLFSYNC asks the disk to write that cache too (Apple's advice)."""
    try:
        import fcntl

        fcntl.fcntl(descriptor, fcntl.F_FULLFSYNC)  # type: ignore[attr-defined]
        return
    except (ImportError, AttributeError, OSError):
        pass
    os.fsync(descriptor)


def sync_folder(folder: Path) -> None:
    """Push a folder's list of names (a new name, a rename) to the disk."""
    try:
        descriptor = os.open(folder, os.O_RDONLY)
    except OSError:
        return
    try:
        full_sync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def token_fingerprint(token: str) -> str:
    """We never keep a token itself, only its SHA-256: a stolen database opens nothing."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def check_key(key: str) -> str:
    """A file name the car may use: letters, digits . _ - and at most one folder level.
    No '..', no absolute paths - a car can never write outside its own folder."""
    if not KEY_PATTERN.match(key) or ".." in key:
        raise UploadError(400, f"bad file name: {key!r}")
    return key


class Store:
    """The portal's files and database. Safe to use from several threads at once."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).expanduser()
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.root, 0o700)  # clips show people's faces: only this user may read
        except OSError:
            pass
        self.files_dir = self.root / "files"
        self.parts_dir = self.root / "parts"
        self.files_dir.mkdir(exist_ok=True)
        self.parts_dir.mkdir(exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(
            str(self.root / "portal.db"), check_same_thread=False, isolation_level=None
        )
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")  # a crash never leaves it half-written
        self._db.execute("PRAGMA synchronous=FULL")  # every change is on the disk at once
        self._db.executescript(SCHEMA)
        # called after each file has arrived (vehicle id, key, kind, drive, path): the
        # portal reads trips, alerts and clip descriptions into its tables (portal.py)
        self.on_file: Callable[[str, str, str, str, Path], None] | None = None

    @property
    def db(self) -> sqlite3.Connection:
        return self._db

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # ---- vehicles -----------------------------------------------------------------------
    def add_vehicle(self, name: str) -> tuple[Vehicle, str]:
        """A new vehicle and its secret token (shown once; we keep only its fingerprint)."""
        token = secrets.token_urlsafe(24)
        with self._lock:
            number = 1 + self._db.execute("SELECT COUNT(*) FROM vehicles").fetchone()[0]
            vehicle_id = f"v{number}"
            while self._db.execute("SELECT 1 FROM vehicles WHERE id=?", (vehicle_id,)).fetchone():
                number += 1
                vehicle_id = f"v{number}"
            self._db.execute(
                "INSERT INTO vehicles VALUES (?, ?, ?, ?)",
                (vehicle_id, name, token_fingerprint(token), time.time()),
            )
        return Vehicle(vehicle_id, name), token

    def vehicle_for_token(self, token: str) -> Vehicle | None:
        if not token:
            return None
        with self._lock:
            row = self._db.execute(
                "SELECT id, name FROM vehicles WHERE token_sha256=?", (token_fingerprint(token),)
            ).fetchone()
        return Vehicle(row["id"], row["name"]) if row else None

    def vehicles(self) -> list[Vehicle]:
        with self._lock:
            rows = self._db.execute("SELECT id, name FROM vehicles ORDER BY created").fetchall()
        return [Vehicle(r["id"], r["name"]) for r in rows]

    # ---- received files -----------------------------------------------------------------
    def path_of(self, vehicle_id: str, key: str) -> Path:
        return self.files_dir / vehicle_id / check_key(key)

    def stored_files(self, vehicle_id: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM files" + (" WHERE vehicle_id=?" if vehicle_id else "")
        with self._lock:
            rows = self._db.execute(
                sql + " ORDER BY drive, key", (vehicle_id,) if vehicle_id else ()
            ).fetchall()
        return [dict(r) for r in rows]

    def _remember(
        self, vehicle_id: str, key: str, kind: str, drive: str, size: int, sha256: str
    ) -> None:
        self._db.execute(
            "INSERT INTO files VALUES (?, ?, ?, ?, ?, ?, ?, 1) ON CONFLICT(vehicle_id, key) DO "
            "UPDATE SET kind=excluded.kind, drive=excluded.drive, size=excluded.size, "
            "sha256=excluded.sha256, stored=excluded.stored, versions=versions + 1",
            (vehicle_id, key, kind, drive, size, sha256, time.time()),
        )

    # ---- uploads ------------------------------------------------------------------------
    @staticmethod
    def upload_id(vehicle_id: str, key: str, sha256: str) -> str:
        return hashlib.sha1(f"{vehicle_id}|{key}|{sha256}".encode()).hexdigest()[:24]

    def _part(self, upload_id: str) -> Path:
        return self.parts_dir / f"{upload_id}.part"

    def start(
        self, vehicle: Vehicle, key: str, kind: str, drive: str, size: int, sha256: str
    ) -> dict[str, Any]:
        """Step 1. Returns {"done": True} or {"id": ..., "offset": bytes already here}."""
        check_key(key)
        if kind not in KINDS:
            raise UploadError(400, f"bad kind: {kind!r}")
        if not isinstance(size, int) or not 0 <= size <= MAX_FILE_BYTES:
            raise UploadError(413 if isinstance(size, int) and size > 0 else 400, "bad size")
        if not SHA256_PATTERN.match(sha256 or ""):
            raise UploadError(400, "bad sha256")
        drive = str(drive)[:60]
        with self._lock:
            row = self._db.execute(
                "SELECT sha256 FROM files WHERE vehicle_id=? AND key=?", (vehicle.id, key)
            ).fetchone()
            if row and row["sha256"] == sha256:
                return {"done": True}  # we have exactly this file already
            final = self.path_of(vehicle.id, key)
            if final.exists() and final.stat().st_size == size and sha256_of(final) == sha256:
                # the file was renamed into place but the power went before the database
                # noted it: note it now, nothing to send again
                self._remember(vehicle.id, key, kind, drive, size, sha256)
                return {"done": True}
            upload_id = self.upload_id(vehicle.id, key, sha256)
            self._db.execute(
                "INSERT OR IGNORE INTO uploads VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (upload_id, vehicle.id, key, kind, drive, size, sha256, time.time()),
            )
            # an older version of the same file still arriving is now pointless
            for old in self._db.execute(
                "SELECT id FROM uploads WHERE vehicle_id=? AND key=? AND id<>?",
                (vehicle.id, key, upload_id),
            ).fetchall():
                self._drop_upload(old["id"])
            part = self._part(upload_id)
            if not part.exists():
                part.touch()
            offset = part.stat().st_size
            if offset > size:  # cannot be right: start the file again
                self._truncate(part)
                offset = 0
            if size == 0:
                return self._finish(upload_id)
            return {"id": upload_id, "offset": offset}

    def offset(self, vehicle: Vehicle, upload_id: str) -> int:
        with self._lock:
            self._upload(vehicle, upload_id)
            part = self._part(upload_id)
            return part.stat().st_size if part.exists() else 0

    def append(self, vehicle: Vehicle, upload_id: str, offset: int, data: bytes) -> dict[str, Any]:
        """Step 2 (and 3 on the last piece). The piece must start where the .part ends."""
        if len(data) > MAX_PIECE_BYTES:
            raise UploadError(413, "piece too big")
        with self._lock:
            row = self._upload(vehicle, upload_id)
            part = self._part(upload_id)
            if not part.exists():
                part.touch()
            have = part.stat().st_size
            if offset != have:
                raise UploadError(409, "wrong offset", have)
            if have + len(data) > row["size"]:
                raise UploadError(400, "more bytes than the file has", have)
            with part.open("ab") as file:
                file.write(data)
                file.flush()
                full_sync(file.fileno())  # on the disk before we say "I have it"
            have += len(data)
            if have < row["size"]:
                return {"offset": have}
            return self._finish(upload_id)

    def _upload(self, vehicle: Vehicle, upload_id: str) -> sqlite3.Row:
        row = self._db.execute(
            "SELECT * FROM uploads WHERE id=? AND vehicle_id=?", (upload_id, vehicle.id)
        ).fetchone()
        if row is None:
            raise UploadError(404, "no such upload (finished or replaced): start again")
        return row

    def _finish(self, upload_id: str) -> dict[str, Any]:
        row = self._db.execute("SELECT * FROM uploads WHERE id=?", (upload_id,)).fetchone()
        part = self._part(upload_id)
        if sha256_of(part) != row["sha256"]:
            self._truncate(part)  # damaged on the way: the car sends it again from byte 0
            raise UploadError(422, "fingerprint differs: send the file again", 0)
        final = self.path_of(row["vehicle_id"], row["key"])
        final.parent.mkdir(parents=True, exist_ok=True)
        os.replace(part, final)  # all or nothing: the old version or the new one
        sync_folder(final.parent)
        sync_folder(self.parts_dir)
        self._remember(
            row["vehicle_id"], row["key"], row["kind"], row["drive"], row["size"], row["sha256"]
        )
        self._db.execute("DELETE FROM uploads WHERE id=?", (upload_id,))
        if self.on_file is not None:
            try:
                self.on_file(row["vehicle_id"], row["key"], row["kind"], row["drive"], final)
            except Exception as error:  # a strange file must never stop the upload
                print(f"could not read {row['key']}: {error}")
        return {"done": True}

    def _drop_upload(self, upload_id: str) -> None:
        self._db.execute("DELETE FROM uploads WHERE id=?", (upload_id,))
        try:
            self._part(upload_id).unlink()
        except FileNotFoundError:
            pass

    @staticmethod
    def _truncate(part: Path) -> None:
        with part.open("wb") as file:
            file.flush()
            full_sync(file.fileno())

    def uploads_in_progress(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM uploads ORDER BY created").fetchall()
        result = []
        for r in rows:
            item = dict(r)
            part = self._part(r["id"])
            item["have"] = part.stat().st_size if part.exists() else 0
            result.append(item)
        return result
