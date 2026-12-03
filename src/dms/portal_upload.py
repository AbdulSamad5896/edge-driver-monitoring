"""Portal upload (0.9.2): send each finished drive to the portal server, surviving power cuts.

The car loses power without warning, the hotspot comes and goes, and the server (the Mac,
for now) may be asleep. So nothing is sent "live": every file goes through an OUTBOX on
the SSD, and a background job empties it whenever the server can be reached.

    recordings/ (written by the monitor)          data/portal/ (this module)
    ------------------------------------          --------------------------
    drive29_trip.json   <- the car went off       outbox.db    SQLite: one row per file,
    drive29_events.jsonl                                       pending / sent / gone
    drive29_signals.csv -> 1 speed a second ----> tracks/drive29_track.json  (~25 KB, not 10 MB)
    drive29_clips/*.mp4, *.json                   link.json    server address + token (chmod 600)

When is a drive sent? When its trip file exists (the monitor writes it 15 s after the car
is switched off, see trips.py) and nothing in the drive has changed for 2 minutes. If the
car is started again, the files change and are sent again (only those that changed).

How a file is sent (the server's side is portal/server, dms_portal/store.py):

    1. "start drive29_clips/0412.3_PHONE_USE_e7.mp4, 1 612 334 bytes, SHA-256 9f2c..."
       -> "done" (already there) or "send from byte N" (N > 0 after an interruption)
    2. pieces of 1 MB from byte N; the server writes each one to ITS disk before answering
    3. after the last piece the server checks the SHA-256 (a fingerprint of the whole file)

A power cut at any moment costs at most the piece that was on its way. The outbox is a
SQLite database in WAL mode with synchronous=FULL: a change is on the disk before the next
line runs, and a cut never leaves it half-written. Each file is identified by its name
and fingerprint, so sending it twice stores it once.

Order: trip summaries first (the app shows the trip at once), then alerts, speed tracks,
clip descriptions, and last the clips themselves, newest first. The job runs at the
lowest CPU and disk priority (nice 19, ionice idle): the alarms always come first.

    python -m dms.portal_upload --link        # once: the server address and the token
    python -m dms.portal_upload --check       # can the Pi reach the server? (PASS / FAIL)
    python -m dms.portal_upload --status      # what is waiting, what was sent
    python -m dms.portal_upload --once        # send everything now, then stop
    ./scripts/start_upload.sh                 # the background job (--run)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import json
import math
import os
import random
import sqlite3
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from dms import __version__
from dms.safe_files import write_safely

ROOT = Path("recordings")
STATE = Path("data/portal")
PIECE_BYTES = 1024 * 1024
SETTLE_S = 120.0  # a drive is "finished" when none of its files changed for this long
SCAN_EVERY_S = 30.0
TIMEOUT_S = 30.0
MAX_WAIT_S = 600.0  # longest pause between two tries of the same file
RANK = {"trip": 0, "events": 1, "track": 2, "clipinfo": 3, "clip": 4}


# ---- the link to the server ---------------------------------------------------------------
@dataclass
class Link:
    server: str  # e.g. http://Abduls-MacBook-Pro.local:8800
    token: str
    vehicle: str = ""  # the name the server gave the car (for messages only)


def load_link(state: Path = STATE) -> Link | None:
    try:
        data = json.loads((Path(state) / "link.json").read_text())
        return Link(str(data["server"]), str(data["token"]), str(data.get("vehicle", "")))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_link(link: Link, state: Path = STATE) -> Path:
    state = Path(state)
    state.mkdir(parents=True, exist_ok=True)
    os.chmod(state, 0o700)
    data = {"server": link.server, "token": link.token, "vehicle": link.vehicle}
    path = write_safely(state / "link.json", lambda f: json.dump(data, f, indent=1))
    os.chmod(path, 0o600)  # the token opens the vehicle's account: only this user reads it
    return path


PORTAL_PORT = 8800  # the port the portal server listens on (dms_portal.serve)


def clean_server(text: str) -> str:
    """The address as typed -> a full one. "172.20.10.3" -> "http://172.20.10.3:8800":
    without a port, plain http means the portal's own port 8800 (not the web's 80)."""
    text = text.strip().rstrip("/")
    if not text:
        raise ValueError("empty address")
    if "://" not in text:
        text = "http://" + text
    parts = urlsplit(text)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"not a web address: {text}")
    try:
        port = parts.port
    except ValueError as e:
        raise ValueError(f"bad port in {text}") from e
    if port is None and parts.scheme == "http":
        text = f"http://{parts.netloc}:{PORTAL_PORT}{parts.path}"
    return text


def explain(error: Exception, server: str) -> list[str]:
    """Plain-language hints for the usual reasons the Pi cannot reach the Mac."""
    text = str(error)
    host = urlsplit(server).hostname or ""
    if any(
        words in text
        for words in ("Name or service not known", "nodename nor servname", "name resolution")
    ):
        return [
            f"The Pi cannot find the name {host}.",
            "On a phone hotspot, names ending in .local usually do not work.",
            "Use the number the Mac's server window shows (The Pi reaches it at",
            "http://172.20.10.x:8800) and run --link again.",
        ]
    if "Connection refused" in text or "Could not connect" in text:
        return [
            f"{host} answered, but nothing listens on that port.",
            "Is the server running on the Mac? Did you type :8800?",
        ]
    if "timed out" in text or "No route to host" in text or "unreachable" in text.lower():
        return [
            f"No answer from {host}.",
            "Same Wi-Fi or hotspot as the Mac? Has the Mac's number changed (see the",
            "server window)? macOS firewall: allow incoming connections for Python.",
        ]
    return ["Is the server running on the Mac? Same Wi-Fi or hotspot? Try the Mac's number."]


# ---- the outbox -----------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


OUTBOX_SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    key TEXT PRIMARY KEY,  -- the name on the server: drive29_clips/0412.3_PHONE_USE_e7.mp4
    drive TEXT NOT NULL, kind TEXT NOT NULL, path TEXT NOT NULL,
    size INTEGER NOT NULL, mtime REAL NOT NULL, sha256 TEXT NOT NULL,
    state TEXT NOT NULL,        -- pending, sent, gone
    tries INTEGER NOT NULL DEFAULT 0, next_try REAL NOT NULL DEFAULT 0,
    last_error TEXT NOT NULL DEFAULT '', sent_at REAL, rank INTEGER NOT NULL, newest REAL NOT NULL
);
"""


class Outbox:
    """What must be sent. A row per file; survives power cuts (see the module's notes)."""

    def __init__(self, path: Path, max_wait_s: float = MAX_WAIT_S) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.max_wait_s = max_wait_s
        self.db = sqlite3.connect(str(path), isolation_level=None, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript(OUTBOX_SCHEMA)

    def close(self) -> None:
        self.db.close()

    def get(self, key: str) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM items WHERE key=?", (key,)).fetchone()

    def note(self, key: str, drive: str, kind: str, path: Path, newest: float) -> bool:
        """Look at one file. New, or changed since we saw it -> pending. True if it is new
        work. A file that only got a new date but has the same bytes stays as it was."""
        try:
            st = Path(path).stat()
        except FileNotFoundError:
            return False
        row = self.get(key)
        if (
            row
            and row["size"] == st.st_size
            and row["mtime"] == st.st_mtime
            and row["path"] == str(path)
        ):
            return False
        digest = sha256_file(path)
        if row and row["sha256"] == digest and row["state"] in ("sent", "pending"):
            self.db.execute(
                "UPDATE items SET size=?, mtime=?, path=? WHERE key=?",
                (st.st_size, st.st_mtime, str(path), key),
            )
            return False
        self.db.execute(
            "INSERT INTO items (key, drive, kind, path, size, mtime, sha256, state, tries,"
            " next_try, last_error, sent_at, rank, newest) VALUES (?, ?, ?, ?, ?, ?, ?,"
            " 'pending', 0, 0, '', NULL, ?, ?)"
            " ON CONFLICT(key) DO UPDATE SET drive=excluded.drive, kind=excluded.kind,"
            " path=excluded.path, size=excluded.size, mtime=excluded.mtime,"
            " sha256=excluded.sha256, state='pending', tries=0, next_try=0, last_error='',"
            " rank=excluded.rank, newest=excluded.newest",
            (key, drive, kind, str(path), st.st_size, st.st_mtime, digest, RANK[kind], newest),
        )
        return True

    def next_due(self, now: float) -> sqlite3.Row | None:
        return self.db.execute(
            "SELECT * FROM items WHERE state='pending' AND next_try<=? "
            "ORDER BY rank, CASE WHEN rank>=3 THEN -newest ELSE newest END, key LIMIT 1",
            (now,),
        ).fetchone()

    def soonest_try(self) -> float | None:
        row = self.db.execute("SELECT MIN(next_try) FROM items WHERE state='pending'").fetchone()
        return row[0]

    def mark(self, key: str, state: str, error: str = "") -> None:
        self.db.execute(
            "UPDATE items SET state=?, last_error=?, sent_at=?, next_try=0 WHERE key=?",
            (state, error, time.time() if state == "sent" else None, key),
        )

    def retry_later(self, key: str, error: str, now: float) -> float:
        row = self.get(key)
        tries = (row["tries"] if row else 0) + 1
        wait = min(self.max_wait_s, 5.0 * 2 ** min(tries, 10)) * random.uniform(0.5, 1.0)
        self.db.execute(
            "UPDATE items SET tries=?, next_try=?, last_error=? WHERE key=?",
            (tries, now + wait, error[:200], key),
        )
        return wait

    def forget_changed(self, key: str) -> None:
        """The file changed while it was being sent: look at it again on the next scan."""
        self.db.execute("UPDATE items SET mtime=-1 WHERE key=?", (key,))

    def counts(self) -> dict[str, tuple[int, int]]:
        rows = self.db.execute(
            "SELECT state, COUNT(*), COALESCE(SUM(size), 0) FROM items GROUP BY state"
        ).fetchall()
        return {r[0]: (r[1], r[2]) for r in rows}

    def drives(self) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT drive, SUM(state='sent') AS sent, SUM(state='pending') AS pending, "
            "SUM(state='gone') AS gone, "
            "SUM(CASE WHEN state='pending' THEN size ELSE 0 END) AS left "
            "FROM items GROUP BY drive ORDER BY MAX(newest) DESC"
        ).fetchall()

    def last_error(self) -> str:
        row = self.db.execute(
            "SELECT key, last_error FROM items WHERE state='pending' AND "
            "last_error<>'' ORDER BY next_try DESC LIMIT 1"
        ).fetchone()
        return f"{row[0]}: {row[1]}" if row else ""


# ---- finding finished drives ----------------------------------------------------------------
def drive_files(root: Path, drive: str) -> dict[str, Path]:
    return {
        "trip": root / f"{drive}_trip.json",
        "events": root / f"{drive}_events.jsonl",
        "signals": root / f"{drive}_signals.csv",
        "clips": root / f"{drive}_clips",
    }


def newest_change(files: dict[str, Path]) -> tuple[float, bool]:
    """(the newest modification time among the trip, the alerts and the clips; True if a
    clip is still being written - a .tmp file)."""
    newest, busy = 0.0, False
    for key in ("trip", "events"):
        try:
            newest = max(newest, files[key].stat().st_mtime)
        except FileNotFoundError:
            pass
    if files["clips"].is_dir():
        for p in files["clips"].iterdir():
            if p.name.endswith(".tmp"):
                busy = True
            try:
                newest = max(newest, p.stat().st_mtime)
            except FileNotFoundError:
                pass
    return newest, busy


def finished_drives(root: Path, now: float, settle_s: float) -> list[tuple[str, float]]:
    """[(drive, newest change)] of every drive that has a trip file and has been still for
    settle_s seconds, newest first."""
    result = []
    for trip in Path(root).glob("*_trip.json"):
        drive = trip.name[: -len("_trip.json")]
        newest, busy = newest_change(drive_files(Path(root), drive))
        if not busy and now - newest >= settle_s:
            result.append((drive, newest))
    return sorted(result, key=lambda x: -x[1])


def make_track(signals: Path, drive: str, start_time: str | None) -> dict[str, Any]:
    """One speed a second from the signals CSV (10 MB) -> a small file (~25 KB) for the app's
    speed chart. A second without a speed reading (OBD lost) is null."""
    per_second: dict[int, float | None] = {}
    with Path(signals).open(newline="") as file:
        for row in csv.DictReader(file):
            try:
                t = float(row["t"])
            except (KeyError, TypeError, ValueError):
                continue
            text = (row.get("speed_kmh") or "").strip()
            try:
                v = float(text) if text else None
            except ValueError:
                v = None
            if v is not None and not math.isfinite(v):
                v = None
            second = int(t)
            if v is not None or second not in per_second:
                per_second[second] = v
    last = max(per_second) if per_second else -1
    kmh = [None if per_second.get(s) is None else round(per_second[s], 1) for s in range(last + 1)]
    return {
        "drive": drive,
        "start_time": start_time,
        "every_s": 1,
        "kmh": kmh,
        "made_by": f"dms {__version__}",
    }


def scan(
    root: Path,
    outbox: Outbox,
    state: Path,
    now: float,
    settle_s: float = SETTLE_S,
    log: Callable[[str], None] = print,
) -> int:
    """Put every finished drive's new or changed files into the outbox. Returns how many."""
    root, added = Path(root), 0
    for drive, newest in finished_drives(root, now, settle_s):
        files = drive_files(root, drive)
        trip_new = outbox.note(f"{drive}_trip.json", drive, "trip", files["trip"], newest)
        added += trip_new
        if files["events"].exists() and (trip_new or outbox.get(f"{drive}_events.jsonl") is None):
            added += outbox.note(f"{drive}_events.jsonl", drive, "events", files["events"], newest)
        track_key = f"{drive}_track.json"
        if files["signals"].exists() and (trip_new or outbox.get(track_key) is None):
            try:
                start_time = json.loads(files["trip"].read_text()).get("start_time")
            except (OSError, ValueError, AttributeError):
                start_time = None
            try:
                track = make_track(files["signals"], drive, start_time)
                path = write_safely(
                    Path(state) / "tracks" / track_key,
                    lambda f, t=track: json.dump(t, f, separators=(",", ":")),
                )
                added += outbox.note(track_key, drive, "track", path, newest)
            except (OSError, csv.Error) as e:
                log(f"{drive}: no speed track ({e})")
        if files["clips"].is_dir():
            for p in sorted(files["clips"].iterdir()):
                if p.suffix not in (".mp4", ".avi", ".json"):
                    continue
                if p.suffix == ".avi" and p.with_suffix(".mp4").exists():
                    continue  # the phone plays the .mp4; the .avi is about to be deleted
                kind = "clipinfo" if p.suffix == ".json" else "clip"
                added += outbox.note(f"{files['clips'].name}/{p.name}", drive, kind, p, newest)
    return added


# ---- talking to the server ------------------------------------------------------------------
class ServerError(Exception):
    """The server refused or answered strangely for this file: try the file again later."""


class Unreachable(ServerError):
    """The server cannot be reached at all (away from home, Mac asleep): the whole job
    pauses; no file is blamed, so the order (trips first) stays."""


class AuthError(Exception):
    """The server does not know our token: nothing will work until --link is run again."""


class Client:
    """A small HTTP client (Python's own http.client: nothing to install on the Pi)."""

    def __init__(self, link: Link, timeout: float = TIMEOUT_S) -> None:
        parts = urlsplit(link.server)
        self.https = parts.scheme == "https"
        self.host = parts.hostname or ""
        self.port = parts.port or (443 if self.https else 80)
        self.base = parts.path.rstrip("/")
        self.token = link.token
        self.timeout = timeout
        self.conn: http.client.HTTPConnection | None = None

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        h = {"Authorization": f"Bearer {self.token}", "User-Agent": f"dms/{__version__}"}
        h.update(headers or {})
        for attempt in (1, 2):  # a kept-alive connection the server closed: one fresh try
            if self.conn is None:
                cls = http.client.HTTPSConnection if self.https else http.client.HTTPConnection
                self.conn = cls(self.host, self.port, timeout=self.timeout)
            try:
                self.conn.request(method, self.base + path, body=body, headers=h)
                response = self.conn.getresponse()
                raw = response.read()
            except (OSError, http.client.HTTPException) as e:
                self.close()
                if attempt == 2:
                    raise Unreachable(f"cannot reach {self.host}:{self.port} ({e})") from e
                continue
            try:
                data = json.loads(raw) if raw else {}
            except ValueError:
                data = {"error": raw[:120].decode("utf-8", "replace")}
            if response.status == 401:
                raise AuthError("the server does not know this car's token: run --link again")
            return response.status, data if isinstance(data, dict) else {}
        raise Unreachable("unreachable")  # not reached

    def json(self, method: str, path: str, data: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return self.request(
            method, path, json.dumps(data).encode(), {"Content-Type": "application/json"}
        )


class FileChanged(Exception):
    """The file changed while it was being sent (the car was started again)."""


def send_file(client: Client, item: sqlite3.Row, piece_bytes: int = PIECE_BYTES) -> str:
    """Send one outbox file. Returns "sent" or "gone"; raises ServerError, AuthError,
    FileChanged. Safe to stop at any moment: the next call resumes where the server is."""
    path = Path(item["path"])
    try:
        st = path.stat()
    except FileNotFoundError:
        return "gone"  # e.g. an old clip deleted by the disk limit before it was sent
    if st.st_size != item["size"] or st.st_mtime != item["mtime"]:
        raise FileChanged(item["key"])
    status, answer = client.json(
        "POST",
        "/api/v1/uploads",
        {
            "key": item["key"],
            "kind": item["kind"],
            "drive": item["drive"],
            "size": item["size"],
            "sha256": item["sha256"],
        },
    )
    if status != 200:
        raise ServerError(f"start {item['key']}: {status} {answer.get('error', '')}")
    if answer.get("done"):
        return "sent"
    upload_id, offset = str(answer["id"]), int(answer["offset"])
    restarts = 0
    with path.open("rb") as file:
        while True:
            file.seek(offset)
            data = file.read(piece_bytes)
            if not data:
                raise ServerError(f"{item['key']}: server wants byte {offset} of {item['size']}")
            status, answer = client.request(
                "PATCH",
                f"/api/v1/uploads/{upload_id}",
                data,
                {"Upload-Offset": str(offset), "Content-Type": "application/offset+octet-stream"},
            )
            if status == 200 and answer.get("done"):
                return "sent"
            if status == 200:
                offset = int(answer["offset"])
            elif status in (409, 422) and "offset" in answer:
                offset = int(answer["offset"])  # 409: start where the server is; 422: from 0
                if status == 422:
                    restarts += 1
                    if os.stat(path).st_mtime != item["mtime"]:
                        raise FileChanged(item["key"])
                    if restarts > 2:
                        raise ServerError(f"{item['key']}: fingerprint differs again and again")
            elif status == 404:
                raise ServerError(f"{item['key']}: the server forgot the upload, starting again")
            else:
                raise ServerError(f"{item['key']}: {status} {answer.get('error', '')}")


def size_text(n: float) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{n / 1e3:.1f} KB"


def stamp() -> str:
    return datetime.now().strftime("%H:%M:%S")


def send_due(
    outbox: Outbox,
    client: Client,
    log: Callable[[str], None],
    stop_after_s: float | None = None,
    piece_bytes: int = PIECE_BYTES,
) -> tuple[int, bool]:
    """Send every file that is due. Returns (files sent, True if the server was unreachable)."""
    sent, started = 0, time.monotonic()
    while stop_after_s is None or time.monotonic() - started < stop_after_s:
        item = outbox.next_due(time.time())
        if item is None:
            return sent, False
        try:
            result = send_file(client, item, piece_bytes)
        except FileChanged:
            outbox.forget_changed(item["key"])
            outbox.retry_later(item["key"], "changed while sending", time.time())
            continue
        except Unreachable:
            return sent, True
        except ServerError as e:
            wait = outbox.retry_later(item["key"], str(e), time.time())
            log(f"{stamp()} problem, trying {item['key']} again in {wait:.0f} s: {e}")
            continue
        outbox.mark(item["key"], result)
        if result == "sent":
            sent += 1
            log(f"{stamp()} sent {item['key']} ({size_text(item['size'])})")
        else:
            log(f"{stamp()} gone before it was sent: {item['key']}")
    return sent, False


def lowest_priority() -> None:
    """nice 19 (CPU) and, where Linux allows, the idle disk class: the monitor first."""
    try:
        os.nice(19)
    except OSError:
        pass
    try:  # ioprio_set(IOPRIO_WHO_PROCESS, 0, IOPRIO_CLASS_IDLE << 13); 251 = aarch64 + x86_64
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        number = {"aarch64": 30, "x86_64": 251}.get(os.uname().machine)
        if number is not None:
            libc.syscall(number, 1, 0, 3 << 13)
    except (OSError, AttributeError):
        pass


# ---- the commands ---------------------------------------------------------------------------
def do_link(state: Path, ask: Callable[[str], str] = input) -> int:
    print("Link this car to the portal. On the Mac, the server shows its address, and")
    print('python -m dms_portal.admin add-vehicle "Abdul\'s car" printed the token.')
    try:
        server = clean_server(ask("Server address (shown by the server, e.g. 172.20.10.3:8800): "))
    except ValueError as e:
        print(f"FAIL: {e}")
        return 1
    token = ask("Token: ").strip()
    if not token:
        print("FAIL: no token")
        return 1
    client = Client(Link(server, token), timeout=10)
    try:
        status, answer = client.request("GET", "/api/v1/vehicle")
    except AuthError:
        print("FAIL: the server does not know this token - copy it again")
        return 1
    except ServerError as e:
        print(f"FAIL: {e}")
        for line in explain(e, server):
            print(f"      {line}")
        return 1
    finally:
        client.close()
    if status != 200:
        print(f"FAIL: unexpected answer {status} {answer}")
        return 1
    path = save_link(Link(server, token, str(answer.get("name", ""))), state)
    print(f'PASS: linked to {server} as "{answer.get("name", "")}" ({path})')
    return 0


def do_check(state: Path) -> int:
    link = load_link(state)
    if link is None:
        print("FAIL: not linked yet - run: python -m dms.portal_upload --link")
        return 1
    client = Client(link, timeout=10)
    try:
        status, answer = client.request("GET", "/api/v1/vehicle")
    except AuthError as e:
        print(f"FAIL: {e}")
        return 1
    except ServerError as e:
        print(f"FAIL: {e}")
        for line in explain(e, link.server):
            print(f"      {line}")
        return 1
    finally:
        client.close()
    if status != 200:
        print(f"FAIL: {status} {answer}")
        return 1
    print(f'PASS: {link.server} knows this car as "{answer.get("name")}"')
    return 0


def do_status(state: Path) -> int:
    link = load_link(state)
    print(f"Server : {link.server if link else 'not linked (run --link)'}")
    outbox_path = Path(state) / "outbox.db"
    if not outbox_path.exists():
        print("Outbox : empty (nothing scanned yet)")
        return 0
    outbox = Outbox(outbox_path)
    try:
        counts = outbox.counts()
        for name in ("pending", "sent", "gone"):
            n, total = counts.get(name, (0, 0))
            print(f"{name.capitalize():7}: {n} files, {size_text(total)}")
        for row in outbox.drives()[:10]:
            left = f", {size_text(row['left'])} to send" if row["pending"] else ""
            gone = f", {row['gone']} gone" if row["gone"] else ""
            print(f"  {row['drive']:10} {row['sent']} sent, {row['pending']} waiting{left}{gone}")
        error = outbox.last_error()
        if error:
            print(f"Last problem: {error}")
    finally:
        outbox.close()
    return 0


def do_run(
    root: Path,
    state: Path,
    once: bool,
    settle_s: float,
    scan_every_s: float,
    log: Callable[[str], None] = print,
    piece_bytes: int = PIECE_BYTES,
    max_wait_s: float = MAX_WAIT_S,
) -> int:
    link = load_link(state)
    if link is None:
        log("Not linked yet - run: python -m dms.portal_upload --link")
        return 1
    lowest_priority()
    outbox = Outbox(Path(state) / "outbox.db", max_wait_s)
    client = Client(link)
    log(f"{stamp()} portal upload {__version__}: {root} -> {link.server}")
    away = 0  # how many times in a row the server could not be reached
    try:
        while True:
            added = scan(root, outbox, state, time.time(), settle_s, log)
            if added:
                log(f"{stamp()} {added} new file(s) to send")
            try:
                sent, unreachable = send_due(outbox, client, log, None, piece_bytes)
            except AuthError as e:
                log(f"{stamp()} STOPPED: {e}")
                return 1
            if once:
                left = outbox.counts().get("pending", (0, 0))[0]
                if unreachable:
                    log(f"{stamp()} cannot reach {link.server}: is the server running?")
                log(f"{stamp()} done: {sent} sent, {left} still waiting")
                return 0 if left == 0 else 2
            if unreachable:
                away += 1
                wait = min(max_wait_s, 5.0 * 2 ** min(away - 1, 10)) * random.uniform(0.5, 1.0)
                if away == 1 or away % 10 == 0:  # say it once, then now and then
                    log(
                        f"{stamp()} waiting: cannot reach {link.server} (tries every "
                        f"{min(max_wait_s, 5.0 * 2 ** min(away - 1, 10)):.0f} s at most)"
                    )
                time.sleep(max(1.0, wait))
                continue
            if away:
                log(f"{stamp()} the server is back: {sent} file(s) sent")
                away = 0
            soonest = outbox.soonest_try()
            wait = scan_every_s
            if soonest is not None:
                wait = min(wait, max(1.0, soonest - time.time()))
            time.sleep(wait)
    except KeyboardInterrupt:
        log(f"{stamp()} stopped")
        return 0
    finally:
        client.close()
        outbox.close()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m dms.portal_upload",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--link", action="store_true", help="once: server address + token")
    g.add_argument("--check", action="store_true", help="can the Pi reach the server?")
    g.add_argument("--status", action="store_true", help="what waits, what was sent")
    g.add_argument("--once", action="store_true", help="send everything now, then stop")
    g.add_argument("--run", action="store_true", help="keep sending (the background job)")
    p.add_argument("--root", type=Path, default=ROOT, help="the recordings folder")
    p.add_argument("--state", type=Path, default=STATE, help=argparse.SUPPRESS)
    p.add_argument("--settle", type=float, default=SETTLE_S, help=argparse.SUPPRESS)
    p.add_argument("--scan-every", type=float, default=SCAN_EVERY_S, help=argparse.SUPPRESS)
    p.add_argument("--piece-kb", type=int, default=PIECE_BYTES // 1024, help=argparse.SUPPRESS)
    p.add_argument("--max-wait", type=float, default=MAX_WAIT_S, help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.link:
        return do_link(args.state)
    if args.check:
        return do_check(args.state)
    if args.status:
        return do_status(args.state)
    return do_run(
        args.root,
        args.state,
        args.once,
        args.settle,
        args.scan_every,
        print,
        max(16, args.piece_kb) * 1024,
        args.max_wait,
    )


if __name__ == "__main__":
    sys.exit(main())
