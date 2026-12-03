"""Live while driving (0.9.6): the car's speed and driver, for the phone app's driving mode.

    ./scripts/start_upload.sh       # starts this too (python -m dms.portal_live)

Every drive already serves a live page on the Pi (--preview, port 8080), and its
/status.json holds the numbers the page draws. Every 2 s this program reads them -
numbers only, never the picture - and

    1. sends a heartbeat to the portal:  POST /api/v1/live  {"kmh": 41, "moving": true,
       "drive": "drive32", "driver": "Abdul", "driver_id": "d1", "started": "...", ...}
       -> the app of the person driving switches to its driving screen;
    2. answers the phone directly on port 8801 (GET /live, the same numbers): in the car the
       Mac is out of reach, but the phone IS the hotspot, so it can ask the Pi itself.

When no drive runs (no status.json), nothing is sent. The monitor is not changed and does
not know this program exists: if this program stops, every alarm works as before.
Reading status.json keeps the preview "watched", which costs the monitor a small dict per
frame it shows (at most 8 a second) - no picture is drawn unless a browser shows it.
"""

from __future__ import annotations

import argparse
import json
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from dms.portal_upload import STATE, AuthError, Client, ServerError, load_link

STATUS_URL = "http://127.0.0.1:8080/status.json"  # the monitor's preview (preview.py)
LIVE_PORT = 8801
READ_EVERY_S = 2.0
SEND_EVERY_S = 4.0  # the server forgets a car after 20 s (dms_portal/live.py)
QUIET_S = 30.0  # the portal cannot be reached: try again after this long
DRIVERS = Path("data/drivers/drivers.json")
NOT_A_NAME = {"looking...", "Unknown driver", "Not sure", ""}
SPEED = re.compile(r"(\d+(?:\.\d+)?)\s*km/h")


# ---- what the monitor shows -> the heartbeat ------------------------------------------------
def driver_ids(path: Path = DRIVERS) -> dict[str, str]:
    """Name -> profile id ("Abdul" -> "d1") from the enrolled drivers (names only)."""
    try:
        data = json.loads(Path(path).read_text())
        return {str(d["name"]): str(d["id"]) for d in data.get("drivers", [])}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def running_drive(proc: Path = Path("/proc")) -> str:
    """The running monitor's drive name, from its --prefix recordings/drive32."""
    for cmdline in proc.glob("[0-9]*/cmdline"):
        try:
            args = cmdline.read_bytes().split(b"\0")
        except OSError:
            continue
        words = [a.decode(errors="replace") for a in args if a]
        if "dms.driver_monitor" in words and "--prefix" in words:
            i = words.index("--prefix")
            if i + 1 < len(words):
                return Path(words[i + 1]).name
    return ""


def heartbeat(
    status: dict[str, Any],
    names: dict[str, str],
    drive: str,
    lan: str,
    now: datetime,
) -> dict[str, Any]:
    """The monitor's status.json -> the few numbers the app needs."""
    match = SPEED.search(str(status.get("speed", "")))
    kmh = float(match.group(1)) if match else None
    moving = str(status.get("motion", "")).startswith("moving")
    driver = str(status.get("driver", ""))
    driver = "" if driver in NOT_A_NAME else driver
    beat: dict[str, Any] = {
        "kmh": kmh,
        "moving": moving,
        "drive": drive,
        "driver": driver,
        "driver_id": names.get(driver, ""),
        "state": "watching" if status.get("face") else "looking for the driver",
        "lan": lan,
    }
    t = status.get("t")
    if isinstance(t, (int, float)):
        beat["started"] = (
            (now - timedelta(seconds=float(t))).astimezone().isoformat(timespec="seconds")
        )
    return beat


def read_status(url: str = STATUS_URL, timeout: float = 1.5) -> dict[str, Any] | None:
    """The monitor's numbers, or None when no drive runs."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            data = json.loads(r.read())
    except (OSError, ValueError, urllib.error.URLError):
        return None
    if not isinstance(data, dict) or data.get("mode") != "drive":
        return None  # calibrate's preview, or something else on the port
    return data


def lan_address() -> str:
    """The Pi's address on the hotspot (asks the system which address it would use; sends
    nothing - the same trick as preview.py)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))
            return probe.getsockname()[0]
    except OSError:
        return ""


# ---- the phone asks the car directly: port 8801 ---------------------------------------------
class Latest:
    """The newest heartbeat, shared between the loop and the web server."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._beat: dict[str, Any] | None = None
        self._at = 0.0
        self.vehicle_id = ""
        self.name = ""

    def set(self, beat: dict[str, Any] | None) -> None:
        with self._lock:
            self._beat, self._at = beat, time.monotonic()

    def get(self) -> dict[str, Any] | None:
        with self._lock:
            if self._beat is None or time.monotonic() - self._at > 3 * READ_EVERY_S + 2:
                return None
            beat = dict(self._beat)
        beat.update(vehicle_id=self.vehicle_id, name=self.name or "the car", age_s=0, you=True)
        return beat


class LiveHandler(BaseHTTPRequestHandler):
    server_version = "DMSLive/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    def do_GET(self) -> None:  # noqa: N802
        latest: Latest = self.server.latest  # type: ignore[attr-defined]
        beat = latest.get() if self.path.split("?")[0] == "/live" else None
        if self.path.split("?")[0] != "/live":
            code, body = 404, {"error": "only /live here"}
        elif beat is None:
            code, body = 503, {"error": "no drive is running"}
        else:
            code, body = 200, beat
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")  # the app's web version
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)


def serve(latest: Latest, port: int = LIVE_PORT, host: str = "0.0.0.0") -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), LiveHandler)
    httpd.daemon_threads = True
    httpd.latest = latest  # type: ignore[attr-defined]
    threading.Thread(target=httpd.serve_forever, name="dms-live-http", daemon=True).start()
    return httpd


# ---- the loop ------------------------------------------------------------------------------
def run(
    state: Path = STATE,
    status_url: str = STATUS_URL,
    port: int = LIVE_PORT,
    drivers: Path = DRIVERS,
    rounds: int | None = None,
    read_every_s: float = READ_EVERY_S,
    client_factory: Callable = lambda link: Client(link, timeout=5),
    out: Callable[[str], None] = print,
    find_drive: Callable[[], str] = running_drive,
) -> int:
    link = load_link(state)
    if link is None:
        out("Not linked to a portal yet: only the phone in the car gets the live numbers.")
    latest = Latest()
    latest.name = link.vehicle if link else ""
    httpd = serve(latest, port)
    out(f"Live: reading {status_url}, answering the phone on port {httpd.server_address[1]}")
    client = client_factory(link) if link else None
    last_sent = 0.0
    quiet_until = 0.0
    was = ""  # what was last written to the log, so a state is logged once, not every 2 s
    n = 0
    try:
        while rounds is None or n < rounds:
            n += 1
            status = read_status(status_url)
            if status is None:
                latest.set(None)
                if was != "off":
                    out(f"{stamp()} no drive running")
                    was = "off"
            else:
                beat = heartbeat(
                    status, driver_ids(drivers), find_drive(), lan_address(), datetime.now()
                )
                latest.set(beat)
                if was != "on":
                    who = beat["driver"] or "?"
                    out(f"{stamp()} drive {beat['drive'] or '?'} running, driver {who}")
                    was = "on"
                now = time.monotonic()
                if client is not None and now - last_sent >= SEND_EVERY_S and now >= quiet_until:
                    last_sent = now
                    try:
                        code, answer = client.json("POST", "/api/v1/live", beat)
                        if code == 200 and not latest.vehicle_id:
                            code2, me = client.request("GET", "/api/v1/vehicle")
                            latest.vehicle_id = str(me.get("id", "")) if code2 == 200 else ""
                    except AuthError as error:
                        out(f"{stamp()} {error}")
                        client = None
                    except ServerError:
                        quiet_until = now + QUIET_S  # away from the Mac: the phone asks us
            time.sleep(read_every_s)
    finally:
        httpd.shutdown()
        if client is not None:
            client.close()
    return 0


def stamp() -> str:
    return datetime.now().strftime("%H:%M:%S")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m dms.portal_live",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--port", type=int, default=LIVE_PORT, help="for the phone in the car (8801)")
    p.add_argument("--status-url", default=STATUS_URL, help=argparse.SUPPRESS)
    p.add_argument("--state", type=Path, default=STATE, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    try:
        return run(args.state, args.status_url, args.port)
    except KeyboardInterrupt:
        return 0
    except OSError as error:  # e.g. the port is taken: another portal_live runs
        print(f"FAIL: {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
