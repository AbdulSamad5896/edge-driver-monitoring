"""0.9.6: pairing by a spoken code (portal_pair) and the live link (portal_live).

The end-to-end tests run the real portal server (portal/server) on this computer, like
test_portal_upload.py; on the Pi, without starlette, they are skipped.
"""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from dms import portal_live as pl
from dms import portal_pair as pp
from dms import portal_upload as pu

PROJECT = Path(__file__).resolve().parents[1]


# ---- the spoken code --------------------------------------------------------------------------
def test_the_code_is_said_in_words_twice():
    assert pp.code_words("481902") == "four, eight, one, nine, zero, two"
    sentence = pp.code_sentence("481902")
    assert sentence.count("four, eight, one, nine, zero, two") == 2
    assert pp.code_on_screen("481902") == "481 902"


def test_no_voice_means_a_silent_speaker():
    say, line = pp.make_speaker("none", "auto")
    say("hello")  # does nothing, raises nothing
    assert line == "voice off"


def test_an_already_linked_car_is_not_paired_by_mistake(tmp_path, capsys):
    pu.save_link(pu.Link("http://172.20.10.3:8800", "tok", "Abdul's car"), tmp_path)
    assert pp.main(["172.20.10.3", "--state", str(tmp_path), "--voice", "none"]) == 1
    out = capsys.readouterr().out
    assert "already linked" in out and "--again" in out
    assert pu.load_link(tmp_path).token == "tok"  # untouched


# ---- the real server --------------------------------------------------------------------------
@pytest.fixture
def portal(tmp_path):
    pytest.importorskip("starlette")
    uvicorn = pytest.importorskip("uvicorn")
    sys.path.insert(0, str(PROJECT / "portal" / "server" / "src"))
    try:
        from dms_portal.app import create_app
        from dms_portal.portal import Portal
        from dms_portal.store import Store
    finally:
        sys.path.pop(0)
    store = Store(tmp_path / "srv")
    car, token = store.add_vehicle("Abdul's car")
    portal = Portal(store, rounds=1000)
    owner = portal.add_user("abdul@example.com", "Abdul", "owner", "secret-pass-1")
    app = create_app(store, portal)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    yield {
        "url": f"http://127.0.0.1:{port}",
        "store": store,
        "app": app,
        "token": token,
        "owner": {"id": owner, "role": "owner"},
        "pairing": app.state.pairing,
    }
    srv.should_exit = True
    thread.join(5)
    store.close()


def test_a_car_pairs_by_the_code_it_says(portal, tmp_path):
    said: list[str] = []
    out: list[str] = []
    pairing = portal["pairing"]

    def owner_types_the_code(seconds):  # the phone app, while the Pi waits
        if len(said) == 1 and "again" not in "".join(out):
            pairing.say_again(portal["owner"])  # "Ask the car to say it again"
        elif len(said) == 2:
            code = said[-1].split("is ")[1].split(".")[0]
            digits = "".join(str(pp.WORDS.index(w)) for w in code.split(", "))
            pairing.claim(portal["owner"], digits, "Test van")
        time.sleep(0.01)

    state = tmp_path / "state"
    result = pp.pair(portal["url"], state, said.append, sleep=owner_types_the_code, out=out.append)
    assert result == 0
    assert len(said) == 3  # the code, the code again, "Paired as Test van"
    assert said[0] == said[1] and said[2].startswith("Paired as Test van")
    link = pu.load_link(state)
    assert link.vehicle == "Test van" and link.server == portal["url"]
    assert (state / "link.json").stat().st_mode & 0o777 == 0o600
    client = pu.Client(link)
    assert client.request("GET", "/api/v1/vehicle") == (200, {"id": "v2", "name": "Test van"})
    client.close()


def test_an_expired_code_is_replaced(portal, tmp_path):
    said: list[str] = []
    pairing = portal["pairing"]
    real_start = pairing.start

    def start_long_ago(now=None):  # the first code was made 11 minutes ago
        return real_start(now=time.time() - 660 if not said else None)

    pairing.start = start_long_ago

    def wait(seconds):
        if len(said) == 2:  # the second (new) code: type it
            code = said[-1].split("is ")[1].split(".")[0]
            pairing.claim(
                portal["owner"], "".join(str(pp.WORDS.index(w)) for w in code.split(", ")), "Van"
            )

    out: list[str] = []
    assert pp.pair(portal["url"], tmp_path, said.append, sleep=wait, out=out.append) == 0
    assert said[0] != said[1]  # a new code was said
    assert any("ran out" in line for line in out)


def test_no_portal_keeps_trying_then_gives_up(tmp_path):
    out: list[str] = []
    clock = iter(range(0, 10_000, 60)).__next__  # every look is a minute later
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]  # nothing listens here
    result = pp.pair(
        f"http://127.0.0.1:{port}",
        tmp_path,
        sleep=lambda s: None,
        clock=clock,
        give_up_s=300,
        out=out.append,
    )
    assert result == 1
    assert any("Cannot reach the portal" in line for line in out)
    assert any("Nobody typed the code" in line for line in out)
    assert not (tmp_path / "link.json").exists()


# ---- the live link ---------------------------------------------------------------------------
STATUS = {
    "mode": "drive",
    "t": 754.2,
    "face": True,
    "speed": "47 km/h",
    "motion": "moving 47 km/h",
    "driver": "Abdul",
    "conditions": [],
    "viewers": 0,
}


def test_the_heartbeat_from_the_monitors_numbers():
    now = datetime(2026, 11, 18, 21, 30, 0).astimezone()
    beat = pl.heartbeat(STATUS, {"Abdul": "d1"}, "drive32", "172.20.10.5", now)
    assert beat["kmh"] == 47.0 and beat["moving"] is True
    assert beat["driver"] == "Abdul" and beat["driver_id"] == "d1"
    assert (
        beat["drive"] == "drive32" and beat["state"] == "watching" and beat["lan"] == "172.20.10.5"
    )
    assert beat["started"].startswith("2026-11-18T21:17:25")  # 754.2 s before now
    parked = pl.heartbeat(
        {**STATUS, "speed": "car off", "motion": "car off", "driver": "looking...", "face": False},
        {},
        "drive32",
        "",
        now,
    )
    assert parked["kmh"] is None and parked["moving"] is False
    assert parked["driver"] == "" and parked["state"] == "looking for the driver"
    held = pl.heartbeat(
        {**STATUS, "motion": "parked 3 km/h (held)", "speed": "3 km/h"}, {}, "", "", now
    )
    assert held["moving"] is False and held["kmh"] == 3.0


def test_driver_names_come_from_the_enrolled_drivers(tmp_path):
    path = tmp_path / "drivers.json"
    path.write_text(
        json.dumps({"drivers": [{"id": "d1", "name": "Abdul"}, {"id": "d2", "name": "Sam"}]})
    )
    assert pl.driver_ids(path) == {"Abdul": "d1", "Sam": "d2"}
    assert pl.driver_ids(tmp_path / "missing.json") == {}


def test_the_running_drive_is_found_from_the_monitors_command(tmp_path):
    proc = tmp_path / "proc"
    (proc / "123").mkdir(parents=True)
    (proc / "123" / "cmdline").write_bytes(
        b"python\0-u\0-m\0dms.driver_monitor\0--vehicle\0obd-usb\0--prefix\0recordings/drive32\0"
    )
    (proc / "77").mkdir()
    (proc / "77" / "cmdline").write_bytes(b"bash\0")
    assert pl.running_drive(proc) == "drive32"
    assert pl.running_drive(tmp_path / "none") == ""


class FakeMonitor:
    """The monitor's preview: /status.json, or nothing (no drive)."""

    def __init__(self):
        self.status: dict | None = dict(STATUS)
        monitor = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if monitor.status is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                raw = json.dumps(monitor.status).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(raw)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/status.json"

    def close(self):
        self.httpd.shutdown()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_the_live_link_feeds_the_portal_and_the_phone(portal, tmp_path):
    state = tmp_path / "state"
    pu.save_link(pu.Link(portal["url"], portal["token"], "Abdul's car"), state)
    drivers = tmp_path / "drivers.json"
    drivers.write_text(json.dumps({"drivers": [{"id": "d1", "name": "Abdul"}]}))
    monitor = FakeMonitor()
    port = free_port()
    log: list[str] = []
    done = threading.Event()

    def job():
        pl.run(
            state,
            monitor.url,
            port,
            drivers,
            rounds=12,
            read_every_s=0.25,
            out=log.append,
            find_drive=lambda: "drive32",
        )
        done.set()

    threading.Thread(target=job, daemon=True).start()
    time.sleep(1.2)
    # the portal knows the car is driving
    cars = portal["app"].state.live.visible(None)
    assert len(cars) == 1 and cars[0]["kmh"] == 47.0 and cars[0]["driver_id"] == "d1"
    assert cars[0]["drive"] == "drive32" and cars[0]["vehicle_id"] == "v1"
    # the phone in the car asks the Pi itself
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/live", timeout=2) as r:
        assert r.headers["Access-Control-Allow-Origin"] == "*"
        beat = json.loads(r.read())
    assert beat["kmh"] == 47.0 and beat["name"] == "Abdul's car" and beat["you"] is True
    assert beat["vehicle_id"] == "v1"
    # the drive ends: the phone hears "no drive"
    monitor.status = None
    time.sleep(0.8)
    with pytest.raises(urllib.error.HTTPError) as no_drive:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/live", timeout=2)
    assert no_drive.value.code == 503
    assert done.wait(10)
    assert log.count("no drive running") <= 1 and any("drive drive32 running" in x for x in log)
    monitor.close()


def test_without_the_portal_the_phone_still_gets_the_numbers(tmp_path):
    state = tmp_path / "state"
    pu.save_link(pu.Link(f"http://127.0.0.1:{free_port()}", "tok", "Abdul's car"), state)
    monitor = FakeMonitor()
    port = free_port()
    threading.Thread(
        target=pl.run,
        kwargs=dict(
            state=state,
            status_url=monitor.url,
            port=port,
            drivers=tmp_path / "x.json",
            rounds=8,
            read_every_s=0.25,
            out=lambda m: None,
            find_drive=lambda: "drive9",
        ),
        daemon=True,
    ).start()
    time.sleep(0.8)
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/live", timeout=2) as r:
        beat = json.loads(r.read())
    assert beat["drive"] == "drive9" and beat["kmh"] == 47.0
    monitor.close()


def test_the_monitor_knows_nothing_of_the_new_programs():
    """New features, existing alarms untouched."""
    text = (PROJECT / "src" / "dms" / "driver_monitor.py").read_text()
    assert "portal_live" not in text and "portal_pair" not in text


def test_the_start_script_also_starts_the_live_link():
    text = (PROJECT / "scripts" / "start_upload.sh").read_text()
    assert "nice -n 19 python -u -m dms.portal_live" in text
    assert all(len(line) <= 100 for line in text.splitlines())
