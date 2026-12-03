"""Tests for 0.9.2: the portal upload (dms/portal_upload.py).

The end-to-end tests start the real portal server (portal/server) in a thread; they are
skipped where its libraries (starlette, uvicorn) are not installed - e.g. on the Pi.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import stat
import sys
import threading
import time
from pathlib import Path

import pytest

from dms import portal_upload as pu

PROJECT = Path(__file__).resolve().parents[1]
OLD = time.time() - 3600


def _old(*paths: Path) -> None:
    for p in paths:
        os.utime(p, (OLD, OLD))


def make_drive(
    root: Path,
    name: str = "drive29",
    clips: int = 2,
    clip_bytes: int = 300_000,
    avi_too: bool = False,
) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    trip = root / f"{name}_trip.json"
    trip.write_text(json.dumps({"drive": name, "start_time": "2026-11-18T08:00:00-05:00"}))
    events = root / f"{name}_events.jsonl"
    events.write_text('{"number": 1, "condition": "PHONE_USE"}\n')
    signals = root / f"{name}_signals.csv"
    rows = ["t,face,speed_kmh"]
    for i in range(0, 90):  # 3 s at 30 fps, then a second without speed, then 1 s more
        rows.append(f"{i / 30:.4f},True,{10 + i // 30}")
    rows.append("3.5000,True,")
    rows.append("4.2000,True,nan")
    rows.append("5.1000,True,20.26")
    signals.write_text("\n".join(rows) + "\n")
    folder = root / f"{name}_clips"
    folder.mkdir(exist_ok=True)
    made = [trip, events, signals]
    for i in range(clips):
        stem = f"{100 + i * 50:06.1f}_PHONE_USE_e{i + 1}"
        video = folder / f"{stem}.mp4"
        video.write_bytes(os.urandom(clip_bytes))
        (folder / f"{stem}.json").write_text(json.dumps({"drive": name, "file": video.name}))
        made += [video, folder / f"{stem}.json"]
        if avi_too:
            (folder / f"{stem}.avi").write_bytes(b"avi")
            made.append(folder / f"{stem}.avi")
    _old(*made)
    return {"trip": trip, "events": events, "signals": signals, "clips": folder}


# ---- the speed track -------------------------------------------------------------------------
def test_track_has_one_speed_a_second_and_null_without_a_reading(tmp_path):
    files = make_drive(tmp_path)
    track = pu.make_track(files["signals"], "drive29", "2026-11-18T08:00:00-05:00")
    assert track["kmh"] == [10.0, 11.0, 12.0, None, None, 20.3]
    assert track["every_s"] == 1 and track["drive"] == "drive29"


# ---- which drives are finished -------------------------------------------------------------
def test_a_drive_is_finished_after_settling_and_without_a_clip_in_progress(tmp_path):
    make_drive(tmp_path)
    assert [d for d, _ in pu.finished_drives(tmp_path, time.time(), 120)] == ["drive29"]
    tmp = tmp_path / "drive29_clips" / "0300.0_SMOKING_e9.mp4.tmp"
    tmp.write_bytes(b"x")
    _old(tmp)
    assert pu.finished_drives(tmp_path, time.time(), 120) == []  # a clip is being written
    tmp.unlink()
    (tmp_path / "drive29_trip.json").touch()  # the car was started again just now
    assert pu.finished_drives(tmp_path, time.time(), 120) == []
    assert pu.finished_drives(tmp_path, time.time() + 121, 120) != []


def test_no_trip_file_no_upload(tmp_path):
    make_drive(tmp_path)["trip"].unlink()
    assert pu.finished_drives(tmp_path, time.time(), 0) == []


# ---- the outbox -----------------------------------------------------------------------------
def test_scan_puts_each_file_in_once_and_skips_an_avi_that_has_its_mp4(tmp_path):
    root, state = tmp_path / "rec", tmp_path / "state"
    make_drive(root, avi_too=True)
    outbox = pu.Outbox(state / "outbox.db")
    assert pu.scan(root, outbox, state, time.time()) == 7  # trip, events, track, 2 + 2 clips
    keys = [r["key"] for r in outbox.db.execute("SELECT key FROM items")]
    assert not any(k.endswith(".avi") for k in keys)
    assert "drive29_track.json" in keys
    assert pu.scan(root, outbox, state, time.time()) == 0  # nothing new the second time


def test_order_trip_first_clips_last_newest_drive_first(tmp_path):
    root, state = tmp_path / "rec", tmp_path / "state"
    make_drive(root, "drive28")
    make_drive(root, "drive29")
    for p in (root / "drive29_clips").iterdir():
        os.utime(p, (OLD + 100, OLD + 100))
    outbox = pu.Outbox(state / "outbox.db")
    pu.scan(root, outbox, state, time.time())
    order = []
    while (item := outbox.next_due(time.time())) is not None:
        order.append(item["key"])
        outbox.mark(item["key"], "sent")
    kinds = [pu.RANK[outbox.get(k)["kind"]] for k in order]
    assert kinds == sorted(kinds)
    clips = [k for k in order if k.endswith(".mp4")]
    assert clips[0].startswith("drive29_clips/") and clips[-1].startswith("drive28_clips/")


def test_a_changed_trip_is_sent_again_but_a_touched_one_is_not(tmp_path):
    root, state = tmp_path / "rec", tmp_path / "state"
    files = make_drive(root)
    outbox = pu.Outbox(state / "outbox.db")
    pu.scan(root, outbox, state, time.time())
    for row in outbox.db.execute("SELECT key FROM items").fetchall():
        outbox.mark(row[0], "sent")
    os.utime(files["trip"], (OLD + 10, OLD + 10))  # same bytes, new date
    assert pu.scan(root, outbox, state, time.time()) == 0
    files["trip"].write_text(json.dumps({"drive": "drive29", "minutes": 30}))
    _old(files["trip"])
    assert pu.scan(root, outbox, state, time.time()) >= 1
    assert outbox.get("drive29_trip.json")["state"] == "pending"


def test_waits_grow_but_never_pass_the_limit(tmp_path):
    outbox = pu.Outbox(tmp_path / "o.db", max_wait_s=600)
    p = tmp_path / "f.json"
    p.write_text("{}")
    outbox.note("f.json", "drive1", "trip", p, 0)
    waits = [outbox.retry_later("f.json", "down", 0) for _ in range(15)]
    assert waits[0] <= 10 and max(waits) <= 600 and waits[-1] >= 300


def test_the_outbox_survives_reopening(tmp_path):
    root, state = tmp_path / "rec", tmp_path / "state"
    make_drive(root)
    outbox = pu.Outbox(state / "outbox.db")
    pu.scan(root, outbox, state, time.time())
    outbox.mark("drive29_trip.json", "sent")
    outbox.close()
    again = pu.Outbox(state / "outbox.db")
    assert again.get("drive29_trip.json")["state"] == "sent"
    assert again.counts()["pending"][0] == 6


# ---- the link -------------------------------------------------------------------------------
def test_link_file_is_private(tmp_path):
    path = pu.save_link(pu.Link("http://mac.local:8800", "secret"), tmp_path / "state")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert pu.load_link(tmp_path / "state").token == "secret"


def test_server_addresses_are_cleaned():
    assert pu.clean_server("my-mac.local:8800/") == "http://my-mac.local:8800"
    # 0.9.3: no port typed -> the portal's port, not the web's 80
    assert pu.clean_server("172.20.10.3") == "http://172.20.10.3:8800"
    assert pu.clean_server("http://172.20.10.3") == "http://172.20.10.3:8800"
    assert pu.clean_server("https://portal.example.com") == "https://portal.example.com"
    with pytest.raises(ValueError):
        pu.clean_server("vhttp://x:8800")
    with pytest.raises(ValueError):
        pu.clean_server("172.20.10.3:88a0")
    with pytest.raises(ValueError):
        pu.clean_server("ftp://x")
    with pytest.raises(ValueError):
        pu.clean_server("  ")


@pytest.mark.parametrize(
    ("error", "words"),
    [
        (
            "cannot reach abduls-macbook-pro.local:8800 ([Errno -2] Name or service not known)",
            "cannot find the name",
        ),
        ("cannot reach 172.20.10.3:8800 ([Errno 111] Connection refused)", "nothing listens"),
        ("cannot reach 172.20.10.3:8800 (timed out)", "No answer"),
        ("cannot reach 172.20.10.3:8800 (something new)", "Is the server running"),
    ],
)
def test_link_problems_are_explained(error, words):
    lines = pu.explain(pu.Unreachable(error), "http://abduls-macbook-pro.local:8800")
    assert words in " ".join(lines)
    assert all(len(line) <= 82 for line in lines)


def test_link_with_a_name_the_pi_cannot_find(tmp_path, capsys):
    answers = iter(["no-such-mac-0.invalid", "token"])
    assert pu.do_link(tmp_path / "state", lambda prompt: next(answers)) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "number" in out
    assert not (tmp_path / "state" / "link.json").exists()


def test_start_script_runs_the_upload_at_the_lowest_priority():
    script = PROJECT / "scripts" / "start_upload.sh"
    text = script.read_text()
    assert os.access(script, os.X_OK)
    assert "ionice -c 3 nice -n 19" in text and "dms.portal_upload --run" in text
    assert all(len(line) <= 100 for line in text.splitlines())


def test_the_monitor_does_not_import_the_upload():
    """New feature, existing alarms untouched: the monitor never loads this module."""
    text = (PROJECT / "src" / "dms" / "driver_monitor.py").read_text()
    assert "portal_upload" not in text


# ---- end to end with the real server ---------------------------------------------------------
@pytest.fixture
def server(tmp_path):
    pytest.importorskip("starlette")
    uvicorn = pytest.importorskip("uvicorn")
    sys.path.insert(0, str(PROJECT / "portal" / "server" / "src"))
    try:
        from dms_portal.app import create_app
        from dms_portal.store import Store
    finally:
        sys.path.pop(0)
    store = Store(tmp_path / "srv")
    vehicle, token = store.add_vehicle("Abdul's car")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    config = uvicorn.Config(create_app(store), host="127.0.0.1", port=port, log_level="error")
    srv = uvicorn.Server(config)
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    yield store, vehicle, pu.Link(f"http://127.0.0.1:{port}", token)
    srv.should_exit = True
    thread.join(5)
    store.close()


def _send_all(root, state, link, piece=64 * 1024):
    outbox = pu.Outbox(state / "outbox.db")
    pu.scan(root, outbox, state, time.time())
    client = pu.Client(link)
    sent, down = pu.send_due(outbox, client, lambda m: None, None, piece)
    client.close()
    return outbox, sent, down


def test_every_file_arrives_identical(server, tmp_path):
    store, vehicle, link = server
    root, state = tmp_path / "rec", tmp_path / "state"
    files = make_drive(root, clips=3)
    outbox, sent, down = _send_all(root, state, link)
    assert (sent, down) == (9, False)  # trip, alerts, track, 3 clips + 3 .json
    for key in ("drive29_trip.json", "drive29_events.jsonl"):
        assert store.path_of(vehicle.id, key).read_bytes() == (root / key).read_bytes()
    for clip in files["clips"].iterdir():
        stored = store.path_of(vehicle.id, f"drive29_clips/{clip.name}")
        assert stored.read_bytes() == clip.read_bytes()
    assert store.uploads_in_progress() == []


def test_an_interrupted_clip_continues_where_it_stopped(server, tmp_path):
    store, vehicle, link = server
    root, state = tmp_path / "rec", tmp_path / "state"
    make_drive(root, clips=1, clip_bytes=500_000)
    outbox = pu.Outbox(state / "outbox.db")
    pu.scan(root, outbox, state, time.time())
    clip = next(r for r in outbox.db.execute("SELECT * FROM items WHERE kind='clip'"))
    client = pu.Client(link)
    # the power goes after the first 2 pieces: send them by hand
    status, answer = client.json(
        "POST",
        "/api/v1/uploads",
        {
            "key": clip["key"],
            "kind": "clip",
            "drive": "drive29",
            "size": clip["size"],
            "sha256": clip["sha256"],
        },
    )
    data = Path(clip["path"]).read_bytes()
    for at in (0, 100_000):
        client.request(
            "PATCH",
            f"/api/v1/uploads/{answer['id']}",
            data[at : at + 100_000],
            {"Upload-Offset": str(at)},
        )
    assert store.uploads_in_progress()[0]["have"] == 200_000
    # a wrong offset is refused with the right one
    status, wrong = client.request(
        "PATCH", f"/api/v1/uploads/{answer['id']}", b"x", {"Upload-Offset": "5"}
    )
    assert status == 409 and wrong["offset"] == 200_000
    status, again = client.json(
        "POST",
        "/api/v1/uploads",
        {
            "key": clip["key"],
            "kind": "clip",
            "drive": "drive29",
            "size": clip["size"],
            "sha256": clip["sha256"],
        },
    )
    assert again["offset"] == 200_000  # resumes, does not start again
    assert pu.send_file(client, clip, 100_000) == "sent"
    assert store.path_of(vehicle.id, clip["key"]).read_bytes() == data
    client.close()


def test_a_damaged_part_is_sent_again_from_the_start(server, tmp_path):
    store, vehicle, link = server
    root, state = tmp_path / "rec", tmp_path / "state"
    make_drive(root, clips=1, clip_bytes=300_000)
    outbox = pu.Outbox(state / "outbox.db")
    pu.scan(root, outbox, state, time.time())
    clip = next(r for r in outbox.db.execute("SELECT * FROM items WHERE kind='clip'"))
    client = pu.Client(link)
    status, answer = client.json(
        "POST",
        "/api/v1/uploads",
        {
            "key": clip["key"],
            "kind": "clip",
            "drive": "drive29",
            "size": clip["size"],
            "sha256": clip["sha256"],
        },
    )
    part = store.parts_dir / f"{answer['id']}.part"
    part.write_bytes(b"\0" * 150_000)  # a power cut kept the length but not the bytes
    assert pu.send_file(client, clip, 64 * 1024) == "sent"
    assert store.path_of(vehicle.id, clip["key"]).read_bytes() == Path(clip["path"]).read_bytes()
    client.close()


def test_sending_twice_stores_once(server, tmp_path):
    store, vehicle, link = server
    root, state = tmp_path / "rec", tmp_path / "state"
    make_drive(root)
    _send_all(root, state, link)
    (state / "outbox.db").unlink()  # the car forgot everything (new SSD, say)
    for extra in ("-wal", "-shm"):
        Path(str(state / "outbox.db") + extra).unlink(missing_ok=True)
    _send_all(root, state, link)
    assert all(r["versions"] == 1 for r in store.stored_files())


def test_a_clip_deleted_before_sending_is_marked_gone(server, tmp_path):
    store, vehicle, link = server
    root, state = tmp_path / "rec", tmp_path / "state"
    files = make_drive(root, clips=2)
    outbox = pu.Outbox(state / "outbox.db")
    pu.scan(root, outbox, state, time.time())
    victim = sorted(files["clips"].glob("*.mp4"))[0]
    victim.unlink()
    client = pu.Client(link)
    pu.send_due(outbox, client, lambda m: None)
    assert outbox.get(f"drive29_clips/{victim.name}")["state"] == "gone"
    assert outbox.counts().get("pending") is None
    client.close()


def test_server_away_means_wait_not_crash(tmp_path):
    root, state = tmp_path / "rec", tmp_path / "state"
    make_drive(root)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]  # nobody listens here
    outbox = pu.Outbox(state / "outbox.db")
    pu.scan(root, outbox, state, time.time())
    client = pu.Client(pu.Link(f"http://127.0.0.1:{port}", "t"), timeout=2)
    sent, down = pu.send_due(outbox, client, lambda m: None)
    assert (sent, down) == (0, True)
    # nobody is blamed: the trip is still first in line for when the server is back
    row = outbox.next_due(time.time())
    assert row["key"] == "drive29_trip.json" and row["tries"] == 0


def test_a_refused_file_waits_but_the_others_go_on(server, tmp_path):
    store, vehicle, link = server
    root, state = tmp_path / "rec", tmp_path / "state"
    make_drive(root, clips=1)
    outbox = pu.Outbox(state / "outbox.db")
    pu.scan(root, outbox, state, time.time())
    outbox.db.execute("UPDATE items SET key='bad/../name' WHERE kind='events'")  # refused
    client = pu.Client(link)
    sent, down = pu.send_due(outbox, client, lambda m: None)
    client.close()
    assert (sent, down) == (4, False)
    bad = outbox.get("bad/../name")
    assert bad["state"] == "pending" and bad["tries"] == 1 and "400" in bad["last_error"]


def test_a_wrong_token_stops_with_a_clear_message(server, tmp_path):
    store, vehicle, link = server
    root, state = tmp_path / "rec", tmp_path / "state"
    make_drive(root)
    pu.save_link(pu.Link(link.server, "wrong"), state)
    lines = []
    assert pu.do_run(root, state, True, 0, 1, lines.append) == 1
    assert any("--link" in line for line in lines)


def test_once_command_sends_everything(server, tmp_path):
    store, vehicle, link = server
    root, state = tmp_path / "rec", tmp_path / "state"
    make_drive(root, clips=2)
    pu.save_link(link, state)
    assert pu.do_run(root, state, True, 0, 1, lambda m: None) == 0
    digest = hashlib.sha256((root / "drive29_trip.json").read_bytes()).hexdigest()
    row = [r for r in store.stored_files() if r["key"] == "drive29_trip.json"][0]
    assert row["sha256"] == digest
