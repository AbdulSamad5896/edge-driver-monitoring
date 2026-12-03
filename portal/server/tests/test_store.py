"""Tests for the portal server's storage (dms_portal/store.py) and its web API."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import socket
import sqlite3
import threading
import time

import pytest
from dms_portal.store import MAX_PIECE_BYTES, Store, UploadError


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "data")
    yield s
    s.close()


def _start(store, vehicle, key, data, kind="clip"):
    return store.start(vehicle, key, kind, "drive29", len(data), hashlib.sha256(data).hexdigest())


def test_a_file_in_pieces_arrives_identical(store):
    v, _ = store.add_vehicle("Abdul's car")
    data = os.urandom(250_000)
    up = _start(store, v, "drive29_clips/0100.0_PHONE_USE_e1.mp4", data)
    assert up["offset"] == 0
    assert store.append(v, up["id"], 0, data[:100_000]) == {"offset": 100_000}
    assert store.append(v, up["id"], 100_000, data[100_000:200_000]) == {"offset": 200_000}
    assert store.append(v, up["id"], 200_000, data[200_000:]) == {"done": True}
    assert store.path_of(v.id, "drive29_clips/0100.0_PHONE_USE_e1.mp4").read_bytes() == data
    assert store.uploads_in_progress() == []
    assert list(store.parts_dir.iterdir()) == []


def test_resume_wrong_offset_and_duplicate(store):
    v, _ = store.add_vehicle("car")
    data = os.urandom(10_000)
    up = _start(store, v, "drive29_trip.json", data, "trip")
    store.append(v, up["id"], 0, data[:4000])
    assert _start(store, v, "drive29_trip.json", data, "trip")["offset"] == 4000
    with pytest.raises(UploadError) as e:
        store.append(v, up["id"], 3000, data[3000:5000])
    assert e.value.status == 409 and e.value.offset == 4000
    store.append(v, up["id"], 4000, data[4000:])
    assert _start(store, v, "drive29_trip.json", data, "trip") == {"done": True}


def test_damaged_file_is_thrown_away(store):
    v, _ = store.add_vehicle("car")
    data = os.urandom(5000)
    up = _start(store, v, "drive29_events.jsonl", data, "events")
    with pytest.raises(UploadError) as e:
        store.append(v, up["id"], 0, b"\0" * 5000)
    assert e.value.status == 422 and e.value.offset == 0
    assert store.offset(v, up["id"]) == 0
    assert store.append(v, up["id"], 0, data) == {"done": True}


def test_a_new_version_replaces_the_old_one(store):
    v, _ = store.add_vehicle("car")
    for text in (b'{"minutes": 20}', b'{"minutes": 24}'):
        up = _start(store, v, "drive29_trip.json", text, "trip")
        store.append(v, up["id"], 0, text)
    assert store.path_of(v.id, "drive29_trip.json").read_bytes() == b'{"minutes": 24}'
    assert store.stored_files()[0]["versions"] == 2


def test_rename_done_but_database_not_yet(store):
    """Power cut between the rename and the database note: the next start repairs it."""
    v, _ = store.add_vehicle("car")
    data = b"clip bytes"
    final = store.path_of(v.id, "drive29_clips/a.mp4")
    final.parent.mkdir(parents=True)
    final.write_bytes(data)
    assert _start(store, v, "drive29_clips/a.mp4", data) == {"done": True}
    assert store.stored_files()[0]["key"] == "drive29_clips/a.mp4"


@pytest.mark.parametrize("key", ["../x", "/etc/passwd", "a/b/c", "drive29_clips/..", ".hidden", ""])
def test_a_car_cannot_write_outside_its_folder(store, key):
    v, _ = store.add_vehicle("car")
    with pytest.raises(UploadError):
        _start(store, v, key, b"x")


def test_bad_requests_are_refused(store):
    v, _ = store.add_vehicle("car")
    with pytest.raises(UploadError):
        store.start(v, "drive29_trip.json", "virus", "d", 1, "0" * 64)
    with pytest.raises(UploadError):
        store.start(v, "drive29_trip.json", "trip", "d", 1, "not-a-sha")
    up = _start(store, v, "drive29_clips/big.mp4", os.urandom(10))
    with pytest.raises(UploadError) as e:
        store.append(v, up["id"], 0, b"x" * (MAX_PIECE_BYTES + 1))
    assert e.value.status == 413


def test_one_car_cannot_touch_another_cars_upload(store):
    a, _ = store.add_vehicle("a")
    b, _ = store.add_vehicle("b")
    up = _start(store, a, "drive29_trip.json", b"abc", "trip")
    with pytest.raises(UploadError) as e:
        store.append(b, up["id"], 0, b"abc")
    assert e.value.status == 404


def test_only_a_fingerprint_of_the_token_is_kept(store):
    v, token = store.add_vehicle("car")
    assert store.vehicle_for_token(token) == v
    assert store.vehicle_for_token("guess") is None and store.vehicle_for_token("") is None
    db = sqlite3.connect(store.root / "portal.db")
    assert token not in json.dumps(db.execute("SELECT * FROM vehicles").fetchall())


def test_the_web_api(tmp_path):
    uvicorn = pytest.importorskip("uvicorn")
    from dms_portal.app import create_app

    store = Store(tmp_path / "data")
    v, token = store.add_vehicle("Abdul's car")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(
        uvicorn.Config(create_app(store), host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    while not srv.started:
        time.sleep(0.05)
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)

        def call(method, path, body=None, headers=None, auth=token):
            h = {"Authorization": f"Bearer {auth}"} if auth else {}
            h.update(headers or {})
            conn.request(method, path, body=body, headers=h)
            r = conn.getresponse()
            return r.status, json.loads(r.read() or b"{}")

        assert call("GET", "/api/v1/health", auth=None)[0] == 200
        assert call("GET", "/api/v1/vehicle", auth="wrong")[0] == 401
        assert call("GET", "/api/v1/vehicle") == (200, {"id": v.id, "name": "Abdul's car"})
        data = b'{"drive": "drive29"}'
        meta = {
            "key": "drive29_trip.json",
            "kind": "trip",
            "drive": "drive29",
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        status, up = call("POST", "/api/v1/uploads", json.dumps(meta))
        assert status == 200 and up["offset"] == 0
        assert call("PATCH", f"/api/v1/uploads/{up['id']}", data[:5], {"Upload-Offset": "0"}) == (
            200,
            {"offset": 5},
        )
        assert call("GET", f"/api/v1/uploads/{up['id']}") == (200, {"offset": 5})
        assert call("PATCH", f"/api/v1/uploads/{up['id']}", data[5:], {"Upload-Offset": "5"}) == (
            200,
            {"done": True},
        )
        assert call("POST", "/api/v1/uploads", "not json")[0] == 400
        assert call("PATCH", "/api/v1/uploads/x", b"1", {})[0] == 400
    finally:
        srv.should_exit = True
        thread.join(5)
        store.close()
