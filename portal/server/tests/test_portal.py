"""Tests for 0.9.4: accounts, trips, scores, reviews, coaching, invites and the app's API.

The drive used here is a copy of the shape of your drive 27 (15.0 moving minutes; smoking
5, seatbelt 2, distracted 1 -> score 44, the number on the mockups).
"""

from __future__ import annotations

import hashlib
import http.client
import json
import socket
import sqlite3
import threading
import time
from datetime import UTC, datetime, timedelta

import pytest
from dms_portal import score
from dms_portal.portal import Portal, PortalError, check_password, hash_password
from dms_portal.store import Store

FAST = 1000  # password-hash rounds in tests (the real server uses 600 000)


def upload(store, vehicle, key, kind, drive, data: bytes) -> None:
    up = store.start(vehicle, key, kind, drive, len(data), hashlib.sha256(data).hexdigest())
    if "id" in up:
        store.append(vehicle, up["id"], 0, data)


def drive27(store, vehicle, name="drive27", moving=15.0, start=None, driver="d1", clips=True):
    start = start or (datetime.now(UTC) - timedelta(days=1)).isoformat()
    trip = {
        "drive": name,
        "start_time": start,
        "minutes": 21.7,
        "moving_minutes": moving,
        "distance_km": 9.92,
        "max_kmh": 60.0,
        "version": "0.9.3",
        "driver": {"id": driver, "name": "Abdul", "status": "assigned"},
    }
    conditions = [
        "SMOKING",
        "SMOKING",
        "SMOKING",
        "NO_SEATBELT",
        "SMOKING",
        "SMOKING",
        "NO_SEATBELT",
        "DISTRACTED",
    ]
    events = [
        {
            "number": i + 1,
            "condition": c,
            "severity": "warning",
            "start_s": 70.0 + i * 100,
            "end_s": 80.0 + i * 100,
            "duration_s": 10.0,
            "speed_kmh": 30 + i,
            "alerts": [{"t": 70.0 + i * 100, "reason": "first"}],
            "start_time": start,
        }
        for i, c in enumerate(conditions)
    ]
    upload(store, vehicle, f"{name}_trip.json", "trip", name, json.dumps(trip).encode())
    upload(
        store,
        vehicle,
        f"{name}_events.jsonl",
        "events",
        name,
        "".join(json.dumps(e) + "\n" for e in events).encode(),
    )
    upload(
        store,
        vehicle,
        f"{name}_track.json",
        "track",
        name,
        json.dumps({"drive": name, "every_s": 1, "kmh": [0, 10, 20, None, 30]}).encode(),
    )
    if clips:
        # clip 1 shows alerts 3 and 4 (close together), the others one each
        groups = [[1], [2], [3, 4], [5], [6], [7], [8]]
        for g in groups:
            stem = f"{70 + g[0] * 100:06.1f}_X_e{g[0]}"
            info = {
                "drive": name,
                "file": f"{stem}.mp4",
                "start_t": 1.0,
                "end_t": 31.0,
                "events": [{"number": n, "condition": conditions[n - 1]} for n in g],
            }
            upload(
                store,
                vehicle,
                f"{name}_clips/{stem}.json",
                "clipinfo",
                name,
                json.dumps(info).encode(),
            )
            upload(store, vehicle, f"{name}_clips/{stem}.mp4", "clip", name, bytes(range(256)) * 40)


@pytest.fixture
def world(tmp_path):
    store = Store(tmp_path / "data")
    vehicle, token = store.add_vehicle("Abdul's car")
    portal = Portal(store, rounds=FAST)
    drive27(store, vehicle)
    portal.add_user("abdul@example.com", "Abdul", "owner", "secret-pass-1")
    owner = portal.sign_in("abdul@example.com", "secret-pass-1")["user"]
    yield store, vehicle, token, portal, owner
    store.close()


# ---- the score --------------------------------------------------------------------------------
def test_the_score_is_the_mockups_score():
    d27 = ["SMOKING"] * 5 + ["NO_SEATBELT"] * 2 + ["DISTRACTED"]
    assert score.trip_score(d27, 15.0) == 44
    d28 = ["PHONE_USE", "DISTRACTED", "DISTRACTED", "NO_SEATBELT", "ATTENTION_SHARING"] + [
        "SMOKING"
    ] * 4
    assert score.trip_score(d28, 21.0) == 48
    assert score.trip_score(d28[:-3], 21.0) == 53  # the 3 look-alikes marked false
    assert score.trip_score([], 10.0) == 100
    assert score.trip_score(d27, 0) is None and score.trip_score(d27, None) is None


# ---- what the car sent becomes trips ----------------------------------------------------------
def test_a_trip_arrives_with_its_score_alerts_and_clips(world):
    store, vehicle, token, portal, owner = world
    trips = portal.trips(owner)
    assert [(t["drive"], t["score"], t["to_review"]) for t in trips] == [("drive27", 44, 8)]
    detail = portal.trip(owner, "v1", "drive27")
    assert len(detail["events"]) == 8 and detail["track"]["kmh"][2] == 20
    assert detail["events"][3]["clip"] == detail["events"][2]["clip"]  # one clip, two alerts
    counts = {c["name"]: c["count"] for c in detail["counts"]}
    assert counts == {"Seatbelt": 2, "Distracted": 1, "Smoking": 5}


def test_desk_tests_are_hidden_unless_asked_for(world):
    store, vehicle, token, portal, owner = world
    drive27(store, vehicle, "driver_monitor", moving=0.0, clips=False)
    assert [t["drive"] for t in portal.trips(owner)] == ["drive27"]
    assert {t["drive"] for t in portal.trips(owner, include_tests=True)} == {
        "drive27",
        "driver_monitor",
    }


def test_files_uploaded_before_0_9_4_are_read_at_start(tmp_path):
    store = Store(tmp_path / "data")
    vehicle, _ = store.add_vehicle("car")
    drive27(store, vehicle)  # no Portal yet: like a 0.9.2 server
    owner = {"id": 0, "role": "owner"}
    assert Portal(store, rounds=FAST).trips(owner)[0]["score"] == 44


def test_a_new_trip_version_replaces_the_old_one(world):
    store, vehicle, token, portal, owner = world
    drive27(store, vehicle, moving=30.0)  # the car was driven on: same drive, longer
    assert portal.trips(owner)[0]["score"] == score.trip_score(
        ["SMOKING"] * 5 + ["NO_SEATBELT"] * 2 + ["DISTRACTED"], 30.0
    )


def test_a_broken_file_does_not_stop_the_upload(world, capsys):
    store, vehicle, token, portal, owner = world
    upload(store, vehicle, "drive30_trip.json", "trip", "drive30", b"{not json")
    assert store.stored_files("v1")  # stored anyway
    assert "could not read drive30_trip.json" in capsys.readouterr().out


# ---- reviews ----------------------------------------------------------------------------------
def test_marking_false_alarms_raises_the_score(world):
    store, vehicle, token, portal, owner = world
    result = portal.review(owner, "v1", "drive27", 1, "false", "pen")
    assert result == {"score": 46, "to_review": 7}
    assert portal.review(owner, "v1", "drive27", 1, "real")["score"] == 44  # changed mind
    queue = portal.review_queue(owner)
    assert [e["number"] for e in queue] == [2, 3, 4, 5, 6, 7, 8]
    with pytest.raises(PortalError):
        portal.review(owner, "v1", "drive27", 1, "maybe")
    with pytest.raises(PortalError):
        portal.review(owner, "v1", "drive27", 99, "real")


def test_reviews_become_labels_for_retraining(world):
    store, vehicle, token, portal, owner = world
    portal.review(owner, "v1", "drive27", 1, "false", "pen")
    portal.review(owner, "v1", "drive27", 4, "real", "pen")  # a reason only goes with false
    labels = portal.labels()
    assert [(x["number"], x["verdict"], x["reason"]) for x in labels] == [
        (1, "false", "pen"),
        (4, "real", ""),
    ]
    assert labels[0]["clip"].startswith("drive27_clips/") and labels[0]["condition"] == "SMOKING"


# ---- people -----------------------------------------------------------------------------------
def test_passwords_and_sessions_are_never_stored_as_typed(world):
    store, vehicle, token, portal, owner = world
    session = portal.sign_in("Abdul@Example.com ", "secret-pass-1")["token"]
    db = sqlite3.connect(store.root / "portal.db")
    dump = json.dumps([db.execute(f"SELECT * FROM {t}").fetchall() for t in ("users", "sessions")])
    assert "secret-pass-1" not in dump and session not in dump
    assert check_password("secret-pass-1", hash_password("secret-pass-1", rounds=FAST))
    assert not check_password("secret-pass-2", hash_password("secret-pass-1", rounds=FAST))
    with pytest.raises(PortalError) as e:
        portal.sign_in("abdul@example.com", "wrong")
    assert e.value.status == 401
    with pytest.raises(PortalError) as e:
        portal.sign_in("nobody@example.com", "secret-pass-1")
    assert e.value.message == "wrong email or password"  # the same words: no hint which
    portal.sign_out(session)
    assert portal.user_for_token(session) is None


def test_a_new_password_signs_out_everywhere(world):
    store, vehicle, token, portal, owner = world
    session = portal.sign_in("abdul@example.com", "secret-pass-1")["token"]
    portal.set_password("abdul@example.com", "another-pass-2")
    assert portal.user_for_token(session) is None
    assert portal.sign_in("abdul@example.com", "another-pass-2")["user"]["role"] == "owner"


def test_bad_accounts_are_refused(world):
    store, vehicle, token, portal, owner = world
    for args in [
        ("x", "A", "driver", "longenough"),
        ("a@b.co", "A", "driver", "short"),
        ("a@b.co", " ", "driver", "longenough"),
        ("a@b.co", "A", "boss", "longenough"),
        ("abdul@example.com", "A", "driver", "longenough"),
    ]:
        with pytest.raises(PortalError):
            portal.add_user(*args)


def test_a_driver_sees_only_his_own_trips(world):
    store, vehicle, token, portal, owner = world
    drive27(store, vehicle, "drive40", driver="d2")  # someone else drove
    invite = portal.invite(owner, "Sam", "sam@example.com")
    sam = portal.join(invite["code"], "Sam", "sam@example.com", "sams-pass-1")["user"]
    assert portal.trips(sam) == []  # not linked to any car profile yet
    portal.link_driver("sam@example.com", "v1", "d2")
    assert [t["drive"] for t in portal.trips(sam)] == ["drive40"]
    with pytest.raises(PortalError) as e:
        portal.trip(sam, "v1", "drive27")
    assert e.value.status == 404
    with pytest.raises(PortalError):
        portal.review(sam, "v1", "drive27", 1, "false")
    with pytest.raises(PortalError) as e:
        portal.fleet(sam)
    assert e.value.status == 403


def test_invites(world):
    store, vehicle, token, portal, owner = world
    invite = portal.invite(owner, "Sam", "sam@example.com")
    assert len(invite["code"]) == 9 and invite["code"][4] == "-"
    assert portal.invites(owner)[0]["state"] == "waiting"
    portal.join(invite["code"].lower().replace("-", " "), "Sam", "sam@example.com", "sams-pass-1")
    assert portal.invites(owner)[0]["state"] == "joined"
    with pytest.raises(PortalError):  # used once only
        portal.join(invite["code"], "Eve", "eve@example.com", "eves-pass-1")
    late = portal.invite(owner, "Kim", "kim@example.com")
    portal.db.execute("UPDATE invites SET expires=0 WHERE email='kim@example.com'")
    with pytest.raises(PortalError):
        portal.join(late["code"], "Kim", "kim@example.com", "kims-pass-1")
    driver = portal.sign_in("sam@example.com", "sams-pass-1")["user"]
    with pytest.raises(PortalError):
        portal.invite(driver, "X", "x@example.com")


# ---- screens ----------------------------------------------------------------------------------
def test_home_coaching_and_fleet(world):
    store, vehicle, token, portal, owner = world
    portal.link_driver("abdul@example.com", "v1", "d1")
    home = portal.summary(owner)
    assert home["last_trip"]["score"] == 44 and home["to_review"] == 8
    assert home["week"] == {"trips": 1, "km": 9.9, "minutes": 22, "long_looks_away": 1}
    coach = portal.coaching(owner)
    assert coach["focus"]["condition"] == "NO_SEATBELT" and coach["focus"]["points"] == 16
    assert coach["separate"][0]["condition"] == "SMOKING"  # shown apart, breaks no streak
    assert all(g["have"] == 0 for g in coach["goals"])
    fleet = portal.fleet(owner)
    assert fleet["drivers"][0]["name"] == "Abdul" and fleet["drivers"][0]["average_score"] == 44
    assert fleet["vehicles"][0]["software"] == "0.9.3" and fleet["vehicles"][0]["last_upload"]


# ---- the web API --------------------------------------------------------------------------------
@pytest.fixture
def api(world):
    uvicorn = pytest.importorskip("uvicorn")
    from dms_portal.app import create_app

    store, vehicle, token, portal, owner = world
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(
        uvicorn.Config(create_app(store, portal), host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    while not srv.started:
        time.sleep(0.05)

    def call(method, path, body=None, auth=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        h = dict(headers or {})
        if auth:
            h["Authorization"] = f"Bearer {auth}"
        data = json.dumps(body) if isinstance(body, dict) else body
        conn.request(method, path, body=data, headers=h)
        r = conn.getresponse()
        raw = r.read()
        conn.close()
        try:
            return r.status, json.loads(raw), r
        except ValueError:
            return r.status, raw, r

    call.port = port
    yield call, token
    srv.should_exit = True
    thread.join(5)


def test_the_app_api(api):
    call, car_token = api
    status, signed, _ = call(
        "POST", "/api/v1/auth/sign-in", {"email": "abdul@example.com", "password": "secret-pass-1"}
    )
    assert status == 200
    me = signed["token"]
    assert call("GET", "/api/v1/home")[0] == 401
    assert call("GET", "/api/v1/home", auth=car_token)[0] == 401  # a car is not a person
    assert call("POST", "/api/v1/uploads", {"key": "x"}, auth=me)[0] == 401  # nor the reverse
    status, home, _ = call("GET", "/api/v1/home", auth=me)
    assert status == 200 and home["last_trip"]["score"] == 44
    status, trips, _ = call("GET", "/api/v1/trips?days=7", auth=me)
    assert [t["drive"] for t in trips["trips"]] == ["drive27"]
    status, trip, _ = call("GET", "/api/v1/trips/v1/drive27", auth=me)
    clip = trip["events"][0]["clip"]
    status, queue, _ = call("GET", "/api/v1/review", auth=me)
    assert len(queue["alerts"]) == 8
    status, after, _ = call(
        "POST",
        "/api/v1/review",
        {"vehicle_id": "v1", "drive": "drive27", "number": 1, "verdict": "false", "reason": "pen"},
        auth=me,
    )
    assert (status, after["score"]) == (200, 46)
    assert call("POST", "/api/v1/review", {"number": "x"}, auth=me)[0] == 400
    status, video, r = call(
        "GET", f"/api/v1/clips/v1/{clip}", auth=me, headers={"Range": "bytes=0-99"}
    )
    assert status == 206 and len(video) == 100 and r.getheader("Content-Type") == "video/mp4"
    assert call("GET", "/api/v1/clips/v1/drive27_clips/..%2Fx.mp4", auth=me)[0] == 404
    assert call("GET", "/api/v1/clips/v1/drive99_clips/a.mp4", auth=me)[0] == 404
    status, invite, _ = call(
        "POST", "/api/v1/invites", {"name": "Sam", "email": "s@ex.com"}, auth=me
    )
    assert status == 200 and len(invite["code"]) == 9
    status, joined, _ = call(
        "POST",
        "/api/v1/auth/join",
        {"code": invite["code"], "name": "Sam", "email": "s@ex.com", "password": "sams-pass-1"},
    )
    assert status == 200 and joined["user"]["role"] == "driver"
    sam = joined["token"]
    assert call("GET", "/api/v1/fleet", auth=sam)[0] == 403
    assert call("GET", "/api/v1/clips/v1/" + clip, auth=sam)[0] == 404  # not his trip
    assert call("GET", "/api/v1/labels", auth=me)[1]["labels"][0]["reason"] == "pen"
    assert call("GET", "/api/v1/coaching", auth=me)[0] == 200
    status, _, r = call("GET", "/api/v1/me", auth=me, headers={"Origin": "http://localhost:8081"})
    assert r.getheader("access-control-allow-origin") == "*"
    assert call("POST", "/api/v1/auth/sign-out", auth=me)[0] == 200
    assert call("GET", "/api/v1/me", auth=me)[0] == 401


def test_too_many_wrong_passwords_wait(api):
    call, _ = api
    for _ in range(5):
        assert (
            call(
                "POST", "/api/v1/auth/sign-in", {"email": "abdul@example.com", "password": "nope"}
            )[0]
            == 401
        )
    assert (
        call(
            "POST",
            "/api/v1/auth/sign-in",
            {"email": "abdul@example.com", "password": "secret-pass-1"},
        )[0]
        == 429
    )
    assert call("POST", "/api/v1/auth/sign-in", "not json")[0] == 400


def test_app_check_signs_in_like_the_app(api, capsys):
    from dms_portal import admin

    call, _ = api
    assert admin.app_check("abdul@example.com", call.port, "secret-pass-1") == 0
    out = capsys.readouterr().out
    assert "PASS: signed in as Abdul (owner)" in out and "drive27, score 44" in out
    assert admin.app_check("abdul@example.com", call.port, "wrong-pass") == 1
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        free = s.getsockname()[1]
    assert admin.app_check("abdul@example.com", free, "x") == 1
    assert "no server" in capsys.readouterr().out
