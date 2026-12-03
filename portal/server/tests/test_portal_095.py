"""Tests for 0.9.5: events the car only recorded do not count, and signed clip links.

Drive 28 on the Mac had one MICROSLEEP with severity "info" ("recorded only": the eye
network's shadow mode, no alarm sounded). 0.9.4 gave it 10 points (score 39). From 0.9.5 it
is listed but not scored or reviewed, so drive 28 is back to the approved 48.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime, timedelta

from dms_portal import score
from dms_portal.portal import Portal
from dms_portal.store import Store
from test_portal import FAST, api, upload, world  # noqa: F401  (api, world: fixtures)


def drive28(store, vehicle):
    """The real shape of your drive 28: 9 alarms + 1 recorded-only microsleep."""
    start = (datetime.now(UTC) - timedelta(hours=5)).isoformat()
    trip = {
        "drive": "drive28",
        "start_time": start,
        "minutes": 25.0,
        "moving_minutes": 21.0,
        "distance_km": 14.82,
        "max_kmh": 66,
        "driver": {"id": "d1", "name": "Abdul", "status": "known"},
    }
    alarms = ["SMOKING", "SMOKING", "DISTRACTED", "DISTRACTED", "ATTENTION_SHARING"]
    alarms += ["SMOKING", "NO_SEATBELT", "SMOKING"]
    events = [
        {"number": i + 1, "condition": c, "severity": "warning", "start_s": 60.0 * i}
        for i, c in enumerate(alarms)
    ]
    events.append(
        {"number": 9, "condition": "MICROSLEEP", "severity": "info", "start_s": 1356.4,
         "notes": ["recorded only (info)"]}
    )
    events.append({"number": 10, "condition": "PHONE_USE", "severity": "warning", "start_s": 1358})
    upload(store, vehicle, "drive28_trip.json", "trip", "drive28", json.dumps(trip).encode())
    body = "".join(json.dumps(e) + "\n" for e in events).encode()
    upload(store, vehicle, "drive28_events.jsonl", "events", "drive28", body)
    info = {"drive": "drive28", "file": "a.mp4", "events": [{"number": 9}, {"number": 10}]}
    upload(store, vehicle, "drive28_clips/a.json", "clipinfo", "drive28", json.dumps(info).encode())
    upload(store, vehicle, "drive28_clips/a.mp4", "clip", "drive28", b"x" * 500)


def test_recorded_only_events_do_not_count(tmp_path):
    store = Store(tmp_path / "data")
    vehicle, _ = store.add_vehicle("car")
    portal = Portal(store, rounds=FAST)
    drive28(store, vehicle)
    owner = {"id": 0, "role": "owner"}
    trip = portal.trip(owner, "v1", "drive28")
    assert trip["score"] == 48 == trip["score_before_review"]
    assert sum(c["count"] for c in trip["counts"]) == 9  # "9 alerts", as on the mockup
    micro = next(e for e in trip["events"] if e["number"] == 9)
    assert micro["recorded_only"] and micro["points"] == 0 and not micro["reviewable"]
    queue = portal.review_queue(owner)
    assert [e["number"] for e in queue] == [10]  # the microsleep shares the clip, not the queue
    assert not any(c["condition"] == "MICROSLEEP" for c in portal.coaching(owner)["goals"])
    assert score.recorded_only("info") and not score.recorded_only("warning")
    store.close()


def test_clip_links_are_signed_and_expire(tmp_path):
    store = Store(tmp_path / "data")
    vehicle, _ = store.add_vehicle("car")
    portal = Portal(store, rounds=FAST)
    key = "drive28_clips/a.mp4"
    url = portal.clip_url("v1", key)
    exp = url.split("exp=")[1].split("&")[0]
    sig = url.split("sig=")[1]
    assert portal.clip_link_ok("v1", key, exp, sig)
    assert not portal.clip_link_ok("v2", key, exp, sig)  # another car's clip
    assert not portal.clip_link_ok("v1", "drive28_clips/b.mp4", exp, sig)
    assert not portal.clip_link_ok("v1", key, str(int(exp) + 3600), sig)  # longer life
    old = portal.clip_url("v1", key, now=time.time() - 3 * 3600)
    old_exp, old_sig = old.split("exp=")[1].split("&")[0], old.split("sig=")[1]
    assert not portal.clip_link_ok("v1", key, old_exp, old_sig)  # expired
    assert int(exp) - time.time() > 3600  # at least an hour left
    # the secret is kept, so links survive a server restart, and only the owner can read it
    secret = tmp_path / "data" / "clip_secret"
    assert (secret.stat().st_mode & 0o777) == 0o600
    assert Portal(store, rounds=FAST).clip_link_ok("v1", key, exp, sig)
    store.close()


def test_the_app_plays_a_clip_from_its_signed_link(api):  # noqa: F811
    call, _ = api
    status, signed, _ = call(
        "POST", "/api/v1/auth/sign-in", {"email": "abdul@example.com", "password": "secret-pass-1"}
    )
    me = signed["token"]
    trip = call("GET", "/api/v1/trips/v1/drive27", auth=me)[1]
    url = trip["events"][0]["clip_url"]
    status, video, r = call("GET", url, headers={"Range": "bytes=0-9"})  # no Authorization
    assert status == 206 and len(video) == 10
    bad = url[:-4] + ("0000" if not url.endswith("0000") else "1111")
    assert call("GET", bad)[0] == 401  # a wrong signature falls back to "please sign in"
    assert call("GET", url.split("?")[0])[0] == 401
    assert call("GET", url.split("?")[0], auth=me)[0] == 200  # the 0.9.4 way still works


def test_alerts_know_where_they_start_in_their_clip(world):  # noqa: F811
    store, vehicle, token, portal, owner = world
    trip = portal.trip(owner, "v1", "drive27")
    first = trip["events"][0]  # starts at 70 s, its clip at 1 s
    assert first["clip_offset_s"] == 69.0


def test_the_join_screen_checks_a_code_first(api):  # noqa: F811
    call, _ = api
    me = call(
        "POST", "/api/v1/auth/sign-in", {"email": "abdul@example.com", "password": "secret-pass-1"}
    )[1]["token"]
    code = call("POST", "/api/v1/invites", {"name": "Sam", "email": "s@ex.com"}, auth=me)[1]["code"]
    status, info, _ = call("POST", "/api/v1/auth/invite", {"code": code.lower()})
    assert status == 200 and info == {"name": "Sam", "email": "s@ex.com", "invited_by": "Abdul"}
    status, info, _ = call("POST", "/api/v1/auth/invite", {"code": code})  # not used up
    assert status == 200
    for _ in range(5):
        assert call("POST", "/api/v1/auth/invite", {"code": "WRONG-CODE"})[0] == 400
    assert call("POST", "/api/v1/auth/invite", {"code": code})[0] == 429  # guessing is slowed
