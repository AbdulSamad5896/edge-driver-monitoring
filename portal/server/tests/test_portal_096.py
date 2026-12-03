"""Tests for 0.9.6: pairing by spoken code, live driving state, people/links, notifications."""

from __future__ import annotations

import json
import time
from datetime import datetime

import pytest
from dms_portal import push
from dms_portal.live import FRESH_S, Live
from dms_portal.pairing import CODE_S, Pairing
from dms_portal.portal import PortalError
from dms_portal.push import Notifier
from test_portal import FAST, api, drive27, upload, world  # noqa: F401  (fixtures)

PHONE = "ExponentPushToken[abcdefghijklmnop]"


# ---- pairing ----------------------------------------------------------------------------------
def test_a_car_pairs_with_the_code_it_speaks(world):  # noqa: F811
    store, vehicle, token, portal, owner = world
    pairing = Pairing(store)
    start = pairing.start()
    assert len(start["code"]) == 6 and start["code"].isdigit() and start["expires_in"] == CODE_S
    assert pairing.status(start["pair_id"], start["secret"])["state"] == "waiting"
    with pytest.raises(PortalError):
        pairing.status(start["pair_id"], "not-the-secret")  # nobody else can collect the token
    wrong = "000000" if start["code"] != "000000" else "111111"
    with pytest.raises(PortalError, match="wrong or expired"):
        pairing.claim(owner, wrong, "Van")
    with pytest.raises(PortalError, match="only the owner"):
        pairing.claim({"id": 9, "role": "driver"}, start["code"], "Van")
    made = pairing.claim(owner, f"{start['code'][:3]} {start['code'][3:]}", "  Van  ")  # spaces ok
    assert made == {"vehicle_id": "v2", "name": "Van"}
    got = pairing.status(start["pair_id"], start["secret"])
    assert got["state"] == "paired" and got["vehicle_id"] == "v2"
    assert store.vehicle_for_token(got["token"]).id == "v2"  # the token works for uploads
    again = pairing.status(start["pair_id"], start["secret"])
    assert again == {"state": "collected", "vehicle_id": "v2"}  # handed over only once
    with pytest.raises(PortalError):
        pairing.claim(owner, start["code"], "Van again")  # a code works once
    raw = store.db.execute("SELECT * FROM pairings").fetchone()
    assert raw["token"] is None and start["code"] not in json.dumps(dict(raw))  # nothing readable


def test_codes_expire_and_can_be_said_again(world):  # noqa: F811
    store, vehicle, token, portal, owner = world
    pairing = Pairing(store)
    t0 = time.time()
    start = pairing.start(now=t0)
    assert pairing.say_again(owner, now=t0 + 5) == 1
    assert pairing.status(start["pair_id"], start["secret"], now=t0 + 6)["say_again"] is True
    assert pairing.status(start["pair_id"], start["secret"], now=t0 + 7)["say_again"] is False
    assert pairing.status(start["pair_id"], start["secret"], now=t0 + CODE_S + 1)["state"] == "expired"
    with pytest.raises(PortalError):
        pairing.claim(owner, start["code"], "Late", now=t0 + CODE_S + 1)
    codes = {pairing.start(now=t0)["code"] for _ in range(15)}
    assert len(codes) == 15  # cars pairing at the same time never share a code
    with pytest.raises(PortalError, match="too many"):
        for _ in range(10):
            pairing.start(now=t0)


def test_pairing_over_the_api(api):  # noqa: F811
    call, _ = api
    me = call("POST", "/api/v1/auth/sign-in", {"email": "abdul@example.com", "password": "secret-pass-1"})[1]["token"]
    status, start, _ = call("POST", "/api/v1/pair/start", {})
    assert status == 200
    path = f"/api/v1/pair/{start['pair_id']}"
    assert call("GET", path, headers={"X-Pair-Secret": start["secret"]})[1]["state"] == "waiting"
    assert call("POST", "/api/v1/pair/say-again", {}, auth=me)[1] == {"cars": 1}
    for _ in range(5):
        assert call("POST", "/api/v1/pair/claim", {"code": "12345", "name": "x"}, auth=me)[0] == 400
    wrong = "000000" if start["code"] != "000000" else "111111"
    for _ in range(5):
        call("POST", "/api/v1/pair/claim", {"code": wrong, "name": "x"}, auth=me)
    assert call("POST", "/api/v1/pair/claim", {"code": start["code"], "name": "Van"}, auth=me)[0] == 429


def test_the_car_collects_its_token_over_the_api(api):  # noqa: F811
    call, _ = api
    me = call("POST", "/api/v1/auth/sign-in", {"email": "abdul@example.com", "password": "secret-pass-1"})[1]["token"]
    start = call("POST", "/api/v1/pair/start", {})[1]
    status, made, _ = call("POST", "/api/v1/pair/claim", {"code": start["code"], "name": "Van"}, auth=me)
    assert status == 200 and made["vehicle_id"] == "v2"
    got = call("GET", f"/api/v1/pair/{start['pair_id']}", headers={"X-Pair-Secret": start["secret"]})[1]
    status, who, _ = call("GET", "/api/v1/vehicle", auth=got["token"])
    assert status == 200 and who == {"id": "v2", "name": "Van"}


# ---- live ------------------------------------------------------------------------------------
def test_live_heartbeats_are_fresh_and_private(api):  # noqa: F811
    call, car = api
    me = call("POST", "/api/v1/auth/sign-in", {"email": "abdul@example.com", "password": "secret-pass-1"})[1]["token"]
    beat = {"kmh": 41.5, "moving": True, "drive": "drive32", "driver": "Abdul", "driver_id": "d2",
            "state": "watching",
            "lan": "172.20.10.5", "extra": "ignored"}
    assert call("POST", "/api/v1/live", beat)[0] == 401  # cars only
    assert call("POST", "/api/v1/live", beat, auth=car)[0] == 200
    cars = call("GET", "/api/v1/live", auth=me)[1]["cars"]
    assert len(cars) == 1 and cars[0]["kmh"] == 41.5 and cars[0]["name"] == "Abdul's car"
    assert "extra" not in cars[0] and cars[0]["age_s"] < 5
    assert cars[0]["you"] is False  # the owner watches; d2 is driving
    invite = call("POST", "/api/v1/invites", {"name": "Sam", "email": "s@ex.com"}, auth=me)[1]
    sam = call("POST", "/api/v1/auth/join", {"code": invite["code"], "name": "Sam", "email": "s@ex.com", "password": "sams-pass-1"})[1]["token"]
    assert call("GET", "/api/v1/live", auth=sam)[1]["cars"] == []  # not his car
    call("POST", "/api/v1/links", {"email": "s@ex.com", "vehicle_id": "v1", "car_driver_id": "d2"}, auth=me)
    cars = call("GET", "/api/v1/live", auth=sam)[1]["cars"]
    assert len(cars) == 1 and cars[0]["you"] is True  # Sam is d2: his phone shows driving mode


def test_old_heartbeats_are_forgotten():
    live = Live()
    t0 = time.time()
    live.update("v1", "car", {"kmh": "50", "moving": 1}, now=t0)
    assert live.visible(None, now=t0 + 1)[0]["kmh"] == 50.0
    assert live.visible(None, now=t0 + FRESH_S + 1) == []
    assert live.visible({"v2"}, now=t0 + 1) == []


# ---- people and links --------------------------------------------------------------------------
def test_the_owner_links_a_new_driver_from_the_app(api):  # noqa: F811
    call, _ = api
    me = call("POST", "/api/v1/auth/sign-in", {"email": "abdul@example.com", "password": "secret-pass-1"})[1]["token"]
    people = call("GET", "/api/v1/people", auth=me)[1]
    assert people["profiles"][0]["car_driver_id"] == "d1" and people["users"][0]["role"] == "owner"
    assert call("POST", "/api/v1/links", {"email": "nobody@x.com", "vehicle_id": "v1", "car_driver_id": "d1"}, auth=me)[0] == 404
    assert call("POST", "/api/v1/links", {"email": "abdul@example.com", "vehicle_id": "v1", "car_driver_id": "d1"}, auth=me)[0] == 200
    assert call("GET", "/api/v1/people", auth=me)[1]["users"][0]["links"] == ["v1:d1"]


# ---- notifications -----------------------------------------------------------------------------
class FakeExpo:
    def __init__(self, gone: set[str] | None = None):
        self.sent: list[dict] = []
        self.gone = gone or set()

    def __call__(self, messages):
        self.sent += messages
        return [
            {"status": "error", "details": {"error": "DeviceNotRegistered"}} if m["to"] in self.gone else {"status": "ok", "id": "x"}
            for m in messages
        ]


def test_one_notification_after_each_trip(world):  # noqa: F811
    store, vehicle, token, portal, owner = world
    expo = FakeExpo()
    notifier = Notifier(portal, send=expo)  # drive27 was already here: never announced
    with pytest.raises(PortalError):
        notifier.register(owner, "not-a-token", "ios", {})
    notifier.register(owner, PHONE, "ios", {"review": True, "every_alert": True})
    assert notifier.tick() == 0 and expo.sent == []
    drive27(portal.store, vehicle, name="drive28")
    assert notifier.tick() == 0  # still arriving (files younger than 90 s)
    assert notifier.tick(now=time.time() + push.SETTLE_S + 1) == 1
    msg = expo.sent[0]
    assert msg["to"] == PHONE and msg["title"] == "Drive 28: score 44"
    assert msg["body"] == "8 alerts to review, about 4 min. Seatbelt 2, distracted 1, smoking 5."
    assert msg["data"] == {"url": "/trip/v1/drive28"}
    assert notifier.tick(now=time.time() + 999) == 0  # only once


def test_desk_tests_are_silent_and_removed_phones_are_dropped(world):  # noqa: F811
    store, vehicle, token, portal, owner = world
    expo = FakeExpo(gone={PHONE})
    notifier = Notifier(portal, send=expo)
    notifier.register(owner, PHONE, "ios", {})
    drive27(portal.store, vehicle, name="desk", moving=0.2)
    assert notifier.tick(now=time.time() + 999) == 0  # a desk test: no message
    drive27(portal.store, vehicle, name="drive29")
    assert notifier.tick(now=time.time() + 999) == 1
    assert notifier.prefs(owner, PHONE) is None  # Expo said the app is gone: token dropped


def test_drivers_hear_about_their_own_trips_only(world):  # noqa: F811
    store, vehicle, token, portal, owner = world
    expo = FakeExpo()
    notifier = Notifier(portal, send=expo)
    sam_id = portal.add_user("sam@ex.com", "Sam", "driver", "sams-pass-1")
    sam = {"id": sam_id, "role": "driver"}
    sam_phone = "ExponentPushToken[samsamsamsamsam]"
    notifier.register(sam, sam_phone, "android", {"every_alert": True})  # owners only: ignored
    assert notifier.prefs(sam, sam_phone)["every_alert"] is False
    drive27(portal.store, vehicle, name="drive30", driver="d1")
    notifier.tick(now=time.time() + 999)
    assert expo.sent == []  # Sam is not d1
    portal.link_driver("sam@ex.com", "v1", "d2")
    drive27(portal.store, vehicle, name="drive31", driver="d2")
    notifier.tick(now=time.time() + 999)
    assert [m["to"] for m in expo.sent] == [sam_phone] and "Seatbelt" not in expo.sent[0]["body"]


def test_weekly_coaching_on_monday_morning_once(world):  # noqa: F811
    store, vehicle, token, portal, owner = world
    expo = FakeExpo()
    notifier = Notifier(portal, send=expo)
    notifier.register(owner, PHONE, "ios", {"weekly": True})
    monday_7 = datetime(2026, 11, 23, 7, 0).timestamp()
    monday_9 = datetime(2026, 11, 23, 9, 0).timestamp()
    assert notifier.weekly(monday_7) == 0
    assert notifier.weekly(monday_9) == 1 and expo.sent[0]["title"] == "This week's focus"
    assert "Buckle last" in expo.sent[0]["body"]  # drive 27's biggest habit: seatbelt
    assert notifier.weekly(monday_9 + 3600) == 0
    assert notifier.weekly(datetime(2026, 11, 24, 9, 0).timestamp()) == 0  # Tuesday


def test_push_api(api):  # noqa: F811
    call, _ = api
    me = call("POST", "/api/v1/auth/sign-in", {"email": "abdul@example.com", "password": "secret-pass-1"})[1]["token"]
    status, prefs, _ = call("POST", "/api/v1/push", {"token": PHONE, "platform": "ios", "prefs": {"weekly": False}}, auth=me)
    assert status == 200 and prefs == {"review": True, "weekly": False, "every_alert": False}
    assert call("POST", "/api/v1/push", {"token": "x"}, auth=me)[0] == 400
    assert call("POST", "/api/v1/push/remove", {"token": PHONE})[0] == 200
