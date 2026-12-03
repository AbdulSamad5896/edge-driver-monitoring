"""Automated tests for dms.ble_link with pretend bleak objects (tests/fake_bleak.py).

No Bluetooth needed. The real adapter is tested by python -m dms.obd_check (Part 5 of the
Stage 6 guide) - and by test_obd_hardware.py when one is configured.
"""

import asyncio
import types

import pytest
from fake_bleak import (
    FakeBleakClient,
    FakeCharacteristic,
    FakeService,
    client_class,
    find_by_address,
)

from dms import ble_link
from dms.ble_link import (
    FoundDevice,
    LinkError,
    looks_like_obd,
    open_elm327,
    pick_characteristics,
    short_uuid,
)
from dms.elm327 import Elm327Error, ReplyKind, speed_from
from dms.simulated_obd import FakeElm327Adapter


def test_short_uuid():
    assert short_uuid("0000FFF1-0000-1000-8000-00805F9B34FB") == "fff1"
    custom = "6e400001-b5a3-f393-e0a9-e50e24dcca9e"  # a 128-bit UUID stays as it is
    assert short_uuid(custom) == custom


@pytest.mark.parametrize(
    ("name", "services", "likely"),
    [
        ("VEEPEAK", [], True),
        ("OBDII", [], True),
        ("IOS-Vlink", [], True),
        ("", ["0000fff0-0000-1000-8000-00805f9b34fb"], True),  # no name, but the service
        ("Mi Band 7", ["0000fee0-0000-1000-8000-00805f9b34fb"], False),
        ("", [], False),
    ],
)
def test_what_looks_like_an_obd_adapter(name, services, likely):
    assert looks_like_obd(name, services) is likely
    assert FoundDevice("AA:BB:CC:DD:EE:FF", name, -60, tuple(services)).likely_obd is likely


def test_picks_the_veepeak_pair():
    services = [
        FakeService(
            "fff0",
            [
                FakeCharacteristic("fff2", ["write-without-response", "write"]),
                FakeCharacteristic("fff1", ["notify"]),
            ],
        )
    ]
    notify, write = pick_characteristics(services)
    assert (notify.short, write.short) == ("fff1", "fff2")


def test_picks_one_characteristic_that_does_both():
    services = [FakeService("ffe0", [FakeCharacteristic("ffe1", ["notify", "write"])])]
    notify, write = pick_characteristics(services)
    assert notify is write


def test_falls_back_to_any_notify_and_write_pair_outside_standard_services():
    pair = [FakeCharacteristic("be01", ["notify"]), FakeCharacteristic("be02", ["write"])]
    services = [
        FakeService("1800", [FakeCharacteristic("2a00", ["read", "write", "notify"])]),
        FakeService("abcd", [FakeCharacteristic("ab01", ["indicate"])]),
        FakeService("beef", pair),
    ]
    notify, write = pick_characteristics(services)
    assert (notify.short, write.short) == ("be01", "be02")


def test_a_device_without_a_text_link_is_refused_with_what_it_has():
    services = [FakeService("180f", [FakeCharacteristic("2a19", ["read", "notify"])])]
    with pytest.raises(LinkError, match="found: 2a19 read/notify"):
        pick_characteristics(services)


def run(coroutine):
    return asyncio.run(coroutine)


def test_open_elm327_talks_to_the_adapter_over_the_fake_link():
    async def scenario():
        opener = open_elm327("AA:BB:CC:DD:EE:FF", client_class(), find_by_address)
        async with opener as elm:
            version = await elm.setup()
            return version, await elm.read_speed(), elm.link

    FakeBleakClient.instances.clear()
    version, reply, link = run(scenario())
    assert version == "ELM327 v1.5" and speed_from(reply) == 42
    assert link == ("no name (AA:BB:CC:DD:EE:FF), notify fff1, write fff2 without response")
    (client,) = FakeBleakClient.instances
    assert client.writes[0] == ("fff2", b"ATZ\r", False)  # write without response
    assert not client.connected  # leaving the block disconnected


def test_with_response_when_the_characteristic_only_allows_that():
    services = [FakeService("ffe0", [FakeCharacteristic("ffe1", ["notify", "write"])])]

    async def scenario():
        async with open_elm327(None, client_class(services=services), find_by_address) as elm:
            await elm.command("ATRV")

    FakeBleakClient.instances.clear()
    run(scenario())
    assert FakeBleakClient.instances[0].writes == [("ffe1", b"ATRV\r", True)]


def test_a_disconnect_ends_the_waiting_command_at_once():
    class Hangs(FakeElm327Adapter):
        def pieces(self, command):
            return []  # never answers

    async def scenario():
        opener = open_elm327(None, client_class(adapter=Hangs()), find_by_address)
        async with opener as elm:
            client = FakeBleakClient.instances[-1]
            asyncio.get_running_loop().call_later(0.01, client.disconnect_now)
            await elm.read_speed()  # would wait 10 s without the disconnect callback

    with pytest.raises(Elm327Error, match="the adapter disconnected"):
        run(scenario())


def test_ignition_off_over_the_link():
    async def scenario():
        adapter = FakeElm327Adapter(car=lambda t: None)
        async with open_elm327(None, client_class(adapter=adapter), find_by_address) as elm:
            await elm.setup()
            return await elm.read_speed()

    assert run(scenario()).kind == ReplyKind.NO_ANSWER


# --- scanning and finding, with a pretend bleak module ------------------------------------------


def fake_bleak_module(found):
    """A stand-in for `import bleak` whose BleakScanner 'sees' the devices in `found`."""
    calls = []

    class Scanner:
        @staticmethod
        async def discover(timeout, return_adv):
            calls.append(("discover", timeout))
            return {d.address: (d, adv) for d, adv in found}

        @staticmethod
        async def find_device_by_filter(filterfunc, timeout):
            calls.append(("filter", timeout))
            return next((d for d, adv in found if filterfunc(d, adv)), None)

        @staticmethod
        async def find_device_by_address(address, timeout):
            calls.append(("address", address))
            return next((d for d, _ in found if d.address == address), None)

        @staticmethod
        async def find_device_by_name(name, timeout):
            calls.append(("name", name))
            return next((d for d, adv in found if adv.local_name == name), None)

    return types.SimpleNamespace(BleakScanner=Scanner), calls


def device(address, name, rssi=-60, services=()):
    d = types.SimpleNamespace(address=address, name=name)
    adv = types.SimpleNamespace(local_name=name, rssi=rssi, service_uuids=list(services))
    return d, adv


NEARBY = [
    device("11:11:11:11:11:11", "Living room TV", -80),
    device("AA:BB:CC:DD:EE:FF", "VEEPEAK", -48),
    device("22:22:22:22:22:22", None, -70, ["0000180f-0000-1000-8000-00805f9b34fb"]),
]


def test_scan_lists_the_strongest_first(monkeypatch):
    module, _ = fake_bleak_module(NEARBY)
    monkeypatch.setattr(ble_link, "_import_bleak", lambda: module)
    found = run(ble_link.scan(3))
    assert [d.rssi for d in found] == [-48, -70, -80]
    assert found[0] == FoundDevice("AA:BB:CC:DD:EE:FF", "VEEPEAK", -48, ())
    assert [d.likely_obd for d in found] == [True, False, False]
    assert found[1].name == ""  # no name advertised


@pytest.mark.parametrize(
    ("asked", "call"),
    [
        (None, ("filter", 10.0)),  # the first that looks like an OBD adapter
        ("aa:bb:cc:dd:ee:ff", ("address", "AA:BB:CC:DD:EE:FF")),  # case does not matter
        ("VEEPEAK", ("name", "VEEPEAK")),
    ],
)
def test_find_adapter_three_ways(monkeypatch, asked, call):
    module, calls = fake_bleak_module(NEARBY)
    monkeypatch.setattr(ble_link, "_import_bleak", lambda: module)
    found = run(ble_link.find_adapter(asked))
    assert found.address == "AA:BB:CC:DD:EE:FF" and calls == [call]


def test_find_adapter_says_what_to_check(monkeypatch):
    module, _ = fake_bleak_module(NEARBY[:1])
    monkeypatch.setattr(ble_link, "_import_bleak", lambda: module)
    with pytest.raises(LinkError, match="no OBD adapter .* ignition on"):
        run(ble_link.find_adapter(None, timeout_s=1))


def test_without_bleak_installed(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "bleak", None)  # as if bleak were not installed
    with pytest.raises(LinkError, match="bleak is not installed"):
        run(ble_link.scan(1))
    assert Elm327Error in ble_link.link_errors() and OSError in ble_link.link_errors()
