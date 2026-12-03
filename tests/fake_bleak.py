"""Pretend bleak objects for the tests of ble_link.py: a BLE adapter without Bluetooth.

They have exactly the parts of bleak that ble_link.py uses - services with characteristics
(.uuid, .properties), start_notify, write_gatt_char, the disconnected callback - and pass
every write to a FakeElm327Adapter, whose answer comes back as notifications of at most
20 bytes, a moment later, as on a real link.
"""

import asyncio
from dataclasses import dataclass, field

from dms.simulated_obd import FakeElm327Adapter

BASE = "0000{}-0000-1000-8000-00805f9b34fb"


@dataclass
class FakeCharacteristic:
    short: str
    properties: list[str]

    @property
    def uuid(self):
        return BASE.format(self.short)


@dataclass
class FakeService:
    short: str
    characteristics: list[FakeCharacteristic] = field(default_factory=list)

    @property
    def uuid(self):
        return BASE.format(self.short)


def veepeak_services():
    """What a Veepeak OBDCheck BLE offers: the standard services, and FFF0 with FFF1/FFF2."""
    return [
        FakeService("1800", [FakeCharacteristic("2a00", ["read"])]),  # Generic Access
        FakeService(
            "fff0",
            [
                FakeCharacteristic("fff1", ["read", "notify"]),
                FakeCharacteristic("fff2", ["read", "write-without-response", "write"]),
            ],
        ),
    ]


class FakeBleakClient:
    """Used as client_class=... in open_elm327(). One instance per connection."""

    instances: list["FakeBleakClient"] = []

    def __init__(self, target, disconnected_callback=None, timeout=10.0, *, adapter=None,
                 services=None):  # fmt: skip
        self.target, self.timeout = target, timeout
        self.on_disconnect = disconnected_callback
        self.adapter = adapter or FakeElm327Adapter(car=lambda t: 42.0)
        self.services = services if services is not None else veepeak_services()
        self.notify_callback = None
        self.writes = []  # (characteristic short uuid, bytes, response)
        self.connected = False
        FakeBleakClient.instances.append(self)

    async def __aenter__(self):
        self.connected = True
        return self

    async def __aexit__(self, *exc):
        self.disconnect_now()

    def disconnect_now(self):
        if self.connected:
            self.connected = False
            if self.on_disconnect is not None:
                self.on_disconnect(self)

    async def start_notify(self, characteristic, callback):
        self.notify_callback = (characteristic, callback)

    async def write_gatt_char(self, characteristic, data, response=None):
        if not self.connected:
            raise OSError("not connected")
        self.writes.append((characteristic.short, bytes(data), response))
        loop = asyncio.get_running_loop()
        notify, callback = self.notify_callback
        for n, piece in enumerate(self.adapter.pieces(bytes(data).decode())):
            # bleak hands over a bytearray; deliver a moment later, piece by piece
            loop.call_later(0.001 * (n + 1), callback, notify, bytearray(piece))


def client_class(**options):
    """A FakeBleakClient class with fixed extra options (an adapter, other services)."""

    def make(target, disconnected_callback=None, timeout=10.0):
        return FakeBleakClient(target, disconnected_callback, timeout, **options)

    return make


async def find_by_address(device):
    return device or "AA:BB:CC:DD:EE:FF"
