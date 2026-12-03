"""The Bluetooth Low Energy link to the Veepeak OBDCheck BLE, through bleak (Stage 6).

BLE (Bluetooth Low Energy) does not stream bytes like a cable. A device offers SERVICES,
each a group of CHARACTERISTICS: small values with a UUID (Universally Unique IDentifier)
and properties - "write" (we may write to it), "notify" (it sends us each new value by
itself). An ELM327 on BLE is a text cable made of two characteristics:

    we write our command to the WRITE characteristic        "010D\\r"
    the adapter NOTIFIES us its answer, piece by piece      "410D3C\\r\\r>"

Which UUIDs it uses differs between adapters and firmware versions: FFF0 with FFF1 and
FFF2 on many (the Veepeak among them), FFE0 with FFE1 on others. So pick_characteristics()
looks at the properties, not at one hard-coded UUID.

bleak is imported inside the functions, not at the top: the rest of the project and its
tests still run on a computer without bleak or without Bluetooth.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from dms.elm327 import Elm327, Elm327Error

# Names and services that ELM327 adapters on BLE commonly advertise.
NAME_HINTS = ("VEEPEAK", "OBD", "ELM", "VLINK", "V-LINK")
SERVICE_HINTS = ("fff0", "ffe0", "18f0")
# (notify, write) pairs we know, best first. Short form = the 4 hex digits of a 16-bit UUID.
KNOWN_PAIRS = (("fff1", "fff2"), ("ffe1", "ffe1"), ("2af0", "2af1"))
NOTIFY = ("notify", "indicate")
WRITE = ("write-without-response", "write")
BASE_UUID_END = "-0000-1000-8000-00805f9b34fb"  # the Bluetooth base UUID, after the 16 bits
ADDRESS = re.compile(r"^([0-9A-F]{2}:){5}[0-9A-F]{2}$")  # a Bluetooth address: AA:BB:CC:DD:EE:FF
FIND_TIMEOUT_S = 10.0  # how long to scan for the adapter
CONNECT_TIMEOUT_S = 20.0


class LinkError(Elm327Error):
    """No adapter found, not the right kind of device, or bleak / Bluetooth is not usable."""


@dataclass(frozen=True)
class FoundDevice:
    """One device seen while scanning."""

    address: str
    name: str
    rssi: int  # received signal strength in dBm: -40 = very close, -90 = barely there
    services: tuple[str, ...]

    @property
    def likely_obd(self) -> bool:
        return looks_like_obd(self.name, self.services)


def short_uuid(uuid: str) -> str:
    """'0000fff1-0000-1000-8000-00805f9b34fb' -> 'fff1' (16-bit UUIDs live in that template)."""
    uuid = uuid.lower()
    if len(uuid) == 36 and uuid.startswith("0000") and uuid.endswith(BASE_UUID_END):
        return uuid[4:8]
    return uuid


def looks_like_obd(name: str, services: Iterable[str]) -> bool:
    """A name or an advertised service that ELM327 adapters on BLE commonly use."""
    upper = name.upper()
    return any(hint in upper for hint in NAME_HINTS) or any(
        short_uuid(s) in SERVICE_HINTS for s in services
    )


def pick_characteristics(services: Iterable[Any]) -> tuple[Any, Any]:
    """Choose the (notify, write) characteristics of the adapter's text link.

    `services` is what bleak's client.services gives: services with .characteristics, each
    with .uuid and .properties. First a known UUID pair; failing that, the first service
    that has both a characteristic that notifies and one we can write to.
    """
    services = list(services)
    chars = [c for s in services for c in s.characteristics]
    by_uuid = {short_uuid(c.uuid): c for c in chars}
    for notify_uuid, write_uuid in KNOWN_PAIRS:
        notify, write = by_uuid.get(notify_uuid), by_uuid.get(write_uuid)
        if notify is not None and write is not None and _can(notify, NOTIFY) and _can(write, WRITE):
            return notify, write
    for service in services:
        if short_uuid(service.uuid) in ("1800", "1801", "180a"):  # standard: name, info
            continue
        notify = next((c for c in service.characteristics if _can(c, NOTIFY)), None)
        write = next((c for c in service.characteristics if _can(c, WRITE)), None)
        if notify is not None and write is not None:
            return notify, write
    found = ", ".join(f"{short_uuid(c.uuid)} {'/'.join(c.properties)}" for c in chars) or "none"
    raise LinkError(f"no notify + write pair of characteristics - found: {found}")


def _can(characteristic: Any, properties: tuple[str, ...]) -> bool:
    return any(p in characteristic.properties for p in properties)


def _import_bleak() -> Any:
    try:
        import bleak
    except ImportError as error:
        raise LinkError('bleak is not installed - run: pip install -e ".[dev]"') from error
    return bleak


def link_errors() -> tuple[type[Exception], ...]:
    """The errors that mean "the link failed" (not "the program has a bug"), bleak's included."""
    errors: list[type[Exception]] = [Elm327Error, OSError, TimeoutError]
    try:
        from bleak.exc import BleakError
    except ImportError:
        pass
    else:
        errors.append(BleakError)
    return tuple(errors)


async def scan(seconds: float = FIND_TIMEOUT_S) -> list[FoundDevice]:
    """Every BLE device that advertised during `seconds`, the strongest signal first."""
    bleak = _import_bleak()
    found = await bleak.BleakScanner.discover(timeout=seconds, return_adv=True)
    devices = [
        FoundDevice(
            device.address,
            adv.local_name or device.name or "",
            adv.rssi,
            tuple(adv.service_uuids),
        )
        for device, adv in found.values()
    ]
    return sorted(devices, key=lambda d: d.rssi, reverse=True)


async def find_adapter(device: str | None, timeout_s: float = FIND_TIMEOUT_S) -> Any:
    """The adapter to connect to: by address, by exact name, or (None) the first likely one."""
    bleak = _import_bleak()
    scanner = bleak.BleakScanner
    if device is None:
        found = await scanner.find_device_by_filter(
            lambda d, adv: looks_like_obd(adv.local_name or d.name or "", adv.service_uuids),
            timeout=timeout_s,
        )
        what = "no OBD adapter (VEEPEAK, OBD, ELM ... or service FFF0/FFE0)"
    elif ADDRESS.match(device.upper()):
        found = await scanner.find_device_by_address(device.upper(), timeout=timeout_s)
        what = f"no device with address {device.upper()}"
    else:
        found = await scanner.find_device_by_name(device, timeout=timeout_s)
        what = f"no device named {device}"
    if found is None:
        raise LinkError(
            f"{what} within {timeout_s:g} s - ignition on? adapter plugged in (its light on)? "
            "no phone app connected to it?"
        )
    return found


@asynccontextmanager
async def open_elm327(
    device: str | None = None,
    client_class: Any = None,
    finder: Any = find_adapter,
) -> AsyncIterator[Elm327]:
    """Find the adapter, connect, and yield an Elm327 that talks to it over BLE.

        async with open_elm327("AA:BB:CC:DD:EE:FF") as elm:
            await elm.setup()

    Leaving the block disconnects - also after an error. client_class and finder are only
    replaced in tests (tests/fake_bleak.py); normally they are bleak's.
    """
    if client_class is None:
        client_class = _import_bleak().BleakClient
    target = await finder(device)
    elm: Elm327 | None = None

    def on_disconnect(_client: Any) -> None:  # bleak calls this when the link drops
        if elm is not None:
            elm.link_lost("the adapter disconnected")

    async with client_class(
        target, disconnected_callback=on_disconnect, timeout=CONNECT_TIMEOUT_S
    ) as client:
        notify, write = pick_characteristics(client.services)
        # Write without response when we may: faster, and the ELM327 answers anyway.
        with_response = "write-without-response" not in write.properties

        async def send(data: bytes) -> None:
            await client.write_gatt_char(write, data, response=with_response)

        elm = Elm327(send)
        name = getattr(target, "name", None) or "no name"
        address = getattr(target, "address", target)
        how = "with" if with_response else "without"
        elm.link = (
            f"{name} ({address}), notify {short_uuid(notify.uuid)}, "
            f"write {short_uuid(write.uuid)} {how} response"
        )
        received = elm.received  # bleak calls back with (characteristic, bytearray)
        await client.start_notify(notify, lambda _char, data: received(bytes(data)))
        yield elm
