"""A pretend Veepeak: an ELM327 adapter in a scripted car, without Bluetooth (Stage 6).

Like FakeCamera (Stage 1) and the scripted models (Stages 3 and 4), it lets every layer
above it run for real without the hardware: Elm327's setup and parsing, the reader thread
of ObdSpeedSource, obd_check's report. It answers byte for byte as a real ELM327 v1.5 does,
including the details that trip up real code:

    echo of every command until ATE0         "ATE0\\rOK\\r\\r>"
    SEARCHING... before the first answer     "SEARCHING...\\r410D00\\r\\r>"
    answers in pieces of at most 20 bytes    as Bluetooth Low Energy delivers them
    NO DATA while the ignition is off        and ? for a command it does not know

The car behind it is a function: car(t) = the speed in km/h at time t, or None while the
ignition is off.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from dms.elm327 import Elm327

CHUNK_BYTES = 20  # the payload of one BLE notification with the default packet size

Car = Callable[[float], float | None]


def demo_car(t: float) -> float | None:
    """A 40-second trip, repeated: off, idling, a drive up to 60 km/h, braking, parked."""
    t = t % 40.0
    if t < 3.0:
        return None  # ignition off
    if t < 6.0:
        return 0.0  # engine on, parked
    if t < 16.0:
        return round(6.0 * (t - 6.0))  # 0 -> 60 km/h in 10 s
    if t < 28.0:
        return 60.0
    if t < 34.0:
        return round(60.0 - 10.0 * (t - 28.0))  # braking to 0 in 6 s
    return 0.0


class FakeElm327Adapter:
    """Answers commands like an ELM327 v1.5 would. Not async: it only turns text into text."""

    def __init__(
        self,
        car: Car = demo_car,
        clock: Callable[[], float] = time.monotonic,
        sticks: bool = False,
    ) -> None:
        self.car = car
        self.clock = clock
        self.start = clock()
        self.echo = True
        self.searched = False  # the first request to the car prints SEARCHING...
        self.commands: list[str] = []  # everything it received, for tests
        # Update 0.7.10: a cheap copy that STICKS - once the car's computers went to sleep it
        # answers NO DATA forever, even with the engine running again, until ATZ (reset) or
        # ATPC (protocol close). "The car shut off, started again, and the DMS said car off".
        self.sticks = sticks
        self.stuck = False

    def answer(self, command: str) -> str:
        """The full answer to one command, prompt included."""
        command = command.strip().upper().replace(" ", "")
        self.commands.append(command)
        body = self._body(command)
        echo = command + "\r" if self.echo or command == "ATE0" else ""
        if command == "ATE0":
            self.echo = False
        return f"{echo}{body}\r\r>"

    def _body(self, command: str) -> str:
        if command == "ATZ":
            self.echo, self.searched, self.stuck = True, False, False
            return "\r\rELM327 v1.5"
        if command == "ATPC":
            self.searched, self.stuck = False, False
            return "OK"
        if command in ("ATE0", "ATL0", "ATS0", "ATH0", "ATSP0", "ATAT1"):
            return "OK"
        speed = self.car(self.clock() - self.start)
        if command == "ATRV":
            return "12.4V" if speed is None else "14.1V"  # the alternator charges when running
        if command == "010D":
            if speed is None and self.sticks and self.searched:
                self.stuck = True  # the car went to sleep under a connected protocol
            if speed is None or self.stuck:
                return "NO DATA" if self.searched else "SEARCHING...\rUNABLE TO CONNECT"
            searching = "" if self.searched else "SEARCHING...\r"
            self.searched = True
            return f"{searching}410D{round(speed):02X}"
        return "?"

    def pieces(self, command: str) -> list[bytes]:
        """The answer as Bluetooth would deliver it: pieces of at most CHUNK_BYTES."""
        data = self.answer(command).encode("ascii")
        return [data[i : i + CHUNK_BYTES] for i in range(0, len(data), CHUNK_BYTES)]


@asynccontextmanager
async def open_simulated_elm327(
    car: Car = demo_car,
    delay_s: float = 0.1,
    clock: Callable[[], float] = time.monotonic,
    sticks: bool = False,
) -> AsyncIterator[Elm327]:
    """An Elm327 wired to a FakeElm327Adapter, delay_s per answer (a real one: 50 to 150 ms).

    The same shape as ble_link.open_elm327, so obd_check and ObdSpeedSource can use either.
    """
    adapter = FakeElm327Adapter(car, clock, sticks)
    pending: set[asyncio.Task[None]] = set()  # keep a reference, or a task may vanish
    elm: Elm327

    async def write(data: bytes) -> None:
        async def deliver() -> None:
            await asyncio.sleep(delay_s)
            for piece in adapter.pieces(data.decode("ascii")):
                elm.received(piece)

        # Like a real link: write returns at once, the answer arrives later by itself.
        task = asyncio.get_running_loop().create_task(deliver())
        pending.add(task)
        task.add_done_callback(pending.discard)

    elm = Elm327(write)
    elm.link = "simulated adapter (no Bluetooth)"
    try:
        yield elm
    finally:
        for task in pending:
            task.cancel()
