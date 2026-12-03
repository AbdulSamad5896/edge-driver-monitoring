"""Talk to an ELM327 OBD-II adapter - the chip inside the Veepeak OBDCheck BLE (Stage 6).

The car's computers speak OBD-II (On-Board Diagnostics, version 2) on wires in the
diagnostic port. The ELM327 chip turns that into simple TEXT: we send a command ending in a
carriage return, it answers with text and then a ">" prompt that means "ready for the next".

    we send      010D\\r                    mode 01 (current data), PID 0D (vehicle speed)
    it answers   410D3C\\r\\r>               41 = answer to mode 01, 0D = speed, 3C = 60 km/h

Commands starting with AT talk to the chip itself (ATZ = reset); everything else is sent
to the car. This file knows the text and nothing about Bluetooth: Elm327 gets a `write`
function to send bytes, and whoever receives bytes calls received(). ble_link.py connects
it to Bluetooth Low Energy; simulated_obd.py connects it to a pretend adapter for tests.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum

PROMPT = ">"  # the adapter is ready for the next command
SETUP_COMMANDS = (
    "ATZ",  # reset the chip; it answers with its name and version, e.g. ELM327 v1.5
    "ATE0",  # echo off: do not repeat our command back to us
    "ATL0",  # linefeeds off: lines end with a carriage return only
    "ATS0",  # spaces off: 410D3C instead of 41 0D 3C
    "ATH0",  # headers off: no CAN address (7E8 ...) in front of the answer
    "ATSP0",  # protocol 0 = automatic: find out which of the OBD-II protocols the car uses
)
SPEED_REQUEST = "010D"  # mode 01, PID 0D: vehicle speed, one byte, 0 to 255 km/h
# Two-models update: while it searches the car's protocol (ATSP0), a copy of the ELM327 may
# print the answer to its own probe 0100 ("which PIDs do you support?") instead of ours.
# Drive 5 had one: '4100BE1FB810'. Not an error - the next request gets the speed.
SEARCH_PROBE_ANSWER = "4100"
VOLTAGE_REQUEST = "ATRV"  # read voltage: the battery at the OBD port, measured by the chip

AT_TIMEOUT_S = 2.0  # a command to the chip itself answers in milliseconds
RESET_TIMEOUT_S = 4.0  # ATZ restarts the chip: about a second, slower on some copies
CAR_TIMEOUT_S = 10.0  # the first request to the car may search all protocols ("SEARCHING...")

# Answers that mean "the adapter works, but no computer in the car answered". With the
# ignition off the car's computers sleep, so this is what a parked car says.
NO_ANSWER_TEXTS = ("NO DATA", "UNABLE TO CONNECT", "BUS INIT", "CAN ERROR", "BUS ERROR")


class Elm327Error(Exception):
    """The adapter did not answer in time, answered nonsense, or the link to it is gone."""


class ReplyKind(StrEnum):
    DATA = "data"  # the car answered the question we asked
    NO_ANSWER = "no answer"  # the adapter answered for the car: nobody there (ignition off)
    ERROR = "error"  # the adapter did not understand, or something went wrong on the way


@dataclass(frozen=True)
class Reply:
    """One answer to one request to the car."""

    kind: ReplyKind
    data: bytes = b""  # the value bytes after "41 0D" (for speed: one byte)
    text: str = ""  # the cleaned answer, for messages and --raw

    @property
    def search_probe(self) -> bool:
        """The adapter's own protocol-search answer (4100...) instead of ours: harmless."""
        compact = self.text.replace(" ", "").upper()
        return self.kind == ReplyKind.ERROR and compact.startswith(SEARCH_PROBE_ANSWER)


def clean_lines(raw: str) -> list[str]:
    """The lines of one raw answer, without empty lines, the prompt or SEARCHING...

    The adapter separates lines with carriage returns (\\r), sometimes followed by line
    feeds (\\n), and some copies add NUL bytes (\\x00). None of that carries information.
    """
    text = raw.replace("\x00", "").replace("\n", "\r").replace(PROMPT, "")
    lines = [line.strip() for line in text.split("\r")]
    return [line for line in lines if line and not line.upper().startswith("SEARCHING")]


def parse_pid_reply(raw: str, request: str) -> Reply:
    """Turn the raw answer to a mode 01 request such as 010D into a Reply.

    The answer starts with the mode plus 0x40 (01 -> 41) and the PID (0D), then the data
    bytes as hexadecimal text. Several computers in a car may answer; the first one counts.
    """
    lines = clean_lines(raw)
    text = " ".join(lines).upper()
    expected = f"4{request[1]}{request[2:4]}".upper()  # "010D" -> "410D"
    for line in lines:
        compact = line.replace(" ", "").upper()
        if not compact.startswith(expected):
            continue
        payload = compact[len(expected) :]
        try:
            data = bytes.fromhex(payload)
        except ValueError:  # an odd number of digits, or not hexadecimal: a broken line
            continue
        if data:
            return Reply(ReplyKind.DATA, data, text)
    if any(marker in text for marker in NO_ANSWER_TEXTS):
        return Reply(ReplyKind.NO_ANSWER, text=text)
    return Reply(ReplyKind.ERROR, text=text or "(empty answer)")


def speed_from(reply: Reply) -> int:
    """PID 0D: the first data byte IS the speed in km/h (0 to 255), no formula needed."""
    if reply.kind != ReplyKind.DATA or not reply.data:
        raise ValueError(f"not a speed: {reply.text}")
    return reply.data[0]


def parse_voltage(raw: str) -> float | None:
    """The answer to ATRV, such as '12.6V', as a number of volts (None if it is not one)."""
    for line in clean_lines(raw):
        try:
            return float(line.rstrip("V"))
        except ValueError:
            continue
    return None


class ReplyAssembler:
    """Collects the pieces that arrive until a whole answer (up to the prompt) is there.

    Bluetooth Low Energy carries at most about 20 bytes per notification, so one answer
    such as "SEARCHING...\\r410D3C\\r\\r>" arrives in two or three pieces - and a piece may
    end in the middle of a line. Only the prompt says "this answer is complete".
    """

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, data: bytes) -> list[str]:
        """Add one piece; return every answer it completed (usually none or one)."""
        self._buffer += data.decode("ascii", errors="replace")
        answers = []
        while PROMPT in self._buffer:
            answer, self._buffer = self._buffer.split(PROMPT, 1)
            answers.append(answer)
        return answers


class Elm327:
    """One ELM327 adapter behind any link that can send bytes and deliver what comes back.

    Use it inside a running asyncio event loop:

        elm = Elm327(write)          # write(bytes) sends to the adapter
        ... the link calls elm.received(piece) for every piece that arrives ...
        await elm.setup()            # reset and configure the chip
        reply = await elm.read_speed()

    One command at a time: the ELM327 cannot take a second command before its prompt.
    """

    def __init__(self, write: Callable[[bytes], Awaitable[None]]) -> None:
        self._write = write
        self._assembler = ReplyAssembler()
        self._answers: asyncio.Queue[str | None] = asyncio.Queue()  # None = the link is gone
        self._lost: str | None = None
        self.version = ""  # what ATZ said, e.g. "ELM327 v1.5"
        self.link = ""  # set by whoever made the link: which device, which characteristics

    # --- called by the link ------------------------------------------------------------

    def received(self, data: bytes) -> None:
        """A piece of text arrived from the adapter."""
        for answer in self._assembler.feed(data):
            self._answers.put_nowait(answer)

    def link_lost(self, reason: str) -> None:
        """The connection broke: wake up a command that is waiting, and refuse new ones."""
        self._lost = reason
        self._answers.put_nowait(None)

    # --- commands ----------------------------------------------------------------------

    async def command(self, text: str, timeout_s: float = AT_TIMEOUT_S) -> str:
        """Send one command and wait for its whole answer (without the prompt)."""
        if self._lost is not None:
            raise Elm327Error(f"the link is gone ({self._lost})")
        while not self._answers.empty():  # a late answer to an earlier command: not ours
            if self._answers.get_nowait() is None:
                raise Elm327Error(f"the link is gone ({self._lost})")
        await self._write((text + "\r").encode("ascii"))
        try:
            answer = await asyncio.wait_for(self._answers.get(), timeout_s)
        except TimeoutError:
            raise Elm327Error(f"no answer to {text} within {timeout_s:g} s") from None
        if answer is None:
            raise Elm327Error(f"the link is gone ({self._lost})")
        return answer

    async def setup(self) -> str:
        """Reset and configure the chip (SETUP_COMMANDS). Returns its version text."""
        for command in SETUP_COMMANDS:
            if command == "ATZ":
                answer = await self.command(command, RESET_TIMEOUT_S)
                lines = clean_lines(answer)
                self.version = next((ln for ln in lines if "ELM" in ln.upper()), "unknown chip")
                continue
            # With the echo still on (before ATE0), the first line is our own command.
            lines = clean_lines(await self.command(command))
            if "OK" not in (line.upper() for line in lines):
                raise Elm327Error(f"{command} answered {' '.join(lines) or 'nothing'}, not OK")
        return self.version

    async def read_speed(self) -> Reply:
        """Ask the car for its speed (PID 0D)."""
        return parse_pid_reply(await self.command(SPEED_REQUEST, CAR_TIMEOUT_S), SPEED_REQUEST)

    async def read_voltage(self) -> float | None:
        """The battery voltage at the OBD port: about 12.6 V parked, 13.5 to 14.7 V running."""
        return parse_voltage(await self.command(VOLTAGE_REQUEST))
