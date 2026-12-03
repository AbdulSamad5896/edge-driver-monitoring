"""The ELM327 adapter on a USB cable: a serial port instead of Bluetooth (wired OBD update).

The Veepeak (Bluetooth Low Energy) sometimes did not connect and sometimes missed answers,
so the car now has a wired adapter: an ELM327 chip behind a CH340 USB-to-serial chip. To
Linux it is a SERIAL PORT, /dev/ttyUSB0: bytes go out on one wire and come back on another,
at an agreed speed - the BAUD RATE (bits per second). Everything above the bytes stays the
same: elm327.py sends "010D\\r" and parses "410D3C\\r\\r>", exactly as over Bluetooth.

    elm327.Elm327 (the text: commands, answers)          - unchanged since Stage 6
         | write(bytes)                ^ received(bytes)
         v                             |
    serial_link.py: pyserial port + a reader thread     - NEW (ble_link.py does this for BLE)
         |
    CH340 USB-serial chip -> ELM327 chip -> the car's OBD-II port (HS-CAN)

Three things a real USB adapter needs that Bluetooth did not:

    1. Which port? Linux numbers serial ports in the order they appear: ttyUSB0 today can be
       ttyUSB1 tomorrow. /dev/serial/by-id/ holds names that stay the same (made from the
       chip's maker and model), and the guide adds /dev/obd with a udev rule. find_ports()
       looks in that order.
    2. Which baud rate? An ELM327 talks at ONE speed, set in the factory: 38400 for most
       copies, 9600 for old ones, 115200 or more for some. At the wrong speed it hears noise
       and answers noise. detect_baud() tries each until the chip says "ELM327" (to ATI,
       "identify yourself").
    3. Unplugged? A pulled cable makes read() fail. The reader thread then tells Elm327
       that the link is gone; ObdSpeedSource reconnects, as it does for Bluetooth.

pyserial (`import serial`) is the standard Python library for serial ports. Its read()
WAITS (up to `timeout`), so it runs in its own thread; what it reads is handed to the
asyncio event loop with call_soon_threadsafe - the only safe way into another thread's loop.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dms.ble_link import LinkError
from dms.elm327 import PROMPT, Elm327, clean_lines

PORT_VARIABLE = "DMS_OBD_PORT"  # your adapter's port, saved once: export DMS_OBD_PORT=/dev/obd
UDEV_NAME = Path("/dev/obd")  # the name the guide's udev rule gives the adapter
BY_ID = Path("/dev/serial/by-id")  # stable names, made by Linux from the chip's maker and model
PLAIN_PORTS = ("/dev/ttyUSB0", "/dev/ttyUSB1", "/dev/ttyACM0")  # USB-serial chips, in order
# The speeds to try, most common first. 38400: the ELM327 default; 9600: v1.0 copies;
# 115200 and up: some newer copies; 57600 between.
BAUD_RATES = (38400, 9600, 115200, 57600, 230400)
PROBE_TIMEOUT_S = 1.0  # how long to wait for the chip's answer at one baud rate
READ_TIMEOUT_S = 0.1  # the reader thread's read() returns at least this often


def _import_serial() -> Any:
    try:
        import serial
    except ImportError as error:  # pragma: no cover - it is a dependency since this update
        raise LinkError('pyserial is not installed - run: pip install -e ".[dev]"') from error
    return serial


def saved_port() -> str | None:
    """The adapter's port saved in the environment variable, or None (= look for it)."""
    return os.environ.get(PORT_VARIABLE) or None


def find_ports(udev: Path = UDEV_NAME, by_id: Path = BY_ID) -> list[str]:
    """Every port that may be the adapter, the most stable names first."""
    found = []
    if udev.exists():
        found.append(str(udev))
    if by_id.is_dir():
        found += sorted(str(p) for p in by_id.iterdir())
    found += [p for p in PLAIN_PORTS if Path(p).exists()]
    return found


def choose_port(port: str | None) -> str:
    """--obd-port, else $DMS_OBD_PORT, else the first port find_ports() sees."""
    chosen = port or saved_port()
    if chosen:
        return chosen
    found = find_ports()
    if not found:
        raise LinkError(
            "no USB serial port found - is the adapter's USB cable plugged into the Pi? "
            "(python -m dms.obd_check --list-ports)"
        )
    return found[0]


def describe_port(port: str) -> str:
    """'/dev/obd (= /dev/ttyUSB0)' - the name, and what it points to if it is a link."""
    real = os.path.realpath(port)
    return port if real == port else f"{port} (= {real})"


def drain(ser: Any, quiet_s: float = 0.25, max_s: float = 1.5) -> bytes:
    """Read and throw away whatever arrives, until the line has been quiet for quiet_s."""
    end = time.monotonic() + max_s
    last = time.monotonic()
    data = b""
    while time.monotonic() < end and time.monotonic() - last < quiet_s:
        piece = ser.read(ser.in_waiting or 1)  # what is there, or wait for 1 byte (timeout)
        if piece:
            data += piece
            last = time.monotonic()
    return data


def read_name(ser: Any, timeout_s: float) -> str | None:
    """Read until a line with "ELM" and the prompt after it - or the timeout. The name."""
    end = time.monotonic() + timeout_s
    text = ""
    while time.monotonic() < end:
        text += ser.read(ser.in_waiting or 1).decode("ascii", errors="replace")
        at = text.upper().rfind("ELM")
        if at >= 0 and PROMPT in text[at:]:
            lines = clean_lines(text[: text.index(PROMPT, at)])
            return next((line for line in lines if "ELM" in line.upper()), None)
    return None


def open_port(serial_module: Any, port: str, baud: int) -> Any:
    """Open the port at one baud rate - with a clear message for the two usual problems."""
    try:
        return serial_module.Serial(
            port, baud, timeout=READ_TIMEOUT_S, write_timeout=1.0, exclusive=True
        )
    except serial_module.SerialException as error:
        text = str(error)
        if "Permission denied" in text or "Errno 13" in text:
            raise LinkError(
                f"no permission to open {port} - add yourself to the dialout group: "
                "sudo usermod -aG dialout $USER, then log out and in again"
            ) from error
        if "No such file" in text or "Errno 2" in text:
            raise LinkError(
                f"{port} does not exist - is the USB cable plugged in? "
                "(python -m dms.obd_check --list-ports)"
            ) from error
        if "busy" in text.lower() or "lock" in text.lower() or "Errno 16" in text:
            raise LinkError(
                f"{port} is in use by another program - is a second DMS still running? "
                "(pkill -f dms.driver_monitor)"
            ) from error
        raise LinkError(f"cannot open {port}: {text}") from error


def detect_baud(
    serial_module: Any,
    port: str,
    rates: tuple[int, ...] = BAUD_RATES,
    timeout_s: float = PROBE_TIMEOUT_S,
) -> tuple[Any, int, str]:
    """Open the port at the rate the chip answers on. Returns (open port, baud, its name).

    At each rate: a lone carriage return first - it ends any half-received garbage from
    an earlier wrong rate (a real ELM327 then repeats its last command, so whatever comes
    back is drained and thrown away). Then ATI - "identify": a real ELM327 answers with its
    name, e.g. "ELM327 v1.5". At a wrong rate the answer is noise, or nothing.
    """
    for baud in rates:
        ser = open_port(serial_module, port, baud)
        try:
            ser.reset_input_buffer()
            ser.write(b"\r")
            drain(ser)
            ser.write(b"ATI\r")
            name = read_name(ser, timeout_s)
        except (serial_module.SerialException, OSError) as error:
            ser.close()
            raise LinkError(f"{port} failed while testing {baud} baud: {error}") from error
        if name is not None:
            return ser, baud, name
        ser.close()
    tried = ", ".join(str(r) for r in rates)
    raise LinkError(
        f"no ELM327 answered on {port} at {tried} baud - is the adapter plugged into the "
        "car's OBD port (its light on)? The USB cable alone does not power the ELM327 chip"
    )


@asynccontextmanager
async def open_serial_elm327(
    port: str | None = None,
    serial_module: Any = None,
    rates: tuple[int, ...] = BAUD_RATES,
) -> AsyncIterator[Elm327]:
    """Find the port and its baud rate, start the reader thread, and yield an Elm327.

        async with open_serial_elm327("/dev/obd") as elm:
            await elm.setup()

    The same shape as ble_link.open_elm327, so ObdSpeedSource and obd_check use either.
    Leaving the block stops the reader thread and closes the port - also after an error.
    serial_module is only replaced in tests; normally it is pyserial.
    """
    serial_module = serial_module or _import_serial()
    port = choose_port(port)
    loop = asyncio.get_running_loop()
    # Opening and probing WAIT (up to a few seconds): in a worker thread, not in the loop.
    ser, baud, name = await asyncio.to_thread(detect_baud, serial_module, port, rates)
    stop = threading.Event()
    elm: Elm327

    async def write(data: bytes) -> None:
        try:
            await asyncio.to_thread(ser.write, data)
        except (serial_module.SerialException, OSError) as error:
            elm.link_lost(f"writing to {port} failed: {error}")

    def reader() -> None:
        """The reader thread: hand every byte that arrives to the event loop."""
        while not stop.is_set():
            try:
                data = ser.read(ser.in_waiting or 1)
            except (serial_module.SerialException, OSError, TypeError) as error:
                if not stop.is_set():  # unplugged - not us closing the port
                    loop.call_soon_threadsafe(elm.link_lost, f"the USB adapter is gone ({error})")
                return
            if data:
                loop.call_soon_threadsafe(elm.received, data)

    elm = Elm327(write)
    elm.link = f"USB {describe_port(port)} at {baud} baud ({name})"
    thread = threading.Thread(target=reader, name="obd-serial-reader", daemon=True)
    thread.start()
    try:
        yield elm
    finally:
        stop.set()
        thread.join(timeout=1.0)
        ser.close()
