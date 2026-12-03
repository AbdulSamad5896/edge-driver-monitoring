"""Safe shutdown when the car's power goes (step 5): watch the Waveshare UPS HAT (E).

    python -m dms.ups_watch --once        read the UPS once and print it (changes nothing)
    python -m dms.ups_watch --dry-run     watch, and SAY what it would do (changes nothing)
    python -m dms.ups_watch --watch       the service (dms-ups.service): watch and act
    sudo .venv/bin/python -m dms.ups_watch --shutdown
                                          0.9.9 part 3: the safe shutdown by hand (only on
                                          batteries - with car power on it says why not)

In the car the Pi gets its power from the car's USB socket through the UPS HAT. When the
car is switched off, the USB-C power ("VBUS") goes and the Pi runs on the four 21700
batteries. This program notices that and ends everything cleanly:

    every second   read the UPS over I2C (address 0x2D, Waveshare's register manual):
                     0x02 bit 5    1 = USB-C (VBUS) powered, 0 = not powered
                     0x10-0x11     VBUS voltage, mV
                     0x20-0x25     battery voltage (mV), current (mA, + charge, - discharge),
                                   remaining percentage
    power gone     ONLY when three readings agree, for 10 s in a row:
                     bit 5 says "not powered", the VBUS voltage is below 4.5 V, AND the
                     batteries are giving current (below -50 mA, read by the battery's own
                     fuel-gauge chip) - one misread never shuts the Pi down, and a short
                     dip (e.g. while the car starts) changes nothing
    then           1. stop the drive: SIGTERM to dms.driver_monitor - it saves every file,
                      as with pkill (its road program and video stop with it); wait <= 90 s
                   2. sync - every file written to the SSD
                   3. write 0x55 to register 0x01: the UPS cuts the Pi's power about 30 s
                      later, and switches it on again when USB-C power comes back - so the
                      next time the car is switched on, the Pi starts by itself
                   4. systemctl poweroff - a clean shutdown (takes ~10 s, well inside the 30 s)
                   (car power back while the drive was saving: systemctl reboot instead of
                   3 and 4 - the Pi restarts and a new drive starts)
    battery low    5 % or less while not powered: the same at once (the UPS itself cuts the
                   power about 60 s later anyway)

Safety rules:
  * ARMED only after USB-C power was seen at least once since this program started. A Pi
    started at home on its batteries alone is never shut down by this program.
  * Errors reading the UPS never count as "power gone".
  * --dry-run and --once never act. Switch the service off: ./scripts/autostart.sh off

Needs I2C switched on (sudo raspi-config nonint do_i2c 0) and runs as root (the service),
because only root may shut the Pi down.
"""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ADDRESS = 0x2D
REG_POWER_OFF = 0x01
POWER_OFF_VALUE = 0x55
REG_CHARGING = 0x02
VBUS_POWERED_BIT = 0x20  # bit 5
REG_COMMS = 0x03
REG_VBUS = 0x10  # voltage, current, power: 3 x 2 bytes (low byte first)
REG_BATTERY = 0x20  # voltage, current (signed), percentage: 3 x 2 bytes

VBUS_PRESENT_MV = 4500  # USB-C gives ~5000-5200 mV; below 4.5 V it is gone
DISCHARGING_MA = -50  # the Pi on batteries alone draws hundreds of mA from them
LOST_FOR_S = 10.0
LOW_BATTERY_PCT = 5
STOP_WAIT_S = 90.0
DRIVE_PATTERN = "dms.driver_monitor"


class UpsError(Exception):
    pass


# ---------------------------------------------------------------------------------------
# Talking to the UPS: Linux I2C
# ---------------------------------------------------------------------------------------


class _Msg(ctypes.Structure):
    _fields_ = [
        ("addr", ctypes.c_uint16),
        ("flags", ctypes.c_uint16),
        ("len", ctypes.c_uint16),
        ("buf", ctypes.POINTER(ctypes.c_uint8)),
    ]


class _RdWr(ctypes.Structure):
    _fields_ = [("msgs", ctypes.POINTER(_Msg)), ("nmsgs", ctypes.c_uint32)]


I2C_RDWR = 0x0707
I2C_M_RD = 0x0001


class I2cBus:
    """/dev/i2c-N with combined write-then-read transfers (as smbus' block read does)."""

    def __init__(self, bus: int = 1, address: int = ADDRESS) -> None:
        self.path = f"/dev/i2c-{bus}"
        self.address = address
        try:
            self.fd = os.open(self.path, os.O_RDWR)
        except OSError as error:
            raise UpsError(
                f"cannot open {self.path} ({error.strerror}) - is I2C on? "
                "sudo raspi-config nonint do_i2c 0"
            ) from error

    def read(self, register: int, count: int) -> bytes:
        out_buf = (ctypes.c_uint8 * 1)(register)
        in_buf = (ctypes.c_uint8 * count)()
        msgs = (_Msg * 2)(
            _Msg(self.address, 0, 1, out_buf),
            _Msg(self.address, I2C_M_RD, count, in_buf),
        )
        try:
            fcntl.ioctl(self.fd, I2C_RDWR, _RdWr(msgs, 2))
        except OSError as error:
            raise UpsError(f"I2C read 0x{register:02x}: {error.strerror}") from error
        return bytes(in_buf)

    def write(self, register: int, value: int) -> None:
        buf = (ctypes.c_uint8 * 2)(register, value)
        msgs = (_Msg * 1)(_Msg(self.address, 0, 2, buf))
        try:
            fcntl.ioctl(self.fd, I2C_RDWR, _RdWr(msgs, 1))
        except OSError as error:
            raise UpsError(f"I2C write 0x{register:02x}: {error.strerror}") from error

    def close(self) -> None:
        os.close(self.fd)


@dataclass(frozen=True)
class UpsReading:
    vbus_powered: bool  # register 0x02 bit 5
    charging: bool  # register 0x02 bit 7
    vbus_mv: int
    vbus_ma: int
    battery_mv: int
    battery_ma: int  # + charging, - discharging
    battery_pct: int
    charger_talking: bool = True  # register 0x03 bit 0 (the IP2368 charge chip)

    @property
    def power_present(self) -> bool:
        """USB-C power is there unless ALL THREE say it is gone: the bit, the voltage, and
        the batteries giving current."""
        return (
            self.vbus_powered
            or self.vbus_mv >= VBUS_PRESENT_MV
            or self.battery_ma >= DISCHARGING_MA
        )

    def line(self) -> str:
        power = "car power ON" if self.power_present else "car power OFF (on batteries)"
        return (
            f"{power}: USB-C {self.vbus_mv / 1000:.2f} V {self.vbus_ma} mA "
            f"(bit {'1' if self.vbus_powered else '0'}); battery {self.battery_pct} %, "
            f"{self.battery_mv / 1000:.2f} V, {self.battery_ma:+d} mA"
            f"{', charging' if self.charging else ''}"
            f"{'' if self.charger_talking else ' (charge chip asleep)'}"
        )


def _u16(data: bytes, i: int) -> int:
    return data[i] | (data[i + 1] << 8)


def _s16(data: bytes, i: int) -> int:
    value = _u16(data, i)
    return value - 0x10000 if value & 0x8000 else value


def read_ups(bus: Any) -> UpsReading:
    """One reading. UpsError if the UPS does not answer or its battery fuel-gauge chip
    (BQ4050, register 0x03 bit 1) is not talking: the battery numbers would be old."""
    comms = bus.read(REG_COMMS, 1)[0]
    if comms & 0x02 == 0:
        raise UpsError(f"the UPS's battery chip is not talking (register 0x03 = 0x{comms:02x})")
    state = bus.read(REG_CHARGING, 1)[0]
    vbus = bus.read(REG_VBUS, 6)
    battery = bus.read(REG_BATTERY, 6)
    return UpsReading(
        vbus_powered=bool(state & VBUS_POWERED_BIT),
        charging=bool(state & 0x80),
        vbus_mv=_u16(vbus, 0),
        vbus_ma=_u16(vbus, 2),
        battery_mv=_u16(battery, 0),
        battery_ma=_s16(battery, 2),
        battery_pct=_u16(battery, 4),
        charger_talking=bool(comms & 0x01),
    )


# ---------------------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------------------


class PowerRule:
    """Decides when to shut down. update() once a second; True = shut down now."""

    def __init__(self, lost_for_s: float = LOST_FOR_S, low_pct: int = LOW_BATTERY_PCT) -> None:
        self.lost_for_s, self.low_pct = lost_for_s, low_pct
        self.armed = False  # USB-C power seen at least once
        self.lost_since: float | None = None
        self.reason = ""

    def update(self, now: float, reading: UpsReading | None) -> bool:
        if reading is None:  # a read error: never counts
            return False
        if reading.power_present:
            self.armed = True
            self.lost_since = None
            return False
        if not self.armed:
            return False
        if self.lost_since is None:
            self.lost_since = now
        if reading.battery_pct <= self.low_pct:
            self.reason = f"battery at {reading.battery_pct} %"
            return True
        if now - self.lost_since >= self.lost_for_s:
            self.reason = f"car power off for {now - self.lost_since:.0f} s"
            return True
        return False


# ---------------------------------------------------------------------------------------
# The actions
# ---------------------------------------------------------------------------------------


def drive_pids(proc: Path = Path("/proc"), pattern: str = DRIVE_PATTERN) -> list[int]:
    """The running driver monitors (their command line contains dms.driver_monitor)."""
    pids = []
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            words = (entry / "cmdline").read_bytes().decode(errors="replace").split("\0")
        except OSError:
            continue
        # a python running "-m dms.driver_monitor" - never a grep, an editor or a log tail
        if not Path(words[0]).name.startswith("python") or "-m" not in words:
            continue
        module = words.index("-m") + 1
        if module < len(words) and words[module] == pattern:
            pids.append(int(entry.name))
    return pids


def stop_drive(
    say: Callable[[str], None],
    pids: Callable[[], list[int]] = drive_pids,
    kill: Callable[[int, int], None] = os.kill,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    wait_s: float = STOP_WAIT_S,
) -> bool:
    """SIGTERM to every driver monitor, then wait until they are gone (they save their
    files first). True = all ended in time."""
    running = pids()
    if not running:
        say("no drive running")
        return True
    for pid in running:
        try:
            kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    say(f"asked the drive to stop and save (SIGTERM to {', '.join(map(str, running))})")
    deadline = clock() + wait_s
    while clock() < deadline:
        if not pids():
            say("the drive ended - its files are saved")
            return True
        sleep(0.5)
    say(f"the drive did not end within {wait_s:.0f} s - shutting down anyway")
    return False


def shut_down(
    bus: Any,
    say: Callable[[str], None],
    run: Callable[[list[str]], Any] = subprocess.run,
    stop: Callable[[Callable[[str], None]], bool] = stop_drive,
) -> None:
    stop(say)
    run(["sync"])
    say("files synced to the disk")
    try:
        back = read_ups(bus).power_present
    except UpsError:
        back = False
    if back:  # the car was switched on again while the drive was saving
        say("car power is back - restarting the Pi instead (a new drive starts)")
        run(["systemctl", "reboot"])
        return
    try:
        bus.write(REG_POWER_OFF, POWER_OFF_VALUE)
        say("UPS told: cut the power in ~30 s, switch on again when car power returns")
    except UpsError as error:  # the clean shutdown still happens
        say(f"could not tell the UPS ({error}) - the Pi halts, power stays on")
    say("shutting down now")
    run(["systemctl", "poweroff"])


# ---------------------------------------------------------------------------------------
# The program
# ---------------------------------------------------------------------------------------


def watch(
    bus: Any,
    dry_run: bool,
    say: Callable[[str], None],
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    act: Callable[[], None] | None = None,
    max_loops: int | None = None,
) -> int:
    rule = PowerRule()
    last_state: bool | None = None
    errors = 0
    loops = 0
    while max_loops is None or loops < max_loops:
        loops += 1
        now = clock()
        try:
            reading: UpsReading | None = read_ups(bus)
            if errors:
                say(f"UPS answering again (after {errors} failed reads)")
            errors = 0
        except UpsError as error:
            reading = None
            errors += 1
            if errors in (1, 10) or errors % 300 == 0:
                say(f"UPS read failed ({error}) - not counted as power loss")
        shown = reading is not None and reading.power_present != last_state
        if reading is not None and dry_run and loops % 5 == 1:
            shown = True  # the dry run shows a reading every 5 s
        if shown and reading is not None:
            last_state = reading.power_present
            note = "" if rule.armed or reading.power_present else " (not armed: never seen on)"
            say(reading.line() + note)
        if rule.update(now, reading):
            say(f"POWER LOSS: {rule.reason}")
            if dry_run:
                say("--dry-run: would stop the drive, sync, tell the UPS and shut down")
                rule = PowerRule()
                rule.armed = True
            else:
                (act or (lambda: shut_down(bus, say)))()
                return 0
        sleep(1.0)
    return 0


def shutdown_now(
    bus: Any, say: Callable[[str], None], act: Callable[[], None] | None = None
) -> int:
    """0.9.9 part 3: the safe shutdown by hand - the same steps as a power loss, so the UPS
    switches the Pi on again with the car. Never with car power ON: the UPS would restart
    the Pi about a minute later (Waveshare), and a plain poweroff would leave it off for
    good (it does not restart when power comes back). Switch the car off instead."""
    try:
        reading = read_ups(bus)
    except UpsError as error:
        say(f"ERROR: {error} - nothing done")
        return 1
    say(reading.line())
    if reading.power_present:
        say("NOT shut down: car power is ON - the Pi would start again in about a minute.")
        say("Switch the car off (or pull the USB-C cable): it then shuts down by itself.")
        return 1
    (act or (lambda: shut_down(bus, say)))()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m dms.ups_watch",
        description="Safe shutdown when the car's power goes (Waveshare UPS HAT E).",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true", help="read once, print, change nothing")
    mode.add_argument("--dry-run", action="store_true", help="watch, say what it would do")
    mode.add_argument("--watch", action="store_true", help="watch and act (the service)")
    mode.add_argument(
        "--shutdown",
        action="store_true",
        help="0.9.9 part 3: shut down now, the safe way (on batteries only; root)",
    )
    parser.add_argument("--bus", type=int, default=1, help="I2C bus (1)")
    args = parser.parse_args(argv)

    def say(text: str) -> None:
        print(f"{time.strftime('%H:%M:%S')}  {text}", flush=True)

    try:
        bus = I2cBus(args.bus)
    except UpsError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    try:
        if args.once:
            try:
                print(read_ups(bus).line())
            except UpsError as error:
                print(f"ERROR: {error}", file=sys.stderr)
                return 1
            return 0
        if (args.watch or args.shutdown) and os.geteuid() != 0:
            which = "--watch" if args.watch else "--shutdown"
            print(f"ERROR: {which} must run as root (sudo)", file=sys.stderr)
            return 1
        if args.shutdown:
            return shutdown_now(bus, say)
        say("watching the UPS once a second" + (" (dry run: never acts)" if args.dry_run else ""))
        return watch(bus, args.dry_run, say)
    except KeyboardInterrupt:
        return 0
    finally:
        bus.close()


if __name__ == "__main__":
    sys.exit(main())
