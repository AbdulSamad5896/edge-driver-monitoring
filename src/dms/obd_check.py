"""Check the OBD adapter: find it, set it up, and measure how well the speed arrives (Stage 6).

Run it on the Pi, inside the project folder, with the virtual environment active:

    python -m dms.obd_check --scan                    # list Bluetooth LE devices nearby
    python -m dms.obd_check                           # find the adapter, read the speed 15 s
    python -m dms.obd_check --device AA:BB:CC:DD:EE:FF --raw
    python -m dms.obd_check --simulated               # a pretend adapter: no Bluetooth
    python -m dms.obd_check --list-ports              # wired: the USB serial ports
    python -m dms.obd_check --usb                     # wired: the first port (or $DMS_OBD_PORT)
    python -m dms.obd_check --port /dev/obd --raw     # wired: this port, every answer

Like camera_benchmark (Stage 1), it measures one piece of hardware on its own, before the
whole program depends on it, and ends in PASS or FAIL with the reason.
Exit code: 0 = PASS (or, with --scan, an adapter was seen), 1 = FAIL or no adapter or a
Bluetooth error, 2 = wrong options.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from dms.ble_link import link_errors, open_elm327, scan
from dms.elm327 import Elm327, ReplyKind, speed_from
from dms.metrics import RunningStats
from dms.serial_link import describe_port, find_ports, open_serial_elm327, saved_port
from dms.simulated_obd import open_simulated_elm327
from dms.speed_source import ObdSettings, describe_error, problem_hint, saved_device

MINIMUM_RATE = 2.0  # answers per second: below this, the speed would lag behind the car
LABEL_WIDTH = 14


@dataclass
class CheckResult:
    """Everything one check measured."""

    link: str = ""
    adapter: str = ""
    volts: float | None = None
    seconds: float = 0.0
    speeds: list[int] = field(default_factory=list)
    no_answers: int = 0
    errors: int = 0
    latency_ms: RunningStats = field(default_factory=RunningStats)

    @property
    def answers(self) -> int:
        return len(self.speeds) + self.no_answers + self.errors

    @property
    def rate(self) -> float:
        return self.answers / self.seconds if self.seconds > 0 else 0.0


async def measure(
    elm: Elm327,
    seconds: float,
    raw: bool = False,
    clock: Callable[[], float] = time.monotonic,
    progress: Callable[[str], None] = print,
) -> CheckResult:
    """Set the adapter up, then ask for the speed as fast as it answers, for `seconds`."""
    result = CheckResult(link=elm.link)
    result.adapter = await elm.setup()
    progress(f"Adapter ready : {result.adapter}")
    result.volts = await elm.read_voltage()
    start = clock()
    next_line = start + 1.0
    while clock() - start < seconds:
        asked = clock()
        reply = await elm.read_speed()
        result.latency_ms.add((clock() - asked) * 1000)
        if raw:
            progress(f"    {clock() - start:5.2f} s   {reply.kind:<9}  {reply.text}")
        if reply.kind == ReplyKind.DATA:
            result.speeds.append(speed_from(reply))
        elif reply.kind == ReplyKind.NO_ANSWER:
            result.no_answers += 1
        else:
            result.errors += 1
        if clock() >= next_line:
            last = f"{result.speeds[-1]} km/h" if result.speeds else "no speed yet"
            progress(f"  {clock() - start:4.1f} s   {last:>12}   answers {result.answers:4d}")
            next_line += 1.0
    result.seconds = clock() - start
    return result


def judge(result: CheckResult) -> tuple[bool, str]:
    if not result.speeds:
        running = result.volts is not None and result.volts >= ObdSettings().running_volts
        if result.no_answers and running:  # wired OBD update
            return False, (
                f"the engine runs ({result.volts:.1f} V) but the car does not answer - set the "
                "adapter's HS/MS switch to HS, unplug it for 5 s, and run this again"
            )
        if result.no_answers:
            return False, (
                "the adapter works, but the car does not answer - switch the ignition on "
                "(engine running, or the key in position II), then run this again"
            )
        return False, "no speed at all - see the errors above (--raw shows every answer)"
    if result.rate < MINIMUM_RATE:
        return False, (
            f"only {result.rate:.1f} answers per second - below {MINIMUM_RATE:g}; "
            "is a phone app also connected to the adapter?"
        )
    return True, f"the car's speed arrives {result.rate:.1f} times a second"


def battery_text(volts: float | None) -> str:
    if volts is None:
        return "not reported"
    if volts >= 13.2:
        return f"{volts:.1f} V - engine running (the alternator charges)"
    return f"{volts:.1f} V - engine off, or idling without charging"


def format_report(result: CheckResult) -> str:
    passed, reason = judge(result)
    lat = result.latency_ms
    speeds = (
        f"{min(result.speeds)} to {max(result.speeds)} km/h" if result.speeds else "none received"
    )
    rows = [
        ("Link", result.link or "unknown"),
        ("Adapter", result.adapter or "unknown"),
        ("Battery", battery_text(result.volts)),
        ("Measured over", f"{result.seconds:.1f} s"),
        (
            "Answers",
            f"{result.answers} - speed {len(result.speeds)}, no answer {result.no_answers}, "
            f"errors {result.errors}",
        ),
        ("Rate", f"{result.rate:.1f} per second (the DMS asks {1 / ObdSettings().poll_s:g})"),
        (
            "Latency",
            f"mean {lat.mean:.0f} ms, max {lat.maximum:.0f} ms" if lat.count else "not measured",
        ),
        ("Speed", speeds),
        ("Result", f"{'PASS' if passed else 'FAIL'} - {reason}"),
    ]
    return "\n".join([""] + [f"{label:<{LABEL_WIDTH}} : {value}" for label, value in rows])


async def run_scan(seconds: float) -> int:
    print(f"Scanning for Bluetooth LE devices for {seconds:g} s...")
    devices = await scan(seconds)
    print(f"  {'Address':<19} {'Signal':>8}   Name")
    for device in devices:
        mark = "   <- looks like an OBD adapter" if device.likely_obd else ""
        name = device.name or "(no name)"
        print(f"  {device.address:<19} {device.rssi:>4} dBm   {name}{mark}")
    likely = [d for d in devices if d.likely_obd]
    print(f"Found {len(devices)} devices, {len(likely)} that look like an OBD adapter.")
    if likely:
        print(f"Next: python -m dms.obd_check --device {likely[0].address}")
        return 0
    print("None looks like an OBD adapter: ignition on? adapter light on? phone app closed?")
    return 1


def run_list_ports() -> int:
    """--list-ports: the serial ports that may be a wired adapter, most stable name first."""
    ports = find_ports()
    if not ports:
        print("No USB serial port - is the adapter's USB cable plugged into the Pi?")
        return 1
    for port in ports:
        print(f"  {describe_port(port)}")
    print(f"Next: python -m dms.obd_check --port {ports[0]}")
    return 0


async def run_check(args: argparse.Namespace) -> int:
    if args.simulated:
        opener = open_simulated_elm327()
        print("Using a simulated adapter (no Bluetooth): ignition off for 3 s, then a drive")
    elif args.usb or args.port:
        port = args.port or saved_port()  # --port, else $DMS_OBD_PORT, else found
        print(f"Opening {port or 'the first USB serial port'} and finding its baud rate...")
        opener = open_serial_elm327(port)
    else:
        device = args.device or saved_device()  # --device, else $DMS_OBD_DEVICE
        where = device or "the first device that looks like an OBD adapter"
        print(f"Looking for {where} (up to 10 s)...")
        opener = open_elm327(device)
    async with opener as elm:
        print(f"Connected     : {elm.link}")
        result = await measure(elm, args.seconds, raw=args.raw)
    print(format_report(result))
    return 0 if judge(result)[0] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check the OBD adapter over Bluetooth LE.")
    parser.add_argument("--scan", action="store_true", help="only list nearby BLE devices")
    parser.add_argument(
        "--device",
        default=None,
        help="adapter address (AA:BB:CC:DD:EE:FF) or exact name (default: $DMS_OBD_DEVICE)",
    )
    parser.add_argument(
        "--seconds", type=float, default=None, help="how long to measure (15) or scan (10)"
    )
    parser.add_argument("--raw", action="store_true", help="print every answer of the adapter")
    parser.add_argument("--simulated", action="store_true", help="a pretend adapter, no BLE")
    parser.add_argument("--usb", action="store_true", help="a wired adapter on a USB port")
    parser.add_argument("--port", default=None, help="the wired adapter's port, e.g. /dev/obd")
    parser.add_argument("--list-ports", action="store_true", help="only list the USB serial ports")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.seconds is None:
        args.seconds = 10.0 if args.scan else 15.0
    if args.seconds <= 0:
        parser.error("--seconds must be positive")
    if args.list_ports:
        return run_list_ports()
    try:
        if args.scan:
            return asyncio.run(run_scan(args.seconds))
        return asyncio.run(run_check(args))
    except link_errors() as error:
        text = describe_error(error)
        print(f"ERROR: {text}", file=sys.stderr)
        hint = problem_hint(text, args.device or saved_device())  # accuracy update
        if hint:
            print(f"  -> {hint}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("stopped with Ctrl+C", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
