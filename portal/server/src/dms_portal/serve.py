"""Start the portal server.

    python -m dms_portal.serve                      # port 8800, data in ~/dms-portal-data
    python -m dms_portal.serve --port 8801 --data /tmp/test-portal

It listens on every network of the Mac (0.0.0.0), so the Pi can reach it at home on the
same Wi-Fi as http://<mac name>.local:8800. Stop it with Ctrl+C. Safe to stop at any
moment: a file that was arriving continues where it stopped next time.
"""

from __future__ import annotations

import argparse
import socket
import subprocess
import sys
from pathlib import Path

from dms_portal import __version__
from dms_portal.app import create_app
from dms_portal.portal import Portal
from dms_portal.store import Store

DEFAULT_DATA = Path("~/dms-portal-data")
DEFAULT_PORT = 8800


def lan_address() -> str | None:
    """This computer's number on the current network (Wi-Fi or phone hotspot), e.g.
    172.20.10.3. "Connecting" a UDP socket sends nothing; it only asks the system which
    of its addresses it would use to go out."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))  # a documentation address: never used for real
            address = s.getsockname()[0]
        except OSError:
            return None
    return None if address.startswith("127.") or address == "0.0.0.0" else address


def local_name() -> str:
    """The name other computers may know this Mac by (System Settings > General >
    Sharing > Local hostname), without .local."""
    try:
        out = subprocess.run(
            ["scutil", "--get", "LocalHostName"], capture_output=True, text=True, timeout=3
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return socket.gethostname().split(".")[0]


def address_lines(port: int, address: str | None, name: str) -> list[str]:
    if address:
        lines = [
            f"The Pi reaches it at  http://{address}:{port}   <- type this in --link",
            "                      (this number can change: if the Pi says FAIL, look here again)",
        ]
    else:
        lines = ["This computer is on no network right now: join the Wi-Fi or hotspot"]
    lines.append(f"By name (home Wi-Fi only, not on a phone hotspot): http://{name}.local:{port}")
    return lines


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m dms_portal.serve",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--data", type=Path, default=DEFAULT_DATA, help="the portal's data folder")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--host", default="0.0.0.0", help="0.0.0.0 = every network of this computer")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        import uvicorn
    except ImportError:
        print("uvicorn is missing: pip install -e portal/server  (in the portal's venv)")
        return 1
    store = Store(args.data)
    portal = Portal(store)  # reads every stored trip, alert list and clip description
    print(f"DMS portal {__version__}  data: {store.root}")
    for line in address_lines(args.port, lan_address(), local_name()):
        print(line)
    print(f"Test it here:         http://127.0.0.1:{args.port}/api/v1/health")
    print("Leave this window open (Ctrl+C stops the server).")
    app = create_app(store, portal)
    app.state.notifier.start()  # phone notifications after each trip (0.9.6)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
