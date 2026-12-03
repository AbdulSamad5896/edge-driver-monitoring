"""Portal housekeeping from the Terminal.

    python -m dms_portal.admin add-vehicle "Abdul's car"   # prints the vehicle's token ONCE
    python -m dms_portal.admin vehicles                    # every vehicle
    python -m dms_portal.admin files                       # what each drive has sent
    python -m dms_portal.admin files --drive drive29       # one drive, file by file

People and trips (0.9.4):
    python -m dms_portal.admin add-owner you@example.com "Abdul"   # asks for a password
    python -m dms_portal.admin profiles                    # drivers the cars recognised
    python -m dms_portal.admin link you@example.com v1 d1  # this account = car profile d1
    python -m dms_portal.admin users                       # every account and its links
    python -m dms_portal.admin password you@example.com    # a new password
    python -m dms_portal.admin trips                       # trips with their scores
    python -m dms_portal.admin labels > labels.jsonl       # judged alerts, for retraining
    python -m dms_portal.admin app-check you@example.com   # sign in like the app (server on)

Phones (0.9.6):
    python -m dms_portal.admin push-test you@example.com   # a test notification to his phones

Until step 3's pairing screen exists (the car speaks a 6-digit code, you type it in the
app), a vehicle is added here and its token is typed into the Pi once:
`python -m dms.portal_upload --link`.
"""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from collections import defaultdict
from pathlib import Path

from dms_portal.portal import Portal, PortalError
from dms_portal.serve import DEFAULT_DATA
from dms_portal.store import Store


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m dms_portal.admin",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--data", type=Path, default=DEFAULT_DATA, help="the portal's data folder")
    sub = p.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add-vehicle", help="a new vehicle and its token")
    add.add_argument("name")
    sub.add_parser("vehicles", help="every vehicle")
    files = sub.add_parser("files", help="what the cars have sent")
    files.add_argument("--drive", help="only this drive, file by file")
    owner = sub.add_parser("add-owner", help="the owner's account (asks for a password)")
    owner.add_argument("email")
    owner.add_argument("name")
    sub.add_parser("profiles", help="drivers the cars recognised (face ID) and their accounts")
    link = sub.add_parser("link", help="an account is the driver a car knows as a profile")
    link.add_argument("email")
    link.add_argument("vehicle", help="e.g. v1 (see: vehicles)")
    link.add_argument("profile", help="the car's driver profile, e.g. d1 (see: profiles)")
    sub.add_parser("users", help="every account")
    pw = sub.add_parser("password", help="set a new password (signs out everywhere)")
    pw.add_argument("email")
    trips = sub.add_parser("trips", help="trips and their scores")
    trips.add_argument("--tests", action="store_true", help="also desk tests (never moved)")
    sub.add_parser("labels", help="judged alerts as JSON lines (for retraining)")
    pt = sub.add_parser("push-test", help="send a test notification to this person's phones")
    pt.add_argument("email")
    check = sub.add_parser("app-check", help="sign in to the running server like the app")
    check.add_argument("email")
    check.add_argument("--port", type=int, default=8800)
    return p


def app_check(email: str, port: int, password: str) -> int:
    """Sign in over the network to the running server, show the home screen's numbers,
    sign out - the same calls the app makes."""
    import http.client

    def call(method: str, path: str, body: dict | None = None, token: str = "") -> tuple:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        conn.request(method, path, json.dumps(body) if body else None, headers)
        r = conn.getresponse()
        data = json.loads(r.read() or b"{}")
        conn.close()
        return r.status, data

    try:
        status, signed = call(
            "POST", "/api/v1/auth/sign-in", {"email": email, "password": password}
        )
    except OSError:
        print(f"FAIL: no server on port {port} - start it: python -m dms_portal.serve")
        return 1
    if status != 200:
        print(f"FAIL: {signed.get('error', status)}")
        return 1
    token = signed["token"]
    _, home = call("GET", "/api/v1/home", token=token)
    _, trips = call("GET", "/api/v1/trips", token=token)
    call("POST", "/api/v1/auth/sign-out", token=token)
    last = home.get("last_trip") or {}
    print(f"PASS: signed in as {signed['user']['name']} ({signed['user']['role']})")
    print(f"Trips you can see : {len(trips.get('trips', []))}")
    if last:
        print(
            f"Last trip         : {last['drive']}, score {last['score']}, "
            f"{last['to_review']} alerts to review"
        )
    print(f"To review in all  : {home.get('to_review')}")
    focus = home.get("focus")
    if focus:
        print(f"Coaching focus    : {focus['name']} ({focus['points']} points, last 8 trips)")
    if not trips.get("trips") and signed["user"]["role"] == "driver":
        print("No trips yet: the owner links your account to your car profile (admin link).")
    return 0


def push_test(email: str, portal: Portal) -> int:
    from dms_portal.push import Notifier

    user = next((u for u in portal.users() if u["email"] == email.strip().lower()), None)
    if user is None:
        print(f"FAIL: no account {email}")
        return 1
    try:
        phones = Notifier(portal).test(user)
    except OSError as e:
        print(f"FAIL: Expo's push service could not be reached ({e}). Is the Mac online?")
        return 1
    if not phones:
        print("FAIL: no phone registered. In the app: You > Notifications, switch one on.")
        return 1
    print(f"PASS: sent to {phones} phone(s). It should arrive within a few seconds.")
    return 0


def ask_password(ask=getpass.getpass) -> str:
    first = ask("Password (at least 8 characters, not shown): ")
    if ask("The same password again: ") != first:
        raise PortalError(400, "the two passwords differ")
    return first


def size_text(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{n / 1e3:.1f} KB"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store = Store(args.data)
    if args.command == "app-check":
        return app_check(args.email, args.port, getpass.getpass("Password (not shown): "))
    if args.command == "push-test":
        return push_test(args.email, Portal(store))
    if args.command in ("add-owner", "profiles", "link", "users", "password", "trips", "labels"):
        try:
            return people(args, Portal(store))
        except PortalError as e:
            print(f"FAIL: {e.message}")
            return 1
    if args.command == "add-vehicle":
        vehicle, token = store.add_vehicle(args.name)
        print(f"Vehicle {vehicle.id}: {vehicle.name}")
        print(f"Token  : {token}")
        print("Shown only once. On the Pi run:  python -m dms.portal_upload --link")
        return 0
    if args.command == "vehicles":
        for v in store.vehicles():
            print(f"{v.id:5} {v.name}")
        if not store.vehicles():
            print('No vehicles yet: python -m dms_portal.admin add-vehicle "Abdul\'s car"')
        return 0
    rows = store.stored_files()
    if args.drive:
        rows = [r for r in rows if r["drive"] == args.drive]
        for r in rows:
            again = f"  ({r['versions']} versions)" if r["versions"] > 1 else ""
            print(f"{r['vehicle_id']:4} {r['key']:52} {size_text(r['size']):>9}{again}")
        print(f"{len(rows)} files")
        return 0
    per: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        per[(r["vehicle_id"], r["drive"])].append(r)
    for (vehicle_id, drive), items in sorted(per.items()):
        clips = sum(1 for r in items if r["kind"] == "clip")
        total = sum(r["size"] for r in items)
        print(
            f"{vehicle_id:4} {drive:10} {len(items):3} files, {clips:3} clips, {size_text(total)}"
        )
    busy = store.uploads_in_progress()
    if busy:
        print(f"Still arriving: {len(busy)} file(s)")
    if not per:
        print("Nothing received yet.")
    return 0


def people(args: argparse.Namespace, portal: Portal) -> int:
    if args.command == "add-owner":
        portal.add_user(args.email, args.name, "owner", ask_password())
        print(f"Owner account made: {args.email}. Sign in to the app with it.")
        print("Next: python -m dms_portal.admin profiles   (then link your car profile)")
    elif args.command == "profiles":
        rows = portal.car_profiles()
        for r in rows:
            who = r["email"] or "not linked"
            print(
                f"{r['vehicle_id']:4} {r['car_driver_id']:5} {r['name'] or '?':16} "
                f"{r['trips']:3} trips  -> {who}"
            )
        if not rows:
            print("No recognised drivers yet (trips need the 0.9.0 driver ID).")
    elif args.command == "link":
        portal.link_driver(args.email, args.vehicle, args.profile)
        print(f"Linked: {args.email} is {args.profile} on {args.vehicle}.")
    elif args.command == "users":
        for u in portal.users():
            links = ", ".join(u["links"]) or "no car profile"
            print(f"{u['id']:3} {u['role']:6} {u['email']:32} {u['name']:16} {links}")
    elif args.command == "password":
        portal.set_password(args.email, ask_password())
        print("Password changed; every device was signed out.")
    elif args.command == "trips":
        owner = {"id": 0, "role": "owner"}
        trips = portal.trips(owner, include_tests=args.tests)
        for t in trips:
            s = "-" if t["score"] is None else t["score"]
            alerts = ", ".join(f"{c['name']} {c['count']}" for c in t["counts"]) or "none"
            review = f"  {t['to_review']} to review" if t["to_review"] else ""
            print(
                f"{t['vehicle_id']:4} {t['drive']:9} {str(t['start_time'])[:16]:16} "
                f"{t['moving_minutes'] or 0:5.1f} min {t['distance_km'] or 0:5.1f} km  "
                f"score {s!s:>3}  {alerts}{review}"
            )
        print(f"{len(trips)} trips")
    elif args.command == "labels":
        for row in portal.labels():
            print(json.dumps(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
