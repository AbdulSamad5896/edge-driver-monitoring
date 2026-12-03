"""The portal's web API.

The car (0.9.2, upload):

    GET   /api/v1/health                 is the server up?          (no token needed)
    GET   /api/v1/vehicle                which vehicle is this token?
    POST  /api/v1/uploads                start a file   {key, kind, drive, size, sha256}
    GET   /api/v1/uploads/<id>           how many bytes do you have?
    PATCH /api/v1/uploads/<id>           the next piece; header Upload-Offset = where it starts

The app (0.9.4) - every request but sign-in/join carries "Authorization: Bearer <session>":

    POST /api/v1/auth/sign-in        {email, password} -> {token, user}
    POST /api/v1/auth/join           {code, name, email, password}: a driver's invite
    POST /api/v1/auth/invite         {code} -> {name, email, invited_by}  (0.9.5, Join screen)
    POST /api/v1/auth/sign-out
    GET  /api/v1/me                  who am I
    GET  /api/v1/home                the home screen (last trip, week, to review, focus)
    GET  /api/v1/trips?days=7        the trip list (?tests=1 also desk tests)
    GET  /api/v1/trips/<vehicle>/<drive>   one trip: alerts, clips, speed track, reviews
    GET  /api/v1/review              alerts waiting for "real or false alarm?"
    POST /api/v1/review              {vehicle_id, drive, number, verdict, reason}
    GET  /api/v1/coaching            focus, goals, streaks
    GET  /api/v1/clips/<vehicle>/<driveN_clips>/<file>   the video (supports Range); signed
         links from the trip (clip_url, 0.9.5) work without the Authorization header
    GET  /api/v1/fleet               owner: drivers, vehicles, invites
    GET/POST /api/v1/invites         owner: invite a driver {name, email} -> code
    GET  /api/v1/labels              owner: judged alerts, for retraining

0.9.6:
    POST /api/v1/pair/start          the Pi, before it has a token: {pair_id, secret, code}
    GET  /api/v1/pair/<id>           the Pi, header X-Pair-Secret: waiting / paired (+token)
    POST /api/v1/pair/claim          owner: {code, name} -> the new vehicle
    POST /api/v1/pair/say-again      owner: cars waiting to pair speak their code again
    POST /api/v1/live                the car (token): heartbeat while driving
    GET  /api/v1/live                the app: cars driving now that this person may see
    GET  /api/v1/people              owner: accounts and the cars' face-ID profiles
    POST /api/v1/links               owner: {email, vehicle_id, car_driver_id}
    POST /api/v1/push                {token, platform, prefs{review, weekly, every_alert}}
    POST /api/v1/push/remove         {token}  (on sign-out)
    POST /api/v1/push/test           send this person's phones a test notification

A car's token (`python -m dms_portal.admin add-vehicle`) and a person's session token both
travel as "Authorization: Bearer ..."; they are looked up in different tables, so neither
opens the other's doors. Answers are JSON. Built on Starlette (FastAPI is built on it).
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Any

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from dms_portal import __version__
from dms_portal.live import Live
from dms_portal.pairing import Pairing
from dms_portal.portal import Portal, PortalError
from dms_portal.push import Notifier
from dms_portal.store import MAX_PIECE_BYTES, Store, UploadError, Vehicle, check_key

SIGN_IN_TRIES = 5  # wrong passwords per email in SIGN_IN_WINDOW_S, then a pause
SIGN_IN_WINDOW_S = 300.0


def _error(status: int, message: str, offset: int | None = None) -> JSONResponse:
    body: dict[str, Any] = {"error": message}
    if offset is not None:
        body["offset"] = offset
    return JSONResponse(body, status_code=status)


def create_app(
    store: Store,
    portal: Portal | None = None,
    notifier: Notifier | None = None,
    live: Live | None = None,
) -> Starlette:
    portal = portal or Portal(store)
    pairing = Pairing(store)
    notifier = notifier or Notifier(portal)
    live = live or Live()
    failures: dict[str, deque] = defaultdict(deque)

    def slowed(where: str) -> bool:
        """True when 5 wrong tries came from `where` in the last 5 minutes."""
        now = time.monotonic()
        tries = failures[where]
        while tries and now - tries[0] > SIGN_IN_WINDOW_S:
            tries.popleft()
        return len(tries) >= SIGN_IN_TRIES

    def bearer(request: Request) -> str:
        header = request.headers.get("authorization", "")
        return header[7:].strip() if header.lower().startswith("bearer ") else ""

    async def person(request: Request) -> dict[str, Any]:
        user = await run_in_threadpool(portal.user_for_token, bearer(request))
        if user is None:
            raise PortalError(401, "please sign in")
        return user

    async def body_of(request: Request) -> dict[str, Any]:
        try:
            data = await request.json()
        except ValueError:
            raise PortalError(400, "expected JSON") from None
        if not isinstance(data, dict):
            raise PortalError(400, "expected a JSON object")
        return data

    def screen(handler):
        """Wrap an app endpoint: PortalError -> a JSON error with its status."""

        async def endpoint(request: Request) -> Response:
            try:
                return await handler(request)
            except PortalError as e:
                return _error(e.status, e.message)

        return endpoint

    @screen
    async def sign_in(request: Request) -> Response:
        data = await body_of(request)
        email = str(data.get("email", "")).strip().lower()
        now = time.monotonic()
        tries = failures[email]
        while tries and now - tries[0] > SIGN_IN_WINDOW_S:
            tries.popleft()
        if len(tries) >= SIGN_IN_TRIES:
            return _error(429, "too many wrong passwords: wait 5 minutes")
        try:
            result = await run_in_threadpool(portal.sign_in, email, str(data.get("password", "")))
        except PortalError:
            tries.append(now)
            raise
        tries.clear()
        return JSONResponse(result)

    @screen
    async def join(request: Request) -> Response:
        d = await body_of(request)
        return JSONResponse(
            await run_in_threadpool(
                portal.join,
                str(d.get("code", "")),
                str(d.get("name", "")),
                str(d.get("email", "")),
                str(d.get("password", "")),
            )
        )

    @screen
    async def invite_check(request: Request) -> Response:
        """Join screen, step 1: is this code good, and who sent it? Guessing is slowed down
        like wrong passwords (5 wrong codes from one address in 5 minutes, then a pause)."""
        d = await body_of(request)
        where = "invite:" + (request.client.host if request.client else "?")
        if slowed(where):
            return _error(429, "too many wrong codes: wait 5 minutes")
        try:
            return JSONResponse(await run_in_threadpool(portal.invite_info, str(d.get("code", ""))))
        except PortalError:
            failures[where].append(time.monotonic())
            raise

    @screen
    async def sign_out(request: Request) -> Response:
        await run_in_threadpool(portal.sign_out, bearer(request))
        return JSONResponse({"ok": True})

    @screen
    async def me(request: Request) -> Response:
        u = await person(request)
        return JSONResponse(
            {"id": u["id"], "email": u["email"], "name": u["name"], "role": u["role"]}
        )

    @screen
    async def home(request: Request) -> Response:
        return JSONResponse(await run_in_threadpool(portal.summary, await person(request)))

    @screen
    async def trips(request: Request) -> Response:
        user = await person(request)
        days = request.query_params.get("days")
        tests = request.query_params.get("tests") == "1"
        return JSONResponse(
            {
                "trips": await run_in_threadpool(
                    portal.trips, user, int(days) if days and days.isdigit() else None, tests
                )
            }
        )

    @screen
    async def trip(request: Request) -> Response:
        user = await person(request)
        p = request.path_params
        return JSONResponse(await run_in_threadpool(portal.trip, user, p["vehicle"], p["drive"]))

    @screen
    async def review_queue(request: Request) -> Response:
        user = await person(request)
        return JSONResponse({"alerts": await run_in_threadpool(portal.review_queue, user)})

    @screen
    async def review(request: Request) -> Response:
        user = await person(request)
        d = await body_of(request)
        try:
            number = int(d.get("number"))
        except (TypeError, ValueError):
            raise PortalError(400, "number must be an alert number") from None
        return JSONResponse(
            await run_in_threadpool(
                portal.review,
                user,
                str(d.get("vehicle_id", "")),
                str(d.get("drive", "")),
                number,
                str(d.get("verdict", "")),
                str(d.get("reason", "")),
            )
        )

    @screen
    async def coaching(request: Request) -> Response:
        return JSONResponse(await run_in_threadpool(portal.coaching, await person(request)))

    @screen
    async def fleet(request: Request) -> Response:
        return JSONResponse(await run_in_threadpool(portal.fleet, await person(request)))

    @screen
    async def invites(request: Request) -> Response:
        user = await person(request)
        if request.method == "POST":
            d = await body_of(request)
            return JSONResponse(
                await run_in_threadpool(
                    portal.invite, user, str(d.get("name", "")), str(d.get("email", ""))
                )
            )
        return JSONResponse({"invites": await run_in_threadpool(portal.invites, user)})

    @screen
    async def labels(request: Request) -> Response:
        user = await person(request)
        if user["role"] != "owner":
            raise PortalError(403, "only the owner can do this")
        return JSONResponse({"labels": await run_in_threadpool(portal.labels)})

    @screen
    async def clip(request: Request) -> Response:
        p = request.path_params
        folder, name = p["folder"], p["name"]
        if not folder.endswith("_clips") or not name.endswith((".mp4", ".avi")):
            raise PortalError(404, "no such clip")
        try:
            key = check_key(f"{folder}/{name}")
        except UploadError:
            raise PortalError(404, "no such clip") from None
        q = request.query_params
        if not portal.clip_link_ok(p["vehicle"], key, q.get("exp", ""), q.get("sig", "")):
            # no valid signed link (0.9.5): then the person must be signed in and allowed
            user = await person(request)
            drive = folder[: -len("_clips")]
            await run_in_threadpool(portal.trip, user, p["vehicle"], drive)
        path = store.path_of(p["vehicle"], key)
        if not path.exists():
            raise PortalError(404, "this clip has not arrived (yet)")
        kind = "video/mp4" if name.endswith(".mp4") else "video/x-msvideo"
        return FileResponse(path, media_type=kind)  # Range requests: the phone can seek

    # ---- 0.9.6: pairing, live, people, notifications ------------------------------------
    def owner_of(user: dict[str, Any]) -> dict[str, Any]:
        if user["role"] != "owner":
            raise PortalError(403, "only the owner can do this")
        return user

    @screen
    async def pair_start(request: Request) -> Response:
        """The Pi (no token yet) asks for a code to speak."""
        return JSONResponse(await run_in_threadpool(pairing.start))

    @screen
    async def pair_status(request: Request) -> Response:
        secret = request.headers.get("x-pair-secret", "")
        return JSONResponse(
            await run_in_threadpool(pairing.status, request.path_params["pair_id"], secret)
        )

    @screen
    async def pair_claim(request: Request) -> Response:
        user = owner_of(await person(request))
        d = await body_of(request)
        where = f"pair:{user['id']}"
        if slowed(where):
            return _error(429, "too many wrong codes: wait 5 minutes")
        try:
            return JSONResponse(
                await run_in_threadpool(
                    pairing.claim, user, str(d.get("code", "")), str(d.get("name", ""))
                )
            )
        except PortalError as e:
            if e.status == 400 and "wrong or expired" in e.message:
                failures[where].append(time.monotonic())
            raise

    @screen
    async def pair_again(request: Request) -> Response:
        user = await person(request)
        return JSONResponse({"cars": await run_in_threadpool(pairing.say_again, user)})

    async def live_beat(request: Request) -> JSONResponse:
        v = await vehicle_of(request)
        if v is None:
            return _error(401, "unknown token")
        try:
            beat = await request.json()
        except ValueError:
            return _error(400, "expected JSON")
        if not isinstance(beat, dict):
            return _error(400, "expected a JSON object")
        live.update(v.id, v.name, beat)
        return JSONResponse({"ok": True})

    @screen
    async def live_now(request: Request) -> Response:
        user = await person(request)
        ids = None if user["role"] == "owner" else await run_in_threadpool(portal.vehicles_of, user)
        mine = await run_in_threadpool(portal.profiles_of, user)
        cars = live.visible(ids)
        for c in cars:  # "you": this person is the one driving it (driving mode on his phone)
            c["you"] = (c["vehicle_id"], c.get("driver_id", "")) in mine
        return JSONResponse({"cars": cars})

    @screen
    async def people(request: Request) -> Response:
        owner_of(await person(request))
        return JSONResponse(
            {
                "users": await run_in_threadpool(portal.users),
                "profiles": await run_in_threadpool(portal.car_profiles),
            }
        )

    @screen
    async def links(request: Request) -> Response:
        owner_of(await person(request))
        d = await body_of(request)
        await run_in_threadpool(
            portal.link_driver,
            str(d.get("email", "")),
            str(d.get("vehicle_id", "")),
            str(d.get("car_driver_id", "")),
        )
        return JSONResponse({"ok": True})

    @screen
    async def push_register(request: Request) -> Response:
        user = await person(request)
        d = await body_of(request)
        prefs = d.get("prefs") if isinstance(d.get("prefs"), dict) else {}
        return JSONResponse(
            await run_in_threadpool(
                notifier.register, user, str(d.get("token", "")), str(d.get("platform", "")), prefs
            )
        )

    @screen
    async def push_remove(request: Request) -> Response:
        d = await body_of(request)  # works signed out too: the token itself is the proof
        await run_in_threadpool(notifier.unregister, str(d.get("token", "")))
        return JSONResponse({"ok": True})

    @screen
    async def push_test(request: Request) -> Response:
        user = await person(request)
        try:
            phones = await run_in_threadpool(notifier.test, user)
        except OSError as e:
            raise PortalError(502, f"Expo's push service could not be reached: {e}") from None
        return JSONResponse({"phones": phones})

    async def vehicle_of(request: Request) -> Vehicle | None:
        header = request.headers.get("authorization", "")
        token = header[7:].strip() if header.lower().startswith("bearer ") else ""
        return await run_in_threadpool(store.vehicle_for_token, token)

    async def health(request: Request) -> JSONResponse:
        return JSONResponse({"ok": True, "version": __version__})

    async def vehicle(request: Request) -> JSONResponse:
        v = await vehicle_of(request)
        if v is None:
            return _error(401, "unknown token")
        return JSONResponse({"id": v.id, "name": v.name})

    async def start(request: Request) -> JSONResponse:
        v = await vehicle_of(request)
        if v is None:
            return _error(401, "unknown token")
        try:
            body = await request.json()
            args = (
                str(body["key"]),
                str(body["kind"]),
                str(body.get("drive", "")),
                int(body["size"]),
                str(body["sha256"]),
            )
        except (ValueError, KeyError, TypeError):
            return _error(400, "expected JSON: key, kind, drive, size, sha256")
        try:
            return JSONResponse(await run_in_threadpool(store.start, v, *args))
        except UploadError as e:
            return _error(e.status, e.message, e.offset)

    async def offset(request: Request) -> JSONResponse:
        v = await vehicle_of(request)
        if v is None:
            return _error(401, "unknown token")
        try:
            have = await run_in_threadpool(store.offset, v, request.path_params["upload_id"])
        except UploadError as e:
            return _error(e.status, e.message, e.offset)
        return JSONResponse({"offset": have})

    async def piece(request: Request) -> JSONResponse:
        v = await vehicle_of(request)
        if v is None:
            return _error(401, "unknown token")
        try:
            at = int(request.headers.get("upload-offset", ""))
        except ValueError:
            return _error(400, "missing Upload-Offset header")
        length = request.headers.get("content-length")
        if length is not None and length.isdigit() and int(length) > MAX_PIECE_BYTES:
            return _error(413, "piece too big")
        data = await request.body()
        try:
            result = await run_in_threadpool(
                store.append, v, request.path_params["upload_id"], at, data
            )
        except UploadError as e:
            return _error(e.status, e.message, e.offset)
        return JSONResponse(result)

    routes = [
        Route("/api/v1/health", health, methods=["GET"]),
        Route("/api/v1/vehicle", vehicle, methods=["GET"]),
        Route("/api/v1/uploads", start, methods=["POST"]),
        Route("/api/v1/uploads/{upload_id}", offset, methods=["GET"]),
        Route("/api/v1/uploads/{upload_id}", piece, methods=["PATCH"]),
        Route("/api/v1/auth/sign-in", sign_in, methods=["POST"]),
        Route("/api/v1/auth/join", join, methods=["POST"]),
        Route("/api/v1/auth/invite", invite_check, methods=["POST"]),
        Route("/api/v1/auth/sign-out", sign_out, methods=["POST"]),
        Route("/api/v1/me", me, methods=["GET"]),
        Route("/api/v1/home", home, methods=["GET"]),
        Route("/api/v1/trips", trips, methods=["GET"]),
        Route("/api/v1/trips/{vehicle}/{drive}", trip, methods=["GET"]),
        Route("/api/v1/review", review_queue, methods=["GET"]),
        Route("/api/v1/review", review, methods=["POST"]),
        Route("/api/v1/coaching", coaching, methods=["GET"]),
        Route("/api/v1/fleet", fleet, methods=["GET"]),
        Route("/api/v1/invites", invites, methods=["GET", "POST"]),
        Route("/api/v1/labels", labels, methods=["GET"]),
        Route("/api/v1/clips/{vehicle}/{folder}/{name}", clip, methods=["GET"]),
        Route("/api/v1/pair/start", pair_start, methods=["POST"]),
        Route("/api/v1/pair/claim", pair_claim, methods=["POST"]),
        Route("/api/v1/pair/say-again", pair_again, methods=["POST"]),
        Route("/api/v1/pair/{pair_id}", pair_status, methods=["GET"]),
        Route("/api/v1/live", live_beat, methods=["POST"]),
        Route("/api/v1/live", live_now, methods=["GET"]),
        Route("/api/v1/people", people, methods=["GET"]),
        Route("/api/v1/links", links, methods=["POST"]),
        Route("/api/v1/push", push_register, methods=["POST"]),
        Route("/api/v1/push/remove", push_remove, methods=["POST"]),
        Route("/api/v1/push/test", push_test, methods=["POST"]),
    ]
    # the app's web version runs on another address (Expo on :8081): let browsers call us
    middleware = [
        Middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["GET", "POST", "PATCH"],
            allow_headers=["Authorization", "Content-Type", "Range", "X-Pair-Secret"],
        )
    ]
    app = Starlette(routes=routes, middleware=middleware)
    app.state.store = store
    app.state.portal = portal
    app.state.notifier = notifier
    app.state.live = live
    app.state.pairing = pairing
    return app
