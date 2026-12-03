"""Live preview on your phone: what the DMS sees and decides, in a web page (accuracy update).

    python -m dms.driver_monitor --vehicle obd --preview          # http://<pi>.local:8080
    python -m dms.calibrate --preview                              # the steps, live

Calibrating blind is guessing: is my face in the picture, does it see my eyes close, is
the belt found, which limit did that glance cross? The Pi has no screen in the car - but
your phone does, and the phone's hotspot already connects them. So the DMS serves a small
web page from the Pi itself, with Python's own web server (http.server: nothing to
install), and the phone's browser shows it:

    camera loop (30 fps)                       this module                    your phone
    ---------------------                      -----------                    ----------
    frame + what was decided  -- publish() --> encoder thread:            GET /  the page
      (only while someone                       shrink to 640 px,          GET /stream.mjpg
       is watching, and only                    draw the boxes,              the picture
       8 times a second)                        JPEG                       GET /status.json
                                                                             the numbers

Three rules keep it from slowing the DMS down (drive 3 used 29 of its 33 ms per frame):
    1. Nobody watching = no work at all: publish() is not even called (wants_frame()).
    2. The camera loop only hands over a reference to the picture and a small dict - the
       shrinking, drawing and JPEG encoding happen in the encoder thread.
    3. At most `fps` pictures a second (8), shrunk to `width` pixels (640): a quarter of the
       pixels, a quarter of the work. The gauges are drawn by the PHONE (status.json +
       JavaScript), not by the Pi.

MJPEG (Motion JPEG) = one JPEG picture after another in a single HTTP answer, separated by a
boundary line ("multipart/x-mixed-replace"). Every browser shows it in a plain <img> tag.

Security: anyone on the same Wi-Fi network can open the page - in the car that is your own
hotspot. Do not use --preview on a public network.
"""

from __future__ import annotations

import json
import math
import socket
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from dms.clips import clips_page, serve_clip_file
from dms.face_landmarks import LEFT_EYE, RIGHT_EYE

DEFAULT_PORT = 8080
BOUNDARY = "dmsframe"
WATCH_TIMEOUT_S = 3.0  # a status.json request keeps the preview "watched" this long


class PreviewError(Exception):
    """The preview cannot start (the port is taken, ...)."""


@dataclass(frozen=True)
class PreviewSettings:
    port: int = DEFAULT_PORT  # 0 = any free port (the tests use it)
    fps: float = 8.0  # pictures a second at most
    width: int = 640  # the picture is shrunk to this width
    quality: int = 70  # JPEG quality, 0 to 100
    host: str = "0.0.0.0"  # every network of the Pi (the hotspot)

    def __post_init__(self) -> None:
        if not 0 < self.fps <= 30 or not 160 <= self.width <= 1920 or not 10 <= self.quality <= 95:
            raise PreviewError("preview: fps 0 to 30, width 160 to 1920, quality 10 to 95")


class PreviewServer:
    """The web server and the encoder thread. Use it as `with PreviewServer(...) as preview:`.

    The camera loop calls wants_frame() on every frame and, when it says yes, publish().
    Everything else happens in other threads.
    """

    def __init__(self, settings: PreviewSettings | None = None) -> None:
        self.settings = settings or PreviewSettings()
        self.stream_viewers = 0  # open /stream.mjpg connections
        self.frames_sent = 0
        self._watched_until = 0.0  # monotonic time; a status request moves it on
        self._lock = threading.Lock()
        self._jpeg_ready = threading.Condition(self._lock)
        self._input: tuple[np.ndarray, dict[str, Any]] | None = None
        self._info: dict[str, Any] = {}
        self._jpeg: bytes | None = None
        self._jpeg_id = 0
        self._new_input = threading.Event()
        self._stopping = threading.Event()
        self._last_publish = 0.0
        self._httpd: ThreadingHTTPServer | None = None
        self._threads: list[threading.Thread] = []
        self.clips_root: Path | None = None  # Stage 8: recordings/ - the page lists its clips
        self.road: Any = None  # 0.9.7: the road part (road_part.RoadPart) - /road.mjpg

    # --- start and stop ------------------------------------------------------------------

    def start(self) -> None:
        if self._httpd is not None:
            return
        s = self.settings
        try:
            httpd = ThreadingHTTPServer((s.host, s.port), PreviewHandler)
        except OSError as error:
            raise PreviewError(
                f"preview: cannot use port {s.port} ({error.strerror or error}) - another "
                "program uses it? Try --preview 8081"
            ) from error
        httpd.daemon_threads = True  # a phone that stays connected never blocks the exit
        httpd.preview = self  # type: ignore[attr-defined]  - the handler finds us here
        self._httpd = httpd
        for name, target in (("preview-web", httpd.serve_forever), ("preview-jpeg", self._encode)):
            thread = threading.Thread(target=target, name=name, daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop(self) -> None:
        self._stopping.set()
        self._new_input.set()  # wake the encoder so it sees _stopping
        with self._jpeg_ready:
            self._jpeg_ready.notify_all()  # and every open stream
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        for thread in self._threads:
            thread.join(timeout=2.0)
        self._threads = []

    def __enter__(self) -> PreviewServer:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    @property
    def port(self) -> int:
        """The port really used (with port 0, the one the system chose)."""
        return self._httpd.server_address[1] if self._httpd is not None else self.settings.port

    # --- the camera loop's side ----------------------------------------------------------

    @property
    def watched(self) -> bool:
        return self.stream_viewers > 0 or time.monotonic() < self._watched_until

    def wants_frame(self) -> bool:
        """Should the camera loop publish this frame? No viewer, or too soon: no."""
        if not self.watched:
            return False
        return time.monotonic() - self._last_publish >= 1.0 / self.settings.fps

    def publish(self, image: np.ndarray, info: dict[str, Any]) -> None:
        """Hand over the picture (a reference, not a copy) and what was decided. Never waits
        for the encoder: a picture it has not taken yet is simply replaced by the newer one."""
        self._last_publish = time.monotonic()
        with self._lock:
            self._input = (image, info)
            self._info = info
        self._new_input.set()

    # --- the encoder thread ----------------------------------------------------------------

    def _encode(self) -> None:
        s = self.settings
        while not self._stopping.is_set():
            if not self._new_input.wait(timeout=0.5):
                continue
            self._new_input.clear()
            with self._lock:
                item, self._input = self._input, None
            if item is None or self.stream_viewers == 0:
                continue  # only the numbers are watched: no picture needed
            image, info = item
            try:
                small = draw_preview(image, info, s.width)
                ok, buffer = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, s.quality])
            except cv2.error:
                continue  # one bad picture must never stop the preview
            if not ok:
                continue
            with self._jpeg_ready:
                self._jpeg = buffer.tobytes()
                self._jpeg_id += 1
                self._jpeg_ready.notify_all()

    # --- the web server's side (PreviewHandler calls these) --------------------------------

    def status(self) -> dict[str, Any]:
        self._watched_until = time.monotonic() + WATCH_TIMEOUT_S
        with self._lock:
            info = dict(self._info)
        info.pop("draw", None)  # the boxes are for the picture, not for the page
        info["viewers"] = self.stream_viewers
        if self.road is not None:  # 0.9.7
            info["road"] = self.road.status()
        return info

    def next_jpeg(self, after_id: int, timeout_s: float = 1.0) -> tuple[bytes | None, int]:
        """The newest JPEG once it is newer than after_id - or (None, after_id) on timeout."""
        with self._jpeg_ready:
            if self._jpeg_id <= after_id:
                self._jpeg_ready.wait(timeout=timeout_s)
            if self._jpeg is None or self._jpeg_id <= after_id or self._stopping.is_set():
                return None, after_id
            return self._jpeg, self._jpeg_id

    @property
    def stopping(self) -> bool:
        return self._stopping.is_set()

    def addresses(self) -> list[str]:
        """Where to point the phone's browser: the Pi's name, and its address(es)."""
        port = self.port
        out = [f"http://{socket.gethostname()}.local:{port}"]
        try:  # which address does the Pi use to reach a network? (sends nothing)
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                probe.connect(("192.0.2.1", 9))  # a documentation address: never answered
                out.append(f"http://{probe.getsockname()[0]}:{port}")
        except OSError:
            pass  # no network yet: the name will do once the hotspot is on
        return out


class PreviewHandler(BaseHTTPRequestHandler):
    """One request from the phone. ThreadingHTTPServer runs each in its own thread."""

    server_version = "DMSPreview/1.0"

    @property
    def preview(self) -> PreviewServer:
        return self.server.preview  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - the base's name
        pass  # no line per request in the DMS terminal

    def do_GET(self) -> None:  # noqa: N802 - the name http.server looks for
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            self._send(200, "text/html; charset=utf-8", PAGE_HTML.encode("utf-8"))
        elif path == "/status.json":
            body = json.dumps(self.preview.status(), allow_nan=False).encode("utf-8")
            self._send(200, "application/json", body)
        elif path == "/stream.mjpg":
            self._stream()
        elif path == "/road.mjpg" and self.preview.road is not None:  # 0.9.7
            self._stream_road()
        elif path in ("/clips", "/clips/") and self.preview.clips_root is not None:
            page = clips_page(self.preview.clips_root)  # Stage 8: every clip so far
            self._send(200, "text/html; charset=utf-8", page.encode("utf-8"))
        elif path.startswith("/clips/") and self.preview.clips_root is not None:
            serve_clip_file(self, self.preview.clips_root, path[len("/clips/") :])
        else:
            self._send(404, "text/plain", b"not found")

    def _send(self, code: int, kind: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _stream(self) -> None:
        preview = self.preview
        self.send_response(200)
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with preview._lock:
            preview.stream_viewers += 1
        last = 0
        try:
            while not preview.stopping:
                jpeg, last = preview.next_jpeg(last)
                if jpeg is None:
                    continue
                head = (
                    f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                    f"Content-Length: {len(jpeg)}\r\n\r\n"
                ).encode("ascii")
                self.wfile.write(head + jpeg + b"\r\n")
                self.wfile.flush()
                preview.frames_sent += 1
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass  # the phone closed the page or lost the Wi-Fi: normal
        finally:
            with preview._lock:
                preview.stream_viewers -= 1

    def _stream_road(self) -> None:
        """0.9.7: the road picture, the same way as /stream.mjpg. The road part only draws
        it while at least one phone is connected here (road.viewers)."""
        road = self.preview.road
        self.send_response(200)
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        road.viewers += 1
        last = 0
        try:
            while not self.preview.stopping and not road.stopping:
                jpeg, last = road.next_jpeg(last)
                if jpeg is None:
                    continue
                head = (
                    f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                    f"Content-Length: {len(jpeg)}\r\n\r\n"
                ).encode("ascii")
                self.wfile.write(head + jpeg + b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        finally:
            road.viewers -= 1


# ---------------------------------------------------------------------------------------
# What is shown: the numbers (for the page) and the boxes (for the picture)
# ---------------------------------------------------------------------------------------


def _num(value: float | None, digits: int = 1) -> float | None:
    """A number the page can show: rounded, and None for missing / not-a-number."""
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), digits)


def _box(box: tuple[float, float, float, float] | None) -> list[float] | None:
    return None if box is None else [round(float(v), 1) for v in box]


def monitor_info(
    state: Any,
    result: Any,
    motion: Any,
    vehicle: Any,
    settings: Any = None,
    drive_total_s: float | None = None,
    drive_left_s: float | None = None,
) -> dict[str, Any]:
    """Everything the page shows while driving: a DriverState, the FaceResult, MotionStep,
    VehicleSample and MonitorSettings of one frame. (Any: the page only reads names from
    them - and this module stays small, without importing the whole DMS.)

    drive_total_s / drive_left_s (update 0.7.12): the drive's length (--seconds) and the
    time left - the page shows "Time left 12:34 of 30:00" above the camera picture."""
    a, e, b = state.attention, state.eyes, state.behaviour
    pitch = settings.attention if settings is not None else None
    face = result.driver if result.landmarks is not None else None
    info: dict[str, Any] = {
        "mode": "drive",
        "t": _num(state.t),
        "face": result.landmarks is not None,
        "face_width_px": _num(face.width if face is not None else None, 0),
        "distance_cm": _num(a.pose.distance_cm if a.pose is not None else None, 0),
        "yaw": _num(a.yaw_deg),
        "pitch": _num(a.pitch_deg),
        "left_limit": _num(a.yaw_left_limit_deg),
        "right_limit": _num(a.yaw_right_limit_deg),
        "down_limit": _num(pitch.pitch_down_limit_deg if pitch is not None else 20.0),
        "up_limit": _num(pitch.pitch_up_limit_deg if pitch is not None else 20.0),
        "away_for_s": _num(a.away_for_s),
        "distraction_after_s": _num(a.distraction_after_s),
        "looking_away": a.looking_away,
        "out_of_view": a.out_of_view,
        "slow": a.slow,
        "calibrated": a.calibrated,
        "ear": _num(e.ear if e.measurable else None, 3),
        "close_below": _num(e.close_below, 3),
        "eyes_closed": e.closed,
        "perclos": _num(None if e.perclos is None else 100 * e.perclos),
        "phone": _num(None if b.phone.fraction is None else 100 * b.phone.fraction, 0),
        "cigarette": _num(None if b.cigarette.fraction is None else 100 * b.cigarette.fraction, 0),
        "belt_missing": _num(
            None if b.no_seatbelt.fraction is None else 100 * b.no_seatbelt.fraction, 0
        ),
        "belt_seen": b.belt_seen,
        "belt_visible": b.belt_visible,
        "belt_worn": b.belt_worn,
        "chest_light": _num(b.torso_brightness, 0),
        "conditions": sorted(str(c) for c in state.conditions),
        "motion": motion.describe() if motion is not None else "",
        "alerts_allowed": motion.alerts_allowed if motion is not None else True,
        "speed": vehicle.describe() if vehicle is not None else "",
        "drive_total_s": _num(drive_total_s, 0),
        "drive_left_s": _num(None if drive_left_s is None else max(0.0, drive_left_s), 0),
    }
    info["draw"] = draw_info(result, b, state.conditions)
    return info


def calibration_info(
    row: Any, result: Any, objects: Any, step: Any, left_s: float, number: int, total: int
) -> dict[str, Any]:
    """What the page shows while dms.calibrate runs: the step to do now, and the raw values."""
    info: dict[str, Any] = {
        "mode": "calibrate",
        "t": _num(row.t),
        "step": step.name,
        "prompt": step.prompt,
        "left_s": _num(left_s),
        "step_number": number,
        "steps": total,
        "face": row.face,
        "face_width_px": _num(row.face_width_px, 0),
        "distance_cm": _num(row.distance_cm, 0),
        "raw_yaw": _num(row.yaw),
        "raw_pitch": _num(row.pitch),
        "ear_left": _num(row.ear_left, 3),
        "ear_right": _num(row.ear_right, 3),
        "belt_seen": row.belt_seen,
        "chest_light": _num(row.torso_brightness, 0),
        "conditions": [],
    }
    info["draw"] = draw_info(result, None, (), objects)
    return info


def draw_info(result: Any, behaviour: Any, conditions: Any, objects: Any = None) -> dict:
    """The boxes and points for the picture, in camera pixels."""
    points = []
    if result.landmarks is not None:
        xy = result.landmarks.points[:, :2]
        points = [
            [round(float(x), 1), round(float(y), 1)] for x, y in xy[list(LEFT_EYE + RIGHT_EYE)]
        ]
    counted = set()
    found = []
    if behaviour is not None:
        counted = {id(d) for d in behaviour.counted}
        found = list(behaviour.objects)
    elif objects is not None:
        found = list(objects.detections)
    face = result.driver
    return {
        "face": _box(face.box) if face is not None else None,
        "eyes": points,
        "driver_zone": _box(behaviour.driver_zone) if behaviour is not None else None,
        "torso_zone": _box(behaviour.torso_zone) if behaviour is not None else None,
        "objects": [
            {
                "label": d.kind.value if d.kind is not None else d.label,
                "score": round(float(d.score), 2),
                "box": _box(d.box),
                "counted": id(d) in counted,
            }
            for d in found
        ],
        "alarm": bool(conditions),
    }


GREEN, YELLOW, BLUE, RED, GREY = (
    (80, 220, 80),
    (0, 220, 255),
    (255, 160, 40),
    (60, 60, 255),
    (170, 170, 170),
)


def draw_preview(image: np.ndarray, info: dict[str, Any], width: int) -> np.ndarray:
    """The picture for the phone: shrunk to `width`, with the boxes (few, thin: fast)."""
    height, full_width = image.shape[:2]
    scale = width / full_width
    small = cv2.resize(image, (width, round(height * scale)), interpolation=cv2.INTER_AREA)
    draw = info.get("draw", {})

    def rect(box: list[float] | None, color: tuple[int, int, int], thick: int = 1) -> None:
        if box:
            p1 = (round(box[0] * scale), round(box[1] * scale))
            p2 = (round(box[2] * scale), round(box[3] * scale))
            cv2.rectangle(small, p1, p2, color, thick)

    rect(draw.get("driver_zone"), YELLOW)
    rect(draw.get("torso_zone"), BLUE)
    rect(draw.get("face"), RED if draw.get("alarm") else GREEN, 2)
    for x, y in draw.get("eyes", []):
        cv2.circle(small, (round(x * scale), round(y * scale)), 1, GREEN, -1)
    for obj in draw.get("objects", []):
        color = RED if obj["counted"] else GREY
        rect(obj["box"], color, 2 if obj["counted"] else 1)
        x, y = round(obj["box"][0] * scale), round(obj["box"][1] * scale)
        text = f"{obj['label']} {obj['score']:.2f}"
        cv2.putText(small, text, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    return small


# ---------------------------------------------------------------------------------------
# The page. One file: HTML (what is on it), CSS (how it looks), JavaScript (what it does).
# The phone draws the gauges from /status.json, four times a second.
# ---------------------------------------------------------------------------------------

PAGE_HTML = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>DMS preview</title>
<style>
:root { --bg:#101418; --card:#1b2229; --text:#e8edf2; --dim:#8b98a5; --ok:#3ccf6e;
        --warn:#ffb020; --bad:#ff4d4d; --blue:#4aa3ff; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text);
       font:16px -apple-system, system-ui, sans-serif; padding:8px 10px 40px; }
img { width:100%; border-radius:10px; background:#000; aspect-ratio:16/9; display:block; }
.card { background:var(--card); border-radius:10px; padding:10px 12px; margin-top:8px; }
.row { display:flex; justify-content:space-between; align-items:baseline; gap:8px; }
.row b { flex:none; } .val { text-align:right; }
.big { font-size:26px; font-weight:700; }
.dim { color:var(--dim); font-size:13px; }
.chips span { display:inline-block; background:var(--bad); color:#fff; border-radius:14px;
              padding:3px 10px; margin:3px 4px 0 0; font-weight:600; font-size:14px; }
.ok { color:var(--ok); } .bad { color:var(--bad); } .warn { color:var(--warn); }
.gauge { position:relative; height:26px; background:#0b0f13; border-radius:6px;
         margin-top:6px; overflow:hidden; }
.zone { position:absolute; top:0; bottom:0; background:rgba(60,207,110,.22); }
.mark { position:absolute; top:0; bottom:0; width:2px; background:var(--warn); }
.needle { position:absolute; top:2px; bottom:2px; width:6px; margin-left:-3px;
          border-radius:3px; background:var(--text); }
.labels { display:flex; justify-content:space-between; font-size:12px; color:var(--dim); }
#prompt { font-size:24px; font-weight:700; line-height:1.25; }
#calib { display:none; border:2px solid var(--blue); }
#lost { display:none; color:var(--bad); font-weight:700; }
#timer { display:none; margin:0 2px 4px; }
#tbar { display:none; height:6px; background:#0b0f13; border-radius:3px; overflow:hidden;
        margin:0 0 6px; }
#tfill { height:100%; width:0; background:var(--blue); }
</style></head><body>
<div id="timer" class="row"><span class="dim" id="tlabel">Time left</span>
  <span><span class="big" id="tleft"></span> <span class="dim" id="ttotal"></span></span></div>
<div id="tbar"><div id="tfill"></div></div>
<img id="cam" src="/stream.mjpg" alt="camera">
<div id="roadbox" style="display:none">
  <img id="roadimg" alt="road" style="margin-top:8px">
  <div class="card"><div class="row"><b>Road</b><span id="roadtxt" class="dim val"></span></div>
    <div class="row"><b>Car ahead</b><span id="leadtxt" class="val"></span></div></div>
</div>
<div class="row"><span></span>
  <a href="/clips" class="dim" style="color:#7cc4ff">Event clips</a></div>
<div id="lost" class="card">No connection to the Pi - is it on, and on this Wi-Fi?</div>
<div id="calib" class="card">
  <div class="row"><span class="dim" id="stepno"></span><span class="big" id="left"></span></div>
  <div id="prompt"></div>
</div>
<div class="card">
  <div class="row"><span class="big" id="state">...</span>
    <span id="motion" class="dim"></span></div>
  <div class="chips" id="chips"></div>
</div>
<div class="card">
  <div class="row"><b>Head left / right</b><span id="yawtxt" class="dim"></span></div>
  <div class="gauge" id="yawg"><div class="zone" id="yawzone"></div>
    <div class="needle" id="yawn"></div></div>
  <div class="labels"><span>LEFT</span><span>road</span><span>RIGHT</span></div>
  <div class="row" style="margin-top:8px"><b>Head down / up</b>
    <span id="pitchtxt" class="dim"></span></div>
  <div class="gauge"><div class="zone" id="pitchzone"></div>
    <div class="needle" id="pitchn"></div></div>
  <div class="labels"><span>UP</span><span>road</span><span>DOWN</span></div>
</div>
<div class="card">
  <div class="row"><b>Eyes</b><span id="eyetxt" class="dim"></span></div>
  <div class="gauge"><div class="mark" id="eyemark"></div><div class="needle" id="eyen"></div></div>
  <div class="labels"><span>closed</span><span>open</span></div>
</div>
<div class="card">
  <div class="row"><b>Belt</b><span id="belt" class="val"></span></div>
  <div class="row"><b>Objects</b><span id="objs" class="dim val"></span></div>
  <div class="row"><b>Face</b><span id="face" class="dim val"></span></div>
  <div class="row" id="drvrow" style="display:none"><b>Driver</b>
    <span id="drv" class="val"></span></div>
</div>
<p class="dim">Yellow box: driver zone. Blue: chest (belt) zone. Red box: counted for the
driver. Gauges: green = on the road, white bar = now.</p>
<script>
const $ = (id) => document.getElementById(id);
const RANGE = 70;                       // the head gauges show -70 .. +70 degrees
const pos = (deg) => 50 - Math.max(-RANGE, Math.min(RANGE, deg)) / RANGE * 50;  // % from left
function zone(el, a, b) {
  el.style.left = Math.min(a, b) + "%";
  el.style.width = Math.abs(b - a) + "%";
}
function mmss(sec) {                    // 754 -> "12:34", 4000 -> "1:06:40"
  sec = Math.max(0, Math.round(sec));
  const h = Math.floor(sec / 3600), m = Math.floor(sec % 3600 / 60), x = sec % 60;
  const two = (v) => String(v).padStart(2, "0");
  return h ? h + ":" + two(m) + ":" + two(x) : m + ":" + two(x);
}
// 0.9.9 part 3: a drive this long has no real end time - car mode (auto_drive.sh: 12 h,
// it ends when the car is switched off). The page shows the time driven instead.
const CAR_MODE_S = 6 * 3600;
function timer(s, calib) {              // update 0.7.12: the drive's time left
  const on = !calib && s.drive_total_s != null && s.drive_left_s != null;
  $("timer").style.display = on ? "flex" : "none";
  $("tbar").style.display = on ? "block" : "none";
  if (!on) return;
  if (s.drive_total_s >= CAR_MODE_S) {  // 0.9.9 part 3: car mode - the drive ends with the car
    $("tlabel").textContent = "Driving for";
    $("tleft").textContent = mmss(s.drive_total_s - s.drive_left_s);
    $("tleft").className = "big";
    $("ttotal").textContent = "";
    $("tbar").style.display = "none";
    return;
  }
  $("tlabel").textContent = "Time left";
  const last = s.drive_left_s <= 60;    // the last minute: yellow
  $("tleft").textContent = mmss(s.drive_left_s);
  $("tleft").className = "big " + (last ? "warn" : "");
  $("ttotal").textContent = "of " + mmss(s.drive_total_s);
  const done = s.drive_total_s > 0 ? 1 - s.drive_left_s / s.drive_total_s : 1;
  $("tfill").style.width = Math.max(0, Math.min(100, done * 100)) + "%";
  $("tfill").style.background = last ? "var(--warn)" : "var(--blue)";
}
function show(s) {
  $("lost").style.display = "none";
  const calib = s.mode === "calibrate";
  timer(s, calib);
  $("calib").style.display = calib ? "block" : "none";
  if (calib) {
    $("stepno").textContent = "Step " + s.step_number + " of " + s.steps + " - " + s.step;
    $("left").textContent = Math.ceil(s.left_s) + " s";
    $("prompt").textContent = s.prompt;
  }
  const c = s.conditions || [];
  const found = calib ? "FACE FOUND" : "OK";
  $("state").textContent = c.length ? "ALERT" : (s.face ? found : "NO FACE");
  $("state").className = "big " + (c.length ? "bad" : (s.face ? "ok" : "warn"));
  $("chips").innerHTML = c.map((x) => "<span>" + x + "</span>").join("");
  $("motion").textContent = (s.motion || s.speed || "") +
    (s.alerts_allowed === false ? " - alerts off" : "");
  // Yaw: + = the driver's LEFT, drawn on the left of the gauge
  const yaw = calib ? s.raw_yaw : s.yaw, pitch = calib ? s.raw_pitch : s.pitch;
  if (!calib && s.left_limit != null) zone($("yawzone"), pos(s.left_limit), pos(-s.right_limit));
  $("yawzone").style.display = calib ? "none" : "block";
  $("yawn").style.left = (yaw == null ? 50 : pos(yaw)) + "%";
  $("yawn").style.display = yaw == null ? "none" : "block";
  $("yawtxt").textContent = yaw == null ? "no head pose" :
    (yaw > 0 ? "left " : "right ") + Math.abs(yaw).toFixed(0) + " deg" +
    (calib ? " (raw)" : "  limits L " + s.left_limit + " / R " + s.right_limit +
     (s.slow ? " (slow: wider)" : "")) + (s.out_of_view ? "  TURNED OUT OF VIEW" : "");
  $("pitchzone").style.display = calib ? "none" : "block";
  if (!calib) zone($("pitchzone"), pos(s.up_limit), pos(-s.down_limit));
  $("pitchn").style.left = (pitch == null ? 50 : pos(-pitch)) + "%";
  $("pitchn").style.display = pitch == null ? "none" : "block";
  $("pitchtxt").textContent = pitch == null ? "" : (pitch > 0 ? "down " : "up ") +
    Math.abs(pitch).toFixed(0) + " deg" + (s.away_for_s > 0 ? "  away " + s.away_for_s.toFixed(1) +
    " s (alert at " + s.distraction_after_s + " s)" : "");
  const ear = calib ? Math.max(s.ear_left || 0, s.ear_right || 0) || null : s.ear;
  const full = 0.4, ex = (v) => Math.min(100, v / full * 100);
  $("eyemark").style.display = s.close_below ? "block" : "none";
  if (s.close_below) $("eyemark").style.left = ex(s.close_below) + "%";
  $("eyen").style.display = ear == null ? "none" : "block";
  if (ear != null) $("eyen").style.left = ex(ear) + "%";
  $("eyetxt").textContent = ear == null ? "not measured (head turned?)" :
    "EAR " + ear.toFixed(3) + (s.close_below ? "  closed below " + s.close_below.toFixed(3) : "") +
    (s.eyes_closed ? "  CLOSED" : "") + (calib ? "  L " + s.ear_left + " R " + s.ear_right : "");
  const light = s.chest_light == null ? "" : "  light " + s.chest_light;
  $("belt").innerHTML = s.belt_seen == null ?
    '<span class="dim">no object frame / face' + light + '</span>' :
    (s.belt_seen ? '<span class="ok">seen</span>' : '<span class="warn">not seen</span>') +
    '<span class="dim">' + (s.belt_worn ? "  (memory: worn)" : "") +
    (s.belt_visible === false ? "  too dark to judge" : "") + light + "</span>";
  $("objs").textContent = calib ? "" : "phone " + (s.phone ?? "-") + "%, cigarette " +
    (s.cigarette ?? "-") + "%, belt missing " + (s.belt_missing ?? "-") + "%";
  $("face").textContent = s.face ?
    (s.face_width_px + " px wide, " + (s.distance_cm ?? "?") + " cm") : "not found";
  $("drvrow").style.display = s.driver ? "flex" : "none";  // 0.9.0: driver ID
  $("drv").textContent = s.driver || "";
  road(s.road);
}
function road(r) {                      // 0.9.7: the road camera
  $("roadbox").style.display = r ? "block" : "none";
  if (!r) return;
  if (!$("roadimg").src) $("roadimg").src = "/road.mjpg";
  if (!r.on) { $("roadtxt").innerHTML = '<span class="bad">off - ' + (r.error || "") + "</span>";
               $("leadtxt").textContent = ""; return; }
  $("roadtxt").textContent = (r.camera_fps ?? "-") + " fps, model " + (r.model_fps ?? "-") +
    "/s" + (r.model_ms != null ? " (" + r.model_ms + " ms)" : "") +
    (r.video_mb != null ? ", video " + r.video_mb + " MB" : "") +
    (r.video_dropped ? ", dropped " + r.video_dropped : "");
  const l = r.lead;
  $("leadtxt").innerHTML = !l ? '<span class="dim">none</span>' :
    l.label + " " + (l.dist_m != null ? l.dist_m + " m" :
    '<span class="dim">~' + l.width_dist_m + " m (not calibrated)</span>");
}
async function poll() {
  try {
    const r = await fetch("/status.json", {cache: "no-store"});
    show(await r.json());
  } catch (e) { $("lost").style.display = "block"; }
  setTimeout(poll, 250);
}
$("cam").onerror = () => setTimeout(() => { $("cam").src = "/stream.mjpg?" + Date.now(); }, 1000);
$("roadimg").onerror = () =>
  setTimeout(() => { $("roadimg").src = "/road.mjpg?" + Date.now(); }, 1000);
poll();
</script></body></html>
"""
