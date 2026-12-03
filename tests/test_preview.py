"""Automated tests for dms.preview: the live page for the phone - a real web server on this
computer (port 0 = any free port), real HTTP requests, real JPEG pictures."""

import json
import threading
import time
import urllib.request

import numpy as np
import pytest

from dms import driver_monitor as dm
from dms.preview import (
    PAGE_HTML,
    PreviewError,
    PreviewServer,
    PreviewSettings,
    draw_preview,
)

INFO = {
    "mode": "drive",
    "face": True,
    "yaw": 12.5,
    "conditions": ["DISTRACTED"],
    "draw": {"face": [500, 200, 700, 420], "eyes": [[560, 280]], "objects": [], "alarm": True},
}


def get(url, limit=None):
    with urllib.request.urlopen(url, timeout=5) as answer:
        return answer.headers, answer.read(limit) if limit else answer.read()


@pytest.fixture
def preview():
    with PreviewServer(PreviewSettings(port=0, host="127.0.0.1")) as server:
        yield server


def picture():
    image = np.zeros((720, 1280, 3), np.uint8)
    image[:, :, 1] = np.linspace(0, 255, 1280, dtype=np.uint8)  # something to compress
    return image


def test_the_page_is_served(preview):
    headers, body = get(f"http://127.0.0.1:{preview.port}/")
    assert headers["Content-Type"].startswith("text/html")
    assert b"stream.mjpg" in body and b"status.json" in body


def test_nobody_watching_means_no_work(preview):
    assert not preview.watched and not preview.wants_frame()


def test_status_json_says_what_was_decided(preview):
    get(f"http://127.0.0.1:{preview.port}/status.json")  # the page asks: now it is watched
    assert preview.wants_frame()
    preview.publish(picture(), INFO)
    _, body = get(f"http://127.0.0.1:{preview.port}/status.json")
    status = json.loads(body)
    assert status["yaw"] == 12.5 and status["conditions"] == ["DISTRACTED"]
    assert "draw" not in status and status["viewers"] == 0


def test_the_stream_sends_jpeg_pictures(preview):
    def feed():
        for _ in range(40):
            preview.publish(picture(), INFO)
            time.sleep(0.05)

    threading.Thread(target=feed, daemon=True).start()
    headers, start = get(f"http://127.0.0.1:{preview.port}/stream.mjpg", limit=60_000)
    assert headers["Content-Type"] == "multipart/x-mixed-replace; boundary=dmsframe"
    assert b"--dmsframe" in start and b"\xff\xd8" in start  # a JPEG starts with FF D8


def test_the_picture_is_shrunk_and_drawn():
    small = draw_preview(picture(), INFO, 640)
    assert small.shape == (360, 640, 3)
    assert tuple(small[100, 250]) == (60, 60, 255)  # the red face box (alarm), scaled by 1/2


def test_a_wrong_address_is_404(preview):
    with pytest.raises(urllib.error.HTTPError) as error:
        get(f"http://127.0.0.1:{preview.port}/nothing")
    assert error.value.code == 404


def test_a_port_in_use_is_a_clear_error(preview):
    with pytest.raises(PreviewError, match="Try --preview 8081"):
        PreviewServer(PreviewSettings(port=preview.port, host="127.0.0.1")).start()


def test_wrong_settings_are_refused():
    with pytest.raises(PreviewError):
        PreviewSettings(fps=0)


def test_the_page_draws_left_on_the_left():
    # yaw + = the driver's left; pos() puts positive degrees left of the middle
    assert "50 - Math.max(-RANGE, Math.min(RANGE, deg)) / RANGE * 50" in PAGE_HTML


def test_driver_monitor_runs_with_the_preview(capsys):
    assert dm.main(["--simulated", "--seconds", "1", "--no-files", "--preview", "0"]) == 0
    out = capsys.readouterr().out
    assert "Preview       : http://" in out and "Preview           : port " in out


def test_calibrate_runs_with_the_preview(tmp_path, monkeypatch, capsys):
    from dataclasses import replace

    import dms.calibrate as calibrate

    short = tuple(
        replace(s, seconds=0.5, skip_start_s=0.1, skip_end_s=0.0) for s in calibrate.STEPS
    )
    monkeypatch.setattr(calibrate, "STEPS", short)
    monkeypatch.chdir(tmp_path)
    argv = ["--simulated", "--audio", "none", "--preview", "0", "--no-wait", "--out", "s.json"]
    assert calibrate.main(argv) == 0
    assert "Preview: http://" in capsys.readouterr().out
