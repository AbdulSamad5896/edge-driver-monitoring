"""Tests for 0.9.7 fix 4: the driver camera's waiting line (no picture lost to a short
delay) and the CPU cores (road camera on core 0, the driver monitor on cores 1-3)."""

import json
import random
import shutil
import time

import pytest

from dms import cpu_cores, driver_monitor, frame_queue
from dms.camera import CameraError, CameraSettings, FakeCamera, FrameSource
from dms.camera_benchmark import run_benchmark
from dms.frame_queue import ReadAheadSource

HAS_FFMPEG = shutil.which("ffmpeg") is not None


def bursty_work(seed):
    """The Pi's pattern: 18 / 39 ms by turns (object model every 2nd picture), now and then
    a little extra, rarely a long frame (60-100 ms) - about 30.4 ms on average."""
    rnd, n = random.Random(seed), [0]

    def on_frame(frame):
        n[0] += 1
        ms = 39.0 if n[0] % 2 else 18.0
        if rnd.random() < 0.08:
            ms += rnd.uniform(5, 15)
        if rnd.random() < 0.01:
            ms += rnd.uniform(60, 100)
        time.sleep(ms / 1000)

    return on_frame


def run(depth, seconds=20, seed=1):
    camera = FakeCamera(CameraSettings(fps=30))
    if depth:
        camera = ReadAheadSource(camera, depth)
    with camera:
        result = run_benchmark(camera, seconds, on_frame=bursty_work(seed), progress=lambda s: 0)
    return camera, result


def test_the_waiting_line_saves_the_pictures_a_short_delay_would_lose():
    _, without = run(0)
    camera, with_line = run(4)
    assert without.dropped >= 4  # the old way: every long frame costs pictures
    assert with_line.dropped <= max(1, without.dropped // 4)  # a busy Pi: some slack
    assert with_line.work_ms.mean == pytest.approx(without.work_ms.mean, abs=1.0)
    assert camera.most_waiting <= 4


def test_pictures_come_in_order_and_keep_their_own_time():
    camera = ReadAheadSource(FakeCamera(CameraSettings(fps=30)), 4)
    with camera:
        stamps = []
        for _ in range(30):
            stamps.append(camera.read().timestamp_ns)
            time.sleep(0.05)  # slower than the camera: the line fills
    gaps = [b - a for a, b in zip(stamps, stamps[1:], strict=False)]
    assert all(g > 0 for g in gaps)  # in order, never twice
    assert camera.thrown_away > 0  # full line: the oldest went, never more than 4 behind
    assert max(gaps) <= 6 * camera.settings.frame_interval_ns


class BrokenCamera(FakeCamera):
    def __init__(self, settings, fail_after):
        super().__init__(settings)
        self.left = fail_after

    def _capture(self):
        self.left -= 1
        if self.left < 0:
            raise CameraError("the ribbon cable came loose")
        return super()._capture()


def test_a_camera_error_reaches_the_driver_loop():
    camera = ReadAheadSource(BrokenCamera(CameraSettings(fps=30), fail_after=5), 4)
    with camera:
        with pytest.raises(CameraError, match="ribbon cable"):
            for _ in range(20):
                camera.read()


class SilentCamera(FrameSource):
    def _open(self):
        pass

    def _capture(self):
        time.sleep(10)
        raise CameraError("never")

    def _close(self):
        pass

    def describe(self):
        return "silent"


def test_no_picture_for_too_long_is_an_error(monkeypatch):
    monkeypatch.setattr(frame_queue, "READ_TIMEOUT_S", 0.3)
    camera = ReadAheadSource(SilentCamera(CameraSettings()), 4)
    camera.start()
    started = time.monotonic()
    with pytest.raises(CameraError, match="no picture"):
        camera.read()
    assert time.monotonic() - started < 2
    camera._stop.set()  # the silent camera's reader sleeps; do not wait for it here


def test_the_real_cameras_details_are_still_there():
    inner = FakeCamera(CameraSettings(fps=30))
    inner.model_name = "imx708_wide_noir"
    camera = ReadAheadSource(inner, 4)
    assert camera.model_name == "imx708_wide_noir"
    assert camera.settings is inner.settings
    assert camera.describe().endswith("waiting line of 4 pictures")
    with pytest.raises(ValueError):
        ReadAheadSource(inner, 0)


def test_stopping_ends_the_reader_thread():
    camera = ReadAheadSource(FakeCamera(CameraSettings(fps=30)), 4)
    camera.start()
    camera.read()
    camera.stop()
    assert camera._thread is None and not camera.is_running


# --- CPU cores --------------------------------------------------------------------------------


def test_four_cores_split_three_for_the_driver_and_one_for_the_road(monkeypatch):
    monkeypatch.setattr(cpu_cores, "online", lambda: {0, 1, 2, 3})
    assert cpu_cores.driver_cores() == {1, 2, 3}
    monkeypatch.setattr(cpu_cores, "online", lambda: {0, 1})
    assert cpu_cores.driver_cores() == {0, 1}  # too few cores: no split


def test_pin_moves_every_thread(monkeypatch):
    calls = []
    monkeypatch.setattr(cpu_cores, "available", lambda: {0, 1, 2, 3})
    monkeypatch.setattr(cpu_cores, "online", lambda: {0, 1, 2, 3})
    monkeypatch.setattr(cpu_cores.os, "sched_setaffinity", lambda tid, c: calls.append((tid, c)))
    assert cpu_cores.pin({1, 2, 3}) == "cores 1, 2, 3"
    assert len(calls) >= 1 and all(c == {1, 2, 3} for _, c in calls)
    assert cpu_cores.pin({0}) == "core 0"
    assert cpu_cores.pin({0, 1, 2, 3}) == "not pinned"  # all of them: nothing to do


# --- the driver monitor ----------------------------------------------------------------------


def monitor(tmp_path, *extra, seconds="8"):
    prefix = tmp_path / "rec" / "drive9"
    code = driver_monitor.main(
        ["--simulated", "--vehicle", "scripted", "--audio", "none", "--seconds", seconds,
         "--prefix", str(prefix), "--road-min-free-gb", "0", *extra]
    )  # fmt: skip
    return code, prefix


def test_the_driver_monitor_uses_the_waiting_line(tmp_path, capsys):
    code, _ = monitor(tmp_path)
    out = capsys.readouterr().out
    assert code in (0, 1)
    assert "waiting line of 4 pictures" in out and "Waiting line      : at most" in out


def test_read_ahead_0_is_the_old_way(tmp_path, capsys):
    monitor(tmp_path, "--read-ahead", "0")
    out = capsys.readouterr().out
    assert "waiting line" not in out.lower()
    with pytest.raises(SystemExit):
        monitor(tmp_path, "--read-ahead", "20")


@pytest.mark.skipif(not HAS_FFMPEG, reason="no ffmpeg")
def test_the_road_program_says_its_core(tmp_path, capsys):
    monitor(tmp_path, "--road", "on")
    out = capsys.readouterr().out
    if len(cpu_cores.available()) >= 2:
        assert "; on core 0" in out


def test_the_waiting_line_changes_no_driver_event(tmp_path, capsys):
    _, old = monitor(tmp_path / "a", "--read-ahead", "0", seconds="20")
    _, new = monitor(tmp_path / "b", seconds="20")
    capsys.readouterr()

    def events(prefix):
        lines = prefix.with_name("drive9_events.jsonl").read_text().splitlines()
        return [(e["condition"], e["severity"]) for e in map(json.loads, lines)]

    assert events(old) == events(new) and events(old)


# --- fix 5: a program started by a pinned one can still move to core 0 --------------------------


@pytest.mark.skipif(
    len(cpu_cores.online()) < 2 or shutil.which("taskset") is None, reason="needs 2 cores"
)
def test_the_road_program_reaches_core_0_from_a_pinned_parent():
    import subprocess
    import sys

    code = (
        "import os; from dms.cpu_cores import pin; print(pin({0}), sorted(os.sched_getaffinity(0)))"
    )
    # the parent is on core 1 only - like the driver monitor on cores 1-3 on the Pi
    out = subprocess.run(["taskset", "-c", "1", sys.executable, "-c", code],
                         capture_output=True, text=True, check=True).stdout  # fmt: skip
    assert out.strip() == "core 0 [0]"


def test_online_cores_are_read_from_the_system():
    cores = cpu_cores.online()
    assert cores and cores >= cpu_cores.available()
