"""Automated tests for dms.camera_benchmark."""

import argparse

import numpy as np
import pytest
from PIL import Image

from dms import camera_benchmark as cb
from dms.camera import CameraSettings, FakeCamera, Frame


def run_fake(fake_clock, seconds=1.0, work_ms=0.0, fps=30.0):
    """Run the benchmark on a FakeCamera with the fake clock: instant and repeatable."""
    camera = FakeCamera(CameraSettings(fps=fps), fake_clock.monotonic_ns, fake_clock.sleep)
    lines = []
    with camera:
        result = cb.run_benchmark(
            camera,
            seconds,
            work_ms=work_ms,
            clock=fake_clock.monotonic,
            sleep=fake_clock.sleep,
            progress=lines.append,
        )
    return result, lines


def test_fast_loop_gets_every_frame_and_passes(fake_clock):
    result, lines = run_fake(fake_clock, seconds=2.0)
    assert 60 <= result.frames <= 62  # the last read may finish just after 2.0 s
    assert result.dropped == 0
    assert result.camera_fps == pytest.approx(30.0, rel=0.01)
    assert len(lines) >= 1  # at least one progress line was printed
    passed, _ = cb.judge(result)
    assert passed


def test_slow_loop_drops_frames_and_fails(fake_clock):
    result, _ = run_fake(fake_clock, seconds=2.0, work_ms=50)  # budget is 33.3 ms
    assert result.dropped > 0
    assert result.camera_fps == pytest.approx(30.0, rel=0.01)  # the camera itself is fine
    assert result.received_fps < 25
    passed, reason = cb.judge(result)
    assert not passed
    assert "dropped" in reason


def test_on_frame_is_real_work(fake_clock):
    camera = FakeCamera(CameraSettings(), fake_clock.monotonic_ns, fake_clock.sleep)
    seen = []

    def slow_work(frame):  # pretend face detection that takes 20 ms
        seen.append(frame.index)
        fake_clock.sleep(0.020)

    lines = []
    with camera:
        result = cb.run_benchmark(
            camera,
            1.5,  # long enough for one progress line, at 1 s
            clock=fake_clock.monotonic,
            sleep=fake_clock.sleep,
            progress=lines.append,
            on_frame=slow_work,
            extra_progress=lambda: "faces 1",
        )
    assert seen == list(range(result.frames))  # called once for every frame, in order
    assert result.work_ms.mean == pytest.approx(20.0)
    assert result.dropped == 0  # 20 ms fits in the 33.3 ms budget
    assert lines[0].endswith("faces 1")


def test_report_mentions_the_verdict(fake_clock):
    result, _ = run_fake(fake_clock)
    report = cb.format_report(result, "FakeCamera", None, 51.5)
    assert "PASS" in report
    assert "51.5 C" in report


def test_parse_size():
    assert cb.parse_size("1280x720") == (1280, 720)
    assert cb.parse_sensor_size("auto") is None
    with pytest.raises(argparse.ArgumentTypeError):
        cb.parse_size("1280 by 720")


def test_snapshot_flips_bgr_to_rgb(tmp_path):
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[:, :, 0] = 255  # pure BLUE in Blue-Green-Red order
    path = tmp_path / "snap.jpg"
    cb.save_snapshot(Frame(image, 0, 0), path)
    red, green, blue = Image.open(path).getpixel((32, 32))
    assert blue > 200 and red < 50 and green < 50  # still blue once saved as RGB


def test_cpu_temperature(tmp_path):
    temperature_file = tmp_path / "temp"
    temperature_file.write_text("52123\n")
    assert cb.read_cpu_temperature(temperature_file) == pytest.approx(52.123)
    assert cb.read_cpu_temperature(tmp_path / "missing") is None


def test_main_with_fake_camera_end_to_end(tmp_path, capsys):
    snapshot = tmp_path / "snap.jpg"
    exit_code = cb.main(["--fake", "--seconds", "0.5", "--snapshot", str(snapshot)])
    assert exit_code == 0
    assert "Result         : PASS" in capsys.readouterr().out
    assert Image.open(snapshot).size == (1280, 720)


def test_main_rejects_an_odd_size():
    with pytest.raises(SystemExit) as stop:
        cb.main(["--fake", "--size", "1281x720"])
    assert stop.value.code == 2
