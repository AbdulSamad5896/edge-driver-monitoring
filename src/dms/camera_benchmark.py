"""Camera benchmark for the DMS (Stage 1).

Run it on the Pi, inside the project folder, with the virtual environment active:

    python -m dms.camera_benchmark                  # real camera, 10 seconds
    python -m dms.camera_benchmark --fake           # synthetic camera, no hardware needed
    python -m dms.camera_benchmark --work-ms 50     # pretend each frame needs 50 ms of work

It reads frames as fast as they come, measures the frame rate and dropped frames, saves
the last frame as a JPEG snapshot, and prints a report ending in PASS or FAIL.
Exit code: 0 = PASS, 1 = FAIL or camera error, 2 = wrong command-line options.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from dms.camera import (
    DEFAULT_SENSOR_SIZE,
    CameraError,
    CameraSettings,
    Frame,
    FrameSource,
    open_camera,
)
from dms.metrics import NANOSECONDS_PER_SECOND, DropCounter, FpsMeter, RunningStats

CPU_TEMPERATURE_FILE = Path("/sys/class/thermal/thermal_zone0/temp")
DEFAULT_SNAPSHOT = Path("recordings/stage1_snapshot.jpg")

# PASS rules: the camera must reach 95 % of the requested rate, and at most 1 % of frames
# may be dropped.
MINIMUM_RATE_FRACTION = 0.95
MAXIMUM_DROP_PERCENT = 1.0


@dataclass
class BenchmarkResult:
    """Everything measured during one benchmark run."""

    target_fps: float
    frames: int = 0  # frames our loop received
    dropped: int = 0  # frames the camera made that our loop never received
    first_timestamp_ns: int = 0
    last_timestamp_ns: int = 0
    wait_ms: RunningStats = field(default_factory=RunningStats)  # time blocked in read()
    work_ms: RunningStats = field(default_factory=RunningStats)  # time spent on our own work
    last_frame: Frame | None = None

    @property
    def span_s(self) -> float:
        """Seconds between the first and the last received frame (camera time)."""
        return (self.last_timestamp_ns - self.first_timestamp_ns) / NANOSECONDS_PER_SECOND

    @property
    def camera_fps(self) -> float:
        """Rate the sensor produced frames: received + dropped, over the time span."""
        if self.frames < 2 or self.span_s <= 0:
            return 0.0
        return (self.frames + self.dropped - 1) / self.span_s

    @property
    def received_fps(self) -> float:
        """Rate our program actually got frames."""
        if self.frames < 2 or self.span_s <= 0:
            return 0.0
        return (self.frames - 1) / self.span_s

    @property
    def drop_percent(self) -> float:
        produced = self.frames + self.dropped
        return 100.0 * self.dropped / produced if produced else 0.0


def run_benchmark(
    camera: FrameSource,
    seconds: float,
    work_ms: float = 0.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    progress: Callable[[str], None] = print,
    on_frame: Callable[[Frame], None] | None = None,
    extra_progress: Callable[[], str] | None = None,
) -> BenchmarkResult:
    """Read frames from a started camera for `seconds` and measure what happens.

    `work_ms` simulates the processing a later stage will do on each frame. `on_frame`, if
    given, is real work: it is called with every frame and its time counts as work (Stage 2
    passes face detection here). `extra_progress` adds text to each progress line.
    clock, sleep and progress can be replaced in tests.
    """
    target_fps = camera.settings.fps
    result = BenchmarkResult(target_fps=target_fps)
    fps_meter = FpsMeter(window=max(2, round(target_fps)))  # about one second of frames
    drops = DropCounter()

    start = clock()
    next_report = start + 1.0
    try:
        while clock() - start < seconds:
            before_read = clock()
            frame = camera.read()
            after_read = clock()

            # --- measure ---------------------------------------------------------------
            result.wait_ms.add((after_read - before_read) * 1000)
            drops.update(frame.timestamp_ns, camera.settings.frame_interval_ns)
            fps_meter.tick(frame.timestamp_ns / NANOSECONDS_PER_SECOND)
            if result.frames == 0:
                result.first_timestamp_ns = frame.timestamp_ns
            result.last_timestamp_ns = frame.timestamp_ns
            result.frames += 1
            result.last_frame = frame

            # --- the work done on each frame: real (on_frame), pretend (work_ms), or both --
            if on_frame is not None:
                on_frame(frame)
            if work_ms > 0:
                sleep(work_ms / 1000)
            result.work_ms.add((clock() - after_read) * 1000)

            # --- one progress line per second ------------------------------------------
            if after_read >= next_report:
                line = (
                    f"  {after_read - start:4.1f} s   {fps_meter.fps:5.1f} fps   "
                    f"frames {result.frames:5d}   dropped {drops.total_dropped:4d}"
                )
                if extra_progress is not None:
                    line += "   " + extra_progress()
                progress(line)
                next_report += 1.0
    except KeyboardInterrupt:
        progress("  stopped early with Ctrl+C - reporting what was measured so far")

    result.dropped = drops.total_dropped
    return result


def judge(result: BenchmarkResult) -> tuple[bool, str]:
    """Decide PASS or FAIL and explain why, in one sentence."""
    if result.frames < 2:
        return False, "fewer than 2 frames received - nothing to measure"
    needed = MINIMUM_RATE_FRACTION * result.target_fps
    if result.camera_fps < needed:
        return False, (
            f"the camera produced {result.camera_fps:.1f} fps, below {needed:.1f} fps "
            "(95 % of the target) - choose a lower --fps or a faster sensor mode"
        )
    if result.drop_percent > MAXIMUM_DROP_PERCENT:
        budget = 1000 / result.target_fps
        return False, (
            f"{result.drop_percent:.1f} % of frames dropped - the loop needs "
            f"{result.work_ms.mean:.1f} ms of work per frame but the budget is {budget:.1f} ms"
        )
    return True, "the camera delivers the target frame rate with no meaningful frame drops"


def save_snapshot(frame: Frame, path: Path) -> None:
    """Save a frame as a JPEG. Our frames are BGR; Pillow expects RGB, so flip the channels."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = np.ascontiguousarray(frame.image[:, :, ::-1])
    Image.fromarray(rgb).save(path, quality=90)


def read_cpu_temperature(path: Path = CPU_TEMPERATURE_FILE) -> float | None:
    """CPU temperature in degrees Celsius, or None where the file does not exist (a Mac)."""
    try:
        return int(path.read_text().strip()) / 1000  # the file holds millidegrees
    except (OSError, ValueError):
        return None


def format_report(
    result: BenchmarkResult, camera_line: str, snapshot: Path | None, temperature: float | None
) -> str:
    """Build the final report as text (separate from printing, so tests can check it)."""
    passed, reason = judge(result)
    budget = 1000 / result.target_fps
    rows = [
        ("Camera", camera_line),
        ("Measured over", f"{result.span_s:.1f} s of camera time"),
        (
            "Frames",
            f"{result.frames} received, {result.dropped} dropped ({result.drop_percent:.1f} %)",
        ),
        ("Camera rate", f"{result.camera_fps:.2f} fps  (frames the sensor produced)"),
        ("Received rate", f"{result.received_fps:.2f} fps  (frames this program got)"),
        (
            "Wait in read",
            f"mean {result.wait_ms.mean:.1f} ms, max {result.wait_ms.maximum:.1f} ms",
        ),
        (
            "Work per frame",
            f"mean {result.work_ms.mean:.1f} ms, max {result.work_ms.maximum:.1f} ms"
            f"  (budget {budget:.1f} ms)",
        ),
        ("CPU temp", f"{temperature:.1f} C" if temperature is not None else "not available"),
        ("Snapshot", str(snapshot) if snapshot else "not saved"),
        ("Result", f"{'PASS' if passed else 'FAIL'} - {reason}"),
    ]
    lines = [""] + [f"{label:<14} : {value}" for label, value in rows]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------


def parse_size(text: str) -> tuple[int, int]:
    """Turn '1280x720' into (1280, 720). argparse calls this for --size."""
    try:
        width_text, height_text = text.lower().split("x")
        return int(width_text), int(height_text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected WIDTHxHEIGHT like 1280x720, got {text!r}"
        ) from None


def parse_sensor_size(text: str) -> tuple[int, int] | None:
    """Like parse_size, but 'auto' means: let picamera2 choose the sensor mode."""
    return None if text.lower() == "auto" else parse_size(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Measure the DMS camera pipeline.")
    parser.add_argument("--seconds", type=float, default=10.0, help="how long to run (10)")
    parser.add_argument("--fps", type=float, default=30.0, help="frames per second to ask for")
    parser.add_argument(
        "--size", type=parse_size, default=(1280, 720), help="output image size (1280x720)"
    )
    default_sensor = f"{DEFAULT_SENSOR_SIZE[0]}x{DEFAULT_SENSOR_SIZE[1]}"
    parser.add_argument(
        "--sensor-size",
        type=parse_sensor_size,
        default=DEFAULT_SENSOR_SIZE,
        help=f"sensor mode to use, or 'auto' ({default_sensor})",
    )
    parser.add_argument(
        "--work-ms", type=float, default=0.0, help="simulated processing time per frame"
    )
    parser.add_argument(
        "--camera",
        choices=("driver", "road"),
        default="driver",
        help="0.9.7: which camera - driver (the NoIR one, default) or road",
    )
    parser.add_argument("--fake", action="store_true", help="use the synthetic FakeCamera")
    parser.add_argument(
        "--snapshot", type=Path, default=DEFAULT_SNAPSHOT, help="where to save the last frame"
    )
    parser.add_argument("--no-snapshot", action="store_true", help="do not save a snapshot")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point. Returns the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.seconds <= 0 or args.work_ms < 0:
        parser.error("--seconds must be positive and --work-ms cannot be negative")
    try:
        settings = CameraSettings(
            width=args.size[0],
            height=args.size[1],
            fps=args.fps,
            sensor_size=args.sensor_size,
            camera_role=args.camera,  # 0.9.7
        )
    except ValueError as error:
        parser.error(str(error))  # prints the message and exits with code 2

    camera = open_camera(settings, fake=args.fake)
    try:
        with camera:
            print(f"Camera started: {camera.describe()}")
            print(f"Measuring for {args.seconds:g} s (Ctrl+C stops early)...")
            result = run_benchmark(camera, args.seconds, work_ms=args.work_ms)
            camera_line = camera.describe()
    except CameraError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    snapshot = None
    if not args.no_snapshot and result.last_frame is not None:
        save_snapshot(result.last_frame, args.snapshot)
        snapshot = args.snapshot

    print(format_report(result, camera_line, snapshot, read_cpu_temperature()))
    passed, _ = judge(result)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
