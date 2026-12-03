"""Face pipeline benchmark for the DMS (Stage 2).

Run it on the Pi, inside the project folder, with the virtual environment active:

    python -m dms.face_benchmark                 # real camera + Hailo-8, 10 seconds
    python -m dms.face_benchmark --simulated     # FakeCamera + simulated models, no hardware

Every frame goes through face detection and landmarks while the Stage 1 benchmark loop
measures frame rate and dropped frames. It saves an annotated snapshot and prints a report
ending in PASS or FAIL. Exit code: 0 = PASS, 1 = FAIL or camera/model error, 2 = wrong options.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from dms.camera import CameraError, CameraSettings, Frame, open_camera
from dms.camera_benchmark import BenchmarkResult, judge, read_cpu_temperature, run_benchmark
from dms.drawing import draw_face_result, draw_landmark_crop
from dms.face_pipeline import DEFAULT_DETECTOR, DEFAULT_LANDMARKS, FaceResult, open_face_analyzer
from dms.inference import ModelError
from dms.metrics import RunningStats

DEFAULT_SNAPSHOT = Path("recordings/stage2_face.jpg")
DEFAULT_LENS_POSITION = 1.5  # dioptres = sharp at 1 / 1.5 = 0.67 m, a typical driver distance
MINIMUM_FACE_PERCENT = 50.0  # below this, the timing of the landmark step was hardly measured


@dataclass
class FaceStats:
    """What the face pipeline did, frame after frame. record() is called once per frame."""

    frames: int = 0
    with_face: int = 0
    with_landmarks: int = 0
    timings_ms: dict[str, RunningStats] = field(default_factory=dict)  # one per pipeline step
    snapshot_frame: Frame | None = None  # the latest frame WITH landmarks, if any...
    snapshot_result: FaceResult | None = None
    last_frame: Frame | None = None  # ...otherwise the latest frame of all
    last_result: FaceResult | None = None

    def record(self, frame: Frame, result: FaceResult) -> None:
        self.frames += 1
        if result.driver is not None:
            self.with_face += 1
        if result.landmarks is not None:
            self.with_landmarks += 1
            self.snapshot_frame, self.snapshot_result = frame, result
        self.last_frame, self.last_result = frame, result
        for step, ms in result.timings_ms.items():
            # setdefault: the stats for this step, created the first time the step appears
            self.timings_ms.setdefault(step, RunningStats()).add(ms)

    @property
    def face_percent(self) -> float:
        return 100.0 * self.with_face / self.frames if self.frames else 0.0

    def mean_ms(self, step: str) -> float:
        stats = self.timings_ms.get(step)
        return stats.mean if stats else 0.0

    def progress_text(self) -> str:
        return f"face {self.face_percent:5.1f} %   pipeline {self.mean_ms('total'):5.1f} ms"


def judge_face(camera_result: BenchmarkResult, stats: FaceStats) -> tuple[bool, str]:
    """PASS needs Stage 1's rules (no frame drops) AND a face in most frames."""
    passed, reason = judge(camera_result)
    if not passed:
        return False, reason
    if stats.face_percent < MINIMUM_FACE_PERCENT:
        return False, (
            f"a face was found in only {stats.face_percent:.0f} % of frames - sit 0.5 to 1 m "
            "in front of the camera, facing it, with light on your face"
        )
    return True, "detection and landmarks keep up with the camera on every frame"


def describe_step(stats: FaceStats, step: str) -> str:
    """'prepare 1.2 + model 4.0 + decode 0.3 = 5.5 ms' for 'detect' or 'landmarks'."""
    parts = [(name, stats.mean_ms(f"{step}.{name}")) for name in ("prepare", "model", "decode")]
    if f"{step}.model" not in stats.timings_ms:
        return "not run (no face found)"
    total = sum(ms for _, ms in parts)
    return " + ".join(f"{name} {ms:.1f}" for name, ms in parts) + f" = {total:.1f} ms (mean)"


def format_face_report(
    camera_result: BenchmarkResult,
    stats: FaceStats,
    camera_line: str,
    models_line: str,
    snapshots: list[Path],
    temperature: float | None,
) -> str:
    """The final report as text (separate from printing, so tests can check it)."""
    passed, reason = judge_face(camera_result, stats)
    budget = 1000 / camera_result.target_fps
    total = stats.timings_ms.get("total", RunningStats())
    rows = [
        ("Camera", camera_line),
        ("Models", models_line),
        ("Measured over", f"{camera_result.span_s:.1f} s of camera time"),
        (
            "Frames",
            f"{camera_result.frames} received, {camera_result.dropped} dropped "
            f"({camera_result.drop_percent:.1f} %)",
        ),
        ("Camera rate", f"{camera_result.camera_fps:.2f} fps  (frames the sensor produced)"),
        ("Received rate", f"{camera_result.received_fps:.2f} fps  (frames this program got)"),
        (
            "Face found",
            f"{stats.with_face} of {stats.frames} frames ({stats.face_percent:.1f} %), "
            f"landmarks on {stats.with_landmarks}",
        ),
        ("Detection", describe_step(stats, "detect")),
        ("Landmarks", describe_step(stats, "landmarks")),
        (
            "Face pipeline",
            f"mean {total.mean:.1f} ms, max {total.maximum if total.count else 0:.1f} ms",
        ),
        (
            "Work per frame",
            f"mean {camera_result.work_ms.mean:.1f} ms, max {camera_result.work_ms.maximum:.1f} ms"
            f"  (budget {budget:.1f} ms)",
        ),
        ("CPU temp", f"{temperature:.1f} C" if temperature is not None else "not available"),
        ("Snapshot", ", ".join(str(path) for path in snapshots) or "not saved"),
        ("Result", f"{'PASS' if passed else 'FAIL'} - {reason}"),
    ]
    return "\n".join([""] + [f"{label:<14} : {value}" for label, value in rows])


def save_snapshots(stats: FaceStats, path: Path) -> list[Path]:
    """Save the annotated frame, and the landmark crop next to it. Returns the files written."""
    frame, result = stats.snapshot_frame, stats.snapshot_result
    if frame is None or result is None:  # no landmarks at all: show the last frame anyway
        frame, result = stats.last_frame, stats.last_result
    if frame is None or result is None:
        return []
    path.parent.mkdir(parents=True, exist_ok=True)
    # cv2.imwrite expects Blue-Green-Red - our frames already are, so no colour flip is needed
    # (Stage 1 used Pillow, which expects Red-Green-Blue).
    written = []
    if cv2.imwrite(str(path), draw_face_result(frame.image, result)):
        written.append(path)
    if result.landmarks is not None:
        crop_path = path.with_name(f"{path.stem}_crop{path.suffix}")
        if cv2.imwrite(str(crop_path), draw_landmark_crop(result.landmarks)):
            written.append(crop_path)
    return written


# ---------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------


def parse_lens_position(text: str) -> float | None:
    """A number of dioptres, or 'none' to leave the camera's focus alone."""
    if text.lower() == "none":
        return None
    try:
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected dioptres like 1.5, or none, got {text!r}"
        ) from None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Measure the DMS face pipeline.")
    parser.add_argument("--seconds", type=float, default=10.0, help="how long to run (10)")
    parser.add_argument("--fps", type=float, default=30.0, help="frames per second (30)")
    parser.add_argument(
        "--lens-position",
        type=parse_lens_position,
        default=DEFAULT_LENS_POSITION,
        help="fixed focus in dioptres = 1 / metres (1.5), or none",
    )
    parser.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR, help="SCRFD .hef")
    parser.add_argument("--landmarks", type=Path, default=DEFAULT_LANDMARKS, help="landmark .hef")
    parser.add_argument(
        "--score-threshold", type=float, default=0.5, help="minimum face score, 0 to 1 (0.5)"
    )
    parser.add_argument(
        "--simulated", action="store_true", help="FakeCamera + simulated models, no hardware"
    )
    parser.add_argument(
        "--snapshot", type=Path, default=DEFAULT_SNAPSHOT, help="where to save the annotated frame"
    )
    parser.add_argument("--no-snapshot", action="store_true", help="do not save snapshots")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point. Returns the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.seconds <= 0 or not 0 < args.score_threshold < 1:
        parser.error("--seconds must be positive and --score-threshold between 0 and 1")
    try:
        settings = CameraSettings(fps=args.fps, lens_position=args.lens_position)
    except ValueError as error:
        parser.error(str(error))

    camera = open_camera(settings, fake=args.simulated)
    stats = FaceStats()
    try:
        # Models first, then the camera: if a model cannot load, the camera is never opened.
        with (
            open_face_analyzer(
                args.detector, args.landmarks, args.simulated, args.score_threshold
            ) as analyzer,
            camera,
        ):
            print(f"Camera started: {camera.describe()}")
            print(f"Models loaded : {analyzer.describe()}")
            print(f"Measuring for {args.seconds:g} s - face the camera (Ctrl+C stops early)...")

            def process(frame: Frame) -> None:
                stats.record(frame, analyzer.analyze(frame.image))

            result = run_benchmark(
                camera, args.seconds, on_frame=process, extra_progress=stats.progress_text
            )
            camera_line, models_line = camera.describe(), analyzer.describe()
    except (CameraError, ModelError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    snapshots = [] if args.no_snapshot else save_snapshots(stats, args.snapshot)
    temperature = read_cpu_temperature()
    print(format_face_report(result, stats, camera_line, models_line, snapshots, temperature))
    passed, _ = judge_face(result, stats)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
