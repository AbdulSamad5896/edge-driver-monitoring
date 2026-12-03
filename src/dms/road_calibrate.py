"""Road camera check and calibration (update 0.9.7): is it mounted right, and how far is far?

Run it with the driver monitor STOPPED (only one program can use a camera):

    python -m dms.road_calibrate --check            the picture, focus, light: PASS / FAIL
    python -m dms.road_calibrate --rotate 180       the picture is upside down: turn it
    python -m dms.road_calibrate --height-cm 128    the camera's height above the road
    python -m dms.road_calibrate --distance 10      a car parked 10 m straight ahead
    python -m dms.road_calibrate --show             what is saved, and the tape-test table
    python -m dms.road_calibrate --clear-samples    start the tape test again

The tape test (see road_geometry.py for the maths): park behind a car on flat ground,
measure from the spot on the ground under the road camera to the car's rear bumper, and
run --distance with that number. Do it at 5, 10, 15, 20 and 30 m. From two distances on,
the program fits the horizon row and the focal length, and checks every distance against
a fit made WITHOUT it (an honest test). PASS = every distance within 10 % and the focal
length within 10 % of the lens's - then the distances are used on your drives.

Everything is saved in config/road_calibration.json - never in config/dms_settings.json.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from dms.camera import CameraError, FrameSource, open_camera
from dms.inference import ModelError
from dms.object_detection import ObjectDetector
from dms.object_labels import COCO_LABELS
from dms.road_geometry import (
    CALIBRATION_PATH,
    VEHICLE_LABELS,
    DistanceSample,
    RoadCalibration,
    fit_samples,
    lens_of,
    load_calibration,
    nominal_focal_px,
    road_objects,
    save_calibration,
)
from dms.road_part import (
    DEFAULT_ROAD_MODEL,
    draw_road,
    road_camera_settings,
    scripted_road_model,
)
from dms.safe_files import write_image_safely

CHECK_PICTURE = Path("recordings/road_check.jpg")
MIN_SHARPNESS = 60.0  # variance of the Laplacian in the middle of the picture: below = blurry
BRIGHTNESS_RANGE = (40.0, 220.0)  # mean grey level: too dark / too bright outside this
MIN_SEEN_PERCENT = 60.0  # --distance: the car must be found in this share of the pictures


def sharpness(image: np.ndarray) -> float:
    """How sharp the middle of the picture is: the variance of the Laplacian (edges).

    A blurry picture has soft edges, so the Laplacian (a second derivative) is small
    everywhere and varies little."""
    h, w = image.shape[:2]
    middle = image[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    grey = cv2.cvtColor(middle, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def brightness(image: np.ndarray) -> float:
    return float(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).mean())


@contextmanager
def open_detector(args: argparse.Namespace) -> Iterator[ObjectDetector | None]:
    """The road model (the Hailo's yolov8s), scripted with --simulated, None with --no-model."""
    if args.no_model:
        yield None
        return
    if args.simulated:
        yield ObjectDetector(scripted_road_model(15.0), COCO_LABELS, 0.3, 40)
        return
    from dms.hailo_runtime import HailoDevice

    if not args.model.is_file():
        raise ModelError(f"road model {args.model} not found - or use --no-model")
    with HailoDevice() as device:
        yield ObjectDetector(device.load(args.model), COCO_LABELS, 0.3, 40)


def use_camera_lens(camera: FrameSource, calibration: RoadCalibration) -> None:
    """Fix 2: standard or wide lens, from the camera's name (imx708 / imx708_wide)."""
    model = getattr(camera, "model_name", "")
    if model and model != "unknown camera":
        calibration.use_lens(lens_of(model))


def grab(camera: FrameSource, seconds: float) -> list[np.ndarray]:
    """The pictures of `seconds` seconds (after half a second for exposure to settle)."""
    images: list[np.ndarray] = []
    start = time.monotonic()
    while time.monotonic() - start < seconds + 0.5:
        frame = camera.read()
        if time.monotonic() - start >= 0.5:
            images.append(frame.image)
    return images


# ---------------------------------------------------------------------------------------
# --check
# ---------------------------------------------------------------------------------------


def run_check(args: argparse.Namespace, calibration: RoadCalibration) -> int:
    camera = open_camera(road_camera_settings(rotate_180=calibration.rotate_180), args.simulated)
    with open_detector(args) as detector, camera:
        use_camera_lens(camera, calibration)
        print(f"Road camera   : {camera.describe()}")
        images = grab(camera, args.seconds)
        found: dict[str, int] = {}
        objects = []
        if detector is not None:
            for image in images[:: max(1, len(images) // 10)]:  # about 10 model runs
                objects = road_objects(detector.detect(image).detections, calibration)
                for o in objects:
                    found[o.label] = found.get(o.label, 0) + 1
    if len(images) < 2:
        print("FAIL - no pictures from the road camera")
        return 1
    fps = (len(images) - 1) / args.seconds if args.seconds > 0 else 0.0
    last = images[-1]
    sharp, light = sharpness(last), brightness(last)
    picture = draw_road(last, objects, None, calibration, last.shape[1])
    if calibration.camera_height_m is None:  # still show where "level" would be
        cv2.line(
            picture, (0, last.shape[0] // 2), (last.shape[1], last.shape[0] // 2), (0, 200, 255), 1
        )
    cv2.line(
        picture, (last.shape[1] // 2, 0), (last.shape[1] // 2, last.shape[0]), (0, 200, 255), 1
    )
    write_image_safely(args.picture, picture)
    print(f"Pictures      : {len(images)} in {args.seconds:g} s ({fps:.1f} fps)")
    print(f"Sharpness     : {sharp:.0f} (needs {MIN_SHARPNESS:g}; focus is fixed at infinity)")
    print(
        f"Brightness    : {light:.0f} of 255 "
        f"(good: {BRIGHTNESS_RANGE[0]:g} - {BRIGHTNESS_RANGE[1]:g})"
    )
    seen = ", ".join(f"{k} {v}" for k, v in sorted(found.items())) or "nothing"
    if detector is not None:
        print(f"Road model    : {detector.describe()} - seen: {seen}")
    print(f"Calibration   : {calibration.describe()}")
    print(f"Picture       : {args.picture}  (orange lines: the middle of the picture)")
    problems = []
    if fps < 12:
        problems.append(f"only {fps:.1f} fps (needs about 15)")
    if sharp < MIN_SHARPNESS and not args.simulated:
        problems.append("blurry - clean the lens and the windshield; is the lens cap off?")
    if not BRIGHTNESS_RANGE[0] <= light <= BRIGHTNESS_RANGE[1] and not args.simulated:
        problems.append("too dark or too bright - check by daylight, lens not covered")
    if problems:
        print("Result        : FAIL - " + "; ".join(problems))
        return 1
    print(
        "Result        : PASS - look at the picture: road in the lower half, sky and bonnet small"
    )
    return 0


# ---------------------------------------------------------------------------------------
# --distance (the tape test)
# ---------------------------------------------------------------------------------------


def measure_car(images: list[np.ndarray], detector: ObjectDetector, calibration: RoadCalibration):
    """The car straight ahead in each picture -> (bottoms, widths, centres)."""
    bottoms, widths, centres = [], [], []
    for image in images:
        objects = road_objects(detector.detect(image).detections, calibration)
        cars = [o for o in objects if o.label in VEHICLE_LABELS]
        if not cars:
            continue
        # the car straight ahead: the biggest box near the middle
        middle = calibration.center_x
        best = max(
            cars, key=lambda o: (o.box[2] - o.box[0]) - abs((o.box[0] + o.box[2]) / 2 - middle)
        )
        bottoms.append(best.box[3])
        widths.append(best.box[2] - best.box[0])
        centres.append((best.box[0] + best.box[2]) / 2)
    return bottoms, widths, centres


def fit_table(calibration: RoadCalibration) -> tuple[bool, list[str]]:
    """Fit the samples; the lines of the table; whether the fit passed."""
    samples = sorted(calibration.samples, key=lambda s: s.distance_m)
    lines = [f"Tape test     : {len(samples)} distance(s)"]
    if calibration.camera_height_m is None:
        lines.append("              needs the camera height first: --height-cm")
        return False, lines
    if len(samples) < 2:
        lines.append("              measure at least one more distance (best: 5, 10, 15, 20, 30 m)")
        return False, lines
    fit = fit_samples(samples, calibration.camera_height_m, calibration.width, calibration.lens)
    lines.append("  measured   estimated   error   car width")
    for sample, error, width in zip(samples, fit.errors_pct, fit.width_m, strict=True):
        estimate = sample.distance_m * (1 + error / 100)
        lines.append(
            f"  {sample.distance_m:6.1f} m   {estimate:7.1f} m   {error:+5.1f} %   {width:5.2f} m"
        )
    nominal = nominal_focal_px(calibration.width, calibration.lens)
    lines.append(
        f"Fitted        : horizon row {fit.horizon_y:.0f}, focal length {fit.focal_px:.0f} px "
        f"(lens: {nominal:.0f} px)"
    )
    lines.append(f"Result        : {'PASS' if fit.passed else 'FAIL'} - {fit.reason}")
    if fit.passed:
        calibration.horizon_y = fit.horizon_y
        calibration.focal_px = fit.focal_px
        calibration.fitted = True
    return fit.passed, lines


def run_distance(args: argparse.Namespace, calibration: RoadCalibration) -> int:
    if not 2.0 <= args.distance <= 60.0:
        print("ERROR: --distance must be between 2 and 60 metres", file=sys.stderr)
        return 2
    if args.simulated:  # the scripted car stands still at the asked distance
        from dms import road_part

        road_part.SIMULATED_CAR_DISTANCE_M = args.distance
    camera = open_camera(road_camera_settings(rotate_180=calibration.rotate_180), args.simulated)
    with open_detector(args) as detector, camera:
        if detector is None:
            print("ERROR: the tape test needs the road model (no --no-model)", file=sys.stderr)
            return 2
        use_camera_lens(camera, calibration)
        print(f"Road camera   : {camera.describe()}")
        print(f"Measuring the car {args.distance:g} m ahead for {args.seconds:g} s - stay still...")
        images = grab(camera, args.seconds)
        bottoms, widths, centres = measure_car(images, detector, calibration)
    seen = 100.0 * len(bottoms) / max(len(images), 1)
    print(f"Car found     : in {len(bottoms)} of {len(images)} pictures ({seen:.0f} %)")
    if seen < MIN_SEEN_PERCENT:
        print(
            f"Result        : FAIL - the car must be found in {MIN_SEEN_PERCENT:g} % of the "
            "pictures: is it straight ahead, in daylight, the whole car in the picture?"
        )
        return 1
    sample = DistanceSample(
        args.distance, statistics.median(bottoms), statistics.median(widths), len(bottoms)
    )
    print(f"Car           : bottom row {sample.bottom_y:.0f}, {sample.width_px:.0f} px wide")
    calibration.samples = [
        s for s in calibration.samples if abs(s.distance_m - args.distance) > 0.05
    ] + [sample]
    if len(calibration.samples) >= 2:
        calibration.center_x = float(statistics.median(centres))
    passed, lines = fit_table(calibration)
    for line in lines:
        print(line)
    save_calibration(calibration, args.calibration)
    print(f"Saved         : {args.calibration}")
    return 0 if passed or len(calibration.samples) < 2 else 1


# ---------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="0.9.7: check and calibrate the road camera.")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--check", action="store_true", help="picture, focus, light: PASS / FAIL")
    what.add_argument("--rotate", type=int, choices=(0, 180), help="turn the picture (degrees)")
    what.add_argument("--height-cm", type=float, help="the camera's height above the road (cm)")
    what.add_argument("--distance", type=float, help="tape test: a car this many metres ahead")
    what.add_argument("--show", action="store_true", help="the saved calibration and the table")
    what.add_argument("--clear-samples", action="store_true", help="start the tape test again")
    parser.add_argument("--seconds", type=float, default=5.0, help="how long to look (5)")
    parser.add_argument("--model", type=Path, default=DEFAULT_ROAD_MODEL, help="road model .hef")
    parser.add_argument("--no-model", action="store_true", help="--check without the model")
    parser.add_argument("--simulated", action="store_true", help="FakeCamera + a scripted road")
    parser.add_argument(
        "--calibration", type=Path, default=CALIBRATION_PATH, help=argparse.SUPPRESS
    )
    parser.add_argument("--picture", type=Path, default=CHECK_PICTURE, help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        calibration = load_calibration(args.calibration)
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    if args.rotate is not None:
        calibration.rotate_180 = args.rotate == 180
        if calibration.samples:  # the tape test was measured on the other picture
            calibration.samples, calibration.fitted = [], False
            calibration.horizon_y = calibration.height / 2
            calibration.center_x = calibration.width / 2
            calibration.focal_px = nominal_focal_px(calibration.width, calibration.lens)
            print("Tape test     : cleared - measure the distances again")
        save_calibration(calibration, args.calibration)
        print(f"Road picture  : turned {args.rotate} degrees - saved {args.calibration}")
        return 0
    if args.height_cm is not None:
        if not 50 <= args.height_cm <= 400:
            print("ERROR: --height-cm must be between 50 and 400", file=sys.stderr)
            return 2
        calibration.camera_height_m = args.height_cm / 100
        calibration.fitted = False  # the old fit used the old height
        print(f"Camera height : {args.height_cm:g} cm")
        if len(calibration.samples) >= 2:
            for line in fit_table(calibration)[1]:
                print(line)
        save_calibration(calibration, args.calibration)
        print(f"Saved         : {args.calibration}")
        return 0
    if args.show:
        print(f"Calibration   : {calibration.describe()}  ({args.calibration})")
        for line in fit_table(calibration)[1]:
            print(line)
        return 0
    if args.clear_samples:
        calibration.samples = []
        calibration.fitted = False
        calibration.horizon_y = calibration.height / 2
        calibration.center_x = calibration.width / 2
        calibration.focal_px = nominal_focal_px(calibration.width, calibration.lens)
        save_calibration(calibration, args.calibration)
        print(f"Tape test cleared (camera height kept) - saved {args.calibration}")
        return 0
    try:
        if args.check:
            return run_check(args, calibration)
        return run_distance(args, calibration)
    except (CameraError, ModelError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        print("Is the driver monitor running? Stop it first: pkill -f dms.driver_monitor")
        return 1


if __name__ == "__main__":
    sys.exit(main())
