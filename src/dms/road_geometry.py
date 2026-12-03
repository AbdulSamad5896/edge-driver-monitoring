"""Road geometry for the road camera (update 0.9.7): how far away is the car in front?

One camera cannot measure distance directly, but the road is (nearly) flat, and we know
how high the camera sits above it. A car's wheels touch the road; the further away the car,
the closer its wheels appear to the horizon in the picture:

        camera (height H above the road)
          o  - - - - - - - - - - - - - - - - - - - - - - - - - - - - horizon (row y_h)
          | \\
        H |    \\        the ray to the wheels goes down by H over a distance D:
          |       \\     in the picture that is  (y_wheels - y_h) = f * H / D  pixels
     road ==============[car]==                 so  D = f * H / (y_wheels - y_h)

    f   = focal length in pixels (how many pixels one metre is at one metre away)
    y_h = the picture row of the horizon (where the flat road would meet the sky)

f comes from the lens (Camera Module 3: 4.74 mm, 1.4 um pixels -> about 940 px at 1280 wide)
and is checked by the tape test; y_h and H are what `python -m dms.road_calibrate` measures.
A second, rougher estimate uses the car's width (most cars are about 1.8 m wide):
D = f * 1.8 / (box width in pixels). We log both and compare them on your drives.

The calibration lives in its own file, config/road_calibration.json - your other settings
(config/dms_settings.json) are never touched.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from dms.safe_files import write_bytes_safely

CALIBRATION_PATH = Path("config/road_calibration.json")

# Camera Module 3 (standard lens): focal length 4.74 mm; sensor 4608 pixels of 1.4 um across.
# The ISP shrinks the full width to the output width, so one output pixel is
# 1.4 um * 4608 / width wide, and f in pixels = 4.74 mm / that.
LENS_FOCAL_MM = 4.74
SENSOR_WIDTH_MM = 4608 * 1.4e-3
# Fix 2: the Camera Module 3 WIDE has a 2.75 mm lens (102 degrees across instead of 66).
# libcamera names it "imx708_wide" - the lens is chosen from that name.
LENSES_MM = {"standard": 4.74, "wide": 2.75}

TYPICAL_CAR_WIDTH_M = 1.8  # most cars and SUVs: 1.7 to 1.9 m
LANE_HALF_WIDTH_M = 1.6  # "our lane": 1.6 m either side of the camera's line (lanes ~3.5 m)

ROAD_LABELS = frozenset(
    {"person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic light", "stop sign"}
)
VEHICLE_LABELS = frozenset({"car", "motorcycle", "bus", "truck"})


def nominal_focal_px(width: int, lens: str = "standard") -> float:
    """The lens's focal length in output pixels: 940 (standard) or 546 (wide) at 1280 wide."""
    return LENSES_MM[lens] / (SENSOR_WIDTH_MM / width)


def lens_of(camera_model: str) -> str:
    """'imx708_wide' / 'imx708_wide_noir' -> 'wide'; 'imx708' -> 'standard'."""
    return "wide" if "wide" in camera_model.lower() else "standard"


@dataclass(frozen=True)
class DistanceSample:
    """One tape-test measurement: a car parked straight ahead at a measured distance."""

    distance_m: float  # measured with the tape, from the camera's spot on the ground
    bottom_y: float  # median bottom edge of the car's box (pixels, 1280x720 picture)
    width_px: float  # median width of the car's box (pixels)
    frames: int  # how many pictures the medians come from


@dataclass
class RoadCalibration:
    """Everything the distance estimate needs. Missing height = distances unknown."""

    width: int = 1280
    height: int = 720
    focal_px: float = field(default_factory=lambda: nominal_focal_px(1280))
    horizon_y: float = 360.0  # the middle row until measured (a level camera)
    center_x: float = 640.0  # the column straight ahead (the middle until measured)
    camera_height_m: float | None = None
    samples: list[DistanceSample] = field(default_factory=list)
    fitted: bool = False  # horizon (and focal length) measured by the tape test
    rotate_180: bool = False  # the camera is mounted upside down (cable on top)
    lens: str = "standard"  # fix 2: "standard" or "wide" - set from the camera's name
    saved: str = ""  # when the file was written
    # 0.9.9: "lanes" = horizon_y and center_x measured from the lane lines (road_horizon)
    horizon_source: str = ""

    # --- distances --------------------------------------------------------------------

    def ground_distance(self, bottom_y: float) -> float | None:
        """Metres to a point on the road at picture row bottom_y (None if unknown/above)."""
        if self.camera_height_m is None:
            return None
        below = bottom_y - self.horizon_y
        if below < 2.0:  # at or above the horizon: infinitely far, or not on the road
            return None
        return self.focal_px * self.camera_height_m / below

    def width_distance(self, width_px: float, real_width_m: float = TYPICAL_CAR_WIDTH_M) -> float:
        """Metres to a car whose box is width_px wide, if it is real_width_m wide."""
        return self.focal_px * real_width_m / max(width_px, 1.0)

    def distance(self, box: tuple[float, float, float, float]) -> float | None:
        """The best estimate for a vehicle box: from the ground if calibrated, else None."""
        return self.ground_distance(box[3])

    def in_lane(self, box: tuple[float, float, float, float]) -> bool:
        """Is the box's bottom centre inside our lane (1.6 m either side of straight ahead)?"""
        x = (box[0] + box[2]) / 2
        d = self.distance(box) or self.width_distance(box[2] - box[0])
        half = self.focal_px * LANE_HALF_WIDTH_M / max(d, 1.0)
        return abs(x - self.center_x) <= max(half, 0.04 * self.width)

    # --- the file ------------------------------------------------------------------------

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["samples"] = [asdict(s) for s in self.samples]
        return data

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> RoadCalibration:
        samples = [DistanceSample(**s) for s in data.get("samples", [])]
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        known["samples"] = samples
        return cls(**known)

    def use_lens(self, lens: str) -> None:
        """Fix 2: the camera's lens. Until the tape test measured the focal length, it is
        the lens's nominal one (a measured one is kept: it is the truth)."""
        self.lens = lens
        if not self.fitted:
            self.focal_px = nominal_focal_px(self.width, lens)

    def describe(self) -> str:
        if self.camera_height_m is None:
            return "not calibrated (no camera height): distances not estimated"
        if self.fitted:
            how = "tape test"
        elif self.horizon_source == "lanes":  # 0.9.9
            how = "horizon from the lane lines, distances not tape-tested yet"
        else:
            how = "camera height only, horizon not measured yet"
        return (
            f"camera {self.camera_height_m * 100:.0f} cm above the road, horizon row "
            f"{self.horizon_y:.0f}, f {self.focal_px:.0f} px ({self.lens} lens, {how})"
        )


def load_calibration(path: Path = CALIBRATION_PATH) -> RoadCalibration:
    """The saved calibration, or the uncalibrated defaults when there is no file."""
    if not path.is_file():
        return RoadCalibration()
    try:
        return RoadCalibration.from_json(json.loads(path.read_text()))
    except (OSError, ValueError, TypeError) as error:
        raise ValueError(
            f"{path} is damaged ({error}) - run python -m dms.road_calibrate"
        ) from error


def save_calibration(calibration: RoadCalibration, path: Path = CALIBRATION_PATH) -> None:
    calibration.saved = datetime.now().isoformat(timespec="seconds")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_bytes_safely(path, (json.dumps(calibration.to_json(), indent=2) + "\n").encode())


# ---------------------------------------------------------------------------------------
# The tape test: fit the horizon (and the focal length) to measured distances
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FitResult:
    horizon_y: float
    focal_px: float
    errors_pct: list[float]  # each sample: (estimated - measured) / measured, leave-one-out
    width_m: list[float]  # each sample's car width implied by the fitted focal length
    passed: bool
    reason: str


MAX_ERROR_PCT = 10.0  # the distance target: within 10 % up to 30 m
MAX_FOCAL_OFF_PCT = 10.0  # the fitted focal length must agree with the lens within 10 %


def _line(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Least-squares straight line y = a + b x: returns (a, b)."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        raise ValueError("all samples at the same distance - measure at least two distances")
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sxx
    return my - b * mx, b


def fit_samples(
    samples: list[DistanceSample], height_m: float, width: int = 1280, lens: str = "standard"
) -> FitResult:
    """Fit bottom_y = y_h + (f * H) / D over the samples (a straight line in 1/D).

    The errors are leave-one-out: each sample is predicted by a fit WITHOUT it - an honest
    test, because a sample cannot help predict itself.
    """
    if len(samples) < 2:
        raise ValueError("the tape test needs at least two distances (better: 4 or 5)")
    inv = [1.0 / s.distance_m for s in samples]
    ys = [s.bottom_y for s in samples]
    horizon, slope = _line(inv, ys)
    focal = slope / height_m
    errors = []
    for i, sample in enumerate(samples):
        if len(samples) >= 3:
            rest_x = inv[:i] + inv[i + 1 :]
            rest_y = ys[:i] + ys[i + 1 :]
            h_i, s_i = _line(rest_x, rest_y)
        else:
            h_i, s_i = horizon, slope
        below = sample.bottom_y - h_i
        estimate = s_i / below if below > 0 else math.inf
        errors.append(100.0 * (estimate - sample.distance_m) / sample.distance_m)
    widths = [s.width_px * s.distance_m / focal for s in samples]
    nominal = nominal_focal_px(width, lens)
    focal_off = 100.0 * (focal - nominal) / nominal
    worst = max(abs(e) for e in errors)
    if abs(focal_off) > MAX_FOCAL_OFF_PCT:
        passed, reason = (
            False,
            (
                f"focal length {focal:.0f} px is {focal_off:+.0f} % off the lens's "
                f"{nominal:.0f} px - re-measure the camera height and the distances"
            ),
        )
    elif worst > MAX_ERROR_PCT:
        passed, reason = (
            False,
            f"worst distance error {worst:.1f} % (target <= {MAX_ERROR_PCT:g} %)",
        )
    else:
        passed, reason = True, f"worst distance error {worst:.1f} % (target <= {MAX_ERROR_PCT:g} %)"
    return FitResult(horizon, focal, errors, widths, passed, reason)


# ---------------------------------------------------------------------------------------
# The vehicle in front
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RoadObject:
    label: str
    score: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in 1280x720 pixels
    distance_m: float | None  # from the ground (None until calibrated)
    width_distance_m: float | None  # from the box width (vehicles only)
    in_lane: bool


def is_own_bonnet(box: Any, width: float, height: float) -> bool:
    """0.9.9: our OWN bonnet (hood), which the model sometimes calls a "car".

    In drive 42 (camera tilted down) the model boxed the bottom of the picture as a car
    5,909 times: x 24-1269, y 621-712 - wider than half the picture and down to its last
    rows. No real car looks like that: one close enough to be that wide would also be
    tall. Such a box is never a car ahead."""
    x1, _, x2, y2 = (float(v) for v in box)
    return x2 - x1 > 0.5 * width and y2 >= 0.97 * height


def road_objects(detections: Any, calibration: RoadCalibration) -> list[RoadObject]:
    """Keep the road classes; add each one's distance and whether it is in our lane.
    0.9.9: our own bonnet, boxed as a car, is left out."""
    out = []
    for d in detections:
        if d.label not in ROAD_LABELS:
            continue
        vehicle = d.label in VEHICLE_LABELS
        if vehicle and is_own_bonnet(d.box, calibration.width, calibration.height):
            continue
        out.append(
            RoadObject(
                d.label,
                float(d.score),
                tuple(float(v) for v in d.box),  # type: ignore[arg-type]
                calibration.distance(d.box) if vehicle or d.label == "person" else None,
                calibration.width_distance(d.box[2] - d.box[0]) if vehicle else None,
                calibration.in_lane(d.box) if vehicle or d.label == "person" else False,
            )
        )
    return out


def lead_vehicle(objects: list[RoadObject]) -> RoadObject | None:
    """The nearest vehicle in our lane: the one whose wheels are lowest in the picture."""
    ahead = [o for o in objects if o.label in VEHICLE_LABELS and o.in_lane]
    return max(ahead, key=lambda o: o.box[3], default=None)
