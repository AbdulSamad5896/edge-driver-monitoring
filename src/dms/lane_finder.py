"""Find the lane lines in a road picture and where the car sits between them (0.9.9 part 5).

    road picture (1280x720)  ->  top view of the road (bird's-eye)  ->  bright painted stripes
    ->  the left and right line (metres from the camera, sideways)  ->  the car's position

The top view. The road is flat; the camera is H = 1.28 m up, the horizon is at row h, the
column straight ahead is c, the focal length f (546 px, wide lens). A road point Z metres
ahead and X metres to the side is seen at
        row  y = h + f * H / Z          column  x = c + f * X / Z
so for a grid of road points (X from -4.5 to 4.5 m, Z from 6 to 26 m, 5 cm cells) we know
where to read the picture (cv2.remap). In that top view lane lines are straight, upright
stripes about 10-15 cm wide, brighter than the asphalt on both sides.

The stripes. A cell is "paint" when it is brighter than the asphalt 30 cm to its left AND
30 cm to its right (a ridge, so shadows and wide bright patches do not count). Columns are
added up, row bands of 2 m are followed from near to far (a sliding window), and a straight
line X = a + b * Z is fitted to each side. a = the line's sideways position at the camera.

The car. offset = 0 in the middle of the lane, + = the car is right of the middle. A wheel
is on the line when |offset| > lane width / 2 - half the car's width (0.9 m).

Nothing here decides an event: lane_rule.py does. This only measures, and says how sure it
is (paint found in how many of the 10 bands, for each line).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

CELL_M = 0.05  # top-view cell: 5 cm
X_RANGE_M = (-4.5, 4.5)  # sideways, + = right
Z_RANGE_M = (6.0, 26.0)  # ahead (nearer: the bonnet hides it; farther: too few pixels)
BAND_M = 2.0  # the sliding window's height
RIDGE_M = 0.30  # paint is brighter than the road this far to both sides
MIN_CONTRAST = 18  # grey levels brighter than both sides (0-255)
SEARCH_M = 0.6  # a line moves at most this much sideways from one band to the next
MIN_BANDS = 2  # a line needs paint in 2 of the 10 bands (a dashed line: 3 m paint, 9 m gap)
MIN_POINTS = 60  # ... and this many paint cells
MAX_SLOPE = 0.15  # a lane line is nearly parallel to the car (8.5 degrees at most)
LANE_WIDTH_M = (2.7, 4.6)  # a lane is this wide (typical lanes: 3.0-3.75 m)
HALF_CAR_M = 0.9  # half a car's width (wheels outside to outside ~1.8 m)


@dataclass(frozen=True)
class LaneLine:
    at_m: float  # sideways position at the camera (Z = 0), + = right
    slope: float  # sideways metres per metre ahead (the car's angle to the line)
    bands: int  # bands of 10 with paint: how sure


@dataclass(frozen=True)
class Lanes:
    left: LaneLine | None
    right: LaneLine | None

    @property
    def width_m(self) -> float | None:
        if self.left is None or self.right is None:
            return None
        return self.right.at_m - self.left.at_m

    @property
    def offset_m(self) -> float | None:
        """+ = the car (the camera) is right of the lane's middle. Needs both lines."""
        if self.width_m is None or not (LANE_WIDTH_M[0] <= self.width_m <= LANE_WIDTH_M[1]):
            return None
        assert self.left is not None and self.right is not None
        return -(self.left.at_m + self.right.at_m) / 2


class TopView:
    """The remap tables for one camera calibration (made once)."""

    def __init__(
        self, focal_px: float, horizon_y: float, center_x: float, height_m: float = 1.28
    ) -> None:
        xs = np.arange(X_RANGE_M[0], X_RANGE_M[1] + 1e-9, CELL_M, dtype=np.float32)
        zs = np.arange(Z_RANGE_M[1], Z_RANGE_M[0] - 1e-9, -CELL_M, dtype=np.float32)  # far top
        grid_x, grid_z = np.meshgrid(xs, zs)
        self.map_x = (center_x + focal_px * grid_x / grid_z).astype(np.float32)
        self.map_y = (horizon_y + focal_px * height_m / grid_z).astype(np.float32)
        self.xs, self.zs = xs, zs
        self.width, self.height = len(xs), len(zs)

    def warp(self, grey: np.ndarray) -> np.ndarray:
        return cv2.remap(grey, self.map_x, self.map_y, cv2.INTER_LINEAR, borderValue=0)


def paint(top: np.ndarray) -> np.ndarray:
    """Cells brighter than the road RIDGE_M to both sides (a painted stripe), as 0/1."""
    top = top.astype(np.int16)
    shift = int(round(RIDGE_M / CELL_M))
    left = np.zeros_like(top)
    right = np.zeros_like(top)
    left[:, shift:] = top[:, :-shift]
    right[:, :-shift] = top[:, shift:]
    ridge = np.minimum(top - left, top - right)
    return (ridge >= MIN_CONTRAST) & (top > 0) & (left > 0) & (right > 0)


def _follow(mask: np.ndarray, view: TopView, start_m: float) -> LaneLine | None:
    """Follow one line from near to far, starting near start_m (sideways)."""
    rows_per_band = int(round(BAND_M / CELL_M))
    search = int(round(SEARCH_M / CELL_M))
    col = int(round((start_m - X_RANGE_M[0]) / CELL_M))
    points_x: list[float] = []
    points_z: list[float] = []
    bands = 0
    for bottom in range(view.height, 0, -rows_per_band):  # near (bottom) to far (top)
        top_row = max(bottom - rows_per_band, 0)
        lo, hi = max(col - search, 0), min(col + search + 1, view.width)
        window = mask[top_row:bottom, lo:hi]
        if window.size == 0:
            break
        counts = window.sum(axis=0)
        if counts.max() >= rows_per_band * 0.15:  # paint in this band (dashes: 15 %)
            peak = lo + int(np.argmax(counts))
            rows, cols = np.nonzero(mask[top_row:bottom, max(peak - 3, 0) : peak + 4])
            if len(rows):
                points_x += list(view.xs[cols + max(peak - 3, 0)])
                points_z += list(view.zs[rows + top_row])
                bands += 1
                col = peak
    if bands < MIN_BANDS or len(points_x) < MIN_POINTS:
        return None
    slope, at = np.polyfit(np.array(points_z), np.array(points_x), 1)
    if abs(slope) > MAX_SLOPE:
        return None
    return LaneLine(float(at), float(slope), bands)


def find_lanes(image_bgr: np.ndarray, view: TopView) -> Lanes:
    """The lane lines in one road picture (full size, BGR)."""
    grey = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    mask = paint(view.warp(grey))
    near = mask[mask.shape[0] // 2 :]  # the nearer half: where to start each line
    columns = near.sum(axis=0).astype(np.float32)
    columns = np.convolve(columns, np.ones(5, np.float32) / 5, mode="same")
    middle = int(round(-X_RANGE_M[0] / CELL_M))  # X = 0: the camera
    left_start = int(np.argmax(columns[:middle])) if columns[:middle].max() > 0 else None
    right_start = middle + int(np.argmax(columns[middle:])) if columns[middle:].max() > 0 else None
    left = right = None
    if left_start is not None:
        left = _follow(mask, view, float(view.xs[left_start]))
    if right_start is not None:
        right = _follow(mask, view, float(view.xs[right_start]))
    if left is not None and right is not None and abs(right.at_m - left.at_m) < 0.5:
        # both sides followed the same line (the car is on it): it belongs to its own side
        line = left if left.bands >= right.bands else right
        left, right = (line, None) if line.at_m < 0 else (None, line)
    return Lanes(left, right)
