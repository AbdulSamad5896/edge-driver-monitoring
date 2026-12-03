"""Is there room on the Hailo chip for the live road model? Measure it (0.9.9 part 2, step A).

    python -m dms.chip_check                      about 2 minutes (driver monitor stopped,
                                                  sit in the driver's seat, face the camera)
    python -m dms.chip_check --road-drive drive43 --segment 15

Why: the road model (yolov8s, 640x640) must look at the road ~10 times a second, on the
SAME Hailo-8 chip as the driver's models. pipeline_check showed that, fed with no gaps,
the driver's models already keep the chip busy most of the time. Before part 2 builds
anything, this measures - on your Pi, with your models - what happens to the driver's
pictures when the road model joins in.

What it does, step by step:

1. Takes 150 pictures from the driver camera into memory (5 s - sit in the seat), and 100
   road pictures from a recorded drive's road video (recordings/<drive>_road/), cut to
   the 640x640 middle of the picture: the full-size centre crop part 2 will use.
2. Loads the models exactly as a drive does (start_drive.sh: scrfd_10g, the landmarks,
   dms_objects + yolov8s by turns, Driver ID) PLUS a second yolov8s for the road at the
   lower road priority (8; the driver's models have 16) - all on one Hailo device.
3. ALONE: each model on its own, 30 times back to back: its time in ms.
4. Three drives in miniature, 20 s each. The driver pictures arrive like the camera's,
   every 33.3 ms, into a waiting line of 4 (as in a real drive); the models work with
   --pipeline on (the same ModelSteps code as driver_monitor). A picture that finds the
   waiting line full is thrown away - exactly what the drive report counts.
       B  driver models only                    (should look like drive43: ~0 thrown)
       C  + the road model 10 times a second    (what part 2 wants; runs whenever it can)
       D  + the road model  5 times a second    (the fall-back)
       E  + the road model 10 times a second, IN THE SPARE TIME (update 2): the driver
          loop itself starts each road run, only right after it finished a picture, when
          no object model is running and at least 8 ms are left before the next picture
          arrives - so the road run sits in the loop's idle time instead of cutting into
          the face models (C starts it whenever it is due: often in the middle of them)
   Update 3 (after b15 / drive44: E's way ran only 2.3 a second in a real drive - each road
   run cost the driver loop ~60 ms, most likely the chip switching to the road's own
   network). The models are loaded a second time WITHOUT the road's own yolov8s copy:
       B2 driver models only, no second yolov8s on the chip  (does the copy itself cost?)
       F  the road crop RIDES ALONG on the phone model: right after each phone run, in the
          object lane, the SAME yolov8s network (no switch) looks at the road crop once -
          7.5 times a second (every 4th picture); the main thread never waits for it
   Every test also measures the SPARE TIME itself: after each picture with no object model
   running, how many ms were left before the next picture - the chip's free slices.
5. The verdict: PASS for a road rate when ALL three hold:
       * at most 0.5 % of the driver pictures are thrown away (as b12 / drive43)
       * the road model really reached 90 % of the rate
       * the WHOLE drive loop - the models measured here + the rest of the loop (4.2 ms:
         drive43's work 24.2 ms minus test B's 20.0 ms of models) - needs at most 85 % of
         the 33.3 ms budget. Why 85 %: drive43 ran at 73 % and lost 0.0 %; b10 / drive42 /
         b11 ran at 98-102 % and lost 2.6-3.2 %. 85 % leaves 5 ms for a 30-minute drive's
         rare slow moments, which a 20-second test cannot show.

Nothing is written, nothing is changed. Exit code: 0 = the road model fits (update 3: F
riding along at 7.5 a second), 1 = it does not (or an error: camera, models, video),
2 = wrong options.
"""

from __future__ import annotations

import argparse
import math
import resource
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from dms import driver_monitor as dm
from dms.camera import CameraError, CameraSettings, Frame, open_camera
from dms.driver_view import DriverView
from dms.object_lane import ModelSteps

CROP = 640  # the road model's input: 640x640 pixels, taken from the picture at full size
WAITING_LINE = 4  # frame_queue.ReadAheadSource depth in a drive
MAX_THROWN_PERCENT = 0.5  # the same limit as b12 / drive43
MIN_ROAD_SHARE = 0.9  # the road model must reach 90 % of the asked rate (0.9.7: 9 of 10)
ALONE_RUNS = 30
WARM_UP = 3
# E: a road run (10.6 ms alone on his Pi) starts only with this much time left. The chip's
# free slices on his Pi's timings are ~11 ms (face 17.4 x 2 + objects 21.0 in 66.7 ms): a
# 12 ms rule never starts it; 8 ms lets it start and spill ~2-3 ms into the idle wait.
SPARE_MS = 8.0
REST_MS = 4.2  # the rest of the drive loop: drive43 work 24.2 ms - test B models 20.0 ms
MAX_BUDGET_SHARE = 0.85  # the whole loop may use at most 85 % of the picture's 33.3 ms


# --------------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------------
def percentile(values: Sequence[float], share: float) -> float:
    """The value below which `share` (0-1) of the values lie (nearest rank); 0 if empty."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(share * len(ordered)))
    return ordered[rank - 1]


def cpu_seconds() -> float:
    """Processor time this program used so far (all its threads), in seconds."""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def centre_crop(picture: np.ndarray, center_x: float, horizon_y: float) -> np.ndarray:
    """The 640x640 part of the picture around the road ahead, at full size (no shrinking).

    Columns: centred on the road's middle (calibration center_x). Rows: the horizon in the
    middle of the crop, moved down/up as little as needed to stay inside the picture.
    """
    height, width = picture.shape[:2]
    if height < CROP or width < CROP:
        raise ValueError(f"road picture {width}x{height} is smaller than {CROP}x{CROP}")
    x0 = int(round(min(max(center_x - CROP / 2, 0), width - CROP)))
    y0 = int(round(min(max(horizon_y - CROP / 2, 0), height - CROP)))
    return np.ascontiguousarray(picture[y0 : y0 + CROP, x0 : x0 + CROP])


# --------------------------------------------------------------------------------------------
# The road pictures
# --------------------------------------------------------------------------------------------
def newest_road_folder(recordings: Path) -> Path | None:
    """The newest recordings/driveN_road folder that has video segments and frames.csv."""
    found = []
    for folder in recordings.glob("*_road"):
        if (folder / "frames.csv").is_file() and any(folder.glob("seg_*.mkv")):
            found.append(folder)
    return max(found, key=lambda f: (f / "frames.csv").stat().st_mtime) if found else None


def road_pictures(folder: Path, segment: int | None, count: int) -> tuple[list[np.ndarray], int]:
    """`count` pictures of one road segment (the middle one when segment is None)."""
    from dms.road_replay import decode, read_frames

    frames = read_frames(folder)
    segments = sorted({s for _, s, _ in frames})
    if not segments:
        raise ValueError(f"{folder}/frames.csv lists no pictures")
    if segment is None:
        segment = segments[len(segments) // 2]
    if segment not in segments:
        raise ValueError(f"segment {segment} is not in {folder.name} (it has {segments[0]}-"
                         f"{segments[-1]})")  # fmt: skip
    wanted = [f for f in frames if f[1] == segment][:count]
    pictures = [image for _, _, image in decode(folder, wanted) if image is not None]
    if len(pictures) < min(count, 10):
        raise ValueError(f"could not read the video of {folder.name} segment {segment}")
    return pictures, segment


def simulated_road_pictures(count: int) -> list[np.ndarray]:
    """--simulated: plain grey road pictures with a dark 'car' (the scripted model ignores
    the pixels anyway)."""
    pictures = []
    for i in range(count):
        picture = np.full((720, 1280, 3), 110, dtype=np.uint8)
        picture[400 + i % 20 : 470 + i % 20, 600:680] = 30
        pictures.append(picture)
    return pictures


# --------------------------------------------------------------------------------------------
# One drive in miniature
# --------------------------------------------------------------------------------------------
@dataclass
class RoadRun:
    rate: float = 0.0  # asked: model runs a second (0 = no road model)
    runs: int = 0
    seconds: float = 0.0
    ms: list[float] = field(default_factory=list)
    error: BaseException | None = None
    spare: bool = False  # E: started by the driver loop in its spare time
    late: int = 0  # E: road runs still working when the next driver picture arrived
    ride: bool = False  # F (update 3): riding along on the phone model's network

    @property
    def reached(self) -> float:
        return self.runs / self.seconds if self.seconds > 0 else 0.0


@dataclass
class DriveResult:
    name: str
    pictures: int  # that arrived from the "camera"
    taken: int
    thrown: int
    work_ms: list[float]
    cpu_percent: float
    road: RoadRun
    rest_ms: float = 0.0  # the rest of the drive loop, added to the models' time
    budget_ms: float = 1000.0 / 30.0
    spare_ms: list[float] = field(default_factory=list)  # free slices (see paced_drive)

    @property
    def thrown_percent(self) -> float:
        return 100.0 * self.thrown / self.pictures if self.pictures else 0.0

    @property
    def models_ms(self) -> float:
        return float(np.mean(self.work_ms)) if self.work_ms else 0.0

    @property
    def loop_ms(self) -> float:
        """The whole drive loop per picture: the models here + the rest of the loop."""
        return self.models_ms + self.rest_ms

    @property
    def budget_share(self) -> float:
        return self.loop_ms / self.budget_ms

    def problems(self) -> list[str]:
        out = []
        if self.thrown_percent > MAX_THROWN_PERCENT:
            out.append(f"thrown away above {MAX_THROWN_PERCENT} %")
        if self.budget_share > MAX_BUDGET_SHARE:
            out.append(f"the whole loop above {MAX_BUDGET_SHARE:.0%} of the budget")
        r = self.road
        if r.error is not None:
            out.append("road model error")
        elif r.rate > 0 and r.reached < MIN_ROAD_SHARE * r.rate:
            out.append(f"road model below {MIN_ROAD_SHARE * r.rate:g} a second")
        return out

    def passed(self) -> bool:
        return not self.problems()


class SpareRoadLane:
    """E: one road run at a time in its own thread, started by the driver loop (start_one)
    only in its spare time. Never queues: start_one() while busy is refused."""

    def __init__(
        self,
        detect: Callable[[np.ndarray], Any],
        run: RoadRun,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.detect, self.run, self.clock = detect, run, clock
        self._job: tuple[np.ndarray, float] | None = None
        self._busy = False
        self._closed = False
        self._has_job = threading.Condition()
        self._thread = threading.Thread(target=self._work, name="road-spare", daemon=True)
        self._thread.start()

    @property
    def busy(self) -> bool:
        return self._busy

    def start_one(self, crop: np.ndarray, deadline: float) -> bool:
        """Run the road model once on crop; deadline = when the next driver picture comes."""
        if self._busy or self._closed:
            return False
        self._busy = True
        with self._has_job:
            self._job = (crop, deadline)
            self._has_job.notify()
        return True

    def _work(self) -> None:
        while True:
            with self._has_job:
                while self._job is None and not self._closed:
                    self._has_job.wait()
                if self._job is None:
                    return
                crop, deadline = self._job
                self._job = None
            try:
                t0 = self.clock()
                self.detect(crop)
                end = self.clock()
                self.run.ms.append((end - t0) * 1000)
                self.run.runs += 1
                if end > deadline:
                    self.run.late += 1
            except BaseException as error:  # reported in the result; the driver part goes on
                self.run.error = error
            self._busy = False

    def close(self) -> None:
        with self._has_job:
            self._closed = True
            self._has_job.notify()
        self._thread.join(timeout=5)


def road_loop(
    detect: Callable[[np.ndarray], Any],
    crops: list[np.ndarray],
    run: RoadRun,
    stop: threading.Event,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
) -> None:
    """The road model at run.rate a second until stop - never catching up in a burst."""
    period = 1.0 / run.rate
    start = clock()
    due = start
    k = 0
    try:
        while not stop.is_set():
            now = clock()
            if now < due:
                sleep(min(due - now, 0.05))
                continue
            t0 = clock()
            detect(crops[k % len(crops)])
            run.ms.append((clock() - t0) * 1000)
            run.runs += 1
            k += 1
            due += period
            if due < clock() - period:  # far behind (the chip was busy): no burst
                due = clock()
    except BaseException as error:  # reported in the result, the driver part goes on
        run.error = error
    run.seconds = clock() - start


def paced_drive(
    name: str,
    steps: Any,
    frames: list[Frame],
    seconds: float,
    fps: float,
    road_detect: Callable[[np.ndarray], Any] | None = None,
    crops: list[np.ndarray] | None = None,
    road_rate: float = 0.0,
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
    spare: bool = False,
    spare_ms: float = SPARE_MS,
    rest_ms: float = 0.0,
    ride: RideAlong | None = None,
) -> DriveResult:
    """Driver pictures arrive every 1/fps s into a waiting line of 4; ModelSteps works on
    them as in a drive; a picture finding the line full is thrown away (counted).

    The road model (road_rate > 0): spare False = its own thread, running whenever it is
    due (C, D); spare True = started by this loop right after a picture, only when no
    object model is running and at least spare_ms are left before the next picture (E)."""
    period = 1.0 / fps
    total = int(round(seconds * fps))
    road = RoadRun(rate=road_rate, spare=spare)
    stop = threading.Event()
    thread = None
    lane: SpareRoadLane | None = None
    road_period = 1.0 / road_rate if road_rate > 0 else 0.0
    road_due = 0.0
    k = 0  # the next road crop
    if ride is not None:  # F: the road rides along in the object lane (update 3)
        road.ride = True
        ride.run = road
        steps.lane.follow_up = ride
    elif road_detect is not None and road_rate > 0 and crops and spare:
        lane = SpareRoadLane(road_detect, road, clock)
    elif road_detect is not None and road_rate > 0 and crops:
        thread = threading.Thread(
            target=road_loop, args=(road_detect, crops, road, stop, clock, sleep),
            name="road-model", daemon=True,
        )  # fmt: skip
        thread.start()
    work: list[float] = []
    spare_left: list[float] = []
    thrown = taken = 0
    cpu0 = cpu_seconds()
    start = clock() + 0.1
    road_due = start
    n = 0  # the next picture to take
    try:
        while n < total:
            now = clock()
            arrived = int((now - start) / period)  # the newest picture that has arrived
            if arrived < n:
                sleep(max(0.0, start + n * period - now))
                continue
            arrived = min(arrived, total - 1)
            waiting = arrived - n + 1
            if waiting > WAITING_LINE:  # the line was full: the oldest were thrown away
                thrown += waiting - WAITING_LINE
                n += waiting - WAITING_LINE
            base = frames[n % len(frames)]
            frame = Frame(base.image, int((start + n * period) * 1e9), n)
            t0 = clock()
            steps.push(frame)
            now = clock()
            work.append((now - t0) * 1000)
            taken += 1
            n += 1
            object_lane = getattr(steps, "lane", None)
            next_picture = start + n * period
            free = object_lane is None or not object_lane.busy
            if free and (lane is None or not lane.busy):  # the chip's free slice
                spare_left.append((next_picture - now) * 1000)
            if lane is not None and crops and now >= road_due:
                if (
                    free
                    and (next_picture - now) * 1000 >= spare_ms
                    and lane.start_one(crops[k % len(crops)], next_picture)
                ):
                    k += 1
                    road_due += road_period
                    if road_due < now - road_period:  # far behind: no burst
                        road_due = now
        steps.flush()
    finally:
        stop.set()
        if thread is not None:
            thread.join(timeout=5)
        if lane is not None:
            lane.close()
        if ride is not None:
            steps.lane.follow_up = None
            road.error = steps.lane.follow_up_error
    wall = max(clock() - start, 1e-9)
    if lane is not None or ride is not None:
        road.seconds = wall
    cpu = 100.0 * (cpu_seconds() - cpu0) / wall
    return DriveResult(
        name, total, taken, thrown, work, cpu, road, rest_ms, period * 1000, spare_left
    )


class RideAlong:
    """F (update 3): the road crop on the PHONE model's own network, right after each phone
    run, in the object lane (ObjectLane.follow_up). The chip just ran yolov8s for the phone,
    so running it once more needs no network switch. Without a phone model (--simulated)
    it rides on every object run."""

    def __init__(
        self,
        objects: Any,
        crops: list[np.ndarray],
        run: RoadRun,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.objects, self.crops, self.run, self.clock = objects, crops, run, clock
        self.k = 0

    @property
    def model(self) -> Any:
        return self.objects.phone if self.objects.phone is not None else self.objects.main

    def __call__(self) -> None:
        if self.objects.phone is not None and (self.objects.calls - 1) % 2 != 1:
            return  # the job just done was dms_objects: its network is on the chip, not ours
        t0 = self.clock()
        self.model.detect(self.crops[self.k % len(self.crops)])
        self.run.ms.append((self.clock() - t0) * 1000)
        self.run.runs += 1
        self.k += 1


def ride_rate(fps: float, object_every: int, phone: bool) -> float:
    """F's road runs a second: one per phone run (every 4th picture: 7.5 at 30 fps)."""
    return fps / object_every / (2 if phone else 1)


def time_alone(run: Callable[[], Any], runs: int = ALONE_RUNS) -> list[float]:
    """ms per call, `runs` calls back to back after WARM_UP untimed ones."""
    for _ in range(WARM_UP):
        run()
    out = []
    for _ in range(runs):
        t0 = time.perf_counter()
        run()
        out.append((time.perf_counter() - t0) * 1000)
    return out


# --------------------------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------------------------
def alone_line(label: str, values: list[float]) -> str:
    return f"  {label:<26}: {np.mean(values):5.1f} ms  (p95 {percentile(values, 0.95):5.1f})"


def drive_lines(result: DriveResult, baseline: DriveResult | None = None) -> list[str]:
    w = result.work_ms
    mean = float(np.mean(w)) if w else 0.0
    extra = ""
    if baseline is not None and baseline.work_ms:
        extra = f"  ({mean - float(np.mean(baseline.work_ms)):+.1f} ms vs B)"
    lines = [
        f"{result.name}",
        f"  Driver pictures  : {result.pictures} arrived, {result.thrown} thrown away "
        f"({result.thrown_percent:.1f} %)",
        f"  Models per pic.  : mean {mean:.1f} ms, p95 {percentile(w, 0.95):.1f}, "
        f"max {max(w) if w else 0:.1f} ms{extra}",
        f"  Whole loop       : {mean:.1f} + rest {result.rest_ms:.1f} = {result.loop_ms:.1f} ms"
        f" = {result.budget_share:.0%} of the {result.budget_ms:.1f} ms budget (limit "
        f"{MAX_BUDGET_SHARE:.0%})",
        f"  Processor        : {result.cpu_percent:.0f} % of one core (this program)",
    ]
    if result.spare_ms and result.taken:
        free = [max(v, 0.0) for v in result.spare_ms]
        lines.append(
            f"  Spare time       : after {100 * len(free) / result.taken:.0f} % of the pictures,"
            f" median {percentile(free, 0.5):.1f} ms left (p10 {percentile(free, 0.1):.1f}, "
            f"p90 {percentile(free, 0.9):.1f})"
        )
    r = result.road
    if r.rate > 0:
        if r.error is not None:
            lines.append(f"  Road model       : ERROR - {r.error}")
        else:
            late = f", {r.late} still running when the next picture came" if r.spare else ""
            late += " (riding along on the phone's network)" if r.ride else ""
            lines.append(
                f"  Road model       : {r.reached:.1f} a second (asked {r.rate:g}), "
                f"{np.mean(r.ms) if r.ms else 0:.1f} ms each (p95 {percentile(r.ms, 0.95):.1f})"
                f"{late}"
            )
    verdict = "PASS" if result.passed() else "FAIL"
    why = result.problems()
    lines.append(f"  Result           : {verdict}" + (f" - {'; '.join(why)}" if why else ""))
    return lines


def ride_verdict(f: DriveResult, e: DriveResult) -> tuple[str, int]:
    """Update 3: the question now - does riding along fit, and is it better than E?"""
    if f.passed():
        return (f"Verdict F   : FITS - riding along, the road model {f.road.reached:.1f} a second "
                f"at {f.budget_share:.0%} of the budget (E: {e.road.reached:.1f} a second) - "
                "part 2 can run it that way", 0)  # fmt: skip
    return (f"Verdict F   : does NOT fit - {'; '.join(f.problems())}", 1)


def verdict_line(c: DriveResult, d: DriveResult, e: DriveResult | None = None) -> tuple[str, int]:
    if e is not None and e.passed():
        return ("Verdict     : FITS at 10 a second IN THE SPARE TIME (E) - part 2 runs the road "
                "model that way", 0)  # fmt: skip
    if c.passed():
        return ("Verdict     : FITS at 10 a second - part 2 can run the road model live on the "
                "centre crop", 0)  # fmt: skip
    if d.passed():
        return ("Verdict     : fits at 5 a second only - part 2 needs a choice (5 a second, or "
                "a lighter road model)", 1)  # fmt: skip
    return ("Verdict     : does NOT fit next to the driver's models - part 2 needs a lighter "
            "road model or fewer driver object runs", 1)  # fmt: skip


# --------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------
def capture(n: int, fake: bool, settings: CameraSettings) -> list[Frame]:
    frames = []
    camera = open_camera(settings, fake=fake)
    with camera:
        for _ in range(n):
            frame = camera.read()
            frames.append(Frame(frame.image.copy(), frame.timestamp_ns, frame.index))
    return frames


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m dms.chip_check",
        description="Room on the Hailo chip for the live road model? (0.9.9 part 2, step A)",
    )
    parser.add_argument("--road-drive", help="whose road video: e.g. drive43 (default: newest)")
    parser.add_argument("--segment", type=int, help="which 60 s road segment (default: middle)")
    parser.add_argument("--seconds", type=float, default=20.0, help="each test drive (20)")
    parser.add_argument("--pictures", type=int, default=150, help="driver pictures (150 = 5 s)")
    parser.add_argument(
        "--recordings", type=Path, default=Path("recordings"), help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--rest-ms", type=float, default=REST_MS, help="the rest of the drive loop (4.2 ms)"
    )
    parser.add_argument("--simulated", action="store_true", help="FakeCamera + scripted models")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    own = parser.parse_args(argv)
    if not 5 <= own.seconds <= 120:
        parser.error("--seconds must be between 5 and 120")
    if not 30 <= own.pictures <= 600:
        parser.error("--pictures must be between 30 and 600")
    if not 0 <= own.rest_ms <= 30:
        parser.error("--rest-ms must be between 0 and 30")

    # The drive's own options (start_drive.sh), so the models load exactly as in a drive.
    dm_argv = ["--object-every", "2", "--no-files", "--pipeline", "on"]
    dm_argv += ["--simulated"] if own.simulated else []
    args = dm.build_parser().parse_args(dm_argv)
    settings = dm.MonitorSettings()
    path = dm.settings_choice(args.settings)
    if path is not None:
        try:
            settings, _ = dm.load_settings(path)
        except dm.SettingsError as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return 1
    seat = dm.seat_for(args, settings)

    from dms.road_geometry import load_calibration

    try:
        calibration = load_calibration()
        if own.simulated:
            pictures, where = simulated_road_pictures(100), "simulated road pictures"
        else:
            folder = (own.recordings / f"{own.road_drive}_road") if own.road_drive else (
                newest_road_folder(own.recordings))  # fmt: skip
            if folder is None or not folder.is_dir():
                raise ValueError("no recorded road video in recordings/ - give --road-drive "
                                 "driveNN (a drive recorded with the road camera)")  # fmt: skip
            pictures, segment = road_pictures(folder, own.segment, 100)
            where = f"{folder.name} segment {segment}"
        crops = [centre_crop(p, calibration.center_x, calibration.horizon_y) for p in pictures]
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"Road        : {len(crops)} pictures from {where}, the middle {CROP}x{CROP} at full "
          f"size (horizon row {calibration.horizon_y:.0f})")  # fmt: skip

    try:
        print(f"Pictures    : taking {own.pictures} from the driver camera (sit in the seat) ...")
        camera_settings = CameraSettings(fps=args.fps, lens_position=args.lens_position)
        frames = capture(own.pictures, own.simulated, camera_settings)
        road_list: list[Any] = []
        with dm.open_models(args, seat, road_list) as (analyzer, detector):
            road = road_list[0]
            with_face = 0
            for frame in frames[:30]:
                if analyzer.analyze(frame.image).driver is not None:
                    with_face += 1
            print(f"Models      : loaded as in a drive + the road model "
                  f"({getattr(road.model, 'priority_note', 'scripted')})")  # fmt: skip
            print(f"Driver      : a face on {with_face} of 30 pictures")
            if with_face < 24:
                print("WARNING     : too few faces - without a face the landmarks model does not "
                      "run, so the chip looks freer than in a drive. Sit in the seat and run "
                      "again.")  # fmt: skip

            print("Alone       : each model on its own, 30 times back to back")
            image = frames[0].image
            alone = [("face (find + landmarks)", time_alone(lambda: analyzer.analyze(image)))]
            if detector is not None:
                turns: dict[int, list[float]] = {0: [], 1: []}
                for i in range(2 * (ALONE_RUNS + WARM_UP)):
                    turn = detector.calls % 2
                    t0 = time.perf_counter()
                    detector.detect(image)
                    if i >= 2 * WARM_UP:
                        turns[turn].append((time.perf_counter() - t0) * 1000)
                if detector.phone is not None:
                    alone.append(("objects: dms_objects", turns[0]))
                    alone.append(("objects: yolov8s (phone)", turns[1]))
                else:
                    alone.append(("objects", turns[0] + turns[1]))
            alone.append(("road: yolov8s, 640 crop", time_alone(lambda: road.detect(crops[0]))))
            for label, values in alone:
                print(alone_line(label, values))

            results = []
            for name, rate, spare in (("B  driver models only", 0.0, False),
                                      ("C  + road model 10 a second", 10.0, False),
                                      ("D  + road model 5 a second", 5.0, False),
                                      ("E  + road model 10 a second, in the spare time",
                                       10.0, True)):  # fmt: skip
                print(f"Running     : {name} ({own.seconds:g} s) ...")
                steps = ModelSteps(analyzer, detector, DriverView(), args.object_every, True)
                try:
                    results.append(paced_drive(
                        name, steps, frames, own.seconds, args.fps, road.detect, crops, rate,
                        spare=spare, rest_ms=own.rest_ms,
                    ))  # fmt: skip
                finally:
                    steps.close()
        # Update 3: once more WITHOUT the road's own yolov8s copy - B2 and F (riding along)
        print("Models      : loaded again WITHOUT the road's own yolov8s (for B2 and F)")
        with dm.open_models(args, seat) as (analyzer, detector):
            for _ in range(WARM_UP):
                analyzer.analyze(frames[0].image)
            for name, riding in (("B2 driver models only, no 2nd yolov8s on the chip", False),
                                 ("F  + road crop riding along on the phone's yolov8s",
                                  True)):  # fmt: skip
                print(f"Running     : {name} ({own.seconds:g} s) ...")
                steps = ModelSteps(analyzer, detector, DriverView(), args.object_every, True)
                ride = rate = None
                if riding and detector is not None:
                    rate = ride_rate(args.fps, args.object_every, detector.phone is not None)
                    ride = RideAlong(detector, crops, RoadRun(rate))
                try:
                    results.append(paced_drive(
                        name, steps, frames, own.seconds, args.fps, None, crops, rate or 0.0,
                        rest_ms=own.rest_ms, ride=ride,
                    ))  # fmt: skip
                finally:
                    steps.close()
    except (CameraError, dm.ModelError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    b, c, d, e, b2, f = results
    print()
    for result in results:
        base = None if result in (b, b2) else (b2 if result is f else b)
        for line in drive_lines(result, base):
            print(line.replace("vs B)", "vs B2)") if base is b2 else line)
    print()
    text, _ = verdict_line(c, d, e)
    print(text)
    text, code = ride_verdict(f, e)
    print(text)
    if not b.passed() or not b2.passed():
        print("Note        : B / B2 (no road model) already throw pictures away - is another "
              "program busy? Run it again with nothing else running.")  # fmt: skip
    return code


if __name__ == "__main__":
    sys.exit(main())
