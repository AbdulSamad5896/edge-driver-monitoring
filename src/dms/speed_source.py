"""Where the DMS gets the vehicle's speed from (Stage 6).

Like FrameSource for cameras (Stage 1), every speed source has the same small shape:
start(), sample(t), stop(), describe() - and `with source:` starts and stops it. The
program never needs to know which one it has:

    NoSpeed          no source: speed unknown, treated as moving (Stage 5's behaviour)
    FixedSpeed       --speed 15: a pretend speed for the whole run (Stage 5's option)
    ScriptedVehicle  --vehicle scripted: a scripted trip, in step with the scripted driver
    ObdSpeedSource   --vehicle obd: the real car, through the Veepeak, over Bluetooth
                     --vehicle obd-usb: the same, through a wired USB adapter (serial_link.py)

sample(t) must answer AT ONCE: it is called 30 times a second from the camera loop, whose
budget is 33 ms per frame. Bluetooth answers when it answers - so ObdSpeedSource talks to
the adapter in a background THREAD running an asyncio event loop, and sample() only reads
what that thread last wrote down.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass

from dms.ble_link import open_elm327
from dms.elm327 import Elm327, Elm327Error, ReplyKind, speed_from
from dms.vehicle import (
    UNKNOWN,
    VehicleSample,
    VehicleSettings,
    VehicleStatus,
    VehicleTracker,
)

# Your adapter's address, saved once (Stage 6, Step 14): export DMS_OBD_DEVICE=AA:BB:...
DEVICE_VARIABLE = "DMS_OBD_DEVICE"


def saved_device() -> str | None:
    """The adapter address saved in the environment variable, or None (= find by name)."""
    return os.environ.get(DEVICE_VARIABLE) or None


# Something that, given the device, opens a link: `async with opener(device) as elm:`
Opener = Callable[[str | None], AbstractAsyncContextManager[Elm327]]


class SpeedSource(ABC):
    """The common shape of every speed source."""

    def start(self) -> None:  # noqa: B027 - most sources have nothing to start
        """Begin. Calling it twice does nothing extra."""

    def stop(self) -> None:  # noqa: B027 - most sources have nothing to stop
        """End and release what start() took. Safe to call more than once."""

    def __enter__(self) -> SpeedSource:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.stop()

    @abstractmethod
    def sample(self, t: float) -> VehicleSample:
        """What is known about the car now; t = seconds since the first frame. Never waits."""

    @abstractmethod
    def describe(self) -> str:
        """One line for the report."""


class NoSpeed(SpeedSource):
    """No source: every sample is UNKNOWN."""

    def sample(self, t: float) -> VehicleSample:
        return UNKNOWN

    def describe(self) -> str:
        return "none - speed unknown, treated as moving"


class FixedSpeed(SpeedSource):
    """The same pretend speed for the whole run, the car on."""

    def __init__(self, speed_kmh: float) -> None:
        if speed_kmh < 0:
            raise ValueError("a speed must be 0 or more")
        self.speed_kmh = speed_kmh

    def sample(self, t: float) -> VehicleSample:
        return VehicleSample(VehicleStatus.LIVE, self.speed_kmh, 0.0)

    def describe(self) -> str:
        return f"{self.speed_kmh:g} km/h (pretend, --speed)"


# ---------------------------------------------------------------------------------------
# A scripted trip
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TripPart:
    """One part of a scripted trip: from start_s, the adapter says `does` (see below)."""

    start_s: float
    does: str  # "off": NO DATA (ignition off), "drive": a speed, "silent": nothing at all
    from_kmh: float = 0.0
    to_kmh: float = 0.0  # the speed changes evenly from from_kmh to to_kmh over the part


# One minute, repeated - in step with the scripted driver and objects of Stages 3 and 4.
DEFAULT_TRIP = (
    TripPart(0.0, "off"),  # the driver sits down; ignition off. Smoking from 6 s: silent
    TripPart(8.0, "drive", 0, 0),  # engine on, still parked: smoking counts (any speed)
    TripPart(12.0, "drive", 0, 40),  # pulls away: 25 km/h at 17 s - the belt rule starts
    TripPart(20.0, "drive", 40, 50),
    TripPart(32.0, "silent"),  # the adapter drops out for 5 s: LOST 2 s later
    TripPart(37.0, "drive", 50, 60),  # (the phone at 35.8 s starts while the speed is lost)
    TripPart(47.0, "drive", 60, 60),
    TripPart(55.0, "drive", 60, 0),  # brakes to a stop at the end of the minute
)
TRIP_SECONDS = 60.0


class ScriptedVehicle(SpeedSource):
    """A scripted trip, polled as the real adapter is: every poll_s, through VehicleTracker.

    It does not jump straight to statuses: it plays what the ADAPTER would say at each poll
    - a speed, NO DATA, or nothing - and lets the real VehicleTracker decide LIVE, CAR_OFF
    or LOST. Time comes from t (the camera's time), so a run is the same every time.
    """

    def __init__(
        self,
        trip: tuple[TripPart, ...] = DEFAULT_TRIP,
        poll_s: float = 0.2,
        settings: VehicleSettings | None = None,
    ) -> None:
        if not trip or trip[0].start_s != 0.0:
            raise ValueError("a trip must start at 0 s")
        self.trip, self.poll_s = trip, poll_s
        self.tracker = VehicleTracker(settings)
        self.tracker.begin(0.0)
        self.tracker.connected()
        self._polls = 0  # polls done so far

    def adapter_says(self, t: float) -> float | str:
        """At trip time t: a speed in km/h, or "off" / "silent"."""
        t = t % TRIP_SECONDS
        index = max(i for i, part in enumerate(self.trip) if part.start_s <= t)
        part = self.trip[index]
        if part.does != "drive":
            return part.does
        end = self.trip[index + 1].start_s if index + 1 < len(self.trip) else TRIP_SECONDS
        share = (t - part.start_s) / (end - part.start_s)
        return round(part.from_kmh + share * (part.to_kmh - part.from_kmh))

    def sample(self, t: float) -> VehicleSample:
        while self._polls * self.poll_s <= t + 1e-9:  # every poll up to now, in order
            poll_t = self._polls * self.poll_s
            said = self.adapter_says(poll_t)
            if said == "off":
                self.tracker.no_answer(poll_t)
            elif isinstance(said, int | float):
                self.tracker.speed(poll_t, said)
            self._polls += 1
        return self.tracker.sample(t)

    def describe(self) -> str:
        return "scripted trip (--vehicle scripted): off, parked, driving, 5 s lost, stop"


# ---------------------------------------------------------------------------------------
# The real car: the OBD adapter in a background thread
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ObdSettings:
    """How often to ask, and how to recover. Starting values."""

    poll_s: float = 0.2  # ask for the speed 5 times a second (the adapter can do about 10)
    off_poll_s: float = 1.0  # while the car is off, ask once a second (is it on yet?)
    retry_s: float = 1.0  # after a lost connection, wait this long; doubled up to retry_max_s
    retry_max_s: float = 15.0
    errors_to_reconnect: int = 5  # this many confused answers in a row: start the link again
    # Wired OBD update: "no answer" with the engine RUNNING (the alternator lifts the battery
    # above this) means the adapter talks to the wrong bus - its HS/MS switch on MS.
    running_volts: float = 13.2
    volts_every: int = 30  # (before 0.7.10: the voltage every 30th answer while "off")
    # Update 0.7.10 - "the car shut off during a drive, started again, and the DMS still
    # said car off". A cheap ELM327 often stays stuck after the car's computers sleep: it
    # keeps answering NO DATA / UNABLE TO CONNECT even with the engine running again, until
    # it is reset. Before, nothing ever reset it while the car was "off". Now, while the car
    # is silent:
    off_volts_every: int = 5  # the battery voltage every 5th answer (about every 5 s):
    #                           at running_volts or more the engine runs -> reset at once
    # and a reset every 10 s anyway (some cars charge below 13.2 V). Update 0.7.11: was 20 s -
    # drive 19 (car off twice, started again): both times the 20 s reset brought the speed
    # back, 24 s after "car off"; a reset while the car is really off does no harm.
    off_reset_s: float = 10.0


class ObdSpeedSource(SpeedSource):
    """The car's own speed, read through an ELM327 adapter in a background thread.

    The thread runs an asyncio event loop that connects, sets the chip up, asks for the
    speed every poll_s, and writes each answer into a VehicleTracker. If anything breaks -
    out of range, unplugged, the car switched off and the adapter went to sleep - it
    disconnects, waits, and tries again, for as long as the program runs. The camera loop
    only calls sample(), which takes a lock for a few microseconds and never waits for
    Bluetooth.
    """

    def __init__(
        self,
        device: str | None,
        opener: Opener = open_elm327,
        settings: ObdSettings | None = None,
        vehicle: VehicleSettings | None = None,
        clock: Callable[[], float] = time.monotonic,
        name: str = "OBD adapter",
    ) -> None:
        self.device = device
        self.name = name  # for the report: "OBD adapter" (Bluetooth) or "USB OBD adapter"
        self.opener = opener
        self.settings = settings or ObdSettings()
        self.tracker = VehicleTracker(vehicle)
        self.clock = clock
        self.adapter = ""  # the chip's version, once connected
        self.link = ""  # which device and characteristics, once connected
        self._lock = threading.Lock()  # guards self.tracker, self.adapter and self.link
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stopping: asyncio.Event | None = None
        self._main: asyncio.Task[None] | None = None  # the thread's main task
        self._ready = threading.Event()  # set once the thread's loop is running

    # --- the camera thread's side ----------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return
        with self._lock:
            self.tracker.begin(self.clock())  # the grace period starts now
        self._thread = threading.Thread(target=self._thread_main, name="obd-reader", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=5.0)

    def sample(self, t: float) -> VehicleSample:
        with self._lock:
            return self.tracker.sample(self.clock())  # its own clock: the thread's time base

    def stop(self) -> None:
        thread, loop, stopping = self._thread, self._loop, self._stopping
        if thread is None:
            return
        if loop is not None and stopping is not None and not loop.is_closed():
            try:  # call_soon_threadsafe: the only safe way to reach into another thread's loop
                loop.call_soon_threadsafe(self._halt)
            except RuntimeError:  # the loop closed in the meantime: nothing left to stop
                pass
        thread.join(timeout=5.0)
        self._thread = None

    def describe(self) -> str:
        with self._lock:
            t = self.tracker
            if not t.connections:
                where = self.device or "the first device that looks like one"
                text = f"{self.name} ({where}): not connected yet"
            else:
                text = (
                    f"{self.name}, {self.adapter}, {self.link}: {t.readings} readings, "
                    f"{t.connections} connection{'s' if t.connections != 1 else ''}"
                )
            if t.resets:
                plural = "s" if t.resets != 1 else ""
                text += f"; {t.resets} adapter reset{plural} while the car was silent"
            if t.last_problem:
                text += f"; last problem: {t.last_problem}"
                if not t.connections:
                    text += f" ({t.problems} failed tries)"
                    hint = problem_hint(t.last_problem, self.device)
                    if hint:
                        text += f" - {hint}"
            return text

    # --- the reader thread's side ------------------------------------------------------------

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._run())
        except asyncio.CancelledError:
            pass  # stop() cancelled the main task: the normal way to end

    def _halt(self) -> None:
        """Runs inside the reader's loop: stop now, even in the middle of a request."""
        assert self._stopping is not None
        self._stopping.set()
        if self._main is not None:
            self._main.cancel()

    async def _run(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stopping = asyncio.Event()
        self._main = asyncio.current_task()
        self._ready.set()
        retry = self.settings.retry_s
        while not self._stopping.is_set():
            try:
                async with self.opener(self.device) as elm:
                    version = await elm.setup()
                    with self._lock:
                        self.adapter, self.link = version, elm.link
                        self.tracker.connected()
                    retry = self.settings.retry_s  # a good connection resets the waiting
                    await self._poll(elm)
            except Exception as error:  # ANY failure: note it, wait, try again (the lesson)
                with self._lock:
                    self.tracker.problem(describe_error(error))
            if not self._stopping.is_set():
                await self._wait(retry)
                retry = min(retry * 2, self.settings.retry_max_s)

    async def _poll(self, elm: Elm327) -> None:
        """Ask for the speed again and again, until stop() - or an error ends the link."""
        assert self._stopping is not None
        errors = silences = 0  # confused answers / "no answer" replies, in a row
        silent_since: float | None = None  # 0.7.10: when the car went quiet (for the resets)
        while not self._stopping.is_set():
            asked = self.clock()
            reply = await elm.read_speed()
            if reply.kind == ReplyKind.DATA:
                errors = silences = 0
                silent_since = None
                pause = self.settings.poll_s
                with self._lock:  # write the fact down, with the time it arrived
                    self.tracker.speed(self.clock(), speed_from(reply))
            elif reply.kind == ReplyKind.NO_ANSWER:
                errors, silences = 0, silences + 1
                # Ask quickly until it is sure the car is off; then once a second is enough.
                sure = silences >= self.tracker.settings.car_off_after
                pause = self.settings.off_poll_s if sure else self.settings.poll_s
                with self._lock:
                    self.tracker.no_answer(self.clock())
                if sure:
                    if silent_since is None:
                        silent_since = self.clock()
                    if await self._recover_if_stuck(elm, silences, silent_since):
                        silent_since = self.clock()  # the next reset counts from now
            elif reply.search_probe:  # the protocol search's own answer: ask again
                pause = self.settings.poll_s
            else:
                errors += 1
                pause = self.settings.poll_s
                with self._lock:
                    self.tracker.problem(f"answer {reply.text!r}")
                if errors >= self.settings.errors_to_reconnect:
                    raise Elm327Error(f"{errors} confused answers in a row - reconnecting")
            await self._wait(max(0.0, pause - (self.clock() - asked)))

    async def _recover_if_stuck(self, elm: Elm327, silences: int, silent_since: float) -> bool:
        """The car says nothing. Is it really off - or is the adapter stuck? (Update 0.7.10)

        Two signs that it may be stuck, checked while the car is silent:
          - the battery voltage says the engine RUNS (the alternator: 13.5-14.7 V), or
          - the silence has lasted off_reset_s (20 s): a cheap reset, just in case.
        Then the chip is reset (ATZ) and set up again (ATSP0: search the car's protocol
        afresh) - on the same link, in about a second. "Car off" holds through it
        (still_silent): a car that is truly off just stays off; a stuck adapter hears the car
        again at the next request. Returns True if it reset.
        """
        s = self.settings
        why = ""
        if silences % s.off_volts_every == 0:
            volts = await elm.read_voltage()
            if volts is not None and volts >= s.running_volts:
                why = (
                    f"the battery shows {volts:.1f} V (engine running) but the car does not "
                    "answer - resetting the adapter (if this repeats: is the HS/MS switch on HS?)"
                )
        if not why and self.clock() - silent_since >= s.off_reset_s:
            why = (
                f"the car silent for {s.off_reset_s:g} s - resetting the adapter, "
                "in case it is stuck"
            )
        if not why:
            return False
        with self._lock:
            self.tracker.problem(why)
            self.tracker.resets += 1
        await elm.setup()  # ATZ + setup; a failure here ends the link: the outer loop reconnects
        with self._lock:
            self.tracker.still_silent(self.clock())
        return True

    async def _wait(self, seconds: float) -> None:
        """Sleep, but wake up at once when stop() is called."""
        assert self._stopping is not None
        try:
            await asyncio.wait_for(self._stopping.wait(), seconds)
        except TimeoutError:
            pass


def problem_hint(problem: str, device: str | None) -> str:
    """What to do about a connection that never worked (accuracy update, drive 3)."""
    if "INVALID_PDU" in problem or "Invalid PDU" in problem or "GATT" in problem:
        # The adapter itself refused a request. Seen when the Pi's Bluetooth remembers an
        # old version of the adapter's services, or another device holds it.
        forget = f"bluetoothctl remove {device}" if device else "bluetoothctl remove <address>"
        return (
            "the adapter refused the request: close every phone app that uses it, unplug it "
            f"for 10 s, then on the Pi run: {forget}"
        )
    if "not found" in problem.lower() or "no obd adapter" in problem.lower():
        return "is the adapter plugged in, its light on, and no phone connected to it?"
    if "no ELM327 answered" in problem:  # wired: the CH340 answers, the ELM327 does not
        return "plug the adapter into the car's OBD port; the HS/MS switch on HS"
    return ""


def describe_error(error: Exception) -> str:
    """'LinkError: no OBD adapter ...' - the kind of error and its message, in one line."""
    text = str(error) or "no details"
    return f"{type(error).__name__}: {text}"
