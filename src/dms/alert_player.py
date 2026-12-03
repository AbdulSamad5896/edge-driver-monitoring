"""The alert player: plays the event engine's alerts on the speaker, without ever making the
camera loop wait (Stage 7).

    camera loop (30 fps)                         player thread
    -------------------                          -------------
    EventEngine.update(...) -> alert
    player.play(alert)  --- Request ---> inbox (queue.Queue) --> AlertScheduler.step(...)
       returns in microseconds                                    decides: play / wait /
    player.notices()   <--- Notice ---- outbox (queue.Queue) <--   cut short / drop
       "! sound warning PHONE_USE ..."                               |
                                                                     v
                                                     AudioOutput.play(clip) -> Playback
                                                     (paplay runs; done()? cancel())

The event engine already gives at most one alert at a time, at least 2 s apart. But a
sound LASTS: "beep beep - Seatbelt. Please fasten your seatbelt." takes 3 s. So the
speaker needs its own small set of rules - the AlertScheduler:

    1. Nothing playing: play the alert now.
    2. Playing, and the new alert is MORE severe: cut the sound short, play the new one.
       (A microsleep warning never waits for a seatbelt reminder to finish.)
    3. Playing, and it is not more severe: it waits - at most max_wait_s (2 s). Waiting
       longer, it is dropped: an alert about the phone 5 s after the phone went down is
       wrong, not late.
    4. A newer alert of the same condition replaces the one waiting.
    5. When a sound ends: the most severe waiting alert plays (the oldest, on a tie).

AlertScheduler is pure logic, like VehicleTracker (Stage 6): no thread, no clock, no
sound - time comes in with every call, so the tests can check every rule exactly.
AlertPlayer is the thread around it.

Messages (0.9.0, the greeting): say(message) plays a spoken sentence only when NOTHING
else is playing or waiting, and any alert cuts it short at once. The scheduler above never
sees messages, so the alerts keep exactly the rules 1-5. A message that cannot start
within MESSAGE_WAIT_S is dropped.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np

from dms.alert_sounds import Clip, SoundPack
from dms.audio_output import AudioError, AudioOutput, Playback
from dms.event_engine import Alert
from dms.wav_audio import RATE, Sound

MAX_WAIT_S = 2.0  # an alert that cannot start within this time is dropped (rule 3)
POLL_S = 0.01  # the thread looks for new alerts and ended sounds 100 times a second
FINISH_S = 3.0  # at the end of a run: let the last sound finish, but wait at most this long
TIME_EPSILON = 1e-6
MESSAGE_WAIT_S = 30.0  # a greeting waits at most this long for silence (0.9.0)


class NoticeKind(StrEnum):
    PLAYING = "playing"
    CUT = "cut short"
    DROPPED = "dropped"
    FAILED = "failed"
    MESSAGE = "message"  # 0.9.0: what happened to a spoken message (the detail says)


@dataclass(frozen=True)
class Request:
    """An alert waiting to be heard. t = when it was asked for, on the player's clock."""

    alert: Alert
    clip: Clip
    t: float


@dataclass(frozen=True)
class Notice:
    """Something the player did, for the terminal: the camera loop prints it."""

    kind: NoticeKind
    t: float
    request: Request | None  # None for an error that belongs to no alert
    detail: str = ""


@dataclass
class PlayRecord:
    """One sound that started: when, what, and how it ended. The soundtrack is made of these."""

    start_t: float
    request: Request
    end_t: float | None = None  # None while it plays
    cut: bool = False
    failed: str | None = None

    @property
    def waited_s(self) -> float:
        return self.start_t - self.request.t


@dataclass(frozen=True)
class SchedulerStep:
    start: Request | None = None  # play this now
    cut: bool = False  # stop the sound that is playing first
    notices: tuple[Notice, ...] = ()


class AlertScheduler:
    """The rules at the top of this file, as a state machine with two pieces of state:
    what is playing, and what is waiting."""

    def __init__(self, max_wait_s: float = MAX_WAIT_S) -> None:
        if max_wait_s < 0:
            raise ValueError("max_wait_s must be 0 or more")
        self.max_wait_s = max_wait_s
        self.playing: Request | None = None
        self.pending: list[Request] = []
        self.history: list[PlayRecord] = []
        self.dropped: list[Request] = []

    def step(
        self,
        now: float,
        new: tuple[Request, ...] | list[Request] = (),
        finished: bool = False,
        failure: str | None = None,
    ) -> SchedulerStep:
        """One look at the world: new requests, and whether the sound playing has ended."""
        notices: list[Notice] = []
        if finished and self.playing is not None:
            record = self.history[-1]
            record.end_t = now
            if failure:
                record.failed = failure
                notices.append(Notice(NoticeKind.FAILED, now, self.playing, failure))
            self.playing = None
        for request in new:  # rule 4: the newest of a condition replaces the older one
            condition = request.alert.condition
            self.pending = [p for p in self.pending if p.alert.condition != condition]
            self.pending.append(request)
        for request in list(self.pending):  # rule 3: too late is wrong
            waited = now - request.t
            if waited > self.max_wait_s + TIME_EPSILON:
                self.pending.remove(request)
                self.dropped.append(request)
                behind = self.playing.alert.condition if self.playing else "nothing"
                notices.append(
                    Notice(
                        NoticeKind.DROPPED, now, request, f"waited {waited:.1f} s behind {behind}"
                    )
                )
        if not self.pending:
            return SchedulerStep(notices=tuple(notices))
        # Most severe first; on a tie the one asked for first (smallest t).
        best = max(self.pending, key=lambda r: (r.alert.severity, -r.t))
        cut = False
        if self.playing is not None:
            if best.alert.severity <= self.playing.alert.severity:
                return SchedulerStep(notices=tuple(notices))  # rule 3: it waits
            record = self.history[-1]  # rule 2: more severe - cut the playing sound short
            record.end_t, record.cut = now, True
            notices.append(
                Notice(
                    NoticeKind.CUT,
                    now,
                    self.playing,
                    f"after {now - record.start_t:.1f} s, for "
                    f"{best.alert.severity} {best.alert.condition}",
                )
            )
            cut = True
        self.pending.remove(best)  # rules 1, 2 and 5: play it
        self.playing = best
        self.history.append(PlayRecord(now, best))
        notices.append(Notice(NoticeKind.PLAYING, now, best))
        return SchedulerStep(best, cut, tuple(notices))

    def could_not_start(self, now: float, reason: str) -> Notice:
        """The output refused the sound that step() just started (no speaker, no player)."""
        request = self.playing
        assert request is not None, "could_not_start() without a sound playing"
        record = self.history[-1]
        record.end_t, record.failed = now, reason
        self.playing = None
        return Notice(NoticeKind.FAILED, now, request, reason)

    @property
    def idle(self) -> bool:
        return self.playing is None and not self.pending


# ---------------------------------------------------------------------------------------
# The thread
# ---------------------------------------------------------------------------------------


class AlertPlayer:
    """Plays alerts in a background thread. Use it as `with AlertPlayer(...) as player:`.

    Called from the camera thread: start(), play(alert), notices(), stop(). Everything
    else happens in the player thread. The two threads share only two queues (which are
    thread-safe by themselves) and the scheduler, which a lock protects.
    """

    def __init__(
        self,
        output: AudioOutput,
        pack: SoundPack,
        max_wait_s: float = MAX_WAIT_S,
        poll_s: float = POLL_S,
        clock=time.monotonic,
    ) -> None:
        self.output = output
        self.pack = pack
        self.poll_s = poll_s
        self._clock = clock
        self._scheduler = AlertScheduler(max_wait_s)
        self._lock = threading.Lock()  # guards self._scheduler
        self._inbox: queue.Queue[Request] = queue.Queue()
        self._outbox: queue.Queue[Notice] = queue.Queue()
        self._stopping = threading.Event()
        self._thread: threading.Thread | None = None
        self._playback: Playback | None = None  # only the player thread touches it
        self.requested = 0  # alerts asked for (INFO ones are not counted: never heard)
        # 0.9.0: spoken messages (the greeting) - only the player thread touches these two
        self._messages: queue.Queue[tuple[Any, float]] = queue.Queue()
        self._message_waiting: list[tuple[Any, float]] = []
        self._message_playback: Playback | None = None
        self._message_playing: Any = None
        self.messages_played = 0

    # --- the camera thread's side --------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return
        self.output.start()  # AudioError here = no sound at all: the caller decides
        self._stopping.clear()
        self._thread = threading.Thread(target=self._run, name="alert-player", daemon=True)
        self._thread.start()

    def __enter__(self) -> AlertPlayer:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.stop()

    def play(self, alert: Alert) -> None:
        """Ask for the alert to be heard. Returns at once: a queue.put never waits."""
        clip = self.pack.clip(alert.condition, alert.severity)
        if clip is None:
            return  # INFO: never heard
        with self._lock:  # += is read-add-write: two threads at once could lose one
            self.requested += 1
        self._inbox.put(Request(alert, clip, self._clock()))

    def say(self, message: Any) -> None:
        """0.9.0: a spoken sentence (voice.Message) - played when nothing else is. Never waits."""
        self._messages.put((message, self._clock()))

    def notices(self) -> list[Notice]:
        """Everything the player did since the last call (never waits)."""
        out = []
        while True:
            try:
                out.append(self._outbox.get_nowait())
            except queue.Empty:
                return out

    def stop(self, finish_s: float = FINISH_S) -> None:
        """Let the last sound finish (at most finish_s), then end the thread and the output."""
        if self._thread is None:
            return
        deadline = self._clock() + finish_s
        while self._clock() < deadline and not self._idle():
            time.sleep(self.poll_s)
        self._stopping.set()
        self._thread.join(timeout=5)
        self._thread = None
        if self._playback is not None:
            self._playback.cancel()
            self._playback = None
        if self._message_playback is not None:
            self._message_playback.cancel()
            self._message_playback = None
        self.output.stop()

    def _idle(self) -> bool:
        with self._lock:
            return self._scheduler.idle and self._inbox.empty()

    @property
    def history(self) -> list[PlayRecord]:
        with self._lock:
            return list(self._scheduler.history)

    @property
    def dropped(self) -> int:
        with self._lock:
            return len(self._scheduler.dropped)

    def describe(self) -> str:
        return f"{self.output.describe()} - {self.pack.describe()}"

    # --- the player thread's side --------------------------------------------------------

    def _run(self) -> None:
        while not self._stopping.is_set():
            try:
                self._once()
            except Exception as error:  # anything at all: a broken speaker must not end the DMS
                reason = f"player error: {error}"
                with self._lock:  # a sound that never started must not block the next ones
                    if self._playback is None and self._scheduler.playing is not None:
                        self._scheduler.could_not_start(self._clock(), reason)
                self._outbox.put(Notice(NoticeKind.FAILED, self._clock(), None, reason))
                time.sleep(0.5)

    def _once(self) -> None:
        new = []
        try:
            new.append(self._inbox.get(timeout=self.poll_s))  # wait at most poll_s
            while True:
                new.append(self._inbox.get_nowait())  # ... and take all that are there
        except queue.Empty:
            pass
        finished, failure = False, None
        if self._playback is not None and self._playback.done():
            finished, failure = True, self._playback.error()
            self._playback = None
        now = self._clock()
        with self._lock:
            step = self._scheduler.step(now, new, finished, failure)
        notices = list(step.notices)
        if step.cut and self._playback is not None:
            self._playback.cancel()
            self._playback = None
        if step.start is not None and self._message_playback is not None:
            notices.append(self._end_message(now, "cut short", f"for {step.start.alert.condition}"))
        if step.start is not None:
            try:
                self._playback = self.output.play(step.start.clip)
            except AudioError as error:  # it never started: say FAILED instead of playing
                notices = [n for n in notices if n.kind != NoticeKind.PLAYING]
                with self._lock:
                    notices.append(self._scheduler.could_not_start(now, str(error)))
        notices += self._messages_step(now)
        for notice in notices:
            self._outbox.put(notice)

    # --- 0.9.0: spoken messages, below every alert --------------------------------------

    def _end_message(self, now: float, how: str, detail: str = "") -> Notice:
        playback, message = self._message_playback, self._message_playing
        if playback is not None and how != "ended":
            playback.cancel()
        self._message_playback, self._message_playing = None, None
        text = f"message {how}" + (f" {detail}" if detail else "")
        return Notice(NoticeKind.MESSAGE, now, None, f'{text}: "{getattr(message, "text", "")}"')

    def _messages_step(self, now: float) -> list[Notice]:
        notices = []
        while True:
            try:
                self._message_waiting.append(self._messages.get_nowait())
            except queue.Empty:
                break
        if self._message_playback is not None and self._message_playback.done():
            error = self._message_playback.error()
            notices.append(self._end_message(now, "failed" if error else "ended", error or ""))
        for item in list(self._message_waiting):
            if now - item[1] > MESSAGE_WAIT_S:
                self._message_waiting.remove(item)
                notices.append(
                    Notice(NoticeKind.MESSAGE, now, None, f'message dropped (no silence for '
                           f'{MESSAGE_WAIT_S:g} s): "{getattr(item[0], "text", "")}"')
                )  # fmt: skip
        with self._lock:
            quiet = self._scheduler.idle and self._playback is None
        if not quiet or self._message_playback is not None or not self._message_waiting:
            return notices
        message, _ = self._message_waiting.pop(0)
        try:
            self._message_playback = self.output.play(message)
        except AudioError as error:
            return [*notices, Notice(NoticeKind.MESSAGE, now, None, f"message failed: {error}")]
        self._message_playing = message
        self.messages_played += 1
        notices.append(
            Notice(NoticeKind.MESSAGE, now, None, f'message playing, {message.duration_s:.1f} s: '
                   f'"{message.text}"')
        )  # fmt: skip
        return notices


class NoAudio:
    """--audio none: the same shape as AlertPlayer, but nothing is ever played.

    A "null object": the camera loop calls play() and notices() the same way with or
    without sound, instead of asking `if player is not None` everywhere.
    """

    requested = 0
    dropped = 0

    @property
    def history(self) -> list[PlayRecord]:
        return []

    def __enter__(self) -> NoAudio:
        return self

    def __exit__(self, *exc: object) -> None:
        pass

    def play(self, alert: Alert) -> None:
        pass

    def say(self, message: Any) -> None:  # 0.9.0
        pass

    def notices(self) -> list[Notice]:
        return []

    def describe(self) -> str:
        return "none - alerts are only printed (--audio auto plays them)"


# ---------------------------------------------------------------------------------------
# Text and the soundtrack
# ---------------------------------------------------------------------------------------


def sound_line(t: float, notice: Notice) -> str:
    """One terminal line per notice, in the style of Stages 3-6 (! = sound)."""
    if notice.kind == NoticeKind.MESSAGE:  # 0.9.0: the greeting
        return f"  {t:7.2f} s   ! {notice.detail}"
    if notice.request is None or notice.kind == NoticeKind.FAILED:
        return f"  {t:7.2f} s   ! sound FAILED - {notice.detail}"
    a, clip = notice.request.alert, notice.request.clip
    if notice.kind == NoticeKind.PLAYING:
        waited = notice.t - notice.request.t
        after = f", after waiting {waited:.1f} s" if waited >= 0.05 else ""
        text = f"sound {a.severity} {a.condition}: {clip.parts}, {clip.duration_s:.1f} s{after}"
    elif notice.kind == NoticeKind.CUT:
        text = f"sound {a.condition} cut short {notice.detail}"
    else:
        text = f"sound {a.condition} dropped - {notice.detail}"
    return f"  {t:7.2f} s   ! {text}"


def sound_summary(player: AlertPlayer | NoAudio) -> str:
    """The report's Sounds line: '9 played - 1 cut short, 0 dropped, 0 failed; ...'."""
    records = player.history
    if player.requested == 0 and not records:
        return "none asked for"
    cut = sum(1 for r in records if r.cut)
    failed = sum(1 for r in records if r.failed)
    line = (
        f"{len(records) - failed} played - {cut} cut short, {player.dropped} dropped, "
        f"{failed} failed"
    )
    if records:
        waits = [r.waited_s for r in records]
        line += f"; waited mean {np.mean(waits):.2f} s, max {max(waits):.2f} s"
    return line


def render_soundtrack(records: list[PlayRecord], start_t: float, length_s: float) -> Sound:
    """Every sound that played, at the moment it played, in one track of length_s.

    A sound cut short is cut in the track too. Listen to it next to the terminal output:
    it is what the driver heard.
    """
    track = np.zeros(max(0, round(length_s * RATE)), dtype=np.float32)
    for record in records:
        if record.failed:
            continue
        begin = round((record.start_t - start_t) * RATE)
        samples = record.request.clip.sound.samples
        if record.end_t is not None:
            samples = samples[: max(0, round((record.end_t - record.start_t) * RATE))]
        if begin >= len(track) or begin < 0:
            continue
        piece = samples[: len(track) - begin]
        track[begin : begin + len(piece)] += piece
    return Sound(np.clip(track, -1.0, 1.0))
