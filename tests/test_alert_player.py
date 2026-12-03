"""Tests for AlertPlayer (the thread), NoAudio, the terminal lines and the soundtrack."""

import threading
import time

import numpy as np
import pytest

from dms.alert_player import (
    AlertPlayer,
    NoAudio,
    NoticeKind,
    PlayRecord,
    Request,
    render_soundtrack,
    sound_line,
    sound_summary,
)
from dms.alert_sounds import SoundPack
from dms.audio_output import AudioError, AudioOutput, SilentOutput
from dms.driver_state import Condition
from dms.event_engine import Alert
from dms.event_rules import Severity
from dms.wav_audio import RATE


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    return SoundPack.load(tmp_path_factory.mktemp("no_files"))


def alert(condition, severity=Severity.WARNING, t=1.0):
    return Alert(t, 1, condition, severity, "first")


def collect(player, until, limit_s=5.0):
    """Notices until until(notices) is true (the thread needs a few milliseconds)."""
    notices, end = [], time.monotonic() + limit_s
    while time.monotonic() < end:
        notices += player.notices()
        if until(notices):
            break
        time.sleep(0.005)
    return notices


def test_play_never_waits_and_the_sound_plays(pack):
    output = SilentOutput()
    with AlertPlayer(output, pack) as player:
        start = time.perf_counter()
        player.play(alert(Condition.PHONE_USE))
        assert time.perf_counter() - start < 0.005  # a queue.put: microseconds
        notices = collect(player, lambda n: n)
    assert [n.kind for n in notices] == [NoticeKind.PLAYING]
    assert output.played == ["warning_phone_use"]


def test_a_critical_alert_cuts_a_warning_short_in_the_thread(pack):
    with AlertPlayer(SilentOutput(), pack) as player:
        player.play(alert(Condition.NO_SEATBELT))
        collect(player, lambda n: n)
        time.sleep(0.1)
        player.play(alert(Condition.SLEEP, Severity.CRITICAL))
        notices = collect(player, lambda n: len(n) >= 2)
    assert [n.kind for n in notices] == [NoticeKind.CUT, NoticeKind.PLAYING]
    first, second = player.history
    assert first.cut and second.request.alert.condition == Condition.SLEEP


def test_stop_lets_the_last_sound_finish(pack):
    player = AlertPlayer(SilentOutput(), pack)
    player.start()
    player.play(alert(Condition.SMOKING))
    start = time.monotonic()
    player.stop()
    took = time.monotonic() - start
    clip = pack.clip(Condition.SMOKING, Severity.WARNING)
    assert clip.duration_s - 0.05 < took < clip.duration_s + 0.5
    assert player.history[0].end_t is not None and not player.history[0].cut
    player.stop()  # twice is fine


class BrokenOutput(AudioOutput):
    """A speaker that refuses every sound, or crashes."""

    def __init__(self, crash=False):
        self.crash = crash

    def play(self, clip):
        if self.crash:
            raise RuntimeError("driver crashed")
        raise AudioError("no output available")

    def describe(self):
        return "broken"


def test_a_refused_sound_is_a_notice_not_a_crash(pack):
    with AlertPlayer(BrokenOutput(), pack) as player:
        player.play(alert(Condition.PHONE_USE))
        notices = collect(player, lambda n: n)
    assert notices[0].kind == NoticeKind.FAILED and notices[0].detail == "no output available"
    assert "1 failed" in sound_summary(player)


def test_the_thread_survives_any_error(pack):
    with AlertPlayer(BrokenOutput(crash=True), pack) as player:
        player.play(alert(Condition.PHONE_USE))
        notices = collect(player, lambda n: n)
        assert player._thread.is_alive()
    assert notices[0].request is None and "driver crashed" in notices[0].detail
    assert player.history[0].failed == "player error: driver crashed"  # not stuck "playing"
    assert "sound FAILED - player error: driver crashed" in sound_line(5.0, notices[0])


def test_info_alerts_are_never_heard(pack):
    with AlertPlayer(SilentOutput(), pack) as player:
        player.play(alert(Condition.YAWNING, Severity.INFO))
    assert player.requested == 0 and player.history == []


def test_no_audio_has_the_same_shape():
    with NoAudio() as player:
        player.play(alert(Condition.PHONE_USE))
        assert player.notices() == [] and player.history == []
    assert sound_summary(player) == "none asked for"
    assert "only printed" in player.describe()


def test_two_threads_ask_at_once_and_nothing_is_lost(pack):
    """queue.Queue is thread-safe: 2 threads x 50 alerts, every one arrives."""
    with AlertPlayer(SilentOutput(), pack, max_wait_s=0.0) as player:

        def ask():
            for _ in range(50):
                player.play(alert(Condition.SMOKING))

        threads = [threading.Thread(target=ask) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert player.requested == 100
    assert len(player.history) + player.dropped <= 100  # replaced ones never reach either


def test_terminal_lines(pack):
    clip = pack.clip(Condition.PHONE_USE, Severity.WARNING)
    request = Request(alert(Condition.PHONE_USE), clip, 10.0)
    from dms.alert_player import Notice

    assert sound_line(35.83, Notice(NoticeKind.PLAYING, 10.0, request)) == (
        f"    35.83 s   ! sound warning PHONE_USE: tone (no voice file), {clip.duration_s:.1f} s"
    )
    late = sound_line(36.5, Notice(NoticeKind.PLAYING, 10.6, request))
    assert late.endswith("after waiting 0.6 s")
    dropped = sound_line(
        37.0, Notice(NoticeKind.DROPPED, 12.1, request, "waited 2.1 s behind SLEEP")
    )
    assert dropped.endswith("! sound PHONE_USE dropped - waited 2.1 s behind SLEEP")


def test_the_soundtrack_places_each_sound_and_cuts_short_ones(pack):
    warning = pack.clip(Condition.SMOKING, Severity.WARNING)
    critical = pack.clip(Condition.SLEEP, Severity.CRITICAL)
    records = [
        PlayRecord(101.0, Request(alert(Condition.SMOKING), warning, 101.0), end_t=101.2, cut=True),
        PlayRecord(
            101.2,
            Request(alert(Condition.SLEEP, Severity.CRITICAL), critical, 101.2),
            end_t=101.2 + critical.duration_s,
        ),
        PlayRecord(102.0, Request(alert(Condition.SMOKING), warning, 102.0), failed="no output"),
    ]
    track = render_soundtrack(records, start_t=100.0, length_s=3.0)
    assert track.duration_s == pytest.approx(3.0)
    samples = track.samples
    assert np.all(samples[:RATE] == 0)  # nothing in the first second
    cut_part = samples[RATE : round(1.2 * RATE)]
    assert np.allclose(cut_part, warning.sound.samples[: len(cut_part)])  # only 0.2 s of it
    start = round(1.2 * RATE)
    assert np.allclose(samples[start : start + 100], critical.sound.samples[:100])
