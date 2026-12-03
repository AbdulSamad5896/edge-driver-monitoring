"""Tests for dms.audio_output: the player commands, a real subprocess with a pretend player,
the silent speaker, and the list of outputs - all without a sound card."""

import subprocess
import sys
import time

import pytest

from dms.alert_sounds import SoundPack
from dms.audio_output import (
    AudioError,
    CommandOutput,
    SilentOutput,
    default_sink,
    find_player,
    list_sinks,
    player_command,
)
from dms.driver_state import Condition
from dms.event_rules import Severity
from dms.wav_audio import read_wav


@pytest.fixture
def clip(tmp_path):
    return SoundPack.load(tmp_path / "empty").clip(Condition.SMOKING, Severity.WARNING)


def pretend_player(tmp_path, body: str):
    """A small Python program that stands in for paplay: same command line, no sound."""
    path = tmp_path / "pretend_player"
    path.write_text(f"#!{sys.executable}\nimport sys, time\n{body}\n")
    path.chmod(0o755)
    return str(path)


def wait_done(playback, limit_s=5.0):
    end = time.monotonic() + limit_s
    while not playback.done() and time.monotonic() < end:
        time.sleep(0.01)
    return playback.done()


def test_each_player_names_the_output_its_own_way():
    assert player_command("paplay", "a.wav") == ["paplay", "a.wav"]
    assert player_command("paplay", "a.wav", "usb") == ["paplay", "--device=usb", "a.wav"]
    assert player_command("pw-play", "a.wav", "usb") == ["pw-play", "--target", "usb", "a.wav"]
    assert player_command("aplay", "a.wav", "hw:1") == ["aplay", "-q", "-D", "hw:1", "a.wav"]
    with pytest.raises(ValueError, match="unknown player"):
        player_command("mpv", "a.wav")


def test_find_player_takes_the_first_one_installed():
    assert find_player(lambda name: "/usr/bin/x" if name != "paplay" else None) == "pw-play"
    assert find_player(lambda name: None) is None


def test_a_missing_player_is_an_audio_error_at_start(monkeypatch):
    monkeypatch.setattr("dms.audio_output.shutil.which", lambda name: None)
    with pytest.raises(AudioError, match="sudo apt install pulseaudio-utils"):
        CommandOutput("paplay").start()


def test_the_player_gets_a_real_wav_file_once(tmp_path, clip):
    log = tmp_path / "args.txt"
    program = pretend_player(tmp_path, f"open({str(log)!r}, 'a').write(sys.argv[-1] + '\\n')")
    with CommandOutput("paplay", program=program) as output:
        first = output.play(clip)
        assert wait_done(first) and first.error() is None
        second = output.play(clip)
        assert wait_done(second)
        played = log.read_text().split()
        assert played[0] == played[1]  # the same file: written once, played twice
        assert read_wav(played[0]).duration_s == pytest.approx(clip.duration_s, abs=0.01)
    assert not (tmp_path / played[0]).exists()  # stop() deleted the temporary folder


def test_a_failing_player_says_why(tmp_path, clip):
    program = pretend_player(
        tmp_path, "sys.stderr.write('Connection failure: Connection refused\\n'); sys.exit(1)"
    )
    with CommandOutput("paplay", program=program) as output:
        playback = output.play(clip)
        assert wait_done(playback)
        assert playback.error() == "exit code 1: Connection failure: Connection refused"


def test_cancel_stops_a_long_sound_at_once(tmp_path, clip):
    program = pretend_player(tmp_path, "time.sleep(30)")
    with CommandOutput("paplay", program=program) as output:
        playback = output.play(clip)
        time.sleep(0.2)
        assert not playback.done()
        start = time.monotonic()
        playback.cancel()
        assert time.monotonic() - start < 1.0
        assert playback.done() and playback.error() is None  # cancelled is not failed
        playback.cancel()  # a second cancel does nothing


def test_play_before_start_is_refused(clip):
    with pytest.raises(AudioError, match="not started"):
        CommandOutput("paplay", program="/bin/true").play(clip)


def test_the_silent_speaker_takes_exactly_the_clip_length(fake_clock, clip):
    output = SilentOutput(clock=fake_clock.monotonic)
    playback = output.play(clip)
    fake_clock.sleep(clip.duration_s - 0.01)
    assert not playback.done()
    fake_clock.sleep(0.02)
    assert playback.done()
    other = output.play(clip)
    other.cancel()
    assert other.done() and output.played == [clip.name, clip.name]


def test_list_sinks_and_the_default_sink_from_pactl():
    def run(command, **kwargs):
        if command[1:] == ["get-default-sink"]:
            return subprocess.CompletedProcess(command, 0, "alsa_output.usb-Speaker\n", "")
        text = "52\talsa_output.usb-Speaker\tPipeWire\ts16le 2ch 48000Hz\tSUSPENDED\n"
        return subprocess.CompletedProcess(command, 0, text, "")

    def which(name):
        return "/usr/bin/pactl"

    assert list_sinks(run, which) == [
        "52\talsa_output.usb-Speaker\tPipeWire\ts16le 2ch 48000Hz\tSUSPENDED"
    ]
    assert default_sink(run, which) == "alsa_output.usb-Speaker"
    assert list_sinks(run, lambda name: None) == []  # no pactl: nothing, no crash

    def broken(command, **kwargs):
        return subprocess.CompletedProcess(command, 1, "", "Connection failure")

    assert default_sink(broken, which) is None
