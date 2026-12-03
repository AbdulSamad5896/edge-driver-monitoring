"""Automated tests for Stage 7 inside dms.driver_monitor, without a speaker.

The scripted minute and trip of Stage 6 give the alerts; the AlertScheduler gets them at
their exact times with each clip's real length - so we know exactly what the driver would
hear, sound by sound. Then the whole program runs a short time with --audio silent.
"""

import pytest
from test_driver_monitor_events import scripted_drive

from dms import driver_monitor as dm
from dms.alert_player import AlertScheduler, NoAudio, NoticeKind, Request
from dms.alert_sounds import SoundPack, voice_file
from dms.driver_state import Condition
from dms.speed_source import ScriptedVehicle
from dms.wav_audio import pulse, read_wav, write_wav

FRAME_S = 1 / 30


@pytest.fixture(scope="module")
def trip():
    return scripted_drive(source=ScriptedVehicle())


@pytest.fixture(scope="module")
def voiced(tmp_path_factory):
    """A pack with a stand-in voice of 2.0 s for every condition (a typical length)."""
    folder = tmp_path_factory.mktemp("sounds")
    for condition in Condition:
        write_wav(folder / voice_file(condition), pulse(180, 2.0))
    return SoundPack.load(folder)


def hear(alerts, pack):
    """Feed the scheduler frame by frame, as the player thread would: what plays when."""
    scheduler, out = AlertScheduler(), []
    pending = list(alerts)
    t, end_of_sound = 0.0, None
    while t < 62.0:
        new = []
        while pending and pending[0].t <= t + 1e-9:
            a = pending.pop(0)
            new.append(Request(a, pack.clip(a.condition, a.severity), a.t))
        finished = end_of_sound is not None and t >= end_of_sound - 1e-9
        step = scheduler.step(t, new, finished)
        for notice in step.notices:
            out.append((round(t, 2), notice.kind, notice.request.alert.condition))
        if finished:
            end_of_sound = None
        if step.start is not None:
            end_of_sound = t + step.start.clip.duration_s
        t += FRAME_S
    return out, scheduler


def test_what_the_driver_hears_on_the_scripted_trip(trip, voiced):
    run, _ = trip
    heard, scheduler = hear(run.engine.alerts, voiced)
    playing = [(t, c) for t, kind, c in heard if kind == NoticeKind.PLAYING]
    assert [c for _, c in playing] == [
        Condition.NO_SEATBELT,
        Condition.SMOKING,  # 0.7.7: smoking judged once 20 s are measured
        Condition.DISTRACTED,
        Condition.PHONE_USE,
        Condition.PHONE_USE,
        Condition.ATTENTION_SHARING,
        Condition.MICROSLEEP,
        Condition.SLEEP,
        Condition.DROWSY,
        Condition.FACE_LOST,
    ]
    # The microsleep sound is still playing when SLEEP (critical) comes: cut short.
    assert (51.03, NoticeKind.CUT, Condition.MICROSLEEP) in heard
    # DROWSY's alert (53.03 s) waits for the SLEEP sound to finish, then plays.
    drowsy = next(r for r in scheduler.history if r.request.alert.condition == Condition.DROWSY)
    assert 0 < drowsy.waited_s < 2.0
    assert scheduler.dropped == []


def test_without_voices_every_sound_is_short_and_nothing_waits(trip, tmp_path):
    run, _ = trip
    heard, scheduler = hear(run.engine.alerts, SoundPack.load(tmp_path))
    assert not any(kind == NoticeKind.CUT for _, kind, _ in heard)
    assert all(r.waited_s < FRAME_S for r in scheduler.history)


def test_main_with_the_silent_speaker_saves_a_soundtrack(tmp_path, capsys):
    prefix = tmp_path / "run"
    code = dm.main(
        [
            "--simulated",
            "--seconds",
            "9",
            "--speed",
            "30",
            "--audio",
            "silent",
            "--sounds",
            str(tmp_path / "no_sounds"),
            "--prefix",
            str(prefix),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "Audio         : silent (pretend speaker, real timing)" in out
    assert "! sound warning NO_SEATBELT: tone (no voice file)" in out
    # 1: the belt. Smoking (0.7.7) is judged only once 20 s are measured - after this run
    assert "Sounds            : 1 played - 0 cut short, 0 dropped, 0 failed" in out
    soundtrack = read_wav(tmp_path / "run_alerts.wav")
    assert 9.0 < soundtrack.duration_s < 10.5 and soundtrack.peak > 0.3


def test_main_without_audio_prints_alerts_only(tmp_path, capsys):
    code = dm.main(["--simulated", "--seconds", "0.5", "--no-files"])
    out = capsys.readouterr().out
    assert code == 0 and "! sound" not in out
    assert "Audio             : none - alerts are only printed" in out
    assert "Sounds            : none asked for" in out


def test_a_missing_player_stops_the_program(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("dms.audio_output.shutil.which", lambda name: None)
    monkeypatch.setattr("dms.driver_monitor.find_player", lambda: "paplay")
    assert dm.main(["--simulated", "--seconds", "0.5", "--no-files", "--audio", "auto"]) == 1
    assert "ERROR: paplay is not installed" in capsys.readouterr().err


def test_audio_options_are_checked():
    with pytest.raises(SystemExit):
        dm.main(["--simulated", "--audio-device", "usb"])  # needs a real player
    with pytest.raises(SystemExit):
        dm.main(["--simulated", "--audio", "silent", "--lead-in", "-1"])
    args = dm.build_parser().parse_args([])
    assert isinstance(dm.make_player(args), NoAudio)
