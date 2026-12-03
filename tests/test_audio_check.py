"""Tests for dms.audio_check: the test sounds on a pretend speaker with a fake clock."""

import pytest

from dms import audio_check
from dms.alert_sounds import SoundPack
from dms.audio_output import AudioOutput, Playback, SilentOutput
from dms.driver_state import Condition
from dms.event_rules import Severity


@pytest.fixture
def pack(tmp_path):
    return SoundPack.load(tmp_path)


def test_four_test_sounds_pass_on_a_working_speaker(fake_clock, pack):
    lines = []
    output = SilentOutput(clock=fake_clock.monotonic)
    result = audio_check.run_check(
        output, pack, lines.append, fake_clock.monotonic, fake_clock.sleep
    )
    assert len(result.results) == 4
    assert output.played == [
        "warning_no_seatbelt",
        "urgent_microsleep",
        "critical_sleep",
        "urgent_microsleep",
        "critical_sleep",
    ]
    passed, reason = audio_check.judge(result)
    assert passed and reason.startswith("4 sounds played without an error - did you HEAR")
    assert result.results[3].cut_in_s is not None  # the cut test cut
    report = audio_check.format_report(result, pack)
    assert "Result         : PASS" in report and "Played         : 4 of 4" in report
    assert any("cut short in" in line for line in lines)


class Stuck(Playback):
    def done(self):
        return False

    def cancel(self):
        pass


class StuckOutput(AudioOutput):
    def play(self, clip):
        return Stuck()

    def describe(self):
        return "stuck"


def test_a_player_that_hangs_fails(fake_clock, pack):
    clip = pack.clip(Condition.SLEEP, Severity.CRITICAL)
    played = audio_check.play_and_wait(StuckOutput(), clip, fake_clock.monotonic, fake_clock.sleep)
    assert played.error.startswith("still playing after")
    result = audio_check.CheckResult("stuck", [played])
    passed, reason = audio_check.judge(result)
    assert not passed and "1 of 1 sounds failed" in reason
    assert not audio_check.judge(audio_check.CheckResult())[0]


def test_main_lists_and_reports_a_missing_player(capsys, monkeypatch):
    assert audio_check.main(["--list"]) == 0
    assert "Players" in capsys.readouterr().out
    monkeypatch.setattr("dms.audio_check.find_player", lambda: None)
    assert audio_check.main([]) == 1
    assert "no player installed" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        audio_check.main(["--simulated", "--device", "x"])
