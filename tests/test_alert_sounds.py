"""Tests for dms.alert_sounds: the built-in tones, the sound pack and every alert's clip."""

import numpy as np
import pytest

from dms.alert_sounds import (
    GAP_S,
    PEAKS,
    PHRASES,
    AlertStyle,
    SoundPack,
    built_in_tone,
    tone_file,
    voice_file,
)
from dms.driver_state import Condition
from dms.event_rules import Severity
from dms.wav_audio import RATE, Sound, pulse, write_wav


def pulses_in(sound):
    """How many separate beeps a tone has: count the starts of loud stretches."""
    loud = np.abs(sound.samples) > 0.05 * sound.peak
    window = round(0.01 * RATE)  # smooth over 10 ms, so one beep is one stretch
    smooth = np.convolve(loud, np.ones(window), "same") > 0
    return int(np.sum(np.diff(smooth.astype(int)) == 1) + smooth[0])


def fake_voice(folder, condition, seconds=1.2):
    """A stand-in voice file: a hum of the right length (the tests need no real speech)."""
    return write_wav(folder / voice_file(condition), pulse(180, seconds))


def test_the_built_in_tones_follow_the_alarm_pattern():
    counts = {s: pulses_in(built_in_tone(s)) for s in PEAKS}
    assert counts == {Severity.WARNING: 2, Severity.URGENT: 3, Severity.CRITICAL: 5}
    lengths = [built_in_tone(s).duration_s for s in PEAKS]
    assert all(0.3 < n < 1.0 for n in lengths)  # short: the voice follows
    with pytest.raises(ValueError, match="INFO"):
        built_in_tone(Severity.INFO)


def test_an_empty_folder_still_gives_every_alert_a_tone(tmp_path):
    pack = SoundPack.load(tmp_path)
    clip = pack.clip(Condition.PHONE_USE, Severity.WARNING)
    assert clip.parts == "tone (no voice file)"
    assert clip.duration_s == pytest.approx(built_in_tone(Severity.WARNING).duration_s)
    assert len(pack.missing_voices) == 9  # every condition but YAWNING
    assert pack.problems == []
    assert pack.clip(Condition.PHONE_USE, Severity.INFO) is None  # INFO is never heard


def test_tone_plus_voice_at_the_loudness_of_the_severity(tmp_path):
    fake_voice(tmp_path, Condition.SLEEP, 1.0)
    pack = SoundPack.load(tmp_path)
    for severity, peak in PEAKS.items():
        clip = pack.clip(Condition.SLEEP, severity)
        assert clip.parts == "tone + voice"
        expected = built_in_tone(severity).duration_s + GAP_S + 1.0
        assert clip.duration_s == pytest.approx(expected, abs=0.02)
        assert clip.sound.peak == pytest.approx(peak, rel=0.01)
    assert pack.clip(Condition.SLEEP, Severity.CRITICAL).name == "critical_sleep"


def test_the_styles_tone_only_and_voice_only(tmp_path):
    fake_voice(tmp_path, Condition.SMOKING, 1.0)
    tone_only = SoundPack.load(tmp_path, AlertStyle.TONE)
    assert tone_only.clip(Condition.SMOKING, Severity.WARNING).parts == "tone"
    voice_only = SoundPack.load(tmp_path, AlertStyle.VOICE)
    clip = voice_only.clip(Condition.SMOKING, Severity.WARNING)
    assert clip.parts == "voice" and clip.duration_s == pytest.approx(1.0, abs=0.02)
    # no voice file: voice-only falls back to the tone - never silent
    assert voice_only.clip(Condition.SLEEP, Severity.CRITICAL).parts == "tone (no voice file)"


def test_your_own_tone_replaces_the_built_in_one(tmp_path):
    write_wav(tmp_path / tone_file(Severity.URGENT), pulse(300, 0.25))
    pack = SoundPack.load(tmp_path)
    assert pack.custom_tones == {Severity.URGENT}
    assert pack.tones[Severity.URGENT].duration_s == pytest.approx(0.25, abs=0.02)
    assert "tones: 1 of 3 yours" in pack.describe()


def test_bad_and_long_files_are_problems_not_crashes(tmp_path):
    (tmp_path / voice_file(Condition.PHONE_USE)).write_bytes(b"not a wav at all")
    fake_voice(tmp_path, Condition.NO_SEATBELT, 3.0)
    write_wav(tmp_path / tone_file(Severity.WARNING), Sound(np.zeros(100, dtype=np.float32)))
    pack = SoundPack.load(tmp_path)
    text = " | ".join(pack.problems)
    assert "voice_phone_use.wav cannot be read" in text
    assert "voice_no_seatbelt.wav is 3.0 s long" in text
    assert "tone_warning.wav is silent" in text
    assert pack.clip(Condition.PHONE_USE, Severity.WARNING).parts == "tone (no voice file)"
    assert Severity.WARNING not in pack.custom_tones


def test_the_lead_in_puts_silence_in_front(tmp_path):
    pack = SoundPack.load(tmp_path, lead_in_s=0.5)
    clip = pack.clip(Condition.DISTRACTED, Severity.WARNING)
    assert np.all(clip.sound.samples[: round(0.5 * RATE)] == 0)
    assert clip.duration_s == pytest.approx(0.5 + built_in_tone(Severity.WARNING).duration_s)
    assert "lead-in 0.5 s" in pack.describe()
    with pytest.raises(ValueError):
        SoundPack.load(tmp_path, lead_in_s=-1)


def test_every_condition_has_a_short_phrase_starting_with_its_name():
    assert set(PHRASES) == set(Condition)
    assert all(len(text.split()) <= 6 for text in PHRASES.values())
    assert PHRASES[Condition.PHONE_USE].startswith("Phone use.")
