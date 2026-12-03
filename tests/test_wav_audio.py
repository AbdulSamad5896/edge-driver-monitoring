"""Tests for dms.wav_audio: reading every common WAV format, making and joining sounds."""

import struct

import numpy as np
import pytest

from dms.wav_audio import (
    RATE,
    Sound,
    WavError,
    concat,
    pulse,
    read_wav,
    resampled,
    silence,
    trimmed,
    with_peak,
    write_wav,
)


def wav_bytes(
    samples: bytes, channels=1, rate=RATE, bits=16, tag=1, extra_chunks=b"", extensible=False
):
    """A WAV file built by hand, so the tests control every byte of the header."""
    block = channels * bits // 8
    if extensible:
        sub = struct.pack("<H", tag) + b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
        fmt = (
            struct.pack(
                "<HHIIHHHHI", 0xFFFE, channels, rate, rate * block, block, bits, 22, bits, 0
            )
            + sub
        )
    else:
        fmt = struct.pack("<HHIIHH", tag, channels, rate, rate * block, block, bits)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + extra_chunks
    body += b"data" + struct.pack("<I", len(samples)) + samples
    return b"RIFF" + struct.pack("<I", len(body)) + body


def write(tmp_path, data, name="x.wav"):
    path = tmp_path / name
    path.write_bytes(data)
    return path


def test_write_then_read_gives_the_same_sound(tmp_path):
    sound = pulse(440, 0.5)
    back = read_wav(write_wav(tmp_path / "a.wav", sound))
    assert len(back.samples) == len(sound.samples)
    assert np.max(np.abs(back.samples - sound.samples)) < 1 / 16000  # 16-bit rounding only


def test_stereo_44100_becomes_mono_at_our_rate(tmp_path):
    t = np.arange(44100) / 44100  # 1 s
    left = (np.sin(2 * np.pi * 300 * t) * 16000).astype("<i2")
    right = np.zeros_like(left)
    frames = np.stack([left, right], axis=1).tobytes()
    sound = read_wav(write(tmp_path, wav_bytes(frames, channels=2, rate=44100)))
    assert sound.duration_s == pytest.approx(1.0, abs=0.001)
    assert sound.peak == pytest.approx(16000 / 32768 / 2, rel=0.02)  # mean of the two channels


def test_24_bit_8_bit_and_float_files(tmp_path):
    # 24-bit: -0.5 and +0.5 as 3-byte little-endian numbers
    half = 1 << 22
    pcm24 = (half).to_bytes(3, "little") + (-half & 0xFFFFFF).to_bytes(3, "little")
    s24 = read_wav(write(tmp_path, wav_bytes(pcm24, bits=24), "24.wav"))
    assert s24.samples.tolist() == pytest.approx([0.5, -0.5])
    s8 = read_wav(write(tmp_path, wav_bytes(bytes([128, 192, 64]), bits=8), "8.wav"))
    assert s8.samples.tolist() == pytest.approx([0.0, 0.5, -0.5])
    f32 = np.array([0.25, -0.75], dtype="<f4").tobytes()
    sf = read_wav(write(tmp_path, wav_bytes(f32, bits=32, tag=3), "f.wav"))
    assert sf.samples.tolist() == pytest.approx([0.25, -0.75])


def test_the_extensible_header_macos_writes(tmp_path):
    pcm = np.array([16384, -16384], dtype="<i2").tobytes()
    sound = read_wav(write(tmp_path, wav_bytes(pcm, extensible=True)))
    assert sound.samples.tolist() == pytest.approx([0.5, -0.5])


def test_other_chunks_and_odd_sizes_are_skipped(tmp_path):
    extra = b"LIST" + struct.pack("<I", 3) + b"abc" + b"\x00"  # odd size: one pad byte
    extra += b"FLLR" + struct.pack("<I", 4) + b"\x00" * 4  # what Apple writes
    pcm = np.array([8192], dtype="<i2").tobytes()
    sound = read_wav(write(tmp_path, wav_bytes(pcm, extra_chunks=extra)))
    assert sound.samples.tolist() == pytest.approx([0.25])


def test_files_that_are_not_wav_files(tmp_path):
    with pytest.raises(WavError, match="not a WAV file"):
        read_wav(write(tmp_path, b"ID3 this is an mp3"))
    adpcm = wav_bytes(b"\x00" * 8, bits=4, tag=2)  # compressed: not supported
    with pytest.raises(WavError, match="not supported"):
        read_wav(write(tmp_path, adpcm, "adpcm.wav"))
    no_data = b"RIFF" + struct.pack("<I", 4) + b"WAVE"
    with pytest.raises(WavError, match="no fmt chunk"):
        read_wav(write(tmp_path, no_data, "empty.wav"))


def test_a_pulse_has_its_pitch_and_fades_in_and_out():
    sound = pulse(500, 0.4, (1.0, 0.5))
    spectrum = np.abs(np.fft.rfft(sound.samples))
    frequencies = np.fft.rfftfreq(len(sound.samples), 1 / RATE)
    assert frequencies[np.argmax(spectrum)] == pytest.approx(500, abs=3)
    second = spectrum[np.argmin(np.abs(frequencies - 1000))]
    assert second > 0.3 * spectrum.max()  # the harmonic is there
    assert abs(sound.samples[0]) < 1e-6 and abs(sound.samples[-1]) < 0.01  # no click


def test_join_scale_trim_and_resample():
    beep = pulse(400, 0.2)
    joined = concat(silence(0.3), beep, silence(0.1))
    assert joined.duration_s == pytest.approx(0.6, abs=1 / RATE)
    assert with_peak(joined, 0.5).peak == pytest.approx(0.5)
    assert trimmed(joined).duration_s == pytest.approx(0.2, abs=0.02)
    assert trimmed(silence(1)).duration_s == 0
    assert with_peak(silence(1), 0.5).peak == 0  # silence stays silence
    assert len(resampled(np.ones(44100, dtype=np.float32), 44100)) == RATE
    assert concat().duration_s == 0


def test_write_clips_values_beyond_full_scale(tmp_path):
    loud = Sound(np.array([2.0, -2.0], dtype=np.float32))
    back = read_wav(write_wav(tmp_path / "loud.wav", loud))
    assert back.samples.tolist() == pytest.approx([32767 / 32768, -32767 / 32768])
