"""Sounds as numbers: read, make, join and write WAV files (Stage 7).

A sound, inside a computer, is a long list of numbers: the position of the speaker cone,
measured RATE times a second. We keep every sound as a numpy array of floats from -1.0
to +1.0 (full scale), one channel (mono), at one sample rate:

    samples   0.00  0.31  0.59  0.81  0.95  1.00  0.95  0.81 ...     (a sine wave, 22050/s)
    time      0     45 us 91 us ...

With every sound in the SAME shape, joining two sounds is just joining two arrays, and
making a sound louder is a multiplication.

A WAV file is that list of numbers with a small header in front. Its layout ("RIFF"):

    "RIFF" <size> "WAVE"                         the file says what it is
      "fmt " <16+ bytes>  format, channels, rate, bits per sample
      ... other chunks we skip (Apple writes "FLLR", some editors write "LIST") ...
      "data" <size>  the samples: 16-bit numbers, little-endian, channels interleaved

Your own recordings may be stereo, 24-bit, 32-bit float or 44100 Hz; read_wav() turns
every one of them into our one shape. Python's own `wave` module cannot read float files,
nor (before Python 3.12) the "extensible" header macOS writes - so we read the chunks
ourselves with `struct`. Only numpy and the standard library are used.
"""

from __future__ import annotations

import io
import struct
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dms.safe_files import write_bytes_safely

RATE = 22050  # samples per second: plenty for beeps and speech (telephones use 8000)
FADE_S = 0.008  # 8 ms fade in and out of every tone: a sudden start or stop clicks

FORMAT_PCM = 1  # whole numbers (8, 16, 24 or 32 bits)
FORMAT_FLOAT = 3  # floating-point numbers (32 or 64 bits)
FORMAT_EXTENSIBLE = 0xFFFE  # "see the sub-format below" - what macOS often writes


class WavError(Exception):
    """A file that is not a WAV file we can read, with the reason in words."""


@dataclass(frozen=True)
class Sound:
    """Mono samples from -1.0 to 1.0 at RATE samples per second. Do not change: make new."""

    samples: np.ndarray

    @property
    def duration_s(self) -> float:
        return len(self.samples) / RATE

    @property
    def peak(self) -> float:
        """The largest distance from silence: 1.0 = full scale (the loudest a file can be)."""
        return float(np.max(np.abs(self.samples))) if len(self.samples) else 0.0


# ---------------------------------------------------------------------------------------
# Making and changing sounds
# ---------------------------------------------------------------------------------------


def silence(seconds: float) -> Sound:
    return Sound(np.zeros(max(0, round(seconds * RATE)), dtype=np.float32))


def pulse(frequency_hz: float, seconds: float, harmonics: tuple[float, ...] = (1.0,)) -> Sound:
    """One beep: a tone of `frequency_hz` with its harmonics, faded in and out.

    harmonics[0] is the strength of the frequency itself, harmonics[1] of twice the
    frequency, and so on. A pure sine (1.0,) sounds thin and is easily masked by engine
    noise; harmonics make a beep easy to hear and to locate (IEC 60601-1-8 asks alarm
    tones for at least four).
    """
    t = np.arange(round(seconds * RATE)) / RATE
    wave_ = sum(
        strength * np.sin(2 * np.pi * frequency_hz * (n + 1) * t)
        for n, strength in enumerate(harmonics)
    )
    return Sound(_faded(np.asarray(wave_, dtype=np.float32) / sum(harmonics)))


def _faded(samples: np.ndarray) -> np.ndarray:
    """Ramp the first and last FADE_S seconds from and to zero (no clicks)."""
    n = min(round(FADE_S * RATE), len(samples) // 2)
    if n == 0:
        return samples
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    out = samples.copy()
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def concat(*sounds: Sound) -> Sound:
    """One sound after the other."""
    parts = [s.samples for s in sounds]
    if not parts:
        return silence(0)
    return Sound(np.concatenate(parts).astype(np.float32))


def with_peak(sound: Sound, peak: float) -> Sound:
    """The same sound, made louder or quieter so its peak is exactly `peak` (0 to 1)."""
    if sound.peak == 0:
        return sound
    return Sound((sound.samples * (peak / sound.peak)).astype(np.float32))


def trimmed(sound: Sound, threshold: float = 0.01) -> Sound:
    """Without the silence at the start and the end (recordings usually have some)."""
    loud = np.flatnonzero(np.abs(sound.samples) >= threshold * max(sound.peak, 1e-9))
    if len(loud) == 0:
        return silence(0)
    return Sound(sound.samples[loud[0] : loud[-1] + 1])


def resampled(samples: np.ndarray, rate: int) -> np.ndarray:
    """The same sound at RATE samples per second, by straight lines between the samples.

    Linear interpolation is not studio quality, but for speech and beeps going down to
    22050 Hz it is inaudible - and it needs nothing but numpy.
    """
    if rate == RATE or len(samples) == 0:
        return samples.astype(np.float32)
    duration = len(samples) / rate
    new_times = np.arange(round(duration * RATE)) / RATE
    old_times = np.arange(len(samples)) / rate
    return np.interp(new_times, old_times, samples).astype(np.float32)


# ---------------------------------------------------------------------------------------
# WAV files
# ---------------------------------------------------------------------------------------


def read_wav(path: Path) -> Sound:
    """Read any common WAV file into our shape: mono, RATE, floats from -1 to 1."""
    data = Path(path).read_bytes()
    if len(data) < 12 or data[0:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise WavError(f"{path} is not a WAV file (no RIFF/WAVE header)")
    fmt, pcm = _chunks(data, path)
    if len(fmt) < 16:
        raise WavError(f"{path}: the format chunk is too short")
    tag, channels, rate, _bytes_per_s, _block, bits = struct.unpack_from("<HHIIHH", fmt)
    if tag == FORMAT_EXTENSIBLE and len(fmt) >= 26:
        tag = struct.unpack_from("<H", fmt, 24)[0]  # the first 2 bytes of the sub-format
    if channels < 1 or rate < 1000:
        raise WavError(f"{path}: {channels} channels at {rate} Hz is not a usable sound")
    samples = _decode(pcm, tag, bits, path)
    frames = len(samples) // channels
    mono = samples[: frames * channels].reshape(frames, channels).mean(axis=1)
    return Sound(resampled(mono, rate))


def _chunks(data: bytes, path: Path) -> tuple[bytes, bytes]:
    """Walk the chunks after the header; return the bodies of "fmt " and "data"."""
    fmt = pcm = None
    position = 12
    while position + 8 <= len(data):
        chunk_id = data[position : position + 4]
        size = struct.unpack_from("<I", data, position + 4)[0]
        body = data[position + 8 : position + 8 + size]  # shorter if the file is cut off
        if chunk_id == b"fmt ":
            fmt = body
        elif chunk_id == b"data":
            pcm = body
        position += 8 + size + (size & 1)  # chunks start on even positions: a pad byte
    if fmt is None or pcm is None:
        raise WavError(f"{path}: no {'fmt' if fmt is None else 'data'} chunk")
    return fmt, pcm


def _decode(pcm: bytes, tag: int, bits: int, path: Path) -> np.ndarray:
    """Bytes to floats from -1 to 1, for the sample formats WAV files use."""
    if tag == FORMAT_PCM and bits == 8:  # 8-bit is the odd one: 0 to 255, silence = 128
        return (np.frombuffer(pcm, dtype=np.uint8).astype(np.float32) - 128) / 128
    if tag == FORMAT_PCM and bits == 16:
        return np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float32) / 32768
    if tag == FORMAT_PCM and bits == 24:  # 3 bytes each: build 32-bit numbers ourselves
        raw = np.frombuffer(pcm[: len(pcm) // 3 * 3], dtype=np.uint8).reshape(-1, 3)
        value = raw[:, 0].astype(np.int32) | (raw[:, 1].astype(np.int32) << 8)
        value |= raw[:, 2].astype(np.int32) << 16
        value = np.where(value >= 1 << 23, value - (1 << 24), value)  # the sign bit
        return value.astype(np.float32) / (1 << 23)
    if tag == FORMAT_PCM and bits == 32:
        return np.frombuffer(pcm[: len(pcm) // 4 * 4], dtype="<i4").astype(np.float32) / 2**31
    if tag == FORMAT_FLOAT and bits == 32:
        return np.frombuffer(pcm[: len(pcm) // 4 * 4], dtype="<f4").astype(np.float32)
    if tag == FORMAT_FLOAT and bits == 64:
        return np.frombuffer(pcm[: len(pcm) // 8 * 8], dtype="<f8").astype(np.float32)
    raise WavError(
        f"{path}: format {tag} with {bits} bits is not supported - save it as "
        "16-bit PCM WAV (Part 7 shows how)"
    )


def write_wav(path: Path, sound: Sound) -> Path:
    """Save as a plain 16-bit mono WAV file, the format every player understands."""
    clipped = np.clip(sound.samples, -1.0, 1.0)
    pcm = np.round(clipped * 32767).astype("<i2").tobytes()
    memory = io.BytesIO()  # build the file in memory, then write it power-cut safe
    with wave.open(memory, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)  # bytes per sample: 16 bits
        f.setframerate(RATE)
        f.writeframes(pcm)
    return write_bytes_safely(Path(path), memory.getvalue())
