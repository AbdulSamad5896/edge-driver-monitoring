"""Speaking any sentence (0.9.0): text in, a Sound out - for the greeting and enrolment.

The alert voices are fixed sentences made once (make_sounds.py). A greeting is different:
it holds your name and a number ("3 safe drives in a row"), so it is made on the Pi when
it is needed, by a text-to-speech (TTS) program:

    piper     - a neural voice, natural-sounding, offline, fast enough on a Pi 5
                (pip install piper-tts; a voice file in models/voices/, ~60 MB)
    espeak-ng - a robotic voice, tiny, always works (sudo apt install espeak-ng)

--voice auto picks Piper when it and a voice file are installed, else espeak-ng, else
none (the greeting is then only printed). Both run as a SEPARATE PROGRAM (subprocess):
the DMS never imports them, so a crash or a hang in the TTS cannot touch the camera loop.

Making a sentence takes about a second, so Speaker.say() works in a background thread
and hands the finished Sound back through a queue - the camera loop never waits.
"""

from __future__ import annotations

import importlib.util
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

from dms.wav_audio import Sound, WavError, read_wav, trimmed, with_peak

VOICES_FOLDER = Path("models/voices")
PIPER_VOICE = "en_US-lessac-medium"  # the voice file scripts/get_voice.sh downloads
TIMEOUT_S = 30.0  # a sentence that is not ready by then is not said
PEAK = 0.6  # a little louder than a WARNING tone (0.5): clear, never startling
ENGINES = ("auto", "piper", "espeak", "none")


class VoiceError(RuntimeError):
    """The TTS program failed. The message says why."""


@dataclass(frozen=True)
class Message:
    """A spoken sentence, ready to play. Shaped like an alert Clip for the audio output:
    name (a file name) + sound + duration_s."""

    name: str
    sound: Sound
    text: str

    @property
    def duration_s(self) -> float:
        return self.sound.duration_s


def piper_voice(folder: Path = VOICES_FOLDER) -> Path | None:
    """The first Piper voice file (.onnx with its .onnx.json) in the folder, or None."""
    if not folder.is_dir():
        return None
    for path in sorted(folder.glob("*.onnx")):
        if path.with_name(path.name + ".json").is_file():
            return path
    return None


def choose_engine(wanted: str = "auto", folder: Path = VOICES_FOLDER) -> tuple[str, str]:
    """(engine, why) - which TTS to use, in words for the start line."""
    has_piper = importlib.util.find_spec("piper") is not None and piper_voice(folder) is not None
    has_espeak = shutil.which("espeak-ng") is not None
    if wanted == "none":
        return "none", "off (--voice none)"
    if wanted == "piper" or (wanted == "auto" and has_piper):
        if has_piper:
            return "piper", f"Piper, {piper_voice(folder).name}"  # type: ignore[union-attr]
        return "none", "Piper wanted but not installed (scripts/get_voice.sh)"
    if wanted == "espeak" or wanted == "auto":
        if has_espeak:
            why = "espeak-ng (robotic)" + ("" if wanted == "espeak" else " - Piper not installed")
            return "espeak", why
        return "none", "no TTS installed (scripts/get_voice.sh, or sudo apt install espeak-ng)"
    raise ValueError(f"unknown voice engine {wanted!r}")


def lowest_priority() -> list[str]:
    """0.9.1: "nice -n 19" in front of the TTS - the lowest CPU priority, like the clip
    encoder. Drive 28: Piper at normal priority took the CPU from the camera loop while it
    made the greeting (18 frames dropped in 2 s at the start, drives 25-27: 0-4)."""
    return ["nice", "-n", "19"] if shutil.which("nice") else []


def command_for(engine: str, text: str, out: Path, folder: Path = VOICES_FOLDER) -> list[str]:
    """The command line that writes the sentence to a WAV file."""
    if engine == "piper":
        voice = piper_voice(folder)
        if voice is None:
            raise VoiceError("no Piper voice in models/voices/")
        piper = [sys.executable, "-m", "piper", "-m", str(voice), "-f", str(out), "--", text]
        return lowest_priority() + piper
    if engine == "espeak":
        espeak = ["espeak-ng", "-v", "en-us", "-s", "155", "-w", str(out), text]
        return lowest_priority() + espeak
    raise VoiceError(f"engine {engine} cannot speak")


def synthesize(engine: str, text: str, folder: Path = VOICES_FOLDER) -> Sound:
    """Make the sentence (blocking: up to a few seconds). VoiceError if it fails."""
    with tempfile.TemporaryDirectory(prefix="dms-voice-") as tmp:
        out = Path(tmp) / "say.wav"
        try:
            done = subprocess.run(
                command_for(engine, text, out, folder),
                capture_output=True,
                timeout=TIMEOUT_S,
                stdin=subprocess.DEVNULL,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise VoiceError(f"{engine} did not run: {error}") from error
        if done.returncode != 0 or not out.is_file():
            last = done.stderr.decode(errors="replace").strip().splitlines()[-1:] or [""]
            raise VoiceError(f"{engine} failed (exit {done.returncode}) {last[0]}")
        try:
            sound = trimmed(read_wav(out))
        except WavError as error:
            raise VoiceError(f"{engine} wrote an unreadable file: {error}") from error
    if sound.duration_s == 0:
        raise VoiceError(f"{engine} made silence")
    return with_peak(sound, PEAK)


class Speaker:
    """Makes sentences in a background thread. say() returns at once; ready() hands back
    each finished Message (or an error line) - call it from the camera loop."""

    def __init__(self, engine: str, folder: Path = VOICES_FOLDER) -> None:
        self.engine = engine
        self.folder = folder
        self._done: queue.Queue[Message | str] = queue.Queue()
        self._threads: list[threading.Thread] = []
        self.count = 0

    def say(self, text: str) -> None:
        if self.engine == "none":
            return
        self.count += 1
        name = f"say_{self.count}"

        def work() -> None:
            try:
                self._done.put(Message(name, synthesize(self.engine, text, self.folder), text))
            except VoiceError as error:
                self._done.put(f"voice failed: {error}")

        thread = threading.Thread(target=work, name="dms-voice", daemon=True)
        self._threads.append(thread)
        thread.start()

    def ready(self) -> list[Message | str]:
        out: list[Message | str] = []
        while True:
            try:
                out.append(self._done.get_nowait())
            except queue.Empty:
                return out

    def wait(self, timeout_s: float = TIMEOUT_S) -> None:
        """Wait for the sentences being made (enrolment prompts are made before they play)."""
        for thread in self._threads:
            thread.join(timeout_s)
        self._threads = [t for t in self._threads if t.is_alive()]
