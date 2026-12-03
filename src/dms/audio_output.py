"""Where the sound comes out: the speaker, or a pretend one (Stage 7).

Like FrameSource (Stage 1) and SpeedSource (Stage 6), every output has one small shape -
start(), play(clip) -> Playback, stop(), describe() - and the rest of the program never
needs to know which one it has:

    CommandOutput("paplay")   plays through Raspberry Pi OS's sound server (PipeWire), to
                              whatever is its output: a USB speaker, the car's Bluetooth
    CommandOutput("pw-play")  the same server, through PipeWire's own command
    CommandOutput("aplay")    ALSA directly (Advanced Linux Sound Architecture)
    SilentOutput()            a pretend speaker: each sound "plays" for exactly its length,
                              in silence - for tests, and for your desk without a speaker

Why run a separate program (paplay) for every sound, instead of a Python audio library?
    - nothing to install: paplay, pw-play and aplay come with Raspberry Pi OS
    - a sound can be stopped at once: end the program (terminate) - that is how a critical
      alarm cuts off a warning that is still playing
    - if the sound system hangs or crashes, only that small program does - never the DMS

play() starts the sound and returns AT ONCE with a Playback: ask it done(), or cancel()
it. Waiting is the alert player's job (alert_player.py), in its own thread.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

from dms.alert_sounds import Clip
from dms.wav_audio import write_wav

# The players we know, best first: paplay is what Raspberry Pi's own audio guide uses.
PLAYERS = ("paplay", "pw-play", "aplay")
# Where each one comes from, for the error message when it is missing.
PACKAGES = {"paplay": "pulseaudio-utils", "pw-play": "pipewire-bin", "aplay": "alsa-utils"}
STOP_WAIT_S = 0.5  # after terminate(), how long a player gets to end before kill()


class AudioError(Exception):
    """No way to play sound: the player program is missing, or will not start."""


class Playback(ABC):
    """One sound that is playing (or has finished)."""

    @abstractmethod
    def done(self) -> bool:
        """True once the sound has finished or was cancelled. Never waits."""

    @abstractmethod
    def cancel(self) -> None:
        """Stop the sound now. Safe to call more than once, and after it has finished."""

    def error(self) -> str | None:
        """Why it failed, in words - or None if it played (or was cancelled)."""
        return None


class AudioOutput(ABC):
    """The common shape of every output."""

    def start(self) -> None:  # noqa: B027 - most outputs have nothing to start
        """Get ready; raise AudioError if this output cannot work at all."""

    def stop(self) -> None:  # noqa: B027
        """Release what start() took. Safe to call more than once."""

    def __enter__(self) -> AudioOutput:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.stop()

    @abstractmethod
    def play(self, clip: Clip) -> Playback:
        """Start playing the clip and return at once."""

    @abstractmethod
    def describe(self) -> str:
        """One line for the report."""


# ---------------------------------------------------------------------------------------
# The real speaker: a player program
# ---------------------------------------------------------------------------------------


def find_player(which: Callable[[str], str | None] = shutil.which) -> str | None:
    """The first of PLAYERS installed on this computer, or None."""
    return next((name for name in PLAYERS if which(name)), None)


def player_command(player: str, path: Path, device: str | None = None) -> list[str]:
    """The command line that plays one file. Each player names the output differently."""
    if player == "paplay":
        return ["paplay"] + ([f"--device={device}"] if device else []) + [str(path)]
    if player == "pw-play":
        return ["pw-play"] + (["--target", device] if device else []) + [str(path)]
    if player == "aplay":
        return ["aplay", "-q"] + (["-D", device] if device else []) + [str(path)]
    raise ValueError(f"unknown player {player!r} - use one of {', '.join(PLAYERS)}")


class CommandPlayback(Playback):
    """One running player program."""

    def __init__(self, process: subprocess.Popen) -> None:
        self._process = process
        self._cancelled = False

    def done(self) -> bool:
        return self._process.poll() is not None  # poll(): the exit code, or None if running

    def cancel(self) -> None:
        if self.done():
            return
        self._cancelled = True
        self._process.terminate()  # ask it to end (the signal SIGTERM)...
        try:
            self._process.wait(STOP_WAIT_S)
        except subprocess.TimeoutExpired:
            self._process.kill()  # ... and if it does not, end it (SIGKILL)
            self._process.wait()

    def error(self) -> str | None:
        code = self._process.poll()
        if code is None or code == 0 or self._cancelled:
            return None
        text = (
            self._process.stderr.read().decode(errors="replace").strip()
            if (self._process.stderr)
            else ""
        )
        return f"exit code {code}" + (f": {text.splitlines()[-1]}" if text else "")


class CommandOutput(AudioOutput):
    """Plays each clip by running a player program (paplay, pw-play or aplay) on its file.

    Each clip is written to a WAV file once, the first time it plays, in a temporary
    folder that stop() deletes. `program` replaces the player's path (the tests use a
    pretend player); `device` picks an output instead of the default one.
    """

    def __init__(
        self, player: str = "paplay", device: str | None = None, program: str | None = None
    ) -> None:
        player_command(player, Path("x.wav"))  # refuses an unknown player at once
        self.player = player
        self.device = device
        self.program = program
        self._folder: tempfile.TemporaryDirectory | None = None
        self._files: dict[str, Path] = {}

    def start(self) -> None:
        if self._folder is not None:
            return
        found = self.program or shutil.which(self.player)
        if not found:
            raise AudioError(
                f"{self.player} is not installed - sudo apt install {PACKAGES[self.player]}, "
                "or choose another player with --audio"
            )
        self.program = found
        self._folder = tempfile.TemporaryDirectory(prefix="dms-sounds-")

    def stop(self) -> None:
        if self._folder is not None:
            self._folder.cleanup()
            self._folder = None
            self._files.clear()

    def file_for(self, clip: Clip) -> Path:
        """The clip's WAV file, written the first time it is needed."""
        if self._folder is None:
            raise AudioError("the audio output is not started")
        if clip.name not in self._files:
            self._files[clip.name] = write_wav(
                Path(self._folder.name) / f"{clip.name}.wav", clip.sound
            )
        return self._files[clip.name]

    def play(self, clip: Clip) -> Playback:
        command = player_command(self.player, self.file_for(clip), self.device)
        command[0] = str(self.program)
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,  # kept, so error() can say WHY it failed
            )
        except OSError as error:
            raise AudioError(f"{self.player} would not start: {error}") from error
        return CommandPlayback(process)

    def describe(self) -> str:
        return f"{self.player}, {'output ' + self.device if self.device else 'default output'}"


# ---------------------------------------------------------------------------------------
# The pretend speaker
# ---------------------------------------------------------------------------------------


class SilentPlayback(Playback):
    def __init__(self, end_t: float, clock: Callable[[], float]) -> None:
        self._end_t = end_t
        self._clock = clock
        self._cancelled = False

    def done(self) -> bool:
        return self._cancelled or self._clock() >= self._end_t

    def cancel(self) -> None:
        self._cancelled = True


class SilentOutput(AudioOutput):
    """A speaker that makes no sound: each clip lasts exactly its duration, on `clock`.

    Everything else - the thread, the queue, cutting short, the soundtrack - works exactly
    as with a real speaker. That is how Stage 7 runs at your desk, and in the tests.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self.played: list[str] = []  # the clip names, in order (for tests)

    def play(self, clip: Clip) -> Playback:
        self.played.append(clip.name)
        return SilentPlayback(self._clock() + clip.duration_s, self._clock)

    def describe(self) -> str:
        return "silent (pretend speaker, real timing)"


# ---------------------------------------------------------------------------------------
# What outputs this computer has
# ---------------------------------------------------------------------------------------


Runner = Callable[..., subprocess.CompletedProcess]


def _pactl(arguments: list[str], run: Runner, which: Callable[[str], str | None]) -> list[str]:
    """The lines pactl prints for these arguments - [] if pactl is missing or fails."""
    if not which("pactl"):
        return []
    try:
        result = run(["pactl", *arguments], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return []
    if result.returncode != 0:
        return []
    return [line for line in result.stdout.splitlines() if line.strip()]


def list_sinks(run: Runner = subprocess.run, which=shutil.which) -> list[str]:
    """The sound server's outputs ("sinks"), one line each - [] if pactl is not there.

    `pactl list sinks short` prints: number, name, driver, sample format, state. A USB
    speaker is named alsa_output.usb-..., the car over Bluetooth bluez_output.<address>...
    """
    return _pactl(["list", "sinks", "short"], run, which)


def default_sink(run: Runner = subprocess.run, which=shutil.which) -> str | None:
    """The name of the output sounds go to when no device is given, or None if unknown."""
    lines = _pactl(["get-default-sink"], run, which)
    return lines[0].strip() if lines else None
