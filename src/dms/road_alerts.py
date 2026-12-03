"""The sound of a road event: ROLLING_STOP (0.9.9 part 3), FOLLOWING_DISTANCE (part 4) and
LANE_DEPARTURE (part 5, only with --lane-alerts sound).

    tone (the WARNING tone, 2 slow beeps) + voice
        ROLLING_STOP         "Stop sign. Come to a full stop."
        FOLLOWING_DISTANCE   "Too close. Keep your distance."
        LANE_DEPARTURE       "Lane departure. Stay in your lane."

The voice comes from, in this order:
    1. sounds/voice_rolling_stop.wav,  your own recording, if you put one there
       sounds/voice_following_distance.wav, sounds/voice_lane_departure.wav
    2. the TTS voice of the greeting   Piper (or espeak-ng), made once when the drive starts,
                                       in a background thread - nothing waits for it
    3. none                            the tone alone (no TTS installed, or --voice none)

It is played as a spoken message (player.say, like the greeting), not as a driver alert:
any driver alert that is playing or waiting goes first and cuts it short, so this sound
can never delay or hide a driver alarm.
"""

from __future__ import annotations

from pathlib import Path

from dms.alert_sounds import DEFAULT_FOLDER, built_in_tone
from dms.event_rules import Severity
from dms.voice import PEAK, Message, Speaker
from dms.wav_audio import Sound, WavError, concat, read_wav, silence, trimmed, with_peak

ROLLING_STOP = "ROLLING_STOP"
FOLLOWING_DISTANCE = "FOLLOWING_DISTANCE"
LANE_DEPARTURE = "LANE_DEPARTURE"
STOP_PHRASE = "Stop sign. Come to a full stop."
FOLLOW_PHRASE = "Too close. Keep your distance."
LANE_PHRASE = "Lane departure. Stay in your lane."
PHRASES = {
    ROLLING_STOP: STOP_PHRASE,
    FOLLOWING_DISTANCE: FOLLOW_PHRASE,
    LANE_DEPARTURE: LANE_PHRASE,  # 0.9.9 part 5: only with --lane-alerts sound
}
FILES = {kind: f"voice_{kind.lower()}.wav" for kind in PHRASES}
STOP_FILE = FILES[ROLLING_STOP]
SOUNDED = frozenset(PHRASES)  # road events that CAN sound (when their severity is warning)
GAP_S = 0.15  # between the tone and the words


class RoadAlertSound:
    def __init__(self, engine: str, folder: Path = DEFAULT_FOLDER) -> None:
        self.tone = built_in_tone(Severity.WARNING)
        self.voices: dict[str, Sound] = {}
        self.sources: dict[str, str] = {kind: "tone only" for kind in PHRASES}
        self._speaker: Speaker | None = None
        self._waiting: dict[str, str] = {}  # phrase -> kind, being made
        for kind, name in FILES.items():
            own = folder / name
            if own.is_file():
                try:
                    self.voices[kind] = with_peak(trimmed(read_wav(own)), PEAK)
                    self.sources[kind] = f"{own} (your recording)"
                except WavError as error:
                    self.sources[kind] = f"tone only - {own} could not be read: {error}"
        missing = [kind for kind in PHRASES if kind not in self.voices]
        if missing and engine != "none":
            self._speaker = Speaker(engine)
            for kind in missing:
                self._speaker.say(PHRASES[kind])
                self._waiting[PHRASES[kind]] = kind
                self.sources[kind] = f"{engine} voice (being made)"

    @property
    def voice(self) -> Sound | None:
        """The stop sign's voice (the 0.9.9 part 3 name)."""
        self._collect()
        return self.voices.get(ROLLING_STOP)

    def _collect(self) -> None:
        if self._speaker is None:
            return
        for item in self._speaker.ready():
            if isinstance(item, Message):
                kind = self._waiting.pop(item.text, None)
                if kind is not None:
                    self.voices[kind] = item.sound
                    self.sources[kind] = f"{self._speaker.engine} voice"
            else:  # the engine failed: every phrase still waiting stays the tone alone
                for kind in self._waiting.values():
                    self.sources[kind] = f"tone only - {item}"
                self._waiting.clear()
        if not self._waiting:
            self._speaker = None

    def describe(self, kind: str = ROLLING_STOP) -> str:
        self._collect()
        if kind in self.voices:
            return f'tone + "{PHRASES[kind]}" ({self.sources[kind]})'
        return f"tone ({self.sources[kind]})"

    def message(self, kind: str = ROLLING_STOP) -> Message:
        """The sound to play now (the voice if it is ready, else the tone alone)."""
        self._collect()
        voice = self.voices.get(kind)
        sound = self.tone if voice is None else concat(self.tone, silence(GAP_S), voice)
        return Message(f"road_{kind.lower()}", sound, PHRASES[kind])
