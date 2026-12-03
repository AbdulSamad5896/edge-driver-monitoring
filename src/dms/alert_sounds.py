"""What each alert sounds like: a tone that says HOW SERIOUS, a voice that says WHAT (Stage 7).

Every alert of the event engine (Stage 5) has a severity and a condition. Its sound is
built from two parts:

    tone  - one per severity: warning, urgent, critical. The driver knows how serious it is
            within half a second, before a single word is spoken.
    voice - one per condition: "Phone use. Put the phone down." The driver knows WHAT.

    WARNING  PHONE_USE   = [beep beep]............[voice: "Phone use. Put the phone down."]
    URGENT   MICROSLEEP  = [beep beep beep].......[voice: "Microsleep. Stay awake."]
    CRITICAL SLEEP       = [beepbeepbeep beepbeep][voice: "Wake up! Wake up!"]
                           |<- severity ->|        |<- condition ->|

The built-in tones follow the pattern of IEC 60601-1-8 (the standard for alarms in
medical equipment, the best-studied alarm sounds there are): more pulses and faster for
higher priority - low 1 or 2, medium 3, high a burst of 3 + 2 - each pulse a fundamental
between 150 and 1000 Hz plus four harmonics, and each level 3 to 6 dB louder than the
one below.

Your own files replace any part. They live in one folder (sounds/ by default):

    tone_warning.wav  tone_urgent.wav  tone_critical.wav       optional: your own tones
    voice_phone_use.wav  voice_microsleep.wav  ...             one per condition

A missing tone uses the built-in one; a missing voice means tone only. Nothing is ever
silent because of a missing file - and the report says what is missing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from dms.driver_state import Condition
from dms.event_rules import Severity
from dms.wav_audio import Sound, WavError, concat, pulse, read_wav, silence, trimmed, with_peak

DEFAULT_FOLDER = Path("sounds")
GAP_S = 0.15  # between the tone and the voice
MAX_VOICE_S = 2.5  # longer voices delay the next alert; the check tools warn about them
HARMONICS = (1.0, 0.5, 0.35, 0.25, 0.2)  # fundamental + 4 harmonics, all within 15 dB

# What each condition's voice says: the alert's NAME first, then what to do. Short on
# purpose - the engine may alert again 2 s later (SLEEP), and a sentence that has not
# finished by then delays the next one. YAWNING is INFO: recorded, never spoken.
PHRASES: dict[Condition, str] = {
    Condition.SLEEP: "Wake up! Wake up!",
    Condition.MICROSLEEP: "Microsleep. Stay awake.",
    Condition.DROWSY: "Drowsiness. Take a break.",
    Condition.DISTRACTED: "Distraction. Eyes on the road.",
    Condition.ATTENTION_SHARING: "Attention. Look at the road.",
    Condition.FACE_LOST: "Driver camera cannot see you.",
    Condition.PHONE_USE: "Phone use. Put the phone down.",
    Condition.SMOKING: "Smoking. Please do not smoke.",
    Condition.NO_SEATBELT: "Seatbelt. Please buckle up.",
    Condition.YAWNING: "Yawning.",
}

# Loudness per severity, as the peak (1.0 = the loudest a file can be). Each step is
# 3 dB: 10 ** (-3 / 20) = 0.71. The speaker's own volume scales all of them together.
PEAKS: dict[Severity, float] = {
    Severity.WARNING: 0.50,  # -6 dB
    Severity.URGENT: 0.71,  # -3 dB
    Severity.CRITICAL: 1.00,  # 0 dB: full scale
}


class AlertStyle(StrEnum):
    """--alert-sound: what an alert is made of."""

    TONE_AND_VOICE = "tone+voice"  # the default: how serious, then what
    TONE = "tone"  # tones only: no words (a driver who does not want a voice)
    VOICE = "voice"  # words only (falls back to the tone if the voice file is missing)


def tone_file(severity: Severity) -> str:
    return f"tone_{severity.name.lower()}.wav"


def voice_file(condition: Condition) -> str:
    return f"voice_{condition.value.lower()}.wav"


def built_in_tone(severity: Severity) -> Sound:
    """The three built-in tones: (pitch, beep length, pause after it) for each pulse."""
    if severity == Severity.WARNING:  # low priority: 2 slow pulses, C5
        pattern = [(523.0, 0.16, 0.12), (523.0, 0.16, 0.0)]
    elif severity == Severity.URGENT:  # medium priority: 3 pulses, E5
        pattern = [(659.0, 0.13, 0.08)] * 2 + [(659.0, 0.13, 0.0)]
    elif severity == Severity.CRITICAL:  # high priority: 3 + 2 fast pulses, A5
        fast = (880.0, 0.09, 0.05)
        pattern = [fast, fast, (880.0, 0.09, 0.20), fast, (880.0, 0.09, 0.0)]
    else:
        raise ValueError("INFO events are never heard: they have no tone")
    parts = []
    for frequency, beep_s, pause_s in pattern:
        parts += [pulse(frequency, beep_s, HARMONICS), silence(pause_s)]
    return concat(*parts)


@dataclass(frozen=True)
class Clip:
    """One alert's sound, ready to play: built once at start, played many times."""

    name: str  # e.g. "warning_phone_use": unique, safe as a file name
    sound: Sound
    severity: Severity
    condition: Condition
    parts: str  # what it is made of, in words: "tone + voice", "tone (no voice file)"

    @property
    def duration_s(self) -> float:
        return self.sound.duration_s


@dataclass
class SoundPack:
    """All tones and voices, and every alert's Clip built from them."""

    folder: Path
    style: AlertStyle
    lead_in_s: float
    tones: dict[Severity, Sound] = field(default_factory=dict)
    custom_tones: set[Severity] = field(default_factory=set)  # the ones from your files
    voices: dict[Condition, Sound] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)  # in words, for the report
    clips: dict[tuple[Condition, Severity], Clip] = field(default_factory=dict)

    @classmethod
    def load(
        cls,
        folder: Path = DEFAULT_FOLDER,
        style: AlertStyle = AlertStyle.TONE_AND_VOICE,
        lead_in_s: float = 0.0,
    ) -> SoundPack:
        """Read what is in the folder, fill the gaps with built-in tones, build every clip.

        A file that cannot be read is a problem in the list, never a crash: the DMS must
        still warn the driver with the built-in tone.
        """
        if lead_in_s < 0:
            raise ValueError("lead_in_s must be 0 or more")
        pack = cls(Path(folder), AlertStyle(style), lead_in_s)
        for severity in PEAKS:
            sound = pack._read(tone_file(severity))
            if sound is not None:
                pack.custom_tones.add(severity)
            pack.tones[severity] = sound if sound is not None else built_in_tone(severity)
        for condition in Condition:
            sound = pack._read(voice_file(condition))
            if sound is None:
                continue
            pack.voices[condition] = sound
            if sound.duration_s > MAX_VOICE_S:
                pack.problems.append(
                    f"{voice_file(condition)} is {sound.duration_s:.1f} s long - keep "
                    f"voices under {MAX_VOICE_S:g} s, or they delay the next alert"
                )
        for condition in Condition:
            for severity in PEAKS:
                pack.clips[(condition, severity)] = pack._build(condition, severity)
        return pack

    def _read(self, name: str) -> Sound | None:
        path = self.folder / name
        if not path.is_file():
            return None
        try:
            sound = trimmed(read_wav(path))
        except (OSError, WavError) as error:
            self.problems.append(f"{name} cannot be read ({error}) - using the built-in sound")
            return None
        if sound.duration_s == 0:
            self.problems.append(f"{name} is silent - using the built-in sound")
            return None
        return sound

    def _build(self, condition: Condition, severity: Severity) -> Clip:
        """tone [+ gap + voice], at the severity's loudness, after the lead-in silence."""
        peak = PEAKS[severity]
        tone = with_peak(self.tones[severity], peak)
        voice = self.voices.get(condition)
        voice = with_peak(voice, peak) if voice is not None else None
        if self.style == AlertStyle.TONE or voice is None:
            sound, parts = tone, "tone"
            if voice is None and self.style != AlertStyle.TONE:
                parts = "tone (no voice file)"
        elif self.style == AlertStyle.VOICE:
            sound, parts = voice, "voice"
        else:
            sound, parts = concat(tone, silence(GAP_S), voice), "tone + voice"
        if self.lead_in_s > 0:
            sound = concat(silence(self.lead_in_s), sound)
        name = f"{severity.name.lower()}_{condition.value.lower()}"
        return Clip(name, sound, severity, condition, parts)

    def clip(self, condition: Condition, severity: Severity) -> Clip | None:
        """The clip for one alert; None for INFO (never heard)."""
        return self.clips.get((condition, severity))

    @property
    def missing_voices(self) -> list[Condition]:
        """Conditions that can make a sound but have no voice file (YAWNING never sounds)."""
        return [c for c in Condition if c not in self.voices and c != Condition.YAWNING]

    def describe(self) -> str:
        """One line for the report."""
        tones = (
            "tones built in"
            if not self.custom_tones
            else f"tones: {len(self.custom_tones)} of 3 yours, the rest built in"
        )
        spoken = len([c for c in self.voices if c != Condition.YAWNING])
        line = f"{self.folder}/: {tones}, voices {spoken} of {len(Condition) - 1}"
        line += f", {self.style}"
        if self.lead_in_s > 0:
            line += f", lead-in {self.lead_in_s:g} s"
        return line
