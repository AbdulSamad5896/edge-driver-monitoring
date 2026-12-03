"""Look after the sound pack: what is there, what is missing, and how to make the rest (Stage 7).

Run it on the Pi, inside the project folder, with the virtual environment active:

    python -m dms.make_sounds                          # what sounds/ has, what is missing
    python -m dms.make_sounds --mac-script recordings/make_voices.sh  # for your Mac
    python -m dms.make_sounds --preview recordings/sound_preview  # every alert as a WAV
    python -m dms.make_sounds --espeak                 # voices made on the Pi (robotic)

The Mac script makes every voice file with the Mac's built-in speech (the `say` command),
in the format the DMS reads. Your own recordings work just as well: save them as WAV
files with the names in the table, into sounds/.
--preview writes each alert exactly as the DMS will play it, so you can listen to all of
them on the Mac - no speaker on the Pi needed.
--espeak makes the voices on the Pi itself with espeak-ng (sudo apt install espeak-ng):
a robotic voice, but no Mac needed. It never replaces a file that is already there.
Exit code: 0 = done, 1 = espeak-ng missing or failed, 2 = wrong options.
"""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from dms.alert_sounds import (
    DEFAULT_FOLDER,
    MAX_VOICE_S,
    PEAKS,
    PHRASES,
    AlertStyle,
    SoundPack,
    tone_file,
    voice_file,
)
from dms.driver_state import Condition
from dms.event_rules import DEFAULT_RULES, Severity
from dms.wav_audio import RATE, concat, silence, with_peak, write_wav

LABEL_WIDTH = 13
DEMO_GAP_S = 0.8  # between two alerts in the demo track
ESPEAK = "espeak-ng"
ESPEAK_OPTIONS = ("-v", "en-us", "-s", "160")  # US English voice, 160 words per minute


def status_report(pack: SoundPack) -> str:
    """What the pack has, as a table: the tones, then one row per voice."""
    lines = [f"{'Sound folder':<{LABEL_WIDTH}} : {pack.folder}/"]
    tones = []
    for severity in PEAKS:
        source = "yours" if severity in pack.custom_tones else "built in"
        tones.append(f"{severity} {source} ({pack.tones[severity].duration_s:.1f} s)")
    lines.append(f"{'Tones':<{LABEL_WIDTH}} : " + ", ".join(tones))
    spoken = [c for c in Condition if c != Condition.YAWNING]
    found = [c for c in spoken if c in pack.voices]
    lines.append(f"{'Voices':<{LABEL_WIDTH}} : {len(found)} of {len(spoken)} found")
    lines.append(f"    {'Condition':<18} {'File':<29} {'Length':>8}   Says")
    for condition in spoken:
        voice = pack.voices.get(condition)
        length = f"{voice.duration_s:.1f} s" if voice is not None else "missing"
        lines.append(
            f"    {condition.value:<18} {voice_file(condition):<29} {length:>8}   "
            f'"{PHRASES[condition]}"'
        )
    longest = max(pack.clips.values(), key=lambda clip: clip.duration_s)
    style = f"{pack.style}" + (
        " (tone only where a voice is missing)" if pack.missing_voices else ""
    )
    lines.append(
        f"{'Alerts':<{LABEL_WIDTH}} : {style}; the longest is {longest.name} "
        f"({longest.duration_s:.1f} s)"
    )
    lines.append(f"{'Problems':<{LABEL_WIDTH}} : " + ("; ".join(pack.problems) or "none"))
    return "\n".join(lines)


def mac_script(folder_name: str = "dms_voices") -> str:
    """A shell script for macOS that makes every voice file with `say`.

    say --file-format=WAVE --data-format=LEI16@22050 writes a plain WAV file: Little-
    Endian, 16-bit Integers, 22050 samples per second - exactly what the DMS uses.
    shlex.quote() puts each sentence in safe quotes for the shell.
    """
    lines = [
        "#!/bin/sh",
        "# make_voices.sh - made by: python -m dms.make_sounds --mac-script (Stage 7)",
        "# Run it on your Mac:   sh make_voices.sh                (the Mac's own voice)",
        "#                  or:  VOICE=Samantha sh make_voices.sh  (list: say -v '?')",
        "set -e",
        f"mkdir -p {folder_name}",
        "speak() {",
        '    if [ -n "$VOICE" ]; then say -v "$VOICE" "$@"; else say "$@"; fi',
        "}",
    ]
    count = 0
    for condition in Condition:
        if condition == Condition.YAWNING:
            continue
        count += 1
        out = f"{folder_name}/{voice_file(condition)}"
        lines.append(
            f"speak --file-format=WAVE --data-format=LEI16@{RATE} -o {out} "
            f"{shlex.quote(PHRASES[condition])}"
        )
    lines.append(f'echo "Made {count} voice files in {folder_name}/"')
    return "\n".join(lines) + "\n"


def espeak_voices(
    folder: Path,
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
) -> tuple[list[Path], list[Path]]:
    """Make each MISSING voice file with espeak-ng. Returns (made, kept because they exist)."""
    program = which(ESPEAK)
    if program is None:
        raise FileNotFoundError(f"{ESPEAK} is not installed - sudo apt install {ESPEAK}")
    folder.mkdir(parents=True, exist_ok=True)
    made, kept = [], []
    for condition in Condition:
        if condition == Condition.YAWNING:
            continue
        path = folder / voice_file(condition)
        if path.exists():
            kept.append(path)  # never replace a file: it may be your own recording
            continue
        command = [program, *ESPEAK_OPTIONS, "-w", str(path), PHRASES[condition]]
        run(command, check=True, capture_output=True, timeout=30)
        made.append(path)
    return made, kept


def write_preview(pack: SoundPack, folder: Path) -> list[Path]:
    """Every tone and every alert clip as a WAV file, plus one demo track of them all."""
    written = []
    for severity in PEAKS:
        tone = with_peak(pack.tones[severity], PEAKS[severity])
        written.append(write_wav(folder / tone_file(severity), tone))
    for clip in pack.clips.values():
        written.append(write_wav(folder / f"{clip.name}.wav", clip.sound))
    # The demo: each rule's own first alert, in the order of the rules, with gaps.
    parts = []
    for rule in DEFAULT_RULES:
        if rule.severity == Severity.INFO:
            continue
        parts += [pack.clips[(rule.condition, rule.severity)].sound, silence(DEMO_GAP_S)]
    written.append(write_wav(folder / "all_alerts.wav", concat(*parts)))
    return written


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Show, make and preview the DMS alert sounds.")
    parser.add_argument(
        "--sounds",
        type=Path,
        default=DEFAULT_FOLDER,
        help="the folder with your WAV files (sounds)",
    )
    parser.add_argument(
        "--alert-sound",
        choices=[s.value for s in AlertStyle],
        default=AlertStyle.TONE_AND_VOICE.value,
        help="what an alert is made of (tone+voice)",
    )
    parser.add_argument(
        "--lead-in", type=float, default=0.0, help="seconds of silence before every alert (0)"
    )
    parser.add_argument(
        "--mac-script",
        type=Path,
        default=None,
        help="write the Mac script that makes every voice file",
    )
    parser.add_argument(
        "--preview",
        type=Path,
        default=None,
        help="write every alert as a WAV file into this folder",
    )
    parser.add_argument(
        "--espeak", action="store_true", help="make the missing voice files with espeak-ng"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.lead_in < 0:
        parser.error("--lead-in must be 0 or more")
    if args.espeak:
        try:
            made, kept = espeak_voices(args.sounds)
        except (OSError, subprocess.SubprocessError) as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return 1
        print(
            f"espeak-ng made {len(made)} voice files in {args.sounds}/, kept {len(kept)} "
            "that were already there.\n"
        )
    pack = SoundPack.load(args.sounds, AlertStyle(args.alert_sound), args.lead_in)
    print(status_report(pack))
    if args.mac_script is not None:
        args.mac_script.write_text(mac_script())
        print(
            f"\nWrote {args.mac_script}: copy it to your Mac and run it there "
            f"(sh {args.mac_script.name})."
        )
    if args.preview is not None:
        files = write_preview(pack, args.preview)
        print(
            f"\nWrote {len(files)} files into {args.preview}/ - all_alerts.wav plays every "
            "alert once."
        )
    if not args.mac_script and not args.preview and pack.missing_voices:
        print(
            f"\nNext: python -m dms.make_sounds --mac-script recordings/make_voices.sh (or your "
            f"own; voices under {MAX_VOICE_S:g} s)."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
