"""Check the speaker: find a player and an output, play test alerts, measure them (Stage 7).

Run it on the Pi, inside the project folder, with the virtual environment active:

    python -m dms.audio_check --list                 # players and outputs only, no sound
    python -m dms.audio_check                        # play 4 test sounds: listen!
    python -m dms.audio_check --device <output name> # a chosen output (from --list)
    python -m dms.audio_check --simulated            # a pretend speaker: no sound

Like camera_benchmark (Stage 1) and obd_check (Stage 6), it checks one piece of hardware
on its own, before the whole program depends on it. The computer can tell whether each
sound PLAYED without an error, and how long it took; only you can tell whether you HEARD
it - so the result says both.
Exit code: 0 = PASS, 1 = FAIL or no player, 2 = wrong options.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from dms.alert_sounds import DEFAULT_FOLDER, AlertStyle, Clip, SoundPack
from dms.audio_output import (
    PLAYERS,
    AudioError,
    AudioOutput,
    CommandOutput,
    SilentOutput,
    default_sink,
    find_player,
    list_sinks,
)
from dms.driver_state import Condition
from dms.event_rules import Severity

LABEL_WIDTH = 14
SLACK_S = 2.0  # a sound may take this much longer than its length (start-up), no more
CUT_AFTER_S = 0.6  # the cut test stops the first sound after this long
# The test alerts: one per severity, then the cut test (urgent cut short by critical).
TESTS = (
    (Condition.NO_SEATBELT, Severity.WARNING),
    (Condition.MICROSLEEP, Severity.URGENT),
    (Condition.SLEEP, Severity.CRITICAL),
)


@dataclass
class PlayResult:
    clip: Clip
    took_s: float
    error: str | None = None
    cut_in_s: float | None = None  # the cut test only: how long cancel() took

    @property
    def extra_s(self) -> float:
        """How much longer than the sound it took: the player's start-up delay."""
        return self.took_s - self.clip.duration_s


@dataclass
class CheckResult:
    output: str = ""
    results: list[PlayResult] = field(default_factory=list)


def play_and_wait(
    output: AudioOutput,
    clip: Clip,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    cut_after_s: float | None = None,
) -> PlayResult:
    """Play one clip and wait until it ends (or cut it after cut_after_s). Measures both."""
    start = clock()
    try:
        playback = output.play(clip)
    except AudioError as error:
        return PlayResult(clip, 0.0, str(error))
    deadline = start + clip.duration_s + SLACK_S
    cut_in = None
    while not playback.done():
        now = clock()
        if cut_after_s is not None and now - start >= cut_after_s:
            playback.cancel()
            cut_in = clock() - now
            break
        if now > deadline:
            playback.cancel()
            return PlayResult(
                clip,
                now - start,
                f"still playing after {now - start:.1f} s - the player hangs (Part 7)",
            )
        sleep(0.01)
    return PlayResult(clip, clock() - start, playback.error(), cut_in)


def run_check(
    output: AudioOutput,
    pack: SoundPack,
    progress: Callable[[str], None] = print,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> CheckResult:
    """The four test sounds, one after the other, with a short pause between them."""
    result = CheckResult(output=output.describe())
    clips = [pack.clips[test] for test in TESTS]
    for number, clip in enumerate(clips, start=1):
        progress(
            f"  {number}  {str(clip.severity):<8} {clip.condition.value:<12} {clip.parts:<20} "
            f"{clip.duration_s:4.1f} s ..."
        )
        played = play_and_wait(output, clip, clock, sleep)
        result.results.append(played)
        progress("       " + _outcome(played))
        sleep(0.5)
    cut_after = min(CUT_AFTER_S, clips[1].duration_s / 2)  # always inside the first sound
    progress(
        f"  4  cut test: {clips[1].severity} {clips[1].condition}, stopped after "
        f"{cut_after:.2g} s for {clips[2].severity} {clips[2].condition} ..."
    )
    first = play_and_wait(output, clips[1], clock, sleep, cut_after_s=cut_after)
    second = play_and_wait(output, clips[2], clock, sleep)
    first.error = first.error or second.error
    result.results.append(first)
    progress("       " + _outcome(first))
    return result


def _outcome(played: PlayResult) -> str:
    if played.error:
        return f"FAILED: {played.error}"
    if played.cut_in_s is not None:
        return f"cut short in {1000 * played.cut_in_s:.0f} ms, then the critical one played"
    return f"played, took {played.took_s:.2f} s ({played.extra_s:+.2f} s start-up)"


def judge(result: CheckResult) -> tuple[bool, str]:
    """PASS = every test sound played without an error."""
    failed = [r for r in result.results if r.error]
    if not result.results:
        return False, "nothing was played"
    if failed:
        return False, f"{len(failed)} of {len(result.results)} sounds failed: {failed[0].error}"
    return True, (
        f"{len(result.results)} sounds played without an error - did you HEAR all "
        "of them, each from its first beep? If not: Part 7"
    )


def format_report(result: CheckResult, pack: SoundPack) -> str:
    passed, reason = judge(result)
    normal = [r for r in result.results if r.cut_in_s is None and not r.error]
    extra = (
        f"mean {sum(r.extra_s for r in normal) / len(normal):+.2f} s, "
        f"max {max(r.extra_s for r in normal):+.2f} s"
        if normal
        else "not measured"
    )
    rows = [
        ("Output", result.output),
        ("Sound pack", pack.describe()),
        (
            "Played",
            f"{len(result.results) - len([r for r in result.results if r.error])} of "
            f"{len(result.results)}",
        ),
        ("Start-up", f"{extra} (the time a sound takes beyond its length)"),
        ("Problems", "; ".join(pack.problems) or "none"),
        ("Result", f"{'PASS' if passed else 'FAIL'} - {reason}"),
    ]
    return "\n".join([""] + [f"{label:<{LABEL_WIDTH}} : {value}" for label, value in rows])


def list_report(which: Callable[[str], str | None] = shutil.which) -> str:
    """The players installed and the outputs the sound server offers."""
    players = [f"{name} ({path})" for name in PLAYERS if (path := which(name))]
    sinks = list_sinks()
    lines = [
        f"{'Players':<{LABEL_WIDTH}} : {', '.join(players) or 'none installed'}",
        f"{'Outputs':<{LABEL_WIDTH}} : "
        + (f"{len(sinks)} (pactl list sinks short)" if sinks else "pactl not available"),
    ]
    lines += [f"    {line}" for line in sinks]
    lines.append(f"{'Default output':<{LABEL_WIDTH}} : {default_sink() or 'unknown'}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Play test alerts and check the speaker.")
    parser.add_argument(
        "--audio",
        choices=("auto", *PLAYERS),
        default="auto",
        help=f"which player program (auto: the first installed of {', '.join(PLAYERS)})",
    )
    parser.add_argument(
        "--device", default=None, help="an output name from --list (default: the default output)"
    )
    parser.add_argument(
        "--sounds",
        type=Path,
        default=DEFAULT_FOLDER,
        help="the folder with your WAV files (sounds)",
    )
    parser.add_argument(
        "--lead-in",
        type=float,
        default=0.0,
        help="seconds of silence before every alert (0; try 0.5 on Bluetooth)",
    )
    parser.add_argument("--list", action="store_true", help="list players and outputs, no sound")
    parser.add_argument(
        "--simulated", action="store_true", help="a pretend speaker: no sound, real timing"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.lead_in < 0:
        parser.error("--lead-in must be 0 or more")
    if args.simulated and (args.device or args.audio != "auto"):
        parser.error("--simulated plays nothing: leave out --audio and --device")
    print(list_report())
    if args.list:
        return 0
    if args.simulated:
        output: AudioOutput = SilentOutput()
    else:
        player = find_player() if args.audio == "auto" else args.audio
        if player is None:
            print("ERROR: no player installed - sudo apt install pulseaudio-utils", file=sys.stderr)
            return 1
        output = CommandOutput(player, args.device)
    pack = SoundPack.load(args.sounds, AlertStyle.TONE_AND_VOICE, args.lead_in)
    try:
        with output:
            print(f"\nPlaying 4 test sounds on {output.describe()} - listen:")
            result = run_check(output, pack)
    except AudioError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(format_report(result, pack))
    passed, _ = judge(result)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
