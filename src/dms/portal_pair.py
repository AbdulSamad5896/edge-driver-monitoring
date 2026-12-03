"""Pair a car with the portal by a spoken code (0.9.6) - no token to copy any more.

    python -m dms.portal_pair 172.20.10.3          # the Mac's address (the server prints it)

    the Pi (this program)                 the portal (Mac)              the owner's phone
    "a code, please"  ---------------->  6 digits, 10 minutes
    says "Your pairing code is four, eight, one, ..." twice (and prints it)
                                                          <------  Fleet > Add a vehicle:
                                                                    types the code + a name
    asks every 2 s: "paired yet?" ---->  "yes, here is your token" (handed over ONCE)
    saves it like --link did (data/portal/link.json, chmod 600) and says "Paired"

Then ./scripts/start_upload.sh works exactly as after --link. "Ask the car to say it
again" in the app makes it repeat the code; after 10 minutes it asks for a new code and
says that one.

A car that is ALREADY linked is refused unless you add --again: pairing makes a NEW
vehicle in the portal, and the trips would then be split between the old and the new one.
The voice is the greeting's (voice.py: Piper if installed, else espeak-ng); the code is
always printed too, for a Pi without a speaker.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from pathlib import Path

from dms.portal_upload import (
    STATE,
    AuthError,
    Client,
    Link,
    ServerError,
    clean_server,
    explain,
    load_link,
    save_link,
)

ASK_EVERY_S = 2.0  # "paired yet?"
RETRY_S = 10.0  # the server cannot be reached: try again after this long
GIVE_UP_S = 30 * 60.0  # nobody typed the code in 30 minutes: stop
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def code_words(code: str) -> str:
    """'481902' -> 'four, eight, one, nine, zero, two' (words: every voice says them right,
    and zero, not "oh")."""
    return ", ".join(WORDS[int(d)] for d in code)


def code_sentence(code: str) -> str:
    words = code_words(code)
    return f"Your pairing code is {words}. Again: {words}."


def code_on_screen(code: str) -> str:
    return f"{code[:3]} {code[3:]}"


# ---- the voice -----------------------------------------------------------------------------
def make_speaker(voice: str = "auto", audio: str = "auto") -> tuple[Callable[[str], None], str]:
    """A function that says a sentence and waits until it is said, and a line for the
    terminal. With no voice or no speaker: a function that does nothing."""
    from dms.voice import Message, VoiceError, choose_engine, synthesize

    if audio == "none" or voice == "none":
        return (lambda text: None), "voice off"
    engine, line = choose_engine(voice)
    if engine == "none":
        return (lambda text: None), f"no voice ({line})"
    from dms.audio_output import AudioError, CommandOutput, find_player

    player = find_player() if audio == "auto" else audio
    if player is None:
        return (lambda text: None), "no audio player (paplay, pw-play or aplay)"
    output = CommandOutput(player)
    try:
        output.start()
    except AudioError as error:
        return (lambda text: None), f"no audio: {error}"
    count = [0]

    def say(text: str) -> None:
        count[0] += 1
        try:
            sound = synthesize(engine, text)
            playback = output.play(Message(f"pair_{count[0]}", sound, text))
        except (VoiceError, AudioError, OSError) as error:
            print(f"  (could not say it: {error})")
            return
        end = time.monotonic() + sound.duration_s + 5
        while not playback.done() and time.monotonic() < end:
            time.sleep(0.1)

    return say, f"{line}, through {player}"


# ---- talking to the portal -----------------------------------------------------------------
class Pairing:
    def __init__(self, client: Client) -> None:
        self.client = client
        self.pair_id = ""
        self.secret = ""
        self.code = ""

    def start(self) -> None:
        status, answer = self.client.json("POST", "/api/v1/pair/start", {})
        if status != 200:
            raise ServerError(f"the portal refused ({status}): {answer.get('error', answer)}")
        self.pair_id, self.secret, self.code = answer["pair_id"], answer["secret"], answer["code"]

    def ask(self) -> dict:
        status, answer = self.client.request(
            "GET", f"/api/v1/pair/{self.pair_id}", headers={"X-Pair-Secret": self.secret}
        )
        if status != 200:
            raise ServerError(f"the portal answered {status}: {answer.get('error', answer)}")
        return answer


def pair(
    server: str,
    state: Path = STATE,
    say: Callable[[str], None] = lambda text: None,
    client_factory: Callable[[Link], Client] = lambda link: Client(link, timeout=10),
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    give_up_s: float = GIVE_UP_S,
    out: Callable[[str], None] = print,
) -> int:
    client = client_factory(Link(server, ""))
    pairing = Pairing(client)
    started = clock()
    need_code = True
    try:
        while clock() - started < give_up_s:
            try:
                if need_code:
                    pairing.start()
                    need_code = False
                    out(f"Pairing code: {code_on_screen(pairing.code)}  (works 10 minutes)")
                    out("In the app: Fleet > Add a vehicle, type it with a name for this car.")
                    say(code_sentence(pairing.code))
                answer = pairing.ask()
            except AuthError as error:  # cannot happen before pairing; kept for safety
                out(f"FAIL: {error}")
                return 1
            except ServerError as error:
                out(f"Cannot reach the portal: {error}")
                for line in explain(error, server):
                    out(f"      {line}")
                out(f"Trying again in {RETRY_S:g} s (Ctrl+C stops).")
                sleep(RETRY_S)
                continue
            state_now = answer.get("state")
            if state_now == "paired":
                link = Link(server, str(answer["token"]), str(answer.get("name", "")))
                path = save_link(link, state)
                out(f'PASS: paired as "{link.vehicle}" ({answer.get("vehicle_id")}); saved {path}')
                out("Next: ./scripts/start_upload.sh")
                say(f"Paired as {link.vehicle}. Trips upload after each drive.")
                return 0
            if state_now == "expired":
                out("The code ran out (10 minutes): here is a new one.")
                need_code = True
                continue
            if state_now == "waiting" and answer.get("say_again"):
                out(f"Saying it again: {code_on_screen(pairing.code)}")
                say(code_sentence(pairing.code))
            if state_now not in ("waiting", "expired"):
                out(f"FAIL: unexpected answer {answer}")
                return 1
            sleep(ASK_EVERY_S)
    finally:
        client.close()
    out(f"Nobody typed the code in {give_up_s / 60:g} minutes: stopped. Run it again when ready.")
    return 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m dms.portal_pair",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("server", help="the portal's address, e.g. 172.20.10.3 (the server prints it)")
    p.add_argument("--again", action="store_true", help="pair an already linked car anew")
    p.add_argument(
        "--voice", default="auto", help="auto (Piper, else espeak-ng), piper, espeak, none"
    )
    p.add_argument("--audio", default="auto", help="auto, paplay, pw-play, aplay, none")
    p.add_argument("--state", type=Path, default=STATE, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    try:
        server = clean_server(args.server)
    except ValueError as error:
        print(f"FAIL: {error}")
        return 1
    old = load_link(args.state)
    if old is not None and not args.again:
        print(f'This car is already linked to {old.server} as "{old.vehicle}".')
        print("Pairing again makes a NEW vehicle in the portal (the trips would be split).")
        print("If that is what you want: add --again. To only change the address: --link.")
        return 1
    say, line = make_speaker(args.voice, args.audio)
    print(f"Voice: {line}")
    try:
        return pair(server, args.state, say)
    except KeyboardInterrupt:
        print("\nStopped. Nothing was saved.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
