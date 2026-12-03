"""Automated tests for dms.elm327: the adapter's text, parsed - and the async command loop.

The async tests run their coroutine with asyncio.run() inside a normal test function, so
pytest needs no plugin for them.
"""

import asyncio

import pytest

from dms.elm327 import (
    SETUP_COMMANDS,
    Elm327,
    Elm327Error,
    Reply,
    ReplyAssembler,
    ReplyKind,
    clean_lines,
    parse_pid_reply,
    parse_voltage,
    speed_from,
)
from dms.simulated_obd import FakeElm327Adapter, open_simulated_elm327

# --- the text ------------------------------------------------------------------------------


def test_clean_lines_drops_noise():
    raw = "SEARCHING...\r\n410D3C\r\r\x00"
    assert clean_lines(raw) == ["410D3C"]
    assert clean_lines("\r\r>") == []


@pytest.mark.parametrize(
    ("raw", "kmh"),
    [
        ("410D3C\r\r", 60),  # spaces off (ATS0), as we set it up
        ("41 0D 3C\r\r", 60),  # spaces on: the same answer
        ("SEARCHING...\r410D00\r\r", 0),  # the first request after ATSP0
        ("410D78\r410D78\r\r", 120),  # two computers answered: the first counts
        ("410dff\r", 255),  # lower case and the largest value
    ],
)
def test_speed_answers(raw, kmh):
    reply = parse_pid_reply(raw, "010D")
    assert reply.kind == ReplyKind.DATA and speed_from(reply) == kmh


@pytest.mark.parametrize(
    ("raw", "kind"),
    [
        ("NO DATA\r\r", ReplyKind.NO_ANSWER),  # ignition off, protocol already known
        ("SEARCHING...\rUNABLE TO CONNECT\r\r", ReplyKind.NO_ANSWER),  # ignition off at start
        ("BUS INIT: ...ERROR\r", ReplyKind.NO_ANSWER),  # older cars (ISO 9141, KWP)
        ("CAN ERROR\r", ReplyKind.NO_ANSWER),
        ("?\r\r", ReplyKind.ERROR),  # the chip did not understand
        ("STOPPED\r", ReplyKind.ERROR),
        ("410D3\r", ReplyKind.ERROR),  # half a byte: a broken line, not a speed
        ("410C1AF8\r", ReplyKind.ERROR),  # an answer to another PID (RPM)
        ("", ReplyKind.ERROR),
    ],
)
def test_answers_that_are_not_a_speed(raw, kind):
    reply = parse_pid_reply(raw, "010D")
    assert reply.kind == kind
    with pytest.raises(ValueError, match="not a speed"):
        speed_from(reply)


def test_reply_keeps_the_text_for_messages():
    assert parse_pid_reply("", "010D").text == "(empty answer)"
    assert parse_pid_reply("SEARCHING...\rNO DATA\r", "010D") == Reply(
        ReplyKind.NO_ANSWER, text="NO DATA"
    )


def test_voltage():
    assert parse_voltage("12.6V\r\r") == 12.6
    assert parse_voltage("ATRV\r14.1V\r") == 14.1  # with the echo still on
    assert parse_voltage("?\r") is None


def test_the_assembler_waits_for_the_prompt():
    assembler = ReplyAssembler()
    assert assembler.feed(b"SEARCHING...\r410") == []  # half an answer: wait
    assert assembler.feed(b"D3C\r\r>41") == ["SEARCHING...\r410D3C\r\r"]
    assert assembler.feed(b"0D3D\r\r>") == ["410D3D\r\r"]  # the rest of the next one
    assert assembler.feed(b"OK\r\r>NO DATA\r\r>") == ["OK\r\r", "NO DATA\r\r"]


# --- the pretend adapter --------------------------------------------------------------------


def test_the_fake_adapter_answers_like_a_real_one():
    adapter = FakeElm327Adapter(car=lambda t: 42.0)
    assert adapter.answer("ATZ") == "ATZ\r\r\rELM327 v1.5\r\r>"
    assert adapter.answer("ATE0") == "ATE0\rOK\r\r>"  # the echo of the command that ends it
    assert adapter.answer("ATL0") == "OK\r\r>"
    assert adapter.answer("010D") == "SEARCHING...\r410D2A\r\r>"
    assert adapter.answer("010D") == "410D2A\r\r>"
    assert adapter.answer("0902") == "?\r\r>"
    pieces = adapter.pieces("ATZ")
    assert all(len(p) <= 20 for p in pieces) and b"".join(pieces).endswith(b">")


# --- the async client ------------------------------------------------------------------------


def run(coroutine):
    return asyncio.run(coroutine)


def test_setup_then_speed_through_the_whole_text_path():
    async def scenario():
        async with open_simulated_elm327(car=lambda t: 87.0, delay_s=0.001) as elm:
            version = await elm.setup()
            return version, await elm.read_speed(), await elm.read_voltage()

    version, reply, volts = run(scenario())
    assert version == "ELM327 v1.5"
    assert reply.kind == ReplyKind.DATA and speed_from(reply) == 87
    assert volts == 14.1  # running: the alternator charges


def test_ignition_off_is_no_answer_not_an_error():
    async def scenario():
        async with open_simulated_elm327(car=lambda t: None, delay_s=0.001) as elm:
            await elm.setup()
            return [await elm.read_speed() for _ in range(2)], await elm.read_voltage()

    replies, volts = run(scenario())
    assert [r.kind for r in replies] == [ReplyKind.NO_ANSWER] * 2
    assert replies[0].text == "UNABLE TO CONNECT" and volts == 12.4


def fake_link(answers):
    """An Elm327 whose 'adapter' answers each written command with the next text."""
    written = []

    async def write(data):
        written.append(data)
        text = answers.pop(0)
        if text is not None:  # None = the adapter stays silent
            asyncio.get_running_loop().call_soon(elm.received, text.encode())

    elm = Elm327(write)
    return elm, written


def test_setup_sends_the_commands_in_order_and_checks_each_ok():
    async def scenario():
        answers = ["ATZ\r\rELM327 v2.1\r\r>"] + ["OK\r\r>"] * (len(SETUP_COMMANDS) - 1)
        elm, written = fake_link(answers)
        return await elm.setup(), written

    version, written = run(scenario())
    assert version == "ELM327 v2.1"
    assert written == [(c + "\r").encode() for c in SETUP_COMMANDS]


def test_setup_refuses_an_adapter_that_does_not_say_ok():
    async def scenario():
        elm, _ = fake_link(["ELM327 v1.5\r\r>", "?\r\r>"])
        await elm.setup()

    with pytest.raises(Elm327Error, match="ATE0 answered \\?, not OK"):
        run(scenario())


def test_a_silent_adapter_times_out():
    async def scenario():
        elm, _ = fake_link([None])
        await elm.command("ATRV", timeout_s=0.05)

    with pytest.raises(Elm327Error, match="no answer to ATRV within 0.05 s"):
        run(scenario())


def test_a_lost_link_wakes_the_waiting_command_at_once():
    async def scenario():
        elm, _ = fake_link([None, "OK\r\r>"])
        loop = asyncio.get_running_loop()
        loop.call_later(0.01, elm.link_lost, "the adapter disconnected")
        with pytest.raises(Elm327Error, match="link is gone"):
            await elm.command("010D", timeout_s=5.0)  # would wait 5 s without link_lost
        with pytest.raises(Elm327Error, match="link is gone"):
            await elm.command("ATRV")  # and nothing new is sent

    run(scenario())


def test_a_late_answer_is_not_taken_for_the_next_command():
    async def scenario():
        elm, _ = fake_link(["NO DATA\r\r>"])
        elm.received(b"410D10\r\r>")  # arrives late, after its command timed out
        return await elm.read_speed()

    assert run(scenario()).kind == ReplyKind.NO_ANSWER
