"""Update 0.9.0: trips, the greeting, the voice, spoken messages, and Driver ID in the car."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from dms.alert_player import MESSAGE_WAIT_S, AlertPlayer, NoAudio, NoticeKind, sound_line
from dms.alert_sounds import SoundPack
from dms.audio_output import SilentOutput
from dms.driver_state import Condition
from dms.event_engine import Alert
from dms.event_rules import Severity
from dms.face_id import Identity, IdStatus
from dms.greeting import (
    FALLBACK_LINE,
    UNKNOWN_LINE,
    clock_is_set,
    greeting,
    part_of_day,
    positive_line,
)
from dms.trips import (
    SAFE_MIN_MOVING_S,
    Trip,
    alert_counts,
    build_trip,
    driving,
    load_trips,
    rebuild,
    trips_of,
    write_trip,
)
from dms.voice import Message, choose_engine, command_for
from dms.wav_audio import silence

# --- trips --------------------------------------------------------------------------------


def test_driving_time_and_distance_from_the_speed_column():
    times = [i * 0.5 for i in range(7201)]  # one hour, 2 samples a second
    speeds = [60.0] * len(times)
    moving, km, top = driving(times, speeds)
    assert moving == pytest.approx(3600) and km == pytest.approx(60.0) and top == 60.0


def test_unknown_speeds_and_gaps_add_nothing():
    times = [0.0, 1.0, 2.0, 30.0, 31.0]
    speeds = [36.0, None, 36.0, 36.0, 36.0]
    moving, km, _ = driving(times, speeds)
    assert moving == pytest.approx(1.0) and km == pytest.approx(0.01)


def record(condition, severity="warning", alerts=1):
    return {"condition": condition, "severity": severity, "alerts": [{}] * alerts, "start_s": 1}


def test_heard_alerts_and_all_events_are_counted_apart():
    heard, events = alert_counts(
        [record("PHONE_USE", alerts=2), record("YAWNING", "info"), record("NO_SEATBELT", "info")]
    )
    assert heard == {"PHONE_USE": 2}
    assert events == {"PHONE_USE": 1, "YAWNING": 1, "NO_SEATBELT": 1}


def trip(name, minutes=20.0, heard=None, driver_id="d1", start="2026-11-10T08:00:00-05:00"):
    return Trip(name, start, minutes * 60, minutes * 60, minutes, 60.0, heard or {}, {},
                {"id": driver_id, "name": "Abdul", "status": "known"})  # fmt: skip


def test_a_safe_drive_needs_five_minutes_and_no_safety_alert():
    assert trip("a").safe
    assert not trip("b", minutes=SAFE_MIN_MOVING_S / 60 - 1).safe
    assert not trip("c", heard={"DISTRACTED": 1}).safe
    assert trip("d", heard={"SMOKING": 4, "FACE_LOST": 1}).safe  # not safety conditions


def test_trip_files_round_trip_newest_first(tmp_path):
    prefix = tmp_path / "drive30"
    write_trip(prefix, trip("drive30", start="2026-11-12T08:00:00-05:00"))
    write_trip(tmp_path / "drive29", trip("drive29", start="2026-11-11T08:00:00-05:00"))
    (tmp_path / "drive28_trip.json").write_text("{broken")  # skipped, never a crash
    trips = load_trips(tmp_path)
    assert [t.drive for t in trips] == ["drive30", "drive29"]
    assert json.loads((tmp_path / "drive30_trip.json").read_text())["safe"] is True
    assert [t.drive for t in trips_of(trips, "d1", before="drive30")] == ["drive29"]


def test_build_trip_from_a_run():
    start = datetime(2026, 11, 17, 8, 0).astimezone()
    times = [i * 0.1 for i in range(6001)]
    t = build_trip("drive31", start, times, [50.0] * len(times), [record("SMOKING")], None)
    assert t.start_time.startswith("2026-11-17T08:00") and t.distance_km == pytest.approx(
        8.33, 0.01
    )
    assert t.heard == {"SMOKING": 1} and t.safe


def test_rebuild_old_drives_from_their_files(tmp_path):
    with (tmp_path / "drive20_signals.csv").open("w") as f:
        f.write("t,speed_kmh,other\n")
        for i in range(4001):
            f.write(f"{i * 0.1:.1f},{'' if i % 50 == 0 else 45.0},x\n")
    (tmp_path / "drive20_events.jsonl").write_text(
        json.dumps(
            record("PHONE_USE") | {"start_s": 100.0, "start_time": "2026-11-14T21:01:40.000-05:00"}
        )
        + "\n"  # fmt: skip
    )
    lines = rebuild(tmp_path, {"id": "d1", "name": "Abdul", "status": "assigned"})
    assert len(lines) == 1 and "drive20" in lines[0]
    (rebuilt,) = load_trips(tmp_path)
    assert rebuilt.start_time == "2026-11-14T21:00:00-05:00" and rebuilt.rebuilt
    assert rebuilt.heard == {"PHONE_USE": 1} and rebuilt.driver["status"] == "assigned"
    assert rebuild(tmp_path, None) == []  # never replaced without --force


# --- the greeting ---------------------------------------------------------------------------


def test_part_of_day():
    day = datetime(2026, 11, 17)
    assert part_of_day(day.replace(hour=7)) == "Good morning"
    assert part_of_day(day.replace(hour=13)) == "Good afternoon"
    assert part_of_day(day.replace(hour=19)) == "Good evening"
    assert part_of_day(day.replace(hour=2)) == "Hello"
    assert part_of_day(day.replace(hour=7), clock_ok=False) == "Hello"


def test_the_clock_is_trusted_only_when_synced():
    class Done:
        def __init__(self, out):
            self.returncode, self.stdout = 0, out

    now = datetime(2026, 11, 17, 8)
    assert clock_is_set(now, run=lambda *a, **k: Done("yes\n")) is True
    assert clock_is_set(now, run=lambda *a, **k: Done("no\n")) is False


@pytest.mark.parametrize(
    ("trips", "rule"),
    [
        ([], "no earlier drives"),
        (["safe", "safe", "phone"], "safe streak"),
        (["safe", "phone"], "last drive safe"),
        (["belt", "belt", "belt"], "phone-free streak"),
        (["phone", "phone", "phone"], "seatbelt streak"),
        (["phone+belt", "phone+belt", "phone+belt"], "nothing to praise yet"),
    ],
)
def test_the_positive_line_rules(trips, rule):
    kinds = {
        "safe": {},
        "phone": {"PHONE_USE": 1},
        "belt": {"NO_SEATBELT": 1},
        "phone+belt": {"PHONE_USE": 2, "NO_SEATBELT": 1},
    }
    _, chosen = positive_line([trip(f"d{i}", heard=kinds[k]) for i, k in enumerate(trips)])
    assert chosen == rule


def test_fewer_alerts_than_usual():
    many = {"PHONE_USE": 6, "NO_SEATBELT": 6}
    trips = [trip("last", heard={"PHONE_USE": 1, "NO_SEATBELT": 1})]
    trips += [trip(f"old{i}", heard=many) for i in range(5)]
    line, rule = positive_line(trips)
    assert rule == "fewer alerts" and "fewer alerts" in line


def test_short_hops_do_not_break_or_make_a_streak():
    trips = [trip("hop", minutes=2, heard={"PHONE_USE": 3}), trip("a"), trip("b")]
    assert positive_line(trips)[1] == "safe streak"


def known(name="Abdul"):
    return Identity(IdStatus.KNOWN, "d1", name, name, 0.6)


def test_greeting_sentences():
    morning = datetime(2026, 11, 17, 8, 5)
    text, _ = greeting(known(), [trip("a"), trip("b"), trip("c")], morning)
    assert text == "Good morning, Abdul. Your last 3 drives were safe ones. Keep it going."
    assert greeting(known(), [], morning)[0] == f"Good morning, Abdul. {FALLBACK_LINE}"
    assert greeting(Identity(IdStatus.UNKNOWN), [], morning)[0] == UNKNOWN_LINE
    assert "Hello" in greeting(Identity(IdStatus.UNVERIFIED), [], morning)[0]
    assert "Abdul" not in greeting(Identity(IdStatus.UNVERIFIED), [], morning)[0]


# --- the voice ------------------------------------------------------------------------------


def test_voice_engine_choice_without_any_tts(monkeypatch, tmp_path):
    monkeypatch.setattr("dms.voice.shutil.which", lambda name: None)
    monkeypatch.setattr("dms.voice.importlib.util.find_spec", lambda name: None)
    assert choose_engine("auto", tmp_path)[0] == "none"
    assert choose_engine("none", tmp_path) == ("none", "off (--voice none)")
    monkeypatch.setattr("dms.voice.shutil.which", lambda name: "/usr/bin/espeak-ng")
    assert choose_engine("auto", tmp_path)[0] == "espeak"


def test_piper_is_preferred_when_installed_with_a_voice(monkeypatch, tmp_path):
    (tmp_path / "en_US-lessac-medium.onnx").write_bytes(b"x")
    (tmp_path / "en_US-lessac-medium.onnx.json").write_text("{}")
    monkeypatch.setattr("dms.voice.importlib.util.find_spec", lambda name: object())
    engine, why = choose_engine("auto", tmp_path)
    assert engine == "piper" and "lessac" in why
    monkeypatch.setattr("dms.voice.shutil.which", lambda name: None)  # no nice: plain
    command = command_for("piper", "Hi, Abdul.", tmp_path / "o.wav", tmp_path)
    assert command[1:4] == ["-m", "piper", "-m"] and command[-1] == "Hi, Abdul."
    assert command_for("espeak", "Hi", tmp_path / "o.wav")[0] == "espeak-ng"


def test_the_voice_runs_at_the_lowest_cpu_priority(monkeypatch, tmp_path):
    """0.9.1: drive 28 dropped 18 frames while Piper made the greeting."""
    (tmp_path / "v.onnx").write_bytes(b"x")
    (tmp_path / "v.onnx.json").write_text("{}")
    monkeypatch.setattr("dms.voice.shutil.which", lambda name: f"/usr/bin/{name}")
    piper = command_for("piper", "Hi", tmp_path / "o.wav", tmp_path)
    espeak = command_for("espeak", "Hi", tmp_path / "o.wav", tmp_path)
    assert piper[:3] == ["nice", "-n", "19"] and piper[4:6] == ["-m", "piper"]
    assert espeak[:4] == ["nice", "-n", "19", "espeak-ng"]


# --- spoken messages in the alert player ------------------------------------------------------


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    return SoundPack.load(tmp_path_factory.mktemp("no_files"))


def message(seconds=1.0, text="Good morning, Abdul."):
    return Message("say_1", silence(seconds), text)


def collect(player, until, limit_s=5.0):
    notices, end = [], time.monotonic() + limit_s
    while time.monotonic() < end:
        notices += player.notices()
        if until(notices):
            break
        time.sleep(0.005)
    return notices


def details(notices):
    return [n.detail for n in notices if n.kind == NoticeKind.MESSAGE]


def test_a_message_plays_when_all_is_quiet(pack):
    output = SilentOutput()
    with AlertPlayer(output, pack) as player:
        player.say(message(0.2))
        notices = collect(player, lambda ns: any("ended" in d for d in details(ns)))
    assert output.played == ["say_1"]
    assert details(notices)[0].startswith("message playing, 0.2 s")
    assert player.messages_played == 1
    assert "Good morning" in sound_line(1.0, notices[0])


def test_any_alert_cuts_a_message_short(pack):
    output = SilentOutput()
    with AlertPlayer(output, pack) as player:
        player.say(message(5.0))
        collect(player, lambda ns: any("playing" in d for d in details(ns)))
        player.play(Alert(1.0, 1, Condition.PHONE_USE, Severity.WARNING, "first"))
        notices = collect(player, lambda ns: any("cut short" in d for d in details(ns)))
    assert any("cut short for PHONE_USE" in d for d in details(notices))
    assert output.played == ["say_1", "warning_phone_use"]


def test_a_message_waits_until_the_alerts_are_done(pack):
    output = SilentOutput()
    with AlertPlayer(output, pack) as player:
        player.play(Alert(1.0, 1, Condition.NO_SEATBELT, Severity.WARNING, "first"))
        time.sleep(0.05)
        player.say(message(0.1))
        collect(player, lambda ns: any("ended" in d for d in details(ns)))
    assert output.played == ["warning_no_seatbelt", "say_1"]  # never on top of an alert


def test_a_message_without_silence_in_time_is_dropped(pack):
    clock = [0.0]
    player = AlertPlayer(SilentOutput(), pack, clock=lambda: clock[0])
    player._message_waiting.append((message(), 0.0))  # noqa: SLF001
    player._scheduler.pending.append(object())  # an alert waiting: never quiet  # noqa: SLF001
    clock[0] = MESSAGE_WAIT_S + 1
    notices = player._messages_step(clock[0])  # noqa: SLF001
    assert "dropped" in notices[0].detail and player._message_waiting == []  # noqa: SLF001


def test_no_audio_accepts_messages():
    NoAudio().say(message())


# --- in the car: a simulated drive ------------------------------------------------------------


def run_monitor(tmp_path, *extra):
    from dms import driver_monitor

    prefix = tmp_path / "rec" / "drive1"
    code = driver_monitor.main(
        ["--simulated", "--seconds", "25", "--audio", "silent", "--vehicle", "scripted",
         "--prefix", str(prefix), "--drivers", str(tmp_path / "drivers"), "--clips", "off",
         "--no-drive-pictures", *extra]
    )  # fmt: skip
    return code, prefix


def events_of(prefix: Path):
    path = prefix.with_name(f"{prefix.name}_events.jsonl")
    lines = path.read_text().splitlines() if path.exists() else []
    keep = ("condition", "severity", "start_s", "alerts")
    return [{k: json.loads(x)[k] for k in keep} for x in lines]


def test_driver_id_never_changes_an_alert(tmp_path, capsys):
    from dms.face_id import SIMULATED_FINGERPRINT, DriverStore, SimulatedFaceModel

    store = DriverStore(tmp_path / "drivers")
    vectors = [SimulatedFaceModel()._run(np.full((112, 112, 3), 120, np.uint8))["embedding"]]
    store.add("Desk", vectors * 20, SIMULATED_FINGERPRINT, {})
    code_on, with_id = run_monitor(tmp_path / "a", "--drivers", str(tmp_path / "drivers"))
    out = capsys.readouterr().out
    code_off, without = run_monitor(tmp_path / "b", "--driver-id", "off")
    assert code_on == code_off == 0
    assert "driver: Desk" in out and "greeting (" in out
    on, off = events_of(with_id), events_of(without)
    assert len(on) >= 2  # the scripted drive has events to compare
    # the scripted drive is the same both times: the same events at (almost) the same times
    assert [e["condition"] for e in on] == [e["condition"] for e in off]
    assert [e["severity"] for e in on] == [e["severity"] for e in off]
    assert all(abs(a["start_s"] - b["start_s"]) < 0.5 for a, b in zip(on, off, strict=True))
    trip_file = json.loads(with_id.with_name("drive1_trip.json").read_text())
    assert trip_file["driver"]["name"] == "Desk"
    assert json.loads(without.with_name("drive1_trip.json").read_text())["driver"] is None


def test_without_anyone_enrolled_driver_id_is_off(tmp_path, capsys):
    code, _ = run_monitor(tmp_path)
    assert code == 0
    assert "Driver ID     : off (nobody enrolled" in capsys.readouterr().out


def test_without_the_model_file_driver_id_is_off_and_the_drive_goes_on(tmp_path, capsys):
    from dms import driver_monitor

    args = driver_monitor.build_parser().parse_args([])
    from dms.face_pipeline import FaceAnalyzer

    analyzer = FaceAnalyzer.__new__(FaceAnalyzer)
    args.driver_id = str(tmp_path / "missing.hef")
    driver_monitor.attach_embedder(args, analyzer, device=None)
    assert analyzer.embedder is None and "not found" in analyzer.embedder_note
