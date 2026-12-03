"""Automated tests for the drive saved while it runs (update 0.7.6): live_files.py."""

import csv
import dataclasses
import json
import os
import signal
import threading

import pytest

from dms import driver_monitor as dm
from dms.driver_state import Condition
from dms.event_engine import EventEngine
from dms.live_files import COLUMNS, LiveSaver, stop_like_ctrl_c
from dms.signal_log import SignalRow


def rows(n, start=0):
    """n made-up CSV rows: the time and a face; every other column empty (None)."""
    empty = {f.name: None for f in dataclasses.fields(SignalRow)}
    return [SignalRow(**(empty | {"t": (start + i) / 30, "face": True})) for i in range(n)]


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.reader(file))


def test_it_saves_every_30_s_not_before(tmp_path):
    saver = LiveSaver(tmp_path / "drive7")
    assert not saver.due(0.0)  # the first frame starts the clock
    assert not saver.due(29.9)
    assert saver.due(30.0)


def test_rows_are_added_not_rewritten_and_the_header_comes_once(tmp_path):
    saver = LiveSaver(tmp_path / "drive7")
    log = rows(900)
    saver.save(30.0, log, [], None)
    log += rows(900, start=900)
    saver.save(60.0, log, [], None)
    lines = read_csv(tmp_path / "drive7_signals.csv")
    assert lines[0] == COLUMNS and lines.count(COLUMNS) == 1
    assert len(lines) == 1 + 1800 and saver.rows_saved == 1800 and saver.saves == 2
    assert float(lines[-1][0]) == pytest.approx(1799 / 30, abs=1e-3)


def test_the_events_file_is_replaced_whole(tmp_path):
    engine = EventEngine()
    for i in range(30 * 20):  # 20 s with the phone at 50 km/h: an event
        engine.update(i / 30, frozenset({Condition.PHONE_USE}), 50.0)
    saver = LiveSaver(tmp_path / "drive7")
    saver.save(20.0, rows(10), engine.events, None)
    saver.save(50.0, rows(10), engine.events, None)
    path = tmp_path / "drive7_events.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == len(engine.events) and records[0]["condition"] == "PHONE_USE"
    assert not (tmp_path / "drive7_events.jsonl.tmp").exists()  # renamed, never left over


def test_sigterm_stops_like_ctrl_c_and_the_old_handler_returns():
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(KeyboardInterrupt), stop_like_ctrl_c():
        os.kill(os.getpid(), signal.SIGTERM)  # what pkill sends: the handler raises at once
    assert signal.getsignal(signal.SIGTERM) == before


def test_pkill_in_the_middle_of_a_drive_still_writes_every_file(tmp_path, capsys):
    """Drive 7's lesson: a run stopped early (pkill, shutdown) keeps its files."""
    timer = threading.Timer(2.0, os.kill, (os.getpid(), signal.SIGTERM))
    timer.start()
    try:
        code = dm.main(["--simulated", "--seconds", "60", "--prefix", str(tmp_path / "drive7")])
    finally:
        timer.cancel()
    out = capsys.readouterr().out
    assert "Saving        : " in out and "stopped early" in out
    assert (tmp_path / "drive7_signals.csv").is_file()
    assert len(read_csv(tmp_path / "drive7_signals.csv")) > 30  # about 2 s of frames
    assert code in (0, 1)  # the short run's own PASS/FAIL - but it ended normally
