"""Automated tests for dms.event_log: events as JSON Lines (Stage 5)."""

import json
from datetime import datetime, timedelta, timezone

from dms.driver_state import Condition
from dms.event_engine import EventEngine
from dms.event_log import event_record, read_jsonl, write_jsonl
from dms.event_rules import EventRule, EventSettings, Severity

TORONTO_SUMMER = timezone(timedelta(hours=-4))


def two_events():
    rules = (
        EventRule(Condition.PHONE_USE, Severity.WARNING, clear_s=1, escalate_after_s=2),
        EventRule(Condition.SMOKING, Severity.WARNING),
    )
    engine = EventEngine(EventSettings(rules))
    for t in (1.0, 2.0, 3.0, 4.0):
        engine.update(t, frozenset({Condition.PHONE_USE}), 42.0)
    engine.update(5.0, frozenset({Condition.SMOKING}), 42.0)
    engine.update(6.0, frozenset({Condition.SMOKING}), 42.0)  # phone: 1 s clear time over
    return engine.events


def test_a_record_holds_plain_json_values():
    phone, smoking = two_events()
    record = event_record(phone)
    assert record == {
        "number": 1,
        "condition": "PHONE_USE",
        "severity": "urgent",
        "first_severity": "warning",
        "start_s": 1.0,
        "end_s": 5.0,
        "duration_s": 4.0,
        "speed_kmh": 42.0,
        "alerts": [
            {"t": 1.0, "reason": "first"},
            {"t": 3.0, "reason": "escalated: still on after 2 s"},
        ],
        "escalated": True,
        "notes": ["escalated: still on after 2 s"],
    }
    assert json.loads(json.dumps(record)) == record  # survives the trip through text
    open_one = event_record(smoking)
    assert open_one["end_s"] is None and open_one["duration_s"] is None


def test_wall_clock_time_is_added_when_the_journey_start_is_known():
    phone, _ = two_events()
    start = datetime(2026, 10, 10, 14, 30, 0, tzinfo=TORONTO_SUMMER)
    record = event_record(phone, journey_start=start)
    assert record["start_time"] == "2026-10-10T14:30:01.000-04:00"


def test_write_and_read_back(tmp_path):
    events = two_events()
    path = tmp_path / "deep" / "folder" / "events.jsonl"
    write_jsonl(path, events)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and lines[0].startswith('{"number": 1, "condition": "PHONE_USE"')
    records = read_jsonl(path)
    assert [r["condition"] for r in records] == ["PHONE_USE", "SMOKING"]
    assert "start_time" not in records[0]


def test_reading_skips_empty_lines(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text('{"number": 1}\n\n{"number": 2}\n', encoding="utf-8")
    assert read_jsonl(path) == [{"number": 1}, {"number": 2}]
