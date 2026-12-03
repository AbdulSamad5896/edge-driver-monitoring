"""0.9.9 part 4: tailgating (FOLLOWING_DISTANCE) sounds - "Too close. Keep your distance." -
once, when the event starts. The rule itself is unchanged."""

import json

import numpy as np

from dms import driver_monitor, road_lane
from dms.following_distance import FollowingEvent
from dms.harsh_driving import HARSH_BRAKE, HarshEvent
from dms.road_alerts import (
    FOLLOW_PHRASE,
    FOLLOWING_DISTANCE,
    ROLLING_STOP,
    SOUNDED,
    STOP_PHRASE,
    RoadAlertSound,
)
from dms.road_events import RoadEventBook
from dms.stop_signs import StopEvent
from dms.wav_audio import RATE, Sound, write_wav


def test_both_road_alerts_have_their_words():
    assert SOUNDED == {ROLLING_STOP, FOLLOWING_DISTANCE, "LANE_DEPARTURE"}  # lanes: part 5
    sound = RoadAlertSound("none")
    assert sound.message(FOLLOWING_DISTANCE).text == FOLLOW_PHRASE
    assert sound.message(ROLLING_STOP).text == STOP_PHRASE
    assert sound.message().text == STOP_PHRASE  # part 3's call still works
    assert sound.describe(FOLLOWING_DISTANCE) == "tone (tone only)"


def test_your_own_recordings_for_each(tmp_path):
    write_wav(tmp_path / "voice_following_distance.wav", Sound(np.full(RATE, 0.3, np.float32)))
    sound = RoadAlertSound("none", folder=tmp_path)
    assert sound.message(FOLLOWING_DISTANCE).duration_s > 1.4
    assert sound.message(ROLLING_STOP).duration_s < 0.6  # no recording: the tone
    assert "your recording" in sound.describe(FOLLOWING_DISTANCE)


def test_a_following_event_says_it_sounds():
    e = FollowingEvent(1, 10.0)
    assert e.kind == FOLLOWING_DISTANCE and e.severity == "warning"
    r = e.record()
    assert r["severity"] == "warning" and r["alerts"] == ["sound"]
    assert "recorded only" not in e.line()


def test_the_road_book_names_what_sounds():
    book = RoadEventBook()
    book.add(HarshEvent(1, HARSH_BRAKE, 10.0, 11.0, 0.5, 70, 10, 10.2))
    book.add(FollowingEvent(1, 20.0))
    assert book.summary().endswith("- FOLLOWING_DISTANCE sounds, the others recorded only)")
    book.add(StopEvent(1, 30.0, 35.0, 9.0, 24.0, 10.0, 6, 0.9))
    text = book.summary()
    assert "FOLLOWING_DISTANCE and ROLLING_STOP sound, the others recorded only)" in text


def test_tailgating_in_a_drive_sounds_once_and_gets_its_clips(tmp_path, capsys, monkeypatch):
    """A simulated drive has no real car ahead: one event is started at 6 s, then everything
    that follows is the real code - the road number, the sound, the clips, the files."""
    said = []
    monkeypatch.setattr(RoadAlertSound, "message", lambda self, kind="": said.append(kind))
    real = road_lane.LiveRoad.take

    def take(self, speed, t=None):
        lines = real(self, speed, t)
        if t is not None and t > 6.0 and not self.rule.events:
            self.rule.events.append(FollowingEvent(1, t))
            lines.append(f"  {t:7.2f} s   road: FOLLOWING_DISTANCE started (0.70 s gap)")
        return lines

    monkeypatch.setattr(road_lane.LiveRoad, "take", take)
    prefix = tmp_path / "rec" / "drive9"
    code = driver_monitor.main(
        ["--simulated", "--vehicle", "scripted", "--audio", "none", "--seconds", "14",
         "--prefix", str(prefix), "--road", "on", "--road-min-free-gb", "0",
         "--clip-before", "2", "--clip-after", "2"]
    )  # fmt: skip
    out = capsys.readouterr().out
    assert code in (0, 1)
    assert "Tailgating    : FOLLOWING_DISTANCE sounds - tone (tone only)" in out
    assert "road: R1 = FOLLOWING_DISTANCE (sound)" in out and said == [FOLLOWING_DISTANCE]
    assert "clip: FOLLOWING_DISTANCE (#R1)" in out
    records = [json.loads(x) for x in
               prefix.with_name("drive9_road_events.jsonl").read_text().splitlines()]  # fmt: skip
    assert records[0]["condition"] == FOLLOWING_DISTANCE and records[0]["severity"] == "warning"
