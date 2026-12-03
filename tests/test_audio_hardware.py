"""Hardware test: one short beep on the real speaker (Stage 7).

Skipped unless DMS_AUDIO_TEST=1, because it makes a sound - you do not want pytest beeping
in the car every time it runs:

    DMS_AUDIO_TEST=1 pytest tests/test_audio_hardware.py -rs
"""

import os
import time

import pytest

from dms.alert_sounds import SoundPack
from dms.audio_output import CommandOutput, find_player
from dms.driver_state import Condition
from dms.event_rules import Severity

WANTED = os.environ.get("DMS_AUDIO_TEST") == "1"


@pytest.mark.hardware
@pytest.mark.skipif(not WANTED, reason="set DMS_AUDIO_TEST=1 to play a beep on the speaker")
def test_the_speaker_plays_a_tone(tmp_path):
    player = find_player()
    assert player is not None, "no player installed - sudo apt install pulseaudio-utils"
    clip = SoundPack.load(tmp_path).clip(Condition.SMOKING, Severity.WARNING)
    with CommandOutput(player) as output:
        playback = output.play(clip)
        end = time.monotonic() + clip.duration_s + 3
        while not playback.done() and time.monotonic() < end:
            time.sleep(0.01)
        assert playback.done(), "the player did not finish"
        assert playback.error() is None, playback.error()
