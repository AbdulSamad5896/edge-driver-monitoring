"""Tests for dms.make_sounds: the status table, the Mac script (run with a pretend `say`),
espeak-ng (pretend), and the preview files."""

import os
import shutil
import subprocess
import sys

import pytest

from dms import make_sounds
from dms.alert_sounds import SoundPack, voice_file
from dms.driver_state import Condition
from dms.wav_audio import pulse, write_wav

# A pretend macOS `say`: checks the options the script uses, writes a WAV whose length
# grows with the sentence, and logs its arguments.
PRETEND_SAY = """#!{python}
import sys, os
sys.path.insert(0, {src!r})
from dms.wav_audio import pulse, write_wav
args = sys.argv[1:]
assert "--file-format=WAVE" in args and "--data-format=LEI16@22050" in args, args
out = args[args.index("-o") + 1]
text = args[-1]
open(os.environ["SAY_LOG"], "a").write(" ".join(args) + "\\n")
write_wav(out, pulse(200, 0.06 * len(text)))
"""


@pytest.fixture
def pretend_say(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    say = bin_dir / "say"
    src = os.path.join(os.path.dirname(make_sounds.__file__), "..")
    say.write_text(PRETEND_SAY.format(python=sys.executable, src=os.path.abspath(src)))
    say.chmod(0o755)
    return bin_dir


@pytest.mark.skipif(shutil.which("sh") is None, reason="needs a POSIX shell")
def test_the_mac_script_makes_every_voice_file(tmp_path, pretend_say):
    script = tmp_path / "make_voices.sh"
    script.write_text(make_sounds.mac_script())
    env = dict(
        os.environ,
        PATH=f"{pretend_say}:{os.environ['PATH']}",
        SAY_LOG=str(tmp_path / "say.log"),
        VOICE="Samantha",
    )
    done = subprocess.run(
        ["sh", str(script)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "Made 9 voice files in dms_voices/"
    pack = SoundPack.load(tmp_path / "dms_voices")
    assert pack.missing_voices == [] and pack.problems == []
    log = (tmp_path / "say.log").read_text().splitlines()
    assert all(line.startswith("-v Samantha ") for line in log)
    assert any(line.endswith("Wake up! Wake up!") for line in log)  # the quoting survived


def test_the_status_table_shows_what_is_missing(tmp_path):
    write_wav(tmp_path / voice_file(Condition.PHONE_USE), pulse(200, 1.5))
    text = make_sounds.status_report(SoundPack.load(tmp_path))
    assert "Voices        : 1 of 9 found" in text
    assert "voice_phone_use.wav              1.5 s" in text
    assert "voice_sleep.wav                missing" in text
    assert '"Wake up! Wake up!"' in text
    assert "Problems      : none" in text


def test_espeak_makes_only_the_missing_voices(tmp_path):
    mine = write_wav(tmp_path / voice_file(Condition.SLEEP), pulse(200, 1.0))
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        write_wav(command[command.index("-w") + 1], pulse(150, 1.0))
        return subprocess.CompletedProcess(command, 0)

    made, kept = make_sounds.espeak_voices(tmp_path, run, which=lambda name: "/usr/bin/espeak-ng")
    assert kept == [mine] and len(made) == 8  # your own recording is never replaced
    assert calls[0][:5] == ["/usr/bin/espeak-ng", "-v", "en-us", "-s", "160"]
    with pytest.raises(FileNotFoundError, match="sudo apt install espeak-ng"):
        make_sounds.espeak_voices(tmp_path, run, which=lambda name: None)


def test_the_preview_writes_every_alert_and_a_demo(tmp_path):
    pack = SoundPack.load(tmp_path / "sounds")
    files = make_sounds.write_preview(pack, tmp_path / "preview")
    names = {f.name for f in files}
    assert len(files) == 3 + 30 + 1
    assert {"tone_warning.wav", "critical_sleep.wav", "all_alerts.wav"} <= names


def test_main(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert make_sounds.main(["--mac-script", "make_voices.sh", "--preview", "preview"]) == 0
    out = capsys.readouterr().out
    assert "Wrote make_voices.sh" in out and "Wrote 34 files into preview/" in out
    assert (tmp_path / "make_voices.sh").read_text().startswith("#!/bin/sh")
    assert make_sounds.main([]) == 0
    assert "Next: python -m dms.make_sounds --mac-script" in capsys.readouterr().out
    # espeak-ng "missing": a program name that exists nowhere. (Patching shutil.which did
    # not reach espeak_voices, whose default argument keeps the real which - so on a Pi
    # WITH espeak-ng this test made voices and failed. Fixed in 0.9.3.)
    monkeypatch.setattr("dms.make_sounds.ESPEAK", "no-such-program-espeak-ng")
    assert make_sounds.main(["--espeak"]) == 1
    with pytest.raises(SystemExit):
        make_sounds.main(["--lead-in", "-1"])
