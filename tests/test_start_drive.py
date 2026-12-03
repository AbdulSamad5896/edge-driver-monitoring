"""The drive starter script (update 0.7.6): it must be valid bash, runnable, and complete."""

import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).parent.parent / "scripts" / "start_drive.sh"


def test_the_script_is_valid_bash_and_runnable():
    assert os.access(SCRIPT, os.X_OK)  # chmod +x: ./scripts/start_drive.sh works
    check = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
    assert check.returncode == 0, check.stderr  # -n: read it without running it


def test_the_script_holds_the_drive_options():
    text = SCRIPT.read_text()
    for option in ("--vehicle obd-usb", "--audio auto", "--object-every 2", "--preview"):
        assert option in text
    assert "nohup python -u -m dms.driver_monitor" in text and '"$@"' in text


def test_the_script_needs_a_name():
    run = subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True)
    assert run.returncode != 0 and "give the drive a name" in run.stderr
