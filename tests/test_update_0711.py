"""Automated tests for update 0.7.11's small changes (the belt network: test_belt_net.py)."""

import shutil
import subprocess
from pathlib import Path

from dms.behaviours import BehaviourSettings
from dms.speed_source import ObdSettings

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "start_drive.sh"


def fake_project(tmp_path: Path) -> Path:
    project = tmp_path / "proj"
    (project / "scripts").mkdir(parents=True)
    (project / ".venv" / "bin").mkdir(parents=True)
    (project / ".venv" / "bin" / "activate").write_text("")
    (project / "logs").mkdir()
    shutil.copy(SCRIPT, project / "scripts" / "start_drive.sh")
    return project


def test_a_drive_name_is_used_only_once(tmp_path):
    """drive19 ran twice: the second run's pictures went into the first run's folders."""
    project = fake_project(tmp_path)
    (project / "logs" / "drive19.txt").write_text("the first drive 19")
    done = subprocess.run(
        ["bash", "scripts/start_drive.sh", "drive19"], cwd=project, capture_output=True, text=True
    )
    assert done.returncode == 1 and "already used" in done.stdout
    assert (project / "logs" / "drive19.txt").read_text() == "the first drive 19"  # untouched


def test_the_obd_reset_comes_every_10_seconds():
    """Drive 19: the 20 s reset brought the speed back 24 s after "car off"."""
    assert ObdSettings().off_reset_s == 10.0


def test_once_worn_a_missing_belt_must_last_20_seconds():
    """Drive 16: an arm across the chest hid the strap 10-15 s - not an unbuckling."""
    evidence = BehaviourSettings().belt_worn_evidence
    assert (evidence.window_s, evidence.on_fraction) == (20.0, 0.85)
