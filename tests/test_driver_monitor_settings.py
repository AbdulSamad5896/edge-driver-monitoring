"""Automated tests for the calibration update inside dms.driver_monitor: the settings file
is found and used, a broken one stops the program, and the report shows the belt light."""

import json

from dms import driver_monitor as dm


def run(*extra):
    return dm.main(["--simulated", "--seconds", "1", "--no-files", *extra])


def test_without_a_file_the_built_in_defaults_are_used(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)  # no config/ folder here
    assert run() == 0
    out = capsys.readouterr().out
    assert "Settings      : built-in defaults (no settings file)" in out
    assert "Settings          : built-in defaults" in out  # the report


def test_the_default_file_is_found_by_itself(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "dms_settings.json").write_text(
        json.dumps({"about": {"made_by": "dms.calibrate", "date": "2026-10-24 17:05"},
                    "eyes": {"eye_mode": "wider"}})
    )  # fmt: skip
    assert run() == 0
    out = capsys.readouterr().out
    assert "Settings      : config/dms_settings.json (dms.calibrate, 2026-10-24 17:05)" in out
    assert run("--settings", "none") == 0  # and can be switched off
    assert "built-in defaults" in capsys.readouterr().out


def test_a_broken_settings_file_stops_the_program(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"eyes": {"eye_mod": "wider"}}))
    assert run("--settings", str(bad)) == 1
    assert "did you mean 'eye_mode'" in capsys.readouterr().err


def test_the_report_says_how_long_the_belt_could_be_judged(capsys):
    assert run("--settings", "none") == 0
    out = capsys.readouterr().out
    assert "Belt light        : judged " in out and "too dark 0 s" in out


def test_settings_choice():
    assert dm.settings_choice("none") is None
    assert str(dm.settings_choice("my.json")) == "my.json"
