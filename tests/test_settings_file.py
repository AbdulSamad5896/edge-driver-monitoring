"""Automated tests for dms.settings_file: your settings in config/dms_settings.json."""

import json
from dataclasses import replace

import pytest

from dms.behaviours import IgnoreZone
from dms.driver_state import MonitorSettings
from dms.settings_file import (
    SettingsError,
    describe,
    differences,
    load_settings,
    save_settings,
)


def custom():
    s = MonitorSettings()
    return replace(
        s,
        attention=replace(s.attention, yaw_limit_deg=33.0, start_neutral_yaw_deg=4.5),
        eyes=replace(s.eyes, eye_mode="wider", close_ratio=0.6, open_ratio=0.8),
        behaviours=replace(
            s.behaviours,
            ignore=(IgnoreZone("phone", (0.1, 0.6, 0.2, 0.9)),),
            phone=replace(s.behaviours.phone, window_s=4.0),
        ),
    )


def write(tmp_path, data):
    path = tmp_path / "s.json"
    path.write_text(json.dumps(data) if not isinstance(data, str) else data)
    return path


def test_a_saved_file_reads_back_the_same_settings(tmp_path):
    path = save_settings(tmp_path / "config" / "dms_settings.json", custom(), {"made_by": "test"})
    settings, about = load_settings(path)
    assert settings == custom() and about == {"made_by": "test"}


def test_only_the_differences_are_written(tmp_path):
    path = save_settings(tmp_path / "s.json", custom(), {})
    data = json.loads(path.read_text())
    assert data["attention"] == {"yaw_limit_deg": 33.0, "start_neutral_yaw_deg": 4.5}
    assert data["behaviours"]["phone"] == {"window_s": 4.0}
    assert data["behaviours"]["ignore"] == [{"kind": "phone", "box": [0.1, 0.6, 0.2, 0.9]}]
    assert "yawn" not in data
    assert differences(MonitorSettings(), MonitorSettings()) == {}


def test_a_misspelt_name_says_what_was_meant(tmp_path):
    path = write(tmp_path, {"attention": {"yaw_limt_deg": 35}})
    with pytest.raises(SettingsError, match="unknown setting 'attention.yaw_limt_deg' - did you "
                       "mean 'yaw_limit_deg'"):  # fmt: skip
        load_settings(path)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"attention": {"yaw_limit_deg": "35"}}, "must be a number"),
        ({"eyes": {"eye_mode": 2}}, "must be text"),
        ({"eyes": {"eye_mode": "nearest"}}, "eye_mode must be one of"),
        ({"attention": 30}, "must be a {...} object"),
        ({"behaviours": {"ignore": [{"kind": "phone", "box": [0.5, 0.5, 0.2, 0.9]}]}}, "x1 < x2"),
        ({"behaviours": {"ignore": [{"kind": "cup", "box": [0, 0, 1, 1]}]}}, "phone"),
        ({"eyes": {"close_ratio": 0.9}}, "close_ratio < open_ratio"),
    ],
)
def test_wrong_values_are_refused_with_the_reason(tmp_path, data, message):
    with pytest.raises(SettingsError, match=message.replace("{", r"\{").replace("}", r"\}")):
        load_settings(write(tmp_path, data))


def test_null_clears_an_optional_value(tmp_path):
    settings, _ = load_settings(write(tmp_path, {"attention": {"start_neutral_yaw_deg": None}}))
    assert settings.attention.start_neutral_yaw_deg is None


def test_bad_json_says_where(tmp_path):
    path = write(tmp_path, '{\n  "eyes": {"eye_mode": "wider",}\n}')
    with pytest.raises(SettingsError, match="line 2"):
        load_settings(path)


def test_a_missing_file_says_how_to_make_one(tmp_path):
    with pytest.raises(SettingsError, match="dms.calibrate"):
        load_settings(tmp_path / "nothing.json")


def test_describe():
    assert describe(None, {}) == "built-in defaults (no settings file)"
    line = describe("config/dms_settings.json", {"made_by": "dms.calibrate", "date": "x"})
    assert line == "config/dms_settings.json (dms.calibrate, x)"
