"""Your own settings, in a file: config/dms_settings.json (calibration update).

Every threshold of Stages 3 and 4 lives in MonitorSettings (driver_state.py) with a default
value. Until now, changing one meant editing Python. This module reads and writes a small
JSON file that holds only the values that DIFFER from the defaults:

    {
      "about": {"made_by": "dms.calibrate", "date": "2026-10-24 17:05", ...},
      "attention": {"start_neutral_yaw_deg": 3.1, "yaw_limit_deg": 33.0},
      "eyes": {"eye_mode": "wider", "close_ratio": 0.6, "default_open_ear": 0.22},
      "behaviours": {"ignore": [{"kind": "phone", "box": [0.07, 0.62, 0.21, 0.93]}]}
    }

dms.calibrate writes it; driver_monitor reads it (--settings). You may also change a value
by hand in VS Code - the file is checked when it is read: a misspelt name or a wrong type
stops the program with a message that says which line, instead of being silently ignored.

JSON (JavaScript Object Notation) is plain text: {} holds names and values, [] a list,
strings in double quotes, numbers as they are, null for "nothing".
"""

from __future__ import annotations

import dataclasses
import difflib
import json
import types
import typing
from pathlib import Path

from dms.behaviours import IgnoreZone
from dms.driver_state import MonitorSettings

DEFAULT_PATH = Path("config/dms_settings.json")
ABOUT = "about"  # a free section for notes: who made the file, when, what was measured


class SettingsError(Exception):
    """The settings file cannot be used - with the reason, and where in the file."""


def load_settings(path: Path) -> tuple[MonitorSettings, dict[str, object]]:
    """The settings in the file, on top of the defaults - and its "about" section."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise SettingsError(f"{path} not found - run python -m dms.calibrate first") from error
    except json.JSONDecodeError as error:  # the line and column of the first mistake
        raise SettingsError(
            f"{path} line {error.lineno}, column {error.colno}: not valid JSON - {error.msg}"
        ) from error
    if not isinstance(data, dict):
        raise SettingsError(f"{path}: the file must hold one {{...}} object")
    about = data.pop(ABOUT, {})
    try:
        settings = apply(MonitorSettings(), data, "")
    except (TypeError, ValueError) as error:  # a setting's own check, e.g. eye_mode
        raise SettingsError(f"{path}: {error}") from error
    return settings, about if isinstance(about, dict) else {}


def save_settings(path: Path, settings: MonitorSettings, about: dict[str, object]) -> Path:
    """Write the values that differ from the defaults (and the notes) as readable JSON."""
    data: dict[str, object] = {ABOUT: about}
    data.update(differences(settings, MonitorSettings()))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def differences(value: object, default: object) -> dict[str, object]:
    """The fields of a settings dataclass that differ from `default`, as plain JSON data."""
    out: dict[str, object] = {}
    for f in dataclasses.fields(value):
        mine, theirs = getattr(value, f.name), getattr(default, f.name)
        if mine == theirs:
            continue
        if dataclasses.is_dataclass(mine) and not isinstance(mine, IgnoreZone):
            out[f.name] = differences(mine, theirs)
        else:
            out[f.name] = to_json(mine)
    return out


def to_json(value: object) -> object:
    """A settings value as JSON data: tuples become lists, IgnoreZones small objects."""
    if isinstance(value, IgnoreZone):
        return {"kind": value.kind, "box": [round(v, 4) for v in value.box]}
    if isinstance(value, tuple):
        return [to_json(v) for v in value]
    if isinstance(value, float):
        return round(value, 4)
    return value


def apply(base: object, data: dict[str, object], where: str) -> object:
    """A copy of the dataclass `base` with the values in `data` - each one checked."""
    if not isinstance(data, dict):
        raise SettingsError(f"{where or 'the file'} must be a {{...}} object")
    hints = typing.get_type_hints(type(base))  # the real types, not the annotation text
    names = [f.name for f in dataclasses.fields(base)]
    changes = {}
    for name, raw in data.items():
        here = f"{where}.{name}" if where else name
        if name not in names:
            close = difflib.get_close_matches(name, names, n=1)
            hint = f" - did you mean {close[0]!r}?" if close else ""
            raise SettingsError(f"unknown setting {here!r}{hint}")
        current = getattr(base, name)
        if dataclasses.is_dataclass(current):
            changes[name] = apply(current, raw, here)
        else:
            changes[name] = convert(raw, hints[name], here)
    return dataclasses.replace(base, **changes)


def convert(raw: object, kind: object, where: str) -> object:
    """Check one JSON value against the field's type, and turn it into that type."""
    origin, args = typing.get_origin(kind), typing.get_args(kind)
    if origin in (typing.Union, types.UnionType):  # "float | None"
        if raw is None and type(None) in args:
            return None
        (inner,) = [a for a in args if a is not type(None)]
        return convert(raw, inner, where)
    if kind is float:
        if isinstance(raw, bool) or not isinstance(raw, int | float):
            raise SettingsError(f"{where} must be a number, not {raw!r}")
        return float(raw)
    if kind is int:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise SettingsError(f"{where} must be a whole number, not {raw!r}")
        return raw
    if kind is str:
        if not isinstance(raw, str):
            raise SettingsError(f"{where} must be text in double quotes, not {raw!r}")
        return raw
    if kind is bool:
        if not isinstance(raw, bool):
            raise SettingsError(f"{where} must be true or false, not {raw!r}")
        return raw
    if origin is tuple and args and args[0] is IgnoreZone:  # the ignore zones
        if not isinstance(raw, list):
            raise SettingsError(f"{where} must be a [...] list")
        return tuple(ignore_zone(item, f"{where}[{n}]") for n, item in enumerate(raw))
    raise SettingsError(f"{where}: this setting cannot be read from a file")


def ignore_zone(raw: object, where: str) -> IgnoreZone:
    """{"kind": "phone", "box": [x1, y1, x2, y2]} with fractions 0 to 1, x1 < x2, y1 < y2."""
    if not isinstance(raw, dict) or set(raw) != {"kind", "box"}:
        raise SettingsError(f'{where} must be {{"kind": ..., "box": [x1, y1, x2, y2]}}')
    kind, box = raw["kind"], raw["box"]
    if kind not in ("phone", "cigarette"):
        raise SettingsError(f'{where}.kind must be "phone" or "cigarette", not {kind!r}')
    numbers = isinstance(box, list) and len(box) == 4
    numbers = numbers and all(isinstance(v, int | float) and 0 <= v <= 1 for v in box)
    if not numbers or not (box[0] < box[2] and box[1] < box[3]):
        raise SettingsError(f"{where}.box must be 4 fractions x1 < x2, y1 < y2 between 0 and 1")
    return IgnoreZone(kind, tuple(float(v) for v in box))


def describe(path: Path | None, about: dict[str, object]) -> str:
    """One line for the start-up and the report."""
    if path is None:
        return "built-in defaults (no settings file)"
    made = about.get("made_by", "by hand")
    date = about.get("date")
    return f"{path} ({made}{', ' + str(date) if date else ''})"
