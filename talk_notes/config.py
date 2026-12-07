"""User defaults for command-line options, read from a TOML file.

Keys are option names without the leading dashes (`llm`, `whisper-model`, `out`); a flag given on the
command line still wins. Options that only make sense per talk (`source`, `--name`, `--redo`) can't be set.
"""

import argparse
import os
import sys
import tomllib
from pathlib import Path

NOT_CONFIGURABLE = {"help", "source", "name", "redo"}


class ConfigError(Exception):
    """The config file can't be read or sets an option to an invalid value."""


def config_path() -> Path:
    """$TALK_NOTES_CONFIG, else config.toml in the platform's user config folder."""
    if env := os.environ.get("TALK_NOTES_CONFIG"):
        return Path(env).expanduser()
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "talk-notes" / "config.toml"


def apply_config(parser: argparse.ArgumentParser, path: Path) -> None:
    """Make the options set in `path` the parser's defaults. A missing file changes nothing."""
    if not path.is_file():
        return
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise ConfigError(f"cannot read {path}: {e}") from None
    actions = {a.dest: a for a in parser._actions if a.dest not in NOT_CONFIGURABLE}
    defaults = {}
    for key, value in data.items():
        action = actions.get(key.replace("-", "_"))
        if action is None:
            raise ConfigError(f"{path}: unknown option {key!r}")
        try:
            defaults[action.dest] = _convert(action, value)
        except (TypeError, ValueError) as e:
            raise ConfigError(f"{path}: {key}: {e}") from None
    parser.set_defaults(**defaults)


def _convert(action: argparse.Action, value: object) -> object:
    """`value` as the command line would have produced it for `action`."""
    if action.nargs == 0:  # a flag: --keep-media, --no-slides, --report/--no-report
        if not isinstance(value, bool):
            raise TypeError(f"expected true or false, got {value!r}")
        return value
    if isinstance(value, bool) or not isinstance(value, str | int | float):
        raise TypeError(f"expected a string or number, got {value!r}")
    if action.type is None and not isinstance(value, str):
        raise TypeError(f"expected a string, got {value!r}")
    if action.type is Path:
        value = Path(value).expanduser()
    elif action.type is not None:
        value = action.type(str(value))
    if action.choices is not None and value not in action.choices:
        raise ValueError(f"{value!r} is not one of {', '.join(map(str, action.choices))}")
    return value
