"""Runtime-mutable settings that outlive a backend restart.

The panel switch has to take effect on the next plugin query rather than on the
next backend start, so the endpoint mutates the live Settings object. This
module is the other half of that: the same value on disk, so a restart comes
back with the switch where the user left it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal, get_args

HermesContextMode = Literal["normal", "off", "override"]

_ALLOWED_MODES = frozenset(get_args(HermesContextMode))
_FILE_NAME = "runtime-settings.json"


def runtime_settings_path() -> Path:
    """Disk location of the runtime settings file (env override supported)."""
    data_dir = os.getenv("TOKEN_TOOL_DATA_DIR") or str(Path.home() / ".tokreduce")
    return Path(data_dir) / _FILE_NAME


def read_settings() -> dict:
    """Read the whole settings file as a dict, {} on any read/parse failure."""
    try:
        with open(runtime_settings_path(), encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, ValueError):
        return {}
    if not isinstance(payload, dict):
        return {}
    return payload


def read_hermes_context_mode(default: str = "normal") -> str:
    """Return the persisted mode, or `default` when missing/invalid. Never raises."""
    mode = read_settings().get("hermes_context_mode")
    if not isinstance(mode, str) or mode not in _ALLOWED_MODES:
        return default
    return mode


def write_hermes_context_mode(mode: str) -> None:
    """Persist the mode atomically, preserving any other keys in the file."""
    if not isinstance(mode, str) or mode not in _ALLOWED_MODES:
        raise ValueError(f"unknown hermes_context_mode: {mode!r}")
    path = runtime_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = read_settings()
    payload["hermes_context_mode"] = mode
    tmp_path = path.parent / (path.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)
