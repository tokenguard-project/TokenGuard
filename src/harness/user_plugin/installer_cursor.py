"""Install and remove TokenGuard's user-level Cursor hooks."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.harness.user_plugin.host_contracts import HostInstallStatus
from src.harness.user_plugin.host_metadata import default_host_config_path, get_host_metadata

__all__ = ["CURSOR_MANAGED_EVENTS", "CursorInstallation"]

_CURSOR = get_host_metadata("cursor")
CURSOR_MANAGED_EVENTS = _CURSOR.hook_events
DEFAULT_CURSOR_HOOK_TIMEOUT_S = 10
# Cursor's first Get-Content uses the system code page in Windows PowerShell.
# Its pipeline preserves PSPath, which lets us reread the original UTF-8 bytes.
CURSOR_POWERSHELL_STDIN = (
    "ForEach-Object { if ($_.PSPath) { Get-Content -LiteralPath $_.PSPath "
    "-Raw -Encoding UTF8 } else { $_ } } | "
)
_SPECIFIC_EVENTS = (
    "beforeShellExecution",
    "afterShellExecution",
    "beforeMCPExecution",
    "afterMCPExecution",
    "beforeReadFile",
    "afterFileEdit",
)
_SHELL_OPERATORS = "();|&<>"
_POWERSHELL_LITERAL = re.compile(r"'(?:[^']|'')*'")


def _read_optional(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant {value}")


def _parse_config(raw: bytes, path: Path) -> dict[str, Any]:
    try:
        data = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except ValueError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Cursor config {path} must contain an object")
    version = data.get("version", 1)
    if type(version) is not int or version != 1:
        raise ValueError(f"Unsupported Cursor hooks version in {path}: {version!r}")
    if not isinstance(data.get("hooks"), dict):
        raise ValueError(f"Cursor hooks in {path} must be an object")
    return data


def _encode_config(data: dict[str, Any]) -> bytes:
    return (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _atomic_write(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile(
        mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    )
    temp_path = Path(temp.name)
    try:
        with temp:
            temp.write(raw)
            temp.flush()
            os.fsync(temp.fileno())
        if path.exists():
            shutil.copymode(path, temp_path)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def _recorded_command(record: Mapping[str, Any] | None, path: Path) -> str | None:
    if (
        record is None
        or record.get("host") not in (None, _CURSOR.host_id)
        or record.get("config_path") not in (None, str(path))
    ):
        return None
    command = record.get("command")
    return command if isinstance(command, str) else None


def _is_owned(handler: Any, *, recorded_command: str | None = None) -> bool:
    if not isinstance(handler, dict) or handler.get("type") == "prompt":
        return False
    command = handler.get("command")
    if not isinstance(command, str):
        return False
    if command == recorded_command:
        return True

    command = command.strip().removeprefix(CURSOR_POWERSHELL_STDIN)
    if command.startswith("& "):
        # Translate PowerShell's doubled quotes before tokenizing the invocation.
        command = _POWERSHELL_LITERAL.sub(
            lambda match: shlex.quote(match[0][1:-1].replace("''", "'")), command[2:]
        )
    elif command.startswith("(") and command.endswith(")"):
        command = command[1:-1]  # Legacy Windows installer grouping.

    lexer = shlex.shlex(command, posix=True, punctuation_chars=_SHELL_OPERATORS)
    lexer.whitespace_split = True
    lexer.commenters = ""
    lexer.escape = ""  # Preserve backslashes in legacy Windows paths.
    try:
        tokens = list(lexer)
    except ValueError:
        return False
    if not tokens or any(token and not token.strip(_SHELL_OPERATORS) for token in tokens):
        return False
    if ("--host", "cursor") not in zip(tokens, tokens[1:]):
        return False

    names = [token.replace("\\", "/").rsplit("/", 1)[-1].casefold() for token in tokens]
    return "hook_client.py" in names or (
        names[0] in {"tokenguard", "tokenguard.exe"} and tokens[1:2] == ["_hook"]
    )


class CursorInstallation:
    """Manage the generic TokenGuard handlers in Cursor's version 1 config."""

    host_id: str = _CURSOR.host_id

    def default_config_path(self, home: Path | None = None) -> Path:
        return default_host_config_path(self.host_id, home)

    def detect(self, home: Path | None = None) -> bool:
        return self.default_config_path(home).parent.exists() or any(
            shutil.which(cli) is not None for cli in ("cursor", *_CURSOR.native_cli_candidates)
        )

    def install(
        self,
        *,
        hook_command: str,
        config_path: Path | None = None,
        home: Path | None = None,
        backup_dir: Path | None = None,
        timeout_s: int | None = None,
        record: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Merge the handlers and return the rollback record for this installation."""
        path = (config_path or self.default_config_path(home)).expanduser().absolute()
        original = _read_optional(path)
        data = {"version": 1, "hooks": {}} if original is None else _parse_config(original, path)
        data["version"] = 1
        hooks = data["hooks"]
        timeout = DEFAULT_CURSOR_HOOK_TIMEOUT_S
        if timeout_s is not None:
            timeout = max(timeout, int(timeout_s))
        handler = {"command": hook_command, "timeout": timeout, "failClosed": False}
        recorded_command = _recorded_command(record, path) or hook_command

        for event in CURSOR_MANAGED_EVENTS:
            entries = hooks.get(event, [])
            if not isinstance(entries, list):
                raise ValueError(f"Cursor event {event} in {path} must contain an array")
            merged = []
            inserted = False
            for entry in entries:
                if _is_owned(entry, recorded_command=recorded_command) or entry == handler:
                    if not inserted:
                        merged.append(handler)
                        inserted = True
                else:
                    merged.append(entry)
            if not inserted:
                merged.append(handler)
            hooks[event] = merged

        installed = _encode_config(data)
        backup_path = None
        if original is not None and backup_dir is not None:
            backup_name = f"{path.name}.tokenguard.bak.{uuid4().hex}"
            backup_path = backup_dir.expanduser().absolute() / backup_name
            _atomic_write(backup_path, original)
        if installed != original:
            _atomic_write(path, installed)
        return {
            "host": self.host_id,
            "config_path": str(path),
            "registration_kind": _CURSOR.registration_kind,
            "existed_before": original is not None,
            "pre_install_digest": (
                hashlib.sha256(original).hexdigest() if original is not None else None
            ),
            "post_install_digest": hashlib.sha256(installed).hexdigest(),
            "backup_path": str(backup_path) if backup_path is not None else None,
            "command": hook_command,
            "events": CURSOR_MANAGED_EVENTS,
        }

    def uninstall(
        self,
        *,
        config_path: Path | None = None,
        home: Path | None = None,
        record: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Roll back an untouched file, or remove owned handlers from an edited file."""
        path = (config_path or self.default_config_path(home)).expanduser().absolute()
        current = _read_optional(path)
        if current is None:
            return {"removed": False, "status": "absent"}

        if (
            record is not None
            and record.get("host") in (None, self.host_id)
            and record.get("config_path") in (None, str(path))
            and record.get("post_install_digest") == hashlib.sha256(current).hexdigest()
        ):
            if record.get("existed_before") is False:
                path.unlink(missing_ok=True)
                return {"removed": True, "status": "deleted"}
            backup_path = record.get("backup_path")
            if backup_path:
                original = _read_optional(Path(backup_path))
                if original is not None and record.get("pre_install_digest") in (
                    None, hashlib.sha256(original).hexdigest()
                ):
                    _atomic_write(path, original)
                    return {"removed": True, "status": "restored"}

        data = _parse_config(current, path)
        hooks = data["hooks"]
        recorded_command = _recorded_command(record, path)
        removed = False
        for event, entries in list(hooks.items()):
            if not isinstance(entries, list):
                continue
            remaining = [
                entry for entry in entries
                if not _is_owned(entry, recorded_command=recorded_command)
            ]
            if len(remaining) == len(entries):
                continue
            removed = True
            if remaining:
                hooks[event] = remaining
            else:
                del hooks[event]

        if removed:
            _atomic_write(path, _encode_config(data))
        return {"removed": removed, "status": "removed" if removed else "not_installed"}

    def verify(
        self,
        *,
        config_path: Path | None = None,
        home: Path | None = None,
        record: Mapping[str, Any] | None = None,
    ) -> HostInstallStatus:
        path = (config_path or self.default_config_path(home)).expanduser().absolute()
        detected = self.detect(home)
        installed = False
        errors: list[str] = []
        warnings: list[str] = []
        if not detected:
            errors.append("Cursor was not detected")

        try:
            raw = path.read_bytes()
            data = _parse_config(raw, path)
        except FileNotFoundError:
            errors.append(f"Cursor hooks file is missing: {path}")
        except (ValueError, OSError) as exc:
            errors.append(str(exc))
        else:
            if "version" not in data:
                errors.append("Cursor hooks config must declare version 1")
            recorded_command = _recorded_command(record, path)
            owned = {
                event: [
                    entry for entry in entries
                    if _is_owned(entry, recorded_command=recorded_command)
                ]
                for event, entries in data["hooks"].items()
                if isinstance(entries, list)
            }
            installed = any(owned.values())
            for event in CURSOR_MANAGED_EVENTS:
                valid = False
                invalid_timeout = False
                for entry in owned.get(event, []):
                    timeout = entry.get("timeout")
                    if timeout is not None and not (
                        isinstance(timeout, (int, float))
                        and timeout >= DEFAULT_CURSOR_HOOK_TIMEOUT_S
                    ):
                        invalid_timeout = True
                    elif entry.get("failClosed") is False:
                        valid = True
                if invalid_timeout:
                    warnings.append(
                        f"{event} has a TokenGuard handler with an invalid timeout "
                        f"(minimum {DEFAULT_CURSOR_HOOK_TIMEOUT_S} seconds)"
                    )
                if not valid:
                    errors.append(
                        f"{event} is missing a TokenGuard handler with failClosed: false and a valid timeout"
                    )
            for event in _SPECIFIC_EVENTS:
                if owned.get(event):
                    warnings.append(f"Duplicate specific TokenGuard hook on {event}")

        return HostInstallStatus(
            host=self.host_id,
            detected=detected,
            installed=installed,
            config_path=str(path),
            healthy=not errors,
            registration_kind=_CURSOR.registration_kind,
            details={"warnings": tuple(warnings)},
            errors=tuple(errors),
        )
