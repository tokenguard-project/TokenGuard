"""Install TokenGuard as a named hook in Antigravity's global configuration."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.harness.user_plugin.host_contracts import HostInstallStatus
from src.harness.user_plugin.host_metadata import default_host_config_path, get_host_metadata

__all__ = ["AntigravityInstallation"]

_METADATA = get_host_metadata("antigravity")
_HOOK_NAME = "tokenguard"
_TOOL_EVENTS = frozenset({"PreToolUse", "PostToolUse"})
_HOST_ARGUMENT = re.compile(r"(?:^|\s)--host\s+antigravity(?=$|[\s)])")
_JSON_WHITESPACE = re.compile(r"[ \t\r\n]*")


def _read_bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant {value}")


def _parse_config(path: Path, original: bytes) -> tuple[str, dict[str, Any]]:
    try:
        source = original.decode("utf-8")
        document = json.loads(
            source.removeprefix("\ufeff"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(document, dict):
        raise ValueError(f"JSON config {path} must contain an object")
    return source, document


def _edit_named_hook(source: str, entry: dict[str, Any] | None) -> str:
    """Edit a validated JSON object while retaining the text of unrelated members."""
    newline = "\r\n" if "\r\n" in source else "\n"
    replacement = (
        json.dumps(entry, ensure_ascii=False, indent=2).replace("\n", newline + "  ")
        if entry is not None
        else None
    )
    decode = json.JSONDecoder().raw_decode

    def skip_whitespace(offset: int) -> int:
        return _JSON_WHITESPACE.match(source, offset).end()

    opening = skip_whitespace(int(source.startswith("\ufeff")))
    previous_end = opening + 1
    key_start = skip_whitespace(previous_end)
    while source[key_start] != "}":
        key, key_end = decode(source, key_start)
        value_start = skip_whitespace(skip_whitespace(key_end) + 1)
        _, value_end = decode(source, value_start)
        separator = skip_whitespace(value_end)
        last_member = source[separator] == "}"
        if key == _HOOK_NAME:
            if replacement is not None:
                return source[:value_start] + replacement + source[value_end:]
            if previous_end > opening + 1 or last_member:
                return source[:previous_end] + source[value_end:]
            return source[:key_start] + source[separator + 1:]
        previous_end = value_end
        if last_member:
            break
        key_start = skip_whitespace(separator + 1)

    if replacement is None:
        return source
    comma = "," if previous_end > opening + 1 else ""
    member = f'{comma}{newline}  "{_HOOK_NAME}": {replacement}'
    return source[:previous_end] + member + source[previous_end:]


def _require_unchanged(path: Path, original: bytes | None) -> None:
    if _read_bytes(path) != original:
        raise OSError(f"Hook configuration changed during update: {path}")


def _atomic_write_bytes(path: Path, content: bytes, *, original: bytes | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    )
    temp_path = Path(handle.name)
    try:
        with handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if original is not None:
            shutil.copymode(path, temp_path)
        _require_unchanged(path, original)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _entry_digest(entry: Any) -> str:
    return _digest(json.dumps(entry, sort_keys=True, separators=(",", ":")).encode("ascii"))


def _commands(value: Any) -> Iterator[Any]:
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "command":
                yield item
            else:
                yield from _commands(item)
    elif isinstance(value, list):
        for item in value:
            yield from _commands(item)


def _is_owned_command(command: Any) -> bool:
    if not isinstance(command, str):
        return False
    return _HOOK_NAME in command.casefold() or (
        (
            "_hook" in command
            or "hook_client.py" in command.casefold()
            or "-S -I -X utf8" in command
        )
        and _HOST_ARGUMENT.search(command) is not None
    )


def _make_entry(command: str) -> dict[str, Any]:
    entry: dict[str, Any] = {"enabled": True}
    for event in _METADATA.hook_events:
        handlers = [{"type": "command", "command": command, "timeout": 10}]
        entry[event] = [{"matcher": "*", "hooks": handlers}] if event in _TOOL_EVENTS else handlers
    return entry


def _valid_handlers(handlers: Any) -> bool:
    return isinstance(handlers, list) and bool(handlers) and all(
        isinstance(handler, dict)
        and handler.get("type", "command") == "command"
        and isinstance(handler.get("command"), str)
        and bool(handler["command"].strip())
        and type(handler.get("timeout", 30)) is int
        and handler.get("timeout", 30) > 0
        and "matcher" not in handler
        and "hooks" not in handler
        for handler in handlers
    )


def _valid_event(event: str, handlers: Any) -> bool:
    if event not in _TOOL_EVENTS:
        return _valid_handlers(handlers)
    return isinstance(handlers, list) and bool(handlers) and all(
        isinstance(group, dict)
        and isinstance(group.get("matcher"), str)
        and _valid_handlers(group.get("hooks"))
        for group in handlers
    )


class AntigravityInstallation:
    """Manage TokenGuard's Antigravity hook registration and install record."""

    host_id = _METADATA.host_id

    def default_config_path(self, home: Path | None = None) -> Path:
        return default_host_config_path(self.host_id, home)

    def detect(self, home: Path | None = None) -> bool:
        gemini = (Path.home() if home is None else home) / ".gemini"
        return any(
            (gemini / name).exists()
            for name in ("antigravity-cli", "antigravity", "antigravity-ide", "config")
        ) or shutil.which("agy") is not None

    def install(
        self,
        *,
        hook_command: str,
        config_path: Path | None = None,
        home: Path | None = None,
        backup_dir: Path | None = None,
    ) -> dict[str, Any]:
        target = (config_path or self.default_config_path(home)).absolute()
        if not isinstance(hook_command, str) or not hook_command.strip():
            raise ValueError("hook_command must be a non-empty string")
        original = _read_bytes(target)
        if original is None:
            source, document = "{\n}\n", {}
        else:
            source, document = _parse_config(target, original)
        if _HOOK_NAME in document and not any(
            _is_owned_command(command) for command in _commands(document[_HOOK_NAME])
        ):
            raise ValueError(
                f"Ownership conflict in {target}: {_HOOK_NAME!r} is not TokenGuard-owned"
            )

        entry = _make_entry(hook_command)
        entry_digest = _entry_digest(entry)
        backup_path = None
        if original is not None and _entry_digest(document.get(_HOOK_NAME)) == entry_digest:
            updated = original
        else:
            updated = _edit_named_hook(source, entry).encode("utf-8")
            if original is not None and backup_dir is not None:
                backup_path = backup_dir.absolute() / f"{target.name}.tokenguard.bak.{uuid4().hex}"
                _atomic_write_bytes(backup_path, original)
            _atomic_write_bytes(target, updated, original=original)
        return {
            "host": self.host_id,
            "config_path": str(target),
            "registration_kind": _METADATA.registration_kind,
            "existed_before": original is not None,
            "pre_install_digest": _digest(original) if original is not None else None,
            "post_install_digest": _digest(updated),
            "entry_digest": entry_digest,
            "backup_path": str(backup_path) if backup_path is not None else None,
            "command": hook_command,
        }

    def uninstall(
        self,
        *,
        config_path: Path | None = None,
        home: Path | None = None,
        record: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        target = (config_path or self.default_config_path(home)).absolute()
        absent = {"removed": False, "status": "absent"}
        review = {"removed": False, "status": "manual_review_required"}
        original = _read_bytes(target)
        if original is None:
            return absent

        if record and (
            record.get("host", self.host_id) != self.host_id
            or record.get("config_path", str(target)) != str(target)
        ):
            record = None
        if record and record.get("post_install_digest") == _digest(original):
            if record.get("existed_before") is False:
                _require_unchanged(target, original)
                target.unlink(missing_ok=True)
                return {"removed": True, "status": "removed"}
            if record.get("backup_path"):
                try:
                    backup = _read_bytes(Path(record["backup_path"]))
                except OSError:
                    backup = None
                pre_install_digest = record.get("pre_install_digest")
                if backup is not None and (
                    pre_install_digest is None or pre_install_digest == _digest(backup)
                ):
                    _atomic_write_bytes(target, backup, original=original)
                    return {"removed": True, "status": "restored"}

        try:
            source, document = _parse_config(target, original)
        except ValueError:
            return review
        if _HOOK_NAME not in document:
            return absent
        entry = document[_HOOK_NAME]
        matches_record = record and record.get("entry_digest") == _entry_digest(entry)
        commands = list(_commands(entry))
        if not matches_record and not (commands and all(map(_is_owned_command, commands))):
            return review
        updated = _edit_named_hook(source, None).encode("utf-8")
        _atomic_write_bytes(target, updated, original=original)
        return {"removed": True, "status": "removed"}

    def verify(
        self, *, config_path: Path | None = None, home: Path | None = None
    ) -> HostInstallStatus:
        target = (config_path or self.default_config_path(home)).absolute()
        detected = self.detect(home)
        errors = [] if detected else ["Antigravity installation indicators are missing"]
        installed = False
        try:
            original = _read_bytes(target)
            if original is None:
                errors.append(f"Hook config is missing: {target}")
            else:
                _, document = _parse_config(target, original)
                entry = document.get(_HOOK_NAME)
                installed = isinstance(entry, dict)
                if not installed:
                    errors.append("tokenguard named hook is missing or invalid")
                else:
                    if entry.get("enabled", True) is not True:
                        errors.append("tokenguard enabled must be true")
                    for event in _METADATA.hook_events:
                        if not _valid_event(event, entry.get(event)):
                            errors.append(f"Missing or invalid tokenguard event: {event}")
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
        return HostInstallStatus(
            host=self.host_id,
            detected=detected,
            installed=installed,
            config_path=str(target),
            healthy=not errors,
            registration_kind=_METADATA.registration_kind,
            errors=tuple(errors),
        )
