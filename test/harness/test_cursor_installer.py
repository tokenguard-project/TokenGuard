"""Cursor hook schema, ownership, and lossless uninstall tests."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

from src.harness.user_plugin.host_contracts import HostInstallation
from src.harness.user_plugin.installer_cursor import CURSOR_MANAGED_EVENTS, CursorInstallation

COMMAND = "tokenguard _hook --host cursor"
EVENTS = (
    "sessionStart",
    "beforeSubmitPrompt",
    "preToolUse",
    "postToolUse",
    "postToolUseFailure",
    "subagentStart",
    "subagentStop",
    "stop",
    "sessionEnd",
)


def test_fresh_install_verifies_and_uninstall_deletes_file(tmp_path: Path) -> None:
    installer = CursorInstallation()
    assert isinstance(installer, HostInstallation)
    config = installer.default_config_path(tmp_path)
    assert config == tmp_path / ".cursor" / "hooks.json"

    record = installer.install(hook_command=COMMAND, home=tmp_path)
    assert CURSOR_MANAGED_EVENTS == EVENTS
    assert json.loads(config.read_bytes()) == {
        "version": 1,
        "hooks": {
            event: [{"command": COMMAND, "timeout": 10, "failClosed": False}]
            for event in EVENTS
        },
    }
    assert record == {
        "host": "cursor",
        "config_path": str(config),
        "registration_kind": "cursor_v1_hooks",
        "existed_before": False,
        "pre_install_digest": None,
        "post_install_digest": hashlib.sha256(config.read_bytes()).hexdigest(),
        "backup_path": None,
        "command": COMMAND,
        "events": EVENTS,
    }

    status = installer.verify(home=tmp_path)
    assert status.detected and status.installed and status.healthy
    assert status.registration_kind == "cursor_v1_hooks"
    assert status.config_path == str(config)
    assert not status.errors

    assert installer.uninstall(home=tmp_path, record=record)["removed"] is True
    assert not config.exists()
    assert installer.uninstall(home=tmp_path) == {"removed": False, "status": "absent"}


def test_merge_preserves_hook_order_and_restores_original_bytes(tmp_path: Path) -> None:
    installer = CursorInstallation()
    config = tmp_path / "custom-hooks.json"
    original = (
        b'{\r\n  "version": 1, "metadata": {"enabled": false},\r\n'
        b'  "hooks": { "afterFileEdit": [{"command":"format.cmd", "timeout":8}],\r\n'
        b'  "preToolUse":[{"command":"first.cmd","matcher":"Read"},'
        b'{"command":"tokenguard _hook --host cursor --state-dir C:/old"},'
        b'{"type":"prompt","prompt":"second hook"},'
        b'{"command":"other_hook --host cursor"},'
        b'{"command":"audit --name tokenguard --dir .cursor"},'
        b'{"command":"last.cmd"}] }\r\n}'
    )
    config.write_bytes(original)
    backup_dir = tmp_path / "backups"

    record = installer.install(hook_command=COMMAND, config_path=config, backup_dir=backup_dir)
    installed = config.read_bytes()
    merged = json.loads(installed)
    previous = json.loads(original)
    assert merged["metadata"] == previous["metadata"]
    assert merged["hooks"]["afterFileEdit"] == previous["hooks"]["afterFileEdit"]
    first, _, second, other_hook, audit_hook, last = previous["hooks"]["preToolUse"]
    assert merged["hooks"]["preToolUse"] == [
        first,
        {"command": COMMAND, "timeout": 10, "failClosed": False},
        second,
        other_hook,
        audit_hook,
        last,
    ]
    assert record["existed_before"] is True
    assert record["pre_install_digest"] == hashlib.sha256(original).hexdigest()
    backup = Path(record["backup_path"])
    assert backup.parent == backup_dir
    assert backup.read_bytes() == original

    installer.install(hook_command=COMMAND, config_path=config, backup_dir=backup_dir)
    assert config.read_bytes() == installed
    assert installer.uninstall(config_path=config, record=record)["removed"] is True
    assert config.read_bytes() == original


def test_edited_config_keeps_user_hooks_and_preexisting_empty_events(tmp_path: Path) -> None:
    installer = CursorInstallation()
    config = tmp_path / "hooks.json"
    config.write_bytes(b'{"version": 1, "hooks": {"afterFileEdit": []}}')
    record = installer.install(hook_command=COMMAND, config_path=config, backup_dir=tmp_path)
    edited = json.loads(config.read_bytes())
    user_hook = {"command": "audit.cmd", "matcher": "git", "failClosed": True}
    edited["hooks"]["beforeShellExecution"] = [user_hook, {"command": COMMAND}]
    edited["hooks"]["preToolUse"].append({"command": "keep.cmd"})
    edited["extra"] = "user setting"
    config.write_text(json.dumps(edited), encoding="utf-8")

    assert installer.uninstall(config_path=config, record=record)["removed"] is True
    assert json.loads(config.read_bytes()) == {
        "version": 1,
        "hooks": {
            "afterFileEdit": [],
            "preToolUse": [{"command": "keep.cmd"}],
            "beforeShellExecution": [user_hook],
        },
        "extra": "user setting",
    }


@pytest.mark.parametrize(
    "original",
    [
        b'{"version": ',
        b'{"version": 99, "hooks": {}}',
        b'{"version": true, "hooks": {}}',
        b'{"version": 1, "hooks": []}',
        b'{"version": 1, "hooks": {"preToolUse": {}}}',
        b'{"version": 1, "hooks": {}, "other": NaN}',
        b'{"version": 1, "hooks": {}, "hooks": {}}',
    ],
)
def test_invalid_config_refuses_to_write(tmp_path: Path, original: bytes) -> None:
    installer = CursorInstallation()
    config = installer.default_config_path(tmp_path)
    config.parent.mkdir()
    config.write_bytes(original)
    backup_dir = tmp_path / "backups"

    with pytest.raises(ValueError):
        installer.install(hook_command=COMMAND, home=tmp_path, backup_dir=backup_dir)

    assert config.read_bytes() == original
    assert not backup_dir.exists()
    status = installer.verify(home=tmp_path)
    assert not status.healthy
    assert status.errors


def test_atomic_replace_failure_leaves_original_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "hooks.json"
    original = b'{"version": 1, "hooks": {}}'
    config.write_bytes(original)

    def deny_replace(source: Path, destination: Path) -> None:
        assert source.parent == destination.parent == tmp_path
        assert destination == config
        assert source != destination
        raise PermissionError("test replacement failure")

    monkeypatch.setattr(os, "replace", deny_replace)
    with pytest.raises(PermissionError, match="test replacement failure"):
        CursorInstallation().install(hook_command=COMMAND, config_path=config)

    assert config.read_bytes() == original
    assert list(tmp_path.iterdir()) == [config]


def test_windows_command_round_trips_unchanged(tmp_path: Path) -> None:
    installer = CursorInstallation()
    command = r'("C:\Program Files\TokenGuard\tokenguard.exe" _hook --host cursor --state-dir "C:\用户\State Folder")'
    record = installer.install(hook_command=command, home=tmp_path)
    config = json.loads(installer.default_config_path(tmp_path).read_bytes())
    assert record["command"] == command
    assert all(config["hooks"][event][0]["command"] == command for event in EVENTS)
    assert installer.verify(home=tmp_path).healthy


@pytest.mark.parametrize("cli", ["cursor", "agent", "cursor-agent"])
def test_detects_cursor_launchers_on_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli: str
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: name if name == cli else None)
    assert CursorInstallation().detect(tmp_path)


def test_verify_warns_about_specific_hooks_and_requires_explicit_fail_open(tmp_path: Path) -> None:
    installer = CursorInstallation()
    config = installer.default_config_path(tmp_path)
    installer.install(hook_command=COMMAND, home=tmp_path)
    data = json.loads(config.read_bytes())
    data["hooks"]["beforeReadFile"] = [{"command": COMMAND}]
    data["hooks"]["afterFileEdit"] = [{"command": "format.cmd"}]
    config.write_text(json.dumps(data), encoding="utf-8")

    status = installer.verify(home=tmp_path)
    assert status.healthy
    assert len(status.details["warnings"]) == 1
    assert "beforeReadFile" in status.details["warnings"][0]

    data["hooks"]["preToolUse"][0]["failClosed"] = 0
    del data["hooks"]["sessionEnd"]
    config.write_text(json.dumps(data), encoding="utf-8")
    status = installer.verify(home=tmp_path)
    assert status.installed and not status.healthy
    assert any("preToolUse" in error for error in status.errors)
    assert any("sessionEnd" in error for error in status.errors)
