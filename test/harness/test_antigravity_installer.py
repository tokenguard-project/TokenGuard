"""Named hook registration and lossless Antigravity config updates."""

import hashlib
import json
from pathlib import Path

import pytest

from src.harness.user_plugin.host_contracts import HostInstallation
from src.harness.user_plugin.installer_antigravity import AntigravityInstallation

COMMAND = 'tokenguard _hook --host antigravity --state-dir "test state"'
ORIGINAL_HOOKS = (
    b'{\r\n'
    b' "lint-checker": { "PostToolUse": [{"matcher":"run_command",'
    b'"hooks":[{"command":"lint.cmd"}]}] },\r\n'
    b' "safety-gate": {"enabled":false,"SessionStart":[{"command":"safety.cmd"}]}\r\n'
    b'}\r\n'
)


def test_fresh_install_verify_and_uninstall(tmp_path: Path) -> None:
    installer = AntigravityInstallation()
    assert isinstance(installer, HostInstallation)
    assert installer.host_id == "antigravity"
    path = installer.default_config_path(tmp_path)
    assert path == tmp_path / ".gemini" / "config" / "hooks.json"

    record = installer.install(hook_command=COMMAND, home=tmp_path, backup_dir=tmp_path / "backup")
    handler = {"type": "command", "command": COMMAND, "timeout": 10}
    assert json.loads(path.read_bytes()) == {
        "tokenguard": {
            "enabled": True,
            "SessionStart": [handler],
            "PreInvocation": [handler],
            "PreToolUse": [{"matcher": "*", "hooks": [handler]}],
            "PostToolUse": [{"matcher": "*", "hooks": [handler]}],
            "Stop": [handler],
        },
    }
    assert record == {
        "host": "antigravity",
        "config_path": str(path),
        "registration_kind": "antigravity_named_hook",
        "existed_before": False,
        "pre_install_digest": None,
        "post_install_digest": hashlib.sha256(path.read_bytes()).hexdigest(),
        "entry_digest": record["entry_digest"],
        "backup_path": None,
        "command": COMMAND,
    }
    assert len(record["entry_digest"]) == 64
    status = installer.verify(home=tmp_path)
    assert status.detected and status.installed and status.healthy
    assert status.config_path == str(path)
    assert status.registration_kind == "antigravity_named_hook"

    assert installer.uninstall(home=tmp_path, record=record)["removed"] is True
    assert not path.exists()
    assert installer.uninstall(home=tmp_path) == {"removed": False, "status": "absent"}


def test_merge_install_is_idempotent_and_uninstall_restores_bytes(tmp_path: Path) -> None:
    installer = AntigravityInstallation()
    path = tmp_path / "hooks.json"
    path.write_bytes(ORIGINAL_HOOKS)
    backup_dir = tmp_path / "backup"

    record = installer.install(hook_command=COMMAND, config_path=path, backup_dir=backup_dir)
    installed = path.read_bytes()
    hooks = json.loads(installed)
    assert record["existed_before"] is True
    assert record["pre_install_digest"] == hashlib.sha256(ORIGINAL_HOOKS).hexdigest()
    backup_path = Path(record["backup_path"])
    assert backup_path.parent == backup_dir
    assert backup_path.read_bytes() == ORIGINAL_HOOKS
    assert installed.startswith(ORIGINAL_HOOKS[: ORIGINAL_HOOKS.rindex(b"\r\n}")])
    assert {key: val for key, val in hooks.items() if key != "tokenguard"} == json.loads(
        ORIGINAL_HOOKS
    )

    repeat = installer.install(hook_command=COMMAND, config_path=path, backup_dir=backup_dir)
    assert repeat["post_install_digest"] == record["post_install_digest"]
    assert repeat["entry_digest"] == record["entry_digest"]
    assert path.read_bytes() == installed
    assert list(backup_dir.iterdir()) == [backup_path]
    assert installer.uninstall(config_path=path, record=record)["removed"] is True
    assert path.read_bytes() == ORIGINAL_HOOKS


def test_uninstall_preserves_user_edits(tmp_path: Path) -> None:
    installer = AntigravityInstallation()
    path = tmp_path / "hooks.json"
    path.write_bytes(ORIGINAL_HOOKS)
    record = installer.install(
        hook_command=COMMAND, config_path=path, backup_dir=tmp_path / "backup"
    )

    custom_hook = b'  "my-custom-hook" : { "Stop": [ { "command": "local.cmd" } ] },\r\n'
    installed = path.read_bytes()
    path.write_bytes(installed[:3] + custom_hook + installed[3:])
    expected = ORIGINAL_HOOKS[:3] + custom_hook + ORIGINAL_HOOKS[3:]

    assert installer.uninstall(config_path=path, record=record)["removed"] is True
    assert path.read_bytes() == expected


@pytest.mark.parametrize("already_owned", [False, True])
def test_uninstall_keeps_user_commands_inside_tokenguard(
    tmp_path: Path, already_owned: bool
) -> None:
    installer = AntigravityInstallation()
    path = tmp_path / "hooks.json"
    record = installer.install(hook_command=COMMAND, config_path=path)
    hooks = json.loads(path.read_bytes()) if already_owned else {"tokenguard": {"enabled": True}}
    hooks["tokenguard"].setdefault("Stop", []).append({"type": "command", "command": "local.cmd"})
    edited = json.dumps(hooks).encode()
    path.write_bytes(edited)

    assert installer.uninstall(config_path=path, record=record) == {
        "removed": False,
        "status": "manual_review_required",
    }
    assert path.read_bytes() == edited


def test_install_refuses_ownership_conflict(tmp_path: Path) -> None:
    installer = AntigravityInstallation()
    path = tmp_path / "hooks.json"
    original = b'{"tokenguard": {"SessionStart": [{"command": "my-check.cmd"}]}}'
    path.write_bytes(original)
    backup_dir = tmp_path / "backup"

    with pytest.raises(ValueError, match="[Oo]wnership conflict"):
        installer.install(hook_command=COMMAND, config_path=path, backup_dir=backup_dir)
    assert path.read_bytes() == original
    assert not backup_dir.exists()


@pytest.mark.parametrize(
    "original",
    [b"{bad JSON", b"[]", b"\xff", b'{"hook": NaN}', b'{"tokenguard": {}, "tokenguard": {}}'],
)
def test_install_refuses_invalid_or_ambiguous_json(tmp_path: Path, original: bytes) -> None:
    installer = AntigravityInstallation()
    path = tmp_path / "hooks.json"
    path.write_bytes(original)
    backup_dir = tmp_path / "backup"

    with pytest.raises(ValueError):
        installer.install(hook_command=COMMAND, config_path=path, backup_dir=backup_dir)
    assert not installer.verify(config_path=path, home=tmp_path).healthy
    assert installer.uninstall(config_path=path)["status"] == "manual_review_required"
    assert path.read_bytes() == original
    assert not backup_dir.exists()


def test_windows_hook_command_round_trips_and_updates_in_place(tmp_path: Path) -> None:
    installer = AntigravityInstallation()
    path = tmp_path / "hooks.json"
    command = (
        r'("C:\Program Files\星河\TokenGuard.exe" _hook --host antigravity '
        r'--state-dir "C:\Users\小明\Local State" --label "a \"quoted\" value")'
    )
    installer.install(hook_command=COMMAND, config_path=path)
    record = installer.install(hook_command=command, config_path=path)

    assert record["command"] == command
    entry = json.loads(path.read_bytes())["tokenguard"]
    for event in ("SessionStart", "PreInvocation", "Stop"):
        assert [handler["command"] for handler in entry[event]] == [command]
    for event in ("PreToolUse", "PostToolUse"):
        assert [handler["command"] for handler in entry[event][0]["hooks"]] == [command]
        assert len(entry[event]) == 1
    assert installer.uninstall(config_path=path)["removed"] is True
    assert json.loads(path.read_bytes()) == {}


def test_reinstall_repairs_handler_field_types(tmp_path: Path) -> None:
    installer = AntigravityInstallation()
    installer.install(hook_command=COMMAND, home=tmp_path)
    path = installer.default_config_path(tmp_path)
    hooks = json.loads(path.read_bytes())
    hooks["tokenguard"]["enabled"] = 1
    hooks["tokenguard"]["Stop"][0]["timeout"] = 3.0
    path.write_text(json.dumps(hooks), encoding="utf-8")

    assert not installer.verify(home=tmp_path).healthy
    installer.install(hook_command=COMMAND, home=tmp_path)
    assert installer.verify(home=tmp_path).healthy


def test_install_refuses_to_replace_an_intervening_user_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installer = AntigravityInstallation()
    path = tmp_path / "hooks.json"
    path.write_bytes(ORIGINAL_HOOKS)
    user_edit = b'{"custom": {"enabled": false}}'

    def edit_during_write(_descriptor: int) -> None:
        path.write_bytes(user_edit)

    monkeypatch.setattr("os.fsync", edit_during_write)
    with pytest.raises(OSError, match="changed"):
        installer.install(hook_command=COMMAND, config_path=path)
    assert path.read_bytes() == user_edit
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("backup_missing", [True, False])
def test_uninstall_with_unusable_backup_preserves_other_hooks(
    tmp_path: Path, backup_missing: bool
) -> None:
    installer = AntigravityInstallation()
    path = tmp_path / "hooks.json"
    path.write_bytes(ORIGINAL_HOOKS)
    record = installer.install(
        hook_command=COMMAND, config_path=path, backup_dir=tmp_path / "backup"
    )
    backup = Path(record["backup_path"])
    if backup_missing:
        backup.unlink()
    else:
        backup.write_bytes(b"{}")

    assert installer.uninstall(config_path=path, record=record)["removed"] is True
    assert path.read_bytes() == ORIGINAL_HOOKS


def test_uninstall_owned_hook_at_start_of_object(tmp_path: Path) -> None:
    installer = AntigravityInstallation()
    path = tmp_path / "hooks.json"
    remainder = b' "another-hook": { "Stop": [] }\r\n}\r\n'
    path.write_bytes(
        b'{"token\\u0067uard": {"Stop": [{"command": "runner _hook --host antigravity"}]},'
        + remainder
    )

    assert installer.uninstall(config_path=path)["removed"] is True
    assert path.read_bytes() == b"{" + remainder


def test_uninstall_uses_entry_digest_for_custom_command(tmp_path: Path) -> None:
    installer = AntigravityInstallation()
    record = installer.install(hook_command="custom-launcher.exe", home=tmp_path)
    path = installer.default_config_path(tmp_path)
    original_entry = json.loads(path.read_bytes())["tokenguard"]
    hooks = {"tokenguard": original_entry, "another-hook": {"enabled": False}}
    path.write_text(json.dumps(hooks, sort_keys=True), encoding="utf-8")

    assert installer.uninstall(home=tmp_path)["status"] == "manual_review_required"
    assert installer.uninstall(home=tmp_path, record=record)["removed"] is True
    assert json.loads(path.read_bytes()) == {"another-hook": {"enabled": False}}


@pytest.mark.parametrize(
    "indicator", ["antigravity-cli", "antigravity", "antigravity-ide", "config"]
)
def test_detect_accepts_each_home_indicator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, indicator: str
) -> None:
    monkeypatch.setattr("shutil.which", lambda name: None)
    installer = AntigravityInstallation()
    assert not installer.detect(tmp_path)
    (tmp_path / ".gemini" / indicator).mkdir(parents=True)
    assert installer.detect(tmp_path)


def test_detect_accepts_cli_on_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda name: "agy.exe" if name == "agy" else None)
    assert AntigravityInstallation().detect(tmp_path)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("enabled", False),
        ("SessionStart", [{"matcher": "*", "hooks": [{"command": COMMAND}]}]),
        ("PreInvocation", []),
        ("PreToolUse", [{"command": COMMAND}]),
        ("PostToolUse", [{"matcher": "*", "hooks": []}]),
        ("Stop", [{"type": "command", "command": ""}]),
    ],
)
def test_verify_rejects_disabled_or_malformed_registration(
    tmp_path: Path, key: str, value: object
) -> None:
    installer = AntigravityInstallation()
    installer.install(hook_command=COMMAND, home=tmp_path)
    path = installer.default_config_path(tmp_path)
    hooks = json.loads(path.read_bytes())
    hooks["tokenguard"][key] = value
    path.write_text(json.dumps(hooks), encoding="utf-8")

    status = installer.verify(home=tmp_path)
    assert status.detected and not status.healthy
    assert any(key in error for error in status.errors)


def test_python_hook_client_command_is_recognized_as_owned(tmp_path: Path) -> None:
    installer = AntigravityInstallation()
    path = tmp_path / "hooks.json"
    cmd = (
        '/opt/python/bin/python -S -I -X utf8 '
        '"/repo/src/harness/user_plugin/hook_client.py" '
        '--host antigravity --state-dir "/tmp/state with spaces"'
    )
    installer.install(hook_command=cmd, config_path=path)
    # Reinstall in-place must not raise an ownership conflict.
    updated = installer.install(hook_command=cmd + " ", config_path=path)
    assert updated["command"] == cmd + " "
    # Uninstall without manifest record still recognizes ownership.
    assert installer.uninstall(config_path=path)["removed"] is True
    assert json.loads(path.read_bytes()) == {}
