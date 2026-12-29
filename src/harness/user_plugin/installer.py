"""Lossless, idempotent, reversible host installer for TokenGuard.

Host files are edited in place while preserving every pre-existing user hook,
setting, comment, and unrelated section.  No marker keys of any kind are ever
injected into host JSON, TOML, or YAML files; ownership is tracked externally
in ``<state_dir>/install_manifest.json`` so uninstall can reverse exactly what
install added.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import tomllib
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any

import yaml

from src.harness.user_plugin.config import (
    DEFAULT_HOSTS_ENABLED,
    ConfigError,
    HostInstallRecord,
    InstallManifest,
    PluginConfig,
    is_frozen_binary_exe,
    load_manifest,
    resolve_state_dir,
    save_manifest,
)
from src.harness.user_plugin.host_contracts import HostInstallation
from src.harness.user_plugin.host_metadata import HOST_METADATA_TABLE, PRODUCT_HOSTS
from src.harness.user_plugin.host_registry import DEFAULT_HOST_REGISTRY
from src.harness.user_plugin.installer_antigravity import AntigravityInstallation
from src.harness.user_plugin.installer_cursor import CURSOR_POWERSHELL_STDIN, CursorInstallation

DEFAULT_HOSTS = DEFAULT_HOSTS_ENABLED
# Existing clients iterate this export to check the default installation.
SUPPORTED_HOSTS = DEFAULT_HOSTS
COMMON_HOOK_EVENTS: tuple[str, ...] = (
    "PreToolUse",
    "PostToolUse",
    "PostToolUseFailure",
    "UserPromptSubmit",
    "PostCompact",
    "Stop",
)
CLAUDE_LIFECYCLE_HOOK_EVENTS: tuple[str, ...] = (
    "SubagentStart",
    "SubagentStop",
    "TeammateIdle",
    "TaskCompleted",
)
CLAUDE_HOOK_EVENTS: tuple[str, ...] = (
    COMMON_HOOK_EVENTS + CLAUDE_LIFECYCLE_HOOK_EVENTS
)
CODEX_HOOK_EVENTS: tuple[str, ...] = (
    "PreToolUse",
    "PostToolUse",
    "UserPromptSubmit",
    "PostCompact",
    "SessionStart",
    "Stop",
)
HOOK_EVENTS: tuple[str, ...] = COMMON_HOOK_EVENTS
MATCHER_EVENTS: frozenset[str] = frozenset(
    {"PreToolUse", "PostToolUse", "PostToolUseFailure"}
)
DSH_PLUGIN_ID: str = "rq4"
CODEX_TRUST_NOTICE: str = (
    "Approve non-managed TokenGuard hooks on first setup: run /hooks in "
    "Codex CLI, or open Settings -> Hooks in Codex Desktop (then restart "
    "Codex Desktop or open a new thread). Or re-run install with "
    "--trust-codex-hooks."
)
INSTALLER_VERSION: str = "1"

_CODEX_DESKTOP_BUNDLED_CLI_CANDIDATES: tuple[Path, ...] = (
    Path(
        "/Applications/ChatGPT.app/Contents/Resources/codex-cli/"
        "CodexCLI.app/Contents/MacOS/codex"
    ),
    Path(
        "/Applications/Codex.app/Contents/Resources/codex-cli/"
        "CodexCLI.app/Contents/MacOS/codex"
    ),
    Path("/Applications/Codex.app/Contents/MacOS/codex"),
)
_CODEX_DESKTOP_APP_PATHS: tuple[Path, ...] = (
    Path("/Applications/Codex.app"),
)
_CODEX_HOOK_TRUST_RPC_TIMEOUT_S: float = 10.0
_CODEX_TRUST_ENTRY_KIND: str = "codex_hook_trust"
_CAMEL_TO_SNAKE_RE = re.compile(r"(?<!^)(?=[A-Z])")
_UNSET = object()

_SECTION_RE = re.compile(r"^\[{1,2}\s*([^\[\]]+?)\s*\]{1,2}\s*(?:#.*)?$")
_FEATURES_HEADER_RE = re.compile(r"^\s*\[features\]\s*(?:#.*)?$")
_HOOKS_FALSE_RE = re.compile(r"^(\s*hooks\s*=\s*)false(\b.*)$")


# ---------------------------------------------------------------------------
# Command and path builders
# ---------------------------------------------------------------------------


def hook_client_path_for(repo_root: str | Path) -> Path:
    return (
        Path(repo_root)
        / "src"
        / "harness"
        / "user_plugin"
        / "hook_client.py"
    )


def dsh_plugin_entry_path(repo_root: str | Path) -> Path:
    root = Path(repo_root)
    ts_entry = root / "src" / "harness" / "dsh_plugin" / "index.ts"
    if ts_entry.is_file():
        return ts_entry
    bundled_entry = root / "dsh-plugin" / "index.mjs"
    if bundled_entry.is_file() or getattr(sys, "frozen", False):
        return bundled_entry
    return ts_entry


def _is_windows() -> bool:
    return os.name == "nt"


def _quote_posix_single(text: str) -> str:
    return "'" + text.replace("'", "'\"'\"'") + "'"


_POWERSHELL_SINGLE_QUOTES = "'\u2018\u2019\u201a\u201b"
_ENCODED_POWERSHELL_PREFIX = "powershell.exe -NoProfile -NonInteractive -EncodedCommand "
_POWERSHELL_HOOK_EXIT = "; exit $LASTEXITCODE"


def _quote_powershell_single(text: str) -> str:
    return "'" + re.sub(f"[{_POWERSHELL_SINGLE_QUOTES}]", r"\g<0>\g<0>", text) + "'"


def _encoded_powershell_path(path: str) -> str:
    encoded = base64.b64encode(path.encode("utf-16-le")).decode("ascii")
    return f"([Text.Encoding]::Unicode.GetString([Convert]::FromBase64String('{encoded}')))"


def _format_hook_command(
    python_exe: str | Path,
    hook_client_path: str | Path,
    state_dir: str | Path,
    *,
    host: str,
    shell: str = "cmd",
) -> str:
    frozen = is_frozen_binary_exe(python_exe)
    if host == "cursor":
        exe = Path(python_exe).expanduser().resolve().as_posix()
        state = Path(state_dir).expanduser().resolve().as_posix()
        client = "" if frozen else Path(hook_client_path).expanduser().resolve().as_posix()
        if _is_windows():
            entry = "_hook" if frozen else f"-S -I -X utf8 {_quote_powershell_single(client)}"
            return (
                f"{CURSOR_POWERSHELL_STDIN}& {_quote_powershell_single(exe)} {entry} "
                f"--host cursor --state-dir {_quote_powershell_single(state)}"
            )
        args = ["_hook"] if frozen else ["-S", "-I", "-X", "utf8", client]
        return shlex.join([exe, *args, "--host", "cursor", "--state-dir", state])

    hook_entry = frozen
    exe_str = Path(python_exe).as_posix()
    state_str = Path(state_dir).as_posix()
    client_str = "" if hook_entry else Path(hook_client_path).as_posix()
    entry = "_hook" if hook_entry else f'-S -I -X utf8 "{client_str}"'

    if _is_windows():
        ps_entry = (
            "_hook" if hook_entry else f"-S -I -X utf8 {_quote_powershell_single(client_str)}"
        )
        ps_cmd = (
            f"& {_quote_powershell_single(exe_str)} {ps_entry} --host {host} "
            f"--state-dir {_quote_powershell_single(state_str)}"
        )
        if shell.strip().lower() in {"powershell", "pwsh"}:
            return ps_cmd
        if host == "claude":
            bash_entry = (
                "_hook" if frozen else f"-S -I -X utf8 {_quote_posix_single(client_str)}"
            )
            return (
                f"{_quote_posix_single(exe_str)} {bash_entry} --host claude "
                f"--state-dir {_quote_posix_single(state_str)}"
            )
        if any(char in path for path in (exe_str, client_str, state_str) for char in "%!$`"):
            # CMD expands %variables% inside double quotes and Bash expands
            # dollars and backticks. Keep literal paths out of both parsers.
            if host in ("antigravity", "cursor"):
                # The adapters identify their handlers by the visible hook arguments.
                exe = _encoded_powershell_path(exe_str)
                state = _encoded_powershell_path(state_str)
                if hook_entry:
                    return (
                        'powershell.exe -NoProfile -NonInteractive -Command '
                        f'"& {exe} _hook --host {host} --state-dir {state}"'
                    )
                client = _encoded_powershell_path(client_str)
                return (
                    'powershell.exe -NoProfile -NonInteractive -Command '
                    f'"& {exe} -S -I -X utf8 {client} --host {host} --state-dir {state}"'
                )
            script = (ps_cmd + _POWERSHELL_HOOK_EXIT).encode("utf-16-le")
            return _ENCODED_POWERSHELL_PREFIX + base64.b64encode(script).decode("ascii")
        # A group keeps CMD from treating the executable's opening quote
        # as the opening quote for the entire /c command. Bash accepts it too.
        if frozen and host == "codex":
            return f'("{exe_str}" {entry} --state-dir "{state_str}" --host {host})'
        return f'("{exe_str}" {entry} --host {host} --state-dir "{state_str}")'

    if frozen and host == "antigravity":
        return shlex.join([exe_str, "_hook", "--host", host, "--state-dir", state_str])
    if host == "antigravity" and any(
        ch in path for path in (exe_str, client_str, state_str) for ch in '$`"\\'
    ):
        return (
            f"{_quote_posix_single(exe_str)} -S -I -X utf8 "
            f"{_quote_posix_single(client_str)} --host antigravity "
            f"--state-dir {_quote_posix_single(state_str)}"
        )
    args = f'{entry} --host {host} --state-dir "{state_str}"'
    if host == "claude" or " " in exe_str:
        return f'"{exe_str}" {args}'
    return f"{exe_str} {args}"


def build_claude_hook_command(
    python_exe: str | Path,
    hook_client_path: str | Path,
    state_dir: str | Path,
    *,
    shell: str = "cmd",
) -> str:
    return _format_hook_command(
        python_exe,
        hook_client_path,
        state_dir,
        host="claude",
        shell=shell,
    )


def build_codex_hook_command(
    python_exe: str | Path,
    hook_client_path: str | Path,
    state_dir: str | Path,
    *,
    shell: str = "cmd",
) -> str:
    return _format_hook_command(
        python_exe,
        hook_client_path,
        state_dir,
        host="codex",
        shell=shell,
    )


# ---------------------------------------------------------------------------
# Common helpers
# ---------------------------------------------------------------------------


def normalize_hosts(hosts: Sequence[str]) -> tuple[str, ...]:
    if isinstance(hosts, str):
        hosts = (hosts,)
    if isinstance(hosts, bytes) or not isinstance(hosts, Sequence):
        raise ValueError("hosts must be a sequence of host names")
    normalized: list[str] = []
    for raw in hosts:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"unsupported host: {raw!r}")
        name = raw.strip().lower()
        if len(hosts) == 1 and name == "all":
            return PRODUCT_HOSTS
        if len(hosts) == 1 and name == "auto":
            return DEFAULT_HOST_REGISTRY.detected()
        if name not in PRODUCT_HOSTS:
            raise ValueError(f"unsupported host: {raw!r}")
        if name not in normalized:
            normalized.append(name)
    return tuple(normalized)


def _default_claude_settings_path() -> Path:
    return Path.home() / ".claude" / "settings.json"


def _default_codex_home() -> Path:
    env = os.environ.get("CODEX_HOME")
    if isinstance(env, str) and env.strip():
        return Path(env)
    return Path.home() / ".codex"


def _default_dsh_home() -> Path:
    env = os.environ.get("DSH_HOME")
    if isinstance(env, str) and env.strip():
        return Path(env)
    return Path.home() / ".dsh"


def _path_override(value: Path | str | None) -> Path | None:
    if value is None:
        return None
    return Path(value).expanduser()


def _resolve_claude_settings_path(value: Path | str | None) -> Path:
    override = _path_override(value)
    return override if override is not None else _default_claude_settings_path()


def _resolve_codex_home(value: Path | str | None) -> Path:
    override = _path_override(value)
    return override if override is not None else _default_codex_home()


def _resolve_dsh_home(value: Path | str | None) -> Path:
    override = _path_override(value)
    return override if override is not None else _default_dsh_home()


def _read_text_lossless(target: Path) -> str:
    with target.open("r", encoding="utf-8", newline="") as handle:
        return handle.read()


def _ensure_backup(target: Path, existing_backups: list[str]) -> str | None:
    if not target.exists():
        return None
    prefix = f"{target}.tokenguard.bak."
    for backup in existing_backups:
        if isinstance(backup, str) and backup.startswith(prefix):
            if Path(backup).exists():
                return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_path = Path(f"{target}.tokenguard.bak.{stamp}")
    if backup_path.exists():
        suffix = 1
        while True:
            candidate = Path(f"{target}.tokenguard.bak.{stamp}.{suffix}")
            if not candidate.exists():
                backup_path = candidate
                break
            suffix += 1
    shutil.copy2(target, backup_path)
    return str(backup_path)


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
        delete=False,
    )
    tmp_path = Path(tmp_file.name)
    try:
        tmp_file.write(content)
        tmp_file.flush()
        os.fsync(tmp_file.fileno())
        tmp_file.close()
        if target.exists():
            shutil.copymode(target, tmp_path)
        os.replace(tmp_path, target)
    except BaseException:
        try:
            if not tmp_file.closed:
                tmp_file.close()
        except OSError:
            pass
        try:
            if tmp_path.exists():
                os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _load_json_object(target: Path) -> tuple[dict[str, Any], bool]:
    if not target.exists():
        return {}, False
    try:
        raw = json.loads(_read_text_lossless(target))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise ValueError(f"Invalid JSON in {target}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"JSON file {target} must contain an object")
    return raw, True


def _detect_newline(text: str) -> str:
    return "\r\n" if "\r\n" in text else "\n"


def _hooks_contain_command(entries: Any, cmd: str, *, event: str | None = None) -> bool:
    if not isinstance(entries, list):
        return False
    for wrapper in entries:
        if not isinstance(wrapper, Mapping):
            continue
        if event in MATCHER_EVENTS and wrapper.get("matcher") not in (None, "", "*", ".*"):
            continue
        hooks = wrapper.get("hooks")
        if not isinstance(hooks, list):
            continue
        for hook in hooks:
            if (
                isinstance(hook, Mapping)
                and hook.get("type") == "command"
                and hook.get("command") == cmd
            ):
                return True
    return False


def _is_tokenguard_hook_command_for_host(command: str, host: str) -> bool:
    command = command.strip()
    encoded = command.startswith(_ENCODED_POWERSHELL_PREFIX)
    if encoded:
        try:
            script = base64.b64decode(
                command.removeprefix(_ENCODED_POWERSHELL_PREFIX), validate=True
            ).decode("utf-16-le")
        except ValueError:
            return False
        if not script.endswith(_POWERSHELL_HOOK_EXIT):
            return False
        command = script.removesuffix(_POWERSHELL_HOOK_EXIT)

    doubled_quotes = "|".join(quote * 2 for quote in _POWERSHELL_SINGLE_QUOTES)
    literal = rf"'((?:[^{_POWERSHELL_SINGLE_QUOTES}]|{doubled_quotes})*)'"
    powershell = re.fullmatch(
        rf"& {literal} (?:_hook|-S -I -X utf8 {literal}) "
        rf"--host (claude|codex) --state-dir {literal}", command
    )
    if powershell:
        exe, client, command_host, state = powershell.groups()
        escaped_quote = rf"([{_POWERSHELL_SINGLE_QUOTES}])\1"
        entry = "_hook" if client is None else re.sub(escaped_quote, r"\1", client)
        tokens = [
            re.sub(escaped_quote, r"\1", exe), entry, "--host", command_host,
            "--state-dir", re.sub(escaped_quote, r"\1", state),
        ]
    elif encoded:
        return False
    else:
        if host == "codex" and command.startswith("(") and command.endswith(")"):
            command = command[1:-1]
        command = command.removeprefix("& ")
        # Preserve Windows separators and combine adjacent Bash quotes in one path.
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.commenters = lexer.escape = ""
        lexer.whitespace_split = True
        try:
            tokens = list(lexer)
        except ValueError:
            return False
    if not tokens:
        return False
    executable = PureWindowsPath(tokens[0]).name.lower()
    frozen = executable.removesuffix(".exe") in {"tokenguard", "tokenguard-cli"}
    if frozen:
        if tokens[1:2] != ["_hook"]:
            return False
        args = tokens[2:]
    else:
        if re.fullmatch(r"(?:pythonw?(?:\d+(?:\.\d+)*)?|py)(?:\.exe)?", executable):
            tokens = tokens[1:]
            if executable in {"py", "py.exe"} and tokens and re.fullmatch(
                r"-\d+(?:\.\d+)*", tokens[0]
            ):
                tokens = tokens[1:]
            if tokens[:4] == ["-S", "-I", "-X", "utf8"]:
                tokens = tokens[4:]
        if not tokens or PureWindowsPath(tokens[0]).parts[-4:] != (
            "src", "harness", "user_plugin", "hook_client.py"
        ):
            return False
        args = tokens[1:]
    if args == ["--host", host]:
        return True
    return len(args) == 4 and (
        (args[:3] == ["--host", host, "--state-dir"] and bool(args[3]))
        or (args[0] == "--state-dir" and bool(args[1]) and args[2:] == ["--host", host])
    )


def _make_hook_wrapper(event: str, cmd: str) -> dict[str, Any]:
    hook_entries = [{"type": "command", "command": cmd}]
    if event in MATCHER_EVENTS:
        return {"matcher": ".*", "hooks": hook_entries}
    return {"hooks": hook_entries}


def _entry_is_owned(entry: Mapping[str, Any]) -> bool:
    return entry.get("created_by_tokenguard") is True


def _record_matches_target(
    record: HostInstallRecord, target: Path, host: str
) -> bool:
    return bool(
        record.host == host
        and record.config_paths
        and Path(record.config_paths[0]).resolve() == target.resolve()
    )


# ---------------------------------------------------------------------------
# JSON hook files (Claude settings.json / Codex hooks.json)
# ---------------------------------------------------------------------------


def _install_json_hooks(
    target: Path,
    cmd: str,
    previous_record: HostInstallRecord | None,
    *,
    events: Sequence[str],
    host: str,
) -> dict[str, Any]:
    settings, _existed = _load_json_object(target)
    if previous_record is not None and not _record_matches_target(
        previous_record, target, host
    ):
        previous_record = None
    backups: list[str] = (
        list(previous_record.backup_paths)
        if previous_record is not None
        else []
    )
    prev_by_event_cmd: dict[tuple[str, str], dict[str, Any]] = {}
    prev_created_event: dict[str, bool] = {}
    prev_created_hooks_key = False
    if previous_record is not None:
        for entry in previous_record.installed_entries:
            if (
                isinstance(entry, Mapping)
                and entry.get("host", host) == host
                and entry.get("event") in events
                and _entry_is_owned(entry)
            ):
                ev = entry["event"]
                entry_cmd = entry.get("command")
                if isinstance(entry_cmd, str):
                    prev_by_event_cmd[(ev, entry_cmd)] = dict(entry)
                if entry.get("created_event") is True:
                    prev_created_event[ev] = True
                elif ev not in prev_created_event and "created_event" in entry:
                    prev_created_event[ev] = bool(entry["created_event"])
                if entry.get("created_hooks_key") is True:
                    prev_created_hooks_key = True

    changed = False
    if "hooks" in settings:
        hooks_obj = settings["hooks"]
        if not isinstance(hooks_obj, dict):
            raise ValueError(f"{target} 'hooks' must be a JSON object")
        created_hooks_key = prev_created_hooks_key
    else:
        hooks_obj = {}
        settings["hooks"] = hooks_obj
        created_hooks_key = True
        changed = True

    installed_entries: list[dict[str, Any]] = []
    for event in events:
        had_event = event in hooks_obj
        created_event = not had_event
        if not had_event:
            hooks_obj[event] = []
        event_entries = hooks_obj[event]
        if not isinstance(event_entries, list):
            raise ValueError(f"{target} hooks.{event} must be a JSON list")
        stale_commands = {
            old_cmd for ev, old_cmd in prev_by_event_cmd if ev == event and old_cmd != cmd
        }
        canonical = _make_hook_wrapper(event, cmd)
        seen_canonical = False
        kept_wrappers = []
        for wrapper in event_entries:
            if wrapper == canonical:
                if seen_canonical:
                    changed = True
                    continue
                seen_canonical = True
            if not isinstance(wrapper, dict) or not isinstance(wrapper.get("hooks"), list):
                kept_wrappers.append(wrapper)
                continue
            handlers = wrapper["hooks"]
            kept = []
            for handler in handlers:
                old_cmd = handler.get("command") if isinstance(handler, Mapping) else None
                if (
                    isinstance(old_cmd, str)
                    and old_cmd != cmd
                    and handler.get("type", "command") == "command"
                    and (
                        old_cmd in stale_commands
                        or _is_tokenguard_hook_command_for_host(old_cmd, host)
                    )
                ):
                    continue
                kept.append(handler)
            if len(kept) != len(handlers):
                changed = True
                if kept:
                    wrapper["hooks"] = kept
                else:
                    continue
            kept_wrappers.append(wrapper)
        event_entries = hooks_obj[event] = kept_wrappers

        prev_same = prev_by_event_cmd.get((event, cmd))
        if not _hooks_contain_command(event_entries, cmd, event=event):
            event_entries.append(canonical)
            changed = True
            created_by_tokenguard = True
            inherited_from_previous = False
            recorded_matcher: str | None = canonical.get("matcher")
            recorded_wrapper: dict[str, Any] | None = canonical
        elif prev_same is not None and prev_same.get("wrapper") == canonical and seen_canonical:
            created_by_tokenguard = True
            inherited_from_previous = True
            recorded_wrapper = dict(prev_same["wrapper"])
            recorded_matcher = recorded_wrapper.get("matcher")
        else:
            # The identical command already existed in user settings before
            # TokenGuard installed this (event, command): do NOT claim ownership
            # so uninstall will never delete pre-existing user hooks.
            created_by_tokenguard = False
            inherited_from_previous = False
            recorded_matcher = None
            recorded_wrapper = None
        if had_event and event in prev_created_event:
            created_event = bool(prev_created_event[event])
        entry_record: dict[str, Any] = {
            "event": event,
            "command": cmd,
            "created_by_tokenguard": bool(created_by_tokenguard),
            "inherited_from_previous": bool(inherited_from_previous),
            "matcher": recorded_matcher,
            "wrapper": recorded_wrapper,
            "created_event": bool(created_event),
            "created_hooks_key": bool(created_hooks_key),
        }
        entry_record["host"] = host
        installed_entries.append(entry_record)

    if changed:
        backup = _ensure_backup(target, backups)
        if backup is not None:
            backups.append(backup)
        _atomic_write_text(
            target,
            json.dumps(settings, ensure_ascii=False, indent=2) + "\n",
        )
    return {
        "changed": changed,
        "backup_paths": backups,
        "installed_entries": installed_entries,
    }


def _uninstall_json_hooks(
    target: Path,
    previous_record: HostInstallRecord | None,
    *,
    host: str,
    events: Sequence[str],
    legacy_drop_events: frozenset[str] = frozenset(),
) -> tuple[int, bool, list[str]]:
    warnings: list[str] = []
    if not target.exists():
        return 0, False, warnings
    settings, _existed = _load_json_object(target)
    hooks_obj = settings.get("hooks")
    if not isinstance(hooks_obj, dict):
        return 0, False, warnings

    # The generated wrappers carry no ownership marker. A command alone
    # cannot distinguish an installed hook from a user's own hook.
    if (
        previous_record is None
        or not previous_record.installed_entries
        or not _record_matches_target(previous_record, target, host)
    ):
        return 0, False, ["manual_review_required"]

    removed = 0
    created_events: set[str] = set()
    created_hooks_key = False
    owned_commands: list[str] = []
    for entry in previous_record.installed_entries:
        if not isinstance(entry, Mapping):
            warnings.append("manual_review_required")
            continue
        if entry.get("kind") == _CODEX_TRUST_ENTRY_KIND:
            continue
        if entry.get("created_by_tokenguard") is False:
            continue
        event = entry.get("event")
        cmd = entry.get("command")
        wrapper = entry.get("wrapper")
        if (
            not _entry_is_owned(entry)
            or entry.get("host", host) != host
            or event not in events
            or not isinstance(cmd, str)
            or not cmd.strip()
            or wrapper != _make_hook_wrapper(event, cmd)
        ):
            warnings.append(f"manual_review_required:{event}")
            continue
        if cmd not in owned_commands:
            owned_commands.append(cmd)

        entries = hooks_obj.get(event)
        if not isinstance(entries, list):
            continue
        if entries.count(wrapper) != 1:
            if _hooks_contain_command(entries, cmd):
                warnings.append(f"manual_review_required:{event}")
            continue
        entries.remove(wrapper)
        removed += 1
        if entry.get("created_event") is True:
            created_events.add(event)
        if entry.get("created_hooks_key") is True:
            created_hooks_key = True

    # Ownership-gated cleanup of retired hook events (e.g. legacy Codex
    # PostToolUseFailure) using only exact wrappers for verified owned commands.
    for legacy_event in legacy_drop_events:
        if legacy_event in events:
            continue
        entries = hooks_obj.get(legacy_event)
        if not isinstance(entries, list):
            continue
        removed_legacy = False
        for cmd in owned_commands:
            legacy_wrapper = _make_hook_wrapper(legacy_event, cmd)
            if entries.count(legacy_wrapper) == 1:
                entries.remove(legacy_wrapper)
                removed += 1
                removed_legacy = True
        if removed_legacy and not entries:
            del hooks_obj[legacy_event]

    for event in created_events:
        if event in hooks_obj and not hooks_obj[event]:
            del hooks_obj[event]
    if not hooks_obj and created_hooks_key:
        del settings["hooks"]

    if removed:
        _atomic_write_text(
            target,
            json.dumps(settings, ensure_ascii=False, indent=2) + "\n",
        )
    return removed, bool(removed), warnings


# ---------------------------------------------------------------------------
# Host 1: Claude Code
# ---------------------------------------------------------------------------


def _install_claude(
    cfg: PluginConfig,
    previous_record: HostInstallRecord | None,
    claude_settings_path: Path | str | None,
    manifest: InstallManifest,
) -> dict[str, Any]:
    target = _resolve_claude_settings_path(claude_settings_path)
    cmd = build_claude_hook_command(
        cfg.python_exe,
        hook_client_path_for(cfg.repo_root),
        cfg.state_dir,
    )
    merged = _install_json_hooks(
        target,
        cmd,
        previous_record,
        events=CLAUDE_HOOK_EVENTS,
        host="claude",
    )
    manifest.set_host(
        HostInstallRecord(
            host="claude",
            config_paths=(str(target),),
            backup_paths=tuple(merged["backup_paths"]),
            installed_entries=merged["installed_entries"],
            version=INSTALLER_VERSION,
        )
    )
    return {
        "host": "claude",
        "ok": True,
        "installed": True,
        "changed": bool(merged["changed"]),
        "config_path": str(target),
        "backup_paths": list(merged["backup_paths"]),
        "command": cmd,
        "events": list(CLAUDE_HOOK_EVENTS),
        "warnings": [],
    }


def _uninstall_claude(
    previous_record: HostInstallRecord | None,
    claude_settings_path: Path | str | None,
    manifest: InstallManifest,
) -> dict[str, Any]:
    override = _path_override(claude_settings_path)
    if override is not None:
        target = override
    elif previous_record is not None and previous_record.config_paths:
        target = Path(previous_record.config_paths[0])
    else:
        target = _default_claude_settings_path()
    removed, changed, warnings = _uninstall_json_hooks(
        target, previous_record, host="claude", events=CLAUDE_HOOK_EVENTS
    )
    manifest.remove_host("claude")
    return {
        "host": "claude",
        "warnings": warnings,
        "ok": True,
        "removed": removed,
        "changed": changed,
        "config_path": str(target),
    }


# ---------------------------------------------------------------------------
# Host 2: Codex
# ---------------------------------------------------------------------------


def _insert_hooks_after_features_header(text: str, target: Path) -> str:
    lines = text.splitlines(keepends=True)
    for index, line in enumerate(lines):
        body = line.rstrip("\r\n")
        ending = line[len(body) :]
        if _FEATURES_HEADER_RE.match(body):
            newline = ending or _detect_newline(text)
            if not ending:
                lines[index] = line + newline
            lines.insert(index + 1, f"hooks = true{newline}")
            return "".join(lines)
    raise ValueError(
        f"Cannot find [features] section header in {target} for insertion"
    )


def _rewrite_features_hooks_false(text: str, target: Path) -> str:
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    in_features = False
    replaced = False
    for line in lines:
        body = line.rstrip("\r\n")
        ending = line[len(body) :]
        match = _SECTION_RE.match(body.strip())
        if match and body.lstrip().startswith("["):
            in_features = (
                match.group(1).strip() == "features"
                and not body.lstrip().startswith("[[")
            )
        elif in_features and not replaced:
            hook_match = _HOOKS_FALSE_RE.match(body)
            if hook_match:
                body = (
                    hook_match.group(1) + "true" + hook_match.group(2)
                )
                replaced = True
        out.append(body + ending)
    if not replaced:
        raise ValueError(
            f"Cannot locate 'hooks = false' inside [features] in {target}"
        )
    return "".join(out)


def _validate_toml_features_hooks(
    content: str, target: Path
) -> dict[str, Any]:
    try:
        parsed = tomllib.loads(content)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Invalid TOML produced for {target}: {exc}") from exc
    features = parsed.get("features")
    if not isinstance(features, dict):
        raise ValueError(
            f"Validated TOML for {target} lacks a [features] table"
        )
    if features.get("hooks") is not True:
        raise ValueError(
            f"Validated TOML for {target} does not enable features.hooks"
        )
    return parsed


def _install_codex_config(
    config_toml: Path,
    *,
    force: bool,
    backups: list[str],
) -> tuple[bool, bool, list[str]]:
    exists = config_toml.exists()
    text = _read_text_lossless(config_toml) if exists else ""
    if exists:
        try:
            parsed = tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(
                f"Invalid TOML in {config_toml}: {exc}"
            ) from exc
        raw_features = parsed.get("features")
        if raw_features is not None and not isinstance(raw_features, dict):
            raise ValueError(
                f"{config_toml}: 'features' must be a TOML table"
            )
        features = raw_features if isinstance(raw_features, dict) else None
    else:
        features = None

    warnings: list[str] = []
    if features is not None and "hooks" in features:
        hook_value = features["hooks"]
        if hook_value is True:
            return True, False, warnings
        if hook_value is False:
            if not force:
                warnings.append("codex_hooks_explicitly_disabled")
                return False, False, warnings
            new_text = _rewrite_features_hooks_false(text, config_toml)
            _validate_toml_features_hooks(new_text, config_toml)
            backup = _ensure_backup(config_toml, backups)
            if backup is not None:
                backups.append(backup)
            _atomic_write_text(config_toml, new_text)
            return True, True, warnings
        raise ValueError(
            f"{config_toml}: features.hooks must be a boolean"
        )

    if features is not None:
        new_text = _insert_hooks_after_features_header(text, config_toml)
    else:
        newline = _detect_newline(text)
        addition = f"[features]{newline}hooks = true{newline}"
        if not text:
            new_text = addition
        else:
            new_text = text + newline + addition
    _validate_toml_features_hooks(new_text, config_toml)
    backup = _ensure_backup(config_toml, backups)
    if backup is not None:
        backups.append(backup)
    _atomic_write_text(config_toml, new_text)
    return True, True, warnings


def _read_windows_codex_msix_roots() -> list[Path]:
    if not _is_windows():
        return []
    try:
        import winreg
    except (ImportError, OSError):
        return []
    roots: list[Path] = []
    seen: set[str] = set()
    try:
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Classes\Local Settings\Software\Microsoft\Windows"
            r"\CurrentVersion\AppModel\Repository\Packages",
        ) as packages_key:
            subkeys: list[str] = []
            index = 0
            while True:
                try:
                    name = winreg.EnumKey(packages_key, index)
                except OSError:
                    break
                index += 1
                if name.lower().startswith("openai.codex_"):
                    subkeys.append(name)
            for name in sorted(subkeys, reverse=True):
                try:
                    with winreg.OpenKey(packages_key, name) as pkg_key:
                        folder, _kind = winreg.QueryValueEx(
                            pkg_key, "PackageRootFolder"
                        )
                except OSError:
                    continue
                if isinstance(folder, str) and folder.strip():
                    folder_str = str(Path(folder))
                    if folder_str not in seen:
                        seen.add(folder_str)
                        roots.append(Path(folder))
    except OSError:
        return roots
    return roots


def _read_codex_cli_path_from_config(config_toml: Path) -> Path | None:
    if not config_toml.is_file():
        return None
    try:
        parsed = tomllib.loads(_read_text_lossless(config_toml))
    except (tomllib.TOMLDecodeError, OSError, UnicodeDecodeError):
        return None
    servers = parsed.get("mcp_servers")
    if not isinstance(servers, Mapping):
        return None
    for server in servers.values():
        if not isinstance(server, Mapping):
            continue
        env = server.get("env")
        if not isinstance(env, Mapping):
            continue
        value = env.get("CODEX_CLI_PATH")
        if isinstance(value, str) and value.strip():
            candidate = Path(value)
            try:
                if candidate.is_file():
                    return candidate
            except OSError:
                continue
    return None


def _discover_windows_codex_desktop(
    user_home: Path,
) -> tuple[list[Path], list[Path]]:
    if not _is_windows():
        return ([], [])
    cli_candidates: list[Path] = []
    app_paths: list[Path] = []

    def _add_unique(items: list[Path], value: Path) -> None:
        if value not in items:
            items.append(value)

    for pkg_root in _read_windows_codex_msix_roots():
        try:
            if pkg_root.exists():
                _add_unique(app_paths, pkg_root)
            for exe in (
                pkg_root / "app" / "resources" / "codex.exe",
                pkg_root / "resources" / "codex.exe",
                pkg_root / "codex.exe",
            ):
                if exe.is_file():
                    _add_unique(cli_candidates, exe)
        except OSError:
            continue

    config_cli = _read_codex_cli_path_from_config(
        _default_codex_home() / "config.toml"
    )
    if config_cli is not None:
        try:
            if config_cli.is_file():
                _add_unique(cli_candidates, config_cli)
                if (
                    len(config_cli.parents) > 2
                    and config_cli.parent.name.lower() == "resources"
                    and config_cli.parents[1].name.lower() == "app"
                ):
                    pkg_root = config_cli.parents[2]
                else:
                    pkg_root = config_cli.parent
                if pkg_root.exists():
                    _add_unique(app_paths, pkg_root)
        except OSError:
            pass

    winapps = (
        Path(
            os.environ.get("LOCALAPPDATA")
            or (user_home / "AppData" / "Local")
        )
        / "Microsoft"
        / "WindowsApps"
    )
    try:
        if winapps.is_dir():
            for match in sorted(winapps.glob("OpenAI.Codex_*")):
                if match.exists():
                    _add_unique(app_paths, match)
    except OSError:
        pass

    return (cli_candidates, app_paths)


def _discover_ide_bundled_codex_cli(
    ide_extensions: Sequence[str],
) -> str | None:
    exe_name = "codex.exe" if _is_windows() else "codex"
    for ext in reversed(list(ide_extensions)):
        try:
            bin_dir = Path(ext) / "bin"
            if not bin_dir.is_dir():
                continue
            candidates = [
                *sorted(bin_dir.glob(f"*/{exe_name}")),
                bin_dir / exe_name,
            ]
            for match in candidates:
                if match.is_file():
                    return str(match)
        except OSError:
            continue
    return None


def _detect_codex_clients(
    *,
    home: Path | None = None,
    bundled_cli_candidates: Sequence[Path] | None = None,
    desktop_app_paths: Sequence[Path] | None = None,
    cli_path: Any = _UNSET,
) -> dict[str, Any]:
    """Read-only detection of Codex Desktop, CLI, and IDE extensions."""
    user_home = Path.home() if home is None else Path(home)
    win_cli_candidates: list[Path] = []
    win_app_paths: list[Path] = []
    if _is_windows() and (
        bundled_cli_candidates is None or desktop_app_paths is None
    ):
        win_cli_candidates, win_app_paths = _discover_windows_codex_desktop(
            user_home
        )
    cli_candidates = (
        (*_CODEX_DESKTOP_BUNDLED_CLI_CANDIDATES, *win_cli_candidates)
        if bundled_cli_candidates is None
        else bundled_cli_candidates
    )
    app_paths = (
        (*_CODEX_DESKTOP_APP_PATHS, *win_app_paths)
        if desktop_app_paths is None
        else desktop_app_paths
    )

    desktop_paths: list[str] = []
    desktop_bundled_cli: str | None = None
    for candidate in cli_candidates:
        try:
            if candidate.is_file():
                path_str = str(candidate)
                if desktop_bundled_cli is None:
                    desktop_bundled_cli = path_str
                if path_str not in desktop_paths:
                    desktop_paths.append(path_str)
        except OSError:
            continue

    for candidate in (
        *app_paths,
        user_home / "Library" / "Application Support" / "Codex",
    ):
        try:
            if candidate.exists():
                path_str = str(candidate)
                if path_str not in desktop_paths:
                    desktop_paths.append(path_str)
        except OSError:
            continue

    resolved_cli = shutil.which("codex") if cli_path is _UNSET else cli_path
    cli_str = (
        str(resolved_cli)
        if isinstance(resolved_cli, (str, Path)) and str(resolved_cli).strip()
        else None
    )

    ide_extensions: list[str] = []
    for ext_root in (
        user_home / ".vscode" / "extensions",
        user_home / ".vscode-insiders" / "extensions",
        user_home / ".cursor" / "extensions",
    ):
        try:
            if not ext_root.is_dir():
                continue
            for match in sorted(ext_root.glob("openai.chatgpt*")):
                ide_extensions.append(str(match))
        except OSError:
            continue

    return {
        "desktop_installed": bool(desktop_bundled_cli or desktop_paths),
        "desktop_paths": desktop_paths,
        "desktop_bundled_cli": desktop_bundled_cli,
        "cli_path": cli_str,
        "ide_extensions": ide_extensions,
        "ide_bundled_cli": _discover_ide_bundled_codex_cli(ide_extensions),
    }


def _codex_event_snake_case(event: str) -> str:
    return _CAMEL_TO_SNAKE_RE.sub("_", event).lower()


def _expected_codex_hook_keys(hooks_json: Path, cmd: str) -> list[str]:
    if not hooks_json.exists():
        return []
    try:
        data, _existed = _load_json_object(hooks_json)
    except ValueError:
        return []
    hooks_obj = data.get("hooks")
    if not isinstance(hooks_obj, Mapping):
        return []
    resolved = hooks_json.resolve(strict=False)
    keys: list[str] = []
    for event, wrappers in hooks_obj.items():
        if not isinstance(event, str) or not isinstance(wrappers, list):
            continue
        snake_event = _codex_event_snake_case(event)
        for matcher_idx, wrapper in enumerate(wrappers):
            if not isinstance(wrapper, Mapping):
                continue
            handlers = wrapper.get("hooks")
            if not isinstance(handlers, list):
                continue
            for handler_idx, handler in enumerate(handlers):
                if (
                    isinstance(handler, Mapping)
                    and handler.get("type") == "command"
                    and handler.get("command") == cmd
                ):
                    keys.append(
                        f"{resolved}:{snake_event}:{matcher_idx}:{handler_idx}"
                    )
    return keys


def _query_codex_hooks_list_rpc(
    binary: str,
    codex_home: Path,
    *,
    timeout_s: float = _CODEX_HOOK_TRUST_RPC_TIMEOUT_S,
) -> list[dict[str, Any]] | None:
    """Query ``codex app-server --stdio`` ``hooks/list`` with a hard timeout."""
    env = dict(os.environ)
    env["CODEX_HOME"] = str(codex_home)
    windows = _is_windows()
    if windows and Path(binary).suffix.lower() in {".cmd", ".bat"}:
        argv = [
            os.environ.get("COMSPEC", "cmd.exe"),
            "/d",
            "/c",
            binary,
            "app-server",
            "--stdio",
        ]
    else:
        argv = [binary, "app-server", "--stdio"]
    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.PIPE,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.DEVNULL,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "env": env,
    }
    if windows:
        popen_kwargs["creationflags"] = getattr(
            subprocess, "CREATE_NO_WINDOW", 0
        )
    try:
        proc = subprocess.Popen(argv, **popen_kwargs)
    except (OSError, ValueError):
        return None

    result_box: list[dict[str, Any] | None] = [None]

    def _communicate() -> None:
        if proc.stdin is None or proc.stdout is None:
            return
        try:
            init_req = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "clientInfo": {
                            "name": "tokenguard",
                            "version": INSTALLER_VERSION,
                        },
                        "capabilities": {"experimentalApi": True},
                    },
                },
                ensure_ascii=False,
            )
            proc.stdin.write(init_req + "\n")
            proc.stdin.flush()
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, Mapping):
                    continue
                if msg.get("id") == 1:
                    if "error" in msg:
                        return
                    initialized_note = json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "method": "initialized",
                            "params": {},
                        },
                        ensure_ascii=False,
                    )
                    list_req = json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 2,
                            "method": "hooks/list",
                            "params": {},
                        },
                        ensure_ascii=False,
                    )
                    proc.stdin.write(initialized_note + "\n" + list_req + "\n")
                    proc.stdin.flush()
                elif msg.get("id") == 2:
                    if isinstance(msg.get("result"), Mapping):
                        result_box[0] = dict(msg["result"])
                    return
        except (OSError, ValueError):
            return

    worker = threading.Thread(
        target=_communicate,
        name="tokenguard-codex-hooks-list",
        daemon=True,
    )
    worker.start()
    worker.join(timeout=timeout_s)
    try:
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
    finally:
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass

    rpc_result = result_box[0]
    if not isinstance(rpc_result, Mapping):
        return None
    data = rpc_result.get("data")
    if not isinstance(data, list):
        return None
    collected: list[dict[str, Any]] = []
    for group in data:
        if not isinstance(group, Mapping):
            continue
        hooks = group.get("hooks")
        if not isinstance(hooks, list):
            continue
        for item in hooks:
            if isinstance(item, Mapping):
                collected.append(dict(item))
    return collected


def _aggregate_codex_trust_entries(
    entries: Sequence[Mapping[str, Any]],
) -> tuple[str, list[str]]:
    if not entries:
        return "unknown", []
    untrusted_keys: list[str] = []
    statuses: set[str] = set()
    for item in entries:
        key = str(item.get("key", ""))
        trust_status = str(item.get("trustStatus") or "unknown").lower()
        enabled = item.get("enabled")
        if trust_status != "trusted" or enabled is False:
            if key:
                untrusted_keys.append(key)
        if trust_status == "trusted" and enabled is False:
            statuses.add("untrusted")
        else:
            statuses.add(trust_status)
    if "modified" in statuses:
        return "modified", untrusted_keys
    if "untrusted" in statuses:
        return "untrusted", untrusted_keys
    if statuses == {"trusted"}:
        return "trusted", untrusted_keys
    return "unknown", untrusted_keys


def _codex_hooks_state(parsed: Mapping[str, Any]) -> Mapping[str, Any]:
    hooks = parsed.get("hooks")
    state = hooks.get("state") if isinstance(hooks, Mapping) else None
    return state if isinstance(state, Mapping) else {}


def _inspect_codex_hook_trust_fallback(
    codex_home: Path, cmd: str, *, state_dir: str | Path | None = None
) -> dict[str, Any]:
    hooks_json = codex_home / "hooks.json"
    config_toml = codex_home / "config.toml"
    expected_keys = _expected_codex_hook_keys(hooks_json, cmd)
    if not expected_keys:
        return {
            "status": "unknown",
            "source": "config_toml_fallback",
            "entries": [],
            "untrusted_hook_keys": [],
        }

    hooks_state: Mapping[str, Any] = {}
    if config_toml.exists():
        try:
            hooks_state = _codex_hooks_state(tomllib.loads(_read_text_lossless(config_toml)))
        except (tomllib.TOMLDecodeError, OSError, UnicodeDecodeError):
            pass

    recorded_hashes: dict[str, str] = {}
    if state_dir is not None:
        try:
            record = load_manifest(state_dir).get_host("codex")
        except ConfigError:
            record = None
        if record is not None and _record_matches_target(record, hooks_json, "codex"):
            recorded_hashes = _record_owned_codex_trust_hashes(record, command=cmd)

    entries: list[dict[str, Any]] = []
    for key in expected_keys:
        state_entry = hooks_state.get(key)
        enabled = (
            state_entry.get("enabled")
            if isinstance(state_entry, Mapping)
            else None
        )
        trusted_hash = (
            state_entry.get("trusted_hash")
            if isinstance(state_entry, Mapping)
            else None
        )
        expected_hash = recorded_hashes.get(key)
        if enabled is False or not isinstance(trusted_hash, str) or not trusted_hash.strip():
            trust_status = "untrusted"
        elif enabled is True and trusted_hash == expected_hash:
            trust_status = "trusted"
        else:
            trust_status = "unknown"
        entries.append(
            {
                "key": key,
                "currentHash": expected_hash,
                "trustStatus": trust_status,
                "enabled": enabled is not False,
            }
        )
    status, untrusted_keys = _aggregate_codex_trust_entries(entries)
    return {
        "status": status,
        "source": "config_toml_fallback",
        "entries": entries,
        "untrusted_hook_keys": untrusted_keys,
    }


def _normalize_path_for_compare(path: str | Path) -> Path:
    text = str(path)
    if _is_windows():
        if text.startswith("\\\\?\\UNC\\"):
            text = "\\\\" + text[len("\\\\?\\UNC\\"):]
        elif text.startswith("\\\\?\\"):
            text = text[len("\\\\?\\"):]
    return Path(text).resolve(strict=False)


def _inspect_codex_hook_trust(
    codex_home: Path,
    cmd: str,
    *,
    clients: Mapping[str, Any] | None = None,
    timeout_s: float = _CODEX_HOOK_TRUST_RPC_TIMEOUT_S,
    state_dir: str | Path | None = None,
) -> dict[str, Any]:
    hooks_json = codex_home / "hooks.json"
    if not hooks_json.exists():
        return {
            "status": "unknown",
            "source": "none",
            "entries": [],
            "untrusted_hook_keys": [],
        }

    detected = _detect_codex_clients() if clients is None else clients
    candidate_binaries: list[str] = []
    for key in ("desktop_bundled_cli", "cli_path", "ide_bundled_cli"):
        value = detected.get(key)
        if isinstance(value, str) and value.strip():
            stripped = value.strip()
            if stripped not in candidate_binaries:
                candidate_binaries.append(stripped)
    for binary in candidate_binaries:
        rpc_hooks = _query_codex_hooks_list_rpc(
            binary, codex_home, timeout_s=timeout_s
        )
        if rpc_hooks is None:
            continue
        resolved_hooks = _normalize_path_for_compare(hooks_json)
        matched: list[dict[str, Any]] = []
        for item in rpc_hooks:
            if item.get("command") != cmd:
                continue
            source_path = item.get("sourcePath")
            if isinstance(source_path, str) and source_path.strip():
                try:
                    if (
                        _normalize_path_for_compare(source_path)
                        != resolved_hooks
                    ):
                        continue
                except OSError:
                    continue
            key = item.get("key")
            if not isinstance(key, str) or not key.strip():
                continue
            matched.append(
                {
                    "key": key,
                    "currentHash": item.get("currentHash"),
                    "trustStatus": item.get("trustStatus") or "unknown",
                    "enabled": item.get("enabled", True),
                }
            )
        if matched:
            status, untrusted_keys = _aggregate_codex_trust_entries(
                matched
            )
            return {
                "status": status,
                "source": "app_server_rpc",
                "entries": matched,
                "untrusted_hook_keys": untrusted_keys,
            }

    return _inspect_codex_hook_trust_fallback(codex_home, cmd, state_dir=state_dir)


def _parse_hooks_state_section_key(line: str) -> str | None:
    stripped = line.strip()
    if not stripped.startswith("[") or stripped.startswith("[["):
        return None
    if "hooks" not in stripped or "state" not in stripped:
        return None
    try:
        parsed = tomllib.loads(stripped)
    except tomllib.TOMLDecodeError:
        return None
    if not isinstance(parsed, dict) or set(parsed) != {"hooks"}:
        return None
    hooks_tbl = parsed.get("hooks")
    if not isinstance(hooks_tbl, dict) or set(hooks_tbl) != {"state"}:
        return None
    state_tbl = hooks_tbl.get("state")
    if not isinstance(state_tbl, dict) or len(state_tbl) != 1:
        return None
    key, value = next(iter(state_tbl.items()))
    if isinstance(key, str) and isinstance(value, dict) and not value:
        return key
    return None


def _is_toml_header_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped.startswith("["):
        return False
    try:
        parsed = tomllib.loads(stripped)
    except tomllib.TOMLDecodeError:
        return False
    return isinstance(parsed, dict) and bool(parsed)


def _update_multiline_delim(line: str, active: str | None) -> str | None:
    i = 0
    n = len(line)
    in_single = False
    in_double = False
    while i < n:
        if active is not None:
            if active == '"""' and line[i : i + 3] == '"""':
                active = None
                i += 3
                continue
            if active == "'''" and line[i : i + 3] == "'''":
                active = None
                i += 3
                continue
            if active == '"""' and line[i] == "\\":
                i += 2
                continue
            i += 1
            continue
        ch = line[i]
        if not in_single and not in_double and ch == "#":
            break
        if not in_single and not in_double:
            if line[i : i + 3] == '"""':
                active = '"""'
                i += 3
                continue
            if line[i : i + 3] == "'''":
                active = "'''"
                i += 3
                continue
            if ch == '"':
                in_double = True
                i += 1
                continue
            if ch == "'":
                in_single = True
                i += 1
                continue
        elif in_double:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_double = False
        elif in_single and ch == "'":
            in_single = False
        i += 1
    return active


def _split_toml_sections(text: str) -> list[tuple[str | None, list[str]]]:
    sections: list[tuple[str | None, list[str]]] = []
    current_key: str | None = None
    current_lines: list[str] = []
    ml_delim: str | None = None
    for line in text.splitlines(keepends=True):
        if ml_delim is None and _is_toml_header_line(line):
            if current_lines:
                sections.append((current_key, current_lines))
            current_key = _parse_hooks_state_section_key(line)
            current_lines = [line]
        else:
            current_lines.append(line)
        ml_delim = _update_multiline_delim(line, ml_delim)
    if current_lines:
        sections.append((current_key, current_lines))
    return sections


def _render_hooks_state_section(
    key: str, trusted_hash: str, newline: str
) -> list[str]:
    return [
        f"[hooks.state.{json.dumps(key)}]{newline}",
        f"enabled = true{newline}",
        f"trusted_hash = {json.dumps(trusted_hash)}{newline}",
    ]


def _upsert_codex_hook_trust_toml(
    text: str,
    entries: Sequence[tuple[str, str]],
    target: Path,
) -> tuple[str, bool]:
    if not entries:
        return text, False
    if text:
        try:
            existing = tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"Invalid TOML in {target}: {exc}") from exc
    else:
        existing = {}

    existing_state = _codex_hooks_state(existing)
    if all(
        isinstance(existing_state.get(key), Mapping)
        and existing_state[key].get("enabled") is True
        and existing_state[key].get("trusted_hash") == current_hash
        for key, current_hash in entries
    ):
        return text, False

    newline = _detect_newline(text) if text else "\n"
    entry_map = dict(entries)
    updated_keys: set[str] = set()
    sections = _split_toml_sections(text)
    out_sections: list[list[str]] = []
    for section_key, lines in sections:
        if section_key is not None and section_key in entry_map:
            rendered = _render_hooks_state_section(
                section_key, entry_map[section_key], newline
            )
            if lines and lines[-1].strip() == "":
                rendered.append(newline)
            out_sections.append(rendered)
            updated_keys.add(section_key)
        else:
            out_sections.append(lines)

    new_text = "".join("".join(sec) for sec in out_sections)
    for key, current_hash in entries:
        if key in updated_keys:
            continue
        block = "".join(
            _render_hooks_state_section(key, current_hash, newline)
        )
        if not new_text:
            new_text = block
        else:
            if not new_text.endswith(("\n", "\r\n")):
                new_text += newline
            if not new_text.endswith((newline + newline, "\n\n")):
                new_text += newline
            new_text += block

    try:
        validated = tomllib.loads(new_text)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(
            f"Invalid TOML produced for {target}: {exc}"
        ) from exc
    hooks_tbl = validated.get("hooks")
    state_tbl = (
        hooks_tbl.get("state") if isinstance(hooks_tbl, Mapping) else None
    )
    if not isinstance(state_tbl, Mapping):
        raise ValueError(
            f"Validated TOML for {target} lacks [hooks.state] entries"
        )
    for key, current_hash in entries:
        item = state_tbl.get(key)
        if (
            not isinstance(item, Mapping)
            or item.get("enabled") is not True
            or item.get("trusted_hash") != current_hash
        ):
            raise ValueError(
                f"Validated TOML for {target} failed to trust hook {key!r}"
            )
    return new_text, True


def _remove_codex_hook_trust_toml(
    text: str,
    owned_hashes: Mapping[str, str],
    target: Path,
) -> tuple[str, int]:
    if not owned_hashes or not text:
        return text, 0
    existing_state = _codex_hooks_state(tomllib.loads(text))
    owned_keys = {
        key for key, item in existing_state.items()
        if key in owned_hashes and isinstance(item, Mapping)
        and item.get("trusted_hash") == owned_hashes[key]
    }
    newline = _detect_newline(text)
    sections = _split_toml_sections(text)
    kept_sections: list[list[str]] = []
    removed: set[str] = set()
    for section_key, lines in sections:
        if section_key is not None and section_key in owned_keys:
            removed.add(section_key)
            continue
        kept_sections.append(lines)
    if not removed:
        return text, 0

    while kept_sections and kept_sections[-1]:
        if kept_sections[-1][-1].strip() == "":
            kept_sections[-1] = kept_sections[-1][:-1]
            if not kept_sections[-1]:
                kept_sections.pop()
        else:
            break

    new_text = "".join("".join(sec) for sec in kept_sections)
    if new_text and not new_text.endswith(("\n", "\r\n")):
        new_text += newline
    try:
        validated = tomllib.loads(new_text) if new_text else {}
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(
            f"Invalid TOML produced while cleaning {target}: {exc}"
        ) from exc
    remaining = removed.intersection(_codex_hooks_state(validated))
    if remaining:
        raise ValueError(
            f"Failed to remove TokenGuard hook trust keys from {target}: "
            f"{sorted(remaining)}"
        )
    return new_text, len(removed)


def _record_owned_codex_trust_hashes(
    record: HostInstallRecord | None, *, command: str | None = None
) -> dict[str, str]:
    hashes: dict[str, str] = {}
    if record is None:
        return hashes
    for entry in record.installed_entries:
        if (
            isinstance(entry, Mapping)
            and entry.get("kind") == _CODEX_TRUST_ENTRY_KIND
            and isinstance(entry.get("key"), str)
            and entry["key"].strip()
            and isinstance(entry.get("trusted_hash"), str)
            and entry["trusted_hash"].strip()
            and (command is None or entry.get("command") == command)
        ):
            hashes[entry["key"]] = entry["trusted_hash"]
    return hashes


def _install_codex(
    cfg: PluginConfig,
    previous_record: HostInstallRecord | None,
    codex_home: Path | str | None,
    manifest: InstallManifest,
    *,
    force: bool,
    trust_codex_hooks: bool = False,
) -> dict[str, Any]:
    home = _resolve_codex_home(codex_home)
    hooks_target = home / "hooks.json"
    config_toml = home / "config.toml"
    if previous_record is not None and not _record_matches_target(
        previous_record, hooks_target, "codex"
    ):
        previous_record = None
    cmd = build_codex_hook_command(
        cfg.python_exe,
        hook_client_path_for(cfg.repo_root),
        cfg.state_dir,
    )
    merged = _install_json_hooks(
        hooks_target,
        cmd,
        previous_record,
        events=CODEX_HOOK_EVENTS,
        host="codex",
    )
    backups: list[str] = list(merged["backup_paths"])
    hooks_changed = bool(merged["changed"])
    features_hooks_enabled, config_changed, warnings = (
        _install_codex_config(config_toml, force=force, backups=backups)
    )

    clients = _detect_codex_clients()
    trusted_hook_keys: list[str] = []
    existing_toml = _read_text_lossless(config_toml) if config_toml.exists() else ""
    hooks_state = _codex_hooks_state(tomllib.loads(existing_toml))
    recorded_hashes = _record_owned_codex_trust_hashes(previous_record)
    current_hashes = _record_owned_codex_trust_hashes(previous_record, command=cmd)
    current_keys = set(_expected_codex_hook_keys(hooks_target, cmd))
    stale_hashes = {
        key: old_hash for key, old_hash in recorded_hashes.items()
        if key not in current_keys or current_hashes.get(key) != old_hash
    }
    new_toml, removed = _remove_codex_hook_trust_toml(
        existing_toml, stale_hashes, config_toml
    )
    if removed:
        hooks_state = _codex_hooks_state(tomllib.loads(new_toml))
    owned_trust_hashes = {
        key: old_hash for key, old_hash in current_hashes.items()
        if key in current_keys and isinstance(hooks_state.get(key), Mapping)
        and hooks_state[key].get("trusted_hash") == old_hash
    }
    if trust_codex_hooks:
        trust_probe = _inspect_codex_hook_trust(home, cmd, clients=clients)
        rpc_entries: list[tuple[str, str]] = []
        occupied = False
        if trust_probe.get("source") == "app_server_rpc":
            for item in trust_probe.get("entries", []):
                key = item.get("key")
                current_hash = item.get("currentHash")
                if (
                    isinstance(key, str)
                    and key.strip()
                    and isinstance(current_hash, str)
                    and current_hash.strip()
                ):
                    if key in hooks_state and key not in owned_trust_hashes:
                        # This position can still hold a user's approval, even
                        # after a TokenGuard handler has moved to that position.
                        existing = hooks_state[key]
                        if (
                            isinstance(existing, Mapping)
                            and existing.get("trusted_hash") == current_hash
                            and existing.get("enabled") is not False
                        ):
                            trusted_hook_keys.append(key)
                        else:
                            occupied = True
                        continue
                    rpc_entries.append((key, current_hash))
        if rpc_entries:
            new_toml, _ = _upsert_codex_hook_trust_toml(
                new_toml, rpc_entries, config_toml
            )
            for key, current_hash in rpc_entries:
                trusted_hook_keys.append(key)
                owned_trust_hashes[key] = current_hash
        if occupied:
            warnings.append("codex_trust_position_occupied")
        elif not trusted_hook_keys:
            warnings.append("codex_trust_rpc_unavailable")

    trust_changed = new_toml != existing_toml
    if trust_changed:
        backup = _ensure_backup(config_toml, backups)
        if backup is not None:
            backups.append(backup)
        _atomic_write_text(config_toml, new_toml)

    installed_entries = list(merged["installed_entries"])
    for key, trusted_hash in owned_trust_hashes.items():
        installed_entries.append(
            {
                "kind": _CODEX_TRUST_ENTRY_KIND,
                "key": key,
                "trusted_hash": trusted_hash,
                "command": cmd,
            }
        )

    any_changed = bool(hooks_changed or config_changed or trust_changed)
    if clients.get("desktop_installed") and any_changed:
        warnings.append("codex_desktop_restart_recommended")

    config_paths: list[str] = [str(hooks_target)]
    if config_toml.exists():
        config_paths.append(str(config_toml))
    manifest.set_host(
        HostInstallRecord(
            host="codex",
            config_paths=tuple(config_paths),
            backup_paths=tuple(backups),
            installed_entries=installed_entries,
            version=INSTALLER_VERSION,
        )
    )
    return {
        "host": "codex",
        "ok": True,
        "installed": True,
        "changed": any_changed,
        "config_path": str(hooks_target),
        "codex_config_path": str(config_toml),
        "backup_paths": backups,
        "command": cmd,
        "events": list(CODEX_HOOK_EVENTS),
        "features_hooks_enabled": bool(features_hooks_enabled),
        "codex_clients": clients,
        "trusted_hook_keys": trusted_hook_keys,
        "trust_notice": CODEX_TRUST_NOTICE,
        "warnings": warnings,
    }


def _uninstall_codex(
    previous_record: HostInstallRecord | None,
    codex_home: Path | str | None,
    manifest: InstallManifest,
) -> dict[str, Any]:
    override = _path_override(codex_home)
    if override is not None:
        target = override / "hooks.json"
        config_toml = override / "config.toml"
    elif previous_record is not None and previous_record.config_paths:
        target = Path(previous_record.config_paths[0])
        config_toml = (
            Path(previous_record.config_paths[1])
            if len(previous_record.config_paths) >= 2
            else target.parent / "config.toml"
        )
    else:
        default_home = _default_codex_home()
        target = default_home / "hooks.json"
        config_toml = default_home / "config.toml"
    removed, changed, warnings = _uninstall_json_hooks(
        target,
        previous_record,
        host="codex",
        events=CODEX_HOOK_EVENTS,
        legacy_drop_events=frozenset({"PostToolUseFailure"}),
    )
    trust_removed = 0
    owned_trust_hashes = (
        _record_owned_codex_trust_hashes(previous_record)
        if previous_record is not None and _record_matches_target(previous_record, target, "codex")
        else {}
    )
    if owned_trust_hashes and config_toml.exists():
        toml_text = _read_text_lossless(config_toml)
        new_toml, trust_removed = _remove_codex_hook_trust_toml(
            toml_text, owned_trust_hashes, config_toml
        )
        if trust_removed > 0:
            _atomic_write_text(config_toml, new_toml)
            changed = True
    manifest.remove_host("codex")
    return {
        "host": "codex",
        "warnings": warnings,
        "ok": True,
        "removed": removed,
        "trust_entries_removed": trust_removed,
        "changed": changed,
        "config_path": str(target),
    }


# ---------------------------------------------------------------------------
# Host 3: DSH
# ---------------------------------------------------------------------------


def _norm_path_str(path: str) -> str:
    normalized = path.replace("\\", "/").strip()
    if os.name == "nt":
        return normalized.lower()
    return normalized


def _parse_patch_list(text: str, target: Path) -> list[Any]:
    if not text.strip():
        return []
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(
            f"Invalid YAML in {target}: {exc}"
        ) from exc
    if data is None:
        return []
    if not isinstance(data, list):
        raise ValueError(f"{target} must contain a YAML list")
    return data


def _dsh_block(plugin_entry: str, plugin_id: str = DSH_PLUGIN_ID) -> str:
    escaped = plugin_entry.replace("'", "''")
    return (
        "- insert:\n"
        f"    - id: {plugin_id}\n"
        f"      name: '{escaped}'\n"
    )


def _dsh_contains(data: list[Any], plugin_entry: str) -> bool:
    wanted = _norm_path_str(plugin_entry)
    for item in data:
        if not isinstance(item, Mapping):
            continue
        insert = item.get("insert")
        if not isinstance(insert, list):
            continue
        for sub in insert:
            if (
                isinstance(sub, Mapping)
                and sub.get("id") == DSH_PLUGIN_ID
                and _norm_path_str(str(sub.get("name", ""))) == wanted
            ):
                return True
    return False


def _dsh_sub_matches(
    sub: Any, pid: str, norm_name: str
) -> bool:
    return (
        isinstance(sub, Mapping)
        and set(sub) == {"id", "name"}
        and sub["id"] == pid
        and _norm_path_str(str(sub["name"])) == norm_name
    )


def _dsh_owned_locations(
    data: list[Any], pid: str, norm_name: str
) -> tuple[list[tuple[int, int]], bool]:
    matches: list[tuple[int, int]] = []
    modified = False
    for item_index, item in enumerate(data):
        if not isinstance(item, Mapping) or not isinstance(
            item.get("insert"), list
        ):
            continue
        for sub_index, sub in enumerate(item["insert"]):
            if isinstance(sub, Mapping) and sub.get("id") == pid:
                if _dsh_sub_matches(sub, pid, norm_name):
                    matches.append((item_index, sub_index))
                else:
                    modified = True
    return matches, modified


def _install_dsh(
    cfg: PluginConfig,
    previous_record: HostInstallRecord | None,
    dsh_home: Path | str | None,
    manifest: InstallManifest,
) -> dict[str, Any]:
    home = _resolve_dsh_home(dsh_home)
    target = home / "cordis.patch.yml"
    plugin_entry = dsh_plugin_entry_path(cfg.repo_root).as_posix()
    if previous_record is not None and not _record_matches_target(
        previous_record, target, "dsh"
    ):
        previous_record = None
    backups: list[str] = (
        list(previous_record.backup_paths)
        if previous_record is not None
        else []
    )
    existed = target.exists()
    text = _read_text_lossless(target) if existed else ""
    data = _parse_patch_list(text, target)
    changed = False
    if not _dsh_contains(data, plugin_entry):
        changed = True
        block = _dsh_block(plugin_entry)
        if text and not text.endswith("\n"):
            new_text = text + "\n" + block
        else:
            new_text = text + block
        try:
            parsed = yaml.safe_load(new_text)
        except yaml.YAMLError as exc:
            raise ValueError(
                f"Failed to validate {target} after append: {exc}"
            ) from exc
        if not isinstance(parsed, list) or not _dsh_contains(
            parsed, plugin_entry
        ):
            raise ValueError(
                f"Failed to validate {target} after append"
            )
        backup = _ensure_backup(target, backups)
        if backup is not None:
            backups.append(backup)
        _atomic_write_text(target, new_text)
    previously_owned = False
    if previous_record is not None:
        for entry in previous_record.installed_entries:
            if (
                isinstance(entry, Mapping)
                and str(entry.get("id") or "") == DSH_PLUGIN_ID
                and _norm_path_str(str(entry.get("name", "")))
                == _norm_path_str(plugin_entry)
                and entry.get("created_by_tokenguard") is True
            ):
                previously_owned = True
                break
    created_by_tokenguard = changed or previously_owned
    manifest.set_host(
        HostInstallRecord(
            host="dsh",
            config_paths=(str(target),),
            backup_paths=tuple(backups),
            installed_entries=[
                {
                    "id": DSH_PLUGIN_ID,
                    "name": plugin_entry,
                    "created_by_tokenguard": created_by_tokenguard,
                }
            ],
            version=INSTALLER_VERSION,
        )
    )
    warnings: list[str] = []
    if not Path(plugin_entry).exists():
        warnings.append("dsh_plugin_entry_missing")
    return {
        "host": "dsh",
        "ok": True,
        "installed": True,
        "changed": changed,
        "config_path": str(target),
        "backup_paths": backups,
        "plugin_id": DSH_PLUGIN_ID,
        "plugin_entry": plugin_entry,
        "warnings": warnings,
    }


def _uninstall_dsh(
    state_dir: Path,
    previous_record: HostInstallRecord | None,
    dsh_home: Path | str | None,
    manifest: InstallManifest,
) -> dict[str, Any]:
    override = _path_override(dsh_home)
    if override is not None:
        target = override / "cordis.patch.yml"
    elif previous_record is not None and previous_record.config_paths:
        target = Path(previous_record.config_paths[0])
    else:
        target = _default_dsh_home() / "cordis.patch.yml"

    if (
        previous_record is not None
        and previous_record.config_paths
        and not _record_matches_target(previous_record, target, "dsh")
    ):
        return {
            "host": "dsh",
            "ok": True,
            "removed": 0,
            "changed": False,
            "config_path": str(target),
            "warnings": ["dsh_manual_review_required:config_path_mismatch"],
        }

    known_entries: dict[tuple[str, str], str] = {}
    warnings: list[str] = []
    if previous_record is not None:
        for entry in previous_record.installed_entries:
            if isinstance(entry, Mapping) and entry.get("id"):
                pid = str(entry["id"])
                raw_name = str(entry.get("name", ""))
                if entry.get("created_by_tokenguard") is not True:
                    warnings.append(
                        f"dsh_manual_review_required:unverified_ownership:{pid}"
                    )
                    continue
                key = (pid, _norm_path_str(raw_name))
                known_entries.setdefault(key, raw_name)
    elif target.exists():
        # Conservative P1-G rule: without manifest ownership proof, never
        # delete a DSH YAML entry blindly; preserve it and warn.
        try:
            existing_data = _parse_patch_list(
                _read_text_lossless(target), target
            )
        except ValueError:
            existing_data = []
        if any(
            isinstance(item, Mapping)
            and isinstance(item.get("insert"), list)
            and any(
                isinstance(sub, Mapping)
                and str(sub.get("id") or "") == DSH_PLUGIN_ID
                for sub in item["insert"]
            )
            for item in existing_data
        ):
            warnings.append(
                f"dsh_manual_review_required:missing_manifest:{DSH_PLUGIN_ID}"
            )

    removed = 0
    if target.exists() and known_entries:
        text = _read_text_lossless(target)
        data = _parse_patch_list(text, target)
        to_remove: dict[int, set[int]] = {}
        blocks: list[str] = []
        for (pid, norm_name), raw_name in known_entries.items():
            matches, modified = _dsh_owned_locations(data, pid, norm_name)
            if modified:
                warnings.append("dsh_manual_review_required:modified_entry")
            if len(matches) > 1:
                warnings.append("dsh_manual_review_required:duplicate_entries")
            if not modified and len(matches) == 1:
                item_index, sub_index = matches[0]
                to_remove.setdefault(item_index, set()).add(sub_index)
                blocks.append(_dsh_block(raw_name, pid))
        if blocks:
            new_data: list[Any] = []
            for item_index, item in enumerate(data):
                remove_indexes = to_remove.get(item_index)
                if remove_indexes is None:
                    new_data.append(item)
                    continue
                kept = [
                    sub
                    for sub_index, sub in enumerate(item["insert"])
                    if sub_index not in remove_indexes
                ]
                if kept or set(item) != {"insert"}:
                    new_data.append({**item, "insert": kept})

            # Preserve the original formatting when removing an installer block.
            candidate = text
            for block in blocks:
                candidate = candidate.replace(block, "", 1)
            try:
                candidate_matches = _parse_patch_list(candidate, target) == new_data
            except ValueError:
                candidate_matches = False
            new_text = (
                candidate
                if candidate_matches
                else yaml.safe_dump(new_data, sort_keys=False, allow_unicode=True)
            )
            _atomic_write_text(target, new_text)
            removed = len(blocks)
    manifest.remove_host("dsh")
    return {
        "host": "dsh",
        "ok": True,
        "removed": removed,
        "changed": bool(removed),
        "config_path": str(target),
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Antigravity and Cursor
# ---------------------------------------------------------------------------


def _adapter_path(
    adapter: HostInstallation, path: Path | None, previous: HostInstallRecord | None
) -> Path:
    if path is not None:
        return Path(path).expanduser().absolute()
    if previous and previous.config_paths:
        return Path(previous.config_paths[0])
    return adapter.default_config_path()


def _install_adapter(
    cfg: PluginConfig,
    adapter: HostInstallation,
    path: Path | None,
    manifest: InstallManifest | None,
) -> dict[str, Any]:
    host = adapter.host_id
    state = resolve_state_dir(cfg.state_dir)
    standalone = manifest is None
    if manifest is None:
        manifest = load_manifest(state)
    previous = manifest.get_host(host)
    target = _adapter_path(adapter, path, previous)
    if previous and not _record_matches_target(previous, target, host):
        raise ValueError(f"{host} already has a registered config at {previous.config_paths}")

    command = _format_hook_command(
        cfg.python_exe, hook_client_path_for(cfg.repo_root), state, host=host
    )
    prior = previous.installed_entries[0] if previous and previous.installed_entries else {}
    if not isinstance(prior, Mapping) or not target.is_file():
        prior = {}
    unchanged = bool(prior) and (
        hashlib.sha256(target.read_bytes()).hexdigest() == prior.get("post_install_digest")
    )
    same_command = prior.get("command") == command
    if unchanged and same_command and not isinstance(adapter, CursorInstallation):
        record = prior
        changed = False
    else:
        backup_dir = None if prior else state / "backups" / host
        if isinstance(adapter, CursorInstallation):
            timeout_ms = int(getattr(cfg, "hook_timeout_ms", 7000))
            record = adapter.install(
                hook_command=command,
                config_path=target,
                backup_dir=backup_dir,
                record=prior or None,
                timeout_s=max(10, (timeout_ms + 3000 + 999) // 1000),
            )
        else:
            record = adapter.install(
                hook_command=command, config_path=target, backup_dir=backup_dir
            )
        changed = record["pre_install_digest"] != record["post_install_digest"]
        if changed or not unchanged or not same_command:
            if prior:
                # Only an uninterrupted chain of installs can restore the first backup.
                record["existed_before"] = prior["existed_before"] if unchanged else True
                record["pre_install_digest"] = prior["pre_install_digest"] if unchanged else None
                record["backup_path"] = prior["backup_path"] if unchanged else None
            manifest.set_host(
                HostInstallRecord(
                    host=host,
                    config_paths=(record["config_path"],),
                    backup_paths=(record["backup_path"],) if record["backup_path"] else (),
                    installed_entries=[record],
                    version="2",
                )
            )
            if standalone:
                save_manifest(manifest, state)
    return {
        "host": host,
        "ok": True,
        "installed": True,
        "changed": changed,
        "config_path": record["config_path"],
        "backup_paths": list(manifest.hosts[host].backup_paths),
        "command": command,
        "events": list(HOST_METADATA_TABLE[host].hook_events),
        "warnings": [],
    }


def _uninstall_adapter(
    state_dir: Path | str,
    adapter: HostInstallation,
    path: Path | None,
    manifest: InstallManifest | None,
) -> dict[str, Any]:
    host = adapter.host_id
    standalone = manifest is None
    if manifest is None:
        manifest = load_manifest(state_dir)
    previous = manifest.get_host(host)
    target = _adapter_path(adapter, path, previous)
    if previous and not _record_matches_target(previous, target, host):
        result = {"removed": False, "status": "manual_review_required"}
    else:
        record = previous.installed_entries[0] if previous and previous.installed_entries else None
        if not isinstance(record, Mapping):
            record = None
        result = adapter.uninstall(config_path=target, record=record)
    review = result["status"] == "manual_review_required"
    if not review:
        manifest.remove_host(host)
        if standalone:
            save_manifest(manifest, state_dir)
    return {
        **result,
        "host": host,
        "ok": not review,
        "changed": result["removed"],
        "config_path": str(target),
        "warnings": [result["status"]] if review else [],
    }


def _verify_adapter(
    cfg: PluginConfig, adapter: HostInstallation, path: Path | None
) -> dict[str, Any]:
    previous = load_manifest(cfg.state_dir).get_host(adapter.host_id)
    target = _adapter_path(adapter, path, previous)
    if isinstance(adapter, CursorInstallation):
        record = previous.installed_entries[0] if previous and previous.installed_entries else None
        status = adapter.verify(
            config_path=target, record=record if isinstance(record, Mapping) else None
        )
    else:
        status = adapter.verify(config_path=target)
    return {
        "host": status.host,
        "installed": status.installed,
        "detected": status.detected,
        "healthy": status.healthy,
        "config_path": status.config_path,
        "registration_kind": status.registration_kind,
        "exists": target.is_file(),
        "errors": list(status.errors),
        "warnings": list(status.details.get("warnings", ())),
    }


def install_antigravity(
    cfg: PluginConfig,
    antigravity_hooks_path: Path | None = None,
    *,
    manifest: InstallManifest | None = None,
) -> dict[str, Any]:
    return _install_adapter(
        cfg, AntigravityInstallation(), antigravity_hooks_path, manifest
    )


def uninstall_antigravity(
    state_dir: Path | str,
    antigravity_hooks_path: Path | None = None,
    *,
    manifest: InstallManifest | None = None,
) -> dict[str, Any]:
    return _uninstall_adapter(
        state_dir, AntigravityInstallation(), antigravity_hooks_path, manifest
    )


def verify_antigravity(
    cfg: PluginConfig, antigravity_hooks_path: Path | None = None
) -> dict[str, Any]:
    return _verify_adapter(cfg, AntigravityInstallation(), antigravity_hooks_path)


def install_cursor(
    cfg: PluginConfig,
    cursor_hooks_path: Path | None = None,
    *,
    manifest: InstallManifest | None = None,
) -> dict[str, Any]:
    return _install_adapter(cfg, CursorInstallation(), cursor_hooks_path, manifest)


def uninstall_cursor(
    state_dir: Path | str,
    cursor_hooks_path: Path | None = None,
    *,
    manifest: InstallManifest | None = None,
) -> dict[str, Any]:
    return _uninstall_adapter(state_dir, CursorInstallation(), cursor_hooks_path, manifest)


def verify_cursor(
    cfg: PluginConfig, cursor_hooks_path: Path | None = None
) -> dict[str, Any]:
    return _verify_adapter(cfg, CursorInstallation(), cursor_hooks_path)


# ---------------------------------------------------------------------------
# Public install / uninstall / verify API
# ---------------------------------------------------------------------------


def install_hosts(
    cfg: PluginConfig,
    *,
    hosts: Sequence[str] = DEFAULT_HOSTS,
    claude_settings_path: Path | str | None = None,
    codex_home: Path | str | None = None,
    dsh_home: Path | str | None = None,
    antigravity_hooks_path: Path | None = None,
    cursor_hooks_path: Path | None = None,
    force: bool = False,
    trust_codex_hooks: bool = False,
) -> dict[str, Any]:
    normalized = normalize_hosts(hosts)
    state_dir = resolve_state_dir(cfg.state_dir)
    manifest = load_manifest(state_dir)
    reports: dict[str, dict[str, Any]] = {}
    for host in normalized:
        previous = manifest.get_host(host)
        if host == "claude":
            report = _install_claude(
                cfg, previous, claude_settings_path, manifest
            )
        elif host == "codex":
            report = _install_codex(
                cfg,
                previous,
                codex_home,
                manifest,
                force=force,
                trust_codex_hooks=trust_codex_hooks,
            )
        elif host == "dsh":
            report = _install_dsh(
                cfg, previous, dsh_home, manifest
            )
        elif host == "antigravity":
            report = install_antigravity(cfg, antigravity_hooks_path, manifest=manifest)
        else:
            report = install_cursor(cfg, cursor_hooks_path, manifest=manifest)
        reports[host] = report
        save_manifest(manifest, state_dir)
    result: dict[str, Any] = {
        "ok": all(bool(r.get("ok")) for r in reports.values()),
        "hosts": reports,
    }
    for host, report in reports.items():
        result[host] = report
    return result


def uninstall_hosts(
    state_dir: Path | str,
    *,
    hosts: Sequence[str] = DEFAULT_HOSTS,
    claude_settings_path: Path | str | None = None,
    codex_home: Path | str | None = None,
    dsh_home: Path | str | None = None,
    antigravity_hooks_path: Path | None = None,
    cursor_hooks_path: Path | None = None,
) -> dict[str, Any]:
    normalized = normalize_hosts(hosts)
    state = resolve_state_dir(state_dir)
    manifest = load_manifest(state)
    reports: dict[str, dict[str, Any]] = {}
    for host in normalized:
        previous = manifest.get_host(host)
        if host == "claude":
            report = _uninstall_claude(
                previous, claude_settings_path, manifest
            )
        elif host == "codex":
            report = _uninstall_codex(
                previous, codex_home, manifest
            )
        elif host == "dsh":
            report = _uninstall_dsh(
                state, previous, dsh_home, manifest
            )
        elif host == "antigravity":
            report = uninstall_antigravity(state, antigravity_hooks_path, manifest=manifest)
        else:
            report = uninstall_cursor(state, cursor_hooks_path, manifest=manifest)
        reports[host] = report
        save_manifest(manifest, state)
    result: dict[str, Any] = {
        "ok": all(bool(r.get("ok")) for r in reports.values()),
        "hosts": reports,
    }
    for host, report in reports.items():
        result[host] = report
    return result


def _verify_json_hooks(
    target: Path,
    cmd: str,
    invalid_warning: str,
    *,
    events: Sequence[str] = HOOK_EVENTS,
) -> tuple[bool, list[str], list[str]]:
    if not target.exists():
        return False, list(events), []
    try:
        settings, _existed = _load_json_object(target)
    except ValueError:
        return True, list(events), [invalid_warning]
    hooks_obj = settings.get("hooks")
    if not isinstance(hooks_obj, dict):
        return True, list(events), []
    missing: list[str] = []
    for event in events:
        entries = hooks_obj.get(event)
        if not _hooks_contain_command(entries, cmd, event=event):
            missing.append(event)
    return True, missing, []


def _verify_claude(
    cfg: PluginConfig, claude_settings_path: Path | str | None
) -> dict[str, Any]:
    client = hook_client_path_for(cfg.repo_root)
    claude_target = _resolve_claude_settings_path(claude_settings_path)
    claude_cmd = build_claude_hook_command(
        cfg.python_exe, client, cfg.state_dir
    )
    claude_exists, claude_missing, claude_warnings = _verify_json_hooks(
        claude_target,
        claude_cmd,
        "claude_settings_invalid",
        events=CLAUDE_HOOK_EVENTS,
    )
    return {
        "host": "claude",
        "installed": bool(claude_exists and not claude_missing),
        "config_path": str(claude_target),
        "exists": claude_exists,
        "missing_events": claude_missing,
        "command": claude_cmd,
        "warnings": claude_warnings,
    }


def _verify_codex(
    cfg: PluginConfig, codex_home: Path | str | None, *, static: bool
) -> dict[str, Any]:
    client = hook_client_path_for(cfg.repo_root)
    codex_root = _resolve_codex_home(codex_home)
    codex_hooks = codex_root / "hooks.json"
    codex_config = codex_root / "config.toml"
    codex_cmd = build_codex_hook_command(
        cfg.python_exe, client, cfg.state_dir
    )
    codex_exists, codex_missing, codex_warnings = _verify_json_hooks(
        codex_hooks,
        codex_cmd,
        "codex_hooks_invalid",
        events=CODEX_HOOK_EVENTS,
    )
    features_hooks_enabled: bool | None = None
    if codex_config.exists():
        try:
            parsed = tomllib.loads(_read_text_lossless(codex_config))
        except (tomllib.TOMLDecodeError, OSError, UnicodeDecodeError):
            codex_warnings.append("codex_config_invalid")
        else:
            features = parsed.get("features")
            if isinstance(features, Mapping):
                value = features.get("hooks")
                if isinstance(value, bool):
                    features_hooks_enabled = value
    if features_hooks_enabled is False:
        codex_warnings.append("codex_hooks_explicitly_disabled")
    codex_clients = _detect_codex_clients()
    if static:
        codex_trust = _inspect_codex_hook_trust_fallback(
            codex_root, codex_cmd, state_dir=cfg.state_dir
        )
    else:
        codex_trust = _inspect_codex_hook_trust(
            codex_root, codex_cmd, clients=codex_clients, state_dir=cfg.state_dir
        )
    hook_trust_status = str(codex_trust.get("status") or "unknown")
    untrusted_hook_keys = list(codex_trust.get("untrusted_hook_keys") or [])
    if hook_trust_status in {"untrusted", "modified"}:
        codex_warnings.append("codex_hooks_untrusted")
    if codex_clients.get("desktop_installed"):
        codex_warnings.append("codex_desktop_restart_recommended")
    return {
        "host": "codex",
        "installed": bool(codex_exists and not codex_missing),
        "config_path": str(codex_hooks),
        "codex_config_path": str(codex_config),
        "exists": codex_exists,
        "missing_events": codex_missing,
        "features_hooks_enabled": features_hooks_enabled,
        "codex_clients": codex_clients,
        "hook_trust_status": hook_trust_status,
        "untrusted_hook_keys": untrusted_hook_keys,
        "command": codex_cmd,
        "trust_notice": CODEX_TRUST_NOTICE,
        "warnings": codex_warnings,
    }


def _verify_dsh(cfg: PluginConfig, dsh_home: Path | str | None) -> dict[str, Any]:
    dsh_root = _resolve_dsh_home(dsh_home)
    dsh_target = dsh_root / "cordis.patch.yml"
    plugin_path = dsh_plugin_entry_path(cfg.repo_root)
    plugin_entry = plugin_path.as_posix()
    dsh_exists = dsh_target.exists()
    dsh_installed = False
    dsh_warnings: list[str] = []
    if dsh_exists:
        try:
            data = _parse_patch_list(
                _read_text_lossless(dsh_target), dsh_target
            )
        except (ValueError, OSError, UnicodeDecodeError):
            dsh_warnings.append("dsh_cordis_patch_invalid")
        else:
            dsh_installed = _dsh_contains(data, plugin_entry)
    plugin_entry_exists = plugin_path.is_file()
    pythonpath_ready = bool(
        plugin_entry_exists and Path(cfg.python_exe).is_file()
    )
    if not plugin_entry_exists:
        dsh_warnings.append("dsh_plugin_entry_missing")
    return {
        "host": "dsh",
        "installed": bool(dsh_installed),
        "config_path": str(dsh_target),
        "exists": dsh_exists,
        "plugin_id": DSH_PLUGIN_ID,
        "plugin_entry": plugin_entry,
        "plugin_entry_exists": plugin_entry_exists,
        "pythonpath_ready": pythonpath_ready,
        "warnings": dsh_warnings,
    }


def verify_host_installations(
    cfg: PluginConfig,
    *,
    hosts: Sequence[str] | None = None,
    claude_settings_path: Path | str | None = None,
    codex_home: Path | str | None = None,
    dsh_home: Path | str | None = None,
    antigravity_hooks_path: Path | None = None,
    cursor_hooks_path: Path | None = None,
    static: bool = False,
) -> dict[str, Any]:
    if hosts is None:
        hosts = cfg.hosts_enabled
        if hosts == DEFAULT_HOSTS:
            # Direct installer calls can register a subset without saving a config.
            registered = tuple(load_manifest(cfg.state_dir).hosts)
            if any(host not in DEFAULT_HOSTS for host in registered):
                hosts = registered
        if antigravity_hooks_path is not None:
            hosts = (*hosts, "antigravity")
        if cursor_hooks_path is not None:
            hosts = (*hosts, "cursor")
    reports = {}
    for host in normalize_hosts(hosts):
        if host == "claude":
            reports[host] = _verify_claude(cfg, claude_settings_path)
        elif host == "codex":
            reports[host] = _verify_codex(cfg, codex_home, static=static)
        elif host == "dsh":
            reports[host] = _verify_dsh(cfg, dsh_home)
        elif host == "antigravity":
            reports[host] = verify_antigravity(cfg, antigravity_hooks_path)
        else:
            reports[host] = verify_cursor(cfg, cursor_hooks_path)
    return {
        "all_installed": all(report["installed"] for report in reports.values()),
        "hosts": reports,
    }


__all__ = [
    "CLAUDE_HOOK_EVENTS",
    "CLAUDE_LIFECYCLE_HOOK_EVENTS",
    "CODEX_HOOK_EVENTS",
    "CODEX_TRUST_NOTICE",
    "COMMON_HOOK_EVENTS",
    "DEFAULT_HOSTS",
    "DSH_PLUGIN_ID",
    "HOOK_EVENTS",
    "INSTALLER_VERSION",
    "MATCHER_EVENTS",
    "SUPPORTED_HOSTS",
    "build_claude_hook_command",
    "build_codex_hook_command",
    "dsh_plugin_entry_path",
    "hook_client_path_for",
    "install_antigravity",
    "install_cursor",
    "install_hosts",
    "normalize_hosts",
    "uninstall_antigravity",
    "uninstall_cursor",
    "uninstall_hosts",
    "verify_antigravity",
    "verify_cursor",
    "verify_host_installations",
]
