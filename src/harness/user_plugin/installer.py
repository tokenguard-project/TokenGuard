"""Lossless, idempotent, reversible three-host installer for TokenGuard.

Host files are edited in place while preserving every pre-existing user hook,
setting, comment, and unrelated section.  No marker keys of any kind are ever
injected into host JSON, TOML, or YAML files; ownership is tracked externally
in ``<state_dir>/install_manifest.json`` so uninstall can reverse exactly what
install added.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import tomllib
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from src.harness.user_plugin.config import (
    HostInstallRecord,
    InstallManifest,
    PluginConfig,
    config_path,
    load_config,
    load_manifest,
    resolve_state_dir,
    save_manifest,
)

try:
    from .win_compat import format_windows_hook_command
except ImportError:  # pragma: no cover - optional Windows compatibility helper
    format_windows_hook_command = None

SUPPORTED_HOSTS: tuple[str, ...] = ("claude", "codex", "dsh")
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
_CODEX_HOOK_TRUST_RPC_TIMEOUT_S: float = 3.0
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
    return Path(repo_root) / "src" / "harness" / "dsh_plugin" / "index.ts"


def _is_windows() -> bool:
    return os.name == "nt"


def _format_hook_command(
    python_exe: str | Path,
    hook_client_path: str | Path,
    state_dir: str | Path,
    *,
    host: str,
    shell: str = "cmd",
) -> str:
    is_win = _is_windows()
    if is_win and callable(format_windows_hook_command):
        try:
            return str(
                format_windows_hook_command(
                    python_exe,
                    hook_client_path,
                    state_dir,
                    host=host,
                    shell=shell,
                )
            )
        except TypeError:
            pass
    exe_str = Path(python_exe).as_posix()
    client_str = Path(hook_client_path).as_posix()
    state_str = Path(state_dir).as_posix()
    args = (
        f'-S -I -X utf8 "{client_str}" '
        f'--host {host} --state-dir "{state_str}"'
    )
    if host == "claude":
        return f'"{exe_str}" {args}'
    if " " not in exe_str:
        return f"{exe_str} {args}"
    if is_win and shell == "powershell":
        return f'& "{exe_str}" {args}'
    return f'"{exe_str}" {args}'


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


def _normalize_hosts(hosts: Sequence[str]) -> tuple[str, ...]:
    if isinstance(hosts, (str, bytes)) or not isinstance(hosts, Sequence):
        raise ValueError("hosts must be a sequence of host names")
    normalized: list[str] = []
    for raw in hosts:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"unsupported host: {raw!r}")
        name = raw.strip().lower()
        if name not in SUPPORTED_HOSTS:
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


def _hooks_contain_command(entries: Any, cmd: str) -> bool:
    if not isinstance(entries, list):
        return False
    for wrapper in entries:
        if not isinstance(wrapper, Mapping):
            continue
        hooks = wrapper.get("hooks")
        if not isinstance(hooks, list):
            continue
        for hook in hooks:
            if isinstance(hook, Mapping) and hook.get("command") == cmd:
                return True
    return False


def _make_hook_wrapper(event: str, cmd: str) -> dict[str, Any]:
    hook_entries = [{"type": "command", "command": cmd}]
    if event in MATCHER_EVENTS:
        return {"matcher": ".*", "hooks": hook_entries}
    return {"hooks": hook_entries}


def _entry_is_owned(entry: Mapping[str, Any]) -> bool:
    if "created_by_tokenguard" in entry:
        return entry["created_by_tokenguard"] is True
    # Legacy manifest records written before ownership tracking omitted
    # created_by_tokenguard; treat them as TokenGuard-owned for uninstall.
    return True


def _wrapper_matches_owned_entry(
    wrapper: Mapping[str, Any],
    owned_entry: Mapping[str, Any],
) -> bool:
    expected_wrapper = owned_entry.get("wrapper")
    if isinstance(expected_wrapper, Mapping) and dict(wrapper) == dict(
        expected_wrapper
    ):
        return True
    if "matcher" in owned_entry:
        expected_matcher = owned_entry.get("matcher")
        if wrapper.get("matcher") != expected_matcher:
            return False
    return True


# ---------------------------------------------------------------------------
# JSON hook files (Claude settings.json / Codex hooks.json)
# ---------------------------------------------------------------------------


def _install_json_hooks(
    target: Path,
    cmd: str,
    previous_record: HostInstallRecord | None,
    *,
    events: Sequence[str] = HOOK_EVENTS,
    host: str | None = None,
) -> dict[str, Any]:
    settings, _existed = _load_json_object(target)
    backups: list[str] = (
        list(previous_record.backup_paths)
        if previous_record is not None
        else []
    )
    prev_by_event_cmd: dict[tuple[str, str], dict[str, Any]] = {}
    prev_created_event: dict[str, bool] = {}
    prev_all_entries: list[dict[str, Any]] = []
    prev_created_hooks_key = False
    if previous_record is not None:
        for entry in previous_record.installed_entries:
            if isinstance(entry, Mapping) and isinstance(
                entry.get("event"), str
            ):
                ev = entry["event"]
                entry_dict = dict(entry)
                prev_all_entries.append(entry_dict)
                entry_cmd = entry.get("command")
                if isinstance(entry_cmd, str):
                    prev_by_event_cmd[(ev, entry_cmd)] = entry_dict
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
        prev_same = prev_by_event_cmd.get((event, cmd))
        if not _hooks_contain_command(event_entries, cmd):
            wrapper = _make_hook_wrapper(event, cmd)
            event_entries.append(wrapper)
            changed = True
            created_by_tokenguard = True
            inherited_from_previous = False
            recorded_matcher: str | None = wrapper.get("matcher")
            recorded_wrapper: dict[str, Any] | None = wrapper
        elif prev_same is not None:
            created_by_tokenguard = _entry_is_owned(prev_same)
            inherited_from_previous = created_by_tokenguard
            if created_by_tokenguard:
                raw_wrapper = prev_same.get("wrapper")
                if isinstance(raw_wrapper, Mapping):
                    recorded_wrapper = dict(raw_wrapper)
                else:
                    recorded_wrapper = _make_hook_wrapper(event, cmd)
                if "matcher" in prev_same:
                    recorded_matcher = prev_same.get("matcher")
                else:
                    recorded_matcher = recorded_wrapper.get("matcher")
            else:
                recorded_matcher = None
                recorded_wrapper = None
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
        if host is not None:
            entry_record["host"] = host
        installed_entries.append(entry_record)

    # Preserve previously owned TokenGuard entries for older commands or
    # events that are still present in the file (e.g. across upgrades) so
    # uninstall can still remove them cleanly.
    recorded_pairs = {
        (entry["event"], entry["command"]) for entry in installed_entries
    }
    for prev_entry in prev_all_entries:
        prev_ev = prev_entry.get("event")
        prev_cmd = prev_entry.get("command")
        if not (isinstance(prev_ev, str) and isinstance(prev_cmd, str)):
            continue
        if (prev_ev, prev_cmd) in recorded_pairs:
            continue
        if _entry_is_owned(prev_entry) and _hooks_contain_command(
            hooks_obj.get(prev_ev), prev_cmd
        ):
            preserved = dict(prev_entry)
            preserved["created_by_tokenguard"] = True
            preserved["inherited_from_previous"] = True
            if host is not None and "host" not in preserved:
                preserved["host"] = host
            installed_entries.append(preserved)
            recorded_pairs.add((prev_ev, prev_cmd))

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
    known_commands: set[str],
    previous_record: HostInstallRecord | None,
    *,
    events: Sequence[str] | None = None,
    drop_empty_events: frozenset[str] = frozenset(),
) -> tuple[int, bool]:
    if not target.exists():
        return 0, False
    settings, _existed = _load_json_object(target)
    hooks_obj = settings.get("hooks")
    if not isinstance(hooks_obj, dict):
        return 0, False

    owned_by_event: dict[str, list[dict[str, Any]]] = {}
    created_event_by_event: dict[str, bool] = {}
    created_hooks_key = False
    if previous_record is not None:
        for entry in previous_record.installed_entries:
            if isinstance(entry, Mapping) and isinstance(
                entry.get("event"), str
            ):
                ev = entry["event"]
                if entry.get("created_event") is True:
                    created_event_by_event[ev] = True
                elif (
                    ev not in created_event_by_event
                    and "created_event" in entry
                ):
                    created_event_by_event[ev] = bool(entry["created_event"])
                if entry.get("created_hooks_key") is True:
                    created_hooks_key = True
                entry_cmd = entry.get("command")
                if (
                    _entry_is_owned(entry)
                    and isinstance(entry_cmd, str)
                    and entry_cmd.strip()
                ):
                    owned_by_event.setdefault(ev, []).append(dict(entry))

    removed = 0
    changed = False
    allowed_fallback_events = (
        frozenset(events) if events is not None else None
    )
    for event in list(hooks_obj.keys()):
        entries = hooks_obj.get(event)
        if not isinstance(entries, list):
            continue
        removed_in_event = 0
        if previous_record is not None and not (
            event in drop_empty_events and event not in owned_by_event
        ):
            pending_owned = list(owned_by_event.get(event, ()))
            if not pending_owned:
                new_entries = list(entries)
            else:
                # Pass 1: match exact TokenGuard-created wrappers first so
                # untouched TokenGuard entries are removed before touching any
                # wrapper a user also customized.
                dropped_indices: set[int] = set()
                for idx, wrapper in enumerate(entries):
                    if not isinstance(wrapper, dict) or not isinstance(
                        wrapper.get("hooks"), list
                    ):
                        continue
                    match_pos: int | None = None
                    for pos, owned in enumerate(pending_owned):
                        expected_wrapper = owned.get("wrapper")
                        if isinstance(expected_wrapper, Mapping) and dict(
                            wrapper
                        ) == dict(expected_wrapper):
                            match_pos = pos
                            break
                    if match_pos is not None:
                        owned = pending_owned.pop(match_pos)
                        delta = sum(
                            1
                            for hook in wrapper["hooks"]
                            if isinstance(hook, dict)
                            and hook.get("command") == owned["command"]
                        )
                        removed += delta
                        removed_in_event += delta
                        dropped_indices.add(idx)
                        changed = True

                # Pass 2: handle wrappers the user also appended hooks into,
                # or legacy manifest entries without a stored wrapper snapshot.
                new_entries = []
                for idx, wrapper in enumerate(entries):
                    if idx in dropped_indices:
                        continue
                    if (
                        not pending_owned
                        or not isinstance(wrapper, dict)
                        or not isinstance(wrapper.get("hooks"), list)
                    ):
                        new_entries.append(wrapper)
                        continue
                    original_hooks = wrapper["hooks"]
                    remaining_hooks: list[Any] = []
                    for hook in original_hooks:
                        matched_pos: int | None = None
                        if isinstance(hook, dict) and isinstance(
                            hook.get("command"), str
                        ):
                            for pos, owned in enumerate(pending_owned):
                                if hook[
                                    "command"
                                ] == owned["command"] and (
                                    _wrapper_matches_owned_entry(
                                        wrapper, owned
                                    )
                                ):
                                    matched_pos = pos
                                    break
                        if matched_pos is not None:
                            pending_owned.pop(matched_pos)
                            removed += 1
                            removed_in_event += 1
                            changed = True
                        else:
                            remaining_hooks.append(hook)
                    if remaining_hooks:
                        if len(remaining_hooks) != len(original_hooks):
                            updated_wrapper = dict(wrapper)
                            updated_wrapper["hooks"] = remaining_hooks
                            new_entries.append(updated_wrapper)
                        else:
                            new_entries.append(wrapper)
                    elif len(remaining_hooks) != len(original_hooks):
                        changed = True  # emptied wrapper is dropped
                    else:
                        new_entries.append(wrapper)
        else:
            # Manifest missing (or legacy drop_empty_events cleanup):
            # best-effort fallback scoped to host events / legacy events.
            if (
                allowed_fallback_events is not None
                and event not in allowed_fallback_events
                and event not in drop_empty_events
            ):
                continue
            new_entries = []
            for wrapper in entries:
                if not isinstance(wrapper, dict) or not isinstance(
                    wrapper.get("hooks"), list
                ):
                    new_entries.append(wrapper)
                    continue
                original_hooks = wrapper["hooks"]
                remaining_hooks = []
                for hook in original_hooks:
                    if (
                        isinstance(hook, dict)
                        and isinstance(hook.get("command"), str)
                        and hook["command"] in known_commands
                    ):
                        removed += 1
                        removed_in_event += 1
                        changed = True
                    else:
                        remaining_hooks.append(hook)
                if remaining_hooks:
                    if len(remaining_hooks) != len(original_hooks):
                        updated_wrapper = dict(wrapper)
                        updated_wrapper["hooks"] = remaining_hooks
                        new_entries.append(updated_wrapper)
                    else:
                        new_entries.append(wrapper)
                elif len(remaining_hooks) != len(original_hooks):
                    changed = True  # emptied wrapper is dropped
                else:
                    new_entries.append(wrapper)

        if new_entries:
            hooks_obj[event] = new_entries
        else:
            if created_event_by_event.get(event) is True or (
                removed_in_event > 0 and event in drop_empty_events
            ):
                del hooks_obj[event]
                changed = True
            else:
                if entries:
                    changed = True
                hooks_obj[event] = []

    if not hooks_obj and created_hooks_key and "hooks" in settings:
        del settings["hooks"]
        changed = True

    if changed:
        _atomic_write_text(
            target,
            json.dumps(settings, ensure_ascii=False, indent=2) + "\n",
        )
    return removed, changed


def _record_known_commands(
    record: HostInstallRecord | None,
) -> set[str]:
    known: set[str] = set()
    if record is None:
        return known
    for entry in record.installed_entries:
        if isinstance(entry, Mapping) and _entry_is_owned(entry):
            cmd = entry.get("command")
            if isinstance(cmd, str) and cmd.strip():
                known.add(cmd)
    return known


def _fallback_command(state_dir: Path, host: str) -> str | None:
    if not config_path(state_dir).is_file():
        return None
    try:
        cfg = load_config(state_dir)
    except Exception:  # noqa: BLE001 - best effort fallback
        return None
    client = hook_client_path_for(cfg.repo_root)
    if host == "claude":
        return build_claude_hook_command(
            cfg.python_exe, client, cfg.state_dir
        )
    return build_codex_hook_command(cfg.python_exe, client, cfg.state_dir)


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
    state_dir: Path,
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
    known = _record_known_commands(previous_record)
    if previous_record is None:
        fallback = _fallback_command(state_dir, "claude")
        if fallback:
            known.add(fallback)
    removed, changed = _uninstall_json_hooks(
        target, known, previous_record, events=CLAUDE_HOOK_EVENTS
    )
    manifest.remove_host("claude")
    return {
        "host": "claude",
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


def _detect_codex_clients(
    *,
    home: Path | None = None,
    bundled_cli_candidates: Sequence[Path] | None = None,
    desktop_app_paths: Sequence[Path] | None = None,
    cli_path: Any = _UNSET,
) -> dict[str, Any]:
    """Read-only detection of Codex Desktop, CLI, and IDE extensions."""
    user_home = Path.home() if home is None else Path(home)
    cli_candidates = (
        _CODEX_DESKTOP_BUNDLED_CLI_CANDIDATES
        if bundled_cli_candidates is None
        else bundled_cli_candidates
    )
    app_paths = (
        _CODEX_DESKTOP_APP_PATHS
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
    try:
        proc = subprocess.Popen(
            [binary, "app-server", "--stdio"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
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


def _inspect_codex_hook_trust_fallback(
    codex_home: Path, cmd: str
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
            parsed = tomllib.loads(_read_text_lossless(config_toml))
        except (tomllib.TOMLDecodeError, OSError, UnicodeDecodeError):
            parsed = {}
        hooks_table = parsed.get("hooks")
        if isinstance(hooks_table, Mapping):
            raw_state = hooks_table.get("state")
            if isinstance(raw_state, Mapping):
                hooks_state = raw_state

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
        is_trusted = (
            enabled is True
            and isinstance(trusted_hash, str)
            and bool(trusted_hash.strip())
        )
        entries.append(
            {
                "key": key,
                "currentHash": trusted_hash if is_trusted else None,
                "trustStatus": "trusted" if is_trusted else "untrusted",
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


def _inspect_codex_hook_trust(
    codex_home: Path,
    cmd: str,
    *,
    clients: Mapping[str, Any] | None = None,
    timeout_s: float = _CODEX_HOOK_TRUST_RPC_TIMEOUT_S,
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
    binary = detected.get("desktop_bundled_cli") or detected.get("cli_path")
    if isinstance(binary, str) and binary.strip():
        rpc_hooks = _query_codex_hooks_list_rpc(
            binary.strip(), codex_home, timeout_s=timeout_s
        )
        if rpc_hooks is not None:
            resolved_hooks = hooks_json.resolve(strict=False)
            matched: list[dict[str, Any]] = []
            for item in rpc_hooks:
                if item.get("command") != cmd:
                    continue
                source_path = item.get("sourcePath")
                if isinstance(source_path, str) and source_path.strip():
                    try:
                        if (
                            Path(source_path).resolve(strict=False)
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

    return _inspect_codex_hook_trust_fallback(codex_home, cmd)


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

    existing_state = (
        existing.get("hooks", {}).get("state", {})
        if isinstance(existing.get("hooks"), Mapping)
        else {}
    )
    if isinstance(existing_state, Mapping) and all(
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
    owned_keys: set[str],
    target: Path,
) -> tuple[str, int]:
    if not owned_keys or not text:
        return text, 0
    newline = _detect_newline(text)
    sections = _split_toml_sections(text)
    kept_sections: list[list[str]] = []
    removed = 0
    for section_key, lines in sections:
        if section_key is not None and section_key in owned_keys:
            removed += 1
            continue
        kept_sections.append(lines)
    if removed == 0:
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
    hooks_tbl = validated.get("hooks")
    state_tbl = (
        hooks_tbl.get("state") if isinstance(hooks_tbl, Mapping) else None
    )
    if isinstance(state_tbl, Mapping):
        remaining = owned_keys.intersection(state_tbl.keys())
        if remaining:
            raise ValueError(
                f"Failed to remove TokenGuard hook trust keys from {target}: "
                f"{sorted(remaining)}"
            )
    return new_text, removed


def _record_owned_codex_trust_keys(
    record: HostInstallRecord | None,
) -> list[str]:
    keys: list[str] = []
    if record is None:
        return keys
    for entry in record.installed_entries:
        if (
            isinstance(entry, Mapping)
            and entry.get("kind") == _CODEX_TRUST_ENTRY_KIND
            and isinstance(entry.get("key"), str)
            and entry["key"].strip()
            and entry["key"] not in keys
        ):
            keys.append(entry["key"])
    return keys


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
    owned_trust_keys = _record_owned_codex_trust_keys(previous_record)
    trust_changed = False
    trusted_hook_keys: list[str] = []
    if trust_codex_hooks:
        trust_probe = _inspect_codex_hook_trust(home, cmd, clients=clients)
        rpc_entries: list[tuple[str, str]] = []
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
                    rpc_entries.append((key, current_hash))
        if rpc_entries:
            existing_toml = (
                _read_text_lossless(config_toml)
                if config_toml.exists()
                else ""
            )
            new_toml, trust_changed = _upsert_codex_hook_trust_toml(
                existing_toml, rpc_entries, config_toml
            )
            if trust_changed:
                backup = _ensure_backup(config_toml, backups)
                if backup is not None:
                    backups.append(backup)
                _atomic_write_text(config_toml, new_toml)
            for key, _hash in rpc_entries:
                trusted_hook_keys.append(key)
                if key not in owned_trust_keys:
                    owned_trust_keys.append(key)
        else:
            warnings.append("codex_trust_rpc_unavailable")

    installed_entries = list(merged["installed_entries"])
    for key in owned_trust_keys:
        installed_entries.append(
            {"kind": _CODEX_TRUST_ENTRY_KIND, "key": key}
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
    state_dir: Path,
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
    known = _record_known_commands(previous_record)
    fallback = _fallback_command(state_dir, "codex")
    if fallback:
        known.add(fallback)
    removed, changed = _uninstall_json_hooks(
        target,
        known,
        previous_record,
        events=CODEX_HOOK_EVENTS,
        drop_empty_events=frozenset({"PostToolUseFailure"}),
    )
    trust_removed = 0
    owned_trust_keys = set(_record_owned_codex_trust_keys(previous_record))
    if owned_trust_keys and config_toml.exists():
        toml_text = _read_text_lossless(config_toml)
        new_toml, trust_removed = _remove_codex_hook_trust_toml(
            toml_text, owned_trust_keys, config_toml
        )
        if trust_removed > 0:
            _atomic_write_text(config_toml, new_toml)
            changed = True
    manifest.remove_host("codex")
    return {
        "host": "codex",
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
    sub: Any, known_pairs: list[tuple[str, str]]
) -> bool:
    if not isinstance(sub, Mapping):
        return False
    sub_id = sub.get("id")
    sub_norm = _norm_path_str(str(sub.get("name", "")))
    return any(
        sub_id == pid and sub_norm == norm for pid, norm in known_pairs
    )


def _dsh_contains_any(
    data: list[Any], known_pairs: list[tuple[str, str]]
) -> bool:
    for item in data:
        if not isinstance(item, Mapping):
            continue
        insert = item.get("insert")
        if not isinstance(insert, list):
            continue
        for sub in insert:
            if _dsh_sub_matches(sub, known_pairs):
                return True
    return False


def _install_dsh(
    cfg: PluginConfig,
    previous_record: HostInstallRecord | None,
    dsh_home: Path | str | None,
    manifest: InstallManifest,
) -> dict[str, Any]:
    home = _resolve_dsh_home(dsh_home)
    target = home / "cordis.patch.yml"
    plugin_entry = dsh_plugin_entry_path(cfg.repo_root).as_posix()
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
    manifest.set_host(
        HostInstallRecord(
            host="dsh",
            config_paths=(str(target),),
            backup_paths=tuple(backups),
            installed_entries=[
                {"id": DSH_PLUGIN_ID, "name": plugin_entry}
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

    known_raw: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    if previous_record is not None:
        for entry in previous_record.installed_entries:
            if isinstance(entry, Mapping) and entry.get("id"):
                pid = str(entry["id"])
                raw_name = str(entry.get("name", ""))
                key = (pid, _norm_path_str(raw_name))
                if key not in seen:
                    seen.add(key)
                    known_raw.append((pid, raw_name))
    if config_path(state_dir).is_file():
        try:
            cfg = load_config(state_dir)
        except Exception:  # noqa: BLE001 - best effort fallback
            cfg = None
        if cfg is not None:
            raw_name = dsh_plugin_entry_path(cfg.repo_root).as_posix()
            key = (DSH_PLUGIN_ID, _norm_path_str(raw_name))
            if key not in seen:
                seen.add(key)
                known_raw.append((DSH_PLUGIN_ID, raw_name))

    known_pairs = [
        (pid, _norm_path_str(raw_name))
        for pid, raw_name in known_raw
    ]
    removed = 0
    changed = False
    if target.exists() and known_pairs:
        text = _read_text_lossless(target)
        candidate = text
        candidate_removed = 0
        for pid, raw_name in known_raw:
            block = _dsh_block(raw_name, pid)
            count = candidate.count(block)
            if count:
                candidate = candidate.replace(block, "")
                candidate_removed += count
        new_text: str | None = None
        if candidate_removed > 0:
            try:
                parsed_candidate = yaml.safe_load(candidate)
            except yaml.YAMLError:
                parsed_candidate = None
                valid_candidate = False
            else:
                if parsed_candidate is None:
                    parsed_candidate = []
                valid_candidate = isinstance(parsed_candidate, list)
            if valid_candidate and not _dsh_contains_any(
                parsed_candidate, known_pairs
            ):
                new_text = candidate
                removed = candidate_removed
                changed = True
        if new_text is None:
            data = _parse_patch_list(text, target)
            new_data: list[Any] = []
            removed = 0
            changed = False
            for item in data:
                if isinstance(item, Mapping) and isinstance(
                    item.get("insert"), list
                ):
                    insert = item["insert"]
                    if not insert:
                        new_data.append(item)
                        continue
                    kept: list[Any] = []
                    item_removed = 0
                    for sub in insert:
                        if _dsh_sub_matches(sub, known_pairs):
                            item_removed += 1
                        else:
                            kept.append(sub)
                    if item_removed:
                        removed += item_removed
                        changed = True
                    if not kept:
                        if item_removed:
                            continue
                        new_data.append(item)
                        continue
                    if item_removed:
                        updated = dict(item)
                        updated["insert"] = kept
                        new_data.append(updated)
                    else:
                        new_data.append(item)
                else:
                    new_data.append(item)
            if changed:
                if new_data:
                    new_text = yaml.safe_dump(
                        new_data, sort_keys=False, allow_unicode=True
                    )
                else:
                    new_text = "[]\n"
        if changed and new_text is not None:
            _atomic_write_text(target, new_text)
    manifest.remove_host("dsh")
    return {
        "host": "dsh",
        "ok": True,
        "removed": removed,
        "changed": changed,
        "config_path": str(target),
    }


# ---------------------------------------------------------------------------
# Public install / uninstall / verify API
# ---------------------------------------------------------------------------


def install_hosts(
    cfg: PluginConfig,
    *,
    hosts: Sequence[str] = ("claude", "codex", "dsh"),
    claude_settings_path: Path | str | None = None,
    codex_home: Path | str | None = None,
    dsh_home: Path | str | None = None,
    force: bool = False,
    trust_codex_hooks: bool = False,
) -> dict[str, Any]:
    normalized = _normalize_hosts(hosts)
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
        else:
            report = _install_dsh(
                cfg, previous, dsh_home, manifest
            )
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
    hosts: Sequence[str] = ("claude", "codex", "dsh"),
    claude_settings_path: Path | str | None = None,
    codex_home: Path | str | None = None,
    dsh_home: Path | str | None = None,
) -> dict[str, Any]:
    normalized = _normalize_hosts(hosts)
    state = resolve_state_dir(state_dir)
    manifest = load_manifest(state)
    reports: dict[str, dict[str, Any]] = {}
    for host in normalized:
        previous = manifest.get_host(host)
        if host == "claude":
            report = _uninstall_claude(
                state, previous, claude_settings_path, manifest
            )
        elif host == "codex":
            report = _uninstall_codex(
                state, previous, codex_home, manifest
            )
        else:
            report = _uninstall_dsh(
                state, previous, dsh_home, manifest
            )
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
        if not isinstance(entries, list) or not _hooks_contain_command(
            entries, cmd
        ):
            missing.append(event)
    return True, missing, []


def verify_host_installations(
    cfg: PluginConfig,
    *,
    claude_settings_path: Path | str | None = None,
    codex_home: Path | str | None = None,
    dsh_home: Path | str | None = None,
) -> dict[str, Any]:
    client = hook_client_path_for(cfg.repo_root)

    # Claude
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
    claude_report = {
        "host": "claude",
        "installed": bool(claude_exists and not claude_missing),
        "config_path": str(claude_target),
        "exists": claude_exists,
        "missing_events": claude_missing,
        "command": claude_cmd,
        "warnings": claude_warnings,
    }

    # Codex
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
    codex_trust = _inspect_codex_hook_trust(
        codex_root, codex_cmd, clients=codex_clients
    )
    hook_trust_status = str(codex_trust.get("status") or "unknown")
    untrusted_hook_keys = list(codex_trust.get("untrusted_hook_keys") or [])
    if hook_trust_status in {"untrusted", "modified"}:
        codex_warnings.append("codex_hooks_untrusted")
    if codex_clients.get("desktop_installed"):
        codex_warnings.append("codex_desktop_restart_recommended")
    codex_report = {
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

    # DSH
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
    dsh_report = {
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

    hosts = {
        "claude": claude_report,
        "codex": codex_report,
        "dsh": dsh_report,
    }
    return {
        "all_installed": all(
            bool(hosts[host]["installed"]) for host in SUPPORTED_HOSTS
        ),
        "hosts": hosts,
    }


__all__ = [
    "CLAUDE_HOOK_EVENTS",
    "CLAUDE_LIFECYCLE_HOOK_EVENTS",
    "CODEX_HOOK_EVENTS",
    "CODEX_TRUST_NOTICE",
    "COMMON_HOOK_EVENTS",
    "DSH_PLUGIN_ID",
    "HOOK_EVENTS",
    "INSTALLER_VERSION",
    "MATCHER_EVENTS",
    "SUPPORTED_HOSTS",
    "build_claude_hook_command",
    "build_codex_hook_command",
    "dsh_plugin_entry_path",
    "hook_client_path_for",
    "install_hosts",
    "uninstall_hosts",
    "verify_host_installations",
]
