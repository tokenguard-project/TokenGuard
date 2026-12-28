"""User-facing CLI for the TokenGuard user plugin.

Invoked as ``python -m src.harness.user_plugin.cli``.  Every subcommand accepts
``--state-dir`` and ``--json`` both before and after the subcommand name.  Raw
API keys are never printed or logged: config payloads always pass through
``PluginConfig.to_redacted_dict()``.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from multiprocessing.connection import Client
from pathlib import Path
from typing import Any

from src.harness.user_plugin.config import (
    ALL_SUPPORTED_HOSTS,
    REDACTED_VALUE,
    VALID_MODES,
    VALID_SEMANTIC_MODES,
    ConfigError,
    PluginConfig,
    _default_python_exe,
    _default_repo_root,
    apply_restrictive_permissions,
    compute_pipe_address,
    config_path,
    daemon_info_path,
    effective_pipe_address,
    effective_semantic_mode,
    infer_bundle_root_for_exe,
    is_frozen_binary_exe,
    is_key_missing_for_full,
    load_config,
    load_manifest,
    resolve_api_key,
    resolve_state_dir,
    rotate_file_if_oversized,
    save_config,
)
from src.harness.user_plugin.daemon import (
    _is_pid_alive,
    _read_daemon_info,
    send_control_request,
)
from src.harness.user_plugin.export import export_rq5_dataset
from src.harness.user_plugin.host_metadata import PRODUCT_HOSTS
from src.harness.user_plugin.installer import (
    DEFAULT_HOSTS,
    _format_hook_command,
    hook_client_path_for,
    install_hosts,
    normalize_hosts,
    uninstall_hosts,
    verify_cursor,
    verify_host_installations,
)
from src.harness.user_plugin.judge_contracts import HostContext
from src.harness.user_plugin.judge_runtime import build_judge_router
from src.harness.user_plugin.policy import FULL_PRESET
from src.harness.user_plugin.savings import (
    format_savings_report,
    savings_log_path,
    status_snapshot_path,
    summarize_savings,
)
from src.harness.user_plugin.telemetry import (
    SessionLedgerStore,
    TelemetryLogger,
    read_fail_open_summary,
)
from src.harness.user_plugin.usage import (
    PRICE_VERSION,
    diff_usage,
    estimate_cost_dual,
    extract_session_usage,
    get_usd_to_cny_rate,
)

DAEMON_LOG_FILENAME: str = "daemon.log"
DAEMON_LOG_MAX_BYTES: int = 5 * 1024 * 1024
DAEMON_LOG_BACKUPS: int = 2
_REPORT_HOSTS: frozenset[str] = frozenset(ALL_SUPPORTED_HOSTS)

_SET_OFF_SEMANTICS = (
    "Emergency stop: stops active sessions immediately and marks them "
    "truncated."
)
_SET_MODE_SEMANTICS = (
    "Applies to new sessions only; already-enrolled sessions keep their "
    "locked condition."
)


def _build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--state-dir", default=argparse.SUPPRESS, help="Plugin state directory"
    )
    common.add_argument(
        "--json",
        dest="json",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Emit machine-readable JSON",
    )

    parser = argparse.ArgumentParser(
        prog=(
            "tokenguard"
            if getattr(sys, "frozen", False)
            else "python -m src.harness.user_plugin.cli"
        ),
        parents=[common],
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    install = subparsers.add_parser(
        "install", parents=[common], help="Install plugin host hooks"
    )
    install.add_argument(
        "--api-key", help="Legacy flag. Use --api-key-env instead."
    )
    install.add_argument("--api-key-env", default=None)
    install.add_argument("--api-base-url", default=None)
    install.add_argument("--semantic-model", default=None)
    install.add_argument("--mode", choices=VALID_MODES, default=None)
    install.add_argument("--preset", default=None)
    install.add_argument(
        "--semantic-mode", choices=VALID_SEMANTIC_MODES, default=None
    )
    install.add_argument("--local-only", action="store_true")
    install.add_argument(
        "--semantic-backend", choices=("auto", "native", "custom", "local_only")
    )
    install.add_argument("--no-host-native", action="store_true")
    install.add_argument(
        "--capture-env-key", action="store_true",
        help="Legacy flag. Only the environment variable name is saved.",
    )
    install.add_argument("--participant-id", default=None)
    install.add_argument("--period", default=None)
    install.add_argument("--sequence", default=None)
    install.add_argument("--task-id", default=None)
    install.add_argument("--force", action="store_true")
    install.add_argument(
        "--trust-codex-hooks",
        action="store_true",
        default=False,
        help="Auto-trust TokenGuard's own Codex hooks in config.toml",
    )
    install.add_argument("--python-exe", default=None)
    install.add_argument("--pipe-name", default=None)
    install.add_argument(
        "--start",
        dest="start",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Start the background daemon immediately after installing",
    )

    uninstall = subparsers.add_parser(
        "uninstall", parents=[common], help="Uninstall plugin host hooks"
    )

    subparsers.add_parser(
        "start", parents=[common], help="Start the background daemon"
    )
    subparsers.add_parser(
        "stop", parents=[common], help="Stop the background daemon"
    )
    status = subparsers.add_parser(
        "status", parents=[common], help="Show daemon and config status"
    )
    status.add_argument(
        "--pill",
        action="store_true",
        default=False,
        help="Print compact single-line status badge from status.json (no IPC)",
    )

    savings = subparsers.add_parser(
        "savings",
        parents=[common],
        help="Show real-time estimated and net token savings",
    )
    savings.add_argument(
        "--session", default=None, help="Filter savings by session ID"
    )
    savings.add_argument(
        "--host",
        choices=ALL_SUPPORTED_HOSTS,
        default=None,
        help="Filter savings by host",
    )
    savings.add_argument(
        "--tail",
        type=int,
        default=20,
        help="Number of recent savings events to include",
    )
    savings.add_argument(
        "--watch",
        action="store_true",
        default=False,
        help="Follow savings.log in real time across rotation/truncation",
    )
    savings.add_argument(
        "--interval",
        type=float,
        default=0.5,
        help="Polling interval in seconds for --watch",
    )

    report = subparsers.add_parser(
        "report",
        parents=[common],
        help="Show side-by-side heuristic savings and native-log ground truth for a session",
    )
    report.add_argument(
        "--session", required=True, help="Root session ID to inspect"
    )
    report.add_argument("--pricing-version", default=None)

    set_mode = subparsers.add_parser(
        "set-mode", parents=[common], help="Change governance mode"
    )
    set_mode.add_argument("mode", choices=VALID_MODES)

    doctor = subparsers.add_parser(
        "doctor", parents=[common], help="Diagnose configuration and hosts"
    )
    for command in (install, uninstall, doctor):
        command.add_argument(
            "--hosts",
            default=None if command is doctor else ",".join(DEFAULT_HOSTS),
            help=f"Comma-separated hosts ({', '.join(ALL_SUPPORTED_HOSTS)}), all, or auto",
        )
        command.add_argument("--claude-settings")
        command.add_argument("--codex-home")
        command.add_argument("--dsh-home")
        command.add_argument("--antigravity-hooks", type=Path)
        command.add_argument("--cursor-hooks", type=Path)
    doctor.add_argument("--host", choices=PRODUCT_HOSTS, dest="hosts")
    doctor.add_argument(
        "--skip-probe", action="store_true",
        help="Skip live hook probes and report static host and semantic diagnostics.",
    )

    export = subparsers.add_parser(
        "export-rq5", parents=[common], help="Export the RQ5 dataset"
    )
    export.add_argument("--out", required=True)
    export.add_argument("--pricing-version", default=None)

    return parser


def _split_hosts(value: str) -> tuple[str, ...]:
    hosts = normalize_hosts([part for part in value.split(",") if part.strip()])
    if not hosts:
        raise ValueError("--hosts must name at least one host or detect an installed host")
    return hosts


def _host_paths(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "claude_settings_path": args.claude_settings,
        "codex_home": args.codex_home,
        "dsh_home": args.dsh_home,
        "antigravity_hooks_path": args.antigravity_hooks,
        "cursor_hooks_path": args.cursor_hooks,
    }


def _emit(payload: Mapping[str, Any], as_json: bool) -> None:
    if as_json:
        print(
            json.dumps(
                dict(payload), ensure_ascii=False, indent=2, sort_keys=True
            )
        )
        return
    for key in sorted(payload):
        value = payload[key]
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False, sort_keys=True)
        print(f"{key}: {value}")


def _configured_pipe_name(state_dir: Path) -> str | None:
    try:
        return load_config(state_dir).pipe_name
    except Exception:  # noqa: BLE001 - fall back to derived pipe address
        return None


def _control_request(
    state_dir: Path,
    cmd: str,
    *,
    payload: Mapping[str, Any] | None = None,
    timeout_ms: int = 1500,
    pipe_name: str | None = None,
) -> dict[str, Any] | None:
    resolved_pipe = (
        pipe_name if pipe_name is not None else _configured_pipe_name(state_dir)
    )
    try:
        response = send_control_request(
            state_dir,
            cmd,
            payload=payload,
            pipe_name=resolved_pipe,
            timeout_ms=timeout_ms,
        )
    except (OSError, TimeoutError, ValueError, EOFError):
        return None
    if not isinstance(response, dict):
        return None
    return response


def _ping_body(
    state_dir: Path, timeout_ms: int = 500
) -> dict[str, Any] | None:
    response = _control_request(state_dir, "ping", timeout_ms=timeout_ms)
    if response is None:
        return None
    body = response.get("body")
    if isinstance(body, dict) and body.get("ok") is not False:
        return dict(body)
    return None


# ---------------------------------------------------------------------------
# install / uninstall
# ---------------------------------------------------------------------------


def _cmd_install(
    args: argparse.Namespace,
    state_dir: Path,
    parser: argparse.ArgumentParser,
) -> tuple[int, dict[str, Any]]:
    existing = load_config(state_dir)
    try:
        hosts = _split_hosts(args.hosts)
    except ValueError as exc:
        parser.error(str(exc))

    api_key_env = (
        args.api_key_env.strip()
        if isinstance(args.api_key_env, str) and args.api_key_env.strip()
        else existing.api_key_env
    )

    if args.api_key is not None:
        print(
            "Ignoring --api-key. Set the credential in your environment and use "
            "--api-key-env to name the variable.",
            file=sys.stderr,
        )
    # Preserve the legacy full-mode request while discarding the credential.
    default_mode = "full" if args.api_key else "auto"
    preference = "local_only" if args.local_only else args.semantic_mode or default_mode
    if preference == "local_only":
        backend = "local_only"
    elif args.semantic_backend is not None:
        backend = args.semantic_backend
    elif existing.semantic.backend == "local_only":
        backend = "auto"
    else:
        backend = existing.semantic.backend
    if args.no_host_native:
        allow_host_native = False
        allow_host_env_credentials = False
    elif (
        args.semantic_mode in ("auto", "full")
        or args.semantic_backend in ("auto", "native")
    ):
        allow_host_native = True
        allow_host_env_credentials = True
    else:
        allow_host_native = existing.semantic.allow_host_native
        allow_host_env_credentials = existing.semantic.allow_host_env_credentials
    semantic = dataclasses.replace(
        existing.semantic,
        backend=backend,
        allow_host_native=allow_host_native,
        allow_host_env_credentials=allow_host_env_credentials,
    )
    default_preset = FULL_PRESET
    preset = (
        args.preset
        if isinstance(args.preset, str) and args.preset.strip()
        else default_preset
    )

    rq5 = dict(existing.rq5)
    for key, value in (
        ("participant_id", args.participant_id),
        ("period", args.period),
        ("sequence", args.sequence),
        ("task_id", args.task_id),
    ):
        if value is not None:
            rq5[key] = value

    registered = load_manifest(state_dir).hosts
    enabled = tuple(dict.fromkeys((*hosts, *registered)))
    changes: dict[str, Any] = {
        "state_dir": str(state_dir),
        "mode": args.mode if args.mode is not None else existing.mode,
        "preset": preset,
        "semantic_mode_preference": preference,
        "semantic": semantic,
        "hosts_enabled": enabled,
        "api_key_env": api_key_env,
        "api_key": None,
        "rq5": rq5,
    }
    if args.api_base_url is not None:
        changes["api_base_url"] = args.api_base_url
    if args.semantic_model is not None:
        changes["semantic_model"] = args.semantic_model
    if args.python_exe is not None:
        changes["python_exe"] = args.python_exe
        inferred_root = infer_bundle_root_for_exe(args.python_exe)
        if inferred_root is not None:
            changes["repo_root"] = inferred_root
    else:
        changes["python_exe"] = _default_python_exe()
        changes["repo_root"] = _default_repo_root()
    if args.pipe_name is not None:
        changes["pipe_name"] = args.pipe_name
    try:
        new_cfg = dataclasses.replace(existing, **changes)
    except ConfigError as exc:
        parser.error(str(exc))
        raise

    try:
        normalized_hosts = install_hosts(
            new_cfg,
            hosts=hosts,
            **_host_paths(args),
            force=bool(args.force),
            trust_codex_hooks=bool(getattr(args, "trust_codex_hooks", False)),
        )
    except ValueError as exc:
        parser.error(str(exc))
        raise

    save_config(new_cfg)
    config_report = new_cfg.to_redacted_dict()
    if args.api_key is not None:
        config_report["api_key"] = REDACTED_VALUE
    payload: dict[str, Any] = {
        "ok": True,
        "config": config_report,
        "effective_semantic_mode": effective_semantic_mode(new_cfg),
        "key_configured": bool(resolve_api_key(new_cfg)),
        "install": normalized_hosts,
    }
    if getattr(args, "start", False):
        start_code, start_payload = _cmd_start(args, state_dir)
        payload["daemon"] = start_payload
        if start_code != 0:
            payload["ok"] = False
            return start_code, payload
    return 0, payload


def _cmd_uninstall(
    args: argparse.Namespace,
    state_dir: Path,
    parser: argparse.ArgumentParser,
) -> tuple[int, dict[str, Any]]:
    try:
        report = uninstall_hosts(
            state_dir,
            hosts=_split_hosts(args.hosts),
            **_host_paths(args),
        )
    except ValueError as exc:
        parser.error(str(exc))
        raise

    if config_path(state_dir).is_file():
        cfg = load_config(state_dir)
        remaining = tuple(
            host for host in cfg.hosts_enabled
            if host not in report["hosts"] or not report["hosts"][host]["ok"]
        )
        if remaining != cfg.hosts_enabled:
            save_config(dataclasses.replace(cfg, hosts_enabled=remaining, api_key=None))
    return (0 if report["ok"] else 1), {
        "ok": report["ok"], "uninstall": report, "state_dir": str(state_dir)
    }


# ---------------------------------------------------------------------------
# daemon lifecycle
# ---------------------------------------------------------------------------


def _windows_daemon_creationflags() -> int:
    try:
        from src.harness.user_plugin.win_compat import (  # type: ignore[import-not-found]
            windows_daemon_creationflags,
        )
    except ImportError:
        windows_daemon_creationflags = None
    if windows_daemon_creationflags is not None:
        flags = int(windows_daemon_creationflags())
        if flags:
            return flags
    return int(
        getattr(subprocess, "CREATE_NO_WINDOW", 0)
        | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    )


def _ensure_state_dir(state_dir: Path) -> None:
    missing: list[Path] = []
    current = state_dir
    while not current.exists():
        missing.append(current)
        parent = current.parent
        if parent == current:
            break
        current = parent
    state_dir.mkdir(parents=True, exist_ok=True)
    for directory in reversed(missing):
        apply_restrictive_permissions(directory)


def _cleanup_stale_runtime_files(state_dir: Path) -> bool:
    info_path = daemon_info_path(state_dir)
    info = _read_daemon_info(state_dir)
    if info is not None:
        pid = info.get("pid")
        if (
            isinstance(pid, int)
            and not isinstance(pid, bool)
            and _is_pid_alive(pid)
        ):
            return False

    cleaned = False
    if info_path.exists() or info_path.is_symlink():
        try:
            info_path.unlink()
            cleaned = True
        except OSError:
            pass

    if os.name != "nt":
        candidates: set[Path] = set()
        try:
            cfg = load_config(state_dir)
            candidates.add(Path(effective_pipe_address(cfg)))
        except Exception:  # noqa: BLE001 - fall back to derived socket path
            candidates.add(Path(compute_pipe_address(state_dir)))
        if info is not None and isinstance(info.get("address"), str):
            addr = info["address"].strip()
            if addr:
                candidates.add(Path(addr))
        for sock_path in candidates:
            if sock_path.exists() or sock_path.is_symlink():
                try:
                    sock_path.unlink()
                    cleaned = True
                except OSError:
                    pass
    return cleaned


def _cmd_start(
    args: argparse.Namespace, state_dir: Path
) -> tuple[int, dict[str, Any]]:
    body = _ping_body(state_dir, timeout_ms=500)
    if body is not None:
        return 0, {
            "ok": True,
            "already_running": True,
            "pid": body.get("pid"),
            "mode": body.get("mode"),
            "semantic_mode": body.get("semantic_mode"),
        }
    cfg = load_config(state_dir)
    env = dict(os.environ)
    frozen_exe = is_frozen_binary_exe(cfg.python_exe)
    if frozen_exe:
        cmd = [
            cfg.python_exe,
            "_daemon",
            "--state-dir",
            str(state_dir),
        ]
    else:
        existing_pythonpath = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{cfg.repo_root}{os.pathsep}{existing_pythonpath}"
            if existing_pythonpath
            else cfg.repo_root
        )
        cmd = [
            cfg.python_exe,
            "-m",
            "src.harness.user_plugin.daemon",
            "--state-dir",
            str(state_dir),
        ]
    _ensure_state_dir(state_dir)
    log_path = state_dir / DAEMON_LOG_FILENAME
    rotate_file_if_oversized(
        log_path, DAEMON_LOG_MAX_BYTES, backups=DAEMON_LOG_BACKUPS
    )
    try:
        log_handle = log_path.open("a", encoding="utf-8", newline="\n")
        apply_restrictive_permissions(log_path)
    except OSError as exc:
        return 1, {
            "ok": False,
            "error": f"daemon_log_open_failed:{type(exc).__name__}",
            "state_dir": str(state_dir),
            "log_path": str(log_path),
        }
    daemon_cwd = (
        cfg.repo_root if Path(cfg.repo_root).is_dir() else str(state_dir)
    )
    popen_kwargs: dict[str, Any] = {
        "cwd": daemon_cwd,
        "env": env,
        "stdin": subprocess.DEVNULL,
        "stdout": log_handle,
        "stderr": log_handle,
        "close_fds": True,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = _windows_daemon_creationflags()
    else:
        popen_kwargs["start_new_session"] = True
    try:
        subprocess.Popen(cmd, **popen_kwargs)
    except OSError as exc:
        return 1, {
            "ok": False,
            "error": f"daemon_start_failed:{type(exc).__name__}",
            "state_dir": str(state_dir),
            "log_path": str(log_path),
        }
    finally:
        try:
            log_handle.close()
        except OSError:
            pass
    # Cold-starting a freshly unpacked frozen binary on Intel macOS or under
    # Windows Defender can take >5s; poll immediately so warm starts stay fast.
    startup_timeout_s = 20.0 if frozen_exe else 10.0
    deadline = time.monotonic() + startup_timeout_s
    while True:
        body = _ping_body(state_dir, timeout_ms=500)
        if body is not None:
            return 0, {
                "ok": True,
                "started": True,
                "already_running": False,
                "pid": body.get("pid"),
                "mode": body.get("mode"),
                "semantic_mode": body.get("semantic_mode"),
                "state_dir": str(state_dir),
                "log_path": str(log_path),
            }
        if time.monotonic() >= deadline:
            break
        time.sleep(0.1)
    return 1, {
        "ok": False,
        "error": "daemon_start_timeout",
        "state_dir": str(state_dir),
        "log_path": str(log_path),
    }


def _cmd_stop(state_dir: Path) -> tuple[int, dict[str, Any]]:
    try:
        response = send_control_request(
            state_dir,
            "shutdown",
            pipe_name=_configured_pipe_name(state_dir),
            timeout_ms=1500,
        )
    except (OSError, TimeoutError, ValueError, EOFError):
        cleaned = _cleanup_stale_runtime_files(state_dir)
        return 0, {
            "ok": True,
            "stopped": False,
            "already_stopped": True,
            "cleaned_stale": cleaned,
            "state_dir": str(state_dir),
        }
    del response
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if not daemon_info_path(state_dir).exists():
            break
        if _ping_body(state_dir, timeout_ms=200) is None:
            break
        time.sleep(0.05)
    return 0, {
        "ok": True,
        "stopped": True,
        "already_stopped": False,
        "state_dir": str(state_dir),
    }


def _cmd_status(state_dir: Path) -> tuple[int, dict[str, Any]]:
    cfg = load_config(state_dir)
    manifest = load_manifest(state_dir)
    response = _control_request(state_dir, "status", timeout_ms=1000)
    if response is not None and isinstance(response.get("body"), dict):
        body = dict(response["body"])
        daemon: dict[str, Any] = {"running": True, **body}
        active_root_sessions = int(body.get("active_root_sessions", 0) or 0)
        active_scopes = int(body.get("active_scopes", 0) or 0)
    else:
        daemon = {"running": False}
        active_root_sessions = 0
        active_scopes = 0
    savings_summary = summarize_savings(state_dir, tail=0)
    compact_savings = {
        "interventions": savings_summary["interventions"],
        "blocks": savings_summary["blocks"],
        "est_saved_tokens": savings_summary["est_saved_tokens"],
        "est_saved_usd": savings_summary["est_saved_usd"],
        "est_saved_cny": savings_summary["est_saved_cny"],
        "aux_tokens": savings_summary["aux_tokens"],
        "aux_cost_usd": savings_summary["aux_cost_usd"],
        "aux_cost_cny": savings_summary["aux_cost_cny"],
        "net_saved_tokens": savings_summary["net_saved_tokens"],
        "net_saved_usd": savings_summary["net_saved_usd"],
        "net_saved_cny": savings_summary["net_saved_cny"],
        "measurement_kind": savings_summary["measurement_kind"],
        "log_path": savings_summary["log_path"],
    }
    payload = {
        "ok": True,
        "config": cfg.to_redacted_dict(),
        "hosts": {
            host: {
                "enabled": host in cfg.hosts_enabled,
                "installed": host in manifest.hosts,
            }
            for host in ALL_SUPPORTED_HOSTS
        },
        "effective_semantic_mode": effective_semantic_mode(cfg),
        "key_configured": bool(resolve_api_key(cfg)),
        "fail_open_summary": read_fail_open_summary(state_dir),
        "daemon": daemon,
        "active_root_sessions": active_root_sessions,
        "active_scopes": active_scopes,
        "savings": compact_savings,
    }
    return 0, payload


def _format_compact_tokens(tokens: int) -> str:
    sign = "+" if tokens >= 0 else "-"
    mag = abs(tokens)
    if mag >= 1_000_000:
        return f"{sign}{mag / 1_000_000:.1f}M"
    if mag >= 1_000:
        return f"{sign}{mag / 1_000:.1f}k"
    return f"{sign}{mag}"


def _format_pill_usd(amount: float) -> str:
    if amount < 0:
        return f"-${abs(amount):.2f}"
    return f"${amount:.2f}"


def _format_pill_cny(amount: float) -> str:
    if amount < 0:
        return f"-¥{abs(amount):.2f}"
    return f"¥{amount:.2f}"


def _format_status_pill(
    state_dir: Path,
) -> tuple[str, dict[str, Any] | None]:
    snap_path = status_snapshot_path(state_dir)
    snap: dict[str, Any] | None = None
    if snap_path.is_file():
        try:
            raw = json.loads(snap_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                snap = raw
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            snap = None

    if snap is None:
        cfg_file = config_path(state_dir)
        if cfg_file.is_file():
            try:
                cfg_raw = json.loads(cfg_file.read_text(encoding="utf-8"))
                if isinstance(cfg_raw, dict) and cfg_raw.get("mode") == "off":
                    return "TG:off", None
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                pass
        return "TG:down", None

    mode = str(snap.get("mode") or "active").strip() or "active"
    if mode == "off":
        return "TG:off", snap

    pid = snap.get("pid")
    alive = (
        bool(snap.get("running"))
        and isinstance(pid, int)
        and not isinstance(pid, bool)
        and _is_pid_alive(pid)
    )
    if not alive:
        return "TG:down", snap

    blocks = int(snap.get("blocks") or 0)
    est_tok = max(0, int(snap.get("est_saved_tokens") or 0))
    est_usd = max(0.0, float(snap.get("est_saved_usd") or 0.0))
    raw_est_cny = snap.get("est_saved_cny")
    if isinstance(raw_est_cny, (int, float)) and not isinstance(
        raw_est_cny, bool
    ):
        est_cny = max(0.0, float(raw_est_cny))
    else:
        est_cny = est_usd * get_usd_to_cny_rate()
    cost_part = f"{_format_pill_usd(est_usd)}/{_format_pill_cny(est_cny)}"
    badge = (
        f"TG:{mode} | {blocks} blk"
        f" | {_format_compact_tokens(est_tok)} tok"
        f" ({cost_part})"
    )
    return badge, snap


def _matches_watch_filters(
    line: str, *, session_id: str | None, host: str | None
) -> bool:
    if session_id and f"session={session_id}" not in line:
        return False
    if host and f"[{host.strip().lower()}]" not in line:
        return False
    return True


def _watch_savings_log(
    log_path: Path,
    *,
    tail: int = 20,
    interval: float = 0.5,
    session_id: str | None = None,
    host: str | None = None,
    out: Any = None,
    max_iterations: int | None = None,
) -> int:
    stream = out if out is not None else sys.stdout
    cur_ino: tuple[int, int] | None = None
    offset = 0
    prefix_digest = b""

    try:
        stream.write(f"Watching {log_path} (press Ctrl+C to stop)...\n")
        stream.flush()
        startup = True
        iterations = 0
        while startup or max_iterations is None or iterations < max_iterations:
            apply_tail = startup
            if not startup:
                time.sleep(interval)
                iterations += 1
            startup = False
            try:
                with log_path.open("rb") as handle:
                    st = os.fstat(handle.fileno())
                    new_ino = (st.st_dev, st.st_ino)
                    if new_ino != cur_ino or st.st_size < offset:
                        cur_ino = new_ino
                        offset = 0
                        prefix_digest = b""
                    digest = hashlib.sha256()
                    if offset:
                        # A rewrite can leave the bytes immediately before offset intact.
                        remaining = offset
                        while remaining and (block := handle.read(min(remaining, 64 * 1024))):
                            digest.update(block)
                            remaining -= len(block)
                        if remaining or digest.digest() != prefix_digest:
                            offset = 0
                            prefix_digest = b""
                            digest = hashlib.sha256()
                    if st.st_size <= offset:
                        continue
                    handle.seek(offset)
                    chunk = handle.read()
            except FileNotFoundError:
                cur_ino = None
                offset = 0
                prefix_digest = b""
                continue
            except OSError:
                continue
            last_nl = chunk.rfind(b"\n")
            if last_nl == -1:
                continue
            # Leave any partial line at the next read offset.
            complete = chunk[: last_nl + 1]
            offset += len(complete)
            digest.update(complete)
            prefix_digest = digest.digest()
            lines = [
                line.removesuffix("\r")
                for line in complete[:-1].decode("utf-8", errors="replace").split("\n")
                if _matches_watch_filters(
                    line, session_id=session_id, host=host
                )
            ]
            if apply_tail:
                lines = lines[-tail:] if tail > 0 else []
            for line in lines:
                stream.write(line + "\n")
            if lines:
                stream.flush()
    except KeyboardInterrupt:
        return 0
    return 0


def _build_session_report(
    state_dir: Path,
    session_id: str,
    *,
    search_roots: Mapping[str, Path] | None = None,
    pricing_version: str | None = None,
) -> dict[str, Any]:
    sid = session_id.strip()
    savings_summary = summarize_savings(state_dir, session_id=sid, tail=10)
    ledger_entry = SessionLedgerStore(state_dir).get_session(sid)
    sess_events = TelemetryLogger(state_dir).read_events(root_session_id=sid)

    host: str | None = None
    if isinstance(ledger_entry, Mapping) and ledger_entry.get("host"):
        host = str(ledger_entry["host"]).strip().lower()
    elif sess_events and sess_events[0].get("host"):
        host = str(sess_events[0]["host"]).strip().lower()
    else:
        by_sess = savings_summary.get("by_session", {})
        if isinstance(by_sess, Mapping) and isinstance(
            by_sess.get(sid), Mapping
        ):
            raw_host = by_sess[sid].get("host")
            if raw_host:
                host = str(raw_host).strip().lower()

    eff_price_version = pricing_version or PRICE_VERSION
    if host in _REPORT_HOSTS:
        log_path = (
            Path(ledger_entry["native_log_path"])
            if isinstance(ledger_entry, Mapping)
            and ledger_entry.get("native_log_path")
            else None
        )
        search_root = search_roots.get(host) if search_roots else None
        current = extract_session_usage(
            host, sid, log_path=log_path, search_root=search_root
        )
        baseline = (
            ledger_entry.get("baseline_usage")
            if isinstance(ledger_entry, Mapping)
            else None
        )
        delta = diff_usage(current, baseline)
        main_cost_est = estimate_cost_dual(
            delta.model,
            input_tokens=delta.input_tokens,
            output_tokens=delta.output_tokens,
            cache_read_tokens=delta.cache_read_tokens,
            cache_write_tokens=delta.cache_write_tokens,
            state_dir=state_dir,
            pricing_version=eff_price_version,
        )
        main_cost_usd = main_cost_est.usd
        main_cost_cny = main_cost_est.cny
        used_price_version = main_cost_est.price_version
        price_source = main_cost_est.price_source
        matched_model = main_cost_est.matched_model
        fx_rate = main_cost_est.usd_to_cny_rate
    else:
        delta = None
        main_cost_usd = None
        main_cost_cny = None
        used_price_version = eff_price_version
        price_source = "unknown"
        matched_model = None
        fx_rate = get_usd_to_cny_rate()

    proposed_count = sum(
        v
        for ev in sess_events
        if type(v := ev.get("proposed_count")) is int and v >= 0
    )
    written_count = sum(
        v
        for ev in sess_events
        if type(v := ev.get("written_count")) is int and v >= 0
    )
    acked_count = sum(
        v
        for ev in sess_events
        if type(v := ev.get("acked_count")) is int and v >= 0
    )
    fail_open_count = sum(
        1
        for ev in sess_events
        if isinstance(ev.get("fail_open_reason"), str)
        and ev["fail_open_reason"].strip()
    )

    aux_in_vals = [
        v
        for ev in sess_events
        if type(v := ev.get("aux_input_tokens")) is int and v >= 0
    ]
    aux_out_vals = [
        v
        for ev in sess_events
        if type(v := ev.get("aux_output_tokens")) is int and v >= 0
    ]
    aux_cost_vals = [
        float(v)
        for ev in sess_events
        if type(v := ev.get("aux_cost_usd")) in (int, float)
        and math.isfinite(v)
    ]
    aux_usage = (
        ledger_entry.get("aux_usage")
        if isinstance(ledger_entry, Mapping)
        and isinstance(ledger_entry.get("aux_usage"), Mapping)
        else None
    )
    aux_cost_unknown = any(ev.get("aux_cost_known") is False for ev in sess_events)
    if aux_usage is not None:
        aux_cost_unknown |= (
            aux_usage.get("cost_known") is False or aux_usage.get("aux_cost_known") is False
        )
        if not aux_in_vals:
            v = aux_usage.get("aux_input_tokens")
            if not (type(v) is int and v >= 0):
                v = aux_usage.get("input_tokens")
            if type(v) is int and v >= 0:
                aux_in_vals.append(v)
        if not aux_out_vals:
            v = aux_usage.get("aux_output_tokens")
            if not (type(v) is int and v >= 0):
                v = aux_usage.get("output_tokens")
            if type(v) is int and v >= 0:
                aux_out_vals.append(v)
        if not aux_cost_vals:
            v = aux_usage.get("aux_cost_usd")
            if not (type(v) in (int, float) and math.isfinite(v)):
                v = aux_usage.get("cost_usd")
            if type(v) in (int, float) and math.isfinite(v):
                aux_cost_vals.append(float(v))

    gt_aux_in = sum(aux_in_vals) if aux_in_vals else None
    gt_aux_out = sum(aux_out_vals) if aux_out_vals else None
    gt_aux_cost = round(sum(aux_cost_vals), 8) if aux_cost_vals and not aux_cost_unknown else None
    gt_aux_cost_cny = (
        round(gt_aux_cost * fx_rate, 8) if gt_aux_cost is not None else None
    )
    if main_cost_usd is not None and gt_aux_cost is not None:
        total_cost_usd: float | None = round(main_cost_usd + gt_aux_cost, 8)
    elif main_cost_usd is not None and not aux_cost_unknown and not (gt_aux_in or gt_aux_out):
        total_cost_usd = round(main_cost_usd, 8)
    else:
        total_cost_usd = None
    total_cost_cny = (
        round(total_cost_usd * fx_rate, 8)
        if total_cost_usd is not None
        else None
    )
    hs_fx = float(savings_summary.get("usd_to_cny_rate") or fx_rate)
    return {
        "ok": True,
        "session_id": sid,
        "host": host,
        "ledger_found": ledger_entry is not None,
        "heuristic_savings": {
            "accounting_kind": "heuristic_estimate",
            "interventions": savings_summary["interventions"],
            "blocks": savings_summary["blocks"],
            "est_saved_input_tokens": savings_summary["est_saved_input_tokens"],
            "est_saved_output_tokens": savings_summary["est_saved_output_tokens"],
            "est_saved_tokens": savings_summary["est_saved_tokens"],
            "est_saved_usd": savings_summary["est_saved_usd"],
            "est_saved_cny": savings_summary["est_saved_cny"],
            "aux_input_tokens": savings_summary["aux_input_tokens"],
            "aux_output_tokens": savings_summary["aux_output_tokens"],
            "aux_tokens": savings_summary["aux_tokens"],
            "aux_cost_usd": savings_summary["aux_cost_usd"],
            "aux_cost_cny": savings_summary["aux_cost_cny"],
            "net_saved_tokens": savings_summary["net_saved_tokens"],
            "net_saved_usd": savings_summary["net_saved_usd"],
            "net_saved_cny": savings_summary["net_saved_cny"],
            "measurement_kind": savings_summary["measurement_kind"],
            "usd_to_cny_rate": hs_fx,
        },
        "ground_truth": {
            "model": delta.model if delta is not None else None,
            "price_version": used_price_version,
            "price_source": price_source,
            "matched_model": matched_model,
            "usd_to_cny_rate": fx_rate,
            "measurement_kind": delta.measurement_kind if delta is not None else None,
            "pricing_confidence": delta.pricing_confidence if delta is not None else None,
            "estimation_method": delta.estimation_method if delta is not None else None,
            "usage_coverage": (
                delta.usage_coverage if delta is not None else "missing"
            ),
            "missing_reason": (
                delta.missing_reason
                if delta is not None
                else "session_not_found"
            ),
            "input_tokens": delta.input_tokens if delta is not None else None,
            "output_tokens": delta.output_tokens if delta is not None else None,
            "cache_read_tokens": (
                delta.cache_read_tokens if delta is not None else None
            ),
            "cache_write_tokens": (
                delta.cache_write_tokens if delta is not None else None
            ),
            "total_tokens": delta.total_tokens if delta is not None else None,
            "main_cost_usd": main_cost_usd,
            "main_cost_cny": main_cost_cny,
            "aux_input_tokens": gt_aux_in,
            "aux_output_tokens": gt_aux_out,
            "aux_cost_usd": gt_aux_cost,
            "aux_cost_cny": gt_aux_cost_cny,
            "total_cost_usd": total_cost_usd,
            "total_cost_cny": total_cost_cny,
            "event_count": len(sess_events),
            "proposed_count": proposed_count,
            "written_count": written_count,
            "acked_count": acked_count,
            "fail_open_count": fail_open_count,
        },
    }


def _fmt_opt_usd(val: Any) -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return f"-${abs(val):.4f}" if val < 0 else f"${val:.4f}"
    return "N/A"


def _fmt_opt_cny(val: Any) -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return f"-¥{abs(val):.4f}" if val < 0 else f"¥{val:.4f}"
    return "N/A"


def _fmt_opt_dual(usd: Any, cny: Any) -> str:
    usd_str = _fmt_opt_usd(usd)
    cny_str = _fmt_opt_cny(cny)
    if usd_str == cny_str == "N/A":
        return "N/A"
    return f"{usd_str} / {cny_str}"


def _fmt_opt_int(val: Any) -> str:
    if isinstance(val, int) and not isinstance(val, bool):
        return f"{val:,}"
    return "n/a"


def _format_session_report(report: Mapping[str, Any]) -> str:
    sid = str(report.get("session_id") or "unknown")
    host = str(report.get("host") or "unknown")
    hs = report.get("heuristic_savings") or {}
    gt = report.get("ground_truth") or {}
    net_tok = int(hs.get("net_saved_tokens") or 0)
    measurement_kind = gt.get("measurement_kind")
    usage_label = f" | usage {measurement_kind}" if measurement_kind else ""
    lines = [
        f"TokenGuard Session Report: {sid} [{host}]",
        "=" * (28 + len(sid) + len(host) + 3),
        "1. Real-Time Heuristic Savings (heuristic_estimate)",
        f"   Interventions : {int(hs.get('interventions') or 0)} (blocks: {int(hs.get('blocks') or 0)})",
        (
            f"   Tokens        : est_saved={int(hs.get('est_saved_tokens') or 0):,}"
            f" | aux={int(hs.get('aux_tokens') or 0):,}"
            f" | net_saved={net_tok:+,} ({_fmt_opt_dual(hs.get('net_saved_usd'), hs.get('net_saved_cny'))})"
        ),
        (
            f"   Aux Overhead  : in={int(hs.get('aux_input_tokens') or 0):,}"
            f" out={int(hs.get('aux_output_tokens') or 0):,}"
            f" cost={_fmt_opt_dual(hs.get('aux_cost_usd'), hs.get('aux_cost_cny'))}"
        ),
        "",
        "2. Native-Log Ground Truth",
        f"   Model / Cover : {gt.get('model') or 'unknown'} (usage_coverage={gt.get('usage_coverage') or 'missing'}){usage_label}",
        (
            f"   Native Tokens : in={_fmt_opt_int(gt.get('input_tokens'))}"
            f" out={_fmt_opt_int(gt.get('output_tokens'))}"
            f" total={_fmt_opt_int(gt.get('total_tokens'))}"
        ),
        (
            f"   Cost (USD/CNY): main={_fmt_opt_dual(gt.get('main_cost_usd'), gt.get('main_cost_cny'))}"
            f" | aux={_fmt_opt_dual(gt.get('aux_cost_usd'), gt.get('aux_cost_cny'))}"
            f" | total={_fmt_opt_dual(gt.get('total_cost_usd'), gt.get('total_cost_cny'))}"
        ),
        (
            f"   Deliveries    : proposed={int(gt.get('proposed_count') or 0)}"
            f" / written={int(gt.get('written_count') or 0)}"
            f" / acked={int(gt.get('acked_count') or 0)}"
            f" | fail_open={int(gt.get('fail_open_count') or 0)}"
        ),
    ]
    return "\n".join(lines)


def _cmd_report(
    args: argparse.Namespace,
    state_dir: Path,
    parser: argparse.ArgumentParser,
) -> tuple[int, dict[str, Any]]:
    sid = str(args.session or "").strip()
    if not sid:
        parser.error("--session must be a non-empty string")
    payload = _build_session_report(
        state_dir,
        sid,
        pricing_version=args.pricing_version,
    )
    return 0, payload


def _cmd_savings(
    args: argparse.Namespace,
    state_dir: Path,
    parser: argparse.ArgumentParser,
) -> tuple[int, dict[str, Any]]:
    if args.tail < 0:
        parser.error("--tail must be a non-negative integer")
    summary = summarize_savings(
        state_dir,
        session_id=args.session,
        host=args.host,
        tail=args.tail,
    )
    return 0, {"ok": True, **summary}


# ---------------------------------------------------------------------------
# set-mode / doctor / export
# ---------------------------------------------------------------------------


def _cmd_set_mode(
    args: argparse.Namespace, state_dir: Path
) -> tuple[int, dict[str, Any]]:
    cfg = load_config(state_dir)
    updated = dataclasses.replace(cfg, mode=args.mode)
    save_config(updated)
    response = _control_request(
        state_dir,
        "set_mode",
        payload={"mode": args.mode},
        timeout_ms=1500,
    )
    daemon_updated = bool(
        response is not None
        and isinstance(response.get("body"), dict)
        and response["body"].get("ok") is True
    )
    semantics = (
        _SET_OFF_SEMANTICS
        if args.mode == "off"
        else _SET_MODE_SEMANTICS
    )
    payload = {
        "ok": True,
        "mode": args.mode,
        "daemon_updated": daemon_updated,
        "semantics": semantics,
        "config": updated.to_redacted_dict(),
    }
    return 0, payload


def _invoke_hook(
    cfg: PluginConfig,
    state_dir: Path,
    host: str,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    if is_frozen_binary_exe(cfg.python_exe):
        cmd = [
            cfg.python_exe,
            "_hook",
            "--host",
            host,
            "--state-dir",
            str(state_dir),
        ]
    else:
        client_path = hook_client_path_for(cfg.repo_root)
        cmd = [
            cfg.python_exe,
            "-S",
            "-I",
            "-X",
            "utf8",
            str(client_path),
            "--host",
            host,
            "--state-dir",
            str(state_dir),
        ]
    return _run_hook_probe(
        cmd, input_bytes=json.dumps(payload, ensure_ascii=False).encode("utf-8")
    )


def _run_hook_probe(
    cmd: list[str], *, input_bytes: bytes | None = None, cwd: Path | None = None
) -> dict[str, Any]:
    env = dict(os.environ)
    for key in (
        "RQ4_RUN_ID", "PYTHONIOENCODING", "TOKENGUARD_BYPASS", "TOKENGUARD_ROLE",
        "TOKENGUARD_JUDGE_DEPTH", "TOKENGUARD_JUDGE_RUN_ID",
    ):
        env.pop(key, None)
    startup = None
    creationflags = 0
    if os.name == "nt":
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = subprocess.SW_HIDE
        creationflags = subprocess.CREATE_NO_WINDOW
    try:
        proc = subprocess.run(
            cmd,
            input=input_bytes,
            capture_output=True,
            env=env,
            cwd=cwd,
            startupinfo=startup,
            creationflags=creationflags,
            timeout=20.0,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "exit_code": None,
            "stdout": None,
        }
    stderr_text = proc.stderr.decode("utf-8", errors="replace")
    try:
        parsed = json.loads(proc.stdout.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        parsed = None
    ok = proc.returncode == 0 and isinstance(parsed, dict)
    result: dict[str, Any] = {
        "ok": ok,
        "exit_code": proc.returncode,
        "stdout": parsed,
    }
    if stderr_text:
        result["stderr"] = stderr_text
    if not ok:
        result["error"] = "invalid_hook_response"
    return result


def _probe_claude(
    cfg: PluginConfig, state_dir: Path, probe_session: str
) -> dict[str, Any]:
    probe_file = str(state_dir / "doctor-probe.txt")
    pre_payload = {
        "hook_event_name": "PreToolUse",
        "session_id": probe_session,
        "turn_id": "turn-1",
        "cwd": str(state_dir),
        "tool_name": "Read",
        "tool_input": {"file_path": probe_file},
        "tool_use_id": "doctor-call-1",
    }
    stop_payload = {
        "hook_event_name": "Stop",
        "session_id": probe_session,
        "cwd": str(state_dir),
    }
    pre = _invoke_hook(cfg, state_dir, "claude", pre_payload)
    if not pre["ok"]:
        return {
            "ok": False,
            "error": "pre_tool_use_probe_failed",
            "pre": pre,
        }
    stop = _invoke_hook(cfg, state_dir, "claude", stop_payload)
    if not stop["ok"] or stop.get("stdout") != {}:
        return {
            "ok": False,
            "error": "stop_probe_failed",
            "pre": pre,
            "stop": stop,
        }
    return {"ok": True, "exit_code": 0, "pre": pre, "stop": stop}


def _probe_codex(
    cfg: PluginConfig, state_dir: Path, probe_session: str
) -> dict[str, Any]:
    probe_file = str(state_dir / "doctor-probe.txt")
    pre_payload = {
        "hook_event_name": "PreToolUse",
        "session_id": probe_session,
        "turn_id": "turn-1",
        "cwd": str(state_dir),
        "tool_name": "read_file",
        "tool_input": {"path": probe_file},
        "tool_use_id": "doctor-call-1",
    }
    stop_payload = {
        "hook_event_name": "Stop",
        "session_id": probe_session,
        "cwd": str(state_dir),
    }
    pre = _invoke_hook(cfg, state_dir, "codex", pre_payload)
    if not pre["ok"]:
        return {
            "ok": False,
            "error": "pre_tool_use_probe_failed",
            "pre": pre,
        }
    stop = _invoke_hook(cfg, state_dir, "codex", stop_payload)
    if not stop["ok"]:
        return {
            "ok": False,
            "error": "stop_probe_failed",
            "pre": pre,
            "stop": stop,
        }
    stdout = stop.get("stdout")
    if isinstance(stdout, dict) and stdout.get("decision") == "block":
        return {
            "ok": False,
            "error": "stop_probe_blocked",
            "pre": pre,
            "stop": stop,
        }
    return {"ok": True, "exit_code": 0, "pre": pre, "stop": stop}


def _probe_cursor_powershell(
    cfg: PluginConfig, state_dir: Path, hooks_path: Path, payload: Mapping[str, Any]
) -> dict[str, Any]:
    # Only execute a command recorded by the installer or generated for this config.
    manifest = load_manifest(state_dir).get_host("cursor")
    owned_commands = {
        _format_hook_command(
            cfg.python_exe, hook_client_path_for(cfg.repo_root), state_dir, host="cursor"
        )
    }
    if manifest and hooks_path in (Path(path) for path in manifest.config_paths):
        owned_commands.update(
            entry["command"]
            for entry in manifest.installed_entries
            if isinstance(entry, Mapping) and isinstance(entry.get("command"), str)
        )
    try:
        config = json.loads(hooks_path.read_bytes())
        handlers = config["hooks"]["preToolUse"]
        command = next(
            (
                handler["command"]
                for handler in handlers
                if isinstance(handler, dict)
                and handler.get("type") != "prompt"
                and handler.get("failClosed") is False
                and isinstance(handler.get("command"), str)
                and handler["command"] in owned_commands
            ),
            None,
        )
        if not command:
            return {"ok": False, "error": "missing_tokenguard_pre_tool_use_command"}

        # Cursor 3.2.11 adds a call operator when the command starts with a quote.
        if command.lstrip().startswith(("'", '"')):
            command = f"& {command}"
        unicode_payload = {**payload, "tool_input": {"file_path": "诊断检查 README.md"}}
        with tempfile.TemporaryDirectory(prefix="tokenguard-doctor-") as tmp:
            payload_path = Path(tmp) / "cursor-payload.json"
            payload_path.write_text(
                json.dumps(unicode_payload, ensure_ascii=False), encoding="utf-8"
            )
            escaped_path = str(payload_path).replace("'", "''")
            script = (
                "$ProgressPreference = 'SilentlyContinue'; "
                "$OutputEncoding = [System.Text.Encoding]::UTF8; "
                f"Get-Content -LiteralPath '{escaped_path}' -Raw | & {{ $input | {command} }}"
                "; if ($null -ne $LASTEXITCODE) { exit $LASTEXITCODE }"
            )
            encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
            powershell = "powershell.exe"
            if system_root := os.environ.get("SystemRoot"):
                powershell = str(Path(system_root) / "System32/WindowsPowerShell/v1.0/powershell.exe")
            result = _run_hook_probe(
                [powershell, "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                cwd=Path.home(),
            )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    if result["ok"] and result.get("stderr"):
        result.update(ok=False, error="powershell_wrapper_stderr")
    return result


def _daemon_request_count(state_dir: Path) -> tuple[int, int] | None:
    response = _control_request(state_dir, "status")
    body = response.get("body") if response else None
    if isinstance(body, dict) and isinstance(totals := body.get("totals"), dict):
        pid, requests = body.get("pid"), totals.get("requests")
        if type(pid) is int and type(requests) is int:
            return pid, requests
    return None


def _daemon_saw_probe(before: tuple[int, int] | None, after: tuple[int, int] | None) -> bool:
    return bool(before and after and before[0] == after[0] and before[1] < after[1])


def _probe_cursor(
    cfg: PluginConfig,
    state_dir: Path,
    probe_session: str,
    *,
    cursor_hooks_path: Path | None = None,
) -> dict[str, Any]:
    report = verify_cursor(cfg, cursor_hooks_path)
    on_windows = os.name == "nt"
    if not (report["installed"] and report["healthy"]):
        result = {
            "ok": False, "error": "unhealthy_installation", "errors": report.get("errors", []),
        }
        if on_windows:
            result["powershell_wrapper_ok"] = False
        return result

    pre_payload = {
        "hook_event_name": "preToolUse",
        "conversation_id": probe_session,
        "generation_id": "doctor-gen-1",
        "tool_name": "Read",
        "tool_input": {"file_path": "README.md"},
        "tool_use_id": "doctor-call-1",
        "workspace_roots": [str(state_dir)],
    }
    # A hook that fails open can also print {}. Confirm the daemon handled a request.
    before = _daemon_request_count(state_dir)
    pre = _invoke_hook(cfg, state_dir, "cursor", pre_payload)
    after_pre = _daemon_request_count(state_dir)
    pre["ipc_ok"] = _daemon_saw_probe(before, after_pre)
    daemon_ok = _ping_body(state_dir) is not None
    result = {"ok": True, "pre": pre, "ipc_reachable": daemon_ok}
    if on_windows:
        wrapped = _probe_cursor_powershell(cfg, state_dir, Path(report["config_path"]), pre_payload)
        wrapped["ipc_ok"] = _daemon_saw_probe(after_pre, _daemon_request_count(state_dir))
        if wrapped["ok"] and not wrapped["ipc_ok"]:
            wrapped.update(ok=False, error="powershell_wrapper_ipc_failed")
        result.update(powershell_wrapper_ok=wrapped["ok"], powershell_wrapper=wrapped)
    if not daemon_ok:
        result.update(ok=False, error="daemon_not_running")
    elif not pre["ok"] or not pre["ipc_ok"]:
        result.update(ok=False, error="pre_tool_use_probe_failed")
    elif on_windows and not result["powershell_wrapper_ok"]:
        result.update(ok=False, error="powershell_wrapper_probe_failed")
    return result


def _send_wire_once(
    address: str, request: Mapping[str, Any], timeout_s: float = 5.0
) -> dict[str, Any]:
    family = "AF_PIPE" if os.name == "nt" else "AF_UNIX"
    conn = Client(address, family=family)
    try:
        body = json.dumps(
            dict(request),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        conn.send_bytes(struct.pack(">I", len(body)) + body)
        if not conn.poll(timeout_s):
            raise TimeoutError("wire_probe_timeout")
        frame = conn.recv_bytes()
        if len(frame) < 4:
            raise ValueError("short_frame")
        length = struct.unpack(">I", frame[:4])[0]
        if length != len(frame) - 4:
            raise ValueError("bad_frame")
        decoded = json.loads(frame[4:].decode("utf-8"))
        if not isinstance(decoded, dict):
            raise ValueError("not_an_object")
        return decoded
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001 - close is best effort
            pass


def _invoke_shell_hook_command(
    command: str,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    env = dict(os.environ)
    env.pop("RQ4_RUN_ID", None)
    env.pop("PYTHONIOENCODING", None)
    try:
        if os.name == "nt":
            proc = subprocess.run(
                command,
                shell=True,
                input=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                capture_output=True,
                env=env,
                timeout=20.0,
            )
        else:
            shell_exe = "/bin/sh" if Path("/bin/sh").is_file() else "sh"
            proc = subprocess.run(
                [shell_exe, "-c", command],
                input=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                capture_output=True,
                env=env,
                timeout=20.0,
            )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "exit_code": None,
            "stdout": None,
        }
    stdout_text = proc.stdout.decode("utf-8", errors="replace").strip()
    stderr_text = proc.stderr.decode("utf-8", errors="replace")
    try:
        parsed = json.loads(stdout_text) if stdout_text else None
    except json.JSONDecodeError:
        parsed = None
    ok = proc.returncode == 0 and isinstance(parsed, dict)
    result: dict[str, Any] = {
        "ok": ok,
        "exit_code": proc.returncode,
        "stdout": parsed,
    }
    if stderr_text:
        result["stderr"] = stderr_text
    if not ok:
        result["error"] = "invalid_hook_response"
    return result


def _read_installed_antigravity_commands(
    config_path_str: str | None,
) -> tuple[str | None, str | None, str | None]:
    if not config_path_str:
        return None, None, "config_path_missing"
    target = Path(config_path_str)
    if not target.is_file():
        return None, None, f"hooks_config_missing:{target}"
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, None, f"hooks_config_invalid:{exc}"
    entry = data.get("tokenguard") if isinstance(data, Mapping) else None
    if not isinstance(entry, Mapping):
        return None, None, "tokenguard_hook_missing"
    pre_cmd: str | None = None
    pre_groups = entry.get("PreToolUse")
    if isinstance(pre_groups, list):
        for group in pre_groups:
            hooks = group.get("hooks") if isinstance(group, Mapping) else None
            if isinstance(hooks, list):
                for handler in hooks:
                    if isinstance(handler, Mapping) and isinstance(
                        handler.get("command"), str
                    ):
                        pre_cmd = handler["command"]
                        break
            if pre_cmd:
                break
    stop_cmd: str | None = None
    stop_handlers = entry.get("Stop")
    if isinstance(stop_handlers, list):
        for handler in stop_handlers:
            if isinstance(handler, Mapping) and isinstance(
                handler.get("command"), str
            ):
                stop_cmd = handler["command"]
                break
    if not pre_cmd or not stop_cmd:
        return pre_cmd, stop_cmd, "installed_command_missing"
    return pre_cmd, stop_cmd, None


def _probe_antigravity(
    cfg: PluginConfig,
    state_dir: Path,
    probe_session: str,
    *,
    config_path_str: str | None = None,
) -> dict[str, Any]:
    del cfg
    pre_cmd, stop_cmd, read_err = _read_installed_antigravity_commands(
        config_path_str
    )
    if read_err is not None or not pre_cmd or not stop_cmd:
        return {
            "ok": False,
            "error": read_err or "installed_command_missing",
        }
    probe_file = str(state_dir / "doctor-probe.txt")
    pre_payload = {
        "hookEventName": "PreToolUse",
        "conversationId": probe_session,
        "cwd": str(state_dir),
        "stepIdx": 0,
        "toolCall": {
            "id": "doctor-call-1",
            "name": "read_file",
            "args": {"Path": probe_file},
        },
    }
    stop_payload = {
        "hookEventName": "Stop",
        "conversationId": probe_session,
        "cwd": str(state_dir),
    }
    pre = _invoke_shell_hook_command(pre_cmd, pre_payload)
    if not pre["ok"]:
        return {
            "ok": False,
            "error": "pre_tool_use_probe_failed",
            "command": pre_cmd,
            "pre": pre,
        }
    stop = _invoke_shell_hook_command(stop_cmd, stop_payload)
    if not stop["ok"] or stop.get("stdout") != {}:
        return {
            "ok": False,
            "error": "stop_probe_failed",
            "command": stop_cmd,
            "pre": pre,
            "stop": stop,
        }
    return {
        "ok": True,
        "exit_code": 0,
        "command": pre_cmd,
        "pre": pre,
        "stop": stop,
    }


def _probe_dsh(
    cfg: PluginConfig, state_dir: Path, probe_session: str
) -> dict[str, Any]:
    probe_file = str(state_dir / "doctor-probe.txt")
    event = {
        "event": "tools/pre-execute",
        "session_id": probe_session,
        "run_id": "doctor-probe",
        "agent_id": "doctor",
        "cwd": str(state_dir),
        "call_id": "doctor-call-1",
        "attempt_id": "doctor-call-1",
        "turn_id": "doctor-turn-1",
        "tool_name": "read",
        "tool_input": {"path": probe_file},
        "is_final_deliverable": False,
        "generation": 0,
    }
    request = {"host": "dsh", "event": event}
    try:
        decoded = _send_wire_once(effective_pipe_address(cfg), request)
    except (OSError, TimeoutError, ValueError, EOFError) as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "body": None,
        }
    body = decoded.get("body")
    error = decoded.get("error")
    decision = body.get("decision") if isinstance(body, dict) else None
    ok = (
        isinstance(body, dict)
        and not error
        and decision != "deny"
    )
    result: dict[str, Any] = {
        "ok": ok,
        "body": body,
        "decision": decision,
    }
    if error:
        result["error"] = error
    return result


def _cmd_doctor(
    args: argparse.Namespace, state_dir: Path, parser: argparse.ArgumentParser
) -> tuple[int, dict[str, Any]]:
    config_ok = True
    config_error: str | None = None
    try:
        cfg = load_config(state_dir)
    except ConfigError as exc:
        config_ok = False
        config_error = str(exc)
        cfg = PluginConfig(state_dir=str(state_dir))

    if config_ok:
        config_check: dict[str, Any] = {
            "ok": True,
            "mode": cfg.mode,
            "preset": cfg.preset,
            "effective_semantic_mode": effective_semantic_mode(cfg),
            "key_configured": bool(resolve_api_key(cfg)),
            "key_missing_for_full": is_key_missing_for_full(cfg),
            "config": cfg.to_redacted_dict(),
        }
    else:
        config_check = {
            "ok": False,
            "error": config_error,
            "mode": None,
            "preset": None,
            "effective_semantic_mode": None,
            "key_configured": False,
            "key_missing_for_full": False,
            "config": None,
        }

    try:
        requested = _split_hosts(args.hosts) if args.hosts is not None else None
        hosts_check = verify_host_installations(
            cfg, hosts=requested, static=True, **_host_paths(args)
        )
    except ValueError as exc:
        parser.error(str(exc))

    router = build_judge_router(cfg)
    try:
        for host, report in hosts_check["hosts"].items():
            info = router.diagnostics(host, HostContext(host=host, environ=os.environ))
            report.update(
                active_backend_kind=info.active_backend_kind,
                resolved_model=info.resolved_model,
                fallback_reason=info.fallback_reason,
            )
            if host == "antigravity":
                agy_cli = shutil.which("agy")
                report["agy_cli_available"] = agy_cli is not None
                report["agy_cli_path"] = agy_cli
                if agy_cli is None and info.active_backend_kind == "deterministic":
                    warnings = report.setdefault("warnings", [])
                    note = (
                        "agy CLI not found on PATH; Antigravity semantic judge "
                        "is running in deterministic mode (set GEMINI_API_KEY "
                        "or install agy CLI to enable semantic judge)."
                    )
                    if note not in warnings:
                        warnings.append(note)
    finally:
        router.close()

    t0 = time.perf_counter()
    ping_body = _ping_body(state_dir, timeout_ms=1500)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if ping_body is not None:
        daemon_running = True
        daemon_check: dict[str, Any] = {
            "running": True,
            "latency_ms": latency_ms,
            "pid": ping_body.get("pid"),
            "mode": ping_body.get("mode"),
            "semantic_mode": ping_body.get("semantic_mode"),
        }
    else:
        daemon_running = False
        daemon_check = {
            "running": False,
            "latency_ms": latency_ms,
            "pid": None,
            "mode": None,
            "semantic_mode": None,
        }

    # The legacy daemon recognizes these session IDs as non-enrolling IPC probes.
    probe_session = f"tokenguard-doctor-{int(time.time() * 1000)}"
    live_probes = {
        "claude": _probe_claude,
        "codex": _probe_codex,
        "dsh": _probe_dsh,
        "cursor": _probe_cursor,
    }
    probes: dict[str, Any] = {"skipped": args.skip_probe}
    for host, report in hosts_check["hosts"].items():
        if args.skip_probe:
            probes[host] = None
        elif host == "antigravity":
            if not daemon_running:
                probes[host] = {"ok": False, "error": "daemon_not_running"}
            else:
                probes[host] = _probe_antigravity(
                    cfg,
                    state_dir,
                    probe_session,
                    config_path_str=report.get("config_path"),
                )
        elif host not in live_probes:
            probes[host] = {
                "ok": bool(report.get("installed") and report.get("healthy", True)),
                "static": True,
            }
        elif host == "cursor":
            probes[host] = live_probes[host](
                cfg, state_dir, probe_session, cursor_hooks_path=args.cursor_hooks
            )
        elif not daemon_running:
            probes[host] = {"ok": False, "error": "daemon_not_running"}
        else:
            probes[host] = live_probes[host](cfg, state_dir, probe_session)
    probes["all_ok"] = args.skip_probe or all(
        probes[host]["ok"] for host in hosts_check["hosts"]
    )
    overall_ok = bool(config_ok and (daemon_running or args.skip_probe) and probes["all_ok"])
    payload = {
        "ok": overall_ok,
        "config": config_check,
        "hosts": hosts_check,
        "daemon": daemon_check,
        "probes": probes,
    }
    return (0 if overall_ok else 1), payload


def _format_doctor_report(payload: Mapping[str, Any]) -> str:
    lines: list[str] = []
    for key in sorted(payload):
        value = payload[key]
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False, sort_keys=True)
        lines.append(f"{key}: {value}")

    hosts_obj = payload.get("hosts")
    codex = (
        hosts_obj.get("hosts", {}).get("codex")
        if isinstance(hosts_obj, Mapping)
        and isinstance(hosts_obj.get("hosts"), Mapping)
        else None
    )
    if isinstance(codex, Mapping):
        clients = codex.get("codex_clients")
        detected_labels: list[str] = []
        desktop_installed = False
        if isinstance(clients, Mapping):
            desktop_installed = bool(clients.get("desktop_installed"))
            if desktop_installed:
                detected_labels.append("Codex Desktop")
            if clients.get("cli_path"):
                detected_labels.append(f"CLI ({clients['cli_path']})")
            ide_exts = clients.get("ide_extensions")
            if isinstance(ide_exts, list) and ide_exts:
                detected_labels.append(
                    f"IDE extensions ({len(ide_exts)})"
                )
        clients_summary = (
            ", ".join(detected_labels) if detected_labels else "none detected"
        )
        trust_status = str(codex.get("hook_trust_status") or "unknown")
        untrusted = codex.get("untrusted_hook_keys")
        untrusted_count = len(untrusted) if isinstance(untrusted, list) else 0
        lines.append(f"codex_clients: {clients_summary}")
        lines.append(f"codex_hook_trust_status: {trust_status}")
        if trust_status in {"untrusted", "modified"}:
            lines.append(
                f"codex_trust_hint: {untrusted_count} TokenGuard hook(s) are "
                f"{trust_status}. Approve them via Codex CLI (/hooks) or "
                "Codex Desktop (Settings -> Hooks), or re-run install with "
                "--trust-codex-hooks."
            )
        if desktop_installed:
            lines.append(
                "codex_desktop_hint: Codex Desktop detected — restart Codex "
                "Desktop or open a new thread after updating hooks or trust."
            )
    return "\n".join(lines)


def _cmd_export(
    args: argparse.Namespace, state_dir: Path
) -> tuple[int, dict[str, Any]]:
    summary = export_rq5_dataset(
        state_dir,
        args.out,
        pricing_version=args.pricing_version,
    )
    files = summary.get("files", {})
    payload = {
        "ok": True,
        "output_dir": str(args.out),
        "files": files,
        "summary": summary,
    }
    return 0, payload


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ["_hook"]:
        from src.harness.user_plugin import hook_client

        return hook_client.main(arguments[1:])
    parser = _build_parser()
    args = parser.parse_args(arguments)
    as_json = bool(getattr(args, "json", False))
    raw_state_dir = getattr(args, "state_dir", None)
    if raw_state_dir is None:
        state_dir = resolve_state_dir(None)
    else:
        state_dir = resolve_state_dir(raw_state_dir)

    command = args.command
    if command == "install":
        code, payload = _cmd_install(args, state_dir, parser)
    elif command == "uninstall":
        code, payload = _cmd_uninstall(args, state_dir, parser)
    elif command == "start":
        code, payload = _cmd_start(args, state_dir)
    elif command == "stop":
        code, payload = _cmd_stop(state_dir)
    elif command == "status":
        if getattr(args, "pill", False):
            badge, snap = _format_status_pill(state_dir)
            if as_json:
                _emit({"ok": True, "pill": badge, "status": snap}, True)
            else:
                print(badge)
            return 0
        code, payload = _cmd_status(state_dir)
    elif command == "savings":
        if getattr(args, "watch", False):
            if args.tail < 0:
                parser.error("--tail must be a non-negative integer")
            if not math.isfinite(args.interval) or args.interval <= 0:
                parser.error("--interval must be a positive number")
            return _watch_savings_log(
                savings_log_path(state_dir),
                tail=args.tail,
                interval=float(args.interval),
                session_id=args.session,
                host=args.host,
            )
        code, payload = _cmd_savings(args, state_dir, parser)
    elif command == "report":
        code, payload = _cmd_report(args, state_dir, parser)
    elif command == "set-mode":
        code, payload = _cmd_set_mode(args, state_dir)
    elif command == "doctor":
        code, payload = _cmd_doctor(args, state_dir, parser)
    elif command == "export-rq5":
        code, payload = _cmd_export(args, state_dir)
    else:  # pragma: no cover - argparse enforces the command choices
        parser.error(f"unknown command: {command}")
        raise AssertionError("unreachable")
    if command == "savings" and not as_json:
        print(format_savings_report(payload))
    elif command == "report" and not as_json:
        print(_format_session_report(payload))
    elif command == "doctor" and not as_json:
        print(_format_doctor_report(payload))
    elif command == "status" and not as_json:
        text_savings = dict(payload["savings"])
        for field in ("net_saved_usd", "net_saved_cny", "aux_cost_usd", "aux_cost_cny"):
            if text_savings[field] is None:
                text_savings[field] = "N/A"
        _emit({**payload, "savings": text_savings}, False)
    else:
        _emit(payload, as_json)
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main"]
