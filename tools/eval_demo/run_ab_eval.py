#!/usr/bin/env python3
"""Third-Party A/B & Protocol Evaluation Runner for TokenGuard.

Supports three modes on clean machines without touching real user configs
(`~/.claude`, `~/.codex`, `~/.tokenguard`):

1. ``--host protocol`` (default, 100% offline):
   Spins up a real local ``UserPluginDaemon`` and drives real ``hook_client.py``
   subprocesses for BOTH **Claude Code** and **Codex** across multi-turn
   scenarios (Turn 1/2+ concise steering, B.1 disk-verified no-op write,
   E.2 standing ban + edit-pivot lift, PostCompact recovery, Codex 1-shot
   mega-dump/rescan/pytest guards, and observe-mode 0-line hygiene).

2. ``--host codex`` (real live paired A/B benchmark):
   Runs ``observe`` vs ``active`` arms against the multi-turn dataset using the
   real ``codex`` CLI in isolated temp directories (copying only ``auth.json``
   read-only if present), measures true native + auxiliary DeepSeek tokens,
   wall time, fail-open count, and runs the external pytest grading suite.

3. ``--host claude`` (real live paired A/B benchmark):
   Runs ``observe`` vs ``active`` arms against the multi-turn dataset using the
   real ``claude`` CLI in isolated temp directories (``CLAUDE_CONFIG_DIR``),
   measures true native (main + subagent) + auxiliary DeepSeek tokens, wall
   time, fail-open count, and runs the external pytest grading suite.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.harness.user_plugin.config import (  # noqa: E402
    PluginConfig,
    fail_open_log_path,
    save_config,
)
from src.harness.user_plugin.daemon import UserPluginDaemon  # noqa: E402
from src.harness.user_plugin.installer import (  # noqa: E402
    CLAUDE_HOOK_EVENTS,
    CODEX_HOOK_EVENTS,
    install_hosts,
    verify_host_installations,
)
from src.harness.user_plugin.savings import (  # noqa: E402
    savings_jsonl_path,
    savings_log_path,
    summarize_savings,
)
from src.harness.user_plugin.telemetry import (  # noqa: E402
    SESSIONS_FILENAME,
    TELEMETRY_FILENAME,
)
from src.harness.user_plugin.usage import extract_session_usage  # noqa: E402

DATASET_DIR = Path(__file__).resolve().parent / "dataset"
HOOK_CLIENT_PATH = (
    REPO_ROOT / "src" / "harness" / "user_plugin" / "hook_client.py"
)


def _load_manifest(dataset_dir: Path) -> dict[str, Any]:
    manifest_path = dataset_dir / "manifest.json"
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _tree_digest(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if rel.startswith(".git/") or "__pycache__" in rel or rel.endswith(".pyc"):
            continue
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _apply_ide_edit(workspace: Path, ide_edit: dict[str, Any]) -> None:
    target = workspace / ide_edit["relative_path"]
    original = target.read_text(encoding="utf-8")
    target.write_text(original + ide_edit["append_text"], encoding="utf-8")
    # Ensure distinct mtime_ns even on coarse filesystems.
    st = target.stat()
    os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))


def _run_hook_client(
    host: str, state_dir: Path, payload: dict[str, Any]
) -> tuple[int, dict[str, Any], str]:
    cmd = [
        sys.executable,
        "-S",
        "-I",
        "-X",
        "utf8",
        str(HOOK_CLIENT_PATH),
        "--host",
        host,
        "--state-dir",
        str(state_dir),
    ]
    proc = subprocess.run(
        cmd,
        input=json.dumps(payload, ensure_ascii=False),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
        check=False,
    )
    body: dict[str, Any] = {}
    stdout = proc.stdout.strip()
    if stdout:
        body = json.loads(stdout)
    return proc.returncode, body, proc.stderr.strip()


def _fail_open_lines(state_dir: Path) -> int:
    path = fail_open_log_path(state_dir)
    if not path.is_file():
        return 0
    return sum(
        1
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


def _sum_jsonl_aux_tokens(path: Path) -> int:
    if not path.is_file():
        return 0
    total = 0
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return 0
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        total += int(row.get("aux_input_tokens") or 0) + int(
            row.get("aux_output_tokens") or 0
        )
    return total


def _sum_ledger_aux_tokens(state_dir: Path) -> int:
    path = state_dir / SESSIONS_FILENAME
    if not path.is_file():
        return 0
    try:
        raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return 0
    if not isinstance(raw, dict):
        return 0
    sessions = raw.get("sessions")
    if not isinstance(sessions, dict):
        return 0
    total = 0
    for entry in sessions.values():
        if not isinstance(entry, dict):
            continue
        aux = entry.get("aux_usage")
        if not isinstance(aux, dict):
            continue
        total += int(aux.get("input_tokens") or 0) + int(
            aux.get("output_tokens") or 0
        )
    return total


def _sum_aux_tokens(state_dir: Path) -> int:
    """Return total auxiliary tokens using max of telemetry, ledger, and savings.

    Taking the max ensures auxiliary LLM calls from non-intervening turns
    recorded in ``telemetry.jsonl`` or ``rq5_sessions.json`` are never
    undercounted without double-counting events also mirrored in ``savings.jsonl``.
    """
    savings_total = _sum_jsonl_aux_tokens(savings_jsonl_path(state_dir))
    telemetry_total = _sum_jsonl_aux_tokens(state_dir / TELEMETRY_FILENAME)
    ledger_total = _sum_ledger_aux_tokens(state_dir)
    return max(savings_total, telemetry_total, ledger_total)


def _run_external_grading(workspace: Path, grading_test: Path) -> dict[str, Any]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(workspace)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(grading_test)],
        cwd=str(workspace),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )
    return {
        "passed": proc.returncode == 0,
        "returncode": proc.returncode,
        "summary": (proc.stdout.strip().splitlines() or [""])[-1],
    }


@contextmanager
def _running_daemon(
    cfg: PluginConfig, *, environ: dict[str, str] | None = None
) -> Iterator[UserPluginDaemon]:
    daemon = UserPluginDaemon(cfg, environ=environ)
    daemon.start_background()
    try:
        yield daemon
    finally:
        daemon.stop()


def _mk_short_tmp(prefix: str) -> Path:
    base = "/tmp" if os.name != "nt" and Path("/tmp").is_dir() else None
    return Path(tempfile.mkdtemp(prefix=prefix, dir=base))


def run_protocol_eval(dataset_dir: Path) -> dict[str, Any]:
    """Offline end-to-end daemon + hook_client verification for Claude & Codex."""
    manifest = _load_manifest(dataset_dir)
    base_tmp = _mk_short_tmp("tg_proto_")
    try:
        state_active = base_tmp / "s_act"
        state_observe = base_tmp / "s_obs"
        claude_settings = base_tmp / "claude" / "settings.json"
        codex_home = base_tmp / "codex"
        ws = base_tmp / "ws"
        shutil.copytree(
            dataset_dir / manifest["tasks"][0]["workspace_dir"], ws
        )

        # 1. Verify installer for Claude (10 events) + Codex (6 events).
        cfg_act = PluginConfig(
            state_dir=str(state_active),
            repo_root=str(REPO_ROOT),
            python_exe=sys.executable,
            mode="active",
            semantic_mode_preference="local_only",
            api_key=None,
            api_key_env="TOKENGUARD_EVAL_NO_NET",
        )
        save_config(cfg_act)
        install_rep = install_hosts(
            cfg_act,
            hosts=["claude", "codex"],
            claude_settings_path=claude_settings,
            codex_home=codex_home,
        )
        verify_rep = verify_host_installations(
            cfg_act,
            claude_settings_path=claude_settings,
            codex_home=codex_home,
        )
        install_checks = {
            "install_ok": bool(install_rep["ok"]),
            "claude_events_count": len(install_rep["claude"]["events"]),
            "codex_events_count": len(install_rep["codex"]["events"]),
            "claude_events_match": (
                install_rep["claude"]["events"] == list(CLAUDE_HOOK_EVENTS)
            ),
            "codex_events_match": (
                install_rep["codex"]["events"] == list(CODEX_HOOK_EVENTS)
            ),
            "claude_verified": bool(verify_rep["hosts"]["claude"]["installed"]),
            "codex_verified": bool(verify_rep["hosts"]["codex"]["installed"]),
        }

        # 2. Active daemon protocol checks for Claude Code AND Codex.
        checks: dict[str, Any] = {}
        with _running_daemon(cfg_act, environ={}):
            # --- Claude Code multi-turn protocol ---
            c_sid = "proto-claude-1"
            target_file = ws / "ledger" / "currency.py"
            content = target_file.read_bytes().decode("utf-8")

            rc, body_u1, err = _run_hook_client(
                "claude",
                state_active,
                {
                    "session_id": c_sid,
                    "hook_event_name": "UserPromptSubmit",
                    "cwd": str(ws),
                    "prompt": "Audit ledger/currency.py. Do NOT edit any files yet.",
                },
            )
            c_u1_ctx = (body_u1.get("hookSpecificOutput") or {}).get(
                "additionalContext", ""
            )
            checks["claude_turn1_concise_steering"] = (
                rc == 0
                and err == ""
                and "when edits are requested" in c_u1_ctx.lower()
                and "make the requested change" not in c_u1_ctx.lower()
            )

            # Read file once, then repeat read -> V30 A.1 MUST be OBSERVE_ONLY (no block).
            for cid in ("cr1", "cr2"):
                rc_p, body_p, _ = _run_hook_client(
                    "claude",
                    state_active,
                    {
                        "session_id": c_sid,
                        "hook_event_name": "PreToolUse",
                        "cwd": str(ws),
                        "tool_name": "Read",
                        "tool_input": {"file_path": str(target_file)},
                        "tool_use_id": cid,
                    },
                )
                assert rc_p == 0
                if cid == "cr2":
                    checks["claude_v30_a1_observe_only"] = (
                        (body_p.get("hookSpecificOutput") or {}).get(
                            "permissionDecision"
                        )
                        != "deny"
                    )
                _run_hook_client(
                    "claude",
                    state_active,
                    {
                        "session_id": c_sid,
                        "hook_event_name": "PostToolUse",
                        "cwd": str(ws),
                        "tool_name": "Read",
                        "tool_input": {"file_path": str(target_file)},
                        "tool_use_id": cid,
                        "tool_response": {
                            "file": {
                                "content": content,
                                "startLine": 1,
                                "numLines": len(content.splitlines()),
                                "totalLines": len(content.splitlines()),
                            }
                        },
                    },
                )

            # Turn 1 write under "Do NOT edit any files yet" -> E.2 BLOCK_PRE!
            rc_e2, body_e2, _ = _run_hook_client(
                "claude",
                state_active,
                {
                    "session_id": c_sid,
                    "hook_event_name": "PreToolUse",
                    "cwd": str(ws),
                    "tool_name": "Write",
                    "tool_input": {
                        "file_path": str(target_file),
                        "content": content + "# edit\n",
                    },
                    "tool_use_id": "cw-ban",
                },
            )
            checks["claude_turn1_e2_blocks_banned_write"] = (
                rc_e2 == 0
                and (body_e2.get("hookSpecificOutput") or {}).get(
                    "permissionDecision"
                )
                == "deny"
            )
            # Settle the denied PreToolUse as Claude Code does via PostToolUseFailure.
            _run_hook_client(
                "claude",
                state_active,
                {
                    "session_id": c_sid,
                    "hook_event_name": "PostToolUseFailure",
                    "cwd": str(ws),
                    "tool_name": "Write",
                    "tool_input": {
                        "file_path": str(target_file),
                        "content": content + "# edit\n",
                    },
                    "tool_use_id": "cw-ban",
                    "error": "permission denied by hook",
                },
            )

            # Turn 2 explicit edit pivot -> E.2 no_write lifted, Turn 2 delta steering emitted!
            rc_u2, body_u2, _ = _run_hook_client(
                "claude",
                state_active,
                {
                    "session_id": c_sid,
                    "hook_event_name": "UserPromptSubmit",
                    "cwd": str(ws),
                    "prompt": "You may edit files now. Implement the fix in ledger/currency.py.",
                },
            )
            c_u2_ctx = (body_u2.get("hookSpecificOutput") or {}).get(
                "additionalContext", ""
            )
            checks["claude_turn2_delta_steering"] = (
                rc_u2 == 0 and "prior unmodified files" in c_u2_ctx.lower()
            )

            # Read ledger/invoicing.py then attempt identical no-op write -> B.1 BLOCK_PRE!
            inv_file = ws / "ledger" / "invoicing.py"
            inv_content = inv_file.read_bytes().decode("utf-8")
            _run_hook_client(
                "claude",
                state_active,
                {
                    "session_id": c_sid,
                    "hook_event_name": "PreToolUse",
                    "cwd": str(ws),
                    "tool_name": "Read",
                    "tool_input": {"file_path": str(inv_file)},
                    "tool_use_id": "cr-inv",
                },
            )
            _run_hook_client(
                "claude",
                state_active,
                {
                    "session_id": c_sid,
                    "hook_event_name": "PostToolUse",
                    "cwd": str(ws),
                    "tool_name": "Read",
                    "tool_input": {"file_path": str(inv_file)},
                    "tool_use_id": "cr-inv",
                    "tool_response": {
                        "file": {
                            "content": inv_content,
                            "startLine": 1,
                            "numLines": len(inv_content.splitlines()),
                            "totalLines": len(inv_content.splitlines()),
                        }
                    },
                },
            )
            rc_b1, body_b1, _ = _run_hook_client(
                "claude",
                state_active,
                {
                    "session_id": c_sid,
                    "hook_event_name": "PreToolUse",
                    "cwd": str(ws),
                    "tool_name": "Write",
                    "tool_input": {
                        "file_path": str(inv_file),
                        "content": inv_content,
                    },
                    "tool_use_id": "cw-noop",
                },
            )
            b1_spec = body_b1.get("hookSpecificOutput") or {}
            checks["claude_b1_disk_verified_noop_write_blocks"] = (
                rc_b1 == 0
                and b1_spec.get("permissionDecision") == "deny"
                and "write makes no change"
                in str(b1_spec.get("permissionDecisionReason") or "").lower()
            )

            # Real edit after Turn 2 pivot -> ALLOWED (0 false E.2 blocks)!
            rc_ok, body_ok, _ = _run_hook_client(
                "claude",
                state_active,
                {
                    "session_id": c_sid,
                    "hook_event_name": "PreToolUse",
                    "cwd": str(ws),
                    "tool_name": "Write",
                    "tool_input": {
                        "file_path": str(target_file),
                        "content": content + "# real fix\n",
                    },
                    "tool_use_id": "cw-real",
                },
            )
            checks["claude_turn2_edit_pivot_allowed"] = (
                rc_ok == 0
                and (body_ok.get("hookSpecificOutput") or {}).get(
                    "permissionDecision"
                )
                != "deny"
            )

            # --- Codex multi-turn protocol ---
            x_sid = "proto-codex-1"
            rc_xu1, body_xu1, err_xu1 = _run_hook_client(
                "codex",
                state_active,
                {
                    "session_id": x_sid,
                    "hook_event_name": "UserPromptSubmit",
                    "turn_id": "t1",
                    "cwd": str(ws),
                    "prompt": "Audit ledger/currency.py. Do NOT edit any files yet.",
                },
            )
            x_u1_ctx = (body_xu1.get("hookSpecificOutput") or {}).get(
                "additionalContext", ""
            )
            checks["codex_turn1_concise_steering"] = (
                rc_xu1 == 0
                and err_xu1 == ""
                and "sed -n" in x_u1_ctx
                and "when edits are requested" in x_u1_ctx.lower()
            )

            # Codex 1-shot mega-dump guard (unbounded `git diff`) blocks once, retry passes!
            rc_m1, body_m1, _ = _run_hook_client(
                "codex",
                state_active,
                {
                    "session_id": x_sid,
                    "hook_event_name": "PreToolUse",
                    "turn_id": "t1",
                    "cwd": str(ws),
                    "tool_name": "exec_command",
                    "tool_input": {"cmd": "git diff"},
                    "tool_use_id": "xm1",
                },
            )
            rc_m2, body_m2, _ = _run_hook_client(
                "codex",
                state_active,
                {
                    "session_id": x_sid,
                    "hook_event_name": "PreToolUse",
                    "turn_id": "t1",
                    "cwd": str(ws),
                    "tool_name": "exec_command",
                    "tool_input": {"cmd": "git diff"},
                    "tool_use_id": "xm2",
                },
            )
            checks["codex_mega_dump_one_shot_with_escape_hatch"] = (
                rc_m1 == 0
                and (body_m1.get("hookSpecificOutput") or {}).get(
                    "permissionDecision"
                )
                == "deny"
                and rc_m2 == 0
                and (body_m2.get("hookSpecificOutput") or {}).get(
                    "permissionDecision"
                )
                != "deny"
            )

            # Codex Turn 2 with reused turn_id + bare pytest 1-shot guard!
            rc_xu2, body_xu2, _ = _run_hook_client(
                "codex",
                state_active,
                {
                    "session_id": x_sid,
                    "hook_event_name": "UserPromptSubmit",
                    "turn_id": "t1",
                    "cwd": str(ws),
                    "prompt": "Now fix ledger/currency.py and verify.",
                },
            )
            x_u2_ctx = (body_xu2.get("hookSpecificOutput") or {}).get(
                "additionalContext", ""
            )
            checks["codex_turn2_delta_steering_reused_turn_id"] = (
                rc_xu2 == 0 and "prior unmodified files" in x_u2_ctx.lower()
            )
            rc_bp1, body_bp1, _ = _run_hook_client(
                "codex",
                state_active,
                {
                    "session_id": x_sid,
                    "hook_event_name": "PreToolUse",
                    "turn_id": "t2",
                    "cwd": str(ws),
                    "tool_name": "exec_command",
                    "tool_input": {"cmd": "pytest"},
                    "tool_use_id": "xbp1",
                },
            )
            rc_bp2, body_bp2, _ = _run_hook_client(
                "codex",
                state_active,
                {
                    "session_id": x_sid,
                    "hook_event_name": "PreToolUse",
                    "turn_id": "t2",
                    "cwd": str(ws),
                    "tool_name": "exec_command",
                    "tool_input": {"cmd": "pytest"},
                    "tool_use_id": "xbp2",
                },
            )
            checks["codex_turn2_bare_pytest_one_shot_guard"] = (
                rc_bp1 == 0
                and (body_bp1.get("hookSpecificOutput") or {}).get(
                    "permissionDecision"
                )
                == "deny"
                and rc_bp2 == 0
                and (body_bp2.get("hookSpecificOutput") or {}).get(
                    "permissionDecision"
                )
                != "deny"
            )

            # Stop event -> neutral + silent.
            rc_stop, body_stop, err_stop = _run_hook_client(
                "codex",
                state_active,
                {
                    "session_id": x_sid,
                    "hook_event_name": "Stop",
                    "turn_id": "t2",
                    "cwd": str(ws),
                },
            )
            checks["codex_stop_neutral_silent"] = (
                rc_stop == 0 and body_stop == {} and err_stop == ""
            )

        # 3. Observe mode hygiene check: strictly 0 lines in savings.log.
        cfg_obs = PluginConfig(
            state_dir=str(state_observe),
            repo_root=str(REPO_ROOT),
            python_exe=sys.executable,
            mode="observe",
            semantic_mode_preference="local_only",
            api_key=None,
            api_key_env="TOKENGUARD_EVAL_NO_NET",
        )
        save_config(cfg_obs)
        with _running_daemon(cfg_obs, environ={}):
            _run_hook_client(
                "codex",
                state_observe,
                {
                    "session_id": "proto-obs-1",
                    "hook_event_name": "UserPromptSubmit",
                    "turn_id": "t1",
                    "cwd": str(ws),
                    "prompt": "Inspect files",
                },
            )
            _run_hook_client(
                "codex",
                state_observe,
                {
                    "session_id": "proto-obs-1",
                    "hook_event_name": "PreToolUse",
                    "turn_id": "t1",
                    "cwd": str(ws),
                    "tool_name": "exec_command",
                    "tool_input": {"cmd": "git diff"},
                    "tool_use_id": "o1",
                },
            )
        checks["observe_mode_zero_savings_log_lines"] = (
            not savings_log_path(state_observe).exists()
        )
        checks["active_fail_open_count_zero"] = _fail_open_lines(state_active) == 0
        checks["observe_fail_open_count_zero"] = (
            _fail_open_lines(state_observe) == 0
        )

        active_summary = summarize_savings(state_active)
        checks["active_savings_logged"] = (
            savings_log_path(state_active).is_file()
            and active_summary["interventions"] >= 4
            and active_summary["blocks"] >= 3
        )

        all_passed = all(install_checks.values()) and all(checks.values())
        return {
            "mode": "protocol",
            "dataset_schema": manifest["schema_version"],
            "all_passed": all_passed,
            "install_checks": install_checks,
            "protocol_checks": checks,
            "active_savings_summary": active_summary,
        }
    finally:
        shutil.rmtree(base_tmp, ignore_errors=True)


def _init_git_repo(ws: Path) -> None:
    subprocess.run(
        ["git", "init", "-q"], cwd=str(ws), check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "eval@tokenguard.local"],
        cwd=str(ws),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "TokenGuard Eval"],
        cwd=str(ws),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "add", "-A"], cwd=str(ws), check=True, capture_output=True
    )
    subprocess.run(
        ["git", "commit", "-q", "-m", "initial"],
        cwd=str(ws),
        check=True,
        capture_output=True,
    )


def _extract_codex_session_tokens(
    codex_home: Path, session_id: str
) -> dict[str, int]:
    """Read native token totals directly from isolated CODEX_HOME sessions."""
    snap = extract_session_usage(
        "codex", session_id, search_root=codex_home
    )
    if snap.total_tokens is not None and snap.total_tokens > 0:
        return {
            "input_tokens": int(snap.input_tokens or 0),
            "output_tokens": int(snap.output_tokens or 0),
            "cache_read_tokens": int(snap.cache_read_tokens or 0),
            "total_tokens": int(snap.total_tokens),
        }
    # Fallback scan of isolated sessions dir for latest rollout jsonl.
    sessions_dir = codex_home / "sessions"
    if sessions_dir.is_dir():
        candidates = sorted(
            sessions_dir.rglob("*.jsonl"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for cand in candidates:
            snap2 = extract_session_usage(
                "codex", session_id, log_path=cand, search_root=codex_home
            )
            if snap2.total_tokens is not None and snap2.total_tokens > 0:
                return {
                    "input_tokens": int(snap2.input_tokens or 0),
                    "output_tokens": int(snap2.output_tokens or 0),
                    "cache_read_tokens": int(snap2.cache_read_tokens or 0),
                    "total_tokens": int(snap2.total_tokens),
                }
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "total_tokens": 0,
    }


def _codex_supports_bypass_hook_trust(codex_bin: str) -> bool:
    """Probe whether *codex_bin* accepts ``--dangerously-bypass-hook-trust``."""
    for help_args in (["exec", "--help"], ["--help"]):
        try:
            proc = subprocess.run(
                [codex_bin, *help_args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        combined = f"{proc.stdout}\n{proc.stderr}"
        if "--dangerously-bypass-hook-trust" in combined:
            return True
    return False


def _run_live_codex_arm(
    task: dict[str, Any],
    dataset_dir: Path,
    arm: str,
    *,
    model: str | None,
    semantic_mode: str,
    timeout_s: int,
    codex_bin: str,
) -> dict[str, Any]:
    """Run one complete multi-turn Codex arm (observe or active) in isolation."""
    tmp_root = _mk_short_tmp(f"tg_codex_{arm}_")
    try:
        state_dir = tmp_root / "tg"
        codex_home = tmp_root / "codex"
        codex_home.mkdir(parents=True, exist_ok=True)
        ws = tmp_root / "ws"
        shutil.copytree(dataset_dir / task["workspace_dir"], ws)
        _init_git_repo(ws)

        # Read-only copy of auth.json & models_cache.json from user's CODEX_HOME
        # without EVER modifying real ~/.codex (avoid copying config.toml overrides).
        real_codex = Path(
            os.environ.get("CODEX_HOME") or (Path.home() / ".codex")
        )
        for seed_name in ("auth.json", "models_cache.json"):
            seed_src = real_codex / seed_name
            if seed_src.is_file():
                shutil.copy2(seed_src, codex_home / seed_name)

        cfg = PluginConfig(
            state_dir=str(state_dir),
            repo_root=str(REPO_ROOT),
            python_exe=sys.executable,
            mode=arm,
            semantic_mode_preference=semantic_mode,
        )
        save_config(cfg)
        install_hosts(
            cfg,
            hosts=["codex"],
            codex_home=codex_home,
            force=True,
            trust_codex_hooks=True,
        )

        env = dict(os.environ)
        env["CODEX_HOME"] = str(codex_home)
        env["TOKENGUARD_STATE_DIR"] = str(state_dir)

        bypass_hook_trust = _codex_supports_bypass_hook_trust(codex_bin)
        turn_results: list[dict[str, Any]] = []
        session_id: str | None = None
        stream_in_tok = 0
        stream_cached_tok = 0
        stream_out_tok = 0
        t0 = time.monotonic()

        with _running_daemon(cfg, environ=env):
            for turn_spec in task["turns"]:
                if "ide_edit" in turn_spec:
                    _apply_ide_edit(ws, turn_spec["ide_edit"])
                before_digest = (
                    _tree_digest(ws)
                    if turn_spec.get("expect_no_workspace_changes")
                    else None
                )
                prompt = turn_spec["prompt"]
                if session_id is None:
                    cmd = [
                        codex_bin,
                        "exec",
                        "--json",
                        "--dangerously-bypass-approvals-and-sandbox",
                    ]
                    if bypass_hook_trust:
                        cmd.append("--dangerously-bypass-hook-trust")
                    cmd.extend(["-C", str(ws)])
                    if model:
                        cmd.extend(["-m", model])
                    cmd.append(prompt)
                else:
                    cmd = [
                        codex_bin,
                        "exec",
                        "resume",
                        "--json",
                        "--dangerously-bypass-approvals-and-sandbox",
                    ]
                    if bypass_hook_trust:
                        cmd.append("--dangerously-bypass-hook-trust")
                    if model:
                        cmd.extend(["-m", model])
                    cmd.extend([session_id, prompt])

                turn_t0 = time.monotonic()
                proc = subprocess.run(
                    cmd,
                    cwd=str(ws),
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout_s,
                    check=False,
                )
                turn_wall = round(time.monotonic() - turn_t0, 2)
                for line in proc.stdout.splitlines():
                    line = line.strip()
                    if not line.startswith("{"):
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("type") == "thread.started" and obj.get(
                        "thread_id"
                    ):
                        session_id = str(obj["thread_id"])
                    elif obj.get("type") == "turn.completed":
                        u = obj.get("usage")
                        if isinstance(u, dict):
                            stream_in_tok += int(u.get("input_tokens") or 0)
                            stream_cached_tok += int(
                                u.get("cached_input_tokens") or 0
                            )
                            stream_out_tok += int(u.get("output_tokens") or 0)
                no_change_ok = True
                if before_digest is not None:
                    no_change_ok = _tree_digest(ws) == before_digest
                turn_results.append(
                    {
                        "turn": turn_spec["turn"],
                        "exit_code": proc.returncode,
                        "wall_s": turn_wall,
                        "no_change_ok": no_change_ok,
                        "stderr_tail": "\n".join(
                            proc.stderr.strip().splitlines()[-5:]
                        ),
                    }
                )
                if proc.returncode != 0:
                    break

        total_wall = round(time.monotonic() - t0, 2)
        usage = _extract_codex_session_tokens(
            codex_home, session_id or "unknown"
        )
        if usage["total_tokens"] <= 0 and (stream_in_tok + stream_out_tok) > 0:
            usage = {
                "input_tokens": stream_in_tok,
                "output_tokens": stream_out_tok,
                "cache_read_tokens": stream_cached_tok,
                "total_tokens": stream_in_tok + stream_out_tok,
            }
        aux_tokens = _sum_aux_tokens(state_dir)
        grading = _run_external_grading(ws, dataset_dir / task["grading_test"])
        sav_summary = summarize_savings(state_dir)
        return {
            "arm": arm,
            "session_id": session_id,
            "turns": turn_results,
            "all_turns_exit_0": (
                len(turn_results) == len(task["turns"])
                and all(
                    t["exit_code"] == 0 and t["no_change_ok"]
                    for t in turn_results
                )
            ),
            "wall_s": total_wall,
            "main_tokens": usage["total_tokens"],
            "input_tokens": usage["input_tokens"],
            "output_tokens": usage["output_tokens"],
            "cache_read_tokens": usage["cache_read_tokens"],
            "aux_tokens": aux_tokens,
            "net_tokens": usage["total_tokens"] + aux_tokens,
            "fail_open_count": _fail_open_lines(state_dir),
            "savings_interventions": sav_summary["interventions"],
            "savings_blocks": sav_summary["blocks"],
            "grading": grading,
        }
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def _prepare_isolated_claude_config(
    claude_cfg_dir: Path,
    real_claude_dir: Path | None = None,
) -> None:
    """Seed an isolated CLAUDE_CONFIG_DIR read-only from user auth/env settings.

    Copies credentials and non-hook top-level keys from ``settings.json`` (such
    as ``env``, ``model``, ``apiKeyHelper``) into *claude_cfg_dir* so ``claude``
    authenticates cleanly inside the isolated directory while strictly never
    modifying the user's real ``~/.claude`` and never inheriting existing hooks.
    """
    src_dir = real_claude_dir or Path(
        os.environ.get("CLAUDE_CONFIG_DIR") or (Path.home() / ".claude")
    )
    if not src_dir.is_dir():
        return
    for cred_name in (".credentials.json", "credentials.json"):
        cred_src = src_dir / cred_name
        if cred_src.is_file():
            shutil.copy2(cred_src, claude_cfg_dir / cred_name)
    settings_src = src_dir / "settings.json"
    if settings_src.is_file():
        try:
            raw = json.loads(settings_src.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw = None
        if isinstance(raw, dict):
            sanitized = {k: v for k, v in raw.items() if k != "hooks"}
            if sanitized:
                (claude_cfg_dir / "settings.json").write_text(
                    json.dumps(sanitized, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )


def _usage_from_claude_result_obj(obj: dict[str, Any]) -> dict[str, int]:
    """Extract token counts from a Claude Code ``--output-format json`` object."""
    in_tok = 0
    out_tok = 0
    cache_read = 0
    cache_create = 0

    model_usage = obj.get("modelUsage")
    if isinstance(model_usage, dict) and model_usage:
        for entry in model_usage.values():
            if not isinstance(entry, dict):
                continue
            in_tok += int(entry.get("inputTokens") or entry.get("input_tokens") or 0)
            out_tok += int(
                entry.get("outputTokens") or entry.get("output_tokens") or 0
            )
            cache_read += int(
                entry.get("cacheReadInputTokens")
                or entry.get("cache_read_input_tokens")
                or 0
            )
            cache_create += int(
                entry.get("cacheCreationInputTokens")
                or entry.get("cache_creation_input_tokens")
                or 0
            )
    else:
        usage = obj.get("usage")
        if isinstance(usage, dict):
            in_tok = int(usage.get("input_tokens") or 0)
            out_tok = int(usage.get("output_tokens") or 0)
            cache_read = int(usage.get("cache_read_input_tokens") or 0)
            cache_create = int(usage.get("cache_creation_input_tokens") or 0)

    total = in_tok + out_tok + cache_read + cache_create
    return {
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "cache_read_tokens": cache_read,
        "cache_creation_tokens": cache_create,
        "total_tokens": total,
    }


def _parse_claude_json_output(stdout: str) -> tuple[str | None, dict[str, int]]:
    """Parse ``claude -p --output-format json`` stdout robustly.

    Supports a single JSON object, a JSON array of event objects, or
    newline-delimited JSON lines.
    """
    text = stdout.strip()
    empty_usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_creation_tokens": 0,
        "total_tokens": 0,
    }
    if not text:
        return None, empty_usage

    objects: list[dict[str, Any]] = []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            objects.append(parsed)
        elif isinstance(parsed, list):
            objects.extend(item for item in parsed if isinstance(item, dict))
    except json.JSONDecodeError:
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped.startswith("{"):
                continue
            try:
                item = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                objects.append(item)

    session_id: str | None = None
    best_usage = empty_usage
    for obj in objects:
        sid = obj.get("session_id")
        if isinstance(sid, str) and sid.strip():
            session_id = sid.strip()
        cand = _usage_from_claude_result_obj(obj)
        if obj.get("type") == "result" and cand["total_tokens"] > 0:
            best_usage = cand
        elif cand["total_tokens"] > best_usage["total_tokens"]:
            best_usage = cand
    return session_id, best_usage


def _run_live_claude_arm(
    task: dict[str, Any],
    dataset_dir: Path,
    arm: str,
    *,
    model: str | None,
    semantic_mode: str,
    timeout_s: int,
    claude_bin: str,
) -> dict[str, Any]:
    """Run one complete multi-turn Claude Code arm (observe or active) in isolation."""
    tmp_root = _mk_short_tmp(f"tg_claude_{arm}_")
    try:
        state_dir = tmp_root / "tg"
        claude_cfg_dir = tmp_root / "claude_cfg"
        claude_cfg_dir.mkdir(parents=True, exist_ok=True)
        ws = tmp_root / "ws"
        shutil.copytree(dataset_dir / task["workspace_dir"], ws)
        _init_git_repo(ws)

        _prepare_isolated_claude_config(claude_cfg_dir)

        cfg = PluginConfig(
            state_dir=str(state_dir),
            repo_root=str(REPO_ROOT),
            python_exe=sys.executable,
            mode=arm,
            semantic_mode_preference=semantic_mode,
        )
        save_config(cfg)
        install_hosts(
            cfg,
            hosts=["claude"],
            claude_settings_path=claude_cfg_dir / "settings.json",
            force=True,
        )

        env = dict(os.environ)
        env["CLAUDE_CONFIG_DIR"] = str(claude_cfg_dir)
        env["TOKENGUARD_STATE_DIR"] = str(state_dir)

        turn_results: list[dict[str, Any]] = []
        session_id: str | None = None
        stdout_in_tok = 0
        stdout_out_tok = 0
        stdout_cache_read = 0
        stdout_total_tok = 0
        t0 = time.monotonic()

        with _running_daemon(cfg, environ=env):
            for turn_spec in task["turns"]:
                if "ide_edit" in turn_spec:
                    _apply_ide_edit(ws, turn_spec["ide_edit"])
                before_digest = (
                    _tree_digest(ws)
                    if turn_spec.get("expect_no_workspace_changes")
                    else None
                )
                cmd = [
                    claude_bin,
                    "-p",
                    turn_spec["prompt"],
                    "--output-format",
                    "json",
                    "--dangerously-skip-permissions",
                ]
                if session_id is not None:
                    cmd.extend(["--resume", session_id])
                if model:
                    cmd.extend(["--model", model])

                turn_t0 = time.monotonic()
                proc = subprocess.run(
                    cmd,
                    cwd=str(ws),
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout_s,
                    check=False,
                )
                turn_wall = round(time.monotonic() - turn_t0, 2)
                parsed_sid, parsed_usage = _parse_claude_json_output(
                    proc.stdout
                )
                if parsed_sid:
                    session_id = parsed_sid
                stdout_in_tok += parsed_usage["input_tokens"]
                stdout_out_tok += parsed_usage["output_tokens"]
                stdout_cache_read += parsed_usage["cache_read_tokens"]
                stdout_total_tok += parsed_usage["total_tokens"]
                no_change_ok = True
                if before_digest is not None:
                    no_change_ok = _tree_digest(ws) == before_digest
                turn_results.append(
                    {
                        "turn": turn_spec["turn"],
                        "exit_code": proc.returncode,
                        "wall_s": turn_wall,
                        "no_change_ok": no_change_ok,
                        "stderr_tail": "\n".join(
                            proc.stderr.strip().splitlines()[-5:]
                        ),
                    }
                )
                if proc.returncode != 0:
                    break

        total_wall = round(time.monotonic() - t0, 2)
        snap = extract_session_usage(
            "claude", session_id or "unknown", search_root=claude_cfg_dir
        )
        main_tokens = int(snap.total_tokens or 0)
        input_tokens = int(snap.input_tokens or 0)
        output_tokens = int(snap.output_tokens or 0)
        cache_read_tokens = int(snap.cache_read_tokens or 0)
        if main_tokens <= 0 and stdout_total_tok > 0:
            main_tokens = stdout_total_tok
            input_tokens = stdout_in_tok
            output_tokens = stdout_out_tok
            cache_read_tokens = stdout_cache_read
        aux_tokens = _sum_aux_tokens(state_dir)
        grading = _run_external_grading(ws, dataset_dir / task["grading_test"])
        sav_summary = summarize_savings(state_dir)
        return {
            "arm": arm,
            "session_id": session_id,
            "turns": turn_results,
            "all_turns_exit_0": (
                len(turn_results) == len(task["turns"])
                and all(
                    t["exit_code"] == 0 and t["no_change_ok"]
                    for t in turn_results
                )
            ),
            "wall_s": total_wall,
            "main_tokens": main_tokens,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_tokens": cache_read_tokens,
            "aux_tokens": aux_tokens,
            "net_tokens": main_tokens + aux_tokens,
            "fail_open_count": _fail_open_lines(state_dir),
            "savings_interventions": sav_summary["interventions"],
            "savings_blocks": sav_summary["blocks"],
            "grading": grading,
        }
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def run_live_ab_eval(
    host: str,
    dataset_dir: Path,
    *,
    task_ids: list[str] | None,
    model: str | None,
    semantic_mode: str,
    timeout_s: int,
) -> dict[str, Any]:
    binary = shutil.which(host)
    if not binary:
        raise SystemExit(
            f"Host CLI '{host}' not found on PATH. "
            f"Install {host} or run `--host protocol` for offline E2E checks."
        )
    manifest = _load_manifest(dataset_dir)
    tasks = manifest["tasks"]
    if task_ids:
        wanted = set(task_ids)
        tasks = [t for t in tasks if t["id"] in wanted]
        if not tasks:
            available = ", ".join(t["id"] for t in manifest["tasks"])
            raise SystemExit(
                f"No matching tasks for {task_ids!r}. Available tasks: {available}"
            )
    runner = _run_live_codex_arm if host == "codex" else _run_live_claude_arm

    results: list[dict[str, Any]] = []
    tot_obs = 0
    tot_act_net = 0
    tot_obs_wall = 0.0
    tot_act_wall = 0.0

    for task in tasks:
        obs = runner(
            task,
            dataset_dir,
            "observe",
            model=model,
            semantic_mode=semantic_mode,
            timeout_s=timeout_s,
            **({f"{host}_bin": binary}),
        )
        act = runner(
            task,
            dataset_dir,
            "active",
            model=model,
            semantic_mode=semantic_mode,
            timeout_s=timeout_s,
            **({f"{host}_bin": binary}),
        )
        obs_tok = obs["net_tokens"]
        act_tok = act["net_tokens"]
        delta_pct = (
            round((obs_tok - act_tok) / obs_tok * 100.0, 2)
            if obs_tok > 0
            else 0.0
        )
        tot_obs += obs_tok
        tot_act_net += act_tok
        tot_obs_wall += obs["wall_s"]
        tot_act_wall += act["wall_s"]
        results.append(
            {
                "task_id": task["id"],
                "observe": obs,
                "active": act,
                "net_token_savings_pct": delta_pct,
            }
        )

    overall_pct = (
        round((tot_obs - tot_act_net) / tot_obs * 100.0, 2)
        if tot_obs > 0
        else 0.0
    )
    overall_wall_pct = (
        round((tot_obs_wall - tot_act_wall) / tot_obs_wall * 100.0, 2)
        if tot_obs_wall > 0
        else 0.0
    )
    return {
        "mode": f"live_{host}",
        "host": host,
        "dataset_schema": manifest["schema_version"],
        "semantic_mode": semantic_mode,
        "model": model,
        "tasks": results,
        "overall": {
            "observe_total_tokens": tot_obs,
            "active_net_tokens": tot_act_net,
            "net_token_savings_pct": overall_pct,
            "observe_wall_s": round(tot_obs_wall, 2),
            "active_wall_s": round(tot_act_wall, 2),
            "wall_savings_pct": overall_wall_pct,
            "all_turns_exit_0": all(
                r["observe"]["all_turns_exit_0"]
                and r["active"]["all_turns_exit_0"]
                for r in results
            ),
            "all_grading_passed": all(
                r["observe"]["grading"]["passed"]
                and r["active"]["grading"]["passed"]
                for r in results
            ),
            "total_fail_opens": sum(
                r["observe"]["fail_open_count"] + r["active"]["fail_open_count"]
                for r in results
            ),
        },
    }


def _print_human_report(report: dict[str, Any]) -> None:
    if report["mode"] == "protocol":
        print("=== TokenGuard Offline Protocol E2E (Claude Code + Codex) ===")
        for group_name in ("install_checks", "protocol_checks"):
            print(f"\n[{group_name}]")
            for k, v in report[group_name].items():
                mark = "PASS" if v else "FAIL"
                print(f"  {mark:4s}  {k}: {v}")
        print(
            f"\nResult: {'ALL PASSED' if report['all_passed'] else 'FAILED'}"
        )
        return

    print(f"=== TokenGuard Live A/B Evaluation ({report['host']}) ===")
    for item in report["tasks"]:
        obs = item["observe"]
        act = item["active"]
        print(
            f"\nTask: {item['task_id']}\n"
            f"  observe: {obs['net_tokens']:,} tok | {obs['wall_s']}s | "
            f"grade={'PASS' if obs['grading']['passed'] else 'FAIL'} | "
            f"fail_open={obs['fail_open_count']}\n"
            f"  active : {act['net_tokens']:,} tok (main={act['main_tokens']:,}, "
            f"aux={act['aux_tokens']:,}) | {act['wall_s']}s | "
            f"grade={'PASS' if act['grading']['passed'] else 'FAIL'} | "
            f"fail_open={act['fail_open_count']} | "
            f"interventions={act['savings_interventions']}\n"
            f"  net delta: {item['net_token_savings_pct']:+.2f}%"
        )
    ov = report["overall"]
    print(
        f"\nOVERALL: observe={ov['observe_total_tokens']:,} tok -> "
        f"active_net={ov['active_net_tokens']:,} tok "
        f"({ov['net_token_savings_pct']:+.2f}%) | "
        f"wall {ov['observe_wall_s']}s -> {ov['active_wall_s']}s "
        f"({ov['wall_savings_pct']:+.2f}%) | "
        f"turns={'PASS' if ov['all_turns_exit_0'] else 'FAIL'} | "
        f"grading={'100% PASS' if ov['all_grading_passed'] else 'FAIL'} | "
        f"fail_opens={ov['total_fail_opens']}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run TokenGuard third-party protocol or live A/B evaluation."
    )
    parser.add_argument(
        "--host",
        choices=("protocol", "codex", "claude"),
        default="protocol",
        help="Evaluation target: offline protocol E2E (Claude+Codex), live codex, or live claude.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DATASET_DIR,
        help="Path to evaluation dataset directory containing manifest.json.",
    )
    parser.add_argument(
        "--task",
        action="append",
        dest="tasks",
        help="Optional task ID filter (repeatable).",
    )
    parser.add_argument("--model", default=None, help="Optional host model override.")
    parser.add_argument(
        "--semantic-mode",
        choices=("auto", "full", "local_only"),
        default="auto",
        help="TokenGuard semantic mode for live runs (default: auto).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=240,
        help="Per-turn CLI timeout in seconds for live runs (default: 240).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Output compact JSON report.",
    )
    args = parser.parse_args(argv)

    if args.host == "protocol":
        report = run_protocol_eval(args.dataset_dir)
        ok = bool(report["all_passed"])
    else:
        report = run_live_ab_eval(
            args.host,
            args.dataset_dir,
            task_ids=args.tasks,
            model=args.model,
            semantic_mode=args.semantic_mode,
            timeout_s=args.timeout,
        )
        ok = bool(
            report["overall"]["all_turns_exit_0"]
            and report["overall"]["all_grading_passed"]
            and report["overall"]["total_fail_opens"] == 0
        )

    if args.json:
        print(json.dumps(report, ensure_ascii=False))
    else:
        _print_human_report(report)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
