"""End-to-end and unit tests for UserTrustedFactsEnricher and Codex proof resolution.

Exercises the real SessionManager -> UserTrustedFactsEnricher -> host bridge ->
NativeSession -> OnlineGovernor -> ProofIndex pipeline across Claude Code,
Codex, and DSH.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import pytest

from src.harness.user_plugin.config import PluginConfig
from src.harness.user_plugin.facts import (
    _STATE_KEY,
    UserTrustedFactsEnricher,
    _classify_call,
    _extract_patch_targets,
    _is_facts_readonly_shell,
    _read_returned_ranges,
)
from src.harness.user_plugin.sessions import DEFAULT_RUN_ID, SessionManager


def _cfg(tmp_path: Path, **overrides: Any) -> PluginConfig:
    base: dict[str, Any] = {
        "state_dir": str(tmp_path / "state"),
        "api_key": None,
        "api_key_env": "TOKENGUARD_TEST_MISSING_KEY",
        "semantic_mode_preference": "local_only",
        "mode": "active",
        "preset": "W1-MATURE-V26",
    }
    base.update(overrides)
    return PluginConfig(**base)


# ---------------------------------------------------------------------------
# Event builders matching real wire shapes for Claude, Codex, DSH
# ---------------------------------------------------------------------------


def _claude_hook(
    hook_event_name: str,
    session_id: str,
    *,
    cwd: str,
    event_id: str,
    turn_id: str = "turn-1",
    tool_name: str | None = None,
    tool_input: Any = None,
    tool_use_id: str | None = None,
    tool_response: Any = None,
    error: str | None = None,
    prompt: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "hook_event_name": hook_event_name,
        "session_id": session_id,
        "cwd": cwd,
        "prompt_id": turn_id,
    }
    if tool_name is not None:
        payload["tool_name"] = tool_name
    if tool_input is not None:
        payload["tool_input"] = tool_input
    if tool_use_id is not None:
        payload["tool_use_id"] = tool_use_id
    if tool_response is not None:
        payload["tool_response"] = tool_response
    if error is not None:
        payload["error"] = error
    if prompt is not None:
        payload["prompt"] = prompt
    return {
        "kind": "hook",
        "session_id": session_id,
        "hook_event_name": hook_event_name,
        "event_id": event_id,
        "payload": payload,
    }


def _codex_hook(
    hook_event_name: str,
    session_id: str,
    *,
    cwd: str,
    event_id: str,
    turn_id: str = "turn-1",
    tool_name: str | None = None,
    tool_input: Any = None,
    tool_use_id: str | None = None,
    tool_response: Any = None,
    is_error: bool = False,
    prompt: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "hook_event_name": hook_event_name,
        "session_id": session_id,
        "turn_id": turn_id,
        "cwd": cwd,
    }
    if tool_name is not None:
        payload["tool_name"] = tool_name
    if tool_input is not None:
        payload["tool_input"] = tool_input
    if tool_use_id is not None:
        payload["tool_use_id"] = tool_use_id
    if hook_event_name == "PostToolUse":
        payload["tool_response"] = (
            tool_response if tool_response is not None else ""
        )
    if is_error:
        payload["is_error"] = True
    if prompt is not None:
        payload["prompt"] = prompt
    return {
        "session_id": session_id,
        "hook_event_name": hook_event_name,
        "event_id": event_id,
        "payload": payload,
    }


def _dsh_event(
    event_name: str,
    session_id: str,
    *,
    cwd: str,
    event_id: str,
    call_id: str | None = None,
    turn_id: str = "turn-1",
    tool_name: str = "read",
    tool_input: dict[str, Any] | None = None,
    tool_output: Any = None,
    is_error: bool = False,
) -> dict[str, Any]:
    ev: dict[str, Any] = {
        "event": event_name,
        "session_id": session_id,
        "run_id": DEFAULT_RUN_ID,
        "turn_id": turn_id,
        "cwd": cwd,
        "agent_id": "main",
        "generation": 0,
        "event_id": event_id,
        "is_final_deliverable": False,
    }
    if call_id is not None:
        ev["call_id"] = call_id
        ev["attempt_id"] = call_id
        ev["tool_name"] = tool_name
        ev["tool_input"] = dict(tool_input or {})
    if tool_output is not None:
        ev["tool_output"] = tool_output
        ev["is_error"] = is_error
    return ev


def _claude_permission(response: dict[str, Any]) -> str | None:
    body = response.get("body") or {}
    output = body.get("output") or {}
    specific = output.get("hookSpecificOutput") or {}
    return specific.get("permissionDecision")


def _codex_permission(response: dict[str, Any]) -> str | None:
    body = response.get("body") or {}
    specific = body.get("hookSpecificOutput") or {}
    return specific.get("permissionDecision")


def _dsh_decision(response: dict[str, Any]) -> str | None:
    body = response.get("body") or {}
    return body.get("decision")


# ---------------------------------------------------------------------------
# 1. Claude Code end-to-end: BLOCK_PRE on repeat Read + write invalidation
# ---------------------------------------------------------------------------


def test_claude_repeat_read_blocks_and_edit_or_sed_i_allows(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "app.py"
    content = "line1\nline2\nline3\n"
    target.write_text(content, encoding="utf-8")

    mgr = SessionManager(_cfg(tmp_path), environ={})
    sid = "claude-e2e-1"
    cwd = str(repo)

    # First read succeeds.
    pre1 = mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="e1",
            tool_name="Read",
            tool_input={"file_path": str(target)},
            tool_use_id="c1",
        ),
    )
    assert _claude_permission(pre1) != "deny"
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="e2",
            tool_name="Read",
            tool_input={"file_path": str(target)},
            tool_use_id="c1",
            tool_response={
                "file": {
                    "content": content,
                    "startLine": 1,
                    "numLines": 3,
                    "totalLines": 3,
                }
            },
        ),
    )

    # Repeat Read -> real OnlineGovernor BLOCK_PRE (permissionDecision == "deny").
    pre2 = mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="e3",
            tool_name="Read",
            tool_input={"file_path": str(target)},
            tool_use_id="c2",
        ),
    )
    assert _claude_permission(pre2) == "deny"
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostToolUseFailure",
            sid,
            cwd=cwd,
            event_id="e4",
            tool_name="Read",
            tool_input={"file_path": str(target)},
            tool_use_id="c2",
            error="permission denied by hook",
        ),
    )

    # Edit invalidates cached proof -> next Read MUST be allowed.
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="e5",
            tool_name="Edit",
            tool_input={
                "file_path": str(target),
                "old_string": "line1",
                "new_string": "line1_edited",
            },
            tool_use_id="c3",
        ),
    )
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="e6",
            tool_name="Edit",
            tool_input={
                "file_path": str(target),
                "old_string": "line1",
                "new_string": "line1_edited",
            },
            tool_use_id="c3",
            tool_response={"content": "ok"},
        ),
    )
    pre3 = mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="e7",
            tool_name="Read",
            tool_input={"file_path": str(target)},
            tool_use_id="c4",
        ),
    )
    assert _claude_permission(pre3) != "deny"
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="e8",
            tool_name="Read",
            tool_input={"file_path": str(target)},
            tool_use_id="c4",
            tool_response={
                "file": {
                    "content": "line1_edited\nline2\nline3\n",
                    "startLine": 1,
                    "numLines": 3,
                    "totalLines": 3,
                }
            },
        ),
    )

    # Bash `sed -i` mutates file -> invalidates cached proof -> next Read allowed.
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="e9",
            tool_name="Bash",
            tool_input={"command": f"sed -i 's/line2/line2_mod/' {target}"},
            tool_use_id="c5",
        ),
    )
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="e10",
            tool_name="Bash",
            tool_input={"command": f"sed -i 's/line2/line2_mod/' {target}"},
            tool_use_id="c5",
            tool_response={"stdout": ""},
        ),
    )
    pre4 = mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="e11",
            tool_name="Read",
            tool_input={"file_path": str(target)},
            tool_use_id="c6",
        ),
    )
    assert _claude_permission(pre4) != "deny"


# ---------------------------------------------------------------------------
# 2. Codex end-to-end: exec_command repeat read/search/cmd + apply_patch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cmd,output_text",
    [
        ("cat a.py", "def hello():\n    return 1\n"),
        ("rg hello a.py", "a.py:1:def hello():\n"),
        ("ls -la", "total 8\n-rw-r--r-- 1 u g 25 a.py\n"),
    ],
)
def test_codex_exec_command_repeat_triggers_real_block_pre(
    tmp_path: Path, cmd: str, output_text: str
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text("def hello():\n    return 1\n", encoding="utf-8")

    mgr = SessionManager(_cfg(tmp_path), environ={})
    sid = f"codex-cmd-{cmd.split()[0]}"
    cwd = str(repo)

    first_pre = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="e1",
            tool_name="exec_command",
            tool_input={"cmd": cmd},
            tool_use_id="c1",
        ),
    )
    assert _codex_permission(first_pre) != "deny"
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="e2",
            tool_name="exec_command",
            tool_input={"cmd": cmd},
            tool_use_id="c1",
            tool_response=output_text,
        ),
    )

    second_pre = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="e3",
            tool_name="exec_command",
            tool_input={"cmd": cmd},
            tool_use_id="c2",
        ),
    )
    assert _codex_permission(second_pre) == "deny"


@pytest.mark.parametrize(
    "preset",
    ["W1-MATURE-V26", "W1-MATURE-V29", "W1-MATURE-V30"],
)
def test_codex_exec_command_deterministic_failure_blind_retry_blocks(
    tmp_path: Path, preset: str
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    # Deterministic failure blind retry maps to C.1 (blind_retry:v1 -> C.1),
    # which is BLOCK_PRE on V26, auto-upgraded V29->V30, and explicit V30.
    mgr = SessionManager(_cfg(tmp_path, preset=preset), environ={})
    sid = f"codex-c1-fail-{preset.lower()}"
    cwd = str(repo)

    first_pre = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="e1",
            tool_name="exec_command",
            tool_input={"cmd": "cat nonexistent.py"},
            tool_use_id="c1",
        ),
    )
    assert _codex_permission(first_pre) != "deny"
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="e2",
            tool_name="exec_command",
            tool_input={"cmd": "cat nonexistent.py"},
            tool_use_id="c1",
            is_error=True,
            tool_response={
                "is_error": True,
                "output": "cat: nonexistent.py: No such file or directory",
            },
        ),
    )

    # Verify facts state recorded a deterministic_failure proof.
    scope = mgr._scopes[("codex", DEFAULT_RUN_ID, sid, "main", 0)]
    facts_state = scope.facts[_STATE_KEY]
    assert "c1" in facts_state.completed_reads
    assert facts_state.completed_reads["c1"].status == "deterministic_failure"

    second_pre = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="e3",
            tool_name="exec_command",
            tool_input={"cmd": "cat nonexistent.py"},
            tool_use_id="c2",
        ),
    )
    assert _codex_permission(second_pre) == "deny"

    # Confirm OnlineGovernor audited the block as C.1 (blind_retry:v1).
    audit_path = Path(scope.session.governor._audit_path)
    audit_rows = [
        json.loads(line)
        for line in audit_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    c2_rows = [
        row
        for row in audit_rows
        if row.get("call_id") == "c2" and row.get("stage") == "pre"
    ]
    assert c2_rows
    assert c2_rows[-1]["policy_subtype"] == "C.1"
    assert c2_rows[-1]["allow_execution"] is False


@pytest.mark.parametrize("raw_string_patch", [False, True])
def test_codex_apply_patch_dict_and_raw_string_invalidate_read_proofs(
    tmp_path: Path, raw_string_patch: bool
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    a_py = repo / "a.py"
    b_py = repo / "b.py"
    a_py.write_text("x = 1\n", encoding="utf-8")
    b_py.write_text("y = 2\n", encoding="utf-8")

    mgr = SessionManager(_cfg(tmp_path), environ={})
    sid = f"codex-patch-{'raw' if raw_string_patch else 'dict'}"
    cwd = str(repo)

    # Read both a.py and b.py via read_file.
    for idx, fpath in enumerate((a_py, b_py), start=1):
        mgr.handle_wire_request(
            "codex",
            _codex_hook(
                "PreToolUse",
                sid,
                cwd=cwd,
                event_id=f"pre-{idx}",
                tool_name="read_file",
                tool_input={"path": str(fpath)},
                tool_use_id=f"r{idx}",
            ),
        )
        mgr.handle_wire_request(
            "codex",
            _codex_hook(
                "PostToolUse",
                sid,
                cwd=cwd,
                event_id=f"post-{idx}",
                tool_name="read_file",
                tool_input={"path": str(fpath)},
                tool_use_id=f"r{idx}",
                tool_response=fpath.read_text(encoding="utf-8"),
            ),
        )

    # Also read a.py via exec_command("cat a.py").
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="pre-cat",
            tool_name="exec_command",
            tool_input={"cmd": "cat a.py"},
            tool_use_id="r3",
        ),
    )
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="post-cat",
            tool_name="exec_command",
            tool_input={"cmd": "cat a.py"},
            tool_use_id="r3",
            tool_response="x = 1\n",
        ),
    )

    patch_text = (
        "*** Begin Patch\n"
        "*** Update File: a.py\n"
        "@@ -1 +1 @@\n"
        "-x = 1\n"
        "+x = 2\n"
        "*** End Patch\n"
    )
    patch_input: Any = patch_text if raw_string_patch else {"patch": patch_text}

    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="pre-patch",
            tool_name="apply_patch",
            tool_input=patch_input,
            tool_use_id="p1",
        ),
    )
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="post-patch",
            tool_name="apply_patch",
            tool_input=patch_input,
            tool_use_id="p1",
            tool_response="Success. Updated the following files:\nM a.py\n",
        ),
    )

    # Cached proofs for a.py AND cwd-scoped `cat a.py` are invalidated!
    scope = mgr._scopes[("codex", DEFAULT_RUN_ID, sid, "main", 0)]
    facts_state = scope.facts[_STATE_KEY]
    assert "r1" not in facts_state.completed_reads
    assert "r3" not in facts_state.completed_reads

    # Re-reading a.py (either read_file or cat a.py) MUST be allowed (0 FPs!).
    reread_file = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="pre-reread-file",
            tool_name="read_file",
            tool_input={"path": str(a_py)},
            tool_use_id="r4",
        ),
    )
    assert _codex_permission(reread_file) != "deny"

    reread_cmd = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="pre-reread-cmd",
            tool_name="exec_command",
            tool_input={"cmd": "cat a.py"},
            tool_use_id="r5",
        ),
    )
    assert _codex_permission(reread_cmd) != "deny"


def test_extract_patch_targets_all_headers_and_conservative_fallback() -> None:
    patch = (
        "*** Begin Patch\n"
        "*** Update File: src/a.py\n"
        "*** Move to: src/a_renamed.py\n"
        "*** Add File: src/new.py\n"
        "*** Delete File: src/old.py\n"
        "*** End Patch\n"
    )
    targets = _extract_patch_targets(patch, cwd="/repo", platform="posix")
    assert targets == (
        "/repo/src/a.py",
        "/repo/src/a_renamed.py",
        "/repo/src/new.py",
        "/repo/src/old.py",
    )

    # Unknown header -> conservative empty tuple (triggers full invalidation).
    bad_patch = (
        "*** Begin Patch\n"
        "*** Copy File: src/a.py\n"
        "*** End Patch\n"
    )
    assert _extract_patch_targets(bad_patch, cwd="/repo", platform="posix") == ()


def test_readonly_shell_classification_covers_required_commands() -> None:
    for cmd in (
        "cat a.py",
        "sed -n '1,80p' a.py",
        "head -n 20 a.py",
        "tail -n 20 a.py",
        "rg foo src/",
        "grep -rn foo src/",
        "find src -name '*.py'",
        "ls -la",
        "git status",
        "git diff HEAD~1",
        "git log -n 5",
        "pytest test/test_a.py -q",
        "python -m pytest test/test_a.py",
    ):
        assert _is_facts_readonly_shell("exec_command", {"cmd": cmd}), cmd
        kind, target, _ = _classify_call(
            tool_name="exec_command",
            tool_input={"cmd": cmd},
            cwd="/repo",
            platform="posix",
        )
        assert kind == "readonly_shell", cmd
        assert target == "/repo", cmd

    for mutating in (
        "sed -i 's/a/b/' a.py",
        "sed -i'' 's/a/b/' a.py",
        "sed '1w out.txt' a.py",
        "find src -name '*.tmp' -delete",
        "find src -exec rm {} +",
        "git checkout -- a.py",
        "git branch -D old",
        "cat a.py > b.py",
        "pytest && rm -rf tmp",
    ):
        assert not _is_facts_readonly_shell("exec_command", {"cmd": mutating}), (
            mutating
        )
        kind, _target, _ = _classify_call(
            tool_name="exec_command",
            tool_input={"cmd": mutating},
            cwd="/repo",
            platform="posix",
        )
        assert kind == "shell", mutating


# ---------------------------------------------------------------------------
# 3. DSH end-to-end: repeat read -> real BLOCK_PRE
# ---------------------------------------------------------------------------


def test_dsh_repeat_read_triggers_real_block_pre(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "mod.py"
    content = "a = 1\nb = 2\nc = 3\n"
    target.write_text(content, encoding="utf-8")

    mgr = SessionManager(_cfg(tmp_path), environ={})
    sid = "dsh-e2e-1"
    cwd = str(repo)

    pre1 = mgr.handle_wire_request(
        "dsh",
        _dsh_event(
            "tools/pre-execute",
            sid,
            cwd=cwd,
            event_id="d1",
            call_id="c1",
            tool_name="read",
            tool_input={"path": str(target)},
        ),
    )
    assert _dsh_decision(pre1) == "allow"
    mgr.handle_wire_request(
        "dsh",
        _dsh_event(
            "tools/result",
            sid,
            cwd=cwd,
            event_id="d2",
            call_id="c1",
            tool_name="read",
            tool_input={"path": str(target)},
            tool_output={"content": content},
        ),
    )

    pre2 = mgr.handle_wire_request(
        "dsh",
        _dsh_event(
            "tools/pre-execute",
            sid,
            cwd=cwd,
            event_id="d3",
            call_id="c2",
            tool_name="read",
            tool_input={"path": str(target)},
        ),
    )
    assert _dsh_decision(pre2) == "deny"


# ---------------------------------------------------------------------------
# 4. Partial / default-capped (>2000 lines) & offset-only read tracking
# ---------------------------------------------------------------------------


def test_default_capped_and_offset_only_read_tracking_end_to_end(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    big = repo / "big.py"
    lines_2000 = "\n".join(f"x_{i} = {i}" for i in range(1, 2001))
    big.write_text(lines_2000, encoding="utf-8")

    # Unit check on _read_returned_ranges:
    ranges, complete, truncated, full_file = _read_returned_ranges(
        {"file_path": str(big)},
        {
            "file": {
                "content": lines_2000,
                "startLine": 1,
                "numLines": 2000,
                "totalLines": 3500,
            }
        },
    )
    assert ranges == ((1, 2000),)
    assert complete is True
    assert truncated is False
    assert full_file is False

    # Byte-capped output MUST stay truncated/incomplete.
    cap_ranges, cap_complete, cap_trunc, _ = _read_returned_ranges(
        {"file_path": str(big)},
        {"content": "line1\noutput capped at 64kb\n", "truncated": True},
    )
    assert cap_ranges == ()
    assert cap_complete is False
    assert cap_trunc is True

    # Offset-only read unit check:
    lines_150 = "\n".join(f"y_{i} = {i}" for i in range(500, 650))
    off_ranges, off_complete, off_trunc, off_full = _read_returned_ranges(
        {"file_path": str(big), "offset": 500},
        {
            "file": {
                "content": lines_150,
                "startLine": 500,
                "numLines": 150,
                "totalLines": 650,
            }
        },
    )
    assert off_ranges == ((500, 649),)
    assert off_complete is True
    assert off_trunc is False
    assert off_full is False

    # End-to-end Claude test: default-capped [1, 2000] covers [1, 500] (deny),
    # does NOT cover [2001, 2500] (allow), does NOT falsely cover full file (allow).
    mgr = SessionManager(_cfg(tmp_path), environ={})
    sid = "claude-partial-1"
    cwd = str(repo)

    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="p1",
            tool_name="Read",
            tool_input={"file_path": str(big)},
            tool_use_id="c1",
        ),
    )
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="p2",
            tool_name="Read",
            tool_input={"file_path": str(big)},
            tool_use_id="c1",
            tool_response={
                "file": {
                    "content": lines_2000,
                    "startLine": 1,
                    "numLines": 2000,
                    "totalLines": 3500,
                }
            },
        ),
    )

    # Sub-range inside [1, 2000] -> BLOCK_PRE!
    in_range = mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="p3",
            tool_name="Read",
            tool_input={"file_path": str(big), "offset": 1, "limit": 500},
            tool_use_id="c2",
        ),
    )
    assert _claude_permission(in_range) == "deny"
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostToolUseFailure",
            sid,
            cwd=cwd,
            event_id="p4",
            tool_name="Read",
            tool_input={"file_path": str(big), "offset": 1, "limit": 500},
            tool_use_id="c2",
            error="permission denied by hook",
        ),
    )

    # Range outside [1, 2000] -> ALLOWED!
    out_range = mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="p5",
            tool_name="Read",
            tool_input={"file_path": str(big), "offset": 2001, "limit": 500},
            tool_use_id="c3",
        ),
    )
    assert _claude_permission(out_range) != "deny"
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="p6",
            tool_name="Read",
            tool_input={"file_path": str(big), "offset": 2001, "limit": 500},
            tool_use_id="c3",
            tool_response={
                "file": {
                    "content": "\n".join(f"z_{i}" for i in range(2001, 2501)),
                    "startLine": 2001,
                    "numLines": 500,
                    "totalLines": 3500,
                }
            },
        ),
    )

    # Full-file request after only partial [1, 2000] -> NOT falsely blocked!
    full_again = mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="p7",
            tool_name="Read",
            tool_input={"file_path": str(big)},
            tool_use_id="c4",
        ),
    )
    assert _claude_permission(full_again) != "deny"


def test_offset_only_read_populates_proof_for_followup_ranged_read(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    big = repo / "offset_file.py"
    lines_150 = "\n".join(f"line_{i} = {i}" for i in range(500, 650))
    big.write_text(lines_150, encoding="utf-8")

    mgr = SessionManager(_cfg(tmp_path), environ={})
    sid = "claude-offset-only"
    cwd = str(repo)

    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="o1",
            tool_name="Read",
            tool_input={"file_path": str(big), "offset": 500},
            tool_use_id="c1",
        ),
    )
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="o2",
            tool_name="Read",
            tool_input={"file_path": str(big), "offset": 500},
            tool_use_id="c1",
            tool_response={
                "file": {
                    "content": lines_150,
                    "startLine": 500,
                    "numLines": 150,
                    "totalLines": 650,
                }
            },
        ),
    )

    scope = mgr._scopes[("claude", DEFAULT_RUN_ID, sid, "main", 0)]
    rec = scope.facts[_STATE_KEY].completed_reads["c1"]
    assert rec.ranges == ((500, 649),)
    assert rec.complete is True
    assert rec.full_file is False

    # Follow-up ranged read inside [500, 649] gets a real proof and BLOCK_PRE.
    followup = mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="o3",
            tool_name="Read",
            tool_input={"file_path": str(big), "offset": 500, "limit": 100},
            tool_use_id="c2",
        ),
    )
    assert _claude_permission(followup) == "deny"


# ---------------------------------------------------------------------------
# 5. Stale in_flight poison leak: turn boundary & TTL sweep
# ---------------------------------------------------------------------------


def test_dropped_post_hook_swept_on_turn_boundary_keeps_proofs_active(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    a_py = repo / "a.py"
    b_py = repo / "b.py"
    a_py.write_text("a = 1\n", encoding="utf-8")
    b_py.write_text("b = 2\n", encoding="utf-8")

    mgr = SessionManager(_cfg(tmp_path), environ={})
    sid = "claude-inflight-sweep"
    cwd = str(repo)

    # 1. Read a.py completes normally.
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="s1",
            turn_id="t1",
            tool_name="Read",
            tool_input={"file_path": str(a_py)},
            tool_use_id="c1",
        ),
    )
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="s2",
            turn_id="t1",
            tool_name="Read",
            tool_input={"file_path": str(a_py)},
            tool_use_id="c1",
            tool_response={
                "file": {
                    "content": "a = 1\n",
                    "startLine": 1,
                    "numLines": 1,
                    "totalLines": 1,
                }
            },
        ),
    )

    # 2. Second tool call starts, but host DROPS its PostToolUseFailure!
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="s3",
            turn_id="t1",
            tool_name="Read",
            tool_input={"file_path": str(b_py)},
            tool_use_id="c_dropped",
        ),
    )
    scope = mgr._scopes[("claude", DEFAULT_RUN_ID, sid, "main", 0)]
    state = scope.facts[_STATE_KEY]
    assert "c_dropped" in state.in_flight

    # 3. Next turn boundary (UserPromptSubmit) sweeps stale in_flight entry
    #    and promotes c1 so proofs stay active!
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "UserPromptSubmit",
            sid,
            cwd=cwd,
            event_id="s4",
            turn_id="t2",
            prompt="continue",
        ),
    )
    assert "c_dropped" not in state.in_flight
    assert state.completed_reads["c1"].visible is True

    # 4. In Turn 2, because stale c_dropped was swept, new reads are promoted
    #    and repeating Read of a.py gets real OnlineGovernor BLOCK_PRE!
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="s5",
            turn_id="t2",
            tool_name="Read",
            tool_input={"file_path": str(a_py)},
            tool_use_id="c3",
        ),
    )
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="s6",
            turn_id="t2",
            tool_name="Read",
            tool_input={"file_path": str(a_py)},
            tool_use_id="c3",
            tool_response={
                "file": {
                    "content": "a = 1\n",
                    "startLine": 1,
                    "numLines": 1,
                    "totalLines": 1,
                }
            },
        ),
    )
    pre_repeat = mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="s7",
            turn_id="t2",
            tool_name="Read",
            tool_input={"file_path": str(a_py)},
            tool_use_id="c4",
        ),
    )
    assert _claude_permission(pre_repeat) == "deny"


def test_stale_inflight_ttl_sweep_and_dropped_write_invalidation(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    a_py = repo / "a.py"
    b_py = repo / "b.py"
    a_py.write_text("a = 1\n", encoding="utf-8")
    b_py.write_text("b = 2\n", encoding="utf-8")

    mgr = SessionManager(_cfg(tmp_path), environ={})
    sid = "claude-inflight-ttl"
    cwd = str(repo)

    # Read both a.py and b.py.
    for idx, fpath in enumerate((a_py, b_py), start=1):
        mgr.handle_wire_request(
            "claude",
            _claude_hook(
                "PreToolUse",
                sid,
                cwd=cwd,
                event_id=f"t-pre-{idx}",
                tool_name="Read",
                tool_input={"file_path": str(fpath)},
                tool_use_id=f"r{idx}",
            ),
        )
        mgr.handle_wire_request(
            "claude",
            _claude_hook(
                "PostToolUse",
                sid,
                cwd=cwd,
                event_id=f"t-post-{idx}",
                tool_name="Read",
                tool_input={"file_path": str(fpath)},
                tool_use_id=f"r{idx}",
                tool_response={
                    "file": {
                        "content": fpath.read_text(encoding="utf-8"),
                        "startLine": 1,
                        "numLines": 1,
                        "totalLines": 1,
                    }
                },
            ),
        )

    # An Edit on a.py starts, drops its PostToolUse, and ages past 120s TTL.
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="t-edit-pre",
            tool_name="Edit",
            tool_input={
                "file_path": str(a_py),
                "old_string": "a = 1",
                "new_string": "a = 2",
            },
            tool_use_id="e_dropped",
        ),
    )
    scope = mgr._scopes[("claude", DEFAULT_RUN_ID, sid, "main", 0)]
    state = scope.facts[_STATE_KEY]
    state.in_flight["e_dropped"].started_at = time.monotonic() - 180.0

    # Sweep via _maybe_sequential_advance clears e_dropped AND invalidates a.py
    # while preserving b.py!
    UserTrustedFactsEnricher._maybe_sequential_advance(state, epoch=0)
    assert "e_dropped" not in state.in_flight
    assert "r1" not in state.completed_reads
    assert "r2" in state.completed_reads
    assert state.completed_reads["r2"].visible is True


def test_codex_shell_command_alias_and_claude_readonly_bash_preserve_proofs(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "a.py"
    target.write_text("x = 1\n", encoding="utf-8")

    mgr = SessionManager(_cfg(tmp_path), environ={})
    cwd = str(repo)

    # Codex `shell_command` (normalized Bash alias) repeats trigger BLOCK_PRE.
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            "codex-shell-cmd",
            cwd=cwd,
            event_id="sc1",
            tool_name="shell_command",
            tool_input={"command": "cat a.py"},
            tool_use_id="c1",
        ),
    )
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PostToolUse",
            "codex-shell-cmd",
            cwd=cwd,
            event_id="sc2",
            tool_name="shell_command",
            tool_input={"command": "cat a.py"},
            tool_use_id="c1",
            tool_response="x = 1\n",
        ),
    )
    second = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            "codex-shell-cmd",
            cwd=cwd,
            event_id="sc3",
            tool_name="shell_command",
            tool_input={"command": "cat a.py"},
            tool_use_id="c2",
        ),
    )
    assert _codex_permission(second) == "deny"

    # Claude readonly Bash (`cat a.py` / `git status`) does NOT wipe cached Read proof.
    sid = "claude-readonly-preserve"
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="cr1",
            tool_name="Read",
            tool_input={"file_path": str(target)},
            tool_use_id="r1",
        ),
    )
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="cr2",
            tool_name="Read",
            tool_input={"file_path": str(target)},
            tool_use_id="r1",
            tool_response={
                "file": {
                    "content": "x = 1\n",
                    "startLine": 1,
                    "numLines": 1,
                    "totalLines": 1,
                }
            },
        ),
    )
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="cr3",
            tool_name="Bash",
            tool_input={"command": "cat a.py"},
            tool_use_id="b1",
        ),
    )
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="cr4",
            tool_name="Bash",
            tool_input={"command": "cat a.py"},
            tool_use_id="b1",
            tool_response={"stdout": "x = 1\n"},
        ),
    )
    repeat_read = mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="cr5",
            tool_name="Read",
            tool_input={"file_path": str(target)},
            tool_use_id="r2",
        ),
    )
    assert _claude_permission(repeat_read) == "deny"


# ---------------------------------------------------------------------------
# 6. P0-6 B.1 no-op write proof chain (known content + SHA-256/size/mtime)
# ---------------------------------------------------------------------------


def _last_pre_audit_row(scope: Any, call_id: str) -> dict[str, Any]:
    audit_path = Path(scope.session.governor._audit_path)
    rows = [
        json.loads(line)
        for line in audit_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    matching = [
        row
        for row in rows
        if row.get("call_id") == call_id and row.get("stage") == "pre"
    ]
    assert matching, f"no pre audit row found for {call_id}"
    return matching[-1]


def test_b1_noop_write_proof_after_read_and_write_across_hosts(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "app.py"
    content = "def f():\n    return 42\n"
    target.write_text(content, encoding="utf-8", newline="\n")
    raw_bytes = target.read_bytes()
    expected_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    st = target.stat()

    captured: list[dict[str, Any]] = []
    real_enricher = UserTrustedFactsEnricher()

    def spy_enricher(
        host: str, event: dict[str, Any], scope: Any
    ) -> dict[str, Any] | None:
        out = real_enricher.enrich(host, event, scope)
        if out is not None:
            captured.append(dict(out))
        return out

    mgr = SessionManager(
        _cfg(tmp_path, preset="W1-MATURE-V30"),
        environ={},
        event_enricher=spy_enricher,
    )
    cwd = str(repo)

    # --- Claude: Read full file -> Write identical content ---
    sid = "claude-b1-read-write"
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="rw1",
            tool_name="Read",
            tool_input={"file_path": str(target)},
            tool_use_id="r1",
        ),
    )
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="rw2",
            tool_name="Read",
            tool_input={"file_path": str(target)},
            tool_use_id="r1",
            tool_response={
                "file": {
                    "content": content,
                    "startLine": 1,
                    "numLines": 2,
                    "totalLines": 2,
                }
            },
        ),
    )
    scope = mgr._scopes[("claude", DEFAULT_RUN_ID, sid, "main", 0)]
    facts_state = scope.facts[_STATE_KEY]
    assert len(facts_state.known_files) == 1
    known = next(iter(facts_state.known_files.values()))
    assert known.sha256 == expected_sha256
    assert known.size == st.st_size
    assert known.mtime_ns == st.st_mtime_ns
    assert known.source_operation == "file_read"

    captured.clear()
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="rw3",
            tool_name="Write",
            tool_input={"file_path": str(target), "content": content},
            tool_use_id="w1",
        ),
    )
    assert captured
    w1_facts = captured[-1]["trusted_facts"]
    noop = w1_facts.get("noop_write_proof")
    assert isinstance(noop, dict)
    assert noop["form"] == "same_content"
    assert noop["producer"] == "r1"
    assert noop["producer_operation"] == "file_read"
    assert noop["content_sha256"] == expected_sha256
    assert noop["disk_size"] == st.st_size
    assert noop["disk_mtime_ns"] == st.st_mtime_ns
    assert noop["disk_verified"] is True
    # Settle w1 (denied/aborted) so no dangling write remains in flight.
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostToolUseFailure",
            sid,
            cwd=cwd,
            event_id="rw4",
            tool_name="Write",
            tool_input={"file_path": str(target), "content": content},
            tool_use_id="w1",
            error="permission denied by hook",
        ),
    )

    # Complete Write w_first (with real updated content on disk) -> repeat identical Write w_second
    # produces BOTH noop_write_proof AND standard PreProof fields + mutated_paths!
    new_content = "def f():\n    return 99\n"
    target.write_text(new_content, encoding="utf-8", newline="\n")
    new_sha = hashlib.sha256(target.read_bytes()).hexdigest()
    captured.clear()
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="ww0",
            tool_name="Write",
            tool_input={"file_path": str(target), "content": new_content},
            tool_use_id="w_first",
        ),
    )
    assert "noop_write_proof" not in captured[-1]["trusted_facts"]
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="ww1",
            tool_name="Write",
            tool_input={"file_path": str(target), "content": new_content},
            tool_use_id="w_first",
            tool_response={"content": "ok"},
        ),
    )
    post_w_facts = captured[-1]["trusted_facts"]
    assert post_w_facts["operation"] == "file_edit"
    assert post_w_facts["selector"] == "file_write"
    assert post_w_facts["mutated_paths"] == [post_w_facts["target"]]
    assert "w_first" in scope.session.governor._proof._results

    captured.clear()
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="ww2",
            tool_name="Write",
            tool_input={"file_path": str(target), "content": new_content},
            tool_use_id="w_second",
        ),
    )
    w2_facts = captured[-1]["trusted_facts"]
    assert w2_facts["producer"] == "w_first"
    assert w2_facts["operation"] == "file_edit"
    assert w2_facts["selector"] == "file_write"
    assert w2_facts["flags"]["unchanged"] is True
    assert w2_facts["noop_write_proof"]["form"] == "same_content"
    assert w2_facts["noop_write_proof"]["producer"] == "w_first"
    assert w2_facts["noop_write_proof"]["content_sha256"] == new_sha
    assert w2_facts["noop_write_proof"]["disk_verified"] is True
    # OnlineGovernor detects B.1 structurally on Write -> Write!
    w2_audit = _last_pre_audit_row(scope, "w_second")
    assert w2_audit["policy_subtype"] == "B.1"

    # --- Codex: read_file -> write_file identical + edit_file same_strings ---
    codex_sid = "codex-b1-noop"
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            codex_sid,
            cwd=cwd,
            event_id="cx1",
            tool_name="read_file",
            tool_input={"path": str(target)},
            tool_use_id="cr1",
        ),
    )
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PostToolUse",
            codex_sid,
            cwd=cwd,
            event_id="cx2",
            tool_name="read_file",
            tool_input={"path": str(target)},
            tool_use_id="cr1",
            tool_response=new_content,
        ),
    )
    captured.clear()
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            codex_sid,
            cwd=cwd,
            event_id="cx3",
            tool_name="write_file",
            tool_input={"path": str(target), "content": new_content},
            tool_use_id="cw1",
        ),
    )
    cx_noop = captured[-1]["facts"]["noop_write_proof"]
    assert cx_noop["form"] == "same_content"
    assert cx_noop["producer"] == "cr1"
    assert cx_noop["disk_verified"] is True

    # Settle cw1 as skipped/cancelled or run edit_file in next batch
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PostToolUse",
            codex_sid,
            cwd=cwd,
            event_id="cx4",
            tool_name="write_file",
            tool_input={"path": str(target), "content": new_content},
            tool_use_id="cw1",
            tool_response="ok",
        ),
    )
    captured.clear()
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            codex_sid,
            cwd=cwd,
            event_id="cx5",
            tool_name="edit_file",
            tool_input={
                "path": str(target),
                "old_string": "return 99",
                "new_string": "return 99",
            },
            tool_use_id="ce1",
        ),
    )
    cx_edit_noop = captured[-1]["facts"]["noop_write_proof"]
    assert cx_edit_noop["form"] == "same_strings"
    assert cx_edit_noop["disk_verified"] is True

    # --- DSH: read -> write identical content ---
    dsh_sid = "dsh-b1-noop"
    mgr.handle_wire_request(
        "dsh",
        _dsh_event(
            "tools/pre-execute",
            dsh_sid,
            cwd=cwd,
            event_id="d1",
            call_id="dr1",
            tool_name="read",
            tool_input={"path": str(target)},
        ),
    )
    mgr.handle_wire_request(
        "dsh",
        _dsh_event(
            "tools/result",
            dsh_sid,
            cwd=cwd,
            event_id="d2",
            call_id="dr1",
            tool_name="read",
            tool_input={"path": str(target)},
            tool_output={"content": new_content},
        ),
    )
    captured.clear()
    mgr.handle_wire_request(
        "dsh",
        _dsh_event(
            "tools/pre-execute",
            dsh_sid,
            cwd=cwd,
            event_id="d3",
            call_id="dw1",
            tool_name="write",
            tool_input={"path": str(target), "content": new_content},
        ),
    )
    dsh_noop = captured[-1]["proof_facts"]["noop_write_proof"]
    assert dsh_noop["form"] == "same_content"
    assert dsh_noop["producer"] == "dr1"
    assert dsh_noop["disk_verified"] is True


def test_b1_noop_edit_identical_net_noop_and_edit_state_update(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "calc.py"
    content = "a = 1\nb = 2\n"
    target.write_text(content, encoding="utf-8", newline="\n")

    captured: list[dict[str, Any]] = []
    real_enricher = UserTrustedFactsEnricher()

    def spy_enricher(
        host: str, event: dict[str, Any], scope: Any
    ) -> dict[str, Any] | None:
        out = real_enricher.enrich(host, event, scope)
        if out is not None:
            captured.append(dict(out))
        return out

    mgr = SessionManager(
        _cfg(tmp_path, preset="W1-MATURE-V30"),
        environ={},
        event_enricher=spy_enricher,
    )
    sid = "claude-b1-edit"
    cwd = str(repo)

    # Full-file read establishes known state.
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="e1",
            tool_name="Read",
            tool_input={"file_path": str(target)},
            tool_use_id="r1",
        ),
    )
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="e2",
            tool_name="Read",
            tool_input={"file_path": str(target)},
            tool_use_id="r1",
            tool_response={
                "file": {
                    "content": content,
                    "startLine": 1,
                    "numLines": 2,
                    "totalLines": 2,
                }
            },
        ),
    )

    # 1. Identical old_string == new_string -> same_strings proof + B.1 hit.
    captured.clear()
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="e3",
            tool_name="Edit",
            tool_input={
                "file_path": str(target),
                "old_string": "a = 1",
                "new_string": "a = 1",
            },
            tool_use_id="ed_same",
        ),
    )
    noop_same = captured[-1]["trusted_facts"]["noop_write_proof"]
    assert noop_same["form"] == "same_strings"
    assert noop_same["producer"] == "r1"
    assert noop_same["disk_verified"] is True
    scope = mgr._scopes[("claude", DEFAULT_RUN_ID, sid, "main", 0)]
    assert _last_pre_audit_row(scope, "ed_same")["policy_subtype"] == "B.1"
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="e4",
            tool_name="Edit",
            tool_input={
                "file_path": str(target),
                "old_string": "a = 1",
                "new_string": "a = 1",
            },
            tool_use_id="ed_same",
            tool_response={"content": "ok"},
        ),
    )

    # 2. MultiEdit whose edits cancel out -> same_content proof.
    captured.clear()
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="e5",
            tool_name="MultiEdit",
            tool_input={
                "file_path": str(target),
                "edits": [
                    {"old_string": "a = 1", "new_string": "a = TEMP"},
                    {"old_string": "a = TEMP", "new_string": "a = 1"},
                ],
            },
            tool_use_id="me_noop",
        ),
    )
    noop_multi = captured[-1]["trusted_facts"]["noop_write_proof"]
    assert noop_multi["form"] == "same_content"
    assert noop_multi["disk_verified"] is True
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="e6",
            tool_name="MultiEdit",
            tool_input={
                "file_path": str(target),
                "edits": [
                    {"old_string": "a = 1", "new_string": "a = TEMP"},
                    {"old_string": "a = TEMP", "new_string": "a = 1"},
                ],
            },
            tool_use_id="me_noop",
            tool_response={"content": "ok"},
        ),
    )

    # 3. Real Edit updates disk & known_files -> stale Write allowed, matching Write gets proof.
    captured.clear()
    pre_real_edit = mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="e7",
            tool_name="Edit",
            tool_input={
                "file_path": str(target),
                "old_string": "a = 1",
                "new_string": "a = 10",
            },
            tool_use_id="ed_real",
        ),
    )
    assert "noop_write_proof" not in captured[-1]["trusted_facts"]
    assert _claude_permission(pre_real_edit) != "deny"
    updated_content = "a = 10\nb = 2\n"
    target.write_text(updated_content, encoding="utf-8", newline="\n")
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="e8",
            tool_name="Edit",
            tool_input={
                "file_path": str(target),
                "old_string": "a = 1",
                "new_string": "a = 10",
            },
            tool_use_id="ed_real",
            tool_response={"content": "ok"},
        ),
    )

    # Writing the OLD content is a real change (reverting) -> NO proof, allowed!
    captured.clear()
    pre_revert = mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="e9",
            tool_name="Write",
            tool_input={"file_path": str(target), "content": content},
            tool_use_id="w_revert",
        ),
    )
    assert "noop_write_proof" not in captured[-1]["trusted_facts"]
    assert _claude_permission(pre_revert) != "deny"
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostToolUseFailure",
            sid,
            cwd=cwd,
            event_id="e10",
            tool_name="Write",
            tool_input={"file_path": str(target), "content": content},
            tool_use_id="w_revert",
            error="aborted by test",
        ),
    )

    # Re-read updated file, then writing updated_content gets noop_write_proof.
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="e11",
            tool_name="Read",
            tool_input={"file_path": str(target)},
            tool_use_id="r2",
        ),
    )
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="e12",
            tool_name="Read",
            tool_input={"file_path": str(target)},
            tool_use_id="r2",
            tool_response={
                "file": {
                    "content": updated_content,
                    "startLine": 1,
                    "numLines": 2,
                    "totalLines": 2,
                }
            },
        ),
    )
    captured.clear()
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="e13",
            tool_name="Write",
            tool_input={"file_path": str(target), "content": updated_content},
            tool_use_id="w_same_updated",
        ),
    )
    assert (
        captured[-1]["trusted_facts"]["noop_write_proof"]["form"]
        == "same_content"
    )


@pytest.mark.parametrize(
    "host, facts_key, read_tool, write_tool, edit_tool, path_key",
    [
        ("claude", "trusted_facts", "Read", "Write", "Edit", "file_path"),
        ("codex", "facts", "read_file", "write_file", "edit_file", "path"),
        ("dsh", "proof_facts", "read", "write", "edit", "path"),
    ],
)
@pytest.mark.parametrize("form", ["same_content", "same_strings"])
def test_noop_write_proof_records_host_and_producer(
    tmp_path: Path,
    host: str,
    facts_key: str,
    read_tool: str,
    write_tool: str,
    edit_tool: str,
    path_key: str,
    form: str,
) -> None:
    target = tmp_path / "calc.py"
    content = "answer = 42\n"
    target.write_bytes(content.encode("utf-8"))
    file_input = {path_key: str(target)}
    captured: list[dict[str, Any]] = []
    enricher = UserTrustedFactsEnricher()

    def capture(
        host: str, event: dict[str, Any], scope: Any
    ) -> dict[str, Any] | None:
        enriched = enricher.enrich(host, event, scope)
        if enriched is not None:
            captured.append(enriched)
        return enriched

    mgr = SessionManager(
        _cfg(tmp_path, preset="W1-MATURE-V30"), environ={}, event_enricher=capture
    )

    def send(
        event_id: str,
        call_id: str,
        tool_name: str,
        tool_input: dict[str, Any],
        output: Any = None,
    ) -> None:
        if host == "dsh":
            event = _dsh_event(
                "tools/result" if output is not None else "tools/pre-execute",
                "proof-provenance",
                cwd=str(tmp_path),
                event_id=event_id,
                call_id=call_id,
                tool_name=tool_name,
                tool_input=tool_input,
                tool_output=output,
            )
        else:
            hook = _claude_hook if host == "claude" else _codex_hook
            event = hook(
                "PostToolUse" if output is not None else "PreToolUse",
                "proof-provenance",
                cwd=str(tmp_path),
                event_id=event_id,
                tool_use_id=call_id,
                tool_name=tool_name,
                tool_input=tool_input,
                tool_response=output,
            )
        mgr.handle_wire_request(host, event)

    read_output = {
        "claude": {
            "file": {
                "content": content, "startLine": 1, "numLines": 1, "totalLines": 1
            }
        },
        "codex": content,
        "dsh": {"content": content},
    }
    send("read-pre", "read-calc", read_tool, file_input)
    send("read-post", "read-calc", read_tool, file_input, read_output[host])

    captured.clear()
    if form == "same_content":
        send("mutation-pre", "mutation", write_tool, {**file_input, "content": content})
    else:
        send(
            "mutation-pre",
            "mutation",
            edit_tool,
            {**file_input, "old_string": "42", "new_string": "42"},
        )
    proof = captured[-1][facts_key]["noop_write_proof"]
    assert proof["form"] == form
    assert proof["source_id"] == f"user-plugin:{host}"
    assert proof["producer"] == "read-calc"


@pytest.mark.parametrize(
    (
        "disk_bytes", "read_content", "read_verified", "tool_name", "tool_input",
        "expected_proof_form", "expected_infeasible",
    ),
    [
        pytest.param(
            b"a\r\nb\r\n", "a\nb\n", True, "Write", {"content": "a\nb\n"}, None, False,
            id="crlf-to-lf",
        ),
        pytest.param(
            b"\xef\xbb\xbfhello\n", "\ufeffhello\n", False, "Write",
            {"content": "\ufeffhello\n"}, None, False,
            id="utf8-bom",
        ),
        pytest.param(
            b"\xffhello\n", "\ufffdhello\n", False, "Write",
            {"content": "\ufffdhello\n"}, None, False,
            id="non-utf8",
        ),
        pytest.param(
            b"present\n", "present\n", True, "Edit",
            {"old_string": "MISSING", "new_string": "MISSING"}, None, True,
            id="missing-edit-match-complete-read",
        ),
        pytest.param(
            b"present\nunread\n", "present\n", False, "Edit",
            {"old_string": "MISSING", "new_string": "MISSING"}, None, False,
            id="missing-edit-match-partial-read",
        ),
        pytest.param(
            b"dup\ndup\n", "dup\ndup\n", True, "Edit",
            {"old_string": "dup", "new_string": "dup", "replace_all": False},
            None, False, id="ambiguous-edit-match",
        ),
        pytest.param(
            b"present\n", "present\n", True, "Edit",
            {"old_string": "present", "new_string": "present"}, "same_strings", False,
            id="unique-edit-match",
        ),
    ],
)
def test_b1_noop_proof_requires_exact_disk_content_and_valid_edit_matches(
    tmp_path: Path,
    disk_bytes: bytes,
    read_content: str,
    read_verified: bool,
    tool_name: str,
    tool_input: dict[str, Any],
    expected_proof_form: str | None,
    expected_infeasible: bool,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "file.txt"
    target.write_bytes(disk_bytes)

    captured: list[dict[str, Any]] = []
    real_enricher = UserTrustedFactsEnricher()

    def spy_enricher(
        host: str, event: dict[str, Any], scope: Any
    ) -> dict[str, Any] | None:
        out = real_enricher.enrich(host, event, scope)
        if out is not None:
            captured.append(dict(out))
        return out

    mgr = SessionManager(
        _cfg(tmp_path, preset="W1-MATURE-V30"),
        environ={},
        event_enricher=spy_enricher,
    )
    sid = "claude-b1-exact-disk"
    cwd = str(repo)
    file_input = {"file_path": str(target)}
    line_count = len(read_content.splitlines())
    total_lines = len(disk_bytes.splitlines())
    read_input = (
        {**file_input, "offset": 1, "limit": line_count}
        if line_count < total_lines
        else file_input
    )
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="read-pre",
            tool_name="Read",
            tool_input=read_input,
            tool_use_id="r1",
        ),
    )
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="read-post",
            tool_name="Read",
            tool_input=read_input,
            tool_use_id="r1",
            tool_response={
                "file": {
                    "content": read_content,
                    "startLine": 1,
                    "numLines": line_count,
                    "totalLines": total_lines,
                }
            },
        ),
    )
    scope = mgr._scopes[("claude", DEFAULT_RUN_ID, sid, "main", 0)]
    known_files = scope.facts[_STATE_KEY].known_files
    assert len(known_files) == int(read_verified)
    if read_verified:
        known = next(iter(known_files.values()))
        assert known.observed_content == read_content
        assert known.disk_text.encode("utf-8") == disk_bytes

    captured.clear()
    response = mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="mutation-pre",
            tool_name=tool_name,
            tool_input={**file_input, **tool_input},
            tool_use_id="m1",
        ),
    )
    assert captured
    facts = captured[-1]["trusted_facts"]
    if expected_proof_form is None:
        assert "noop_write_proof" not in facts
    else:
        proof = facts["noop_write_proof"]
        assert proof["form"] == expected_proof_form
        assert proof["disk_verified"] is True
        assert proof["request_digest"]
        assert proof["source_id"]

    if expected_infeasible:
        proof = facts["infeasible_edit_proof"]
        assert proof["reason"] == "old_string_not_found"
        assert proof["complete_read"] is True
        assert proof["disk_verified"] is True
        assert proof["producer"] == "r1"
        output = response["body"]["output"]["hookSpecificOutput"]
        assert output["permissionDecision"] == "deny"
        assert output["permissionDecisionReason"] == (
            "Policy block (not tool error): prior step proved infeasible; try another way."
        )
        assert _last_pre_audit_row(scope, "m1")["policy_subtype"] == "C.2"
    else:
        assert "infeasible_edit_proof" not in facts
        if expected_proof_form is None:
            assert _claude_permission(response) != "deny"


def test_b1_noop_write_fail_closed_negative_cases_end_to_end(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    cwd = str(repo)

    captured: list[dict[str, Any]] = []
    real_enricher = UserTrustedFactsEnricher()

    def spy_enricher(
        host: str, event: dict[str, Any], scope: Any
    ) -> dict[str, Any] | None:
        out = real_enricher.enrich(host, event, scope)
        if out is not None:
            captured.append(dict(out))
        return out

    mgr = SessionManager(
        _cfg(tmp_path, preset="W1-MATURE-V30"),
        environ={},
        event_enricher=spy_enricher,
    )

    def read_full(sid: str, path: Path, text: str, prefix: str) -> None:
        nlines = len(text.splitlines())
        mgr.handle_wire_request(
            "claude",
            _claude_hook(
                "PreToolUse",
                sid,
                cwd=cwd,
                event_id=f"{prefix}-pre",
                tool_name="Read",
                tool_input={"file_path": str(path)},
                tool_use_id=f"{prefix}-id",
            ),
        )
        mgr.handle_wire_request(
            "claude",
            _claude_hook(
                "PostToolUse",
                sid,
                cwd=cwd,
                event_id=f"{prefix}-post",
                tool_name="Read",
                tool_input={"file_path": str(path)},
                tool_use_id=f"{prefix}-id",
                tool_response={
                    "file": {
                        "content": text,
                        "startLine": 1,
                        "numLines": nlines,
                        "totalLines": nlines,
                    }
                },
            ),
        )

    # 1. Unknown / never-read file -> Write & Edit(old==new) MUST fail closed (allowed).
    unknown = repo / "unknown.py"
    unknown.write_text("u = 1\n", encoding="utf-8")
    captured.clear()
    res_unknown_w = mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            "neg-unknown",
            cwd=cwd,
            event_id="nu1",
            tool_name="Write",
            tool_input={"file_path": str(unknown), "content": "u = 1\n"},
            tool_use_id="nuw1",
        ),
    )
    assert "noop_write_proof" not in captured[-1]["trusted_facts"]
    assert _claude_permission(res_unknown_w) != "deny"

    captured.clear()
    res_unknown_e = mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            "neg-unknown-edit",
            cwd=cwd,
            event_id="nue1",
            tool_name="Edit",
            tool_input={
                "file_path": str(unknown),
                "old_string": "u = 1",
                "new_string": "u = 1",
            },
            tool_use_id="nuew1",
        ),
    )
    assert "noop_write_proof" not in captured[-1]["trusted_facts"]
    assert _claude_permission(res_unknown_e) != "deny"

    # 2. File modified externally on disk -> fail closed + invalidate cache + allowed.
    ext = repo / "ext.py"
    ext.write_text("v = 1\n", encoding="utf-8")
    read_full("neg-ext", ext, "v = 1\n", "ext-r")
    ext.write_text("v = 2\n", encoding="utf-8")
    captured.clear()
    res_ext = mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            "neg-ext",
            cwd=cwd,
            event_id="ne1",
            tool_name="Write",
            tool_input={"file_path": str(ext), "content": "v = 1\n"},
            tool_use_id="new1",
        ),
    )
    assert "noop_write_proof" not in captured[-1]["trusted_facts"]
    assert _claude_permission(res_ext) != "deny"
    ext_scope = mgr._scopes[("claude", DEFAULT_RUN_ID, "neg-ext", "main", 0)]
    assert not ext_scope.facts[_STATE_KEY].known_files

    # 3. Write with real change -> NO proof + allowed.
    real_chg = repo / "real_chg.py"
    real_chg.write_text("k = 1\n", encoding="utf-8")
    read_full("neg-real", real_chg, "k = 1\n", "real-r")
    captured.clear()
    res_real = mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            "neg-real",
            cwd=cwd,
            event_id="nr1",
            tool_name="Write",
            tool_input={"file_path": str(real_chg), "content": "k = 999\n"},
            tool_use_id="nrw1",
        ),
    )
    assert "noop_write_proof" not in captured[-1]["trusted_facts"]
    assert _claude_permission(res_real) != "deny"

    # 4. Partial read (offset/limit) -> NO known full content -> allowed.
    partial = repo / "partial.py"
    partial_text = "p1 = 1\np2 = 2\np3 = 3\n"
    partial.write_text(partial_text, encoding="utf-8")
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            "neg-partial",
            cwd=cwd,
            event_id="np1",
            tool_name="Read",
            tool_input={"file_path": str(partial), "offset": 1, "limit": 2},
            tool_use_id="npr1",
        ),
    )
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostToolUse",
            "neg-partial",
            cwd=cwd,
            event_id="np2",
            tool_name="Read",
            tool_input={"file_path": str(partial), "offset": 1, "limit": 2},
            tool_use_id="npr1",
            tool_response={
                "file": {
                    "content": "p1 = 1\np2 = 2",
                    "startLine": 1,
                    "numLines": 2,
                    "totalLines": 3,
                }
            },
        ),
    )
    captured.clear()
    res_partial = mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            "neg-partial",
            cwd=cwd,
            event_id="np3",
            tool_name="Write",
            tool_input={"file_path": str(partial), "content": partial_text},
            tool_use_id="npw1",
        ),
    )
    assert "noop_write_proof" not in captured[-1]["trusted_facts"]
    assert _claude_permission(res_partial) != "deny"

    # 5. After PostCompact -> known_files cleared -> allowed.
    comp = repo / "comp.py"
    comp.write_text("c = 1\n", encoding="utf-8")
    read_full("neg-compact", comp, "c = 1\n", "comp-r")
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostCompact",
            "neg-compact",
            cwd=cwd,
            event_id="nc-compact",
        ),
    )
    comp_scope = mgr._scopes[
        ("claude", DEFAULT_RUN_ID, "neg-compact", "main", 0)
    ]
    assert not comp_scope.facts[_STATE_KEY].known_files
    captured.clear()
    res_comp = mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            "neg-compact",
            cwd=cwd,
            event_id="nc1",
            tool_name="Write",
            tool_input={"file_path": str(comp), "content": "c = 1\n"},
            tool_use_id="ncw1",
        ),
    )
    assert "noop_write_proof" not in captured[-1]["trusted_facts"]
    assert _claude_permission(res_comp) != "deny"

    # 6. After intervening mutating shell -> known_files cleared -> allowed.
    sh_file = repo / "sh.py"
    sh_file.write_text("s = 1\n", encoding="utf-8")
    read_full("neg-shell", sh_file, "s = 1\n", "sh-r")
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            "neg-shell",
            cwd=cwd,
            event_id="ns1",
            tool_name="Bash",
            tool_input={"command": f"sed -i 's/1/1/' {sh_file}"},
            tool_use_id="nsb1",
        ),
    )
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PostToolUse",
            "neg-shell",
            cwd=cwd,
            event_id="ns2",
            tool_name="Bash",
            tool_input={"command": f"sed -i 's/1/1/' {sh_file}"},
            tool_use_id="nsb1",
            tool_response={"stdout": ""},
        ),
    )
    captured.clear()
    res_sh = mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            "neg-shell",
            cwd=cwd,
            event_id="ns3",
            tool_name="Write",
            tool_input={"file_path": str(sh_file), "content": "s = 1\n"},
            tool_use_id="nsw1",
        ),
    )
    assert "noop_write_proof" not in captured[-1]["trusted_facts"]
    assert _claude_permission(res_sh) != "deny"

    # 7. Deleted/missing file on disk -> fail closed + allowed.
    gone = repo / "gone.py"
    gone.write_text("g = 1\n", encoding="utf-8")
    read_full("neg-gone", gone, "g = 1\n", "gone-r")
    gone.unlink()
    captured.clear()
    res_gone = mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            "neg-gone",
            cwd=cwd,
            event_id="ng1",
            tool_name="Write",
            tool_input={"file_path": str(gone), "content": "g = 1\n"},
            tool_use_id="ngw1",
        ),
    )
    assert "noop_write_proof" not in captured[-1]["trusted_facts"]
    assert _claude_permission(res_gone) != "deny"

    # 8. Parallel batch (in-flight Read not yet visible to model) -> fail closed.
    par = repo / "parallel.py"
    par.write_text("par = 1\n", encoding="utf-8")
    mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            "neg-parallel",
            cwd=cwd,
            event_id="npar1",
            tool_name="Read",
            tool_input={"file_path": str(par)},
            tool_use_id="npar-r1",
        ),
    )
    captured.clear()
    res_par = mgr.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            "neg-parallel",
            cwd=cwd,
            event_id="npar2",
            tool_name="Write",
            tool_input={"file_path": str(par), "content": "par = 1\n"},
            tool_use_id="npar-w1",
        ),
    )
    assert "noop_write_proof" not in captured[-1]["trusted_facts"]
    assert _claude_permission(res_par) != "deny"
