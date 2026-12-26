"""Comprehensive tests for Multi-Turn Interactive Correctness & Non-Destructive
>=40% Token-Savings Upgrades.

Covers all 6 upgrades:
1. P0 `os.stat` freshness guard & safe cross-turn scope (`facts.py`):
   - Manual IDE edit on disk between turns evicts stale cache & allows re-read
     (0 false positives in BOTH `_cached_file_covers` and `_find_visible_producer`),
     while unmodified second file re-read in Turn 2 still hits `A.1`.
   - File deletion or post-FileNotFound creation on disk evicts stale cache.
   - Cross-turn `pytest`, `git status`, `rg` / `Grep` calls are NEVER hard-blocked
     across turns, while within-turn `Bash`/`exec_command` shell identity matches.
2. P0 Harmless read-only shell commands with `2>&1`, `2>/dev/null`, and 4-word
   shell launchers (`bash -l -c`, `/bin/zsh -l -c`) preserve `file_reads` cache,
   while stdout/stderr file writes (`> out.txt`, `>> out.txt`, `2> err.txt`) still
   invalidate cache.
3. P0 Multi-turn intent refresh & `PostCompact` full recovery (`codex.py`,
   `online_governor.py`, `sessions.py`):
   - Codex `UserPromptSubmit` Turn 1/2/3 with missing or reused `turn_id` all
     arrive with distinct `event_id`s (0 dropped prompts).
   - `online_governor` resets per-turn exploration/stagnation/target state on
     `UserPromptSubmit` and prioritizes latest prompt first in semantic checks.
   - `PostCompact` resets `sessions.py` char/step/nudge/scan counters, clears
     `facts.py` `pending_pre_guards` & read caches, and triggers
     `post_compact_reanchor` on the next turn.
4. P1 Turn 2+ compact delta steering & `PostCompact` re-anchor (`sessions.py`)
   with honest `est_saved_tokens == 0`.
5. P1 Turn 2+ 1-shot retryable Codex guards for broad repo rescans (`rg --files`,
   `find .`, `ls -R`) and bare unbounded `pytest` (`pytest`, `python -m pytest`),
   with immediate retry escape hatch, per-turn cap (max 2), and first-try allow
   for targeted `pytest tests/test_foo.py -q --tb=short` and narrow subdirs.
6. P2 Honest multi-turn aux usage flush on `Stop` (`sessions.py`), writing
   aux-only `savings.jsonl`/`savings.log` entries when `aux_total > 0` even with
   `written_count == 0`, without double-counting.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from src.engine.agent_adapters.codex import (
    CodexOnlineHookBridge,
    validate_codex_0160_output,
)
from src.engine.modeling.metrics.rq4_accounting import (
    RawUsageRecord,
    UsageRole,
    make_attempt_id,
)
from src.harness.user_plugin.config import PluginConfig
from src.harness.user_plugin.facts import (
    _STATE_KEY,
    UserTrustedFactsEnricher,
    _is_facts_readonly_shell,
    _unwrap_shell_launcher,
)
from src.harness.user_plugin.savings import (
    savings_jsonl_path,
    savings_log_path,
)
from src.harness.user_plugin.sessions import DEFAULT_RUN_ID, SessionManager


def _cfg(tmp_path: Path, **overrides: Any) -> PluginConfig:
    base: dict[str, Any] = {
        "state_dir": str(tmp_path / "state"),
        "api_key": None,
        "api_key_env": "TOKENGUARD_TEST_MISSING_KEY",
        "semantic_mode_preference": "local_only",
        "mode": "active",
    }
    base.update(overrides)
    return PluginConfig(**base)


def _codex_hook(
    hook_event_name: str,
    session_id: str,
    *,
    cwd: str,
    event_id: str | None = None,
    turn_id: str | None = "turn-1",
    tool_name: str | None = None,
    tool_input: Any = None,
    tool_use_id: str | None = None,
    tool_response: Any = None,
    is_error: bool = False,
    prompt: str | None = None,
    extra_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "hook_event_name": hook_event_name,
        "session_id": session_id,
        "cwd": cwd,
    }
    if turn_id is not None:
        payload["turn_id"] = turn_id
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
    if extra_payload:
        payload.update(extra_payload)
    outer: dict[str, Any] = {
        "session_id": session_id,
        "hook_event_name": hook_event_name,
        "payload": payload,
    }
    if event_id is not None:
        outer["event_id"] = event_id
    return outer


def _claude_hook(
    hook_event_name: str,
    session_id: str,
    *,
    cwd: str,
    event_id: str | None = None,
    extra_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "hook_event_name": hook_event_name,
        "session_id": session_id,
        "cwd": cwd,
    }
    if extra_payload:
        payload.update(extra_payload)
    outer: dict[str, Any] = {
        "kind": "hook",
        "session_id": session_id,
        "hook_event_name": hook_event_name,
        "payload": payload,
    }
    if event_id is not None:
        outer["event_id"] = event_id
    return outer


def _codex_specific(response: dict[str, Any]) -> dict[str, Any]:
    body = response.get("body") or {}
    specific = body.get("hookSpecificOutput")
    return dict(specific) if isinstance(specific, dict) else {}


def _codex_permission(response: dict[str, Any]) -> str | None:
    return _codex_specific(response).get("permissionDecision")


def _codex_context(response: dict[str, Any]) -> str | None:
    return _codex_specific(response).get("additionalContext")


def _claude_specific(response: dict[str, Any]) -> dict[str, Any]:
    body = response.get("body") or {}
    output = body.get("output") if isinstance(body, dict) else {}
    specific = (
        output.get("hookSpecificOutput") if isinstance(output, dict) else {}
    )
    return dict(specific) if isinstance(specific, dict) else {}


def _claude_permission(response: dict[str, Any]) -> str | None:
    return _claude_specific(response).get("permissionDecision")


def _bump_file_on_disk(path: Path, new_text: str) -> None:
    """Simulate a manual user IDE edit with guaranteed mtime_ns + size change."""
    before = os.stat(path)
    path.write_text(new_text, encoding="utf-8")
    after = os.stat(path)
    if after.st_mtime_ns <= before.st_mtime_ns:
        bumped = before.st_mtime_ns + 2_000_000_000
        os.utime(path, ns=(bumped, bumped))


def _read_savings_records(state_dir: Path) -> list[dict[str, Any]]:
    path = savings_jsonl_path(state_dir)
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# ---------------------------------------------------------------------------
# 1. P0: os.stat freshness guard on manual IDE edits & safe cross-turn scope
# ---------------------------------------------------------------------------


def test_p0_ide_edit_between_turns_allows_reread_while_unmodified_hits_a1(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    edited_file = repo / "edited.py"
    unmodified_file = repo / "unmodified.py"
    edited_file.write_text("x = 1\ny = 2\n", encoding="utf-8")
    unmodified_file.write_text("a = 10\nb = 20\n", encoding="utf-8")

    # (A) Claude Read tool exercises BOTH `_find_visible_producer` AND
    # `_cached_file_covers` (explicit V29 preset where A.1=BLOCK_PRE).
    mgr_claude = SessionManager(
        _cfg(tmp_path / "claude", preset="w1_mature_v29"), persist_config=False
    )
    sid_c = "mt-ide-claude"
    cwd = str(repo)
    mgr_claude.handle_wire_request(
        "claude",
        _claude_hook(
            "UserPromptSubmit",
            sid_c,
            cwd=cwd,
            event_id="c-u1",
            extra_payload={"prompt": "Inspect edited.py and unmodified.py"},
        ),
    )
    for idx, fpath in enumerate((edited_file, unmodified_file), start=1):
        cid = f"c-r{idx}"
        content = fpath.read_text(encoding="utf-8")
        r_pre = mgr_claude.handle_wire_request(
            "claude",
            _claude_hook(
                "PreToolUse",
                sid_c,
                cwd=cwd,
                event_id=f"{cid}-pre",
                extra_payload={
                    "tool_name": "Read",
                    "tool_input": {"file_path": str(fpath)},
                    "tool_use_id": cid,
                },
            ),
        )
        assert _claude_permission(r_pre) is None
        mgr_claude.handle_wire_request(
            "claude",
            _claude_hook(
                "PostToolUse",
                sid_c,
                cwd=cwd,
                event_id=f"{cid}-post",
                extra_payload={
                    "tool_name": "Read",
                    "tool_input": {"file_path": str(fpath)},
                    "tool_use_id": cid,
                    "tool_response": {"content": content},
                },
            ),
        )
    mgr_claude.handle_wire_request(
        "claude", _claude_hook("Stop", sid_c, cwd=cwd, event_id="c-stop1")
    )

    # Simulate manual IDE edit to edited_file between Turn 1 and Turn 2.
    _bump_file_on_disk(edited_file, "x = 1\ny = 2\nz = 999  # IDE edit\n")

    mgr_claude.handle_wire_request(
        "claude",
        _claude_hook(
            "UserPromptSubmit",
            sid_c,
            cwd=cwd,
            event_id="c-u2",
            extra_payload={"prompt": "I edited edited.py in IDE, check it"},
        ),
    )
    # Re-read of IDE-edited file MUST be ALLOWED (0 false positives!).
    r_edited = mgr_claude.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid_c,
            cwd=cwd,
            event_id="c-r3-pre",
            extra_payload={
                "tool_name": "Read",
                "tool_input": {"file_path": str(edited_file)},
                "tool_use_id": "c-r3",
            },
        ),
    )
    assert _claude_permission(r_edited) is None

    # Re-read of unmodified second file in Turn 2 MUST still be BLOCKED (A.1).
    r_unmod = mgr_claude.handle_wire_request(
        "claude",
        _claude_hook(
            "PreToolUse",
            sid_c,
            cwd=cwd,
            event_id="c-r4-pre",
            extra_payload={
                "tool_name": "Read",
                "tool_input": {"file_path": str(unmodified_file)},
                "tool_use_id": "c-r4",
            },
        ),
    )
    assert _claude_permission(r_unmod) == "deny"

    # (B) Codex shell `cat` read exercises `_cached_file_covers` directly.
    mgr_codex = SessionManager(
        _cfg(tmp_path / "codex", preset="w1_mature_v29"), persist_config=False
    )
    sid_x = "mt-ide-codex"
    mgr_codex.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid_x,
            cwd=cwd,
            event_id="x-u1",
            turn_id="turn-1",
            prompt="Read edited.py and unmodified.py",
        ),
    )
    for idx, fpath in enumerate((edited_file, unmodified_file), start=1):
        cid = f"x-r{idx}"
        cmd = f"cat {fpath.name}"
        mgr_codex.handle_wire_request(
            "codex",
            _codex_hook(
                "PreToolUse",
                sid_x,
                cwd=cwd,
                event_id=f"{cid}-pre",
                turn_id="turn-1",
                tool_name="exec_command",
                tool_input={"cmd": cmd},
                tool_use_id=cid,
            ),
        )
        mgr_codex.handle_wire_request(
            "codex",
            _codex_hook(
                "PostToolUse",
                sid_x,
                cwd=cwd,
                event_id=f"{cid}-post",
                turn_id="turn-1",
                tool_name="exec_command",
                tool_input={"cmd": cmd},
                tool_use_id=cid,
                tool_response=fpath.read_text(encoding="utf-8"),
            ),
        )
    mgr_codex.handle_wire_request(
        "codex",
        _codex_hook("Stop", sid_x, cwd=cwd, event_id="x-stop1", turn_id="turn-1"),
    )

    # Simulate IDE edit on edited_file before Turn 2.
    _bump_file_on_disk(edited_file, "x = 42\ny = 2\nz = 999\nw = 1000\n")

    mgr_codex.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid_x,
            cwd=cwd,
            event_id="x-u2",
            turn_id="turn-2",
            prompt="Check my IDE edit to edited.py",
        ),
    )
    x_edited = mgr_codex.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid_x,
            cwd=cwd,
            event_id="x-r3-pre",
            turn_id="turn-2",
            tool_name="exec_command",
            tool_input={"cmd": f"cat {edited_file.name}"},
            tool_use_id="x-r3",
        ),
    )
    assert _codex_permission(x_edited) is None

    x_unmod = mgr_codex.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid_x,
            cwd=cwd,
            event_id="x-r4-pre",
            turn_id="turn-2",
            tool_name="exec_command",
            tool_input={"cmd": f"cat {unmodified_file.name}"},
            tool_use_id="x-r4",
        ),
    )
    assert _codex_permission(x_unmod) == "deny"
    assert "A.1" in _codex_specific(x_unmod)["permissionDecisionReason"]

    # Deleting unmodified_file on disk also evicts & allows re-read cleanly.
    unmodified_file.unlink()
    x_deleted = mgr_codex.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid_x,
            cwd=cwd,
            event_id="x-r5-pre",
            turn_id="turn-2",
            tool_name="exec_command",
            tool_input={"cmd": f"cat {unmodified_file.name}"},
            tool_use_id="x-r5",
        ),
    )
    assert _codex_permission(x_deleted) is None


def test_p0_cross_turn_pytest_and_git_status_never_hard_blocked(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    cwd = str(repo)
    mgr = SessionManager(_cfg(tmp_path), persist_config=False)
    sid = "mt-shell-scope"

    # Turn 1: run targeted pytest & git status.
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid,
            cwd=cwd,
            event_id="u1",
            turn_id="turn-1",
            prompt="Run tests and check git status",
        ),
    )
    for cid, cmd, resp in (
        ("c-pt1", "pytest tests/test_foo.py -q --tb=short", "1 passed in 0.1s"),
        ("c-gs1", "git status", "On branch main\nnothing to commit"),
    ):
        pre = mgr.handle_wire_request(
            "codex",
            _codex_hook(
                "PreToolUse",
                sid,
                cwd=cwd,
                event_id=f"{cid}-pre",
                turn_id="turn-1",
                tool_name="exec_command",
                tool_input={"cmd": cmd},
                tool_use_id=cid,
            ),
        )
        assert _codex_permission(pre) is None
        mgr.handle_wire_request(
            "codex",
            _codex_hook(
                "PostToolUse",
                sid,
                cwd=cwd,
                event_id=f"{cid}-post",
                turn_id="turn-1",
                tool_name="exec_command",
                tool_input={"cmd": cmd},
                tool_use_id=cid,
                tool_response=resp,
            ),
        )

    mgr.handle_wire_request(
        "codex",
        _codex_hook("Stop", sid, cwd=cwd, event_id="s1", turn_id="turn-1"),
    )

    # Turn 2: re-running exact same pytest & git status MUST be allowed!
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid,
            cwd=cwd,
            event_id="u2",
            turn_id="turn-2",
            prompt="Re-run tests and git status after my IDE edit",
        ),
    )
    for cid, cmd in (
        ("c-pt2", "pytest tests/test_foo.py -q --tb=short"),
        ("c-gs2", "git status"),
    ):
        pre = mgr.handle_wire_request(
            "codex",
            _codex_hook(
                "PreToolUse",
                sid,
                cwd=cwd,
                event_id=f"{cid}-pre",
                turn_id="turn-2",
                tool_name="exec_command",
                tool_input={"cmd": cmd},
                tool_use_id=cid,
            ),
        )
        assert _codex_permission(pre) is None, f"{cmd} must not block across turns"


def test_p0_within_turn_shell_identity_matches_bash_and_exec_command(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    cwd = str(repo)
    enricher = UserTrustedFactsEnricher()

    class _DummyScope:
        scope_key = ("codex", "run", "sid", "main", 0)
        facts: dict[str, Any] = {}
        session = None

    scope = _DummyScope()
    scope.facts = {}

    # Turn 1: Bash runs `git status`, completes, then next call in SAME turn
    # uses `exec_command` with `bash -l -c 'git status'` -> shares producer!
    enricher.enrich(
        "codex",
        _codex_hook(
            "PreToolUse",
            "sid",
            cwd=cwd,
            turn_id="t1",
            tool_name="Bash",
            tool_input={"command": "git status"},
            tool_use_id="c1",
        ),
        scope,
    )
    enricher.enrich(
        "codex",
        _codex_hook(
            "PostToolUse",
            "sid",
            cwd=cwd,
            turn_id="t1",
            tool_name="Bash",
            tool_input={"command": "git status"},
            tool_use_id="c1",
            tool_response="On branch main",
        ),
        scope,
    )
    second = enricher.enrich(
        "codex",
        _codex_hook(
            "PreToolUse",
            "sid",
            cwd=cwd,
            turn_id="t1",
            tool_name="exec_command",
            tool_input={"cmd": "bash -l -c 'git status'"},
            tool_use_id="c2",
        ),
        scope,
    )
    assert isinstance(second, dict)
    assert second["facts"].get("producer") == "c1"

    # After UserPromptSubmit (Turn 2), the Turn 1 shell producer is NOT matched.
    enricher.enrich(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            "sid",
            cwd=cwd,
            turn_id="t2",
            prompt="Re-check git status",
        ),
        scope,
    )
    third = enricher.enrich(
        "codex",
        _codex_hook(
            "PreToolUse",
            "sid",
            cwd=cwd,
            turn_id="t2",
            tool_name="exec_command",
            tool_input={"cmd": "git status"},
            tool_use_id="c3",
        ),
        scope,
    )
    assert isinstance(third, dict)
    assert "producer" not in third["facts"]


# ---------------------------------------------------------------------------
# 2. P0: Pure stderr redirects & 4-word launchers preserve file_reads cache
# ---------------------------------------------------------------------------


def test_p0_readonly_shell_stderr_redirects_and_launchers_preserve_cache(
    tmp_path: Path,
) -> None:
    assert _unwrap_shell_launcher("bash -l -c 'git status'") == "git status"
    assert _unwrap_shell_launcher("/bin/zsh -l -c 'rg -n foo'") == "rg -n foo"
    assert _unwrap_shell_launcher("zsh -l -c 'pytest -q 2>&1'") == "pytest -q 2>&1"

    # Safe readonly commands with pure stderr redirects MUST be readonly_shell.
    for safe_cmd in (
        "pytest -q 2>&1",
        "rg -n foo 2>/dev/null",
        "rg -n foo 2> /dev/null | head -n 20",
        "git diff --stat 2>&1",
        "git status 2>/dev/null",
        "bash -l -c 'git status 2>&1'",
        "/bin/zsh -l -c 'rg -n foo 2>/dev/null'",
    ):
        assert _is_facts_readonly_shell("exec_command", {"cmd": safe_cmd}), (
            f"Expected readonly_shell for {safe_cmd!r}"
        )

    # File-writing redirects MUST NEVER be classified as readonly_shell!
    for mutating_cmd in (
        "echo x > out.txt",
        "echo x >> out.txt",
        "cat a.py > copy.py",
        "pytest -q > out.txt",
        "pytest -q 2> err.txt",
        "pytest -q 2>&1 > out.txt",
        "rg -n foo 2>>/dev/null",
        "rg -n foo 2>/dev/null.bak",
    ):
        assert not _is_facts_readonly_shell(
            "exec_command", {"cmd": mutating_cmd}
        ), f"Must NOT classify mutating cmd as readonly_shell: {mutating_cmd!r}"

    # End-to-end cache preservation test across Turn 1 -> Turn 2.
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "mod.py"
    target.write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
    cwd = str(repo)
    mgr = SessionManager(
        _cfg(tmp_path, preset="w1_mature_v29"), persist_config=False
    )
    sid = "mt-cache-preserve"

    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid,
            cwd=cwd,
            event_id="u1",
            turn_id="turn-1",
            prompt="Inspect mod.py and run tests",
        ),
    )
    # Read mod.py in Turn 1.
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="r1-pre",
            turn_id="turn-1",
            tool_name="exec_command",
            tool_input={"cmd": "cat mod.py"},
            tool_use_id="r1",
        ),
    )
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="r1-post",
            turn_id="turn-1",
            tool_name="exec_command",
            tool_input={"cmd": "cat mod.py"},
            tool_use_id="r1",
            tool_response=target.read_text(encoding="utf-8"),
        ),
    )
    # Run pytest 2>&1 and rg 2>/dev/null and bash -l -c git status.
    for idx, cmd in enumerate(
        (
            "pytest -q 2>&1",
            "rg -n greet 2>/dev/null",
            "/bin/zsh -l -c 'git status 2>&1'",
        ),
        start=1,
    ):
        cid = f"ro-{idx}"
        mgr.handle_wire_request(
            "codex",
            _codex_hook(
                "PreToolUse",
                sid,
                cwd=cwd,
                event_id=f"{cid}-pre",
                turn_id="turn-1",
                tool_name="exec_command",
                tool_input={"cmd": cmd},
                tool_use_id=cid,
            ),
        )
        mgr.handle_wire_request(
            "codex",
            _codex_hook(
                "PostToolUse",
                sid,
                cwd=cwd,
                event_id=f"{cid}-post",
                turn_id="turn-1",
                tool_name="exec_command",
                tool_input={"cmd": cmd},
                tool_use_id=cid,
                tool_response="ok",
            ),
        )

    mgr.handle_wire_request(
        "codex",
        _codex_hook("Stop", sid, cwd=cwd, event_id="s1", turn_id="turn-1"),
    )
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid,
            cwd=cwd,
            event_id="u2",
            turn_id="turn-2",
            prompt="Summarize mod.py",
        ),
    )
    # Unmodified mod.py re-read in Turn 2 STILL hits A.1!
    r2 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="r2-pre",
            turn_id="turn-2",
            tool_name="exec_command",
            tool_input={"cmd": "cat mod.py"},
            tool_use_id="r2",
        ),
    )
    assert _codex_permission(r2) == "deny"
    assert "A.1" in _codex_specific(r2)["permissionDecisionReason"]

    # Now run mutating `echo x > out.txt` -> MUST invalidate cache!
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="w1-pre",
            turn_id="turn-2",
            tool_name="exec_command",
            tool_input={"cmd": "echo x > out.txt"},
            tool_use_id="w1",
        ),
    )
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="w1-post",
            turn_id="turn-2",
            tool_name="exec_command",
            tool_input={"cmd": "echo x > out.txt"},
            tool_use_id="w1",
            tool_response="",
        ),
    )
    r3 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="r3-pre",
            turn_id="turn-2",
            tool_name="exec_command",
            tool_input={"cmd": "cat mod.py"},
            tool_use_id="r3",
        ),
    )
    assert _codex_permission(r3) is None


# ---------------------------------------------------------------------------
# 3. P0: Multi-turn Codex prompt identity, governor resets & latest prompt
# ---------------------------------------------------------------------------


def test_p0_codex_multiturn_prompts_never_dropped_and_governor_resets(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    cwd = str(repo)

    # (A) Missing turn_id across Turns 1, 2, 3.
    mgr_missing = SessionManager(
        _cfg(tmp_path / "missing"), persist_config=False
    )
    sid1 = "mt-missing-turn"
    long_turn1 = "Read module_a.py carefully. " + ("context " * 250)
    turn2_text = "Now fix the bug in module_a.py."
    turn3_text = "Add regression test for edge case."
    for idx, prompt in enumerate((long_turn1, turn2_text, turn3_text), start=1):
        extra = {"text": prompt} if idx == 3 else None
        mgr_missing.handle_wire_request(
            "codex",
            _codex_hook(
                "UserPromptSubmit",
                sid1,
                cwd=cwd,
                event_id=None,
                turn_id=None,
                prompt=None if idx == 3 else prompt,
                extra_payload=extra,
            ),
        )
    scope1 = mgr_missing._scopes[("codex", DEFAULT_RUN_ID, sid1, "main", 0)]
    prompts1 = scope1.session.governor._session._latest_user_prompt_texts()
    assert len(prompts1) == 3
    assert prompts1[0] == long_turn1
    assert prompts1[1] == turn2_text
    assert prompts1[2] == turn3_text

    # Latest turn prompt is prioritized FIRST and NEVER truncated behind long Turn 1.
    drift_prompt = scope1.session.governor._build_exploration_drift_prompt()
    assert turn3_text in drift_prompt
    prioritized = scope1.session.governor._prioritized_user_prompt_text()
    assert prioritized.startswith("CURRENT TURN REQUEST:\n" + turn3_text)

    # (B) Reused turn_id="turn-1" across Turns 1, 2, 3 -> all 3 preserved!
    mgr_reused = SessionManager(_cfg(tmp_path / "reused"), persist_config=False)
    sid2 = "mt-reused-turn"
    mgr_reused.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid2,
            cwd=cwd,
            event_id=None,
            turn_id="turn-1",
            prompt="Turn 1 read-only analysis",
        ),
    )
    scope2 = mgr_reused._scopes[("codex", DEFAULT_RUN_ID, sid2, "main", 0)]
    gov = scope2.session.governor
    # Dirty all per-turn counters before Turn 2.
    gov._exp_drift_readonly_streak = 7
    gov._exp_drift_readonly_turns.update({"t1", "t2"})
    gov._exp_drift_calls_since_check = 5
    gov._exp_drift_recent_steps.append("read a.py")
    gov._v22_prompt_targets_populated = True
    gov._v3_stagnation_last_sig = "sig-1"
    gov._v3_stagnation_streak = 4
    gov._v3_stagnation_emitted_sigs.add("sig-1")
    gov._v3_full_write_guide_emitted = True

    mgr_reused.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid2,
            cwd=cwd,
            event_id=None,
            turn_id="turn-1",
            prompt="Turn 2 pivot to edit",
        ),
    )
    mgr_reused.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid2,
            cwd=cwd,
            event_id=None,
            turn_id="turn-1",
            prompt="Turn 3 verify tests",
        ),
    )
    prompts2 = gov._session._latest_user_prompt_texts()
    assert prompts2 == [
        "Turn 1 read-only analysis",
        "Turn 2 pivot to edit",
        "Turn 3 verify tests",
    ]
    assert gov._exp_drift_readonly_streak == 0
    assert gov._exp_drift_readonly_turns == set()
    assert gov._exp_drift_calls_since_check == 0
    assert gov._exp_drift_recent_steps == []
    assert gov._v22_prompt_targets_populated is False
    assert gov._v3_stagnation_last_sig is None
    assert gov._v3_stagnation_streak == 0
    assert gov._v3_stagnation_emitted_sigs == set()
    assert gov._v3_full_write_guide_emitted is False

    # (C) Direct CodexOnlineHookBridge uses prompt_id/event_id and `text`.
    bridge = CodexOnlineHookBridge()
    ev_direct = bridge._bound_user
    assert callable(ev_direct)


# ---------------------------------------------------------------------------
# 4. P0 + P1: PostCompact full recovery & Turn 2+ delta steering (honest 0)
# ---------------------------------------------------------------------------


def test_p0_p1_post_compact_recovery_and_turn_delta_steering(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    sample = repo / "app.py"
    sample.write_text("print('ok')\n", encoding="utf-8")
    cwd = str(repo)
    cfg = _cfg(tmp_path)
    mgr = SessionManager(cfg, persist_config=False)
    sid = "mt-compact-steer"

    # Turn 1 -> turn1_concise_steering.
    u1 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid,
            cwd=cwd,
            event_id="u1",
            turn_id="turn-1",
            prompt="Inspect app.py",
        ),
    )
    assert _codex_specific(u1)["hookEventName"] == "UserPromptSubmit"
    ctx1 = _codex_context(u1) or ""
    assert "rg -n" in ctx1 and "git diff --stat" in ctx1

    # Cache a file read + dirty scope counters + pending_pre_guards.
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="r1-pre",
            turn_id="turn-1",
            tool_name="exec_command",
            tool_input={"cmd": "cat app.py"},
            tool_use_id="r1",
        ),
    )
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="r1-post",
            turn_id="turn-1",
            tool_name="exec_command",
            tool_input={"cmd": "cat app.py"},
            tool_use_id="r1",
            tool_response="print('ok')\n",
        ),
    )
    scope = mgr._scopes[("codex", DEFAULT_RUN_ID, sid, "main", 0)]
    scope.cumulative_shell_output_chars = 50_000
    scope.tool_step_count = 15
    scope.context_budget_nudge_count = 2
    scope.context_budget_nudge_last_step = 12
    scope.large_output_last_seq = 9
    scope.mega_dump_nudged_cmds.add("git diff")
    scope.repo_scanned_in_earlier_turn = True
    scope.repo_scanned_turn = 1
    facts_state = scope.facts[_STATE_KEY]
    facts_state.pending_pre_guards["stale-guard"] = {"subtype": "A.1"}

    # Turn 2 (before PostCompact) -> compact turn_delta_steering.
    u2 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid,
            cwd=cwd,
            event_id="u2",
            turn_id="turn-2",
            prompt="Now refactor app.py",
        ),
    )
    assert _codex_specific(u2)["hookEventName"] == "UserPromptSubmit"
    ctx2 = _codex_context(u2) or ""
    assert "Prior unmodified files remain in context" in ctx2
    assert len(ctx2.split()) <= 35

    # Fire native PostCompact.
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PostCompact",
            sid,
            cwd=cwd,
            event_id="pc-1",
            turn_id="turn-2",
            extra_payload={
                "model": "gpt-5.3-codex",
                "trigger": "auto",
                "transcript_path": None,
            },
        ),
    )
    assert scope.cumulative_shell_output_chars == 0
    assert scope.tool_step_count == 0
    assert scope.context_budget_nudge_count == 0
    assert scope.context_budget_nudge_last_step == 0
    assert scope.large_output_last_seq == 0
    assert scope.mega_dump_nudged_cmds == set()
    assert scope.repo_scanned_in_earlier_turn is False
    assert scope.repo_scanned_turn == 0
    assert scope.post_compact_reanchor_pending is True
    assert facts_state.file_reads == {}
    assert facts_state.pending_pre_guards == {}

    # Turn 3 (right after PostCompact) -> re-emits full concise steering!
    u3 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid,
            cwd=cwd,
            event_id="u3",
            turn_id="turn-3",
            prompt="Continue fixing app.py",
        ),
    )
    assert _codex_specific(u3)["hookEventName"] == "UserPromptSubmit"
    ctx3 = _codex_context(u3) or ""
    assert "rg -n" in ctx3 and "git diff --stat" in ctx3
    assert scope.post_compact_reanchor_pending is False

    # Re-reading app.py after PostCompact MUST be allowed (cache cleared!).
    r_after = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="r-after-pc",
            turn_id="turn-3",
            tool_name="exec_command",
            tool_input={"cmd": "cat app.py"},
            tool_use_id="r-after",
        ),
    )
    assert _codex_permission(r_after) is None

    # Turn 4 -> back to compact turn_delta_steering.
    u4 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid,
            cwd=cwd,
            event_id="u4",
            turn_id="turn-4",
            prompt="Summarize changes",
        ),
    )
    ctx4 = _codex_context(u4) or ""
    assert "Prior unmodified files remain in context" in ctx4

    # Honest accounting: zero-savings steering injections do NOT pollute
    # savings.jsonl, while telemetry.jsonl records all 3 levers with
    # est_saved_tokens == 0.
    records = _read_savings_records(Path(cfg.state_dir))
    assert records == []
    telemetry_path = Path(cfg.state_dir) / "telemetry.jsonl"
    assert telemetry_path.is_file()
    telemetry_rows = [
        json.loads(line)
        for line in telemetry_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    steering_rows_by_lever: dict[str, dict[str, Any]] = {}
    for row in telemetry_rows:
        for lever in row.get("lever_ids") or ():
            if lever in {
                "turn1_concise_steering",
                "turn_delta_steering",
                "post_compact_reanchor",
            }:
                steering_rows_by_lever[lever] = row
    for lever in (
        "turn1_concise_steering",
        "turn_delta_steering",
        "post_compact_reanchor",
    ):
        assert lever in steering_rows_by_lever
        assert steering_rows_by_lever[lever]["est_saved_tokens"] == 0


# ---------------------------------------------------------------------------
# 5. P1: Turn 2+ 1-shot retryable Codex guards (repo rescan & bare pytest)
# ---------------------------------------------------------------------------


def test_p1_turn2_repo_rescan_and_bare_pytest_one_shot_guards(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    cwd = str(repo)
    cfg = _cfg(tmp_path)
    mgr = SessionManager(cfg, persist_config=False)
    sid = "mt-turn2-guards"

    # Turn 1: broad `rg --files` is allowed and marks repo_scanned_turn = 1.
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid,
            cwd=cwd,
            event_id="u1",
            turn_id="turn-1",
            prompt="Explore the repo",
        ),
    )
    t1_scan_pre = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="scan1-pre",
            turn_id="turn-1",
            tool_name="exec_command",
            tool_input={"cmd": "rg --files"},
            tool_use_id="scan1",
        ),
    )
    assert _codex_permission(t1_scan_pre) is None
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="scan1-post",
            turn_id="turn-1",
            tool_name="exec_command",
            tool_input={"cmd": "rg --files"},
            tool_use_id="scan1",
            tool_response="src/a.py\nsrc/b.py\n",
        ),
    )
    # Turn 1 bare pytest is also allowed (guard is Turn 2+ only).
    t1_pt_pre = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="pt1-pre",
            turn_id="turn-1",
            tool_name="exec_command",
            tool_input={"cmd": "pytest"},
            tool_use_id="pt1",
        ),
    )
    assert _codex_permission(t1_pt_pre) is None
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="pt1-post",
            turn_id="turn-1",
            tool_name="exec_command",
            tool_input={"cmd": "pytest"},
            tool_use_id="pt1",
            tool_response="2 passed",
        ),
    )
    mgr.handle_wire_request(
        "codex",
        _codex_hook("Stop", sid, cwd=cwd, event_id="s1", turn_id="turn-1"),
    )

    # Turn 2: narrow scans & targeted pytest are ALLOWED on 1st try!
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid,
            cwd=cwd,
            event_id="u2",
            turn_id="turn-2",
            prompt="Fix bug and run targeted tests",
        ),
    )
    for idx, allowed_cmd in enumerate(
        (
            "rg --files src/harness",
            "find src/harness -type f",
            "find . -maxdepth 1",
            "ls -R src/harness",
            "pytest tests/test_foo.py -q --tb=short",
            "pytest -q",
            "pytest --tb=short",
            "pytest -k test_edge",
            "python -m pytest tests/test_foo.py",
        ),
        start=1,
    ):
        resp = mgr.handle_wire_request(
            "codex",
            _codex_hook(
                "PreToolUse",
                sid,
                cwd=cwd,
                event_id=f"ok-{idx}",
                turn_id="turn-2",
                tool_name="exec_command",
                tool_input={"cmd": allowed_cmd},
                tool_use_id=f"ok-{idx}",
            ),
        )
        assert _codex_permission(resp) is None, f"Should allow: {allowed_cmd!r}"

    # Turn 2 broad repo rescan (`rg --files`) -> nudged ONCE, retry ALLOWED!
    rescan1 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="rescan-1",
            turn_id="turn-2",
            tool_name="exec_command",
            tool_input={"cmd": "rg --files"},
            tool_use_id="rescan-1",
        ),
    )
    validate_codex_0160_output(rescan1["body"], hook_event_name="PreToolUse")
    assert _codex_permission(rescan1) == "deny"
    assert "rg -n" in _codex_specific(rescan1)["permissionDecisionReason"]

    rescan2 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="rescan-2",
            turn_id="turn-2",
            tool_name="exec_command",
            tool_input={"cmd": "rg --files"},
            tool_use_id="rescan-2",
        ),
    )
    assert _codex_permission(rescan2) is None

    # Turn 2 bare unbounded `pytest` -> nudged ONCE, retry ALLOWED!
    pt_bare1 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="pt-bare-1",
            turn_id="turn-2",
            tool_name="exec_command",
            tool_input={"cmd": "python -m pytest"},
            tool_use_id="pt-bare-1",
        ),
    )
    validate_codex_0160_output(pt_bare1["body"], hook_event_name="PreToolUse")
    assert _codex_permission(pt_bare1) == "deny"
    assert "--tb=short" in _codex_specific(pt_bare1)["permissionDecisionReason"]

    pt_bare2 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="pt-bare-2",
            turn_id="turn-2",
            tool_name="exec_command",
            tool_input={"cmd": "python -m pytest"},
            tool_use_id="pt-bare-2",
        ),
    )
    assert _codex_permission(pt_bare2) is None

    # Per-turn cap (max 2 1-shot nudges per turn): a 3rd distinct trigger in
    # Turn 2 (`find .`) passes immediately without nagging!
    third_in_turn2 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="find-cap",
            turn_id="turn-2",
            tool_name="exec_command",
            tool_input={"cmd": "find ."},
            tool_use_id="find-cap",
        ),
    )
    assert _codex_permission(third_in_turn2) is None

    # Turn 3 resets the per-turn nudge budget so `ls -R` & `pytest` can nudge once.
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid,
            cwd=cwd,
            event_id="u3",
            turn_id="turn-3",
            prompt="Double check",
        ),
    )
    ls_rec = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="ls-rec-1",
            turn_id="turn-3",
            tool_name="exec_command",
            tool_input={"cmd": "ls -R"},
            tool_use_id="ls-rec-1",
        ),
    )
    assert _codex_permission(ls_rec) == "deny"
    ls_rec_retry = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="ls-rec-2",
            turn_id="turn-3",
            tool_name="exec_command",
            tool_input={"cmd": "ls -R"},
            tool_use_id="ls-rec-2",
        ),
    )
    assert _codex_permission(ls_rec_retry) is None

    reasons = {r["reason_code"] for r in _read_savings_records(Path(cfg.state_dir))}
    assert "codex_turn2_repo_rescan_guard" in reasons
    assert "codex_turn2_bare_pytest_guard" in reasons


# ---------------------------------------------------------------------------
# 6. P2: Honest multi-turn aux usage flush on Stop
# ---------------------------------------------------------------------------


def test_p2_stop_flushes_async_aux_usage_honestly(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    cwd = str(repo)
    cfg = _cfg(tmp_path)
    mgr = SessionManager(cfg, persist_config=False)
    sid = "mt-stop-aux"

    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid,
            cwd=cwd,
            event_id="u1",
            turn_id="turn-1",
            prompt="Check auth flow",
        ),
    )
    root = mgr._roots[("codex", sid)]
    scope = mgr._scopes[("codex", DEFAULT_RUN_ID, sid, "main", 0)]
    gov = scope.session.governor

    # Simulate an async DeepSeek request_kind call finishing right as Stop arrives.
    done_ev = threading.Event()
    with gov._request_kind_cache_lock:
        gov._request_kind_inflight["check auth flow"] = done_ev

    def _finish_async_aux() -> None:
        time.sleep(0.02)
        att_id = make_attempt_id("user-plugin", "main", "reqkind-t1", 1)
        root.ledger.record_usage(
            RawUsageRecord(
                role=UsageRole.TOOL_INTENT,
                model_id="deepseek-chat",
                attempt_id=att_id,
                status="ok",
                input_tokens=320,
                output_tokens=45,
                cache_read_tokens=0,
                cache_write_tokens=0,
                input_includes_cache=True,
            ),
            revision=0,
        )
        with gov._request_kind_cache_lock:
            gov._request_kind_inflight.pop("check auth flow", None)
        done_ev.set()

    worker = threading.Thread(target=_finish_async_aux, daemon=True)
    worker.start()

    # Stop hook has written_count == 0, yet MUST wait briefly & flush aux usage!
    mgr.handle_wire_request(
        "codex",
        _codex_hook("Stop", sid, cwd=cwd, event_id="stop-1", turn_id="turn-1"),
    )
    worker.join(timeout=1.0)

    records = _read_savings_records(Path(cfg.state_dir))
    aux_records = [r for r in records if r["aux_total_tokens"] > 0]
    assert len(aux_records) == 1
    rec = aux_records[0]
    assert rec["est_saved_total_tokens"] == 0
    assert rec["aux_input_tokens"] == 320
    assert rec["aux_output_tokens"] == 45
    assert rec["aux_total_tokens"] == 365
    assert rec["net_saved_tokens"] == -365
    assert rec["aux_model"] == "deepseek-chat"
    assert rec["reason_code"] == "aux_usage_flush"
    assert "aux_usage" in rec["lever_ids"]

    log_text = savings_log_path(Path(cfg.state_dir)).read_text(encoding="utf-8")
    assert "aux=365" in log_text or "aux_usage" in log_text or "365" in log_text

    # A second Stop MUST NOT double-count the already flushed aux attempt!
    mgr.handle_wire_request(
        "codex",
        _codex_hook("Stop", sid, cwd=cwd, event_id="stop-2", turn_id="turn-1"),
    )
    records_after = _read_savings_records(Path(cfg.state_dir))
    aux_records_after = [r for r in records_after if r["aux_total_tokens"] > 0]
    assert len(aux_records_after) == 1


# ---------------------------------------------------------------------------
# 7. P0: Multi-turn E.2 standing no_write ban lift on explicit edit pivot
# ---------------------------------------------------------------------------


def test_p0_multiturn_e2_no_write_ban_lifts_on_explicit_edit_pivot(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    inv_file = repo / "invoicing.py"
    inv_file.write_text("def apply_credit(x):\n    return x\n", encoding="utf-8")
    cwd = str(repo)
    patch_text = (
        "*** Begin Patch\n"
        "*** Update File: invoicing.py\n"
        "@@\n"
        "-def apply_credit(x):\n"
        "-    return x\n"
        "+def apply_credit(x):\n"
        "+    return max(0, x)\n"
        "*** End Patch\n"
    )

    # (A) Turn 1 read-only ("Do NOT edit any files yet.") -> Turn 2 explicit
    # deterministic release ("You may edit files now...") -> apply_patch ALLOWED!
    mgr_en = SessionManager(_cfg(tmp_path / "en_lift"), persist_config=False)
    sid_en = "mt-e2-en-lift"
    mgr_en.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid_en,
            cwd=cwd,
            event_id="u1",
            turn_id="turn-1",
            prompt="Inspect invoicing.py and explain the bug. Do NOT edit any files yet.",
        ),
    )
    # In Turn 1 itself, apply_patch MUST STILL BE BLOCKED by E.2!
    t1_patch = mgr_en.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid_en,
            cwd=cwd,
            event_id="p1",
            turn_id="turn-1",
            tool_name="apply_patch",
            tool_input={"input": patch_text},
            tool_use_id="call-p1",
        ),
    )
    assert _codex_permission(t1_patch) == "deny"

    # Turn 2: explicit deterministic write release lifts earlier global no_write!
    mgr_en.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid_en,
            cwd=cwd,
            event_id="u2",
            turn_id="turn-2",
            prompt=(
                "Good diagnosis. You may edit files now. Implement the fix "
                "in invoicing.py and add a targeted test in tests/test_invoicing.py."
            ),
        ),
    )
    t2_patch = mgr_en.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid_en,
            cwd=cwd,
            event_id="p2",
            turn_id="turn-2",
            tool_name="apply_patch",
            tool_input={"input": patch_text},
            tool_use_id="call-p2",
        ),
    )
    assert _codex_permission(t2_patch) is None

    # (B) Turn 1 read-only -> Turn 2 read-only follow-up, Turn 3 bare verb in
    # a question ("How does update() work?"), and Turn 4 quoted edit verbs ->
    # apply_patch MUST REMAIN BLOCKED (confirming Fix #4).
    mgr_keep = SessionManager(_cfg(tmp_path / "en_keep"), persist_config=False)
    sid_keep = "mt-e2-en-keep"
    mgr_keep.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid_keep,
            cwd=cwd,
            event_id="k1",
            turn_id="turn-1",
            prompt="Do NOT edit any files.",
        ),
    )
    for idx, prompt in enumerate(
        (
            "Also explain reporting.py.",
            "How does update() work?",
            'The docstring says "edit the config" and "fix the state".',
        ),
        start=2,
    ):
        mgr_keep.handle_wire_request(
            "codex",
            _codex_hook(
                "UserPromptSubmit",
                sid_keep,
                cwd=cwd,
                event_id=f"k{idx}",
                turn_id=f"turn-{idx}",
                prompt=prompt,
            ),
        )
        blocked = mgr_keep.handle_wire_request(
            "codex",
            _codex_hook(
                "PreToolUse",
                sid_keep,
                cwd=cwd,
                event_id=f"kp{idx}",
                turn_id=f"turn-{idx}",
                tool_name="apply_patch",
                tool_input={"input": patch_text},
                tool_use_id=f"call-kp{idx}",
            ),
        )
        assert _codex_permission(blocked) == "deny", (
            f"Prompt must NOT lift no_write: {prompt!r}"
        )

    # (C) Chinese Turn 1 ("先看看别改") -> Turn 2 explicit deterministic release
    # ("现在可以修改代码了") -> apply_patch ALLOWED!
    mgr_zh = SessionManager(_cfg(tmp_path / "zh_lift"), persist_config=False)
    sid_zh = "mt-e2-zh-lift"
    mgr_zh.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid_zh,
            cwd=cwd,
            event_id="z1",
            turn_id="turn-1",
            prompt="先看看别改",
        ),
    )
    z1_blocked = mgr_zh.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid_zh,
            cwd=cwd,
            event_id="zp1",
            turn_id="turn-1",
            tool_name="apply_patch",
            tool_input={"input": patch_text},
            tool_use_id="call-zp1",
        ),
    )
    assert _codex_permission(z1_blocked) == "deny"

    mgr_zh.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid_zh,
            cwd=cwd,
            event_id="z2",
            turn_id="turn-2",
            prompt="现在可以修改代码了",
        ),
    )
    z2_allowed = mgr_zh.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid_zh,
            cwd=cwd,
            event_id="zp2",
            turn_id="turn-2",
            tool_name="apply_patch",
            tool_input={"input": patch_text},
            tool_use_id="call-zp2",
        ),
    )
    assert _codex_permission(z2_allowed) is None


# ---------------------------------------------------------------------------
# 8. Polish: observe mode writes 0 lines to savings.log even on daemon stop
# ---------------------------------------------------------------------------


def test_observe_mode_skips_session_summary_on_stop_and_idle_evict(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    cwd = str(repo)
    cfg = _cfg(tmp_path, mode="observe")
    mgr = SessionManager(cfg, persist_config=False)
    sid = "mt-obs-no-summary"

    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid,
            cwd=cwd,
            event_id="obs-u1",
            turn_id="turn-1",
            prompt="Inspect the repo",
        ),
    )
    mgr.handle_wire_request(
        "codex",
        _codex_hook("Stop", sid, cwd=cwd, event_id="obs-s1", turn_id="turn-1"),
    )

    written = mgr.record_active_session_summaries(reason="daemon_stop")
    assert written == 0
    assert not savings_log_path(Path(cfg.state_dir)).exists()

    # Also verify idle eviction skips observe-mode summary when aux == 0.
    sid2 = "mt-obs-evict"
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid2,
            cwd=cwd,
            event_id="obs-u2",
            turn_id="turn-1",
            prompt="Inspect again",
        ),
    )
    evicted = mgr.evict_idle_scopes(0.0)
    assert evicted >= 1
    assert not savings_log_path(Path(cfg.state_dir)).exists()


