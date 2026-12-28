"""Unit and regression tests for non-destructive Codex token-savings upgrades.

Verifies:
1. ``observe`` mode never writes suppressed proposals to ``savings.log`` /
   ``savings.jsonl`` (0 lines).
2. Active policy overrides promote ``F.1``, ``F.2``, and ``F.4`` out of
   ``observe_only`` while enabling verified non-destructive flags
   (``enable_stagnation_breaker``, ``enable_f2_chunk_merge_guide``) and keeping
   ``A.1`` / ``B.1`` as ``block_pre``.
3. Compound ``sed`` / ``cat`` read tracking blocks unmodified duplicate re-reads
   (``A.1``), preserves partial non-overlapping slice reads, rejects mutating
   compound commands, and allows re-reads immediately after ``apply_patch``.
4. Removed mislabeled ``B.1`` empty-stdout ``rc=139`` crash-retry bypass does
   NOT fire on repeated ``pytest -q`` runs, while preserved Codex mega-dump
   (#1) and Turn-1 steering (#2) guards remain active.
5. 1-shot Codex mega-dump guard nudges ONCE on unbounded ``git diff`` and
   ``>= 3`` chained full-file dumps, records honest ``est_saved_tokens``, and
   ALWAYS allows a 2nd attempt (escape hatch) as well as scoped ``git diff
   --stat`` / ``git diff -- foo.py`` / ``| head``.
6. Upgraded Turn-1 ``turn1_concise_steering`` and mid-session
   ``context_budget_nudge`` fire at threshold, respect cooldown, and emit valid
   Codex 0.160.0 hook wire payloads.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.engine.agent_adapters.codex import validate_codex_0160_output
from src.engine.detection.redundancy.online_policy import InterventionAction
from src.harness.receipt_store import Receipt
from src.harness.user_plugin.config import PluginConfig
from src.harness.user_plugin.facts import (
    _is_facts_readonly_shell,
)
from src.harness.user_plugin.policy import resolve_policy
from src.harness.user_plugin.savings import (
    savings_jsonl_path,
    savings_log_path,
    summarize_savings,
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
    event_id: str,
    turn_id: str = "turn-1",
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
    if extra_payload:
        payload.update(extra_payload)
    return {
        "session_id": session_id,
        "hook_event_name": hook_event_name,
        "event_id": event_id,
        "payload": payload,
    }


def _codex_specific(response: dict[str, Any]) -> dict[str, Any]:
    body = response.get("body") or {}
    specific = body.get("hookSpecificOutput")
    return dict(specific) if isinstance(specific, dict) else {}


def _codex_permission(response: dict[str, Any]) -> str | None:
    return _codex_specific(response).get("permissionDecision")


def _codex_context(response: dict[str, Any]) -> str | None:
    return _codex_specific(response).get("additionalContext")


# ---------------------------------------------------------------------------
# 1. Observe mode writes 0 lines to savings.log / savings.jsonl
# ---------------------------------------------------------------------------


def test_observe_mode_never_writes_to_savings_log(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "app.py"
    target.write_text("x = 1\n" * 50, encoding="utf-8")

    cfg = _cfg(tmp_path, mode="observe")
    mgr = SessionManager(cfg, environ={})
    sid = "codex-obs-1"
    cwd = str(repo)

    # UserPromptSubmit + PreToolUse + PostToolUse (huge output) + proposed reminder.
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid,
            cwd=cwd,
            event_id="obs-u1",
            prompt="Fix bug in app.py",
        ),
    )

    scope = mgr._scopes[("codex", DEFAULT_RUN_ID, sid, "main", 0)]

    def _propose(_bound: Any, _data: Any) -> Receipt:
        return Receipt(
            seq=0,
            body={
                "hookSpecificOutput": {
                    "hookEventName": "PostToolUse",
                    "additionalContext": "suppressed proposal",
                }
            },
            delivery_ids=("d-obs-1",),
            written_delivery_ids=("d-obs-1",),
            delivery_texts={"d-obs-1": "suppressed proposal"},
        )

    scope.adapter.handle_bound = _propose  # type: ignore[method-assign]

    resp = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="obs-p1",
            tool_name="exec_command",
            tool_input={"cmd": "cat app.py"},
            tool_use_id="c1",
            tool_response="x" * 35_000,
        ),
    )
    assert resp["body"] == {}
    assert resp["delivery_ids"] == []

    # Suppressed observe-mode proposals must NEVER pollute savings logs.
    assert not savings_log_path(cfg.state_dir).exists()
    assert not savings_jsonl_path(cfg.state_dir).exists()
    summary = summarize_savings(cfg.state_dir)
    assert summary["interventions"] == 0
    assert summary["blocks"] == 0


# ---------------------------------------------------------------------------
# 2. Policy overrides promote F.1/F.2/F.4 & enable safe V30-parity flags
# ---------------------------------------------------------------------------


def test_active_policy_promotes_f1_f2_f4_and_safe_flags(tmp_path: Path) -> None:
    # Explicit V29 preset receives active-mode overrides; default V30 locks
    # A.1=OBSERVE_ONLY and its own subtype action table.
    active_res = resolve_policy(
        _cfg(tmp_path, mode="active", preset="w1_mature_v29"), environ={}
    )
    policy = active_res.policy_config

    assert policy.subtype_actions["A.1"] == InterventionAction.BLOCK_PRE
    assert policy.subtype_actions["B.1"] == InterventionAction.BLOCK_PRE
    assert policy.subtype_actions["F.1"] == InterventionAction.REMIND_POST
    assert policy.subtype_actions["F.2"] == InterventionAction.REMIND_POST
    assert policy.subtype_actions["F.4"] == InterventionAction.REMIND_POST
    assert policy.enable_stagnation_breaker is True
    assert policy.stagnation_repeat_threshold == 3
    assert policy.enable_f2_chunk_merge_guide is True
    assert policy.f4_guidance_mode == "v3_anchored"
    assert policy.f4_session_cap >= 2

    # Observe mode does not apply active overrides.
    obs_res = resolve_policy(
        _cfg(tmp_path / "obs", mode="observe", preset="w1_mature_v29"),
        environ={},
    )
    assert obs_res.policy_config.subtype_actions["F.1"] == (
        InterventionAction.OBSERVE_ONLY
    )
    assert obs_res.policy_config.subtype_actions["F.2"] == (
        InterventionAction.OBSERVE_ONLY
    )


# ---------------------------------------------------------------------------
# 3. Compound sed/cat read tracking + slice accuracy + apply_patch invalidation
# ---------------------------------------------------------------------------


def test_compound_shell_read_blocks_duplicate_preserves_slices_and_edit_invalidates(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    a_py = repo / "a.py"
    b_py = repo / "b.py"
    big_py = repo / "big.py"
    a_py.write_text("\n".join(f"a_line_{i}" for i in range(1, 61)) + "\n", encoding="utf-8")
    b_py.write_text("\n".join(f"b_line_{i}" for i in range(1, 61)) + "\n", encoding="utf-8")
    big_py.write_text("\n".join(f"big_line_{i}" for i in range(1, 301)) + "\n", encoding="utf-8")

    # Mutating compound command is NEVER treated as read-only.
    assert not _is_facts_readonly_shell(
        "exec_command",
        {"cmd": "sed -n '1,60p' a.py && rm -f tmp.txt"},
    )
    assert _is_facts_readonly_shell(
        "exec_command",
        {"cmd": "/bin/zsh -lc \"sed -n '1,260p' a.py && sed -n '1,280p' b.py\""},
    )

    mgr = SessionManager(_cfg(tmp_path, preset="w1_mature_v29"), environ={})
    sid = "codex-compound-1"
    cwd = str(repo)

    # 1) Compound read of a.py and b.py (2 files -> not blocked by mega-dump guard).
    compound_cmd = "sed -n '1,260p' a.py && sed -n '1,280p' b.py"
    pre1 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="cr-pre-1",
            tool_name="exec_command",
            tool_input={"cmd": compound_cmd},
            tool_use_id="cr-1",
        ),
    )
    assert _codex_permission(pre1) != "deny"
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="cr-post-1",
            tool_name="exec_command",
            tool_input={"cmd": compound_cmd},
            tool_use_id="cr-1",
            tool_response=a_py.read_text() + b_py.read_text(),
        ),
    )

    # 2) Re-reading unmodified a.py via single sed OR cat OR read_file -> A.1 BLOCK_PRE!
    pre_dup_sed = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="cr-pre-dup-sed",
            tool_name="exec_command",
            tool_input={"cmd": "sed -n '1,60p' a.py"},
            tool_use_id="cr-2",
        ),
    )
    assert _codex_permission(pre_dup_sed) == "deny"
    validate_codex_0160_output(pre_dup_sed["body"], hook_event_name="PreToolUse")

    pre_dup_cat = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="cr-pre-dup-cat",
            tool_name="exec_command",
            tool_input={"cmd": "cat b.py"},
            tool_use_id="cr-3",
        ),
    )
    assert _codex_permission(pre_dup_cat) == "deny"
    validate_codex_0160_output(pre_dup_cat["body"], hook_event_name="PreToolUse")

    pre_dup_read_file = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="cr-pre-dup-rf",
            tool_name="read_file",
            tool_input={"path": str(a_py)},
            tool_use_id="cr-4",
        ),
    )
    assert _codex_permission(pre_dup_read_file) == "deny"

    # 3) Partial slice read on big.py (1-100 then 101-200) is NEVER falsely blocked!
    pre_slice1 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="cr-pre-s1",
            tool_name="exec_command",
            tool_input={"cmd": "sed -n '1,100p' big.py"},
            tool_use_id="cr-5",
        ),
    )
    assert _codex_permission(pre_slice1) != "deny"
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="cr-post-s1",
            tool_name="exec_command",
            tool_input={"cmd": "sed -n '1,100p' big.py"},
            tool_use_id="cr-5",
            tool_response="\n".join(f"big_line_{i}" for i in range(1, 101)),
        ),
    )

    pre_slice2 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="cr-pre-s2",
            tool_name="exec_command",
            tool_input={"cmd": "sed -n '101,200p' big.py"},
            tool_use_id="cr-6",
        ),
    )
    assert _codex_permission(pre_slice2) != "deny"
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="cr-post-s2",
            tool_name="exec_command",
            tool_input={"cmd": "sed -n '101,200p' big.py"},
            tool_use_id="cr-6",
            tool_response="\n".join(f"big_line_{i}" for i in range(101, 201)),
        ),
    )

    # Re-reading covered sub-range 50-150 of big.py IS blocked.
    pre_slice_dup = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="cr-pre-sdup",
            tool_name="exec_command",
            tool_input={"cmd": "sed -n '50,150p' big.py"},
            tool_use_id="cr-7",
        ),
    )
    assert _codex_permission(pre_slice_dup) == "deny"

    # 4) apply_patch on a.py invalidates ONLY a.py (allows a.py, still blocks b.py).
    patch_text = (
        "*** Begin Patch\n"
        "*** Update File: a.py\n"
        "@@\n"
        "-a_line_1\n"
        "+a_line_1_edited\n"
        "*** End Patch\n"
    )
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="cr-patch-pre",
            tool_name="apply_patch",
            tool_input={"patch": patch_text},
            tool_use_id="cr-8",
        ),
    )
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="cr-patch-post",
            tool_name="apply_patch",
            tool_input={"patch": patch_text},
            tool_use_id="cr-8",
            tool_response="Success",
        ),
    )

    pre_after_edit_a = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="cr-post-edit-a",
            tool_name="exec_command",
            tool_input={"cmd": "cat a.py"},
            tool_use_id="cr-9",
        ),
    )
    assert _codex_permission(pre_after_edit_a) != "deny"

    pre_still_cached_b = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="cr-still-b",
            tool_name="exec_command",
            tool_input={"cmd": "cat b.py"},
            tool_use_id="cr-10",
        ),
    )
    assert _codex_permission(pre_still_cached_b) == "deny"


def test_cat_multi_file_marks_all_files_read(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "f1.py").write_text("one = 1\n", encoding="utf-8")
    (repo / "f2.py").write_text("two = 2\n", encoding="utf-8")

    mgr = SessionManager(_cfg(tmp_path, preset="w1_mature_v29"), environ={})
    sid = "codex-cat-multi"
    cwd = str(repo)

    pre1 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="cm-1",
            tool_name="exec_command",
            tool_input={"cmd": "cat f1.py f2.py"},
            tool_use_id="cm-c1",
        ),
    )
    assert _codex_permission(pre1) != "deny"
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="cm-2",
            tool_name="exec_command",
            tool_input={"cmd": "cat f1.py f2.py"},
            tool_use_id="cm-c1",
            tool_response="one = 1\ntwo = 2\n",
        ),
    )

    pre_dup = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="cm-3",
            tool_name="exec_command",
            tool_input={"cmd": "cat f2.py"},
            tool_use_id="cm-c2",
        ),
    )
    assert _codex_permission(pre_dup) == "deny"


# ---------------------------------------------------------------------------
# 4. Removed mislabeled B.1 crash-retry bypass does NOT fire (#3) while
#    preserved #1/#2 Codex guards still work cleanly
# ---------------------------------------------------------------------------


def test_empty_stdout_rc139_crash_retry_breaker_and_pivots(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "test_mod.py").write_text("def test_ok(): pass\n", encoding="utf-8")

    cfg = _cfg(tmp_path)
    mgr = SessionManager(cfg, environ={})
    sid = "codex-rc139"
    cwd = str(repo)

    # Preserved #2: Turn-1 concise steering still fires cleanly.
    u1 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid,
            cwd=cwd,
            event_id="rc-u1",
            prompt="Debug test_mod.py crash",
        ),
    )
    u1_ctx = _codex_context(u1) or ""
    assert "rg -n" in u1_ctx
    assert "git diff --stat" in u1_ctx

    # Attempt 1: allowed, exits rc=139 with empty stdout/stderr.
    p1 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="rc-pre-1",
            tool_name="exec_command",
            tool_input={"cmd": "pytest -q"},
            tool_use_id="rc-1",
        ),
    )
    assert _codex_permission(p1) != "deny"
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="rc-post-1",
            tool_name="exec_command",
            tool_input={"cmd": "pytest -q"},
            tool_use_id="rc-1",
            tool_response={"exit_code": 139, "stdout": "", "stderr": ""},
        ),
    )

    # Attempt 2: allowed, exits rc=139 again.
    p2 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="rc-pre-2",
            tool_name="exec_command",
            tool_input={"cmd": "pytest -q"},
            tool_use_id="rc-2",
        ),
    )
    assert _codex_permission(p2) != "deny"
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="rc-post-2",
            tool_name="exec_command",
            tool_input={"cmd": "pytest -q"},
            tool_use_id="rc-2",
            tool_response={"exit_code": 139, "stdout": "", "stderr": ""},
        ),
    )

    # Attempt 3: removed mislabeled B.1 blind_crash_retry bypass MUST NOT fire!
    p3 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="rc-pre-3",
            tool_name="exec_command",
            tool_input={"cmd": "pytest -q"},
            tool_use_id="rc-3",
        ),
    )
    assert _codex_permission(p3) != "deny"
    reason = _codex_specific(p3).get("permissionDecisionReason", "")
    assert "B.1" not in reason
    assert "blind_crash_retry" not in reason

    # Pivot A (flag change) and Pivot B (edit + re-run) remain allowed.
    p_pivot = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="rc-pre-pivot",
            tool_name="exec_command",
            tool_input={"cmd": "pytest -q -p no:capture"},
            tool_use_id="rc-4",
        ),
    )
    assert _codex_permission(p_pivot) != "deny"

    patch_text = (
        "*** Begin Patch\n"
        "*** Update File: test_mod.py\n"
        "@@\n"
        "-def test_ok(): pass\n"
        "+def test_ok(): assert True\n"
        "*** End Patch\n"
    )
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="rc-edit-pre",
            tool_name="apply_patch",
            tool_input={"patch": patch_text},
            tool_use_id="rc-5",
        ),
    )
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PostToolUse",
            sid,
            cwd=cwd,
            event_id="rc-edit-post",
            tool_name="apply_patch",
            tool_input={"patch": patch_text},
            tool_use_id="rc-5",
            tool_response="Success",
        ),
    )

    p_after_edit = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="rc-pre-after-edit",
            tool_name="exec_command",
            tool_input={"cmd": "pytest -q"},
            tool_use_id="rc-6",
        ),
    )
    assert _codex_permission(p_after_edit) != "deny"

    # Preserved #1: 1-shot unbounded git diff mega-dump guard still fires once
    # and allows the immediate retry escape hatch.
    gd1 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="rc-gd-1",
            tool_name="exec_command",
            tool_input={"cmd": "git diff"},
            tool_use_id="rc-7",
        ),
    )
    assert _codex_permission(gd1) == "deny"
    assert "git diff --stat" in _codex_specific(gd1)["permissionDecisionReason"]
    validate_codex_0160_output(gd1["body"], hook_event_name="PreToolUse")

    gd2 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="rc-gd-2",
            tool_name="exec_command",
            tool_input={"cmd": "git diff"},
            tool_use_id="rc-8",
        ),
    )
    assert _codex_permission(gd2) != "deny"

    jsonl_lines = (
        savings_jsonl_path(cfg.state_dir).read_text(encoding="utf-8").splitlines()
    )
    reasons = {json.loads(line).get("reason_code") for line in jsonl_lines}
    assert "blind_crash_retry" not in reasons
    assert "codex_unbounded_git_diff_guard" in reasons


# ---------------------------------------------------------------------------
# 5. 1-shot Codex mega-dump guard + escape hatch + scoped git diff allow
# ---------------------------------------------------------------------------


def test_codex_mega_dump_guard_one_shot_and_escape_hatch(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    for name in ("a.py", "b.py", "c.py"):
        (repo / name).write_text(f"{name} = 1\n" * 120, encoding="utf-8")

    cfg = _cfg(tmp_path)
    mgr = SessionManager(cfg, environ={})
    sid = "codex-mega-1"
    cwd = str(repo)

    # Scoped git diff variants are ALWAYS allowed on 1st attempt.
    for idx, cmd in enumerate(
        (
            "git diff --stat",
            "git diff --name-only",
            "git diff -- a.py",
            "git diff -U0",
            "git diff -U1",
            "git diff | head -n 80",
            "git diff | tail -n 40",
            "git diff | sed -n '1,60p'",
        ),
        start=1,
    ):
        resp = mgr.handle_wire_request(
            "codex",
            _codex_hook(
                "PreToolUse",
                sid,
                cwd=cwd,
                event_id=f"gd-ok-{idx}",
                tool_name="exec_command",
                tool_input={"cmd": cmd},
                tool_use_id=f"gd-ok-c{idx}",
            ),
        )
        assert _codex_permission(resp) != "deny", cmd

    # Unbounded `git diff`: nudged ONCE, 2nd attempt ALWAYS allowed (escape hatch).
    gd1 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="gd-unbounded-1",
            tool_name="exec_command",
            tool_input={"cmd": "git diff"},
            tool_use_id="gd-u1",
        ),
    )
    assert _codex_permission(gd1) == "deny"
    assert "git diff --stat" in _codex_specific(gd1)["permissionDecisionReason"]
    validate_codex_0160_output(gd1["body"], hook_event_name="PreToolUse")

    gd2 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="gd-unbounded-2",
            tool_name="exec_command",
            tool_input={"cmd": "git diff"},
            tool_use_id="gd-u2",
        ),
    )
    assert _codex_permission(gd2) != "deny"

    # 3+ chained full-file dumps: nudged ONCE, 2nd attempt ALWAYS allowed.
    chained = (
        "sed -n '1,260p' a.py && sed -n '1,280p' b.py && sed -n '1,240p' c.py"
    )
    ch1 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="ch-1",
            tool_name="exec_command",
            tool_input={"cmd": chained},
            tool_use_id="ch-c1",
        ),
    )
    assert _codex_permission(ch1) == "deny"
    assert "rg -n" in _codex_specific(ch1)["permissionDecisionReason"]
    validate_codex_0160_output(ch1["body"], hook_event_name="PreToolUse")

    ch2 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="ch-2",
            tool_name="exec_command",
            tool_input={"cmd": chained},
            tool_use_id="ch-c2",
        ),
    )
    assert _codex_permission(ch2) != "deny"

    # Honest est_saved_tokens recorded in savings.log / savings.jsonl.
    summary = summarize_savings(cfg.state_dir)
    assert summary["blocks"] >= 2
    assert summary["est_saved_tokens"] > 0
    jsonl_lines = savings_jsonl_path(cfg.state_dir).read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in jsonl_lines]
    reasons = {r.get("reason_code") for r in records}
    assert "codex_unbounded_git_diff_guard" in reasons
    assert "codex_chained_file_dump_guard" in reasons


# ---------------------------------------------------------------------------
# 6. Turn-1 steering + mid-session context_budget_nudge with cooldown
# ---------------------------------------------------------------------------


def test_turn1_steering_and_context_budget_nudge_cooldown(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    mgr = SessionManager(_cfg(tmp_path), environ={})
    sid = "codex-budget-1"
    cwd = str(repo)

    # Turn-1 concise steering carries actionable early-context discipline.
    u1 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit",
            sid,
            cwd=cwd,
            event_id="u1",
            prompt="Implement feature X",
        ),
    )
    ctx = _codex_context(u1) or ""
    assert "rg -n" in ctx
    assert "git diff --stat" in ctx
    assert "sed -n" in ctx
    assert "pytest" in ctx

    # 3 shell PostToolUse calls of 10,000 chars each (<= 12,000 individually,
    # cumulative = 30,000 > 28,000) -> context_budget_nudge fires on step 3.
    nudges_fired: list[int] = []
    for step in range(1, 13):
        cmd = f"git log -n {step}"
        mgr.handle_wire_request(
            "codex",
            _codex_hook(
                "PreToolUse",
                sid,
                cwd=cwd,
                event_id=f"cb-pre-{step}",
                tool_name="exec_command",
                tool_input={"cmd": cmd},
                tool_use_id=f"cb-{step}",
            ),
        )
        post = mgr.handle_wire_request(
            "codex",
            _codex_hook(
                "PostToolUse",
                sid,
                cwd=cwd,
                event_id=f"cb-post-{step}",
                tool_name="exec_command",
                tool_input={"cmd": cmd},
                tool_use_id=f"cb-{step}",
                tool_response="z" * 10_000,
            ),
        )
        text = _codex_context(post) or ""
        if "Context budget checkpoint" in text:
            validate_codex_0160_output(post["body"], hook_event_name="PostToolUse")
            nudges_fired.append(step)

    # First fires at step 3 (cumulative 30,000 > 28,000), cooldown of 8 steps ->
    # next fires at step 11 (3 + 8 == 11), never in steps 4..10!
    assert nudges_fired == [3, 11]


def test_turn2_delta_steering_lists_unmodified_and_externally_changed_files(
    tmp_path: Path,
) -> None:
    import os

    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    alpha = repo / "pkg" / "alpha.py"
    beta = repo / "pkg" / "beta.py"
    alpha.write_text("a = 1\n" * 10, encoding="utf-8")
    beta.write_text("b = 2\n" * 10, encoding="utf-8")

    mgr = SessionManager(_cfg(tmp_path), environ={})
    sid = "codex-ctx-files-1"
    cwd = str(repo)

    # Turn 1: read both files via compact sed slices, then end turn cleanly.
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit", sid, cwd=cwd, event_id="u1", turn_id="t1",
            prompt="Inspect pkg/alpha.py and pkg/beta.py",
        ),
    )
    cmd = "sed -n '1,100p' pkg/alpha.py && sed -n '1,100p' pkg/beta.py"
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse", sid, cwd=cwd, event_id="r-pre", turn_id="t1",
            tool_name="exec_command", tool_input={"cmd": cmd}, tool_use_id="r1",
        ),
    )
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PostToolUse", sid, cwd=cwd, event_id="r-post", turn_id="t1",
            tool_name="exec_command", tool_input={"cmd": cmd}, tool_use_id="r1",
            tool_response="a = 1\nb = 2\n",
        ),
    )
    mgr.handle_wire_request(
        "codex",
        _codex_hook("Stop", sid, cwd=cwd, event_id="stop1", turn_id="t1"),
    )

    # Simulate an external IDE edit to pkg/beta.py between Turn 1 and Turn 2.
    beta.write_text("b = 2\nc = 3\n", encoding="utf-8")
    st = beta.stat()
    os.utime(beta, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))

    # Turn 2 delta steering lists pkg/alpha.py as unmodified and pkg/beta.py as changed externally.
    u2 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit", sid, cwd=cwd, event_id="u2", turn_id="t2",
            prompt="Update pkg/beta.py and pkg/alpha.py",
        ),
    )
    ctx2 = _codex_context(u2) or ""
    assert "Prior unmodified files remain in context" in ctx2
    assert "python -m pytest" in ctx2
    assert "Unmodified: pkg/alpha.py." in ctx2
    assert "Changed: pkg/beta.py." in ctx2
    assert len(ctx2.split()) <= 35

    # PostCompact clears tracked context files so Turn 3 re-anchors cleanly.
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PostCompact",
            sid,
            cwd=cwd,
            event_id="pc1",
            turn_id="t2",
            extra_payload={
                "model": "gpt-5.3-codex",
                "trigger": "auto",
                "transcript_path": None,
            },
        ),
    )
    u3 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit", sid, cwd=cwd, event_id="u3", turn_id="t3",
            prompt="Continue work",
        ),
    )
    ctx3 = _codex_context(u3) or ""
    assert "Unmodified:" not in ctx3
    assert "python -m pytest" in ctx3


def test_codex_chained_file_dump_guard_skips_tiny_existing_files(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    for name in ("tiny1.py", "tiny2.py", "tiny3.py"):
        (repo / name).write_text(f"{name} = 1\n" * 5, encoding="utf-8")

    mgr = SessionManager(_cfg(tmp_path), environ={})
    sid = "codex-mega-tiny-1"
    cwd = str(repo)
    cmd = (
        "sed -n '1,220p' tiny1.py && sed -n '1,220p' tiny2.py && "
        "sed -n '1,220p' tiny3.py"
    )
    resp = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="tiny-1",
            tool_name="exec_command",
            tool_input={"cmd": cmd},
            tool_use_id="tiny-c1",
        ),
    )
    assert _codex_permission(resp) != "deny"

    # If only 1 of 3 files exists on disk (others unstatable), do NOT skip guard.
    cmd_partial = (
        "sed -n '1,220p' tiny1.py && sed -n '1,220p' missing_a.py && "
        "sed -n '1,220p' missing_b.py"
    )
    resp_partial = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse",
            sid,
            cwd=cwd,
            event_id="tiny-2",
            tool_name="exec_command",
            tool_input={"cmd": cmd_partial},
            tool_use_id="tiny-c2",
        ),
    )
    assert _codex_permission(resp_partial) == "deny"


def test_multiline_readonly_shell_tracks_context_files_and_rejects_mutations(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    (repo / "mod").mkdir(parents=True)
    f1 = repo / "mod" / "one.py"
    f2 = repo / "mod" / "two.py"
    f1.write_text("x = 1\n", encoding="utf-8")
    f2.write_text("y = 2\n", encoding="utf-8")

    multiline_ro = "sed -n '1,100p' mod/one.py\nsed -n '1,100p' mod/two.py"
    assert _is_facts_readonly_shell("exec_command", {"cmd": multiline_ro})
    assert _is_facts_readonly_shell(
        "exec_command",
        {"cmd": "sed -n '1,100p' mod/one.py 2>/dev/null\nsed -n '1,100p' mod/two.py 2>&1"},
    )
    assert not _is_facts_readonly_shell(
        "exec_command",
        {"cmd": "sed -n '1,100p' mod/one.py\nrm -f mod/two.py"},
    )

    mgr = SessionManager(_cfg(tmp_path), environ={})
    sid = "codex-multiline-ctx"
    cwd = str(repo)
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit", sid, cwd=cwd, event_id="u1", turn_id="t1",
            prompt="Inspect mod/one.py and mod/two.py",
        ),
    )
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PreToolUse", sid, cwd=cwd, event_id="p1", turn_id="t1",
            tool_name="exec_command", tool_input={"cmd": multiline_ro}, tool_use_id="c1",
        ),
    )
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "PostToolUse", sid, cwd=cwd, event_id="p2", turn_id="t1",
            tool_name="exec_command", tool_input={"cmd": multiline_ro}, tool_use_id="c1",
            tool_response="x = 1\ny = 2\n",
        ),
    )
    mgr.handle_wire_request(
        "codex",
        _codex_hook("Stop", sid, cwd=cwd, event_id="s1", turn_id="t1"),
    )
    u2 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit", sid, cwd=cwd, event_id="u2", turn_id="t2",
            prompt="Now fix mod/one.py",
        ),
    )
    ctx2 = _codex_context(u2) or ""
    assert "Unmodified: mod/one.py,mod/two.py." in ctx2


def test_context_files_summary_keeps_most_recently_accessed_files_over_cap(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    names = [f"a{i}.py" for i in range(8)] + ["z_recent.py"]
    for name in names:
        (repo / "pkg" / name).write_text(f"# {name}\n", encoding="utf-8")

    mgr = SessionManager(_cfg(tmp_path), environ={})
    sid = "codex-mru-ctx"
    cwd = str(repo)
    mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit", sid, cwd=cwd, event_id="u1", turn_id="t1",
            prompt="Inspect files",
        ),
    )
    for idx, name in enumerate(names, start=1):
        cmd = f"sed -n '1,50p' pkg/{name}"
        mgr.handle_wire_request(
            "codex",
            _codex_hook(
                "PreToolUse", sid, cwd=cwd, event_id=f"pre-{idx}", turn_id="t1",
                tool_name="exec_command", tool_input={"cmd": cmd}, tool_use_id=f"c-{idx}",
            ),
        )
        mgr.handle_wire_request(
            "codex",
            _codex_hook(
                "PostToolUse", sid, cwd=cwd, event_id=f"post-{idx}", turn_id="t1",
                tool_name="exec_command", tool_input={"cmd": cmd}, tool_use_id=f"c-{idx}",
                tool_response=f"# {name}\n",
            ),
        )
    mgr.handle_wire_request(
        "codex",
        _codex_hook("Stop", sid, cwd=cwd, event_id="stop1", turn_id="t1"),
    )
    u2 = mgr.handle_wire_request(
        "codex",
        _codex_hook(
            "UserPromptSubmit", sid, cwd=cwd, event_id="u2", turn_id="t2",
            prompt="Now edit pkg/z_recent.py",
        ),
    )
    ctx2 = _codex_context(u2) or ""
    assert "pkg/z_recent.py" in ctx2
    assert "pkg/a0.py" not in ctx2
