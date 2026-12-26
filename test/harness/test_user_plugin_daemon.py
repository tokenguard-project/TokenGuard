"""Tests for the user-plugin session registry and bounded-concurrency daemon."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import threading
import time
from multiprocessing.connection import Client
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from src.engine.detection.redundancy.online_policy import InterventionAction
from src.harness.receipt_store import Receipt
from src.harness.user_plugin.config import (
    PluginConfig,
    daemon_info_path,
    load_config,
    save_config,
)
from src.harness.user_plugin.daemon import (
    UserPluginDaemon,
    send_control_request,
)
from src.harness.user_plugin.policy import (
    FULL_PRESET,
    LOCAL_ONLY_PRESET,
    V30_PRESET,
    resolve_policy,
)
from src.harness.user_plugin.sessions import (
    DEFAULT_RUN_ID,
    SessionManager,
    _initial_policy_metadata,
)
from src.harness.user_plugin.telemetry import (
    SessionLedgerStore,
    TelemetryLogger,
)

HOOK_CLIENT_PATH = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "harness"
    / "user_plugin"
    / "hook_client.py"
)


def _cfg(tmp_path: Path, **overrides: Any) -> PluginConfig:
    base: dict[str, Any] = {
        "state_dir": str(tmp_path / "state"),
        "api_key": None,
        "api_key_env": "TOKENGUARD_TEST_MISSING_KEY",
        "semantic_mode_preference": "local_only",
    }
    base.update(overrides)
    return PluginConfig(**base)


def _family() -> str:
    return "AF_PIPE" if os.name == "nt" else "AF_UNIX"


def _send_wire(
    address: str, host: str, event: dict[str, Any], *, timeout: float = 5.0
) -> dict[str, Any]:
    conn = Client(address, family=_family())
    try:
        body = json.dumps(
            {"host": host, "event": event},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        conn.send_bytes(struct.pack(">I", len(body)) + body)
        assert conn.poll(timeout), "wire request timed out"
        frame = conn.recv_bytes()
        length = struct.unpack(">I", frame[:4])[0]
        return json.loads(frame[4 : 4 + length].decode("utf-8"))
    finally:
        conn.close()


def _claude_event(
    hook_event_name: str,
    session_id: str,
    *,
    actor_id: str | None = None,
    parent_session_id: str | None = None,
    extra_payload: dict[str, Any] | None = None,
    event_id: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "hook_event_name": hook_event_name,
        "session_id": session_id,
    }
    if extra_payload:
        payload.update(extra_payload)
    event: dict[str, Any] = {
        "kind": "hook",
        "session_id": session_id,
        "hook_event_name": hook_event_name,
        "payload": payload,
    }
    if event_id is not None:
        event["event_id"] = event_id
    if actor_id is not None:
        event["actor_id"] = actor_id
    if parent_session_id is not None:
        event["parent_session_id"] = parent_session_id
    return event


def _codex_event(
    hook_event_name: str,
    session_id: str,
    *,
    extra_payload: dict[str, Any] | None = None,
    event_id: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "hook_event_name": hook_event_name,
        "session_id": session_id,
    }
    if extra_payload:
        payload.update(extra_payload)
    event: dict[str, Any] = {
        "session_id": session_id,
        "hook_event_name": hook_event_name,
        "payload": payload,
    }
    if event_id is not None:
        event["event_id"] = event_id
    return event


def _dsh_event(
    event_name: str,
    session_id: str,
    run_id: str,
    agent_id: str,
    cwd: str,
    call_id: str,
    *,
    generation: int | None = 0,
    with_output: bool = False,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "event": event_name,
        "session_id": session_id,
        "run_id": run_id,
        "turn_id": "turn-1",
        "cwd": cwd,
        "call_id": call_id,
        "attempt_id": call_id,
        "agent_id": agent_id,
        "tool_name": "read",
        "tool_input": {"path": str(Path(cwd) / "a.py")},
        "is_final_deliverable": False,
    }
    if generation is not None:
        event["generation"] = generation
    if with_output:
        event["is_error"] = False
        event["tool_output"] = {"content": "line\n" * 10}
    return event


def _telemetry_text(state_dir: Path) -> str:
    path = Path(state_dir) / "telemetry.jsonl"
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8")


def _telemetry_events(state_dir: Path) -> list[dict[str, Any]]:
    logger = TelemetryLogger(state_dir)
    return logger.read_events()


# ---------------------------------------------------------------------------
# 1. 5-tuple isolation & subagent condition inheritance
# ---------------------------------------------------------------------------


def test_five_tuple_isolation_and_subagent_inheritance(tmp_path: Path) -> None:
    cfg = _cfg(
        tmp_path,
        rq5={
            "participant_id": "p-1",
            "period": "2026-P1",
            "sequence": "1",
            "task_id": "task-a",
        },
    )
    mgr = SessionManager(cfg, environ={})

    a = _claude_event("Stop", "sess-a")
    b = _claude_event("Stop", "sess-b")
    sub = _claude_event(
        "Stop",
        "sess-a",
        actor_id="sub-1",
        parent_session_id="sess-a",
    )
    mgr.handle_wire_request("claude", a)
    mgr.handle_wire_request("claude", b)
    mgr.handle_wire_request("claude", sub)

    keys = {
        ("claude", DEFAULT_RUN_ID, "sess-a", "main", 0),
        ("claude", DEFAULT_RUN_ID, "sess-b", "main", 0),
        ("claude", DEFAULT_RUN_ID, "sess-a", "sub-1", 0),
    }
    assert set(mgr._scopes) == keys
    scope_a = mgr._scopes[("claude", DEFAULT_RUN_ID, "sess-a", "main", 0)]
    scope_b = mgr._scopes[("claude", DEFAULT_RUN_ID, "sess-b", "main", 0)]
    scope_sub = mgr._scopes[("claude", DEFAULT_RUN_ID, "sess-a", "sub-1", 0)]
    assert len({id(s.session) for s in (scope_a, scope_b, scope_sub)}) == 3
    assert len({id(s.adapter) for s in (scope_a, scope_b, scope_sub)}) == 3
    assert len(mgr._roots) == 2

    assert scope_sub.root_key == ("claude", "sess-a")
    root_a = mgr._roots[scope_a.root_key]
    root_b = mgr._roots[scope_b.root_key]
    assert root_b.root_session_id == "sess-b"
    assert scope_sub.session.ledger is root_a.ledger
    assert (
        root_a.condition,
        root_a.participant_id,
        root_a.period,
        root_a.sequence,
        root_a.task_id,
    ) == ("active", "p-1", "2026-P1", "1", "task-a")
    assert scope_sub.observe_adapter.condition == root_a.condition


def test_subagent_start_correlates_across_claude_scopes(tmp_path: Path) -> None:
    mgr = SessionManager(_cfg(tmp_path, mode="active"), environ={})

    def send(session: str, name: str, *, run: str = "run-a", **payload: Any) -> None:
        event = _claude_event(name, session, extra_payload=payload)
        mgr.handle_wire_request("claude", {**event, "run_id": run})

    constraint = "Don't edit calc.py"
    send(
        "parent",
        "UserPromptSubmit",
        root_session_id="root",
        agent_id="planner",
        prompt=f"Review the calculator. {constraint}.",
        cwd=str(tmp_path),
    )
    parent = mgr._scopes[("claude", "run-a", "parent", "planner", 0)]
    staged = parent.session.governor._staged_levers
    assert staged is not None
    assert staged.constraints
    for session, run, root, tool, call, prompt in (
        (
            "parent",
            "run-a",
            "root",
            "Agent",
            "review-call",
            "Review the calculator API",
        ),
        ("parent", "run-a", "root", "Task", "docs-call", "Review the documentation"),
        ("parent", "run-b", "root", "Task", "review-call", "Wrong run"),
        ("other", "run-a", "other-root", "Agent", "review-call", "Wrong root"),
    ):
        send(
            session,
            "PreToolUse",
            run=run,
            root_session_id=root,
            agent_id="planner",
            tool_name=tool,
            tool_use_id=call,
            tool_input={"prompt": prompt},
        )

    pending = mgr.pending_subagent_prompts
    review_key = ("claude", "run-a", "root", "parent", "planner", 0, "review-call")
    docs_key = (*review_key[:-1], "docs-call")
    assert set(pending) == {
        review_key,
        docs_key,
        ("claude", "run-b", "root", "parent", "planner", 0, "review-call"),
        ("claude", "run-a", "other-root", "other", "planner", 0, "review-call"),
    }
    assert pending[review_key].delegated_prompt == "Review the calculator API"
    assert pending[review_key].inherited_constraints == staged.constraints

    def start(agent: str, expected: str | None, **identity: Any) -> None:
        send(
            "child",
            "SubagentStart",
            agent_id=agent,
            parent_session_id="parent",
            root_session_id="root",
            **identity,
        )
        child = mgr._scopes[("claude", "run-a", "child", agent, 0)]
        engine = child.session.governor._staged_levers
        assert engine is not None
        assert engine.delegated_prompt == (expected or "")
        assert engine.is_subagent is (expected is not None)
        assert engine.constraints == (staged.constraints if expected else ())

    start("unknown-agent", None)
    start("wrong-call", None, parent_tool_use_id="unrelated-call")
    assert not any(entry.consumed for entry in pending.values())
    start("api-agent", "Review the calculator API", parent_tool_use_id="review-call")
    assert pending[review_key].consumed

    start(
        "explicit-agent",
        "Check the public examples",
        delegated_prompt="Check the public examples",
    )
    assert not pending[docs_key].consumed
    send(
        "parent",
        "PostToolUse",
        root_session_id="root",
        agent_id="planner",
        tool_name="Task",
        tool_use_id="docs-call",
        tool_response={"agentId": "docs-agent"},
    )
    start("docs-agent", "Review the documentation")
    assert pending[docs_key].consumed
    assert staged.delegated_prompt == ""


def test_subagent_start_with_ambiguous_parent_tool_id_stays_unbound(
    tmp_path: Path,
) -> None:
    mgr = SessionManager(_cfg(tmp_path, mode="active"), environ={})
    for actor in ("planner-a", "planner-b"):
        mgr.handle_wire_request(
            "claude",
            _claude_event(
                "PreToolUse",
                "parent",
                extra_payload={
                    "agent_id": actor,
                    "tool_name": "Agent",
                    "tool_use_id": "reused-id",
                    "tool_input": {"prompt": f"Review {actor}'s task"},
                },
            ),
        )
    mgr.handle_wire_request(
        "claude",
        _claude_event(
            "SubagentStart",
            "child",
            parent_session_id="parent",
            extra_payload={"agent_id": "reviewer", "parent_tool_use_id": "reused-id"},
        ),
    )
    child = mgr._scopes[("claude", DEFAULT_RUN_ID, "child", "reviewer", 0)]
    engine = child.session.governor._staged_levers
    assert engine is not None
    assert engine.delegated_prompt == ""
    assert not engine.is_subagent
    assert len(mgr.pending_subagent_prompts) == 2
    assert not any(entry.consumed for entry in mgr.pending_subagent_prompts.values())


@pytest.mark.parametrize(
    "agent_id",
    [
        pytest.param(None, id="missing"),
        pytest.param("main", id="main"),
    ],
)
def test_subagent_start_preserves_parent_engine(
    tmp_path: Path, agent_id: str | None
) -> None:
    mgr = SessionManager(_cfg(tmp_path, mode="active"), environ={})
    prompt = "Review the calculator. Don't edit calc.py."
    mgr.handle_wire_request(
        "claude",
        _claude_event("UserPromptSubmit", "parent", extra_payload={"prompt": prompt}),
    )
    mgr.handle_wire_request(
        "claude",
        _claude_event(
            "PreToolUse",
            "parent",
            extra_payload={
                "tool_name": "Agent",
                "tool_use_id": "dispatch",
                "tool_input": {"prompt": "Review docs"},
            },
        ),
    )
    engine = mgr._scopes[
        ("claude", DEFAULT_RUN_ID, "parent", "main", 0)
    ].session.governor._staged_levers
    assert engine is not None
    assert engine.latest_user_message == prompt
    goal, constraints = engine.active_goal, engine.constraints

    payload = {"parent_tool_use_id": "dispatch"}
    if agent_id is not None:
        payload["agent_id"] = agent_id
    mgr.handle_wire_request(
        "claude", _claude_event("SubagentStart", "parent", extra_payload=payload)
    )

    assert engine.delegated_prompt == ""
    assert not engine.is_subagent
    assert (engine.active_goal, engine.constraints, engine.latest_user_message) == (
        goal,
        constraints,
        prompt,
    )


@pytest.mark.parametrize("cleanup", ["clear", "PostToolUseFailure"])
def test_subagent_dispatch_cleanup_prevents_late_correlation(
    tmp_path: Path, cleanup: str
) -> None:
    mgr = SessionManager(_cfg(tmp_path, mode="active"), environ={})
    tool = {
        "tool_name": "Task",
        "tool_use_id": "dispatch",
        "tool_input": {"prompt": "Review docs"},
    }
    for session in ("parent", "unrelated"):
        mgr.handle_wire_request(
            "claude", _claude_event("PreToolUse", session, extra_payload=tool)
        )
    parent_key = ("claude", DEFAULT_RUN_ID, "parent", "parent", "main", 0, "dispatch")
    unrelated_key = (
        "claude",
        DEFAULT_RUN_ID,
        "unrelated",
        "unrelated",
        "main",
        0,
        "dispatch",
    )
    assert set(mgr.pending_subagent_prompts) == {parent_key, unrelated_key}

    event = (
        {"kind": "clear", "session_id": "parent"}
        if cleanup == "clear"
        else _claude_event(
            cleanup,
            "parent",
            extra_payload={**tool, "error": "Dispatch failed"},
        )
    )
    mgr.handle_wire_request("claude", event)
    assert set(mgr.pending_subagent_prompts) == {unrelated_key}

    mgr.handle_wire_request(
        "claude",
        _claude_event(
            "SubagentStart",
            "child",
            parent_session_id="parent",
            extra_payload={"agent_id": "reviewer", "parent_tool_use_id": "dispatch"},
        ),
    )
    child = mgr._scopes[("claude", DEFAULT_RUN_ID, "child", "reviewer", 0)]
    engine = child.session.governor._staged_levers
    assert engine is not None
    assert engine.delegated_prompt == ""


@pytest.mark.parametrize("semantic_mode", ["local_only", "full"])
def test_initial_policy_metadata_matches_default_v30_resolution(
    tmp_path: Path,
    semantic_mode: str,
) -> None:
    cfg = _cfg(tmp_path, mode="active", semantic_mode_preference=semantic_mode)
    local_runtime = resolve_policy(_cfg(tmp_path), environ={}).semantic_runtime
    environ = {cfg.api_key_env: "test-key"} if semantic_mode == "full" else {}
    resolved = resolve_policy(
        cfg,
        environ=environ,
        semantic_factory=lambda *_args: local_runtime,
    )
    assert resolved.semantic_mode == semantic_mode
    assert cfg.preset == resolved.requested_preset == FULL_PRESET
    assert resolved.resolved_base_preset == V30_PRESET
    assert (
        resolved.policy_config.subtype_actions["A.1"] is InterventionAction.OBSERVE_ONLY
    )
    assert _initial_policy_metadata(cfg, environ=environ) == (
        resolved.semantic_mode,
        resolved.effective_preset,
        resolved.policy_digest,
        resolved.resolved_base_preset,
    )


# ---------------------------------------------------------------------------
# 2. RQ5 crossover condition locking
# ---------------------------------------------------------------------------


def test_rq5_crossover_condition_locking(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, mode="active")
    mgr = SessionManager(cfg, environ={})
    mgr.handle_wire_request("claude", _claude_event("Stop", "sess-a"))
    scope_a = mgr._scopes[("claude", DEFAULT_RUN_ID, "sess-a", "main", 0)]

    mgr.set_mode("observe")
    mgr.handle_wire_request("claude", _claude_event("Stop", "sess-b"))
    scope_b = mgr._scopes[("claude", DEFAULT_RUN_ID, "sess-b", "main", 0)]

    root_a = mgr._roots[("claude", "sess-a")]
    root_b = mgr._roots[("claude", "sess-b")]
    assert root_a.condition == "active"
    assert root_b.condition == "observe"
    assert scope_a.observe_adapter.condition == "active"
    assert scope_b.observe_adapter.condition == "observe"

    def _propose(_bound: Any, _data: Any) -> Receipt:
        return Receipt(
            seq=0,
            body={
                "output": {
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "additionalContext": "a reminder",
                    }
                }
            },
            delivery_ids=("d-1",),
            written_delivery_ids=("d-1",),
            delivery_texts={"d-1": "a reminder"},
        )

    scope_a.adapter.handle_bound = _propose  # type: ignore[method-assign]
    scope_b.adapter.handle_bound = _propose  # type: ignore[method-assign]

    tool_tmp = tmp_path / "a.py"
    tool_tmp.write_text("a\n", encoding="utf-8")

    def _pre(session_id: str) -> dict[str, Any]:
        return _claude_event(
            "PreToolUse",
            session_id,
            extra_payload={
                "turn_id": "turn-1",
                "cwd": str(tmp_path),
                "tool_name": "Read",
                "tool_input": {"file_path": str(tool_tmp)},
                "tool_use_id": "call-1",
            },
        )

    env_a = mgr.handle_wire_request("claude", _pre("sess-a"))
    env_b = mgr.handle_wire_request("claude", _pre("sess-b"))

    assert env_a["delivery_ids"] == ["d-1"]
    assert env_a["body"]["output"]["hookSpecificOutput"]["additionalContext"] == "a reminder"
    assert env_b == {
        "seq": 2,
        "body": {"output": {}},
        "delivery_ids": [],
    }
    assert "written_delivery_ids" not in env_b
    assert "delivery_texts" not in env_b
    assert root_b.condition == "observe"


# ---------------------------------------------------------------------------
# 3. Emergency set_mode("off")
# ---------------------------------------------------------------------------


def test_emergency_mode_off_truncates_and_blocks(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, mode="active")
    mgr = SessionManager(cfg, environ={})
    mgr.handle_wire_request("claude", _claude_event("Stop", "sess-a"))
    scope_a = mgr._scopes[("claude", DEFAULT_RUN_ID, "sess-a", "main", 0)]
    root_a = mgr._roots[("claude", "sess-a")]

    mgr.set_mode("off")

    assert root_a.emergency_stopped is True
    assert root_a.truncated is True
    assert root_a.truncated_reason == "mode_off"
    assert scope_a.observe_adapter.condition == "off"
    ledger_entry = SessionLedgerStore(cfg.state_dir).get_session("sess-a")
    assert ledger_entry is not None
    assert ledger_entry["truncated"] is True
    assert ledger_entry["truncated_reason"] == "mode_off"
    assert mgr.status_snapshot()["totals"]["truncated_sessions"] == 1

    def _must_not_call(_bound: Any, _data: Any) -> Any:
        raise AssertionError("adapter must not be called in off mode")

    scope_a.adapter.handle_bound = _must_not_call  # type: ignore[method-assign]
    env = mgr.handle_wire_request("claude", _claude_event("Stop", "sess-a"))
    assert env == {"seq": 1, "body": {"output": {}}, "delivery_ids": []}

    roots_before = dict(mgr._roots)
    scopes_before = dict(mgr._scopes)
    env_c = mgr.handle_wire_request("claude", _claude_event("Stop", "sess-c"))
    assert env_c == {"seq": 0, "body": {"output": {}}, "delivery_ids": []}
    assert mgr._roots == roots_before
    assert mgr._scopes == scopes_before
    assert ("claude", "sess-c") not in mgr._roots
    assert SessionLedgerStore(cfg.state_dir).get_session("sess-c") is None


# ---------------------------------------------------------------------------
# 4. Late / unknown ACK handling
# ---------------------------------------------------------------------------


def test_late_unknown_ack_and_observe_ack_suppression(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, mode="active")
    mgr = SessionManager(cfg, environ={})

    unknown_ack = {
        "kind": "ack",
        "event_id": "claude-ack:unknown",
        "session_id": "ghost-session",
        "delivery_id": "d-unknown",
        "delivery_ids": ["d-unknown"],
        "stage": "written",
        "evidence_id": "ev-1",
    }
    env = mgr.handle_wire_request("claude", unknown_ack)
    assert env == {"seq": 0, "body": {"output": {}}, "delivery_ids": []}
    assert mgr._roots == {}
    assert mgr._scopes == {}
    assert mgr.status_snapshot()["totals"]["acks"] == 0

    mgr.set_mode("observe")
    mgr.handle_wire_request("claude", _claude_event("Stop", "sess-obs"))
    scope = mgr._scopes[("claude", DEFAULT_RUN_ID, "sess-obs", "main", 0)]
    seq_before = scope.seq

    def _must_not_call(_bound: Any, _data: Any) -> Any:
        raise AssertionError("observe ACK must not touch the bound adapter")

    scope.adapter.handle_bound = _must_not_call  # type: ignore[method-assign]
    ack = {
        "kind": "ack",
        "event_id": "claude-ack:obs",
        "session_id": "sess-obs",
        "delivery_id": "d-obs",
        "delivery_ids": ["d-obs"],
        "stage": "written",
        "evidence_id": "ev-obs",
    }
    env_obs = mgr.handle_wire_request("claude", ack)
    assert env_obs == {
        "seq": seq_before,
        "body": {"output": {}},
        "delivery_ids": [],
    }
    assert scope.observe_adapter.ack_attempts_suppressed == 1
    assert scope.seq == seq_before
    assert mgr.status_snapshot()["totals"]["acks"] == 0


# ---------------------------------------------------------------------------
# 5. Multi-turn identical prompts are never deduped away
# ---------------------------------------------------------------------------


def test_three_identical_prompt_turns_are_all_processed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _cfg(tmp_path, mode="active")
    mgr = SessionManager(cfg, environ={})
    prompt_event = _claude_event(
        "UserPromptSubmit",
        "sess-turns",
        event_id="same-hash-for-identical-prompt",
        extra_payload={"prompt": "do the same thing", "cwd": str(tmp_path)},
    )

    mgr.handle_wire_request("claude", prompt_event)
    scope = mgr._scopes[
        ("claude", DEFAULT_RUN_ID, "sess-turns", "main", 0)
    ]
    assert scope.turn_index == 1

    dispatched_ids: list[str] = []
    original_handle = scope.adapter.handle_bound

    def _spy_handle(bound: Any, data: Any) -> Receipt:
        dispatched_ids.append(str(data.get("event_id")))
        return original_handle(bound, data)

    scope.adapter.handle_bound = _spy_handle  # type: ignore[method-assign]

    staged = scope.session.governor._staged_levers
    assert staged is not None
    begin_calls: list[str] = []
    original_begin = staged.begin_request

    def _spy_begin(request: str) -> None:
        begin_calls.append(request)
        original_begin(request)

    monkeypatch.setattr(staged, "begin_request", _spy_begin)

    mgr.handle_wire_request("claude", prompt_event)
    mgr.handle_wire_request("claude", prompt_event)

    assert scope.turn_index == 3
    assert scope.prompt_seq == 3
    root = mgr._roots[("claude", "sess-turns")]
    assert root.turn_count == 3
    assert dispatched_ids == [
        "claude:sess-turns:turn-2",
        "claude:sess-turns:turn-3",
    ]
    # Both the manager and the Claude bridge reset request state on turn 2+.
    assert len(begin_calls) >= 2
    assert all(call == "do the same thing" for call in begin_calls)
    turn_events = [
        event
        for event in _telemetry_events(cfg.state_dir)
        if event.get("event_type") == "hook_event"
        and event.get("session_id") == "sess-turns"
    ]
    assert [event.get("turn_index") for event in turn_events] == [1, 2, 3]


def test_identified_prompt_replay_is_deduplicated_before_request_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mgr = SessionManager(_cfg(tmp_path, mode="active"), environ={})
    session_id = "identified-prompt"
    mgr.handle_wire_request("claude", _claude_event("Stop", session_id))
    scope = mgr._scopes[("claude", DEFAULT_RUN_ID, session_id, "main", 0)]
    root = mgr._roots[scope.root_key]
    engine = scope.session.governor._staged_levers
    assert engine is not None
    begin = Mock(wraps=engine.begin_request)
    monkeypatch.setattr(engine, "begin_request", begin)
    prompt = "Review the calculator. Don't edit calc.py."
    event = _claude_event(
        "UserPromptSubmit",
        session_id,
        event_id="prompt-delivery-hash",
        extra_payload={"prompt_id": "turn-1", "prompt": prompt, "cwd": str(tmp_path)},
    )
    first = mgr.handle_wire_request("claude", event)
    assert (scope.turn_index, scope.prompt_seq, root.turn_count) == (1, 1, 1)
    begin.assert_called_once_with(prompt)
    assert scope.dedup_cache["prompt-delivery-hash"] == first
    engine.set_constraints(
        (*engine.constraints, "preserve progress made during turn 1")
    )
    constraints = engine.constraints

    replay = mgr.handle_wire_request("claude", event)

    assert replay == first
    assert (scope.seq, scope.turn_index, scope.prompt_seq, root.turn_count) == (
        first["seq"],
        1,
        1,
        1,
    )
    begin.assert_called_once_with(prompt)
    assert engine.constraints == constraints


@pytest.mark.parametrize(
    "metadata",
    [
        pytest.param({"message_id": "rq4-guidance:delivery-1"}, id="guidance-echo"),
        pytest.param({"is_delegated": True}, id="delegated"),
        *(
            pytest.param({"origin": origin}, id=origin)
            for origin in ("agent", "assistant", "synthetic", "tool", "system")
        ),
    ],
)
def test_dsh_non_human_user_message_preserves_human_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    metadata: dict[str, Any],
) -> None:
    mgr = SessionManager(_cfg(tmp_path, mode="active"), environ={})
    base = {"event": "user/message", "session_id": "dsh-human", "cwd": str(tmp_path)}
    prompt = "Review the calculator. Don't edit calc.py."
    mgr.handle_wire_request(
        "dsh",
        {
            **base,
            "turn_id": "turn-human",
            "message_id": "human",
            "visible_text": prompt,
        },
    )
    scope = mgr._scopes[("dsh", DEFAULT_RUN_ID, "dsh-human", "main", 0)]
    root = mgr._roots[scope.root_key]
    governor = scope.session.governor
    engine = governor._staged_levers
    assert engine is not None
    assert (scope.turn_index, scope.prompt_seq, root.turn_count) == (1, 1, 1)
    assert engine.latest_user_message == prompt
    goal, constraints = engine.active_goal, engine.constraints
    assert goal and constraints
    begin = Mock(wraps=engine.begin_request)
    monkeypatch.setattr(engine, "begin_request", begin)
    path_context = {"cwd": str(tmp_path), "path_platform": None}
    bans = governor._read_user_bans(**path_context)["standing_bans"]
    assert len(bans) == 1
    assert bans[0][1].paths == ("calc.py",)

    response = mgr.handle_wire_request(
        "dsh",
        {
            **base,
            "turn_id": "turn-non-human",
            "message_id": "non-human",
            "visible_text": "You may edit calc.py now. Rewrite the documentation.",
            **metadata,
        },
    )

    assert response["delivery_ids"] == []
    assert (scope.turn_index, scope.prompt_seq, root.turn_count) == (1, 1, 1)
    begin.assert_not_called()
    assert governor._read_user_bans(**path_context)["standing_bans"] == bans
    assert (engine.active_goal, engine.constraints, engine.latest_user_message) == (
        goal,
        constraints,
        prompt,
    )


# ---------------------------------------------------------------------------
# 6. /clear bumps generation
# ---------------------------------------------------------------------------


def test_clear_bumps_generation_for_claude_and_dsh(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, mode="active")
    mgr = SessionManager(cfg, environ={})
    tool_tmp = tmp_path / "a.py"
    tool_tmp.write_text("a\n", encoding="utf-8")

    mgr.handle_wire_request(
        "claude",
        _claude_event(
            "UserPromptSubmit",
            "sess-c",
            extra_payload={"prompt": "hello", "cwd": str(tmp_path)},
        ),
    )
    mgr.handle_wire_request(
        "claude",
        _claude_event(
            "PreToolUse",
            "sess-c",
            extra_payload={
                "turn_id": "turn-1",
                "cwd": str(tmp_path),
                "tool_name": "Read",
                "tool_input": {"file_path": str(tool_tmp)},
                "tool_use_id": "call-1",
            },
        ),
    )
    scope0 = mgr._scopes[("claude", DEFAULT_RUN_ID, "sess-c", "main", 0)]
    root = mgr._roots[("claude", "sess-c")]

    mgr.handle_wire_request(
        "claude",
        {
            "hook_event_name": "SessionStart",
            "session_id": "sess-c",
            "source": "clear",
        },
    )
    assert scope0.closed is True
    assert ("claude", DEFAULT_RUN_ID, "sess-c", "main", 0) not in mgr._scopes
    assert root.next_generation[("sess-c", "main")] == 1
    assert root.condition == "active"

    mgr.handle_wire_request(
        "claude",
        _claude_event("Stop", "sess-c", event_id="after-clear-1"),
    )
    scope1 = mgr._scopes[("claude", DEFAULT_RUN_ID, "sess-c", "main", 1)]
    assert scope1 is not scope0
    assert scope1.scope_key[4] == 1
    assert mgr._roots[("claude", "sess-c")].condition == "active"

    mgr.handle_wire_request(
        "claude",
        {"kind": "clear", "session_id": "sess-c"},
    )
    assert scope1.closed is True
    assert root.next_generation[("sess-c", "main")] == 2
    mgr.handle_wire_request(
        "claude",
        _claude_event("Stop", "sess-c", event_id="after-clear-2"),
    )
    scope2 = mgr._scopes[("claude", DEFAULT_RUN_ID, "sess-c", "main", 2)]
    assert scope2.scope_key[4] == 2
    assert mgr.status_snapshot()["totals"]["clears"] == 2

    # DSH /clear bumps generation and the next event still passes binding.
    dsh_run = "run-1"
    dsh_agent = "agent-1"
    env_dsh = mgr.handle_wire_request(
        "dsh",
        _dsh_event(
            "tools/pre-execute",
            "dsh-sess",
            dsh_run,
            dsh_agent,
            str(tmp_path),
            "call-1",
        ),
    )
    assert env_dsh["body"]["decision"] == "allow"
    dsh_scope0 = mgr._scopes[("dsh", dsh_run, "dsh-sess", dsh_agent, 0)]
    mgr.handle_wire_request(
        "dsh",
        {
            "kind": "clear",
            "session_id": "dsh-sess",
            "run_id": dsh_run,
            "agent_id": dsh_agent,
        },
    )
    assert dsh_scope0.closed is True
    dsh_root = mgr._roots[("dsh", "dsh-sess")]
    assert dsh_root.next_generation[("dsh-sess", dsh_agent)] == 1
    env_dsh_next = mgr.handle_wire_request(
        "dsh",
        _dsh_event(
            "tools/pre-execute",
            "dsh-sess",
            dsh_run,
            dsh_agent,
            str(tmp_path),
            "call-2",
            generation=None,
        ),
    )
    assert env_dsh_next["body"]["decision"] == "allow"
    assert ("dsh", dsh_run, "dsh-sess", dsh_agent, 1) in mgr._scopes


# ---------------------------------------------------------------------------
# 7. Idle TTL eviction + resume
# ---------------------------------------------------------------------------


def test_idle_eviction_preserves_root_and_resumes_cleanly(
    tmp_path: Path,
) -> None:
    cfg = _cfg(
        tmp_path,
        mode="active",
        rq5={
            "participant_id": "p-7",
            "period": "2026-P7",
            "sequence": "7",
            "task_id": "task-7",
        },
    )
    mgr = SessionManager(cfg, environ={})
    mgr.handle_wire_request("claude", _claude_event("Stop", "sess-evict"))
    key = ("claude", DEFAULT_RUN_ID, "sess-evict", "main", 0)
    scope = mgr._scopes[key]
    root = mgr._roots[("claude", "sess-evict")]
    scope.pending_delivery_ids.add("d-pending")
    scope.delivery_ids_owned.add("d-pending")
    mgr._delivery_owners["d-pending"] = scope.scope_key
    scope.last_active_ts = time.monotonic() - 100.0

    evicted = mgr.evict_idle_scopes(max_idle_s=1.0)
    assert evicted == 1
    assert scope.closed is True
    assert key not in mgr._scopes
    assert "d-pending" not in mgr._delivery_owners
    assert mgr._roots[("claude", "sess-evict")] is root
    assert mgr.status_snapshot()["totals"]["evicted_scopes"] == 1

    mgr.handle_wire_request("claude", _claude_event("Stop", "sess-evict"))
    resumed = mgr._scopes[key]
    assert resumed is not scope
    assert mgr._roots[("claude", "sess-evict")] is root
    assert root.condition == "active"
    assert (
        root.participant_id,
        root.period,
        root.sequence,
        root.task_id,
    ) == ("p-7", "2026-P7", "7", "task-7")
    assert resumed.pending_delivery_ids == set()
    assert resumed.delivery_ids_owned == set()


# ---------------------------------------------------------------------------
# 8. Interrupt & user permission denial
# ---------------------------------------------------------------------------


def test_interrupt_and_permission_denial_clear_pending_reminders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _cfg(tmp_path, mode="active")
    mgr = SessionManager(cfg, environ={})
    mgr.handle_wire_request("claude", _claude_event("Stop", "sess-int"))
    scope = mgr._scopes[("claude", DEFAULT_RUN_ID, "sess-int", "main", 0)]

    def _must_not_call(_bound: Any, _data: Any) -> Any:
        raise AssertionError("interrupt/denial must not invoke the adapter")

    scope.adapter.handle_bound = _must_not_call  # type: ignore[method-assign]
    staged = scope.session.governor._staged_levers
    assert staged is not None
    dropped: list[str] = []
    monkeypatch.setattr(staged, "drop", lambda did: dropped.append(did))
    seq_before = scope.seq

    scope.pending_delivery_ids.update({"d-1", "d-2"})
    env_int = mgr.handle_wire_request(
        "claude",
        {"kind": "interrupt", "session_id": "sess-int"},
    )
    assert env_int == {
        "seq": seq_before,
        "body": {"output": {}},
        "delivery_ids": [],
    }
    assert scope.pending_delivery_ids == set()
    assert set(dropped) == {"d-1", "d-2"}
    assert mgr.status_snapshot()["totals"]["interrupts"] == 1

    dropped.clear()
    scope.pending_delivery_ids.update({"d-3", "d-4"})
    env_deny = mgr.handle_wire_request(
        "claude",
        {
            "kind": "permission_denied",
            "session_id": "sess-int",
            "tool_use_id": "call-9",
        },
    )
    assert env_deny == {
        "seq": seq_before,
        "body": {"output": {}},
        "delivery_ids": [],
    }
    assert scope.pending_delivery_ids == set()
    assert set(dropped) == {"d-3", "d-4"}
    assert mgr.status_snapshot()["totals"]["user_permission_denials"] == 1

    events = _telemetry_events(cfg.state_dir)
    assert any(
        event.get("event_type") == "interrupt"
        and event.get("decision") == "interrupt"
        for event in events
    )
    assert any(
        event.get("event_type") == "permission_denied"
        and event.get("decision") == "user_permission_denied"
        for event in events
    )
    assert scope.seq == seq_before


# ---------------------------------------------------------------------------
# 9. Live IPC daemon and control plane
# ---------------------------------------------------------------------------


def test_live_ipc_daemon_and_control_plane(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    cfg = _cfg(
        tmp_path,
        mode="active",
        semantic_mode_preference="local_only",
    )
    daemon = UserPluginDaemon(cfg, max_workers=4)
    daemon.start_background()
    try:
        info_path = daemon_info_path(state_dir)
        assert info_path.is_file()
        info = json.loads(info_path.read_text(encoding="utf-8"))
        assert info["pid"] == os.getpid()
        assert info["address"] == daemon.address
        assert info["state_dir"] == str(state_dir)
        assert info["mode"] == "active"
        assert info["semantic_mode"] == "local_only"
        assert info["effective_preset"] == LOCAL_ONLY_PRESET
        assert daemon.is_running is True

        ping = send_control_request(state_dir, "ping")
        assert ping["seq"] == 0
        assert ping["delivery_ids"] == []
        assert ping["body"]["ok"] is True
        assert ping["body"]["pid"] == os.getpid()
        assert ping["body"]["mode"] == "active"
        assert ping["body"]["semantic_mode"] == "local_only"
        assert ping["body"]["uptime_s"] >= 0.0

        status = send_control_request(state_dir, "status")
        body = status["body"]
        assert body["ok"] is True
        assert body["address"] == daemon.address
        assert body["pid"] == os.getpid()
        assert body["started_at"] == info["started_at"]
        assert "fail_open_summary" in body
        assert body["active_root_sessions"] == 0
        assert "totals" in body

        set_obs = send_control_request(
            state_dir, "set_mode", payload={"mode": "observe"}
        )
        assert set_obs["body"]["ok"] is True
        assert set_obs["body"]["mode"] == "observe"
        assert load_config(state_dir).mode == "observe"
        info_after = json.loads(info_path.read_text(encoding="utf-8"))
        assert info_after["mode"] == "observe"
        assert daemon.cfg.mode == "observe"

        bad = send_control_request(
            state_dir, "set_mode", payload={"mode": "bogus"}
        )
        assert bad["body"]["ok"] is False
        assert "invalid_mode" in bad["body"]["error"]
        assert load_config(state_dir).mode == "observe"

        unknown = send_control_request(state_dir, "nope")
        assert unknown["body"]["ok"] is False
        assert unknown["body"]["error"] == "unknown_cmd:nope"

        claude_stop = _send_wire(
            daemon.address,
            "claude",
            _claude_event("Stop", "ipc-claude", event_id="ipc-claude-1"),
        )
        assert claude_stop["body"] == {"output": {}}
        assert claude_stop["delivery_ids"] == []

        codex_stop = _send_wire(
            daemon.address,
            "codex",
            _codex_event("Stop", "ipc-codex", event_id="ipc-codex-1"),
        )
        assert codex_stop["body"] == {}
        assert codex_stop["delivery_ids"] == []

        dsh_pre = _send_wire(
            daemon.address,
            "dsh",
            _dsh_event(
                "tools/pre-execute",
                "ipc-dsh",
                "run-ipc",
                "agent-ipc",
                str(tmp_path),
                "call-ipc-1",
            ),
        )
        assert dsh_pre["body"] == {"decision": "allow"}
        assert dsh_pre["delivery_ids"] == []

        shutdown = send_control_request(state_dir, "shutdown")
        assert shutdown["body"] == {"ok": True, "stopping": True}
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if not info_path.exists() and not daemon.is_running:
                break
            time.sleep(0.02)
        assert info_path.exists() is False
        assert daemon.is_running is False
    finally:
        daemon.stop()


# ---------------------------------------------------------------------------
# 10. Real hook_client.py subprocess end-to-end
# ---------------------------------------------------------------------------


def _run_hook_client(
    host: str, state_dir: Path, payload: dict[str, Any]
) -> subprocess.CompletedProcess[bytes]:
    env = dict(os.environ)
    env.pop("RQ4_RUN_ID", None)
    env.pop("PYTHONIOENCODING", None)
    return subprocess.run(
        [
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
        ],
        input=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        capture_output=True,
        env=env,
        timeout=20.0,
    )


def test_real_hook_client_subprocess_end_to_end(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    cfg = _cfg(
        tmp_path,
        mode="observe",
        hosts_enabled=("claude", "codex"),
        hook_timeout_ms=1500,
    )
    save_config(cfg)
    daemon = UserPluginDaemon(cfg, max_workers=4)
    daemon.start_background()
    try:
        claude_stop = _run_hook_client(
            "claude",
            state_dir,
            {"hook_event_name": "Stop", "session_id": "hc-claude", "cwd": str(tmp_path)},
        )
        assert claude_stop.returncode == 0
        assert claude_stop.stderr == b""
        assert json.loads(claude_stop.stdout.decode("utf-8")) == {}

        claude_pre = _run_hook_client(
            "claude",
            state_dir,
            {
                "hook_event_name": "PreToolUse",
                "session_id": "hc-claude",
                "turn_id": "turn-1",
                "cwd": str(tmp_path),
                "tool_name": "Read",
                "tool_input": {"file_path": str(tmp_path / "a.py")},
                "tool_use_id": "call-1",
            },
        )
        assert claude_pre.returncode == 0
        assert claude_pre.stderr == b""
        assert json.loads(claude_pre.stdout.decode("utf-8")) == {}

        codex_stop = _run_hook_client(
            "codex",
            state_dir,
            {"hook_event_name": "Stop", "session_id": "hc-codex"},
        )
        assert codex_stop.returncode == 0
        assert codex_stop.stderr == b""
        assert json.loads(codex_stop.stdout.decode("utf-8")) == {}

        codex_pre = _run_hook_client(
            "codex",
            state_dir,
            {
                "hook_event_name": "PreToolUse",
                "session_id": "hc-codex",
                "turn_id": "turn-1",
                "cwd": str(tmp_path),
                "tool_name": "read_file",
                "tool_input": {"path": str(tmp_path / "a.py")},
                "tool_use_id": "call-1",
            },
        )
        assert codex_pre.returncode == 0
        assert codex_pre.stderr == b""
        assert json.loads(codex_pre.stdout.decode("utf-8")) == {}

        events = _telemetry_events(state_dir)
        hosts = {
            event.get("host")
            for event in events
            if event.get("event_type") == "hook_event"
        }
        assert {"claude", "codex"} <= hosts
    finally:
        daemon.stop()


# ---------------------------------------------------------------------------
# 11. Bounded concurrency (no head-of-line blocking)
# ---------------------------------------------------------------------------


def test_bounded_concurrency_has_no_head_of_line_blocking(
    tmp_path: Path,
) -> None:
    cfg = _cfg(tmp_path, mode="active")
    daemon = UserPluginDaemon(cfg, max_workers=4)
    daemon.start_background()
    try:
        _send_wire(
            daemon.address,
            "claude",
            _claude_event("Stop", "conc-a", event_id="conc-a-0"),
        )
        _send_wire(
            daemon.address,
            "claude",
            _claude_event("Stop", "conc-b", event_id="conc-b-0"),
        )
        mgr = daemon.session_manager
        scope_a = mgr._scopes[
            ("claude", DEFAULT_RUN_ID, "conc-a", "main", 0)
        ]
        original = scope_a.adapter.handle_bound
        started = threading.Event()

        def _slow(bound: Any, data: Any) -> Receipt:
            started.set()
            time.sleep(0.6)
            return original(bound, data)

        scope_a.adapter.handle_bound = _slow  # type: ignore[method-assign]

        holder: dict[str, Any] = {}

        def _call_a() -> None:
            holder["a"] = _send_wire(
                daemon.address,
                "claude",
                _claude_event("Stop", "conc-a", event_id="conc-a-1"),
            )

        thread = threading.Thread(target=_call_a, daemon=True)
        thread.start()
        assert started.wait(timeout=2.0)

        t0 = time.monotonic()
        response_b = _send_wire(
            daemon.address,
            "claude",
            _claude_event("Stop", "conc-b", event_id="conc-b-1"),
        )
        elapsed_b = time.monotonic() - t0
        assert elapsed_b < 0.3
        assert thread.is_alive()
        assert response_b["body"]["output"] == {}
        assert response_b["delivery_ids"] == []

        thread.join(timeout=3.0)
        assert not thread.is_alive()
        assert holder["a"]["body"]["output"] == {}
        assert holder["a"]["delivery_ids"] == []
    finally:
        daemon.stop()


# ---------------------------------------------------------------------------
# 12. Daemon exception isolation (fail-open)
# ---------------------------------------------------------------------------


def test_daemon_exception_isolation_fails_open(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    cfg = _cfg(tmp_path, mode="active")
    daemon = UserPluginDaemon(cfg, max_workers=4)
    daemon.start_background()
    try:
        _send_wire(
            daemon.address,
            "claude",
            _claude_event("Stop", "err-sess", event_id="err-0"),
        )
        mgr = daemon.session_manager
        scope = mgr._scopes[
            ("claude", DEFAULT_RUN_ID, "err-sess", "main", 0)
        ]
        original = scope.adapter.handle_bound

        def _explode(_bound: Any, _data: Any) -> Any:
            raise RuntimeError("boom")

        scope.adapter.handle_bound = _explode  # type: ignore[method-assign]
        marker = "SECRET_PROMPT_MARKER_123"
        response = _send_wire(
            daemon.address,
            "claude",
            _claude_event(
                "UserPromptSubmit",
                "err-sess",
                event_id="err-1",
                extra_payload={"prompt": marker, "cwd": str(tmp_path)},
            ),
        )
        assert response["body"] == {"output": {}}
        assert response["delivery_ids"] == []

        text = _telemetry_text(state_dir)
        assert marker not in text
        events = _telemetry_events(state_dir)
        fail_opens = [
            event
            for event in events
            if event.get("event_type") == "fail_open"
        ]
        assert any(
            event.get("fail_open_reason") == "daemon_error:RuntimeError"
            for event in fail_opens
        )

        status = send_control_request(state_dir, "status")
        assert status["body"]["ok"] is True

        scope.adapter.handle_bound = original  # type: ignore[method-assign]
        again = _send_wire(
            daemon.address,
            "claude",
            _claude_event("Stop", "err-sess", event_id="err-2"),
        )
        assert again["body"]["output"] == {}
        ping = send_control_request(state_dir, "ping")
        assert ping["body"]["ok"] is True
    finally:
        daemon.stop()


# ---------------------------------------------------------------------------
# 13. Listener backlog=64 & optional event_enricher hook
# ---------------------------------------------------------------------------


def test_daemon_uses_backlog_64_and_event_enricher_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.harness.user_plugin.daemon as daemon_mod

    seen_backlogs: list[Any] = []
    real_listener = daemon_mod.Listener

    def _spy_listener(*args: Any, **kwargs: Any) -> Any:
        seen_backlogs.append(kwargs.get("backlog"))
        return real_listener(*args, **kwargs)

    monkeypatch.setattr(daemon_mod, "Listener", _spy_listener)

    cfg = _cfg(tmp_path, mode="active")
    daemon = UserPluginDaemon(cfg, max_workers=2)
    daemon.start_background()
    try:
        assert seen_backlogs == [64]
    finally:
        daemon.stop()

    seen_payloads: list[dict[str, Any]] = []

    def _enricher(
        host: str, event: dict[str, Any], scope: Any
    ) -> dict[str, Any]:
        scope.facts["seen"] = scope.facts.get("seen", 0) + 1
        updated = dict(event)
        updated["trusted_facts"] = {"count": scope.facts["seen"]}
        return updated

    mgr = SessionManager(cfg, environ={}, event_enricher=_enricher)
    mgr.handle_wire_request("claude", _claude_event("Stop", "enrich-s"))
    scope = mgr._scopes[("claude", DEFAULT_RUN_ID, "enrich-s", "main", 0)]
    orig_handle = scope.adapter.handle_bound

    def _capture(bound: Any, data: Any) -> Receipt:
        seen_payloads.append(dict(data))
        return orig_handle(bound, data)

    scope.adapter.handle_bound = _capture  # type: ignore[method-assign]
    mgr.handle_wire_request(
        "claude", _claude_event("Stop", "enrich-s", event_id="enrich-2")
    )
    assert scope.facts == {"seen": 2}
    assert seen_payloads[-1]["trusted_facts"] == {"count": 2}
