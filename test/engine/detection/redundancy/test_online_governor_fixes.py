"""Regression tests for Track 1 core online governance & shell-effect fixes."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.balance.lightweight_loop import LightweightBalanceLoop
from src.engine.balance.live_repeat_command import classify_command_side_effect
from src.engine.detection.redundancy.check_evidence import check_results
from src.engine.detection.redundancy.ineff_candidates import _near_name
from src.engine.detection.redundancy.online_engine import (
    DetectionHit,
    OnlineDetectionSession,
)
from src.engine.detection.redundancy.online_governor import (
    OnlineGovernor,
    WriteEvidence,
    is_proven_readonly_shell,
)
from src.engine.detection.redundancy.online_policy import (
    STAGE2_DEFAULT_ACTIONS,
    AblationArm,
    BehaviorMajorClass,
    InterventionAction,
    NormalizedSubtype,
    OnlinePolicyConfig,
)
from src.engine.detection.redundancy.online_runtime import build_stage25_policy
from src.engine.detection.redundancy.request_detection import RQ1Detector
from src.engine.modeling.observation.records import (
    PendingCall,
    ReplayEvent,
    TraceBundle,
)
from src.engine.semantics.shell_effects import _DEFAULT_READ_ONLY_HEADS

TID = "t-fixes"
ACTOR = "actor-1"
HOST_CAPS = frozenset({"pre_tool_deny", "prompt_context", "in_flight_cancel"})


def _make_call(
    call_id: str,
    tool_name: str,
    arguments: dict,
    *,
    message_index: int = 1,
    call_index: int = 0,
) -> PendingCall:
    return PendingCall(
        trace_id=TID,
        call_id=call_id,
        original_call_id=None,
        message_index=message_index,
        call_index=call_index,
        tool_name_raw=tool_name,
        arguments_raw=json.dumps(arguments),
        arguments=arguments,
        argument_status="valid",
    )


def _make_governor(
    *,
    calls: tuple[PendingCall, ...] = (),
    events: tuple[ReplayEvent, ...] = (),
    policy: OnlinePolicyConfig | None = None,
    host: str = "claude",
    balance: LightweightBalanceLoop | None = None,
    audit_path: Path | None = None,
) -> tuple[OnlineGovernor, OnlineDetectionSession]:
    trace = TraceBundle(
        trace_id=TID,
        source="github",
        channel="test",
        dialect="entire-claude",
        cwd="/repo",
        path_platform="posix",
        calls=calls,
        events=events,
    )
    cfg = policy or OnlinePolicyConfig(
        ablation_arm=AblationArm.FULL,
        subtype_actions=dict(STAGE2_DEFAULT_ACTIONS),
    )
    session = OnlineDetectionSession(
        offline_graph_context(trace),
        session_id=TID,
        policy=cfg,
        detector=RQ1Detector(mode="structure-only"),
    )
    governor = OnlineGovernor(
        session,
        policy=cfg,
        host_capabilities=HOST_CAPS,
        balance=balance if balance is not None else LightweightBalanceLoop(),
        scope=(host, "run", TID, ACTOR, 0),
        audit_jsonl_path=audit_path,
    )
    return governor, session


def _prompt_event(text: str = "Inspect and fix the code.") -> ReplayEvent:
    return ReplayEvent(
        event_id="p0",
        trace_id=TID,
        order_key=(0,),
        kind="message",
        role="user",
        origin="human",
        content=text,
        visible_text=text,
    )


def _call_event(
    call: PendingCall,
    order: int,
    *,
    step_id: str | None = None,
    step_tool_calls: int | None = None,
) -> ReplayEvent:
    source_ref: dict[str, object] = {}
    if step_id is not None:
        source_ref["decision_batch_id"] = step_id
        source_ref["model_decision_id"] = step_id
    if step_tool_calls is not None:
        source_ref["step_tool_calls"] = step_tool_calls
    return ReplayEvent(
        event_id=f"{call.call_id}-call",
        trace_id=TID,
        order_key=(order,),
        kind="tool_call",
        call_id=call.call_id,
        tool_name_raw=call.tool_name_raw,
        arguments=call.arguments,
        argument_status="valid",
        source_ref=source_ref,
    )


def _result_event(
    call_id: str,
    order: int,
    *,
    status: str = "success",
    content: str = "ok",
    step_id: str | None = None,
) -> ReplayEvent:
    source_ref: dict[str, object] = {"content": content}
    if step_id is not None:
        source_ref["decision_batch_id"] = step_id
        source_ref["model_decision_id"] = step_id
    return ReplayEvent(
        event_id=f"{call_id}-res",
        trace_id=TID,
        order_key=(order, 1),
        kind="tool_result",
        call_id=call_id,
        status=status,
        content=content,
        source_ref=source_ref,
    )


# ---------------------------------------------------------------------------
# 1. P0: Balance inverted if/else in _apply_result_evidence
# ---------------------------------------------------------------------------


def test_balance_not_wiped_on_benign_read_but_fenced_on_uncertain_write():
    balance = MagicMock(spec=LightweightBalanceLoop)
    call_read = _make_call("c1", "Read", {"file_path": "/repo/a.py"})
    ev_prompt = _prompt_event()
    ev_call = _call_event(call_read, 1)
    governor, _ = _make_governor(
        calls=(call_read,), events=(ev_prompt, ev_call), balance=balance
    )
    governor.handle_lifecycle_event(ev_prompt)
    governor.handle_pre_tool_call(
        turn_id="t1",
        attempt_id="a1",
        call=call_read,
        event=ev_call,
        tool_name="Read",
        tool_input={"file_path": "/repo/a.py"},
        cwd="/repo",
        is_final_deliverable=False,
        path_platform="posix",
    )

    # Benign read -> evidence.outcome == "none" -> executed is False -> NO wipe!
    evidence = governor._apply_result_evidence(
        attempt_id="a1",
        event=_result_event("c1", 1),
        mutated_paths=(),
        succeeded=True,
        cwd="/repo",
        path_platform="posix",
        proof_facts=None,
    )
    assert evidence.outcome == "none"
    balance.invalidate_targets.assert_not_called()

    # Uncertain failed write -> evidence.outcome == "unknown", succeeded=False -> executed is None -> MUST fence!
    call_shell = _make_call("c2", "Bash", {"command": "python build.py"})
    ev_shell = _call_event(call_shell, 2)
    governor.handle_pre_tool_call(
        turn_id="t1",
        attempt_id="a2",
        call=call_shell,
        event=ev_shell,
        tool_name="Bash",
        tool_input={"command": "python build.py"},
        cwd="/repo",
        is_final_deliverable=False,
        path_platform="posix",
    )
    uncertain = governor._apply_result_evidence(
        attempt_id="a2",
        event=_result_event("c2", 2, status="error"),
        mutated_paths=None,
        succeeded=False,
        cwd="/repo",
        path_platform="posix",
        proof_facts=None,
    )
    assert uncertain.outcome == "unknown"
    balance.invalidate_targets.assert_called_once_with(TID, None)


# ---------------------------------------------------------------------------
# 2. P0: Discarded _evaluate_v3_post_guides on denied calls
# ---------------------------------------------------------------------------


def test_standalone_denied_call_does_not_waste_v3_post_guide_eval():
    policy = build_stage25_policy("W1-MATURE-V29")
    c1 = _make_call("c1", "Read", {"file_path": "/repo/a.py"})
    c2 = _make_call("c2", "Bash", {"command": "pytest -q"})
    p0 = _prompt_event("Inspect a.py. Do not run any tests.")
    e1 = _call_event(c1, 1, step_id="step-1")
    e2 = _call_event(c2, 2, step_id="step-2")
    governor, session = _make_governor(
        calls=(c1, c2), events=(p0, e1, e2), policy=policy
    )
    client = MagicMock()
    session.attach_semantics(
        SimpleNamespace(f6_client=client, deadline=lambda: float("inf"))
    )
    governor.handle_lifecycle_event(p0)

    # Complete step-1 so calls_recorded > 0.
    assert governor.handle_pre_tool_call(
        turn_id="t1",
        attempt_id="c1",
        call=c1,
        event=e1,
        tool_name="Read",
        tool_input=c1.arguments,
        cwd="/repo",
        is_final_deliverable=False,
        path_platform="posix",
    ).allow_execution is True
    governor.handle_post_tool_result(
        turn_id="t1",
        event=_result_event("c1", 1),
        call_succeeded=True,
        tool_name="Read",
        tool_input=c1.arguments,
        cwd="/repo",
        path_platform="posix",
    )
    calls_before = client.verify_json.call_count

    # Deny standalone step-2 (no executed sibling in step-2).
    denied = governor.handle_pre_tool_call(
        turn_id="t1",
        attempt_id="c2",
        call=c2,
        event=e2,
        tool_name="Bash",
        tool_input=c2.arguments,
        cwd="/repo",
        is_final_deliverable=False,
        path_platform="posix",
    )
    assert denied.allow_execution is False
    assert client.verify_json.call_count == calls_before
    assert governor.drain_pending_denied_post_guides() == []


def test_denied_sibling_post_guide_is_queued_and_flushed_not_discarded():
    policy = build_stage25_policy("W1-MATURE-V27")
    c1 = _make_call("c1", "write", {"file_path": "src/job.py", "content": "x"})
    c2 = _make_call("c2", "pwsh", {"command": "npm test"})
    c3 = _make_call("c3", "read", {"file_path": "src/job.py"})
    p0 = _prompt_event("Describe the worker. Do not run any tests.")
    e1 = _call_event(c1, 1, step_id="step-1", step_tool_calls=2)
    e2 = _call_event(c2, 2, step_id="step-1", step_tool_calls=2)
    e3 = _call_event(c3, 3, step_id="step-2")
    governor, session = _make_governor(
        calls=(c1, c2, c3), events=(p0, e1, e2, e3), policy=policy, host="dsh"
    )

    class _StubClient:
        def verify_json(self, prompt, parse, *, reasoning):
            return parse(json.dumps({"kind": "answer", "first": ""}))

    session.attach_semantics(
        SimpleNamespace(f6_client=_StubClient(), deadline=lambda: float("inf"))
    )
    governor.handle_lifecycle_event(p0)

    governor._step_sizes["step-1"] = 2
    assert governor.handle_pre_tool_call(
        turn_id="t1",
        attempt_id="c1",
        call=c1,
        event=e1,
        tool_name="write",
        tool_input=c1.arguments,
        cwd="/repo",
        is_final_deliverable=False,
        path_platform="posix",
    ).allow_execution is True
    assert governor.handle_post_tool_result(
        turn_id="t1",
        event=_result_event("c1", 1, content="Created file", step_id="step-1"),
        call_succeeded=True,
        tool_name="write",
        tool_input=c1.arguments,
        cwd="/repo",
        path_platform="posix",
    ) == []

    # Second call in step-1 is denied -> settles step-1 and queues guide!
    denied = governor.handle_pre_tool_call(
        turn_id="t1",
        attempt_id="c2",
        call=c2,
        event=e2,
        tool_name="pwsh",
        tool_input=c2.arguments,
        cwd="/repo",
        is_final_deliverable=False,
        path_platform="posix",
    )
    assert denied.allow_execution is False

    # The queued guide is delivered on the next handle_post_tool_result!
    governor.handle_pre_tool_call(
        turn_id="t1",
        attempt_id="c3",
        call=c3,
        event=e3,
        tool_name="read",
        tool_input=c3.arguments,
        cwd="/repo",
        is_final_deliverable=False,
        path_platform="posix",
    )
    flushed = governor.handle_post_tool_result(
        turn_id="t1",
        event=_result_event("c3", 3, content="x", step_id="step-2"),
        call_succeeded=True,
        tool_name="read",
        tool_input=c3.arguments,
        cwd="/repo",
        path_platform="posix",
    )
    assert any(
        d.audit.reason_code == "v23_unasked_edit" and d.payload is not None
        for d in flushed
    )


# ---------------------------------------------------------------------------
# 3. P0: Codex shell alias blind spot (exec_command / shell_command + cmd)
# ---------------------------------------------------------------------------


def test_codex_shell_aliases_readonly_and_check_evidence():
    assert is_proven_readonly_shell("exec_command", {"cmd": "ls -la /repo"}) is True
    assert is_proven_readonly_shell("shell_command", {"command": "cat /repo/a.py"}) is True
    assert is_proven_readonly_shell("shell", {"cmd": "rg -n main src"}) is True
    assert is_proven_readonly_shell("exec_command", {"cmd": "rm /repo/a.py"}) is False
    assert is_proven_readonly_shell("shell_command", {"cmd": "cat a.py > b.py"}) is False

    # Empty write targets -> no spurious global ProofIndex fence bump.
    assert (
        OnlineGovernor._pre_write_targets(
            None, "exec_command", {"cmd": "cat /repo/a.py"}
        )
        == frozenset()
    )
    assert (
        OnlineGovernor._pre_write_targets(
            None, "shell_command", {"command": "ls -la /repo"}
        )
        == frozenset()
    )

    # check_results recognizes Codex exec_command/shell_command + cmd arg.
    pytest_res = check_results(
        "exec_command",
        {"cmd": "pytest -q"},
        "3 passed in 0.12s",
        True,
    )
    assert len(pytest_res) == 1
    assert pytest_res[0].kind == "behavior"
    assert pytest_res[0].status == "pass"

    ruff_res = check_results(
        "shell_command",
        {"command": "ruff check src"},
        "All checks passed!",
        True,
    )
    assert len(ruff_res) == 1
    assert ruff_res[0].kind == "static"
    assert ruff_res[0].status == "pass"


def test_codex_exec_command_registers_verified_pass_in_staged_levers():
    policy = build_stage25_policy("W1-MATURE-V29")
    c1 = _make_call("c1", "apply_patch", {"patch": "*** Begin Patch\n*** Update File: src/app.py\n@@\n-1\n+2\n*** End Patch"})
    c2 = _make_call("c2", "exec_command", {"cmd": "pytest -q"})
    p0 = _prompt_event("Update src/app.py and run pytest.")
    e1 = _call_event(c1, 1, step_id="s1")
    e2 = _call_event(c2, 2, step_id="s2")
    governor, _ = _make_governor(
        calls=(c1, c2), events=(p0, e1, e2), policy=policy, host="codex"
    )
    governor.handle_lifecycle_event(p0)

    governor._record_v2_progress_step(
        low_tool="apply_patch",
        input_map=c1.arguments,
        norm_path="src/app.py",
        success=True,
        model_decision_id="s1",
        decision_batch_id="s1",
        output_text="Updated src/app.py",
        cwd="/repo",
    )
    governor._record_v2_progress_step(
        low_tool="exec_command",
        input_map=c2.arguments,
        norm_path=None,
        success=True,
        model_decision_id="s2",
        decision_batch_id="s2",
        output_text="4 passed in 0.25s",
        cwd="/repo",
    )
    assert governor._staged_levers is not None
    assert governor._staged_levers.finish is not None
    assert governor._staged_levers.finish.has_verified_pass_after_edit() is True


# ---------------------------------------------------------------------------
# 4. P1: Transient ROLE_F6 timeout must not burn finish checks
# ---------------------------------------------------------------------------


def test_staged_finish_transient_timeout_does_not_burn_record_answer():
    policy = build_stage25_policy("W1-MATURE-V29")
    p0 = _prompt_event("Fix src/app.py.")
    governor, session = _make_governor(events=(p0,), policy=policy)
    governor.handle_lifecycle_event(p0)

    governor._record_v2_progress_step(
        low_tool="write",
        input_map={"file_path": "/repo/src/app.py", "content": "x = 1\n"},
        norm_path="/repo/src/app.py",
        success=True,
        model_decision_id="s1",
        decision_batch_id="s1",
        output_text="Created file",
        cwd="/repo",
    )
    governor._record_v2_progress_step(
        low_tool="bash",
        input_map={"command": "pytest -q"},
        norm_path=None,
        success=True,
        model_decision_id="s2",
        decision_batch_id="s2",
        output_text="2 passed in 0.1s",
        cwd="/repo",
    )

    class _FlakyTimeoutClient:
        def __init__(self) -> None:
            self.calls = 0

        def verify_json(self, prompt, parse, *, reasoning):
            self.calls += 1
            if self.calls == 1:
                raise TimeoutError("deepseek timed out")
            return parse(
                json.dumps(
                    {
                        "items": [
                            {
                                "need": "Fix src/app.py",
                                "status": "met",
                                "evidence": "src/app.py",
                                "check": 1,
                            }
                        ]
                    }
                )
            )

    client = _FlakyTimeoutClient()
    session.attach_semantics(
        SimpleNamespace(f6_client=client, deadline=lambda: float("inf"))
    )

    assert governor._staged_levers is not None
    assert governor._staged_levers.finish is not None
    assert governor._staged_levers.finish_due() is True

    # First call hits TimeoutError -> must NOT burn _semantic_used or lock edit!
    first = governor._staged_finish_reminder(
        event=_result_event("c2", 2), call_id="c2"
    )
    assert first is None
    assert governor._staged_levers.finish._semantic_used == 0
    assert governor._staged_levers.finish_due() is True

    # Second call succeeds and emits the finish reminder!
    second = governor._staged_finish_reminder(
        event=_result_event("c3", 3), call_id="c3"
    )
    assert second is not None
    assert second.reason_code == "v23_finish"
    assert governor._staged_levers.finish._semantic_used == 1


# ---------------------------------------------------------------------------
# 5. P1: Duplicate _staged_finish_reminder, failed mutating shell
#        _write_mutation_seq, sed -i F.4/F.1 suppression, Bash pytest copy
# ---------------------------------------------------------------------------


def test_staged_finish_reminder_called_at_most_once_per_post_guide(monkeypatch):
    policy = build_stage25_policy("W1-MATURE-V29")
    c1 = _make_call("c1", "write", {"file_path": "/repo/src/app.py", "content": "x"})
    c2 = _make_call("c2", "bash", {"command": "pytest -q"})
    p0 = _prompt_event("Fix src/app.py.")
    e1 = _call_event(c1, 1, step_id="s1")
    e2 = _call_event(c2, 2, step_id="s2")
    governor, _ = _make_governor(
        calls=(c1, c2), events=(p0, e1, e2), policy=policy
    )
    governor.handle_lifecycle_event(p0)

    count = 0

    def _spy(*, event, call_id):
        nonlocal count
        count += 1
        return None

    monkeypatch.setattr(governor, "_staged_finish_reminder", _spy)
    governor._evaluate_v3_post_guides(
        turn_id="t1",
        event=_result_event("c1", 1, step_id="s1"),
        attempt_id="c1",
        tool_name="write",
        tool_input=c1.arguments,
        cwd="/repo",
        path_platform="posix",
        proof_facts=None,
        call_succeeded=True,
        allow_emit=True,
    )
    assert count <= 1


def test_failed_mutating_shell_bumps_write_mutation_seq():
    c1 = _make_call("c1", "Bash", {"command": "sed -i 's/a/b/' src/app.py && false"})
    c2 = _make_call("c2", "Bash", {"command": "pytest -q"})
    e1 = _call_event(c1, 1)
    e2 = _call_event(c2, 2)
    p0 = _prompt_event()
    governor, _ = _make_governor(calls=(c1, c2), events=(p0, e1, e2))
    governor.handle_lifecycle_event(p0)
    governor.handle_pre_tool_call(
        turn_id="t1",
        attempt_id="a1",
        call=c1,
        event=e1,
        tool_name="Bash",
        tool_input=c1.arguments,
        cwd="/repo",
        is_final_deliverable=False,
        path_platform="posix",
    )
    seq_before = governor._write_mutation_seq
    tool = governor._session_attempt_tool("a1")
    assert tool is not None
    governor._record_shell_a1_result(
        registration=governor._pre_registrations["a1"],
        tool=tool,
        succeeded=False,
        write_evidence=WriteEvidence(outcome="unknown", paths=None, source="test"),
    )
    assert governor._write_mutation_seq == seq_before + 1

    # Failed read-only pytest must NOT bump _write_mutation_seq.
    governor.handle_pre_tool_call(
        turn_id="t1",
        attempt_id="a2",
        call=c2,
        event=e2,
        tool_name="Bash",
        tool_input=c2.arguments,
        cwd="/repo",
        is_final_deliverable=False,
        path_platform="posix",
    )
    tool2 = governor._session_attempt_tool("a2")
    assert tool2 is not None
    governor._record_shell_a1_result(
        registration=governor._pre_registrations["a2"],
        tool=tool2,
        succeeded=False,
        write_evidence=WriteEvidence(outcome="unknown", paths=None, source="test"),
    )
    assert governor._write_mutation_seq == seq_before + 1


@pytest.mark.parametrize("host,tool", [("claude", "Bash"), ("codex", "exec_command")])
def test_sed_in_place_suppresses_f4_and_f1_lookup_reminders(host, tool):
    args = {"cmd": "sed -i 's/foo/bar/' file.py"} if tool == "exec_command" else {"command": "sed -i 's/foo/bar/' file.py"}
    c1 = _make_call("c1", tool, args)
    p0 = _prompt_event("Replace foo with bar in file.py.")
    e1 = _call_event(c1, 1)
    governor, _ = _make_governor(
        calls=(c1,), events=(p0, e1), policy=OnlinePolicyConfig(), host=host
    )
    governor.handle_lifecycle_event(p0)
    governor.handle_pre_tool_call(
        turn_id="t1",
        attempt_id="c1",
        call=c1,
        event=e1,
        tool_name=tool,
        tool_input=args,
        cwd="/repo",
        is_final_deliverable=False,
        path_platform="posix",
    )
    for subtype in ("F.4", "F.1"):
        hit = DetectionHit(
            unit_id="u1",
            node_id="n1",
            call_id="c1",
            subtype=NormalizedSubtype(
                subtype, subtype, BehaviorMajorClass.LOW_EFFICIENCY
            ),
            kind="detour:v1",
            category="inefficiency",
            decided_by="structural",
            rationale="shell command",
            stage="post",
        )
        decision = governor._deliver_hit(hit, turn_id="t1")
        assert decision.action is InterventionAction.OBSERVE_ONLY
        assert decision.payload is None


def test_repeat_bash_pytest_a1_message_says_command_not_read():
    c_pytest = _make_call("c1", "Bash", {"command": "pytest -q"})
    c_read = _make_call("c2", "Read", {"file_path": "/repo/a.py"})
    p0 = _prompt_event()
    e1 = _call_event(c_pytest, 1)
    e2 = _call_event(c_read, 2)
    governor, _ = _make_governor(
        calls=(c_pytest, c_read),
        events=(p0, e1, e2),
        policy=OnlinePolicyConfig(),
    )
    governor.handle_lifecycle_event(p0)
    for call, ev in ((c_pytest, e1), (c_read, e2)):
        governor.handle_pre_tool_call(
            turn_id="t1",
            attempt_id=call.call_id,
            call=call,
            event=ev,
            tool_name=call.tool_name_raw,
            tool_input=call.arguments,
            cwd="/repo",
            is_final_deliverable=False,
            path_platform="posix",
        )

    a1_pytest = DetectionHit(
        unit_id="u1",
        node_id="n1",
        call_id="c1",
        subtype=NormalizedSubtype("A.1", "A.1", BehaviorMajorClass.REDUNDANCY),
        kind="repeat",
        category="redundancy",
        decided_by="structural",
        rationale="repeat pytest",
        stage="post",
    )
    d_pytest = governor._deliver_hit(a1_pytest, turn_id="t1")
    assert d_pytest.payload is not None
    assert "this read" not in d_pytest.payload.message
    assert "this command" in d_pytest.payload.message

    a1_read = DetectionHit(
        unit_id="u2",
        node_id="n2",
        call_id="c2",
        subtype=NormalizedSubtype("A.1", "A.1", BehaviorMajorClass.REDUNDANCY),
        kind="repeat",
        category="redundancy",
        decided_by="structural",
        rationale="repeat read",
        stage="post",
    )
    d_read = governor._deliver_hit(a1_read, turn_id="t1")
    assert d_read.payload is not None
    assert "this read" in d_read.payload.message


# ---------------------------------------------------------------------------
# 6. P1: Unsafe read-only shell allowlist in shell_effects & live_repeat_command
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        "find . -delete",
        "find /tmp -name '*.tmp' -delete",
        "find . -exec rm target +",
        "find . -execdir rm target +",
        "find . -ok rm target ';'",
        "find . -okdir rm target ';'",
        "find . -fprint out.txt",
        "find . -fprint0 out.txt",
        "find . -fprintf out.txt '%p'",
        "find . -fls out.txt",
        "sort -o out.txt in.txt",
        "sort --output out.txt in.txt",
        "sort --output=out.txt in.txt",
        "sort -uo out.txt in.txt",
    ],
)
def test_mutating_find_and_sort_flags_are_classified_as_writes(command):
    assert classify_command_side_effect(command) is True


@pytest.mark.parametrize(
    "command",
    [
        "find . -exec rm {} +",
        "find . -execdir rm {} +",
        "find . -ok rm {} ';'",
        "find . -okdir rm {} ';'",
        'bash -c "find . -delete"',
        'bash -c "sort -o out.txt in.txt"',
    ],
)
def test_mutating_find_and_sort_braced_or_wrapped_never_classified_readonly(command):
    assert classify_command_side_effect(command) is not False


def test_benign_find_sort_remain_readonly_and_date_is_excluded():
    assert classify_command_side_effect("find . -name '*.py'") is False
    assert classify_command_side_effect("sort -u in.txt") is False
    assert "date" not in _DEFAULT_READ_ONLY_HEADS
    assert classify_command_side_effect("date") is None


# ---------------------------------------------------------------------------
# 7. F821 NameError fix in ineff_candidates.py
# ---------------------------------------------------------------------------


def test_ineff_candidates_near_name_uses_sequence_matcher():
    assert _near_name("compute_totals_v1", "compute_totals_v2") is True
    assert _near_name("alpha_handler", "omega_writer") is False
