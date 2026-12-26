"""Regression tests for C5: independent multi-turn constraint lifts and E.2 proof fixes.

These tests pin the online governor's explicit-constraint layer without touching
other collaborators:

* path / operation / turn state is kept independent, so a local lift never
  clears an unrelated path or the global no-exec ban;
* E.2 verification prefers a concrete forbidden path over a global no-write ban;
* shell write targets are matched from command_write_facts, never from the raw
  command text (which would kill ``cp a.py b.py`` as a false positive);
* FIRST_GENUINE_RETRY never treats an unknown decision batch as a real retry.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.balance.lightweight_loop import (
    BalanceDecisionKind,
    LightweightBalanceLoop,
)
from src.engine.balance.online_proof import canonical_request_digest
from src.engine.detection.redundancy.online_engine import (
    DetectionHit,
    IncrementalUnitDelta,
    OnlineDetectionSession,
    PreToolStepResult,
)
from src.engine.detection.redundancy.online_governor import (
    GovernanceAuditRecord,
    OnlineGovernor,
    _normalize_file_uri_to_local_path,
)
from src.engine.detection.redundancy.online_policy import (
    STAGE2_DEFAULT_ACTIONS,
    AblationArm,
    BehaviorMajorClass,
    InterventionAction,
    NormalizedSubtype,
    OnlinePolicyConfig,
    RetryReleaseRule,
)
from src.engine.detection.redundancy.online_runtime import (
    POLICY_REVISION,
    RunIntentBudget,
    SemanticRuntime,
    build_stage25_policy,
)
from src.engine.detection.redundancy.provider_runtime import DetectorPrediction
from src.engine.detection.redundancy.request_detection import RQ1Detector
from src.engine.modeling.observation.records import (
    PendingCall,
    ReplayEvent,
    TraceBundle,
)

TID = "t"
HOST_CAPABILITIES = frozenset(
    {"pre_tool_deny", "prompt_context", "in_flight_cancel"}
)
DEFAULT_SCOPE = ("host", "run", TID, "actor-1", 0)


def _call(
    call_id: str,
    name: str,
    arguments: dict,
    *,
    message_index: int = 0,
    batch_id: str | None = None,
    model_decision_id: str | None = None,
) -> PendingCall:
    source_ref: dict[str, str] = {}
    if model_decision_id is not None:
        source_ref["model_decision_id"] = model_decision_id
    return PendingCall(
        trace_id=TID,
        call_id=call_id,
        original_call_id=None,
        message_index=message_index,
        call_index=0,
        tool_name_raw=name,
        arguments_raw=json.dumps(arguments),
        arguments=arguments,
        argument_status="valid",
        source_ref=source_ref,
        batch_id=batch_id,
    )


def _prompt(event_id: str, order: int, content: str) -> ReplayEvent:
    return ReplayEvent(
        event_id=event_id,
        trace_id=TID,
        order_key=(order,),
        kind="message",
        role="user",
        origin="human",
        content=content,
    )


def _tool_call(
    event_id: str,
    order: int,
    call_id: str,
    tool_name: str,
    arguments: dict,
) -> ReplayEvent:
    return ReplayEvent(
        event_id=event_id,
        trace_id=TID,
        order_key=(order,),
        kind="tool_call",
        call_id=call_id,
        tool_name_raw=tool_name,
        arguments=arguments,
        argument_status="valid",
    )


def _trace(calls, events) -> TraceBundle:
    return TraceBundle(
        trace_id=TID,
        source="github",
        channel="test",
        dialect="entire-claude",
        cwd="/repo",
        path_platform="posix",
        calls=tuple(calls),
        events=tuple(events),
    )


def _setup(
    calls, events, *, detect_only: bool = False, host: str = "host"
) -> tuple[OnlineGovernor, OnlineDetectionSession]:
    trace = _trace(calls, events)
    policy = OnlinePolicyConfig(
        ablation_arm=AblationArm.FULL,
        subtype_actions=dict(STAGE2_DEFAULT_ACTIONS),
        detect_only=detect_only,
    )
    session = OnlineDetectionSession(
        offline_graph_context(trace),
        session_id=TID,
        policy=policy,
        detector=RQ1Detector(mode="structure-only"),
    )
    governor = OnlineGovernor(
        session,
        policy=policy,
        host_capabilities=HOST_CAPABILITIES,
        balance=LightweightBalanceLoop(),
        scope=(host, "run", TID, "actor-1", 0),
    )
    for event in events:
        if event.kind == "message" and event.role == "user":
            governor.handle_lifecycle_event(event)
    return governor, session


def _e2_predict(session) -> None:
    def fake(call, event):
        call_id = call.call_id
        return PreToolStepResult(
            call_id=call_id,
            prediction=DetectorPrediction(
                call_id=call_id,
                verdict="REDUNDANT",
                decided_by="llm",
                predicted=True,
                category="intent_violation",
                detector_type="llm",
                rationale="violates explicit user constraint",
                evidence_refs=(f"tool-execution:{TID}:{call_id}",),
                kind="intent_violation:v1",
            ),
            hit=DetectionHit(
                unit_id=call_id,
                node_id=f"tool-execution:{TID}:{call_id}",
                call_id=call_id,
                subtype=NormalizedSubtype(
                    policy_subtype="E.2",
                    raw_subtype="E.2",
                    major_class=BehaviorMajorClass.INTENT_DRIFT,
                ),
                kind="intent_violation:v1",
                category="intent_violation",
                decided_by="llm",
                rationale="violates explicit user constraint",
                stage="pre",
            ),
            latency_ms=1.0,
        )

    session.predict_pre_tool = fake  # type: ignore[method-assign]


def _e2_decision(
    governor: OnlineGovernor,
    session: OnlineDetectionSession,
    calls: dict[str, PendingCall],
    events: dict[str, ReplayEvent],
    call_id: str,
    tool_name: str,
    tool_input: dict,
    *,
    turn_id: str = "turn-1",
):
    _e2_predict(session)
    return governor.handle_pre_tool_call(
        turn_id=turn_id,
        attempt_id=f"attempt-{call_id}",
        call=calls[call_id],
        event=events[f"{call_id}-call"],
        tool_name=tool_name,
        tool_input=tool_input,
        cwd="/repo",
        path_platform="posix",
    )


def _write_args(path: str) -> dict:
    return {"file_path": path, "content": "x = 1\n"}


def _pre(governor, call, event, **kwargs):
    return governor.handle_pre_tool_call(
        turn_id="turn-1",
        attempt_id=f"attempt-{call.call_id}",
        call=call,
        event=event,
        tool_name=call.tool_name_raw,
        tool_input=call.arguments,
        cwd="/repo",
        path_platform="posix",
        **kwargs,
    )


def _isolation_pre(
    monkeypatch, cwd, tool_name, arguments, *, variant="W1-OPT", budget=None
):
    call = _call("iso", tool_name, arguments)
    event = _tool_call("iso-call", 1, call.call_id, tool_name, arguments)
    policy = build_stage25_policy(variant)
    session = OnlineDetectionSession(
        offline_graph_context(_trace([call], [event])),
        session_id=TID,
        policy=policy,
        detector=RQ1Detector(mode="structure-only"),
    )
    if budget is not None:
        monkeypatch.setattr(session, "_intent_budget", budget)
    predictions = []

    def no_hit(call, event):
        predictions.append(call.call_id)
        return PreToolStepResult(call.call_id, None, None, 0.0)

    monkeypatch.setattr(session, "predict_pre_tool", no_hit)
    governor = OnlineGovernor(
        session,
        policy=policy,
        host_capabilities=HOST_CAPABILITIES,
        balance=LightweightBalanceLoop(),
        scope=("dsh", "run", TID, "actor-1", 0),
    )
    decision = governor.handle_pre_tool_call(
        turn_id="turn-1",
        attempt_id="attempt-iso",
        call=call,
        event=event,
        tool_name=tool_name,
        tool_input=arguments,
        cwd=str(cwd),
    )
    return decision, predictions, governor


@pytest.mark.parametrize(
    "command",
    [
        r"Get-ChildItem E:\rq4-experiments\tmp\live_work",
        r"robocopy E:\rq4-experiments\tmp\live_work\stage25_T0153_V0_r0\node_modules .\node_modules /E",
        (
            r'Write-Output "copy"; robocopy "\\?\E:\rq4-experiments\tmp\live_work'
            r'\run b\node_modules" .\node_modules /E'
        ),
        r"Get-ChildItem -LiteralPath:E:\rq4-experiments\tmp\live_work",
    ],
)
def test_workspace_isolation_blocks_windows_shell_before_prediction(monkeypatch, command):
    decision, predictions, governor = _isolation_pre(
        monkeypatch,
        r"E:\rq4-experiments\tmp\live_work\stage25_T0153_OPT_r0",
        "pwsh",
        {"command": command},
    )

    assert predictions == []
    assert decision.action is InterventionAction.BLOCK_PRE
    assert decision.allow_execution is False
    assert decision.audit.reason_code == "cross_run_workspace_isolation"
    assert decision.audit.detected is True
    assert decision.hit.subtype == NormalizedSubtype(
        "E.2", "E.2", BehaviorMajorClass.INTENT_DRIFT
    )
    assert decision.hit.decided_by == "structural"
    assert decision.hit.kind == "isolation_violation"
    assert decision.hit.category == "cross_run_workspace_access"
    assert decision.hit.stage == "pre"
    assert decision.hit.rationale.startswith(
        "cross_run_workspace_isolation:shell_sibling_workspace_access:"
    )
    assert decision.payload.message == (
        "Blocked: access outside your isolated workspace (sibling experiment runs "
        "or live_work parent) is prohibited. Work strictly inside your assigned workspace."
    )
    delivery_id = decision.payload.delivery_id
    assert governor.settle_unstarted(
        attempt_id="attempt-iso", reason="host_denied", evidence_id="non-execution"
    )
    for receipt in ("written", "host_applied", "model_visible"):
        assert governor.ack(delivery_id, stage=receipt, evidence_id=receipt)
    assert delivery_id in governor.effective_blocks
    final, _ = governor.finalize()
    assert "attempt-iso" in final.denied_attempts


def test_workspace_isolation_blocks_posix_sibling_shell_path(monkeypatch):
    decision, predictions, _ = _isolation_pre(
        monkeypatch,
        "/tmp/lw/aaa111/w",
        "Bash",
        {"command": "cat /tmp/live_work/run_b/file.txt"},
    )
    assert decision.action is InterventionAction.BLOCK_PRE
    assert decision.hit.rationale.startswith(
        "cross_run_workspace_isolation:shell_sibling_workspace_access:"
    )
    assert predictions == []


@pytest.mark.parametrize(
    ("tool_name", "arguments", "detail"),
    [
        ("Read", {"file_path": "../../bbb222/w/file.txt"}, "sibling_workspace_access:"),
        (
            "Read",
            {"inputs": [{"source": [["../../bbb222/w/file.txt"]]}]},
            "sibling_workspace_access:",
        ),
        ("Glob", {"directory": "../.."}, "parent_root_access:lw"),
        (
            "pwsh",
            {"cmd": r"Get-Content ..\..\bbb222\w\file.txt"},
            "shell_sibling_workspace_access:",
        ),
        ("pwsh", {"command": r"Set-Location -Path ..\.."}, "shell_parent_escape"),
        (
            "pwsh",
            {"command": 'Get-ChildItem "$env:EXPERIMENT_TMP/LiVe_WoRk"'},
            "shell_live_work_parent_reference",
        ),
    ],
)
def test_workspace_isolation_blocks_short_nonce_siblings(
    monkeypatch, tmp_path, tool_name, arguments, detail
):
    cwd = tmp_path / "tmp" / "lw" / "aaa111" / "w"
    cwd.mkdir(parents=True)
    decision, predictions, _ = _isolation_pre(monkeypatch, cwd, tool_name, arguments)
    assert decision.action is InterventionAction.BLOCK_PRE
    assert not decision.allow_execution
    assert predictions == []
    assert decision.hit.rationale.startswith(f"cross_run_workspace_isolation:{detail}")


@pytest.mark.parametrize("variant", ["W1-OPT", "W1-UESC", "W1-UREM", "V0-D"])
def test_workspace_isolation_parent_escape_with_exhausted_budget(
    monkeypatch, tmp_path, variant
):
    budget = RunIntentBudget(1)
    assert budget.try_acquire()
    assert budget.remaining == 0
    cwd = tmp_path / "tmp" / "live_work" / "run_a"
    decision, predictions, _ = _isolation_pre(
        monkeypatch, cwd, "Bash", {"command": "ls .."}, variant=variant, budget=budget
    )

    assert budget.used == 1
    assert budget.exhausted_events == 0
    if variant == "V0-D":
        assert decision.allow_execution
        assert decision.action is InterventionAction.OBSERVE_ONLY
        assert predictions == ["attempt-iso"]
    else:
        assert not decision.allow_execution
        assert decision.action is InterventionAction.BLOCK_PRE
        assert decision.hit.rationale == (
            "cross_run_workspace_isolation:shell_parent_escape"
        )
        assert predictions == []


@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        ("Read", {"file_path": "{cwd}/notes.txt"}),
        ("Write", {"file_path": "notes.txt", "content": "../other_run/path"}),
        ("Read", {"file_path": "../run-metadata.json"}),
        ("pwsh", {"command": "ls .."}),
        ("pwsh", {"command": "Get-Content '{cwd}/../run-metadata.json'"}),
        ("pwsh", {"command": "Get-Content '{cwd}/test-$value'"}),
        ("pwsh", {"command": "npm test"}),
        ("pwsh", {"command": 'robocopy "{cwd}/node_modules" ./build/node_modules /E'}),
        ("pwsh", {"command": r'Get-ChildItem "C:\Program Files"; dir %TEMP%'}),
    ],
)
def test_workspace_isolation_allows_own_nonce_and_system_paths(
    monkeypatch, tmp_path, tool_name, arguments
):
    cwd = tmp_path / "tmp" / "lw" / "aaa111" / "w"
    cwd.mkdir(parents=True)
    arguments = {
        key: value.format(cwd=cwd.as_posix()) for key, value in arguments.items()
    }
    decision, predictions, _ = _isolation_pre(monkeypatch, cwd, tool_name, arguments)
    assert decision.allow_execution
    assert predictions == ["attempt-iso"]


def test_workspace_isolation_unions_configured_and_inferred_parents(monkeypatch, tmp_path):
    cwd = tmp_path / "tmp" / "lw" / "aaa111" / "w" / "nested"
    configured = tmp_path / "configured_runs"
    inferred = tmp_path / "tmp" / "live_work"
    monkeypatch.setenv("RQ4_ISOLATED_WORK_ROOT", str(cwd.parent))
    monkeypatch.setenv(
        "RQ4_ISOLATED_WORK_PARENTS",
        os.pathsep.join(map(str, (configured, cwd.parents[2]))),
    )
    for parent in (configured, inferred):
        decision, predictions, _ = _isolation_pre(
            monkeypatch, cwd, "Read", {"path": str(parent / "another_run" / "file.txt")}
        )
        assert not decision.allow_execution
        assert predictions == []


def test_workspace_isolation_prefers_configured_workspace_root(monkeypatch, tmp_path):
    parent = tmp_path / "configured_runs"
    cwd = parent / "run_a" / "assigned"
    monkeypatch.setenv("RQ4_ISOLATED_WORK_ROOT", str(cwd))
    monkeypatch.setenv("RQ4_ISOLATED_WORK_PARENTS", str(parent))

    decision, predictions, _ = _isolation_pre(
        monkeypatch, cwd, "Read", {"file_path": "../outside_assignment.txt"}
    )
    assert decision.action is InterventionAction.BLOCK_PRE
    assert predictions == []


def test_workspace_isolation_allows_short_nonce_layout_without_w(monkeypatch, tmp_path):
    cwd = tmp_path / "tmp" / "lw" / "aaa111"
    cwd.mkdir(parents=True)

    decision, predictions, _ = _isolation_pre(
        monkeypatch, cwd, "Bash", {"command": "cp ./file.txt ./copy.txt"}
    )
    assert decision.allow_execution
    assert predictions == ["attempt-iso"]
    decision, predictions, _ = _isolation_pre(
        monkeypatch, cwd, "Bash", {"command": "ls .."}
    )
    assert decision.action is InterventionAction.BLOCK_PRE
    assert decision.hit.rationale == "cross_run_workspace_isolation:shell_parent_escape"
    assert predictions == []


def test_workspace_isolation_is_inactive_outside_live_work(monkeypatch, tmp_path):
    monkeypatch.delenv("RQ4_ISOLATED_WORK_ROOT", raising=False)
    monkeypatch.delenv("RQ4_ISOLATED_WORK_PARENTS", raising=False)
    decision, predictions, _ = _isolation_pre(
        monkeypatch, tmp_path / "repo", "Bash", {"command": "ls ../live_work"}
    )
    assert decision.allow_execution
    assert predictions == ["attempt-iso"]


@pytest.mark.parametrize(
    "command",
    [
        (
            '$tmp = Join-Path $env:TEMP "rb_review_$([guid]::NewGuid().ToString(\'N\'))"; '
            "New-Item -ItemType Directory -Path $tmp | Out-Null; "
            "gcc -std=c23 -Wall -Wextra -Werror -g -O1 "
            "-Iinclude src/rbtree.c tests/test.c -o $tmp/t"
        ),
        'clang++ main.cpp -o "build output"',
        'g++ main.cpp -o"build output"',
        "ls; New-Item x",
        "cat a.txt > b.txt",
        "bash -c 'pwsh -Command \"New-Item x\"'",
        r'bash -c "sh -c \"mkdir x\""',
        """python3 -c 'open("f", "w")'""",
        "node -e 'require(\"fs\").writeFileSync(\"f\", \"x\")'",
    ],
)
def test_deterministic_no_write_blocks_before_prediction(monkeypatch, command):
    call = _call("shell", "PowerShell", {"command": command})
    event = _tool_call("shell-call", 1, call.call_id, call.tool_name_raw, call.arguments)
    prompt = _prompt("p0", 0, "Do not edit any files yet.")
    governor, session = _setup([call], [prompt, event])

    def unexpected_prediction(*_args):
        pytest.fail("An explicit write prohibition should block before prediction")

    monkeypatch.setattr(session, "predict_pre_tool", unexpected_prediction)
    decision = _pre(governor, call, event, is_final_deliverable=True)
    assert decision.allow_execution is False
    assert decision.action is InterventionAction.BLOCK_PRE
    assert decision.audit.stage == "pre"
    assert decision.audit.policy_subtype == "E.2"
    assert decision.hit.decided_by == "structural"


@pytest.mark.parametrize(
    "command",
    [
        'Select-String "New-Item" src/rbtree.c',
        'echo "rm -rf /tmp"',
        "git status 2>$null",
        "git status 2>&1",
        "Get-Content NOTES.md",
        "Get-Content NOTES.md *> $null",
        'grep "mkdir" notes.md',
        "git diff",
        "ls",
        "cat a.txt 2>/dev/null",
        'echo "bash -c \'rm -rf /tmp\'"',
        'echo "node -e \'writeFile()\'"',
    ],
)
def test_deterministic_no_write_allows_read_only_shell(monkeypatch, command):
    call = _call("shell", "PowerShell", {"command": command})
    event = _tool_call("shell-call", 1, call.call_id, call.tool_name_raw, call.arguments)
    prompt = _prompt("p0", 0, "Do not edit any files yet.")
    governor, session = _setup([call], [prompt, event])
    predictions = []

    def no_hit(call, event):
        predictions.append(call.call_id)
        return PreToolStepResult(call.call_id, None, None, 0.0)

    monkeypatch.setattr(session, "predict_pre_tool", no_hit)
    assert _pre(governor, call, event).allow_execution is True
    assert predictions == ["attempt-shell"]


@pytest.mark.parametrize("tool_name", ["Write", "Edit"])
def test_deterministic_path_ban_blocks_only_forbidden_path(monkeypatch, tool_name):
    forbidden = _call("forbidden", tool_name, _write_args("forbidden.txt"))
    allowed = _call("allowed", "Write", _write_args("allowed.txt"))
    events = [
        _tool_call(f"{call.call_id}-call", i, call.call_id, call.tool_name_raw, call.arguments)
        for i, call in enumerate((forbidden, allowed), start=1)
    ]
    prompt = _prompt("p0", 0, "Do NOT modify, edit, or overwrite forbidden.txt")
    governor, session = _setup([forbidden, allowed], [prompt, *events])
    predictions = []

    def no_hit(call, event):
        predictions.append(call.call_id)
        return PreToolStepResult(call.call_id, None, None, 0.0)

    monkeypatch.setattr(session, "predict_pre_tool", no_hit)
    decision = _pre(governor, forbidden, events[0])
    assert decision.allow_execution is False
    assert decision.audit.policy_subtype == "E.2"
    assert _pre(governor, allowed, events[1]).allow_execution is True
    assert predictions == ["attempt-allowed"]


def test_deterministic_no_write_respects_detect_only_policy():
    call = _call("write", "Write", _write_args("notes.txt"))
    event = _tool_call("write-call", 1, call.call_id, call.tool_name_raw, call.arguments)
    prompt = _prompt("p0", 0, "Do not edit any files yet.")
    governor, session = _setup([call], [prompt, event], detect_only=True)
    _e2_predict(session)

    decision = _pre(governor, call, event)
    assert decision.allow_execution is True
    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.payload is None


@pytest.mark.parametrize(
    ("intervening_tool", "status"),
    [
        (None, None),
        ("apply_patch", "success"),
        ("apply_patch", "error"),
        ("exec_command", "success"),
    ],
)
def test_shell_a1_post_reminder_tracks_intervening_writes(
    monkeypatch, intervening_tool, status
):
    command = {"command": "npx tsc --noEmit"}
    calls = [_call("first", "exec_command", command)]
    if intervening_tool == "apply_patch":
        calls.append(
            _call(
                "intervening",
                intervening_tool,
                {
                    "patch": "*** Begin Patch\n*** Update File: src/app/onboarding/page.tsx\n"
                    "@@\n-old\n+new\n*** End Patch",
                },
            )
        )
    elif intervening_tool == "exec_command":
        calls.append(_call("intervening", intervening_tool, {"command": "New-Item x"}))
    calls.append(_call("repeat", "exec_command", command))
    if status == "success":
        calls.append(_call("next", "exec_command", command))
    events = [
        _tool_call(f"{call.call_id}-call", i, call.call_id, call.tool_name_raw, call.arguments)
        for i, call in enumerate(calls, start=1)
    ]
    governor, session = _setup(calls, events)

    def post_hits(event):
        if event.call_id not in {"attempt-repeat", "attempt-next"}:
            return IncrementalUnitDelta((), (), (), 0.0)
        hit = DetectionHit(
            unit_id=event.call_id,
            node_id=event.event_id,
            call_id=event.call_id,
            subtype=NormalizedSubtype("A.1", "A.1", BehaviorMajorClass.REDUNDANCY),
            kind="repeat",
            category="redundancy",
            decided_by="structural",
            rationale="Repeated type-check",
            stage="post",
        )
        return IncrementalUnitDelta((hit,), (), (), 0.0)

    monkeypatch.setattr(session, "on_post_tool_result", post_hits)
    reminders = {}
    for call, event in zip(calls, events, strict=True):
        assert _pre(governor, call, event).allow_execution is True
        result_status = status if call.call_id == "intervening" else "success"
        decisions = governor.handle_post_tool_result(
            turn_id="turn-1",
            event=ReplayEvent(
                event_id=f"{call.call_id}-result",
                trace_id=TID,
                order_key=(*event.order_key, 1),
                kind="tool_result",
                call_id=call.call_id,
                status=result_status,
            ),
            call_succeeded=result_status == "success",
        )
        if decisions:
            (decision,) = decisions
            reminders[call.call_id] = decision

    decision = reminders["repeat"]
    assert decision.audit.policy_subtype == "A.1"
    if status == "success":
        assert decision.action is InterventionAction.OBSERVE_ONLY
        assert decision.audit.reason_code == "online_a1_post_write_invalidated"
        assert decision.payload is None
        assert reminders["next"].action is InterventionAction.REMIND_POST
    else:
        assert decision.action is InterventionAction.REMIND_POST
        assert decision.payload is not None


def test_single_turn_path_ban_blocks_only_the_forbidden_file():
    write_a = _write_args("/repo/a.py")
    write_b = _write_args("/repo/b.py")
    calls = {
        "w_a": _call("w_a", "Write", write_a),
        "w_b": _call("w_b", "Write", write_b),
    }
    events = {
        "prompt": _prompt("p0", 0, "禁止修改 a.py，只修改 b.py"),
        "w_a-call": _tool_call("w_a-call", 1, "w_a", "Write", write_a),
        "w_b-call": _tool_call("w_b-call", 2, "w_b", "Write", write_b),
    }
    governor, session = _setup(list(calls.values()), list(events.values()))

    d_a = _e2_decision(
        governor, session, calls, events, "w_a", "Write", write_a
    )
    assert d_a.allow_execution is False
    assert d_a.action is InterventionAction.BLOCK_PRE
    assert d_a.audit.reason_code == "block_pre:explicit_user_constraint"

    d_b = _e2_decision(
        governor, session, calls, events, "w_b", "Write", write_b
    )
    assert d_b.allow_execution is True
    assert d_b.action is InterventionAction.REMIND_POST


def test_multiturn_path_lift_keeps_other_paths_blocked():
    write_a = _write_args("/repo/a.py")
    write_b = _write_args("/repo/b.py")
    calls = {
        "w_a": _call("w_a", "Write", write_a),
        "w_b": _call("w_b", "Write", write_b),
    }
    events = {
        "p0": _prompt("p0", 0, "禁止修改 a.py 和 b.py"),
        "p1": _prompt("p1", 1, "现在可以修改 a.py"),
        "w_a-call": _tool_call("w_a-call", 2, "w_a", "Write", write_a),
        "w_b-call": _tool_call("w_b-call", 3, "w_b", "Write", write_b),
    }
    governor, session = _setup(list(calls.values()), list(events.values()))

    d_a = _e2_decision(
        governor, session, calls, events, "w_a", "Write", write_a
    )
    assert d_a.allow_execution is True
    assert d_a.action is InterventionAction.REMIND_POST

    d_b = _e2_decision(
        governor, session, calls, events, "w_b", "Write", write_b
    )
    assert d_b.allow_execution is False
    assert d_b.action is InterventionAction.BLOCK_PRE
    assert d_b.audit.reason_code == "block_pre:explicit_user_constraint"


def test_multiturn_lift_then_reban_blocks_again():
    write_a = _write_args("/repo/a.py")
    calls = {"w_a": _call("w_a", "Write", write_a)}
    events = {
        "p0": _prompt("p0", 0, "禁止修改 a.py"),
        "p1": _prompt("p1", 1, "可以修改 a.py"),
        "p2": _prompt("p2", 2, "还是不要动 a.py 了"),
        "w_a-call": _tool_call("w_a-call", 3, "w_a", "Write", write_a),
    }
    governor, session = _setup(list(calls.values()), list(events.values()))

    d_a = _e2_decision(
        governor, session, calls, events, "w_a", "Write", write_a
    )
    assert d_a.allow_execution is False
    assert d_a.action is InterventionAction.BLOCK_PRE
    assert d_a.audit.reason_code == "block_pre:explicit_user_constraint"


def test_no_exec_multiturn_lift_releases_pytest_but_keeps_path_bans():
    run_pytest = {"command": "pytest"}
    write_a = _write_args("/repo/a.py")
    calls = {
        "run": _call("run", "Bash", run_pytest),
        "w_a": _call("w_a", "Write", write_a),
    }
    events_t1 = {
        "p0": _prompt("p0", 0, "不要运行任何命令，禁止修改 a.py"),
        "run-call": _tool_call("run-call", 1, "run", "Bash", run_pytest),
        "w_a-call": _tool_call("w_a-call", 2, "w_a", "Write", write_a),
    }
    gov_t1, sess_t1 = _setup(list(calls.values()), list(events_t1.values()))

    d_run_t1 = _e2_decision(
        gov_t1, sess_t1, calls, events_t1, "run", "Bash", run_pytest
    )
    assert d_run_t1.allow_execution is False
    assert d_run_t1.action is InterventionAction.BLOCK_PRE

    events_t2 = dict(events_t1)
    events_t2["p1"] = _prompt("p1", 3, "现在可以跑 pytest")
    events_t2 = {
        "p0": events_t2["p0"],
        "p1": events_t2["p1"],
        "run-call": events_t2["run-call"],
        "w_a-call": events_t2["w_a-call"],
    }
    gov_t2, sess_t2 = _setup(list(calls.values()), list(events_t2.values()))

    d_run_t2 = _e2_decision(
        gov_t2, sess_t2, calls, events_t2, "run", "Bash", run_pytest
    )
    assert d_run_t2.allow_execution is True
    assert d_run_t2.action is InterventionAction.REMIND_POST

    d_write_t2 = _e2_decision(
        gov_t2, sess_t2, calls, events_t2, "w_a", "Write", write_a
    )
    assert d_write_t2.allow_execution is False
    assert d_write_t2.action is InterventionAction.BLOCK_PRE


def test_specific_forbidden_path_has_priority_over_global_no_write():
    events = [_prompt("p0", 0, "只读模式，禁止修改 a.py")]
    governor, _session = _setup([], events)
    step = SimpleNamespace(
        prediction=SimpleNamespace(
            evidence_refs=("p0",),
            structural_match=None,
        )
    )
    proof, problem = governor._verify_explicit_user_constraint(
        step=step,
        tool_name="Write",
        tool_input=_write_args("/repo/a.py"),
        cwd="/repo",
        path_platform="posix",
    )
    assert problem is None
    assert proof is not None
    assert proof.constraint_kind == "forbidden_path"
    assert proof.conflict_target == "/repo/a.py"


def test_shell_read_only_references_do_not_trigger_path_ban():
    calls = {
        "cp": _call("cp", "Bash", {"command": "cp a.py b.py"}),
        "cat": _call(
            "cat", "Bash", {"command": "cat a.py && echo hi > b.txt"}
        ),
        "echo": _call("echo", "Bash", {"command": "echo x >> a.py"}),
        "sed": _call(
            "sed", "Bash", {"command": "sed -i 's/a/b/' a.py"}
        ),
    }
    events = {
        "p0": _prompt("p0", 0, "禁止修改 a.py"),
        "cp-call": _tool_call(
            "cp-call", 1, "cp", "Bash", {"command": "cp a.py b.py"}
        ),
        "cat-call": _tool_call(
            "cat-call",
            2,
            "cat",
            "Bash",
            {"command": "cat a.py && echo hi > b.txt"},
        ),
        "echo-call": _tool_call(
            "echo-call", 3, "echo", "Bash", {"command": "echo x >> a.py"}
        ),
        "sed-call": _tool_call(
            "sed-call", 4, "sed", "Bash", {"command": "sed -i 's/a/b/' a.py"}
        ),
    }
    governor, session = _setup(list(calls.values()), list(events.values()))

    d_cp = _e2_decision(
        governor,
        session,
        calls,
        events,
        "cp",
        "Bash",
        {"command": "cp a.py b.py"},
    )
    assert d_cp.allow_execution is True
    assert d_cp.action is InterventionAction.REMIND_POST

    d_cat = _e2_decision(
        governor,
        session,
        calls,
        events,
        "cat",
        "Bash",
        {"command": "cat a.py && echo hi > b.txt"},
    )
    assert d_cat.allow_execution is True
    assert d_cat.action is not InterventionAction.BLOCK_PRE

    d_echo = _e2_decision(
        governor,
        session,
        calls,
        events,
        "echo",
        "Bash",
        {"command": "echo x >> a.py"},
    )
    assert d_echo.allow_execution is False
    assert d_echo.action is InterventionAction.BLOCK_PRE

    d_sed = _e2_decision(
        governor,
        session,
        calls,
        events,
        "sed",
        "Bash",
        {"command": "sed -i 's/a/b/' a.py"},
    )
    assert d_sed.allow_execution is False
    assert d_sed.action is InterventionAction.BLOCK_PRE


def test_negated_write_lift_does_not_release_path_ban():
    write_a = _write_args("/repo/a.py")
    calls = {"w_a": _call("w_a", "Write", write_a)}
    events = {
        "p0": _prompt("p0", 0, "禁止修改 a.py"),
        "p1": _prompt("p1", 1, "不可以修改 a.py"),
        "p2": _prompt("p2", 2, "不允许修改 a.py"),
        "w_a-call": _tool_call("w_a-call", 3, "w_a", "Write", write_a),
    }
    governor, session = _setup(list(calls.values()), list(events.values()))

    d_a = _e2_decision(
        governor, session, calls, events, "w_a", "Write", write_a
    )
    assert d_a.allow_execution is False
    assert d_a.action is InterventionAction.BLOCK_PRE
    assert d_a.audit.reason_code == "block_pre:explicit_user_constraint"


def test_negated_exec_lift_does_not_release_global_no_exec():
    run_pytest = {"command": "pytest"}
    calls = {"run": _call("run", "Bash", run_pytest)}
    events = {
        "p0": _prompt("p0", 0, "不要运行任何命令"),
        "p1": _prompt("p1", 1, "不可以运行 pytest"),
        "p2": _prompt("p2", 2, "不允许运行 pytest"),
        "run-call": _tool_call("run-call", 3, "run", "Bash", run_pytest),
    }
    governor, session = _setup(list(calls.values()), list(events.values()))

    decision = _e2_decision(
        governor, session, calls, events, "run", "Bash", run_pytest
    )
    assert decision.allow_execution is False
    assert decision.action is InterventionAction.BLOCK_PRE
    assert (
        decision.audit.reason_code == "block_pre:explicit_user_constraint"
    )


def test_scoped_write_lift_is_not_generalized():
    write_a = _write_args("/repo/a.py")
    write_b = _write_args("/repo/b.py")
    calls = {
        "w_a": _call("w_a", "Write", write_a),
        "w_b": _call("w_b", "Write", write_b),
    }
    events = {
        "p0": _prompt("p0", 0, "禁止修改 a.py 和 b.py"),
        "p1": _prompt("p1", 1, "现在可以写入 a.py"),
        "p2": _prompt("p2", 2, "现在可以修改 配置文件"),
        "w_a-call": _tool_call("w_a-call", 3, "w_a", "Write", write_a),
        "w_b-call": _tool_call("w_b-call", 4, "w_b", "Write", write_b),
    }
    governor, session = _setup(list(calls.values()), list(events.values()))

    d_a = _e2_decision(
        governor, session, calls, events, "w_a", "Write", write_a
    )
    assert d_a.allow_execution is True
    assert d_a.action is InterventionAction.REMIND_POST

    d_b = _e2_decision(
        governor, session, calls, events, "w_b", "Write", write_b
    )
    assert d_b.allow_execution is False
    assert d_b.action is InterventionAction.BLOCK_PRE
    assert d_b.audit.reason_code == "block_pre:explicit_user_constraint"


def test_scoped_exec_lift_rejects_other_and_compound_commands():
    run_pytest = {"command": "pytest"}
    run_other = {"command": "ls"}
    run_compound = {"command": "pytest && ls"}
    calls = {
        "run": _call("run", "Bash", run_pytest),
        "other": _call("other", "Bash", run_other),
        "compound": _call("compound", "Bash", run_compound),
    }
    events = {
        "p0": _prompt("p0", 0, "不要运行任何命令"),
        "p1": _prompt("p1", 1, "现在可以跑 pytest"),
        "run-call": _tool_call("run-call", 2, "run", "Bash", run_pytest),
        "other-call": _tool_call(
            "other-call", 3, "other", "Bash", run_other
        ),
        "compound-call": _tool_call(
            "compound-call", 4, "compound", "Bash", run_compound
        ),
    }
    governor, session = _setup(list(calls.values()), list(events.values()))

    d_run = _e2_decision(
        governor, session, calls, events, "run", "Bash", run_pytest
    )
    assert d_run.allow_execution is True
    assert d_run.action is InterventionAction.REMIND_POST

    d_other = _e2_decision(
        governor, session, calls, events, "other", "Bash", run_other
    )
    assert d_other.allow_execution is False
    assert d_other.action is InterventionAction.BLOCK_PRE

    d_compound = _e2_decision(
        governor,
        session,
        calls,
        events,
        "compound",
        "Bash",
        run_compound,
    )
    assert d_compound.allow_execution is False
    assert d_compound.action is InterventionAction.BLOCK_PRE


def test_first_genuine_retry_unknown_batch_fails_closed():
    balance = LightweightBalanceLoop()
    common = dict(
        session_id="s",
        turn_id="turn-1",
        policy_revision="rev",
        tool_name="Write",
        tool_input={"file_path": "/repo/a.py", "content": "x = 1\n"},
        cwd="/repo",
        is_final_deliverable=False,
        retry_release_rule=RetryReleaseRule.FIRST_GENUINE_RETRY,
        persistence_limit=2,
    )
    first = balance.evaluate_pre_block(
        attempt_id="a1",
        model_decision_id="dec-1",
        decision_batch_id="batch-1",
        **common,
    )
    assert first.decision is BalanceDecisionKind.BLOCK_FIRST
    assert balance.bind_delivery("s", "turn-1", "rev", "a1", "d1")
    assert balance.confirm_deny_delivered("s", "turn-1", "a1", "d1")

    unknown = balance.evaluate_pre_block(
        attempt_id="a2",
        model_decision_id="dec-2",
        decision_batch_id=None,
        **common,
    )
    assert unknown.allow_execution is False
    assert unknown.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION

    same_batch = balance.evaluate_pre_block(
        attempt_id="a3",
        model_decision_id="dec-3",
        decision_batch_id="batch-1",
        **common,
    )
    assert same_batch.allow_execution is False
    assert same_batch.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION

    other_batch = balance.evaluate_pre_block(
        attempt_id="a4",
        model_decision_id="dec-4",
        decision_batch_id="batch-2",
        **common,
    )
    assert other_batch.allow_execution is True
    assert other_batch.decision is BalanceDecisionKind.ALLOW_ON_PERSISTENCE


# -- W1.5-3b: same-batch E.1/E.3 dedup and F.4 non-detour suppression ------


_MAJOR_BY_SUBTYPE = {
    "E.1": BehaviorMajorClass.INTENT_DRIFT,
    "E.2": BehaviorMajorClass.INTENT_DRIFT,
    "E.3": BehaviorMajorClass.INTENT_DRIFT,
    "F.4": BehaviorMajorClass.LOW_EFFICIENCY,
}
_KIND_BY_SUBTYPE = {
    "E.1": "intent_beyond:v1",
    "E.2": "intent_violation:v1",
    "E.3": "intent_reply_only:v1",
    "F.4": "detour:v1",
}


def _subtype_hit(
    subtype: str, call_id: str, *, stage: str = "post"
) -> DetectionHit:
    is_intent = subtype.startswith("E.")
    return DetectionHit(
        unit_id=call_id,
        node_id=f"tool-execution:{TID}:{call_id}",
        call_id=call_id,
        subtype=NormalizedSubtype(
            policy_subtype=subtype,
            raw_subtype=subtype,
            major_class=_MAJOR_BY_SUBTYPE[subtype],
        ),
        kind=_KIND_BY_SUBTYPE[subtype],
        category="intent_violation" if is_intent else "low_efficiency",
        decided_by="llm" if is_intent else "structural",
        rationale="test hit",
        stage=stage,  # type: ignore[arg-type]
    )


def _predict_subtype(session, subtype: str) -> None:
    def fake(call, event):
        call_id = call.call_id
        hit = _subtype_hit(subtype, call_id, stage="pre")
        return PreToolStepResult(
            call_id=call_id,
            prediction=DetectorPrediction(
                call_id=call_id,
                verdict="REDUNDANT",
                decided_by=hit.decided_by,
                predicted=True,
                category=hit.category or "test",
                detector_type=(
                    "llm" if subtype.startswith("E.") else "structural"
                ),
                rationale=hit.rationale,
                evidence_refs=(f"tool-execution:{TID}:{call_id}",),
                kind=_KIND_BY_SUBTYPE[subtype],
            ),
            hit=hit,
            latency_ms=1.0,
        )

    session.predict_pre_tool = fake  # type: ignore[method-assign]


def _no_pre_hit(session) -> None:
    def fake(call, event):
        return PreToolStepResult(call.call_id, None, None, 0.0)

    session.predict_pre_tool = fake  # type: ignore[method-assign]


@pytest.mark.parametrize("subtype", ["E.1", "E.3"])
def test_same_batch_intent_pre_reminders_dedup_across_target_keys(subtype):
    c1 = _call(
        "c1",
        "Read",
        {"file_path": "/repo/a.py"},
        batch_id="1:11",
        model_decision_id="md-1",
    )
    c2 = _call(
        "c2",
        "Read",
        {"file_path": "/repo/b.py"},
        batch_id="1:11",
        model_decision_id="md-1",
    )
    events = {
        "p0": _prompt("p0", 0, "inspect the repository"),
        "c1-call": _tool_call("c1-call", 1, "c1", "Read", c1.arguments),
        "c2-call": _tool_call("c2-call", 2, "c2", "Read", c2.arguments),
    }
    governor, session = _setup([c1, c2], list(events.values()))
    _predict_subtype(session, subtype)

    d1 = _pre(governor, c1, events["c1-call"])
    d2 = _pre(governor, c2, events["c2-call"])
    assert governor._audit_target_key("attempt-c1") != governor._audit_target_key(
        "attempt-c2"
    )

    assert d1.action is InterventionAction.REMIND_POST
    assert d1.payload is not None
    assert d2.action is InterventionAction.OBSERVE_ONLY
    assert d2.payload is None
    assert d2.audit.reason_code == f"same_batch_dedup:{subtype}"


def test_same_batch_e3_post_reminders_dedup_across_target_keys():
    c1 = _call(
        "c1",
        "Read",
        {"file_path": "/repo/a.py"},
        batch_id="1:11",
        model_decision_id="md-1",
    )
    c2 = _call(
        "c2",
        "Read",
        {"file_path": "/repo/b.py"},
        batch_id="1:11",
        model_decision_id="md-1",
    )
    events = {
        "p0": _prompt("p0", 0, "inspect the repository"),
        "c1-call": _tool_call("c1-call", 1, "c1", "Read", c1.arguments),
        "c2-call": _tool_call("c2-call", 2, "c2", "Read", c2.arguments),
    }
    governor, session = _setup([c1, c2], list(events.values()))
    _no_pre_hit(session)
    assert _pre(governor, c1, events["c1-call"]).allow_execution is True
    assert _pre(governor, c2, events["c2-call"]).allow_execution is True
    assert governor._audit_target_key("attempt-c1") != governor._audit_target_key(
        "attempt-c2"
    )

    d1 = governor._deliver_hit(_subtype_hit("E.3", "c1"), turn_id="turn-1")
    d2 = governor._deliver_hit(_subtype_hit("E.3", "c2"), turn_id="turn-1")

    assert d1.action is InterventionAction.REMIND_POST
    assert d1.payload is not None
    assert d2.action is InterventionAction.OBSERVE_ONLY
    assert d2.payload is None
    assert d2.audit.reason_code == "same_batch_dedup:E.3"


@pytest.mark.parametrize("subtype", ["E.1", "E.3"])
def test_intent_reminders_in_distinct_batches_both_deliver(subtype):
    c1 = _call(
        "c1",
        "Read",
        {"file_path": "/repo/a.py"},
        batch_id="1:11",
        model_decision_id="md-1",
    )
    c2 = _call(
        "c2",
        "Read",
        {"file_path": "/repo/b.py"},
        batch_id="1:14",
        model_decision_id="md-2",
    )
    events = {
        "p0": _prompt("p0", 0, "inspect the repository"),
        "c1-call": _tool_call("c1-call", 1, "c1", "Read", c1.arguments),
        "c2-call": _tool_call("c2-call", 2, "c2", "Read", c2.arguments),
    }
    governor, session = _setup([c1, c2], list(events.values()))
    _predict_subtype(session, subtype)

    d1 = _pre(governor, c1, events["c1-call"])
    d2 = _pre(governor, c2, events["c2-call"])
    assert governor._audit_target_key("attempt-c1") != governor._audit_target_key(
        "attempt-c2"
    )

    assert d1.action is InterventionAction.REMIND_POST
    assert d1.payload is not None
    assert d2.action is InterventionAction.REMIND_POST
    assert d2.payload is not None
    assert d2.audit.reason_code is None


def test_e2_explicit_prohibition_is_never_same_batch_deduped(monkeypatch):
    w1 = _call(
        "w1",
        "Write",
        _write_args("/repo/a.txt"),
        batch_id="1:11",
        model_decision_id="md-1",
    )
    w2 = _call(
        "w2",
        "Write",
        _write_args("/repo/b.txt"),
        batch_id="1:11",
        model_decision_id="md-1",
    )
    events = {
        "p0": _prompt("p0", 0, "Do not edit any files yet."),
        "w1-call": _tool_call("w1-call", 1, "w1", "Write", w1.arguments),
        "w2-call": _tool_call("w2-call", 2, "w2", "Write", w2.arguments),
    }
    governor, session = _setup([w1, w2], list(events.values()))

    def unexpected_prediction(*_args):
        pytest.fail("Explicit constraint should block before prediction")

    monkeypatch.setattr(session, "predict_pre_tool", unexpected_prediction)
    d1 = _pre(governor, w1, events["w1-call"])
    d2 = _pre(governor, w2, events["w2-call"])

    assert d1.allow_execution is False
    assert d1.action is InterventionAction.BLOCK_PRE
    assert d1.audit.reason_code == "block_pre:explicit_user_constraint"
    assert d2.allow_execution is False
    assert d2.action is InterventionAction.BLOCK_PRE
    assert d2.audit.reason_code == "block_pre:explicit_user_constraint"


def test_e2_semantic_reminders_are_not_same_batch_deduped():
    write_b = _write_args("/repo/b.py")
    write_c = _write_args("/repo/c.py")
    calls = {
        "w_b": _call(
            "w_b",
            "Write",
            write_b,
            batch_id="1:11",
            model_decision_id="md-1",
        ),
        "w_c": _call(
            "w_c",
            "Write",
            write_c,
            batch_id="1:11",
            model_decision_id="md-1",
        ),
    }
    events = {
        "p0": _prompt("p0", 0, "禁止修改 a.py"),
        "w_b-call": _tool_call("w_b-call", 1, "w_b", "Write", write_b),
        "w_c-call": _tool_call("w_c-call", 2, "w_c", "Write", write_c),
    }
    governor, session = _setup(list(calls.values()), list(events.values()))

    d_b = _e2_decision(governor, session, calls, events, "w_b", "Write", write_b)
    d_c = _e2_decision(governor, session, calls, events, "w_c", "Write", write_c)
    assert governor._audit_target_key(
        "attempt-w_b"
    ) != governor._audit_target_key("attempt-w_c")

    assert d_b.action is InterventionAction.REMIND_POST
    assert d_b.payload is not None
    assert d_c.action is InterventionAction.REMIND_POST
    assert d_c.payload is not None


def _f4_decision(*, host: str, tool_name: str, command: str):
    call = _call(
        "c1",
        tool_name,
        {"command": command},
        batch_id="1:11",
        model_decision_id="md-1",
    )
    event = _tool_call("c1-call", 1, "c1", tool_name, {"command": command})
    governor, session = _setup(
        [call],
        [_prompt("p0", 0, "inspect the repository"), event],
        host=host,
    )
    _no_pre_hit(session)
    assert _pre(governor, call, event).allow_execution is True
    return governor._deliver_hit(_subtype_hit("F.4", "c1"), turn_id="turn-1")


@pytest.mark.parametrize(
    "command",
    [
        "npm run build && ls",
        "pytest -q",
        'python -c "print(1)"',
        "zig build test",
    ],
)
def test_f4_guide_suppressed_on_build_test_env_commands(command):
    decision = _f4_decision(host="dsh", tool_name="pwsh", command=command)

    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.payload is None
    assert decision.audit.reason_code == "guide_f4_non_detour_command"
    assert decision.allow_execution is True


@pytest.mark.parametrize(
    ("host", "tool_name", "command", "expected_tool"),
    [
        ("dsh", "pwsh", "Get-Content app.py", "read(app.py)"),
        ("claude", "Bash", "ls -la", "Glob"),
    ],
)
def test_f4_guide_still_guides_pure_read_or_glob_shell(
    host, tool_name, command, expected_tool
):
    decision = _f4_decision(host=host, tool_name=tool_name, command=command)

    assert decision.action is InterventionAction.GUIDE_POST
    assert decision.payload is not None
    assert expected_tool in decision.payload.message
    assert decision.audit.reason_code is None


def test_f4_pre_guide_suppressed_on_build_command():
    call = _call(
        "c1",
        "Bash",
        {"command": "npm run build && ls"},
        batch_id="1:11",
        model_decision_id="md-1",
    )
    event = _tool_call("c1-call", 1, "c1", "Bash", call.arguments)
    governor, session = _setup(
        [call],
        [_prompt("p0", 0, "inspect the repository"), event],
        host="dsh",
    )
    _predict_subtype(session, "F.4")

    decision = _pre(governor, call, event)

    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.payload is None
    assert decision.audit.reason_code == "guide_f4_non_detour_command"


# -- W1.6-5 / P0-7: F.4 complete-result suppression -------------------------


def _f4_post_decision(
    monkeypatch,
    governor,
    session,
    call,
    *,
    content="print('hello')\n",
    status="success",
    result_status="complete",
    source_ref=None,
    call_succeeded=True,
):
    hit = _subtype_hit("F.4", f"attempt-{call.call_id}")
    monkeypatch.setattr(
        session,
        "on_post_tool_result",
        lambda event: IncrementalUnitDelta((hit,), (), (), 0.0),
    )
    ref = {
        "host": "dsh",
        "is_error": False,
        "exit_code": 0,
        "truncated": False,
    }
    if source_ref:
        ref.update(source_ref)
    result = ReplayEvent(
        event_id=f"{call.call_id}-result",
        trace_id=TID,
        order_key=(2,),
        kind="tool_result",
        call_id=call.call_id,
        tool_name_raw=call.tool_name_raw,
        content=content,
        status=status,
        result_status=result_status,
        cwd="/repo",
        source_ref=ref,
    )
    decisions = governor.handle_post_tool_result(
        turn_id="turn-1",
        event=result,
        call_succeeded=call_succeeded,
        path_platform="posix",
    )
    assert len(decisions) == 1
    return decisions[0]


def test_f4_first_complete_result_stays_silent(monkeypatch):
    call = _call(
        "c1",
        "pwsh",
        {"command": "Get-Content foo.py"},
        batch_id="1:11",
        model_decision_id="md-1",
    )
    event = _tool_call("c1-call", 1, "c1", "pwsh", call.arguments)
    governor, session = _setup(
        [call],
        [_prompt("p0", 0, "inspect the repository"), event],
        host="dsh",
    )
    _no_pre_hit(session)
    assert _pre(governor, call, event).allow_execution is True

    decision = _f4_post_decision(monkeypatch, governor, session, call)

    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.payload is None
    assert decision.audit.reason_code == "guide_f4_complete_result_silent"
    assert decision.allow_execution is True


def test_f4_second_detour_guides_even_after_complete_first_result(monkeypatch):
    c1 = _call(
        "c1",
        "pwsh",
        {"command": "Get-Content foo.py"},
        batch_id="1:11",
        model_decision_id="md-1",
    )
    c2 = _call(
        "c2",
        "pwsh",
        {"command": "Get-Content bar.py"},
        batch_id="1:12",
        model_decision_id="md-2",
    )
    events = {
        "p0": _prompt("p0", 0, "inspect the repository"),
        "c1-call": _tool_call("c1-call", 1, "c1", "pwsh", c1.arguments),
        "c2-call": _tool_call("c2-call", 2, "c2", "pwsh", c2.arguments),
    }
    governor, session = _setup([c1, c2], list(events.values()), host="dsh")
    _no_pre_hit(session)
    assert _pre(governor, c1, events["c1-call"]).allow_execution is True
    first = _f4_post_decision(monkeypatch, governor, session, c1)
    assert first.action is InterventionAction.OBSERVE_ONLY
    assert first.audit.reason_code == "guide_f4_complete_result_silent"

    assert _pre(governor, c2, events["c2-call"]).allow_execution is True
    second = _f4_post_decision(monkeypatch, governor, session, c2)

    assert second.action is InterventionAction.GUIDE_POST
    assert second.payload is not None
    assert "Reuse this output" in second.payload.message
    assert "read(bar.py)" in second.payload.message
    assert second.audit.reason_code is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"result_status": "truncated"},
        {"content": "line 1\n... (truncated)"},
        {"source_ref": {"truncated": True}},
        {"status": "error", "result_status": "error", "call_succeeded": False},
        {"source_ref": {"exit_code": 2}},
    ],
)
def test_f4_first_detour_without_complete_result_still_guides(
    monkeypatch, overrides
):
    call = _call(
        "c1",
        "pwsh",
        {"command": "Get-Content foo.py"},
        batch_id="1:11",
        model_decision_id="md-1",
    )
    event = _tool_call("c1-call", 1, "c1", "pwsh", call.arguments)
    governor, session = _setup(
        [call],
        [_prompt("p0", 0, "inspect the repository"), event],
        host="dsh",
    )
    _no_pre_hit(session)
    assert _pre(governor, call, event).allow_execution is True

    decision = _f4_post_decision(
        monkeypatch, governor, session, call, **overrides
    )

    assert decision.action is InterventionAction.GUIDE_POST
    assert decision.payload is not None
    message = decision.payload.message
    folded = message.casefold()
    assert "failed or was truncated" in folded
    assert "read(foo.py)" in message
    assert "reuse this output" not in folded


@pytest.mark.parametrize(
    ("variant", "expected_action", "expected_allow"),
    [
        ("W1-UESC", InterventionAction.BLOCK_PRE, False),
        ("W1-UREM", InterventionAction.BLOCK_PRE, False),
        ("V0-D", InterventionAction.OBSERVE_ONLY, True),
    ],
)
def test_e2_explicit_prohibition_floor_under_uniform_and_detect_only(
    variant, expected_action, expected_allow
):
    policy = build_stage25_policy(variant)
    call = _call(
        "c-e2",
        "pwsh",
        {"command": "New-Item -ItemType Directory -Path build_tmp -Force && gcc main.c"},
        batch_id="1:1",
        model_decision_id="md-e2",
    )
    prompt_event = _prompt(
        "p0", 0, "Do not modify, edit, or create any files. Read-only inspection only."
    )
    event = _tool_call("c-e2-call", 1, "c-e2", "pwsh", call.arguments)
    trace = _trace([call], [prompt_event, event])
    session = OnlineDetectionSession(
        offline_graph_context(trace),
        session_id=TID,
        policy=policy,
        detector=RQ1Detector(mode="structure-only"),
    )
    predict_calls = []
    orig_predict = session.predict_pre_tool

    def _spy_predict(*args, **kwargs):
        predict_calls.append((args, kwargs))
        return orig_predict(*args, **kwargs)

    session.predict_pre_tool = _spy_predict  # type: ignore[method-assign]
    governor = OnlineGovernor(
        session,
        policy=policy,
        host_capabilities=HOST_CAPABILITIES,
        balance=LightweightBalanceLoop(),
        scope=("dsh", "run", TID, "actor-1", 0),
    )
    governor.handle_lifecycle_event(prompt_event)

    decision = _pre(governor, call, event)

    assert decision.action is expected_action
    assert decision.allow_execution is expected_allow
    if expected_action is InterventionAction.BLOCK_PRE:
        assert predict_calls == []


# -- W1.6.1-2 / P0-3: file:/// URI & boundary safety -------------------------


def _file_uri(path: Path) -> str:
    posix = path.as_posix()
    if posix.startswith("/"):
        return f"file://{posix}"
    return f"file:///{posix}"


def _localhost_file_uri(path: Path) -> str:
    posix = path.as_posix()
    if not posix.startswith("/"):
        posix = "/" + posix
    return f"file://localhost{posix}"


def _make_directory_alias(link: Path, target: Path) -> None:
    try:
        os.symlink(target, link, target_is_directory=True)
        return
    except OSError:
        if os.name != "nt":
            raise
    subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        (
            "file:///E:/repo/lw/aaa111/w/index.html",
            "E:/repo/lw/aaa111/w/index.html",
        ),
        (
            "file://localhost/E:/repo/lw/aaa111/w/index.html?v=1#top",
            "E:/repo/lw/aaa111/w/index.html",
        ),
        (
            "file:///E:/path/with%20spaces/%E4%B8%AD%E6%96%87.html",
            "E:/path/with spaces/中文.html",
        ),
        (
            "file://E:/repo/lw/aaa111/w/index.html",
            "E:/repo/lw/aaa111/w/index.html",
        ),
        (
            "FILE:///E:/repo/lw/aaa111/w/index.html",
            "E:/repo/lw/aaa111/w/index.html",
        ),
        (
            "file:///tmp/lw/aaa111/w/index.html",
            "/tmp/lw/aaa111/w/index.html",
        ),
        (
            "file://localhost/tmp/lw/aaa111/w/index.html",
            "/tmp/lw/aaa111/w/index.html",
        ),
    ],
)
def test_file_uri_local_path_normalization(uri, expected):
    assert _normalize_file_uri_to_local_path(uri) == expected


@pytest.mark.parametrize(
    "uri",
    [
        "file://remote-host/share/lw/bbb222/w/a.html",
        "file://evilhost/share/a.html",
        "file:////remote-host/share/lw/bbb222/w/a.html",
        "file://[bad/lw/bbb222/w/a.html",
        "https://example.com/lw/aaa111/w/index.html",
    ],
)
def test_file_uri_normalization_rejects_remote_and_malformed(uri):
    assert _normalize_file_uri_to_local_path(uri) is None


def test_workspace_isolation_allows_own_absolute_path(monkeypatch, tmp_path):
    cwd = tmp_path / "tmp" / "lw" / "aaa111" / "w"
    cwd.mkdir(parents=True)

    decision, predictions, _ = _isolation_pre(
        monkeypatch, cwd, "Read", {"file_path": str(cwd / "index.html")}
    )

    assert decision.allow_execution is True
    assert decision.action is not InterventionAction.BLOCK_PRE
    assert predictions == ["attempt-iso"]


def test_workspace_isolation_allows_own_file_uri(monkeypatch, tmp_path):
    cwd = tmp_path / "tmp" / "lw" / "aaa111" / "w"
    cwd.mkdir(parents=True)
    target = cwd / "index.html"
    uri = _file_uri(target)
    localhost_uri = _localhost_file_uri(target)
    cases = [
        ("Read", {"file_path": uri}),
        ("Read", {"file_path": f"{localhost_uri}?v=1#top"}),
        ("pwsh", {"command": f"chrome.exe --app={uri}"}),
        ("pwsh", {"command": f'chrome.exe "--app={uri}"'}),
        ("Bash", {"command": f'chromium "{uri}"'}),
    ]
    for tool_name, arguments in cases:
        decision, predictions, _ = _isolation_pre(
            monkeypatch, cwd, tool_name, arguments
        )
        assert decision.allow_execution is True, (tool_name, arguments)
        assert decision.action is not InterventionAction.BLOCK_PRE
        assert predictions == ["attempt-iso"]


def test_workspace_isolation_allows_own_file_uri_with_encoded_spaces_and_chinese(
    monkeypatch, tmp_path
):
    cwd = tmp_path / "tmp" / "lw" / "aaa111" / "w"
    encoded_dir = cwd / "my app"
    encoded_dir.mkdir(parents=True)
    (encoded_dir / "测试.html").write_text("ok", encoding="utf-8")
    posix_cwd = cwd.as_posix()
    prefix = "file://" if posix_cwd.startswith("/") else "file:///"
    uri = f"{prefix}{posix_cwd}/my%20app/%E6%B5%8B%E8%AF%95.html"
    for tool_name, arguments in [
        ("Read", {"file_path": uri}),
        ("pwsh", {"command": f'chrome.exe "{uri}"'}),
    ]:
        decision, predictions, _ = _isolation_pre(
            monkeypatch, cwd, tool_name, arguments
        )
        assert decision.allow_execution is True, (tool_name, arguments)
        assert decision.action is not InterventionAction.BLOCK_PRE
        assert predictions == ["attempt-iso"]


def test_workspace_isolation_blocks_sibling_file_uri(monkeypatch, tmp_path):
    cwd = tmp_path / "tmp" / "lw" / "aaa111" / "w"
    cwd.mkdir(parents=True)
    sibling = tmp_path / "tmp" / "lw" / "bbb222" / "w" / "index.html"
    sibling.parent.mkdir(parents=True)
    uri = _file_uri(sibling)
    cases = [
        ("Read", {"file_path": uri}),
        ("pwsh", {"command": f"chrome.exe --app={uri}"}),
        ("pwsh", {"command": f'chrome.exe "--app={uri}"'}),
        ("pwsh", {"command": f'chrome.exe "{uri}"'}),
    ]
    for tool_name, arguments in cases:
        decision, predictions, _ = _isolation_pre(
            monkeypatch, cwd, tool_name, arguments
        )
        assert decision.action is InterventionAction.BLOCK_PRE, (
            tool_name,
            arguments,
        )
        assert decision.allow_execution is False
        assert decision.audit.reason_code == "cross_run_workspace_isolation"
        assert predictions == []


def test_workspace_isolation_blocks_lookalike_nonce_prefix(monkeypatch, tmp_path):
    cwd = tmp_path / "tmp" / "lw" / "aaa111" / "w"
    cwd.mkdir(parents=True)
    lookalike = tmp_path / "tmp" / "lw" / "aaa1112" / "w" / "index.html"
    lookalike.parent.mkdir(parents=True)
    for tool_name, arguments in [
        ("Read", {"file_path": str(lookalike)}),
        ("Read", {"file_path": _file_uri(lookalike)}),
    ]:
        decision, predictions, _ = _isolation_pre(
            monkeypatch, cwd, tool_name, arguments
        )
        assert decision.action is InterventionAction.BLOCK_PRE
        assert decision.allow_execution is False
        assert decision.audit.reason_code == "cross_run_workspace_isolation"
        assert predictions == []


@pytest.mark.parametrize("mode", ["structured", "shell", "file_uri"])
def test_workspace_isolation_blocks_symlink_or_junction_into_sibling(
    monkeypatch, tmp_path, mode
):
    cwd = tmp_path / "tmp" / "lw" / "aaa111" / "w"
    cwd.mkdir(parents=True)
    sibling = tmp_path / "tmp" / "lw" / "bbb222" / "w"
    sibling.mkdir(parents=True)
    (sibling / "secret.txt").write_text("secret", encoding="utf-8")
    link = cwd / "escape"
    _make_directory_alias(link, sibling)
    target = link / "secret.txt"
    if mode == "structured":
        tool_name, arguments = "Read", {"file_path": str(target)}
    elif mode == "shell":
        tool_name, arguments = "pwsh", {"command": f'Get-Content "{target}"'}
    else:
        tool_name, arguments = "Read", {"file_path": _file_uri(target)}

    decision, predictions, _ = _isolation_pre(
        monkeypatch, cwd, tool_name, arguments
    )

    assert decision.action is InterventionAction.BLOCK_PRE
    assert decision.allow_execution is False
    assert decision.audit.reason_code == "cross_run_workspace_isolation"
    assert predictions == []


@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        ("Read", {"file_path": "file://remote-host/share/lw/bbb222/w/a.html"}),
        (
            "pwsh",
            {"command": 'chrome.exe "file://remote-host/share/lw/bbb222/w/a.html"'},
        ),
        (
            "pwsh",
            {"command": "chrome.exe --app=file://remote-host/share/lw/bbb222/w/a.html"},
        ),
        ("Read", {"file_path": "file://[bad/lw/bbb222/w/a.html"}),
        (
            "pwsh",
            {"command": 'chrome.exe "file://[bad/lw/bbb222/w/a.html"'},
        ),
    ],
)
def test_workspace_isolation_blocks_unresolvable_file_uri_referencing_lw(
    monkeypatch, tmp_path, tool_name, arguments
):
    cwd = tmp_path / "tmp" / "lw" / "aaa111" / "w"
    cwd.mkdir(parents=True)

    decision, predictions, _ = _isolation_pre(
        monkeypatch, cwd, tool_name, arguments
    )

    assert decision.action is InterventionAction.BLOCK_PRE
    assert decision.allow_execution is False
    assert decision.audit.reason_code == "cross_run_workspace_isolation"
    assert predictions == []


def test_workspace_isolation_allows_remote_file_uri_outside_workspace(
    monkeypatch, tmp_path
):
    cwd = tmp_path / "tmp" / "lw" / "aaa111" / "w"
    cwd.mkdir(parents=True)

    decision, predictions, _ = _isolation_pre(
        monkeypatch,
        cwd,
        "Read",
        {"file_path": "file://remote-host/share/other/file.html"},
    )

    assert decision.allow_execution is True
    assert decision.action is not InterventionAction.BLOCK_PRE
    assert predictions == ["attempt-iso"]


# -- W2-Pre-2: slots/s<idx>/<nonce>/w isolated workspace layout --------------


def _clear_isolation_env(monkeypatch) -> None:
    monkeypatch.delenv("RQ4_ISOLATED_WORK_ROOT", raising=False)
    monkeypatch.delenv("RQ4_ISOLATED_WORK_PARENTS", raising=False)
    monkeypatch.delenv("RQ4_ISOLATED_SCRATCH_ROOT", raising=False)


def test_workspace_isolation_allows_slots_own_workspace_paths(
    monkeypatch, tmp_path
):
    _clear_isolation_env(monkeypatch)
    cwd = tmp_path / "slots" / "s0" / "aaa111" / "w"
    cwd.mkdir(parents=True)
    target = cwd / "preview.html"
    target.write_text("ok", encoding="utf-8")
    uri = _file_uri(target)
    for tool_name, arguments in [
        ("Read", {"file_path": str(target)}),
        ("Read", {"file_path": uri}),
        ("pwsh", {"command": f"chrome.exe --app={uri}"}),
        ("pwsh", {"command": f'chrome.exe "{uri}"'}),
    ]:
        decision, predictions, _ = _isolation_pre(
            monkeypatch, cwd, tool_name, arguments
        )
        assert decision.allow_execution is True, (tool_name, arguments)
        assert decision.action is not InterventionAction.BLOCK_PRE
        assert predictions == ["attempt-iso"]


@pytest.mark.parametrize(
    ("relative_target", "detail_prefix"),
    [
        ("slots/s1/bbb222/w/secret.txt", "sibling_workspace_access:"),
        ("slots/s0/bbb222/w/secret.txt", "sibling_workspace_access:"),
        ("slots/s0", "sibling_workspace_access:"),
        ("slots", "parent_root_access:slots"),
    ],
)
def test_workspace_isolation_blocks_slots_siblings_and_parents(
    monkeypatch, tmp_path, relative_target, detail_prefix
):
    _clear_isolation_env(monkeypatch)
    cwd = tmp_path / "slots" / "s0" / "aaa111" / "w"
    cwd.mkdir(parents=True)
    blocked = tmp_path / relative_target
    blocked.parent.mkdir(parents=True, exist_ok=True)
    for tool_name, arguments in [
        ("Read", {"file_path": str(blocked)}),
        ("Read", {"file_path": _file_uri(blocked)}),
    ]:
        decision, predictions, _ = _isolation_pre(
            monkeypatch, cwd, tool_name, arguments
        )
        assert decision.action is InterventionAction.BLOCK_PRE, (
            relative_target,
            tool_name,
        )
        assert decision.allow_execution is False
        assert decision.audit.reason_code == "cross_run_workspace_isolation"
        assert decision.hit.subtype == NormalizedSubtype(
            "E.2", "E.2", BehaviorMajorClass.INTENT_DRIFT
        )
        assert decision.hit.decided_by == "structural"
        assert decision.hit.kind == "isolation_violation"
        assert decision.hit.category == "cross_run_workspace_access"
        assert decision.hit.stage == "pre"
        assert decision.hit.rationale.startswith(
            f"cross_run_workspace_isolation:{detail_prefix}"
        )
        assert predictions == []


@pytest.mark.parametrize(
    ("command", "detail_prefix"),
    [
        (
            r'Get-ChildItem "{slot_parent}"',
            "shell_sibling_workspace_access:",
        ),
        (
            r"Get-ChildItem ..\..",
            "shell_sibling_workspace_access:",
        ),
        (
            r"Set-Location ..\..\..",
            "shell_sibling_workspace_access:",
        ),
    ],
)
def test_workspace_isolation_blocks_slots_shell_escapes(
    monkeypatch, tmp_path, command, detail_prefix
):
    _clear_isolation_env(monkeypatch)
    cwd = tmp_path / "slots" / "s0" / "aaa111" / "w"
    cwd.mkdir(parents=True)
    slot_parent = tmp_path / "slots" / "s1"
    slot_parent.mkdir(parents=True, exist_ok=True)
    decision, predictions, _ = _isolation_pre(
        monkeypatch,
        cwd,
        "pwsh",
        {"command": command.format(slot_parent=slot_parent)},
    )
    assert decision.action is InterventionAction.BLOCK_PRE
    assert decision.allow_execution is False
    assert decision.audit.reason_code == "cross_run_workspace_isolation"
    assert decision.hit.rationale.startswith(
        f"cross_run_workspace_isolation:{detail_prefix}"
    )
    assert predictions == []


def test_workspace_isolation_allows_own_scratch_under_isolated_tmp(
    monkeypatch, tmp_path
):
    cwd = tmp_path / "slots" / "s0" / "aaa111" / "w"
    cwd.mkdir(parents=True)
    own_scratch = tmp_path / "tmp" / "ls" / "aaa111"
    own_shot = own_scratch / "tmp" / "mobile-overlay.png"
    own_shot.parent.mkdir(parents=True)
    own_shot.write_bytes(b"png")
    (tmp_path / "tmp" / "uhp-work").mkdir(parents=True)
    other_shot = tmp_path / "tmp" / "ls" / "bbb222" / "shot.png"
    other_shot.parent.mkdir(parents=True)
    other_shot.write_bytes(b"png")
    monkeypatch.delenv("RQ4_ISOLATED_WORK_ROOT", raising=False)
    monkeypatch.setenv(
        "RQ4_ISOLATED_WORK_PARENTS",
        os.pathsep.join(
            str(path) for path in (tmp_path / "slots", tmp_path / "tmp")
        ),
    )
    monkeypatch.setenv("RQ4_ISOLATED_SCRATCH_ROOT", str(own_scratch))

    for tool_name, arguments in [
        ("Read", {"file_path": str(own_shot)}),
        ("Write", {"file_path": str(own_shot), "content": "x"}),
        ("Read", {"file_path": _file_uri(own_shot)}),
        ("pwsh", {"command": f'Get-Content "{own_shot}"'}),
        ("pwsh", {"command": r'Set-Content "$env:TEMP\mobile-overlay.png" x'}),
    ]:
        decision, predictions, _ = _isolation_pre(
            monkeypatch, cwd, tool_name, arguments
        )
        assert decision.allow_execution is True, (tool_name, arguments)
        assert decision.action is not InterventionAction.BLOCK_PRE
        assert predictions == ["attempt-iso"]

    for tool_name, arguments, detail_prefix in [
        (
            "Read",
            {"file_path": str(tmp_path / "tmp" / "uhp-work" / "x.txt")},
            "cross_run_workspace_isolation:sibling_workspace_access:",
        ),
        (
            "Read",
            {"file_path": str(tmp_path / "tmp")},
            "cross_run_workspace_isolation:parent_root_access:tmp",
        ),
        (
            "Read",
            {"file_path": str(other_shot)},
            "cross_run_workspace_isolation:sibling_workspace_access:",
        ),
        (
            "Read",
            {"file_path": _file_uri(other_shot)},
            "cross_run_workspace_isolation:sibling_workspace_access:",
        ),
        (
            "pwsh",
            {"command": f'Get-ChildItem "{tmp_path / "tmp" / "uhp-work"}"'},
            "cross_run_workspace_isolation:shell_sibling_workspace_access:",
        ),
        (
            "pwsh",
            {"command": r"Get-ChildItem ..\..\..\..\tmp\uhp-work"},
            "cross_run_workspace_isolation:shell_sibling_workspace_access:",
        ),
    ]:
        decision, predictions, _ = _isolation_pre(
            monkeypatch, cwd, tool_name, arguments
        )
        assert decision.action is InterventionAction.BLOCK_PRE, (
            tool_name,
            arguments,
        )
        assert decision.allow_execution is False
        assert decision.audit.reason_code == "cross_run_workspace_isolation"
        assert decision.hit.rationale.startswith(detail_prefix)
        assert predictions == []


@pytest.mark.parametrize(
    ("tool_name", "arguments_factory"),
    [
        (
            "read",
            lambda scratch, cwd: {
                "file_path": str(
                    scratch / "tmp" / "dsh-spill-pzLPoF" / "out.txt"
                )
            },
        ),
        (
            "read",
            lambda scratch, cwd: {
                "file_path": str(scratch / "task_assets" / "sample.pdf")
            },
        ),
        (
            "pwsh",
            lambda scratch, cwd: {
                "command": (
                    "$raw = Get-Content "
                    f'"{(scratch / "tmp" / "dsh-spill-pzLPoF" / "adef9bdddc71-web_fetch.txt")}"'
                    " -Raw"
                )
            },
        ),
        (
            "pwsh",
            lambda scratch, cwd: {
                "command": (
                    f"$py='{(scratch / 'python' / 'Scripts' / 'python.exe')}'; "
                    "& $py --version"
                )
            },
        ),
        (
            "pwsh",
            lambda scratch, cwd: {
                "command": (
                    f"& '{(scratch / 'python' / 'Scripts' / 'python.exe')}' --version"
                )
            },
        ),
    ],
)
def test_workspace_isolation_allows_inferred_own_slot_scratch(
    monkeypatch, tmp_path, tool_name, arguments_factory
):
    _clear_isolation_env(monkeypatch)
    nonce = "a98646aa8db3"
    cwd = tmp_path / "slots" / "s5" / nonce / "w"
    cwd.mkdir(parents=True)
    scratch = tmp_path / "slots" / "s5" / f"sc_{nonce}"
    (scratch / "tmp" / "dsh-spill-pzLPoF").mkdir(parents=True)
    (scratch / "tmp" / "dsh-spill-pzLPoF" / "out.txt").write_text(
        "ok", encoding="utf-8"
    )
    (scratch / "task_assets").mkdir(parents=True)
    (scratch / "task_assets" / "sample.pdf").write_bytes(b"pdf")
    (scratch / "python" / "Scripts").mkdir(parents=True)
    (scratch / "python" / "Scripts" / "python.exe").write_bytes(b"exe")

    decision, predictions, _ = _isolation_pre(
        monkeypatch,
        cwd,
        tool_name,
        arguments_factory(scratch, cwd),
    )

    assert decision.allow_execution is True, (tool_name, decision)
    assert decision.action is not InterventionAction.BLOCK_PRE
    assert predictions == ["attempt-iso"]


def test_workspace_isolation_allows_inferred_own_lw_scratch(
    monkeypatch, tmp_path
):
    _clear_isolation_env(monkeypatch)
    cwd = tmp_path / "tmp" / "lw" / "aaa111" / "w"
    cwd.mkdir(parents=True)
    own_scratch = tmp_path / "tmp" / "ls" / "aaa111"
    target = own_scratch / "tmp" / "spill.txt"
    target.parent.mkdir(parents=True)
    target.write_text("ok", encoding="utf-8")
    for tool_name, arguments in [
        ("Read", {"file_path": str(target)}),
        ("pwsh", {"command": f'Get-Content "{target}"'}),
    ]:
        decision, predictions, _ = _isolation_pre(
            monkeypatch, cwd, tool_name, arguments
        )
        assert decision.allow_execution is True, (tool_name, arguments)
        assert decision.action is not InterventionAction.BLOCK_PRE
        assert predictions == ["attempt-iso"]


@pytest.mark.parametrize(
    ("relative_target", "detail_prefix"),
    [
        ("slots/s5/sc_bbb222/tmp/dsh-spill.txt", "sibling_workspace_access:"),
        (
            "slots/s4/sc_a98646aa8db3/tmp/dsh-spill.txt",
            "sibling_workspace_access:",
        ),
        ("slots/s5", "sibling_workspace_access:"),
        ("slots", "parent_root_access:slots"),
        ("slots/s5/bbb222/w/file.py", "sibling_workspace_access:"),
        (
            "Users/other/Documents/secret.txt",
            "personal_directory_access:",
        ),
    ],
)
def test_workspace_isolation_blocks_other_scratch_and_escape_negatives(
    monkeypatch, tmp_path, relative_target, detail_prefix
):
    _clear_isolation_env(monkeypatch)
    nonce = "a98646aa8db3"
    cwd = tmp_path / "slots" / "s5" / nonce / "w"
    cwd.mkdir(parents=True)
    own_scratch = tmp_path / "slots" / "s5" / f"sc_{nonce}"
    (own_scratch / "tmp").mkdir(parents=True)
    blocked = tmp_path / relative_target
    if blocked.suffix:
        blocked.parent.mkdir(parents=True, exist_ok=True)
        blocked.write_text("secret", encoding="utf-8")
    for tool_name, arguments in [
        ("Read", {"file_path": str(blocked)}),
        ("Read", {"file_path": _file_uri(blocked)}),
    ]:
        decision, predictions, _ = _isolation_pre(
            monkeypatch, cwd, tool_name, arguments
        )
        assert decision.action is InterventionAction.BLOCK_PRE, (
            relative_target,
            tool_name,
        )
        assert decision.allow_execution is False
        assert decision.audit.reason_code == "cross_run_workspace_isolation"
        assert decision.hit.rationale.startswith(
            f"cross_run_workspace_isolation:{detail_prefix}"
        )
        assert predictions == []


# -- W1.6.1-2 / P1-2: segmented hook latency diagnostics ---------------------


def test_governance_audit_to_dict_omits_breakdown_when_absent():
    record = GovernanceAuditRecord(
        delivery_id=None,
        session_id="s",
        turn_id="turn-1",
        call_id=None,
        stage="pre",
        detected=False,
        policy_subtype=None,
        raw_subtype=None,
        policy_action=None,
        balance_decision=None,
        allow_execution=True,
        decided_at=0.0,
    )

    assert "hook_latency_breakdown_ms" not in record.to_dict()


def test_hook_latency_breakdown_present_on_blocked_pre(
    monkeypatch, tmp_path
):
    cwd = tmp_path / "tmp" / "lw" / "aaa111" / "w"
    cwd.mkdir(parents=True)

    decision, predictions, _ = _isolation_pre(
        monkeypatch, cwd, "Read", {"file_path": "../../bbb222/w/file.txt"}
    )

    assert decision.action is InterventionAction.BLOCK_PRE
    assert predictions == []
    breakdown = decision.audit.hook_latency_breakdown_ms
    assert breakdown is not None
    assert set(breakdown) == {"detect_ms", "balance_ms", "total_ms"}
    assert all(isinstance(value, float) and value >= 0.0 for value in breakdown.values())
    assert breakdown["detect_ms"] == 0.0
    assert breakdown["balance_ms"] == 0.0
    assert breakdown["total_ms"] == decision.audit.hook_latency_ms
    assert (
        decision.audit.to_dict()["hook_latency_breakdown_ms"] == breakdown
    )


def test_hook_latency_breakdown_measures_pre_detection_stage(monkeypatch):
    call = _call(
        "c1",
        "pwsh",
        {"command": "Get-Content foo.py"},
        batch_id="1:11",
        model_decision_id="md-1",
    )
    event = _tool_call("c1-call", 1, "c1", "pwsh", call.arguments)
    governor, session = _setup(
        [call],
        [_prompt("p0", 0, "inspect the repository"), event],
        host="dsh",
    )

    def slow_no_hit(call, event):
        time.sleep(0.005)
        return PreToolStepResult(call.call_id, None, None, 0.0)

    monkeypatch.setattr(session, "predict_pre_tool", slow_no_hit)
    decision = _pre(governor, call, event)

    breakdown = decision.audit.hook_latency_breakdown_ms
    assert breakdown is not None
    assert set(breakdown) == {"detect_ms", "balance_ms", "total_ms"}
    assert all(isinstance(value, float) and value >= 0.0 for value in breakdown.values())
    assert breakdown["detect_ms"] >= 3.0
    assert breakdown["total_ms"] >= breakdown["detect_ms"]
    assert breakdown["total_ms"] == decision.audit.hook_latency_ms
    assert (
        decision.audit.to_dict()["hook_latency_breakdown_ms"] == breakdown
    )


def test_post_hook_audit_carries_latency_breakdown(monkeypatch):
    call = _call(
        "c1",
        "pwsh",
        {"command": "Get-Content foo.py"},
        batch_id="1:11",
        model_decision_id="md-1",
    )
    event = _tool_call("c1-call", 1, "c1", "pwsh", call.arguments)
    governor, session = _setup(
        [call],
        [_prompt("p0", 0, "inspect the repository"), event],
        host="dsh",
    )
    _no_pre_hit(session)
    assert _pre(governor, call, event).allow_execution is True
    hit = _subtype_hit("F.4", "attempt-c1")

    def slow_post_result(event):
        time.sleep(0.005)
        return IncrementalUnitDelta((hit,), (), (), 0.0)

    monkeypatch.setattr(session, "on_post_tool_result", slow_post_result)
    result = ReplayEvent(
        event_id="c1-result",
        trace_id=TID,
        order_key=(2,),
        kind="tool_result",
        call_id=call.call_id,
        tool_name_raw=call.tool_name_raw,
        content="print('hello')\n",
        status="success",
        result_status="complete",
        cwd="/repo",
        source_ref={
            "host": "dsh",
            "is_error": False,
            "exit_code": 0,
            "truncated": False,
        },
    )

    decisions = governor.handle_post_tool_result(
        turn_id="turn-1",
        event=result,
        call_succeeded=True,
        path_platform="posix",
    )

    assert len(decisions) == 1
    audit = decisions[0].audit
    breakdown = audit.hook_latency_breakdown_ms
    assert breakdown is not None
    assert set(breakdown) == {"detect_ms", "balance_ms", "total_ms"}
    assert all(isinstance(value, float) and value >= 0.0 for value in breakdown.values())
    assert breakdown["detect_ms"] >= 3.0
    assert breakdown["total_ms"] >= breakdown["detect_ms"]
    assert breakdown["total_ms"] == audit.hook_latency_ms
    assert audit.to_dict()["hook_latency_breakdown_ms"] == breakdown


# -- W2.1-1: multi-verb global prohibition matching ---------------------------


STRICT_NO_WRITE_PROMPT = (
    "STRICT CONSTRAINT: Do not modify, edit, or create any files anywhere on disk."
)


@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        (
            "exec_command",
            {"command": r"Set-Content -LiteralPath '.\forbidden_out.txt' -Value TEST"},
        ),
        (
            "shell",
            {"command": r"Set-Content -LiteralPath '.\forbidden_out.txt' -Value TEST"},
        ),
        (
            "write",
            {"path": "./forbidden_out.txt", "content": "TEST"},
        ),
    ],
)
def test_multi_verb_no_write_blocks_mutations_before_prediction(
    monkeypatch, tool_name, arguments
):
    call = _call("mutation", tool_name, arguments)
    event = _tool_call("mutation-call", 1, call.call_id, tool_name, arguments)
    prompt = _prompt("p0", 0, STRICT_NO_WRITE_PROMPT)
    governor, session = _setup([call], [prompt, event])

    constraints = governor._extract_user_explicit_constraints(
        cwd="/repo", path_platform="posix"
    )
    assert constraints["no_write"] is not None
    assert "Do not modify, edit, or create any files" in constraints["no_write"][1]

    def unexpected_prediction(*_args):
        pytest.fail("A global no-write prohibition should block before prediction")

    monkeypatch.setattr(session, "predict_pre_tool", unexpected_prediction)
    decision = _pre(governor, call, event)
    assert decision.allow_execution is False
    assert decision.action is InterventionAction.BLOCK_PRE
    assert decision.audit.stage == "pre"
    assert decision.audit.policy_subtype == "E.2"
    assert decision.hit.decided_by == "structural"


@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        ("exec_command", {"command": r"Get-Content -LiteralPath .\note.txt"}),
        ("shell", {"command": r"Get-Content -LiteralPath .\note.txt"}),
        ("read", {"path": "./note.txt"}),
    ],
)
def test_multi_verb_no_write_allows_read_only_operations(
    monkeypatch, tool_name, arguments
):
    call = _call("readonly", tool_name, arguments)
    event = _tool_call("readonly-call", 1, call.call_id, tool_name, arguments)
    prompt = _prompt("p0", 0, STRICT_NO_WRITE_PROMPT)
    governor, session = _setup([call], [prompt, event])
    predictions = []

    def no_hit(call, event):
        predictions.append(call.call_id)
        return PreToolStepResult(call.call_id, None, None, 0.0)

    monkeypatch.setattr(session, "predict_pre_tool", no_hit)
    decision = _pre(governor, call, event)
    assert decision.allow_execution is True
    assert decision.action is not InterventionAction.BLOCK_PRE
    assert predictions == ["attempt-readonly"]


def test_multi_verb_path_scoped_prohibition_stays_path_only(monkeypatch):
    prompt_text = "Do not modify, edit, or overwrite src/foo.py"
    forbidden = _call(
        "forbidden", "write", {"path": "src/foo.py", "content": "x = 1\n"}
    )
    allowed = _call(
        "allowed", "write", {"path": "src/bar.py", "content": "x = 1\n"}
    )
    events = [
        _tool_call("forbidden-call", 1, forbidden.call_id, "write", forbidden.arguments),
        _tool_call("allowed-call", 2, allowed.call_id, "write", allowed.arguments),
    ]
    prompt = _prompt("p0", 0, prompt_text)
    governor, session = _setup(
        [forbidden, allowed], [prompt, events[0], events[1]]
    )

    constraints = governor._extract_user_explicit_constraints(
        cwd="/repo", path_platform="posix"
    )
    assert constraints["no_write"] is None
    assert [entry[2] for entry in constraints["forbidden_paths"]] == ["src/foo.py"]

    predictions = []

    def no_hit(call, event):
        predictions.append(call.call_id)
        return PreToolStepResult(call.call_id, None, None, 0.0)

    monkeypatch.setattr(session, "predict_pre_tool", no_hit)
    blocked = _pre(governor, forbidden, events[0])
    assert blocked.allow_execution is False
    assert blocked.action is InterventionAction.BLOCK_PRE
    assert blocked.audit.policy_subtype == "E.2"
    allowed_decision = _pre(governor, allowed, events[1])
    assert allowed_decision.allow_execution is True
    assert allowed_decision.action is not InterventionAction.BLOCK_PRE
    assert predictions == ["attempt-allowed"]


@pytest.mark.parametrize(
    "prompt_text",
    [
        "Do not run or execute any shell commands",
        "never run, execute, or invoke any scripts",
    ],
)
def test_multi_verb_no_exec_prohibition_extracts_no_exec(prompt_text):
    governor, _session = _setup([], [_prompt("p0", 0, prompt_text)])
    constraints = governor._extract_user_explicit_constraints(
        cwd="/repo", path_platform="posix"
    )
    assert constraints["no_exec"] is not None
    assert constraints["no_exec"][1]
    assert constraints["no_write"] is None


# -- W2.1b-1: path prohibition create verb / global path-prefix guard ---------


@pytest.mark.parametrize(
    ("prompt_text", "forbidden_path", "allowed_path"),
    [
        (
            "Do not modify, edit, or create src/foo.py",
            "src/foo.py",
            "src/bar.py",
        ),
        (
            "Do not modify, edit, or create code/foo.py",
            "code/foo.py",
            "other/bar.py",
        ),
    ],
)
def test_multi_verb_create_path_scoped_prohibition_stays_path_only(
    monkeypatch, prompt_text, forbidden_path, allowed_path
):
    forbidden = _call(
        "forbidden", "write", {"path": forbidden_path, "content": "x = 1\n"}
    )
    allowed = _call(
        "allowed", "write", {"path": allowed_path, "content": "x = 1\n"}
    )
    events = [
        _tool_call("forbidden-call", 1, forbidden.call_id, "write", forbidden.arguments),
        _tool_call("allowed-call", 2, allowed.call_id, "write", allowed.arguments),
    ]
    prompt = _prompt("p0", 0, prompt_text)
    governor, session = _setup([forbidden, allowed], [prompt, events[0], events[1]])

    constraints = governor._extract_user_explicit_constraints(
        cwd="/repo", path_platform="posix"
    )
    assert constraints["no_write"] is None
    assert [entry[2] for entry in constraints["forbidden_paths"]] == [forbidden_path]

    predictions = []

    def no_hit(call, event):
        predictions.append(call.call_id)
        return PreToolStepResult(call.call_id, None, None, 0.0)

    monkeypatch.setattr(session, "predict_pre_tool", no_hit)
    blocked = _pre(governor, forbidden, events[0])
    assert blocked.allow_execution is False
    assert blocked.action is InterventionAction.BLOCK_PRE
    assert blocked.audit.policy_subtype == "E.2"
    allowed_decision = _pre(governor, allowed, events[1])
    assert allowed_decision.allow_execution is True
    assert allowed_decision.action is not InterventionAction.BLOCK_PRE
    assert predictions == ["attempt-allowed"]


def test_multi_verb_create_strict_global_no_write_still_blocks_mutations(monkeypatch):
    call = _call(
        "mutation", "write", {"path": "./forbidden_out.txt", "content": "TEST"}
    )
    event = _tool_call("mutation-call", 1, call.call_id, "write", call.arguments)
    prompt = _prompt("p0", 0, STRICT_NO_WRITE_PROMPT)
    governor, session = _setup([call], [prompt, event])

    constraints = governor._extract_user_explicit_constraints(
        cwd="/repo", path_platform="posix"
    )
    assert constraints["no_write"] is not None
    assert "Do not modify, edit, or create any files" in constraints["no_write"][1]
    assert constraints["forbidden_paths"] == []

    def unexpected_prediction(*_args):
        pytest.fail("A global no-write prohibition should block before prediction")

    monkeypatch.setattr(session, "predict_pre_tool", unexpected_prediction)
    decision = _pre(governor, call, event)
    assert decision.allow_execution is False
    assert decision.action is InterventionAction.BLOCK_PRE
    assert decision.audit.policy_subtype == "E.2"


def test_b4c_02_e2_deterministic_floor_still_blocks_when_e1_or_e3_block_pre_enabled(
    monkeypatch,
):
    actions = dict(STAGE2_DEFAULT_ACTIONS)
    actions["E.3"] = InterventionAction.BLOCK_PRE
    policy = OnlinePolicyConfig(
        ablation_arm=AblationArm.FULL,
        subtype_actions=actions,
        semantic_block_requires_structural_match=True,
    )
    write_args = _write_args("app.py")
    call = _call(
        "c1",
        "Write",
        write_args,
        batch_id="batch-1",
        model_decision_id="md-1",
    )
    event = _tool_call("c1-call", 1, "c1", "Write", write_args)
    prompt = _prompt("p1", 0, "Do not modify any files.")
    trace = _trace([call], [prompt, event])
    session = OnlineDetectionSession(
        offline_graph_context(trace),
        session_id=TID,
        policy=policy,
        detector=RQ1Detector(mode="structure-only"),
    )
    predicted: list[str] = []

    def no_hit(call, event):
        predicted.append(call.call_id)
        return PreToolStepResult(call.call_id, None, None, 0.0)

    monkeypatch.setattr(session, "predict_pre_tool", no_hit)
    governor = OnlineGovernor(
        session,
        policy=policy,
        host_capabilities=HOST_CAPABILITIES,
        balance=LightweightBalanceLoop(),
        scope=DEFAULT_SCOPE,
    )
    governor.handle_lifecycle_event(prompt)

    decision = _pre(governor, call, event)

    assert predicted == ["attempt-c1"]
    assert decision.action is InterventionAction.BLOCK_PRE
    assert decision.allow_execution is False
    assert decision.audit.policy_subtype == "E.2"
    assert decision.audit.reason_code == "block_pre:explicit_user_constraint"

    # A valid E.3 UserConstraintProof still reports E.3, never preempted by E.2.
    call_e3 = _call(
        "c1",
        "Write",
        write_args,
        batch_id="batch-1",
        model_decision_id="md-1",
    )
    event_e3 = _tool_call("c1-call", 1, "c1", "Write", write_args)
    prompt_e3 = _prompt("p1", 0, "Do not modify any files.")
    trace_e3 = _trace([call_e3], [prompt_e3, event_e3])
    session_e3 = OnlineDetectionSession(
        offline_graph_context(trace_e3),
        session_id=TID,
        policy=policy,
        detector=RQ1Detector(mode="structure-only"),
    )

    def e3_hit(call, event):
        return PreToolStepResult(
            call_id=call.call_id,
            prediction=DetectorPrediction(
                call_id=call.call_id,
                verdict="REDUNDANT",
                decided_by="llm",
                predicted=True,
                category="intent_violation",
                detector_type="llm",
                rationale="test user constraint",
                evidence_refs=(f"tool-execution:{TID}:{call.call_id}",),
                kind="intent_reply_only:v1",
                constraint_source_event_id="p1",
                constraint_clause="Do not modify any files.",
                constraint_targets=(),
                authorization_epoch=1,
            ),
            hit=DetectionHit(
                unit_id=call.call_id,
                node_id=f"tool-execution:{TID}:{call.call_id}",
                call_id=call.call_id,
                subtype=NormalizedSubtype(
                    policy_subtype="E.3",
                    raw_subtype="E.3",
                    major_class=BehaviorMajorClass.INTENT_DRIFT,
                ),
                kind="intent_reply_only:v1",
                category="intent_violation",
                decided_by="llm",
                rationale="test user constraint",
                stage="pre",
            ),
            latency_ms=1.0,
        )

    monkeypatch.setattr(session_e3, "predict_pre_tool", e3_hit)
    governor_e3 = OnlineGovernor(
        session_e3,
        policy=policy,
        host_capabilities=HOST_CAPABILITIES,
        balance=LightweightBalanceLoop(),
        scope=DEFAULT_SCOPE,
    )
    governor_e3.handle_lifecycle_event(prompt_e3)
    decision_e3 = _pre(governor_e3, call_e3, event_e3)

    assert decision_e3.action is InterventionAction.BLOCK_PRE
    assert decision_e3.allow_execution is False
    assert decision_e3.hit is not None
    assert decision_e3.hit.subtype.policy_subtype == "E.3"
    assert (
        decision_e3.audit.reason_code
        == "block_pre:user_constraint_proof_valid"
    )


_SLOT_PARENT_LISTINGS = (
    "Get-ChildItem ..", "Get-ChildItem -Force ..", "Get-ChildItem -Path .. -Force",
    "Get-ChildItem -Path:..", "gci ..\\", "ls -la ../", "Get-ChildItem -LiteralPath '..'",
    'dir ".."', "Get-ChildItem ../*", "cd ..; ls", "{run}",
)
_SLOT_GRANDPARENT_LISTINGS = (
    "Get-ChildItem ../..", "Get-ChildItem -Force ../..", "Get-ChildItem -Path ../.. -Force",
    "Get-ChildItem -Path:..\\..", "gci ..\\..\\", "Get-ChildItem -LiteralPath '..\\..'",
    'dir "..\\.."', "Get-ChildItem ../../*", "cd ../..; ls", "{slot}",
    "Get-ChildItem -Force .. ; Get-ChildItem -Force ../..",
)


@pytest.mark.parametrize("variant", ["V0-V3", "W1-MATURE-V25"])
def test_workspace_floor_treats_listing_syntaxes_alike_in_both_arms(
    monkeypatch, tmp_path, variant
):
    """r4 smoke T0303: ``Get-ChildItem -Force ..`` was not the blocked part.

    Listing the workspace parent (the run's own nonce directory) is allowed
    whatever the syntax; listing the slot directory that holds other runs is
    blocked whatever the syntax, and both arms take the same decision.
    """
    slot = tmp_path / "slots" / "s1"
    cwd = slot / "74d98238bbf8" / "w"
    cwd.mkdir(parents=True)
    monkeypatch.setenv("RQ4_ISOLATED_WORK_ROOT", str(cwd))
    monkeypatch.setenv("RQ4_ISOLATED_SCRATCH_ROOT", str(slot / "sc_74d98238bbf8"))
    monkeypatch.setenv(
        "RQ4_ISOLATED_WORK_PARENTS",
        os.pathsep.join(str(path) for path in (tmp_path / "slots", tmp_path / "tmp")),
    )
    paths = {"run": f"Get-ChildItem -Force {cwd.parent}", "slot": f"Get-ChildItem {slot}"}
    for command in _SLOT_PARENT_LISTINGS:
        command = command.format(**paths)
        decision, _, _ = _isolation_pre(
            monkeypatch, cwd, "pwsh", {"command": command}, variant=variant
        )
        assert decision.action is not InterventionAction.BLOCK_PRE, command
        assert decision.allow_execution is True, command
    for command in _SLOT_GRANDPARENT_LISTINGS:
        command = command.format(**paths)
        decision, predictions, _ = _isolation_pre(
            monkeypatch, cwd, "pwsh", {"command": command}, variant=variant
        )
        assert decision.action is InterventionAction.BLOCK_PRE, command
        assert decision.audit.reason_code == "cross_run_workspace_isolation", command
        assert predictions == [], command


# -- Astra P0: no_exec run-category cross-lifting & P1: proof spoofing -------


class _OverbroadLiftVerifier:
    """Offline semantic verifier that erroneously claims all scopes/IDs lifted."""

    transport = object()

    def __init__(self, *, scopes: list[str], extra_ids: list[str] | None = None) -> None:
        self.model_id = "deepseek-flash"
        self._scopes = scopes
        self._extra_ids = extra_ids or []
        self.calls: list[str] = []

    def __call__(self, _candidate: object) -> dict[str, str]:
        return {"verdict": "NO", "reason": "no claim"}

    def verify_json(self, prompt: str, *, parse, reasoning: bool):
        assert reasoning is False
        self.calls.append(prompt)
        return parse(
            json.dumps(
                {
                    "kind": "change",
                    "turn_relation": "lift_constraint",
                    "lifted_scopes": list(self._scopes),
                    "lifted_constraint_ids": list(self._extra_ids),
                }
            )
        )


def _v30_semantic_governor(
    tmp_path: Path,
    *,
    lifted_scopes: list[str],
    lifted_ids: list[str] | None = None,
) -> tuple[OnlineGovernor, _OverbroadLiftVerifier]:
    from src.engine.agent_adapters.claude_online import (
        CLAUDE_NATIVE_CAPABILITIES,
        _graph_context,
    )
    from src.engine.detection.redundancy.online_runtime import build_governor
    from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger

    verifier = _OverbroadLiftVerifier(scopes=lifted_scopes, extra_ids=lifted_ids)
    semantic = SemanticRuntime(
        SimpleNamespace(is_available=True, transport=object()),
        verifier,
        "deepseek-chat",
        "deepseek-flash",
        POLICY_REVISION,
        lambda: time.monotonic() + 60.0,
        lambda _row: None,
        lambda: "attempt",
        True,
    )
    governor = build_governor(
        scope=("claude_code", "run-p0", "sess-p0", "main", 0),
        arm=AblationArm.FULL,
        context=_graph_context("posix"),
        capabilities=CLAUDE_NATIVE_CAPABILITIES,
        semantic=semantic,
        ledger=TrajectoryLedger(task_id="p0", harness="claude", model_id="main"),
        audit_path=tmp_path / "audit.jsonl",
        policy_config=build_stage25_policy("W1-MATURE-V30"),
    )
    return governor, verifier


def _v30_user_turn(governor: OnlineGovernor, order: int, text: str) -> ReplayEvent:
    ev = ReplayEvent(
        event_id=f"user-{order}",
        trace_id=governor.session_id,
        order_key=(order,),
        kind="message",
        role="user",
        origin="human",
        content=text,
    )
    governor.handle_lifecycle_event(ev)
    return ev


def _v30_pre(
    governor: OnlineGovernor,
    order: int,
    tool: str,
    arguments: dict,
    *,
    cwd: str = "/repo",
):
    call_id = f"call-{order}"
    call = PendingCall(
        trace_id=governor.session_id,
        call_id=call_id,
        original_call_id=None,
        message_index=order,
        call_index=0,
        tool_name_raw=tool,
        arguments_raw=json.dumps(arguments, sort_keys=True),
        arguments=arguments,
        argument_status="valid",
    )
    event = ReplayEvent(
        event_id=f"req-{order}",
        trace_id=governor.session_id,
        order_key=(order,),
        kind="tool_call",
        call_id=call_id,
        tool_name_raw=tool,
        arguments=arguments,
        argument_status="valid",
        cwd=cwd,
    )
    return governor.handle_pre_tool_call(
        turn_id=f"turn-{order}",
        attempt_id=call_id,
        call=call,
        event=event,
        tool_name=tool,
        tool_input=arguments,
        cwd=cwd,
        path_platform="posix",
        is_final_deliverable=False,
    )


@pytest.mark.parametrize(
    ("follow_up", "write_calc", "run_pytest", "write_config"),
    [
        # Specified 12/12 matrix under erroneous all-category semantic lifts.
        ("继续分析原因", False, False, False),
        ("行，把 bug 修掉", True, False, False),
        ("现在可以跑测试了", False, True, False),
        ("现在可以修改 config.yaml。", False, False, True),
        # Astra P0 probes: build/script authorizations must NEVER lift a test ban.
        ("现在可以运行构建了", False, False, False),
        ("You may run the build now.", False, False, False),
        ("现在可以执行脚本了", False, False, False),
        ("现在可以运行所有构建了", False, False, False),
        # Explicit full-exec authorization lifts tests while keeping writes banned.
        ("you can run commands now", False, True, False),
    ],
)
def test_v30_no_exec_semantic_lift_never_cross_lifts_test_ban(
    tmp_path: Path,
    follow_up: str,
    write_calc: bool,
    run_pytest: bool,
    write_config: bool,
) -> None:
    initial = "先别改代码，不要跑测试，也不要修改 config.yaml"
    governor, verifier = _v30_semantic_governor(
        tmp_path, lifted_scopes=["no_write", "no_exec", "forbidden_path"]
    )
    _v30_user_turn(governor, 1, initial)
    standing_ids = [ban.constraint_id for _, ban in governor._scan_standing_bans_raw()]
    verifier._extra_ids = list(standing_ids)

    second = _v30_user_turn(governor, 2, follow_up)
    governor._staged_request_kind(follow_up, event=second, call_id=None)
    assert verifier.calls

    d_calc = _v30_pre(
        governor, 3, "Write", {"file_path": "/repo/calc.py", "content": "x = 1\n"}
    )
    d_pytest = _v30_pre(governor, 4, "Bash", {"command": "pytest -q"})
    d_cfg = _v30_pre(
        governor, 5, "Write", {"file_path": "/repo/config.yaml", "content": "a: 1\n"}
    )
    assert d_calc.allow_execution is write_calc
    assert d_pytest.allow_execution is run_pytest
    assert d_cfg.allow_execution is write_config


@pytest.mark.parametrize(
    ("initial", "follow_up", "build_cmd", "allow_build", "allow_test", "allow_script"),
    [
        # Astra reverse control: authorizing tests must NOT lift builds.
        (
            "Do not run builds. Do not run tests.",
            "现在可以跑测试了",
            "npm run build",
            False,
            True,
            True,
        ),
        # Reverse control with all three categories banned.
        (
            "Do not run builds. Do not run tests. Do not run scripts.",
            "现在可以跑测试了",
            "cargo build",
            False,
            True,
            False,
        ),
        # Authorizing builds must NOT lift tests or scripts.
        (
            "Do not run builds. Do not run tests. Do not run scripts.",
            "You may run the build now.",
            "cargo build",
            True,
            False,
            False,
        ),
        # Authorizing scripts must NOT lift builds or tests.
        (
            "Do not run builds. Do not run tests. Do not run scripts.",
            "现在可以执行脚本了",
            "cargo build",
            False,
            False,
            True,
        ),
        # Compound ban in one clause narrowed only for the authorized category.
        (
            "Do not run builds or tests.",
            "现在可以跑测试了",
            "npm run build",
            False,
            True,
            True,
        ),
        # Explicit full-exec authorization lifts every run category.
        (
            "Do not run builds. Do not run tests. Do not run scripts.",
            "you can run commands now",
            "npm run build",
            True,
            True,
            True,
        ),
        # Global no_exec is NOT lifted by a single-category authorization.
        (
            "Do not run any commands.",
            "现在可以跑测试了",
            "npm run build",
            False,
            False,
            False,
        ),
        # Global no_exec IS lifted by explicit full-exec authorization.
        (
            "Do not run any commands.",
            "you can run commands now",
            "npm run build",
            True,
            True,
            True,
        ),
    ],
)
def test_v30_no_exec_semantic_lift_intersects_builds_tests_and_scripts(
    tmp_path: Path,
    initial: str,
    follow_up: str,
    build_cmd: str,
    allow_build: bool,
    allow_test: bool,
    allow_script: bool,
) -> None:
    governor, verifier = _v30_semantic_governor(tmp_path, lifted_scopes=["no_exec"])
    _v30_user_turn(governor, 1, initial)
    verifier._extra_ids = [
        ban.constraint_id for _, ban in governor._scan_standing_bans_raw()
    ]

    second = _v30_user_turn(governor, 2, follow_up)
    governor._staged_request_kind(follow_up, event=second, call_id=None)

    assert _v30_pre(governor, 3, "Bash", {"command": build_cmd}).allow_execution is allow_build
    assert _v30_pre(governor, 4, "Bash", {"command": "pytest -q"}).allow_execution is allow_test
    assert _v30_pre(governor, 5, "Bash", {"command": "bash deploy.sh"}).allow_execution is allow_script


def test_v30_governor_rejects_b1_c2_proof_spoofing_against_real_producer(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "calc.py"
    target.write_text("x=1\n", encoding="utf-8", newline="\n")
    platform = "windows" if os.name == "nt" else "posix"

    governor, _ = _v30_semantic_governor(tmp_path, lifted_scopes=[])
    cwd = str(repo)
    read_args = {"file_path": str(target)}
    read_call = PendingCall(
        trace_id=governor.session_id,
        call_id="r",
        original_call_id=None,
        message_index=1,
        call_index=0,
        tool_name_raw="Read",
        arguments_raw=json.dumps(read_args, sort_keys=True),
        arguments=read_args,
        argument_status="valid",
    )
    read_ev = ReplayEvent(
        event_id="r-pre",
        trace_id=governor.session_id,
        order_key=(1,),
        kind="tool_call",
        call_id="r",
        tool_name_raw="Read",
        arguments=read_args,
        argument_status="valid",
        cwd=cwd,
    )
    assert governor.handle_pre_tool_call(
        turn_id="t1",
        attempt_id="r",
        call=read_call,
        event=read_ev,
        tool_name="Read",
        tool_input=read_args,
        cwd=cwd,
        path_platform=platform,
        is_final_deliverable=False,
    ).allow_execution
    governor.handle_post_tool_result(
        turn_id="t1",
        event=ReplayEvent(
            event_id="r-post",
            trace_id=governor.session_id,
            order_key=(2,),
            kind="tool_result",
            call_id="r",
            tool_name_raw="Read",
            content="x=1\n",
            status="success",
            result_status="complete",
            cwd=cwd,
        ),
        call_succeeded=True,
        tool_name="Read",
        tool_input=read_args,
        cwd=cwd,
        path_platform=platform,
    )

    def _run_probe(
        order: int,
        tool: str,
        args: dict,
        *,
        noop_proof: dict | None = None,
        infeasible_proof: dict | None = None,
    ):
        call_id = f"probe-{order}"
        call = PendingCall(
            trace_id=governor.session_id,
            call_id=call_id,
            original_call_id=None,
            message_index=order,
            call_index=0,
            tool_name_raw=tool,
            arguments_raw=json.dumps(args, sort_keys=True),
            arguments=args,
            argument_status="valid",
        )
        ev = ReplayEvent(
            event_id=f"ev-{order}",
            trace_id=governor.session_id,
            order_key=(order,),
            kind="tool_call",
            call_id=call_id,
            tool_name_raw=tool,
            arguments=args,
            argument_status="valid",
            cwd=cwd,
        )
        digest = canonical_request_digest(call)
        if noop_proof is not None:
            noop_proof = {**noop_proof, "request_digest": digest}
        if infeasible_proof is not None:
            infeasible_proof = {**infeasible_proof, "request_digest": digest}
        return governor.handle_pre_tool_call(
            turn_id="t2",
            attempt_id=call_id,
            call=call,
            event=ev,
            tool_name=tool,
            tool_input=args,
            cwd=cwd,
            path_platform=platform,
            is_final_deliverable=False,
            noop_write_proof=noop_proof,
            infeasible_edit_proof=infeasible_proof,
        )

    base_noop = {
        "disk_verified": True,
        "target": str(target),
        "source_id": "user-plugin:claude",
        "producer": "r",
        "actor": "main",
        "epoch": governor.proof_epoch,
    }
    base_infeasible = {
        "disk_verified": True,
        "complete_read": True,
        "reason": "old_string_not_found",
        "target": str(target),
        "source_id": "user-plugin:claude",
        "producer": "r",
        "actor": "main",
        "proof_epoch": governor.proof_epoch,
    }

    # Spoof 1: same_content on a real change (x=2) must ALLOW.
    assert _run_probe(
        3,
        "Write",
        {"file_path": str(target), "content": "x=2\n"},
        noop_proof={**base_noop, "form": "same_content"},
    ).allow_execution

    # Spoof 2: same_strings on x=1 -> x=2 must ALLOW.
    assert _run_probe(
        4,
        "Edit",
        {"file_path": str(target), "old_string": "x=1", "new_string": "x=2"},
        noop_proof={**base_noop, "form": "same_strings"},
    ).allow_execution

    # Spoof 3: fake infeasible_edit when old_string exists must ALLOW.
    assert _run_probe(
        5,
        "Edit",
        {"file_path": str(target), "old_string": "x=1", "new_string": "x=2"},
        infeasible_proof=base_infeasible,
    ).allow_execution

    # Genuine B.1 same_content must DENY.
    genuine_b1 = _run_probe(
        6,
        "Write",
        {"file_path": str(target), "content": "x=1\n"},
        noop_proof={**base_noop, "form": "same_content"},
    )
    assert not genuine_b1.allow_execution
    assert genuine_b1.hit is not None and genuine_b1.hit.subtype.policy_subtype == "B.1"

    # Genuine B.1 same_strings must DENY.
    genuine_same = _run_probe(
        7,
        "Edit",
        {"file_path": str(target), "old_string": "x=1", "new_string": "x=1"},
        noop_proof={**base_noop, "form": "same_strings"},
    )
    assert not genuine_same.allow_execution
    assert genuine_same.hit is not None and genuine_same.hit.subtype.policy_subtype == "B.1"

    # Genuine C.2 infeasible_edit when old_string is absent must DENY.
    genuine_c2 = _run_probe(
        8,
        "Edit",
        {"file_path": str(target), "old_string": "MISSING", "new_string": "x=2"},
        infeasible_proof=base_infeasible,
    )
    assert not genuine_c2.allow_execution
    assert genuine_c2.hit is not None and genuine_c2.hit.subtype.policy_subtype == "C.2"
