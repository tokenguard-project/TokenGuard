"""W1-3: cooldown clock fix and audit target/batch/visibility enrichment.

Covers the DSH single-user-turn clock bug (one turn_id for every tool call),
per-target cooldown separation for shell detours, sibling batch suppression,
withdrawn/conflicted delivery rollback, and post-tool audit target metadata.
"""

from __future__ import annotations

import hashlib
import json

from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.balance.lightweight_loop import LightweightBalanceLoop
from src.engine.detection.redundancy.online_engine import (
    DetectionHit,
    OnlineDetectionSession,
    PreToolStepResult,
)
from src.engine.detection.redundancy.online_governor import OnlineGovernor
from src.engine.detection.redundancy.online_policy import (
    AblationArm,
    BehaviorMajorClass,
    InterventionAction,
    NormalizedSubtype,
    OnlinePolicyConfig,
)
from src.engine.detection.redundancy.request_detection import RQ1Detector
from src.engine.evaluation.units import agent_message_indices, model_message_id
from src.engine.modeling.observation.records import (
    PendingCall,
    ReplayEvent,
    TraceBundle,
)

TID = "t"
DEFAULT_SCOPE = ("host", "run", TID, "actor-1", 0)
HOST_CAPABILITIES = frozenset(
    {"pre_tool_deny", "prompt_context", "in_flight_cancel"}
)


def _call(
    call_id: str,
    tool_name: str,
    arguments: dict,
    *,
    message_index: int,
    model_decision_id: str | None = None,
    batch_id: str | None = None,
) -> PendingCall:
    source_ref = {}
    if model_decision_id is not None:
        source_ref["model_decision_id"] = model_decision_id
    return PendingCall(
        trace_id=TID,
        call_id=call_id,
        original_call_id=None,
        message_index=message_index,
        call_index=0,
        tool_name_raw=tool_name,
        arguments_raw=json.dumps(arguments),
        arguments=arguments,
        argument_status="valid",
        source_ref=source_ref,
        batch_id=batch_id,
    )


def _event(event_id: str, order: int, kind: str, **kwargs) -> ReplayEvent:
    return ReplayEvent(
        event_id=event_id,
        trace_id=TID,
        order_key=(order,),
        kind=kind,
        **kwargs,
    )


def _trace(
    calls: tuple[PendingCall, ...], events: tuple[ReplayEvent, ...]
) -> TraceBundle:
    return TraceBundle(
        trace_id=TID,
        source="github",
        channel="test",
        dialect="entire-claude",
        cwd="/repo",
        path_platform="posix",
        calls=calls,
        events=events,
    )


def _session(trace: TraceBundle, policy: OnlinePolicyConfig):
    message_units = {
        event_id: model_message_id(trace.trace_id, index)
        for event_id, index in agent_message_indices(
            trace, strict=False
        ).items()
    }
    return OnlineDetectionSession(
        offline_graph_context(trace),
        session_id=trace.trace_id,
        policy=policy,
        detector=RQ1Detector(mode="structure-only"),
        message_units=message_units,
    )


def _policy(*, cooldown: int = 2) -> OnlinePolicyConfig:
    return OnlinePolicyConfig(
        ablation_arm=AblationArm.FULL,
        post_remind_cooldown_turns=cooldown,
    )


def _governor(session, policy: OnlinePolicyConfig) -> OnlineGovernor:
    return OnlineGovernor(
        session,
        policy=policy,
        host_capabilities=HOST_CAPABILITIES,
        balance=LightweightBalanceLoop(),
        scope=DEFAULT_SCOPE,
    )


def _tool_trace(specs):
    """Build a trace for (call_id, tool_name, arguments, model_id, batch_id)."""

    calls = []
    events: list[ReplayEvent] = [
        _event(
            "prompt",
            0,
            "message",
            role="user",
            origin="human",
            content="investigate",
        )
    ]
    order = 1
    for index, spec in enumerate(specs):
        call_id, tool_name, arguments, model_decision_id, batch_id = spec
        calls.append(
            _call(
                call_id,
                tool_name,
                dict(arguments),
                message_index=index,
                model_decision_id=model_decision_id,
                batch_id=batch_id,
            )
        )
        events.append(
            _event(
                f"{call_id}-call",
                order,
                "tool_call",
                call_id=call_id,
                tool_name_raw=tool_name,
                arguments=dict(arguments),
                argument_status="valid",
            )
        )
        order += 1
    return _trace(tuple(calls), tuple(events))


def _shell_trace(specs):
    """Build a trace for (call_id, command, model_decision_id, batch_id)."""

    return _tool_trace(
        [
            (call_id, "Bash", {"command": command}, model_id, batch_id)
            for call_id, command, model_id, batch_id in specs
        ]
    )


def _index(trace: TraceBundle):
    return (
        {call.call_id: call for call in trace.calls},
        {event.event_id: event for event in trace.events},
    )


def _pre(
    governor: OnlineGovernor,
    calls,
    events,
    call_id: str,
    *,
    turn_id: str = "dsh-turn-1",
    cwd: str | None = None,
    attempt_id: str | None = None,
    tool_name: str | None = None,
    tool_input: dict | None = None,
):
    call = calls[call_id]
    args = (
        dict(tool_input)
        if tool_input is not None
        else dict(call.arguments or {})
    )
    return governor.handle_pre_tool_call(
        turn_id=turn_id,
        attempt_id=attempt_id or f"attempt-{call_id}",
        call=call,
        event=events[f"{call_id}-call"],
        tool_name=tool_name or call.tool_name_raw or "Bash",
        tool_input=args,
        cwd=cwd,
        is_final_deliverable=False,
        path_platform="posix",
    )


def _f4_hit(call_id: str, *, stage: str = "post") -> DetectionHit:
    return DetectionHit(
        unit_id="u1",
        node_id=f"node:{call_id}",
        call_id=call_id,
        subtype=NormalizedSubtype(
            "F.4", "F.4", BehaviorMajorClass.LOW_EFFICIENCY
        ),
        kind="detour:v1",
        category="low_efficiency",
        decided_by="structural",
        rationale="shell detour",
        stage=stage,
    )


def test_single_dsh_turn_distinct_model_decisions_advance_cooldown():
    policy = _policy(cooldown=2)
    trace = _shell_trace(
        [
            ("c1", "cat a.py", "md-1", None),
            ("c2", "cat a.py", "md-2", None),
            ("c3", "cat a.py", "md-3", None),
            ("c4", "cat a.py", "md-4", None),
        ]
    )
    governor = _governor(_session(trace, policy), policy)
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    for call_id in ("c1", "c2", "c3", "c4"):
        _pre(governor, calls, events, call_id, turn_id="dsh-turn-1")

    g1 = governor._deliver_hit(_f4_hit("c1"), turn_id="dsh-turn-1")
    g2 = governor._deliver_hit(_f4_hit("c2"), turn_id="dsh-turn-1")
    g3 = governor._deliver_hit(_f4_hit("c3"), turn_id="dsh-turn-1")
    g4 = governor._deliver_hit(_f4_hit("c4"), turn_id="dsh-turn-1")

    assert g1.action is InterventionAction.GUIDE_POST
    assert g1.payload is not None
    assert g2.action is InterventionAction.OBSERVE_ONLY
    assert g2.payload is None
    assert g2.audit.reason_code == "post_remind_cooldown:F.4"
    assert g3.action is InterventionAction.GUIDE_POST
    assert g3.payload is not None
    assert g4.action is InterventionAction.OBSERVE_ONLY
    assert g4.audit.reason_code == "post_remind_cooldown:F.4"


def test_per_target_shell_detours_do_not_suppress_each_other():
    policy = _policy(cooldown=4)
    trace = _shell_trace(
        [
            ("a1", "cat a.py", "md-a1", None),
            ("b1", "cat b.py", "md-b1", None),
            ("a2", "cat a.py", "md-a2", None),
            ("b2", "cat b.py", "md-b2", None),
        ]
    )
    governor = _governor(_session(trace, policy), policy)
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    for call_id in ("a1", "b1", "a2", "b2"):
        _pre(governor, calls, events, call_id, turn_id="dsh-turn-1")

    target_a = governor._audit_target_key("attempt-a1")
    target_b = governor._audit_target_key("attempt-b1")
    assert target_a is not None and target_b is not None
    assert target_a != target_b
    # Same command on the same file remains the same opaque target.
    assert target_a == governor._audit_target_key("attempt-a2")

    ga1 = governor._deliver_hit(_f4_hit("a1"), turn_id="dsh-turn-1")
    gb1 = governor._deliver_hit(_f4_hit("b1"), turn_id="dsh-turn-1")
    ga2 = governor._deliver_hit(_f4_hit("a2"), turn_id="dsh-turn-1")
    gb2 = governor._deliver_hit(_f4_hit("b2"), turn_id="dsh-turn-1")

    # Adjacent decisions on different files both deliver even though ordinal
    # distance is 1 (< cooldown 4).
    assert ga1.action is InterventionAction.GUIDE_POST
    assert gb1.action is InterventionAction.GUIDE_POST
    assert ga1.payload is not None and gb1.payload is not None
    # Same target within the cooldown window is still suppressed.
    assert ga2.action is InterventionAction.OBSERVE_ONLY
    assert ga2.audit.reason_code == "post_remind_cooldown:F.4"
    assert gb2.action is InterventionAction.OBSERVE_ONLY
    assert gb2.audit.reason_code == "post_remind_cooldown:F.4"


def test_sibling_batch_sharing_batch_id_suppresses_duplicate_guidance():
    policy = _policy(cooldown=3)
    trace = _shell_trace(
        [
            ("s1", "cat a.py", "md-1", "batch-1"),
            ("s2", "cat a.py", "md-1", "batch-1"),
        ]
    )
    governor = _governor(_session(trace, policy), policy)
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    for call_id in ("s1", "s2"):
        _pre(governor, calls, events, call_id, turn_id="dsh-turn-1")

    g1 = governor._deliver_hit(_f4_hit("s1"), turn_id="dsh-turn-1")
    g2 = governor._deliver_hit(_f4_hit("s2"), turn_id="dsh-turn-1")

    assert g1.action is InterventionAction.GUIDE_POST
    assert g1.payload is not None
    assert g1.audit.decision_batch_id == "batch-1"
    assert g2.action is InterventionAction.OBSERVE_ONLY
    assert g2.payload is None
    assert g2.audit.reason_code == "post_remind_cooldown:F.4"


def test_withdrawn_or_conflicted_delivery_rolls_back_cooldown():
    policy = _policy(cooldown=5)
    trace = _shell_trace(
        [
            ("c1", "cat a.py", "md-1", None),
            ("c2", "cat a.py", "md-2", None),
            ("c3", "cat a.py", "md-3", None),
        ]
    )
    governor = _governor(_session(trace, policy), policy)
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    for call_id in ("c1", "c2", "c3"):
        _pre(governor, calls, events, call_id, turn_id="dsh-turn-1")

    g1 = governor._deliver_hit(_f4_hit("c1"), turn_id="dsh-turn-1")
    assert g1.action is InterventionAction.GUIDE_POST
    assert g1.payload is not None
    delivery_1 = g1.payload.delivery_id

    # Conflicting receipt marks the delivery conflicted -> rollback.
    assert governor.ack(
        delivery_1, stage="written", evidence_id="ev-written-1"
    )
    assert not governor.ack(
        delivery_1, stage="written", evidence_id="ev-written-2"
    )
    assert delivery_1 in governor._conflicted

    g2 = governor._deliver_hit(_f4_hit("c2"), turn_id="dsh-turn-1")
    assert g2.action is InterventionAction.GUIDE_POST
    assert g2.payload is not None
    delivery_2 = g2.payload.delivery_id

    # Withdrawn delivery also rolls back its cooldown entry.
    state_2 = governor._deliveries[delivery_2]
    governor._reverse_denial(
        state_2,
        evidence_id="ev-withdraw",
        reason_code="execution_contradicted",
    )
    assert state_2.withdrawn is True

    g3 = governor._deliver_hit(_f4_hit("c3"), turn_id="dsh-turn-1")
    assert g3.action is InterventionAction.GUIDE_POST
    assert g3.payload is not None


def test_post_tool_audit_enrichment_target_and_decision_metadata():
    shell_args = {"command": "cat a.py"}
    trace = _tool_trace(
        [
            ("sh1", "Bash", shell_args, "md-shell", "batch-shell"),
            (
                "rd1",
                "Read",
                {"file_path": "/repo/a.py"},
                "md-read",
                "batch-read",
            ),
            (
                "unk_cmd",
                "dsh_exec",
                {"command": "cat b.py"},
                "md-unk-cmd",
                None,
            ),
            (
                "unk_path",
                "dsh_read",
                {"file_path": "/repo/x.py"},
                "md-unk-path",
                None,
            ),
        ]
    )
    policy = _policy(cooldown=2)
    governor = _governor(_session(trace, policy), policy)
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])

    _pre(governor, calls, events, "sh1", turn_id="dsh-turn-1", cwd=None)
    _pre(
        governor,
        calls,
        events,
        "rd1",
        turn_id="dsh-turn-1",
        cwd="/repo",
        tool_input={"file_path": "/repo/a.py"},
    )
    _pre(
        governor,
        calls,
        events,
        "unk_cmd",
        turn_id="dsh-turn-1",
        cwd=None,
        tool_input={"command": "cat b.py"},
    )
    _pre(
        governor,
        calls,
        events,
        "unk_path",
        turn_id="dsh-turn-1",
        cwd="/repo",
        tool_input={"file_path": "/repo/x.py"},
    )

    shell_decision = governor._deliver_hit(
        _f4_hit("sh1"), turn_id="dsh-turn-1"
    )
    shell_audit = shell_decision.audit
    raw_digest = hashlib.sha256(
        json.dumps(
            shell_args,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    assert shell_audit.target_key is not None
    assert len(shell_audit.target_key) == 16
    int(shell_audit.target_key, 16)
    assert "a.py" not in shell_audit.target_key
    assert shell_audit.attempt_id == "attempt-sh1"
    assert shell_audit.model_decision_id == "md-shell"
    assert shell_audit.decision_batch_id == "batch-shell"
    assert shell_audit.raw_arguments_digest == raw_digest

    read_decision = governor._deliver_hit(
        _f4_hit("rd1"), turn_id="dsh-turn-1"
    )
    expected_read_key = hashlib.sha256(
        b"file_read\x1f/repo/a.py"
    ).hexdigest()[:16]
    assert read_decision.audit.target_key == expected_read_key
    assert read_decision.audit.model_decision_id == "md-read"
    assert read_decision.audit.decision_batch_id == "batch-read"
    assert read_decision.audit.raw_arguments_digest is not None

    unknown_cmd_decision = governor._deliver_hit(
        _f4_hit("unk_cmd"), turn_id="dsh-turn-1"
    )
    unknown_cmd_key = unknown_cmd_decision.audit.target_key
    assert unknown_cmd_key is not None
    assert len(unknown_cmd_key) == 16
    int(unknown_cmd_key, 16)
    assert unknown_cmd_key != shell_audit.target_key

    unknown_path_decision = governor._deliver_hit(
        _f4_hit("unk_path"), turn_id="dsh-turn-1"
    )
    expected_unknown_path_key = hashlib.sha256(
        b"dsh_read\x1f/repo/x.py"
    ).hexdigest()[:16]
    assert unknown_path_decision.audit.target_key == (
        expected_unknown_path_key
    )


def test_pre_stage_cooldown_uses_decision_scope_and_target(monkeypatch):
    policy = _policy(cooldown=2)
    trace = _shell_trace(
        [
            ("p1", "cat a.py", "md-p1", None),
            ("p2", "cat a.py", "md-p2", None),
            ("p3", "cat a.py", "md-p3", None),
        ]
    )
    session = _session(trace, policy)
    governor = _governor(session, policy)
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])

    current_hit: dict[str, DetectionHit | None] = {"hit": None}

    def fake_predict_pre_tool(bound_call, bound_event):
        return PreToolStepResult(
            call_id=bound_call.call_id,
            prediction=None,
            hit=current_hit["hit"],
            latency_ms=0.0,
        )

    monkeypatch.setattr(session, "predict_pre_tool", fake_predict_pre_tool)

    decisions = []
    for call_id in ("p1", "p2", "p3"):
        current_hit["hit"] = _f4_hit(call_id, stage="pre")
        decisions.append(
            _pre(governor, calls, events, call_id, turn_id="dsh-turn-1")
        )

    assert decisions[0].action is InterventionAction.GUIDE_POST
    assert decisions[0].payload is not None
    assert decisions[1].action is InterventionAction.OBSERVE_ONLY
    assert decisions[1].audit.reason_code == "post_remind_cooldown:F.4"
    assert decisions[2].action is InterventionAction.GUIDE_POST
    assert decisions[2].payload is not None
    assert decisions[0].audit.target_key is not None
    assert decisions[0].audit.target_key == decisions[2].audit.target_key
