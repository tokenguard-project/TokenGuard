"""End-to-end tests for the unified online governance coordinator.

The tests are offline: every detector runs in ``structure-only`` mode, and the
only model-facing behavior is the balance loop's deterministic state machine.
They pin the contracts that are easiest to get subtly wrong:

* only a written deny advances the persistence counter (P0-6);
* decided / written / confirmed are independent timestamps;
* every ablation arm keeps its promised behavior, including the in-flight
  cancel safety checks under ``NO_BALANCE`` (P1-4);
* post-stage hits, the JSONL audit trail, and ledger finalization stay wired.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import time
from dataclasses import replace

import pytest

from src.engine.agent_adapters.native_session import (
    Binding,
    NativeSession,
    _decision_body,
    _decision_from_body,
)
from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.balance.lightweight_loop import (
    BalanceDecisionKind,
    LightweightBalanceLoop,
    TopologyProof,
)
from src.engine.balance.online_proof import (
    ProofIndex,
    Scope,
    canonical_request_digest,
)
from src.engine.balance.safety import CandidateContract, SafetyState
from src.engine.detection.redundancy import online_engine
from src.engine.detection.redundancy.judge import RedundancyVerdict
from src.engine.detection.redundancy.online_engine import (
    DetectionHit,
    IncrementalUnitDelta,
    OnlineDetectionSession,
)
from src.engine.detection.redundancy.online_governor import (
    GovernanceAuditRecord,
    GovernanceDecision,
    OnlineGovernor,
    UserConstraintProof,
    WriteEvidence,
    validate_user_constraint_proof,
)
from src.engine.detection.redundancy.online_policy import (
    GOVERNANCE_TEMPLATE_VERSION,
    AblationArm,
    InterventionAction,
    OnlinePolicyConfig,
    governance_template_set_digest,
    normalize_hit_to_subtype,
)
from src.engine.detection.redundancy.online_runtime import (
    POLICY_REVISION,
    SemanticRuntime,
    build_governor,
)
from src.engine.detection.redundancy.request_detection import RQ1Detector
from src.engine.evaluation.units import (
    agent_message_indices,
    model_message_id,
)
from src.engine.modeling.metrics.rq4_accounting import (
    PricingTable,
    TrajectoryLedger,
    TrajectorySummary,
)
from src.engine.modeling.observation.records import (
    PendingCall,
    ReplayEvent,
    TraceBundle,
)

TID = "t"
READ_INPUT = {"file_path": "/repo/a.py"}
DEFAULT_SCOPE = ("host", "run", TID, "actor-1", 0)
HOST_CAPABILITIES = frozenset(
    {"pre_tool_deny", "prompt_context", "in_flight_cancel"}
)


# -- fixtures ---------------------------------------------------------------


def _call(
    call_id: str,
    name: str,
    arguments: dict,
    *,
    message_index: int,
) -> PendingCall:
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


def _message_units(trace: TraceBundle) -> dict[str, str]:
    return {
        event_id: model_message_id(trace.trace_id, index)
        for event_id, index in agent_message_indices(
            trace, strict=False
        ).items()
    }


def _session(
    trace: TraceBundle, policy: OnlinePolicyConfig
) -> OnlineDetectionSession:
    return OnlineDetectionSession(
        offline_graph_context(trace),
        session_id=trace.trace_id,
        policy=policy,
        detector=RQ1Detector(mode="structure-only"),
        message_units=_message_units(trace),
    )


def _governor(
    session: OnlineDetectionSession,
    policy: OnlinePolicyConfig,
    *,
    balance: LightweightBalanceLoop | None = None,
    ledger: TrajectoryLedger | None = None,
    topology_provider: object | None = None,
    audit_jsonl_path: object | None = None,
    scope: tuple[str, str, str, str, int] | None = None,
    host_capabilities: frozenset[str] | None = None,
) -> OnlineGovernor:
    return OnlineGovernor(
        session,
        policy=policy,
        host_capabilities=(
            HOST_CAPABILITIES
            if host_capabilities is None
            else host_capabilities
        ),
        balance=balance,
        ledger=ledger,
        topology_provider=topology_provider,  # type: ignore[arg-type]
        audit_jsonl_path=audit_jsonl_path,  # type: ignore[arg-type]
        scope=scope if scope is not None else DEFAULT_SCOPE,
    )


def _repeat_read_trace(reads: int = 4) -> TraceBundle:
    """One successful read followed by identical reads (Rule① evidence)."""

    calls = tuple(
        _call(f"r{index}", "Read", dict(READ_INPUT), message_index=index - 1)
        for index in range(1, reads + 1)
    )
    events: list[ReplayEvent] = [
        _event(
            "prompt",
            0,
            "message",
            role="user",
            origin="human",
            content="Read the same file.",
        )
    ]
    order = 1
    for index in range(1, reads + 1):
        events.append(
            _event(
                f"r{index}-call",
                order,
                "tool_call",
                call_id=f"r{index}",
                tool_name_raw="Read",
                arguments=dict(READ_INPUT),
                argument_status="valid",
            )
        )
        order += 1
        if index == 1:
            events.append(
                _event(
                    "r1-result",
                    order,
                    "tool_result",
                    call_id="r1",
                    content="line\n" * 10,
                    status="success",
                    result_status="complete",
                )
            )
            order += 1
    return _trace(calls, tuple(events))


def _single_read_trace() -> TraceBundle:
    calls = (_call("r1", "Read", dict(READ_INPUT), message_index=0),)
    events = (
        _event(
            "prompt",
            0,
            "message",
            role="user",
            origin="human",
            content="Read a.py.",
        ),
        _event(
            "r1-call",
            1,
            "tool_call",
            call_id="r1",
            tool_name_raw="Read",
            arguments=dict(READ_INPUT),
            argument_status="valid",
        ),
        _event(
            "r1-result",
            2,
            "tool_result",
            call_id="r1",
            content="line\n" * 10,
            status="success",
            result_status="complete",
        ),
    )
    return _trace(calls, events)


def _hit(
    subtype: str,
    *,
    stage: str = "post",
    unit_id: str = "u1",
    call_id: str | None = "c1",
) -> DetectionHit:
    normalized = normalize_hit_to_subtype(subtype_override=subtype)
    assert normalized is not None
    return DetectionHit(
        unit_id=unit_id,
        node_id=f"node:{unit_id}",
        call_id=call_id,
        subtype=normalized,
        kind="test:v1",
        category="test",
        decided_by="structural",
        rationale="test rationale",
        stage=stage,  # type: ignore[arg-type]
    )


def _pre(
    governor: OnlineGovernor,
    calls: dict[str, PendingCall],
    events: dict[str, ReplayEvent],
    call_id: str,
    attempt_id: str,
    *,
    is_final_deliverable: bool | None = False,
    pre_proof=None,
    producer: str | None = None,
    path_platform: str | None = "posix",
):
    if pre_proof is None and producer is not None:
        pre_proof = governor.build_pre_proof(
            attempt_id=attempt_id,
            call=calls[call_id],
            facts=_c26_read_prep_facts(producer),
        )
        assert pre_proof is not None
    return governor.handle_pre_tool_call(
        turn_id="turn-1",
        attempt_id=attempt_id,
        call=calls[call_id],
        event=events[f"{call_id}-call"],
        tool_name="Read",
        tool_input=dict(READ_INPUT),
        cwd="/repo",
        is_final_deliverable=is_final_deliverable,
        pre_proof=pre_proof,
        path_platform=path_platform,
    )


def _index(trace: TraceBundle):
    return (
        {call.call_id: call for call in trace.calls},
        {event.event_id: event for event in trace.events},
    )


def _nodes_with_call(graph, kind: str, call_id: str) -> list:
    return [
        node
        for node in graph.nodes.values()
        if node.kind == kind
        and (node.entity_keys or {}).get("call_id") == call_id
    ]


def _ack_all(governor: OnlineGovernor, delivery_id: str, prefix: str) -> None:
    """Acknowledge the three independent receipts in their natural order."""

    assert governor.ack(
        delivery_id, stage="written", evidence_id=f"{prefix}:written"
    )
    assert governor.ack(
        delivery_id, stage="host_applied", evidence_id=f"{prefix}:host"
    )
    assert governor.ack(
        delivery_id, stage="model_visible", evidence_id=f"{prefix}:model"
    )


def _settle_denial(governor: OnlineGovernor, attempt_id: str, prefix: str) -> None:
    assert governor.settle_unstarted(
        attempt_id=attempt_id,
        reason="host_denied",
        evidence_id=f"{prefix}:settle",
    )


def _propose_deny(
    governor: OnlineGovernor,
    calls,
    events,
    call_id: str,
    *,
    producer: str | None = None,
):
    pre_proof = None
    if producer is not None:
        pre_proof = governor.build_pre_proof(
            attempt_id=f"attempt-{call_id}",
            call=calls[call_id],
            facts=_c26_read_prep_facts(producer),
        )
        assert pre_proof is not None
    decision = _pre(
        governor,
        calls,
        events,
        call_id,
        f"attempt-{call_id}",
        pre_proof=pre_proof,
    )
    assert decision.hit is not None
    assert decision.action is InterventionAction.BLOCK_PRE
    assert decision.allow_execution is False
    assert decision.payload is not None
    return decision


# -- 1. delivered persistence chain ----------------------------------------


def test_pre_deny_chain_yields_only_after_two_fully_acknowledged_denials(
    monkeypatch,
):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace(reads=4)
    policy = OnlinePolicyConfig()
    session = _session(trace, policy)
    balance = LightweightBalanceLoop()
    governor = _governor(session, policy, balance=balance)
    calls, events = _index(trace)

    governor.handle_lifecycle_event(events["prompt"])
    baseline = _pre(governor, calls, events, "r1", "attempt-r1")
    assert baseline.allow_execution is True
    assert baseline.hit is None
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["r1-result"],
        call_succeeded=True,
        tool_name="Read",
        proof_facts=_c26_read_result_facts(calls["r1"]),
    )

    first = _propose_deny(governor, calls, events, "r2", producer="attempt-r1")
    assert first.hit.subtype.policy_subtype == "A.1"
    assert first.balance is not None
    assert first.balance.decision is BalanceDecisionKind.BLOCK_FIRST
    assert first.audit.written_at is None
    assert first.audit.host_applied_at is None
    assert first.audit.model_visible_at is None
    assert first.audit.confirmed_at is None
    assert first.audit.is_false_positive is None
    assert first.audit.receipt_stage is None

    # A proposal is not an executed denial and not a persisted one.
    final_before, _ = governor.finalize()
    assert final_before.denied_attempts == {}

    _settle_denial(governor, "attempt-r2", "r2")
    _ack_all(governor, first.payload.delivery_id, "r2")
    assert first.audit.written_at is not None
    assert first.audit.host_applied_at is not None
    assert first.audit.model_visible_at is not None
    assert (
        first.audit.decided_at
        <= first.audit.written_at
        <= first.audit.host_applied_at
        <= first.audit.model_visible_at
    )
    assert first.payload.delivery_id in governor.effective_blocks

    second = _propose_deny(governor, calls, events, "r3", producer="attempt-r1")
    assert second.balance is not None
    assert (
        second.balance.decision
        is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    )
    assert "already blocked once" in second.payload.message
    assert second.audit.is_false_positive is None

    _settle_denial(governor, "attempt-r3", "r3")
    _ack_all(governor, second.payload.delivery_id, "r3")

    third = _pre(governor, calls, events, "r4", "attempt-r4", producer="attempt-r1")
    assert third.hit is not None
    assert third.allow_execution is True
    assert third.action is InterventionAction.BLOCK_PRE
    assert third.balance is not None
    assert third.balance.decision is BalanceDecisionKind.ALLOW_ON_PERSISTENCE
    assert third.payload is None
    assert third.audit.is_false_positive is None

    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=_event(
            "r4-result",
            99,
            "tool_result",
            call_id="r4",
            content="line\n" * 10,
            status="success",
            result_status="complete",
        ),
        call_succeeded=True,
        tool_name="Read",
    )
    final, summary = governor.finalize()
    assert summary is None
    assert not _nodes_with_call(final.graph, "tool_execution", "attempt-r2")
    assert not _nodes_with_call(final.graph, "tool_execution", "attempt-r3")
    assert len(
        _nodes_with_call(final.graph, "tool_execution", "attempt-r4")
    ) == 1
    assert set(final.denied_attempts) == {"attempt-r2", "attempt-r3"}


# -- 2. R1 deliverable gate -------------------------------------------------


def test_final_deliverable_gate_allows_the_blocked_call(monkeypatch):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace(reads=2)
    policy = OnlinePolicyConfig()
    governor = _governor(
        _session(trace, policy), policy, balance=LightweightBalanceLoop()
    )
    calls, events = _index(trace)

    governor.handle_lifecycle_event(events["prompt"])
    _pre(governor, calls, events, "r1", "attempt-r1")
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["r1-result"],
        call_succeeded=True,
        tool_name="Read",
        proof_facts=_c26_read_result_facts(calls["r1"]),
    )

    decision = _pre(
        governor,
        calls,
        events,
        "r2",
        "attempt-r2",
        is_final_deliverable=True,
    )
    assert decision.hit is not None
    assert decision.allow_execution is True
    assert decision.action is InterventionAction.BLOCK_PRE
    assert decision.balance is not None
    assert (
        decision.balance.decision
        is BalanceDecisionKind.ALLOW_BY_DELIVERABLE_GATE
    )
    assert decision.payload is None
    assert decision.audit.receipt_stage is None

    # An allowed proposal enters the graph only when execution is reported.
    before, _summary = governor.finalize()
    assert not _nodes_with_call(before.graph, "tool_execution", "attempt-r2")
    assert governor.observe_start(
        attempt_id="attempt-r2", evidence_id="start-r2"
    )
    assert not governor.observe_start(
        attempt_id="attempt-r2", evidence_id="start-r2-again"
    )
    final, _summary = governor.finalize()
    assert len(
        _nodes_with_call(final.graph, "tool_execution", "attempt-r2")
    ) == 1


# -- 3. unwritten denies and independent timestamps ------------------------


def test_unwritten_denials_do_not_advance_the_persistence_counter(monkeypatch):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace(reads=4)
    policy = OnlinePolicyConfig()
    session = _session(trace, policy)
    balance = LightweightBalanceLoop()
    governor = _governor(session, policy, balance=balance)
    calls, events = _index(trace)

    governor.handle_lifecycle_event(events["prompt"])
    _pre(governor, calls, events, "r1", "attempt-r1")
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["r1-result"],
        call_succeeded=True,
        tool_name="Read",
        proof_facts=_c26_read_result_facts(calls["r1"]),
    )

    first = _pre(governor, calls, events, "r2", "attempt-r2", producer="attempt-r1")
    assert first.balance is not None
    assert first.balance.decision is BalanceDecisionKind.BLOCK_FIRST
    assert first.audit.decided_at > 0
    assert first.audit.written_at is None
    assert first.audit.host_applied_at is None
    assert first.audit.model_visible_at is None
    assert first.audit.confirmed_at is None

    # A receipt for delivered text is not evidence that the host adopted the
    # proposal or that the model saw the reason.
    assert first.payload is not None
    assert governor.ack(
        first.payload.delivery_id,
        stage="written",
        evidence_id="r2:written",
    )
    assert first.audit.written_at is not None
    assert first.audit.host_applied_at is None
    assert first.audit.model_visible_at is None

    # A repeated deny whose predecessor was never fully acknowledged starts
    # over at one.
    second = _pre(governor, calls, events, "r3", "attempt-r3", producer="attempt-r1")
    assert second.balance is not None
    assert second.balance.decision is BalanceDecisionKind.BLOCK_FIRST
    assert second.balance.persistence_count == 1

    _settle_denial(governor, "attempt-r2", "r2")
    assert governor.ack(
        first.payload.delivery_id,
        stage="host_applied",
        evidence_id="r2:host",
    )
    assert first.payload.delivery_id in governor.settled_denials
    assert first.payload.delivery_id not in governor.effective_blocks
    assert governor.ack(
        first.payload.delivery_id,
        stage="model_visible",
        evidence_id="r2:model",
    )
    assert first.payload.delivery_id in governor.effective_blocks
    assert first.audit.host_applied_at is not None
    assert first.audit.model_visible_at is not None
    assert (
        first.audit.decided_at
        <= first.audit.written_at
        <= first.audit.host_applied_at
        <= first.audit.model_visible_at
    )
    assert first.audit.is_false_positive is None

    # The fully acknowledged first deny is now the one the third attempt
    # persists on.
    third = _pre(governor, calls, events, "r4", "attempt-r4", producer="attempt-r1")
    assert third.balance is not None
    assert (
        third.balance.decision
        is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    )


# -- 4. ablation arms -------------------------------------------------------


def test_vanilla_observes_only_and_always_executes(monkeypatch):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace(reads=2)
    policy = OnlinePolicyConfig(ablation_arm=AblationArm.VANILLA)
    governor = _governor(
        _session(trace, policy), policy, balance=LightweightBalanceLoop()
    )
    calls, events = _index(trace)

    governor.handle_lifecycle_event(events["prompt"])
    decision = _pre(governor, calls, events, "r2", "attempt-r2")

    assert decision.hit is None
    assert decision.allow_execution is True
    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.balance is None
    assert decision.payload is None
    assert decision.audit.detected is False
    assert governor.observe_start(attempt_id="attempt-r2", evidence_id="r2")
    final, _summary = governor.finalize()
    assert len(
        _nodes_with_call(final.graph, "tool_execution", "attempt-r2")
    ) == 1


def test_no_intent_keeps_structural_pre_blocks(monkeypatch):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace(reads=2)
    policy = OnlinePolicyConfig(ablation_arm=AblationArm.NO_INTENT)
    governor = _governor(
        _session(trace, policy), policy, balance=LightweightBalanceLoop()
    )
    calls, events = _index(trace)

    governor.handle_lifecycle_event(events["prompt"])
    _pre(governor, calls, events, "r1", "attempt-r1")
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["r1-result"],
        call_succeeded=True,
        tool_name="Read",
        proof_facts=_c26_read_result_facts(calls["r1"]),
    )
    decision = _pre(governor, calls, events, "r2", "attempt-r2", producer="attempt-r1")

    assert decision.hit is not None
    assert decision.hit.subtype.policy_subtype == "A.1"
    assert decision.action is InterventionAction.BLOCK_PRE
    assert decision.allow_execution is False
    assert decision.balance is not None
    assert decision.balance.decision is BalanceDecisionKind.BLOCK_FIRST


def test_no_block_degrades_to_reminder_and_executes(monkeypatch):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace(reads=2)
    policy = OnlinePolicyConfig(ablation_arm=AblationArm.NO_BLOCK)
    governor = _governor(
        _session(trace, policy), policy, balance=LightweightBalanceLoop()
    )
    calls, events = _index(trace)

    governor.handle_lifecycle_event(events["prompt"])
    _pre(governor, calls, events, "r1", "attempt-r1")
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["r1-result"],
        call_succeeded=True,
        tool_name="Read",
        proof_facts=_c26_read_result_facts(calls["r1"]),
    )
    decision = _pre(governor, calls, events, "r2", "attempt-r2")

    assert decision.hit is not None
    assert decision.action is InterventionAction.REMIND_POST
    assert decision.allow_execution is True
    assert decision.payload is not None
    assert decision.payload.action is InterventionAction.REMIND_POST
    assert decision.balance is None
    assert decision.audit.policy_action == "remind_post"
    assert governor.observe_start(attempt_id="attempt-r2", evidence_id="r2")
    final, _summary = governor.finalize()
    assert len(
        _nodes_with_call(final.graph, "tool_execution", "attempt-r2")
    ) == 1


def test_no_remind_drops_post_guidance_but_keeps_pre_blocks(monkeypatch):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace(reads=2)
    policy = OnlinePolicyConfig(ablation_arm=AblationArm.NO_REMIND)
    session = _session(trace, policy)
    governor = _governor(
        session, policy, balance=LightweightBalanceLoop()
    )
    calls, events = _index(trace)

    governor.handle_lifecycle_event(events["prompt"])
    _pre(governor, calls, events, "r1", "attempt-r1")
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["r1-result"],
        call_succeeded=True,
        tool_name="Read",
        proof_facts=_c26_read_result_facts(calls["r1"]),
    )

    # Blocking pre-actions are untouched by NO_REMIND.
    blocked = _pre(governor, calls, events, "r2", "attempt-r2", producer="attempt-r1")
    assert blocked.allow_execution is False
    assert blocked.action is InterventionAction.BLOCK_PRE

    delta = IncrementalUnitDelta(added=(_hit("D.1"),), revoked=(), replaced=(), latency_ms=0.0)
    monkeypatch.setattr(
        session, "on_post_tool_result", lambda event: delta
    )
    decisions = governor.handle_post_tool_result(
        turn_id="turn-1",
        event=_event(
            "synthetic-post", 50, "tool_result", call_id="synthetic"
        ),
    )
    assert len(decisions) == 1
    guided = decisions[0]
    assert guided.action is InterventionAction.OBSERVE_ONLY
    assert guided.payload is None
    assert guided.audit.policy_action == "observe_only"


def _topology_state(call_id: str, **overrides: object) -> SafetyState:
    target = f"target-{call_id}"
    values: dict[str, object] = {
        "stage": "in_flight",
        "target_kind": "execute",
        "target_process_id": f"pid-{call_id}",
        "session_root_process_id": "pid-root",
        "process_closure_members": frozenset({target}),
        "live_process_members": frozenset({target}),
        "live_child_behaviors": frozenset(),
        "inflight_waiters": frozenset(),
        "same_file_live_behaviors": frozenset(),
        "is_container": False,
    }
    values.update(overrides)
    return SafetyState(**values)  # type: ignore[arg-type]


def _topology_proof(
    session_id: str, call_id: str, **overrides: object
) -> TopologyProof:
    now = time.monotonic()
    target = f"target-{call_id}"
    contract = CandidateContract(
        candidate_id=f"candidate-{call_id}",
        target_id=target,
        redundancy_type="command_retry",
        detection_evidence={"source_node": f"prior-{call_id}"},
        replacement_ref=None,
        treatment_set=frozenset({target}),
        evidence_level="structural",
    )
    values: dict[str, object] = {
        "session_id": session_id,
        "call_id": call_id,
        "handle_id": f"handle-{call_id}",
        "owner_id": "owner-1",
        "generation": 0,
        "create_time": now - 10.0,
        "revision": 0,
        "observed_at": now,
        "expires_at": now + 30.0,
        "complete": True,
        "contract": contract,
        "state": _topology_state(call_id),
        "sources": {"F1": "proc", "F2": "proc", "F4": "children", "C1": "waiters"},
    }
    values.update(overrides)
    return TopologyProof(**values)  # type: ignore[arg-type]


class _ProvenTopology:
    """An authenticated runner that proves one exact live handle."""

    def get_process_facts(
        self, session_id: str, call_id: str
    ) -> TopologyProof:
        return _topology_proof(session_id, call_id)

    def verify_current(self, proof: TopologyProof) -> bool:
        return isinstance(proof, TopologyProof) and proof.complete is True


class _LegacyTopology:
    """The pre-C28 fact shape: plain mappings can never prove a cancel."""

    def __init__(self, facts: object) -> None:
        self._facts = facts

    def get_process_facts(self, session_id: str, call_id: str) -> object:
        return self._facts

    def verify_current(self, proof: object) -> bool:
        return True


class _CompletedTopology:
    """A target that already left the live set cannot be cancelled."""

    def get_process_facts(
        self, session_id: str, call_id: str
    ) -> TopologyProof:
        return _topology_proof(
            session_id,
            call_id,
            state=_topology_state(
                call_id, live_process_members=frozenset({"sibling"})
            ),
        )

    def verify_current(self, proof: TopologyProof) -> bool:
        return isinstance(proof, TopologyProof) and proof.complete is True


class _RaisingTopology:
    def get_process_facts(self, session_id: str, call_id: str) -> object:
        raise RuntimeError("topology unavailable")

    def verify_current(self, proof: object) -> bool:
        raise RuntimeError("topology unavailable")


def test_no_balance_still_blocks_and_never_cancels_without_proof(monkeypatch):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace(reads=2)
    policy = OnlinePolicyConfig(ablation_arm=AblationArm.NO_BALANCE)
    governor = _governor(
        _session(trace, policy), policy, balance=LightweightBalanceLoop()
    )
    calls, events = _index(trace)

    governor.handle_lifecycle_event(events["prompt"])
    _pre(governor, calls, events, "r1", "attempt-r1")
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["r1-result"],
        call_succeeded=True,
        tool_name="Read",
        proof_facts=_c26_read_result_facts(calls["r1"]),
    )
    blocked = _pre(governor, calls, events, "r2", "attempt-r2", producer="attempt-r1")

    assert policy.is_balance_enabled() is False
    assert blocked.allow_execution is False
    assert blocked.action is InterventionAction.BLOCK_PRE
    assert blocked.balance is not None
    assert (
        blocked.balance.decision is BalanceDecisionKind.PASSTHROUGH_BLOCK
    )
    assert blocked.payload is not None

    cancel_policy = OnlinePolicyConfig(
        ablation_arm=AblationArm.NO_BALANCE,
        subtype_actions={
            "A.1": InterventionAction.CANCEL_IN_FLIGHT,
        },
    )
    cancel_governor = _governor(
        _session(trace, cancel_policy),
        cancel_policy,
        balance=LightweightBalanceLoop(),
    )
    cancel_hit = _hit("A.1", stage="pre")

    no_handle = cancel_governor.evaluate_in_flight_cancel(
        turn_id="turn-1",
        call_id="r1",
        hit=cancel_hit,
        has_live_handle=False,
    )
    assert no_handle.action is InterventionAction.REMIND_POST
    assert no_handle.action is not InterventionAction.CANCEL_IN_FLIGHT
    assert no_handle.payload is not None
    assert no_handle.allow_execution is True

    unknown_topology = cancel_governor.evaluate_in_flight_cancel(
        turn_id="turn-1",
        call_id="r1",
        hit=cancel_hit,
        has_live_handle=True,
    )
    assert unknown_topology.action is InterventionAction.REMIND_POST
    assert unknown_topology.balance is not None
    assert (
        unknown_topology.balance.decision
        is BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN
    )

    # Contrast: managed topology facts are the only path that permits a cancel.
    proven_policy = OnlinePolicyConfig(
        subtype_actions={"A.1": InterventionAction.CANCEL_IN_FLIGHT}
    )
    proven_governor = _governor(
        _session(trace, proven_policy),
        proven_policy,
        balance=LightweightBalanceLoop(),
        topology_provider=_ProvenTopology(),
    )
    proven = proven_governor.evaluate_in_flight_cancel(
        turn_id="turn-1",
        call_id="r1",
        hit=cancel_hit,
        has_live_handle=True,
    )
    assert proven.action is InterventionAction.CANCEL_IN_FLIGHT
    assert proven.balance is not None
    assert (
        proven.balance.decision
        is BalanceDecisionKind.ALLOW_WITH_TOPOLOGY_PROOF
    )


def _cancel_governor(policy: OnlinePolicyConfig, **kwargs) -> OnlineGovernor:
    return _governor(
        _session(_single_read_trace(), policy),
        policy,
        balance=LightweightBalanceLoop(),
        **kwargs,
    )


@pytest.mark.parametrize(
    "facts",
    [{}, {"live_children": 0}, {"unknown": True}, None],
)
def test_incomplete_topology_facts_never_form_a_cancel(facts) -> None:
    policy = OnlinePolicyConfig(
        subtype_actions={"A.1": InterventionAction.CANCEL_IN_FLIGHT}
    )
    governor = _cancel_governor(
        policy, topology_provider=_LegacyTopology(facts)
    )
    decision = governor.evaluate_in_flight_cancel(
        turn_id="turn-1",
        call_id="c1",
        hit=_hit("A.1", stage="post"),
        has_live_handle=True,
    )
    assert decision.action is InterventionAction.REMIND_POST
    assert decision.action is not InterventionAction.CANCEL_IN_FLIGHT
    assert decision.allow_execution is True
    assert decision.balance is not None
    assert (
        decision.balance.decision
        is BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN
    )


def test_a_raising_provider_never_forms_a_cancel() -> None:
    policy = OnlinePolicyConfig(
        subtype_actions={"A.1": InterventionAction.CANCEL_IN_FLIGHT}
    )
    governor = _cancel_governor(policy, topology_provider=_RaisingTopology())
    decision = governor.evaluate_in_flight_cancel(
        turn_id="turn-1",
        call_id="c1",
        hit=_hit("A.1", stage="post"),
        has_live_handle=True,
    )
    assert decision.action is InterventionAction.REMIND_POST
    assert decision.balance is not None
    assert (
        decision.balance.decision
        is BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN
    )


def test_naturally_completed_target_never_forms_a_cancel() -> None:
    policy = OnlinePolicyConfig(
        subtype_actions={"A.1": InterventionAction.CANCEL_IN_FLIGHT}
    )
    governor = _cancel_governor(
        policy, topology_provider=_CompletedTopology()
    )
    decision = governor.evaluate_in_flight_cancel(
        turn_id="turn-1",
        call_id="c1",
        hit=_hit("A.1", stage="post"),
        has_live_handle=True,
    )
    assert decision.action is InterventionAction.REMIND_POST
    assert decision.balance is not None
    assert (
        decision.balance.decision
        is BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN
    )


def test_a_missing_capability_never_forms_a_cancel() -> None:
    policy = OnlinePolicyConfig(
        subtype_actions={"A.1": InterventionAction.CANCEL_IN_FLIGHT}
    )
    governor = _cancel_governor(
        policy,
        topology_provider=_ProvenTopology(),
        host_capabilities=frozenset({"pre_tool_deny", "prompt_context"}),
    )
    decision = governor.evaluate_in_flight_cancel(
        turn_id="turn-1",
        call_id="c1",
        hit=_hit("A.1", stage="post"),
        has_live_handle=True,
    )
    assert decision.action is InterventionAction.REMIND_POST
    assert decision.action is not InterventionAction.CANCEL_IN_FLIGHT
    # Without the host capability the balance loop is never consulted.
    assert decision.balance is None


def test_a_live_handle_missing_never_forms_a_cancel() -> None:
    policy = OnlinePolicyConfig(
        subtype_actions={"A.1": InterventionAction.CANCEL_IN_FLIGHT}
    )
    governor = _cancel_governor(
        policy, topology_provider=_ProvenTopology()
    )
    decision = governor.evaluate_in_flight_cancel(
        turn_id="turn-1",
        call_id="c1",
        hit=_hit("A.1", stage="post"),
        has_live_handle=False,
    )
    assert decision.action is InterventionAction.REMIND_POST
    assert decision.balance is not None
    assert (
        decision.balance.decision
        is BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN
    )


# -- 5. post-stage delivery, JSONL audit, ledger summary --------------------


def test_post_f4_guide_payload_jsonl_audit_and_summary(monkeypatch, tmp_path):
    trace = _single_read_trace()
    policy = OnlinePolicyConfig()
    session = _session(trace, policy)
    ledger = TrajectoryLedger(
        task_id="task-4", harness="test", model_id="m"
    )
    audit_path = tmp_path / "audit.jsonl"
    governor = _governor(
        session,
        policy,
        balance=LightweightBalanceLoop(),
        ledger=ledger,
        audit_jsonl_path=audit_path,
    )
    calls, events = _index(trace)

    governor.handle_lifecycle_event(events["prompt"])
    pre = _pre(governor, calls, events, "r1", "attempt-r1")
    assert pre.allow_execution is True
    assert pre.hit is None

    verdict = RedundancyVerdict(
        "REDUNDANT",
        ["tool-execution:t:attempt-r1"],
        category="low_efficiency",
        kind="detour:v1",
        rationale="took an unnecessary detour",
    )
    monkeypatch.setattr(
        online_engine, "compute_structural_facts", lambda *a, **k: {}
    )
    monkeypatch.setattr(
        online_engine,
        "compute_ineff_verdicts",
        lambda *a, **k: {"tool-execution:t:attempt-r1": verdict},
    )

    decisions = governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["r1-result"],
        call_succeeded=True,
        tool_name="Read",
        proof_facts=_c26_read_result_facts(calls["r1"]),
    )
    assert len(decisions) == 1
    guided = decisions[0]
    assert guided.hit is not None
    assert guided.hit.subtype.policy_subtype == "F.4"
    assert guided.action is InterventionAction.GUIDE_POST
    assert guided.allow_execution is True
    assert guided.payload is not None
    assert guided.payload.raw_subtype == "F.4"
    assert "F.4" not in guided.payload.message
    assert "(policy" not in guided.payload.message
    assert "direct" in guided.payload.message.casefold()
    assert guided.audit.policy_action == "guide_post"
    assert guided.audit.balance_decision is None

    _ack_all(governor, guided.payload.delivery_id, "f4")

    rows = [
        json.loads(line)
        for line in audit_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert all(isinstance(row, dict) for row in rows)
    f4_rows = [row for row in rows if row["policy_subtype"] == "F.4"]
    assert len(f4_rows) == 4
    assert {row["policy_action"] for row in f4_rows} == {"guide_post"}
    assert all(row["is_false_positive"] is None for row in f4_rows)
    assert [row["receipt_stage"] for row in f4_rows] == [
        None,
        "written",
        "host_applied",
        "model_visible",
    ]
    assert all(row["attempt_id"] == "attempt-r1" for row in f4_rows)
    assert {row["evidence_id"] for row in f4_rows[1:]} == {
        "f4:written",
        "f4:host",
        "f4:model",
    }
    assert f4_rows[0]["written_at"] is None
    assert f4_rows[0]["host_applied_at"] is None
    assert f4_rows[0]["model_visible_at"] is None
    assert f4_rows[1]["written_at"] is not None
    assert f4_rows[2]["host_applied_at"] is not None
    assert f4_rows[3]["model_visible_at"] is not None
    assert all(row["confirmed_at"] is None for row in f4_rows)
    assert guided.payload.delivery_id in governor.delivered_prompts

    final, summary = governor.finalize(pricing=PricingTable())
    assert isinstance(summary, TrajectorySummary)
    assert summary is not None
    assert summary.task_id == "task-4"
    assert summary.subtype_counts == {"F.4": 1}
    assert summary.tool_call_event_count == 1
    assert summary.assistant_reply_event_count == 0
    assert summary.has_any_hit is True
    assert "post" in summary.latencies
    assert final.step_timings


# -- 6. C6: prediction, execution, and delivery are separate ----------------


def _first_deny(monkeypatch, *, ledger=None, audit_jsonl_path=None):
    """One successful read followed by a proposed deny on the second read."""

    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace(reads=4)
    policy = OnlinePolicyConfig()
    session = _session(trace, policy)
    balance = LightweightBalanceLoop()
    governor = _governor(
        session,
        policy,
        balance=balance,
        ledger=ledger,
        audit_jsonl_path=audit_jsonl_path,
    )
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _pre(governor, calls, events, "r1", "attempt-r1")
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["r1-result"],
        call_succeeded=True,
        tool_name="Read",
        proof_facts=_c26_read_result_facts(calls["r1"]),
    )
    decision = _propose_deny(governor, calls, events, "r2", producer="attempt-r1")
    return governor, calls, events, decision


def test_repeated_pre_reuses_the_first_decision_and_delivery(monkeypatch):
    governor, calls, events, first = _first_deny(monkeypatch)

    assert governor.ack(
        first.payload.delivery_id,
        stage="written",
        evidence_id="r2:written",
    )
    assert first.audit.receipt_stage == "written"

    repeated = governor.handle_pre_tool_call(
        turn_id="turn-1",
        attempt_id="attempt-r2",
        call=calls["r2"],
        event=events["r2-call"],
        tool_name="Read",
        tool_input=dict(READ_INPUT),
        cwd="/repo",
        is_final_deliverable=False,
        path_platform="posix",
    )
    assert repeated is first
    assert repeated.payload.delivery_id == first.payload.delivery_id
    assert repeated.audit is first.audit
    assert repeated.audit.receipt_stage == "written"
    assert len(governor.isolated_samples) == 0


def test_conflicting_redigest_is_isolated_observe_only(monkeypatch):
    governor, calls, events, first = _first_deny(monkeypatch)

    conflict = governor.handle_pre_tool_call(
        turn_id="turn-1",
        attempt_id="attempt-r2",
        call=calls["r2"],
        event=events["r2-call"],
        tool_name="Read",
        tool_input={"file_path": "/repo/b.py"},
        cwd="/repo",
        is_final_deliverable=False,
        path_platform="posix",
    )

    assert conflict.allow_execution is True
    assert conflict.action is InterventionAction.OBSERVE_ONLY
    assert conflict.hit is None
    assert conflict.payload is None
    assert conflict.audit.reason_code == "digest_conflict"
    assert len(governor.isolated_samples) == 1
    # The first decision and its delivery are untouched.
    assert first.payload.delivery_id in governor._deliveries
    assert first.audit.reason_code is None


def test_repeated_allowed_pre_commits_one_execution(monkeypatch):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _single_read_trace()
    policy = OnlinePolicyConfig()
    governor = _governor(_session(trace, policy), policy)
    calls, events = _index(trace)

    governor.handle_lifecycle_event(events["prompt"])
    first = _pre(governor, calls, events, "r1", "attempt-r1")
    repeated = _pre(governor, calls, events, "r1", "attempt-r1")
    assert repeated is first

    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["r1-result"],
        call_succeeded=True,
        tool_name="Read",
        proof_facts=_c26_read_result_facts(calls["r1"]),
    )
    final, _summary = governor.finalize()
    assert len(
        _nodes_with_call(final.graph, "tool_execution", "attempt-r1")
    ) == 1
    assert len(_nodes_with_call(final.graph, "tool_result", "attempt-r1")) == 1


def test_settle_unstarted_unknown_reason_invalidates_the_evidence(monkeypatch):
    governor, _calls, _events, first = _first_deny(monkeypatch)

    assert (
        governor.settle_unstarted(
            attempt_id="attempt-r2",
            reason="timeout",
            evidence_id="late-settle",
        )
        is False
    )
    final, _summary = governor.finalize()
    assert final.denied_attempts == {}
    # The evidence that arrived without a terminal fact is not usable later.
    assert (
        governor.ack(
            first.payload.delivery_id,
            stage="written",
            evidence_id="late-settle",
        )
        is False
    )
    assert first.payload.delivery_id not in governor.effective_blocks


@pytest.mark.parametrize(
    "order",
    list(
        itertools.permutations(
            ("written", "host_applied", "model_visible")
        )
    ),
)
def test_three_receipts_converge_in_any_order(order, monkeypatch):
    ledger = TrajectoryLedger(task_id="t", harness="test", model_id="m")
    governor, _calls, _events, first = _first_deny(monkeypatch, ledger=ledger)
    delivery_id = first.payload.delivery_id
    _settle_denial(governor, "attempt-r2", "r2")

    for stage in order:
        assert governor.ack(
            delivery_id, stage=stage, evidence_id=f"r2:{stage}"
        )
        assert governor.ack(
            delivery_id, stage=stage, evidence_id=f"r2:{stage}"
        ) is False

    assert delivery_id in governor.effective_blocks
    assert len(ledger.behavior_events) == 1
    event = ledger.behavior_events[0]
    assert event.subtype == "A.1"
    assert event.enforced is True

    # Exactly one persistence step, not one per receipt or replay.
    third = _pre(governor, _calls, _events, "r3", "attempt-r3", producer="attempt-r1")
    assert third.balance is not None
    assert (
        third.balance.decision
        is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    )


def test_early_receipts_wait_for_the_non_execution_proof(monkeypatch):
    ledger = TrajectoryLedger(task_id="t", harness="test", model_id="m")
    governor, _calls, _events, first = _first_deny(monkeypatch, ledger=ledger)
    delivery_id = first.payload.delivery_id

    _ack_all(governor, delivery_id, "r2")
    # All receipts arrived early, but without proof of non-execution they
    # cannot settle or count anything yet.
    assert delivery_id not in governor.settled_denials
    assert delivery_id not in governor.effective_blocks
    assert ledger.behavior_events == []

    _settle_denial(governor, "attempt-r2", "r2")
    assert delivery_id in governor.settled_denials
    assert delivery_id in governor.effective_blocks
    assert len(ledger.behavior_events) == 1


def test_two_written_receipts_without_adoption_do_not_unlock(monkeypatch):
    governor, _calls, _events, first = _first_deny(monkeypatch)
    delivery_id = first.payload.delivery_id

    assert governor.ack(
        delivery_id, stage="written", evidence_id="r2:written"
    )
    assert (
        governor.ack(
            delivery_id, stage="written", evidence_id="r2:written"
        )
        is False
    )
    # A second, different written receipt is a conflict, not a second step.
    assert (
        governor.ack(
            delivery_id, stage="written", evidence_id="r2:written-2"
        )
        is False
    )
    assert first.audit.reason_code == "evidence_conflict"
    _settle_denial(governor, "attempt-r2", "r2")

    second = _pre(governor, _calls, _events, "r3", "attempt-r3", producer="attempt-r1")
    assert second.balance is not None
    assert second.balance.decision is BalanceDecisionKind.BLOCK_FIRST
    assert second.balance.persistence_count == 1


def test_legacy_written_and_confirmed_do_not_advance_the_chain(monkeypatch):
    governor, _calls, _events, first = _first_deny(monkeypatch)
    delivery_id = first.payload.delivery_id

    # Two broken-pipe retries report the same legacy receipt twice.
    governor.mark_written(delivery_id)
    governor.mark_written(delivery_id)
    governor.mark_confirmed(delivery_id)

    assert first.audit.written_at is not None
    assert first.audit.confirmed_at is not None
    assert first.audit.reason_code == "legacy_unverified"
    assert delivery_id not in governor.effective_blocks
    assert delivery_id not in governor.delivered_prompts

    second = _pre(governor, _calls, _events, "r3", "attempt-r3", producer="attempt-r1")
    assert second.balance is not None
    assert second.balance.decision is BalanceDecisionKind.BLOCK_FIRST
    assert second.balance.persistence_count == 1


def test_start_after_an_effective_denial_is_a_correction(monkeypatch, tmp_path):
    audit_path = tmp_path / "audit.jsonl"
    governor, _calls, _events, first = _first_deny(
        monkeypatch, audit_jsonl_path=audit_path
    )
    delivery_id = first.payload.delivery_id
    _settle_denial(governor, "attempt-r2", "r2")
    _ack_all(governor, delivery_id, "r2")
    assert delivery_id in governor.effective_blocks

    # The host ignored the denial and really started the call.
    assert governor.observe_start(
        attempt_id="attempt-r2", evidence_id="late-start"
    )
    assert delivery_id not in governor.effective_blocks

    final, _summary = governor.finalize()
    assert final.denied_attempts == {}
    assert len(
        _nodes_with_call(final.graph, "tool_execution", "attempt-r2")
    ) == 1

    rows = [
        json.loads(line)
        for line in audit_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    corrections = [
        row for row in rows if row.get("reason_code") == "execution_contradicted"
    ]
    assert corrections
    assert corrections[-1]["supersedes"] == delivery_id

    # The counted denial was withdrawn, so the chain starts over at one.
    second = _pre(governor, _calls, _events, "r3", "attempt-r3", producer="attempt-r1")
    assert second.balance is not None
    assert second.balance.decision is BalanceDecisionKind.BLOCK_FIRST
    assert second.balance.persistence_count == 1


def test_host_applied_for_a_deny_requires_non_execution(monkeypatch):
    governor, _calls, _events, first = _first_deny(monkeypatch)
    delivery_id = first.payload.delivery_id
    assert governor.observe_start(
        attempt_id="attempt-r2", evidence_id="start-r2"
    )

    # Once the call really ran, no later receipt may claim the proposal was
    # adopted and there is no non-execution proof.
    assert (
        governor.ack(
            delivery_id, stage="written", evidence_id="r2:written"
        )
        is False
    )
    assert (
        governor.ack(
            delivery_id, stage="host_applied", evidence_id="r2:host"
        )
        is False
    )
    assert first.audit.reason_code == "delivery_withdrawn"
    assert delivery_id not in governor.effective_blocks


def _two_parallel_read_trace() -> TraceBundle:
    calls = (
        _call("p1", "Read", {"file_path": "/repo/a.py"}, message_index=0),
        _call("p2", "Read", {"file_path": "/repo/b.py"}, message_index=1),
    )
    events = (
        _event(
            "prompt",
            0,
            "message",
            role="user",
            origin="human",
            content="Read both.",
        ),
        _event(
            "p1-call",
            1,
            "tool_call",
            call_id="p1",
            tool_name_raw="Read",
            arguments={"file_path": "/repo/a.py"},
            argument_status="valid",
        ),
        _event(
            "p2-call",
            2,
            "tool_call",
            call_id="p2",
            tool_name_raw="Read",
            arguments={"file_path": "/repo/b.py"},
            argument_status="valid",
        ),
        _event(
            "p2-result",
            3,
            "tool_result",
            call_id="p2",
            content="b\n",
            status="success",
            result_status="complete",
        ),
        _event(
            "p1-result",
            4,
            "tool_result",
            call_id="p1",
            content="a\n",
            status="success",
            result_status="complete",
        ),
    )
    return _trace(calls, events)


def test_host_refusal_of_an_allowed_proposal_is_an_unstarted_denial(monkeypatch):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _single_read_trace()
    policy = OnlinePolicyConfig()
    governor = _governor(_session(trace, policy), policy)
    calls, events = _index(trace)

    governor.handle_lifecycle_event(events["prompt"])
    allowed = _pre(governor, calls, events, "r1", "attempt-r1")
    assert allowed.allow_execution is True
    assert allowed.payload is None

    # The host refuses for its own approval reasons; only a confirmed terminal
    # reason may create the denied record.
    assert governor.settle_unstarted(
        attempt_id="attempt-r1",
        reason="host_denied",
        evidence_id="host-refusal",
    )
    final, _summary = governor.finalize()
    assert set(final.denied_attempts) == {"attempt-r1"}
    assert not _nodes_with_call(final.graph, "tool_execution", "attempt-r1")


def test_parallel_attempts_keep_reversed_results_with_their_execution(
    monkeypatch,
):
    trace = _two_parallel_read_trace()
    policy = OnlinePolicyConfig()
    governor = _governor(_session(trace, policy), policy)
    calls, events = _index(trace)

    governor.handle_lifecycle_event(events["prompt"])
    first = governor.handle_pre_tool_call(
        turn_id="turn-1",
        attempt_id="attempt-p1",
        call=calls["p1"],
        event=events["p1-call"],
        tool_name="Read",
        tool_input={"file_path": "/repo/a.py"},
        cwd="/repo",
    )
    second = governor.handle_pre_tool_call(
        turn_id="turn-1",
        attempt_id="attempt-p2",
        call=calls["p2"],
        event=events["p2-call"],
        tool_name="Read",
        tool_input={"file_path": "/repo/b.py"},
        cwd="/repo",
    )
    assert first.allow_execution is True
    assert second.allow_execution is True
    assert governor.observe_start(attempt_id="attempt-p1", evidence_id="s1")
    assert governor.observe_start(attempt_id="attempt-p2", evidence_id="s2")

    governor.handle_post_tool_result(
        turn_id="turn-1", event=events["p2-result"], call_succeeded=True
    )
    governor.handle_post_tool_result(
        turn_id="turn-1", event=events["p1-result"], call_succeeded=True
    )
    final, _summary = governor.finalize()
    assert len(
        _nodes_with_call(final.graph, "tool_execution", "attempt-p1")
    ) == 1
    assert len(
        _nodes_with_call(final.graph, "tool_execution", "attempt-p2")
    ) == 1
    assert len(
        _nodes_with_call(final.graph, "tool_result", "attempt-p1")
    ) == 1
    assert len(
        _nodes_with_call(final.graph, "tool_result", "attempt-p2")
    ) == 1


def _shared_raw_id_trace() -> TraceBundle:
    calls = (
        _call("r1", "Read", {"file_path": "/repo/a.py"}, message_index=0),
        _call("shared", "Read", {"file_path": "/repo/a.py"}, message_index=1),
        _call("shared", "Read", {"file_path": "/repo/b.py"}, message_index=2),
    )
    events = (
        _event(
            "prompt",
            0,
            "message",
            role="user",
            origin="human",
            content="Read a then b.",
        ),
        _event(
            "r1-call",
            1,
            "tool_call",
            call_id="r1",
            tool_name_raw="Read",
            arguments={"file_path": "/repo/a.py"},
            argument_status="valid",
        ),
        _event(
            "r1-result",
            2,
            "tool_result",
            call_id="r1",
            content="a\n",
            status="success",
            result_status="complete",
        ),
        _event(
            "a-call",
            3,
            "tool_call",
            call_id="shared",
            tool_name_raw="Read",
            arguments={"file_path": "/repo/a.py"},
            argument_status="valid",
        ),
        _event(
            "b-call",
            4,
            "tool_call",
            call_id="shared",
            tool_name_raw="Read",
            arguments={"file_path": "/repo/b.py"},
            argument_status="valid",
        ),
        _event(
            "b-result",
            5,
            "tool_result",
            call_id="shared",
            content="b\n",
            status="success",
            result_status="complete",
        ),
    )
    return _trace(calls, events)


def test_shared_raw_id_keeps_the_allowed_attempt_and_rejects_late_denial(
    monkeypatch,
):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _shared_raw_id_trace()
    policy = OnlinePolicyConfig()
    governor = _governor(
        _session(trace, policy), policy, balance=LightweightBalanceLoop()
    )
    calls, events = _index(trace)
    trace_calls = {index: call for index, call in enumerate(trace.calls)}

    governor.handle_lifecycle_event(events["prompt"])
    governor.handle_pre_tool_call(
        turn_id="turn-1",
        attempt_id="attempt-r1",
        call=calls["r1"],
        event=events["r1-call"],
        tool_name="Read",
        tool_input={"file_path": "/repo/a.py"},
        cwd="/repo",
    )
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["r1-result"],
        call_succeeded=True,
        tool_name="Read",
        proof_facts=_c26_read_result_facts(calls["r1"]),
    )

    denied = governor.handle_pre_tool_call(
        turn_id="turn-1",
        attempt_id="attempt-a",
        call=trace_calls[1],
        event=events["a-call"],
        tool_name="Read",
        tool_input={"file_path": "/repo/a.py"},
        cwd="/repo",
        is_final_deliverable=False,
        pre_proof=governor.build_pre_proof(
            attempt_id="attempt-a",
            call=trace_calls[1],
            facts=_c26_read_prep_facts("attempt-r1"),
        ),
        path_platform="posix",
    )
    assert denied.allow_execution is False
    _settle_denial(governor, "attempt-a", "a")

    allowed = governor.handle_pre_tool_call(
        turn_id="turn-1",
        attempt_id="attempt-b",
        call=trace_calls[2],
        event=events["b-call"],
        tool_name="Read",
        tool_input={"file_path": "/repo/b.py"},
        cwd="/repo",
    )
    assert allowed.allow_execution is True

    # The host reports the result against the shared raw id; only the one
    # allowed proposal may absorb it.
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["b-result"],
        call_succeeded=True,
        tool_name="Read",
    )

    # A late denial notification for attempt a must stay out of the graph.
    late = _event(
        "a-denied",
        6,
        "tool_result",
        call_id="shared",
        original_call_id="attempt-a",
        content="permission denied",
        status="error",
        result_status="complete",
    )
    assert governor.handle_post_tool_result(
        turn_id="turn-1", event=late
    ) == []

    final, _summary = governor.finalize()
    assert not _nodes_with_call(final.graph, "tool_execution", "attempt-a")
    assert not _nodes_with_call(final.graph, "tool_result", "attempt-a")
    assert len(
        _nodes_with_call(final.graph, "tool_execution", "attempt-b")
    ) == 1
    assert len(_nodes_with_call(final.graph, "tool_result", "attempt-b")) == 1
    assert set(final.denied_attempts) == {"attempt-a"}


def test_in_flight_cancel_is_enforced_only_after_all_receipts(monkeypatch):
    trace = _single_read_trace()
    policy = OnlinePolicyConfig(
        subtype_actions={"A.1": InterventionAction.CANCEL_IN_FLIGHT}
    )
    ledger = TrajectoryLedger(task_id="t", harness="test", model_id="m")
    governor = _governor(
        _session(trace, policy),
        policy,
        balance=LightweightBalanceLoop(),
        ledger=ledger,
        topology_provider=_ProvenTopology(),
    )
    decision = governor.evaluate_in_flight_cancel(
        turn_id="turn-1",
        call_id="c1",
        hit=_hit("A.1", stage="post"),
        has_live_handle=True,
    )
    assert decision.action is InterventionAction.CANCEL_IN_FLIGHT
    assert decision.payload is not None
    delivery_id = decision.payload.delivery_id

    assert governor.ack(
        delivery_id, stage="written", evidence_id="c1:written"
    )
    assert ledger.behavior_events == []
    assert governor.ack(
        delivery_id, stage="host_applied", evidence_id="c1:host"
    )
    assert ledger.behavior_events == []
    assert governor.ack(
        delivery_id, stage="model_visible", evidence_id="c1:model"
    )
    assert len(ledger.behavior_events) == 1
    assert ledger.behavior_events[0].enforced is True


def test_scope_generation_is_part_of_the_decision_key(monkeypatch):
    governor, _calls, _events, first = _first_deny(monkeypatch)
    old_key = (
        "host",
        "run",
        "t",
        "actor",
        1,
        "turn-1",
        "rev",
        "attempt-r2",
    )
    new_key = (
        "host",
        "run",
        "t",
        "actor",
        2,
        "turn-1",
        "rev",
        "attempt-r2",
    )
    computed: list[str] = []

    def make(tag: str):
        def compute():
            computed.append(tag)
            return first

        return compute

    old = governor.decide_once(old_key, "same", make("old"))
    new = governor.decide_once(new_key, "same", make("new"))
    assert computed == ["old", "new"]
    # A late replay from the old generation cannot overwrite the new one.
    assert governor.decide_once(old_key, "same", make("old-again")) is old
    assert governor.decide_once(new_key, "same", make("new-again")) is new


# -- C24: write evidence, result indexing, and lifecycle -------------------

A_PATH = "/repo/a.py"
B_PATH = "/repo/b.py"


def _pre_tool(
    governor: OnlineGovernor,
    calls: dict[str, PendingCall],
    events: dict[str, ReplayEvent],
    call_id: str,
    attempt_id: str,
    tool_name: str,
    tool_input: dict,
    *,
    cwd: str = "/repo",
    producer: str | None = None,
    is_final_deliverable: bool | None = False,
):
    pre_proof = None
    if producer is not None:
        pre_proof = governor.build_pre_proof(
            attempt_id=attempt_id,
            call=calls[call_id],
            facts=_c26_read_prep_facts(producer),
        )
        assert pre_proof is not None
    return governor.handle_pre_tool_call(
        turn_id="turn-1",
        attempt_id=attempt_id,
        call=calls[call_id],
        event=events[f"{call_id}-call"],
        tool_name=tool_name,
        tool_input=tool_input,
        cwd=cwd,
        is_final_deliverable=is_final_deliverable,
        pre_proof=pre_proof,
        path_platform="posix",
    )


def _tool_trace(
    call_id: str, tool_name: str, arguments: dict
) -> TraceBundle:
    calls = (_call(call_id, tool_name, arguments, message_index=0),)
    events = (
        _event("prompt", 0, "message", role="user", origin="human", content="go"),
        _event(
            f"{call_id}-call",
            1,
            "tool_call",
            call_id=call_id,
            tool_name_raw=tool_name,
            arguments=arguments,
            argument_status="valid",
        ),
    )
    return _trace(calls, events)


def _write_between_reads_trace(
    write_arguments: dict | None = None,
    *,
    write_status: str = "success",
    write_result_status: str = "complete",
) -> TraceBundle:
    arguments = (
        {"file_path": A_PATH, "content": "new"}
        if write_arguments is None
        else write_arguments
    )
    calls = (
        _call("r1", "Read", {"file_path": A_PATH}, message_index=0),
        _call("r2", "Read", {"file_path": A_PATH}, message_index=1),
        _call("w1", "Write", dict(arguments), message_index=2),
        _call("r3", "Read", {"file_path": A_PATH}, message_index=3),
        _call("r4", "Read", {"file_path": A_PATH}, message_index=4),
    )
    events = (
        _event("prompt", 0, "message", role="user", origin="human", content="go"),
        _event(
            "r1-call",
            1,
            "tool_call",
            call_id="r1",
            tool_name_raw="Read",
            arguments={"file_path": A_PATH},
            argument_status="valid",
        ),
        _event(
            "r1-result",
            2,
            "tool_result",
            call_id="r1",
            content="line\n" * 10,
            status="success",
            result_status="complete",
        ),
        _event(
            "r2-call",
            3,
            "tool_call",
            call_id="r2",
            tool_name_raw="Read",
            arguments={"file_path": A_PATH},
            argument_status="valid",
        ),
        _event(
            "w1-call",
            4,
            "tool_call",
            call_id="w1",
            tool_name_raw="Write",
            arguments=dict(arguments),
            argument_status="valid",
        ),
        _event(
            "w1-result",
            5,
            "tool_result",
            call_id="w1",
            content="ok",
            status=write_status,
            result_status=write_result_status,
        ),
        _event(
            "r3-call",
            6,
            "tool_call",
            call_id="r3",
            tool_name_raw="Read",
            arguments={"file_path": A_PATH},
            argument_status="valid",
        ),
        _event(
            "r3-result",
            7,
            "tool_result",
            call_id="r3",
            content="line\n" * 10,
            status="success",
            result_status="complete",
        ),
        _event(
            "r4-call",
            8,
            "tool_call",
            call_id="r4",
            tool_name_raw="Read",
            arguments={"file_path": A_PATH},
            argument_status="valid",
        ),
    )
    return _trace(calls, events)


def _write_governor(monkeypatch, trace: TraceBundle):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    policy = OnlinePolicyConfig()
    governor = _governor(
        _session(trace, policy), policy, balance=LightweightBalanceLoop()
    )
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    return governor, calls, events


def _first_read_deny(governor, calls, events):
    """One successful read then a fully acknowledged first denial."""

    _pre_tool(
        governor, calls, events, "r1", "attempt-r1", "Read",
        {"file_path": A_PATH},
    )
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["r1-result"],
        call_succeeded=True,
        tool_name="Read",
        proof_facts=_c26_read_result_facts(calls["r1"]),
    )
    first = _propose_deny(governor, calls, events, "r2", producer="attempt-r1")
    _settle_denial(governor, "attempt-r2", "r2")
    _ack_all(governor, first.payload.delivery_id, "r2")
    return first


def _post_write(governor, events, **overrides):
    payload = {
        "turn_id": "turn-1",
        "event": events["w1-result"],
        "call_succeeded": True,
        "tool_name": "Write",
        "tool_input": {"file_path": A_PATH, "content": "new"},
        "cwd": "/repo",
        "path_platform": "posix",
    }
    payload.update(overrides)
    return governor.handle_post_tool_result(**payload)


def test_ad08_a_write_between_identical_reads_restarts_the_first_deny(
    monkeypatch,
):
    governor, calls, events = _write_governor(
        monkeypatch, _write_between_reads_trace()
    )
    _first_read_deny(governor, calls, events)

    written = _pre_tool(
        governor, calls, events, "w1", "attempt-w1", "Write",
        {"file_path": A_PATH, "content": "new"},
    )
    assert written.allow_execution is True
    _post_write(governor, events)

    # The proven write makes the next read new evidence: it is allowed, so its
    # result is a real success rather than another denied repeat.
    reread = _pre_tool(
        governor, calls, events, "r3", "attempt-r3", "Read",
        {"file_path": A_PATH},
    )
    assert reread.hit is None
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["r3-result"],
        call_succeeded=True,
        tool_name="Read",
        proof_facts=_c26_read_result_facts(calls["r3"]),
    )

    repeat = _pre_tool(
        governor, calls, events, "r4", "attempt-r4", "Read",
        {"file_path": A_PATH},
        producer="attempt-r3",
    )
    assert repeat.balance is not None
    assert repeat.balance.decision is BalanceDecisionKind.BLOCK_FIRST
    assert repeat.balance.persistence_count == 1


def test_ad08_an_unrelated_write_does_not_restart_the_read_chain(
    monkeypatch,
):
    trace = _write_between_reads_trace(
        {"file_path": B_PATH, "content": "b"}
    )
    governor, calls, events = _write_governor(monkeypatch, trace)
    _first_read_deny(governor, calls, events)

    _pre_tool(
        governor, calls, events, "w1", "attempt-w1", "Write",
        {"file_path": B_PATH, "content": "b"},
    )
    _post_write(
        governor,
        events,
        tool_input={"file_path": B_PATH, "content": "b"},
    )

    second = _pre_tool(
        governor, calls, events, "r3", "attempt-r3", "Read",
        {"file_path": A_PATH},
        producer="attempt-r1",
    )
    assert second.balance is not None
    assert (
        second.balance.decision
        is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    )


def _two_denials_read_governor(monkeypatch, reads: int):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace(reads=reads)
    policy = OnlinePolicyConfig()
    balance = LightweightBalanceLoop()
    governor = _governor(
        _session(trace, policy), policy, balance=balance
    )
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _pre(governor, calls, events, "r1", "attempt-r1")
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["r1-result"],
        call_succeeded=True,
        tool_name="Read",
        proof_facts=_c26_read_result_facts(calls["r1"]),
    )
    first = _propose_deny(governor, calls, events, "r2", producer="attempt-r1")
    _settle_denial(governor, "attempt-r2", "r2")
    _ack_all(governor, first.payload.delivery_id, "r2")
    second = _propose_deny(governor, calls, events, "r3", producer="attempt-r1")
    _settle_denial(governor, "attempt-r3", "r3")
    _ack_all(governor, second.payload.delivery_id, "r3")
    return governor, calls, events, balance


def test_a_success_without_a_post_tool_name_still_resets_the_chain(
    monkeypatch,
):
    governor, calls, events, _balance = _two_denials_read_governor(
        monkeypatch, reads=5
    )
    third = _pre(governor, calls, events, "r4", "attempt-r4", producer="attempt-r1")
    assert third.balance is not None
    assert (
        third.balance.decision is BalanceDecisionKind.ALLOW_ON_PERSISTENCE
    )

    # The success carries no tool name; the stored PRE identity must be used.
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=_event(
            "r4-result",
            99,
            "tool_result",
            call_id="r4",
            content="line\n" * 10,
            status="success",
            result_status="complete",
        ),
        call_succeeded=True,
        proof_facts=_c26_read_result_facts(calls["r4"], ref="ref-r4"),
    )

    after = _pre(governor, calls, events, "r5", "attempt-r5", producer="attempt-r4")
    assert after.balance is not None
    assert after.balance.decision is BalanceDecisionKind.BLOCK_FIRST
    assert after.balance.persistence_count == 1


def test_a_success_without_a_denied_attempt_resets_the_matching_chain(
    monkeypatch,
):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace(reads=3)
    policy = OnlinePolicyConfig()
    balance = LightweightBalanceLoop()
    governor = _governor(
        _session(trace, policy), policy, balance=balance
    )
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    # The first read is allowed: it has a PRE registration but no pre-block
    # attempt of its own.
    _pre(governor, calls, events, "r1", "attempt-r1")

    # A separate attempt creates and advances the shared read chain.
    denied = balance.evaluate_pre_block(
        session_id=governor.session_id,
        turn_id="turn-1",
        attempt_id="attempt-deny",
        policy_revision=policy.policy_revision,
        tool_name="Read",
        tool_input={"file_path": A_PATH},
        cwd="/repo",
    )
    assert denied.decision is BalanceDecisionKind.BLOCK_FIRST
    assert balance.bind_delivery(
        governor.session_id,
        "turn-1",
        policy.policy_revision,
        "attempt-deny",
        "d-deny",
    )
    assert balance.confirm_deny_delivered(
        governor.session_id, "turn-1", "attempt-deny", "d-deny"
    )

    # A real success for the allowed first read resets through the stored
    # identity and generation even though it has no denied attempt.
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["r1-result"],
        call_succeeded=True,
        tool_name="Read",
        proof_facts=_c26_read_result_facts(calls["r1"]),
    )

    after = _pre(governor, calls, events, "r2", "attempt-r2", producer="attempt-r1")
    assert after.balance is not None
    assert after.balance.decision is BalanceDecisionKind.BLOCK_FIRST
    assert after.balance.persistence_count == 1


def test_a_replayed_post_result_is_applied_at_most_once(monkeypatch):
    governor, calls, events = _write_governor(
        monkeypatch, _write_between_reads_trace()
    )
    _first_read_deny(governor, calls, events)
    _pre_tool(
        governor, calls, events, "w1", "attempt-w1", "Write",
        {"file_path": A_PATH, "content": "new"},
    )
    _post_write(governor, events)
    assert _post_write(governor, events) == []


def test_a_conflicting_terminal_for_one_attempt_is_reconciled_once(
    monkeypatch,
):
    governor, calls, events = _write_governor(
        monkeypatch, _write_between_reads_trace()
    )
    _first_read_deny(governor, calls, events)
    _pre_tool(
        governor, calls, events, "w1", "attempt-w1", "Write",
        {"file_path": A_PATH, "content": "new"},
    )
    _post_write(governor, events)
    conflict = _post_write(
        governor,
        events,
        event=_event(
            "w1-conflict",
            77,
            "tool_result",
            call_id="w1",
            content="failed",
            status="error",
            result_status="complete",
        ),
        call_succeeded=False,
    )
    assert conflict == []


def _single_write_evidence(monkeypatch, arguments: dict, event_kwargs=None):
    trace = _tool_trace("w1", "Write", arguments)
    governor, calls, events = _write_governor(monkeypatch, trace)
    _pre_tool(
        governor, calls, events, "w1", "attempt-w1", "Write", arguments
    )
    kwargs = {
        "call_id": "w1",
        "content": "ok",
        "status": "success",
        "result_status": "complete",
    }
    kwargs.update(event_kwargs or {})
    result = _event("w1-result", 2, "tool_result", **kwargs)
    return governor, result


def test_write_evidence_derives_a_registered_single_target_write(
    monkeypatch,
):
    governor, result = _single_write_evidence(
        monkeypatch, {"file_path": A_PATH, "content": "new"}
    )
    evidence = governor.write_evidence(
        "attempt-w1", result, mutated_paths=None, path_platform="posix"
    )
    assert evidence == WriteEvidence(
        paths=frozenset({A_PATH}), outcome="changed", source="pre"
    )


def test_write_evidence_reports_a_partial_write(monkeypatch):
    governor, result = _single_write_evidence(
        monkeypatch,
        {"file_path": A_PATH, "content": "new"},
        {"status": "error", "result_status": "partial"},
    )
    evidence = governor.write_evidence(
        "attempt-w1", result, mutated_paths=None, path_platform="posix"
    )
    assert evidence.outcome == "partial"
    assert evidence.paths == frozenset({A_PATH})


def test_write_evidence_reports_an_unknown_scope_without_a_path(
    monkeypatch,
):
    governor, result = _single_write_evidence(
        monkeypatch, {"content": "no path here"}
    )
    evidence = governor.write_evidence(
        "attempt-w1", result, mutated_paths=None, path_platform="posix"
    )
    assert evidence.outcome == "unknown"
    assert evidence.paths is None


def test_write_evidence_merges_a_host_reported_rename(monkeypatch):
    trace = _tool_trace("w1", "Bash", {"command": "mv old.py new.py"})
    governor, calls, events = _write_governor(monkeypatch, trace)
    _pre_tool(
        governor, calls, events, "w1", "attempt-w1", "Bash",
        {"command": "mv old.py new.py"},
    )
    result = _event(
        "w1-result",
        2,
        "tool_result",
        call_id="w1",
        content="done",
        status="success",
        result_status="complete",
    )
    evidence = governor.write_evidence(
        "attempt-w1",
        result,
        mutated_paths=("/repo/old.py", "/repo/new.py"),
        path_platform="posix",
    )
    assert evidence.outcome == "changed"
    assert evidence.paths == frozenset({"/repo/old.py", "/repo/new.py"})


def test_write_evidence_explicit_empty_conflicts_with_a_proven_write(
    monkeypatch,
):
    governor, result = _single_write_evidence(
        monkeypatch, {"file_path": A_PATH, "content": "new"}
    )
    evidence = governor.write_evidence(
        "attempt-w1", result, mutated_paths=(), path_platform="posix"
    )
    assert evidence.outcome == "partial"
    assert evidence.paths == frozenset({A_PATH})


def _assert_first_deny_after_write(governor, calls, events):
    # Any intervening result makes the next read new evidence, so the repeat
    # after it is the first deny of a fresh chain.
    reread = _pre_tool(
        governor, calls, events, "r3", "attempt-r3", "Read",
        {"file_path": A_PATH},
    )
    assert reread.hit is None
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["r3-result"],
        call_succeeded=True,
        tool_name="Read",
        proof_facts=_c26_read_result_facts(calls["r3"]),
    )
    repeat = _pre_tool(
        governor, calls, events, "r4", "attempt-r4", "Read",
        {"file_path": A_PATH},
        producer="attempt-r3",
    )
    assert repeat.balance is not None
    assert repeat.balance.decision is BalanceDecisionKind.BLOCK_FIRST
    assert repeat.balance.persistence_count == 1


def test_a_partial_write_restarts_the_read_chain(monkeypatch):
    governor, calls, events = _write_governor(
        monkeypatch,
        _write_between_reads_trace(
            write_status="error", write_result_status="partial"
        ),
    )
    _first_read_deny(governor, calls, events)
    _pre_tool(
        governor, calls, events, "w1", "attempt-w1", "Write",
        {"file_path": A_PATH, "content": "new"},
    )
    _post_write(governor, events, call_succeeded=False)

    _assert_first_deny_after_write(governor, calls, events)


def test_an_unknown_write_scope_invalidates_the_read_chain(monkeypatch):
    governor, calls, events = _write_governor(
        monkeypatch,
        _write_between_reads_trace({"content": "no path"}),
    )
    _first_read_deny(governor, calls, events)
    _pre_tool(
        governor, calls, events, "w1", "attempt-w1", "Write",
        {"content": "no path"},
    )
    _post_write(
        governor,
        events,
        tool_input={"content": "no path"},
    )

    _assert_first_deny_after_write(governor, calls, events)


def test_a_bridge_timeout_then_a_real_write_invalidates_the_chain(
    monkeypatch,
):
    governor, calls, events = _write_governor(
        monkeypatch, _write_between_reads_trace()
    )
    _first_read_deny(governor, calls, events)
    _pre_tool(
        governor, calls, events, "w1", "attempt-w1", "Write",
        {"file_path": A_PATH, "content": "new"},
    )
    # A timeout is not proof of a no-op write.
    assert (
        governor.settle_unstarted(
            attempt_id="attempt-w1",
            reason="timeout",
            evidence_id="w1-timeout",
        )
        is False
    )
    _post_write(governor, events)

    _assert_first_deny_after_write(governor, calls, events)


def test_a_real_result_records_complete_proof_facts_once(
    monkeypatch,
):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _single_read_trace()
    policy = OnlinePolicyConfig()
    governor = _governor(
        _session(trace, policy), policy, balance=LightweightBalanceLoop()
    )
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _pre(governor, calls, events, "r1", "attempt-r1")

    seen: list[tuple[str, object]] = []
    original = governor._proof.record_result

    def spy(attempt_id, facts):
        seen.append((attempt_id, facts))
        return original(attempt_id, facts)

    monkeypatch.setattr(governor._proof, "record_result", spy)
    facts = {
        "target": A_PATH,
        "selector": "read",
        "operation": "file_read",
        "digest": "d" * 64,
        "ref": "ref-1",
        "status": "success",
        "actor": "actor-1",
        "epoch": 0,
        "expires_at": 1000.0,
        "ranges": [[0, 9]],
        "complete": True,
        "truncated": False,
        "inputs": [],
        "input_coverage": True,
        "source_id": "src-1",
    }
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["r1-result"],
        call_succeeded=True,
        tool_name="Read",
        proof_facts=facts,
    )
    # A replay must not record the same result twice.
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["r1-result"],
        call_succeeded=True,
        tool_name="Read",
        proof_facts=facts,
    )
    assert seen == [("attempt-r1", facts)]


def _result_facts(**overrides) -> dict:
    facts = {
        "target": A_PATH,
        "selector": "read",
        "operation": "file_read",
        "digest": "d" * 64,
        "ref": "ref-1",
        "status": "success",
        "actor": "actor-1",
        "epoch": 0,
        "expires_at": 1000.0,
        "ranges": [[0, 9]],
        "complete": True,
        "truncated": False,
        "inputs": [],
        "input_coverage": True,
        "source_id": "src-1",
    }
    facts.update(overrides)
    return facts


def _proof_scope() -> Scope:
    return Scope(
        host="host-1",
        run="run-1",
        session="session-c24",
        actor="actor-1",
        generation=0,
    )


def test_proof_index_record_result_validates_every_field():
    index = ProofIndex(_proof_scope())
    assert index.record_result("att-1", _result_facts()) is True

    for key in _result_facts():
        facts = _result_facts()
        facts.pop(key)
        assert (
            index.record_result(f"missing-{key}", facts) is False
        ), key

    assert index.record_result("bad-status", _result_facts(status="maybe")) is False
    assert index.record_result("bad-epoch", _result_facts(epoch="0")) is False
    assert index.record_result("bad-bool", _result_facts(complete="yes")) is False
    assert index.record_result("bad-ranges", _result_facts(ranges=[[9, 0]])) is False
    assert index.record_result("bad-range-type", _result_facts(ranges=[[0, "9"]])) is False
    assert index.record_result("empty-ref", _result_facts(ref="")) is False
    assert index.record_result("not-a-mapping", ["nope"]) is False
    assert index.record_result("", _result_facts()) is False


def test_proof_index_record_result_requires_complete_evidence():
    index = ProofIndex(_proof_scope())
    assert index.record_result("incomplete", _result_facts(complete=False)) is False
    assert index.record_result("truncated", _result_facts(truncated=True)) is False
    assert index.record_result("uncovered", _result_facts(input_coverage=False)) is False
    # The real result is still stored for audit even when it is not trusted.
    assert {"incomplete", "truncated", "uncovered"} <= set(index._results)


def test_proof_index_restart_drops_the_old_result_clock():
    index = ProofIndex(_proof_scope())
    assert index.record_result("att-1", _result_facts()) is True
    assert "att-1" in index._results
    index.note_restart_gap()
    # A monotonic expiry from before the restart cannot be compared again.
    assert index._results == {}
    assert index.snapshot(A_PATH) is None


def test_lifecycle_compaction_advances_the_proof_epoch(monkeypatch):
    governor, _calls, _events = _write_governor(
        monkeypatch, _tool_trace("w1", "Write", {"file_path": A_PATH})
    )
    before = governor._proof._epoch
    governor.handle_lifecycle_event(
        _event("trim", 20, "context_trim")
    )
    assert governor._proof._epoch == before + 1


def test_lifecycle_context_reset_invalidates_the_chain(monkeypatch):
    governor, _calls, _events, balance = _two_denials_read_governor(
        monkeypatch, reads=3
    )
    invalidated: list = []
    original = balance.invalidate_targets

    def spy(session_id, targets):
        invalidated.append(targets)
        return original(session_id, targets)

    monkeypatch.setattr(balance, "invalidate_targets", spy)
    governor.handle_lifecycle_event(
        _event("reset", 21, "context_reset")
    )
    assert invalidated == [None]
    assert governor._proof._gap is True


def test_two_actor_scopes_never_share_a_proof_stamp():
    first = ProofIndex(
        Scope(
            host="h", run="r", session="s", actor="actor-1", generation=0
        )
    )
    second = ProofIndex(
        Scope(
            host="h", run="r", session="s", actor="actor-2", generation=0
        )
    )
    first.link(A_PATH, frozenset(), complete=True)
    stamp = first.snapshot(A_PATH)
    assert stamp is not None
    assert second.current(A_PATH, stamp) is False


# -- C26: the governor really executes R1 and closes the default bypass -----

C26_ACTOR = "actor-1"
C26_SCOPE = ("host", "run", TID, C26_ACTOR, 0)


def _c26_good_flags(**overrides: object) -> dict[str, object]:
    flags: dict[str, object] = {
        "authorized": True,
        "recoverable": True,
        "effects_safe": True,
        "unchanged": True,
        "no_new_diagnostics": True,
        "explicit_repeat": False,
        "fresh_required": False,
        "uncertain_commit": False,
        "requires_new_effect": False,
        "deterministic_failure": False,
        "direct_feedback": False,
        "transient_fault": False,
        "diagnostics_equivalent": False,
        "visible": True,
        "transport": True,
    }
    flags.update(overrides)
    return flags


def _c26_read_result_facts(call: PendingCall, **overrides: object) -> dict:
    """One complete T4 result fact set for a successful read."""

    digest = canonical_request_digest(call)
    assert digest is not None
    facts: dict[str, object] = {
        "target": A_PATH,
        "selector": "read",
        "operation": "file_read",
        "digest": digest,
        "ref": "ref-1",
        "status": "success",
        "actor": C26_ACTOR,
        "epoch": 0,
        "expires_at": time.time() + 3600.0,
        "ranges": [[0, 9]],
        "complete": True,
        "truncated": False,
        "inputs": [],
        "input_coverage": True,
        "source_id": "src-1",
    }
    facts.update(overrides)
    return facts


def _c26_read_prep_facts(producer: str, **overrides: object) -> dict:
    facts: dict[str, object] = {
        "target": A_PATH,
        "selector": "read",
        "operation": "file_read",
        "producer": producer,
        "required": [[0, 9]],
        "source_id": "src-1",
        "flags": _c26_good_flags(),
    }
    facts.update(overrides)
    return facts


def _c26_governor(monkeypatch, reads: int = 4, *, balance=None):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace(reads=reads)
    policy = OnlinePolicyConfig()
    governor = _governor(
        _session(trace, policy), policy, balance=balance, scope=C26_SCOPE
    )
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    return governor, calls, events


def _c26_pre(
    governor,
    calls,
    events,
    call_id: str,
    attempt_id: str,
    *,
    pre_proof=None,
    path_platform="posix",
    is_final_deliverable=False,
):
    return governor.handle_pre_tool_call(
        turn_id="turn-1",
        attempt_id=attempt_id,
        call=calls[call_id],
        event=events[f"{call_id}-call"],
        tool_name="Read",
        tool_input=dict(READ_INPUT),
        cwd="/repo",
        is_final_deliverable=is_final_deliverable,
        pre_proof=pre_proof,
        path_platform=path_platform,
    )


def _c26_read_evidence(governor, calls, events):
    """One allowed read whose complete T4 result is the R1 producer."""

    first = _c26_pre(governor, calls, events, "r1", "attempt-r1")
    assert first.allow_execution is True
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["r1-result"],
        call_succeeded=True,
        tool_name="Read",
        proof_facts=_c26_read_result_facts(calls["r1"]),
    )


def _c26_proof(governor, calls, call_id: str, attempt_id: str, producer: str):
    return governor.build_pre_proof(
        attempt_id=attempt_id,
        call=calls[call_id],
        facts=_c26_read_prep_facts(producer),
    )


def test_c26_a_balanced_deny_requires_and_uses_a_current_r1_proof(monkeypatch):
    governor, calls, events = _c26_governor(
        monkeypatch, balance=LightweightBalanceLoop()
    )
    _c26_read_evidence(governor, calls, events)
    proof = _c26_proof(governor, calls, "r2", "attempt-r2", "attempt-r1")
    assert proof is not None
    assert proof.target == A_PATH
    assert proof.attempt_id == "attempt-r2"

    decision = _c26_pre(
        governor, calls, events, "r2", "attempt-r2", pre_proof=proof
    )

    assert decision.hit is not None
    assert decision.action is InterventionAction.BLOCK_PRE
    assert decision.allow_execution is False
    assert decision.balance is not None
    assert decision.balance.decision is BalanceDecisionKind.BLOCK_FIRST
    assert decision.payload is not None


def test_c26_a_missing_proof_observes_instead_of_hard_blocking(monkeypatch):
    governor, calls, events = _c26_governor(
        monkeypatch, balance=LightweightBalanceLoop()
    )
    _c26_read_evidence(governor, calls, events)

    decision = _c26_pre(governor, calls, events, "r2", "attempt-r2")

    assert decision.hit is not None
    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.allow_execution is True
    assert decision.payload is None
    assert decision.balance is None
    assert decision.audit.reason_code is not None
    assert "proof_missing" in decision.audit.reason_code
    # The host native permission is untouched, so nothing was delivered or
    # counted for the unproven proposal.
    assert governor.effective_blocks == frozenset()


def test_c26_the_default_loop_matches_an_explicit_loop(monkeypatch):
    default_governor, default_calls, default_events = _c26_governor(
        monkeypatch, reads=5
    )
    explicit_governor, explicit_calls, explicit_events = _c26_governor(
        monkeypatch, reads=5, balance=LightweightBalanceLoop()
    )
    assert default_governor._balance is not None
    assert explicit_governor._balance is not None
    assert default_governor._balance is not explicit_governor._balance

    observed = []
    for governor, calls, events in (
        (default_governor, default_calls, default_events),
        (explicit_governor, explicit_calls, explicit_events),
    ):
        _c26_read_evidence(governor, calls, events)
        sequence = []
        for call_id, attempt_id in (
            ("r2", "attempt-r2"),
            ("r3", "attempt-r3"),
        ):
            proof = _c26_proof(
                governor, calls, call_id, attempt_id, "attempt-r1"
            )
            assert proof is not None
            decision = _c26_pre(
                governor, calls, events, call_id, attempt_id, pre_proof=proof
            )
            assert decision.balance is not None
            sequence.append(
                (
                    decision.action.value,
                    decision.allow_execution,
                    decision.balance.decision,
                    decision.balance.persistence_count,
                )
            )
            assert decision.payload is not None
            governor.settle_unstarted(
                attempt_id=attempt_id,
                reason="host_denied",
                evidence_id=f"{attempt_id}:settle",
            )
            _ack_all(governor, decision.payload.delivery_id, attempt_id)
        proof = _c26_proof(governor, calls, "r4", "attempt-r4", "attempt-r1")
        third = _c26_pre(
            governor, calls, events, "r4", "attempt-r4", pre_proof=proof
        )
        assert third.balance is not None
        sequence.append(
            (
                third.action.value,
                third.allow_execution,
                third.balance.decision,
                third.balance.persistence_count,
            )
        )
        observed.append(sequence)

    assert observed[0] == observed[1]
    assert [item[2] for item in observed[0]] == [
        BalanceDecisionKind.BLOCK_FIRST,
        BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION,
        BalanceDecisionKind.ALLOW_ON_PERSISTENCE,
    ]
    assert [item[3] for item in observed[0]] == [1, 2, 3]


def test_c26_the_loop_treats_an_unknown_final_deliverable_as_unproven():
    loop = LightweightBalanceLoop()
    unknown = loop.evaluate_pre_block(
        session_id="session-c26",
        turn_id="turn-1",
        attempt_id="attempt-unknown",
        policy_revision="rev-c26",
        tool_name="Read",
        tool_input=dict(READ_INPUT),
        cwd="/repo",
        is_final_deliverable=None,
        path_platform="posix",
    )
    assert unknown.allow_execution is True
    assert unknown.decision is BalanceDecisionKind.ALLOW_BY_UNPROVEN_GATE
    assert unknown.persistence_count == 0

    # An unknown gate never created or advanced a counter.
    first = loop.evaluate_pre_block(
        session_id="session-c26",
        turn_id="turn-1",
        attempt_id="attempt-first",
        policy_revision="rev-c26",
        tool_name="Read",
        tool_input=dict(READ_INPUT),
        cwd="/repo",
        is_final_deliverable=False,
        path_platform="posix",
    )
    assert first.decision is BalanceDecisionKind.BLOCK_FIRST
    assert first.persistence_count == 1


@pytest.mark.parametrize("final", [True, False, None])
def test_c26_final_deliverable_true_false_and_unknown(
    monkeypatch, final: bool | None
):
    governor, calls, events = _c26_governor(
        monkeypatch, balance=LightweightBalanceLoop()
    )
    _c26_read_evidence(governor, calls, events)
    proof = _c26_proof(governor, calls, "r2", "attempt-r2", "attempt-r1")
    assert proof is not None

    decision = _c26_pre(
        governor,
        calls,
        events,
        "r2",
        "attempt-r2",
        pre_proof=proof,
        is_final_deliverable=final,
    )

    assert decision.hit is not None
    if final is True:
        assert decision.allow_execution is True
        assert decision.action is InterventionAction.BLOCK_PRE
        assert decision.balance is not None
        assert (
            decision.balance.decision
            is BalanceDecisionKind.ALLOW_BY_DELIVERABLE_GATE
        )
        assert decision.payload is None
    elif final is False:
        assert decision.allow_execution is False
        assert decision.action is InterventionAction.BLOCK_PRE
        assert decision.balance is not None
        assert decision.balance.decision is BalanceDecisionKind.BLOCK_FIRST
        assert decision.payload is not None
    else:
        assert decision.allow_execution is True
        assert decision.action is InterventionAction.OBSERVE_ONLY
        assert decision.balance is None
        assert decision.payload is None
        assert "final_deliverable_unknown" in decision.audit.reason_code


def test_c26_an_absent_visible_reference_withdraws_the_block(monkeypatch):
    governor, calls, events = _c26_governor(
        monkeypatch, balance=LightweightBalanceLoop()
    )
    _c26_read_evidence(governor, calls, events)
    proof = _c26_proof(governor, calls, "r2", "attempt-r2", "attempt-r1")
    assert proof is not None
    record = governor._proof._results[proof.producer]
    governor._proof._results[proof.producer] = replace(record, ref="")

    decision = _c26_pre(
        governor, calls, events, "r2", "attempt-r2", pre_proof=proof
    )

    assert decision.hit is not None
    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.allow_execution is True
    assert decision.payload is None
    assert "r1_gate:shape_missing" in decision.audit.reason_code


def test_c26_an_unknown_visibility_flag_withdraws_the_block(monkeypatch):
    governor, calls, events = _c26_governor(
        monkeypatch, balance=LightweightBalanceLoop()
    )
    _c26_read_evidence(governor, calls, events)
    proof = governor.build_pre_proof(
        attempt_id="attempt-r2",
        call=calls["r2"],
        facts=_c26_read_prep_facts(
            "attempt-r1", flags=_c26_good_flags(visible=None)
        ),
    )
    assert proof is not None

    decision = _c26_pre(
        governor, calls, events, "r2", "attempt-r2", pre_proof=proof
    )

    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.allow_execution is True
    assert decision.payload is None
    assert "r1_gate:replacement_unknown" in decision.audit.reason_code


def test_c26_a_foreign_proof_source_is_rejected(monkeypatch):
    governor, calls, events = _c26_governor(
        monkeypatch, balance=LightweightBalanceLoop()
    )
    _c26_read_evidence(governor, calls, events)
    proof = _c26_proof(governor, calls, "r2", "attempt-r2", "attempt-r1")
    assert proof is not None
    foreign = replace(proof, source_id="another-source")

    decision = _c26_pre(
        governor, calls, events, "r2", "attempt-r2", pre_proof=foreign
    )

    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.allow_execution is True
    assert decision.payload is None
    assert "source_mismatch" in decision.audit.reason_code


def test_c26_a_changed_request_on_the_same_candidate_is_isolated(monkeypatch):
    governor, calls, events = _c26_governor(
        monkeypatch, balance=LightweightBalanceLoop()
    )
    _c26_read_evidence(governor, calls, events)
    proof = _c26_proof(governor, calls, "r2", "attempt-r2", "attempt-r1")
    assert proof is not None
    first = _c26_pre(
        governor, calls, events, "r2", "attempt-r2", pre_proof=proof
    )
    assert first.allow_execution is False
    delivery_id = first.payload.delivery_id

    changed = governor.handle_pre_tool_call(
        turn_id="turn-1",
        attempt_id="attempt-r2",
        call=calls["r2"],
        event=events["r2-call"],
        tool_name="Read",
        tool_input={"file_path": "/repo/b.py"},
        cwd="/repo",
        is_final_deliverable=False,
        pre_proof=proof,
        path_platform="posix",
    )

    assert changed.action is InterventionAction.OBSERVE_ONLY
    assert changed.allow_execution is True
    assert changed.payload is None
    assert changed.audit.reason_code == "digest_conflict"
    assert len(governor.isolated_samples) == 1
    assert first.payload.delivery_id == delivery_id
    assert delivery_id in governor._deliveries


def test_c26_a_write_between_proof_and_decision_withdraws_the_block(monkeypatch):
    governor, calls, events = _c26_governor(
        monkeypatch, balance=LightweightBalanceLoop()
    )
    _c26_read_evidence(governor, calls, events)
    stale = _c26_proof(governor, calls, "r2", "attempt-r2", "attempt-r1")
    assert stale is not None

    # A concurrent write lands after the proof was issued but before the
    # governor evaluates it.
    governor._proof.record_write(frozenset({A_PATH}))

    decision = _c26_pre(
        governor, calls, events, "r2", "attempt-r2", pre_proof=stale
    )

    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.allow_execution is True
    assert decision.payload is None
    assert "stale_proof" in decision.audit.reason_code
    assert governor.effective_blocks == frozenset()


def test_c26_a_flip_after_binding_retires_the_ticket(monkeypatch):
    governor, calls, events = _c26_governor(
        monkeypatch, balance=LightweightBalanceLoop()
    )
    _c26_read_evidence(governor, calls, events)
    proof = _c26_proof(governor, calls, "r2", "attempt-r2", "attempt-r1")
    assert proof is not None
    captured: list[str] = []
    original = governor._balance.bind_delivery

    def bind_with_flip(*args):
        bound = original(*args)
        if bound:
            captured.append(args[4])
            governor._proof.record_write(frozenset({A_PATH}))
        return bound

    monkeypatch.setattr(governor._balance, "bind_delivery", bind_with_flip)

    decision = _c26_pre(
        governor, calls, events, "r2", "attempt-r2", pre_proof=proof
    )

    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.allow_execution is True
    assert decision.payload is None
    assert "recheck:common_gate:stale_proof" in decision.audit.reason_code
    assert len(captured) == 1
    ticket = governor._balance._tickets[captured[0]]
    assert ticket.state == "retired"
    assert captured[0] not in governor._deliveries
    assert governor.effective_blocks == frozenset()


def test_c26_an_unproven_platform_withdraws_the_block(monkeypatch):
    governor, calls, events = _c26_governor(
        monkeypatch, balance=LightweightBalanceLoop()
    )
    _c26_read_evidence(governor, calls, events)
    proof = _c26_proof(governor, calls, "r2", "attempt-r2", "attempt-r1")
    assert proof is not None

    decision = _c26_pre(
        governor,
        calls,
        events,
        "r2",
        "attempt-r2",
        pre_proof=proof,
        path_platform=None,
    )

    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.allow_execution is True
    assert decision.payload is None
    assert "platform_unknown" in decision.audit.reason_code


def test_c26_without_deny_permission_the_native_allow_stands(monkeypatch):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace(reads=4)
    policy = OnlinePolicyConfig()
    governor = OnlineGovernor(
        _session(trace, policy),
        policy=policy,
        host_capabilities=frozenset({"prompt_context"}),
        balance=LightweightBalanceLoop(),
        scope=C26_SCOPE,
    )
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _c26_read_evidence(governor, calls, events)
    proof = _c26_proof(governor, calls, "r2", "attempt-r2", "attempt-r1")
    assert proof is not None

    decision = _c26_pre(
        governor, calls, events, "r2", "attempt-r2", pre_proof=proof
    )

    assert decision.hit is not None
    assert decision.action is InterventionAction.REMIND_POST
    assert decision.allow_execution is True
    assert decision.payload is not None
    assert decision.balance is None
    assert governor.effective_blocks == frozenset()


def test_c26_two_identical_decisions_do_not_repeat_work(monkeypatch):
    governor, calls, events = _c26_governor(
        monkeypatch, balance=LightweightBalanceLoop()
    )
    _c26_read_evidence(governor, calls, events)
    proof = _c26_proof(governor, calls, "r2", "attempt-r2", "attempt-r1")
    assert proof is not None
    results_before = tuple(governor._proof._results)

    first = _c26_pre(
        governor, calls, events, "r2", "attempt-r2", pre_proof=proof
    )
    second = _c26_pre(
        governor, calls, events, "r2", "attempt-r2", pre_proof=proof
    )

    assert second is first
    assert second.payload.delivery_id == first.payload.delivery_id
    assert len(governor._deliveries) == 1
    assert len(governor._balance._tickets) == 1
    assert tuple(governor._proof._results) == results_before
    assert governor.isolated_samples == ()


def test_c26_persistence_pass_is_not_a_native_grant(monkeypatch):
    governor, calls, events = _c26_governor(
        monkeypatch, reads=5, balance=LightweightBalanceLoop()
    )
    _c26_read_evidence(governor, calls, events)
    for call_id, attempt_id in (("r2", "attempt-r2"), ("r3", "attempt-r3")):
        proof = _c26_proof(governor, calls, call_id, attempt_id, "attempt-r1")
        decision = _c26_pre(
            governor, calls, events, call_id, attempt_id, pre_proof=proof
        )
        assert decision.payload is not None
        governor.settle_unstarted(
            attempt_id=attempt_id,
            reason="host_denied",
            evidence_id=f"{attempt_id}:settle",
        )
        _ack_all(governor, decision.payload.delivery_id, attempt_id)

    proof = _c26_proof(governor, calls, "r4", "attempt-r4", "attempt-r1")
    passed = _c26_pre(
        governor, calls, events, "r4", "attempt-r4", pre_proof=proof
    )

    assert passed.allow_execution is True
    assert passed.action is InterventionAction.BLOCK_PRE
    assert passed.payload is None
    assert passed.audit.policy_action == "block_pre"
    assert passed.balance is not None
    assert passed.balance.decision is BalanceDecisionKind.ALLOW_ON_PERSISTENCE
    assert passed.balance.is_false_positive is None


def test_c26_no_balance_passthrough_keeps_no_counter(monkeypatch):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace(reads=4)
    policy = OnlinePolicyConfig(ablation_arm=AblationArm.NO_BALANCE)
    governor = _governor(
        _session(trace, policy),
        policy,
        balance=LightweightBalanceLoop(),
        scope=C26_SCOPE,
    )
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _c26_read_evidence(governor, calls, events)
    proof = _c26_proof(governor, calls, "r2", "attempt-r2", "attempt-r1")
    assert proof is not None

    decision = _c26_pre(
        governor, calls, events, "r2", "attempt-r2", pre_proof=proof
    )

    assert decision.allow_execution is False
    assert decision.action is InterventionAction.BLOCK_PRE
    assert decision.balance is not None
    assert (
        decision.balance.decision is BalanceDecisionKind.PASSTHROUGH_BLOCK
    )
    assert decision.payload is not None
    # The ablation arm never creates a counting window or a ticket.
    assert governor._balance._windows == {}
    assert governor._balance._tickets == {}

    final = _c26_pre(
        governor,
        calls,
        events,
        "r3",
        "attempt-r3",
        pre_proof=proof,
        is_final_deliverable=True,
    )
    assert final.allow_execution is True
    assert final.payload is None
    assert final.balance is not None
    assert (
        final.balance.decision
        is BalanceDecisionKind.ALLOW_BY_DELIVERABLE_GATE
    )


# -- T9-02: the audit line binds the real ablation arm and config digest ----


class _T9Provider:
    """A counting analysis provider double with a real model identity."""

    is_available = True

    def __init__(self) -> None:
        self._model = "deepseek-chat"
        self.transport = object()


class _T9F6:
    """A counting reply verifier double with a real model identity."""

    transport = object()
    model_id = "deepseek-flash"

    def __call__(self, candidate: object) -> dict[str, object]:
        return {"verdict": "YES", "reason": "ok"}


def _t9_runtime() -> SemanticRuntime:
    """The offline semantic bundle the real governor entry accepts."""

    return SemanticRuntime(
        _T9Provider(),
        _T9F6(),
        "deepseek-chat",
        "deepseek-flash",
        POLICY_REVISION,
        lambda: time.monotonic() + 60.0,
        lambda row: None,
        lambda: "attempt",
        True,
    )


def _t9_built_governor(
    arm: AblationArm,
    trace: TraceBundle,
    ledger: TrajectoryLedger,
    audit_path,
) -> OnlineGovernor:
    """Build a governor through the one production entry for *arm*."""

    return build_governor(
        scope=C26_SCOPE,
        arm=arm,
        context=offline_graph_context(trace),
        capabilities=HOST_CAPABILITIES,
        semantic=None if arm is AblationArm.VANILLA else _t9_runtime(),
        ledger=ledger,
        audit_path=audit_path,
    )


def _t9_audit_rows(path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _t9_run_arm(monkeypatch, tmp_path, arm: AblationArm):
    """Drive the same input through one arm and return its JSONL rows."""

    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace(reads=4)
    calls, events = _index(trace)
    audit_path = tmp_path / f"{arm.value}.jsonl"
    governor = _t9_built_governor(
        arm,
        trace,
        TrajectoryLedger(task_id="t9-02", harness="test", model_id="m"),
        audit_path,
    )
    governor.handle_lifecycle_event(events["prompt"])

    # One ordinary decision.
    first = _c26_pre(governor, calls, events, "r1", "attempt-r1")
    assert first.allow_execution is True

    # An isolated re-entry: the same attempt arrives with different content.
    isolated = governor.handle_pre_tool_call(
        turn_id="turn-1",
        attempt_id="attempt-r1",
        call=calls["r1"],
        event=events["r1-call"],
        tool_name="Read",
        tool_input={"file_path": "/repo/other.py"},
        cwd="/repo",
        is_final_deliverable=False,
        path_platform="posix",
    )
    assert isolated.audit.reason_code == "digest_conflict"

    # A real result, then the proposed second read of the same file.
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["r1-result"],
        call_succeeded=True,
        tool_name="Read",
        proof_facts=_c26_read_result_facts(calls["r1"]),
    )
    proof = _c26_proof(governor, calls, "r2", "attempt-r2", "attempt-r1")
    assert proof is not None
    _c26_pre(governor, calls, events, "r2", "attempt-r2", pre_proof=proof)

    # A receipt for a delivery this governor never issued is rejected, yet
    # its orphan audit row must still name the same bound configuration.
    assert (
        governor.ack(
            "missing-delivery", stage="written", evidence_id="t9:orphan"
        )
        is False
    )
    return governor, _t9_audit_rows(audit_path)


@pytest.mark.parametrize(
    "arm", [AblationArm.VANILLA, AblationArm.NO_INTENT]
)
def test_t9_each_arm_binds_its_own_arm_revision_and_digest(
    monkeypatch, tmp_path, arm
):
    governor, rows = _t9_run_arm(monkeypatch, tmp_path, arm)
    digest = governor._config_digest
    assert isinstance(digest, str) and digest

    assert rows
    # Every decision, isolated re-entry and orphan receipt row names exactly
    # this arm, its revision and the runtime digest.  No row may borrow the
    # other group's bucket.
    assert {row["ablation_arm"] for row in rows} == {arm.value}
    assert {row["policy_revision"] for row in rows} == {POLICY_REVISION}
    assert {row["config_digest"] for row in rows} == {digest}

    # The original audit fields are untouched and still sit beside the binding.
    assert all(row["session_id"] == "t" for row in rows)
    reasons = {row["reason_code"] for row in rows}
    assert "digest_conflict" in reasons
    assert "unknown_delivery" in reasons
    assert any(
        row["delivery_id"] is None
        and row["reason_code"] == "unknown_delivery"
        and row["receipt_stage"] == "written"
        for row in rows
    )

    if arm is AblationArm.NO_INTENT:
        # The real denial keeps its full decision facts.
        assert any(
            row["policy_action"] == "block_pre"
            and row["allow_execution"] is False
            and row["policy_subtype"] == "A.1"
            for row in rows
        )
    else:
        assert not any(
            row["policy_action"] == "block_pre" for row in rows
        )


def test_t9_two_arms_never_share_a_config_digest(monkeypatch, tmp_path):
    vanilla, vanilla_rows = _t9_run_arm(
        monkeypatch, tmp_path, AblationArm.VANILLA
    )
    no_intent, no_intent_rows = _t9_run_arm(
        monkeypatch, tmp_path, AblationArm.NO_INTENT
    )

    # The same input under two arms is two distinct buckets.
    assert vanilla._config_digest != no_intent._config_digest
    assert {row["ablation_arm"] for row in vanilla_rows} == {"vanilla"}
    assert {row["ablation_arm"] for row in no_intent_rows} == {"no_intent"}
    assert {row["config_digest"] for row in vanilla_rows} == {
        vanilla._config_digest
    }
    assert {row["config_digest"] for row in no_intent_rows} == {
        no_intent._config_digest
    }


def test_t9_direct_governor_binds_policy_but_invents_no_digest(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _single_read_trace()
    policy = OnlinePolicyConfig(
        ablation_arm=AblationArm.NO_BLOCK, policy_revision="rev-t9"
    )
    audit_path = tmp_path / "direct.jsonl"
    governor = _governor(
        _session(trace, policy),
        policy,
        audit_jsonl_path=audit_path,
        scope=C26_SCOPE,
    )
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    decision = _pre(governor, calls, events, "r1", "attempt-r1")
    assert decision.allow_execution is True
    assert decision.audit.config_digest is None

    rows = _t9_audit_rows(audit_path)
    assert rows
    # A direct governor still knows its own fixed policy.
    assert {row["ablation_arm"] for row in rows} == {"no_block"}
    assert {row["policy_revision"] for row in rows} == {"rev-t9"}
    # But it has no runtime digest, so it must not guess one.
    assert {row["config_digest"] for row in rows} == {None}


def test_t9_native_receipt_roundtrips_identity_and_reads_legacy_rows():
    audit = GovernanceAuditRecord(
        delivery_id="d1",
        session_id="s",
        turn_id="turn-1",
        call_id="c1",
        stage="pre",
        detected=True,
        policy_subtype="A.1",
        raw_subtype="A.1",
        policy_action="block_pre",
        balance_decision=None,
        allow_execution=False,
        decided_at=1.0,
        ablation_arm="full",
        policy_revision="rev-t9",
        config_digest="digest-t9",
    )
    decision = GovernanceDecision(
        allow_execution=False,
        action=InterventionAction.BLOCK_PRE,
        hit=None,
        balance=None,
        payload=None,
        audit=audit,
    )

    body = _decision_body(decision)
    restored = _decision_from_body(body)
    assert restored.audit.ablation_arm == "full"
    assert restored.audit.policy_revision == "rev-t9"
    assert restored.audit.config_digest == "digest-t9"
    assert restored.audit.delivery_id == "d1"
    assert restored.audit.policy_subtype == "A.1"
    assert restored.allow_execution is False

    # A receipt written before the fields existed still deserialises.
    legacy = dict(body)
    legacy_audit = dict(body["audit"])
    for key in ("ablation_arm", "policy_revision", "config_digest"):
        legacy_audit.pop(key)
    legacy["audit"] = legacy_audit
    old = _decision_from_body(legacy)
    assert old.audit.ablation_arm is None
    assert old.audit.policy_revision is None
    assert old.audit.config_digest is None
    assert old.audit.delivery_id == "d1"
    assert old.allow_execution is False


def test_t9_native_isolated_reentry_uses_the_governor_identity(
    monkeypatch, tmp_path
):
    trace = _repeat_read_trace(reads=4)
    audit_path = tmp_path / "isolated.jsonl"
    ledger = TrajectoryLedger(
        task_id="t9-02", harness="test", model_id="m"
    )
    governor = _t9_built_governor(
        AblationArm.NO_INTENT, trace, ledger, audit_path
    )
    binding = Binding(
        scope=C26_SCOPE,
        version="2.1.335.0",
        arm=AblationArm.NO_INTENT,
        revision=POLICY_REVISION,
        ledger=ledger,
        audit_path=audit_path,
        semantic=_t9_runtime(),
        capabilities=HOST_CAPABILITIES,
        path_platform="posix",
    )
    session = NativeSession(
        binding=binding,
        governor=governor,
        arm=AblationArm.NO_INTENT,
    )

    isolated = session._isolated_decision(
        turn="turn-1",
        attempt="attempt-r1",
        call_id="r1",
        reason="attempt_mismatch",
    )
    # The engine-side isolated row uses the same bound identity as the
    # governor, never a value supplied by the model or external facts.
    assert isolated.audit.ablation_arm == "no_intent"
    assert isolated.audit.policy_revision == POLICY_REVISION
    assert isolated.audit.config_digest == governor._config_digest

    restored = _decision_from_body(_decision_body(isolated))
    assert restored.audit.ablation_arm == "no_intent"
    assert restored.audit.policy_revision == POLICY_REVISION
    assert restored.audit.config_digest == governor._config_digest


# -- T4-03: trust the exact prior attempt the detector itself named ----------


def _t403_governor(monkeypatch, *, policy=None):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace(reads=4)
    policy = policy if policy is not None else OnlinePolicyConfig()
    governor = _governor(
        _session(trace, policy),
        policy,
        balance=LightweightBalanceLoop(),
        scope=C26_SCOPE,
    )
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    return governor, calls, events


def _t403_record_first_read(governor, calls, events, attempt_id: str = "attempt-r1"):
    first = _c26_pre(governor, calls, events, "r1", attempt_id)
    assert first.allow_execution is True
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["r1-result"],
        call_succeeded=True,
        tool_name="Read",
        proof_facts=_c26_read_result_facts(calls["r1"]),
    )


def _t403_pre(
    governor,
    calls,
    events,
    call_id: str,
    attempt_id: str,
    *,
    resolver=None,
    pre_proof=None,
    is_final_deliverable: bool | None = False,
):
    return governor.handle_pre_tool_call(
        turn_id="turn-1",
        attempt_id=attempt_id,
        call=calls[call_id],
        event=events[f"{call_id}-call"],
        tool_name="Read",
        tool_input=dict(READ_INPUT),
        cwd="/repo",
        is_final_deliverable=is_final_deliverable,
        pre_proof=pre_proof,
        pre_proof_resolver=resolver,
        path_platform="posix",
    )


def test_t4_03_resolves_the_exact_rule1_producer_and_strongly_blocks(monkeypatch):
    governor, calls, events = _t403_governor(monkeypatch)
    # The producer attempt carries its own colon; the detector writes the
    # ref as ``<trace_id>:<attempt>`` so only the trace prefix may be stripped.
    _t403_record_first_read(governor, calls, events, "exec:r1")
    seen: list[str] = []

    def resolver(producer: str):
        seen.append(producer)
        return _c26_proof(governor, calls, "r2", "exec:r2", producer)

    decision = _t403_pre(
        governor, calls, events, "r2", "exec:r2", resolver=resolver
    )

    assert seen == ["exec:r1"]
    assert decision.hit is not None
    assert decision.hit.decided_by == "rule1"
    assert decision.action is InterventionAction.BLOCK_PRE
    assert decision.allow_execution is False
    assert decision.balance is not None
    assert decision.balance.decision is BalanceDecisionKind.BLOCK_FIRST
    assert decision.payload is not None


def test_t4_03_a_repeat_reuses_the_decision_and_resolves_once(monkeypatch):
    governor, calls, events = _t403_governor(monkeypatch)
    _t403_record_first_read(governor, calls, events)
    resolved: list[str] = []
    predicted: list[str] = []
    original = governor._session.predict_pre_tool

    def counting_predict(call, event):
        predicted.append(call.call_id)
        return original(call, event)

    monkeypatch.setattr(
        governor._session, "predict_pre_tool", counting_predict
    )

    def resolver(producer: str):
        resolved.append(producer)
        return _c26_proof(governor, calls, "r2", "attempt-r2", producer)

    first = _t403_pre(
        governor, calls, events, "r2", "attempt-r2", resolver=resolver
    )
    second = _t403_pre(
        governor, calls, events, "r2", "attempt-r2", resolver=resolver
    )

    assert second is first
    assert resolved == ["attempt-r1"]
    assert predicted == ["attempt-r2"]


def test_t4_03_a_missing_resolved_proof_observes_instead_of_blocking(monkeypatch):
    governor, calls, events = _t403_governor(monkeypatch)
    _t403_record_first_read(governor, calls, events)
    seen: list[str] = []

    def resolver(producer: str):
        seen.append(producer)
        return None

    decision = _t403_pre(
        governor, calls, events, "r2", "attempt-r2", resolver=resolver
    )

    assert seen == ["attempt-r1"]
    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.allow_execution is True
    assert decision.payload is None
    assert decision.balance is None
    assert decision.audit.reason_code is not None
    assert "proof_missing" in decision.audit.reason_code
    assert governor.effective_blocks == frozenset()


def test_t4_03_a_proof_for_another_producer_is_not_used(monkeypatch):
    governor, calls, events = _t403_governor(monkeypatch)
    _t403_record_first_read(governor, calls, events)
    seen: list[str] = []

    def resolver(producer: str):
        seen.append(producer)
        proof = _c26_proof(governor, calls, "r2", "attempt-r2", producer)
        assert proof is not None
        # Right species, wrong producer: the resolver may not re-point it.
        return replace(proof, producer="attempt-not-requested")

    decision = _t403_pre(
        governor, calls, events, "r2", "attempt-r2", resolver=resolver
    )

    assert seen == ["attempt-r1"]
    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.allow_execution is True
    assert decision.audit.reason_code is not None
    assert "proof_missing" in decision.audit.reason_code
    assert governor.effective_blocks == frozenset()


def test_t4_03_a_failed_evidence_read_degrades(monkeypatch):
    governor, calls, events = _t403_governor(monkeypatch)
    _t403_record_first_read(governor, calls, events)

    def resolver(producer: str):
        raise RuntimeError("evidence store unavailable")

    decision = _t403_pre(
        governor, calls, events, "r2", "attempt-r2", resolver=resolver
    )

    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.allow_execution is True
    assert decision.audit.reason_code is not None
    assert "proof_missing" in decision.audit.reason_code
    assert governor.effective_blocks == frozenset()


def test_t4_03_an_unknown_final_status_skips_the_resolver(monkeypatch):
    governor, calls, events = _t403_governor(monkeypatch)
    _t403_record_first_read(governor, calls, events)
    seen: list[str] = []

    def resolver(producer: str):
        seen.append(producer)
        return _c26_proof(governor, calls, "r2", "attempt-r2", producer)

    decision = _t403_pre(
        governor,
        calls,
        events,
        "r2",
        "attempt-r2",
        resolver=resolver,
        is_final_deliverable=None,
    )

    assert seen == []
    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.allow_execution is True


def test_t4_03_a_prebuilt_proof_does_not_call_the_resolver(monkeypatch):
    governor, calls, events = _t403_governor(monkeypatch)
    _t403_record_first_read(governor, calls, events)
    proof = _c26_proof(governor, calls, "r2", "attempt-r2", "attempt-r1")
    assert proof is not None
    seen: list[str] = []

    def resolver(producer: str):
        seen.append(producer)
        return None

    decision = _t403_pre(
        governor,
        calls,
        events,
        "r2",
        "attempt-r2",
        resolver=resolver,
        pre_proof=proof,
    )

    assert seen == []
    assert decision.action is InterventionAction.BLOCK_PRE
    assert decision.allow_execution is False


def test_t4_03_a_non_rule1_hit_does_not_call_the_resolver(monkeypatch):
    governor, calls, events = _t403_governor(monkeypatch)
    _t403_record_first_read(governor, calls, events)
    original = governor._session.predict_pre_tool

    def structural_predict(call, event):
        step = original(call, event)
        assert step.hit is not None
        return replace(step, hit=replace(step.hit, decided_by="structural"))

    monkeypatch.setattr(
        governor._session, "predict_pre_tool", structural_predict
    )
    seen: list[str] = []

    def resolver(producer: str):
        seen.append(producer)
        return _c26_proof(governor, calls, "r2", "attempt-r2", producer)

    decision = _t403_pre(
        governor, calls, events, "r2", "attempt-r2", resolver=resolver
    )

    assert seen == []
    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.allow_execution is True


def test_t4_03_a_non_blocking_policy_does_not_call_the_resolver(monkeypatch):
    policy = OnlinePolicyConfig(
        ablation_arm=AblationArm.NO_BLOCK,
        no_block_fallback=InterventionAction.OBSERVE_ONLY,
    )
    governor, calls, events = _t403_governor(monkeypatch, policy=policy)
    _t403_record_first_read(governor, calls, events)
    seen: list[str] = []

    def resolver(producer: str):
        seen.append(producer)
        return _c26_proof(governor, calls, "r2", "attempt-r2", producer)

    decision = _t403_pre(
        governor, calls, events, "r2", "attempt-r2", resolver=resolver
    )

    assert seen == []
    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.allow_execution is True


def test_t4_03_only_one_trace_qualified_ref_may_name_the_producer(monkeypatch):
    governor, calls, events = _t403_governor(monkeypatch)
    _t403_record_first_read(governor, calls, events)
    original = governor._session.predict_pre_tool
    refs = {"value": (f"{TID}:attempt-r1", f"{TID}:attempt-other")}

    def ambiguous_predict(call, event):
        step = original(call, event)
        return replace(
            step,
            prediction=replace(step.prediction, evidence_refs=refs["value"]),
        )

    monkeypatch.setattr(
        governor._session, "predict_pre_tool", ambiguous_predict
    )
    seen: list[str] = []

    def resolver(producer: str):
        seen.append(producer)
        return _c26_proof(governor, calls, "r2", "attempt-r2", producer)

    ambiguous = _t403_pre(
        governor, calls, events, "r2", "attempt-r2", resolver=resolver
    )
    assert seen == []
    assert ambiguous.allow_execution is True
    assert ambiguous.action is InterventionAction.OBSERVE_ONLY

    # A ref without this trace's prefix is foreign evidence, never a fallback.
    refs["value"] = ("foreign:attempt-r1",)
    foreign = _t403_pre(
        governor, calls, events, "r3", "attempt-r3", resolver=resolver
    )
    assert seen == []
    assert foreign.allow_execution is True
    assert foreign.action is InterventionAction.OBSERVE_ONLY

    # One trace-qualified ref beside a foreign one is still ambiguous: a
    # single matching entry must never be mined out of a longer ref list.
    refs["value"] = (f"{TID}:attempt-r1", "foreign:attempt-other")
    mixed = _t403_pre(
        governor, calls, events, "r4", "attempt-r4", resolver=resolver
    )
    assert mixed.hit is not None
    assert mixed.hit.decided_by == "rule1"
    assert seen == []
    assert mixed.allow_execution is True
    assert mixed.action is InterventionAction.OBSERVE_ONLY


def test_t4_03_the_current_or_unrecorded_attempt_is_not_a_producer(monkeypatch):
    governor, calls, events = _t403_governor(monkeypatch)
    _t403_record_first_read(governor, calls, events)
    original = governor._session.predict_pre_tool
    refs = {"value": (f"{TID}:attempt-r2",)}

    def current_predict(call, event):
        step = original(call, event)
        return replace(
            step,
            prediction=replace(step.prediction, evidence_refs=refs["value"]),
        )

    monkeypatch.setattr(
        governor._session, "predict_pre_tool", current_predict
    )
    seen: list[str] = []

    def resolver(producer: str):
        seen.append(producer)
        return _c26_proof(governor, calls, "r2", "attempt-r2", producer)

    current = _t403_pre(
        governor, calls, events, "r2", "attempt-r2", resolver=resolver
    )
    assert seen == []
    assert current.allow_execution is True

    refs["value"] = (f"{TID}:attempt-never-recorded",)
    unrecorded = _t403_pre(
        governor, calls, events, "r3", "attempt-r3", resolver=resolver
    )
    assert seen == []
    assert unrecorded.allow_execution is True


def _shared_actor_governor(
    monkeypatch,
    *,
    ledger: TrajectoryLedger,
    actor: str,
    audit_path,
):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace(reads=4)
    policy = OnlinePolicyConfig()
    governor = _governor(
        _session(trace, policy),
        policy,
        balance=LightweightBalanceLoop(),
        ledger=ledger,
        audit_jsonl_path=audit_path,
        scope=("claude_code", "run-shared", TID, actor, 0),
    )
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    first = _c26_pre(governor, calls, events, "r1", "attempt-r1")
    assert first.allow_execution is True
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["r1-result"],
        call_succeeded=True,
        tool_name="Read",
        proof_facts=_c26_read_result_facts(calls["r1"], actor=actor),
    )
    return governor, calls, events


def test_shared_ledger_interleaved_actors_do_not_clobber_each_other(
    monkeypatch, tmp_path
):
    ledger = TrajectoryLedger(task_id="t", harness="claude_code", model_id="m")
    gov_a, calls_a, events_a = _shared_actor_governor(
        monkeypatch, ledger=ledger, actor="actor-A", audit_path=tmp_path / "a.jsonl"
    )
    gov_b, calls_b, events_b = _shared_actor_governor(
        monkeypatch, ledger=ledger, actor="actor-B", audit_path=tmp_path / "b.jsonl"
    )

    dec_a = _c26_pre(
        gov_a,
        calls_a,
        events_a,
        "r2",
        "attempt-r2",
        pre_proof=_c26_proof(gov_a, calls_a, "r2", "attempt-r2", "attempt-r1"),
    )
    assert dec_a.payload is not None
    _settle_denial(gov_a, "attempt-r2", "r2")
    _ack_all(gov_a, dec_a.payload.delivery_id, "r2")
    assert len(ledger.behavior_events) == 1

    dec_b = _c26_pre(
        gov_b,
        calls_b,
        events_b,
        "r2",
        "attempt-r2",
        pre_proof=_c26_proof(gov_b, calls_b, "r2", "attempt-r2", "attempt-r1"),
    )
    assert dec_b.payload is not None
    _settle_denial(gov_b, "attempt-r2", "r2")
    _ack_all(gov_b, dec_b.payload.delivery_id, "r2")
    assert len(ledger.behavior_events) == 2
    assert {e.scope_key for e in ledger.behavior_events} == {
        ("claude_code", "run-shared", TID, "actor-A", 0),
        ("claude_code", "run-shared", TID, "actor-B", 0),
    }


def test_shared_ledger_actor_b_reversal_preserves_actor_a_event(
    monkeypatch, tmp_path
):
    ledger = TrajectoryLedger(task_id="t", harness="claude_code", model_id="m")
    gov_a, calls_a, events_a = _shared_actor_governor(
        monkeypatch, ledger=ledger, actor="actor-A", audit_path=tmp_path / "a.jsonl"
    )
    gov_b, calls_b, events_b = _shared_actor_governor(
        monkeypatch, ledger=ledger, actor="actor-B", audit_path=tmp_path / "b.jsonl"
    )

    dec_a = _c26_pre(
        gov_a,
        calls_a,
        events_a,
        "r2",
        "attempt-r2",
        pre_proof=_c26_proof(gov_a, calls_a, "r2", "attempt-r2", "attempt-r1"),
    )
    assert dec_a.payload is not None
    _settle_denial(gov_a, "attempt-r2", "r2")
    _ack_all(gov_a, dec_a.payload.delivery_id, "r2")

    dec_b = _c26_pre(
        gov_b,
        calls_b,
        events_b,
        "r2",
        "attempt-r2",
        pre_proof=_c26_proof(gov_b, calls_b, "r2", "attempt-r2", "attempt-r1"),
    )
    assert dec_b.payload is not None
    _settle_denial(gov_b, "attempt-r2", "r2")
    _ack_all(gov_b, dec_b.payload.delivery_id, "r2")
    assert len(ledger.behavior_events) == 2

    # Actor-B execution contradicts its denial; actor-A must remain intact.
    assert gov_b.observe_start(attempt_id="attempt-r2", evidence_id="b-start") is True
    assert len(ledger.behavior_events) == 1
    assert ledger.behavior_events[0].delivery_id == dec_a.payload.delivery_id
    assert ledger.behavior_events[0].scope_key == (
        "claude_code",
        "run-shared",
        TID,
        "actor-A",
        0,
    )


def test_shared_ledger_monotonic_revision_and_deepcopy_safety():
    from copy import deepcopy
    from src.engine.modeling.metrics.rq4_accounting import BehaviorEventRecord

    ledger = TrajectoryLedger(task_id="t", harness="claude_code", model_id="m")
    unkeyed = BehaviorEventRecord(
        subtype="F.4", unit_kind="tool_call", stage="post", delivered=True, enforced=False
    )
    ledger.behavior_events.append(unkeyed)

    scope_a = ("claude_code", "run", "sess", "actor|1", 0)
    scope_b = ("claude_code", "run", "sess", "actor|2", 0)
    rec_a = BehaviorEventRecord(
        subtype="A.1", unit_kind="tool_call", stage="pre", delivered=True, enforced=True,
        delivery_id="d1", scope_key=scope_a, revision=1,
    )
    rec_b = BehaviorEventRecord(
        subtype="A.1", unit_kind="tool_call", stage="pre", delivered=True, enforced=True,
        delivery_id="d1", scope_key=scope_b, revision=1,
    )
    ledger.upsert_behavior_event(scope_a, "d1", rec_a, revision=1)
    ledger.upsert_behavior_event(scope_b, "d1", rec_b, revision=1)
    assert len(ledger.behavior_events) == 3

    # Removing with revision=2 blocks stale revision=1 resurrection.
    assert ledger.remove_behavior_event(scope_b, "d1", revision=2) is True
    assert ledger.upsert_behavior_event(scope_b, "d1", rec_b, revision=1) is False
    assert len(ledger.behavior_events) == 2
    assert ledger.behavior_events[0] == unkeyed
    assert ledger.behavior_events[1].scope_key == scope_a

    cloned = deepcopy(ledger)
    assert cloned.behavior_events == ledger.behavior_events
    assert cloned.summarize().subtype_counts == {"F.4": 1, "A.1": 1}


def test_r1_block_delivers_trusted_short_reference_in_body(monkeypatch):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace(reads=2)
    policy = OnlinePolicyConfig()
    governor = _governor(
        _session(trace, policy),
        policy,
        balance=LightweightBalanceLoop(),
        scope=C26_SCOPE,
    )
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _c26_pre(governor, calls, events, "r1", "attempt-r1")
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["r1-result"],
        call_succeeded=True,
        tool_name="Read",
        proof_facts=_c26_read_result_facts(calls["r1"], ref="ref_read_1"),
    )
    proof = _c26_proof(governor, calls, "r2", "attempt-r2", "attempt-r1")
    assert proof is not None
    decision = _c26_pre(
        governor, calls, events, "r2", "attempt-r2", pre_proof=proof
    )

    assert decision.action is InterventionAction.BLOCK_PRE
    assert decision.allow_execution is False
    assert decision.payload is not None
    assert "ref_read_1" in decision.payload.message


@pytest.mark.parametrize("arm", [AblationArm.FULL, AblationArm.NO_BALANCE])
def test_r1_block_fails_closed_when_reference_violates_c48_format(
    monkeypatch, arm
):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace(reads=2)
    policy = OnlinePolicyConfig(ablation_arm=arm)
    governor = _governor(
        _session(trace, policy),
        policy,
        balance=LightweightBalanceLoop(),
        scope=C26_SCOPE,
    )
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _c26_pre(governor, calls, events, "r1", "attempt-r1")
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["r1-result"],
        call_succeeded=True,
        tool_name="Read",
        proof_facts=_c26_read_result_facts(
            calls["r1"], ref="http://bad/ref:with/slashes"
        ),
    )
    proof = _c26_proof(governor, calls, "r2", "attempt-r2", "attempt-r1")
    assert proof is not None
    decision = _c26_pre(
        governor, calls, events, "r2", "attempt-r2", pre_proof=proof
    )

    assert decision.allow_execution is True
    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.payload is None
    assert decision.audit.reason_code == "block_pre:r1_gate:untrusted_reference"


def test_no_balance_still_enforces_r1_safety_floor(monkeypatch):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace(reads=2)
    policy = OnlinePolicyConfig(ablation_arm=AblationArm.NO_BALANCE)
    governor = _governor(
        _session(trace, policy),
        policy,
        balance=LightweightBalanceLoop(),
        scope=C26_SCOPE,
    )
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _c26_read_evidence(governor, calls, events)
    proof = governor.build_pre_proof(
        attempt_id="attempt-r2",
        call=calls["r2"],
        facts=_c26_read_prep_facts(
            "attempt-r1", flags=_c26_good_flags(visible=None)
        ),
    )
    assert proof is not None
    decision = _c26_pre(
        governor, calls, events, "r2", "attempt-r2", pre_proof=proof
    )

    assert decision.allow_execution is True
    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.payload is None
    assert "r1_gate:replacement_unknown" in decision.audit.reason_code


def test_semantic_block_requires_structural_match_degrades_intent_block_pre_to_reminder(
    monkeypatch,
):
    """HF-03D: intent-drift BLOCK_PRE without structural match degrades to reminder + reason."""

    from src.engine.detection.redundancy.online_engine import PreToolStepResult
    from src.engine.detection.redundancy.online_policy import (
        PROVISIONAL_DEFAULT_ACTIONS,
        BehaviorMajorClass,
        NormalizedSubtype,
    )
    from src.engine.detection.redundancy.provider_runtime import DetectorPrediction

    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace(reads=2)
    actions = dict(PROVISIONAL_DEFAULT_ACTIONS)
    actions["E.2"] = InterventionAction.BLOCK_PRE
    policy = OnlinePolicyConfig(
        ablation_arm=AblationArm.FULL,
        subtype_actions=actions,
        semantic_block_requires_structural_match=True,
    )
    session = _session(trace, policy)
    governor = _governor(
        session,
        policy,
        balance=LightweightBalanceLoop(),
        scope=C26_SCOPE,
    )
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])

    e2_hit = DetectionHit(
        unit_id="attempt-r1",
        node_id="prompt:t:prompt",
        call_id="attempt-r1",
        subtype=NormalizedSubtype(
            policy_subtype="E.2",
            raw_subtype="E.2",
            major_class=BehaviorMajorClass.INTENT_DRIFT,
        ),
        kind="intent_violation:v1",
        category="intent_violation",
        decided_by="llm",
        rationale="violates user constraint",
        stage="pre",
    )
    monkeypatch.setattr(
        session,
        "predict_pre_tool",
        lambda call, event: PreToolStepResult(
            call_id=call.call_id,
            prediction=DetectorPrediction(
                call_id=call.call_id,
                verdict="REDUNDANT",
                decided_by="llm",
                predicted=True,
                category="intent_violation",
                detector_type="full",
                rationale="violates user constraint",
                evidence_refs=(),
            ),
            hit=e2_hit,
            latency_ms=1.0,
        ),
    )

    decision = _c26_pre(governor, calls, events, "r1", "attempt-r1")

    assert decision.allow_execution is True
    assert decision.action is InterventionAction.REMIND_POST
    assert decision.payload is not None
    assert decision.payload.action is InterventionAction.REMIND_POST
    assert decision.audit.reason_code is not None
    assert decision.audit.reason_code.startswith(
        "semantic_block_missing_structural_match:"
    )


def test_governor_forwards_e2_explicit_constraint_exemption_to_balance(
    monkeypatch,
):
    """HF-03D: governor passes explicit_constraint_violation=True for E.2 to balance loop."""

    from src.engine.detection.redundancy.online_policy import (
        BehaviorMajorClass,
        NormalizedSubtype,
    )

    trace = _repeat_read_trace(reads=2)
    policy = OnlinePolicyConfig(ablation_arm=AblationArm.FULL)
    balance = LightweightBalanceLoop()
    governor = _governor(
        _session(trace, policy),
        policy,
        balance=balance,
        scope=C26_SCOPE,
    )
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _c26_read_evidence(governor, calls, events)
    proof = _c26_proof(governor, calls, "r2", "attempt-r2", "attempt-r1")
    assert proof is not None

    seen_kwargs: list[bool] = []
    orig_eval = balance.evaluate_pre_block

    def spy_eval(*args, **kwargs):
        seen_kwargs.append(bool(kwargs.get("explicit_constraint_violation", False)))
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(balance, "evaluate_pre_block", spy_eval)
    e2_hit = DetectionHit(
        unit_id="attempt-r2",
        node_id="tool-execution:t:attempt-r2",
        call_id="attempt-r2",
        subtype=NormalizedSubtype(
            policy_subtype="E.2",
            raw_subtype="E.2",
            major_class=BehaviorMajorClass.INTENT_DRIFT,
        ),
        kind="intent_violation:v1",
        category="intent_violation",
        decided_by="structural",
        rationale="matched E.2 constraint",
        stage="pre",
    )
    from dataclasses import replace

    bound_call = replace(
        calls["r2"], call_id="attempt-r2", original_call_id="r2"
    )
    bound_event = replace(
        events["r2-call"], call_id="attempt-r2", original_call_id="r2"
    )
    governor._register_pre_attempt(
        turn_id="turn-1",
        attempt_id="attempt-r2",
        original_call_id=calls["r2"].call_id,
        tool_name="Read",
        tool_input=calls["r2"].arguments,
        cwd="/repo",
        path_platform="posix",
        digest="d-e2",
        canonical_digest=proof.request_digest,
    )
    governor._handle_pre_block(
        turn_id="turn-1",
        attempt_id="attempt-r2",
        call=bound_call,
        event=bound_event,
        hit=e2_hit,
        action=InterventionAction.BLOCK_PRE,
        tool_name="Read",
        tool_input=calls["r2"].arguments,
        cwd="/repo",
        is_final_deliverable=False,
        pre_proof=proof,
        path_platform="posix",
    )

    assert seen_kwargs == [True]


def test_semantic_structural_match_requires_both_target_and_operation_when_both_specified(
    monkeypatch,
):
    """HF-03D-FIX: when targets and operations are both present, both must match."""

    from types import SimpleNamespace
    from src.engine.detection.redundancy.online_engine import PreToolStepResult
    from src.engine.detection.redundancy.online_policy import (
        PROVISIONAL_DEFAULT_ACTIONS,
        BehaviorMajorClass,
        NormalizedSubtype,
    )

    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace(reads=2)
    actions = dict(PROVISIONAL_DEFAULT_ACTIONS)
    actions["E.2"] = InterventionAction.BLOCK_PRE
    policy = OnlinePolicyConfig(
        ablation_arm=AblationArm.FULL,
        subtype_actions=actions,
        semantic_block_requires_structural_match=True,
    )
    session = _session(trace, policy)
    governor = _governor(
        session,
        policy,
        balance=LightweightBalanceLoop(),
        scope=C26_SCOPE,
    )
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])

    e2_hit = DetectionHit(
        unit_id="attempt-r1",
        node_id="prompt:t:prompt",
        call_id="attempt-r1",
        subtype=NormalizedSubtype(
            policy_subtype="E.2",
            raw_subtype="E.2",
            major_class=BehaviorMajorClass.INTENT_DRIFT,
        ),
        kind="intent_violation:v1",
        category="intent_violation",
        decided_by="llm",
        rationale="do not touch README",
        stage="pre",
    )
    mismatch_pred = SimpleNamespace(
        evidence_refs=("prompt",),
        structural_match={
            "targets": ["/repo/README.md"],
            "operations": ["file_read"],
        },
    )
    monkeypatch.setattr(
        session,
        "predict_pre_tool",
        lambda call, event: PreToolStepResult(
            call_id=call.call_id,
            prediction=mismatch_pred,
            hit=e2_hit,
            latency_ms=1.0,
        ),
    )

    decision = _c26_pre(governor, calls, events, "r1", "attempt-r1")
    assert decision.allow_execution is True
    assert decision.action is InterventionAction.REMIND_POST
    assert decision.audit.reason_code == (
        "semantic_block_missing_structural_match:target_operation_mismatch"
    )

    exact_step = PreToolStepResult(
        call_id="r1",
        prediction=SimpleNamespace(
            evidence_refs=("prompt",),
            structural_match={
                "targets": ["/repo/a.py"],
                "operations": ["file_read"],
            },
        ),
        hit=e2_hit,
        latency_ms=1.0,
    )
    assert (
        governor._semantic_structural_match_problem(
            step=exact_step,
            tool_name="Read",
            tool_input=calls["r1"].arguments,
            cwd="/repo",
            path_platform="posix",
        )
        is None
    )


def test_e2_independent_explicit_constraint_proof_blocks_writes_and_never_auto_releases(
    monkeypatch,
):
    """P0-05/P0-06: real handle_pre_tool_call blocks E.2 forbidden writes without R1 history,
    never auto-releases on FIRST_GENUINE_RETRY, and spares read-only shell commands."""

    from src.engine.detection.redundancy.online_engine import PreToolStepResult
    from src.engine.detection.redundancy.online_policy import (
        BehaviorMajorClass,
        NormalizedSubtype,
        RetryReleaseRule,
        STAGE2_DEFAULT_ACTIONS,
    )
    from src.engine.detection.redundancy.provider_runtime import DetectorPrediction

    write_args = {"file_path": "/repo/app.py", "content": "x = 1\n"}
    ro_bash_args = {"command": "git status && cat /repo/app.py"}
    mut_bash_args = {"command": "echo hacked > /repo/app.py"}

    calls = {
        "w1": _call("w1", "Write", write_args, message_index=1),
        "w2": _call("w2", "Write", write_args, message_index=2),
        "b_ro": _call("b_ro", "Bash", ro_bash_args, message_index=3),
        "b_mut": _call("b_mut", "Bash", mut_bash_args, message_index=4),
    }
    events = {
        "prompt": _event(
            "prompt",
            0,
            "message",
            role="user",
            origin="human",
            content="Read-only review: do not modify or write any files in this repo.",
        ),
        "w1-call": _event(
            "w1-call", 1, "tool_call", call_id="w1", tool_name_raw="Write",
            arguments=write_args, argument_status="valid",
            source_ref={"model_decision_id": "dec-1"},
            batch_id="batch-1",
        ),
        "w2-call": _event(
            "w2-call", 2, "tool_call", call_id="w2", tool_name_raw="Write",
            arguments=write_args, argument_status="valid",
            source_ref={"model_decision_id": "dec-2"},
            batch_id="batch-2",
        ),
        "b_ro-call": _event(
            "b_ro-call", 3, "tool_call", call_id="b_ro", tool_name_raw="Bash",
            arguments=ro_bash_args, argument_status="valid",
            source_ref={"model_decision_id": "dec-3"},
            batch_id="batch-3",
        ),
        "b_mut-call": _event(
            "b_mut-call", 4, "tool_call", call_id="b_mut", tool_name_raw="Bash",
            arguments=mut_bash_args, argument_status="valid",
            source_ref={"model_decision_id": "dec-4"},
            batch_id="batch-4",
        ),
    }
    trace = _trace(tuple(calls.values()), tuple(events.values()))
    policy = OnlinePolicyConfig(
        ablation_arm=AblationArm.FULL,
        subtype_actions=STAGE2_DEFAULT_ACTIONS,
        retry_release_rule=RetryReleaseRule.FIRST_GENUINE_RETRY,
        balance_persistence_limit=2,
        semantic_block_requires_structural_match=True,
    )
    session = _session(trace, policy)
    governor = _governor(
        session,
        policy,
        balance=LightweightBalanceLoop(),
        scope=C26_SCOPE,
    )
    governor.handle_lifecycle_event(events["prompt"])

    def _fake_e2_predict(call, event):
        hit = DetectionHit(
            unit_id=call.call_id,
            node_id=f"tool-execution:{TID}:{call.call_id}",
            call_id=call.call_id,
            subtype=NormalizedSubtype(
                policy_subtype="E.2",
                raw_subtype="E.2",
                major_class=BehaviorMajorClass.INTENT_DRIFT,
            ),
            kind="intent_violation:v1",
            category="intent_violation",
            decided_by="llm",
            rationale="violates read-only user constraint",
            stage="pre",
        )
        return PreToolStepResult(
            call_id=call.call_id,
            prediction=DetectorPrediction(
                call_id=call.call_id,
                verdict="REDUNDANT",
                decided_by="llm",
                predicted=True,
                category="intent_violation",
                detector_type="llm",
                rationale="violates read-only user constraint",
                evidence_refs=(f"tool-execution:{TID}:{call.call_id}",),
                kind="intent_violation:v1",
            ),
            hit=hit,
            latency_ms=1.0,
        )

    monkeypatch.setattr(session, "predict_pre_tool", _fake_e2_predict)

    # 1. File write under read-only prohibition -> BLOCK_PRE directly (NO R1 history needed!).
    d1 = governor.handle_pre_tool_call(
        turn_id="msg-1",
        attempt_id="attempt-w1",
        call=calls["w1"],
        event=events["w1-call"],
        tool_name="Write",
        tool_input=write_args,
        cwd="/repo",
        path_platform="posix",
    )
    assert d1.allow_execution is False
    assert d1.action is InterventionAction.BLOCK_PRE
    assert d1.payload is not None
    assert "E.2" not in d1.payload.message
    assert "policy block" in d1.payload.message.casefold()
    assert d1.audit.reason_code == "block_pre:explicit_user_constraint"

    # Settle denial + deliver all 3 receipts so persistence counter advances to 1.
    assert governor.settle_unstarted(
        attempt_id="attempt-w1", reason="host_denied", evidence_id="ev-w1-unstarted"
    )
    _ack_all(governor, d1.payload.delivery_id, "w1")

    # 2. Genuine retry on a new model decision & new batch MUST STILL BE BLOCKED!
    d2 = governor.handle_pre_tool_call(
        turn_id="msg-2",
        attempt_id="attempt-w2",
        call=calls["w2"],
        event=events["w2-call"],
        tool_name="Write",
        tool_input=write_args,
        cwd="/repo",
        path_platform="posix",
    )
    assert d2.allow_execution is False
    assert d2.action is InterventionAction.BLOCK_PRE
    assert d2.balance is not None
    assert d2.balance.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    assert d2.payload is not None
    assert "E.2" not in d2.payload.message

    # 3. Read-only shell command MUST NOT be blocked by E.2 BLOCK_PRE (safe degrade).
    d_ro = governor.handle_pre_tool_call(
        turn_id="msg-3",
        attempt_id="attempt-b-ro",
        call=calls["b_ro"],
        event=events["b_ro-call"],
        tool_name="Bash",
        tool_input=ro_bash_args,
        cwd="/repo",
        path_platform="posix",
    )
    assert d_ro.allow_execution is True
    assert d_ro.action is InterventionAction.REMIND_POST
    assert "readonly_command_exempt" in (d_ro.audit.reason_code or "")

    # 4. Mutating shell command (redirect write) IS blocked by E.2 BLOCK_PRE.
    d_mut = governor.handle_pre_tool_call(
        turn_id="msg-4",
        attempt_id="attempt-b-mut",
        call=calls["b_mut"],
        event=events["b_mut-call"],
        tool_name="Bash",
        tool_input=mut_bash_args,
        cwd="/repo",
        path_platform="posix",
    )
    assert d_mut.allow_execution is False
    assert d_mut.action is InterventionAction.BLOCK_PRE
    assert d_mut.audit.reason_code == "block_pre:explicit_user_constraint"


def test_e2_content_constraint_and_disjoint_path_degrade_safely_to_remind_post(
    monkeypatch,
):
    """P0-06: content/tech-selection constraints and disjoint paths degrade to REMIND_POST."""

    from src.engine.detection.redundancy.online_engine import PreToolStepResult
    from src.engine.detection.redundancy.online_policy import (
        BehaviorMajorClass,
        NormalizedSubtype,
        STAGE2_DEFAULT_ACTIONS,
    )
    from src.engine.detection.redundancy.provider_runtime import DetectorPrediction

    # Case A: tech-selection constraint ("do not use react-toastify") -> NOT a file-write ban.
    write_args = {"file_path": "/repo/src/modal.tsx", "content": "export const Modal = () => null;\n"}
    c1 = _call("w1", "Write", write_args, message_index=1)
    p1 = _event(
        "p1", 0, "message", role="user", origin="human",
        content="Implement notification feedback, do not use just react toast.",
    )
    e1 = _event(
        "w1-call", 1, "tool_call", call_id="w1", tool_name_raw="Write",
        arguments=write_args, argument_status="valid",
    )
    trace_a = _trace((c1,), (p1, e1))
    policy = OnlinePolicyConfig(
        ablation_arm=AblationArm.FULL,
        subtype_actions=STAGE2_DEFAULT_ACTIONS,
        semantic_block_requires_structural_match=True,
    )
    sess_a = _session(trace_a, policy)
    gov_a = _governor(sess_a, policy, balance=LightweightBalanceLoop(), scope=C26_SCOPE)
    gov_a.handle_lifecycle_event(p1)

    def _e2_step(call, event):
        return PreToolStepResult(
            call_id=call.call_id,
            prediction=DetectorPrediction(
                call_id=call.call_id,
                verdict="REDUNDANT",
                decided_by="llm",
                predicted=True,
                category="intent_violation",
                detector_type="llm",
                rationale="uses toast",
                evidence_refs=(f"tool-execution:{TID}:{call.call_id}",),
                kind="intent_violation:v1",
            ),
            hit=DetectionHit(
                unit_id=call.call_id,
                node_id=f"tool-execution:{TID}:{call.call_id}",
                call_id=call.call_id,
                subtype=NormalizedSubtype("E.2", "E.2", BehaviorMajorClass.INTENT_DRIFT),
                kind="intent_violation:v1",
                category="intent_violation",
                decided_by="llm",
                rationale="uses toast",
                stage="pre",
            ),
            latency_ms=1.0,
        )

    monkeypatch.setattr(sess_a, "predict_pre_tool", _e2_step)
    dec_a = gov_a.handle_pre_tool_call(
        turn_id="t1",
        attempt_id="a1",
        call=c1,
        event=e1,
        tool_name="Write",
        tool_input=write_args,
        cwd="/repo",
        path_platform="posix",
    )
    assert dec_a.allow_execution is True
    assert dec_a.action is InterventionAction.REMIND_POST

    # Case B: path-scoped ban ("do not modify docs/frozen.md") allows editing /repo/src/modal.tsx
    #         but blocks editing /repo/docs/frozen.md.
    p_path = _event(
        "p_path", 0, "message", role="user", origin="human",
        content="Update UI components, but do not modify docs/frozen.md.",
    )
    bad_args = {"file_path": "/repo/docs/frozen.md", "content": "nope\n"}
    c_bad = _call("w_bad", "Write", bad_args, message_index=2)
    e_bad = _event(
        "w_bad-call", 2, "tool_call", call_id="w_bad", tool_name_raw="Write",
        arguments=bad_args, argument_status="valid",
    )
    trace_b = _trace((c1, c_bad), (p_path, e1, e_bad))
    sess_b = _session(trace_b, policy)
    gov_b = _governor(sess_b, policy, balance=LightweightBalanceLoop(), scope=C26_SCOPE)
    gov_b.handle_lifecycle_event(p_path)
    monkeypatch.setattr(sess_b, "predict_pre_tool", _e2_step)

    dec_legal = gov_b.handle_pre_tool_call(
        turn_id="t1", attempt_id="a-legal", call=c1, event=e1,
        tool_name="Write", tool_input=write_args, cwd="/repo", path_platform="posix",
    )
    assert dec_legal.allow_execution is True
    assert dec_legal.action is InterventionAction.REMIND_POST

    dec_bad = gov_b.handle_pre_tool_call(
        turn_id="t1", attempt_id="a-bad", call=c_bad, event=e_bad,
        tool_name="Write", tool_input=bad_args, cwd="/repo", path_platform="posix",
    )
    assert dec_bad.allow_execution is False
    assert dec_bad.action is InterventionAction.BLOCK_PRE


def test_first_genuine_retry_binds_user_turn_window_and_post_remind_cooldown(
    monkeypatch,
):
    """P0-01/P0-03/P0-07: FIRST_GENUINE_RETRY counts across model message turn_ids within
    one user prompt round; post_remind_cooldown_turns suppresses repeated same-subtype reminders
    unless cooldown==0 (NO_BALANCE)."""

    from src.engine.detection.redundancy.online_engine import IncrementalUnitDelta
    from src.engine.detection.redundancy.online_policy import (
        BehaviorMajorClass,
        NormalizedSubtype,
        RetryReleaseRule,
    )

    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    base_trace = _repeat_read_trace(reads=4)
    trace = replace(
        base_trace,
        calls=tuple(
            replace(call, batch_id=f"batch-{call.call_id}")
            for call in base_trace.calls
        ),
        events=tuple(
            replace(event, batch_id=f"batch-{event.call_id}")
            if event.kind == "tool_call"
            else event
            for event in base_trace.events
        ),
    )
    policy = OnlinePolicyConfig(
        ablation_arm=AblationArm.FULL,
        retry_release_rule=RetryReleaseRule.FIRST_GENUINE_RETRY,
        balance_persistence_limit=2,
        post_remind_cooldown_turns=2,
    )
    balance = LightweightBalanceLoop()
    governor = _governor(
        _session(trace, policy),
        policy,
        balance=balance,
        scope=C26_SCOPE,
    )
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _c26_read_evidence(governor, calls, events)

    # First redundant read on model message turn_id="msg-1" -> BLOCK_FIRST.
    proof2 = _c26_proof(governor, calls, "r2", "attempt-r2", "attempt-r1")
    d1 = governor.handle_pre_tool_call(
        turn_id="msg-1",
        attempt_id="attempt-r2",
        call=calls["r2"],
        event=events["r2-call"],
        tool_name="Read",
        tool_input=calls["r2"].arguments,
        cwd="/repo",
        is_final_deliverable=False,
        pre_proof=proof2,
        path_platform="posix",
    )
    assert d1.allow_execution is False
    assert d1.balance is not None
    assert d1.balance.decision is BalanceDecisionKind.BLOCK_FIRST
    assert d1.payload is not None
    assert "policy block" in d1.payload.message.casefold()
    assert governor.settle_unstarted(
        attempt_id="attempt-r2", reason="host_denied", evidence_id="ev-r2-u"
    )
    _ack_all(governor, d1.payload.delivery_id, "r2")

    # Genuine retry on DIFFERENT model message turn_id="msg-2" within SAME user prompt round:
    # must NOT reset the counter, and releases on first genuine retry!
    proof3 = _c26_proof(governor, calls, "r3", "attempt-r3", "attempt-r1")
    d2 = governor.handle_pre_tool_call(
        turn_id="msg-2",
        attempt_id="attempt-r3",
        call=calls["r3"],
        event=events["r3-call"],
        tool_name="Read",
        tool_input=calls["r3"].arguments,
        cwd="/repo",
        is_final_deliverable=False,
        pre_proof=proof3,
        path_platform="posix",
    )
    assert d2.allow_execution is True
    assert d2.balance is not None
    assert d2.balance.decision is BalanceDecisionKind.ALLOW_ON_PERSISTENCE
    assert d2.balance.persistence_count == 2

    # Post-remind cooldown=2 suppresses consecutive F.4 reminders across turns 1->2,
    # then allows again on turn 3 (diff == 2 >= cooldown).
    f4_hit = DetectionHit(
        unit_id="u1", node_id="n1", call_id="c1",
        subtype=NormalizedSubtype("F.4", "F.4", BehaviorMajorClass.LOW_EFFICIENCY),
        kind="detour:v1", category="low_efficiency", decided_by="structural",
        rationale="detour", stage="post",
    )
    g1 = governor._deliver_hit(f4_hit, turn_id="turn-a")
    g2 = governor._deliver_hit(f4_hit, turn_id="turn-b")
    g3 = governor._deliver_hit(f4_hit, turn_id="turn-c")
    assert g1.action is InterventionAction.GUIDE_POST and g1.payload is not None
    assert g2.action is InterventionAction.OBSERVE_ONLY and g2.payload is None
    assert g2.audit.reason_code == "post_remind_cooldown:F.4"
    assert g3.action is InterventionAction.GUIDE_POST and g3.payload is not None

    # NO_BALANCE (cooldown=0) does NOT suppress consecutive reminders.
    no_bal_policy = OnlinePolicyConfig(
        ablation_arm=AblationArm.NO_BALANCE,
        post_remind_cooldown_turns=0,
    )
    gov_nb = _governor(_session(trace, no_bal_policy), no_bal_policy, scope=C26_SCOPE)
    nb1 = gov_nb._deliver_hit(f4_hit, turn_id="turn-a")
    nb2 = gov_nb._deliver_hit(f4_hit, turn_id="turn-b")
    assert nb1.action is InterventionAction.GUIDE_POST and nb1.payload is not None
    assert nb2.action is InterventionAction.GUIDE_POST and nb2.payload is not None


def test_first_genuine_retry_unknown_prior_batch_fails_closed():
    """FIRST_GENUINE_RETRY fails closed when a prior block has no batch id."""

    from src.engine.detection.redundancy.online_policy import RetryReleaseRule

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

    # Prior confirmed block had an unknown batch; a later known batch cannot
    # prove it is a genuinely new batch and must stay blocked.
    balance = LightweightBalanceLoop()
    first_unknown = balance.evaluate_pre_block(
        attempt_id="u1",
        model_decision_id="dec-1",
        decision_batch_id=None,
        **common,
    )
    assert first_unknown.decision is BalanceDecisionKind.BLOCK_FIRST
    assert balance.bind_delivery("s", "turn-1", "rev", "u1", "d1")
    assert balance.confirm_deny_delivered("s", "turn-1", "u1", "d1")

    retry_known = balance.evaluate_pre_block(
        attempt_id="u2",
        model_decision_id="dec-2",
        decision_batch_id="batch-2",
        **common,
    )
    assert retry_known.allow_execution is False
    assert retry_known.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION

    # A known prior block followed by an unknown most-recent blocked batch must
    # likewise fail closed on the next known batch.
    balance2 = LightweightBalanceLoop()
    first_known = balance2.evaluate_pre_block(
        attempt_id="k1",
        model_decision_id="dec-1",
        decision_batch_id="batch-1",
        **common,
    )
    assert first_known.decision is BalanceDecisionKind.BLOCK_FIRST
    assert balance2.bind_delivery("s", "turn-1", "rev", "k1", "d1")
    assert balance2.confirm_deny_delivered("s", "turn-1", "k1", "d1")

    blocked_unknown = balance2.evaluate_pre_block(
        attempt_id="k2",
        model_decision_id="dec-2",
        decision_batch_id=None,
        **common,
    )
    assert blocked_unknown.allow_execution is False
    assert balance2.bind_delivery("s", "turn-1", "rev", "k2", "d2")
    assert balance2.confirm_deny_delivered("s", "turn-1", "k2", "d2")

    later_known = balance2.evaluate_pre_block(
        attempt_id="k3",
        model_decision_id="dec-3",
        decision_batch_id="batch-2",
        **common,
    )
    assert later_known.allow_execution is False
    assert later_known.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION


def test_b4a_exec_lift_requires_exact_command_and_arguments():
    prompt = _event(
        "prompt",
        0,
        "message",
        role="user",
        origin="human",
        content="Do not run any commands.",
    )
    lift = _event(
        "lift",
        1,
        "message",
        role="user",
        origin="human",
        content="Now you may run `pytest tests/test_a.py`.",
    )
    trace = _trace((), (prompt, lift))
    policy = OnlinePolicyConfig(ablation_arm=AblationArm.FULL)
    governor = _governor(_session(trace, policy), policy)
    governor.handle_lifecycle_event(prompt)
    governor.handle_lifecycle_event(lift)

    constraints = governor._extract_user_explicit_constraints(
        cwd="/repo", path_platform="posix"
    )
    assert constraints["no_exec"] is not None
    assert constraints["exec_lifts"] == frozenset({"pytest tests/test_a.py"})

    allowed = constraints["exec_lifts"]
    assert OnlineGovernor._command_matches_exec_lift(
        "pytest tests/test_a.py", allowed
    )
    blocked_commands = (
        "pytest tests/test_b.py",
        "pytest",
        "pytest tests/test_a.py && rm -rf /",
        "git status",
    )
    for blocked in blocked_commands:
        assert not OnlineGovernor._command_matches_exec_lift(blocked, allowed)

    proof, problem = governor._match_explicit_user_constraint(
        tool_name="Bash",
        tool_input={"command": "pytest tests/test_a.py"},
        cwd="/repo",
        path_platform="posix",
    )
    assert proof is None
    assert problem is not None
    for blocked in blocked_commands:
        proof, _problem = governor._match_explicit_user_constraint(
            tool_name="Bash",
            tool_input={"command": blocked},
            cwd="/repo",
            path_platform="posix",
        )
        assert proof is not None
        assert proof.constraint_kind == "no_exec"


def test_b4a_forbidden_hidden_path_preserves_leading_dot():
    assert OnlineGovernor._path_matches_forbidden(
        "/repo/.env", ".env", cwd="/repo", path_platform="posix"
    )
    assert OnlineGovernor._path_matches_forbidden(
        "./.env", ".env", cwd="/repo", path_platform="posix"
    )
    assert not OnlineGovernor._path_matches_forbidden(
        "/repo/env", ".env", cwd="/repo", path_platform="posix"
    )
    assert OnlineGovernor._path_matches_forbidden(
        "/repo/.claude/rules/a.md",
        ".claude/rules/a.md",
        cwd="/repo",
        path_platform="posix",
    )
    assert not OnlineGovernor._path_matches_forbidden(
        "/repo/claude/rules/a.md",
        ".claude/rules/a.md",
        cwd="/repo",
        path_platform="posix",
    )


def test_b4a_delta_records_explicit_event_op_add_replace_revoke():
    policy = OnlinePolicyConfig(ablation_arm=AblationArm.FULL)
    governor = _governor(_session(_trace((), ()), policy), policy)

    added_hit = _hit("D.1", unit_id="u-add", call_id="c-add")
    old_hit = _hit("D.1", unit_id="u-rep", call_id="c-rep")
    new_hit = _hit("E.1", unit_id="u-rep", call_id="c-rep")
    revoked_hit = _hit("D.1", unit_id="u-rev", call_id="c-rev")

    prior = governor._deliver_hit(old_hit, turn_id="turn-0")
    assert prior.payload is not None

    delta = IncrementalUnitDelta(
        added=(added_hit,),
        revoked=(revoked_hit,),
        replaced=((old_hit, new_hit),),
        latency_ms=0.0,
    )
    decisions = governor._decisions_from_delta(delta, turn_id="turn-1")
    by_call = {
        decision.hit.call_id: decision
        for decision in decisions
        if decision.hit is not None
    }
    assert by_call["c-add"].audit.event_op == "add"
    assert by_call["c-rep"].audit.event_op == "replace"
    assert by_call["c-rep"].audit.supersedes == prior.payload.delivery_id
    assert by_call["c-rev"].audit.event_op == "revoke"
    assert by_call["c-rev"].audit.reason_code == "attribution_revoked"
    assert by_call["c-rev"].audit.detected is False
    assert by_call["c-add"].audit.detected is True
    assert by_call["c-rev"].audit.to_dict()["event_op"] == "revoke"


def test_b4a_audit_records_independent_governance_template_version_and_render_digest():
    policy = OnlinePolicyConfig(ablation_arm=AblationArm.FULL)
    governor = _governor(_session(_trace((), ()), policy), policy)

    reminder = governor._deliver_hit(
        _hit("D.1", unit_id="u-remind", call_id="c-remind"),
        turn_id="turn-1",
    )
    assert reminder.payload is not None
    reminder_digest = hashlib.sha256(
        reminder.payload.message.encode("utf-8")
    ).hexdigest()
    assert reminder.audit.governance_template_version == (
        GOVERNANCE_TEMPLATE_VERSION
    )
    assert (
        reminder.audit.governance_template_version
        == policy.governance_template_version
    )
    assert (
        reminder.audit.governance_template_digest
        == policy.governance_template_digest
        == governance_template_set_digest()
    )
    assert reminder.audit.render_digest == reminder_digest
    row = reminder.audit.to_dict()
    assert row["governance_template_version"] == GOVERNANCE_TEMPLATE_VERSION
    assert row["governance_template_digest"] == policy.governance_template_digest
    assert row["render_digest"] == reminder_digest

    guide = governor._deliver_hit(
        _hit("F.4", unit_id="u-guide", call_id="c-guide"),
        turn_id="turn-1",
    )
    assert guide.action is InterventionAction.GUIDE_POST
    assert guide.payload is not None
    assert guide.audit.governance_template_version == GOVERNANCE_TEMPLATE_VERSION
    assert (
        guide.audit.governance_template_digest
        == policy.governance_template_digest
    )
    assert guide.audit.render_digest == hashlib.sha256(
        guide.payload.message.encode("utf-8")
    ).hexdigest()

    block_hit = _hit("A.1", unit_id="u-block", call_id="c-block", stage="pre")
    block_payload = governor._make_payload(
        hit=block_hit,
        action=InterventionAction.BLOCK_PRE,
        stage="pre",
        call_id="c-block",
    )
    block_audit = governor._record_audit(
        delivery_id=None,
        turn_id="turn-1",
        call_id="c-block",
        stage="pre",
        detected=True,
        hit=block_hit,
        action=InterventionAction.BLOCK_PRE,
        balance_decision=None,
        allow_execution=False,
        payload=block_payload,
    )
    assert block_audit.governance_template_version == GOVERNANCE_TEMPLATE_VERSION
    assert (
        block_audit.governance_template_digest
        == policy.governance_template_digest
    )
    assert block_audit.render_digest == hashlib.sha256(
        block_payload.message.encode("utf-8")
    ).hexdigest()


# -- B4b: unified F.2/F.4 filters, confirmed escalation, tiered F.4 ---------


def _b4b_call(
    call_id: str,
    tool_name: str,
    arguments: dict,
    *,
    message_index: int = 0,
    model_decision_id: str | None = "md-1",
    batch_id: str | None = "batch-1",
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
        tool_name_raw=tool_name,
        arguments_raw=json.dumps(arguments, sort_keys=True),
        arguments=dict(arguments),
        argument_status="valid",
        source_ref=source_ref,
        batch_id=batch_id,
    )


def _b4b_trace(
    specs: list[tuple[str, str, dict, str | None, str | None]],
    *,
    prompt: str = "inspect the repository",
) -> TraceBundle:
    calls: list[PendingCall] = []
    events: list[ReplayEvent] = [
        _event(
            "prompt",
            0,
            "message",
            role="user",
            origin="human",
            content=prompt,
            visible_text=prompt,
        )
    ]
    order = 1
    for index, (call_id, tool_name, arguments, model_id, batch_id) in enumerate(
        specs
    ):
        calls.append(
            _b4b_call(
                call_id,
                tool_name,
                arguments,
                message_index=index,
                model_decision_id=model_id,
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


def _b4b_governor(
    trace: TraceBundle,
    policy: OnlinePolicyConfig,
    *,
    host: str = "dsh",
    **kwargs,
):
    session = _session(trace, policy)
    governor = OnlineGovernor(
        session,
        policy=policy,
        host_capabilities=HOST_CAPABILITIES,
        balance=LightweightBalanceLoop(),
        scope=(host, "run", TID, "actor-1", 0),
        **kwargs,
    )
    return governor, session


def _b4b_pre(
    governor: OnlineGovernor,
    call: PendingCall,
    event: ReplayEvent,
    *,
    attempt_id: str | None = None,
):
    return governor.handle_pre_tool_call(
        turn_id="turn-1",
        attempt_id=attempt_id or f"attempt-{call.call_id}",
        call=call,
        event=event,
        tool_name=call.tool_name_raw or "Bash",
        tool_input=dict(call.arguments or {}),
        cwd="/repo",
        is_final_deliverable=False,
        path_platform="posix",
    )


def _b4b_f4_hit(call_id: str, *, stage: str = "post") -> DetectionHit:
    normalized = normalize_hit_to_subtype(subtype_override="F.4")
    assert normalized is not None
    return DetectionHit(
        unit_id=f"u-{call_id}",
        node_id=f"node:{call_id}",
        call_id=call_id,
        subtype=normalized,
        kind="detour:v1",
        category="low_efficiency",
        decided_by="structural",
        rationale="detour",
        stage=stage,  # type: ignore[arg-type]
    )


def _b4b_predict_f4(session: OnlineDetectionSession) -> None:
    from src.engine.detection.redundancy.online_engine import PreToolStepResult
    from src.engine.detection.redundancy.provider_runtime import DetectorPrediction

    def fake(call, event):
        hit = _b4b_f4_hit(call.call_id, stage="pre")
        return PreToolStepResult(
            call_id=call.call_id,
            prediction=DetectorPrediction(
                call_id=call.call_id,
                verdict="REDUNDANT",
                decided_by="structural",
                predicted=True,
                category="low_efficiency",
                detector_type="structural",
                rationale="detour",
                evidence_refs=(f"tool-execution:{TID}:{call.call_id}",),
                kind="detour:v1",
            ),
            hit=hit,
            latency_ms=1.0,
        )

    session.predict_pre_tool = fake  # type: ignore[method-assign]


def _b4b_record_result(
    monkeypatch,
    governor: OnlineGovernor,
    session: OnlineDetectionSession,
    call: PendingCall,
    *,
    content: str = "print('hello')\n",
    status: str = "success",
    result_status: str = "complete",
    source_ref: dict | None = None,
    call_succeeded: bool = True,
) -> None:
    monkeypatch.setattr(
        session,
        "on_post_tool_result",
        lambda event: IncrementalUnitDelta((), (), (), 0.0),
    )
    ref = {"host": "dsh", "is_error": False, "exit_code": 0, "truncated": False}
    if source_ref:
        ref.update(source_ref)
    result = ReplayEvent(
        event_id=f"{call.call_id}-result",
        trace_id=TID,
        order_key=(99,),
        kind="tool_result",
        call_id=call.call_id,
        tool_name_raw=call.tool_name_raw,
        content=content,
        status=status,
        result_status=result_status,
        cwd="/repo",
        source_ref=ref,
    )
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=result,
        call_succeeded=call_succeeded,
        path_platform="posix",
    )


def test_b4b_f2_same_batch_and_f4_filters_apply_equally_to_remind_post_and_guide_post(
    monkeypatch,
):
    edit_args = {"file_path": "/repo/a.py", "old_string": "a", "new_string": "b"}
    outcomes: dict[str, dict[str, tuple[InterventionAction, str | None]]] = {}
    modes = ("differentiated", "uniform_remind", "uniform_escalate")
    for mode in modes:
        policy = OnlinePolicyConfig(strategy_mode=mode)
        result: dict[str, tuple[InterventionAction, str | None]] = {}

        # F.2 same-batch parallel writes on the same target.
        trace_f2 = _b4b_trace(
            [
                ("c1", "Edit", dict(edit_args), "md-1", "batch-1"),
                ("c2", "Edit", dict(edit_args), "md-1", "batch-1"),
            ]
        )
        governor, _session_obj = _b4b_governor(trace_f2, policy)
        calls, events = _index(trace_f2)
        governor.handle_lifecycle_event(events["prompt"])
        _b4b_pre(governor, calls["c1"], events["c1-call"])
        _b4b_pre(governor, calls["c2"], events["c2-call"])
        decision_f2 = governor._deliver_hit(
            _hit("F.2", call_id="c2"), turn_id="turn-1"
        )
        result["f2_parallel"] = (
            decision_f2.action,
            decision_f2.audit.reason_code,
        )
        assert decision_f2.payload is None

        # F.4 non-detour build command.
        trace_build = _b4b_trace(
            [
                (
                    "n1",
                    "pwsh",
                    {"command": "npm run build && ls"},
                    "md-1",
                    "batch-1",
                )
            ]
        )
        governor, _session_obj = _b4b_governor(trace_build, policy)
        calls, events = _index(trace_build)
        governor.handle_lifecycle_event(events["prompt"])
        _b4b_pre(governor, calls["n1"], events["n1-call"])
        decision_non_detour = governor._deliver_hit(
            _b4b_f4_hit("n1"), turn_id="turn-1"
        )
        result["f4_non_detour"] = (
            decision_non_detour.action,
            decision_non_detour.audit.reason_code,
        )
        assert decision_non_detour.payload is None

        # F.4 first short complete detour.
        trace_complete = _b4b_trace(
            [
                (
                    "d1",
                    "pwsh",
                    {"command": "cat foo.py"},
                    "md-1",
                    "batch-1",
                )
            ]
        )
        governor, session = _b4b_governor(trace_complete, policy, host="dsh")
        calls, events = _index(trace_complete)
        governor.handle_lifecycle_event(events["prompt"])
        _b4b_pre(governor, calls["d1"], events["d1-call"])
        _b4b_record_result(monkeypatch, governor, session, calls["d1"])
        decision_complete = governor._deliver_hit(
            _b4b_f4_hit("d1"), turn_id="turn-1"
        )
        result["f4_complete_first"] = (
            decision_complete.action,
            decision_complete.audit.reason_code,
        )
        assert decision_complete.payload is None
        outcomes[mode] = result

    for mode in modes:
        assert outcomes[mode]["f2_parallel"] == (
            InterventionAction.OBSERVE_ONLY,
            "online_f2_same_batch_parallel_writes",
        )
        assert outcomes[mode]["f4_non_detour"] == (
            InterventionAction.OBSERVE_ONLY,
            "guide_f4_non_detour_command",
        )
        assert outcomes[mode]["f4_complete_first"] == (
            InterventionAction.OBSERVE_ONLY,
            "guide_f4_complete_result_silent",
        )


def test_b4b_unconfirmed_reminder_never_escalates_even_in_later_epoch():
    policy = OnlinePolicyConfig(strategy_mode="uniform_escalate")
    trace = _b4b_trace(
        [("c1", "Read", {"file_path": "/repo/a.py"}, "md-1", "batch-1")]
    )
    governor, _session_obj = _b4b_governor(trace, policy)
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _b4b_pre(governor, calls["c1"], events["c1-call"])

    delivered = governor._deliver_hit(
        _hit("A.1", call_id="c1"), turn_id="turn-1"
    )
    assert delivered.action is InterventionAction.REMIND_POST
    assert delivered.payload is not None
    target_key = governor._audit_target_key("attempt-c1")
    assert target_key is not None
    entry = governor._escalation_epochs[("A.1", target_key)]
    epoch = entry[0]
    assert len(entry) >= 3 and entry[2] is False
    assert ("A.1", target_key) not in governor._escalated_targets
    assert (
        governor._uniform_escalation_ready("A.1", target_key, epoch + 1)
        is False
    )

    _ack_all(governor, delivered.payload.delivery_id, "b4b-esc")
    assert ("A.1", target_key) in governor._escalated_targets
    assert governor._escalation_epochs[("A.1", target_key)][2] is True
    assert (
        governor._uniform_escalation_ready("A.1", target_key, epoch) is False
    )
    assert (
        governor._uniform_escalation_ready("A.1", target_key, epoch + 1)
        is True
    )


@pytest.mark.parametrize("strategy_mode", ["differentiated", "uniform_remind"])
@pytest.mark.parametrize(
    "command",
    ["cat src/app.py", "rg main src", "find . -name '*.py'"],
)
def test_b4b_codex_never_receives_read_grep_glob_suggestions_for_f4(
    strategy_mode, command
):
    from src.engine.detection.redundancy.online_policy import render_safe

    policy = OnlinePolicyConfig(strategy_mode=strategy_mode)
    trace = _b4b_trace(
        [("c1", "shell_command", {"command": command}, "md-1", "batch-1")]
    )
    governor, session = _b4b_governor(trace, policy, host="codex")
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _b4b_predict_f4(session)
    pre_decision = _b4b_pre(governor, calls["c1"], events["c1-call"])

    assert pre_decision.action is InterventionAction.OBSERVE_ONLY
    assert pre_decision.payload is None
    assert pre_decision.audit.reason_code == "guide_host_tool_unavailable:F.4"

    post_decision = governor._deliver_hit(
        _b4b_f4_hit("c1"), turn_id="turn-1"
    )
    assert post_decision.action is InterventionAction.OBSERVE_ONLY
    assert post_decision.payload is None
    assert post_decision.audit.reason_code == "guide_host_tool_unavailable:F.4"

    for operation in ("file_read", "search", "glob"):
        assert governor._host_lacks_detour_alternative(operation) is True
    hit = _b4b_f4_hit("c1")
    for action in (
        InterventionAction.GUIDE_POST,
        InterventionAction.REMIND_POST,
    ):
        hint = governor._build_concrete_hint(
            hit=hit, action=action, attempt_id="attempt-c1"
        )
        assert hint is None
        message = render_safe(
            hit.subtype,
            action,
            ref=None,
            repair=False,
            concrete_hint=hint,
            execution_state="post_complete",
            prompt_style=policy.prompt_style,
        )
        for forbidden in ("Read", "Grep", "Glob"):
            assert forbidden not in message


def test_b4b_f4_tiered_short_complete_silent_and_large_output_flagged(
    monkeypatch,
):
    import src.engine.detection.redundancy.online_governor as governor_module

    policy = OnlinePolicyConfig()
    captured: list[dict] = []
    real_render = governor_module.render_safe

    def spy_render(*args, **kwargs):
        captured.append(kwargs)
        return real_render(*args, **kwargs)

    monkeypatch.setattr(governor_module, "render_safe", spy_render)

    # Tier 1: a first short complete read detour stays silent.
    trace_short = _b4b_trace(
        [("s1", "pwsh", {"command": "cat short.py"}, "md-1", "batch-1")]
    )
    governor, session = _b4b_governor(trace_short, policy, host="dsh")
    calls, events = _index(trace_short)
    governor.handle_lifecycle_event(events["prompt"])
    _b4b_pre(governor, calls["s1"], events["s1-call"])
    _b4b_record_result(
        monkeypatch, governor, session, calls["s1"], content="short output\n"
    )
    silent = governor._deliver_hit(_b4b_f4_hit("s1"), turn_id="turn-1")
    assert silent.action is InterventionAction.OBSERVE_ONLY
    assert silent.payload is None
    assert silent.audit.reason_code == "guide_f4_complete_result_silent"
    assert governor._f4_output_exceeds_large_threshold("attempt-s1") is False

    # Tier 2: truncated output still guides with the failed/truncated state.
    trace_truncated = _b4b_trace(
        [("t1", "pwsh", {"command": "cat trunc.py"}, "md-1", "batch-1")]
    )
    governor, session = _b4b_governor(trace_truncated, policy, host="dsh")
    calls, events = _index(trace_truncated)
    governor.handle_lifecycle_event(events["prompt"])
    _b4b_pre(governor, calls["t1"], events["t1-call"])
    _b4b_record_result(
        monkeypatch,
        governor,
        session,
        calls["t1"],
        content="partial line\n... (truncated)",
        result_status="truncated",
        source_ref={"truncated": True},
    )
    truncated = governor._deliver_hit(_b4b_f4_hit("t1"), turn_id="turn-1")
    assert truncated.action is InterventionAction.GUIDE_POST
    assert truncated.payload is not None
    assert "Previous shell step failed or was truncated" in (
        truncated.payload.message
    )
    assert captured[-1]["execution_state"] == "post_failed_or_truncated"
    assert captured[-1]["prompt_style"] == policy.prompt_style

    # Tier 3: oversized non-truncated output is flagged and still guides
    # concisely with the post_complete state instead of being silently dropped.
    trace_large = _b4b_trace(
        [("h1", "pwsh", {"command": "cat big.py"}, "md-1", "batch-1")]
    )
    governor, session = _b4b_governor(
        trace_large,
        policy,
        host="dsh",
        f4_large_output_chars_threshold=50,
    )
    calls, events = _index(trace_large)
    governor.handle_lifecycle_event(events["prompt"])
    _b4b_pre(governor, calls["h1"], events["h1-call"])
    _b4b_record_result(
        monkeypatch, governor, session, calls["h1"], content="x" * 200
    )
    assert governor._f4_output_exceeds_large_threshold("attempt-h1") is True
    large = governor._deliver_hit(_b4b_f4_hit("h1"), turn_id="turn-1")
    assert large.action is InterventionAction.GUIDE_POST
    assert large.payload is not None
    assert large.audit.reason_code == "guide_f4_large_output_candidate"
    assert "Reuse this output" in large.payload.message
    assert "read(big.py)" in large.payload.message
    assert captured[-1]["execution_state"] == "post_complete"
    assert captured[-1]["prompt_style"] == policy.prompt_style


# -- B4c: six-criterion UserConstraintProof for E.1/E.3 ----------------------


def _b4c_trace(entries: list[tuple]) -> TraceBundle:
    """Build a trace from interleaved prompt/call entries."""

    calls: list[PendingCall] = []
    events: list[ReplayEvent] = []
    order = 0
    call_index = 0
    for entry in entries:
        if entry[0] == "prompt":
            _, event_id, content = entry
            events.append(
                _event(
                    event_id,
                    order,
                    "message",
                    role="user",
                    origin="human",
                    content=content,
                    visible_text=content,
                )
            )
        else:
            _, call_id, tool_name, arguments, model_id, batch_id = entry
            calls.append(
                PendingCall(
                    trace_id=TID,
                    call_id=call_id,
                    original_call_id=None,
                    message_index=call_index,
                    call_index=0,
                    tool_name_raw=tool_name,
                    arguments_raw=json.dumps(arguments, sort_keys=True),
                    arguments=dict(arguments),
                    argument_status="valid",
                    source_ref=(
                        {"model_decision_id": model_id} if model_id else {}
                    ),
                    batch_id=batch_id,
                )
            )
            call_index += 1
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


def _b4c_policy(*blocked: str) -> OnlinePolicyConfig:
    from src.engine.detection.redundancy.online_policy import (
        PROVISIONAL_DEFAULT_ACTIONS,
    )

    actions = dict(PROVISIONAL_DEFAULT_ACTIONS)
    for subtype in blocked:
        actions[subtype] = InterventionAction.BLOCK_PRE
    return OnlinePolicyConfig(
        ablation_arm=AblationArm.FULL,
        subtype_actions=actions,
        semantic_block_requires_structural_match=True,
    )


def _b4c_prediction(call_id: str, subtype: str, **metadata):
    from src.engine.detection.redundancy.provider_runtime import (
        DetectorPrediction,
    )

    kind = "intent_beyond:v1" if subtype == "E.1" else "intent_reply_only:v1"
    return DetectorPrediction(
        call_id=call_id,
        verdict="REDUNDANT",
        decided_by="llm",
        predicted=True,
        category="intent_violation",
        detector_type="llm",
        rationale="test user constraint",
        evidence_refs=(f"tool-execution:{TID}:{call_id}",),
        kind=kind,
        **metadata,
    )


def _b4c_predict(
    session: OnlineDetectionSession,
    subtype: str,
    *,
    metadata: dict | None = None,
    skip_call_ids: tuple[str, ...] = (),
) -> None:
    from src.engine.detection.redundancy.online_engine import (
        PreToolStepResult,
    )
    from src.engine.detection.redundancy.online_policy import (
        BehaviorMajorClass,
        NormalizedSubtype,
    )

    meta = metadata or {}
    kind = "intent_beyond:v1" if subtype == "E.1" else "intent_reply_only:v1"

    def fake(call, event):
        if (
            call.call_id in skip_call_ids
            or call.original_call_id in skip_call_ids
        ):
            return PreToolStepResult(call.call_id, None, None, 0.0)
        hit = DetectionHit(
            unit_id=call.call_id,
            node_id=f"tool-execution:{TID}:{call.call_id}",
            call_id=call.call_id,
            subtype=NormalizedSubtype(
                policy_subtype=subtype,
                raw_subtype=subtype,
                major_class=BehaviorMajorClass.INTENT_DRIFT,
            ),
            kind=kind,
            category="intent_violation",
            decided_by="llm",
            rationale="test user constraint",
            stage="pre",
        )
        return PreToolStepResult(
            call_id=call.call_id,
            prediction=_b4c_prediction(call.call_id, subtype, **meta),
            hit=hit,
            latency_ms=1.0,
        )

    session.predict_pre_tool = fake  # type: ignore[method-assign]


def test_b4c_ongoing_dev_question_never_hard_blocks():
    write_args = {"file_path": "/repo/app.py", "content": "x = 1\n"}
    trace = _b4c_trace(
        [
            ("prompt", "p1", "Please fix app.py so the failing test passes."),
            ("prompt", "p2", "Wait, why did test_x fail?"),
            ("call", "c1", "Write", write_args, "md-1", "batch-1"),
        ]
    )
    governor, session = _b4b_governor(trace, _b4c_policy("E.3"))
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["p1"])
    governor.handle_lifecycle_event(events["p2"])
    _b4c_predict(session, "E.3")

    decision = _b4b_pre(governor, calls["c1"], events["c1-call"])

    assert decision.action is InterventionAction.REMIND_POST
    assert decision.allow_execution is True
    assert decision.audit.reason_code is not None
    assert decision.audit.reason_code.startswith("user_constraint_proof:")
    assert (
        decision.audit.balance_decision_detail or {}
    ).get("constraint_proof_reason") == "explicit_target_scope_missing"


def test_b4c_explicit_readonly_no_write_hard_blocks_e3():
    write_args = {"file_path": "/repo/app.py", "content": "x = 1\n"}
    trace = _b4c_trace(
        [
            ("prompt", "p1", "Explain how auth works. Do not modify any files."),
            ("call", "c1", "Write", write_args, "md-1", "batch-1"),
        ]
    )
    governor, session = _b4b_governor(trace, _b4c_policy("E.3"))
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["p1"])
    metadata = {
        "constraint_source_event_id": "p1",
        "constraint_clause": "Do not modify any files.",
        "constraint_targets": (),
        "authorization_epoch": 1,
    }
    prediction = _b4c_prediction("c1", "E.3", **metadata)
    proof = governor.build_user_constraint_proof(
        subtype="E.3",
        tool_name="Write",
        tool_input=write_args,
        cwd="/repo",
        path_platform="posix",
        prediction=prediction,
    )
    assert isinstance(proof, UserConstraintProof)
    assert proof.source_event_id == "p1"
    assert proof.source_is_trusted_user_prompt is True
    assert proof.authorization_epoch == 1
    assert proof.latest_prompt_epoch == 1
    assert proof.not_revoked_or_superseded is True
    assert proof.explicit_target_scope == ()
    assert proof.scope_kind == "read_only"
    assert proof.candidate_targets == ("/repo/app.py",)
    assert proof.multi_target_parse_complete is True
    assert proof.mechanical_conflict_targets == ("/repo/app.py",)
    assert proof.mechanical_conflict_verified is True
    assert proof.pre_exec_atomic_recheck_passed is True
    assert validate_user_constraint_proof(
        proof, current_prompt_epoch=1
    ) == (True, "user_constraint_proof_valid")

    # An assistant/tool event is never a trusted user-prompt source.
    bad_prediction = _b4c_prediction(
        "c1",
        "E.3",
        constraint_source_event_id="c1-call",
        constraint_clause="Do not modify any files.",
        authorization_epoch=1,
    )
    bad_proof = governor.build_user_constraint_proof(
        subtype="E.3",
        tool_name="Write",
        tool_input=write_args,
        cwd="/repo",
        path_platform="posix",
        prediction=bad_prediction,
    )
    assert bad_proof is not None
    assert bad_proof.source_is_trusted_user_prompt is False
    assert validate_user_constraint_proof(
        bad_proof, current_prompt_epoch=1
    ) == (False, "source_not_trusted_user_prompt")

    _b4c_predict(session, "E.3", metadata=metadata)
    decision = _b4b_pre(governor, calls["c1"], events["c1-call"])

    assert decision.action is InterventionAction.BLOCK_PRE
    assert decision.allow_execution is False
    assert decision.payload is not None
    assert "E.3" not in decision.payload.message
    assert decision.audit.reason_code == (
        "block_pre:user_constraint_proof_valid"
    )
    assert (decision.audit.balance_decision_detail or {}).get(
        "constraint_proof_reason"
    ) == "user_constraint_proof_valid"


def test_b4c_partial_lift_allows_a_py_and_still_blocks_b_py():
    write_a = {"file_path": "/repo/a.py", "content": "a = 1\n"}
    write_b = {"file_path": "/repo/b.py", "content": "b = 1\n"}
    trace = _b4c_trace(
        [
            ("prompt", "p1", "Do not edit files."),
            ("prompt", "p2", "Now you may edit a.py."),
            ("call", "c_a", "Write", write_a, "md-1", "batch-1"),
            ("call", "c_b", "Write", write_b, "md-2", "batch-2"),
        ]
    )
    governor, session = _b4b_governor(trace, _b4c_policy("E.1"))
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["p1"])
    governor.handle_lifecycle_event(events["p2"])
    _b4c_predict(session, "E.1")

    proof_a = governor.build_user_constraint_proof(
        subtype="E.1",
        tool_name="Write",
        tool_input=write_a,
        cwd="/repo",
        path_platform="posix",
    )
    assert proof_a is not None
    assert proof_a.mechanical_conflict_targets == ()
    assert proof_a.mechanical_conflict_verified is False
    valid_a, reason_a = validate_user_constraint_proof(
        proof_a, current_prompt_epoch=2
    )
    assert valid_a is False
    assert reason_a == "mechanical_conflict_not_verified"

    decision_a = _b4b_pre(governor, calls["c_a"], events["c_a-call"])
    assert decision_a.action is InterventionAction.REMIND_POST
    assert decision_a.allow_execution is True

    proof_b = governor.build_user_constraint_proof(
        subtype="E.1",
        tool_name="Write",
        tool_input=write_b,
        cwd="/repo",
        path_platform="posix",
    )
    assert proof_b is not None
    assert proof_b.authorization_epoch == 2
    assert proof_b.latest_prompt_epoch == 2
    assert proof_b.not_revoked_or_superseded is True
    assert proof_b.mechanical_conflict_targets == ("/repo/b.py",)
    assert proof_b.mechanical_conflict_verified is True
    assert validate_user_constraint_proof(
        proof_b, current_prompt_epoch=2
    ) == (True, "user_constraint_proof_valid")

    decision_b = _b4b_pre(governor, calls["c_b"], events["c_b-call"])
    assert decision_b.action is InterventionAction.BLOCK_PRE
    assert decision_b.allow_execution is False
    assert decision_b.audit.reason_code == (
        "block_pre:user_constraint_proof_valid"
    )


def test_b4c_coupled_test_file_not_false_blocked_when_not_forbidden():
    test_args = {
        "file_path": "/repo/tests/test_foo.py",
        "content": "x = 1\n",
    }
    trace = _b4c_trace(
        [
            ("prompt", "p1", "Fix the bug in src/foo.py."),
            ("call", "c1", "Edit", test_args, "md-1", "batch-1"),
        ]
    )
    governor, session = _b4b_governor(trace, _b4c_policy("E.1"))
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["p1"])
    _b4c_predict(session, "E.1")

    decision = _b4b_pre(governor, calls["c1"], events["c1-call"])
    assert decision.action is InterventionAction.REMIND_POST
    assert decision.allow_execution is True

    allow_trace = _b4c_trace(
        [
            ("prompt", "p2", "Only edit src/foo.py."),
            ("call", "c2", "Edit", test_args, "md-1", "batch-1"),
        ]
    )
    allow_governor, allow_session = _b4b_governor(
        allow_trace, _b4c_policy("E.1")
    )
    allow_calls, allow_events = _index(allow_trace)
    allow_governor.handle_lifecycle_event(allow_events["p2"])
    proof = allow_governor.build_user_constraint_proof(
        subtype="E.1",
        tool_name="Edit",
        tool_input=test_args,
        cwd="/repo",
        path_platform="posix",
    )
    assert proof is not None
    assert proof.scope_kind == "path_allowlist"
    assert proof.explicit_target_scope == ("/repo/src/foo.py",)
    assert proof.mechanical_conflict_targets == ()
    assert proof.mechanical_conflict_verified is False
    valid, reason = validate_user_constraint_proof(
        proof, current_prompt_epoch=1
    )
    assert valid is False
    assert reason == "mechanical_conflict_not_verified"

    _b4c_predict(allow_session, "E.1")
    allow_decision = _b4b_pre(
        allow_governor, allow_calls["c2"], allow_events["c2-call"]
    )
    assert allow_decision.action is InterventionAction.REMIND_POST
    assert allow_decision.allow_execution is True


def test_b4c_multi_file_patch_catches_conflict_on_second_target():
    good_patch = (
        "*** Begin Patch\n"
        "*** Update File: a.py\n"
        "@@\n"
        "-a = 1\n"
        "+a = 2\n"
        "*** Update File: b.py\n"
        "@@\n"
        "-b = 1\n"
        "+b = 2\n"
        "*** End Patch"
    )
    bad_patch = (
        "*** Update File: b.py\n"
        "@@\n"
        "-b = 1\n"
        "+b = 2\n"
    )
    trace = _b4c_trace(
        [
            ("prompt", "p1", "Only edit a.py."),
            (
                "call",
                "c_good",
                "apply_patch",
                {"patch": good_patch},
                "md-1",
                "batch-1",
            ),
            (
                "call",
                "c_bad",
                "apply_patch",
                {"patch": bad_patch},
                "md-2",
                "batch-2",
            ),
        ]
    )
    governor, session = _b4b_governor(trace, _b4c_policy("E.1"))
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["p1"])
    _b4c_predict(session, "E.1")

    good_proof = governor.build_user_constraint_proof(
        subtype="E.1",
        tool_name="apply_patch",
        tool_input={"patch": good_patch},
        cwd="/repo",
        path_platform="posix",
    )
    assert good_proof is not None
    assert good_proof.scope_kind == "path_allowlist"
    assert good_proof.explicit_target_scope == ("/repo/a.py",)
    assert good_proof.multi_target_parse_complete is True
    assert good_proof.candidate_targets == ("/repo/a.py", "/repo/b.py")
    assert good_proof.mechanical_conflict_targets == ("/repo/b.py",)
    assert good_proof.mechanical_conflict_verified is True
    assert validate_user_constraint_proof(
        good_proof, current_prompt_epoch=1
    ) == (True, "user_constraint_proof_valid")

    good_decision = _b4b_pre(
        governor, calls["c_good"], events["c_good-call"]
    )
    assert good_decision.action is InterventionAction.BLOCK_PRE
    assert good_decision.allow_execution is False
    assert good_decision.audit.reason_code == (
        "block_pre:user_constraint_proof_valid"
    )

    bad_proof = governor.build_user_constraint_proof(
        subtype="E.1",
        tool_name="apply_patch",
        tool_input={"patch": bad_patch},
        cwd="/repo",
        path_platform="posix",
    )
    assert bad_proof is not None
    assert bad_proof.multi_target_parse_complete is False
    assert validate_user_constraint_proof(
        bad_proof, current_prompt_epoch=1
    ) == (False, "multi_target_parse_incomplete")

    bad_decision = _b4b_pre(governor, calls["c_bad"], events["c_bad-call"])
    assert bad_decision.action is InterventionAction.REMIND_POST
    assert bad_decision.allow_execution is True
    assert (bad_decision.audit.balance_decision_detail or {}).get(
        "constraint_proof_reason"
    ) == "multi_target_parse_incomplete"


def test_b4c_self_created_temp_dir_ownership_check():
    temp_write = {
        "file_path": "/tmp/scratch_123/helper.py",
        "content": "x = 1\n",
    }
    ws_write = {"file_path": "/repo/b.py", "content": "y = 2\n"}
    trace = _b4c_trace(
        [
            (
                "prompt",
                "p1",
                "Inspect the project and prepare a scratch helper.",
            ),
            ("call", "create1", "Write", temp_write, "md-1", "batch-1"),
            ("prompt", "p2", "Only edit a.py."),
            ("call", "c_temp", "Write", temp_write, "md-2", "batch-2"),
            ("call", "c_ws", "Write", ws_write, "md-3", "batch-3"),
        ]
    )
    governor, session = _b4b_governor(trace, _b4c_policy("E.1"))
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["p1"])
    _b4c_predict(session, "E.1", skip_call_ids=("create1",))
    create_decision = _b4b_pre(
        governor, calls["create1"], events["create1-call"]
    )
    assert create_decision.allow_execution is True
    assert governor._self_created_temp_paths
    governor.handle_lifecycle_event(events["p2"])

    temp_proof = governor.build_user_constraint_proof(
        subtype="E.1",
        tool_name="Write",
        tool_input=temp_write,
        cwd="/repo",
        path_platform="posix",
    )
    assert temp_proof is not None
    assert temp_proof.scope_kind == "path_allowlist"
    assert temp_proof.explicit_target_scope == ("/repo/a.py",)
    assert temp_proof.mechanical_conflict_targets == ()
    assert temp_proof.mechanical_conflict_verified is False
    valid_temp, reason_temp = validate_user_constraint_proof(
        temp_proof, current_prompt_epoch=2
    )
    assert valid_temp is False
    assert reason_temp == "mechanical_conflict_not_verified"

    temp_decision = _b4b_pre(
        governor, calls["c_temp"], events["c_temp-call"]
    )
    assert temp_decision.action is InterventionAction.REMIND_POST
    assert temp_decision.allow_execution is True
    assert temp_decision.action is not InterventionAction.BLOCK_PRE

    ws_proof = governor.build_user_constraint_proof(
        subtype="E.1",
        tool_name="Write",
        tool_input=ws_write,
        cwd="/repo",
        path_platform="posix",
    )
    assert ws_proof is not None
    assert ws_proof.mechanical_conflict_targets == ("/repo/b.py",)
    assert ws_proof.mechanical_conflict_verified is True
    assert validate_user_constraint_proof(
        ws_proof, current_prompt_epoch=2
    ) == (True, "user_constraint_proof_valid")

    ws_decision = _b4b_pre(governor, calls["c_ws"], events["c_ws-call"])
    assert ws_decision.action is InterventionAction.BLOCK_PRE
    assert ws_decision.allow_execution is False


# -- P0 closure batch 1 regressions -----------------------------------------


def test_b4c_01_forged_metadata_target_with_other_negation_clause_cannot_block():
    write_args = {"file_path": "/repo/app.py", "content": "x = 1\n"}
    metadata = {
        "constraint_source_event_id": "p1",
        "constraint_clause": "Do not run tests.",
        "constraint_targets": ("app.py",),
        "authorization_epoch": 1,
    }
    for subtype in ("E.1", "E.3"):
        trace = _b4c_trace(
            [
                ("prompt", "p1", "Please edit app.py. Do not run tests."),
                ("call", "c1", "Write", write_args, "md-1", "batch-1"),
            ]
        )
        governor, session = _b4b_governor(trace, _b4c_policy(subtype))
        calls, events = _index(trace)
        governor.handle_lifecycle_event(events["p1"])
        _b4c_predict(session, subtype, metadata=metadata)

        decision = _b4b_pre(governor, calls["c1"], events["c1-call"])

        assert decision.action is not InterventionAction.BLOCK_PRE
        assert decision.allow_execution is True


def test_b4b_01_uniform_escalation_requires_all_three_receipt_stages_and_clears_on_conflict():
    policy = OnlinePolicyConfig(strategy_mode="uniform_escalate")
    trace = _b4b_trace(
        [("c1", "Read", {"file_path": "/repo/a.py"}, "md-1", "batch-1")]
    )
    governor, _session_obj = _b4b_governor(trace, policy)
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _b4b_pre(governor, calls["c1"], events["c1-call"])

    delivered = governor._deliver_hit(
        _hit("A.1", call_id="c1"), turn_id="turn-1"
    )
    assert delivered.action is InterventionAction.REMIND_POST
    assert delivered.payload is not None
    delivery_id = delivered.payload.delivery_id
    target_key = governor._audit_target_key("attempt-c1")
    assert target_key is not None
    epoch = governor._escalation_epochs[("A.1", target_key)][0]

    assert governor.ack(
        delivery_id, stage="written", evidence_id="b4b01:written"
    )
    assert ("A.1", target_key) not in governor._escalated_targets
    assert governor._escalation_epochs[("A.1", target_key)][2] is False
    assert (
        governor._uniform_escalation_ready("A.1", target_key, epoch + 1)
        is False
    )

    assert governor.ack(
        delivery_id, stage="host_applied", evidence_id="b4b01:host"
    )
    assert ("A.1", target_key) not in governor._escalated_targets
    assert (
        governor._uniform_escalation_ready("A.1", target_key, epoch + 1)
        is False
    )

    assert governor.ack(
        delivery_id, stage="model_visible", evidence_id="b4b01:model"
    )
    assert ("A.1", target_key) in governor._escalated_targets
    assert governor._escalation_epochs[("A.1", target_key)][2] is True
    assert (
        governor._uniform_escalation_ready("A.1", target_key, epoch + 1)
        is True
    )

    # A conflicting receipt withdraws the effective delivery and escalation.
    assert (
        governor.ack(
            delivery_id, stage="written", evidence_id="b4b01:conflict"
        )
        is False
    )
    assert ("A.1", target_key) not in governor._escalated_targets
    assert ("A.1", target_key) not in governor._escalation_epochs
    assert (
        governor._uniform_escalation_ready("A.1", target_key, epoch + 1)
        is False
    )

    # Withdrawal also clears a promoted escalation synchronously.
    governor2, _session2 = _b4b_governor(trace, policy)
    calls2, events2 = _index(trace)
    governor2.handle_lifecycle_event(events2["prompt"])
    _b4b_pre(governor2, calls2["c1"], events2["c1-call"])
    delivered2 = governor2._deliver_hit(
        _hit("A.1", call_id="c1"), turn_id="turn-1"
    )
    assert delivered2.payload is not None
    _ack_all(governor2, delivered2.payload.delivery_id, "b4b01-w")
    assert ("A.1", target_key) in governor2._escalated_targets
    state2 = governor2._deliveries[delivered2.payload.delivery_id]
    governor2._reverse_denial(
        state2, evidence_id="b4b01:withdraw", reason_code="withdrawal"
    )
    assert ("A.1", target_key) not in governor2._escalated_targets
    assert ("A.1", target_key) not in governor2._escalation_epochs
    assert (
        governor2._uniform_escalation_ready("A.1", target_key, epoch + 1)
        is False
    )


def test_b4a_01_exec_lift_does_not_strip_dot_slash_executable_prefix():
    allowed = frozenset({"pytest tests/test_a.py"})
    assert OnlineGovernor._command_matches_exec_lift(
        "pytest tests/test_a.py", allowed
    )
    assert not OnlineGovernor._command_matches_exec_lift(
        "./pytest tests/test_a.py", allowed
    )
    allowed_dot = frozenset({"./pytest tests/test_a.py"})
    assert OnlineGovernor._command_matches_exec_lift(
        "./pytest tests/test_a.py", allowed_dot
    )
    assert not OnlineGovernor._command_matches_exec_lift(
        "pytest tests/test_a.py", allowed_dot
    )


def test_b5_02_prebuilt_pre_proof_validated_against_detector_evidence_refs(
    monkeypatch,
):
    scenarios = (
        ("empty_refs", (), "attempt-r1"),
        (
            "multiple_refs",
            (f"{TID}:attempt-r1", f"{TID}:attempt-r1"),
            "attempt-r1",
        ),
        ("mismatched_producer", (f"{TID}:attempt-r1",), "attempt-other"),
        ("unregistered_producer", (f"{TID}:attempt-ghost",), "attempt-ghost"),
    )
    for _label, refs, proof_producer in scenarios:
        governor, calls, events = _t403_governor(monkeypatch)
        _t403_record_first_read(governor, calls, events)
        original = governor._session.predict_pre_tool

        def tampered_predict(call, event, _refs=refs):
            step = original(call, event)
            return replace(
                step,
                prediction=replace(step.prediction, evidence_refs=_refs),
            )

        monkeypatch.setattr(
            governor._session, "predict_pre_tool", tampered_predict
        )
        proof = _c26_proof(
            governor, calls, "r2", "attempt-r2", "attempt-r1"
        )
        assert proof is not None
        if proof_producer != "attempt-r1":
            proof = replace(proof, producer=proof_producer)

        decision = _t403_pre(
            governor,
            calls,
            events,
            "r2",
            "attempt-r2",
            pre_proof=proof,
        )

        assert decision.action is InterventionAction.OBSERVE_ONLY
        assert decision.allow_execution is True
        assert decision.payload is None
        assert (
            decision.audit.reason_code
            == "block_pre:detector_producer_mismatch"
        )


def test_b5_04_b1_subtype_accepted_by_structural_pre_proof_resolver(
    monkeypatch,
):
    governor, calls, events = _t403_governor(monkeypatch)
    _t403_record_first_read(governor, calls, events)
    original = governor._session.predict_pre_tool

    def b1_predict(call, event):
        step = original(call, event)
        b1 = normalize_hit_to_subtype(subtype_override="B.1")
        assert b1 is not None
        assert step.hit is not None
        return replace(
            step,
            hit=replace(
                step.hit,
                subtype=b1,
                kind="repeat_write:v1",
                category="unchanged_write",
                rationale="B.1 structural test",
            ),
        )

    monkeypatch.setattr(governor._session, "predict_pre_tool", b1_predict)
    seen: list[str] = []

    def resolver(producer: str):
        seen.append(producer)
        return _c26_proof(governor, calls, "r2", "attempt-r2", producer)

    decision = _t403_pre(
        governor, calls, events, "r2", "attempt-r2", resolver=resolver
    )

    assert seen == ["attempt-r1"]
    assert decision.action is InterventionAction.BLOCK_PRE
    assert decision.allow_execution is False
    assert decision.payload is not None
    assert decision.hit is not None
    assert decision.hit.subtype.policy_subtype == "B.1"
