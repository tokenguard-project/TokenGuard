"""C7b action telemetry: real audit fields from decisions through receipts.

These tests drive the real governor from a decision to an unexecuted refusal
or a fully acknowledged delivery.  They pin that telemetry never fabricates
undetermined facts and never counts an injection as sent (or as cost) before
the delivery receipts really converged.
"""

from __future__ import annotations

import json
import time

from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.balance.lightweight_loop import LightweightBalanceLoop
from src.engine.balance.online_proof import canonical_request_digest
from src.engine.detection.redundancy import online_engine
from src.engine.detection.redundancy.judge import RedundancyVerdict
from src.engine.detection.redundancy.online_engine import (
    DetectionHit,
    OnlineDetectionSession,
)
from src.engine.detection.redundancy.online_governor import OnlineGovernor
from src.engine.detection.redundancy.online_policy import (
    InterventionAction,
    OnlinePolicyConfig,
    normalize_hit_to_subtype,
)
from src.engine.detection.redundancy.request_detection import RQ1Detector
from src.engine.evaluation.units import agent_message_indices, model_message_id
from src.engine.modeling.observation.records import (
    PendingCall,
    ReplayEvent,
    TraceBundle,
)

TID = "t"
A_PATH = "/repo/a.py"
READ_INPUT = {"file_path": A_PATH}
DEFAULT_SCOPE = ("host", "run", TID, "actor-1", 0)
C26_ACTOR = "actor-1"
HOST_CAPABILITIES = frozenset(
    {"pre_tool_deny", "prompt_context", "in_flight_cancel"}
)


def _call(call_id: str, name: str, arguments: dict, *, message_index: int):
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


def _governor(session, policy, *, balance=None, audit_jsonl_path=None):
    return OnlineGovernor(
        session,
        policy=policy,
        host_capabilities=HOST_CAPABILITIES,
        balance=balance if balance is not None else LightweightBalanceLoop(),
        audit_jsonl_path=audit_jsonl_path,
        scope=DEFAULT_SCOPE,
    )


def _repeat_read_trace(reads: int = 4) -> TraceBundle:
    calls = tuple(
        _call(f"r{index}", "Read", dict(READ_INPUT), message_index=index - 1)
        for index in range(1, reads + 1)
    )
    events = [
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
    return _trace(calls, events)


def _single_read_trace() -> TraceBundle:
    calls = (_call("r1", "Read", dict(READ_INPUT), message_index=0),)
    events = (
        _event(
            "prompt", 0, "message", role="user", origin="human",
            content="Read a.py.",
        ),
        _event(
            "r1-call", 1, "tool_call", call_id="r1",
            tool_name_raw="Read", arguments=dict(READ_INPUT),
            argument_status="valid",
        ),
        _event(
            "r1-result", 2, "tool_result", call_id="r1",
            content="line\n" * 10, status="success",
            result_status="complete",
        ),
    )
    return _trace(calls, events)


def _index(trace: TraceBundle):
    return (
        {call.call_id: call for call in trace.calls},
        {event.event_id: event for event in trace.events},
    )


def _good_flags(**overrides):
    flags = {
        "authorized": True, "recoverable": True, "effects_safe": True,
        "unchanged": True, "no_new_diagnostics": True, "explicit_repeat": False,
        "fresh_required": False, "uncertain_commit": False,
        "requires_new_effect": False, "deterministic_failure": False,
        "direct_feedback": False, "transient_fault": False,
        "diagnostics_equivalent": False, "visible": True, "transport": True,
    }
    flags.update(overrides)
    return flags


def _result_facts(call: PendingCall):
    digest = canonical_request_digest(call)
    assert digest is not None
    return {
        "target": A_PATH, "selector": "read", "operation": "file_read",
        "digest": digest, "ref": "ref-1", "status": "success",
        "actor": C26_ACTOR, "epoch": 0,
        "expires_at": time.time() + 3600.0, "ranges": [[0, 9]],
        "complete": True, "truncated": False, "inputs": [],
        "input_coverage": True, "source_id": "src-1",
    }


def _prep_facts(producer: str):
    return {
        "target": A_PATH, "selector": "read", "operation": "file_read",
        "producer": producer, "required": [[0, 9]], "source_id": "src-1",
        "flags": _good_flags(),
    }


def _ack_all(governor: OnlineGovernor, delivery_id: str, prefix: str):
    assert governor.ack(delivery_id, stage="written", evidence_id=f"{prefix}:w")
    assert governor.ack(delivery_id, stage="host_applied", evidence_id=f"{prefix}:h")
    assert governor.ack(delivery_id, stage="model_visible", evidence_id=f"{prefix}:m")


def _hit(subtype: str, *, stage: str = "post", call_id: str = "c1"):
    normalized = normalize_hit_to_subtype(subtype_override=subtype)
    assert normalized is not None
    return DetectionHit(
        unit_id="u1", node_id="node:u1", call_id=call_id, subtype=normalized,
        kind="test:v1", category="test", decided_by="structural",
        rationale="test rationale", stage=stage,
    )


def _first_deny(monkeypatch, *, audit_jsonl_path=None):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace(reads=4)
    policy = OnlinePolicyConfig()
    governor = _governor(
        _session(trace, policy), policy, audit_jsonl_path=audit_jsonl_path
    )
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    governor.handle_pre_tool_call(
        turn_id="turn-1", attempt_id="attempt-r1", call=calls["r1"],
        event=events["r1-call"], tool_name="Read", tool_input=dict(READ_INPUT),
        cwd="/repo", is_final_deliverable=False, path_platform="posix",
    )
    governor.handle_post_tool_result(
        turn_id="turn-1", event=events["r1-result"], call_succeeded=True,
        tool_name="Read", proof_facts=_result_facts(calls["r1"]),
    )
    proof = governor.build_pre_proof(
        attempt_id="attempt-r2", call=calls["r2"],
        facts=_prep_facts("attempt-r1"),
    )
    assert proof is not None
    decision = governor.handle_pre_tool_call(
        turn_id="turn-1", attempt_id="attempt-r2", call=calls["r2"],
        event=events["r2-call"], tool_name="Read", tool_input=dict(READ_INPUT),
        cwd="/repo", is_final_deliverable=False, pre_proof=proof,
        path_platform="posix",
    )
    return governor, calls, events, decision


def test_pre_deny_telemetry_counts_injection_only_after_real_receipts(
    monkeypatch, tmp_path
):
    audit_path = tmp_path / "audit.jsonl"
    governor, _calls, events, first = _first_deny(
        monkeypatch, audit_jsonl_path=audit_path
    )
    audit = first.audit
    assert first.action is InterventionAction.BLOCK_PRE
    assert first.payload is not None
    assert audit.event_family == "redundancy"
    # The legacy diagnostic string stays compatible; the structured detail is
    # additive and derived from the real BalanceDecision.
    assert audit.balance_decision == "block_first"
    assert audit.balance_decision_detail == {
        "verdict": "block",
        "rule": "block_first",
        "reason": first.balance.reason,
    }
    assert audit.actor == "actor-1"
    assert audit.target_key is not None
    assert "a.py" not in audit.target_key and "/repo" not in audit.target_key
    assert audit.trigger_step_seq == events["r2-call"].order_key[0]
    assert audit.turn_ordinal == 1
    assert audit.hook_latency_ms is not None and audit.hook_latency_ms >= 0
    assert audit.hook_latency_interval
    assert audit.non_execution_proven is None
    # Proposed, not sent: no injected characters may be counted yet.
    assert audit.injection_status == "proposed"
    assert audit.proposed_chars == len(first.payload.message)
    assert audit.proposed_tokens_est is not None
    assert audit.proposed_tokens_est > 0
    assert audit.injected_chars is None
    assert audit.injected_tokens_est is None

    delivery_id = first.payload.delivery_id
    # Receipts alone cannot settle a denial without proof of non-execution.
    _ack_all(governor, delivery_id, "r2")
    assert delivery_id not in governor.effective_blocks
    assert audit.injected_chars is None
    assert audit.injection_status == "proposed"

    assert governor.settle_unstarted(
        attempt_id="attempt-r2", reason="host_denied",
        evidence_id="r2:settle",
    )
    assert delivery_id in governor.effective_blocks
    assert audit.non_execution_proven is True
    assert audit.injection_status == "sent"
    assert audit.injected_chars == len(first.payload.message)
    assert audit.injected_tokens_est == audit.proposed_tokens_est

    rows = [
        json.loads(line)
        for line in audit_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    delivery_rows = [r for r in rows if r.get("delivery_id") == delivery_id]
    assert delivery_rows
    assert all(r["balance_decision"] == "block_first" for r in delivery_rows)
    assert all(r["event_family"] == "redundancy" for r in delivery_rows)
    assert delivery_rows[0]["injected_chars"] is None
    assert delivery_rows[-1]["injection_status"] == "sent"
    assert delivery_rows[-1]["injected_chars"] == len(first.payload.message)
    assert delivery_rows[-1]["non_execution_proven"] is True


def test_unproven_non_execution_is_not_fabricated(monkeypatch):
    governor, _calls, _events, first = _first_deny(monkeypatch)
    audit = first.audit

    assert governor.settle_unstarted(
        attempt_id="attempt-r2", reason="timeout", evidence_id="late"
    ) is False
    # A timeout is not proof of non-execution; nothing may be guessed.
    assert audit.non_execution_proven is None
    assert audit.injected_chars is None
    assert audit.injection_status == "proposed"

    # Real execution contradicts the refusal and must clear a counted injection.
    assert governor.observe_start(
        attempt_id="attempt-r2", evidence_id="start-r2"
    )
    assert audit.non_execution_proven is False
    assert audit.injected_chars is None
    assert audit.injected_tokens_est is None


def test_event_families_and_undetermined_fields_stay_unknown(monkeypatch):
    policy = OnlinePolicyConfig()
    governor = _governor(_session(_single_read_trace(), policy), policy)

    f4 = governor.evaluate_in_flight_cancel(
        turn_id="turn-1", call_id="missing",
        hit=_hit("F.4", stage="post"), has_live_handle=False,
    )
    assert f4.audit.event_family == "inefficiency"
    assert f4.audit.target_key is None
    assert f4.audit.trigger_step_seq is None
    assert f4.audit.hook_latency_ms is not None and f4.audit.hook_latency_ms >= 0
    assert f4.audit.injection_status == "proposed"
    assert f4.audit.injected_chars is None

    e2 = governor.evaluate_in_flight_cancel(
        turn_id="turn-1", call_id="missing",
        hit=_hit("E.2", stage="post"), has_live_handle=False,
    )
    assert e2.audit.event_family == "intent_drift"

    a1 = governor.evaluate_in_flight_cancel(
        turn_id="turn-1", call_id="missing",
        hit=_hit("A.1", stage="post"), has_live_handle=False,
    )
    assert a1.audit.event_family == "redundancy"


def test_post_guide_injection_is_proposed_then_sent_on_convergence(
    monkeypatch
):
    trace = _single_read_trace()
    policy = OnlinePolicyConfig()
    governor = _governor(_session(trace, policy), policy)
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    governor.handle_pre_tool_call(
        turn_id="turn-1", attempt_id="attempt-r1", call=calls["r1"],
        event=events["r1-call"], tool_name="Read", tool_input=dict(READ_INPUT),
        cwd="/repo", is_final_deliverable=False, path_platform="posix",
    )

    verdict = RedundancyVerdict(
        "REDUNDANT", ["tool-execution:t:attempt-r1"],
        category="low_efficiency", kind="detour:v1",
        rationale="took an unnecessary detour",
    )
    monkeypatch.setattr(
        online_engine, "compute_structural_facts", lambda *a, **k: {}
    )
    monkeypatch.setattr(
        online_engine, "compute_ineff_verdicts",
        lambda *a, **k: {"tool-execution:t:attempt-r1": verdict},
    )
    guided = governor.handle_post_tool_result(
        turn_id="turn-1", event=events["r1-result"], call_succeeded=True,
        tool_name="Read", proof_facts=_result_facts(calls["r1"]),
    )[0]
    audit = guided.audit
    assert guided.action is InterventionAction.GUIDE_POST
    assert guided.payload is not None
    assert audit.event_family == "inefficiency"
    assert audit.target_key is not None
    assert "/repo" not in audit.target_key and "a.py" not in audit.target_key
    assert audit.trigger_step_seq == events["r1-result"].order_key[0]
    assert audit.injection_status == "proposed"
    assert audit.proposed_chars == len(guided.payload.message)
    assert audit.injected_chars is None
    assert audit.non_execution_proven is None

    delivery_id = guided.payload.delivery_id
    assert governor.ack(delivery_id, stage="written", evidence_id="f4:w")
    assert audit.injected_chars is None
    assert governor.ack(delivery_id, stage="host_applied", evidence_id="f4:h")
    assert audit.injected_chars is None
    assert governor.ack(delivery_id, stage="model_visible", evidence_id="f4:m")
    assert delivery_id in governor.delivered_prompts
    assert audit.injection_status == "sent"
    assert audit.injected_chars == len(guided.payload.message)
    assert audit.injected_tokens_est == audit.proposed_tokens_est
    assert audit.injected_tokens_est is not None
    assert audit.injected_tokens_est > 0
