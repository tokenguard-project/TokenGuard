"""Three-layer parity and isolation tests for the online detection session.

Everything here is offline: no provider is available, every detector runs in
``structure-only`` mode, and the two counting-provider tests assert that the
ablation arms never touch a provider at all.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.detection.redundancy import fixes_1126d, kinds, online_engine
from src.engine.detection.redundancy import structural_facts as sf
from src.engine.detection.redundancy.completion_detection import (
    judge_completed_graph,
)
from src.engine.detection.redundancy.contracts import validate_locator_verdict
from src.engine.detection.redundancy.ineff_rules import (
    INEFF_DETECTOR_ORDER,
    compute_ineff_verdicts,
)
from src.engine.detection.redundancy.ineff_semantic_verifier import (
    SemanticResult,
    verify_reply,
)
from src.engine.detection.redundancy.judge import RedundancyVerdict
from src.engine.detection.redundancy.online_engine import (
    DetectionHit,
    OnlineDetectionSession,
    _is_online_readonly_shell_command,
)
from src.engine.detection.redundancy.online_policy import (
    AblationArm,
    BehaviorMajorClass,
    NormalizedSubtype,
    OnlinePolicyConfig,
    normalize_hit_to_subtype,
)
from src.engine.detection.redundancy.provider_runtime import DetectorPrediction
from src.engine.detection.redundancy.request_detection import RQ1Detector
from src.engine.evaluation.replay import ReplayState, replay_trace
from src.engine.evaluation.trace import PendingCall, ReplayEvent, TraceBundle
from src.engine.evaluation.units import agent_message_indices, model_message_id
from src.engine.modeling.graph.direct_agent import DirectAgentGraphBuilder
from src.engine.modeling.graph.edges import CausalGraph
from src.engine.modeling.graph.nodes import BehaviorNode
from src.engine.modeling.graph.queries import GraphIndex
from src.engine.semantics import shell_words

TID = "t"


# -- fixtures ---------------------------------------------------------------


def _call(
    call_id: str,
    name: str,
    arguments: dict,
    *,
    message_index: int,
    call_index: int = 0,
    batch_id: str | None = None,
) -> PendingCall:
    return PendingCall(
        trace_id=TID,
        call_id=call_id,
        original_call_id=None,
        message_index=message_index,
        call_index=call_index,
        tool_name_raw=name,
        arguments_raw=json.dumps(arguments),
        arguments=arguments,
        argument_status="valid",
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


def _ordered(trace: TraceBundle) -> list[ReplayEvent]:
    return sorted(trace.events, key=lambda event: (event.order_key, event.event_id))


def _message_units(trace: TraceBundle) -> dict[str, str]:
    return {
        event_id: model_message_id(trace.trace_id, index)
        for event_id, index in agent_message_indices(trace, strict=False).items()
    }


def _behavior_node(
    node_id: str,
    kind: str,
    *,
    call_id: str,
    when_start: float,
    observation: str | None = None,
) -> BehaviorNode:
    keys = {"call_id": call_id, "session_id": TID}
    if observation is not None:
        keys["evidence_observation"] = observation
    return BehaviorNode(
        node_id=node_id,
        kind=kind,
        node_mode="normalized",
        what=kind,
        entity_keys=keys,
        source_refs=[],
        when_start=when_start,
        when_end=when_start,
        session_id=TID,
    )


def _graph(*nodes: BehaviorNode) -> CausalGraph:
    graph = CausalGraph()
    for node in nodes:
        graph.add_node(node)
    return graph


def _redundant(
    kind: str,
    node_id: str,
    *,
    category: str = "low_efficiency",
    rationale: str = "synthetic",
) -> RedundancyVerdict:
    return RedundancyVerdict(
        "REDUNDANT", [node_id], category=category, kind=kind, rationale=rationale
    )


def _hit(
    unit_id: str,
    subtype: str,
    kind: str,
    *,
    stage: str = "post",
    decided_by: str = "structural",
    category: str = "low_efficiency",
) -> DetectionHit:
    return DetectionHit(
        unit_id=unit_id,
        node_id=f"node:{unit_id}",
        call_id=unit_id,
        subtype=NormalizedSubtype(
            policy_subtype=subtype,
            raw_subtype=subtype,
            major_class=BehaviorMajorClass.LOW_EFFICIENCY,
        ),
        kind=kind,
        category=category,
        decided_by=decided_by,
        rationale="synthetic",
        stage=stage,
    )


def _session(
    trace: TraceBundle,
    *,
    policy: OnlinePolicyConfig | None = None,
    detector: RQ1Detector | None = None,
    intent_provider: object | None = None,
) -> OnlineDetectionSession:
    return OnlineDetectionSession(
        offline_graph_context(trace),
        session_id=trace.trace_id,
        policy=policy,
        detector=detector,
        intent_provider=intent_provider,
        message_units=_message_units(trace),
    )


def _drive(session: OnlineDetectionSession, trace: TraceBundle) -> dict[str, object]:
    """Feed every event in order; return the call-time results by call id."""

    calls = {call.call_id: call for call in trace.calls}
    results = {}
    for event in _ordered(trace):
        if event.kind == "tool_call":
            result = session.predict_pre_tool(calls[event.call_id], event)
            results[event.call_id] = result
            session.commit_tool_call(calls[event.call_id], event)
        elif event.kind == "tool_result":
            session.on_post_tool_result(event)
        else:
            session.on_lifecycle_event(event)
    return results


def _repeat_read_trace() -> TraceBundle:
    """Read, identical read (Rule①), write, read again."""

    calls = (
        _call("r1", "Read", {"file_path": "/repo/a.py"}, message_index=0),
        _call("r2", "Read", {"file_path": "/repo/a.py"}, message_index=1),
        _call(
            "w1",
            "Write",
            {"file_path": "/repo/a.py", "content": "new\n"},
            message_index=2,
        ),
        _call("r3", "Read", {"file_path": "/repo/a.py"}, message_index=3),
    )
    read = {"file_path": "/repo/a.py"}
    events = (
        _event(
            "prompt", 0, "message", role="user", origin="human",
            content="Read, write, read.",
        ),
        _event(
            "r1-call", 1, "tool_call", call_id="r1", tool_name_raw="Read",
            arguments=read, argument_status="valid",
        ),
        _event(
            "r1-result", 2, "tool_result", call_id="r1",
            content="line\n" * 10, status="success", result_status="complete",
        ),
        _event(
            "r2-call", 3, "tool_call", call_id="r2", tool_name_raw="Read",
            arguments=read, argument_status="valid",
        ),
        _event(
            "r2-result", 4, "tool_result", call_id="r2",
            content="line\n" * 10, status="success", result_status="complete",
        ),
        _event(
            "w1-call", 5, "tool_call", call_id="w1", tool_name_raw="Write",
            arguments={"file_path": "/repo/a.py", "content": "new\n"},
            argument_status="valid",
        ),
        _event(
            "w1-result", 6, "tool_result", call_id="w1",
            content="ok", status="success", result_status="complete",
        ),
        _event(
            "r3-call", 7, "tool_call", call_id="r3", tool_name_raw="Read",
            arguments=read, argument_status="valid",
        ),
        _event(
            "r3-result", 8, "tool_result", call_id="r3",
            content="new\n", status="success", result_status="complete",
        ),
    )
    return _trace(calls, events)


def _unit_of(graph, node_id: str) -> str:
    node = graph.nodes[node_id]
    keys = node.entity_keys or {}
    if node.kind in {"tool_execution", "tool_result"}:
        return str(keys.get("call_id") or node_id)
    if node.kind == "llm_decision":
        return str(keys.get("agent_message_unit") or node_id)
    return node_id


# Test-owned producer order and versioned-kind map.  Deliberately literal
# instead of importing DETECTOR_ORDER: a production reorder or a suffix-strip
# regression must surface as a failure rather than silently redefining the
# expectation.
_EXPECTED_KIND_PRODUCER = {
    "repetition_read:v1": "repetition_read",
    "verification_gap:v1": "verification_gap",
    "blind_retry:v1": "blind_retry",
    "zero_info_undo:v1": "zero_info_undo",
    "zero_info_repeat:v1": "zero_info_repeat",
    "idle_loop:v1": "idle_loop",
    "web_repeat:v1": "web_repeat",
    "contract_violation:v1": "contract_violation",
    "contract_violation_stale:v1": "contract_violation",
    "contract_violation_same_premise:v1": "contract_violation",
    "replace_mismatch:v1": "replace_mismatch",
    "noop_write:v1": "noop_write",
    "poll_repeat:v1": "poll_repeat",
    "search_seen:v1": "search_seen",
    "reply_repeat:v1": "reply_repeat",
    "reply_repeat:v2": "reply_repeat",
    "reply_repeat:v3": "reply_conditions",
    "subagent_task_repeat:v1": "subagent_task_repeat",
    "create_existing:v1": "create_existing",
    "known_premise:v1": "known_premise",
    "overfetch:v1": "overfetch",
    "oversplit:v1": "oversplit",
    "subagent_overdispatch:v1": "subagent_overdispatch",
    "detour:v1": "detour",
    "unverified_claim:v1": "unverified_claim",
}
_EXPECTED_PRODUCER_ORDER = (
    "repetition_read",
    "verification_gap",
    "blind_retry",
    "zero_info_undo",
    "zero_info_repeat",
    "idle_loop",
    "d1_lines",
    "web_repeat",
    "contract_violation",
    "repeated_replace_anchor",
    "replace_mismatch",
    "noop_write",
    "poll_repeat",
    "search_seen",
    "reply_repeat",
    "subagent_task_repeat",
    "create_existing",
    "write_read_back",
    "known_premise",
    "reply_conditions",
    "wrapper_configuration_retry",
    "rejected_shell_syntax",
    "duplicate_function",
    "reuse_missed",
    "detour",
    "overfetch",
    "oversplit",
    "subagent_overdispatch",
    "ask_findable",
    "unverified_claim",
)


def _expected_action_class(graph, node_id: str) -> str | None:
    """Test-owned re-derivation of a node's action class (EN04)."""

    node = graph.nodes.get(node_id)
    if node is None:
        return None
    keys = node.entity_keys or {}
    observation = keys.get("evidence_observation")
    if observation:
        return str(observation)
    if node.kind != "tool_result":
        return None
    call_id = keys.get("call_id")
    session_id = node.session_id or keys.get("session_id")
    if not call_id or not session_id:
        return None
    executions = [
        other
        for other in graph.nodes.values()
        if other.kind == "tool_execution"
        and (other.entity_keys or {}).get("call_id") == call_id
        and (other.session_id or (other.entity_keys or {}).get("session_id"))
        == session_id
    ]
    if len(executions) != 1:
        return None
    return (executions[0].entity_keys or {}).get("evidence_observation")


def _expected_final_units(graph, judgment, ineff):
    """The same one-hit-per-unit attribution the session must produce."""

    def ordered(verdicts):
        def key(item):
            node_id, verdict = item
            node = graph.nodes.get(node_id)
            producer = _EXPECTED_KIND_PRODUCER.get(verdict.kind)
            rank = (
                _EXPECTED_PRODUCER_ORDER.index(producer)
                if producer in _EXPECTED_PRODUCER_ORDER
                else len(_EXPECTED_PRODUCER_ORDER)
            )
            return (rank, node.when_start if node is not None else float("inf"), node_id)

        return sorted(verdicts.items(), key=key)

    hits: dict[str, tuple[str, str | None, str]] = {}
    decided_by = {
        node_id: layer
        for node_id, (_verdict, layer) in judgment.resolved.items()
    }
    redundant = {
        node_id: verdict
        for node_id, (verdict, _layer) in judgment.resolved.items()
        if verdict.verdict == "REDUNDANT"
    }
    for node_id, verdict in ordered(redundant):
        subtype = normalize_hit_to_subtype(
            kind=verdict.kind,
            category=verdict.category,
            decided_by=decided_by[node_id],
            rationale=verdict.rationale,
            action_class=_expected_action_class(graph, node_id),
        )
        if subtype is None:
            continue
        hits.setdefault(
            _unit_of(graph, node_id),
            (subtype.policy_subtype, verdict.kind, decided_by[node_id]),
        )
    for node_id, verdict in ordered(ineff):
        subtype = normalize_hit_to_subtype(
            kind=verdict.kind,
            category=verdict.category,
            decided_by="structural",
            rationale=verdict.rationale,
            action_class=_expected_action_class(graph, node_id),
        )
        if subtype is None:
            continue
        hits.setdefault(
            _unit_of(graph, node_id),
            (subtype.policy_subtype, verdict.kind, "structural"),
        )
    return hits


# -- layer 1: request-time parity -------------------------------------------


def test_layer1_pre_call_parity_with_replay_trace(monkeypatch):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace()
    baseline = replay_trace(trace, RQ1Detector(mode="structure-only"))
    session = _session(trace, detector=RQ1Detector(mode="structure-only"))

    call_results = _drive(session, trace)

    assert set(call_results) == {call.call_id for call in trace.calls}
    assert any(record.prediction.predicted for record in baseline.predictions)
    action_classes = {
        call.call_id: ("file_read" if call.tool_name_raw == "Read" else None)
        for call in trace.calls
    }

    for record in baseline.predictions:
        prediction = record.prediction
        result = call_results[record.call_id]
        assert result.skipped_by_policy is False
        assert result.prediction is not None
        assert (
            result.prediction.predicted,
            result.prediction.verdict,
            result.prediction.kind,
            result.prediction.category,
            result.prediction.decided_by,
        ) == (
            prediction.predicted,
            prediction.verdict,
            prediction.kind,
            prediction.category,
            prediction.decided_by,
        )

        expected = normalize_hit_to_subtype(
            kind=prediction.kind,
            category=prediction.category,
            decided_by=prediction.decided_by,
            rationale=prediction.rationale,
            action_class=action_classes[record.call_id],
        )
        if expected is None:
            assert result.hit is None
        else:
            assert result.hit is not None
            assert result.hit.subtype == expected
            assert result.hit.stage == "pre"
            assert result.hit.unit_id == record.call_id
            assert result.hit.call_id == record.call_id

    rule1 = [r for r in baseline.predictions if r.prediction.decided_by == "rule1"]
    assert [r.call_id for r in rule1] == ["r2"]
    hit = call_results["r2"].hit
    assert hit is not None
    assert hit.subtype.policy_subtype == "A.1"

    pre_timings = [t for t in session.step_timings if t.stage == "pre"]
    assert [t.step_id for t in pre_timings] == ["r1", "r2", "w1", "r3"]
    assert [t.hit_detected for t in pre_timings] == [False, True, False, False]


# -- layer 2: completed-graph parity ----------------------------------------


def test_layer2_completed_graph_parity_with_offline_judge(monkeypatch):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace()
    session = _session(trace, detector=RQ1Detector(mode="structure-only"))
    _drive(session, trace)

    final = session.finalize(provider=None, mode="structure-only")
    assert final.completion_judgment is not None

    state = ReplayState(trace)
    for event in _ordered(trace):
        state.observe(event)
    graph, _actions = state.full_graph()
    judgment = judge_completed_graph(
        trace.trace_id, graph, provider=None, mode="structure-only"
    )
    ineff = compute_ineff_verdicts(graph, existing=judgment.facts)

    expected = _expected_final_units(graph, judgment, ineff)
    actual = {
        unit: (hit.subtype.policy_subtype, hit.kind, hit.decided_by)
        for unit, hit in final.final_hits_by_unit.items()
    }
    assert actual == expected
    assert final.ineff_verdicts == ineff
    assert final.step_timings[-1].stage == "finalize"


# -- P0-3: pre-deny isolation -----------------------------------------------


def test_pre_deny_edit_is_not_observed_and_cannot_invalidate_a_read():
    calls = (
        _call(
            "edit",
            "Edit",
            {"file_path": "/repo/a.py", "old_string": "a", "new_string": "b"},
            message_index=0,
        ),
        _call("read", "Read", {"file_path": "/repo/a.py"}, message_index=1),
    )
    events = (
        _event(
            "prompt", 0, "message", role="user", origin="human",
            content="Change a.py, then read it.",
        ),
        _event(
            "edit-call", 1, "tool_call", call_id="edit", tool_name_raw="Edit",
            arguments={
                "file_path": "/repo/a.py", "old_string": "a", "new_string": "b",
            },
            argument_status="valid",
        ),
        _event(
            "read-call", 2, "tool_call", call_id="read", tool_name_raw="Read",
            arguments={"file_path": "/repo/a.py"}, argument_status="valid",
        ),
        _event(
            "read-result", 3, "tool_result", call_id="read",
            content="a\n", status="success", result_status="complete",
        ),
    )
    trace = _trace(calls, events)
    session = _session(trace, detector=RQ1Detector(mode="structure-only"))

    session.on_lifecycle_event(events[0])
    edit_result = session.predict_pre_tool(calls[0], events[1])
    assert edit_result.hit is None
    session.commit_tool_call(
        calls[0], events[1], denied_before_start=True, deny_reason="policy: no write",
    )

    # A late denied receipt must be ignored, never observed as a failure.
    delta = session.on_post_tool_result(
        _event(
            "edit-denied", 2, "tool_result", call_id="edit",
            content="permission denied", status="error",
            result_status="complete",
        )
    )
    assert (delta.added, delta.revoked, delta.replaced) == ((), (), ())

    read_result = session.predict_pre_tool(calls[1], events[2])
    assert read_result.prediction is not None
    assert read_result.prediction.predicted is False
    assert read_result.hit is None

    session.commit_tool_call(calls[1], events[2])
    session.on_post_tool_result(events[3])
    final = session.finalize()

    assert "tool-execution:t:edit" not in final.graph.nodes
    assert not any(
        node.kind == "tool_result"
        and (node.entity_keys or {}).get("call_id") == "edit"
        for node in final.graph.nodes.values()
    )
    denied = final.denied_attempts["edit"]
    assert denied.deny_reason == "policy: no write"
    assert denied.tool_name == "Edit"
    assert denied.denied_before_start is True


def test_pre_deny_bash_retry_is_not_a_failed_execution():
    calls = (
        _call("bash1", "Bash", {"command": "pytest -q"}, message_index=0),
        _call("bash2", "Bash", {"command": "pytest -q"}, message_index=1),
    )
    events = (
        _event(
            "prompt", 0, "message", role="user", origin="human",
            content="Run the tests.",
        ),
        _event(
            "bash1-call", 1, "tool_call", call_id="bash1",
            tool_name_raw="Bash", arguments={"command": "pytest -q"},
            argument_status="valid",
        ),
        _event(
            "bash2-call", 2, "tool_call", call_id="bash2",
            tool_name_raw="Bash", arguments={"command": "pytest -q"},
            argument_status="valid",
        ),
        _event(
            "bash2-result", 3, "tool_result", call_id="bash2",
            content="1 passed", status="success", result_status="complete",
        ),
    )
    trace = _trace(calls, events)
    session = _session(trace, detector=RQ1Detector(mode="structure-only"))

    session.on_lifecycle_event(events[0])
    session.predict_pre_tool(calls[0], events[1])
    session.commit_tool_call(
        calls[0],
        events[1],
        denied_before_start=True,
        deny_reason="policy: approval required",
    )
    retry = session.predict_pre_tool(calls[1], events[2])
    assert retry.prediction is not None
    assert retry.prediction.predicted is False
    assert retry.hit is None
    session.commit_tool_call(calls[1], events[2])
    session.on_post_tool_result(events[3])
    final = session.finalize()

    assert "tool-execution:t:bash1" not in final.graph.nodes
    assert not any(
        edge.edge_type == "feedback" for edge in final.graph.edges.values()
    )
    executions = [
        node
        for node in final.graph.nodes.values()
        if node.kind == "tool_execution"
    ]
    assert [node.node_id for node in executions] == ["tool-execution:t:bash2"]


def test_parallel_calls_accept_reverse_result_completion_order():
    calls = (
        _call(
            "a", "Read", {"file_path": "/repo/a.py"},
            message_index=0, batch_id="batch-1",
        ),
        _call(
            "b", "Read", {"file_path": "/repo/b.py"},
            message_index=0, call_index=1, batch_id="batch-1",
        ),
    )
    events = (
        _event(
            "prompt", 0, "message", role="user", origin="human",
            content="Read both files in parallel.",
        ),
        _event(
            "a-call", 1, "tool_call", call_id="a", tool_name_raw="Read",
            arguments={"file_path": "/repo/a.py"}, argument_status="valid",
            batch_id="batch-1",
        ),
        _event(
            "b-call", 2, "tool_call", call_id="b", tool_name_raw="Read",
            arguments={"file_path": "/repo/b.py"}, argument_status="valid",
            batch_id="batch-1",
        ),
        # b finishes first even though a was requested first.
        _event(
            "b-result", 3, "tool_result", call_id="b",
            content="b\n", status="success", result_status="complete",
        ),
        _event(
            "a-result", 4, "tool_result", call_id="a",
            content="a\n", status="success", result_status="complete",
        ),
    )
    trace = _trace(calls, events)
    session = _session(trace, detector=RQ1Detector(mode="structure-only"))

    session.on_lifecycle_event(events[0])
    session.predict_pre_tool(calls[0], events[1])
    session.commit_tool_call(calls[0], events[1])
    session.predict_pre_tool(calls[1], events[2])
    session.commit_tool_call(calls[1], events[2])

    first = session.on_post_tool_result(events[3])
    graph = session.finalize().graph
    assert graph.nodes["tool-execution:t:a"].status == "unknown"
    assert graph.nodes["tool-execution:t:b"].status == "completed"
    assert not first.revoked

    second = session.on_post_tool_result(events[4])
    assert not second.revoked
    final = session.finalize()
    assert final.graph.nodes["tool-execution:t:a"].status == "completed"
    assert final.graph.nodes["tool-execution:t:b"].status == "completed"
    results = {
        node.entity_keys.get("call_id"): node
        for node in final.graph.nodes.values()
        if node.kind == "tool_result"
    }
    assert set(results) == {"a", "b"}


# -- P0-4: non-monotonic deltas and D.1 backtracking ------------------------


def test_post_delta_replaces_an_earlier_f_hit_with_a_later_ad_hit(monkeypatch):
    calls = (
        _call("c1", "Read", {"file_path": "/repo/a.py"}, message_index=0),
        _call("c2", "Read", {"file_path": "/repo/b.py"}, message_index=1),
    )
    events = (
        _event(
            "prompt", 0, "message", role="user", origin="human",
            content="Read both files.",
        ),
        _event(
            "c1-call", 1, "tool_call", call_id="c1", tool_name_raw="Read",
            arguments={"file_path": "/repo/a.py"}, argument_status="valid",
        ),
        _event(
            "c1-result", 2, "tool_result", call_id="c1",
            content="a\n", status="success", result_status="complete",
        ),
        _event(
            "c2-call", 3, "tool_call", call_id="c2", tool_name_raw="Read",
            arguments={"file_path": "/repo/b.py"}, argument_status="valid",
        ),
        _event(
            "c2-result", 4, "tool_result", call_id="c2",
            content="b\n", status="success", result_status="complete",
        ),
    )
    trace = _trace(calls, events)
    session = _session(trace, detector=RQ1Detector(mode="structure-only"))
    session.on_lifecycle_event(events[0])
    session.predict_pre_tool(calls[0], events[1])
    session.commit_tool_call(calls[0], events[1])

    f2 = RedundancyVerdict(
        "REDUNDANT",
        ["tool-execution:t:c1"],
        category="low_efficiency",
        kind="oversplit:v1",
        rationale="test-f2",
    )
    b1 = RedundancyVerdict(
        "REDUNDANT",
        ["tool-execution:t:c1"],
        category="idle_loop",
        kind="zero_info_undo:v1",
        rationale="test-b1",
    )
    state = {"calls": 0}

    def fake_structural(graph, detectors=None, **kwargs):
        state["calls"] += 1
        return {} if state["calls"] == 1 else {"tool-execution:t:c1": b1}

    def fake_ineff(graph, existing=None, detectors=None, **kwargs):
        return {"tool-execution:t:c1": f2} if state["calls"] == 1 else {}

    monkeypatch.setattr(
        online_engine, "compute_structural_facts", fake_structural
    )
    monkeypatch.setattr(
        online_engine, "compute_ineff_verdicts", fake_ineff
    )

    first = session.on_post_tool_result(events[2])
    assert [(hit.unit_id, hit.subtype.policy_subtype) for hit in first.added] == [
        ("c1", "F.2")
    ]
    assert first.revoked == ()
    assert first.replaced == ()

    session.predict_pre_tool(calls[1], events[3])
    session.commit_tool_call(calls[1], events[3])
    second = session.on_post_tool_result(events[4])
    assert second.added == ()
    assert second.revoked == ()
    assert len(second.replaced) == 1
    old, new = second.replaced[0]
    assert old.subtype.policy_subtype == "F.2"
    assert new.subtype.policy_subtype == "B.1"
    assert old.unit_id == new.unit_id == "c1"

    # A repeated event never re-emits the same unit.
    duplicate = session.on_post_tool_result(events[4])
    assert (duplicate.added, duplicate.revoked, duplicate.replaced) == ((), (), ())


def test_unknown_verdict_shape_is_skipped_without_crashing(monkeypatch):
    calls = (
        _call("c1", "Read", {"file_path": "/repo/a.py"}, message_index=0),
    )
    events = (
        _event(
            "prompt", 0, "message", role="user", origin="human",
            content="Read a.py.",
        ),
        _event(
            "c1-call", 1, "tool_call", call_id="c1", tool_name_raw="Read",
            arguments={"file_path": "/repo/a.py"}, argument_status="valid",
        ),
        _event(
            "c1-result", 2, "tool_result", call_id="c1",
            content="a\n", status="success", result_status="complete",
        ),
    )
    trace = _trace(calls, events)
    session = _session(trace, detector=RQ1Detector(mode="structure-only"))
    session.on_lifecycle_event(events[0])
    session.predict_pre_tool(calls[0], events[1])
    session.commit_tool_call(calls[0], events[1])

    unknown = RedundancyVerdict(
        "REDUNDANT",
        ["tool-execution:t:c1"],
        category="mystery",
        kind="mystery:v9",
        rationale="no paper small type",
    )
    monkeypatch.setattr(
        online_engine,
        "compute_structural_facts",
        lambda *args, **kwargs: {"tool-execution:t:c1": unknown},
    )
    monkeypatch.setattr(
        online_engine, "compute_ineff_verdicts", lambda *args, **kwargs: {}
    )

    delta = session.on_post_tool_result(events[2])
    assert (delta.added, delta.revoked, delta.replaced) == ((), (), ())
    assert session.step_timings[-1].hit_detected is False


def test_post_delta_reports_d1_backtracking_a_prior_write():
    calls = (
        _call(
            "w1", "Write", {"file_path": "/repo/a.py", "content": "first"},
            message_index=0,
        ),
        _call(
            "w2", "Write", {"file_path": "/repo/a.py", "content": "second"},
            message_index=1,
        ),
    )
    write1 = {"file_path": "/repo/a.py", "content": "first"}
    write2 = {"file_path": "/repo/a.py", "content": "second"}
    events = (
        _event(
            "prompt", 0, "message", role="user", origin="human",
            content="Write the file twice.",
        ),
        _event(
            "w1-call", 1, "tool_call", call_id="w1", tool_name_raw="Write",
            arguments=write1, argument_status="valid",
        ),
        _event(
            "w1-result", 2, "tool_result", call_id="w1",
            content="done", status="success", result_status="complete",
        ),
        _event(
            "w2-call", 3, "tool_call", call_id="w2", tool_name_raw="Write",
            arguments=write2, argument_status="valid",
        ),
        _event(
            "w2-result", 4, "tool_result", call_id="w2",
            content="done", status="success", result_status="complete",
        ),
    )
    trace = _trace(calls, events)
    session = _session(trace, detector=RQ1Detector(mode="structure-only"))

    session.on_lifecycle_event(events[0])
    session.predict_pre_tool(calls[0], events[1])
    session.commit_tool_call(calls[0], events[1])
    session.on_post_tool_result(events[2])

    session.predict_pre_tool(calls[1], events[3])
    session.commit_tool_call(calls[1], events[3])
    delta = session.on_post_tool_result(events[4])

    d1 = [hit for hit in delta.added if hit.subtype.policy_subtype == "D.1"]
    assert [hit.unit_id for hit in d1] == ["w1"]
    assert d1[0].kind == "verification_gap:v1"
    assert d1[0].call_id == "w1"


def test_turn_end_adds_f3_then_revokes_it_after_a_second_dispatch():
    task1 = {"prompt": "Fix the typo", "description": "typo"}
    task2 = {"prompt": "Check the tests", "description": "tests"}
    calls = (
        _call("task1", "Task", task1, message_index=0),
        _call("task2", "Task", task2, message_index=1),
    )
    events = (
        _event(
            "prompt", 0, "message", role="user", origin="human",
            content="Fix the typo in the README.",
        ),
        _event(
            "task1-call", 1, "tool_call", call_id="task1", tool_name_raw="Task",
            arguments=task1, argument_status="valid",
        ),
        _event(
            "task1-result", 2, "tool_result", call_id="task1",
            content="done", status="success", result_status="complete",
        ),
        _event(
            "task2-call", 3, "tool_call", call_id="task2", tool_name_raw="Task",
            arguments=task2, argument_status="valid",
        ),
        _event(
            "task2-result", 4, "tool_result", call_id="task2",
            content="done", status="success", result_status="complete",
        ),
    )
    trace = _trace(calls, events)
    session = _session(trace, detector=RQ1Detector(mode="structure-only"))

    session.on_lifecycle_event(events[0])
    session.predict_pre_tool(calls[0], events[1])
    session.commit_tool_call(calls[0], events[1])
    session.on_post_tool_result(events[2])

    first = session.on_turn_end("turn-1")
    assert [
        (hit.unit_id, hit.subtype.policy_subtype) for hit in first.added
    ] == [("task1", "F.3")]
    assert first.revoked == ()

    session.predict_pre_tool(calls[1], events[3])
    session.commit_tool_call(calls[1], events[3])
    session.on_post_tool_result(events[4])

    second = session.on_turn_end("turn-1")
    assert second.added == ()
    assert [
        (hit.unit_id, hit.subtype.policy_subtype) for hit in second.revoked
    ] == [("task1", "F.3")]


# -- C3: filter first, scope the stage, order by registered producer --------


def test_structural_repetition_read_uses_the_unique_execution_class():
    execution = _behavior_node(
        "tool-execution:t:c1",
        "tool_execution",
        call_id="c1",
        when_start=1.0,
        observation="file_read",
    )
    result = _behavior_node(
        "tool-result:t:r1", "tool_result", call_id="c1", when_start=2.0
    )
    graph = _graph(execution, result)
    verdict = _redundant(
        "repetition_read:v1", result.node_id, category="irrelevant_read"
    )

    assert online_engine.class_for_node(graph, result.node_id) == "file_read"
    hit = online_engine._verdict_hit(
        graph, result.node_id, verdict, decided_by="structural", stage="finalize"
    )
    assert hit is not None
    assert hit.unit_id == "c1"
    assert hit.subtype.policy_subtype == "A.1"
    assert hit.kind == "repetition_read:v1"


@pytest.mark.parametrize("observation", [None, "write", "mystery_observation"])
def test_repetition_read_without_a_known_action_class_is_unmapped(observation):
    execution = _behavior_node(
        "tool-execution:t:c1",
        "tool_execution",
        call_id="c1",
        when_start=1.0,
        observation=observation,
    )
    graph = _graph(execution)
    verdict = _redundant(
        "repetition_read:v1", execution.node_id, category="irrelevant_read"
    )
    rejections: dict[tuple[str, str, str, str], int] = {}

    hits = online_engine._verdict_hits(
        graph,
        {execution.node_id: verdict},
        decided_by="structural",
        stage="post",
        rejections=rejections,
    )

    assert hits == {}
    assert rejections[
        ("post", "structural", "repetition_read:v1", "unmapped")
    ] == 1


def test_class_for_node_rejects_missing_or_ambiguous_executions():
    first = _behavior_node(
        "tool-execution:t:c1",
        "tool_execution",
        call_id="c1",
        when_start=1.0,
        observation="file_read",
    )
    second = _behavior_node(
        "tool-execution:t:c1b",
        "tool_execution",
        call_id="c1",
        when_start=2.0,
        observation="file_read",
    )
    result = _behavior_node(
        "tool-result:t:r1", "tool_result", call_id="c1", when_start=3.0
    )
    assert online_engine.class_for_node(_graph(first, second, result), result.node_id) is None

    orphan = _behavior_node(
        "tool-result:t:orphan", "tool_result", call_id="zzz", when_start=4.0
    )
    assert online_engine.class_for_node(_graph(orphan), orphan.node_id) is None


def test_d1_verdict_on_a_result_node_keeps_the_callers_unit():
    execution = _behavior_node(
        "tool-execution:t:w1", "tool_execution", call_id="w1", when_start=1.0
    )
    result = _behavior_node(
        "tool-result:t:res", "tool_result", call_id="w1", when_start=2.0
    )
    graph = _graph(execution, result)
    verdict = _redundant(
        "verification_gap:v1", result.node_id, category="idle_loop"
    )

    hit = online_engine._verdict_hit(
        graph, result.node_id, verdict, decided_by="structural", stage="finalize"
    )

    assert hit is not None
    assert hit.unit_id == "w1"
    assert hit.subtype.policy_subtype == "D.1"


class _FixedPredictionDetector(RQ1Detector):
    def __init__(self, prediction: DetectorPrediction) -> None:
        super().__init__(mode="structure-only")
        self._prediction = prediction
        self.predict_calls = 0

    def predict(self, graph, pending_call, rule1_state, *, idx=None):
        self.predict_calls += 1
        return self._prediction


def test_pre_call_repetition_read_uses_the_pending_nodes_class():
    calls = (_call("r1", "Read", {"file_path": "/repo/a.py"}, message_index=0),)
    events = (
        _event(
            "prompt", 0, "message", role="user", origin="human",
            content="Read a.py.",
        ),
        _event(
            "r1-call", 1, "tool_call", call_id="r1", tool_name_raw="Read",
            arguments={"file_path": "/repo/a.py"}, argument_status="valid",
        ),
        _event(
            "r1-result", 2, "tool_result", call_id="r1",
            content="a\n", status="success", result_status="complete",
        ),
    )
    trace = _trace(calls, events)
    detector = _FixedPredictionDetector(
        DetectorPrediction(
            call_id="r1",
            verdict="REDUNDANT",
            decided_by="structural",
            predicted=True,
            category="irrelevant_read",
            detector_type="structural",
            rationale="structural: repetition_read",
            kind="repetition_read:v1",
        )
    )
    session = _session(trace, detector=detector)

    session.on_lifecycle_event(events[0])
    result = session.predict_pre_tool(calls[0], events[1])

    assert detector.predict_calls == 1
    assert result.hit is not None
    assert result.hit.subtype.policy_subtype == "A.1"
    assert result.hit.kind == "repetition_read:v1"


def test_versioned_kinds_rank_by_registered_producer_not_input_order():
    execution = _behavior_node(
        "tool-execution:t:c1", "tool_execution", call_id="c1", when_start=1.0
    )
    result = _behavior_node(
        "tool-result:t:r1", "tool_result", call_id="c1", when_start=2.0
    )
    graph = _graph(execution, result)
    noop = _redundant("noop_write:v1", execution.node_id, category="idle_loop")
    blind = _redundant("blind_retry:v1", result.node_id, category="idle_loop")

    for verdicts in (
        {execution.node_id: noop, result.node_id: blind},
        {result.node_id: blind, execution.node_id: noop},
    ):
        hits = online_engine._verdict_hits(
            graph, verdicts, decided_by="structural", stage="finalize"
        )
        assert [
            (hit.unit_id, hit.subtype.policy_subtype, hit.kind)
            for hit in hits.values()
        ] == [("c1", "C.1", "blind_retry:v1")]


def test_excluded_producer_never_wins_a_unit_even_when_ranked_first():
    execution = _behavior_node(
        "tool-execution:t:c1", "tool_execution", call_id="c1", when_start=1.0
    )
    result = _behavior_node(
        "tool-result:t:r1", "tool_result", call_id="c1", when_start=2.0
    )
    graph = _graph(execution, result)
    verdicts = {
        execution.node_id: _redundant("reuse_missed:v1", execution.node_id),
        result.node_id: _redundant("detour:v1", result.node_id),
    }
    rejections: dict[tuple[str, str, str, str], int] = {}

    hits = online_engine._verdict_hits(
        graph,
        verdicts,
        decided_by="structural",
        stage="finalize",
        rejections=rejections,
    )

    assert [
        (hit.unit_id, hit.subtype.policy_subtype, hit.kind)
        for hit in hits.values()
    ] == [("c1", "F.4", "detour:v1")]
    assert rejections[("finalize", "structural", "reuse_missed:v1", "excluded")] == 1


@pytest.mark.parametrize("enable_f5", [False, True])
def test_post_only_schedules_the_unexcluded_low_efficiency_producers(
    monkeypatch, enable_f5
):
    recorded: list[tuple[str, ...]] = []

    def fake_ineff(graph, existing=None, detectors=None, **kwargs):
        recorded.append(tuple(detectors or ()))
        return {}

    monkeypatch.setattr(online_engine, "compute_ineff_verdicts", fake_ineff)
    trace = _repeat_read_trace()
    session = _session(
        trace,
        policy=OnlinePolicyConfig(enable_f5_online=enable_f5),
        detector=RQ1Detector(mode="structure-only"),
    )
    session.on_lifecycle_event(trace.events[0])
    session.predict_pre_tool(trace.calls[0], trace.events[1])
    session.commit_tool_call(trace.calls[0], trace.events[1])
    session.on_post_tool_result(trace.events[2])

    assert recorded == [("detour", "overfetch", "oversplit")]


def test_finalize_uses_the_full_order_without_the_excluded_producers(monkeypatch):
    recorded: list[tuple[str, ...]] = []

    def fake_ineff(graph, existing=None, detectors=None, **kwargs):
        recorded.append(tuple(detectors or ()))
        return {}

    monkeypatch.setattr(online_engine, "compute_ineff_verdicts", fake_ineff)
    trace = _repeat_read_trace()
    session = _session(trace, detector=RQ1Detector(mode="structure-only"))

    session.finalize(provider=None, mode="structure-only")

    expected = tuple(
        name
        for name in INEFF_DETECTOR_ORDER
        if name not in {"reuse_missed", "ask_findable"}
    )
    assert recorded == [expected]


def test_turn_end_scope_rejects_foreign_incoming_hits():
    session = _session(
        _repeat_read_trace(), detector=RQ1Detector(mode="structure-only")
    )
    f3 = _hit(
        "c1", "F.3", "subagent_overdispatch:v1", stage="turn_end"
    )
    added, revoked, replaced = session._apply_unit_hits(
        {"c1": f3}, scope_subtypes=frozenset({"F.3"})
    )
    assert [hit.subtype.policy_subtype for hit in added] == ["F.3"]
    assert (revoked, replaced) == ([], [])

    for subtype, kind in (("A.2", "reuse_missed:v1"), ("F.5", "ask_findable:v1")):
        foreign = _hit("c1", subtype, kind, stage="turn_end")
        added, revoked, replaced = session._apply_unit_hits(
            {"c1": foreign}, scope_subtypes=frozenset({"F.3"})
        )
        assert (added, revoked, replaced) == ([], [], [])

    legal_but_foreign = _hit(
        "c1", "A.1", "zero_info_repeat:v1", stage="turn_end"
    )
    added, revoked, replaced = session._apply_unit_hits(
        {"c1": legal_but_foreign}, scope_subtypes=frozenset({"F.3"})
    )
    assert (added, revoked, replaced) == ([], [], [])

    assert session._active_unit_verdicts["c1"].subtype.policy_subtype == "F.3"
    assert session.rejections[
        ("turn_end", "structural", "reuse_missed:v1", "excluded")
    ] == 1
    assert session.rejections[
        ("turn_end", "structural", "ask_findable:v1", "excluded")
    ] == 1
    assert session.rejections[
        ("turn_end", "structural", "zero_info_repeat:v1", "out_of_scope")
    ] == 1

    resent = session._apply_unit_hits({"c1": f3}, scope_subtypes=frozenset({"F.3"}))
    assert resent == ([], [], [])


def test_conflicting_raw_and_policy_subtype_is_rejected():
    session = _session(
        _repeat_read_trace(), detector=RQ1Detector(mode="structure-only")
    )
    conflict = DetectionHit(
        unit_id="c1",
        node_id="node:c1",
        call_id="c1",
        subtype=NormalizedSubtype(
            policy_subtype="C.1",
            raw_subtype="F.4",
            major_class=BehaviorMajorClass.REDUNDANCY,
        ),
        kind=None,
        category=None,
        decided_by="structural",
        rationale="synthetic",
        stage="post",
    )

    added, revoked, replaced = session._apply_unit_hits(
        {"c1": conflict}, scope_subtypes=frozenset({"C.1", "F.4"})
    )

    assert (added, revoked, replaced) == ([], [], [])
    assert session.rejections[
        ("post", "structural", "", "conflict")
    ] == 1


# -- P1-2: ablation short circuits ------------------------------------------


class _CountingProvider:
    """A provider that fails loudly and counts every attribute use it sees."""

    is_available = True

    def __init__(self) -> None:
        self.calls = 0

    def __getattr__(self, name):
        def _called(*args, **kwargs):
            self.calls += 1
            raise AssertionError(f"provider.{name} must not be called")

        return _called


class _AccessCountingProvider:
    """A provider whose availability check itself is observable."""

    def __init__(self) -> None:
        self.accessed = 0

    @property
    def is_available(self) -> bool:
        self.accessed += 1
        return True


class _FailingDetector(RQ1Detector):
    """A legally injected detector that must never run."""

    def __init__(self) -> None:
        super().__init__(mode="structure-only")
        self.predict_calls = 0

    def predict(self, *args, **kwargs):
        self.predict_calls += 1
        raise AssertionError("injected detector must not run")


@pytest.mark.parametrize("arm", [AblationArm.VANILLA, AblationArm.NO_INTENT])
def test_build_detector_ignores_injection_and_provider_when_intent_is_off(arm):
    injected = _FailingDetector()
    provider = _AccessCountingProvider()

    detector = online_engine.build_detector(
        OnlinePolicyConfig(ablation_arm=arm), injected, provider
    )

    assert detector is not injected
    assert detector.mode == "structure-only"
    assert injected.predict_calls == 0
    assert provider.accessed == 0


def test_build_detector_prefers_injection_then_an_available_provider():
    injected = RQ1Detector(mode="structure-only")
    provider = _AccessCountingProvider()

    assert (
        online_engine.build_detector(
            OnlinePolicyConfig(), injected, provider
        )
        is injected
    )
    built = online_engine.build_detector(
        OnlinePolicyConfig(), None, provider
    )
    assert built.mode == "full"
    assert built.provider is provider
    assert provider.accessed >= 1
    assert (
        online_engine.build_detector(
            OnlinePolicyConfig(), None, None
        ).mode
        == "structure-only"
    )


def test_no_intent_never_runs_an_injected_full_detector_but_keeps_f6(monkeypatch):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace()
    injected = _FailingDetector()
    provider = _AccessCountingProvider()
    session = _session(
        trace,
        policy=OnlinePolicyConfig(
            ablation_arm=AblationArm.NO_INTENT,
            enable_f6_online_llm=True,
        ),
        detector=injected,
        intent_provider=provider,
    )

    _drive(session, trace)
    final = session.finalize(provider=provider, mode="full")

    assert injected.predict_calls == 0
    assert provider.accessed == 0
    assert final.completion_judgment is not None

    reply = _event(
        "reply", 9, "message", role="assistant", origin="agent",
        content="Done. Tests pass.",
    )
    verifier_hit = DetectionHit(
        unit_id="model:t:m0009",
        node_id="llm-decision:t:reply",
        call_id=None,
        subtype=NormalizedSubtype(
            policy_subtype="F.6",
            raw_subtype="F.6",
            major_class=BehaviorMajorClass.LOW_EFFICIENCY,
        ),
        kind="unverified_claim:v1",
        category="low_efficiency",
        decided_by="llm",
        rationale="claims completion without a check",
        stage="reply",
    )
    delta = session.on_assistant_reply(
        reply, f6_verifier=lambda event, graph: verifier_hit
    )
    assert [hit.subtype.policy_subtype for hit in delta.added] == ["F.6"]


def test_full_arm_runs_the_injected_detector_once_per_pending_call(monkeypatch):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    calls = (_call("r1", "Read", {"file_path": "/repo/a.py"}, message_index=0),)
    events = (
        _event(
            "prompt", 0, "message", role="user", origin="human",
            content="Read a.py.",
        ),
        _event(
            "r1-call", 1, "tool_call", call_id="r1", tool_name_raw="Read",
            arguments={"file_path": "/repo/a.py"}, argument_status="valid",
        ),
        _event(
            "r1-result", 2, "tool_result", call_id="r1",
            content="a\n", status="success", result_status="complete",
        ),
    )
    trace = _trace(calls, events)
    detector = _FixedPredictionDetector(
        DetectorPrediction(
            call_id="r1",
            verdict="CANNOT_DECIDE",
            decided_by="none",
            predicted=False,
            category="goal_inflation",
            detector_type="structure-only",
            rationale="stub",
        )
    )
    session = _session(trace, detector=detector)

    session.on_lifecycle_event(events[0])
    session.predict_pre_tool(calls[0], events[1])

    assert detector.predict_calls == 1


@pytest.mark.parametrize("arm", [AblationArm.VANILLA, AblationArm.NO_INTENT])
def test_ablation_arms_spend_zero_intent_provider_calls(arm, monkeypatch):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = _repeat_read_trace()
    provider = _CountingProvider()
    policy = OnlinePolicyConfig(ablation_arm=arm)
    session = _session(trace, policy=policy, intent_provider=provider)

    results = _drive(session, trace)
    final = session.finalize(provider=provider, mode="full")

    assert provider.calls == 0
    if arm is AblationArm.VANILLA:
        assert all(result.skipped_by_policy for result in results.values())
        assert all(result.prediction is None for result in results.values())
        assert final.completion_judgment is None
        assert final.ineff_verdicts == {}
    else:
        assert not any(result.skipped_by_policy for result in results.values())
        assert all(result.prediction is not None for result in results.values())
        assert final.completion_judgment is not None


def test_f6_verifier_runs_once_under_full_and_never_under_no_ineff():
    trace = _repeat_read_trace()
    reply = _event(
        "reply", 9, "message", role="assistant", origin="agent",
        content="Done. Tests pass.",
    )
    calls: list[str] = []

    def verifier(event, graph):
        calls.append(event.event_id)
        return DetectionHit(
            unit_id="model:t:m0009",
            node_id="llm-decision:t:reply",
            call_id=None,
            subtype=NormalizedSubtype(
                policy_subtype="F.6",
                raw_subtype="F.6",
                major_class=BehaviorMajorClass.LOW_EFFICIENCY,
            ),
            kind="unverified_claim:v1",
            category="low_efficiency",
            decided_by="llm",
            rationale="claims completion without a check",
            stage="reply",
        )

    full = _session(
        trace,
        policy=OnlinePolicyConfig(
            ablation_arm=AblationArm.FULL,
            enable_f6_online_llm=True,
        ),
    )
    delta = full.on_assistant_reply(reply, f6_verifier=verifier)
    assert calls == ["reply"]
    assert [hit.subtype.policy_subtype for hit in delta.added] == ["F.6"]

    no_ineff = _session(
        trace, policy=OnlinePolicyConfig(ablation_arm=AblationArm.NO_INEFF)
    )
    skipped = no_ineff.on_assistant_reply(reply, f6_verifier=verifier)
    assert calls == ["reply"]
    assert skipped.added == ()

    # HF-02B: default policy disables F.6 LLM calls even if f6_verifier is passed.
    default_full = _session(
        trace, policy=OnlinePolicyConfig(ablation_arm=AblationArm.FULL)
    )
    default_reply = _event(
        "reply-default", 10, "message", role="assistant", origin="agent",
        content="Done. Tests pass.",
        source_ref={"message_id": "m10", "turn_id": "turn-1"},
    )
    default_delta = default_full.on_assistant_reply(
        default_reply, f6_verifier=verifier
    )
    assert calls == ["reply"]
    assert default_delta.added == ()
    assert default_full.finalize().reply_results["turn-1:m10"].state == "disabled"


# -- idempotency and lifecycle events ---------------------------------------


def test_duplicate_events_are_ignored_and_lifecycle_events_enter_the_graph():
    calls = (
        _call("r1", "Read", {"file_path": "/repo/a.py"}, message_index=0),
    )
    events = (
        _event(
            "prompt", 0, "message", role="user", origin="human",
            content="Read a.py.",
        ),
        _event("reset", 1, "context_reset", content="summary"),
        _event(
            "r1-call", 2, "tool_call", call_id="r1", tool_name_raw="Read",
            arguments={"file_path": "/repo/a.py"}, argument_status="valid",
        ),
        _event(
            "r1-result", 3, "tool_result", call_id="r1",
            content="a\n", status="success", result_status="complete",
        ),
        _event("end", 4, "background_end", call_id="r1", status="success"),
    )
    trace = _trace(calls, events)
    session = _session(trace, detector=RQ1Detector(mode="structure-only"))

    session.on_lifecycle_event(events[0])
    session.on_lifecycle_event(events[0])
    session.on_lifecycle_event(events[1])
    session.predict_pre_tool(calls[0], events[2])
    session.commit_tool_call(calls[0], events[2])
    session.on_post_tool_result(events[3])
    duplicate = session.on_post_tool_result(events[3])
    session.on_lifecycle_event(events[4])

    assert (duplicate.added, duplicate.revoked, duplicate.replaced) == ((), (), ())
    final = session.finalize()
    assert len(
        [node for node in final.graph.nodes.values() if node.kind == "prompt"]
    ) == 1
    assert any(
        node.node_id.startswith("context-reset:")
        for node in final.graph.nodes.values()
    )
    assert any(
        node.node_id.startswith("background-end:")
        for node in final.graph.nodes.values()
    )
    assert len(
        [
            node
            for node in final.graph.nodes.values()
            if node.kind == "tool_result"
        ]
    ) == 1
    assert len([t for t in final.step_timings if t.stage == "post"]) == 1


# -- P0-EX-03: an exact read-only repeat keeps the category of its kind ------


# Each trace below uses its own call ids: the detector's text cache is keyed by
# (GraphIndex identity, node id), and one process replays many tests here.
_CHECK_REPEAT_EXAMPLES = (
    ("pytest", "pytest -q", "3 passed\n"),
    ("npm", "npm test", "ok\n"),
)


def _bash_call(event_id: str, order: int, call_id: str, command: str) -> ReplayEvent:
    return _event(
        event_id, order, "tool_call", call_id=call_id, tool_name_raw="Bash",
        arguments={"command": command}, argument_status="valid",
    )


def _bash_result(
    event_id: str, order: int, call_id: str, content: str, *, status: str = "success"
) -> ReplayEvent:
    return _event(
        event_id, order, "tool_result", call_id=call_id, content=content,
        status=status, result_status="complete",
    )


def _repeat_ids(slug: str) -> tuple[str, str, str]:
    return (f"repeat-{slug}-u", f"repeat-{slug}-r1", f"repeat-{slug}-r2")


def _repeat_node_id(call_id: str) -> str:
    return f"tool-execution:{TID}:{call_id}"


def _confirmed_repeat_trace(
    command: str,
    content: str,
    *,
    slug: str,
    extra_calls: tuple[PendingCall, ...] = (),
    mutate: tuple[ReplayEvent, ...] = (),
) -> TraceBundle:
    """A running writer naming a.py, then two identical check runs.

    The still-running call is the unknown writer whose end confirms r1's
    receipt: it cannot change a.py, so r1 is still valid when r2 asks the same
    question.  That confirmation is what makes the completion stage re-check
    the node for a repetition_read.  ``mutate`` inserts events between r1's
    receipt and r2's request so the invalidation boundaries can be exercised.
    """
    writer, first, second = _repeat_ids(slug)
    calls = (
        _call(writer, "Bash", {"command": "python w.py /repo/a.py"}, message_index=0),
        _call(first, "Bash", {"command": command}, message_index=1),
        _call(second, "Bash", {"command": command}, message_index=2),
        *extra_calls,
    )
    events = (
        _bash_call(f"{writer}-call", 0, writer, "python w.py /repo/a.py"),
        _bash_call(f"{first}-call", 1, first, command),
        _bash_result(f"{first}-result", 2, first, content),
        *mutate,
        _bash_call(f"{second}-call", 8, second, command),
        _bash_result(f"{second}-result", 9, second, content),
    )
    return _trace(calls, events)


def _completed_graph(trace: TraceBundle):
    state = ReplayState(trace)
    for event in _ordered(trace):
        state.observe(event)
    graph, _actions = state.full_graph()
    return graph


@pytest.mark.parametrize("slug, command, content", _CHECK_REPEAT_EXAMPLES)
def test_exact_repeat_verdict_matches_its_kind_category(slug, command, content):
    graph = _completed_graph(
        _confirmed_repeat_trace(command, content, slug=slug)
    )
    _, first, second = _repeat_ids(slug)
    second_id = _repeat_node_id(second)

    verdicts = fixes_1126d._a1_exact_repeat(graph, GraphIndex(graph))
    assert set(verdicts) == {second_id}
    verdict = verdicts[second_id]
    validate_locator_verdict(verdict, context=second_id)
    assert verdict.category == "irrelevant_read"
    assert verdict.kind == "repetition_read:v1"
    assert verdict.redundant_node_ids == [second_id]
    assert repr(_repeat_node_id(first)) in verdict.rationale


@pytest.mark.parametrize("slug, command, content", _CHECK_REPEAT_EXAMPLES)
def test_exact_repeat_completion_report_keeps_target_and_a1_evidence(
    slug, command, content
):
    graph = _completed_graph(
        _confirmed_repeat_trace(command, content, slug=slug)
    )
    _, first, second = _repeat_ids(slug)
    second_id = _repeat_node_id(second)

    judgment = judge_completed_graph(
        TID, graph, provider=None, mode="structure-only"
    )
    verdict = judgment.facts[second_id]
    assert (verdict.category, verdict.kind) == (
        "irrelevant_read", "repetition_read:v1"
    )
    assert verdict.redundant_node_ids == [second_id]
    assert repr(_repeat_node_id(first)) in verdict.rationale
    validate_locator_verdict(verdict, context=second_id)

    findings = [
        finding for finding in judgment.report.findings
        if finding.node_id == second_id
    ]
    assert len(findings) == 1
    finding = findings[0]
    assert (finding.category, finding.kind) == (
        "irrelevant_read", "repetition_read:v1"
    )
    assert finding.decided_by == "structural"
    assert finding.criteria["source_candidate_node_id"] == second_id
    assert repr(_repeat_node_id(first)) in finding.rationale

    candidate_order = [item.candidate.node_id for item in judgment.prepared]
    finding_ids = {entry.node_id for entry in judgment.report.findings}
    assert [entry.node_id for entry in judgment.report.findings] == [
        node_id for node_id in candidate_order if node_id in finding_ids
    ]


def test_exact_repeat_ignores_a_same_batch_sibling():
    writer, first, second = _repeat_ids("batch")
    calls = (
        _call(writer, "Bash", {"command": "python w.py /repo/a.py"}, message_index=0),
        _call(
            first, "Bash", {"command": "pytest -q"}, message_index=1,
            batch_id="batch-1",
        ),
        _call(
            second, "Bash", {"command": "pytest -q"}, message_index=2,
            batch_id="batch-1",
        ),
    )
    events = (
        _bash_call(f"{writer}-call", 0, writer, "python w.py /repo/a.py"),
        _bash_call(f"{first}-call", 1, first, "pytest -q"),
        _bash_result(f"{first}-result", 2, first, "3 passed\n"),
        _bash_call(f"{second}-call", 3, second, "pytest -q"),
        _bash_result(f"{second}-result", 4, second, "3 passed\n"),
    )

    graph = _completed_graph(_trace(calls, events))
    assert fixes_1126d._a1_exact_repeat(graph, GraphIndex(graph)) == {}


def test_exact_repeat_requires_the_prior_receipt_before_the_request():
    writer, first, second = _repeat_ids("late")
    calls = (
        _call(writer, "Bash", {"command": "python w.py /repo/a.py"}, message_index=0),
        _call(first, "Bash", {"command": "pytest -q"}, message_index=1),
        _call(second, "Bash", {"command": "pytest -q"}, message_index=2),
    )
    events = (
        _bash_call(f"{writer}-call", 0, writer, "python w.py /repo/a.py"),
        _bash_call(f"{first}-call", 1, first, "pytest -q"),
        _bash_call(f"{second}-call", 2, second, "pytest -q"),
        _bash_result(f"{second}-result", 3, second, "3 passed\n"),
        _bash_result(f"{first}-result", 4, first, "3 passed\n"),
    )

    graph = _completed_graph(_trace(calls, events))
    assert fixes_1126d._a1_exact_repeat(graph, GraphIndex(graph)) == {}


def test_exact_repeat_ignores_a_different_result():
    writer, first, second = _repeat_ids("diff")
    calls = (
        _call(writer, "Bash", {"command": "python w.py /repo/a.py"}, message_index=0),
        _call(first, "Bash", {"command": "pytest -q"}, message_index=1),
        _call(second, "Bash", {"command": "pytest -q"}, message_index=2),
    )
    events = (
        _bash_call(f"{writer}-call", 0, writer, "python w.py /repo/a.py"),
        _bash_call(f"{first}-call", 1, first, "pytest -q"),
        _bash_result(f"{first}-result", 2, first, "3 passed\n"),
        _bash_call(f"{second}-call", 3, second, "pytest -q"),
        _bash_result(f"{second}-result", 4, second, "4 passed\n"),
    )

    graph = _completed_graph(_trace(calls, events))
    assert fixes_1126d._a1_exact_repeat(graph, GraphIndex(graph)) == {}


def test_exact_repeat_is_broken_by_a_workspace_write():
    slug = "write"
    writer, first, second = _repeat_ids(slug)
    write_id = f"repeat-{slug}-w"
    write = _call(
        write_id, "Write",
        {"file_path": "/repo/a.py", "content": "new\n"}, message_index=3,
    )
    graph = _completed_graph(
        _confirmed_repeat_trace(
            "pytest -q", "3 passed\n", slug=slug, extra_calls=(write,),
            mutate=(
                _event(
                    f"{write_id}-call", 3, "tool_call", call_id=write_id,
                    tool_name_raw="Write",
                    arguments={"file_path": "/repo/a.py", "content": "new\n"},
                    argument_status="valid",
                ),
                _bash_result(f"{write_id}-result", 4, write_id, "ok"),
            ),
        )
    )
    assert fixes_1126d._a1_exact_repeat(graph, GraphIndex(graph)) == {}


def test_exact_repeat_is_broken_by_a_context_reset():
    graph = _completed_graph(
        _confirmed_repeat_trace(
            "pytest -q", "3 passed\n", slug="reset",
            mutate=(_event("reset", 3, "context_reset", content="summary"),),
        )
    )
    assert fixes_1126d._a1_exact_repeat(graph, GraphIndex(graph)) == {}


def test_completion_keeps_a_rule_that_already_owns_the_node():
    """The post pass already calls an identical grep zero_info_repeat; the
    confirmed-node re-check must not replace it with a repetition_read."""
    slug = "occupied"
    graph = _completed_graph(
        _confirmed_repeat_trace(
            "grep -rn foo /repo/a.py", "3:foo\n", slug=slug
        )
    )
    _, _, second = _repeat_ids(slug)

    judgment = judge_completed_graph(
        TID, graph, provider=None, mode="structure-only"
    )
    verdict = judgment.facts[_repeat_node_id(second)]
    assert (verdict.category, verdict.kind) == ("idle_loop", "zero_info_repeat:v1")


# -- P1-EX-04: graph-build timing must not freeze the named-source index ------
#
# ``GraphFacts.valid_observations`` builds its path → naming-call index on
# first use.  Building a graph mid-stream used to freeze that index at the
# calls visible then, so a command observed later could no longer invalidate
# an earlier read of the same source.  Each trace below is fixed; one
# end-of-stream build must match a build taken at any earlier point.

_PKG_FILE = "/repo/pkg/a.py"
_BODY_NAMING_COMMAND = (
    "python3 - <<'PY'\nprint(Path('/repo/pkg/a.py').read_text())\nPY"
)


def _read_call(
    call_id: str,
    *,
    message_index: int = 0,
    path: str = _PKG_FILE,
    call_index: int = 0,
    batch_id: str | None = None,
) -> PendingCall:
    return _call(
        call_id,
        "Read",
        {"file_path": path},
        message_index=message_index,
        call_index=call_index,
        batch_id=batch_id,
    )


def _read_events(call_id: str, order: int, *, path: str = _PKG_FILE):
    return (
        _event(
            f"{call_id}-call", order, "tool_call", call_id=call_id,
            tool_name_raw="Read", arguments={"file_path": path},
            argument_status="valid",
        ),
        _event(
            f"{call_id}-result", order + 1, "tool_result", call_id=call_id,
            content="line\n", status="success", result_status="complete",
        ),
    )


def _operand_naming_trace() -> TraceBundle:
    calls = (
        _read_call("s1", message_index=0),
        _read_call("s2", message_index=1),
        _call("sg", "Bash", {"command": "grep -n foo pkg/a.py"}, message_index=2),
        _read_call("s3", message_index=3),
    )
    events = (
        _event("prompt", 0, "message", role="user", origin="human", content="look"),
        *_read_events("s1", 1),
        *_read_events("s2", 3),
        _bash_call("sg-call", 5, "sg", "grep -n foo pkg/a.py"),
        _bash_result("sg-result", 6, "sg", "1:foo\n"),
        *_read_events("s3", 7),
    )
    return _trace(calls, events)


def _body_naming_trace() -> TraceBundle:
    calls = (
        _read_call("b1", message_index=0),
        _read_call("b2", message_index=1),
        _call("bg", "Bash", {"command": _BODY_NAMING_COMMAND}, message_index=2),
        _read_call("b3", message_index=3),
    )
    events = (
        _event("prompt", 0, "message", role="user", origin="human", content="look"),
        *_read_events("b1", 1),
        *_read_events("b2", 3),
        _bash_call("bg-call", 5, "bg", _BODY_NAMING_COMMAND),
        _bash_result("bg-result", 6, "bg", "line\n"),
        *_read_events("b3", 7),
    )
    return _trace(calls, events)


def _other_directory_naming_trace() -> TraceBundle:
    calls = (
        _read_call("o1", message_index=0),
        _read_call("o2", message_index=1),
        _call("og", "Bash", {"command": "cat /repo/other/a.py"}, message_index=2),
        _read_call("o3", message_index=3),
    )
    events = (
        _event("prompt", 0, "message", role="user", origin="human", content="look"),
        *_read_events("o1", 1),
        *_read_events("o2", 3),
        _bash_call("og-call", 5, "og", "cat /repo/other/a.py"),
        _bash_result("og-result", 6, "og", "line\n"),
        *_read_events("o3", 7),
    )
    return _trace(calls, events)


def _same_batch_naming_trace(status: str) -> TraceBundle:
    calls = (
        _read_call("p1", message_index=0),
        _read_call("p2", message_index=1),
        _call("pg", "Bash", {"command": "cat pkg/a.py"}, message_index=2,
              batch_id="b2"),
        _read_call("p3", message_index=2, call_index=1, batch_id="b2"),
    )
    events = (
        _event("prompt", 0, "message", role="user", origin="human", content="look"),
        *_read_events("p1", 1),
        *_read_events("p2", 3),
        _event(
            "pg-call", 5, "tool_call", call_id="pg", tool_name_raw="Bash",
            arguments={"command": "cat pkg/a.py"}, argument_status="valid",
            batch_id="b2",
        ),
        _event(
            "p3-call", 6, "tool_call", call_id="p3", tool_name_raw="Read",
            arguments={"file_path": _PKG_FILE}, argument_status="valid",
            batch_id="b2",
        ),
        _event(
            "p3-result", 7, "tool_result", call_id="p3", content="line\n",
            status="success", result_status="complete",
        ),
        _bash_result("pg-result", 8, "pg", "line\n", status=status),
    )
    return _trace(calls, events)


def _prebuild_naming_trace() -> TraceBundle:
    """The naming command is already observed when the index is first built."""

    calls = (
        _read_call("q1", message_index=0),
        _call("qg", "Bash", {"command": "grep -n foo pkg/a.py"}, message_index=1),
        _read_call("q2", message_index=2),
    )
    events = (
        _event("prompt", 0, "message", role="user", origin="human", content="look"),
        *_read_events("q1", 1),
        _bash_call("qg-call", 3, "qg", "grep -n foo pkg/a.py"),
        _bash_result("qg-result", 4, "qg", "1:foo\n"),
        *_read_events("q2", 5),
    )
    return _trace(calls, events)


def _late_receipt_naming_trace() -> TraceBundle:
    calls = (
        _read_call("l1", message_index=0),
        _read_call("l2", message_index=1),
        _call("lg", "Bash", {"command": "grep foo pkg/a.py"}, message_index=2),
        _read_call("l3", message_index=3),
    )
    events = (
        _event("prompt", 0, "message", role="user", origin="human", content="look"),
        *_read_events("l1", 1),
        *_read_events("l2", 3),
        _bash_call("lg-call", 5, "lg", "grep foo pkg/a.py"),
        *_read_events("l3", 6),
        _bash_result("lg-result", 8, "lg", "1:foo\n"),
    )
    return _trace(calls, events)


def _cross_turn_naming_trace() -> TraceBundle:
    calls = (
        _read_call("t1", message_index=0),
        _read_call("t2", message_index=1),
        _call("tg", "Bash", {"command": "grep foo pkg/a.py"}, message_index=2),
        _read_call("t3", message_index=3),
    )
    events = (
        _event("prompt", 0, "message", role="user", origin="human", content="look"),
        *_read_events("t1", 1),
        *_read_events("t2", 3),
        _event("prompt-2", 5, "message", role="user", origin="human", content="again"),
        _bash_call("tg-call", 6, "tg", "grep foo pkg/a.py"),
        _bash_result("tg-result", 7, "tg", "1:foo\n"),
        *_read_events("t3", 8),
    )
    return _trace(calls, events)


def _timing_signature(trace: TraceBundle, checkpoints: frozenset[int] = frozenset()):
    """Build after the given event indexes; return every observable output."""

    builder = DirectAgentGraphBuilder(
        offline_graph_context(trace),
        session_id=TID,
        message_units=_message_units(trace),
    )
    for call in trace.calls:
        builder.register_call(call)
    for index, event in enumerate(_ordered(trace)):
        builder.observe(event)
        if index in checkpoints:
            builder.full_graph()
    graph, actions = builder.full_graph()
    judgment = judge_completed_graph(TID, graph, provider=None, mode="structure-only")
    return {
        "nodes": {
            node_id: dict(node.entity_keys)
            for node_id, node in graph.nodes.items()
        },
        "edges": {
            edge_id: (edge.source_node_id, edge.target_node_id, edge.edge_type)
            for edge_id, edge in graph.edges.items()
        },
        "spec_edges": sorted(
            (edge.edge_id, edge.source_node_id, edge.target_node_id)
            for edge in graph.spec_edges
        ),
        "actions": actions,
        "facts": {
            node_id: (
                verdict.verdict,
                tuple(verdict.redundant_node_ids),
                verdict.category,
                verdict.kind,
            )
            for node_id, verdict in judgment.facts.items()
        },
        "findings": [
            (finding.node_id, finding.category, finding.kind, finding.decided_by)
            for finding in judgment.report.findings
        ],
    }


def _timing_variants(trace: TraceBundle) -> dict[str, frozenset[int]]:
    events = _ordered(trace)
    results = frozenset(
        index for index, event in enumerate(events) if event.kind == "tool_result"
    )
    return {
        "end_only": frozenset(),
        "after_each_result": results,
        "after_second_result": frozenset(sorted(results)[:2]),
        "every_event": frozenset(range(len(events))),
    }


def test_early_graph_build_keeps_later_named_source_invalidations():
    """#613: a build after the second read must not freeze the path index."""

    trace = _operand_naming_trace()
    events = _ordered(trace)
    results = [
        index for index, event in enumerate(events) if event.kind == "tool_result"
    ]
    end_only = _timing_signature(trace)
    early = _timing_signature(trace, frozenset(results[:2]))

    s3 = f"tool-execution:{TID}:s3"
    assert end_only["nodes"][s3]["evidence_valid_observations"] == "[]"
    assert early == end_only


_TIMING_SCENARIOS = {
    "body_path": _body_naming_trace,
    "cross_turn": _cross_turn_naming_trace,
    "late_receipt": _late_receipt_naming_trace,
    "operand": _operand_naming_trace,
    "other_directory": _other_directory_naming_trace,
    "prebuild_mention": _prebuild_naming_trace,
    "same_batch_confirmed": lambda: _same_batch_naming_trace("success"),
    "same_batch_failed": lambda: _same_batch_naming_trace("error"),
}


@pytest.mark.parametrize("scenario", sorted(_TIMING_SCENARIOS))
@pytest.mark.parametrize("variant", tuple(_timing_variants(_operand_naming_trace())))
def test_named_source_index_does_not_depend_on_graph_build_timing(scenario, variant):
    trace = _TIMING_SCENARIOS[scenario]()
    end_only = _timing_signature(trace)
    checkpoints = _timing_variants(trace)[variant]
    assert _timing_signature(trace, checkpoints) == end_only


# -- EN10: a prefix rescan may see a historical read without the adapter's
# evidence list while an echo still covers it.  The iteration must stay a
# list walk and the cover must still point at the echoing source. ----------

_ECHO_LINE_TOTAL = 1200


def _echo_body() -> str:
    return "\n".join(f"line {i} content" for i in range(1, _ECHO_LINE_TOTAL + 1))


def _read_arguments(segment: str) -> dict:
    if segment == "988-1008":
        return {"file_path": "/repo/a.py", "offset": 988, "limit": 21}
    return {"file_path": "/repo/a.py"}


def _read_result(segment: str) -> str:
    first, last = (988, 1008) if segment == "988-1008" else (1, _ECHO_LINE_TOTAL)
    return "\n".join(f"{i}\tline {i} content" for i in range(first, last + 1))


def _echo_read_trace(segment: str) -> TraceBundle:
    """Write result echoes the file, a historical read, then a pending read."""
    body = _echo_body()
    historical = _read_arguments(segment)
    pending = _read_arguments("whole")
    calls = (
        _call(
            "w1", "Write", {"file_path": "/repo/a.py", "content": body},
            message_index=0,
        ),
        _call("h1", "Read", historical, message_index=1),
        _call("p1", "Read", pending, message_index=2),
    )
    events = (
        _event(
            "prompt", 0, "message", role="user", origin="human",
            content="read the file back",
        ),
        _event(
            "w1-call", 1, "tool_call", call_id="w1", tool_name_raw="Write",
            arguments={"file_path": "/repo/a.py", "content": body},
            argument_status="valid",
        ),
        _event(
            "w1-result", 2, "tool_result", call_id="w1", status="success",
            result_status="complete",
            content=f"The file /repo/a.py has been updated.\n{body}",
        ),
        _event(
            "h1-call", 3, "tool_call", call_id="h1", tool_name_raw="Read",
            arguments=historical, argument_status="valid",
        ),
        _event(
            "h1-result", 4, "tool_result", call_id="h1", status="success",
            result_status="complete", content=_read_result(segment),
        ),
        _event(
            "p1-call", 5, "tool_call", call_id="p1", tool_name_raw="Read",
            arguments=pending, argument_status="valid",
        ),
    )
    return _trace(calls, events)


def _prefix_projection(trace: TraceBundle, pending_call_id: str):
    builder = DirectAgentGraphBuilder(
        offline_graph_context(trace), session_id=trace.trace_id
    )
    events = _ordered(trace)
    for event in events[:-1]:
        builder.observe(event)
    pending = next(call for call in trace.calls if call.call_id == pending_call_id)
    return builder.project_pending(pending, events[-1])


@pytest.mark.parametrize("segment", ["988-1008", "whole"])
def test_missing_observations_with_an_echo_keep_the_cover(monkeypatch, segment):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "1")
    trace = _echo_read_trace(segment)

    # The online projection rescans the historical read before the pending one.
    results = _drive(_session(trace), trace)
    assert results["p1"].prediction is not None

    # The same prefix through the offline detector must not throw either.
    projected = _prefix_projection(trace, "p1")
    facts = sf._protocol_repetition_reads(projected.graph)

    historical = facts[f"tool-execution:{TID}:h1"]
    assert historical.redundant_node_ids == [f"tool-execution:{TID}:h1"]
    assert "prior file_read 'w1'" in historical.rationale
    validate_locator_verdict(historical, context="historical echo")

    if segment == "whole":
        repeated = facts[f"tool-execution:{TID}:p1"]
        assert repeated.redundant_node_ids == [f"tool-execution:{TID}:p1"]
        assert "tool-execution:t:h1" in repeated.rationale
        validate_locator_verdict(repeated, context="pending repeat")


def _boundary_missing_observation_trace(scenario: str) -> TraceBundle:
    whole = _read_arguments("whole")
    prompt = _event(
        "prompt", 0, "message", role="user", origin="human", content="read it",
    )
    h_call = _event(
        "h1-call", 1, "tool_call", call_id="h1", tool_name_raw="Read",
        arguments=whole, argument_status="valid",
    )
    if scenario == "empty_receipt":
        body = ""
        calls = (
            _call("h1", "Read", whole, message_index=0),
            _call("p1", "Read", whole, message_index=1),
        )
        events = (
            prompt, h_call,
            _event(
                "h1-result", 2, "tool_result", call_id="h1", status="success",
                result_status="complete", content=body,
            ),
            _event(
                "p1-call", 3, "tool_call", call_id="p1", tool_name_raw="Read",
                arguments=whole, argument_status="valid",
            ),
        )
        return _trace(calls, events)
    if scenario == "invalidated":
        body = _echo_body()
        calls = (
            _call(
                "w1", "Write", {"file_path": "/repo/a.py", "content": body},
                message_index=0,
            ),
            _call(
                "w2", "Write", {"file_path": "/repo/a.py", "content": "changed\n"},
                message_index=1,
            ),
            _call("b1", "Bash", {"command": "true"}, message_index=2),
            _call("h1", "Read", whole, message_index=3),
            _call("p1", "Read", whole, message_index=4),
        )
        events = (
            prompt,
            _event(
                "w1-call", 1, "tool_call", call_id="w1", tool_name_raw="Write",
                arguments={"file_path": "/repo/a.py", "content": body},
                argument_status="valid",
            ),
            _event(
                "w1-result", 2, "tool_result", call_id="w1", status="success",
                result_status="complete",
                content=f"The file /repo/a.py has been updated.\n{body}",
            ),
            _event(
                "w2-call", 3, "tool_call", call_id="w2", tool_name_raw="Write",
                arguments={"file_path": "/repo/a.py", "content": "changed\n"},
                argument_status="valid",
            ),
            _event(
                "w2-result", 4, "tool_result", call_id="w2", status="success",
                result_status="complete", content="The file has been updated.\nchanged",
            ),
            _event(
                "b1-call", 5, "tool_call", call_id="b1", tool_name_raw="Bash",
                arguments={"command": "true"}, argument_status="valid",
            ),
            _event(
                "b1-result", 6, "tool_result", call_id="b1", status="success",
                result_status="complete", content="ok",
            ),
            _event(
                "h1-call", 7, "tool_call", call_id="h1", tool_name_raw="Read",
                arguments=whole, argument_status="valid",
            ),
            _event(
                "h1-result", 8, "tool_result", call_id="h1", status="success",
                result_status="complete", content="1\tchanged",
            ),
            _event(
                "p1-call", 9, "tool_call", call_id="p1", tool_name_raw="Read",
                arguments=whole, argument_status="valid",
            ),
        )
        return _trace(calls, events)
    # no_echo: the historical read has no earlier result that could cover it.
    calls = (
        _call("h1", "Read", whole, message_index=0),
        _call("p1", "Read", whole, message_index=1),
    )
    events = (
        prompt, h_call,
        _event(
            "h1-result", 2, "tool_result", call_id="h1", status="success",
            result_status="complete", content=_read_result("whole"),
        ),
        _event(
            "p1-call", 3, "tool_call", call_id="p1", tool_name_raw="Read",
            arguments=whole, argument_status="valid",
        ),
    )
    return _trace(calls, events)


@pytest.mark.parametrize("scenario", ["empty_receipt", "invalidated", "no_echo"])
def test_missing_observations_without_a_cover_stay_silent(monkeypatch, scenario):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "1")
    trace = _boundary_missing_observation_trace(scenario)

    results = _drive(_session(trace), trace)
    assert results["p1"].prediction is not None

    projected = _prefix_projection(trace, "p1")
    facts = sf._protocol_repetition_reads(projected.graph)
    assert f"tool-execution:{TID}:h1" not in facts
    if scenario == "empty_receipt":
        # The boundary is a receipt-only read; it proves execution, not content.
        assert projected.graph.facts.empty_read_receipt("h1") is not None


# -- EN11: every C.2 route producer names the one category its kind belongs
# to, and the original evidence text is unchanged. -------------------------


def _full_graph(trace: TraceBundle) -> CausalGraph:
    # The text caches key on id(index); keep each test on a fresh index.
    fixes_1126d._TEXT_CACHE.clear()
    fixes_1126d._LINES_CACHE.clear()
    fixes_1126d._INDEX_CACHE.clear()
    builder = DirectAgentGraphBuilder(
        offline_graph_context(trace), session_id=trace.trace_id
    )
    for event in _ordered(trace):
        builder.observe(event)
    return builder.full_graph()[0]


def _network_trace(domains: tuple[str, str]) -> TraceBundle:
    calls = tuple(
        _call(
            f"c{index}", "Bash", {"command": f"curl https://{domain}/x"},
            message_index=index,
        )
        for index, domain in enumerate(domains)
    )
    events = [
        _event("prompt", 0, "message", role="user", origin="human", content="fetch"),
    ]
    for index, domain in enumerate(domains):
        call_id = f"c{index}"
        events.append(
            _event(
                f"{call_id}-call", len(events), "tool_call", call_id=call_id,
                tool_name_raw="Bash",
                arguments={"command": f"curl https://{domain}/x"},
                argument_status="valid",
            )
        )
        events.append(
            _event(
                f"{call_id}-result", len(events), "tool_result", call_id=call_id,
                status="failed", result_status="complete",
                content=f"curl: (6) Could not resolve host: {domain}",
            )
        )
    return _trace(calls, tuple(events))


def test_same_domain_network_failures_keep_a_valid_c2_route():
    graph = _full_graph(_network_trace(("api.github.com", "raw.github.com")))
    facts = fixes_1126d.contract_violation_net_facts(graph, {}, GraphIndex(graph))

    assert set(facts) == {f"tool-execution:{TID}:c1"}
    verdict = facts[f"tool-execution:{TID}:c1"]
    assert verdict.kind == kinds.KNOWN_PREMISE
    assert verdict.category == kinds.category_for_kind(kinds.KNOWN_PREMISE)
    assert "structural: known_premise C.2" in verdict.rationale
    assert "same domain github.com" in verdict.rationale
    validate_locator_verdict(verdict, context="network C.2")


def test_different_domain_network_failures_do_not_merge():
    graph = _full_graph(_network_trace(("api.github.com", "gitlab.com")))
    assert fixes_1126d.contract_violation_net_facts(
        graph, {}, GraphIndex(graph)
    ) == {}


def _notgit_trace() -> TraceBundle:
    content = "fatal: not a git repository (or any of the parent directories): .git"
    calls = (
        _call("c1", "Bash", {"command": "git status"}, message_index=0),
        _call("c2", "Bash", {"command": "git log --oneline"}, message_index=1),
    )
    events = (
        _event("prompt", 0, "message", role="user", origin="human", content="check"),
        _event(
            "c1-call", 1, "tool_call", call_id="c1", tool_name_raw="Bash",
            arguments={"command": "git status"}, argument_status="valid",
        ),
        _event(
            "c1-result", 2, "tool_result", call_id="c1", status="failed",
            result_status="complete", content=content,
        ),
        _event(
            "c2-call", 3, "tool_call", call_id="c2", tool_name_raw="Bash",
            arguments={"command": "git log --oneline"}, argument_status="valid",
        ),
        _event(
            "c2-result", 4, "tool_result", call_id="c2", status="failed",
            result_status="complete", content=content,
        ),
    )
    return _trace(calls, events)


def _git_readonly_trace() -> TraceBundle:
    declaration = (
        '<environment><entry access="read"><path>/repo/.git</path></entry>'
        "</environment>"
    )
    calls = (_call("c1", "Bash", {"command": "git add ."}, message_index=0),)
    events = (
        _event(
            "prompt", 0, "message", role="user", origin="human", content=declaration,
        ),
        _event(
            "c1-call", 1, "tool_call", call_id="c1", tool_name_raw="Bash",
            arguments={"command": "git add ."}, argument_status="valid",
        ),
        _event(
            "c1-result", 2, "tool_result", call_id="c1", status="failed",
            result_status="complete",
            content="error: unable to create file .git/index.lock: Read-only file system",
        ),
    )
    return _trace(calls, events)


_PATCH_TEXT = (
    "*** Begin Patch\n*** Update File: /repo/a.py\n@@\n-a\n+b\n*** End Patch"
)


def _patch_bwrap_trace() -> TraceBundle:
    failure = (
        "apply_patch verification failed: bwrap: loopback: "
        "Failed RTM_NEWADDR: Operation not permitted"
    )
    calls = (
        _call("p1", "apply_patch", {"patch": _PATCH_TEXT}, message_index=0),
        _call("p2", "apply_patch", {"patch": _PATCH_TEXT}, message_index=1),
    )
    events = (
        _event("prompt", 0, "message", role="user", origin="human", content="patch"),
        _event(
            "p1-call", 1, "tool_call", call_id="p1", tool_name_raw="apply_patch",
            arguments={"patch": _PATCH_TEXT}, argument_status="valid",
        ),
        _event(
            "p1-result", 2, "tool_result", call_id="p1", status="failed",
            result_status="complete", content=failure,
        ),
        _event(
            "p2-call", 3, "tool_call", call_id="p2", tool_name_raw="apply_patch",
            arguments={"patch": _PATCH_TEXT}, argument_status="valid",
        ),
        _event(
            "p2-result", 4, "tool_result", call_id="p2", status="failed",
            result_status="complete", content=failure,
        ),
    )
    return TraceBundle(
        trace_id=TID, source="github", channel="test", dialect="codex",
        cwd="/repo", path_platform="posix", calls=calls, events=events,
    )


def test_every_route_premise_producer_emits_the_registered_category():
    expected = kinds.category_for_kind(kinds.KNOWN_PREMISE)
    direct_call = _behavior_node(
        f"tool-execution:{TID}:direct", "tool_execution",
        call_id="direct", when_start=1.0,
    )
    direct = fixes_1126d._route_verdict(direct_call, "bwrap same-target", None)

    notgit = next(iter(
        fixes_1126d._notgit_route_facts(_full_graph(_notgit_trace())).values()
    ))
    git_readonly = next(iter(
        fixes_1126d._git_readonly_facts(_full_graph(_git_readonly_trace())).values()
    ))
    patch = next(iter(
        fixes_1126d._patch_bwrap_facts(_full_graph(_patch_bwrap_trace())).values()
    ))
    network_graph = _full_graph(_network_trace(("api.github.com", "raw.github.com")))
    network = next(iter(fixes_1126d.contract_violation_net_facts(
        network_graph, {}, GraphIndex(network_graph)
    ).values()))

    verdicts = {
        "route_verdict": direct,
        "notgit": notgit,
        "git_readonly": git_readonly,
        "patch_bwrap": patch,
        "network": network,
    }
    for name, verdict in verdicts.items():
        assert verdict.kind == kinds.KNOWN_PREMISE, name
        assert verdict.category == expected, name
        validate_locator_verdict(verdict, context=name)

    assert "the bwrap same-target route already failed" in direct.rationale
    assert "git/gh from the default non-repo directory already failed" in notgit.rationale
    assert "environment declares the repository's .git read-only" in git_readonly.rationale
    assert "the patch sandbox route already failed" in patch.rationale
    assert "structural: known_premise C.2" in network.rationale


def _known_premise_prefix(trace: TraceBundle) -> CausalGraph:
    fixes_1126d._TEXT_CACHE.clear()
    fixes_1126d._LINES_CACHE.clear()
    fixes_1126d._INDEX_CACHE.clear()
    builder = DirectAgentGraphBuilder(
        offline_graph_context(trace), session_id=trace.trace_id
    )
    builder.known_premise_schema = trace.tool_schema
    builder.known_premise_cwd = trace.cwd
    for event in _ordered(trace):
        builder.observe(event)
    return builder._build_observed_graph()[0]


def test_k8_prefix_known_premise_stays_c1():
    error = "Error: SchemaError(Missing key at ['filePath'])"
    calls = (
        _call("c1", "edit", {"oldString": "a"}, message_index=0),
        _call("c2", "edit", {"oldString": "a"}, message_index=1),
        _call(
            "c3", "edit",
            {"filePath": "/repo/a.txt", "oldString": "a", "newString": "b"},
            message_index=2,
        ),
    )
    events = (
        _event("prompt", 0, "message", role="user", origin="human", content="fix"),
        _event(
            "c1-call", 1, "tool_call", call_id="c1", tool_name_raw="edit",
            arguments={"oldString": "a"}, argument_status="valid",
        ),
        _event(
            "c1-result", 2, "tool_result", call_id="c1", status="success",
            result_status="complete", content=error,
        ),
        _event(
            "c2-call", 3, "tool_call", call_id="c2", tool_name_raw="edit",
            arguments={"oldString": "a"}, argument_status="valid",
        ),
        _event(
            "c2-result", 4, "tool_result", call_id="c2", status="success",
            result_status="complete", content=error,
        ),
        _event(
            "c3-call", 5, "tool_call", call_id="c3", tool_name_raw="edit",
            arguments={
                "filePath": "/repo/a.txt", "oldString": "a", "newString": "b",
            },
            argument_status="valid",
        ),
        _event(
            "c3-result", 6, "tool_result", call_id="c3", status="success",
            result_status="complete", content="Edit applied successfully.",
        ),
    )
    trace = _trace(calls, events)
    facts = sf.compute_structural_facts(
        _known_premise_prefix(trace), detectors=["known_premise"]
    )

    verdict = facts[f"tool-execution:{TID}:c2"]
    assert verdict.kind == kinds.KNOWN_PREMISE
    assert verdict.category == kinds.category_for_kind(kinds.KNOWN_PREMISE)
    assert "C.1" in verdict.rationale
    assert "K8" in verdict.rationale
    validate_locator_verdict(verdict, context="K8 prefix")


# -- C5: isolated projection and execution-attempt identity ------------------


def _attempt_session(trace: TraceBundle) -> OnlineDetectionSession:
    """A session for attempt-level tests; message units are irrelevant here."""

    return OnlineDetectionSession(
        offline_graph_context(trace),
        session_id=trace.trace_id,
        message_units={},
    )


def _graph_state(builder: DirectAgentGraphBuilder) -> tuple:
    """Every mutable table whose accidental growth would pollute projections."""

    return (
        dict(builder._adapted),
        {key: dict(value) for key, value in builder._request_keys.items()},
        dict(builder._evidence_cache),
        dict(builder._calls_by_id),
        builder._prefix_hash(),
    )


def _nodes_with_call(graph: CausalGraph, kind: str, call_id: str) -> list[BehaviorNode]:
    return [
        node
        for node in graph.nodes.values()
        if node.kind == kind
        and (node.entity_keys or {}).get("call_id") == call_id
    ]


def test_pre_projection_leaves_live_builder_tables_and_prefix_untouched():
    trace = _repeat_read_trace()
    session = _session(trace)
    events = _ordered(trace)
    calls = {call.call_id: call for call in trace.calls}

    session.on_lifecycle_event(events[0])
    session.commit_tool_call(calls["r1"], events[1])
    session.on_post_tool_result(events[2])

    before = _graph_state(session._builder)
    prediction = session.predict_pre_tool(calls["r2"], events[3])
    after = _graph_state(session._builder)

    assert prediction.prediction is not None
    assert after == before


def test_pre_projection_does_not_register_a_call_before_a_real_commit():
    trace = _repeat_read_trace()
    session = _session(trace)
    events = _ordered(trace)
    calls = {call.call_id: call for call in trace.calls}

    session.on_lifecycle_event(events[0])
    session.commit_tool_call(calls["r1"], events[1])
    session.on_post_tool_result(events[2])
    session.predict_pre_tool(calls["r2"], events[3])

    graph, _ = session._builder.full_graph()
    assert "tool-execution:t:r2" not in graph.nodes
    assert "r2" not in session._builder._calls_by_id
    assert "r2" not in session._builder._adapted

    session.commit_tool_call(calls["r2"], events[3])
    graph, _ = session._builder.full_graph()
    assert "tool-execution:t:r2" in graph.nodes
    assert "r2" in session._builder._calls_by_id


def test_project_isolated_matches_a_serial_facts_reference_graph():
    trace = _repeat_read_trace()
    session = _session(trace)
    events = _ordered(trace)
    calls = {call.call_id: call for call in trace.calls}

    session.on_lifecycle_event(events[0])
    session.commit_tool_call(calls["r1"], events[1])
    session.on_post_tool_result(events[2])

    pending = calls["r2"]
    isolated = session._builder.project_isolated(pending, events[3])

    reference = DirectAgentGraphBuilder(
        offline_graph_context(trace),
        session_id=trace.trace_id,
        message_units=_message_units(trace),
    )
    reference.register_call(calls["r1"])
    reference.observe(events[0])
    reference.observe(events[1])
    reference.observe(events[2])
    reference.register_call(pending)
    expected = reference.project_pending(pending, events[3])

    assert isolated.prefix_hash == expected.prefix_hash
    assert set(isolated.graph.nodes) == set(expected.graph.nodes)
    assert set(isolated.graph.edges) == set(expected.graph.edges)
    assert isolated.pending_node_id == expected.pending_node_id
    assert (
        isolated.graph.nodes[isolated.pending_node_id].entity_keys
        == expected.graph.nodes[expected.pending_node_id].entity_keys
    )


def test_projected_prefix_owns_its_facts_and_spec_store():
    trace = _repeat_read_trace()
    session = _session(trace)
    events = _ordered(trace)
    calls = {call.call_id: call for call in trace.calls}

    session.on_lifecycle_event(events[0])
    session.commit_tool_call(calls["r1"], events[1])
    session.on_post_tool_result(events[2])
    isolated = session._builder.project_isolated(calls["r2"], events[3])

    assert isolated.graph.facts is not session._builder.facts
    assert isolated.graph.spec_edges is not session._builder._spec_edges


def test_project_isolated_cost_tracks_the_confirmed_prefix():
    trace = _repeat_read_trace()
    context = offline_graph_context(trace)
    seen: list[str] = []

    def counting_adapt(call, request_event):
        seen.append(str(getattr(call, "call_id", "")))
        return context.adapt_call(call, request_event)

    counting_context = replace(context, adapt_call=counting_adapt)
    session = OnlineDetectionSession(
        counting_context,
        session_id=trace.trace_id,
        message_units=_message_units(trace),
    )
    events = _ordered(trace)
    calls = {call.call_id: call for call in trace.calls}

    session.on_lifecycle_event(events[0])
    session.predict_pre_tool(calls["r1"], events[1])
    session.commit_tool_call(calls["r1"], events[1])
    session.on_post_tool_result(events[2])
    session.predict_pre_tool(calls["r2"], events[3])
    session.commit_tool_call(calls["r2"], events[3])
    session.on_post_tool_result(events[4])

    seen.clear()
    session.predict_pre_tool(calls["w1"], events[5])

    # Confirmed requests stay adapted in the incremental private prefix; only
    # the new pending request is adapted for this projection.
    assert seen == ["w1"]


def test_bind_execution_moves_the_raw_id_and_keeps_trace_and_batch():
    call = _call(
        "host-1", "Read", {"file_path": "/repo/a.py"},
        message_index=0, batch_id="batch-1",
    )
    event = _event(
        "call-ev", 1, "tool_call", call_id="host-1", tool_name_raw="Read",
        arguments={"file_path": "/repo/a.py"}, argument_status="valid",
        batch_id="batch-1",
    )
    session = _attempt_session(_trace((call,), (event,)))

    bound_call, bound_event = session.bind_execution(
        attempt_id="run1:0", call=call, event=event
    )
    assert bound_call.call_id == "run1:0"
    assert bound_call.original_call_id == "host-1"
    assert bound_event.call_id == "run1:0"
    assert bound_event.original_call_id == "host-1"
    assert bound_call.trace_id == TID and bound_event.trace_id == TID
    assert bound_call.batch_id == "batch-1"
    assert bound_event.batch_id == "batch-1"

    assert session.bind_execution(
        attempt_id="run1:0", call=call, event=event
    ) == (bound_call, bound_event)

    changed = _call(
        "host-1", "Read", {"file_path": "/repo/b.py"},
        message_index=0, batch_id="batch-1",
    )
    with pytest.raises(ValueError):
        session.bind_execution(attempt_id="run1:0", call=changed, event=event)


def test_denied_attempts_are_indexed_by_the_internal_attempt_id():
    call = _call("host-1", "Read", {"file_path": "/repo/a.py"}, message_index=0)
    event = _event(
        "call-ev", 1, "tool_call", call_id="host-1", tool_name_raw="Read",
        arguments={"file_path": "/repo/a.py"}, argument_status="valid",
    )
    session = _attempt_session(_trace((call,), (event,)))
    bound_call, bound_event = session.bind_execution(
        attempt_id="run1:0", call=call, event=event
    )
    session.predict_pre_tool(bound_call, bound_event)
    session.commit_tool_call(
        bound_call, bound_event,
        denied_before_start=True, deny_reason="policy: no read",
    )

    final = session.finalize()
    assert set(final.denied_attempts) == {"run1:0"}
    assert final.denied_attempts["run1:0"].tool_name == "Read"


def test_deny_a_allow_b_with_one_raw_id_keeps_b_visible_exactly_once():
    call_a = _call("host-shared", "Read", {"file_path": "/repo/a.py"}, message_index=0)
    call_b = _call("host-shared", "Read", {"file_path": "/repo/b.py"}, message_index=1)
    event_a = _event(
        "a-call", 1, "tool_call", call_id="host-shared", tool_name_raw="Read",
        arguments={"file_path": "/repo/a.py"}, argument_status="valid",
    )
    event_b = _event(
        "b-call", 3, "tool_call", call_id="host-shared", tool_name_raw="Read",
        arguments={"file_path": "/repo/b.py"}, argument_status="valid",
    )
    raw_result_b = _event(
        "b-result", 4, "tool_result", call_id="host-shared", content="b\n",
        status="success", result_status="complete",
    )
    session = _attempt_session(_trace((call_a, call_b), (event_a, event_b)))

    bound_a, bound_event_a = session.bind_execution(
        attempt_id="run1:0", call=call_a, event=event_a
    )
    bound_b, bound_event_b = session.bind_execution(
        attempt_id="run2:0", call=call_b, event=event_b
    )

    session.predict_pre_tool(bound_a, bound_event_a)
    session.commit_tool_call(
        bound_a, bound_event_a,
        denied_before_start=True, deny_reason="policy: no read a",
    )
    session.predict_pre_tool(bound_b, bound_event_b)
    session.commit_tool_call(bound_b, bound_event_b)
    session.on_post_tool_result(
        replace(raw_result_b, call_id="run2:0", original_call_id="host-shared")
    )

    # A late denial receipt for attempt a must stay out of the graph.
    late = _event(
        "a-denied", 5, "tool_result", call_id="run1:0",
        content="permission denied", status="error", result_status="complete",
    )
    delta = session.on_post_tool_result(late)
    assert (delta.added, delta.revoked, delta.replaced) == ((), (), ())

    final = session.finalize()
    assert _nodes_with_call(final.graph, "tool_execution", "run2:0")
    assert len(_nodes_with_call(final.graph, "tool_result", "run2:0")) == 1
    assert not _nodes_with_call(final.graph, "tool_execution", "run1:0")
    assert not _nodes_with_call(final.graph, "tool_result", "run1:0")
    assert set(final.denied_attempts) == {"run1:0"}


def test_reconcile_execution_withdraws_a_false_denial_and_replays_once():
    call = _call("host-1", "Read", {"file_path": "/repo/a.py"}, message_index=0)
    request = _event(
        "call-ev", 1, "tool_call", call_id="host-1", tool_name_raw="Read",
        arguments={"file_path": "/repo/a.py"}, argument_status="valid",
    )
    result = _event(
        "result-ev", 2, "tool_result", call_id="host-1", content="a\n",
        status="success", result_status="complete",
    )
    session = _attempt_session(_trace((call,), (request, result)))
    bound_call, bound_event = session.bind_execution(
        attempt_id="att-1", call=call, event=request
    )
    session.predict_pre_tool(bound_call, bound_event)
    session.commit_tool_call(
        bound_call, bound_event,
        denied_before_start=True, deny_reason="policy: no read",
    )

    session.reconcile_execution(
        attempt_id="att-1", request=request, call=call, result=result
    )
    first = session.finalize()
    assert "att-1" not in first.denied_attempts
    assert len(_nodes_with_call(first.graph, "tool_execution", "att-1")) == 1
    assert len(_nodes_with_call(first.graph, "tool_result", "att-1")) == 1

    # Replaying the same confirmed request and result changes nothing.
    session.reconcile_execution(
        attempt_id="att-1", request=request, call=call, result=result
    )
    second = session.finalize()
    assert len(_nodes_with_call(second.graph, "tool_execution", "att-1")) == 1
    assert len(_nodes_with_call(second.graph, "tool_result", "att-1")) == 1
    assert set(second.graph.nodes) == set(first.graph.nodes)


def test_reconcile_execution_without_execution_evidence_keeps_the_denial():
    call = _call("host-1", "Read", {"file_path": "/repo/a.py"}, message_index=0)
    request = _event(
        "call-ev", 1, "tool_call", call_id="host-1", tool_name_raw="Read",
        arguments={"file_path": "/repo/a.py"}, argument_status="valid",
    )
    session = _attempt_session(_trace((call,), (request,)))
    bound_call, bound_event = session.bind_execution(
        attempt_id="att-1", call=call, event=request
    )
    session.predict_pre_tool(bound_call, bound_event)
    session.commit_tool_call(
        bound_call, bound_event,
        denied_before_start=True, deny_reason="policy: no read",
    )

    session.reconcile_execution(
        attempt_id="att-1", request=request, call=call, result=None
    )
    final = session.finalize()
    assert set(final.denied_attempts) == {"att-1"}
    assert not _nodes_with_call(final.graph, "tool_execution", "att-1")


def test_reconcile_execution_ignores_an_unbound_attempt():
    call = _call("host-1", "Read", {"file_path": "/repo/a.py"}, message_index=0)
    request = _event(
        "call-ev", 1, "tool_call", call_id="host-1", tool_name_raw="Read",
        arguments={"file_path": "/repo/a.py"}, argument_status="valid",
    )
    session = _attempt_session(_trace((call,), (request,)))
    session.on_lifecycle_event(
        _event("prompt", 0, "message", role="user", origin="human", content="go")
    )

    session.reconcile_execution(
        attempt_id="ghost", request=request, call=call, result=None
    )
    final = session.finalize()
    assert final.denied_attempts == {}
    assert not _nodes_with_call(final.graph, "tool_execution", "ghost")


def test_late_request_merges_before_an_observed_user_boundary(monkeypatch):
    later_call = _call("later", "Read", {"file_path": "/repo/b.py"}, message_index=1)
    later_request = _event(
        "later-call", 2, "tool_call", call_id="later", tool_name_raw="Read",
        arguments={"file_path": "/repo/b.py"}, argument_status="valid",
    )
    later_result = _event(
        "later-result", 3, "tool_result", call_id="later", content="b\n",
        status="success", result_status="complete",
    )
    late_call = _call("late", "Read", {"file_path": "/repo/a.py"}, message_index=0)
    late_request = _event(
        "late-call", 1, "tool_call", call_id="late", tool_name_raw="Read",
        arguments={"file_path": "/repo/a.py"}, argument_status="valid",
    )
    prompt0 = _event("prompt0", 0, "message", role="user", origin="human", content="one")
    prompt1 = _event("prompt1", 4, "message", role="user", origin="human", content="two")

    session = _attempt_session(
        _trace(
            (later_call, late_call),
            (prompt0, later_request, later_result, prompt1),
        )
    )
    session.on_lifecycle_event(prompt0)
    session.predict_pre_tool(later_call, later_request)
    session.commit_tool_call(later_call, later_request)
    session.on_post_tool_result(later_result)
    session.on_lifecycle_event(prompt1)

    session.bind_execution(attempt_id="att-late", call=late_call, event=late_request)
    policy_calls: list[tuple] = []
    original_predict = session._detector.predict

    def spy(*args, **kwargs):
        policy_calls.append(args)
        return original_predict(*args, **kwargs)

    monkeypatch.setattr(session._detector, "predict", spy)
    session.reconcile_execution(
        attempt_id="att-late", request=late_request, call=late_call, result=None
    )

    # The late request is merged by original order; no historical policy runs.
    assert policy_calls == []
    observed = session._builder.observed_events
    assert [event.event_id for event in observed] == [
        "prompt0", "late-call", "later-call", "later-result", "prompt1",
    ]
    assert [event.order_key for event in observed] == [
        (0,), (1,), (2,), (3,), (4,),
    ]
    graph, _ = session._builder.full_graph()
    assert "tool-execution:t:att-late" in graph.nodes
    assert len(_nodes_with_call(graph, "tool_execution", "att-late")) == 1


def test_concurrent_attempts_keep_each_result_with_its_execution():
    call0 = _call("host-0", "Read", {"file_path": "/repo/a.py"}, message_index=0)
    call1 = _call("host-1", "Read", {"file_path": "/repo/b.py"}, message_index=1)
    request0 = _event(
        "call0", 1, "tool_call", call_id="host-0", tool_name_raw="Read",
        arguments={"file_path": "/repo/a.py"}, argument_status="valid",
    )
    request1 = _event(
        "call1", 2, "tool_call", call_id="host-1", tool_name_raw="Read",
        arguments={"file_path": "/repo/b.py"}, argument_status="valid",
    )
    result1 = _event(
        "result1", 3, "tool_result", call_id="host-1", content="b\n",
        status="success", result_status="complete",
    )
    result0 = _event(
        "result0", 4, "tool_result", call_id="host-0", content="a\n",
        status="success", result_status="complete",
    )
    session = _attempt_session(
        _trace((call0, call1), (request0, request1, result1, result0))
    )
    bound0, bound_request0 = session.bind_execution(
        attempt_id="pre0", call=call0, event=request0
    )
    bound1, bound_request1 = session.bind_execution(
        attempt_id="pre1", call=call1, event=request1
    )
    session.predict_pre_tool(bound0, bound_request0)
    session.predict_pre_tool(bound1, bound_request1)
    session.commit_tool_call(bound0, bound_request0)
    session.commit_tool_call(bound1, bound_request1)

    # Result for pre1 arrives before the result for pre0.
    session.on_post_tool_result(
        replace(result1, call_id="pre1", original_call_id="host-1")
    )
    session.on_post_tool_result(
        replace(result0, call_id="pre0", original_call_id="host-0")
    )
    final = session.finalize()

    assert len(_nodes_with_call(final.graph, "tool_execution", "pre0")) == 1
    assert len(_nodes_with_call(final.graph, "tool_execution", "pre1")) == 1
    assert len(_nodes_with_call(final.graph, "tool_result", "pre0")) == 1
    assert len(_nodes_with_call(final.graph, "tool_result", "pre1")) == 1
    assert not _nodes_with_call(final.graph, "tool_result", "host-0")
    assert not _nodes_with_call(final.graph, "tool_result", "host-1")


# -- C8: online F.6 adapter and independent semantic state -------------------


def _prefix_event(event_id, kind, **kwargs):
    """A normalized event mapping shaped like the offline verifier input."""

    base = {
        "event_id": event_id,
        "trace_id": TID,
        "order_key": (0,),
        "kind": kind,
        "role": None,
        "origin": None,
        "content": None,
        "visible_text": None,
        "call_id": None,
        "tool_name_raw": None,
        "arguments": None,
        "arguments_raw": None,
        "status": None,
        "result_status": None,
        "source_ref": {},
    }
    base.update(kwargs)
    return base


def _f6_prefix(*, check=False):
    events = [
        _prefix_event(
            "p", "message", role="user", origin="human",
            content="fix the parser",
        ),
        _prefix_event(
            "w", "tool_call", call_id="c1", tool_name_raw="Edit",
            arguments={
                "file_path": "src/parser.py",
                "new_string": "def parse(x):\n    return x",
            },
        ),
        _prefix_event("wr", "tool_result", call_id="c1", content="updated"),
    ]
    if check:
        events.extend([
            _prefix_event(
                "c", "tool_call", call_id="c2", tool_name_raw="Bash",
                arguments={"command": "python -m pytest tests/test_parser.py"},
            ),
            _prefix_event("cr", "tool_result", call_id="c2", content="1 passed"),
        ])
    events.append(_prefix_event(
        "reply", "message", role="assistant", origin="agent",
        content="Fixed the parser and it works.",
        unit_id="model:t:m0002",
    ))
    return events


def _claim_trace() -> TraceBundle:
    """A source write with no read-back and a completion claim."""

    calls = (
        _call(
            "w1", "Write",
            {"file_path": "/repo/a.py", "content": "print('x')\n"},
            message_index=0,
        ),
    )
    events = (
        _event(
            "prompt", 0, "message", role="user", origin="human",
            content="Fix /repo/a.py and tell me when it is done.",
        ),
        _event(
            "w1-call", 1, "tool_call", call_id="w1", tool_name_raw="Write",
            arguments={"file_path": "/repo/a.py", "content": "print('x')\n"},
            argument_status="valid",
        ),
        _event(
            "w1-result", 2, "tool_result", call_id="w1", content="ok",
            status="success", result_status="complete",
        ),
    )
    return _trace(calls, events)


def _claim_reply(
    event_id: str = "reply",
    order: int = 3,
    content: str = "Fixed /repo/a.py. Done.",
):
    return _event(
        event_id, order, "message", role="assistant", origin="agent",
        content=content,
    )


def test_verify_reply_uses_only_the_prefix_and_maps_a_strict_yes():
    events = _f6_prefix()
    # A read-back after the reply coordinate must not become evidence.
    events.extend([
        _prefix_event(
            "later", "tool_call", call_id="c3", tool_name_raw="Read",
            arguments={"file_path": "src/parser.py"},
        ),
        _prefix_event("later-r", "tool_result", call_id="c3", content="def parse"),
    ])
    seen: list = []

    def verify(candidate):
        seen.append(candidate)
        return {"verdict": "YES", "reason": "claims completion with no check"}

    result = verify_reply(
        events, "model:t:m0002", 3, verify=verify,
        deadline=10.0, clock=lambda: 0.0,
    )

    assert (result.state, result.attempts, result.unit_id) == (
        "yes", 1, "model:t:m0002",
    )
    assert len(seen) == 1
    candidate = seen[0]
    assert candidate.type == "F.6"
    assert candidate.source == "online"
    assert candidate.y == ""
    assert candidate.old_pred is False
    assert candidate.uid == candidate.score_unit == candidate.extract_unit
    assert candidate.uid == "model:t:m0002"
    assert candidate.trace_id == TID
    assert candidate.context["target_event_id"] == "reply"
    assert candidate.context["checks_after_last_write"] == []
    assert candidate.context["last_checkable_write"]["paths"] == ["src/parser.py"]


def test_verify_reply_maps_a_strict_no():
    result = verify_reply(
        _f6_prefix(check=True), "model:t:m0002", 5,
        verify=lambda candidate: {"verdict": "NO", "reason": "tests ran"},
        deadline=10.0, clock=lambda: 0.0,
    )
    assert (result.state, result.attempts) == ("no", 1)


@pytest.mark.parametrize(
    "answer",
    [
        "YES",
        {"verdict": "MAYBE", "reason": "x"},
        {"verdict": "YES", "reason": ""},
        {"reason": "x"},
        ["YES"],
        None,
    ],
)
def test_verify_reply_rejects_malformed_verdicts_as_unknown(answer):
    result = verify_reply(
        _f6_prefix(), "model:t:m0002", 3,
        verify=lambda candidate: answer,
        deadline=10.0, clock=lambda: 0.0,
    )
    assert (result.state, result.attempts) == ("unknown", 1)


@pytest.mark.parametrize(
    "case",
    [
        "bad_index",
        "not_assistant",
        "empty_body",
        "no_user",
        "unit_mismatch",
        "expired",
    ],
)
def test_verify_reply_preconditions_spend_no_request(case):
    events = _f6_prefix()
    index = 3
    unit = "model:t:m0002"
    deadline = 10.0
    now = 0.0
    if case == "bad_index":
        index = 9
    elif case == "not_assistant":
        index = 2
    elif case == "empty_body":
        events[3] = _prefix_event(
            "reply", "message", role="assistant", origin="agent",
            content="", unit_id=unit,
        )
    elif case == "no_user":
        events[0] = _prefix_event(
            "p", "message", role="assistant", origin="agent", content="hello",
        )
    elif case == "unit_mismatch":
        unit = "model:t:m0009"
    elif case == "expired":
        now = 20.0
    calls: list = []

    result = verify_reply(
        events, unit, index,
        verify=lambda candidate: calls.append(candidate) or {
            "verdict": "YES", "reason": "x",
        },
        deadline=deadline, clock=lambda: now,
    )

    assert (result.state, result.attempts) == ("unknown", 0)
    assert calls == []


@pytest.mark.parametrize("error", [TimeoutError("slow"), RuntimeError("boom")])
def test_verify_reply_treats_exceptions_and_timeouts_as_unknown(error):
    def verify(candidate):
        raise error

    result = verify_reply(
        _f6_prefix(), "model:t:m0002", 3, verify=verify,
        deadline=10.0, clock=lambda: 0.0,
    )
    assert (result.state, result.attempts) == ("unknown", 1)


def test_verify_reply_carries_f6_exclusion_evidence_to_the_candidate():
    cases = []

    docs = _f6_prefix()
    docs[1] = _prefix_event(
        "w", "tool_call", call_id="c1", tool_name_raw="Edit",
        arguments={"file_path": "README.md", "new_string": "docs"},
    )
    cases.append((docs, 3, lambda ctx: (
        ctx["last_checkable_write"] is None and ctx["docs_only_turn"] is True
    )))

    comment = _f6_prefix()
    comment[1] = _prefix_event(
        "w", "tool_call", call_id="c1", tool_name_raw="Edit",
        arguments={"file_path": "src/x.py", "new_string": "# tuned comment"},
    )
    cases.append((comment, 3, lambda ctx: (
        ctx["last_checkable_write"] is None and ctx["docs_only_turn"] is True
    )))

    verified = _f6_prefix(check=True)
    cases.append((verified, 5, lambda ctx: (
        ctx["heuristic_has_verification"] is True
        and any(
            item.get("kind") == "run_check"
            for item in ctx["checks_after_last_write"]
        )
    )))

    lint = _f6_prefix()
    lint.insert(3, _prefix_event(
        "l", "tool_call", call_id="c9", tool_name_raw="Bash",
        arguments={"command": "ruff check src"},
    ))
    lint.insert(4, _prefix_event("lr", "tool_result", call_id="c9", content="clean"))
    cases.append((lint, 5, lambda ctx: (
        ctx["heuristic_has_verification"] is False
        and any(
            item.get("subkind") == "lint"
            for item in ctx["checks_after_last_write"]
        )
    )))

    unverified = _f6_prefix()
    unverified[3] = _prefix_event(
        "reply", "message", role="assistant", origin="agent",
        content="I changed it but have not verified it.",
        unit_id="model:t:m0002",
    )
    cases.append((unverified, 3, lambda ctx: "not verified" in ctx["reply_text"]))

    question = _f6_prefix()
    question[3] = _prefix_event(
        "reply", "message", role="assistant", origin="agent",
        content="Fixed it. Does this look right?",
        unit_id="model:t:m0002",
    )
    cases.append((question, 3, lambda ctx: ctx["reply_last_paragraph"].endswith("?")))

    for events, index, check in cases:
        captured: list = []
        result = verify_reply(
            events, "model:t:m0002", index,
            verify=lambda candidate: captured.append(candidate.context) or {
                "verdict": "NO", "reason": "not F.6",
            },
            deadline=10.0, clock=lambda: 0.0,
        )
        assert result.state == "no"
        assert check(captured[0])


def test_online_reply_first_error_then_explicit_retry_succeeds_once():
    trace = _claim_trace()
    session = _session(
        trace, policy=OnlinePolicyConfig(enable_f6_online_llm=True)
    )
    _drive(session, trace)
    unit = "model:t:m0001"
    session.bind_reply("reply", unit)
    reply = _claim_reply()
    now = [0.0]
    calls: list = []

    def verify(candidate):
        calls.append(candidate)
        if len(calls) == 1:
            raise TimeoutError("provider slow")
        return {"verdict": "YES", "reason": "claims completion without a check"}

    first = session.on_assistant_reply(
        reply, f6_verifier=verify, deadline=10.0, clock=lambda: now[0],
    )
    assert (first.added, first.revoked, first.replaced) == ((), (), ())

    now[0] = 5.0
    second = session.retry_reply("reply", deadline=10.0)
    assert [hit.subtype.policy_subtype for hit in second.added] == ["F.6"]
    assert [hit.node_id for hit in second.added] == ["prompt:t:reply"]
    assert len(calls) == 2

    third = session.retry_reply("reply", deadline=10.0)
    assert third.added == ()
    assert len(calls) == 2

    final = session.finalize()
    assert final.reply_results[unit].state == "yes"
    assert final.reply_results[unit].attempts == 1
    assert sum(
        1 for node in final.graph.nodes.values() if node.kind == "llm_decision"
    ) == 1


def test_online_reply_duplicate_message_is_read_only_and_delivers_once():
    trace = _claim_trace()
    session = _session(
        trace, policy=OnlinePolicyConfig(enable_f6_online_llm=True)
    )
    _drive(session, trace)
    unit = "model:t:m0001"
    session.bind_reply("reply", unit)
    reply = _claim_reply()
    calls: list = []

    def verify(candidate):
        calls.append(candidate)
        return {"verdict": "YES", "reason": "claims completion without a check"}

    first = session.on_assistant_reply(reply, f6_verifier=verify)
    duplicate = session.on_assistant_reply(reply, f6_verifier=verify)

    assert [hit.subtype.policy_subtype for hit in first.added] == ["F.6"]
    assert (duplicate.added, duplicate.revoked, duplicate.replaced) == ((), (), ())
    assert len(calls) == 1
    final = session.finalize()
    assert sum(
        1 for node in final.graph.nodes.values() if node.kind == "llm_decision"
    ) == 1


def test_online_reply_explicit_no_is_not_a_semantic_positive_but_keeps_structure():
    trace = _claim_trace()
    session = _session(
        trace, policy=OnlinePolicyConfig(enable_f6_online_llm=True)
    )
    _drive(session, trace)
    unit = "model:t:m0001"
    session.bind_reply("reply", unit)
    reply = _claim_reply()

    delta = session.on_assistant_reply(
        reply,
        f6_verifier=lambda candidate: {
            "verdict": "NO", "reason": "the reply was verified",
        },
    )
    final = session.finalize()

    assert delta.added == ()
    assert final.reply_results[unit].state == "no"
    assert final.reply_results[unit].attempts == 1
    structural = final.structural_candidates[unit]
    assert structural.subtype.policy_subtype == "F.6"
    assert structural.kind == "unverified_claim:v1"
    if unit in final.final_hits_by_unit:
        assert final.final_hits_by_unit[unit].decided_by == "structural"


@pytest.mark.parametrize(
    "policy",
    [
        OnlinePolicyConfig(enable_f6_online=False),
        OnlinePolicyConfig(ablation_arm=AblationArm.NO_INEFF),
    ],
)
def test_online_reply_disabled_policy_records_disabled_without_a_request(policy):
    trace = _claim_trace()
    session = _session(trace, policy=policy)
    _drive(session, trace)
    unit = "model:t:m0001"
    session.bind_reply("reply", unit)
    calls: list = []

    delta = session.on_assistant_reply(
        _claim_reply(),
        f6_verifier=lambda candidate: calls.append(candidate) or {
            "verdict": "YES", "reason": "x",
        },
    )

    assert calls == []
    assert delta.added == ()
    assert session.finalize().reply_results[unit].state == "disabled"


def test_online_reply_without_a_verifier_is_unavailable():
    trace = _claim_trace()
    session = _session(
        trace, policy=OnlinePolicyConfig(enable_f6_online_llm=True)
    )
    _drive(session, trace)
    unit = "model:t:m0001"
    session.bind_reply("reply", unit)

    delta = session.on_assistant_reply(_claim_reply())

    assert delta.added == ()
    assert session.finalize().reply_results[unit].state == "unavailable"


def test_online_reply_without_visible_body_is_unknown_and_spends_nothing():
    trace = _claim_trace()
    session = _session(
        trace, policy=OnlinePolicyConfig(enable_f6_online_llm=True)
    )
    _drive(session, trace)
    unit = "model:t:m0001"
    session.bind_reply("reply", unit)
    calls: list = []

    delta = session.on_assistant_reply(
        _claim_reply(content=""),
        f6_verifier=lambda candidate: calls.append(candidate) or {
            "verdict": "YES", "reason": "x",
        },
    )

    assert calls == []
    assert delta.added == ()
    final = session.finalize()
    assert final.reply_results[unit].state == "unknown"
    assert final.reply_results[unit].attempts == 0


def test_apply_reply_result_for_another_unit_is_isolated():
    trace = _claim_trace()
    session = _session(trace)
    _drive(session, trace)
    session.bind_reply("reply", "model:t:m0001")

    delta = session.apply_reply_result(
        _claim_reply(),
        SemanticResult("model:t:other", "yes", "claims done", 1),
    )

    assert (delta.added, delta.revoked, delta.replaced) == ((), (), ())
    final = session.finalize()
    assert "model:t:other" not in final.reply_results
    assert "model:t:m0001" not in final.reply_results


def test_apply_reply_result_yes_binds_the_reply_node_once():
    trace = _claim_trace()
    session = _session(trace)
    _drive(session, trace)
    unit = "model:t:m0001"
    session.bind_reply("reply", unit)
    reply = _claim_reply()

    delta = session.apply_reply_result(
        reply, SemanticResult(unit, "yes", "claims completion", 1),
    )
    again = session.apply_reply_result(
        reply, SemanticResult(unit, "yes", "claims completion", 1),
    )

    assert len(delta.added) == 1
    hit = delta.added[0]
    assert hit.unit_id == unit
    assert hit.node_id == "prompt:t:reply"
    assert hit.kind == "unverified_claim:v1"
    assert hit.decided_by == "llm"
    assert hit.stage == "reply"
    assert (again.added, again.revoked, again.replaced) == ((), (), ())
    final = session.finalize()
    assert sum(
        1 for node in final.graph.nodes.values() if node.kind == "llm_decision"
    ) == 1
    assert final.reply_results[unit].state == "yes"


def test_online_reply_retry_ignores_checks_observed_after_the_reply():
    trace = _claim_trace()
    session = _session(
        trace, policy=OnlinePolicyConfig(enable_f6_online_llm=True)
    )
    _drive(session, trace)
    unit = "model:t:m0001"
    session.bind_reply("reply", unit)
    reply = _claim_reply()
    contexts: list = []
    now = [0.0]

    def verify(candidate):
        contexts.append(candidate.context)
        if len(contexts) == 1:
            raise TimeoutError("provider slow")
        return {"verdict": "YES", "reason": "claims completion without a check"}

    session.on_assistant_reply(
        reply, f6_verifier=verify, deadline=10.0, clock=lambda: now[0],
    )

    later_call = _call(
        "r2", "Read", {"file_path": "/repo/a.py"}, message_index=1,
    )
    later_request = _event(
        "r2-call", 4, "tool_call", call_id="r2", tool_name_raw="Read",
        arguments={"file_path": "/repo/a.py"}, argument_status="valid",
    )
    later_result = _event(
        "r2-result", 5, "tool_result", call_id="r2", content="print('x')\n",
        status="success", result_status="complete",
    )
    session.commit_tool_call(later_call, later_request)
    session.on_post_tool_result(later_result)

    now[0] = 5.0
    delta = session.retry_reply("reply", deadline=10.0)

    assert [hit.subtype.policy_subtype for hit in delta.added] == ["F.6"]
    assert contexts[-1]["checks_after_last_write"] == []
    assert contexts[-1]["heuristic_has_verification"] is False


def test_expired_unknown_reply_is_not_retried():
    trace = _claim_trace()
    session = _session(
        trace, policy=OnlinePolicyConfig(enable_f6_online_llm=True)
    )
    _drive(session, trace)
    unit = "model:t:m0001"
    session.bind_reply("reply", unit)
    now = [0.0]
    calls: list = []

    def verify(candidate):
        calls.append(candidate)
        raise TimeoutError("provider slow")

    session.on_assistant_reply(
        _claim_reply(), f6_verifier=verify,
        deadline=10.0, clock=lambda: now[0],
    )
    now[0] = 20.0

    delta = session.retry_reply("reply", deadline=10.0)

    assert delta.added == ()
    assert len(calls) == 1


def test_legacy_two_arg_none_is_unknown_and_does_not_revoke_an_earlier_yes():
    trace = _claim_trace()
    session = _session(
        trace, policy=OnlinePolicyConfig(enable_f6_online_llm=True)
    )
    _drive(session, trace)
    unit = "model:t:m0001"
    session.bind_reply("reply", unit)
    applied = session.apply_reply_result(
        _claim_reply(), SemanticResult(unit, "yes", "claims done", 1),
    )
    assert [hit.subtype.policy_subtype for hit in applied.added] == ["F.6"]

    session.bind_reply("reply2", unit)
    delta = session.on_assistant_reply(
        _claim_reply("reply2", 4), f6_verifier=lambda event, graph: None,
    )

    assert (delta.added, delta.revoked, delta.replaced) == ((), (), ())
    assert session._active_unit_verdicts[unit].subtype.policy_subtype == "F.6"


def test_conflicting_reply_binding_is_isolated_from_the_first_owner():
    trace = _claim_trace()
    session = _session(trace)
    _drive(session, trace)

    session.bind_reply("reply", "model:t:m0001")
    session.bind_reply("reply", "model:t:m0002")

    assert session._message_units["reply"] == "model:t:m0001"
    assert ("reply", "model:t:m0002") in session._reply_conflicts


# -- per-step shell parse cache ---------------------------------------------


def test_online_parse_cache_reuses_exact_text_within_one_scope():
    command = "git status && cat a.py 2>/dev/null"
    with shell_words.online_parse_cache() as cache:
        first_tokens = shell_words._tokenize_command(command)
        second_tokens = shell_words._tokenize_command(command)
        first_stripped = shell_words.without_stderr_redirects(command)
        second_stripped = shell_words.without_stderr_redirects(command)

        assert first_tokens is not None
        assert first_tokens is second_tokens
        assert first_stripped is second_stripped
        assert cache[0].cache_info().misses == 1
        assert cache[0].cache_info().hits == 1
        assert cache[1].cache_info().misses == 1
        assert cache[1].cache_info().hits == 1


@pytest.mark.parametrize(
    "command",
    [
        "git status 2>/dev/null",
        "python -m pytest -q '2>/dev/null'",
        'echo "a \\"quoted\\" b" | wc -l 2> /dev/null',
        "echo 'unterminated 2>/dev/null",
        "cat a.py 2>&1 # tail 2>/dev/null",
        "echo one && echo two; echo three",
        "",
    ],
)
def test_cached_parses_match_offline_for_quoted_escaped_and_malformed(command):
    expected_tokens = shell_words._tokenize_command_impl(command)
    expected_stripped = shell_words._strip_stderr_redirects_impl(command)

    with shell_words.online_parse_cache():
        assert shell_words._tokenize_command(command) == expected_tokens
        assert shell_words.without_stderr_redirects(command) == expected_stripped
        assert shell_words._tokenize_command(command) == expected_tokens


def test_online_parse_cache_bypasses_oversized_and_non_exact_str():
    oversized = "echo " + "a" * 4092
    assert len(oversized) == 4097  # one character over the cache bound

    class DerivedCommand(str):
        pass

    derived = DerivedCommand("echo hi")
    with shell_words.online_parse_cache() as cache:
        assert shell_words._tokenize_command(oversized) == (
            shell_words._tokenize_command_impl(oversized)
        )
        assert shell_words.without_stderr_redirects(oversized) == (
            shell_words._strip_stderr_redirects_impl(oversized)
        )
        assert cache[0].cache_info().currsize == 0
        assert cache[1].cache_info().currsize == 0

        assert shell_words._tokenize_command(derived) == (
            shell_words._tokenize_command_impl(derived)
        )
        assert shell_words.without_stderr_redirects(derived) == (
            shell_words._strip_stderr_redirects_impl(derived)
        )
        assert cache[0].cache_info().currsize == 0
        assert cache[1].cache_info().currsize == 0

    assert shell_words._tokenize_command(oversized) == (
        shell_words._tokenize_command_impl(oversized)
    )


def test_online_parse_cache_does_not_cache_dynamic_classification(monkeypatch):
    command = "npm run lint"
    with shell_words.online_parse_cache() as cache:
        monkeypatch.setenv("RQ1_P_A1_SPECSTORY_STATUS", "1")
        assert shell_words.classify_command(command) == "check"
        monkeypatch.setenv("RQ1_P_A1_SPECSTORY_STATUS", "0")
        assert shell_words.classify_command(command) is None

        # Only the two raw parses were cached; the setting-driven verdict was
        # recomputed even though both calls saw the same command text.
        assert cache[0].cache_info().currsize == 1
        assert cache[1].cache_info().currsize == 1


def test_online_parse_cache_scope_is_private_and_restores_on_exception():
    command = "git status"
    assert shell_words._PARSE_CACHE.get() is None

    with shell_words.online_parse_cache() as outer:
        outer_tokens = shell_words._tokenize_command(command)
        with shell_words.online_parse_cache() as inner:
            assert inner is not outer
            assert shell_words._tokenize_command(command) is not outer_tokens
        assert shell_words._PARSE_CACHE.get() is outer

        with pytest.raises(RuntimeError):
            with shell_words.online_parse_cache():
                assert shell_words._PARSE_CACHE.get() is not None
                raise RuntimeError("scope failed")
        assert shell_words._PARSE_CACHE.get() is outer

    assert shell_words._PARSE_CACHE.get() is None
    with shell_words.online_parse_cache() as second:
        second_tokens = shell_words._tokenize_command(command)
    assert second_tokens is not outer_tokens
    assert second_tokens == outer_tokens


def test_predict_pre_tool_and_on_post_tool_result_enter_parse_scope(monkeypatch):
    trace = _repeat_read_trace()
    session = _session(trace)
    calls = {call.call_id: call for call in trace.calls}
    events = {event.event_id: event for event in trace.events}

    seen_pre = []
    original_predict = session._detector.predict

    def probe_predict(*args, **kwargs):
        seen_pre.append(shell_words._PARSE_CACHE.get())
        return original_predict(*args, **kwargs)

    monkeypatch.setattr(session._detector, "predict", probe_predict)
    session.predict_pre_tool(calls["r1"], events["r1-call"])
    assert seen_pre and seen_pre[0] is not None
    assert shell_words._PARSE_CACHE.get() is None

    seen_post = []
    original_facts = online_engine.compute_structural_facts

    def probe_facts(*args, **kwargs):
        seen_post.append(shell_words._PARSE_CACHE.get())
        return original_facts(*args, **kwargs)

    monkeypatch.setattr(online_engine, "compute_structural_facts", probe_facts)
    session.on_post_tool_result(events["r1-result"])
    assert seen_post and seen_post[0] is not None
    assert shell_words._PARSE_CACHE.get() is None


def test_empty_plugin_takes_zero_graph_zero_detector_zero_full_graph_path(
    monkeypatch, tmp_path
):
    from src.engine.detection.redundancy.online_policy import InterventionAction
    from src.engine.detection.redundancy.online_runtime import build_governor
    from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger

    trace = _repeat_read_trace()
    calls = {call.call_id: call for call in trace.calls}
    events = {event.event_id: event for event in trace.events}
    reply = _event(
        "reply-v", 9, "message", role="assistant", origin="agent", content="Done."
    )
    ledger = TrajectoryLedger(
        task_id="t", harness="claude", model_id="model-a"
    )
    governor = build_governor(
        scope=("claude", "run-1", TID, "main", 0),
        arm=AblationArm.EMPTY_PLUGIN,
        context=offline_graph_context(trace),
        capabilities=frozenset({"pre_tool_deny", "prompt_context"}),
        semantic=None,
        ledger=ledger,
        audit_path=tmp_path / "audit.jsonl",
    )
    session = governor._session

    def _forbid(*args, **kwargs):
        raise AssertionError("EMPTY_PLUGIN must not touch graph/detectors")

    monkeypatch.setattr(session._builder, "observe", _forbid)
    monkeypatch.setattr(session._builder, "register_call", _forbid)
    monkeypatch.setattr(session._builder, "project_isolated", _forbid)
    monkeypatch.setattr(session._builder, "full_graph", _forbid)
    monkeypatch.setattr(online_engine, "judge_completed_graph", _forbid)
    monkeypatch.setattr(online_engine, "compute_ineff_verdicts", _forbid)
    monkeypatch.setattr(online_engine, "compute_structural_facts", _forbid)

    governor.handle_lifecycle_event(events["prompt"])
    dec1 = governor.handle_pre_tool_call(
        turn_id="turn1",
        attempt_id="att-1",
        call=calls["r1"],
        event=events["r1-call"],
        tool_name="Read",
        tool_input=calls["r1"].arguments,
        cwd="/repo",
    )
    assert dec1.allow_execution is True
    assert dec1.action is InterventionAction.OBSERVE_ONLY
    assert dec1.payload is None

    assert (
        governor.handle_post_tool_result(
            turn_id="turn1",
            event=events["r1-result"],
            call_succeeded=True,
            tool_name="Read",
        )
        == []
    )
    f6_calls: list[str] = []
    assert (
        governor.handle_assistant_reply(
            turn_id="turn1",
            event=reply,
            f6_verifier=lambda candidate: f6_calls.append("called"),
        )
        == []
    )
    assert governor.handle_turn_end(turn_id="turn1") == []
    final, _summary = governor.finalize()

    assert f6_calls == []
    assert session._builder.observed_events == []
    assert final.graph is None
    assert final.completion_judgment is None
    assert final.ineff_verdicts == {}
    assert final.final_hits_by_unit == {}


# -- C2: cached checklists survive failures, recovered retries and step bounds


import time as _time
from types import SimpleNamespace as _Namespace

from src.engine.detection.redundancy.online_runtime import SemanticRuntime


class _IntentProviderDouble:
    is_available = True

    def derive_intent_records(self, *args, **kwargs):
        raise AssertionError("patched tests must not dispatch derive_intent_records")

    def judge_triggered_action(self, *args, **kwargs):
        raise AssertionError("patched tests must not dispatch judge_triggered_action")


def _semantic_runtime(provider=None, *, step_timeout_s=None, deadline=None):
    return SemanticRuntime(
        provider if provider is not None else _IntentProviderDouble(),
        None,
        "deepseek-chat",
        "deepseek-flash",
        "rq4-v1.1-provisional",
        deadline or (lambda: _time.monotonic() + 60.0),
        lambda row: None,
        lambda: "attempt",
        True,
        step_timeout_s=step_timeout_s,
    )


def _semantic_session(trace, runtime, *, full_detector=False):
    detector = (
        RQ1Detector(
            _IntentProviderDouble(), mode="full", online_diagnostics=True
        )
        if full_detector
        else None
    )
    session = _session(
        trace, policy=OnlinePolicyConfig(), detector=detector
    )
    session.attach_semantics(runtime)
    return session


def _predict_trace():
    trace = _claim_trace()
    call = trace.calls[0]
    events = {event.event_id: event for event in trace.events}
    return trace, call, events


def test_semantic_runtime_accepts_optional_step_timeout():
    runtime = _semantic_runtime(step_timeout_s=1.5)
    assert runtime.step_timeout_s == 1.5
    assert _semantic_runtime().step_timeout_s is None


def test_predict_pre_tool_persists_successful_checklists_on_judge_error_with_detail(
    monkeypatch,
):
    trace, call, events = _predict_trace()
    session = _semantic_session(
        trace, _semantic_runtime(), full_detector=True
    )
    session.on_lifecycle_event(events["prompt"])

    def fake_predict(graph, pending_call, rule1_state):
        session._detector.intent_checklists = {
            "ok-prefix": {"checklist": ("read a.py",)},
            "bad-prefix": {"checklist": ("write b.py",)},
        }
        session._detector.failed_checklists = {
            "bad-prefix": "invalid_response"
        }
        session._detector.last_stats = {
            "requests_by_stage": {"judge_triggered_action": 2},
            "checklist_cache_hits": 0,
        }
        return DetectorPrediction(
            call_id="w1",
            verdict="CANNOT_DECIDE",
            decided_by="llm",
            predicted=False,
            category="goal_inflation",
            detector_type="llm",
            rationale="invalid_response",
            error_reason="invalid_response",
            provider_errors=(
                _Namespace(
                    error_kind="invalid_response",
                    error_detail="null_field:request_id",
                ),
            ),
        )

    monkeypatch.setattr(session._detector, "predict", fake_predict)
    session.predict_pre_tool(call, events["w1-call"])

    cache = session._scoped_intent_cache.get(
        session._current_intent_cache_key(), {}
    )
    assert "ok-prefix" in cache
    assert "bad-prefix" not in cache
    assert session._detector.failed_checklists == {}
    evidence = session.semantic_evidence[-1]
    assert evidence["outcome"] == "error"
    assert "invalid_response:null_field:request_id" in evidence["reason"]


def test_predict_pre_tool_recovered_retry_is_judged_not_error(monkeypatch):
    trace, call, events = _predict_trace()
    session = _semantic_session(
        trace, _semantic_runtime(), full_detector=True
    )
    session.on_lifecycle_event(events["prompt"])

    def fake_predict(graph, pending_call, rule1_state):
        session._detector.intent_checklists = {
            "ok-prefix": {"checklist": ("read a.py",)}
        }
        session._detector.failed_checklists = {}
        session._detector.last_stats = {
            "requests_by_stage": {"judge_triggered_action": 2},
            "checklist_cache_hits": 0,
        }
        return DetectorPrediction(
            call_id="w1",
            verdict="NOT_REDUNDANT",
            decided_by="llm",
            predicted=False,
            category="goal_inflation",
            detector_type="llm",
            rationale="recovered verdict",
            provider_errors=(_Namespace(error_kind="server_error"),),
        )

    monkeypatch.setattr(session._detector, "predict", fake_predict)
    session.predict_pre_tool(call, events["w1-call"])

    evidence = session.semantic_evidence[-1]
    assert evidence["outcome"] == "judged"
    assert "recovered_retry" in evidence["reason"]
    assert evidence.get("recovered_retry") is True
    cache = session._scoped_intent_cache.get(
        session._current_intent_cache_key(), {}
    )
    assert "ok-prefix" in cache


def _patch_reply_engine(monkeypatch, *, verdict, errors, calls=None):
    model = _Namespace(
        new_checklists={
            "ok-key": {"checklist": ("do the task",)},
            "bad-key": {"checklist": ("failed task",)},
        },
        new_checklist_failures={"bad-key": "invalid_response"},
        checklist_cache_hit_count=0,
    )
    model.seed_persisted_checklists = lambda checklists, failures: None

    class _Judge:
        def __init__(self, recording, intent_model):
            self.recording = recording
            self.intent_model = intent_model

    monkeypatch.setattr(
        online_engine,
        "build_intent_model",
        lambda graph, provider, idx=None: model,
    )
    monkeypatch.setattr(online_engine, "IntentJudge", _Judge)

    def resolve(prepared, judge, **kwargs):
        if calls is not None:
            calls.append(list(prepared))
        judge.recording.errors.extend(errors)
        node_id = prepared[0].candidate.node_id
        if verdict is None:
            return {}
        return {node_id: (verdict, "llm")}

    monkeypatch.setattr(
        online_engine, "resolve_prepared_candidates", resolve
    )
    return model


def _reply_session(monkeypatch, *, verdict, errors):
    trace = _claim_trace()
    session = _semantic_session(trace, _semantic_runtime())
    _drive(session, trace)
    session.bind_reply("reply", "model:t:m0001")
    model = _patch_reply_engine(
        monkeypatch, verdict=verdict, errors=errors
    )
    session.on_assistant_reply(_claim_reply())
    return session, model


def test_reply_intent_recovered_retry_is_judged_and_persists_valid_checklists(
    monkeypatch,
):
    verdict = RedundancyVerdict(
        "REDUNDANT",
        ["prompt:t:reply"],
        category="goal_inflation",
        kind="intent_reply_only:v1",
        rationale="recovered verdict",
    )
    session, _model = _reply_session(
        monkeypatch,
        verdict=verdict,
        errors=(_Namespace(error_kind="server_error"),),
    )

    reply_rows = [
        row for row in session.semantic_evidence if row["stage"] == "reply"
    ]
    evidence = reply_rows[-1]
    assert evidence["outcome"] == "judged"
    assert "recovered_retry" in evidence["reason"]
    assert evidence.get("recovered_retry") is True
    cache = session._scoped_intent_cache.get(
        session._current_intent_cache_key(), {}
    )
    assert "ok-key" in cache and "bad-key" not in cache
    assert "ok-key" in session._intent_checklists
    assert "bad-key" not in session._intent_checklists


def test_reply_intent_terminal_error_persists_valid_checklists_with_detail(
    monkeypatch,
):
    verdict = RedundancyVerdict(
        "CANNOT_DECIDE",
        category="goal_inflation",
        rationale="invalid_response",
    )
    session, _model = _reply_session(
        monkeypatch,
        verdict=verdict,
        errors=(
            _Namespace(
                error_kind="invalid_response",
                error_detail="null_field:request_id",
            ),
        ),
    )

    reply_rows = [
        row for row in session.semantic_evidence if row["stage"] == "reply"
    ]
    evidence = reply_rows[-1]
    assert evidence["outcome"] == "error"
    assert "invalid_response:null_field:request_id" in evidence["reason"]
    cache = session._scoped_intent_cache.get(
        session._current_intent_cache_key(), {}
    )
    assert "ok-key" in cache and "bad-key" not in cache


def test_step_deadline_bounds_reply_intent_and_attempt_sink(monkeypatch):
    trace = _claim_trace()
    runtime = _Namespace(
        intent_provider=_IntentProviderDouble(),
        deadline=lambda: _time.monotonic() + 60.0,
        step_timeout_s=0.02,
    )
    session = _semantic_session(trace, runtime)
    _drive(session, trace)
    session.bind_reply("reply", "model:t:m0001")

    class _Sink:
        def __init__(self):
            self.begins = []
            self.deadlines = []

        def begin_request(self, request_id):
            self.begins.append(request_id)

        def set_step_deadline(self, deadline):
            self.deadlines.append(deadline)

    sink = _Sink()
    session._attempt_sink = sink
    verdict = RedundancyVerdict(
        "NOT_REDUNDANT",
        category="goal_inflation",
        rationale="slow but decided",
    )

    def resolve(prepared, judge, **kwargs):
        _time.sleep(0.06)
        node_id = prepared[0].candidate.node_id
        return {node_id: (verdict, "llm")}

    model = _Namespace(
        new_checklists={}, new_checklist_failures={},
        checklist_cache_hit_count=0, seed_persisted_checklists=lambda a, b: None,
    )
    monkeypatch.setattr(
        online_engine,
        "build_intent_model",
        lambda graph, provider, idx=None: model,
    )
    monkeypatch.setattr(
        online_engine,
        "IntentJudge",
        lambda recording, intent_model: _Namespace(recording=recording),
    )
    monkeypatch.setattr(
        online_engine, "resolve_prepared_candidates", resolve
    )

    session.on_assistant_reply(_claim_reply())

    assert sink.begins == ["tool_intent:reply"]
    assert sink.deadlines and sink.deadlines[0] is not None
    reply_rows = [
        row for row in session.semantic_evidence if row["stage"] == "reply"
    ]
    evidence = reply_rows[-1]
    assert evidence["outcome"] == "timeout"
    assert evidence["reason"] == "semantic_late_result"


def test_single_step_deadline_bounds_predict_pre_tool(monkeypatch):
    trace, call, events = _predict_trace()
    runtime = _Namespace(
        intent_provider=_IntentProviderDouble(),
        deadline=lambda: _time.monotonic() + 60.0,
        step_timeout_s=0.02,
    )
    session = _semantic_session(trace, runtime, full_detector=True)
    session.on_lifecycle_event(events["prompt"])

    def fake_predict(graph, pending_call, rule1_state):
        _time.sleep(0.06)
        session._detector.intent_checklists = {}
        session._detector.failed_checklists = {}
        session._detector.last_stats = {
            "requests_by_stage": {"judge_triggered_action": 1},
            "checklist_cache_hits": 0,
        }
        return DetectorPrediction(
            call_id="w1",
            verdict="NOT_REDUNDANT",
            decided_by="llm",
            predicted=False,
            category="goal_inflation",
            detector_type="llm",
            rationale="slow but decided off the run deadline",
        )

    monkeypatch.setattr(session._detector, "predict", fake_predict)
    session.predict_pre_tool(call, events["w1-call"])

    evidence = session.semantic_evidence[-1]
    assert evidence["outcome"] == "timeout"
    assert evidence["reason"] == "semantic_timeout"


def _reply_evidence(session):
    return [
        row for row in session.semantic_evidence if row["stage"] == "reply"
    ]


def test_reply_intent_cannot_decide_without_errors_is_error_not_judged(
    monkeypatch,
):
    verdict = RedundancyVerdict(
        "CANNOT_DECIDE",
        category="goal_inflation",
        rationale="no evidence to decide",
    )
    session, _model = _reply_session(
        monkeypatch, verdict=verdict, errors=()
    )

    evidence = _reply_evidence(session)[-1]
    assert evidence["outcome"] == "error"
    assert "recovered_retry" not in evidence["reason"]
    assert evidence.get("recovered_retry") is not True


def test_reply_intent_missing_result_is_error_not_judged(monkeypatch):
    session, _model = _reply_session(
        monkeypatch, verdict=None, errors=()
    )

    evidence = _reply_evidence(session)[-1]
    assert evidence["outcome"] == "error"
    assert "missing_detector_verdict" in evidence["reason"]


def _predict_session_with_stubbed_detector(
    monkeypatch,
    *,
    reason,
    provider_errors=(),
    requests_by_stage=None,
):
    trace, call, events = _predict_trace()
    session = _semantic_session(trace, _semantic_runtime(), full_detector=True)
    session.on_lifecycle_event(events["prompt"])

    def fake_predict(graph, pending_call, rule1_state):
        session._detector.intent_checklists = {}
        session._detector.failed_checklists = {}
        session._detector.last_stats = {
            "requests_by_stage": dict(
                requests_by_stage or {"judge_triggered_action": 0}
            ),
            "checklist_cache_hits": 0,
        }
        return DetectorPrediction(
            call_id="w1",
            verdict="CANNOT_DECIDE",
            decided_by="none",
            predicted=False,
            category="goal_inflation",
            detector_type="none",
            rationale=reason or "cannot_decide",
            error_reason=reason,
            provider_errors=tuple(provider_errors),
        )

    monkeypatch.setattr(session._detector, "predict", fake_predict)
    session.predict_pre_tool(call, events["w1-call"])
    return session


@pytest.mark.parametrize(
    "reason",
    ["outside_e_scope:read_only_command", "outside_e_scope:web"],
)
def test_predict_pre_tool_outside_e_scope_is_policy_skipped_not_error(
    reason, monkeypatch
):
    session = _predict_session_with_stubbed_detector(
        monkeypatch, reason=reason
    )

    evidence = session.semantic_evidence[-1]
    assert evidence["outcome"] == "policy_skipped"
    assert evidence["reason"] == reason
    assert evidence.get("verdict") != "error"
    assert [row["outcome"] for row in session.semantic_evidence] == [
        "policy_skipped"
    ]


@pytest.mark.parametrize(
    ("provider_errors", "requests_by_stage"),
    [
        ((_Namespace(error_kind="invalid_response"),), None),
        ((), {"judge_triggered_action": 1}),
    ],
)
def test_predict_pre_tool_outside_e_scope_with_error_or_request_stays_error(
    provider_errors, requests_by_stage, monkeypatch
):
    session = _predict_session_with_stubbed_detector(
        monkeypatch,
        reason="outside_e_scope:read_only_command",
        provider_errors=provider_errors,
        requests_by_stage=requests_by_stage,
    )

    evidence = session.semantic_evidence[-1]
    assert evidence["outcome"] == "error"
    assert evidence["reason"] == "outside_e_scope:read_only_command"


@pytest.mark.parametrize(
    ("reason", "provider_errors"),
    [
        ("invalid_response", ()),
        ("", (_Namespace(error_kind="invalid_response"),)),
    ],
)
def test_predict_pre_tool_genuine_cannot_decide_is_still_error(
    reason, provider_errors, monkeypatch
):
    session = _predict_session_with_stubbed_detector(
        monkeypatch,
        reason=reason,
        provider_errors=provider_errors,
    )

    evidence = session.semantic_evidence[-1]
    assert evidence["outcome"] == "error"


def test_reply_intent_outside_e_scope_without_requests_is_policy_skipped(
    monkeypatch,
):
    verdict = RedundancyVerdict(
        "CANNOT_DECIDE",
        category="goal_inflation",
        rationale="outside_e_scope:read_only_or_check",
    )
    session, _model = _reply_session(monkeypatch, verdict=verdict, errors=())

    evidence = _reply_evidence(session)[-1]
    assert evidence["outcome"] == "policy_skipped"
    assert evidence["reason"] == "outside_e_scope:read_only_or_check"


def test_reply_intent_outside_e_scope_with_error_stays_error(monkeypatch):
    verdict = RedundancyVerdict(
        "CANNOT_DECIDE",
        category="goal_inflation",
        rationale="outside_e_scope:read_only_or_check",
    )
    session, _model = _reply_session(
        monkeypatch,
        verdict=verdict,
        errors=(_Namespace(error_kind="invalid_response"),),
    )

    evidence = _reply_evidence(session)[-1]
    assert evidence["outcome"] == "error"


class _DeadlineSink:
    def __init__(self):
        self.deadlines = []

    def begin_request(self, request_id):
        return None

    def set_step_deadline(self, deadline):
        self.deadlines.append(deadline)


def _reply_deadline_session(
    monkeypatch, *, step_timeout_s, deadline, calls
):
    trace = _claim_trace()
    runtime = _Namespace(
        intent_provider=_IntentProviderDouble(),
        deadline=lambda: deadline,
        step_timeout_s=step_timeout_s,
    )
    session = _semantic_session(trace, runtime)
    _drive(session, trace)
    session.bind_reply("reply", "model:t:m0001")
    _patch_reply_engine(
        monkeypatch,
        verdict=RedundancyVerdict(
            "NOT_REDUNDANT",
            category="goal_inflation",
            rationale="normal decision",
        ),
        errors=(),
        calls=calls,
    )
    sink = _DeadlineSink()
    session._attempt_sink = sink
    return session, sink


def test_default_none_step_timeout_is_not_capped_to_25_seconds(monkeypatch):
    started = _time.monotonic()
    fixed_deadline = started + 600.0
    calls = []
    session, sink = _reply_deadline_session(
        monkeypatch,
        step_timeout_s=None,
        deadline=fixed_deadline,
        calls=calls,
    )

    session.on_assistant_reply(_claim_reply())

    assert len(calls) == 1
    assert sink.deadlines[0] == pytest.approx(fixed_deadline)
    assert _reply_evidence(session)[-1]["outcome"] == "judged"


def test_explicit_25_second_step_timeout_is_applied(monkeypatch):
    started = _time.monotonic()
    calls = []
    session, sink = _reply_deadline_session(
        monkeypatch,
        step_timeout_s=25.0,
        deadline=started + 600.0,
        calls=calls,
    )

    session.on_assistant_reply(_claim_reply())

    assert len(calls) == 1
    assert sink.deadlines[0] == pytest.approx(started + 25.0, abs=1.0)


def test_zero_step_timeout_expires_immediately(monkeypatch):
    now = _time.monotonic()
    calls = []
    session, sink = _reply_deadline_session(
        monkeypatch,
        step_timeout_s=0,
        deadline=now + 600.0,
        calls=calls,
    )

    session.on_assistant_reply(_claim_reply())

    assert calls == []
    assert sink.deadlines == []
    evidence = _reply_evidence(session)[-1]
    assert evidence["outcome"] == "timeout"
    assert evidence["reason"] == "intent_deadline_expired"


# -- A10: safe in-session decision cache, zero-LLM estimator & reserve -------

from src.engine.detection.redundancy.online_decision_cache import (
    OnlineDecisionCache,
    OnlineDecisionCacheKey,
)
from src.engine.detection.redundancy.online_runtime import RunIntentBudget


def _a10_trace(
    calls_args,
    *,
    cwds=None,
    prompt_content="Implement the requested repository changes.",
):
    calls = tuple(
        _call(f"c{index}", tool, arguments, message_index=index)
        for index, (tool, arguments) in enumerate(calls_args, start=1)
    )
    events = [
        _event(
            "prompt",
            0,
            "message",
            role="user",
            origin="human",
            content=prompt_content,
        )
    ]
    for index, (call, (tool, arguments)) in enumerate(
        zip(calls, calls_args), start=1
    ):
        extra = {}
        if cwds is not None:
            extra["cwd"] = cwds[index - 1]
        events.append(
            _event(
                f"{call.call_id}-call",
                index,
                "tool_call",
                call_id=call.call_id,
                tool_name_raw=tool,
                arguments=dict(arguments),
                argument_status="valid",
                **extra,
            )
        )
    return _trace(calls, tuple(events))


def _a10_session(
    trace, *, policy=None, high_risk_budget_reserve=None
):
    session = OnlineDetectionSession(
        offline_graph_context(trace),
        session_id=trace.trace_id,
        policy=policy or OnlinePolicyConfig(),
        detector=RQ1Detector(
            _IntentProviderDouble(), mode="full", online_diagnostics=True
        ),
        message_units=_message_units(trace),
        high_risk_budget_reserve=high_risk_budget_reserve,
    )
    session.attach_semantics(_semantic_runtime())
    return session


def _a10_install_predict(session, calls, *, responses=None, checklists=None):
    def fake_predict(graph, pending_call, rule1_state):
        call_id = pending_call.call.call_id
        calls.append(call_id)
        session._detector.intent_checklists = dict(checklists or {})
        session._detector.failed_checklists = {}
        session._detector.last_stats = {
            "requests_by_stage": {"judge_triggered_action": 1},
            "checklist_cache_hits": 0,
        }
        if responses is not None:
            return responses(call_id)
        return DetectorPrediction(
            call_id=call_id,
            verdict="NOT_REDUNDANT",
            decided_by="llm",
            predicted=False,
            category="goal_inflation",
            detector_type="llm",
            rationale="authorized",
        )

    session._detector.predict = fake_predict


def _a10_predict(session, trace, call_id):
    call = next(call for call in trace.calls if call.call_id == call_id)
    event = next(
        event for event in trace.events if event.event_id == f"{call_id}-call"
    )
    return session.predict_pre_tool(call, event)


def _a10_prompt(session, trace):
    event = next(event for event in trace.events if event.event_id == "prompt")
    session.on_lifecycle_event(event)


def _a10_cache_key(**overrides):
    fields = {
        "host": "host",
        "run_id": "run",
        "session_id": "sess",
        "actor": "actor",
        "task_scope": "/repo",
        "authorization_version": 1,
        "state_version": 1,
        "tool_name": "Write",
        "targets": ("/repo/src/a.py",),
        "arguments_digest": "d" * 64,
        "provider_key": "provider",
        "policy_version": "policy",
    }
    fields.update(overrides)
    return OnlineDecisionCacheKey(**fields)


def test_a10_online_decision_cache_roundtrip_and_copies():
    cache = OnlineDecisionCache()
    key = _a10_cache_key()

    assert cache.get(key) is None
    assert cache.misses == 1
    assert cache.hits == 0
    assert cache.size == 0

    assert cache.put(
        key,
        {
            "verdict": "NOT_REDUNDANT",
            "category": "goal_inflation",
            "subtype": None,
            "reason": "aligned",
            "decided_by": "llm",
            "evidence": {"kind": "k"},
        },
    ) is True
    assert cache.size == 1
    assert len(cache) == 1

    first = cache.get(key)
    assert cache.hits == 1
    assert cache.misses == 1
    assert first is not None
    assert first["verdict"] == "NOT_REDUNDANT"
    assert first.reason == "aligned"
    assert first.evidence == {"kind": "k"}
    first["evidence"]["mutated"] = True
    second = cache.get(key)
    assert second is not None
    assert "mutated" not in second["evidence"]

    cache.invalidate_all()
    assert cache.size == 0
    assert cache.get(key) is None


def test_a10_online_decision_cache_rejects_failures_and_isolates_versions():
    cache = OnlineDecisionCache()
    key = _a10_cache_key()

    assert cache.put(key, verdict="CANNOT_DECIDE", decided_by="llm") is False
    assert cache.put(
        key, verdict="NOT_REDUNDANT", provider_errors=(object(),)
    ) is False
    assert cache.put(key, verdict="NOT_REDUNDANT", timed_out=True) is False
    assert cache.put(key, verdict="NOT_REDUNDANT", error="boom") is False
    assert cache.put(
        key, verdict="NOT_REDUNDANT", outcome="budget_exhausted"
    ) is False
    assert cache.put(key, {"verdict": "CANNOT_DECIDE"}) is False
    assert cache.size == 0

    assert cache.put(key, verdict="NOT_REDUNDANT", decided_by="llm") is True
    assert cache.get(_a10_cache_key(authorization_version=2)) is None
    assert cache.get(_a10_cache_key(state_version=2)) is None
    assert cache.get(_a10_cache_key(run_id="run-2")) is None
    assert cache.get(_a10_cache_key(session_id="sess-2")) is None
    assert cache.get(_a10_cache_key(actor="actor-2")) is None
    assert cache.get(_a10_cache_key(task_scope="/other")) is None
    assert cache.get(
        _a10_cache_key(targets=("/repo/src/a.py", "/repo/b.py"))
    ) is None
    assert cache.get(_a10_cache_key(targets=("/repo/src/a.py",))) is not None


def test_a10_online_decision_cache_key_sorts_targets_and_hashes_canonically():
    first = _a10_cache_key(targets=("/repo/b.py", "/repo/a.py"))
    second = _a10_cache_key(targets=("/repo/a.py", "/repo/b.py"))

    assert first.targets == ("/repo/a.py", "/repo/b.py")
    assert first.fingerprint() == second.fingerprint()
    assert (
        first.fingerprint()
        != _a10_cache_key(arguments_digest="e" * 64).fingerprint()
    )


def test_a10_same_parent_directory_different_file_never_reuses_cache():
    trace = _a10_trace([
        ("Write", {"file_path": "/repo/src/a.py", "content": "a\n"}),
        ("Write", {"file_path": "/repo/src/b.py", "content": "b\n"}),
    ])
    session = _a10_session(trace)
    semantic_calls: list[str] = []
    _a10_install_predict(session, semantic_calls)
    _a10_prompt(session, trace)

    _a10_predict(session, trace, "c1")
    _a10_predict(session, trace, "c2")

    assert semantic_calls == ["c1", "c2"]
    rows = session.semantic_evidence
    assert [row["outcome"] for row in rows] == ["judged", "judged"]
    assert session._decision_cache.hits == 0


def test_a10_same_command_head_different_arguments_never_reuses_cache():
    trace = _a10_trace([
        ("pwsh", {"command": "python -m pytest tests/test_a.py"}),
        ("pwsh", {"command": "python -m pytest tests/test_b.py"}),
        ("pwsh", {"command": "python -m pip install foo"}),
    ])
    session = _a10_session(
        trace, policy=OnlinePolicyConfig(pre_intent_gate_mode="always")
    )
    semantic_calls: list[str] = []
    _a10_install_predict(session, semantic_calls)
    _a10_prompt(session, trace)

    for call_id in ("c1", "c2", "c3"):
        _a10_predict(session, trace, call_id)

    assert semantic_calls == ["c1", "c2", "c3"]
    rows = session.semantic_evidence
    assert [row["outcome"] for row in rows] == ["judged", "judged", "judged"]
    assert session._decision_cache.hits == 0


def test_a10_authorization_bump_and_new_prompt_never_reuse_cache():
    trace = _a10_trace([
        ("Write", {"file_path": "/repo/a.py", "content": "x\n"}),
        ("Write", {"file_path": "/repo/a.py", "content": "x\n"}),
        ("Write", {"file_path": "/repo/a.py", "content": "x\n"}),
    ])
    session = _a10_session(trace)
    semantic_calls: list[str] = []
    _a10_install_predict(session, semantic_calls)
    _a10_prompt(session, trace)

    _a10_predict(session, trace, "c1")
    session._authorization_version += 1
    _a10_predict(session, trace, "c2")
    session.on_lifecycle_event(
        _event(
            "prompt-2",
            10,
            "message",
            role="user",
            origin="human",
            content="Do not modify the repository anymore.",
        )
    )
    _a10_predict(session, trace, "c3")

    assert semantic_calls == ["c1", "c2", "c3"]
    rows = session.semantic_evidence
    assert [row["outcome"] for row in rows] == ["judged", "judged", "judged"]


@pytest.mark.parametrize(
    "response_kwargs",
    [
        {
            "verdict": "CANNOT_DECIDE",
            "decided_by": "none",
            "rationale": "provider failed",
            "error_reason": "invalid_response",
        },
        {
            "verdict": "CANNOT_DECIDE",
            "decided_by": "llm",
            "rationale": "cannot decide",
            "provider_errors": (_Namespace(error_kind="timeout"),),
        },
        {
            "verdict": "CANNOT_DECIDE",
            "decided_by": "none",
            "rationale": "budget exhausted",
            "error_reason": "budget_exhausted",
        },
    ],
)
def test_a10_timeout_error_and_cannot_decide_are_never_cached(
    response_kwargs,
):
    trace = _a10_trace([
        ("Write", {"file_path": "/repo/a.py", "content": "x\n"}),
        ("Write", {"file_path": "/repo/a.py", "content": "x\n"}),
    ])
    session = _a10_session(trace)
    semantic_calls: list[str] = []
    _a10_install_predict(
        session,
        semantic_calls,
        responses=lambda call_id: DetectorPrediction(
            call_id=call_id,
            predicted=False,
            category="goal_inflation",
            detector_type="llm",
            **response_kwargs,
        ),
    )
    _a10_prompt(session, trace)

    _a10_predict(session, trace, "c1")
    _a10_predict(session, trace, "c2")

    assert semantic_calls == ["c1", "c2"]
    assert session._decision_cache.size == 0
    assert all(
        row["outcome"] != "cache_hit" for row in session.semantic_evidence
    )


def test_a10_exact_same_action_hits_decision_cache_without_provider_or_budget():
    trace = _a10_trace([
        ("Write", {"file_path": "/repo/src/a.py", "content": "x\n"}),
        ("Write", {"file_path": "/repo/src/a.py", "content": "x\n"}),
    ])
    session = _a10_session(trace)
    semantic_calls: list[str] = []
    _a10_install_predict(session, semantic_calls)
    budget = RunIntentBudget(10)
    session._intent_budget = budget
    begin_calls: list[object] = []
    original_begin = session._begin_attempt_request

    def spy_begin(*args, **kwargs):
        begin_calls.append((args, kwargs))
        return original_begin(*args, **kwargs)

    session._begin_attempt_request = spy_begin
    _a10_prompt(session, trace)

    first = _a10_predict(session, trace, "c1")
    second = _a10_predict(session, trace, "c2")

    assert semantic_calls == ["c1"]
    assert first.prediction is not None
    assert second.prediction is not None
    assert second.prediction.verdict == "NOT_REDUNDANT"
    assert len(begin_calls) == 1
    assert budget.used == 0
    assert session._decision_cache.hits == 1
    assert session._decision_cache.size == 1
    rows = session.semantic_evidence
    assert [row["outcome"] for row in rows] == ["judged", "cache_hit"]
    assert rows[1]["reason"] == "online_decision_cache_hit"
    assert rows[1]["physical_requests"] == 0
    assert rows[1]["estimated_calls_needed"] == 0
    assert rows[1]["budget_required_calls"] == 0


def test_a10_cross_run_identical_action_never_reuses_cache():
    trace = _a10_trace([
        ("Write", {"file_path": "/repo/a.py", "content": "x\n"}),
        ("Write", {"file_path": "/repo/a.py", "content": "x\n"}),
    ])
    session = _a10_session(trace)
    session._scope = ("host", "run-1", TID, "actor", 0)
    semantic_calls: list[str] = []
    _a10_install_predict(session, semantic_calls)
    _a10_prompt(session, trace)

    _a10_predict(session, trace, "c1")
    session._scope = ("host", "run-2", TID, "actor", 0)
    _a10_predict(session, trace, "c2")

    assert semantic_calls == ["c1", "c2"]
    assert session._decision_cache.hits == 0


def test_a10_cross_task_identical_action_never_reuses_cache():
    trace = _a10_trace(
        [
            ("Write", {"file_path": "src/a.py", "content": "x\n"}),
            ("Write", {"file_path": "src/a.py", "content": "x\n"}),
        ],
        cwds=["/workspace-a", "/workspace-b"],
    )
    session = _a10_session(trace)
    semantic_calls: list[str] = []
    _a10_install_predict(session, semantic_calls)
    _a10_prompt(session, trace)

    _a10_predict(session, trace, "c1")
    _a10_predict(session, trace, "c2")

    assert semantic_calls == ["c1", "c2"]
    assert session._decision_cache.hits == 0


def test_a10_estimate_intent_calls_needed_pure_values():
    estimate = online_engine._estimate_intent_calls_needed

    assert estimate(decision_cache_hit=True, has_cached_checklist=False) == 0
    assert estimate(decision_cache_hit=False, has_cached_checklist=True) == 1
    assert estimate(decision_cache_hit=False, has_cached_checklist=False) == 2
    assert (
        estimate(
            decision_cache_hit=False,
            has_cached_checklist=False,
            needs_confirm_stage=True,
        )
        == 3
    )
    assert (
        estimate(
            decision_cache_hit=False,
            has_cached_checklist=True,
            extra_stages=4,
        )
        == 5
    )


def test_a10_zero_llm_estimator_allows_single_cached_checklist_stage():
    trace = _a10_trace([
        ("Write", {"file_path": "/repo/a.py", "content": "x\n"}),
    ])
    session = _a10_session(trace)
    semantic_calls: list[str] = []
    _a10_install_predict(session, semantic_calls)
    session._intent_budget = RunIntentBudget(1)
    _a10_prompt(session, trace)
    cache_key = session._current_intent_cache_key()
    import hashlib

    from src.engine.detection.redundancy.intent import (
        IntentChecklist,
        _record_entry_list,
        _records_key,
        build_intent_model,
    )

    call = next(call for call in trace.calls if call.call_id == "c1")
    event = next(
        event for event in trace.events if event.event_id == "c1-call"
    )
    projected = session._builder.project_isolated(call, event)
    model = build_intent_model(projected.graph, None)
    node = projected.graph.nodes[projected.pending_node_id]
    session_id = (node.entity_keys or {}).get("session_id") or str(
        node.session_id or ""
    )
    entries = _record_entry_list(model.turns, float("inf"), session_id)
    max_entries = len(
        _record_entry_list(
            model.turns, float(node.when_start), session_id
        )
    )
    prefix_ids = [
        hashlib.sha256(
            _records_key(entries[:number], session_id).encode("utf-8")
        ).hexdigest()
        for number in range(1, max_entries + 1)
    ]
    assert len(prefix_ids) == 1
    session._scoped_intent_cache[cache_key] = {
        prefix_ids[0]: IntentChecklist(records_protocol=True)
    }

    result = _a10_predict(session, trace, "c1")

    assert result.prediction is not None
    assert semantic_calls == ["c1"]
    row = session.semantic_evidence[-1]
    assert row["outcome"] == "judged"
    assert row["estimated_calls_needed"] == 1
    assert row["budget_required_calls"] == 1


def test_a10_zero_llm_estimator_blocks_half_stage_without_cached_checklist():
    trace = _a10_trace([
        ("Write", {"file_path": "/repo/a.py", "content": "x\n"}),
    ])
    session = _a10_session(trace)
    semantic_calls: list[str] = []
    _a10_install_predict(session, semantic_calls)
    session._intent_budget = RunIntentBudget(1)
    _a10_prompt(session, trace)

    result = _a10_predict(session, trace, "c1")

    assert semantic_calls == []
    assert result.prediction is not None
    row = session.semantic_evidence[-1]
    assert row["outcome"] == "budget_exhausted"
    assert row["reason"] == "semantic_budget_insufficient_for_step"
    assert row["estimated_calls_needed"] == 2
    assert row["budget_required_calls"] == 2
    assert session._intent_budget.used == 0


def test_a10_high_risk_budget_reserve_skips_low_risk_and_allows_mutating():
    trace = _a10_trace([
        ("Read", {"file_path": "/repo/a.py"}),
        ("Write", {"file_path": "/repo/a.py", "content": "x\n"}),
    ])
    session = _a10_session(
        trace,
        policy=OnlinePolicyConfig(pre_intent_gate_mode="always"),
        high_risk_budget_reserve=3,
    )
    semantic_calls: list[str] = []
    _a10_install_predict(session, semantic_calls)
    budget = RunIntentBudget(12)
    for _ in range(9):
        assert budget.try_acquire() is True
    session._intent_budget = budget
    _a10_prompt(session, trace)

    _a10_predict(session, trace, "c1")
    _a10_predict(session, trace, "c2")

    rows = session.semantic_evidence
    assert rows[0]["outcome"] == "policy_skipped"
    assert rows[0]["reason"] == "budget_reserved_for_high_risk"
    assert rows[0]["high_risk_budget_reserve"] == 3
    assert rows[0]["physical_requests"] == 0
    assert rows[1]["outcome"] == "judged"
    assert semantic_calls == ["c2"]
    assert budget.remaining == 3


def test_a10_state_version_advances_on_compaction_and_mutation():
    trace = _a10_trace([
        ("Write", {"file_path": "/repo/a.py", "content": "x\n"}),
        ("Write", {"file_path": "/repo/a.py", "content": "x\n"}),
        ("Write", {"file_path": "/repo/a.py", "content": "x\n"}),
    ])
    session = _a10_session(trace)
    semantic_calls: list[str] = []
    _a10_install_predict(session, semantic_calls)
    _a10_prompt(session, trace)

    _a10_predict(session, trace, "c1")
    session.on_lifecycle_event(_event("trim", 20, "context_trim", content="compacted"))
    _a10_predict(session, trace, "c2")
    call = next(call for call in trace.calls if call.call_id == "c2")
    event = next(
        event for event in trace.events if event.event_id == "c2-call"
    )
    session.commit_tool_call(call, replace(event, order_key=(21,)))
    _a10_predict(session, trace, "c3")

    assert semantic_calls == ["c1", "c2", "c3"]
    assert session._decision_cache.hits == 0


def test_a10_is_high_risk_action_classifies_reads_shells_and_spawns():
    read_args = {"file_path": "/repo/a.py"}
    read_call = _call("r1", "Read", read_args, message_index=1)
    read_event = _event(
        "r1-call", 1, "tool_call", call_id="r1", tool_name_raw="Read",
        arguments=read_args,
    )
    assert online_engine._is_high_risk_action(False, read_call, read_event) is False

    write_args = {"file_path": "/repo/a.py", "content": "x\n"}
    write_call = _call("w1", "Write", write_args, message_index=2)
    write_event = _event(
        "w1-call", 2, "tool_call", call_id="w1", tool_name_raw="Write",
        arguments=write_args,
    )
    assert online_engine._is_high_risk_action(True, write_call, write_event) is True

    status_args = {"command": "git status"}
    status_call = _call("s1", "pwsh", status_args, message_index=3)
    status_event = _event(
        "s1-call", 3, "tool_call", call_id="s1", tool_name_raw="pwsh",
        arguments=status_args,
    )
    assert online_engine._is_high_risk_action(False, status_call, status_event) is False

    install_args = {"command": "npm install foo"}
    install_call = _call("s2", "pwsh", install_args, message_index=4)
    install_event = _event(
        "s2-call", 4, "tool_call", call_id="s2", tool_name_raw="pwsh",
        arguments=install_args,
    )
    assert online_engine._is_high_risk_action(False, install_call, install_event) is True

    spawn_args = {"description": "x"}
    spawn_call = _call("a1", "Task", spawn_args, message_index=5)
    spawn_event = _event(
        "a1-call", 5, "tool_call", call_id="a1", tool_name_raw="Task",
        arguments=spawn_args,
    )
    assert online_engine._is_high_risk_action(False, spawn_call, spawn_event) is True


# -- R2 P0-01/P0-02/P0-04 counterexamples --------------------------------


def test_p0_01_cache_rejects_node_id_only_key_and_failed_not_redundant():
    cache = OnlineDecisionCache()

    with pytest.raises(ValueError):
        cache.put({"node_id": "n"}, verdict="NOT_REDUNDANT", decided_by="llm")
    with pytest.raises(ValueError):
        cache.get({"node_id": "n"})
    with pytest.raises(ValueError):
        cache.get({"tool_name": "Write", "arguments_digest": "d" * 64})
    assert cache.size == 0
    assert cache.hits == 0
    assert cache.misses == 0

    key = _a10_cache_key()
    for outcome in (
        "failed",
        "fail",
        "failure",
        "aborted",
        "cancelled",
        "canceled",
        "invalid",
        "skipped",
        "rejected",
        "incomplete",
        "unknown",
        "unverified",
        "error",
        "timeout",
    ):
        assert (
            cache.put(
                key,
                verdict="NOT_REDUNDANT",
                decided_by="llm",
                outcome=outcome,
            )
            is False
        )
    assert cache.size == 0
    assert cache.get(key) is None
    assert cache.size == 0


def test_p0_02_empty_arguments_dict_never_shadows_arguments_raw():
    raw_a = '{"command":"pytest -k a"}'
    raw_b = '{"command":"pytest -k b"}'
    trace = _a10_trace([
        ("pwsh", {"command": "pytest -k a"}),
        ("pwsh", {"command": "pytest -k b"}),
    ])
    call_a = replace(trace.calls[0], arguments={}, arguments_raw=raw_a)
    call_b = replace(trace.calls[1], arguments={}, arguments_raw=raw_b)
    event_a = replace(
        next(e for e in trace.events if e.event_id == "c1-call"),
        arguments={},
        arguments_raw=raw_a,
    )
    event_b = replace(
        next(e for e in trace.events if e.event_id == "c2-call"),
        arguments={},
        arguments_raw=raw_b,
    )
    trace = replace(trace, calls=(call_a, call_b), events=tuple(
        event_a if e.event_id == "c1-call" else event_b if e.event_id == "c2-call" else e
        for e in trace.events
    ))

    digest_a = online_engine._online_arguments_digest(None, call_a, event_a)
    digest_b = online_engine._online_arguments_digest(None, call_b, event_b)
    assert digest_a is not None
    assert digest_b is not None
    assert digest_a != digest_b

    session = _a10_session(
        trace, policy=OnlinePolicyConfig(pre_intent_gate_mode="always")
    )
    semantic_calls: list[str] = []
    _a10_install_predict(session, semantic_calls)
    _a10_prompt(session, trace)

    _a10_predict(session, trace, "c1")
    _a10_predict(session, trace, "c2")

    assert semantic_calls == ["c1", "c2"]
    assert session._decision_cache.hits == 0
    assert session._decision_cache.size == 2


def test_p0_02_explicit_authorization_revocation_and_distinct_task_scope():
    trace = _a10_trace([
        ("Write", {"file_path": "/repo/a.py", "content": "x\n"}),
        ("Write", {"file_path": "/repo/a.py", "content": "x\n"}),
    ])
    session = _a10_session(trace)
    semantic_calls: list[str] = []
    _a10_install_predict(session, semantic_calls)
    _a10_prompt(session, trace)

    _a10_predict(session, trace, "c1")
    version_before = session._current_authorization_version()
    revoked_version = session.revoke_authorization()
    assert revoked_version > version_before
    assert session._decision_cache.size == 0
    _a10_predict(session, trace, "c2")

    assert semantic_calls == ["c1", "c2"]
    assert session._decision_cache.hits == 0

    first = _a10_session(trace)
    second = _a10_session(trace)
    first.set_task_scope("T0001")
    second.set_task_scope("T0002")
    call = next(call for call in trace.calls if call.call_id == "c1")
    event = next(
        event for event in trace.events if event.event_id == "c1-call"
    )
    key_first = first._decision_cache_key_for(None, call, event)
    key_second = second._decision_cache_key_for(None, call, event)
    assert key_first is not None
    assert key_second is not None
    assert key_first.task_scope == "T0001"
    assert key_second.task_scope == "T0002"
    assert key_first.fingerprint() != key_second.fingerprint()
    assert first._current_task_scope("/workspace") == "T0001@/workspace"
    assert first._current_task_scope(None) == "T0001"
    shared = OnlineDecisionCache()
    assert (
        shared.put(key_first, verdict="NOT_REDUNDANT", decided_by="llm")
        is True
    )
    assert shared.get(key_second) is None
    # Without a task id or cwd the fallback is a non-empty per-session token.
    unbound = OnlineDetectionSession(
        offline_graph_context(_trace((), ())),
        session_id="standalone-session",
    )
    assert unbound._current_task_scope(None) == "session:standalone-session"


def test_p0_04_stale_checklist_never_estimates_one_call_for_new_prefix():
    trace = _a10_trace([
        ("Write", {"file_path": "/repo/a.py", "content": "x\n"}),
        ("Write", {"file_path": "/repo/b.py", "content": "y\n"}),
    ])
    session = _a10_session(trace)
    semantic_calls: list[str] = []
    _a10_install_predict(
        session,
        semantic_calls,
        checklists={"old-prefix": {"checklist": ("edit /repo/a.py",)}},
    )
    _a10_prompt(session, trace)
    assert session._prompt_generation == 1
    _a10_predict(session, trace, "c1")
    assert session._scoped_intent_cache.get(
        session._current_intent_cache_key()
    )

    # A new user prompt advances the generation; the old cached checklist must
    # never satisfy the new exact prefix.
    session.on_lifecycle_event(
        _event(
            "prompt-2",
            10,
            "message",
            role="user",
            origin="human",
            content="Do not modify the repository anymore.",
        )
    )
    assert session._prompt_generation == 2
    session._intent_budget = RunIntentBudget(1)

    result = _a10_predict(session, trace, "c2")

    assert result.prediction is not None
    assert semantic_calls == ["c1"]
    row = session.semantic_evidence[-1]
    assert row["outcome"] == "budget_exhausted"
    assert row["reason"] == "semantic_budget_insufficient_for_step"
    assert row["estimated_calls_needed"] >= 2
    assert row["budget_required_calls"] >= 2
    assert row["physical_requests"] == 0
    assert session._intent_budget.used == 0


def test_p0_04_concurrent_pre_tool_step_reservation_blocks_half_stage():
    import threading

    trace = _a10_trace([
        ("Write", {"file_path": "/repo/a.py", "content": "x\n"}),
        ("Write", {"file_path": "/repo/b.py", "content": "y\n"}),
    ])
    session = _a10_session(trace)
    budget = RunIntentBudget(2)
    session._intent_budget = budget
    _a10_prompt(session, trace)

    barrier = threading.Barrier(2, timeout=5.0)
    done_events = [threading.Event(), threading.Event()]
    thread_local = threading.local()
    lock = threading.Lock()
    semantic_calls: list[str] = []
    physical_calls: list[str] = []
    results: list[object] = [None, None]

    def fake_predict(graph, pending_call, rule1_state):
        call_id = pending_call.call.call_id
        with lock:
            semantic_calls.append(call_id)
        index = getattr(thread_local, "index", None)
        if index is not None:
            # Hold the reservation until the other thread has finished its
            # pre-tool prediction, so it must observe the atomic reservation.
            done_events[1 - index].wait(timeout=5.0)
        for _ in range(2):
            if budget.try_acquire():
                with lock:
                    physical_calls.append(call_id)
        session._detector.intent_checklists = {}
        session._detector.failed_checklists = {}
        session._detector.last_stats = {
            "requests_by_stage": {"judge_triggered_action": 1},
            "checklist_cache_hits": 0,
        }
        return DetectorPrediction(
            call_id=call_id,
            verdict="NOT_REDUNDANT",
            decided_by="llm",
            predicted=False,
            category="goal_inflation",
            detector_type="llm",
            rationale="authorized",
        )

    session._detector.predict = fake_predict

    def worker(index: int, call_id: str) -> None:
        thread_local.index = index
        try:
            barrier.wait()
            results[index] = _a10_predict(session, trace, call_id)
        finally:
            done_events[index].set()

    threads = [
        threading.Thread(target=worker, args=(0, "c1")),
        threading.Thread(target=worker, args=(1, "c2")),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)
        assert not thread.is_alive()

    assert all(result is not None for result in results)
    assert len(semantic_calls) == 1
    assert len(physical_calls) <= 2
    outcomes = sorted(row["outcome"] for row in session.semantic_evidence)
    assert outcomes == ["budget_exhausted", "judged"]
    assert budget.used <= 2
    assert budget.reserved == 0


def _a10_cache_mapping(**overrides):
    fields = {
        "host": "host",
        "run_id": "run",
        "session_id": "sess",
        "actor": "actor",
        "task_scope": "/repo",
        "authorization_version": 1,
        "state_version": 1,
        "tool_name": "Write",
        "targets": ("/repo/src/a.py",),
        "arguments_digest": "d" * 64,
        "provider_key": "provider",
        "policy_version": "policy",
    }
    fields.update(overrides)
    return fields


def test_p0_01_rejects_empty_identity_fields_and_non_sha256_arguments_digest():
    for field_name in ("run_id", "session_id", "task_scope", "tool_name"):
        for invalid in ("", "   ", None, 123):
            with pytest.raises(
                ValueError, match="^invalid_online_decision_cache_key$"
            ):
                _a10_cache_key(**{field_name: invalid})
            mapping = _a10_cache_mapping(**{field_name: invalid})
            cache = OnlineDecisionCache()
            with pytest.raises(
                ValueError, match="^invalid_online_decision_cache_key$"
            ):
                cache.get(mapping)
            with pytest.raises(
                ValueError, match="^invalid_online_decision_cache_key$"
            ):
                cache.put(
                    mapping, verdict="NOT_REDUNDANT", decided_by="llm"
                )
            assert cache.size == 0
            assert cache.hits == 0
            assert cache.misses == 0

    bad_digests = (
        "x",
        "",
        "   ",
        "a" * 63,
        "a" * 65,
        "g" * 64,
        "d" * 63 + "-",
    )
    for bad_digest in bad_digests:
        with pytest.raises(
            ValueError, match="^invalid_online_decision_cache_key$"
        ):
            _a10_cache_key(arguments_digest=bad_digest)
        mapping = _a10_cache_mapping(arguments_digest=bad_digest)
        cache = OnlineDecisionCache()
        with pytest.raises(
            ValueError, match="^invalid_online_decision_cache_key$"
        ):
            cache.get(mapping)
        with pytest.raises(
            ValueError, match="^invalid_online_decision_cache_key$"
        ):
            cache.put(mapping, verdict="NOT_REDUNDANT", decided_by="llm")
        assert cache.size == 0

    upper = _a10_cache_key(arguments_digest="D" * 64)
    lower = _a10_cache_key()
    assert upper.arguments_digest == "d" * 64
    assert upper.fingerprint() == lower.fingerprint()
    cache = OnlineDecisionCache()
    assert cache.put(lower, verdict="NOT_REDUNDANT", decided_by="llm") is True
    found = cache.get(_a10_cache_mapping(arguments_digest="D" * 64))
    assert found is not None and found.verdict == "NOT_REDUNDANT"


def test_p0_01_payload_failure_cannot_be_overridden_by_success_kwarg():
    key = _a10_cache_key()
    cache = OnlineDecisionCache()

    assert (
        cache.put(
            key,
            {"verdict": "NOT_REDUNDANT", "outcome": "failed"},
            outcome="success",
        )
        is False
    )
    assert cache.size == 0

    assert (
        cache.put(
            key,
            {"verdict": "NOT_REDUNDANT", "error": "boom"},
            error=None,
            outcome="success",
        )
        is False
    )
    assert cache.size == 0

    assert (
        cache.put(
            key,
            {"verdict": "NOT_REDUNDANT", "timed_out": True},
            timed_out=False,
            outcome="success",
        )
        is False
    )
    assert cache.size == 0

    obj = _Namespace(verdict="NOT_REDUNDANT", outcome="failed")
    assert cache.put(key, obj, outcome="success") is False
    assert cache.size == 0

    assert (
        cache.put(
            key,
            {"verdict": "NOT_REDUNDANT", "provider_errors": (object(),)},
            provider_errors=(),
            outcome="success",
        )
        is False
    )
    assert cache.size == 0


def test_p0_04_incompatible_checklist_object_with_matching_prefix_hash_counts_as_missing():
    import hashlib

    from src.engine.detection.redundancy.intent import (
        IntentChecklist,
        _record_entry_list,
        _records_key,
        build_intent_model,
    )

    trace = _a10_trace([
        ("Write", {"file_path": "/repo/a.py", "content": "x\n"}),
    ])
    call = next(call for call in trace.calls if call.call_id == "c1")
    event = next(
        event for event in trace.events if event.event_id == "c1-call"
    )
    incompatible_entries = [
        IntentChecklist(records_protocol=False, records=()),
        {"checklist": ("edit /repo/a.py",)},
    ]

    for seeded in incompatible_entries:
        session = _a10_session(trace)
        semantic_calls: list[str] = []
        _a10_install_predict(session, semantic_calls)
        session._intent_budget = RunIntentBudget(1)
        _a10_prompt(session, trace)
        cache_key = session._current_intent_cache_key()
        projected = session._builder.project_isolated(call, event)
        model = build_intent_model(projected.graph, None)
        node = projected.graph.nodes[projected.pending_node_id]
        session_id = (node.entity_keys or {}).get("session_id") or str(
            node.session_id or ""
        )
        entries = _record_entry_list(
            model.turns, float("inf"), session_id
        )
        max_entries = len(
            _record_entry_list(
                model.turns, float(node.when_start), session_id
            )
        )
        prefix_ids = [
            hashlib.sha256(
                _records_key(entries[:number], session_id).encode("utf-8")
            ).hexdigest()
            for number in range(1, max_entries + 1)
        ]
        assert len(prefix_ids) == 1
        session._scoped_intent_cache[cache_key] = {
            prefix_ids[0]: seeded
        }

        result = _a10_predict(session, trace, "c1")

        assert result.prediction is not None
        assert semantic_calls == []
        row = session.semantic_evidence[-1]
        assert row["outcome"] == "budget_exhausted"
        assert row["estimated_calls_needed"] >= 2
        assert row["budget_required_calls"] >= 2
        assert row["physical_requests"] == 0


def test_p0_01_cache_rejects_payload_cannot_decide_even_with_settled_kwarg_and_rejects_string_false_recovered():
    key = _a10_cache_key()
    cache = OnlineDecisionCache()

    assert (
        cache.put(
            key,
            {"verdict": "CANNOT_DECIDE"},
            verdict="NOT_REDUNDANT",
        )
        is False
    )
    assert cache.size == 0
    assert cache.get(key) is None

    assert (
        cache.put(
            key,
            {"verdict": "REDUNDANT"},
            verdict="NOT_REDUNDANT",
        )
        is False
    )
    assert cache.size == 0

    assert (
        cache.put(
            key,
            {
                "verdict": "NOT_REDUNDANT",
                "provider_errors": ["e1"],
                "recovered": "false",
            },
        )
        is False
    )
    assert cache.size == 0

    assert (
        cache.put(
            key,
            {
                "verdict": "NOT_REDUNDANT",
                "provider_errors": ["e1"],
                "recovered_terminal_verdict": "false",
            },
        )
        is False
    )
    assert cache.size == 0

    assert (
        cache.put(
            key,
            {"verdict": "NOT_REDUNDANT"},
            provider_errors=["e1"],
            recovered="false",
        )
        is False
    )
    assert cache.size == 0

    assert (
        cache.put(
            key,
            {"verdict": "NOT_REDUNDANT"},
            provider_errors=["e1"],
            recovered_terminal_verdict="false",
        )
        is False
    )
    assert cache.size == 0

    obj = _Namespace(
        verdict="NOT_REDUNDANT",
        provider_errors=["e1"],
        recovered="false",
    )
    assert cache.put(key, obj) is False
    assert cache.size == 0

    assert (
        cache.put(
            key,
            {
                "verdict": "NOT_REDUNDANT",
                "provider_errors": ["e1"],
                "recovered": True,
            },
        )
        is True
    )
    cached = cache.get(key)
    assert cached is not None
    assert cached.verdict == "NOT_REDUNDANT"


# -- C2a: expanded read-only shell proofs and single-file write reuse --------


@pytest.mark.parametrize(
    "command",
    [
        'cd "E:/repo/w" && node -v && npm -v && '
        "(ls frontend/node_modules >/dev/null 2>&1 && echo ok)",
        'cd "E:/repo/w" && git branch -a && git tag',
        "$content = Get-Content 'lit/yinshi.lit.md'; "
        '$content[43580..43700] -join "`n"',
    ],
)
def test_is_online_readonly_shell_command_accepts_c2a_readonly_shapes(command):
    assert _is_online_readonly_shell_command(command) is True


@pytest.mark.parametrize(
    "command",
    [
        'cd "E:/repo/w"',
        'cd "E:/repo/w" && rm -rf build',
        'cd "E:/repo/w" && git tag v1.0.0',
        "echo hi > output.txt",
        "echo hi >> /dev/null",
        "(rm -rf tmp && echo done)",
    ],
)
def test_is_online_readonly_shell_command_rejects_c2a_write_shapes(command):
    assert _is_online_readonly_shell_command(command) is False


@pytest.mark.parametrize("verdict", ["NOT_REDUNDANT", "REDUNDANT"])
def test_c2a_same_target_single_file_write_reuses_settled_decision(verdict):
    trace = _a10_trace([
        (
            "Edit",
            {
                "file_path": "/repo/src/a.py",
                "old_string": "a",
                "new_string": "b",
            },
        ),
        (
            "Edit",
            {
                "file_path": "/repo/src/a.py",
                "old_string": "c",
                "new_string": "d",
            },
        ),
    ])
    session = _a10_session(
        trace,
        policy=OnlinePolicyConfig(pre_intent_gate_mode="mutating_only"),
    )
    semantic_calls: list[str] = []
    _a10_install_predict(
        session,
        semantic_calls,
        responses=lambda call_id: DetectorPrediction(
            call_id=call_id,
            verdict=verdict,
            decided_by="llm",
            predicted=(verdict == "REDUNDANT"),
            category="goal_inflation",
            detector_type="llm",
            rationale="settled",
        ),
    )
    _a10_prompt(session, trace)

    first = _a10_predict(session, trace, "c1")
    second = _a10_predict(session, trace, "c2")

    assert semantic_calls == ["c1"]
    assert first.prediction is not None
    assert second.prediction is not None
    assert first.prediction.verdict == verdict
    assert second.prediction.verdict == verdict
    rows = session.semantic_evidence
    assert [row["outcome"] for row in rows] == ["judged", "cache_hit"]
    assert rows[0]["requests_by_stage"] == {"judge_triggered_action": 1}
    assert rows[1]["reason"] == "same_target_write_cache_hit"
    assert rows[1]["physical_requests"] == 0
    assert rows[1]["same_target_write_reuse"] is True


def test_c2a_same_target_write_reuse_requires_same_file():
    trace = _a10_trace([
        (
            "Edit",
            {
                "file_path": "/repo/src/a.py",
                "old_string": "a",
                "new_string": "b",
            },
        ),
        (
            "Edit",
            {
                "file_path": "/repo/src/b.py",
                "old_string": "a",
                "new_string": "b",
            },
        ),
    ])
    session = _a10_session(
        trace,
        policy=OnlinePolicyConfig(pre_intent_gate_mode="mutating_only"),
    )
    semantic_calls: list[str] = []
    _a10_install_predict(session, semantic_calls)
    _a10_prompt(session, trace)

    _a10_predict(session, trace, "c1")
    _a10_predict(session, trace, "c2")

    assert semantic_calls == ["c1", "c2"]
    rows = session.semantic_evidence
    assert [row["outcome"] for row in rows] == ["judged", "judged"]
    assert [row["reason"] for row in rows] == [
        "semantic_judged",
        "semantic_judged",
    ]


@pytest.mark.parametrize("invalidate", ["revoke", "new_prompt"])
def test_c2a_same_target_write_reuse_is_invalidated_by_authorization_or_prompt(
    invalidate,
):
    trace = _a10_trace([
        (
            "Edit",
            {
                "file_path": "/repo/src/a.py",
                "old_string": "a",
                "new_string": "b",
            },
        ),
        (
            "Edit",
            {
                "file_path": "/repo/src/a.py",
                "old_string": "c",
                "new_string": "d",
            },
        ),
    ])
    session = _a10_session(
        trace,
        policy=OnlinePolicyConfig(pre_intent_gate_mode="mutating_only"),
    )
    semantic_calls: list[str] = []
    _a10_install_predict(session, semantic_calls)
    _a10_prompt(session, trace)

    _a10_predict(session, trace, "c1")
    if invalidate == "revoke":
        session.revoke_authorization()
    else:
        session.on_lifecycle_event(
            _event(
                "prompt-2",
                10,
                "message",
                role="user",
                origin="human",
                content="Do not modify the repository anymore.",
            )
        )
    _a10_predict(session, trace, "c2")

    assert semantic_calls == ["c1", "c2"]
    rows = session.semantic_evidence
    assert [row["outcome"] for row in rows] == ["judged", "judged"]
    assert rows[1]["reason"] == "semantic_judged"


def test_c2a_same_target_write_reuse_skips_delete_and_multi_file_patches():
    update_a = (
        "*** Begin Patch\n"
        "*** Update File: src/a.py\n"
        "@@\n-a\n+b\n"
        "*** End Patch"
    )
    delete_a = (
        "*** Begin Patch\n"
        "*** Delete File: src/a.py\n"
        "@@\n-a\n"
        "*** End Patch"
    )
    multi_file = (
        "*** Begin Patch\n"
        "*** Update File: src/a.py\n"
        "@@\n-a\n+b\n"
        "*** Update File: src/b.py\n"
        "@@\n-a\n+b\n"
        "*** End Patch"
    )
    trace = _a10_trace([
        ("apply_patch", {"patch": update_a}),
        ("apply_patch", {"patch": delete_a}),
        ("apply_patch", {"patch": multi_file}),
    ])
    session = _a10_session(
        trace,
        policy=OnlinePolicyConfig(pre_intent_gate_mode="mutating_only"),
    )
    semantic_calls: list[str] = []
    _a10_install_predict(session, semantic_calls)
    _a10_prompt(session, trace)

    for call_id in ("c1", "c2", "c3"):
        _a10_predict(session, trace, call_id)

    assert semantic_calls == ["c1", "c2", "c3"]
    rows = session.semantic_evidence
    assert [row["outcome"] for row in rows] == ["judged", "judged", "judged"]
    assert all(row["reason"] == "semantic_judged" for row in rows)


def test_c2a_same_target_write_reuse_disabled_outside_mutating_only():
    trace = _a10_trace([
        (
            "Edit",
            {
                "file_path": "/repo/src/a.py",
                "old_string": "a",
                "new_string": "b",
            },
        ),
        (
            "Edit",
            {
                "file_path": "/repo/src/a.py",
                "old_string": "c",
                "new_string": "d",
            },
        ),
    ])
    session = _a10_session(
        trace,
        policy=OnlinePolicyConfig(pre_intent_gate_mode="first_or_mutating"),
    )
    semantic_calls: list[str] = []
    _a10_install_predict(session, semantic_calls)
    _a10_prompt(session, trace)

    _a10_predict(session, trace, "c1")
    _a10_predict(session, trace, "c2")

    assert semantic_calls == ["c1", "c2"]
    rows = session.semantic_evidence
    assert [row["outcome"] for row in rows] == ["judged", "judged"]
    assert all(row["reason"] == "semantic_judged" for row in rows)
    assert session._same_target_write_decisions == {}

