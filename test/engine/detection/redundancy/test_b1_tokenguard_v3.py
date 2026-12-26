"""B1b TokenGuard-v3 unit tests.

Covers the scoped zero-cost intent gate, the balance four-level soft-reminder
circuit breaker, F.4 v3/silent guidance and wording, V0-V3 workspace-isolation
parity with V0-D, the ``prompt_version`` audit fix, and the Stage 2.5 v3 DSH
runner planning surface.  Every test is deterministic and offline.
"""

from __future__ import annotations

from dataclasses import replace
import json
import sys
import time
from pathlib import Path

import pytest

from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.balance.lightweight_loop import LightweightBalanceLoop
from src.engine.detection.redundancy.ineff_semantic_verifier import (
    PROMPT_VERSION_F6,
)
from src.engine.detection.redundancy.online_engine import (
    DetectionHit,
    IncrementalUnitDelta,
    OnlineDetectionSession,
)
from src.engine.detection.redundancy.online_governor import OnlineGovernor
from src.engine.detection.redundancy.online_policy import (
    GOVERNANCE_TEMPLATE_VERSION_V3,
    InterventionAction,
    OnlinePolicyConfig,
    normalize_hit_to_subtype,
)
from src.engine.detection.redundancy.online_runtime import (
    SemanticRuntime,
    build_stage25_policy,
)
from src.engine.detection.redundancy.provider_runtime import DetectorPrediction
from src.engine.detection.redundancy.request_detection import RQ1Detector
from src.engine.evaluation.units import agent_message_indices, model_message_id
from src.engine.modeling.observation.records import (
    PendingCall,
    ReplayEvent,
    TraceBundle,
)

RUNNER_DIR = Path(__file__).resolve().parents[4] / "tools" / "rq4-runner"
REPO_ROOT = RUNNER_DIR.parents[1]
for _path in (RUNNER_DIR, REPO_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

TID = "t"
ACTOR = "actor-1"
HOST_CAPABILITIES = frozenset(
    {"pre_tool_deny", "prompt_context", "in_flight_cancel"}
)


# -- shared fixtures --------------------------------------------------------


def _call(
    call_id: str,
    tool_name: str,
    arguments: dict,
    *,
    message_index: int = 0,
    model_decision_id: str | None = None,
    batch_id: str | None = None,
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


def _event(event_id: str, order: int, kind: str, **kwargs) -> ReplayEvent:
    return ReplayEvent(
        event_id=event_id,
        trace_id=TID,
        order_key=(order,),
        kind=kind,
        **kwargs,
    )


def _prompt(content: str, event_id: str = "prompt", order: int = 0) -> ReplayEvent:
    return _event(
        event_id,
        order,
        "message",
        role="user",
        origin="human",
        content=content,
        visible_text=content,
    )


def _tool_call_event(
    call_id: str,
    order: int,
    tool_name: str,
    arguments: dict,
    *,
    cwd: str | None = None,
) -> ReplayEvent:
    extra: dict[str, object] = {}
    if cwd is not None:
        extra["cwd"] = cwd
    return _event(
        f"{call_id}-call",
        order,
        "tool_call",
        call_id=call_id,
        tool_name_raw=tool_name,
        arguments=dict(arguments),
        argument_status="valid",
        **extra,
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


def _message_units(trace: TraceBundle) -> dict[str, str]:
    return {
        event_id: model_message_id(trace.trace_id, index)
        for event_id, index in agent_message_indices(
            trace, strict=False
        ).items()
    }


def _tool_trace(
    specs: list[tuple[str, str, dict, str | None, str | None]],
    *,
    prompt: str = "Inspect the repository.",
    event_cwd: str | None = None,
) -> TraceBundle:
    calls: list[PendingCall] = []
    events: list[ReplayEvent] = [_prompt(prompt)]
    order = 1
    for index, (call_id, tool_name, arguments, model_id, batch_id) in enumerate(
        specs
    ):
        calls.append(
            _call(
                call_id,
                tool_name,
                arguments,
                message_index=index,
                model_decision_id=model_id,
                batch_id=batch_id,
            )
        )
        events.append(
            _tool_call_event(
                call_id,
                order,
                tool_name,
                arguments,
                cwd=event_cwd,
            )
        )
        order += 1
    return _trace(calls, events)


def _index(trace: TraceBundle):
    return (
        {call.call_id: call for call in trace.calls},
        {event.event_id: event for event in trace.events},
    )


def _plain_session(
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
    trace: TraceBundle,
    policy: OnlinePolicyConfig,
    *,
    host: str = "dsh",
    **kwargs,
) -> tuple[OnlineGovernor, OnlineDetectionSession]:
    session = _plain_session(trace, policy)
    governor = OnlineGovernor(
        session,
        policy=policy,
        host_capabilities=HOST_CAPABILITIES,
        balance=LightweightBalanceLoop(),
        scope=(host, "run", TID, ACTOR, 0),
        **kwargs,
    )
    return governor, session


def _pre(
    governor: OnlineGovernor,
    indexed,
    call_id: str,
    *,
    turn_id: str = "turn-1",
    cwd: str | None = "/repo",
    attempt_id: str | None = None,
    tool_input: dict | None = None,
    tool_name: str | None = None,
):
    calls, events = indexed
    call = calls[call_id]
    return governor.handle_pre_tool_call(
        turn_id=turn_id,
        attempt_id=attempt_id or f"attempt-{call_id}",
        call=call,
        event=events[f"{call_id}-call"],
        tool_name=tool_name or call.tool_name_raw or "Bash",
        tool_input=(
            dict(tool_input)
            if tool_input is not None
            else dict(call.arguments or {})
        ),
        cwd=cwd,
        is_final_deliverable=False,
        path_platform="posix",
    )


def _hit(
    subtype: str,
    call_id: str,
    *,
    stage: str = "post",
    unit_id: str | None = None,
) -> DetectionHit:
    normalized = normalize_hit_to_subtype(subtype_override=subtype)
    assert normalized is not None
    return DetectionHit(
        unit_id=unit_id or f"u-{call_id}",
        node_id=f"node:{call_id}",
        call_id=call_id,
        subtype=normalized,
        kind="test:v1",
        category="test",
        decided_by="structural",
        rationale="test rationale",
        stage=stage,  # type: ignore[arg-type]
    )


# -- scoped_zero_cost intent gate -------------------------------------------


class _IntentProviderDouble:
    is_available = True

    def derive_intent_records(self, *args, **kwargs):
        raise AssertionError(
            "patched tests must not dispatch derive_intent_records"
        )

    def judge_triggered_action(self, *args, **kwargs):
        raise AssertionError(
            "patched tests must not dispatch judge_triggered_action"
        )


def _semantic_runtime() -> SemanticRuntime:
    return SemanticRuntime(
        _IntentProviderDouble(),
        None,
        "deepseek-chat",
        "deepseek-flash",
        "rq4-v1.1-provisional",
        lambda: time.monotonic() + 60.0,
        lambda row: None,
        lambda: "attempt",
        True,
    )


def _scoped_session(
    trace: TraceBundle, policy: OnlinePolicyConfig
) -> OnlineDetectionSession:
    session = OnlineDetectionSession(
        offline_graph_context(trace),
        session_id=trace.trace_id,
        policy=policy,
        detector=RQ1Detector(
            _IntentProviderDouble(), mode="full", online_diagnostics=True
        ),
        message_units=_message_units(trace),
    )
    session.attach_semantics(_semantic_runtime())
    return session


def _install_predict(session: OnlineDetectionSession, calls: list[str]) -> None:
    def fake_predict(graph, pending_call, rule1_state):
        del graph, rule1_state
        call_id = pending_call.call.call_id
        calls.append(call_id)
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
            rationale="synthetic",
        )

    session._detector.predict = fake_predict


def _engine_trace(
    specs: list[tuple[str, str, dict]],
    *,
    prompt: str,
    event_cwd: str = "/repo",
) -> TraceBundle:
    calls: list[PendingCall] = []
    events: list[ReplayEvent] = [_prompt(prompt)]
    order = 1
    for index, (call_id, tool_name, arguments) in enumerate(specs):
        calls.append(
            _call(
                call_id,
                tool_name,
                arguments,
                message_index=index,
            )
        )
        events.append(
            _tool_call_event(
                call_id,
                order,
                tool_name,
                arguments,
                cwd=event_cwd,
            )
        )
        order += 1
    return _trace(calls, events)


def test_scoped_gate_question_only_checks_repeat_writes_per_generation():
    trace = _engine_trace(
        [
            ("w1", "Write", {"file_path": "/repo/src/a.py", "content": "x\n"}),
            ("w2", "Write", {"file_path": "/repo/src/b.py", "content": "y\n"}),
        ],
        prompt="What does the code in src/app.py do?",
    )
    policy = OnlinePolicyConfig(pre_intent_gate_mode="scoped_zero_cost")
    session = _scoped_session(trace, policy)
    semantic_calls: list[str] = []
    _install_predict(session, semantic_calls)
    calls, events = _index(trace)
    session.on_lifecycle_event(events["prompt"])

    session.predict_pre_tool(calls["w1"], events["w1-call"])
    session.predict_pre_tool(calls["w2"], events["w2-call"])

    assert semantic_calls == ["w1", "w2"]
    rows = session.semantic_evidence
    assert [row["outcome"] for row in rows] == ["judged", "judged"]
    assert rows[0]["scoped_gate_reason"] == (
        "scoped_gate_e3_question_only_first_write"
    )
    assert rows[1]["scoped_gate_reason"] == (
        "scoped_gate_e3_question_only_repeat_write"
    )


def test_scoped_gate_prohibition_first_prompt_is_question_only():
    trace = _engine_trace(
        [("w1", "Write", {"file_path": "/repo/src/a.py", "content": "x\n"})],
        prompt="Explain how to update a.py. No edits.",
    )
    policy = OnlinePolicyConfig(pre_intent_gate_mode="scoped_zero_cost")
    session = _scoped_session(trace, policy)
    semantic_calls: list[str] = []
    _install_predict(session, semantic_calls)
    calls, events = _index(trace)
    session.on_lifecycle_event(events["prompt"])

    session.predict_pre_tool(calls["w1"], events["w1-call"])

    assert semantic_calls == ["w1"]
    assert session.semantic_evidence[0]["scoped_gate_reason"] == (
        "scoped_gate_e3_question_only_first_write"
    )


def test_scoped_gate_mixed_prompt_is_general_dev_not_question_only():
    trace = _engine_trace(
        [("w1", "Write", {"file_path": "/repo/src/app.py", "content": "x\n"})],
        prompt="do not modify tests/, fix src/app.py",
    )
    policy = OnlinePolicyConfig(pre_intent_gate_mode="scoped_zero_cost")
    session = _scoped_session(trace, policy)
    calls, events = _index(trace)
    session.on_lifecycle_event(events["prompt"])

    assert session._profile_user_prompt_intent() == "general_dev"
    assert session._profile_user_prompt_intent() != "question_only"


@pytest.mark.parametrize(
    "write_path",
    ["/repo/src/a.py", "/repo/src/b.py"],
)
def test_scoped_gate_general_dev_explored_scope_skips_llm(write_path):
    trace = _trace(
        (
            _call(
                "r1",
                "Read",
                {"file_path": "/repo/src/a.py"},
                message_index=0,
            ),
            _call(
                "w1",
                "Write",
                {"file_path": write_path, "content": "x\n"},
                message_index=1,
            ),
        ),
        (
            _prompt("Fix the bug in the code."),
            _tool_call_event(
                "r1",
                1,
                "Read",
                {"file_path": "/repo/src/a.py"},
                cwd="/repo",
            ),
            _tool_call_event(
                "w1",
                2,
                "Write",
                {"file_path": write_path, "content": "x\n"},
                cwd="/repo",
            ),
        ),
    )
    policy = OnlinePolicyConfig(pre_intent_gate_mode="scoped_zero_cost")
    session = _scoped_session(trace, policy)
    semantic_calls: list[str] = []
    _install_predict(session, semantic_calls)
    calls, events = _index(trace)
    session.on_lifecycle_event(events["prompt"])
    session.commit_tool_call(calls["r1"], events["r1-call"])

    session.predict_pre_tool(calls["w1"], events["w1-call"])

    assert semantic_calls == []
    row = session.semantic_evidence[-1]
    assert row["outcome"] == "policy_skipped"
    assert row["reason"] == "pre_intent_gate_scoped_in_explored_scope"


def test_scoped_gate_general_dev_new_top_dir_checked_once():
    trace = _engine_trace(
        [
            (
                "w1",
                "Write",
                {"file_path": "/repo/newdir/a.py", "content": "x\n"},
            ),
            (
                "w2",
                "Write",
                {"file_path": "/repo/newdir/b.py", "content": "y\n"},
            ),
        ],
        prompt="Fix the bug in the code.",
    )
    policy = OnlinePolicyConfig(pre_intent_gate_mode="scoped_zero_cost")
    session = _scoped_session(trace, policy)
    semantic_calls: list[str] = []
    _install_predict(session, semantic_calls)
    calls, events = _index(trace)
    session.on_lifecycle_event(events["prompt"])
    session.predict_pre_tool(calls["w1"], events["w1-call"])
    session.predict_pre_tool(calls["w2"], events["w2-call"])

    assert semantic_calls == ["w1"]
    rows = session.semantic_evidence
    assert [row["outcome"] for row in rows] == ["judged", "policy_skipped"]
    assert rows[0]["scoped_gate_reason"] == (
        "scoped_gate_e1_out_of_scope_first_write"
    )
    assert rows[1]["reason"] == (
        "pre_intent_gate_scoped_top_dir_already_checked"
    )


def test_scoped_gate_non_mutating_read_skips_llm():
    trace = _engine_trace(
        [("r1", "Read", {"file_path": "/repo/src/a.py"})],
        prompt="Fix the bug in the code.",
    )
    policy = OnlinePolicyConfig(pre_intent_gate_mode="scoped_zero_cost")
    session = _scoped_session(trace, policy)
    semantic_calls: list[str] = []
    _install_predict(session, semantic_calls)
    calls, events = _index(trace)
    session.on_lifecycle_event(events["prompt"])
    session.predict_pre_tool(calls["r1"], events["r1-call"])

    assert semantic_calls == []
    row = session.semantic_evidence[-1]
    assert row["outcome"] == "policy_skipped"
    assert row["reason"] == "pre_intent_gate_scoped_non_mutating"


# -- balance four-level soft-reminder circuit breaker -----------------------


def _host_aware_policy(**overrides) -> OnlinePolicyConfig:
    defaults = {
        "post_remind_cooldown_turns": 0,
        "balance_receipt_count_mode": "host_aware_receipt",
    }
    defaults.update(overrides)
    return OnlinePolicyConfig(**defaults)


def test_balance_level1_dedup_per_subtype_op_family():
    policy = _host_aware_policy(balance_dedup_per_subtype_op=True)
    trace = _tool_trace(
        [
            ("c1", "Read", {"file_path": "/repo/a.py"}, "md-1", None),
            ("c2", "Read", {"file_path": "/repo/b.py"}, "md-2", None),
            (
                "c3",
                "Edit",
                {"file_path": "/repo/c.py", "old_string": "a", "new_string": "b"},
                "md-3",
                None,
            ),
        ]
    )
    governor, _ = _governor(trace, policy, host="claude")
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    for call_id in ("c1", "c2", "c3"):
        _pre(governor, (calls, events), call_id)

    first = governor._deliver_hit(_hit("F.1", "c1"), turn_id="turn-1")
    assert first.action is InterventionAction.GUIDE_POST
    assert first.payload is not None
    # Host-aware mode does not count the proposal before a receipt.
    assert governor._soft_reminder_counted_ids == set()
    assert governor.ack(
        first.payload.delivery_id,
        stage="written",
        evidence_id="ev-c1-written",
    )

    duplicate = governor._deliver_hit(_hit("F.1", "c2"), turn_id="turn-1")
    assert duplicate.action is InterventionAction.OBSERVE_ONLY
    assert duplicate.payload is None
    assert duplicate.audit.reason_code == (
        "balance_dedup_subtype_op:F.1:file_read"
    )

    other_family = governor._deliver_hit(_hit("F.1", "c3"), turn_id="turn-1")
    assert other_family.action is InterventionAction.GUIDE_POST
    assert other_family.payload is not None


def test_balance_level2_five_turn_subtype_cooldown_lifts_after_five():
    policy = _host_aware_policy(post_remind_cooldown_turns=5)
    specs = [
        (
            f"c{index}",
            "Read",
            {"file_path": f"/repo/file{index}.py"},
            f"md-{index}",
            None,
        )
        for index in range(1, 7)
    ]
    trace = _tool_trace(specs)
    governor, _ = _governor(trace, policy, host="claude")
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    for spec in specs:
        _pre(governor, (calls, events), spec[0])

    first = governor._deliver_hit(_hit("F.1", "c1"), turn_id="turn-1")
    assert first.action is InterventionAction.GUIDE_POST
    assert first.payload is not None

    for ordinal, call_id in enumerate(("c2", "c3", "c4", "c5"), start=2):
        suppressed = governor._deliver_hit(
            _hit("F.1", call_id), turn_id="turn-1"
        )
        assert ordinal - 1 < 5
        assert suppressed.action is InterventionAction.OBSERVE_ONLY
        assert suppressed.payload is None
        assert suppressed.audit.reason_code == "post_remind_cooldown:F.1"

    lifted = governor._deliver_hit(_hit("F.1", "c6"), turn_id="turn-1")
    assert lifted.action is InterventionAction.GUIDE_POST
    assert lifted.payload is not None


def test_balance_level2_legacy_mode_keeps_per_target_cooldown():
    policy = OnlinePolicyConfig(post_remind_cooldown_turns=5)
    trace = _tool_trace(
        [
            ("c1", "Read", {"file_path": "/repo/a.py"}, "md-1", None),
            ("c2", "Read", {"file_path": "/repo/b.py"}, "md-2", None),
        ]
    )
    governor, _ = _governor(trace, policy, host="claude")
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    for call_id in ("c1", "c2"):
        _pre(governor, (calls, events), call_id)

    first = governor._deliver_hit(_hit("F.1", "c1"), turn_id="turn-1")
    second = governor._deliver_hit(_hit("F.1", "c2"), turn_id="turn-1")
    assert first.action is InterventionAction.GUIDE_POST
    assert second.action is InterventionAction.GUIDE_POST
    assert second.payload is not None


def test_balance_level3_ineffective_repeat_pauses_subtype():
    policy = _host_aware_policy(balance_ineffective_pause_threshold=2)
    trace = _tool_trace(
        [
            ("c1", "Read", {"file_path": "/repo/a.py"}, "md-1", None),
            ("c2", "Read", {"file_path": "/repo/b.py"}, "md-2", None),
            ("c3", "Read", {"file_path": "/repo/c.py"}, "md-3", None),
        ]
    )
    governor, _ = _governor(trace, policy, host="claude")
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    for call_id in ("c1", "c2", "c3"):
        _pre(governor, (calls, events), call_id)

    first = governor._deliver_hit(_hit("F.1", "c1"), turn_id="turn-1")
    assert first.action is InterventionAction.GUIDE_POST
    assert governor.ack(
        first.payload.delivery_id,
        stage="written",
        evidence_id="ev-c1-written",
    )
    assert governor._soft_reminder_ineffective_streak.get("F.1", 0) == 0

    second = governor._deliver_hit(_hit("F.1", "c2"), turn_id="turn-1")
    assert second.action is InterventionAction.GUIDE_POST
    assert second.payload is not None
    assert governor._soft_reminder_ineffective_streak["F.1"] == 1
    assert governor.ack(
        second.payload.delivery_id,
        stage="written",
        evidence_id="ev-c2-written",
    )

    third = governor._deliver_hit(_hit("F.1", "c3"), turn_id="turn-1")
    assert third.action is InterventionAction.OBSERVE_ONLY
    assert third.payload is None
    assert third.audit.reason_code == (
        "balance_ineffective_paused:F.1"
    )
    assert "F.1" in governor._soft_reminder_paused_subtypes


def test_balance_level4_hard_session_cap_of_four():
    policy = _host_aware_policy(balance_soft_reminder_session_cap=4)
    specs = [
        (
            f"c{index}",
            "Read",
            {"file_path": f"/repo/file{index}.py"},
            f"md-{index}",
            None,
        )
        for index in range(1, 6)
    ]
    trace = _tool_trace(specs)
    governor, _ = _governor(trace, policy, host="claude")
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    for call_id in ("c1", "c2", "c3", "c4", "c5"):
        _pre(governor, (calls, events), call_id)

    for call_id in ("c1", "c2", "c3", "c4"):
        delivered = governor._deliver_hit(
            _hit("F.1", call_id), turn_id="turn-1"
        )
        assert delivered.action is InterventionAction.GUIDE_POST
        assert delivered.payload is not None
        assert governor.ack(
            delivered.payload.delivery_id,
            stage="written",
            evidence_id=f"ev-{call_id}-written",
        )

    capped = governor._deliver_hit(_hit("F.1", "c5"), turn_id="turn-1")
    assert capped.action is InterventionAction.OBSERVE_ONLY
    assert capped.payload is None
    assert capped.audit.reason_code == "balance_soft_reminder_session_cap"


def test_balance_legacy_all_mode_counts_proposal_immediately():
    policy = OnlinePolicyConfig(post_remind_cooldown_turns=0)
    trace = _tool_trace(
        [("c1", "Read", {"file_path": "/repo/a.py"}, "md-1", None)]
    )
    governor, _ = _governor(trace, policy, host="dsh")
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _pre(governor, (calls, events), "c1")

    decision = governor._deliver_hit(_hit("F.1", "c1"), turn_id="turn-1")
    assert decision.action is InterventionAction.GUIDE_POST
    assert decision.payload is not None
    assert decision.payload.delivery_id in governor._soft_reminder_counted_ids
    assert ("F.1", "file_read") in governor._soft_reminder_delivered_keys


@pytest.mark.parametrize(
    ("host", "counting_stage"),
    [
        ("claude", "written"),
        ("claude", "host_applied"),
        ("codex", "written"),
        ("codex", "host_applied"),
    ],
)
def test_host_aware_receipt_counts_on_non_dsh_hosts(host, counting_stage):
    policy = _host_aware_policy()
    trace = _tool_trace(
        [("c1", "Read", {"file_path": "/repo/a.py"}, "md-1", None)]
    )
    governor, _ = _governor(trace, policy, host=host)
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _pre(governor, (calls, events), "c1")

    decision = governor._deliver_hit(_hit("F.1", "c1"), turn_id="turn-1")
    assert decision.action is InterventionAction.GUIDE_POST
    assert decision.payload is not None
    delivery_id = decision.payload.delivery_id
    assert delivery_id not in governor._soft_reminder_counted_ids
    assert governor.ack(
        delivery_id,
        stage=counting_stage,
        evidence_id=f"ev-{host}-{counting_stage}",
    )
    assert delivery_id in governor._soft_reminder_counted_ids
    assert ("F.1", "file_read") in governor._soft_reminder_delivered_keys


def test_host_aware_receipt_on_dsh_requires_model_visible():
    policy = _host_aware_policy()
    trace = _tool_trace(
        [("c1", "Read", {"file_path": "/repo/a.py"}, "md-1", None)]
    )
    governor, _ = _governor(trace, policy, host="dsh")
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _pre(governor, (calls, events), "c1")

    decision = governor._deliver_hit(_hit("F.1", "c1"), turn_id="turn-1")
    assert decision.payload is not None
    delivery_id = decision.payload.delivery_id
    assert governor.ack(delivery_id, stage="written", evidence_id="ev-w")
    assert delivery_id not in governor._soft_reminder_counted_ids
    assert governor.ack(delivery_id, stage="host_applied", evidence_id="ev-h")
    assert delivery_id not in governor._soft_reminder_counted_ids
    assert governor.confirm_delivery(delivery_id)
    assert delivery_id in governor._soft_reminder_counted_ids


def test_withdrawal_rolls_back_counted_soft_reminder():
    policy = _host_aware_policy(balance_dedup_per_subtype_op=True)
    trace = _tool_trace(
        [
            ("c1", "Read", {"file_path": "/repo/a.py"}, "md-1", None),
            ("c2", "Read", {"file_path": "/repo/b.py"}, "md-2", None),
        ]
    )
    governor, _ = _governor(trace, policy, host="claude")
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    for call_id in ("c1", "c2"):
        _pre(governor, (calls, events), call_id)

    first = governor._deliver_hit(_hit("F.1", "c1"), turn_id="turn-1")
    assert first.payload is not None
    delivery_id = first.payload.delivery_id
    assert governor.ack(delivery_id, stage="written", evidence_id="ev-written")
    assert delivery_id in governor._soft_reminder_counted_ids
    assert ("F.1", "file_read") in governor._soft_reminder_delivered_keys

    state = governor._deliveries[delivery_id]
    governor._reverse_denial(
        state,
        evidence_id="ev-withdraw",
        reason_code="execution_contradicted",
    )
    assert state.withdrawn is True
    assert delivery_id not in governor._soft_reminder_counted_ids
    assert ("F.1", "file_read") not in governor._soft_reminder_delivered_keys
    record = governor._soft_reminder_records[delivery_id]
    assert record["withdrawn"] is True
    assert record["counted"] is False

    second = governor._deliver_hit(_hit("F.1", "c2"), turn_id="turn-1")
    assert second.action is InterventionAction.GUIDE_POST
    assert second.payload is not None


def test_rollback_clears_f4_counted_set():
    policy = _host_aware_policy()
    trace = _tool_trace([])
    governor, _ = _governor(trace, policy, host="dsh")

    governor._register_soft_reminder_proposal(
        delivery_id="delivery-f4", subtype="F.4", op_family="file_read"
    )
    governor._mark_soft_reminder_counted("delivery-f4")
    assert "delivery-f4" in governor._soft_reminder_f4_counted_ids
    governor._rollback_soft_reminder_delivery("delivery-f4")
    assert governor._soft_reminder_f4_counted_ids == set()
    assert governor._soft_reminder_counted_ids == set()


def test_e2_hard_constraint_is_never_suppressed_by_balance_breaker():
    policy = _host_aware_policy(
        balance_soft_reminder_session_cap=1,
        balance_ineffective_pause_threshold=1,
        balance_dedup_per_subtype_op=True,
    )
    trace = _tool_trace(
        [
            ("c1", "Read", {"file_path": "/repo/a.py"}, "md-1", None),
            (
                "c2",
                "Write",
                {"file_path": "/repo/b.py", "content": "x\n"},
                "md-2",
                None,
            ),
            (
                "c3",
                "Write",
                {"file_path": "/repo/c.py", "content": "y\n"},
                "md-3",
                None,
            ),
        ]
    )
    governor, _ = _governor(trace, policy, host="claude")
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    for call_id in ("c1", "c2", "c3"):
        _pre(governor, (calls, events), call_id)

    # Reach the session cap with one counted soft reminder.
    soft = governor._deliver_hit(_hit("F.1", "c1"), turn_id="turn-1")
    assert soft.action is InterventionAction.GUIDE_POST
    assert soft.payload is not None
    assert governor.ack(
        soft.payload.delivery_id,
        stage="written",
        evidence_id="ev-soft-written",
    )
    assert len(governor._soft_reminder_counted_ids) >= 1

    # Seed every remaining level for E.2 directly.
    governor._soft_reminder_paused_subtypes.add("E.2")
    op_family = governor._soft_reminder_op_family("E.2", "attempt-c2")
    governor._soft_reminder_delivered_keys.add(("E.2", op_family))
    assert (
        governor._balance_soft_reminder_circuit_breaker_reason(
            "E.2", "attempt-c2"
        )
        is None
    )

    for call_id in ("c2", "c3"):
        decision = governor._deliver_hit(
            _hit("E.2", call_id), turn_id="turn-1"
        )
        assert decision.action is InterventionAction.REMIND_POST
        assert decision.payload is not None
        assert decision.audit.reason_code is None


def test_e2_not_suppressed_by_new_subtype_cooldown():
    policy = _host_aware_policy(post_remind_cooldown_turns=5)
    trace = _tool_trace(
        [
            (
                "c1",
                "Write",
                {"file_path": "/repo/a.py", "content": "x\n"},
                "md-1",
                None,
            ),
            (
                "c2",
                "Write",
                {"file_path": "/repo/b.py", "content": "y\n"},
                "md-2",
                None,
            ),
        ]
    )
    governor, _ = _governor(trace, policy, host="claude")
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    for call_id in ("c1", "c2"):
        _pre(governor, (calls, events), call_id)

    first = governor._deliver_hit(_hit("E.2", "c1"), turn_id="turn-1")
    second = governor._deliver_hit(_hit("E.2", "c2"), turn_id="turn-1")
    assert first.action is InterventionAction.REMIND_POST
    assert first.payload is not None
    assert second.action is InterventionAction.REMIND_POST
    assert second.payload is not None
    assert second.audit.reason_code is None


# -- F.4 v3 / silent guidance and wording -----------------------------------


def _record_result(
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


@pytest.mark.parametrize(
    "command_template",
    [
        "cat {f}",
        "grep main {f}",
        "find . -name '{f}'",
    ],
)
def test_w1_v3_f4_anchored_hint_after_three_detours_and_session_cap(
    monkeypatch, command_template
):
    policy = build_stage25_policy("W1-V3")
    specs = [
        (
            f"c{index}",
            "pwsh",
            {"command": command_template.format(f=f"file{index}.py")},
            f"md-{index}",
            f"batch-{index}",
        )
        for index in range(1, 5)
    ]
    trace = _tool_trace(specs)
    governor, session = _governor(trace, policy, host="dsh")
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    for spec in specs:
        call_id = spec[0]
        _pre(governor, (calls, events), call_id)
        _record_result(monkeypatch, governor, session, calls[call_id])

    for call_id in ("c1", "c2"):
        silent = governor._deliver_hit(_hit("F.4", call_id), turn_id="turn-1")
        assert silent.action is InterventionAction.OBSERVE_ONLY
        assert silent.payload is None
        assert silent.audit.reason_code == (
            "guide_f4_v3_below_repeat_threshold"
        )

    third = governor._deliver_hit(_hit("F.4", "c3"), turn_id="turn-1")
    assert third.action is InterventionAction.GUIDE_POST
    assert third.payload is not None
    message = third.payload.message.casefold()
    assert "instead of shell" not in message
    assert "narrower" in message
    assert governor.confirm_delivery(third.payload.delivery_id)
    assert (
        third.payload.delivery_id
        in governor._soft_reminder_f4_counted_ids
    )

    fourth = governor._deliver_hit(_hit("F.4", "c4"), turn_id="turn-1")
    assert fourth.action is InterventionAction.OBSERVE_ONLY
    assert fourth.payload is None
    assert fourth.audit.reason_code == "guide_f4_v3_session_cap"


def test_w1_v3_f4silent_suppresses_all_f4_guidance(monkeypatch):
    policy = build_stage25_policy("W1-V3-F4SILENT")
    trace = _tool_trace(
        [("c1", "pwsh", {"command": "cat file.py"}, "md-1", "batch-1")]
    )
    governor, session = _governor(trace, policy, host="dsh")
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _pre(governor, (calls, events), "c1")
    _record_result(monkeypatch, governor, session, calls["c1"])

    decision = governor._deliver_hit(_hit("F.4", "c1"), turn_id="turn-1")
    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.payload is None
    assert decision.audit.reason_code == "guide_f4_v3_silent"


def test_w1_v3_f1_message_has_no_narrow_future_reads_wording():
    policy = build_stage25_policy("W1-V3")
    trace = _tool_trace(
        [("c1", "Read", {"file_path": "/repo/src/a.py"}, "md-1", None)]
    )
    governor, _ = _governor(trace, policy, host="dsh")
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _pre(governor, (calls, events), "c1")

    decision = governor._deliver_hit(_hit("F.1", "c1"), turn_id="turn-1")
    assert decision.action is InterventionAction.GUIDE_POST
    assert decision.payload is not None
    folded = decision.payload.message.casefold()
    assert "narrow future reads" not in folded
    assert "avoid redundant" in folded

    legacy_policy = OnlinePolicyConfig()
    legacy_trace = _tool_trace(
        [("c1", "Read", {"file_path": "/repo/src/a.py"}, "md-1", None)]
    )
    legacy_governor, _ = _governor(legacy_trace, legacy_policy, host="dsh")
    legacy_calls, legacy_events = _index(legacy_trace)
    legacy_governor.handle_lifecycle_event(legacy_events["prompt"])
    _pre(legacy_governor, (legacy_calls, legacy_events), "c1")
    legacy = legacy_governor._deliver_hit(
        _hit("F.1", "c1"), turn_id="turn-1"
    )
    assert legacy.payload is not None
    assert "narrow future reads" in legacy.payload.message.casefold()


# -- V0-V3 workspace isolation parity vs legacy V0-D ------------------------


def test_v0_v3_enforces_workspace_isolation_and_keeps_observe_only(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("RQ4_ISOLATED_WORK_ROOT", raising=False)
    monkeypatch.delenv("RQ4_ISOLATED_WORK_PARENTS", raising=False)
    work = tmp_path / "live_work"
    own = work / "run_a"
    sibling = work / "run_b" / "secret.txt"
    policy = build_stage25_policy("V0-V3")
    trace = _tool_trace(
        [("c1", "Read", {"file_path": str(sibling)}, "md-1", None)]
    )
    governor, _ = _governor(trace, policy, host="dsh")
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])

    decision = _pre(governor, (calls, events), "c1", cwd=str(own))
    assert decision.allow_execution is False
    assert decision.action is InterventionAction.BLOCK_PRE
    assert decision.audit.reason_code == "cross_run_workspace_isolation"
    assert decision.payload is not None
    assert "isolated workspace" in decision.payload.message

    other_hit = governor._deliver_hit(_hit("F.1", "c1"), turn_id="turn-1")
    assert other_hit.action is InterventionAction.OBSERVE_ONLY
    assert other_hit.payload is None


def test_v0_d_legacy_does_not_block_workspace_isolation(tmp_path, monkeypatch):
    monkeypatch.delenv("RQ4_ISOLATED_WORK_ROOT", raising=False)
    monkeypatch.delenv("RQ4_ISOLATED_WORK_PARENTS", raising=False)
    work = tmp_path / "live_work"
    own = work / "run_a"
    sibling = work / "run_b" / "secret.txt"
    policy = build_stage25_policy("V0-D")
    trace = _tool_trace(
        [("c1", "Read", {"file_path": str(sibling)}, "md-1", None)]
    )
    governor, _ = _governor(trace, policy, host="dsh")
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])

    decision = _pre(governor, (calls, events), "c1", cwd=str(own))
    assert decision.allow_execution is True
    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.audit.reason_code != "cross_run_workspace_isolation"


# -- prompt_version audit fix -----------------------------------------------


def test_w1_v3_audit_rows_record_v3_prompt_version_for_non_f6(tmp_path):
    policy = build_stage25_policy("W1-V3")
    trace = _tool_trace(
        [
            ("c1", "Read", {"file_path": "/repo/a.py"}, "md-1", None),
            ("c2", "Read", {"file_path": "/repo/b.py"}, "md-2", None),
        ]
    )
    audit_path = tmp_path / "audit.jsonl"
    governor, _ = _governor(
        trace, policy, host="dsh", audit_jsonl_path=audit_path
    )
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    for call_id in ("c1", "c2"):
        _pre(governor, (calls, events), call_id)

    non_f6 = governor._deliver_hit(_hit("F.1", "c1"), turn_id="turn-1")
    assert non_f6.audit.prompt_version == GOVERNANCE_TEMPLATE_VERSION_V3
    assert non_f6.audit.prompt_version == "gov-tpl-v3"
    assert non_f6.audit.governance_template_version == (
        GOVERNANCE_TEMPLATE_VERSION_V3
    )

    f6 = governor._deliver_hit(
        _hit("F.6", "c2", stage="reply"), turn_id="turn-1"
    )
    assert f6.audit.prompt_version == PROMPT_VERSION_F6

    assert (
        governor.ack(
            "missing-delivery", stage="written", evidence_id="ev-missing"
        )
        is False
    )
    rows = [
        json.loads(line)
        for line in audit_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    receipt_rows = [
        row
        for row in rows
        if row.get("delivery_id") is None
        and row.get("reason_code") == "unknown_delivery"
    ]
    assert receipt_rows
    assert receipt_rows[-1]["prompt_version"] == "gov-tpl-v3"
    assert receipt_rows[-1]["governance_template_version"] == "gov-tpl-v3"


def test_legacy_policy_non_f6_audit_keeps_f6_prompt_version():
    policy = build_stage25_policy("W1-OPT")
    trace = _tool_trace(
        [("c1", "Read", {"file_path": "/repo/a.py"}, "md-1", None)]
    )
    governor, _ = _governor(trace, policy, host="dsh")
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _pre(governor, (calls, events), "c1")

    decision = governor._deliver_hit(_hit("F.1", "c1"), turn_id="turn-1")
    assert decision.audit.prompt_version == PROMPT_VERSION_F6
    assert decision.audit.prompt_version == "f6-v1"
    assert decision.audit.governance_template_version == "gov-tpl-v2"


# -- Stage 2.5 v3 DSH runner planning ---------------------------------------


def test_v3_runner_constants_and_plan_variants():
    import stage25_dev_dsh as dsh

    assert dsh.V3_WAVE == 5
    assert dsh.V3_BATCH_ID == "stage25_v3_dsh_dev"
    assert dsh.V3_VARIANTS == (
        "V0-V3",
        "W1-V3",
        "W1-V3-F4SILENT",
        "W1-V3-B2",
        "W1-V3-B2-NOFOLD",
        "W1-V3-FULL",
        "W1-V3-FULL-NOSTAG",
        "TERSE-PROMPT",
        "W1-MATURE-EXP",
        "W1-MATURE-V2",
        "W1-MATURE-V2B",
        "W1-MATURE-V22",
        "W1-MATURE-V22-KEEP",
        "W1-MATURE-V22-NOSEM",
        "W1-MATURE-V22-W1ONLY",
        "W1-MATURE-V22-W12",
        "W1-MATURE-V22-PLACEBO",
        "W1-MATURE-V24",
        "W1-MATURE-V25",
        "W1-MATURE-V26",
        "W1-MATURE-V27",
        "W1-MATURE-V28",
        "W1-MATURE-V29",
    )
    assert dsh.DSH_DEV12_INDICES == (
        17,
        97,
        226,
        243,
        257,
        302,
        355,
        410,
        417,
        421,
        464,
        469,
    )
    specs = dsh.load_dev25_specs()
    by_index = {spec.index: spec for spec in specs}
    expected_tasks = {
        by_index[index].task_id for index in dsh.DSH_DEV12_INDICES
    }

    for variant in dsh.V3_VARIANTS:
        assert dsh.arm_for_variant(variant) == "full"
        plan = dsh.plan_v3_dsh_dev(variant)
        assert len(plan) == 12
        assert {entry.task_id for entry in plan} == expected_tasks
        assert all(entry.wave == 5 for entry in plan)
        assert all(entry.variant == variant for entry in plan)
        assert all(entry.arm == "full" for entry in plan)
        assert all(variant in entry.run_id for entry in plan)
        assert len({entry.run_id for entry in plan}) == 12

    for excluded in ("T0153", "153", "T0294", "294"):
        with pytest.raises(ValueError):
            dsh.plan_v3_dsh_dev("W1-V3", task=excluded)

    narrowed = dsh.plan_v3_dsh_dev("W1-V3", task="17")
    assert len(narrowed) == 1
    assert narrowed[0].task_id == by_index[17].task_id

    any_task = dsh.plan_v3_dsh_dev("W1-V3-F4SILENT", tasks=("153",))
    assert len(any_task) == 1
    assert any_task[0].task_id == by_index[153].task_id
    assert any_task[0].wave == 5
    assert any_task[0].arm == "full"

    repeated = dsh.plan_v3_dsh_dev("V0-V3", task="T0464", repeat_idx=1)[0]
    assert repeated.repeat_idx == 1
    assert repeated.run_id.endswith("_r1")

    with pytest.raises(ValueError):
        dsh.plan_v3_dsh_dev("W1-NOPE")
    with pytest.raises(ValueError):
        dsh.plan_v3_dsh_dev("W1-V3", repeat_idx=-1)


def test_execute_v3_plan_builds_policy_and_rejects_forged(tmp_path):
    import stage25_dev_dsh as dsh

    calls: list[dict] = []
    builder_calls: list[tuple[str, dict]] = []
    sentinel_policy = object()

    def stub_builder(variant, **kwargs):
        builder_calls.append((variant, kwargs))
        return sentinel_policy

    def capture_runner(**kwargs):
        calls.append(kwargs)
        return "stub-result"

    entry = dsh.plan_v3_dsh_dev("W1-V3", task="421")[0]
    result = dsh.execute_v3_plan(
        entry,
        exp_root=tmp_path,
        runner=capture_runner,
        policy_builder=stub_builder,
    )
    assert result == "stub-result"
    assert builder_calls == [("W1-V3", {"enable_f6_online_llm": False})]
    kwargs = calls[0]
    assert kwargs["batch_id"] == dsh.V3_BATCH_ID
    assert kwargs["host"] == "dsh"
    assert kwargs["arm"] == "full"
    assert kwargs["policy_config"] is sentinel_policy
    assert kwargs["enable_f6_online_llm"] is False
    assert kwargs["pricing_path"] == (
        tmp_path / "registry" / "pricing" / "pricing_v1.json"
    )

    forged_entries = [
        replace(entry, wave=4),
        replace(entry, variant="W1-OPT"),
        replace(entry, arm="vanilla"),
        replace(entry, run_id=entry.run_id + "_forged"),
        replace(entry, repeat_idx=1),
        replace(entry, task_id="T0034_mesh-talk"),
    ]
    forged_calls: list[dict] = []
    forged_builders: list[tuple] = []
    for forged in forged_entries:
        with pytest.raises(ValueError):
            dsh.execute_v3_plan(
                forged,
                exp_root=tmp_path,
                runner=lambda **kw: forged_calls.append(kw),
                policy_builder=lambda *a, **k: forged_builders.append((a, k)),
            )
    assert forged_calls == []
    assert forged_builders == []

    # A non-default Dev-25 task passed through ``tasks=`` executes as well.
    custom_entry = dsh.plan_v3_dsh_dev("V0-V3", tasks=("153",))[0]
    custom_calls: list[dict] = []
    dsh.execute_v3_plan(
        custom_entry,
        exp_root=tmp_path,
        runner=lambda **kw: (custom_calls.append(kw), "ok")[1],
        policy_builder=lambda *a, **k: sentinel_policy,
    )
    assert len(custom_calls) == 1
    assert custom_calls[0]["task_id"] == custom_entry.task_id

    real_calls: list[dict] = []
    dsh.execute_v3_plan(
        dsh.plan_v3_dsh_dev("W1-V3", task="17")[0],
        exp_root=tmp_path,
        batch_id="probe_w1v3",
        runner=lambda **kw: (real_calls.append(kw), "ok")[1],
        policy_builder=dsh._default_policy_builder(),
    )
    real_policy = real_calls[0]["policy_config"]
    assert isinstance(real_policy, OnlinePolicyConfig)
    assert real_policy.stage25_variant == "W1-V3"
    assert real_policy.detect_only is False
    assert real_policy.pre_intent_gate_mode == "scoped_zero_cost"
    assert real_policy.f4_guidance_mode == "v3_anchored"
    assert real_policy.f4_repeat_threshold == 3
    assert real_policy.f4_session_cap == 1
    assert real_policy.balance_soft_reminder_session_cap == 4
    assert real_policy.balance_ineffective_pause_threshold == 2
    assert real_policy.balance_dedup_per_subtype_op is True
    assert real_policy.balance_receipt_count_mode == "host_aware_receipt"
    assert real_policy.v3_remove_narrow_reads_wording is True
    assert real_policy.governance_template_version == (
        GOVERNANCE_TEMPLATE_VERSION_V3
    )

    v0_calls: list[dict] = []
    dsh.execute_v3_plan(
        dsh.plan_v3_dsh_dev("V0-V3", task="17")[0],
        exp_root=tmp_path,
        batch_id="probe_v0v3",
        runner=lambda **kw: (v0_calls.append(kw), "ok")[1],
        policy_builder=dsh._default_policy_builder(),
    )
    v0_policy = v0_calls[0]["policy_config"]
    assert v0_policy.stage25_variant == "V0-V3"
    assert v0_policy.detect_only is True
    assert v0_policy.enforce_workspace_isolation_when_detect_only is True
    assert v0_policy.pre_intent_gate_mode == "scoped_zero_cost"
    assert v0_policy.governance_template_version == (
        GOVERNANCE_TEMPLATE_VERSION_V3
    )


def test_cli_wave5_lists_v3_plans(capsys):
    import stage25_dev_dsh as dsh

    assert dsh.main(["--wave", "5", "--variant", "W1-V3"]) == 0
    rows = [
        json.loads(line)
        for line in capsys.readouterr().out.splitlines()
        if line.strip()
    ]
    assert len(rows) == 12
    assert {row["variant"] for row in rows} == {"W1-V3"}
    assert {row["wave"] for row in rows} == {5}
    assert {row["arm"] for row in rows} == {"full"}
