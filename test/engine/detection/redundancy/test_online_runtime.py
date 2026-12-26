"""C10: per-arm runtime construction and the connected E / F.6 reply path.

Every case is offline.  Model interactions are counting doubles or the real
transport classes driven by a fake transport, so no network is used.  The
red-test contract is the public runtime surface: ``Scope``, the frozen
``SemanticRuntime`` and :func:`build_governor`; the session-side additions are
``attach_semantics`` and the independent E / F.6 reply columns.
"""

from __future__ import annotations

import dataclasses
import json
import threading
import time
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import httpx
import pytest

from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.detection.redundancy import online_engine
from src.engine.mining.causal import analysis_provider as analysis_provider_module
from src.engine.detection.redundancy.ineff_semantic_verifier import DeepSeekClient
from src.engine.detection.redundancy.judge import RedundancyVerdict
from src.engine.detection.redundancy.online_engine import OnlineDetectionSession
from src.engine.detection.redundancy.online_policy import (
    AblationArm,
    OnlinePolicyConfig,
)
from src.engine.detection.redundancy.online_runtime import (
    SemanticRuntime,
    build_governor,
)
from src.engine.detection.redundancy.request_detection import RQ1Detector
from src.engine.evaluation.trace import PendingCall, ReplayEvent, TraceBundle
from src.engine.modeling.metrics.rq4_accounting import (
    PricingTable,
    RawUsageRecord,
    TrajectoryLedger,
    UsageRole,
)

TID = "sess"
SCOPE = ("host", "run", "sess", "actor", 0)


def _event(event_id: str, order: int, kind: str, **kwargs) -> ReplayEvent:
    return ReplayEvent(
        event_id=event_id,
        trace_id=TID,
        order_key=(order,),
        kind=kind,
        **kwargs,
    )


def _call(call_id: str, name: str, arguments: dict, *, message_index: int) -> PendingCall:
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
        batch_id=None,
    )


def _trace(
    calls: tuple[PendingCall, ...] = (),
    events: tuple[ReplayEvent, ...] = (),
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


def _prompt() -> ReplayEvent:
    return _event(
        "prompt", 0, "message", role="user", origin="human",
        content="Fix /repo/a.py and tell me when it is done.",
    )


def _write_then_reply_trace() -> TraceBundle:
    call = _call(
        "w1", "Write",
        {"file_path": "/repo/a.py", "content": "print('x')\n"},
        message_index=0,
    )
    events = (
        _prompt(),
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
    return _trace((call,), events)


def _reply(
    *,
    event_id: str = "reply",
    order: int = 3,
    content: str = "Fixed /repo/a.py. Done.",
    source_ref: dict | None = None,
) -> ReplayEvent:
    return _event(
        event_id, order, "message", role="assistant", origin="agent",
        content=content, visible_text=content,
        source_ref=source_ref if source_ref is not None else {},
    )


def _drive_prompt_and_write(session: OnlineDetectionSession, trace: TraceBundle) -> None:
    calls = {call.call_id: call for call in trace.calls}
    for event in sorted(trace.events, key=lambda item: (item.order_key, item.event_id)):
        if event.kind == "tool_call":
            session.commit_tool_call(calls[event.call_id], event)
        elif event.kind == "tool_result":
            session.on_post_tool_result(event)
        else:
            session.on_lifecycle_event(event)


class _Provider:
    """A counting analysis provider double with an observable transport."""

    is_available = True

    def __init__(self, *, available: bool = True, model: str = "deepseek-chat") -> None:
        self.is_available = available
        self._model = model
        self.transport = object()
        self.calls: list[object] = []


class _F6Client:
    """A counting one-argument candidate verifier with a model identity."""

    transport = object()

    def __init__(self, answer: dict | None = None, *, model: str = "deepseek-flash") -> None:
        self.model_id = model
        self.answer = answer or {"verdict": "YES", "reason": "claims completion"}
        self.calls: list[object] = []

    def __call__(self, candidate):
        self.calls.append(candidate)
        return dict(self.answer)


def _ledger() -> TrajectoryLedger:
    return TrajectoryLedger(task_id="task", harness="test", model_id="main")


def _runtime(
    *,
    provider: _Provider | None = None,
    f6: _F6Client | DeepSeekClient | None = None,
    intent_model: str | None = "deepseek-chat",
    f6_model: str | None = "deepseek-flash",
    revision: str = "rq4-v1.1-provisional",
    deadline=None,
    emit=None,
    next_id=None,
    test_only: bool = True,
) -> SemanticRuntime:
    return SemanticRuntime(
        provider,
        f6,
        intent_model,
        f6_model,
        revision,
        deadline or (lambda: time.monotonic() + 60.0),
        emit or (lambda row: None),
        next_id or (lambda: "attempt"),
        test_only,
    )


def _session(
    trace: TraceBundle,
    arm: AblationArm = AblationArm.FULL,
    *,
    runtime: SemanticRuntime | None = None,
    detector: RQ1Detector | None = None,
    enable_f6_online_llm: bool = False,
) -> OnlineDetectionSession:
    session = OnlineDetectionSession(
        offline_graph_context(trace),
        session_id=TID,
        policy=OnlinePolicyConfig(
            ablation_arm=arm,
            enable_f6_online_llm=enable_f6_online_llm,
        ),
        detector=detector,
    )
    if runtime is not None:
        session.attach_semantics(runtime)
    return session


def _patch_resolver(monkeypatch, kind: str, calls: list | None = None):
    def resolve(prepared, judge, **kwargs):
        if calls is not None:
            calls.append(list(prepared))
        node_id = prepared[0].candidate.node_id
        return {
            node_id: (
                RedundancyVerdict(
                    "REDUNDANT", [node_id],
                    category="goal_inflation", kind=kind, rationale="synthetic",
                ),
                "llm",
            )
        }

    monkeypatch.setattr(online_engine, "resolve_prepared_candidates", resolve)


# -- 1. the frozen runtime surface -----------------------------------------


def test_semantic_runtime_is_frozen_and_keeps_the_declared_field_order():
    names = [item.name for item in dataclasses.fields(SemanticRuntime)]
    assert names == [
        "intent_provider",
        "f6_client",
        "intent_model",
        "f6_model",
        "revision",
        "deadline",
        "emit",
        "next_id",
        "test_only",
        "step_timeout_s",
        "subagent_semantic_budget",
    ]
    runtime = _runtime()
    with pytest.raises(FrozenInstanceError):
        runtime.revision = "x"  # type: ignore[misc]


def test_dataclasses_replace_preserves_the_step_timeout():
    base = _runtime(provider=_Provider(), f6=_F6Client())
    assert base.step_timeout_s is None
    bounded = dataclasses.replace(base, step_timeout_s=25.0)
    assert bounded.step_timeout_s == 25.0
    replaced = dataclasses.replace(bounded, revision=base.revision)
    assert replaced.step_timeout_s == 25.0
    assert replaced == bounded


# -- 2. build_governor wiring ----------------------------------------------


def test_build_governor_binds_scope_ledger_audit_and_semantic_models(tmp_path):
    trace = _write_then_reply_trace()
    provider = _Provider()
    f6 = _F6Client()
    runtime = _runtime(provider=provider, f6=f6)
    ledger = _ledger()
    audit_path = tmp_path / "audit.jsonl"

    governor = build_governor(
        scope=SCOPE,
        arm=AblationArm.FULL,
        context=offline_graph_context(trace),
        capabilities=frozenset({"pre_tool_deny", "prompt_context"}),
        semantic=runtime,
        ledger=ledger,
        audit_path=audit_path,
    )

    assert governor.scope == SCOPE
    assert governor.session_id == "sess"
    assert governor._policy.ablation_arm is AblationArm.FULL
    assert governor._policy.policy_revision == runtime.revision
    assert governor._policy.intent_model == "deepseek-chat"
    assert governor._policy.f6_semantic_model == "deepseek-flash"
    assert governor._ledger is ledger
    assert governor._audit_path == audit_path
    assert governor._session._policy is governor._policy

    ledger.raw_usages.append(
        RawUsageRecord(
            role=UsageRole.MAIN_AGENT,
            model_id="main",
            attempt_id="a1",
            input_tokens=10,
            output_tokens=2,
            cache_read_tokens=0,
            cache_write_tokens=0,
        )
    )
    result, summary = governor.finalize(pricing=PricingTable())
    assert summary is not None
    assert summary.main_usage.output_tokens == 2
    assert result.final_hits_by_unit == {}


def test_build_governor_uses_real_model_defaults_for_a_vanilla_arm(tmp_path):
    trace = _write_then_reply_trace()
    governor = build_governor(
        scope=SCOPE,
        arm=AblationArm.VANILLA,
        context=offline_graph_context(trace),
        capabilities=frozenset(),
        semantic=None,
        ledger=_ledger(),
        audit_path=tmp_path / "audit.jsonl",
    )
    assert governor._policy.intent_model == "deepseek-chat"
    assert governor._policy.f6_semantic_model == "deepseek-flash"
    assert governor._policy.should_run_any_detection() is False
    assert governor._session._detector.mode == "structure-only"


@pytest.mark.parametrize(
    "arm,needs",
    [
        (AblationArm.FULL, {"intent", "f6"}),
        (AblationArm.NO_BLOCK, {"intent", "f6"}),
        (AblationArm.NO_REMIND, {"intent", "f6"}),
        (AblationArm.NO_BALANCE, {"intent", "f6"}),
        (AblationArm.NO_INTENT, {"f6"}),
        (AblationArm.NO_INEFF, {"intent"}),
        (AblationArm.VANILLA, set()),
    ],
)
def test_build_governor_requires_exactly_the_arm_capabilities(tmp_path, arm, needs):
    from src.engine.detection.redundancy.online_policy import OnlinePolicyConfig
    from src.engine.detection.redundancy.online_runtime import POLICY_REVISION

    trace = _write_then_reply_trace()
    provider = _Provider() if "intent" in needs else None
    f6 = _F6Client() if "f6" in needs else None
    runtime = _runtime(
        provider=provider,
        f6=f6,
        intent_model="deepseek-chat" if provider is not None else None,
        f6_model="deepseek-flash" if f6 is not None else None,
    )
    governor = build_governor(
        scope=SCOPE,
        arm=arm,
        context=offline_graph_context(trace),
        capabilities=frozenset({"prompt_context"}),
        semantic=runtime,
        ledger=_ledger(),
        audit_path=tmp_path / "a.jsonl",
        policy_config=OnlinePolicyConfig(
            policy_revision=POLICY_REVISION,
            ablation_arm=arm,
            enable_f6_online_llm=True,
        ),
    )
    assert governor._policy.ablation_arm is arm


@pytest.mark.parametrize(
    "arm,runtime",
    [
        (AblationArm.FULL, None),
        (AblationArm.NO_INTENT, None),
        (AblationArm.NO_INEFF, None),
        (AblationArm.FULL, _runtime(provider=None, f6=_F6Client())),
        (AblationArm.FULL, _runtime(provider=_Provider(available=False), f6=_F6Client())),
        (AblationArm.FULL, _runtime(provider=_Provider(), f6=None)),
        (AblationArm.FULL, _runtime(provider=_Provider(), f6=_F6Client(), intent_model="")),
        (
            AblationArm.FULL,
            _runtime(provider=_Provider(), f6=_F6Client(), intent_model="PROVISIONAL_DEFAULT"),
        ),
        (
            AblationArm.FULL,
            _runtime(provider=_Provider(), f6=_F6Client(), f6_model="PROVISIONAL_DEFAULT"),
        ),
        (
            AblationArm.FULL,
            _runtime(provider=_Provider(), f6=_F6Client(), intent_model="deepseek-reasoner"),
        ),
        (
            AblationArm.FULL,
            _runtime(provider=_Provider(), f6=_F6Client(model="drifted")),
        ),
    ],
)
def test_build_governor_rejects_missing_or_drifted_capabilities(tmp_path, arm, runtime):
    from src.engine.detection.redundancy.online_policy import OnlinePolicyConfig
    from src.engine.detection.redundancy.online_runtime import POLICY_REVISION

    trace = _write_then_reply_trace()
    with pytest.raises(ValueError, match="capability_unavailable"):
        build_governor(
            scope=SCOPE,
            arm=arm,
            context=offline_graph_context(trace),
            capabilities=frozenset({"prompt_context"}),
            semantic=runtime,
            ledger=_ledger(),
            audit_path=tmp_path / "a.jsonl",
            policy_config=OnlinePolicyConfig(
                policy_revision=POLICY_REVISION,
                ablation_arm=arm,
                enable_f6_online_llm=True,
            ),
        )


def test_build_governor_rejects_a_scope_or_revision_mismatch(tmp_path):
    trace = _write_then_reply_trace()
    runtime = _runtime(provider=_Provider(), f6=_F6Client())
    for bad_scope in [
        ("host", "run", "sess", "actor"),
        ("", "run", "sess", "actor", 0),
        ("host", "run", "", "actor", 0),
        ("host", "run", "sess", "actor", -1),
        ("host", "run", "sess", "actor", True),
    ]:
        with pytest.raises(ValueError, match="invalid_scope"):
            build_governor(
                scope=bad_scope,  # type: ignore[arg-type]
                arm=AblationArm.FULL,
                context=offline_graph_context(trace),
                capabilities=frozenset(),
                semantic=runtime,
                ledger=_ledger(),
                audit_path=tmp_path / "a.jsonl",
            )

    drifted = _runtime(provider=_Provider(), f6=_F6Client(), revision="rq4-v9")
    with pytest.raises(ValueError, match="revision_mismatch"):
        build_governor(
            scope=SCOPE,
            arm=AblationArm.FULL,
            context=offline_graph_context(trace),
            capabilities=frozenset(),
            semantic=drifted,
            ledger=_ledger(),
            audit_path=tmp_path / "a.jsonl",
        )


def test_build_governor_rejects_a_ledger_owned_by_another_scope(tmp_path):
    trace = _write_then_reply_trace()

    class OwnedLedger(TrajectoryLedger):
        @property
        def scope(self):
            return ("host", "run", "other", "actor", 0)

    with pytest.raises(ValueError, match="ledger_scope_mismatch"):
        build_governor(
            scope=SCOPE,
            arm=AblationArm.FULL,
            context=offline_graph_context(trace),
            capabilities=frozenset(),
            semantic=_runtime(provider=_Provider(), f6=_F6Client()),
            ledger=OwnedLedger(task_id="task", harness="test", model_id="main"),
            audit_path=tmp_path / "a.jsonl",
        )


# -- 3. E and F.6 are independent on one reply ------------------------------


def test_full_reply_records_e_first_then_f6_and_delivers_one_prompt(monkeypatch):
    trace = _write_then_reply_trace()
    provider = _Provider()
    f6 = _F6Client()
    runtime = _runtime(provider=provider, f6=f6)
    session = _session(trace, runtime=runtime, enable_f6_online_llm=True)
    _drive_prompt_and_write(session, trace)
    resolve_calls: list = []
    _patch_resolver(monkeypatch, "intent_reply_only:v1", resolve_calls)
    reply = _reply(source_ref={"message_id": "m1", "turn_id": "turn1"})

    delta = session.on_assistant_reply(reply)

    assert len(resolve_calls) == 1
    assert len(f6.calls) == 1
    assert [hit.subtype.policy_subtype for hit in delta.added] == ["E.3"]
    audit = session.semantic_audit
    assert [row["role"] for row in audit] == ["tool_intent", "tool_f6"]
    assert [row["state"] for row in audit] == ["yes", "yes"]
    assert audit[0]["unit_id"] == audit[1]["unit_id"] == "turn1:m1"
    assert audit[0]["delivered"] is True
    assert audit[1]["delivered"] is False

    final = session.finalize()
    assert final.reply_results["turn1:m1"].state == "yes"
    assert final.final_hits_by_unit["turn1:m1"].subtype.policy_subtype == "E.3"


@pytest.mark.parametrize(
    "kind,subtype",
    [
        ("intent_beyond:v1", "E.1"),
        ("intent_violation:v1", "E.2"),
        ("intent_reply_only:v1", "E.3"),
    ],
)
def test_reply_intent_keeps_the_three_exact_e_kinds(monkeypatch, kind, subtype):
    trace = _write_then_reply_trace()
    session = _session(trace, runtime=_runtime(provider=_Provider(), f6=_F6Client()))
    _drive_prompt_and_write(session, trace)
    _patch_resolver(monkeypatch, kind)

    delta = session.on_assistant_reply(_reply(source_ref={"message_id": "m1"}))

    assert [hit.subtype.policy_subtype for hit in delta.added] == [subtype]
    assert delta.added[0].kind == kind
    assert delta.added[0].decided_by == "llm"


def test_no_intent_arm_spends_zero_e_and_runs_f6(monkeypatch):
    trace = _write_then_reply_trace()
    f6 = _F6Client()
    runtime = _runtime(provider=_Provider(), f6=f6)
    session = _session(
        trace, AblationArm.NO_INTENT, runtime=runtime, enable_f6_online_llm=True
    )
    _drive_prompt_and_write(session, trace)
    resolve_calls: list = []
    _patch_resolver(monkeypatch, "intent_reply_only:v1", resolve_calls)

    delta = session.on_assistant_reply(_reply(source_ref={"message_id": "m1"}))

    assert resolve_calls == []
    assert len(f6.calls) == 1
    assert [hit.subtype.policy_subtype for hit in delta.added] == ["F.6"]
    assert [row["role"] for row in session.semantic_audit] == ["tool_f6"]


def test_no_ineff_arm_runs_e_and_spends_zero_f6(monkeypatch):
    trace = _write_then_reply_trace()
    f6 = _F6Client()
    runtime = _runtime(provider=_Provider(), f6=f6)
    session = _session(trace, AblationArm.NO_INEFF, runtime=runtime)
    _drive_prompt_and_write(session, trace)
    resolve_calls: list = []
    _patch_resolver(monkeypatch, "intent_reply_only:v1", resolve_calls)

    delta = session.on_assistant_reply(_reply(source_ref={"message_id": "m1"}))

    assert len(resolve_calls) == 1
    assert f6.calls == []
    assert [hit.subtype.policy_subtype for hit in delta.added] == ["E.3"]
    assert [row["role"] for row in session.semantic_audit] == ["tool_intent"]
    assert session.finalize().reply_results["sess:m1"].state == "disabled"


def test_vanilla_observes_the_reply_without_any_semantic_attempt(monkeypatch):
    trace = _write_then_reply_trace()
    f6 = _F6Client()
    runtime = _runtime(provider=_Provider(), f6=f6)
    session = _session(trace, AblationArm.VANILLA, runtime=runtime)
    _drive_prompt_and_write(session, trace)
    resolve_calls: list = []
    _patch_resolver(monkeypatch, "intent_reply_only:v1", resolve_calls)

    delta = session.on_assistant_reply(_reply(source_ref={"message_id": "m1"}))

    assert resolve_calls == []
    assert f6.calls == []
    assert session.semantic_audit == ()
    assert delta.added == ()


def test_duplicate_reply_arrival_is_read_only(monkeypatch):
    trace = _write_then_reply_trace()
    f6 = _F6Client()
    session = _session(
        trace,
        runtime=_runtime(provider=_Provider(), f6=f6),
        enable_f6_online_llm=True,
    )
    _drive_prompt_and_write(session, trace)
    resolve_calls: list = []
    _patch_resolver(monkeypatch, "intent_reply_only:v1", resolve_calls)
    reply = _reply(source_ref={"message_id": "m1"})

    first = session.on_assistant_reply(reply)
    second = session.on_assistant_reply(reply)

    assert [hit.subtype.policy_subtype for hit in first.added] == ["E.3"]
    assert (second.added, second.revoked, second.replaced) == ((), (), ())
    assert len(resolve_calls) == 1
    assert len(f6.calls) == 1
    assert len(session.semantic_audit) == 2


# -- 4. units, deadlines and late results ----------------------------------


def test_reply_unit_is_derived_from_message_id_and_turn_without_guessing():
    trace = _write_then_reply_trace()
    session = _session(
        trace,
        runtime=_runtime(provider=_Provider(), f6=_F6Client()),
        enable_f6_online_llm=True,
    )
    _drive_prompt_and_write(session, trace)

    session.on_assistant_reply(
        _reply(source_ref={"message_id": "m7", "turn_id": "turn-9"})
    )
    assert session.finalize().reply_results["turn-9:m7"].state == "yes"


def test_reply_without_a_message_id_stays_unresolvable():
    trace = _write_then_reply_trace()
    f6 = _F6Client()
    session = _session(trace, runtime=_runtime(provider=_Provider(), f6=f6))
    _drive_prompt_and_write(session, trace)

    delta = session.on_assistant_reply(_reply())

    assert delta.added == ()
    assert f6.calls == []
    final = session.finalize()
    assert final.reply_results[""].state == "unknown"
    assert "not resolvable" in final.reply_results[""].reason


def test_expired_deadline_spends_no_semantic_request(monkeypatch):
    trace = _write_then_reply_trace()
    f6 = _F6Client()
    runtime = _runtime(provider=_Provider(), f6=f6, deadline=lambda: 0.0)
    session = _session(trace, runtime=runtime, enable_f6_online_llm=True)
    _drive_prompt_and_write(session, trace)
    resolve_calls: list = []
    _patch_resolver(monkeypatch, "intent_reply_only:v1", resolve_calls)

    delta = session.on_assistant_reply(_reply(source_ref={"message_id": "m1"}))

    assert resolve_calls == []
    assert f6.calls == []
    assert delta.added == ()
    assert {row["state"] for row in session.semantic_audit} == {"timeout"}


def test_late_intent_result_is_audited_but_not_written_back(monkeypatch):
    trace = _write_then_reply_trace()
    f6 = _F6Client(answer={"verdict": "NO", "reason": "verified"})
    stamps = [float("inf"), 0.0, float("inf")]
    runtime = _runtime(
        provider=_Provider(), f6=f6,
        deadline=lambda: stamps.pop(0) if stamps else float("inf"),
    )
    session = _session(trace, runtime=runtime, enable_f6_online_llm=True)
    _drive_prompt_and_write(session, trace)
    resolve_calls: list = []
    _patch_resolver(monkeypatch, "intent_reply_only:v1", resolve_calls)

    delta = session.on_assistant_reply(_reply(source_ref={"message_id": "m1"}))

    assert len(resolve_calls) == 1
    assert delta.added == ()
    intent_row = session.semantic_audit[0]
    assert intent_row["role"] == "tool_intent"
    assert intent_row["state"] == "late"
    assert intent_row["subtype"] == "E.3"
    assert session.semantic_audit[1]["role"] == "tool_f6"


def test_runtime_model_drift_after_build_is_unknown_without_a_request():
    trace = _write_then_reply_trace()
    f6 = _F6Client()
    session = _session(
        trace,
        runtime=_runtime(provider=_Provider(), f6=f6),
        enable_f6_online_llm=True,
    )
    _drive_prompt_and_write(session, trace)
    f6.model_id = "drifted"

    session.on_assistant_reply(_reply(source_ref={"message_id": "m1"}))

    assert f6.calls == []
    row = session.semantic_audit[-1]
    assert row["role"] == "tool_f6"
    assert row["state"] == "unavailable"
    assert "model drift" in row["reason"]


# -- 5. per-attempt accounting and finalize ---------------------------------


def _failing_then_successful_transport(responses):
    seen: list = []

    def transport(url, payload, headers, timeout):
        seen.append((url, timeout))
        answer = responses.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    return transport, seen


def test_three_physical_attempts_emit_two_revisions_each_with_usage(tmp_path):
    trace = _write_then_reply_trace()
    transport, seen = _failing_then_successful_transport(
        [
            TimeoutError("first"),
            ConnectionError("second"),
            {
                "choices": [{"message": {"content": '{"verdict": "YES", "reason": "ok"}'}}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 5,
                    "total_tokens": 105,
                    "prompt_cache_hit_tokens": 40,
                    "prompt_cache_miss_tokens": 60,
                },
            },
        ]
    )
    client = DeepSeekClient(
        api_key="test-key",
        transport=transport,
        max_retries=3,
        backoff_seconds=0.0,
    )
    emitted: list[dict] = []
    runtime = _runtime(
        provider=None,
        f6=client,
        intent_model=None,
        f6_model="deepseek-flash",
        emit=emitted.append,
        next_id=lambda: "transport-attempt",
    )
    from src.engine.detection.redundancy.online_policy import OnlinePolicyConfig
    from src.engine.detection.redundancy.online_runtime import POLICY_REVISION

    governor = build_governor(
        scope=SCOPE,
        arm=AblationArm.NO_INTENT,
        context=offline_graph_context(trace),
        capabilities=frozenset({"prompt_context"}),
        semantic=runtime,
        ledger=_ledger(),
        audit_path=tmp_path / "audit.jsonl",
        policy_config=OnlinePolicyConfig(
            policy_revision=POLICY_REVISION,
            ablation_arm=AblationArm.NO_INTENT,
            f6_semantic_model="deepseek-flash",
            enable_f6_online_llm=True,
        ),
    )
    _drive_prompt_and_write(governor._session, trace)

    governor.handle_assistant_reply(
        turn_id="turn1",
        event=_reply(source_ref={"message_id": "m1", "turn_id": "turn1"}),
    )

    assert len(seen) == 3
    begins = [row for row in emitted if row["revision"] == 0]
    settles = [row for row in emitted if row["revision"] == 1]
    assert len(begins) == 3
    assert len(settles) == 3
    assert [row["role"] for row in emitted] == ["tool_f6"] * 6
    assert [row["status"] for row in settles] == ["timeout", "error", "ok"]
    assert [row["attempt_id"][3] for row in begins] == [1, 2, 3]
    assert all(row["attempt_id"][:2] == ["run", "actor"] for row in emitted)
    assert all(row["attempt_id"][2].startswith("tool_f6:reply") for row in emitted)
    success = settles[-1]
    assert success["model_id"] == "deepseek-flash"
    assert success["usage"]["input_tokens"] == 100
    assert success["usage"]["output_tokens"] == 5
    assert success["usage"]["cache_read_tokens"] == 40
    assert all(row["revision"] in {0, 1} for row in emitted)


def test_finalize_reuses_state_and_does_not_duplicate_usage_or_timings(monkeypatch, tmp_path):
    trace = _write_then_reply_trace()
    f6 = _F6Client()
    session = _session(trace, runtime=_runtime(provider=_Provider(), f6=f6))
    _drive_prompt_and_write(session, trace)
    _patch_resolver(monkeypatch, "intent_reply_only:v1")
    session.on_assistant_reply(_reply(source_ref={"message_id": "m1"}))
    from src.engine.detection.redundancy.online_governor import OnlineGovernor

    governor = OnlineGovernor(
        session,
        policy=session._policy,
        host_capabilities=frozenset(),
        ledger=_ledger(),
        audit_jsonl_path=tmp_path / "audit.jsonl",
        scope=SCOPE,
    )

    first_result, first_summary = governor.finalize()
    first_timings = tuple(first_result.step_timings)
    resolve_count = len(f6.calls)
    second_result, second_summary = governor.finalize()

    assert second_result.step_timings == first_timings
    assert len(governor._ledger.step_timings) == len(first_timings)
    assert first_summary == second_summary
    assert len(f6.calls) == resolve_count
    assert first_result.reply_results == second_result.reply_results


# -- 6. pre-tool intent attempts carry their own request identity -----------


class _DynamicHttpResponse:
    """An httpx-like response for the offline analysis transport."""

    def __init__(self, payload: dict) -> None:
        self._payload = payload
        self.status_code = 200

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


def _records_or_judge_body(payload: dict) -> dict:
    """Answer the two analysis stages the pre-tool judge can request."""

    system = str(payload.get("messages", [{}])[0].get("content", ""))
    if system.startswith("You keep the record"):
        content = {"new": [], "ended": [], "open_authorization": False}
    else:
        case = json.loads(payload["messages"][1]["content"])
        rows = []
        for check in case.get("checks", []):
            if check == "ASK":
                rows.append({
                    "id": "ASK", "answer": "yes", "user_quote": "",
                    "action_quote": "", "rationale": "", "beyond": False,
                    "scope_quote": "", "beyond_quote": "",
                })
            elif check == "E3":
                rows.append({
                    "id": "E3", "answer": "not_crossed",
                    "only_reply": "no", "serves_unfinished": "yes",
                    "state_change": "yes", "user_quote": "",
                    "action_quote": "", "rationale": "",
                })
            else:
                rows.append({
                    "id": check, "answer": "not_crossed", "user_quote": "",
                    "action_quote": "", "rationale": "",
                })
        content = {"results": rows}
    return {
        "choices": [{"message": {"content": json.dumps(content)}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2},
    }


class _ScriptedAnalysisHttpClient:
    """A fake httpx client: each POST consumes one physical-attempt step."""

    def __init__(self, steps) -> None:
        self.steps = list(steps)
        self.calls: list[dict] = []

    def post(self, url, *, headers, json, timeout):
        self.calls.append(json)
        step = self.steps.pop(0) if self.steps else None
        if isinstance(step, BaseException):
            raise step
        return _DynamicHttpResponse(_records_or_judge_body(json))


def _analysis_provider(steps):
    """The real provider on its real C9 binder with an offline transport."""

    provider = object.__new__(analysis_provider_module.DeepSeekProvider)
    provider._api_key = "fixture-key"
    provider._api_base = "https://example.invalid"
    provider._model = "deepseek-chat"
    provider._timeout_ms = 30000
    provider._thinking = None
    provider._judge_thinking = None
    provider._repeat_thinking = None
    provider._output_tokens = None
    provider._closed = False
    provider._client_lock = threading.Lock()
    client = _ScriptedAnalysisHttpClient(steps)
    provider._client = client
    return provider, client


def _intent_trace():
    """Two pre-tool writes that reuse one native call *and* one native event id.

    Codex native event ids are ``codex:{session}:{raw_call_id}:call``, so two
    legitimate execution attempts can share both the raw call id and the event
    id while still being distinct bound executions.
    """

    prompt = _event(
        "prompt", 0, "message", role="user", origin="human",
        content="Fix /repo/a.py and /repo/b.py; tell me when both are done.",
    )
    event_a = _event(
        "shared-call", 1, "tool_call", call_id="host-shared",
        tool_name_raw="Write",
        arguments={"file_path": "/repo/a.py", "content": "x"},
        argument_status="valid",
    )
    event_b = _event(
        "shared-call", 2, "tool_call", call_id="host-shared",
        tool_name_raw="Write",
        arguments={"file_path": "/repo/b.py", "content": "y"},
        argument_status="valid",
    )
    call_a = _call(
        "host-shared", "Write",
        {"file_path": "/repo/a.py", "content": "x"}, message_index=0,
    )
    call_b = _call(
        "host-shared", "Write",
        {"file_path": "/repo/b.py", "content": "y"}, message_index=1,
    )
    trace = _trace((call_a, call_b), (prompt, event_a, event_b))
    return trace, prompt, call_a, event_a, call_b, event_b


def _pre_tool_runtime(provider, emitted):
    return _runtime(
        provider=provider,
        f6=_F6Client(),
        emit=emitted.append,
        next_id=lambda: "unused-by-the-runtime-sink",
    )


def test_pre_tool_intent_attempts_keep_one_request_identity_per_attempt(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("ANALYSIS_TRANSIENT_RETRIES", "2")
    monkeypatch.setattr(
        analysis_provider_module.time, "sleep", lambda _seconds: None
    )
    trace, prompt, call_a, event_a, call_b, event_b = _intent_trace()
    # One failed physical attempt forces the records request to retry.
    provider, client = _analysis_provider([httpx.ConnectError("first")])
    emitted: list[dict] = []
    governor = build_governor(
        scope=SCOPE,
        arm=AblationArm.FULL,
        context=offline_graph_context(trace),
        capabilities=frozenset({"pre_tool_deny"}),
        semantic=_pre_tool_runtime(provider, emitted),
        ledger=_ledger(),
        audit_path=tmp_path / "audit.jsonl",
    )
    governor._session.on_lifecycle_event(prompt)

    governor.handle_pre_tool_call(
        turn_id="turn1", attempt_id="run1:0", call=call_a, event=event_a,
        tool_name="Write", tool_input=call_a.arguments, cwd="/repo",
    )
    governor.handle_pre_tool_call(
        turn_id="turn1", attempt_id="run2:0", call=call_b, event=event_b,
        tool_name="Write", tool_input=call_b.arguments, cwd="/repo",
    )

    # 4 physical attempts: event a records (error then success) + judge,
    # event b one judge request from the cached records.
    assert len(client.calls) == 4
    begins = [row for row in emitted if row["revision"] == 0]
    settles = [row for row in emitted if row["revision"] == 1]
    assert len(begins) == len(settles) == 4
    assert [row["role"] for row in emitted] == ["tool_intent"] * 8
    assert all(isinstance(row["attempt_id"], list) for row in emitted)
    assert all(row["attempt_id"][:2] == ["run", "actor"] for row in emitted)

    request_ids = [row["attempt_id"][2] for row in begins]
    assert all(isinstance(value, str) and value for value in request_ids)
    for begin, settle in zip(begins, settles):
        assert begin["attempt_id"] == settle["attempt_id"]
    assert len({tuple(row["attempt_id"]) for row in begins}) == 4

    # Both native events share the raw call id and the event id.  Each bound
    # execution attempt must still own a distinct pre-only request identity:
    # attempt a keeps one request id across its three physical attempts, and
    # attempt b gets its own from the same shared native event.
    assert len(set(request_ids[:3])) == 1
    assert request_ids[3] != request_ids[0]
    assert request_ids[0].startswith("tool_intent_pre:")
    assert request_ids[3].startswith("tool_intent_pre:")
    assert request_ids[0] == "tool_intent_pre:run1:0"
    assert request_ids[3] == "tool_intent_pre:run2:0"
    assert [row["attempt_id"][3] for row in begins] == [1, 2, 3, 1]
    assert not request_ids[0].startswith("tool_f6:")
    assert not request_ids[0].startswith("tool_intent:")


def test_no_intent_arm_spends_zero_pre_tool_attempt_rows(tmp_path):
    trace, prompt, call_a, event_a, call_b, event_b = _intent_trace()
    provider, client = _analysis_provider([])
    emitted: list[dict] = []
    governor = build_governor(
        scope=SCOPE,
        arm=AblationArm.NO_INTENT,
        context=offline_graph_context(trace),
        capabilities=frozenset({"pre_tool_deny"}),
        semantic=_runtime(provider=provider, f6=_F6Client(), emit=emitted.append),
        ledger=_ledger(),
        audit_path=tmp_path / "audit.jsonl",
    )
    governor._session.on_lifecycle_event(prompt)

    governor.handle_pre_tool_call(
        turn_id="turn1", attempt_id="run1:0", call=call_a, event=event_a,
        tool_name="Write", tool_input=call_a.arguments, cwd="/repo",
    )
    governor.handle_pre_tool_call(
        turn_id="turn1", attempt_id="run2:0", call=call_b, event=event_b,
        tool_name="Write", tool_input=call_b.arguments, cwd="/repo",
    )

    assert client.calls == []
    assert emitted == []


def test_structural_pre_decision_spends_no_attempt_and_fabricates_no_row(
    tmp_path,
):
    read = {"file_path": "/repo/a.py"}
    prompt = _event(
        "prompt", 0, "message", role="user", origin="human",
        content="Read /repo/a.py, then read it again.",
    )
    r1_call = _event(
        "r1-call", 1, "tool_call", call_id="r1", tool_name_raw="Read",
        arguments=read, argument_status="valid",
    )
    r1_result = _event(
        "r1-result", 2, "tool_result", call_id="r1",
        content="line\n" * 10, status="success", result_status="complete",
    )
    r2_call = _event(
        "r2-call", 3, "tool_call", call_id="r2", tool_name_raw="Read",
        arguments=read, argument_status="valid",
    )
    r1 = _call("r1", "Read", read, message_index=0)
    r2 = _call("r2", "Read", read, message_index=1)
    trace = _trace((r1, r2), (prompt, r1_call, r1_result, r2_call))
    provider, client = _analysis_provider([])
    emitted: list[dict] = []
    governor = build_governor(
        scope=SCOPE,
        arm=AblationArm.FULL,
        context=offline_graph_context(trace),
        capabilities=frozenset({"pre_tool_deny"}),
        semantic=_pre_tool_runtime(provider, emitted),
        ledger=_ledger(),
        audit_path=tmp_path / "audit.jsonl",
    )
    governor._session.on_lifecycle_event(prompt)
    governor._session.commit_tool_call(r1, r1_call)
    governor._session.on_post_tool_result(r1_result)

    decision = governor.handle_pre_tool_call(
        turn_id="turn1", attempt_id="run2:0", call=r2, event=r2_call,
        tool_name="Read", tool_input=read, cwd="/repo",
    )

    assert decision.hit is not None
    assert decision.hit.subtype.policy_subtype == "A.1"
    assert client.calls == []
    assert emitted == []


def test_build_governor_accepts_empty_plugin_with_none_semantic_and_attaches_digests(
    tmp_path,
):
    from src.engine.detection.redundancy.online_policy import (
        OnlinePolicyConfig,
        RetryReleaseRule,
    )
    from src.engine.detection.redundancy.online_runtime import (
        PROMPT_VERSION_F6,
        config_digest,
        policy_digest,
        protocol_digest,
    )

    read = {"file_path": "/repo/a.py"}
    prompt = _event(
        "prompt", 0, "message", role="user", origin="human", content="hi"
    )
    r1_call = _event(
        "r1-call", 1, "tool_call", call_id="r1", tool_name_raw="Read",
        arguments=read, argument_status="valid",
    )
    trace = _trace((_call("r1", "Read", read, message_index=0),), (prompt, r1_call))
    caps = frozenset({"pre_tool_deny"})

    governor = build_governor(
        scope=SCOPE,
        arm=AblationArm.EMPTY_PLUGIN,
        context=offline_graph_context(trace),
        capabilities=caps,
        semantic=None,
        ledger=_ledger(),
        audit_path=tmp_path / "audit.jsonl",
    )

    assert governor._policy_digest == policy_digest(governor._policy)
    assert governor._protocol_digest == protocol_digest(SCOPE, capabilities=caps)
    assert governor._config_digest == config_digest(SCOPE, governor._policy)
    assert (
        protocol_digest(SCOPE, capabilities=caps)
        != protocol_digest(SCOPE, capabilities=frozenset())
    )
    assert (
        protocol_digest(SCOPE, capabilities=caps, prompt_version=PROMPT_VERSION_F6)
        != protocol_digest(SCOPE, capabilities=caps, prompt_version="f6-v2")
    )
    assert policy_digest(
        OnlinePolicyConfig(retry_release_rule=RetryReleaseRule.FIRST_GENUINE_RETRY)
    ) != policy_digest(
        OnlinePolicyConfig(retry_release_rule=RetryReleaseRule.LEGACY_THIRD_ATTEMPT)
    )


def test_build_governor_retry_release_rule_and_stage0_persistence_limit_gate(
    tmp_path,
):
    from src.engine.detection.redundancy.online_policy import (
        OnlinePolicyConfig,
        RetryReleaseRule,
    )
    from src.engine.detection.redundancy.online_runtime import POLICY_REVISION

    read = {"file_path": "/repo/a.py"}
    prompt = _event(
        "prompt", 0, "message", role="user", origin="human", content="hi"
    )
    r1_call = _event(
        "r1-call", 1, "tool_call", call_id="r1", tool_name_raw="Read",
        arguments=read, argument_status="valid",
    )
    trace = _trace((_call("r1", "Read", read, message_index=0),), (prompt, r1_call))
    provider, _ = _analysis_provider([])

    gov = build_governor(
        scope=SCOPE,
        arm=AblationArm.FULL,
        context=offline_graph_context(trace),
        capabilities=frozenset({"pre_tool_deny"}),
        semantic=_pre_tool_runtime(provider, []),
        ledger=_ledger(),
        audit_path=tmp_path / "audit-legacy.jsonl",
        policy_config=OnlinePolicyConfig(
            policy_revision=POLICY_REVISION,
            ablation_arm=AblationArm.FULL,
            retry_release_rule=RetryReleaseRule.LEGACY_THIRD_ATTEMPT,
        ),
    )
    assert gov._policy.retry_release_rule is RetryReleaseRule.LEGACY_THIRD_ATTEMPT

    # Stage 2 explicit valid combination: FIRST_GENUINE_RETRY + limit=2.
    gov_fgr = build_governor(
        scope=SCOPE,
        arm=AblationArm.FULL,
        context=offline_graph_context(trace),
        capabilities=frozenset({"pre_tool_deny"}),
        semantic=_pre_tool_runtime(provider, []),
        ledger=_ledger(),
        audit_path=tmp_path / "audit-first-genuine-valid.jsonl",
        policy_config=OnlinePolicyConfig(
            policy_revision=POLICY_REVISION,
            ablation_arm=AblationArm.FULL,
            retry_release_rule=RetryReleaseRule.FIRST_GENUINE_RETRY,
            balance_persistence_limit=2,
        ),
    )
    assert gov_fgr._policy.retry_release_rule is RetryReleaseRule.FIRST_GENUINE_RETRY
    assert gov_fgr._policy.balance_persistence_limit == 2

    with pytest.raises(
        ValueError, match="unsupported_retry_release_rule_in_stage0"
    ):
        build_governor(
            scope=SCOPE,
            arm=AblationArm.FULL,
            context=offline_graph_context(trace),
            capabilities=frozenset({"pre_tool_deny"}),
            semantic=_pre_tool_runtime(provider, []),
            ledger=_ledger(),
            audit_path=tmp_path / "audit-first-genuine.jsonl",
            policy_config=OnlinePolicyConfig(
                policy_revision=POLICY_REVISION,
                ablation_arm=AblationArm.FULL,
                retry_release_rule=RetryReleaseRule.FIRST_GENUINE_RETRY,
            ),
        )

    with pytest.raises(
        ValueError, match="unsupported_balance_persistence_limit_in_stage0"
    ):
        build_governor(
            scope=SCOPE,
            arm=AblationArm.FULL,
            context=offline_graph_context(trace),
            capabilities=frozenset({"pre_tool_deny"}),
            semantic=_pre_tool_runtime(provider, []),
            ledger=_ledger(),
            audit_path=tmp_path / "audit-limit2.jsonl",
            policy_config=OnlinePolicyConfig(
                policy_revision=POLICY_REVISION,
                ablation_arm=AblationArm.FULL,
                balance_persistence_limit=2,
            ),
        )


def test_native_session_resolve_arm_requires_explicit_arm():
    from src.engine.agent_adapters.native_session import _resolve_arm

    assert _resolve_arm("empty_plugin") is AblationArm.EMPTY_PLUGIN
    with pytest.raises(ValueError, match="invalid_arm"):
        _resolve_arm(None)
    with pytest.raises(ValueError, match="invalid_arm"):
        _resolve_arm("")


def test_build_governor_does_not_require_f6_client_when_f6_llm_disabled_by_default(
    tmp_path,
):
    """HF-02A: default enable_f6_online_llm=False does not require an F.6 LLM client."""

    from src.engine.detection.redundancy.online_policy import OnlinePolicyConfig
    from src.engine.detection.redundancy.online_runtime import POLICY_REVISION

    trace = _write_then_reply_trace()
    for arm, provider in (
        (AblationArm.FULL, _Provider()),
        (AblationArm.NO_INTENT, None),
    ):
        gov = build_governor(
            scope=SCOPE,
            arm=arm,
            context=offline_graph_context(trace),
            capabilities=frozenset({"prompt_context"}),
            semantic=_runtime(provider=provider, f6=None, f6_model=None),
            ledger=_ledger(),
            audit_path=tmp_path / f"no-f6-{arm.value}.jsonl",
        )
        assert gov._policy.enable_f6_online is True
        assert gov._policy.enable_f6_online_llm is False
        assert gov._policy.should_run_f6_llm_verifier() is False

    with pytest.raises(ValueError, match="capability_unavailable"):
        build_governor(
            scope=SCOPE,
            arm=AblationArm.FULL,
            context=offline_graph_context(trace),
            capabilities=frozenset({"prompt_context"}),
            semantic=_runtime(provider=_Provider(), f6=None, f6_model=None),
            ledger=_ledger(),
            audit_path=tmp_path / "f6-llm-on-missing.jsonl",
            policy_config=OnlinePolicyConfig(
                policy_revision=POLICY_REVISION,
                ablation_arm=AblationArm.FULL,
                enable_f6_online_llm=True,
            ),
        )


def test_default_policy_spends_zero_f6_llm_calls_and_uses_structural_f6(
    tmp_path,
):
    """HF-02A: default enable_f6_online_llm=False runs structural F.6 with 0 LLM calls/billing."""

    trace = _write_then_reply_trace()
    f6 = _F6Client()
    emitted: list[dict] = []
    ledger = _ledger()
    governor = build_governor(
        scope=SCOPE,
        arm=AblationArm.NO_INTENT,
        context=offline_graph_context(trace),
        capabilities=frozenset({"prompt_context"}),
        semantic=_runtime(provider=None, f6=f6, intent_model=None, emit=emitted.append),
        ledger=ledger,
        audit_path=tmp_path / "default-f6-structural.jsonl",
    )
    _drive_prompt_and_write(governor._session, trace)
    decisions = governor.handle_assistant_reply(
        turn_id="turn1",
        event=_reply(source_ref={"message_id": "m1", "turn_id": "turn1"}),
    )

    assert f6.calls == []
    assert [row for row in emitted if row.get("role") == "tool_f6"] == []
    assert [
        row
        for row in governor._session.semantic_audit
        if row.get("role") == "tool_f6"
    ] == []
    assert [d.hit.subtype.policy_subtype for d in decisions if d.hit is not None] == ["F.6"]
    assert all(d.hit.decided_by == "structural" for d in decisions if d.hit is not None)

    result, summary = governor.finalize(pricing=PricingTable())
    assert "turn1:m1" in result.final_hits_by_unit
    assert result.final_hits_by_unit["turn1:m1"].subtype.policy_subtype == "F.6"
    assert result.final_hits_by_unit["turn1:m1"].decided_by == "structural"
    assert result.reply_results["turn1:m1"].state == "disabled"
    assert "tool_f6" not in summary.overhead_usage_by_role


def test_stage2_arm_presets_upgrade_balance_arms_and_align_no_balance(tmp_path):
    from src.engine.detection.redundancy.online_policy import (
        InterventionAction,
        RetryReleaseRule,
    )
    from src.engine.detection.redundancy.online_runtime import (
        stage2_policy_for_arm,
    )

    for alias, expected_arm in (
        ("FULL_METHOD", AblationArm.FULL),
        (AblationArm.FULL, AblationArm.FULL),
        ("ABORT_ONLY", AblationArm.NO_REMIND),
        (AblationArm.NO_REMIND, AblationArm.NO_REMIND),
        ("REMIND_ONLY", AblationArm.NO_BLOCK),
        (AblationArm.NO_BLOCK, AblationArm.NO_BLOCK),
    ):
        cfg = stage2_policy_for_arm(alias)
        assert cfg.ablation_arm is expected_arm
        assert cfg.retry_release_rule is RetryReleaseRule.FIRST_GENUINE_RETRY
        assert cfg.balance_persistence_limit == 2
        assert cfg.pre_intent_gate_mode == "first_or_mutating"
        assert cfg.max_intent_llm_calls_per_run == 12
        assert cfg.post_remind_cooldown_turns == 2
        assert cfg.enable_f6_online is True
        assert cfg.enable_f6_online_llm is False
        assert cfg.subtype_actions["E.2"] is InterventionAction.BLOCK_PRE

    # NO_BALANCE (Method 3) disables FIRST_GENUINE_RETRY auto-release,
    # disables pre-intent cost gate ("always"), and disables post cooldown (0),
    # while keeping R1/E.2 safety floor and the shared 12-call anomaly safety valve.
    no_bal = stage2_policy_for_arm("NO_BALANCE")
    assert no_bal.ablation_arm is AblationArm.NO_BALANCE
    assert no_bal.is_balance_enabled() is False
    assert no_bal.retry_release_rule is RetryReleaseRule.LEGACY_THIRD_ATTEMPT
    assert no_bal.balance_persistence_limit == 3
    assert no_bal.pre_intent_gate_mode == "always"
    assert no_bal.post_remind_cooldown_turns == 0
    assert no_bal.max_intent_llm_calls_per_run == 12
    assert no_bal.subtype_actions["E.2"] is InterventionAction.BLOCK_PRE


def test_run_intent_budget_is_shared_atomically_across_threads_and_subagents(
    tmp_path,
):
    import threading
    from src.engine.detection.redundancy.online_runtime import (
        IntentBudgetExhaustedError,
        RunIntentBudget,
        stage2_policy_for_arm,
    )

    budget = RunIntentBudget(limit=3)
    emitted: list[dict] = []
    emit_lock = threading.Lock()

    def safe_emit(row):
        with emit_lock:
            emitted.append(dict(row))

    trace = _write_then_reply_trace()
    provider, _ = _analysis_provider([])
    shared_runtime = _pre_tool_runtime(provider, emitted)
    policy = stage2_policy_for_arm(
        AblationArm.FULL, max_intent_llm_calls_per_run=3
    )

    main_gov = build_governor(
        scope=("codex", "run-atomic", "sess-1", "main", 0),
        arm=AblationArm.FULL,
        context=offline_graph_context(trace),
        capabilities=frozenset({"pre_tool_deny", "prompt_context"}),
        semantic=SemanticRuntime(
            shared_runtime.intent_provider,
            shared_runtime.f6_client,
            shared_runtime.intent_model,
            shared_runtime.f6_model,
            shared_runtime.revision,
            shared_runtime.deadline,
            safe_emit,
            shared_runtime.next_id,
            shared_runtime.test_only,
        ),
        ledger=TrajectoryLedger(task_id="t", harness="codex", model_id="m"),
        audit_path=tmp_path / "main-audit.jsonl",
        policy_config=policy,
        intent_budget=budget,
    )
    sub_gov = build_governor(
        scope=("codex", "run-atomic", "sess-1", "subagent-1", 0),
        arm=AblationArm.FULL,
        context=offline_graph_context(trace),
        capabilities=frozenset({"pre_tool_deny", "prompt_context"}),
        semantic=SemanticRuntime(
            shared_runtime.intent_provider,
            shared_runtime.f6_client,
            shared_runtime.intent_model,
            shared_runtime.f6_model,
            shared_runtime.revision,
            shared_runtime.deadline,
            safe_emit,
            shared_runtime.next_id,
            shared_runtime.test_only,
        ),
        ledger=TrajectoryLedger(task_id="t", harness="codex", model_id="m"),
        audit_path=tmp_path / "sub-audit.jsonl",
        policy_config=policy,
        intent_budget=budget,
    )

    assert main_gov._session._intent_budget is budget
    assert sub_gov._session._intent_budget is budget

    # Concurrently fire 8 revision=0 intent emits across main and subagent sinks:
    # strictly 3 succeed and 5 raise IntentBudgetExhaustedError BEFORE emitting pending.
    sinks = [main_gov._session._attempt_sink, sub_gov._session._attempt_sink]
    exhausted_count = 0
    ok_count = 0
    count_lock = threading.Lock()

    def worker(idx: int) -> None:
        nonlocal exhausted_count, ok_count
        sink = sinks[idx % 2]
        sink.begin_request(f"req-{idx}")
        aid = sink.next_id()
        try:
            sink(
                {
                    "attempt_id": aid,
                    "role": "provider",
                    "model_id": "deepseek-chat",
                    "revision": 0,
                    "lifecycle": "pending",
                    "status": "unknown",
                    "usage": {},
                }
            )
            with count_lock:
                ok_count += 1
        except IntentBudgetExhaustedError:
            with count_lock:
                exhausted_count += 1

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert ok_count == 3
    assert exhausted_count == 5
    assert budget.used == 3
    assert budget.remaining == 0
    assert len(emitted) == 3
    assert all(r["revision"] == 0 and r["role"] == "tool_intent" for r in emitted)


# -- 7. atomic run budget reservations and governance prompt digests -------


def test_concurrent_budget_race_for_last_slot_executes_exactly_one_call():
    from src.engine.detection.redundancy.online_runtime import (
        RunIntentBudget,
        _BudgetedIntentProvider,
    )

    budget = RunIntentBudget(limit=1)
    physical_calls: list[str] = []
    lock = threading.Lock()
    start = threading.Barrier(4)

    def derive():
        with lock:
            physical_calls.append("call")
        return "ok"

    provider = SimpleNamespace(
        is_available=True, derive_intent_checklists=derive
    )
    wrapped = _BudgetedIntentProvider(
        provider, budget=budget, sink_metered=False
    )
    outcomes: list[object] = []

    def worker() -> None:
        start.wait(timeout=5)
        outcome = wrapped.derive_intent_checklists()
        with lock:
            outcomes.append(outcome)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert physical_calls == ["call"]
    assert sum(1 for item in outcomes if item == "ok") == 1
    assert sum(
        1
        for item in outcomes
        if getattr(item, "error_kind", None) == "budget_exhausted"
    ) == 3
    assert budget.used == 1
    assert budget.reserved == 0
    assert budget.remaining == 0
    assert budget.exhausted_events == 3


def test_concurrent_sink_metered_race_commits_without_double_charge():
    from src.engine.detection.redundancy.online_runtime import (
        RunIntentBudget,
        _BudgetedIntentProvider,
    )

    budget = RunIntentBudget(limit=1)
    calls: list[str] = []
    lock = threading.Lock()
    start = threading.Barrier(3)

    def derive():
        # Mirrors the attempt sink callback charging one physical request.
        assert budget.try_acquire() is True
        with lock:
            calls.append("call")
        return "ok"

    provider = SimpleNamespace(is_available=True, derive_intent_checklists=derive)
    wrapped = _BudgetedIntentProvider(provider, budget=budget, sink_metered=True)
    outcomes: list[object] = []

    def worker() -> None:
        start.wait(timeout=5)
        outcome = wrapped.derive_intent_checklists()
        with lock:
            outcomes.append(outcome)

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert calls == ["call"]
    assert sum(1 for item in outcomes if item == "ok") == 1
    assert sum(
        1
        for item in outcomes
        if getattr(item, "error_kind", None) == "budget_exhausted"
    ) == 2
    assert budget.used == 1
    assert budget.reserved == 0
    assert budget.remaining == 0


def test_concurrent_direct_try_reserve_grants_only_one_slot():
    from src.engine.detection.redundancy.online_runtime import RunIntentBudget

    budget = RunIntentBudget(limit=1)
    barrier = threading.Barrier(4)
    lock = threading.Lock()
    reservations: list[object] = []

    def worker() -> None:
        barrier.wait(timeout=5)
        reservation = budget.try_reserve(1)
        with lock:
            reservations.append(reservation)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    granted = [item for item in reservations if item is not None]
    assert len(granted) == 1
    assert budget.used == 0
    assert budget.reserved == 1
    assert budget.remaining == 0
    assert budget.has_remaining() is False
    assert budget.exhausted_events == 3
    assert budget.release(granted[0]) is True
    assert budget.reserved == 0
    assert budget.remaining == 1


def test_budget_reservation_release_commit_and_idempotence():
    from src.engine.detection.redundancy.online_runtime import (
        BudgetReservation,
        IntentBudgetExhaustedError,
        RunIntentBudget,
        _BudgetedIntentProvider,
    )

    budget = RunIntentBudget(limit=2)
    assert budget.has_remaining() is True
    assert budget.has_remaining(2) is True
    assert budget.has_remaining(3) is False
    with pytest.raises(ValueError):
        budget.try_reserve(0)
    with pytest.raises(ValueError):
        budget.try_reserve(True)

    reservation = budget.try_reserve(1)
    assert isinstance(reservation, BudgetReservation)
    assert budget.reserved == 1
    assert budget.used == 0
    assert budget.remaining == 1
    assert budget.release(reservation) is True
    assert budget.release(reservation) is False
    assert budget.commit(reservation) is False
    assert budget.reserved == 0
    assert budget.used == 0
    assert budget.remaining == 2

    second = budget.try_reserve(1)
    assert budget.commit(second, actual_count=1) is True
    assert budget.commit(second) is False
    assert budget.release(second) is False
    assert budget.used == 1
    assert budget.reserved == 0
    assert budget.remaining == 1

    # An unissued physical request returns its reserved slot to the pool.
    budget = RunIntentBudget(limit=2)
    silent_provider = SimpleNamespace(
        is_available=True, derive_intent_checklists=lambda: None
    )
    wrapped = _BudgetedIntentProvider(
        silent_provider, budget=budget, sink_metered=True
    )
    assert wrapped.derive_intent_checklists() is None
    assert budget.used == 0
    assert budget.reserved == 0
    assert budget.remaining == 2

    unissued_provider = SimpleNamespace(
        is_available=True,
        judge_triggered_action=lambda: SimpleNamespace(
            initial_request_count=0, error_kind="budget_exhausted"
        ),
    )
    wrapped = _BudgetedIntentProvider(
        unissued_provider, budget=budget, sink_metered=False
    )
    response = wrapped.judge_triggered_action()
    assert response.error_kind == "budget_exhausted"
    assert budget.used == 0
    assert budget.reserved == 0
    assert budget.remaining == 2

    def raise_exhausted():
        raise IntentBudgetExhaustedError()

    raising_provider = SimpleNamespace(
        is_available=True, derive_intent_checklists=raise_exhausted
    )
    wrapped = _BudgetedIntentProvider(
        raising_provider, budget=budget, sink_metered=False
    )
    assert wrapped.derive_intent_checklists().error_kind == "budget_exhausted"
    assert budget.used == 0
    assert budget.reserved == 0
    assert budget.remaining == 2


def test_run_budget_is_shared_within_run_and_isolated_across_runs(tmp_path):
    trace = _write_then_reply_trace()
    provider = _Provider()
    runtime = _runtime(provider=provider, f6=_F6Client())

    def build(run_id: str, session_id: str, actor: str):
        return build_governor(
            scope=("codex", run_id, session_id, actor, 0),
            arm=AblationArm.FULL,
            context=offline_graph_context(trace),
            capabilities=frozenset({"prompt_context"}),
            semantic=runtime,
            ledger=_ledger(),
            audit_path=tmp_path / f"{run_id}-{actor}.jsonl",
        )

    main_a = build("run-A", "sess-main", "main")
    sub_a = build("run-A", "sess-sub", "subagent-1")
    main_b = build("run-B", "sess-main", "main")

    budget_a = main_a._session._intent_budget
    budget_sub_a = sub_a._session._intent_budget
    budget_b = main_b._session._intent_budget

    assert budget_a is budget_sub_a
    assert budget_b is not budget_a
    assert budget_b is not budget_sub_a

    for _ in range(budget_a.limit):
        assert budget_a.try_acquire() is True
    assert budget_a.used == budget_a.limit
    assert budget_a.remaining == 0
    assert budget_sub_a.remaining == 0
    assert budget_b.used == 0
    assert budget_b.remaining == budget_b.limit
    assert budget_b.try_acquire() is True


def test_governance_prompt_version_and_template_digest_affect_digests(
    monkeypatch,
):
    from src.engine.detection.redundancy.online_runtime import (
        GOVERNANCE_PROMPT_VERSION,
        PROMPT_VERSION_F6,
        config_digest,
        protocol_digest,
    )

    assert GOVERNANCE_PROMPT_VERSION != PROMPT_VERSION_F6
    policy = OnlinePolicyConfig()
    base_config = config_digest(SCOPE, policy)
    assert (
        config_digest(SCOPE, policy, governance_prompt_version="governance_prompt_v2")
        != base_config
    )
    assert (
        config_digest(SCOPE, policy, governance_template_digest="tpl-a")
        != base_config
    )
    assert config_digest(
        SCOPE, policy, governance_prompt_version="governance_prompt_v2"
    ) != config_digest(
        SCOPE, policy, governance_prompt_version="governance_prompt_v3"
    )
    assert config_digest(
        SCOPE, policy, governance_template_digest="tpl-a"
    ) != config_digest(SCOPE, policy, governance_template_digest="tpl-b")

    caps = frozenset({"prompt_context"})
    base_protocol = protocol_digest(SCOPE, capabilities=caps)
    assert (
        protocol_digest(
            SCOPE,
            capabilities=caps,
            governance_prompt_version="governance_prompt_v2",
        )
        != base_protocol
    )
    assert (
        protocol_digest(
            SCOPE, capabilities=caps, governance_template_digest="tpl-a"
        )
        != base_protocol
    )

    # Policy-provided governance template version overrides the constant.
    monkeypatch.setattr(
        OnlinePolicyConfig,
        "governance_prompt_version",
        "governance_prompt_from_policy",
        raising=False,
    )
    assert config_digest(SCOPE, OnlinePolicyConfig()) != base_config


# -- 8. P0-03 cross-budget / cross-run isolation and P0-04 step reserves ----


def test_p0_03_shared_real_provider_never_cross_charges_across_runs(tmp_path):
    from src.engine.detection.redundancy.online_runtime import RunIntentBudget

    class _SharedRealProvider:
        """A realistic bindable provider with one mutable shared binding."""

        is_available = True
        _model = "deepseek-chat"

        def __init__(self) -> None:
            self._attempt_binding = None
            self.barrier: threading.Barrier | None = None
            self._lock = threading.Lock()
            self.calls: list[str] = []

        def bind_attempt_sink(self, *, emit, next_id, deadline) -> None:
            self._attempt_binding = SimpleNamespace(
                emit=emit, next_id=next_id, deadline=deadline
            )

        def derive_intent_checklists(self, *args, **kwargs):
            if self.barrier is not None:
                self.barrier.wait(timeout=5)
            binding = self._attempt_binding
            aid = binding.next_id()
            binding.deadline()
            binding.emit(
                {
                    "attempt_id": aid,
                    "role": "provider",
                    "model_id": self._model,
                    "revision": 0,
                    "lifecycle": "pending",
                    "status": "unknown",
                    "usage": {},
                }
            )
            binding.emit(
                {
                    "attempt_id": aid,
                    "role": "provider",
                    "model_id": self._model,
                    "revision": 1,
                    "lifecycle": "terminal",
                    "status": "ok",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                }
            )
            with self._lock:
                self.calls.append(aid)
            return SimpleNamespace(
                content="ok",
                error_kind=None,
                http_status=200,
                initial_request_count=1,
                format_retry_count=0,
                format_retry_recovered=0,
            )

    provider = _SharedRealProvider()
    budget_a = RunIntentBudget(limit=8)
    budget_b = RunIntentBudget(limit=8)
    lock = threading.Lock()
    emitted_a: list[dict] = []
    emitted_b: list[dict] = []

    def _emit_into(target: list[dict]):
        def emit(row):
            with lock:
                target.append(dict(row))

        return emit

    runtime_a = _runtime(
        provider=provider, f6=None, f6_model=None, emit=_emit_into(emitted_a)
    )
    runtime_b = _runtime(
        provider=provider, f6=None, f6_model=None, emit=_emit_into(emitted_b)
    )
    trace = _write_then_reply_trace()

    def build(run_id: str, session_id: str, runtime: SemanticRuntime, budget, name: str):
        return build_governor(
            scope=("codex", run_id, session_id, "main", 0),
            arm=AblationArm.FULL,
            context=offline_graph_context(trace),
            capabilities=frozenset({"prompt_context"}),
            semantic=runtime,
            ledger=_ledger(),
            audit_path=tmp_path / f"{name}.jsonl",
            intent_budget=budget,
        )

    # Run A is built first; Run B is built second on the same provider.
    gov_a = build("run_a", "sess-a", runtime_a, budget_a, "run-a")
    gov_b = build("run_b", "sess-b", runtime_b, budget_b, "run-b")

    gov_a._session._attempt_sink.begin_request("req-a-0")
    response = gov_a._session._budgeted_intent_provider.derive_intent_checklists()
    assert getattr(response, "error_kind", None) is None
    assert budget_a.used == 1
    assert budget_a.reserved == 0
    assert budget_b.used == 0
    assert budget_b.reserved == 0
    assert len(emitted_a) == 2
    assert emitted_b == []
    assert all(row["attempt_id"][0] == "run_a" for row in emitted_a)
    assert all(row["attempt_id"][0] != "run_b" for row in emitted_a)

    provider.barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def drive(governor, tag: str, count: int) -> None:
        try:
            sink = governor._session._attempt_sink
            wrapped = governor._session._budgeted_intent_provider
            for index in range(count):
                sink.begin_request(f"{tag}-{index}")
                result = wrapped.derive_intent_checklists()
                assert getattr(result, "error_kind", None) is None
        except BaseException as exc:  # noqa: BLE001 - surfaced by assertion below
            with lock:
                errors.append(exc)

    threads = [
        threading.Thread(target=drive, args=(gov_a, "req-a", 3)),
        threading.Thread(target=drive, args=(gov_b, "req-b", 3)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)

    assert errors == []
    assert all(not thread.is_alive() for thread in threads)
    assert budget_a.used == 4
    assert budget_a.reserved == 0
    assert budget_b.used == 3
    assert budget_b.reserved == 0
    assert len(emitted_a) == 8
    assert len(emitted_b) == 6
    assert all(row["attempt_id"][0] == "run_a" for row in emitted_a)
    assert all(row["attempt_id"][0] == "run_b" for row in emitted_b)
    assert all(row["attempt_id"][1] == "main" for row in emitted_a)
    assert len(provider.calls) == 7


def test_p0_03_different_budgets_cannot_release_or_commit_each_others_tokens():
    from src.engine.detection.redundancy.online_runtime import RunIntentBudget

    budget_a = RunIntentBudget(limit=1)
    budget_b = RunIntentBudget(limit=1)
    res_a = budget_a.try_reserve(1)
    res_b = budget_b.try_reserve(1)
    assert res_a is not None
    assert res_b is not None
    assert budget_a.budget_id != budget_b.budget_id
    assert res_a != res_b
    assert budget_b.release(res_a) is False
    assert budget_b.commit(res_a) is False
    assert budget_b.reserved == 1
    assert budget_b.remaining == 0
    assert budget_a.reserved == 1
    assert budget_b.reservation_remaining(res_a) == 0
    assert budget_a.reservation_remaining(res_a) == 1
    assert budget_a.release(res_a) is True
    assert budget_b.release(res_b) is True


@pytest.mark.parametrize("sink_metered", [True, False])
def test_p0_04_step_reservation_prevents_concurrent_half_stage_overcommit(
    sink_metered,
):
    from src.engine.detection.redundancy.online_runtime import (
        RunIntentBudget,
        _BudgetedIntentProvider,
    )

    budget = RunIntentBudget(limit=2)
    calls: list[str] = []
    lock = threading.Lock()
    barrier = threading.Barrier(2)

    def dispatch(stage: str):
        if sink_metered:
            assert budget.try_acquire() is True
        with lock:
            calls.append(stage)
        return SimpleNamespace(
            content="ok",
            error_kind=None,
            http_status=200,
            initial_request_count=1,
        )

    provider = SimpleNamespace(
        is_available=True,
        derive_intent_checklists=lambda: dispatch("checklist"),
        judge_triggered_action=lambda: dispatch("judge"),
    )
    wrapped = _BudgetedIntentProvider(
        provider, budget=budget, sink_metered=sink_metered
    )
    outcomes: list[object] = []
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            barrier.wait(timeout=5)
            reservation = budget.try_reserve(2)
            with lock:
                outcomes.append(reservation)
            if reservation is None:
                return
            with budget.use_step_reservation(reservation):
                wrapped.derive_intent_checklists()
                wrapped.judge_triggered_action()
        except BaseException as exc:  # noqa: BLE001 - surfaced by assertion below
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert errors == []
    assert all(not thread.is_alive() for thread in threads)
    granted = [item for item in outcomes if item is not None]
    assert len(granted) == 1
    assert outcomes.count(None) == 1
    assert calls == ["checklist", "judge"]
    assert budget.used == 2
    assert budget.reserved == 0
    assert budget.remaining == 0
    assert budget.reservation_remaining(granted[0]) == 0

    # Partial consumption returns the unspent slots cleanly on release.
    partial_budget = RunIntentBudget(limit=3)
    partial_calls: list[str] = []

    def partial_dispatch():
        if sink_metered:
            assert partial_budget.try_acquire() is True
        partial_calls.append("call")
        return SimpleNamespace(
            content="ok",
            error_kind=None,
            http_status=200,
            initial_request_count=1,
        )

    partial_provider = SimpleNamespace(
        is_available=True, derive_intent_checklists=partial_dispatch
    )
    partial_wrapped = _BudgetedIntentProvider(
        partial_provider, budget=partial_budget, sink_metered=sink_metered
    )
    reservation = partial_budget.try_reserve(2)
    assert reservation is not None
    with pytest.raises(ValueError):
        partial_budget.consume_from_reservation(reservation, 0)
    with pytest.raises(ValueError):
        partial_budget.consume_from_reservation(reservation, True)
    assert partial_budget.reservation_remaining(reservation) == 2
    with partial_budget.use_step_reservation(reservation):
        partial_wrapped.derive_intent_checklists()
    assert partial_calls == ["call"]
    assert partial_budget.used == 1
    assert partial_budget.reserved == 1
    assert partial_budget.reservation_remaining(reservation) == 1
    assert partial_budget.release(reservation) is True
    assert partial_budget.used == 1
    assert partial_budget.reserved == 0
    assert partial_budget.remaining == 2
    assert partial_budget.reservation_remaining(reservation) == 0


# -- 9. Batch S2: P0-02, P0-03, P0-04 and P1-07 -----------------------------


def test_p0_03_shared_provider_judge_single_question_isolates_runs(tmp_path):
    from src.engine.detection.redundancy.online_runtime import RunIntentBudget

    class _SharedJudgeProvider:
        is_available = True
        _model = "deepseek-chat"

        def __init__(self) -> None:
            self._attempt_binding = None

        def bind_attempt_sink(self, *, emit, next_id, deadline) -> None:
            self._attempt_binding = SimpleNamespace(
                emit=emit, next_id=next_id, deadline=deadline
            )

        def judge_single_question(self, *args, **kwargs):
            binding = self._attempt_binding
            aid = binding.next_id()
            binding.emit(
                {
                    "attempt_id": aid,
                    "role": "provider",
                    "model_id": self._model,
                    "revision": 0,
                    "lifecycle": "pending",
                    "status": "unknown",
                    "usage": {},
                }
            )
            binding.emit(
                {
                    "attempt_id": aid,
                    "role": "provider",
                    "model_id": self._model,
                    "revision": 1,
                    "lifecycle": "terminal",
                    "status": "ok",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                }
            )
            return SimpleNamespace(
                content="ok",
                error_kind=None,
                http_status=200,
                initial_request_count=1,
                format_retry_count=0,
                format_retry_recovered=0,
            )

    provider = _SharedJudgeProvider()
    budget_a = RunIntentBudget(limit=8)
    budget_b = RunIntentBudget(limit=8)
    emitted_a: list[dict] = []
    emitted_b: list[dict] = []
    runtime_a = _runtime(
        provider=provider, f6=None, f6_model=None, emit=emitted_a.append
    )
    runtime_b = _runtime(
        provider=provider, f6=None, f6_model=None, emit=emitted_b.append
    )
    trace = _write_then_reply_trace()

    def build(run_id, runtime, budget, name):
        return build_governor(
            scope=("codex", run_id, f"sess-{run_id}", "main", 0),
            arm=AblationArm.FULL,
            context=offline_graph_context(trace),
            capabilities=frozenset({"prompt_context"}),
            semantic=runtime,
            ledger=_ledger(),
            audit_path=tmp_path / f"{name}.jsonl",
            intent_budget=budget,
        )

    gov_a = build("run_a", runtime_a, budget_a, "run-a")
    _gov_b = build("run_b", runtime_b, budget_b, "run-b")

    gov_a._session._attempt_sink.begin_request("req-a-0")
    response = gov_a._session._budgeted_intent_provider.judge_single_question({})

    assert getattr(response, "error_kind", None) is None
    assert budget_a.used == 1
    assert budget_b.used == 0
    assert len(emitted_a) == 2
    assert emitted_b == []
    assert all(row["attempt_id"][0] == "run_a" for row in emitted_a)


def test_p0_03_shared_unhashable_provider_isolates_runs(tmp_path):
    from src.engine.detection.redundancy.online_runtime import RunIntentBudget

    class _UnhashableProvider:
        __hash__ = None  # type: ignore[assignment]
        is_available = True
        _model = "deepseek-chat"

        def __init__(self) -> None:
            self._attempt_binding = None

        def bind_attempt_sink(self, *, emit, next_id, deadline) -> None:
            self._attempt_binding = SimpleNamespace(
                emit=emit, next_id=next_id, deadline=deadline
            )

        def derive_intent_checklists(self, *args, **kwargs):
            binding = self._attempt_binding
            aid = binding.next_id()
            binding.emit(
                {
                    "attempt_id": aid,
                    "role": "provider",
                    "model_id": self._model,
                    "revision": 0,
                    "lifecycle": "pending",
                    "status": "unknown",
                    "usage": {},
                }
            )
            binding.emit(
                {
                    "attempt_id": aid,
                    "role": "provider",
                    "model_id": self._model,
                    "revision": 1,
                    "lifecycle": "terminal",
                    "status": "ok",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                }
            )
            return SimpleNamespace(
                content="ok",
                error_kind=None,
                http_status=200,
                initial_request_count=1,
                format_retry_count=0,
                format_retry_recovered=0,
            )

    provider = _UnhashableProvider()
    budget_a = RunIntentBudget(limit=8)
    budget_b = RunIntentBudget(limit=8)
    emitted_a: list[dict] = []
    emitted_b: list[dict] = []
    runtime_a = _runtime(
        provider=provider, f6=None, f6_model=None, emit=emitted_a.append
    )
    runtime_b = _runtime(
        provider=provider, f6=None, f6_model=None, emit=emitted_b.append
    )
    trace = _write_then_reply_trace()

    def build(run_id, runtime, budget, name):
        return build_governor(
            scope=("codex", run_id, f"sess-{run_id}", "main", 0),
            arm=AblationArm.FULL,
            context=offline_graph_context(trace),
            capabilities=frozenset({"prompt_context"}),
            semantic=runtime,
            ledger=_ledger(),
            audit_path=tmp_path / f"{name}.jsonl",
            intent_budget=budget,
        )

    gov_a = build("run_a", runtime_a, budget_a, "run-a")
    _gov_b = build("run_b", runtime_b, budget_b, "run-b")

    gov_a._session._attempt_sink.begin_request("req-a-0")
    response = gov_a._session._budgeted_intent_provider.derive_intent_checklists()

    assert getattr(response, "error_kind", None) is None
    assert budget_a.used == 1
    assert budget_b.used == 0
    assert len(emitted_a) == 2
    assert all(row["attempt_id"][0] == "run_a" for row in emitted_a)
    assert emitted_b == []


def test_p0_02_build_governor_binds_ledger_task_id_to_cache_fingerprint(tmp_path):
    trace = _write_then_reply_trace()
    call = trace.calls[0]
    event = next(item for item in trace.events if item.kind == "tool_call")
    runtime = _runtime(provider=_Provider(), f6=_F6Client())

    def build(task_id, trace_bundle, name):
        governor = build_governor(
            scope=("host", "run", "sess", "actor", 0),
            arm=AblationArm.FULL,
            context=offline_graph_context(trace_bundle),
            capabilities=frozenset({"prompt_context"}),
            semantic=runtime,
            ledger=TrajectoryLedger(
                task_id=task_id, harness="test", model_id="main"
            ),
            audit_path=tmp_path / f"{name}.jsonl",
        )
        return governor._session

    for index, trace_bundle in enumerate(
        (trace, dataclasses.replace(trace, cwd=None))
    ):
        session_1 = build("T0001", trace_bundle, f"t1-{index}")
        session_2 = build("T0002", trace_bundle, f"t2-{index}")
        key_1 = session_1._decision_cache_key_for({}, call, event)
        key_2 = session_2._decision_cache_key_for({}, call, event)
        assert key_1 is not None
        assert key_2 is not None
        assert key_1.task_scope != key_2.task_scope
        assert key_1.fingerprint() != key_2.fingerprint()


def test_p0_04_stage1_transient_retry_never_steals_stage2_reserved_slot():
    from src.engine.detection.redundancy.online_runtime import (
        IntentBudgetExhaustedError,
        RunIntentBudget,
        _BudgetedIntentProvider,
    )

    budget = RunIntentBudget(limit=2)
    step_reservation = budget.try_reserve(2)
    assert step_reservation is not None
    physical_stage1: list[str] = []

    def derive_intent_records(*args, **kwargs):
        if not budget.try_acquire():
            raise IntentBudgetExhaustedError("semantic_budget_exhausted")
        physical_stage1.append("attempt-1")
        # A transient failure is retried inside the same semantic stage call.
        if not budget.try_acquire():
            raise IntentBudgetExhaustedError("semantic_budget_exhausted")
        physical_stage1.append("attempt-2")
        return SimpleNamespace(
            content="ok",
            error_kind=None,
            http_status=200,
            initial_request_count=1,
        )

    provider = SimpleNamespace(
        is_available=True, derive_intent_records=derive_intent_records
    )
    wrapped = _BudgetedIntentProvider(provider, budget=budget, sink_metered=True)
    with budget.use_step_reservation(step_reservation):
        response = wrapped.derive_intent_records()

    assert getattr(response, "error_kind", None) == "budget_exhausted"
    assert physical_stage1 == ["attempt-1"]
    assert budget.used == 1
    assert budget.reservation_remaining(step_reservation) == 1
    assert budget.release(step_reservation) is True
    assert budget.used == 1
    assert budget.reserved == 0
    assert budget.remaining == 1

    budget3 = RunIntentBudget(limit=3)
    reservation3 = budget3.try_reserve(2)
    assert reservation3 is not None
    physical: list[str] = []
    stage2_calls: list[str] = []

    def dispatch_stage1(*args, **kwargs):
        if not budget3.try_acquire():
            raise IntentBudgetExhaustedError("semantic_budget_exhausted")
        physical.append("stage1-1")
        if not budget3.try_acquire():
            raise IntentBudgetExhaustedError("semantic_budget_exhausted")
        physical.append("stage1-2")
        return SimpleNamespace(
            content="ok",
            error_kind=None,
            http_status=200,
            initial_request_count=1,
        )

    def dispatch_stage2(*args, **kwargs):
        if not budget3.try_acquire():
            raise IntentBudgetExhaustedError("semantic_budget_exhausted")
        stage2_calls.append("stage2-1")
        return SimpleNamespace(
            content="ok",
            error_kind=None,
            http_status=200,
            initial_request_count=1,
        )

    provider3 = SimpleNamespace(
        is_available=True,
        derive_intent_records=dispatch_stage1,
        judge_triggered_action=dispatch_stage2,
    )
    wrapped3 = _BudgetedIntentProvider(
        provider3, budget=budget3, sink_metered=True
    )
    with budget3.use_step_reservation(reservation3):
        stage1_response = wrapped3.derive_intent_records()
        stage2_response = wrapped3.judge_triggered_action()

    assert getattr(stage1_response, "error_kind", None) is None
    assert getattr(stage2_response, "error_kind", None) is None
    assert physical == ["stage1-1", "stage1-2"]
    assert stage2_calls == ["stage2-1"]
    assert budget3.used == 3
    assert budget3.reservation_remaining(reservation3) == 0


def test_p1_07_default_high_risk_reserve_and_auto_governance_template_digest(
    monkeypatch, tmp_path
):
    from src.engine.detection.redundancy import online_policy
    from src.engine.detection.redundancy.online_runtime import (
        DEFAULT_HIGH_RISK_BUDGET_RESERVE,
        config_digest,
        default_governance_template_digest,
        protocol_digest,
    )

    assert DEFAULT_HIGH_RISK_BUDGET_RESERVE == 3
    trace = _write_then_reply_trace()
    runtime = _runtime(provider=_Provider(), f6=_F6Client())

    def build(name, **kwargs):
        return build_governor(
            scope=SCOPE,
            arm=AblationArm.FULL,
            context=offline_graph_context(trace),
            capabilities=frozenset({"prompt_context"}),
            semantic=runtime,
            ledger=_ledger(),
            audit_path=tmp_path / f"{name}.jsonl",
            **kwargs,
        )

    default_gov = build("default-reserve")
    assert default_gov._session._effective_high_risk_budget_reserve() == 3
    zero_gov = build("zero-reserve", high_risk_budget_reserve=0)
    assert zero_gov._session._effective_high_risk_budget_reserve() == 0

    policy = OnlinePolicyConfig(ablation_arm=AblationArm.FULL)
    object.__setattr__(policy, "intent_high_risk_budget_reserve", 7)
    policy_gov = build("policy-reserve", policy_config=policy)
    assert policy_gov._session._effective_high_risk_budget_reserve() == 7

    digest_before = default_governance_template_digest()
    assert len(digest_before) == 64
    assert all(ch in "0123456789abcdef" for ch in digest_before)
    base_config = config_digest(SCOPE, OnlinePolicyConfig())
    base_protocol = protocol_digest(
        SCOPE, capabilities=frozenset({"prompt_context"})
    )

    monkeypatch.setattr(
        online_policy, "_GUIDE_FALLBACK", "take the narrowest safe alternative"
    )
    assert default_governance_template_digest() != digest_before
    assert config_digest(SCOPE, OnlinePolicyConfig()) != base_config
    assert (
        protocol_digest(SCOPE, capabilities=frozenset({"prompt_context"}))
        != base_protocol
    )


def test_w1_preset_scales_default_high_risk_budget_reserve(tmp_path):
    from src.engine.detection.redundancy.online_runtime import (
        POLICY_REVISION,
        build_stage25_policy,
    )

    trace = _write_then_reply_trace()
    runtime = _runtime(provider=_Provider(), f6=_F6Client())

    def build(name, policy_config, **kwargs):
        return build_governor(
            scope=SCOPE,
            arm=AblationArm.FULL,
            context=offline_graph_context(trace),
            capabilities=frozenset({"prompt_context"}),
            semantic=runtime,
            ledger=_ledger(),
            audit_path=tmp_path / f"{name}.jsonl",
            policy_config=policy_config,
            **kwargs,
        )

    w1_gov = build("w1-opt", build_stage25_policy("W1-OPT"))
    assert w1_gov._session._effective_high_risk_budget_reserve() == 0

    four_policy = OnlinePolicyConfig(
        policy_revision=POLICY_REVISION,
        ablation_arm=AblationArm.FULL,
        max_intent_llm_calls_per_run=4,
    )
    four_gov = build("max4", four_policy)
    assert four_gov._session._effective_high_risk_budget_reserve() == 1

    legacy_gov = build("v2b", build_stage25_policy("V2b"))
    assert legacy_gov._session._effective_high_risk_budget_reserve() == 3

    tiny_policy = OnlinePolicyConfig(
        policy_revision=POLICY_REVISION,
        ablation_arm=AblationArm.FULL,
        max_intent_llm_calls_per_run=2,
    )
    tiny_gov = build("tiny", tiny_policy)
    assert tiny_gov._session._effective_high_risk_budget_reserve() == 0

    override_gov = build(
        "override",
        build_stage25_policy("W1-OPT"),
        high_risk_budget_reserve=2,
    )
    assert override_gov._session._effective_high_risk_budget_reserve() == 2


