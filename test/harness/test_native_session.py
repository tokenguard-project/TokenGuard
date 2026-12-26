"""C32: the unified online runner, identity, facts and delivery entry.

Every case is offline.  Semantic tiers are counting doubles, the transport is
the local pipe/socket used by the approved runner, and no real model, host
session, network listener or raw trajectory is touched.
"""

from __future__ import annotations

import json
import os
import struct
import time
from multiprocessing.connection import Client
from pathlib import Path

import pytest

from src.engine.agent_adapters.native_session import (
    Binding,
    MemoryTransaction,
    bind_sink,
    open_session,
)
from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.balance.online_proof import canonical_request_digest
from src.engine.detection.redundancy import online_engine
from src.engine.detection.redundancy.judge import RedundancyVerdict
from src.engine.detection.redundancy.online_policy import (
    AblationArm,
    InterventionAction,
)
from src.engine.detection.redundancy.online_runtime import (
    POLICY_REVISION,
    SemanticRuntime,
)
from src.engine.modeling.metrics.provider_usage import AttemptMeta
from src.engine.modeling.metrics.rq4_accounting import (
    TrajectoryLedger,
    UsageRole,
)
from src.engine.modeling.observation.records import (
    PendingCall,
    ReplayEvent,
    TraceBundle,
)
from src.harness.native_session import (
    InstrumentationFailed,
    NativeRun,
    TrajectoryAborted,
    _EngineTransaction,
    address_for,
    observe_usage,
    run_for,
    serve_run,
    stop_run,
    submit,
)
from src.harness.receipt_store import Receipt, SessionKey

TID = "sess-1"
RUN = "run-1"
HOST = "claude_code"
VERSION = "2.1.335.0"  # locked Claude harness version (J7)
# host -> locked harness version (J7); claude_code is the confirmed alias.
LOCKED_VERSIONS = {
    "claude_code": "2.1.335.0",
    "codex": "0.160.0",
    "opencode": "2.1.2",
    "dsh": "0.2.3-alpha.3",
}
READ_INPUT = {"file_path": "/repo/a.py"}
A_PATH = "/repo/a.py"


class _Provider:
    """A counting analysis provider double with an observable transport."""

    is_available = True

    def __init__(self, model: str = "deepseek-chat") -> None:
        self._model = model
        self.transport = object()
        self.calls: list[object] = []


class _F6:
    """A counting reply verifier double with a model identity."""

    transport = object()

    def __init__(self, answer: dict | None = None, *, model: str = "deepseek-flash") -> None:
        self.model_id = model
        self.answer = answer or {"verdict": "YES", "reason": "claims completion"}
        self.calls: list[object] = []

    def __call__(self, candidate):
        self.calls.append(candidate)
        return dict(self.answer)


def _runtime(
    *,
    provider=None,
    f6=None,
    intent_model="deepseek-chat",
    f6_model="deepseek-flash",
    deadline=None,
    emit=None,
) -> SemanticRuntime:
    return SemanticRuntime(
        provider,
        f6,
        intent_model,
        f6_model,
        POLICY_REVISION,
        deadline or (lambda: time.monotonic() + 60.0),
        emit or (lambda row: None),
        lambda: "attempt",
        True,
    )


def _runtime_for(arm: AblationArm) -> SemanticRuntime | None:
    if arm is AblationArm.VANILLA:
        return None
    if arm is AblationArm.NO_INTENT:
        return _runtime(provider=None, f6=_F6())
    if arm is AblationArm.NO_INEFF:
        return _runtime(provider=_Provider(), f6=None)
    return _runtime(provider=_Provider(), f6=_F6())


def _ledger() -> TrajectoryLedger:
    return TrajectoryLedger(task_id="task", harness="test", model_id="main")


def _binding(
    tmp_path: Path,
    *,
    actor: str = "actor-1",
    arm: AblationArm = AblationArm.FULL,
    semantic=_runtime_for(AblationArm.FULL),
    ledger: TrajectoryLedger | None = None,
    capabilities: frozenset[str] = frozenset(
        {"pre_tool_deny", "prompt_context"}
    ),
    platform: str | None = "posix",
    version: str = VERSION,
    revision: str = POLICY_REVISION,
    session: str = TID,
    generation: int = 0,
    host: str = HOST,
) -> Binding:
    return Binding(
        scope=(host, RUN, session, actor, generation),
        version=version,
        arm=arm,
        revision=revision,
        ledger=ledger if ledger is not None else _ledger(),
        audit_path=tmp_path / "audit.jsonl",
        semantic=semantic,
        capabilities=frozenset(capabilities),
        path_platform=platform,
    )


def _context(platform: str = "posix"):
    trace = TraceBundle(
        trace_id=TID,
        source="github",
        channel="test",
        dialect="entire-claude",
        cwd="/repo",
        path_platform=platform,
    )
    return offline_graph_context(trace)


def _call(
    call_id: str, name: str, arguments: dict, *, message_index: int = 0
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


def _prompt() -> ReplayEvent:
    return _event(
        "prompt-1",
        0,
        "message",
        role="user",
        origin="human",
        content="Read /repo/a.py and tell me when it is done.",
    )


def _pre(session, call, event, attempt, *, turn="turn-1", facts=None):
    return session.pre(
        turn=turn, attempt=attempt, call=call, event=event, facts=facts
    )


def _read_result(event_id="r1-result", call_id="r1", order=2) -> ReplayEvent:
    return _event(
        event_id,
        order,
        "tool_result",
        call_id=call_id,
        content="line\n" * 10,
        status="success",
        result_status="complete",
        cwd="/repo",
    )


def _post(session, event, *, turn="turn-1", facts=None):
    return session.post(turn=turn, event=event, facts=facts)


def _good_flags(**overrides: object) -> dict[str, object]:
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


def _proof_facts(producer: str, **overrides: object) -> dict[str, object]:
    facts: dict[str, object] = {
        "target": A_PATH,
        "selector": "read",
        "operation": "file_read",
        "producer": producer,
        "required": [[0, 9]],
        "source_id": "src-1",
        "flags": _good_flags(),
        "is_final_deliverable": False,
        "cwd": "/repo",
    }
    facts.update(overrides)
    return facts


def _result_facts(call: PendingCall, actor: str = "actor-1") -> dict[str, object]:
    digest = canonical_request_digest(call)
    assert digest is not None
    return {
        "target": A_PATH,
        "selector": "read",
        "operation": "file_read",
        "digest": digest,
        "ref": "ref-1",
        "status": "success",
        "actor": actor,
        "epoch": 0,
        "expires_at": time.time() + 3600.0,
        "ranges": [[0, 9]],
        "complete": True,
        "truncated": False,
        "inputs": [],
        "input_coverage": True,
        "source_id": "src-1",
    }


def _drive_first_read(session) -> None:
    call = _call("r1", "Read", dict(READ_INPUT))
    event = _event(
        "r1-call",
        1,
        "tool_call",
        call_id="r1",
        tool_name_raw="Read",
        arguments=dict(READ_INPUT),
        argument_status="valid",
        cwd="/repo",
    )
    assert _pre(session, call, event, "attempt-r1").allow_execution is True
    _post(
        session,
        _read_result(),
        facts={
            **_result_facts(call, session.scope[3]),
            "call_succeeded": True,
            "tool_name": "Read",
            "tool_input": dict(READ_INPUT),
            "mutated_paths": (),
            "cwd": "/repo",
        },
    )


def _second_read(order: int = 3):
    call = _call("r2", "Read", dict(READ_INPUT), message_index=1)
    event = _event(
        "r2-call",
        order,
        "tool_call",
        call_id="r2",
        tool_name_raw="Read",
        arguments=dict(READ_INPUT),
        argument_status="valid",
        cwd="/repo",
    )
    return call, event


# -- 1. binding and arm admission ------------------------------------------


def test_binding_keeps_the_agreed_field_and_scope_order(tmp_path):
    import dataclasses

    names = [item.name for item in dataclasses.fields(Binding)]
    assert names == [
        "scope",
        "version",
        "arm",
        "revision",
        "ledger",
        "audit_path",
        "semantic",
        "capabilities",
        "path_platform",
        "policy_config",
        "user_plugin_mode",
    ]
    binding = _binding(tmp_path)
    assert binding.scope == (HOST, RUN, TID, "actor-1", 0)
    with pytest.raises(Exception):
        binding.version = "other"  # type: ignore[misc]


@pytest.mark.parametrize("arm", list(AblationArm))
def test_open_session_admits_all_seven_arms(tmp_path, arm):
    binding = _binding(tmp_path, arm=arm, semantic=_runtime_for(arm))
    session = open_session(binding, _context())
    assert session.arm is arm
    assert session.scope == binding.scope
    assert session.ledger is binding.ledger
    assert session.governor.session_id == TID


def test_open_session_rejects_hyphenated_and_unknown_arm_names(tmp_path):
    for raw in ("no-block", "FULL", "", " no_block", "nope"):
        binding = _binding(tmp_path)
        object.__setattr__(binding, "arm", raw)
        with pytest.raises(ValueError, match="invalid_arm"):
            open_session(binding, _context())


def test_open_session_rejects_missing_or_drifted_semantics(tmp_path):
    full_none = _binding(tmp_path, arm=AblationArm.FULL, semantic=None)
    with pytest.raises(ValueError, match="capability_unavailable"):
        open_session(full_none, _context())

    drifted = _runtime(provider=_Provider(), f6=_F6())
    binding = _binding(tmp_path, semantic=drifted, revision="rq4-v9")
    with pytest.raises(ValueError, match="revision_mismatch"):
        open_session(binding, _context())

    semantic_drift = _binding(
        tmp_path,
        semantic=SemanticRuntime(
            _Provider(),
            _F6(),
            "deepseek-chat",
            "deepseek-flash",
            "rq4-v9",
            lambda: time.monotonic() + 60.0,
            lambda row: None,
            lambda: "a",
            True,
        ),
    )
    with pytest.raises(ValueError, match="revision_mismatch"):
        open_session(semantic_drift, _context())


def test_open_session_rejects_bad_version_platform_and_scope(tmp_path):
    for bad_version in ("", "   "):
        with pytest.raises(ValueError, match="invalid_version"):
            open_session(_binding(tmp_path, version=bad_version), _context())
    with pytest.raises(ValueError, match="invalid_platform"):
        open_session(_binding(tmp_path, platform="mac"), _context())
    with pytest.raises(ValueError, match="invalid_scope"):
        binding = _binding(tmp_path)
        object.__setattr__(binding, "scope", (HOST, RUN, TID, "actor"))
        open_session(binding, _context())


@pytest.mark.parametrize("host", sorted(LOCKED_VERSIONS))
def test_open_session_rejects_non_empty_wrong_version_for_every_harness(
    tmp_path, host
):
    # A non-empty but unlocked version must be rejected before the first
    # event; a truthy placeholder is not proof of a supported host build.
    locked = LOCKED_VERSIONS[host]
    for wrong_version in (locked + ".0", locked[:-1] or "0.0.0", "2026.12.13"):
        with pytest.raises(ValueError, match="unknown_host_version"):
            open_session(
                _binding(tmp_path, host=host, version=wrong_version),
                _context(),
            )


def test_open_session_rejects_unknown_host(tmp_path):
    with pytest.raises(ValueError, match="unknown_host_version"):
        open_session(_binding(tmp_path, host="unknown_host"), _context())


@pytest.mark.parametrize(
    ("host", "version"),
    [
        ("claude", "2.1.335.0"),
        ("claude_code", "2.1.335.0"),
        ("codex", "0.160.0"),
        ("codex", "0.171.0"),
        ("opencode", "2.1.2"),
        ("dsh", "0.2.3-alpha.3"),
    ],
)
def test_open_session_accepts_locked_and_compatible_versions(
    tmp_path, host, version
):
    session = open_session(
        _binding(tmp_path, host=host, version=version), _context()
    )
    assert session.scope[0] == host
    assert session.version == version


# -- 2. identity, graph and ledger -----------------------------------------


def test_two_actors_share_one_ledger_but_not_one_graph(tmp_path):
    ledger = _ledger()
    b1 = _binding(tmp_path, actor="actor-1", ledger=ledger)
    b2 = _binding(tmp_path, actor="actor-2", ledger=ledger)
    s1 = open_session(b1, _context())
    s2 = open_session(b2, _context())

    assert s1.ledger is s2.ledger is ledger
    assert s1.governor is not s2.governor
    assert s1.governor._session is not s2.governor._session

    row = {
        "attempt_id": [RUN, "actor-1", "req-1", 1],
        "role": "tool_intent",
        "model_id": "deepseek-chat",
        "revision": 0,
        "status": "ok",
        "latency_ms": 1.0,
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "cache_read_tokens": 2,
            "cache_write_tokens": 1,
            "input_includes_cache": False,
        },
    }
    bind_sink(b1)(row)
    bind_sink(b2)({**row, "attempt_id": [RUN, "actor-2", "req-1", 1]})

    assert len(ledger.raw_usages) == 2
    assert {record.attempt_id for record in ledger.raw_usages} == {
        json.dumps([RUN, "actor-1", "req-1", 1], separators=(",", ":")),
        json.dumps([RUN, "actor-2", "req-1", 1], separators=(",", ":")),
    }
    summary = ledger.summarize()
    assert summary.total_overhead_usage.attempt_count == 2
    assert summary.main_usage.attempt_count == 0
    assert summary.main_usage.usage_known is False


# -- 3. pre / post / delivery ----------------------------------------------


def test_duplicate_read_denies_and_three_receipts_settle(tmp_path):
    binding = _binding(tmp_path)
    session = open_session(binding, _context())
    _drive_first_read(session)
    call, event = _second_read()

    first = _pre(
        session,
        call,
        event,
        "attempt-r2",
        facts=_proof_facts("attempt-r1"),
    )
    assert first.hit is not None
    assert first.action is InterventionAction.BLOCK_PRE
    assert first.allow_execution is False
    delivery_id = first.payload.delivery_id

    # A replay of the same request, turn and attempt is the same decision.
    again = _pre(
        session,
        call,
        event,
        "attempt-r2",
        facts=_proof_facts("attempt-r1"),
    )
    assert again.allow_execution is False
    assert again.payload.delivery_id == delivery_id
    assert again.audit.decided_at == first.audit.decided_at
    assert len(session.governor.isolated_samples) == 0

    # The host refused before dispatch: a terminal non-success result.
    denied = _event(
        "r2-denied",
        4,
        "tool_result",
        call_id="r2",
        content="permission denied",
        status="error",
        result_status="complete",
        cwd="/repo",
    )
    _post(session, denied, facts={"call_succeeded": False})

    assert session.ack(delivery_id, stage="written", evidence_id="w1") is True
    assert session.ack(delivery_id, stage="host_applied", evidence_id="h1") is True
    assert session.ack(delivery_id, stage="model_visible", evidence_id="m1") is True
    assert delivery_id in session.governor.settled_denials
    assert delivery_id in session.governor.effective_blocks
    graph, _index = session.governor._session._builder.full_graph()
    assert len(graph.nodes) > 0
    assert any(
        item.enforced and item.delivered
        for item in binding.ledger.behavior_events
    )

    # Duplicate receipts change nothing.
    assert session.ack(delivery_id, stage="written", evidence_id="w1") is False
    assert session.ack(delivery_id, stage="host_applied", evidence_id="h2") is False
    assert len(session.governor.effective_blocks) == 1


def test_missing_proof_observes_instead_of_hard_blocking(tmp_path):
    session = open_session(_binding(tmp_path), _context())
    _drive_first_read(session)
    call, event = _second_read()

    decision = _pre(session, call, event, "attempt-r2")

    assert decision.hit is not None
    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.allow_execution is True
    assert decision.payload is None
    assert "proof_missing" in (decision.audit.reason_code or "")


def test_final_deliverable_and_unknown_platform_do_not_block(tmp_path):
    session = open_session(_binding(tmp_path), _context())
    _drive_first_read(session)
    call, event = _second_read()
    decision = _pre(
        session,
        call,
        event,
        "attempt-r2",
        facts=_proof_facts("attempt-r1", is_final_deliverable=True),
    )
    assert decision.allow_execution is True
    assert decision.payload is None

    # An unknown platform is carried as None and never invents path semantics.
    unknown = open_session(
        _binding(tmp_path, platform=None), _context()
    )
    _drive_first_read(unknown)
    call_b, event_b = _second_read()
    no_platform = _pre(
        unknown,
        call_b,
        event_b,
        "attempt-r2",
        facts=_proof_facts("attempt-r1"),
    )
    assert no_platform.allow_execution is True
    assert no_platform.payload is None
    assert any(
        gap["gap"] == "platform_unknown" for gap in unknown.gaps
    )


def test_posts_and_boundaries_are_idempotent_and_reply_settles_once(tmp_path):
    session = open_session(_binding(tmp_path), _context())
    prompt = _prompt()
    assert session.boundary(turn="turn-1", kind="user", event=prompt) == []

    _drive_first_read(session)
    result = _read_result("r1b-result", "r1", 6)
    # The same result event is already known: no second graph observation.
    assert _post(session, result, facts={"call_succeeded": True}) == []

    reply = _event(
        "reply-1",
        7,
        "message",
        role="assistant",
        origin="agent",
        content="Fixed /repo/a.py. Done.",
        visible_text="Fixed /repo/a.py. Done.",
        source_ref={"message_id": "m1", "turn_id": "turn-1"},
    )
    first = session.boundary(turn="turn-1", kind="reply", event=reply)
    assert isinstance(first, list)
    unit_id = session.detection_session._message_units[reply.event_id]
    assert unit_id == json.dumps(
        [list(session.scope), "turn-1", "m1"],
        separators=(",", ":"),
        ensure_ascii=False,
    )
    # A retransmitted reply settles at most once.
    assert session.boundary(turn="turn-1", kind="reply", event=reply) == []
    assert session.boundary(turn="turn-1", kind="turn_end") == []
    assert session.boundary(turn="turn-1", kind="turn_end") == []

    # Tool results and invisible assistant bodies are not replies.
    tool_event = _event(
        "tool-as-reply",
        8,
        "tool_result",
        role="assistant",
        origin="agent",
        content="done",
        visible_text="done",
    )
    assert session.boundary(turn="turn-2", kind="reply", event=tool_event) == []
    empty = _event(
        "empty-reply",
        9,
        "message",
        role="assistant",
        origin="agent",
    )
    assert session.boundary(turn="turn-2", kind="reply", event=empty) == []
    assert any(gap["gap"] == "unobservable_reply" for gap in session.gaps)


def test_no_block_reminders_queue_once_and_expire_at_turn_end(tmp_path):
    session = open_session(
        _binding(tmp_path, arm=AblationArm.NO_BLOCK), _context()
    )
    _drive_first_read(session)
    call, event = _second_read()
    decision = _pre(
        session,
        call,
        event,
        "attempt-r2",
        facts=_proof_facts("attempt-r1"),
    )
    assert decision.action is InterventionAction.REMIND_POST
    assert decision.payload is not None

    delivery_id = decision.payload.delivery_id
    assert session.queue_once(decision) is True
    assert delivery_id in session.pending_deliveries
    # An unconfirmed rental is never blindly re-sent.
    assert session.queue_once(decision) is False

    assert session.boundary(turn="turn-1", kind="turn_end") == []
    assert delivery_id not in session.pending_deliveries
    assert session.queue_once(decision) is False


def test_ack_rejects_unknown_and_foreign_deliveries(tmp_path):
    ledger = _ledger()
    s1 = open_session(_binding(tmp_path, actor="a1", ledger=ledger), _context())
    s2 = open_session(_binding(tmp_path, actor="a2", ledger=ledger), _context())
    assert s1.ack("unknown", stage="written", evidence_id="e") is False
    assert s1.ack("unknown", stage="invented", evidence_id="e") is False
    _drive_first_read(s1)
    call, event = _second_read()
    decision = _pre(
        s1,
        call,
        event,
        "attempt-r2",
        facts=_proof_facts("attempt-r1"),
    )
    delivery_id = decision.payload.delivery_id
    assert s2.ack(delivery_id, stage="written", evidence_id="e") is False
    # Out-of-order receipts are independent and merge by delivery.
    assert s1.ack(delivery_id, stage="model_visible", evidence_id="m") is True
    assert s1.ack(delivery_id, stage="written", evidence_id="w") is True


# -- 4. semantic sink -------------------------------------------------------


def test_bind_sink_merges_two_revisions_and_rejects_foreign_identity(tmp_path):
    binding = _binding(tmp_path)
    sink = bind_sink(binding)
    usage = {
        "input_tokens": 10,
        "output_tokens": 5,
        "cache_read_tokens": 2,
        "cache_write_tokens": 1,
        "input_includes_cache": False,
    }
    row = {
        "attempt_id": [RUN, "actor-1", "req-1", 1],
        "role": "tool_intent",
        "model_id": "deepseek-chat",
        "revision": 0,
        "status": "ok",
        "latency_ms": 1.0,
        "usage": usage,
    }
    sink(row)
    assert len(binding.ledger.raw_usages) == 1
    assert binding.ledger.raw_usages[0].output_tokens == 5

    sink({**row, "revision": 1, "usage": {**usage, "output_tokens": 7}})
    assert len(binding.ledger.raw_usages) == 1
    assert binding.ledger.raw_usages[0].output_tokens == 7

    sink({**row, "revision": 1, "usage": {**usage, "output_tokens": 7}})
    assert len(binding.ledger.raw_usages) == 1
    assert binding.ledger.usage_issues == []

    # A different actor or run must never silently bill this ledger.
    sink(
        {
            **row,
            "attempt_id": [RUN, "actor-9", "req-2", 1],
            "revision": 0,
        }
    )
    assert ("req-2", "identity_mismatch") in binding.ledger.usage_issues
    assert len(binding.ledger.raw_usages) == 1

    # The main-agent role is not this sink's group.
    sink(
        {
            **row,
            "attempt_id": [RUN, "actor-1", "req-3", 1],
            "role": "main_agent",
            "revision": 0,
        }
    )
    assert ("req-3", "role_not_overhead") in binding.ledger.usage_issues
    assert len(binding.ledger.raw_usages) == 1


def test_bind_sink_passes_write_applicability_into_the_ledger(tmp_path):
    binding = _binding(tmp_path)
    bind_sink(binding)(
        {
            "attempt_id": [RUN, "actor-1", "req-cache", 1],
            "role": "tool_intent",
            "model_id": "deepseek-chat",
            "revision": 0,
            "status": "ok",
            "latency_ms": 1.0,
            "usage": {
                "input_tokens": 100,
                "cache_read_tokens": 40,
                "output_tokens": 5,
                "cache_write_tokens": None,
                "input_includes_cache": True,
                "write_applicable": False,
            },
        }
    )

    record = binding.ledger.raw_usages[0]
    assert record.write_applicable is False
    assert record.read_applicable is True
    usage = binding.ledger.summarize().total_overhead_usage
    assert usage.usage_known is True
    assert usage.attempt_count == 1
    assert usage.non_cached_input_tokens == 60
    assert usage.cache_read_tokens == 40
    assert usage.cache_write_tokens == 0
    assert usage.output_tokens == 5
    assert usage.total_tokens == 105
    assert usage.write_known is False
    assert usage.has_cache_write is False


@pytest.mark.parametrize(
    "marker",
    [
        {},
        {"write_applicable": True},
        {"write_applicable": 0},
        {"write_applicable": "false"},
    ],
)
def test_bind_sink_unknown_or_non_boolean_write_applicability_stays_unknown(
    tmp_path, marker
):
    binding = _binding(tmp_path)
    bind_sink(binding)(
        {
            "attempt_id": [RUN, "actor-1", "req-cache", 1],
            "role": "tool_intent",
            "model_id": "deepseek-chat",
            "revision": 0,
            "status": "ok",
            "latency_ms": 1.0,
            "usage": {
                "input_tokens": 100,
                "cache_read_tokens": 40,
                "output_tokens": 5,
                "cache_write_tokens": None,
                "input_includes_cache": True,
                **marker,
            },
        }
    )

    # A missing or non-boolean flag must never be guessed as "not applicable".
    assert binding.ledger.raw_usages[0].write_applicable is True
    summary = binding.ledger.summarize()
    assert summary.total_overhead_usage.usage_known is False
    assert summary.unknown_usage_attempts == 1


def test_bind_sink_passes_read_applicability_into_the_ledger(tmp_path):
    binding = _binding(tmp_path)
    bind_sink(binding)(
        {
            "attempt_id": [RUN, "actor-1", "req-cache", 1],
            "role": "tool_intent",
            "model_id": "deepseek-chat",
            "revision": 0,
            "status": "ok",
            "latency_ms": 1.0,
            "usage": {
                "input_tokens": 60,
                "cache_read_tokens": None,
                "output_tokens": 5,
                "cache_write_tokens": 0,
                "input_includes_cache": False,
                "read_applicable": False,
            },
        }
    )

    record = binding.ledger.raw_usages[0]
    assert record.read_applicable is False
    assert record.write_applicable is True
    usage = binding.ledger.summarize().total_overhead_usage
    assert usage.usage_known is True
    assert usage.read_known is False
    assert usage.cache_read_tokens == 0
    assert usage.total_tokens == 65
    assert usage.cache_hit_rate is None
    assert usage.observed_cache_hit_rate is None
    assert usage.format_cache_summary() == "cache_read=unknown"


@pytest.mark.parametrize(
    "marker, write_known",
    [
        ({}, True),
        ({"write_applicable": True}, True),
        ({"write_applicable": False}, False),
    ],
)
def test_bind_sink_explicit_zero_write_is_known(
    tmp_path, marker, write_known
):
    binding = _binding(tmp_path)
    bind_sink(binding)(
        {
            "attempt_id": [RUN, "actor-1", "req-cache", 1],
            "role": "tool_intent",
            "model_id": "deepseek-chat",
            "revision": 0,
            "status": "ok",
            "latency_ms": 1.0,
            "usage": {
                "input_tokens": 100,
                "cache_read_tokens": 40,
                "output_tokens": 5,
                "cache_write_tokens": 0,
                "input_includes_cache": True,
                **marker,
            },
        }
    )

    # An explicit zero is observed even when the cache direction is not
    # applicable; it is not replaced by the missing-value unknown.
    usage = binding.ledger.summarize().total_overhead_usage
    assert usage.usage_known is True
    assert usage.cache_write_tokens == 0
    assert usage.write_known is write_known


@pytest.mark.parametrize(
    "usage, code",
    [
        (
            {
                "input_tokens": 10,
                "output_tokens": 1,
                "cache_read_tokens": 1,
                "cache_write_tokens": 0,
                "input_includes_cache": False,
                "read_applicable": False,
            },
            "cache_read_not_applicable",
        ),
        (
            {
                "input_tokens": 10,
                "output_tokens": 1,
                "cache_read_tokens": 0,
                "cache_write_tokens": 1,
                "input_includes_cache": False,
                "write_applicable": False,
            },
            "cache_write_not_applicable",
        ),
    ],
)
def test_bind_sink_not_applicable_cache_with_positive_count_is_an_issue(
    tmp_path, usage, code
):
    binding = _binding(tmp_path)
    bind_sink(binding)(
        {
            "attempt_id": [RUN, "actor-1", "req-cache", 1],
            "role": "tool_intent",
            "model_id": "deepseek-chat",
            "revision": 0,
            "status": "ok",
            "latency_ms": 1.0,
            "usage": usage,
        }
    )

    # The contradiction follows normalize_usage: it is reported and never
    # stored as a fabricated applicable zero.
    assert binding.ledger.raw_usages == []
    assert binding.ledger.usage_issues == [("req-cache", code)]


def test_open_session_binds_the_sink_to_the_semantic_runtime(tmp_path):
    provider = _Provider()
    f6 = _F6()
    ledger = _ledger()
    runtime = _runtime(provider=provider, f6=f6)
    binding = _binding(tmp_path, semantic=runtime, ledger=ledger)
    session = open_session(binding, _context())
    attached = session.governor._session._semantics
    assert attached is not None
    assert attached.emit is not runtime.emit
    attached.emit(
        {
            "attempt_id": [RUN, "actor-1", "req-1", 1],
            "role": "tool_f6",
            "model_id": "deepseek-flash",
            "revision": 0,
            "status": "ok",
            "latency_ms": 1.0,
            "usage": {
                "input_tokens": 4,
                "output_tokens": 1,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "input_includes_cache": False,
            },
        }
    )
    assert len(ledger.raw_usages) == 1


@pytest.mark.parametrize("status", ["ok", "error", "timeout", "unknown"])
def test_semantic_rows_keep_status_and_unknown_stays_unknown(tmp_path, status):
    binding = _binding(tmp_path)
    bind_sink(binding)(
        {
            "attempt_id": [RUN, "actor-1", "req-1", 1],
            "role": "tool_intent",
            "model_id": "deepseek-chat",
            "revision": 0,
            "status": status,
            "latency_ms": 1.0,
            "usage": {"input_tokens": None, "output_tokens": None},
        }
    )
    assert len(binding.ledger.raw_usages) == 1
    assert binding.ledger.raw_usages[0].status == status
    assert binding.ledger.raw_usages[0].input_tokens is None


# -- 5. usage ingest --------------------------------------------------------


def test_observe_usage_delegates_to_c12_and_rejects_unknown_host():
    ledger = _ledger()
    payload = {
        "message": {
            "usage": {
                "input_tokens": 10,
                "output_tokens": 2,
                "cache_read_input_tokens": 3,
                "cache_creation_input_tokens": 1,
            }
        }
    }
    meta = AttemptMeta(
        run_id=RUN,
        actor_id="actor-1",
        request_id="req-1",
        attempt_no=1,
        role=UsageRole.MAIN_AGENT,
        model_id="claude-x",
        price_version="v1",
        revision=0,
        status="ok",
        source="native",
        present=frozenset({"I", "R", "W", "O"}),
    )
    assert observe_usage(
        ledger, host="claude", version="2.1.335.0", payload=payload, meta=meta
    ) == "inserted"
    assert len(ledger.raw_usages) == 1

    bad = observe_usage(
        ledger, host="claude", version="0.0.0", payload=payload, meta=meta
    )
    assert bad == "invalid"
    assert ledger.usage_issues[-1][1] == "unknown_host_version"


# -- 6. transport, C31 transaction and restart -----------------------------


def _key(binding: Binding) -> SessionKey:
    return SessionKey(
        host=binding.scope[0],
        run_id=binding.scope[1],
        session_id=binding.scope[2],
        actor=binding.scope[3],
        generation=binding.scope[4],
        arm=binding.arm.value,
        revision=binding.revision,
        version=binding.version,
    )


def _family() -> str:
    return "AF_PIPE" if os.name == "nt" else "AF_UNIX"


def _dispatch_recorder(calls: list):
    def dispatch(binding, event):
        calls.append((binding, dict(event)))
        return Receipt(seq=0, body={"decision": "allow"}, delivery_ids=("d1",))

    return dispatch


def test_transport_round_trip_dedups_and_rejects_unknown_host(tmp_path):
    binding = _binding(tmp_path)
    key = _key(binding)
    calls: list = []
    serve_run(
        tmp_path,
        {key: binding},
        _dispatch_recorder(calls),
        owner="owner-1",
    )
    try:
        first = submit(
            tmp_path,
            HOST,
            {"event_id": "e1", "digest": "d1", "op": "pre"},
            timeout_ms=2000,
        )
        assert first.body == {"decision": "allow"}
        assert first.delivery_ids == ("d1",)
        assert len(calls) == 1

        replay = submit(
            tmp_path,
            HOST,
            {"event_id": "e1", "digest": "d1", "op": "pre"},
            timeout_ms=2000,
        )
        assert replay.body == first.body
        assert len(calls) == 1

        with pytest.raises(InstrumentationFailed) as conflict:
            submit(
                tmp_path,
                HOST,
                {"event_id": "e1", "digest": "other", "op": "pre"},
                timeout_ms=2000,
            )
        assert conflict.value.reason == "event_id_conflict"
        assert len(calls) == 1

        with pytest.raises(InstrumentationFailed) as unknown:
            submit(
                tmp_path,
                "unknown_host",
                {"event_id": "e2", "digest": "d2"},
                timeout_ms=2000,
            )
        assert unknown.value.reason == "unknown_host"
    finally:
        stop_run(tmp_path)

    with pytest.raises(InstrumentationFailed) as closed:
        submit(
            tmp_path,
            HOST,
            {"event_id": "e3", "digest": "d3"},
            timeout_ms=500,
        )
    assert closed.value.reason == "instrumentation_failed"


def test_transport_filters_explicit_identity_even_for_one_binding(tmp_path):
    binding = _binding(tmp_path, generation=1)
    key = _key(binding)
    calls: list = []
    serve_run(
        tmp_path,
        {key: binding},
        _dispatch_recorder(calls),
        owner="owner-1",
    )
    try:
        mismatches = (
            {"actor": "actor-2"},
            {"session_id": "sess-2"},
            {"run_id": "run-2"},
            {"generation": 0},
            {"generation": True},
            {"version": "0.0.0"},
            {"arm": "VANILLA"},
            {"revision": "other-revision"},
        )
        for index, hints in enumerate(mismatches):
            with pytest.raises(InstrumentationFailed) as rejected:
                submit(
                    tmp_path,
                    HOST,
                    {"event_id": f"bad-{index}", "digest": "d", **hints},
                    timeout_ms=2000,
                )
            assert rejected.value.reason == "unknown_host"
        assert calls == []

        good_event = {
            "event_id": "good-1",
            "digest": "d-good",
            "actor": "actor-1",
            "session_id": TID,
            "run_id": RUN,
            "generation": 1,
            "version": VERSION,
            "arm": "full",
            "revision": POLICY_REVISION,
        }
        first = submit(tmp_path, HOST, good_event, timeout_ms=2000)
        assert first.body == {"decision": "allow"}
        assert len(calls) == 1
        assert calls[0][0] is binding

        replay = submit(tmp_path, HOST, good_event, timeout_ms=2000)
        assert replay.body == first.body
        assert replay.seq == first.seq
        assert len(calls) == 1

        # Old hints-free frames still route to the only binding.
        legacy = submit(
            tmp_path,
            HOST,
            {"event_id": "legacy-1", "digest": "d-legacy"},
            timeout_ms=2000,
        )
        assert legacy.body == {"decision": "allow"}
        assert len(calls) == 2
    finally:
        stop_run(tmp_path)


def test_transport_rejects_ambiguous_candidates_and_routes_by_actor(tmp_path):
    b1 = _binding(tmp_path, actor="actor-1")
    b2 = _binding(tmp_path, actor="actor-2")
    calls: list = []
    serve_run(
        tmp_path,
        {_key(b1): b1, _key(b2): b2},
        _dispatch_recorder(calls),
        owner="owner-1",
    )
    try:
        with pytest.raises(InstrumentationFailed) as ambiguous:
            submit(
                tmp_path,
                HOST,
                {"event_id": "e-ambiguous", "digest": "d"},
                timeout_ms=2000,
            )
        assert ambiguous.value.reason == "unknown_host"
        assert calls == []

        routed = submit(
            tmp_path,
            HOST,
            {"event_id": "e-actor", "digest": "d", "actor": "actor-2"},
            timeout_ms=2000,
        )
        assert routed.body == {"decision": "allow"}
        assert len(calls) == 1
        assert calls[0][0] is b2

        with pytest.raises(InstrumentationFailed) as unknown_actor:
            submit(
                tmp_path,
                HOST,
                {"event_id": "e-other", "digest": "d", "actor": "actor-9"},
                timeout_ms=2000,
            )
        assert unknown_actor.value.reason == "unknown_host"
        assert len(calls) == 1
    finally:
        stop_run(tmp_path)


def test_restart_with_the_same_hot_owner_returns_the_stored_receipt(tmp_path):
    binding = _binding(tmp_path)
    key = _key(binding)
    calls1: list = []
    serve_run(
        tmp_path, {key: binding}, _dispatch_recorder(calls1), owner="owner-1"
    )
    try:
        first = submit(
            tmp_path,
            HOST,
            {"event_id": "e1", "digest": "d1"},
            timeout_ms=2000,
        )
    finally:
        stop_run(tmp_path)
    assert len(calls1) == 1

    calls2: list = []
    serve_run(
        tmp_path, {key: binding}, _dispatch_recorder(calls2), owner="owner-1"
    )
    try:
        same = submit(
            tmp_path,
            HOST,
            {"event_id": "e1", "digest": "d1"},
            timeout_ms=2000,
        )
    finally:
        stop_run(tmp_path)
    assert len(calls2) == 0
    assert same.body == first.body

    # A different owner may not resume the cell.
    calls3: list = []
    serve_run(
        tmp_path, {key: binding}, _dispatch_recorder(calls3), owner="owner-2"
    )
    try:
        with pytest.raises(InstrumentationFailed) as lost:
            submit(
                tmp_path,
                HOST,
                {"event_id": "e1", "digest": "d1"},
                timeout_ms=2000,
            )
        assert lost.value.reason == "lost_owner"
        assert len(calls3) == 0
    finally:
        stop_run(tmp_path)


def test_transport_rejects_pickle_and_non_json_frames(tmp_path):
    binding = _binding(tmp_path)
    key = _key(binding)
    calls: list = []
    serve_run(
        tmp_path, {key: binding}, _dispatch_recorder(calls), owner="owner-1"
    )
    try:
        conn = Client(address_for(tmp_path), family=_family())
        conn.send_bytes(bytes([0x80, 0x04, 0x95, 0x05, 0x00]) + b".")
        response = conn.recv_bytes()
        conn.close()
        length = struct.unpack(">I", response[:4])[0]
        assert length == len(response) - 4
        body = json.loads(response[4:].decode("utf-8"))
        assert body.get("error") == "invalid_payload"
        assert calls == []

        # The server stays healthy after a rejected frame.
        ok = submit(
            tmp_path,
            HOST,
            {"event_id": "e1", "digest": "d1"},
            timeout_ms=2000,
        )
        assert ok.body == {"decision": "allow"}
    finally:
        stop_run(tmp_path)


# -- 7. finish --------------------------------------------------------------


def test_finish_finalizes_each_actor_once_and_summarizes_each_trajectory_once(
    tmp_path,
):
    ledger = _ledger()
    b1 = _binding(tmp_path, actor="a1", ledger=ledger)
    b2 = _binding(tmp_path, actor="a2", ledger=ledger)
    s1 = open_session(b1, _context())
    s2 = open_session(b2, _context())
    run = NativeRun(
        tmp_path,
        {_key(b1): b1, _key(b2): b2},
        lambda binding, event: Receipt(seq=0, body={"ok": True}),
        sessions={_key(b1): s1, _key(b2): s2},
        owner="owner-1",
    )
    result1, summary1 = run.finish()
    result2, summary2 = run.finish()

    assert s1.finalize_calls == 1
    assert s2.finalize_calls == 1
    assert run.summary_calls[id(ledger)] == 1
    assert summary1 is summary2
    assert summary1 is not None
    assert summary1.main_usage.usage_known is False
    assert summary1.main_usage.attempt_count == 0
    assert summary1.net_total_cost_usd is None
    assert result1 is result2


def _summarize_spy(monkeypatch, ledger):
    """Wrap the real ``summarize`` and record every invocation."""

    calls: list[object] = []
    original = ledger.summarize

    def spy(pricing=None):
        calls.append(pricing)
        return original(pricing)

    monkeypatch.setattr(ledger, "summarize", spy)
    return calls


def test_finish_defers_summary_then_summarizes_once_with_the_same_result(
    tmp_path, monkeypatch
):
    ledger = _ledger()
    calls = _summarize_spy(monkeypatch, ledger)
    session = open_session(_binding(tmp_path, ledger=ledger), _context())

    deferred_result, deferred_summary = session.finish(summarize_usage=False)

    assert deferred_summary is None
    assert calls == []
    assert session.finalize_calls == 1
    synced_timings = tuple(ledger.step_timings)
    assert synced_timings == deferred_result.step_timings

    # Repeating the deferred finish still costs no detection finalize and no
    # ledger summarization.
    repeat_result, repeat_summary = session.finish(summarize_usage=False)
    assert repeat_result is deferred_result
    assert repeat_summary is None
    assert calls == []
    assert session.finalize_calls == 1
    assert tuple(ledger.step_timings) == synced_timings

    result, summary = session.finish()

    assert result is deferred_result
    assert summary is not None
    assert calls == [None]
    assert session.finalize_calls == 1
    # The deferred finish already synced this actor's timings; recomputing the
    # summary must not append them again.
    assert tuple(ledger.step_timings) == synced_timings

    again_result, again_summary = session.finish()

    assert again_result is deferred_result
    assert again_summary is summary
    assert calls == [None]
    assert session.finalize_calls == 1


def test_finish_normal_then_deferred_keeps_the_cached_summary(tmp_path, monkeypatch):
    ledger = _ledger()
    calls = _summarize_spy(monkeypatch, ledger)
    session = open_session(_binding(tmp_path, ledger=ledger), _context())

    result, summary = session.finish()

    assert summary is not None
    assert calls == [None]
    assert session.finalize_calls == 1

    deferred_result, deferred_summary = session.finish(summarize_usage=False)

    assert deferred_result is result
    assert deferred_summary is None
    assert calls == [None]
    assert session.finalize_calls == 1

    again_result, again_summary = session.finish()

    assert again_result is result
    assert again_summary is summary
    assert calls == [None]
    assert session.finalize_calls == 1


def test_governor_finalize_can_defer_the_summary_without_repeating_timings(
    tmp_path, monkeypatch
):
    ledger = _ledger()
    calls = _summarize_spy(monkeypatch, ledger)
    session = open_session(_binding(tmp_path, ledger=ledger), _context())

    result, summary = session.governor.finalize(summarize_usage=False)

    assert summary is None
    assert calls == []
    synced_timings = tuple(ledger.step_timings)
    assert synced_timings == result.step_timings

    again, deferred_summary = session.governor.finalize()

    assert again is result
    assert deferred_summary is not None
    assert calls == [None]
    assert tuple(ledger.step_timings) == synced_timings


def test_runner_defers_actor_summary_until_every_actor_completes(
    tmp_path, monkeypatch
):
    """The one shared report must wait for the slowest actor's end data."""

    ledger = _ledger()
    calls = _summarize_spy(monkeypatch, ledger)
    b1 = _binding(tmp_path, actor="actor-1", ledger=ledger)
    b2 = _binding(tmp_path, actor="actor-2", ledger=ledger)
    key1, key2 = _key(b1), _key(b2)
    run = NativeRun(
        tmp_path,
        {key1: b1, key2: b2},
        session_dispatch=lambda session, event: Receipt(seq=0, body={}),
        owner="owner-1",
    )
    first = run.session_for(key1)
    second = run.session_for(key2)
    assert first is not second

    # SessionEnd arrives for actor one while actor two is still live.  The
    # runner-attached session defers the report, so nothing is summarized
    # against a half-populated shared ledger.
    ended_result, ended_summary = first.finish()
    assert ended_result is not None
    assert ended_summary is None
    assert first.finalize_calls == 1
    assert second.finalize_calls == 0
    assert calls == []

    result, summary = run.finish()

    # Every actor finalized once before the single aggregate report ran, and
    # that report saw both actors' end timings.
    assert first.finalize_calls == 1
    assert second.finalize_calls == 1
    assert len(calls) == 1
    assert run.summary_calls[id(ledger)] == 1
    assert summary is not None
    assert summary.latencies["finalize"].count == 2
    assert result is ended_result

    # A repeated runner finish is a pure replay: same result, same report,
    # and never another summarization.
    again_result, again_summary = run.finish()
    assert again_result is result
    assert again_summary is summary
    assert len(calls) == 1
    assert run.summary_calls[id(ledger)] == 1


# -- 8. counterfactuals kept by the driver --------------------------------


def _pre_for_target(session, call, event, attempt, target, producer="attempt-r1"):
    return _pre(
        session,
        call,
        event,
        attempt,
        facts=_proof_facts(producer, target=target),
    )


def test_changing_to_b_keeps_a_deniable(tmp_path):
    session = open_session(_binding(tmp_path), _context())
    _drive_first_read(session)

    call_b = _call("rb", "Read", {"file_path": "/repo/b.py"}, message_index=1)
    event_b = _event(
        "rb-call",
        3,
        "tool_call",
        call_id="rb",
        tool_name_raw="Read",
        arguments={"file_path": "/repo/b.py"},
        argument_status="valid",
        cwd="/repo",
    )
    other = _pre_for_target(
        session, call_b, event_b, "attempt-rb", "/repo/b.py"
    )
    assert other.allow_execution is True
    assert other.payload is None

    call_a, event_a = _second_read()
    again = _pre_for_target(
        session, call_a, event_a, "attempt-r2", A_PATH
    )
    assert again.allow_execution is False
    assert again.action is InterventionAction.BLOCK_PRE


def test_a_proven_write_a_invalidates_the_old_a_proof(tmp_path):
    session = open_session(_binding(tmp_path), _context())
    _drive_first_read(session)

    write_call = _call(
        "w1",
        "Write",
        {"file_path": A_PATH, "content": "print('x')\n"},
        message_index=1,
    )
    write_event = _event(
        "w1-call",
        3,
        "tool_call",
        call_id="w1",
        tool_name_raw="Write",
        arguments={"file_path": A_PATH, "content": "print('x')\n"},
        argument_status="valid",
        cwd="/repo",
    )
    assert _pre(session, write_call, write_event, "attempt-w1").allow_execution
    _post(
        session,
        _event(
            "w1-result",
            4,
            "tool_result",
            call_id="w1",
            content="ok",
            status="success",
            result_status="complete",
            cwd="/repo",
        ),
        facts={
            "call_succeeded": True,
            "tool_name": "Write",
            "tool_input": {
                "file_path": A_PATH,
                "content": "print('x')\n",
            },
            "mutated_paths": (A_PATH,),
            "cwd": "/repo",
        },
    )

    call, event = _second_read(5)
    after_write = _pre_for_target(
        session, call, event, "attempt-r2", A_PATH
    )
    assert after_write.allow_execution is True
    assert after_write.payload is None

    # Once the fresh read after the write is observed, repeating exactly that
    # read is again the first deniable request.
    _post(
        session,
        _read_result("r2-result", "r2", 6),
        facts={
            **_result_facts(call, "actor-1"),
            "call_succeeded": True,
            "tool_name": "Read",
            "tool_input": dict(READ_INPUT),
            "mutated_paths": (),
            "cwd": "/repo",
        },
    )
    call_r3 = _call("r3", "Read", dict(READ_INPUT), message_index=2)
    event_r3 = _event(
        "r3-call",
        7,
        "tool_call",
        call_id="r3",
        tool_name_raw="Read",
        arguments=dict(READ_INPUT),
        argument_status="valid",
        cwd="/repo",
    )
    repeated = _pre_for_target(
        session,
        call_r3,
        event_r3,
        "attempt-r3",
        A_PATH,
        producer="attempt-r2",
    )
    assert repeated.allow_execution is False
    assert repeated.action is InterventionAction.BLOCK_PRE


def test_start_evidence_contradicts_a_denial(tmp_path):
    session = open_session(_binding(tmp_path), _context())
    _drive_first_read(session)
    call, event = _second_read()
    denied = _pre_for_target(
        session, call, event, "attempt-r2", A_PATH
    )
    delivery_id = denied.payload.delivery_id
    assert denied.allow_execution is False

    # A real start proves the host did not adopt the refusal.
    _post(
        session,
        _event(
            "r2-result",
            4,
            "tool_result",
            call_id="r2",
            content="line\n",
            status="success",
            result_status="complete",
            cwd="/repo",
        ),
        facts={
            "attempt": "attempt-r2",
            "start_evidence_id": "start-1",
            "call_succeeded": True,
            "tool_name": "Read",
            "tool_input": dict(READ_INPUT),
            "mutated_paths": (),
            "cwd": "/repo",
        },
    )
    # The refusal was contradicted, so no later receipt may settle it.
    assert session.ack(
        delivery_id, stage="written", evidence_id="w1"
    ) is False
    assert delivery_id not in session.governor.effective_blocks
    assert delivery_id not in session.governor.settled_denials


def test_model_switch_marks_the_group_unmeasurable(tmp_path):
    binding = _binding(tmp_path)
    sink = bind_sink(binding)
    usage = {
        "input_tokens": 10,
        "output_tokens": 5,
        "cache_read_tokens": 2,
        "cache_write_tokens": 1,
        "input_includes_cache": False,
    }
    row = {
        "attempt_id": [RUN, "actor-1", "req-1", 1],
        "role": "tool_intent",
        "model_id": "deepseek-chat",
        "revision": 0,
        "status": "ok",
        "latency_ms": 1.0,
        "usage": usage,
    }
    sink(row)
    sink({**row, "revision": 1, "model_id": "deepseek-flash"})
    assert len(binding.ledger.raw_usages) == 1
    assert ("req-1", "attempt_model_conflict") in binding.ledger.usage_issues


# -- 9. semantic intent wiring per arm -------------------------------------


def _patch_resolver(monkeypatch, calls: list) -> None:
    def resolve(prepared, judge, **kwargs):
        calls.append(list(prepared))
        node_id = prepared[0].candidate.node_id
        return {
            node_id: (
                RedundancyVerdict(
                    "REDUNDANT",
                    [node_id],
                    category="goal_inflation",
                    kind="intent_reply_only:v1",
                    rationale="synthetic",
                ),
                "llm",
            )
        }

    monkeypatch.setattr(
        online_engine, "resolve_prepared_candidates", resolve
    )


def _drive_write_and_reply(session):
    assert session.boundary(
        turn="turn-1", kind="user", event=_prompt()
    ) == []
    call = _call(
        "w1",
        "Write",
        {"file_path": A_PATH, "content": "print('x')\n"},
        message_index=0,
    )
    event = _event(
        "w1-call",
        1,
        "tool_call",
        call_id="w1",
        tool_name_raw="Write",
        arguments={"file_path": A_PATH, "content": "print('x')\n"},
        argument_status="valid",
        cwd="/repo",
    )
    assert _pre(session, call, event, "attempt-w1").allow_execution is True
    _post(
        session,
        _event(
            "w1-result",
            2,
            "tool_result",
            call_id="w1",
            content="ok",
            status="success",
            result_status="complete",
            cwd="/repo",
        ),
        facts={
            "call_succeeded": True,
            "tool_name": "Write",
            "tool_input": {
                "file_path": A_PATH,
                "content": "print('x')\n",
            },
            "mutated_paths": (A_PATH,),
            "cwd": "/repo",
        },
    )
    return _event(
        "reply-1",
        3,
        "message",
        role="assistant",
        origin="agent",
        content="Fixed /repo/a.py. Done.",
        visible_text="Fixed /repo/a.py. Done.",
        source_ref={"message_id": "m1", "turn_id": "turn-1"},
    )


@pytest.mark.parametrize(
    "arm,expected_calls",
    [(AblationArm.FULL, 1), (AblationArm.NO_INTENT, 0)],
)
def test_full_calls_intent_once_and_no_intent_never(
    tmp_path, monkeypatch, arm, expected_calls
):
    calls: list = []
    _patch_resolver(monkeypatch, calls)
    session = open_session(
        _binding(tmp_path, arm=arm, semantic=_runtime_for(arm)), _context()
    )
    reply = _drive_write_and_reply(session)
    session.boundary(turn="turn-1", kind="reply", event=reply)
    assert len(calls) == expected_calls


@pytest.mark.parametrize(
    "answer,expected",
    [
        ({"verdict": "YES", "reason": "claims completion"}, 1),
        ({"verdict": "NO", "reason": "not done"}, 1),
    ],
)
def test_f6_counting_stub_is_invoked_for_a_visible_reply(
    tmp_path, monkeypatch, answer, expected
):
    from src.engine.detection.redundancy.online_policy import OnlinePolicyConfig

    calls: list = []
    _patch_resolver(monkeypatch, calls)
    f6_default = _F6(answer)
    default_session = open_session(
        _binding(tmp_path / "default", semantic=_runtime(provider=_Provider(), f6=f6_default)),
        _context(),
    )
    default_reply = _drive_write_and_reply(default_session)
    default_session.boundary(turn="turn-1", kind="reply", event=default_reply)
    assert len(f6_default.calls) == 0

    f6 = _F6(answer)
    runtime = _runtime(provider=_Provider(), f6=f6)
    session = open_session(
        _binding(tmp_path / "llm-on", semantic=runtime),
        _context(),
        policy_config=OnlinePolicyConfig(
            ablation_arm=AblationArm.FULL, enable_f6_online_llm=True
        ),
    )
    reply = _drive_write_and_reply(session)
    session.boundary(turn="turn-1", kind="reply", event=reply)
    assert len(f6.calls) == expected


def test_semantic_timeout_skips_without_hard_failure(tmp_path, monkeypatch):
    calls: list = []
    _patch_resolver(monkeypatch, calls)
    f6 = _F6()
    runtime = _runtime(
        provider=_Provider(),
        f6=f6,
        deadline=lambda: time.monotonic() - 1.0,
    )
    session = open_session(
        _binding(tmp_path, semantic=runtime), _context()
    )
    reply = _drive_write_and_reply(session)
    decided = session.boundary(
        turn="turn-1", kind="reply", event=reply
    )
    assert isinstance(decided, list)
    assert len(f6.calls) == 0
    assert len(calls) == 0


# -- 10. runner-owned session_dispatch mode --------------------------------


def _env_user(event_id: str, order: int, *, turn: str = "turn-1") -> dict:
    return {
        "op": "user",
        "event_id": event_id,
        "order": order,
        "turn": turn,
        "content": "Read /repo/a.py and tell me when it is done.",
    }


def _env_pre(
    event_id: str,
    order: int,
    attempt: str,
    call_id: str,
    tool: str,
    arguments: dict,
    *,
    turn: str = "turn-1",
    message_index: int = 0,
    facts: dict | None = None,
) -> dict:
    return {
        "op": "pre",
        "event_id": event_id,
        "order": order,
        "turn": turn,
        "attempt": attempt,
        "call_id": call_id,
        "tool": tool,
        "arguments": dict(arguments),
        "message_index": message_index,
        "facts": facts,
    }


def _env_post(
    event_id: str,
    order: int,
    call_id: str,
    facts: dict | None,
    *,
    turn: str = "turn-1",
    content: str = "line\n" * 10,
    status: str = "success",
    result_status: str = "complete",
) -> dict:
    return {
        "op": "post",
        "event_id": event_id,
        "order": order,
        "turn": turn,
        "call_id": call_id,
        "content": content,
        "status": status,
        "result_status": result_status,
        "facts": facts,
    }


def _env_ack(
    event_id: str, delivery_id: str, stages: tuple[str, ...]
) -> dict:
    return {
        "op": "ack",
        "event_id": event_id,
        "delivery_id": delivery_id,
        "stages": list(stages),
    }


def _route_session_dispatch(calls: list):
    """A fake ``session_dispatch(session, event)`` over the runner session.

    It routes the framed envelope to the real ``NativeSession`` lifecycle
    methods, so the test proves the callback owns the runner's session rather
    than a copy.  A ``boom`` op raises after the callback has begun to model a
    compute failure inside the transaction.
    """

    def session_dispatch(session, event):
        calls.append((session, dict(event)))
        op = event.get("op")
        if op == "user":
            raw = ReplayEvent(
                event_id=f"{event['event_id']}:raw",
                trace_id=session.session_id,
                order_key=(event.get("order", 0),),
                kind="message",
                role="user",
                origin="human",
                content=event.get("content", ""),
            )
            session.boundary(
                turn=event["turn"], kind="user", event=raw
            )
            return Receipt(seq=0, body={"op": "user"})
        if op == "pre":
            arguments = dict(event["arguments"])
            call = PendingCall(
                trace_id=session.session_id,
                call_id=event["call_id"],
                original_call_id=None,
                message_index=event.get("message_index", 0),
                call_index=0,
                tool_name_raw=event["tool"],
                arguments_raw=json.dumps(arguments, ensure_ascii=False),
                arguments=arguments,
                argument_status="valid",
            )
            raw = ReplayEvent(
                event_id=f"{event['event_id']}:raw",
                trace_id=session.session_id,
                order_key=(event.get("order", 0),),
                kind="tool_call",
                call_id=event["call_id"],
                tool_name_raw=event["tool"],
                arguments=arguments,
                argument_status="valid",
                cwd="/repo",
            )
            decision = session.pre(
                turn=event["turn"],
                attempt=event["attempt"],
                call=call,
                event=raw,
                facts=event.get("facts"),
            )
            payload = decision.payload
            return Receipt(
                seq=0,
                body={
                    "op": "pre",
                    "allow": decision.allow_execution,
                    "action": decision.action.value,
                    "delivery_id": (
                        payload.delivery_id if payload is not None else None
                    ),
                },
                delivery_ids=(
                    (payload.delivery_id,) if payload is not None else ()
                ),
            )
        if op == "post":
            raw = ReplayEvent(
                event_id=f"{event['event_id']}:raw",
                trace_id=session.session_id,
                order_key=(event.get("order", 0),),
                kind="tool_result",
                call_id=event["call_id"],
                content=event.get("content", ""),
                status=event.get("status", "success"),
                result_status=event.get("result_status", "complete"),
                cwd="/repo",
            )
            decisions = session.post(
                turn=event["turn"], event=raw, facts=event.get("facts")
            )
            return Receipt(
                seq=0, body={"op": "post", "decisions": len(decisions)}
            )
        if op == "ack":
            accepted = [
                session.ack(
                    event["delivery_id"],
                    stage=stage,
                    evidence_id=f"{event['delivery_id']}:{stage}",
                )
                for stage in event["stages"]
            ]
            return Receipt(
                seq=0,
                body={"op": "ack", "accepted": accepted},
                delivery_ids=(event["delivery_id"],),
            )
        if op == "boom":
            raise RuntimeError("injected compute failure")
        raise ValueError(f"unknown op {op!r}")

    return session_dispatch


def test_session_dispatch_uses_the_runner_session_and_is_idempotent(tmp_path):
    binding = _binding(tmp_path)
    key = _key(binding)
    calls: list = []
    serve_run(
        tmp_path,
        {key: binding},
        owner="owner-1",
        session_dispatch=_route_session_dispatch(calls),
    )
    try:
        run = run_for(tmp_path)
        assert run is not None
        session = run.session_for(key)

        # One known simple lifecycle event through the real transport.
        first = submit(
            tmp_path, HOST, _env_user("user-1", 0), timeout_ms=2000
        )
        assert first.body == {"op": "user"}
        assert len(calls) == 1
        # The callback received the very session the runner owns.
        assert calls[0][0] is session
        assert calls[0][0] is run.session_for(key)

        # A repeated envelope is processed exactly once.
        replay = submit(
            tmp_path, HOST, _env_user("user-1", 0), timeout_ms=2000
        )
        assert replay.body == first.body
        assert replay.seq == first.seq
        assert len(calls) == 1

        # A first read is allowed, then a duplicate is a deniable block.
        r1_call = _call("r1", "Read", dict(READ_INPUT))
        r1_post_facts = {
            **_result_facts(r1_call, "actor-1"),
            "call_succeeded": True,
            "tool_name": "Read",
            "tool_input": dict(READ_INPUT),
            "mutated_paths": (),
            "cwd": "/repo",
        }
        submit(
            tmp_path,
            HOST,
            _env_pre("e-r1-pre", 1, "attempt-r1", "r1", "Read", READ_INPUT),
            timeout_ms=2000,
        )
        submit(
            tmp_path,
            HOST,
            _env_post("e-r1-post", 2, "r1", r1_post_facts),
            timeout_ms=2000,
        )
        denial = submit(
            tmp_path,
            HOST,
            _env_pre(
                "e-r2-pre",
                3,
                "attempt-r2",
                "r2",
                "Read",
                READ_INPUT,
                message_index=1,
                facts=_proof_facts("attempt-r1"),
            ),
            timeout_ms=2000,
        )
        assert denial.body["allow"] is False
        delivery_id = denial.body["delivery_id"]
        assert delivery_id

        # The host refused before dispatch: settle the denied attempt.
        submit(
            tmp_path,
            HOST,
            _env_post(
                "e-r2-denied",
                4,
                "r2",
                {"call_succeeded": False},
                content="permission denied",
                status="error",
            ),
            timeout_ms=2000,
        )

        # Accepted confirmations fold atomically into the same outer commit.
        acknowledgement = submit(
            tmp_path,
            HOST,
            _env_ack(
                "e-r2-ack",
                delivery_id,
                ("written", "host_applied", "model_visible"),
            ),
            timeout_ms=2000,
        )
        assert acknowledgement.body["accepted"] == [True, True, True]
        assert run.store.ack_stages(key, delivery_id) == (
            "written",
            "host_applied",
            "model_visible",
        )
        assert delivery_id in session.governor.effective_blocks

        # The repeat is a pure replay: no callback, no re-confirmation.
        before_replay = len(calls)
        replay_ack = submit(
            tmp_path,
            HOST,
            _env_ack(
                "e-r2-ack",
                delivery_id,
                ("written", "host_applied", "model_visible"),
            ),
            timeout_ms=2000,
        )
        assert replay_ack.body == acknowledgement.body
        assert len(calls) == before_replay
        assert run.store.ack_stages(key, delivery_id) == (
            "written",
            "host_applied",
            "model_visible",
        )

        # The runner finish sees the observed facts once.
        result, summary = run.finish()
        assert summary is not None
        assert result is not None
        assert run.finish_calls[key] == 1
        assert any(
            item.enforced and item.delivered
            for item in binding.ledger.behavior_events
        )
    finally:
        stop_run(tmp_path)


def test_session_dispatch_failure_poisons_trajectory_and_shared_ledger(
    tmp_path,
):
    ledger = _ledger()
    b1 = _binding(tmp_path, actor="actor-1", ledger=ledger)
    b2 = _binding(tmp_path, actor="actor-2", ledger=ledger)
    key1, key2 = _key(b1), _key(b2)
    calls: list = []
    serve_run(
        tmp_path,
        {key1: b1, key2: b2},
        owner="owner-1",
        session_dispatch=_route_session_dispatch(calls),
    )
    try:
        run = run_for(tmp_path)
        assert run is not None

        committed = submit(
            tmp_path,
            HOST,
            {
                **_env_user("u-1", 0),
                "actor": "actor-1",
            },
            timeout_ms=2000,
        )
        assert committed.body == {"op": "user"}
        assert run.store.session(key1)["last_seq"] == 1

        # The callback begins, then compute fails: the sample is abnormal.
        with pytest.raises(InstrumentationFailed) as boom:
            submit(
                tmp_path,
                HOST,
                {"op": "boom", "event_id": "boom-1", "actor": "actor-1"},
                timeout_ms=2000,
            )
        assert boom.value.reason == "trajectory_aborted"

        # No success receipt survived and the cell settled cleanly.
        assert key1 in run.aborted_keys
        assert id(ledger) in run.aborted_ledgers
        assert run.store.session(key1)["last_seq"] == 1
        assert run.store.session(key1)["status"] == "live"

        # The polluted trajectory is rejected from here on...
        with pytest.raises(InstrumentationFailed) as same_trajectory:
            submit(
                tmp_path,
                HOST,
                {**_env_user("u-2", 1), "actor": "actor-1"},
                timeout_ms=2000,
            )
        assert same_trajectory.value.reason == "trajectory_aborted"

        # ...and so is another actor that shares the same ledger.
        with pytest.raises(InstrumentationFailed) as shared_ledger:
            submit(
                tmp_path,
                HOST,
                {**_env_user("u-3", 2), "actor": "actor-2"},
                timeout_ms=2000,
            )
        assert shared_ledger.value.reason == "trajectory_aborted"
        # The shared-ledger actor was refused before any write existed.
        assert run.store.session(key2) is None

        # Finish must not successfully emit the poisoned trajectory.
        with pytest.raises(TrajectoryAborted):
            run.finish()
    finally:
        stop_run(tmp_path)


def test_session_dispatch_pre_callback_conflicts_keep_existing_handling(
    tmp_path,
):
    binding = _binding(tmp_path)
    key = _key(binding)
    calls: list = []
    serve_run(
        tmp_path,
        {key: binding},
        owner="owner-1",
        session_dispatch=_route_session_dispatch(calls),
    )
    try:
        run = run_for(tmp_path)
        assert run is not None
        envelope = {**_env_user("u-1", 0), "digest": "d1"}
        first = submit(tmp_path, HOST, envelope, timeout_ms=2000)
        assert first.body == {"op": "user"}
        assert len(calls) == 1

        # A digest conflict is rejected before the callback starts and does
        # not poison the sample.
        with pytest.raises(InstrumentationFailed) as conflict:
            submit(
                tmp_path,
                HOST,
                {**envelope, "digest": "d2"},
                timeout_ms=2000,
            )
        assert conflict.value.reason == "event_id_conflict"
        assert len(calls) == 1
        assert not run.aborted_keys
        assert not run.aborted_ledgers

        # An old-frame routing rejection keeps the existing error handling.
        with pytest.raises(InstrumentationFailed) as routing:
            submit(
                tmp_path,
                "unknown_host",
                {"event_id": "x", "digest": "d"},
                timeout_ms=2000,
            )
        assert routing.value.reason == "unknown_host"
        assert not run.aborted_keys
        assert not run.aborted_ledgers

        # A later distinct event still commits normally.
        later = submit(
            tmp_path, HOST, _env_user("u-2", 1), timeout_ms=2000
        )
        assert later.body == {"op": "user"}
        assert len(calls) == 2
    finally:
        stop_run(tmp_path)


def test_session_dispatch_never_opens_an_inner_sqlite_write_lock(tmp_path):
    binding = _binding(tmp_path)
    key = _key(binding)
    calls: list = []
    serve_run(
        tmp_path,
        {key: binding},
        owner="owner-1",
        session_dispatch=_route_session_dispatch(calls),
    )
    try:
        run = run_for(tmp_path)
        assert run is not None
        session = run.session_for(key)
        # The runner session dedups in-process; it never reuses the durable
        # cell that would reopen BEGIN IMMEDIATE under the outer lock.
        assert isinstance(session._transaction, MemoryTransaction)
        assert not isinstance(session._transaction, _EngineTransaction)

        # Only the runner's outer transaction may touch SQLite.
        store = run.store
        original = store.transact
        calls_to_store = {"n": 0}

        def counting(*args, **kwargs):
            calls_to_store["n"] += 1
            return original(*args, **kwargs)

        store.transact = counting  # type: ignore[method-assign]
        started = time.monotonic()
        submit(
            tmp_path, HOST, _env_user("u-1", 0), timeout_ms=2000
        )
        elapsed = time.monotonic() - started

        assert calls_to_store["n"] == 1
        # A nested BEGIN IMMEDIATE would block for the 5 s busy timeout.
        assert elapsed < 2.0
    finally:
        stop_run(tmp_path)


def test_native_run_requires_exactly_one_dispatch_mode(tmp_path):
    binding = _binding(tmp_path)
    key = _key(binding)
    calls: list = []
    with pytest.raises(ValueError):
        NativeRun(
            tmp_path,
            {key: binding},
            _dispatch_recorder(calls),
            owner="owner-1",
            session_dispatch=_route_session_dispatch([]),
        )
    with pytest.raises(ValueError):
        NativeRun(tmp_path, {key: binding}, owner="owner-1")


def test_default_context_never_falls_back_to_claude_for_non_claude_hosts(tmp_path):
    from src.engine.agent_adapters.codex import _DIRECT_GRAPH_CONTEXT as CODEX_CTX
    from src.engine.agent_adapters.dsh import _DIRECT_GRAPH_CONTEXT as DSH_CTX
    from src.harness.native_session import _default_context

    dsh_binding = Binding(
        scope=("dsh", "run-1", "sess-dsh", "actor-1", 0),
        version="0.2.3-alpha.3",
        arm=AblationArm.FULL,
        revision=POLICY_REVISION,
        ledger=TrajectoryLedger(task_id="t", harness="dsh", model_id="m"),
        audit_path=tmp_path / "dsh-audit.jsonl",
        semantic=None,
        capabilities=frozenset({"pre_tool_deny"}),
        path_platform="windows",
    )
    dsh_ctx = _default_context(dsh_binding)
    assert dsh_ctx.dialect.source_ref_type == "dsh_hook"
    assert dsh_ctx.dialect.tool_call_ref_type == "dsh_tool_use"
    dsh_call = PendingCall(
        trace_id="sess-dsh",
        call_id="c-dsh",
        original_call_id="c-dsh",
        message_index=0,
        call_index=0,
        tool_name_raw="Bash",
        arguments_raw='{"command": "cat a.py"}',
        arguments={"command": "cat a.py"},
        argument_status="valid",
        source_ref={"rq4_live_host": "claude"},
    )
    dsh_event = ReplayEvent(
        event_id="e-dsh",
        trace_id="sess-dsh",
        order_key=(0,),
        kind="tool_call",
        call_id="c-dsh",
        cwd="C:/repo",
    )
    adapted_dsh = dsh_ctx.adapt_call(dsh_call, dsh_event)
    assert ("rq4_live_host", "dsh") in adapted_dsh.extra_facts
    assert ("rq4_live_host", "claude") not in adapted_dsh.extra_facts
    assert adapted_dsh == DSH_CTX.adapt_call(dsh_call, dsh_event)

    codex_binding = Binding(
        scope=("codex", "run-1", "sess-codex", "actor-1", 0),
        version="0.160.0",
        arm=AblationArm.FULL,
        revision=POLICY_REVISION,
        ledger=TrajectoryLedger(task_id="t", harness="codex", model_id="m"),
        audit_path=tmp_path / "codex-audit.jsonl",
        semantic=None,
        capabilities=frozenset({"pre_tool_deny"}),
        path_platform="windows",
    )
    codex_ctx = _default_context(codex_binding)
    assert codex_ctx.dialect.source_ref_type == "codex_hook"
    assert codex_ctx.dialect.tool_call_ref_type == "codex_tool_use"
    codex_call = PendingCall(
        trace_id="sess-codex",
        call_id="c-codex",
        original_call_id="c-codex",
        message_index=0,
        call_index=0,
        tool_name_raw="exec_command",
        arguments_raw='{"cmd": "cat a.py"}',
        arguments={"cmd": "cat a.py"},
        argument_status="valid",
    )
    codex_event = ReplayEvent(
        event_id="e-codex",
        trace_id="sess-codex",
        order_key=(0,),
        kind="tool_call",
        call_id="c-codex",
        cwd="C:/repo",
    )
    assert codex_ctx.adapt_call(codex_call, codex_event) == CODEX_CTX.adapt_call(
        codex_call, codex_event
    )

    opencode_win = Binding(
        scope=("opencode", "run-1", "sess-oc", "actor-1", 0),
        version="2.1.2",
        arm=AblationArm.FULL,
        revision=POLICY_REVISION,
        ledger=TrajectoryLedger(task_id="t", harness="opencode", model_id="m"),
        audit_path=tmp_path / "oc-win-audit.jsonl",
        semantic=None,
        capabilities=frozenset({"pre_tool_deny"}),
        path_platform="windows",
    )
    opencode_posix = Binding(
        scope=("opencode", "run-1", "sess-oc", "actor-1", 0),
        version="2.1.2",
        arm=AblationArm.FULL,
        revision=POLICY_REVISION,
        ledger=TrajectoryLedger(task_id="t", harness="opencode", model_id="m"),
        audit_path=tmp_path / "oc-posix-audit.jsonl",
        semantic=None,
        capabilities=frozenset({"pre_tool_deny"}),
        path_platform="posix",
    )
    from src.engine.agent_adapters.opencode import _graph_context as oc_graph_context

    oc_win_ctx = _default_context(opencode_win)
    oc_posix_ctx = _default_context(opencode_posix)
    assert oc_win_ctx.dialect.source_ref_type == "opencode_hook"
    assert oc_win_ctx.dialect.tool_call_ref_type == "opencode_tool_use"
    oc_call = PendingCall(
        trace_id="sess-oc",
        call_id="c-oc",
        original_call_id="c-oc",
        message_index=0,
        call_index=0,
        tool_name_raw="read",
        arguments_raw=r'{"filePath": "C:\\Repo\\App.py"}',
        arguments={"filePath": r"C:\Repo\App.py"},
        argument_status="valid",
    )
    oc_event = ReplayEvent(
        event_id="e-oc",
        trace_id="sess-oc",
        order_key=(0,),
        kind="tool_call",
        call_id="c-oc",
        cwd="C:/Repo",
    )
    win_adapted = oc_win_ctx.adapt_call(oc_call, oc_event)
    posix_adapted = oc_posix_ctx.adapt_call(oc_call, oc_event)
    assert win_adapted == oc_graph_context("windows").adapt_call(oc_call, oc_event)
    assert posix_adapted == oc_graph_context("posix").adapt_call(oc_call, oc_event)
    assert win_adapted.provider == "entire-opencode"
    assert posix_adapted.provider == "entire-opencode"
    # Verify binding.path_platform is forwarded into trace_context["path_platform"].
    from src.harness import native_session as ns_mod
    seen_platforms: list[str] = []
    real_adapt = ns_mod.adapt_call

    def spy_adapt(call, trace_ctx, *, cwd=None):
        seen_platforms.append(trace_ctx["path_platform"])
        return real_adapt(call, trace_ctx, cwd=cwd)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ns_mod, "adapt_call", spy_adapt)
        _default_context(opencode_win).adapt_call(oc_call, oc_event)
        _default_context(opencode_posix).adapt_call(oc_call, oc_event)
    assert seen_platforms == ["windows", "posix"]

    unknown_binding = Binding(
        scope=("unknown_host", "run-1", "sess-u", "actor-1", 0),
        version="1.0.0",
        arm=AblationArm.FULL,
        revision=POLICY_REVISION,
        ledger=TrajectoryLedger(task_id="t", harness="unknown_host", model_id="m"),
        audit_path=tmp_path / "u-audit.jsonl",
        semantic=None,
        capabilities=frozenset(),
        path_platform="posix",
    )
    with pytest.raises(ValueError, match="unknown_host"):
        _default_context(unknown_binding)


def test_experiment_locked_versions_rejects_codex_0171():
    from src.engine.agent_adapters.harness_identity import (
        EXPERIMENT_LOCKED_HARNESS_VERSIONS,
        supports_experiment_harness_version,
    )

    assert dict(EXPERIMENT_LOCKED_HARNESS_VERSIONS) == {
        "claude": frozenset({"2.1.335.0"}),
        "codex": frozenset({"0.160.0"}),
        "opencode": frozenset({"2.1.2"}),
        "dsh": frozenset({"0.2.3-alpha.3"}),
    }
    assert supports_experiment_harness_version("codex", "0.160.0") is True
    assert supports_experiment_harness_version("codex", "0.171.0") is False
    assert supports_experiment_harness_version("claude_code", "2.1.335.0") is True
    assert supports_experiment_harness_version("opencode", "2.1.2") is True
    assert supports_experiment_harness_version("dsh", "0.2.3-alpha.3") is True
