"""C44: the native delivery matrix across all four host identities.

Every case is offline.  The session is the shared C32 ``NativeSession``; the
host label only selects the native tool spelling and capability set so the
same delivery contract is exercised for Claude Code, Codex, OpenCode and DSH.
The semantic tiers are counting doubles, the receipt store is the in-memory
C31 cell and no real model, host session, network or raw trajectory is used.

The four delivery stages are verified independently:

* ``proposed``     -- the decision issued one delivery id, nothing was acked;
* ``written``      -- complete output was flushed, adoption is still unknown;
* ``host_applied`` -- the host adopted the refusal, the model has not seen it;
* ``model_visible``-- all three receipts converge, so the refusal is effective.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from src.engine.agent_adapters.claude_online import CLAUDE_NATIVE_CAPABILITIES
from src.engine.agent_adapters.codex import CODEX_NATIVE_CAPABILITIES
from src.engine.agent_adapters.dsh import DSH_NATIVE_CAPABILITIES
from src.engine.agent_adapters.native_session import Binding, open_session
from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.agent_adapters.opencode import OPENCODE_NATIVE_CAPABILITIES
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
from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
from src.engine.modeling.observation.records import (
    PendingCall,
    ReplayEvent,
    TraceBundle,
)

CWD = "D:/repo"
FILE = "D:/repo/a.py"
TARGET = FILE.casefold()
# host -> locked harness version (J7), matched exactly by the metering entries
HOST_VERSIONS = {
    "claude_code": "2.1.335.0",
    "codex": "0.160.0",
    "opencode": "2.1.2",
    "dsh": "0.2.3-alpha.3",
}

# host -> (session, native read tool, read arguments, capabilities)
HOSTS = {
    "claude_code": (
        "sess-claude",
        "Read",
        {"file_path": FILE},
        CLAUDE_NATIVE_CAPABILITIES,
    ),
    "codex": (
        "sess-codex",
        "read_file",
        {"path": FILE},
        CODEX_NATIVE_CAPABILITIES,
    ),
    "opencode": (
        "sess-opencode",
        "read",
        {"path": FILE},
        OPENCODE_NATIVE_CAPABILITIES,
    ),
    "dsh": (
        "sess-dsh",
        "read",
        {"path": FILE},
        DSH_NATIVE_CAPABILITIES,
    ),
}

WRITE_TOOL = {
    "claude_code": ("Write", {"file_path": FILE, "content": "x\n"}),
    "codex": ("Write", {"path": FILE, "content": "x\n"}),
    "opencode": ("write", {"path": FILE, "content": "x\n"}),
    "dsh": ("write", {"path": FILE, "content": "x\n"}),
}

HOST_IDS = tuple(HOSTS)
STAGES = ("proposed", "written", "host_applied", "model_visible")


class _Provider:
    """A counting intent-provider double with an observable transport."""

    is_available = True
    _model = "deepseek-chat"

    def __init__(self) -> None:
        self.transport = object()
        self.calls: list[object] = []


class _Verifier:
    """A counting F.6 verifier double with a model identity."""

    model_id = "deepseek-flash"

    def __init__(self) -> None:
        self.transport = object()
        self.calls: list[object] = []

    def __call__(self, candidate: object) -> dict[str, str]:
        self.calls.append(candidate)
        return {"verdict": "NO", "reason": "no completion claim"}


def _runtime(
    *,
    provider: _Provider | None = None,
    verifier: _Verifier | None = None,
) -> SemanticRuntime:
    return SemanticRuntime(
        provider,
        verifier,
        "deepseek-chat" if provider is not None else None,
        "deepseek-flash" if verifier is not None else None,
        POLICY_REVISION,
        lambda: time.monotonic() + 60.0,
        lambda row: None,
        lambda: "attempt",
        True,
    )


def _runtime_for(arm: AblationArm) -> SemanticRuntime | None:
    if arm is AblationArm.VANILLA:
        return None
    if arm is AblationArm.NO_INTENT:
        return _runtime(provider=None, verifier=_Verifier())
    if arm is AblationArm.NO_INEFF:
        return _runtime(provider=_Provider(), verifier=None)
    return _runtime(provider=_Provider(), verifier=_Verifier())


def _ledger(host: str) -> TrajectoryLedger:
    return TrajectoryLedger(task_id="receipts", harness=host, model_id="main")


def _binding(
    tmp_path: Path,
    host: str,
    *,
    arm: AblationArm = AblationArm.FULL,
    actor: str | None = None,
    ledger: TrajectoryLedger | None = None,
) -> Binding:
    session, _tool, _args, capabilities = HOSTS[host]
    return Binding(
        scope=(host, f"run-{host}", session, actor or f"actor-{host}", 0),
        version=HOST_VERSIONS[host],
        arm=arm,
        revision=POLICY_REVISION,
        ledger=ledger if ledger is not None else _ledger(host),
        audit_path=tmp_path / f"audit-{host}-{arm.value}.jsonl",
        semantic=_runtime_for(arm),
        capabilities=frozenset(capabilities),
        path_platform="windows",
    )


def _context(host: str):
    session = HOSTS[host][0]
    trace = TraceBundle(
        trace_id=session,
        source="github",
        channel="test",
        dialect="entire-claude",
        cwd=CWD,
        path_platform="windows",
    )
    return offline_graph_context(trace)


def _call(
    host: str,
    call_id: str,
    tool: str,
    arguments: dict,
    *,
    message_index: int = 0,
) -> PendingCall:
    return PendingCall(
        trace_id=HOSTS[host][0],
        call_id=call_id,
        original_call_id=None,
        message_index=message_index,
        call_index=0,
        tool_name_raw=tool,
        arguments_raw=json.dumps(arguments, ensure_ascii=False),
        arguments=dict(arguments),
        argument_status="valid",
    )


def _read_event(host: str, event_id: str, order: int, call_id: str):
    tool, arguments = _read_args(host)
    return ReplayEvent(
        event_id=event_id,
        trace_id=HOSTS[host][0],
        order_key=(order,),
        kind="tool_call",
        call_id=call_id,
        tool_name_raw=tool,
        arguments=dict(arguments),
        argument_status="valid",
        cwd=CWD,
    )


def _flags() -> dict[str, bool]:
    return {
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


def _proof_facts(producer: str) -> dict:
    return {
        "target": TARGET,
        "selector": "read",
        "operation": "file_read",
        "producer": producer,
        "required": [[0, 9]],
        "source_id": "receipts-source",
        "flags": _flags(),
        "is_final_deliverable": False,
        "cwd": CWD,
    }


def _result_facts(call: PendingCall, actor: str) -> dict:
    return {
        "target": TARGET,
        "selector": "read",
        "operation": "file_read",
        "digest": canonical_request_digest(call),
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
        "source_id": "receipts-source",
    }


def _read_args(host: str) -> tuple[str, dict]:
    _session, tool, arguments, _caps = HOSTS[host]
    return tool, arguments


def _drive_first_read(session, host: str) -> None:
    tool, arguments = _read_args(host)
    call = _call(host, "call-0", tool, arguments)
    assert session.pre(
        turn="turn-1",
        attempt="call-0",
        call=call,
        event=_read_event(host, "call-0-event", 1, "call-0"),
        facts=None,
    ).allow_execution is True
    session.post(
        turn="turn-1",
        event=ReplayEvent(
            event_id="call-0-result",
            trace_id=HOSTS[host][0],
            order_key=(2,),
            kind="tool_result",
            call_id="call-0",
            content="line\n" * 10,
            status="success",
            result_status="complete",
            cwd=CWD,
        ),
        facts={
            **_result_facts(call, session.scope[3]),
            "call_succeeded": True,
            "tool_name": tool,
            "tool_input": dict(arguments),
            "mutated_paths": (),
            "cwd": CWD,
        },
    )


def _second_read(host: str):
    tool, arguments = _read_args(host)
    call = _call(host, "call-1", tool, arguments, message_index=1)
    return call, _read_event(host, "call-1-event", 3, "call-1")


def _issue_denial(session, host: str):
    _drive_first_read(session, host)
    call, event = _second_read(host)
    decision = session.pre(
        turn="turn-1",
        attempt="call-1",
        call=call,
        event=event,
        facts=_proof_facts("call-0"),
    )
    assert decision.allow_execution is False
    assert decision.payload is not None
    delivery_id = decision.payload.delivery_id
    session.post(
        turn="turn-1",
        event=ReplayEvent(
            event_id="call-1-denied",
            trace_id=HOSTS[host][0],
            order_key=(4,),
            kind="tool_result",
            call_id="call-1",
            content="permission denied",
            status="error",
            result_status="complete",
            cwd=CWD,
        ),
        facts={"call_succeeded": False, "denied": True, "cwd": CWD},
    )
    return decision, delivery_id


# ---------------------------------------------------------------------------
# 1. The four-stage delivery matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("host", HOST_IDS)
@pytest.mark.parametrize("stage", STAGES)
def test_delivery_matrix(tmp_path: Path, host: str, stage: str) -> None:
    binding = _binding(tmp_path, host)
    session = open_session(binding, _context(host))
    _decision, delivery_id = _issue_denial(session, host)

    governor = session.governor
    state = governor._deliveries[delivery_id]
    assert state.delivery_id == delivery_id

    if stage == "proposed":
        assert state.receipts == {}
        assert state.audit.written_at is None
        assert governor.settled_denials == frozenset()
        assert governor.effective_blocks == frozenset()
    elif stage == "written":
        assert session.ack(
            delivery_id, stage="written", evidence_id="w1"
        ) is True
        assert set(state.receipts) == {"written"}
        assert state.audit.host_applied_at is None
        assert governor.settled_denials == frozenset()
        assert governor.effective_blocks == frozenset()
    elif stage == "host_applied":
        assert session.ack(
            delivery_id, stage="written", evidence_id="w1"
        )
        assert session.ack(
            delivery_id, stage="host_applied", evidence_id="h1"
        )
        assert set(state.receipts) == {"written", "host_applied"}
        # Adopted and proven unexecuted, but not yet visible to the model.
        assert delivery_id in governor.settled_denials
        assert governor.effective_blocks == frozenset()
    else:
        assert session.ack(
            delivery_id, stage="written", evidence_id="w1"
        )
        assert session.ack(
            delivery_id, stage="host_applied", evidence_id="h1"
        )
        assert session.ack(
            delivery_id, stage="model_visible", evidence_id="m1"
        )
        assert set(state.receipts) == {
            "written",
            "host_applied",
            "model_visible",
        }
        assert governor.effective_blocks == frozenset({delivery_id})
        enforced = [
            item
            for item in binding.ledger.behavior_events
            if item.stage == "pre" and item.delivered and item.enforced
        ]
        assert len(enforced) == 1

    # A replay of the same request is the same decision: no new delivery, no
    # extra isolated sample and no physical model request.
    deliveries_before = len(governor._deliveries)
    replay_call, replay_event = _second_read(host)
    replay = session.pre(
        turn="turn-1",
        attempt="call-1",
        call=replay_call,
        event=replay_event,
        facts=_proof_facts("call-0"),
    )
    assert replay.payload.delivery_id == delivery_id
    assert len(governor._deliveries) == deliveries_before
    assert len(governor.isolated_samples) == 0
    assert len(binding.ledger.raw_usages) == 0


# ---------------------------------------------------------------------------
# 2. Unknown is a gap; a foreign scope is an explicit error
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("host", HOST_IDS)
def test_unknown_is_a_gap_and_foreign_is_an_error(
    tmp_path: Path, host: str
) -> None:
    session = open_session(_binding(tmp_path, host), _context(host))
    _drive_first_read(session, host)
    call, event = _second_read(host)

    observed = session.pre(
        turn="turn-1",
        attempt="call-1",
        call=call,
        event=event,
        facts=None,
    )
    assert observed.allow_execution is True
    assert observed.payload is None
    assert any(gap["gap"] == "facts_missing" for gap in session.gaps)

    foreign = ReplayEvent(
        event_id="foreign-event",
        trace_id="sess-foreign",
        order_key=(9,),
        kind="tool_call",
        call_id="foreign",
        tool_name_raw="Read",
        arguments={"file_path": FILE},
        argument_status="valid",
        cwd=CWD,
    )
    with pytest.raises(ValueError, match="foreign_session"):
        session.pre(
            turn="turn-1",
            attempt="foreign",
            call=call,
            event=foreign,
            facts=None,
        )


# ---------------------------------------------------------------------------
# 3. Every ablation arm is admitted for every host
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("host", HOST_IDS)
@pytest.mark.parametrize("arm", list(AblationArm))
def test_seven_arms_are_configurable(
    tmp_path: Path, host: str, arm: AblationArm
) -> None:
    session = open_session(
        _binding(tmp_path, host, arm=arm), _context(host)
    )
    assert session.arm is arm
    assert session.binding.arm is arm
    assert session.scope[:4] == (
        host,
        f"run-{host}",
        HOSTS[host][0],
        f"actor-{host}",
    )


def _patch_resolver(monkeypatch: pytest.MonkeyPatch, calls: list) -> None:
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


def _drive_write_and_reply(session, host: str) -> ReplayEvent:
    prompt = ReplayEvent(
        event_id="prompt-1",
        trace_id=HOSTS[host][0],
        order_key=(0,),
        kind="message",
        role="user",
        origin="human",
        content="Read the file, fix it and tell me when done.",
    )
    assert session.boundary(turn="turn-1", kind="user", event=prompt) == []

    tool, arguments = WRITE_TOOL[host]
    call = _call(host, "write-1", tool, arguments)
    event = ReplayEvent(
        event_id="write-1-event",
        trace_id=HOSTS[host][0],
        order_key=(1,),
        kind="tool_call",
        call_id="write-1",
        tool_name_raw=tool,
        arguments=dict(arguments),
        argument_status="valid",
        cwd=CWD,
    )
    assert session.pre(
        turn="turn-1",
        attempt="write-1",
        call=call,
        event=event,
        facts=None,
    ).allow_execution is True
    session.post(
        turn="turn-1",
        event=ReplayEvent(
            event_id="write-1-result",
            trace_id=HOSTS[host][0],
            order_key=(2,),
            kind="tool_result",
            call_id="write-1",
            content="ok",
            status="success",
            result_status="complete",
            cwd=CWD,
        ),
        facts={
            "call_succeeded": True,
            "tool_name": tool,
            "tool_input": dict(arguments),
            "mutated_paths": (FILE,),
            "cwd": CWD,
        },
    )
    return ReplayEvent(
        event_id="reply-1",
        trace_id=HOSTS[host][0],
        order_key=(3,),
        kind="message",
        role="assistant",
        origin="agent",
        content="Fixed the file. Done.",
        visible_text="Fixed the file. Done.",
        source_ref={"message_id": "m1", "turn_id": "turn-1"},
    )


@pytest.mark.parametrize("host", HOST_IDS)
@pytest.mark.parametrize(
    "arm,expected_calls",
    [(AblationArm.FULL, 1), (AblationArm.NO_INTENT, 0)],
)
def test_intent_stub_counts_by_arm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    host: str,
    arm: AblationArm,
    expected_calls: int,
) -> None:
    calls: list = []
    _patch_resolver(monkeypatch, calls)
    session = open_session(
        _binding(tmp_path, host, arm=arm), _context(host)
    )
    reply = _drive_write_and_reply(session, host)
    session.boundary(turn="turn-1", kind="reply", event=reply)
    assert len(calls) == expected_calls


# ---------------------------------------------------------------------------
# 4. Reminder arms: NO_BLOCK once, NO_REMIND never
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("host", HOST_IDS)
@pytest.mark.parametrize(
    "arm,expected",
    [(AblationArm.NO_BLOCK, 1), (AblationArm.NO_REMIND, 0)],
)
def test_reminder_counts_by_arm(
    tmp_path: Path,
    host: str,
    arm: AblationArm,
    expected: int,
) -> None:
    session = open_session(
        _binding(tmp_path, host, arm=arm), _context(host)
    )
    _drive_first_read(session, host)
    call, event = _second_read(host)
    decision = session.pre(
        turn="turn-1",
        attempt="call-1",
        call=call,
        event=event,
        facts=_proof_facts("call-0"),
    )

    queued = 0
    if decision.payload is not None:
        if session.queue_once(decision):
            queued += 1
        # An unconfirmed rental is never blindly re-sent.
        assert session.queue_once(decision) is False
    assert queued == expected
    assert len(session.pending_deliveries) == expected
    if arm is AblationArm.NO_REMIND:
        assert decision.action is not InterventionAction.REMIND_POST
    else:
        assert decision.action is InterventionAction.REMIND_POST

    # Turn end expires every unconfirmed reminder; nothing is delivered late.
    session.boundary(turn="turn-1", kind="turn_end")
    assert session.pending_deliveries == ()


# ---------------------------------------------------------------------------
# 5. Restart recovery never splices across arms or actors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("host", HOST_IDS)
def test_restart_does_not_splice_across_arms_or_actors(
    tmp_path: Path, host: str
) -> None:
    ledger = _ledger(host)
    full = open_session(
        _binding(tmp_path, host, ledger=ledger), _context(host)
    )
    _decision, delivery_id = _issue_denial(full, host)

    no_intent = open_session(
        _binding(
            tmp_path,
            host,
            arm=AblationArm.NO_INTENT,
            ledger=ledger,
        ),
        _context(host),
    )
    assert no_intent.ack(
        delivery_id, stage="written", evidence_id="w1"
    ) is False
    assert delivery_id not in no_intent.governor._deliveries

    other_actor = open_session(
        _binding(
            tmp_path,
            host,
            actor="actor-helper",
            ledger=ledger,
        ),
        _context(host),
    )
    assert other_actor.ack(
        delivery_id, stage="written", evidence_id="w1"
    ) is False
    assert delivery_id not in other_actor.governor._deliveries
