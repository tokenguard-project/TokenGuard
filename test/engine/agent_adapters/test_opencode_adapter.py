"""Tests for the OpenCode V2.1.2 pure-native plugin adapter and IPC bridge.

Every case is synthetic and offline.  The host frames use only the field
projection the approved C40 TypeScript plugin performs, and no real model,
network endpoint, host session or raw trajectory is touched.

The adapter has two surfaces:

* ``handle_event`` keeps the in-process test surface;
* ``handle_bound`` is the C32 runner dispatch and returns a C31 ``Receipt``.

Both share one dispatch implementation, so a prediction, a permission answer
and a terminal result are correlated by ``session_id`` + ``message_id`` +
``call_id`` and never by an invented transport sequence.
"""

from __future__ import annotations

import io
import json
import time

import pytest

import src.engine.detection.redundancy.online_engine as online_engine
from src.engine.agent_adapters.contracts import AgentAdapterContractError
from src.engine.agent_adapters.native_session import Binding
from src.engine.agent_adapters.opencode import (
    OPENCODE_NATIVE_CAPABILITIES,
    OPENCODE_V1_FORBIDDEN_EVENTS,
    OPENCODE_V2_EVENTS,
    OpenCodeOnlineBridge,
    parse_opencode_v2_event,
    to_pending_call_and_event,
)
from src.engine.balance.online_proof import canonical_request_digest
from src.engine.detection.redundancy.judge import RedundancyVerdict
from src.engine.detection.redundancy.online_governor import (
    GovernanceAuditRecord,
    GovernanceDecision,
    OnlineGovernor,
)
from src.engine.detection.redundancy.online_policy import (
    AblationArm,
    BehaviorMajorClass,
    InterventionAction,
    OnlineDeliveryPayload,
)
from src.engine.detection.redundancy.online_runtime import (
    POLICY_REVISION,
    SemanticRuntime,
)
from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
from src.harness.opencode_v2_bridge import serve_ndjson_stream
from src.harness.receipt_store import Receipt

SESSION = "opencode-native-session"
AGENT = "build"
MSG = "msg-1"
CALL = "call-1"
CWD = "/repo"
FILE = "/repo/a.py"
OTHER = "/repo/b.py"


# -- synthetic semantic bundle (no model request) ---------------------------


class _IntentProvider:
    """A counting analysis provider double with an observable transport."""

    is_available = True

    def __init__(self) -> None:
        self._model = "deepseek-chat"
        self.transport = object()
        self.calls: list[object] = []


class _F6Client:
    """A counting candidate verifier with a real model identity."""

    transport = object()

    def __init__(self) -> None:
        self.model_id = "deepseek-flash"
        self.calls: list[object] = []

    def __call__(self, candidate):
        self.calls.append(candidate)
        return {"verdict": "YES", "reason": "synthetic"}


def _semantic() -> SemanticRuntime:
    return SemanticRuntime(
        _IntentProvider(),
        _F6Client(),
        "deepseek-chat",
        "deepseek-flash",
        POLICY_REVISION,
        lambda: time.monotonic() + 60.0,
        lambda row: None,
        lambda: "attempt-1",
        test_only=True,
    )


def _ledger(session: str = SESSION) -> TrajectoryLedger:
    return TrajectoryLedger(
        task_id="task", harness="opencode", model_id="main"
    )


def _bridge(
    arm: str | None = None,
    *,
    semantic: SemanticRuntime | None = None,
    ledger: TrajectoryLedger | None = None,
    path_platform: str = "posix",
) -> OpenCodeOnlineBridge:
    return OpenCodeOnlineBridge(
        ablation_arm=arm,
        semantic=_semantic() if semantic is None else semantic,
        ledger=ledger,
        path_platform=path_platform,
    )


# -- C40-shaped wire builders ----------------------------------------------


def _event(
    name: str,
    *,
    session_id: str = SESSION,
    agent: str | None = AGENT,
    message_id: str | None = MSG,
    call_id: str | None = CALL,
    **fields: object,
) -> dict:
    data: dict = {"event": name, "session_id": session_id}
    if agent is not None:
        data["agent"] = agent
    if message_id is not None:
        data["message_id"] = message_id
    if call_id is not None:
        data["call_id"] = call_id
    data.update(fields)
    return data


def _before(
    *,
    message_id: str = MSG,
    call_id: str = CALL,
    tool: str = "read",
    tool_input: dict | None = None,
    **fields: object,
) -> dict:
    return _event(
        "tool/execute.before",
        message_id=message_id,
        call_id=call_id,
        tool_name=tool,
        tool_input={"filePath": FILE} if tool_input is None else tool_input,
        cwd=CWD,
        **fields,
    )


def _after(
    *,
    message_id: str = MSG,
    call_id: str = CALL,
    tool: str = "read",
    tool_input: dict | None = None,
    outcome: str = "completed",
    result: dict | None = None,
    **fields: object,
) -> dict:
    data = _event(
        "tool/execute.after",
        message_id=message_id,
        call_id=call_id,
        tool_name=tool,
        tool_input={"filePath": FILE} if tool_input is None else tool_input,
        cwd=CWD,
        outcome=outcome,
        **fields,
    )
    if outcome == "completed":
        data["result"] = {"content": "a\n"} if result is None else result
        data["is_error"] = False
    elif outcome == "error":
        data.setdefault("error", {"message": "boom"})
        data["is_error"] = True
    return data


def _permission(
    *,
    message_id: str = MSG,
    call_id: str = CALL,
    effect: str | None = None,
    source: object | None = None,
) -> dict:
    data = _event(
        "permission/evaluate",
        message_id=message_id,
        call_id=call_id,
        source=(
            {"type": "tool", "messageID": message_id, "id": call_id}
            if source is None
            else source
        ),
        action="read",
        resources={"filePath": FILE},
    )
    if effect is not None:
        data["effect"] = effect
    return data


def _prompt(
    *,
    text: str = "R",
    message_id: str = MSG,
    delivery: object | None = None,
) -> dict:
    data = _event(
        "session/prompt",
        message_id=message_id,
        call_id=None,
        prompt={"text": text},
    )
    if delivery is not None:
        data["delivery"] = delivery
    return data


def _context(
    *,
    message_id: str = MSG,
    tail_closed: bool = True,
    loss_reason: str | None = None,
) -> dict:
    data = _event(
        "session/context",
        message_id=message_id,
        call_id=None,
        source={"session": SESSION, "message": message_id},
        projection={"message_count": 0, "last_role": None},
        tail_closed=tail_closed,
    )
    if loss_reason is not None:
        data["loss_reason"] = loss_reason
    return data


def _read_events(
    bridge: OpenCodeOnlineBridge,
    call_id: str,
    *,
    message_id: str = MSG,
    tool_input: dict | None = None,
) -> None:
    """Establish one real read: before runs detection, after proves it ran."""

    assert bridge.handle_event(
        _before(call_id=call_id, message_id=message_id, tool_input=tool_input)
    ) == {"observed": True}
    assert bridge.handle_event(
        _after(call_id=call_id, message_id=message_id, tool_input=tool_input)
    ) == {"observed": True}


def _capture_pre(
    monkeypatch: pytest.MonkeyPatch,
) -> list[GovernanceDecision]:
    captured: list[GovernanceDecision] = []
    original = OnlineGovernor.handle_pre_tool_call

    def spy(self, *args, **kwargs):
        decision = original(self, *args, **kwargs)
        captured.append(decision)
        return decision

    monkeypatch.setattr(OnlineGovernor, "handle_pre_tool_call", spy)
    return captured


def _deny_decision(
    *,
    delivery_id: str = "deny-delivery",
    message: str = "This read repeats an unchanged result.",
) -> GovernanceDecision:
    audit = GovernanceAuditRecord(
        delivery_id=delivery_id,
        session_id=SESSION,
        turn_id=MSG,
        call_id=CALL,
        stage="pre",
        detected=True,
        policy_subtype="A.1",
        raw_subtype="A.1",
        policy_action="block_pre",
        balance_decision="block_first",
        allow_execution=False,
        decided_at=time.time(),
    )
    payload = OnlineDeliveryPayload(
        delivery_id=delivery_id,
        session_id=SESSION,
        call_id=CALL,
        policy_subtype="A.1",
        raw_subtype="A.1",
        major_class=BehaviorMajorClass.REDUNDANCY,
        action=InterventionAction.BLOCK_PRE,
        message=message,
        policy_revision=POLICY_REVISION,
        stage="pre",
    )
    return GovernanceDecision(
        allow_execution=False,
        action=InterventionAction.BLOCK_PRE,
        hit=None,
        balance=None,
        payload=payload,
        audit=audit,
    )


# -- 1. V1 hard gate and pinned event set -----------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "tool.execute.before",
        "tool.execute.after",
        "permission.evaluate",
        "session.context",
        "session.prompt",
        "session.end",
    ],
)
def test_v1_dotted_event_names_are_hard_rejected(name: str) -> None:
    with pytest.raises(AgentAdapterContractError) as excinfo:
        parse_opencode_v2_event(_event(name, call_id="call-v1"))

    assert excinfo.value.code == "OPENCODE_V1_UNSUPPORTED"


@pytest.mark.parametrize(
    "name", ["tool.execute.before", "tool.execute.after"]
)
def test_bridge_rejects_v1_events_without_touching_state(name: str) -> None:
    bridge = _bridge()

    with pytest.raises(AgentAdapterContractError) as excinfo:
        bridge.handle_event(_event(name, call_id="call-v1"))

    assert excinfo.value.code == "OPENCODE_V1_UNSUPPORTED"
    assert bridge._runtimes == {}


def test_v2_event_sets_are_pinned() -> None:
    assert OPENCODE_V2_EVENTS == frozenset(
        {
            "permission/evaluate",
            "tool/execute.before",
            "tool/execute.after",
            "session/context",
            "session/prompt",
            "session/end",
        }
    )
    assert "tool.execute.before" in OPENCODE_V1_FORBIDDEN_EVENTS
    assert OPENCODE_NATIVE_CAPABILITIES == frozenset(
        {"pre_tool_deny", "prompt_context"}
    )
    assert "in_flight_cancel" not in OPENCODE_NATIVE_CAPABILITIES


def test_unknown_slash_event_is_not_treated_as_v1() -> None:
    with pytest.raises(AgentAdapterContractError) as excinfo:
        parse_opencode_v2_event(_event("tool/execute.during", call_id="call-x"))

    assert excinfo.value.code == "OPENCODE_UNKNOWN_EVENT"


def test_idle_status_is_never_a_finishing_v2_event() -> None:
    # The C40 plugin observes idle at the host and never forwards it; the
    # adapter must not accept a fabricated idle event as a turn/session end.
    with pytest.raises(AgentAdapterContractError) as excinfo:
        parse_opencode_v2_event(
            _event("session/status", call_id=None, status="idle")
        )
    assert excinfo.value.code == "OPENCODE_UNKNOWN_EVENT"


# -- 2. C40 identity, outcome and structured result projection --------------


def test_parse_projects_identity_effect_prompt_delivery_and_outcome() -> None:
    ev = parse_opencode_v2_event(
        _event(
            "tool/execute.after",
            call_id="c-9",
            message_id="m-9",
            agent="plan",
            outcome="error",
            error={"message": "boom"},
            is_error=True,
            status="error",
        )
    )
    assert ev.event_name == "tool/execute.after"
    assert ev.session_id == SESSION
    assert ev.message_id == "m-9"
    assert ev.agent == "plan"
    assert ev.call_id == "c-9"
    assert ev.status == "error"
    assert ev.is_error is True
    assert ev.error_message == "boom"

    permission = parse_opencode_v2_event(
        _permission(effect="ask", message_id="m-9", call_id="c-9")
    )
    assert permission.effect == "ask"
    assert permission.source is not None
    assert permission.source["type"] == "tool"

    prompt = parse_opencode_v2_event(
        _prompt(text="R", message_id="m-2", delivery={"id": "d-1"})
    )
    assert prompt.prompt_text == "R"
    assert prompt.delivery == {"id": "d-1"}


def test_missing_call_identity_is_not_fabricated_from_a_sequence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _bridge()
    captured = _capture_pre(monkeypatch)

    assert bridge.handle_event(_before(call_id=None)) == {"observed": False}
    assert bridge.handle_event(_after(call_id=None)) == {
        "observed": False,
        "outcome": "unknown",
    }
    assert captured == []


def test_unknown_terminal_outcome_stays_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _bridge()
    _read_events(bridge, "call-0")
    seen: list[str] = []
    original = OnlineGovernor.handle_post_tool_result

    def spy(self, **kwargs):
        seen.append(kwargs["event"].status or "")
        return original(self, **kwargs)

    monkeypatch.setattr(OnlineGovernor, "handle_post_tool_result", spy)

    result = bridge.handle_event(_after(call_id="call-1", outcome="unknown"))

    assert result == {"observed": False, "outcome": "unknown"}
    assert seen == []


# -- 3. pre observation, permission lookup and C6 counter-proof ------------


def test_before_runs_detection_once_per_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _bridge()
    _read_events(bridge, "call-0")
    captured = _capture_pre(monkeypatch)

    assert bridge.handle_event(_before(call_id="call-1")) == {"observed": True}
    assert bridge.handle_event(_before(call_id="call-1")) == {"observed": True}
    # Two identical permission evaluations never predict a second time.
    bridge.handle_event(_permission(call_id="call-1"))
    bridge.handle_event(_permission(call_id="call-1"))

    assert len(captured) == 1
    assert captured[0].hit is not None
    assert captured[0].hit.subtype.policy_subtype == "A.1"


def test_permission_before_its_proposal_is_neutral(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _bridge()
    _read_events(bridge, "call-0")
    captured = _capture_pre(monkeypatch)

    assert bridge.handle_event(_permission(call_id="call-1")) == {}
    assert captured == []


def test_permission_translates_only_a_matching_allowed_denial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _bridge()
    decision = _deny_decision()

    def stub(self, **kwargs):
        return decision

    monkeypatch.setattr(OnlineGovernor, "handle_pre_tool_call", stub)

    # The proposal exists first (tool/execute.before is the observation point).
    assert bridge.handle_event(_before(call_id=CALL)) == {"observed": True}

    deny = bridge.handle_event(_permission())
    assert deny["decision"] == "deny"
    assert deny["effect"] == "deny"
    assert deny["message"].strip()
    assert deny["delivery_id"] == decision.payload.delivery_id

    # A host ``ask`` or pre-existing ``deny`` keeps its own semantics.
    assert bridge.handle_event(_permission(effect="ask")) == {}
    assert bridge.handle_event(_permission(effect="deny")) == {}

    # A permission source that conflicts with the call identity is neutral.
    assert (
        bridge.handle_event(
            _permission(
                source={"type": "tool", "messageID": "other", "id": CALL}
            )
        )
        == {}
    )
    assert (
        bridge.handle_event(
            _permission(
                source={"type": "tool", "messageID": MSG, "id": "other"}
            )
        )
        == {}
    )
    assert (
        bridge.handle_event(
            _permission(
                source={"type": "session", "messageID": MSG, "id": CALL}
            )
        )
        == {}
    )
    assert (
        bridge.handle_event(
            _permission(source={"type": "tool", "messageID": MSG})
        )
        == {}
    )


def test_permission_returns_the_private_delivery_id_once_per_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _bridge()
    decision = _deny_decision(delivery_id="delivery-once")

    monkeypatch.setattr(
        OnlineGovernor, "handle_pre_tool_call", lambda self, **kw: decision
    )
    bridge.handle_event(_before(call_id=CALL))

    first = bridge.handle_event(_permission())
    second = bridge.handle_event(_permission())
    assert first["delivery_id"] == "delivery-once"
    # A second approval for the same call reuses the one delivery id.
    assert second.get("delivery_id") in (None, "delivery-once")
    assert bridge._receipt_delivery_ids.count("delivery-once") <= 1


def test_real_after_without_permission_counts_execution_and_no_written(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _bridge()
    decision = _deny_decision(delivery_id="proposal-only")
    monkeypatch.setattr(
        OnlineGovernor, "handle_pre_tool_call", lambda self, **kw: decision
    )
    bridge.handle_event(_before(call_id=CALL))

    # The proposal was never proven written; a real completed after is C6
    # counter-evidence and must be observed as execution.
    assert decision.audit.written_at is None

    calls: list[dict] = []
    original = OnlineGovernor.handle_post_tool_result

    def spy(self, **kwargs):
        calls.append(kwargs)
        return original(self, **kwargs)

    monkeypatch.setattr(OnlineGovernor, "handle_post_tool_result", spy)

    assert bridge.handle_event(_after(call_id=CALL)) == {"observed": True}
    assert len(calls) == 1
    assert calls[0]["call_succeeded"] is True


def test_intercepted_error_after_is_a_receipt_not_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _bridge()
    decision = _deny_decision(delivery_id="intercepted")
    monkeypatch.setattr(
        OnlineGovernor, "handle_pre_tool_call", lambda self, **kw: decision
    )
    bridge.handle_event(_before(call_id=CALL))
    assert bridge.handle_event(_permission())["decision"] == "deny"

    posted: list[dict] = []
    settled: list[dict] = []
    original_post = OnlineGovernor.handle_post_tool_result
    original_settle = OnlineGovernor.settle_unstarted

    def post_spy(self, **kwargs):
        posted.append(kwargs)
        return original_post(self, **kwargs)

    def settle_spy(self, **kwargs):
        settled.append(kwargs)
        return original_settle(self, **kwargs)

    monkeypatch.setattr(OnlineGovernor, "handle_post_tool_result", post_spy)
    monkeypatch.setattr(OnlineGovernor, "settle_unstarted", settle_spy)

    # An error after an actually-answered denial proves non-execution: only a
    # receipt is recorded and no success edge enters the graph.
    assert bridge.handle_event(_after(call_id=CALL, outcome="error")) == {
        "observed": True,
        "outcome": "intercepted",
    }
    assert posted == []
    assert len(settled) == 1
    assert settled[0]["reason"] == "host_denied"


def test_failed_after_has_no_success_edge_and_a_resend_is_inert(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _bridge()
    _read_events(bridge, "call-0")
    calls: list[dict] = []
    original = OnlineGovernor.handle_post_tool_result

    def spy(self, **kwargs):
        calls.append(kwargs)
        return original(self, **kwargs)

    monkeypatch.setattr(OnlineGovernor, "handle_post_tool_result", spy)

    failed = _after(call_id="call-1", outcome="error")
    assert bridge.handle_event(failed) == {"observed": True}
    assert len(calls) == 1
    assert calls[0]["call_succeeded"] is False

    assert bridge.handle_event(failed) == {
        "observed": False,
        "reason": "duplicate",
    }
    assert len(calls) == 1


# -- 4. helper and prompt delivery boundaries -------------------------------


def test_after_guidance_queues_after_a_real_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _bridge()
    assert bridge.handle_event(_before(call_id="r1")) == {"observed": True}

    node_id = f"tool-execution:{SESSION}:r1"
    verdict = RedundancyVerdict(
        "REDUNDANT",
        [node_id],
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
        lambda *a, **k: {node_id: verdict},
    )

    assert bridge.handle_event(_after(call_id="r1")) == {"observed": True}
    assert bridge.pending_context_by_session[SESSION]


def test_context_returns_one_lease_and_never_a_premature_mark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _bridge()
    assert bridge.handle_event(_before(call_id="r1")) == {"observed": True}

    node_id = f"tool-execution:{SESSION}:r1"
    verdict = RedundancyVerdict(
        "REDUNDANT",
        [node_id],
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
        lambda *a, **k: {node_id: verdict},
    )
    written: list[str] = []
    monkeypatch.setattr(
        OnlineGovernor,
        "mark_written",
        lambda self, delivery_id, **kw: written.append(delivery_id),
    )

    bridge.handle_event(_after(call_id="r1"))
    assert written == []

    context = bridge.handle_event(_context())
    assert set(context) == {"inject"}
    assert context["inject"]["text"].strip()
    assert "additionalContext" not in context

    # A lease is single-use until the host proves it was written.
    assert bridge.handle_event(_context()) == {}
    assert written == []


def test_context_refuses_to_lease_when_the_host_reports_a_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _bridge()
    assert bridge.handle_event(_before(call_id="r1")) == {"observed": True}
    node_id = f"tool-execution:{SESSION}:r1"
    verdict = RedundancyVerdict(
        "REDUNDANT",
        [node_id],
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
        lambda *a, **k: {node_id: verdict},
    )
    bridge.handle_event(_after(call_id="r1"))

    assert (
        bridge.handle_event(
            _context(tail_closed=False, loss_reason="tail_open")
        )
        == {}
    )
    # The candidate is still queued for a later, writable context.
    assert bridge.pending_context_by_session[SESSION]
    assert set(bridge.handle_event(_context())) == {"inject"}


def test_prompt_waits_for_a_confirmed_new_round_before_ending_the_old_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _bridge()
    users: list[str] = []
    ends: list[str] = []
    original_user = OnlineGovernor.handle_lifecycle_event
    original_end = OnlineGovernor.handle_turn_end

    def user_spy(self, event):
        if event.role == "user":
            users.append(event.content)
        return original_user(self, event)

    def end_spy(self, *, turn_id):
        ends.append(turn_id)
        return original_end(self, turn_id=turn_id)

    monkeypatch.setattr(OnlineGovernor, "handle_lifecycle_event", user_spy)
    monkeypatch.setattr(OnlineGovernor, "handle_turn_end", end_spy)

    # Round one becomes real only when its context confirms the new request.
    bridge.handle_event(_prompt(text="first", message_id="m-1"))
    assert users == []
    bridge.handle_event(_context(message_id="m-1"))
    assert users == ["first"]

    # A delivered prompt closes the old round first, then accepts the input.
    bridge.handle_event(
        _prompt(text="second", message_id="m-2", delivery={"id": "d-2"})
    )
    assert ends == ["m-1"]
    assert users == ["first", "second"]

    # A final prompt with no following context was never delivered: it must
    # not be inserted nor end the live round.
    bridge.handle_event(_prompt(text="undelivered", message_id="m-3"))
    assert users == ["first", "second"]
    assert ends == ["m-1"]


def test_session_end_discards_an_undelivered_last_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _bridge()
    users: list[str] = []
    original = OnlineGovernor.handle_lifecycle_event

    def spy(self, event):
        if event.role == "user":
            users.append(event.content)
        return original(self, event)

    monkeypatch.setattr(OnlineGovernor, "handle_lifecycle_event", spy)

    bridge.handle_event(_prompt(text="never delivered", message_id="m-9"))
    bridge.handle_event(
        _event("session/end", message_id=None, call_id=None)
    )

    assert users == []
    assert bridge._runtimes == {}


# -- 5. ablation arms and guidance leases -----------------------------------


def test_invalid_ablation_name_fails_at_construction() -> None:
    with pytest.raises(ValueError):
        OpenCodeOnlineBridge(ablation_arm="no-block")
    with pytest.raises(ValueError):
        OpenCodeOnlineBridge(ablation_arm="bogus")


def test_missing_semantics_never_masquerades_as_a_full_arm() -> None:
    bridge = OpenCodeOnlineBridge(ablation_arm="full")
    result = bridge.handle_event(_before(call_id=CALL))

    assert result == {
        "observed": False,
        "invalid": True,
        "error_code": "capability_unavailable",
    }
    assert bridge._runtimes[SESSION].governor is None


def test_semantics_drive_the_arm_detector() -> None:
    full = _bridge("full")
    no_intent = _bridge("no_intent")

    full_detector = full._runtime_for(SESSION).governor._session._detector
    no_intent_detector = (
        no_intent._runtime_for(SESSION).governor._session._detector
    )
    assert full_detector.mode == "full"
    assert no_intent_detector.mode == "structure-only"

    no_block = _bridge("no_block")
    no_remind = _bridge("no_remind")
    assert no_block._policy.ablation_arm is AblationArm.NO_BLOCK
    assert no_remind._policy.ablation_arm is AblationArm.NO_REMIND


def test_no_block_leases_exactly_one_reminder_and_no_remind_is_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    no_block = _bridge("no_block")
    _read_events(no_block, "call-0")
    assert no_block.handle_event(_before(call_id="call-1")) == {
        "observed": True
    }
    assert no_block.pending_context_by_session[SESSION]

    first = no_block.handle_event(_context())
    assert set(first) == {"inject"}
    assert first["inject"]["text"].strip()
    # A second callback finds no unclaimed lease: the first was not dropped
    # early, it was rented exactly once.
    assert no_block.handle_event(_context()) == {}

    no_remind = _bridge("no_remind")
    _read_events(no_remind, "call-0")
    assert no_remind.handle_event(_before(call_id="call-1")) == {
        "observed": True
    }
    assert no_remind.pending_context_by_session.get(SESSION, []) == []
    assert no_remind.handle_event(_context()) == {}


# -- 6. write facts (BA06) --------------------------------------------------


def test_write_after_passes_derived_mutated_paths_and_platform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _bridge()
    calls: list[dict] = []
    original = OnlineGovernor.handle_post_tool_result

    def spy(self, **kwargs):
        calls.append(kwargs)
        return original(self, **kwargs)

    monkeypatch.setattr(OnlineGovernor, "handle_post_tool_result", spy)

    write_input = {"filePath": FILE, "content": "new"}
    assert bridge.handle_event(
        _before(call_id="w-1", tool="write", tool_input=write_input)
    ) == {"observed": True}
    assert bridge.handle_event(
        _after(
            call_id="w-1",
            tool="write",
            tool_input=write_input,
            result={"content": "written"},
        )
    ) == {"observed": True}

    assert len(calls) == 1
    assert calls[0]["mutated_paths"] == (FILE,)
    assert calls[0]["cwd"] == CWD
    assert calls[0]["path_platform"] == "posix"
    assert calls[0]["event"].status == "success"


def test_explicit_mutated_paths_from_the_runner_are_used_verbatim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _bridge()
    calls: list[dict] = []
    original = OnlineGovernor.handle_post_tool_result

    def spy(self, **kwargs):
        calls.append(kwargs)
        return original(self, **kwargs)

    monkeypatch.setattr(OnlineGovernor, "handle_post_tool_result", spy)

    write_input = {"filePath": FILE, "content": "new"}
    bridge.handle_event(
        _before(call_id="w-1", tool="write", tool_input=write_input)
    )
    bridge.handle_event(
        _after(
            call_id="w-1",
            tool="write",
            tool_input=write_input,
            mutated_paths=[OTHER],
        )
    )

    assert calls[0]["mutated_paths"] == (OTHER,)


def test_read_after_never_invents_a_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _bridge()
    calls: list[dict] = []
    original = OnlineGovernor.handle_post_tool_result

    def spy(self, **kwargs):
        calls.append(kwargs)
        return original(self, **kwargs)

    monkeypatch.setattr(OnlineGovernor, "handle_post_tool_result", spy)

    _read_events(bridge, "r-1")

    assert calls[0]["mutated_paths"] is None


def test_a_read_after_a_write_is_detected_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _bridge("no_block")
    _read_events(bridge, "r-1", tool_input={"path": FILE})
    assert bridge.handle_event(
        _before(call_id="r-2", tool_input={"path": FILE})
    ) == {"observed": True}

    write_input = {"filePath": FILE, "content": "new"}
    assert bridge.handle_event(
        _before(call_id="w-1", tool="write", tool_input=write_input)
    ) == {"observed": True}
    assert bridge.handle_event(
        _after(
            call_id="w-1",
            tool="write",
            tool_input=write_input,
            result={"content": "written"},
        )
    ) == {"observed": True}

    # The write expired the old read evidence, so the first read after it is
    # an allowed observation, and a following repeat is detected again.
    assert bridge.handle_event(
        _before(call_id="r-3", tool_input={"path": FILE})
    ) == {"observed": True}
    assert bridge.handle_event(
        _after(call_id="r-3", tool_input={"path": FILE})
    ) == {"observed": True}

    captured = _capture_pre(monkeypatch)
    assert bridge.handle_event(
        _before(call_id="r-4", tool_input={"path": FILE}, message_id="m-2")
    ) == {"observed": True}
    assert len(captured) == 1
    assert captured[0].hit is not None
    assert captured[0].hit.subtype.policy_subtype == "A.1"


# -- 7. C32 bound dispatch, ledger and audit (AC08) -------------------------


def _binding(
    tmp_path,
    *,
    actor: str,
    ledger: TrajectoryLedger,
    session: str = SESSION,
) -> Binding:
    return Binding(
        scope=("opencode", "run-1", session, actor, 0),
        version="2.1.2",
        arm=AblationArm.FULL,
        revision=POLICY_REVISION,
        ledger=ledger,
        audit_path=tmp_path / f"audit-{actor}.jsonl",
        semantic=_semantic(),
        capabilities=frozenset({"pre_tool_deny", "prompt_context"}),
        path_platform="posix",
    )


def test_bound_dispatch_returns_a_receipt_with_private_delivery_ids(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = _ledger()
    binding = _binding(tmp_path, actor="parent", ledger=ledger)
    bridge = OpenCodeOnlineBridge()
    decision = _deny_decision(delivery_id="bound-delivery")

    monkeypatch.setattr(
        OnlineGovernor, "handle_pre_tool_call", lambda self, **kw: decision
    )
    before = bridge.handle_bound(
        binding, _before(call_id=CALL, message_id=MSG)
    )
    assert isinstance(before, Receipt)
    assert before.body == {"observed": True}

    perm = bridge.handle_bound(
        binding, _permission(call_id=CALL, message_id=MSG)
    )
    assert perm.body["decision"] == "deny"
    assert perm.delivery_ids == ("bound-delivery",)


def test_bound_finish_injects_the_shared_ledger_and_reports_unknown_usage(
    tmp_path,
) -> None:
    ledger = _ledger()
    parent = _binding(tmp_path, actor="parent", ledger=ledger)
    child = _binding(tmp_path, actor="child", ledger=ledger)
    bridge = OpenCodeOnlineBridge()

    bridge.handle_bound(parent, _before(call_id="p-1", message_id="m-1"))
    bridge.handle_bound(child, _before(call_id="c-1", message_id="m-2"))
    bridge.handle_bound(
        parent, _event("session/end", message_id=None, call_id=None)
    )
    bridge.handle_bound(
        child, _event("session/end", message_id=None, call_id=None)
    )

    summaries = bridge.final_summaries()
    assert len(summaries) == 2
    for summary in summaries:
        assert summary is not None
        # No model record: the physical usage stays unknown, never zero.
        assert summary.main_attempt_count == 0
        assert summary.main_cost_usd is None
        assert summary.net_total_cost_usd is None


def test_bound_sessions_use_the_binding_audit_sink(tmp_path) -> None:
    ledger = _ledger()
    binding = _binding(tmp_path, actor="parent", ledger=ledger)
    bridge = OpenCodeOnlineBridge()

    bridge.handle_bound(binding, _before(call_id=CALL, message_id=MSG))

    assert binding.audit_path.exists()
    assert binding.audit_path.read_text(encoding="utf-8").strip()


# -- 7b. runner-owned session dispatch (T2-05B) ----------------------------


def _session_key(binding: Binding):
    from src.harness.receipt_store import SessionKey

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


def test_handle_bound_uses_the_runner_owned_native_session(tmp_path) -> None:
    """One real read through the approved transport lands in the runner cell."""

    from src.harness.native_session import (
        run_for,
        serve_run,
        stop_run,
        submit,
    )

    ledger = _ledger()
    binding = _binding(tmp_path, actor=AGENT, ledger=ledger)
    key = _session_key(binding)
    bridge = OpenCodeOnlineBridge(path_platform="posix")
    serve_run(
        tmp_path,
        {key: binding},
        session_dispatch=bridge.handle_bound,
    )
    try:
        run = run_for(tmp_path)
        assert run is not None
        session = run.session_for(key)
        assert session.binding is binding

        request = {
            **_before(
                call_id=CALL,
                message_id=MSG,
                tool_input={"path": FILE},
            ),
            "event_id": "bound-read-request",
        }
        first = submit(tmp_path, "opencode", request, timeout_ms=2000)
        assert first.body == {"observed": True}

        result = {
            **_after(
                call_id=CALL,
                message_id=MSG,
                tool_input={"path": FILE},
                facts=_result_facts(CALL),
            ),
            "event_id": "bound-read-result",
        }
        second = submit(tmp_path, "opencode", result, timeout_ms=2000)
        assert second.body == {"observed": True}

        # The adapter drove the runner's own instance, never a private copy.
        assert run.session_for(key) is session
        runtime = bridge._bound_runtimes[binding.scope]
        assert runtime.native is session
        assert runtime.binding is binding

        # The request is recorded on that session...
        assert session._attempts[(MSG, CALL)] == CALL
        assert session._attempt_set == {CALL}
        # ...and its real result settled the same attempt exactly once.
        assert CALL in session.governor._started_attempts
        assert run.store.session(key)["last_seq"] == 2

        # A repeated transport frame is a pure replay: nothing recounts.
        replay = submit(tmp_path, "opencode", result, timeout_ms=2000)
        assert replay.body == second.body
        assert replay.seq == second.seq
        assert run.store.session(key)["last_seq"] == 2
        assert session._attempt_set == {CALL}

        # The runner finish confirms that very session and finalizes it once.
        finalized, summary = run.finish()
        assert finalized is not None
        assert summary is not None
        assert run.session_for(key) is session
        assert session.finalize_calls == 1
        assert run.finish_calls[key] == 1
        run.finish()
        assert session.finalize_calls == 1
        assert run.finish_calls[key] == 1
    finally:
        stop_run(tmp_path)


def _direct_context(platform: str = "posix"):
    from src.engine.agent_adapters.offline import offline_graph_context
    from src.engine.modeling.observation.records import TraceBundle

    return offline_graph_context(
        TraceBundle(
            trace_id=SESSION,
            source="github",
            channel="test",
            dialect="entire-claude",
            cwd=CWD,
            path_platform=platform,
        )
    )


def test_handle_bound_refuses_a_foreign_runner_session(tmp_path) -> None:
    from src.engine.agent_adapters.native_session import open_session

    ledger = _ledger()
    binding = _binding(tmp_path, actor=AGENT, ledger=ledger)
    bridge = OpenCodeOnlineBridge(path_platform="posix")
    session = open_session(binding, _direct_context())
    event = _before(call_id=CALL, message_id=MSG)

    assert bridge.handle_bound(session, event).body == {"observed": True}

    # A cached instance for the same scope cannot be silently replaced.
    other = open_session(binding, _direct_context())
    with pytest.raises(ValueError, match="session_conflict"):
        bridge.handle_bound(other, event)

    # The event must still name the bound session, agent and generation.
    foreign = _binding(
        tmp_path, actor=AGENT, ledger=_ledger(), session="other-session"
    )
    foreign_session = open_session(foreign, _direct_context())
    with pytest.raises(ValueError, match="session_mismatch"):
        bridge.handle_bound(foreign_session, event)
    with pytest.raises(ValueError, match="agent_mismatch"):
        bridge.handle_bound(
            session,
            _before(call_id=CALL, message_id=MSG, agent="other-agent"),
        )
    with pytest.raises(ValueError, match="generation_mismatch"):
        bridge.handle_bound(
            session,
            {**event, "generation": 1},
        )


def test_unbound_runtime_uses_an_unknown_model_ledger() -> None:
    bridge = _bridge()
    runtime = bridge._runtime_for(SESSION)
    result, summary = runtime.governor.finalize()
    assert result is not None
    assert summary is not None
    # An unbound test runtime still books an explicit unknown trajectory
    # instead of a fabricated zero-cost one.
    assert summary.model_id == "unknown"
    assert summary.main_attempt_count == 0
    assert summary.main_cost_usd is None


# -- 8. NDJSON control-plane stream ----------------------------------------


def test_ndjson_stream_survives_a_v1_error_between_legal_lines() -> None:
    bridge = _bridge()
    legal_pre = _before(call_id="call-1")
    v1_error = _event("tool.execute.before", call_id="call-1")
    legal_context = _context()

    stdin = io.StringIO(
        "\n".join(
            json.dumps(payload)
            for payload in (legal_pre, v1_error, legal_context)
        )
        + "\n"
    )
    stdout = io.StringIO()

    code = serve_ndjson_stream(stdin, stdout, bridge=bridge)

    assert code == 0
    responses = [
        json.loads(line)
        for line in stdout.getvalue().splitlines()
        if line.strip()
    ]
    assert len(responses) == 3
    assert responses[0] == {"ok": True, "result": {"observed": True}}
    assert responses[1]["ok"] is False
    assert responses[1]["error_code"] == "OPENCODE_V1_UNSUPPORTED"
    assert responses[1]["error"]
    assert responses[2] == {"ok": True, "result": {}}


def test_ndjson_stream_keeps_state_across_lines() -> None:
    bridge = _bridge("no_block")
    lines = [
        json.dumps(_before(call_id="c-0")),
        json.dumps(_after(call_id="c-0")),
        json.dumps(_before(call_id="c-1")),
        json.dumps(_context()),
    ]
    stdout = io.StringIO()

    assert (
        serve_ndjson_stream(
            io.StringIO("\n".join(lines) + "\n"), stdout, bridge=bridge
        )
        == 0
    )

    responses = [
        json.loads(line)
        for line in stdout.getvalue().splitlines()
        if line.strip()
    ]
    assert set(responses[3]["result"]) == {"inject"}
    assert responses[3]["result"]["inject"]["text"].strip()


def test_ndjson_stream_reports_malformed_lines_without_stopping() -> None:
    stdin = io.StringIO(
        "{not json\n"
        + json.dumps([])
        + "\n"
        + json.dumps(_before(call_id="call-1"))
        + "\n"
    )
    stdout = io.StringIO()

    assert serve_ndjson_stream(stdin, stdout, bridge=_bridge()) == 0

    responses = [
        json.loads(line)
        for line in stdout.getvalue().splitlines()
        if line.strip()
    ]
    assert len(responses) == 3
    assert responses[0]["ok"] is False
    assert responses[0]["error_code"] == "OPENCODE_NDJSON_INVALID"
    assert responses[1]["ok"] is False
    assert responses[1]["error_code"] == "OPENCODE_NDJSON_INVALID"
    assert responses[2] == {"ok": True, "result": {"observed": True}}


def test_bound_dispatch_registers_handle_bound_for_the_runner(tmp_path) -> None:
    from src.harness.opencode_v2_bridge import bound_dispatch

    ledger = _ledger()
    binding = _binding(tmp_path, actor="parent", ledger=ledger)
    dispatch = bound_dispatch(OpenCodeOnlineBridge())

    receipt = dispatch(binding, _before(call_id=CALL, message_id=MSG))

    assert isinstance(receipt, Receipt)
    assert receipt.body == {"observed": True}


_GOOD_FLAGS = {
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


def _read_digest(call_id: str, tool_input: dict) -> str:
    ev = parse_opencode_v2_event(
        _before(call_id=call_id, tool_input=tool_input)
    )
    call, _event = to_pending_call_and_event(ev, seq=0)
    digest = canonical_request_digest(call)
    assert digest is not None
    return digest


def _result_facts(call_id: str, *, target: str = FILE) -> dict:
    return {
        "target": target,
        "selector": "read",
        "operation": "file_read",
        "digest": _read_digest(call_id, {"path": target}),
        "ref": "ref-1",
        "status": "success",
        "actor": "opencode",
        "epoch": 0,
        "expires_at": time.time() + 3600.0,
        "ranges": [[0, 9]],
        "complete": True,
        "truncated": False,
        "inputs": [],
        "input_coverage": True,
        "source_id": "src-1",
    }


def _prep_facts(producer: str, *, target: str = FILE) -> dict:
    return {
        "target": target,
        "selector": "read",
        "operation": "file_read",
        "producer": producer,
        "required": [[0, 9]],
        "source_id": "src-1",
        "is_final_deliverable": False,
        "flags": dict(_GOOD_FLAGS),
    }


def test_real_completion_after_a_delivered_denial_is_counter_evidence() -> None:
    bridge = _bridge()
    tool_input = {"path": FILE}

    bridge.handle_event(_before(call_id="r1", tool_input=tool_input))
    bridge.handle_event(
        _after(
            call_id="r1",
            tool_input=tool_input,
            facts=_result_facts("r1"),
        )
    )

    deny = bridge.handle_event(
        _before(
            call_id="r2",
            tool_input=tool_input,
            facts=_prep_facts("r1"),
        )
    )
    assert deny == {"observed": True}
    channel = bridge.handle_event(_permission(call_id="r2"))
    assert channel["decision"] == "deny"
    delivery_id = channel["delivery_id"]

    # A real completed after is proof the call executed.  C6 withdraws the
    # proposal (and any counted persistence) instead of treating it as a
    # refusal receipt.
    assert bridge.handle_event(_after(call_id="r2", tool_input=tool_input)) == {
        "observed": True
    }

    governor = bridge._runtime_for(SESSION).governor
    assert "r2" in governor._started_attempts
    assert governor._deliveries[delivery_id].withdrawn is True
    assert delivery_id not in governor.effective_blocks


def test_tool_cycle_followed_by_observe_assistant_and_next_prompt_keeps_monotonic_order() -> None:
    """HF-01B: observe_assistant and subsequent prompts must stay strictly ordered."""

    bridge = _bridge()
    assert bridge.handle_event(_prompt(text="read file first", message_id="m-1")) == {}
    assert bridge.handle_event(_context(message_id="m-1")) == {}
    _read_events(bridge, "call-1", message_id="m-1")
    assert bridge.observe_assistant(
        SESSION,
        message_id="m-1-reply",
        text="checked README",
    ) == {"observed": True}
    assert (
        bridge.handle_event(
            _prompt(text="next task", message_id="m-2", delivery={"kind": "steer"})
        )
        == {}
    )
    assert bridge.handle_event(
        _event("session/end", message_id="m-2", call_id=None)
    ) == {}
    assert len(bridge.final_summaries()) == 1


def test_bound_deferred_prompt_and_observe_assistant_keep_monotonic_order(
    tmp_path,
) -> None:
    """HF-01B: bound session observe_assistant & deferred prompt use monotonic keys."""

    binding = _binding(tmp_path, actor=AGENT, ledger=_ledger())
    bridge = OpenCodeOnlineBridge(path_platform="posix")
    bridge.handle_bound(binding, _before(call_id="c-1", message_id="m-1"))
    bridge.handle_bound(binding, _after(call_id="c-1", message_id="m-1"))
    assert bridge.observe_assistant(
        SESSION,
        message_id="m-1-reply",
        text="done reading",
    ) == {"observed": True}
    # Deferred prompt arrives before context flushes it.
    bridge.handle_bound(binding, _prompt(text="round 2", message_id="m-2"))
    bridge.handle_bound(binding, _context(message_id="m-2"))
    bridge.handle_bound(binding, _event("session/end", message_id="m-2", call_id=None))
    assert len(bridge.final_summaries()) == 1
