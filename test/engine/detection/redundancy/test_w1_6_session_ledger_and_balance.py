from dataclasses import replace

import pytest
import test_online_governor as fixtures
import test_online_governor_constraints as constraints

from src.engine.balance.lightweight_loop import BalanceDecisionKind
from src.engine.detection.redundancy.online_engine import IncrementalUnitDelta
from src.engine.detection.redundancy.online_governor import OnlineGovernor
from src.engine.detection.redundancy.online_policy import (
    InterventionAction,
    OnlinePolicyConfig,
)
from src.engine.detection.redundancy.online_runtime import build_stage25_policy
from src.engine.detection.redundancy.session_ledger import SessionBehaviorLedger


def _deliver(
    ledger, epoch, *, subtype="F.4", target="foo.py", visible=True, actor=""
):
    ledger.record_delivery(
        delivery_id=f"delivery-{subtype}-{epoch}-{actor}",
        subtype=subtype,
        target_key=target,
        action="guide_post",
        command_text="cat foo.py",
        decision_epoch=epoch,
        model_visible=visible,
        actor=actor,
    )


@pytest.mark.parametrize(
    "shell", ["Bash", "bash", "pwsh", "powershell", "shell", "shell_command",
              "exec_command", "run_command"]
)
def test_retry_matches_cross_host_shell_tools(shell):
    ledger = SessionBehaviorLedger()
    _deliver(ledger, 1)
    signal = ledger.observe_post_intervention_call(
        is_error=False, tool_name=shell, command_text="cat foo.py", decision_epoch=2
    )
    assert signal == {
        "signal": "retry_after_intervention",
        "linked_delivery_id": "delivery-F.4-1-",
        "subtype": "F.4",
    }
    assert ledger.snapshot()["by_target"]["F.4"]["foo.py"]["ignored_recurrences"] == 1


def test_followup_uses_the_first_distinct_decision_for_each_actor():
    ledger = SessionBehaviorLedger()
    _deliver(ledger, 2, actor="primary")
    for actor, epoch in [("other", 3), ("primary", 1), ("primary", 2)]:
        assert ledger.observe_post_intervention_call(
            actor=actor, is_error=True, tool_name="pwsh", decision_epoch=epoch
        )["signal"] == "no_signal"

    for epoch in (3, 4):
        signal = ledger.observe_post_intervention_call(
            actor="primary", is_error=True, tool_name="pwsh", target_key="foo.py",
            command_text="cat foo.py", decision_epoch=epoch,
        )
        assert signal["signal"] == ("next_tool_error" if epoch == 3 else "no_signal")
    stats = ledger.snapshot()["by_subtype"]["F.4"]
    assert stats["suspected_harm_events"] == 1
    assert stats["ignored_recurrences"] == 0

    _deliver(ledger, 4, actor="primary")
    signal = ledger.observe_post_intervention_call(
        actor="primary", is_error=False, tool_name="read", target_key="foo.py",
        decision_epoch=5,
    )
    assert signal["signal"] == "adopted_switch"
    assert ledger.snapshot()["by_subtype"]["F.4"]["adoptions"] == 1


def test_unencodable_command_yields_no_signal():
    ledger = SessionBehaviorLedger()
    _deliver(ledger, 1)
    signal = ledger.observe_post_intervention_call(
        is_error=False, tool_name="pwsh", command_text="cat \udcff", decision_epoch=2
    )
    assert signal["signal"] == "no_signal"


def test_repeat_query_requires_two_visible_ignored_reminders_for_the_target():
    ledger = SessionBehaviorLedger()
    for epoch, visible, count in [(1, False, 0), (3, True, 1), (5, True, 2)]:
        _deliver(ledger, epoch, visible=visible)
        ledger.observe_post_intervention_call(
            is_error=False, tool_name="pwsh", target_key="foo.py",
            command_text="cat foo.py", decision_epoch=epoch + 1,
        )
        assert ledger.should_escalate_repeat_guidance("F.4", "foo.py") == (count == 2, count)
    assert ledger.should_escalate_repeat_guidance("F.4", "other.py") == (False, 0)
    assert ledger.should_escalate_repeat_guidance("F.4", None) == (True, 2)
    assert ledger.snapshot()["by_subtype"]["F.4"]["delivered"] == 3
    assert ledger.snapshot()["by_subtype"]["F.4"]["model_visible"] == 2


@pytest.mark.parametrize("evidence", ["recovery", "error"])
def test_two_independent_harm_signals_open_a_four_epoch_backoff(evidence):
    ledger = SessionBehaviorLedger()
    for epoch in (1, 3):
        if evidence == "recovery":
            for _ in range(2):
                ledger.record_persistence_recovery(
                    subtype="A.1", current_epoch=epoch, recovery_id=f"denial-{epoch}"
                )
        else:
            _deliver(ledger, epoch, subtype="A.1")
            ledger.observe_post_intervention_call(
                is_error=True, tool_name="Read", decision_epoch=epoch + 1
            )
        if epoch == 1:
            assert ledger.should_backoff_rule("A.1", 2) == (False, None)

    for epoch in range(5, 9):
        assert ledger.should_backoff_rule("A.1", epoch) == (True, "session_ledger_backoff:A.1")
    assert ledger.snapshot()["by_subtype"]["A.1"]["backoff_until_epoch"] == 9
    assert ledger.should_backoff_rule("A.1", 9) == (False, None)
    assert ledger.should_backoff_rule("A.1", 10) == (False, None)

    ledger.record_persistence_recovery(subtype="A.1", current_epoch=11)
    assert ledger.should_backoff_rule("A.1", 11) == (False, None)
    ledger.record_persistence_recovery(subtype="A.1", current_epoch=12)
    assert ledger.should_backoff_rule("A.1", 12) == (True, "session_ledger_backoff:A.1")


def _governor(trace, policy, **options):
    session = fixtures._session(trace, policy)
    governor = OnlineGovernor(
        session, policy=policy, host_capabilities=fixtures.HOST_CAPABILITIES,
        scope=fixtures.C26_SCOPE, **options,
    )
    return governor, session


@pytest.mark.parametrize("enabled", [False, True])
def test_post_focus_ranks_and_audits_peripheral_hits(monkeypatch, enabled):
    governor, session = _governor(
        fixtures._single_read_trace(), OnlinePolicyConfig(post_remind_cooldown_turns=0),
        enable_dominant_focus=enabled,
    )
    for epoch in (1, 3):
        _deliver(governor.session_ledger, epoch, subtype="F.4")
        governor.session_ledger.observe_post_intervention_call(
            is_error=False, tool_name="pwsh", target_key="foo.py", decision_epoch=epoch + 1,
        )
    e2, costly, frequent, peripheral = [
        fixtures._hit(subtype) for subtype in ("E.2", "A.1", "F.4", "F.2")
    ]
    assert governor.session_ledger.rank_competing_hits(
        [peripheral, frequent, costly, e2]
    ) == [e2, costly, frequent, peripheral]

    results = [(peripheral, frequent), (peripheral, costly, e2)]
    for index, hits in enumerate(results):
        delta = IncrementalUnitDelta(hits, (), (), 0.0)
        monkeypatch.setattr(session, "on_post_tool_result", lambda event: delta)
        decisions = governor.handle_post_tool_result(
            turn_id="turn-1",
            event=fixtures._event(f"result-{index}", index, "tool_result", status="success"),
        )
        delivered = [decision.hit for decision in decisions if decision.payload]
        if enabled:
            assert delivered == [hits[-1]]
            assert all(
                decision.action is InterventionAction.OBSERVE_ONLY
                and decision.audit.reason_code == "session_ledger_dominant_focus"
                for decision in decisions[1:]
            )
        else:
            assert delivered == list(hits)


@pytest.mark.parametrize("enabled", [False, True])
def test_post_result_prompts_use_only_confirmed_recurring_guidance(monkeypatch, enabled):
    policy = OnlinePolicyConfig(post_remind_cooldown_turns=0)
    shells = ["pwsh", "shell_command", "Bash"]
    calls = [
        fixtures._call(f"c{index}", shell, {"command": "cat foo.py"}, message_index=index)
        for index, shell in enumerate(shells)
    ]
    governor, session = _governor(
        fixtures._trace(tuple(calls), ()), policy, enable_repeat_escalation=enabled
    )
    previous_id = None
    for index, call in enumerate(calls):
        governor.handle_pre_tool_call(
            turn_id="turn-1",
            attempt_id=f"attempt-{call.call_id}",
            call=call,
            event=fixtures._event(
                f"request-{index}", 2 * index, "tool_call", call_id=call.call_id,
                tool_name_raw=call.tool_name_raw, arguments=call.arguments,
            ),
            tool_name=call.tool_name_raw,
            tool_input=call.arguments,
            cwd="/repo",
            path_platform="posix",
        )
        hit = fixtures._hit("F.4", call_id=call.call_id)
        monkeypatch.setattr(
            session, "on_post_tool_result",
            lambda event: IncrementalUnitDelta((hit,), (), (), 0.0),
        )
        result = fixtures._event(
            f"result-{index}", 2 * index + 1, "tool_result", call_id=call.call_id,
            status="success",
        )
        decision, = governor.handle_post_tool_result(turn_id="turn-1", event=result)
        assert decision.action is InterventionAction.GUIDE_POST
        assert decision.payload is not None
        assert ("Repeated 2 times" in decision.payload.message) == (enabled and index == 2)
        if previous_id is not None:
            assert governor.last_midstage_signal == {
                "signal": "retry_after_intervention",
                "linked_delivery_id": previous_id,
                "subtype": "F.4",
            }
        assert governor.handle_post_tool_result(turn_id="turn-1", event=result) == []
        previous_id = decision.payload.delivery_id
        fixtures._ack_all(governor, previous_id, f"guide-{index}")

    stats = governor.session_ledger.snapshot()["by_subtype"]["F.4"]
    assert stats["opportunities"] == stats["delivered"] == stats["model_visible"] == 3
    assert stats["ignored_recurrences"] == 2


def test_post_only_followup_keeps_the_delivered_command_identity(monkeypatch):
    governor, session = _governor(
        fixtures._single_read_trace(), OnlinePolicyConfig(post_remind_cooldown_turns=0)
    )
    first = fixtures._event("first", 1, "tool_result", call_id="first", status="success")
    retry = fixtures._event("retry", 2, "tool_result", call_id="retry", status="success")
    hit = fixtures._hit("F.4", call_id=first.call_id)
    monkeypatch.setattr(
        session, "on_post_tool_result",
        lambda event: IncrementalUnitDelta((hit,) if event == first else (), (), (), 0.0),
    )
    decision, = governor.handle_post_tool_result(
        turn_id="turn-1", event=first, tool_name="pwsh",
        tool_input={"command": "cat foo.py"}, cwd="/repo", path_platform="posix",
    )
    fixtures._ack_all(governor, decision.payload.delivery_id, "post-only")
    governor.handle_post_tool_result(
        turn_id="turn-1", event=retry, tool_name="Bash",
        tool_input={"command": "cat foo.py"}, cwd="/repo", path_platform="posix",
    )
    assert governor.last_midstage_signal["signal"] == "retry_after_intervention"
    assert governor.session_ledger.snapshot()["by_subtype"]["F.4"]["ignored_recurrences"] == 1


@pytest.mark.parametrize("enabled", [True, False])
def test_post_backoff_expires_without_reusing_the_same_evidence(monkeypatch, enabled):
    governor, session = _governor(
        fixtures._single_read_trace(), OnlinePolicyConfig(post_remind_cooldown_turns=0),
        enable_session_backoff=enabled,
    )
    for epoch in (1, 2):
        governor.session_ledger.record_persistence_recovery(subtype="A.1", current_epoch=epoch)
    hit = fixtures._hit("A.1")
    monkeypatch.setattr(
        session, "on_post_tool_result",
        lambda event: IncrementalUnitDelta((hit,), (), (), 0.0),
    )
    for index in range(6):
        decision, = governor.handle_post_tool_result(
            turn_id="turn-1",
            event=fixtures._event(f"result-{index}", index, "tool_result", status="success"),
        )
        if enabled and index < 4:
            assert decision.action is InterventionAction.OBSERVE_ONLY
            assert decision.audit.reason_code == "session_ledger_backoff:A.1"
        else:
            assert decision.action is InterventionAction.REMIND_POST
            assert decision.payload is not None


def test_in_flight_reminder_fallback_respects_backoff():
    action = InterventionAction
    policy = OnlinePolicyConfig(subtype_actions={"C.1": action.CANCEL_IN_FLIGHT})
    governor, _ = _governor(
        fixtures._single_read_trace(), policy, enable_session_backoff=True
    )
    hit = fixtures._hit("C.1")
    options = {"turn_id": "turn-1", "call_id": "c1", "hit": hit, "has_live_handle": False}
    assert governor.evaluate_in_flight_cancel(**options).action is action.REMIND_POST
    for epoch in (1, 2):
        governor.session_ledger.record_persistence_recovery(subtype="C.1", current_epoch=epoch)
    decision = governor.evaluate_in_flight_cancel(**options)
    assert decision.action is action.OBSERVE_ONLY
    assert decision.audit.reason_code == "session_ledger_backoff:C.1"


def test_post_focus_preserves_multiple_explicit_prohibitions(monkeypatch):
    governor, session = _governor(
        fixtures._single_read_trace(), OnlinePolicyConfig(post_remind_cooldown_turns=0),
        enable_dominant_focus=True,
    )
    first = fixtures._hit("E.2", call_id="first")
    second = fixtures._hit("E.2", call_id="second")
    peripheral = fixtures._hit("F.4", call_id="third")
    monkeypatch.setattr(
        session, "on_post_tool_result",
        lambda event: IncrementalUnitDelta((peripheral, first, second), (), (), 0.0),
    )
    decisions = governor.handle_post_tool_result(
        turn_id="turn-1",
        event=fixtures._event("result", 1, "tool_result", status="success"),
    )
    assert [decision.hit for decision in decisions if decision.payload] == [first, second]
    assert decisions[-1].audit.reason_code == "session_ledger_dominant_focus"


def _read_governor(monkeypatch, policy, *, reads=6, **options):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    trace = fixtures._repeat_read_trace(reads=reads)
    trace = replace(
        trace, calls=tuple(replace(call, batch_id=call.call_id) for call in trace.calls)
    )
    governor, _ = _governor(trace, policy, **options)
    calls, events = fixtures._index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    fixtures._c26_read_evidence(governor, calls, events)
    return governor, calls, events


def _pre_redundant_read(governor, calls, events, call_id):
    return fixtures._pre(
        governor, calls, events, call_id, f"attempt-{call_id}", producer="attempt-r1"
    )


@pytest.mark.parametrize("succeeded", [False, True])
def test_successful_balance_releases_open_governor_backoff(monkeypatch, succeeded):
    governor, calls, events = _read_governor(
        monkeypatch, build_stage25_policy("V2a"), enable_session_backoff=True
    )
    pairs = [("r2", "r3"), ("r4", "r5")] if succeeded else [("r2", "r3")]
    for blocked, released in pairs:
        deny = _pre_redundant_read(governor, calls, events, blocked)
        assert not deny.allow_execution
        fixtures._settle_denial(governor, f"attempt-{blocked}", blocked)
        fixtures._ack_all(governor, deny.payload.delivery_id, blocked)

        retry = _pre_redundant_read(governor, calls, events, released)
        assert retry.balance.decision is BalanceDecisionKind.ALLOW_ON_PERSISTENCE
        assert retry.allow_execution
        result = fixtures._event(
            f"{released}-result", 20, "tool_result", call_id=released,
            status="success" if succeeded else "error", result_status="complete",
        )
        governor.handle_post_tool_result(turn_id="turn-1", event=result)
        governor.handle_post_tool_result(turn_id="turn-1", event=result)

    stats = governor.session_ledger.snapshot()["by_subtype"]["A.1"]
    assert stats["persistence_recoveries"] == (2 if succeeded else 0)
    assert governor.last_midstage_signal["signal"] == (
        "retry_after_intervention" if succeeded else "next_tool_error"
    )
    if succeeded:
        next_read = _pre_redundant_read(governor, calls, events, "r6")
        assert next_read.allow_execution and next_read.payload is None
        assert next_read.action is InterventionAction.OBSERVE_ONLY
        assert next_read.audit.reason_code == "session_ledger_backoff:A.1"


def test_e2_cannot_back_off_in_the_ledger_or_the_governor():
    call_id = "forbidden"
    args = constraints._write_args("/repo/a.py")
    call = constraints._call(call_id, "Write", args)
    prompt = constraints._prompt("prompt", 0, "Do not modify a.py. Only modify b.py.")
    request = constraints._tool_call("forbidden-call", 1, call_id, "Write", args)
    governor, session = _governor(
        constraints._trace([call], [prompt, request]),
        build_stage25_policy("V2a"),
        enable_session_backoff=True,
        enable_repeat_escalation=True,
        enable_dominant_focus=True,
    )
    governor.handle_lifecycle_event(prompt)
    for epoch in range(1, 6):
        _deliver(governor.session_ledger, epoch, subtype="E.2")
        governor.session_ledger.observe_post_intervention_call(
            is_error=True, tool_name="Write", decision_epoch=epoch + 1
        )
        governor.session_ledger.record_persistence_recovery(subtype="E.2", current_epoch=epoch)
        assert governor.session_ledger.should_backoff_rule("E.2", epoch) == (False, None)

    decision = constraints._e2_decision(
        governor, session, {call_id: call}, {request.event_id: request}, call_id,
        "Write", args,
    )
    assert decision.action is InterventionAction.BLOCK_PRE
    assert not decision.allow_execution
    assert decision.payload is not None


@pytest.mark.parametrize(
    ("variant", "b1", "clarified"),
    [(None, None, False), ("V1", None, True), ("V2a", False, True), ("V2a", True, True)],
)
def test_stage25_denial_message_is_independent_of_b1(monkeypatch, variant, b1, clarified):
    policy = (
        OnlinePolicyConfig()
        if variant is None
        else build_stage25_policy(variant, b1=b1)
    )
    governor, calls, events = _read_governor(monkeypatch, policy, reads=2)
    decision = _pre_redundant_read(governor, calls, events, "r2")
    assert decision.action is InterventionAction.BLOCK_PRE
    assert not decision.allow_execution
    assert decision.payload is not None
    assert ("policy block, not an environment failure" in decision.payload.message) == clarified
