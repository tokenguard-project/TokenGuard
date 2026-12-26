"""W1-5: concrete hints, host-verified F.4 guidance, F.2 batch filter, baselines.

Covers the three-class differentiation contract without touching the offline
RQ3 detectors:

* ``render_safe`` accepts only a sanitized short ``concrete_hint`` and keeps
  legacy no-hint output / policy digests byte-identical;
* ``GUIDE_POST`` for F.4 names only a host-verified native tool and downgrades
  on hosts (Codex) that lack that tool;
* ``REMIND_POST`` for intent drift can quote a verified short user constraint;
* parallel same-batch F.2 writes are filtered online to ``OBSERVE_ONLY``;
* the ``uniform_remind`` / ``uniform_block`` / ``uniform_escalate`` baselines.
"""

from __future__ import annotations

import json

import pytest

from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.balance.lightweight_loop import LightweightBalanceLoop
from src.engine.balance.online_proof import canonical_request_digest
from src.engine.detection.redundancy.online_engine import (
    DetectionHit,
    OnlineDetectionSession,
)
from src.engine.detection.redundancy.online_governor import OnlineGovernor
from src.engine.detection.redundancy.online_policy import (
    ACTIVE_SUBTYPES,
    AblationArm,
    InterventionAction,
    OnlinePolicyConfig,
    _sanitize_concrete_hint,
    normalize_hit_to_subtype,
    render_safe,
)
from src.engine.detection.redundancy.online_runtime import policy_digest
from src.engine.detection.redundancy.request_detection import RQ1Detector
from src.engine.evaluation.units import agent_message_indices, model_message_id
from src.engine.modeling.observation.records import (
    PendingCall,
    ReplayEvent,
    TraceBundle,
)

TID = "t"
READ_INPUT = {"file_path": "/repo/a.py"}
A_PATH = "/repo/a.py"
ACTOR = "actor-1"
DEFAULT_SCOPE = ("host", "run", TID, ACTOR, 0)
HOST_CAPABILITIES = frozenset(
    {"pre_tool_deny", "prompt_context", "in_flight_cancel"}
)
#: Default policy digest before W1-5 (kept byte-identical by inert defaults).
DEFAULT_POLICY_DIGEST = (
    "3277a7e7a4e7df23f012c3a2ff56140243a5f6c23cdbaa3d36127fe8111c6e7b"
)


# -- helpers ----------------------------------------------------------------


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


def _session(
    trace: TraceBundle, policy: OnlinePolicyConfig
) -> OnlineDetectionSession:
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


def _governor(
    session: OnlineDetectionSession,
    policy: OnlinePolicyConfig,
    *,
    scope: tuple[str, str, str, str, int] = DEFAULT_SCOPE,
) -> OnlineGovernor:
    return OnlineGovernor(
        session,
        policy=policy,
        host_capabilities=HOST_CAPABILITIES,
        balance=LightweightBalanceLoop(),
        scope=scope,
    )


def _tool_trace(
    specs: list[tuple[str, str, dict, str | None, str | None]],
    *,
    prompt: str = "inspect the repository",
) -> TraceBundle:
    """Build a trace for (call_id, tool_name, arguments, model_id, batch_id)."""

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


def _index(trace: TraceBundle):
    return (
        {call.call_id: call for call in trace.calls},
        {event.event_id: event for event in trace.events},
    )


def _pre(
    governor: OnlineGovernor,
    calls: dict[str, PendingCall],
    events: dict[str, ReplayEvent],
    call_id: str,
    *,
    turn_id: str = "turn-1",
    attempt_id: str | None = None,
    tool_name: str | None = None,
    tool_input: dict | None = None,
    cwd: str = "/repo",
    path_platform: str = "posix",
    pre_proof=None,
):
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
        pre_proof=pre_proof,
        path_platform=path_platform,
    )


def _hit(
    subtype: str,
    call_id: str | None,
    *,
    stage: str = "post",
    unit_id: str = "u1",
) -> DetectionHit:
    normalized = normalize_hit_to_subtype(subtype_override=subtype)
    assert normalized is not None
    return DetectionHit(
        unit_id=unit_id,
        node_id=f"node:{call_id or unit_id}",
        call_id=call_id,
        subtype=normalized,
        kind="test:v1",
        category="test",
        decided_by="structural",
        rationale="test rationale",
        stage=stage,  # type: ignore[arg-type]
    )


def _render(subtype: str, action: InterventionAction, **kwargs) -> str:
    normalized = normalize_hit_to_subtype(subtype_override=subtype)
    assert normalized is not None
    return render_safe(normalized, action, ref=None, repair=False, **kwargs)


# -- 1. render_safe concrete hints -----------------------------------------


def test_render_safe_f4_guide_renders_host_tool_and_target():
    message = _render(
        "F.4",
        InterventionAction.GUIDE_POST,
        concrete_hint="read(parser.py)",
    )
    assert message == (
        "Reuse this output (do not re-run); "
        "next time use read(parser.py) instead of shell."
    )
    assert len(message) <= 160
    assert "F.4" not in message
    assert "3.1" not in message


def test_f4_guide_is_reuse_first_with_and_without_hint():
    plain = _render("F.4", InterventionAction.GUIDE_POST)
    hinted = _render(
        "F.4",
        InterventionAction.GUIDE_POST,
        concrete_hint="read(parser.py)",
    )
    for message in (plain, hinted):
        folded = message.casefold()
        assert "reuse" in folded
        assert "do not re-run" in folded
        assert not folded.startswith("instead, use")
        assert len(message) <= 160
    assert "direct native tool" in plain
    assert "read(parser.py)" in hinted


def test_render_safe_remind_quotes_short_constraint():
    expected = {
        "E.1": (
            "Keep this result; stay within the requested task scope "
            "(Do not modify a.py)."
        ),
        "E.2": (
            "Keep this result; respect the user's explicit constraint "
            "(Do not modify a.py)."
        ),
        "E.3": "Keep this result and do not modify state (Do not modify a.py).",
    }
    for subtype, expected_message in expected.items():
        message = _render(
            subtype,
            InterventionAction.REMIND_POST,
            concrete_hint="Do not modify a.py",
        )
        assert message == expected_message
        assert "Do not modify a.py" in message
        assert "check whether" not in message.casefold()
        assert "?" not in message
        assert subtype not in message
        assert len(message) <= 160


def test_render_safe_f1_and_f2_hints():
    f1 = _render(
        "F.1",
        InterventionAction.GUIDE_POST,
        concrete_hint="src/parser.py",
    )
    assert f1 == "Keep this result; narrow the next read to src/parser.py."
    assert "src/parser.py" in f1
    assert "check whether" not in f1.casefold()
    assert "?" not in f1
    f2 = _render(
        "F.2",
        InterventionAction.GUIDE_POST,
        concrete_hint="one edit(parser.py)",
    )
    assert f2 == (
        "Keep this result; combine remaining edits into one edit(parser.py)."
    )
    assert "one edit(parser.py)" in f2
    assert "check whether" not in f2.casefold()
    assert "?" not in f2


def test_render_safe_block_pre_appends_hint_only_when_room():
    plain = _render("A.1", InterventionAction.BLOCK_PRE)
    with_hint = _render(
        "A.1",
        InterventionAction.BLOCK_PRE,
        concrete_hint="read(a.py)",
    )
    assert with_hint == plain[:-1] + " (read(a.py))."
    assert len(with_hint) <= 160
    clarified = _render(
        "A.1",
        InterventionAction.BLOCK_PRE,
        policy_clarified=True,
        concrete_hint="read(a.py)",
    )
    # The long clarified denial has no room left for the hint.
    assert "(read(a.py))" not in clarified


@pytest.mark.parametrize(
    "leaked",
    ["F.4", "use 2.2 instead", "read(a.py) F.4", "3.1", "e.2"],
)
def test_concrete_hint_sanitizer_rejects_internal_code_leaks(leaked):
    baseline = _render("F.4", InterventionAction.GUIDE_POST)
    message = _render(
        "F.4",
        InterventionAction.GUIDE_POST,
        concrete_hint=leaked,
    )
    assert _sanitize_concrete_hint(leaked) is None
    assert message == baseline
    assert "Reuse this output (do not re-run)" in message
    assert "use the direct native tool" in message


def test_concrete_hint_sanitizer_collapses_controls_and_truncates():
    assert _sanitize_concrete_hint("  read(a.py)\n\t\x07 ") == "read(a.py)"
    assert _sanitize_concrete_hint(None) is None
    assert _sanitize_concrete_hint("   ") is None
    long_hint = "read(" + "a" * 120 + ".py)"
    sanitized = _sanitize_concrete_hint(long_hint)
    assert sanitized is not None
    assert len(sanitized) <= 80
    message = _render(
        "F.4",
        InterventionAction.GUIDE_POST,
        concrete_hint=long_hint,
    )
    assert len(message) <= 160
    assert "\n" not in message


def test_no_hint_render_and_default_policy_digest_unchanged():
    assert (
        _render("F.4", InterventionAction.GUIDE_POST, concrete_hint=None)
        == _render("F.4", InterventionAction.GUIDE_POST)
    )
    default = OnlinePolicyConfig()
    assert policy_digest(default) == DEFAULT_POLICY_DIGEST
    assert "strategy_mode" not in default.canonical_policy_payload()
    assert (
        default.canonical_policy_payload()
        == OnlinePolicyConfig(
            strategy_mode="differentiated"
        ).canonical_policy_payload()
    )


def test_strategy_mode_validation_and_canonical_payload():
    with pytest.raises(ValueError, match="invalid_strategy_mode"):
        OnlinePolicyConfig(strategy_mode="uniform_everything")  # type: ignore[arg-type]
    for mode in (
        "uniform_remind",
        "uniform_block",
        "uniform_escalate",
    ):
        cfg = OnlinePolicyConfig(strategy_mode=mode)  # type: ignore[arg-type]
        assert cfg.canonical_policy_payload()["strategy_mode"] == mode
        assert policy_digest(cfg) != DEFAULT_POLICY_DIGEST


# -- 2. host-verified F.4 guidance & constraint quotes ----------------------


def _f4_shell_governor(
    host: str,
    *,
    tool_name: str,
    command: str,
) -> tuple[OnlineGovernor, dict[str, PendingCall], dict[str, ReplayEvent]]:
    trace = _tool_trace(
        [("c1", tool_name, {"command": command}, "md-1", "batch-1")]
    )
    policy = OnlinePolicyConfig()
    scope = (host, "run", TID, ACTOR, 0)
    governor = _governor(
        _session(trace, policy), policy, scope=scope
    )
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _pre(governor, calls, events, "c1", tool_name=tool_name)
    return governor, calls, events


@pytest.mark.parametrize(
    ("host", "tool_name", "command", "expected"),
    [
        (
            "dsh",
            "pwsh",
            "Get-Content src/app.py",
            "Reuse this output (do not re-run); "
            "next time use read(app.py) instead of shell.",
        ),
        (
            "claude",
            "Bash",
            "cat src/app.py",
            "Reuse this output (do not re-run); "
            "next time use Read(app.py) instead of shell.",
        ),
        (
            "opencode",
            "bash",
            "grep -n main src/app.py",
            "Reuse this output (do not re-run); "
            "next time use grep(app.py) instead of shell.",
        ),
    ],
)
def test_f4_guide_uses_host_verified_native_tool(
    host, tool_name, command, expected
):
    governor, _calls, _events = _f4_shell_governor(
        host, tool_name=tool_name, command=command
    )
    decision = governor._deliver_hit(_hit("F.4", "c1"), turn_id="turn-1")
    assert decision.action is InterventionAction.GUIDE_POST
    assert decision.payload is not None
    assert decision.payload.message == expected
    assert len(decision.payload.message) <= 160
    assert "F.4" not in decision.payload.message


def test_f4_guide_downgrades_on_codex_without_native_read_tool():
    governor, _calls, _events = _f4_shell_governor(
        "codex",
        tool_name="shell_command",
        command="cat src/app.py",
    )
    decision = governor._deliver_hit(_hit("F.4", "c1"), turn_id="turn-1")
    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.payload is None
    assert decision.audit.reason_code == "guide_host_tool_unavailable:F.4"
    assert decision.allow_execution is True


def test_e2_remind_quotes_verified_user_constraint():
    args = {"file_path": "/repo/a.py", "content": "x = 1\n"}
    trace = _tool_trace(
        [("w1", "Write", args, "md-1", "batch-1")],
        prompt="只读模式，禁止修改 a.py",
    )
    policy = OnlinePolicyConfig()
    governor = _governor(_session(trace, policy), policy)
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _pre(governor, calls, events, "w1", tool_name="Write")
    decision = governor._deliver_hit(_hit("E.2", "w1"), turn_id="turn-1")
    assert decision.action is InterventionAction.REMIND_POST
    assert decision.payload is not None
    assert decision.payload.message == (
        "Keep this result; respect the user's explicit constraint "
        "(禁止修改 a.py)."
    )
    assert "E.2" not in decision.payload.message
    assert "check whether" not in decision.payload.message.casefold()
    assert "?" not in decision.payload.message


# -- 3. online same-batch F.2 parallel write filter -------------------------


def _edit_args(old: str, new: str, path: str = "/repo/a.py") -> dict:
    return {"file_path": path, "old_string": old, "new_string": new}


def test_f2_same_batch_parallel_writes_are_observed_only():
    specs = [
        ("c1", "Edit", _edit_args("a", "b"), "md-1", "batch-1"),
        ("c2", "Edit", _edit_args("b", "c"), "md-1", "batch-1"),
    ]
    trace = _tool_trace(specs)
    policy = OnlinePolicyConfig()
    governor = _governor(_session(trace, policy), policy)
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _pre(governor, calls, events, "c1", tool_name="Edit")
    _pre(governor, calls, events, "c2", tool_name="Edit")

    decision = governor._deliver_hit(_hit("F.2", "c2"), turn_id="turn-1")
    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.payload is None
    assert (
        decision.audit.reason_code
        == "online_f2_same_batch_parallel_writes"
    )


def test_f2_writes_across_distinct_model_decisions_still_guide():
    specs = [
        ("c1", "Edit", _edit_args("a", "b"), "md-1", "batch-1"),
        ("c2", "Edit", _edit_args("b", "c"), "md-2", "batch-2"),
    ]
    trace = _tool_trace(specs)
    policy = OnlinePolicyConfig()
    governor = _governor(_session(trace, policy), policy)
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _pre(governor, calls, events, "c1", tool_name="Edit")
    _pre(governor, calls, events, "c2", tool_name="Edit")

    decision = governor._deliver_hit(_hit("F.2", "c2"), turn_id="turn-1")
    assert decision.action is InterventionAction.GUIDE_POST
    assert decision.payload is not None
    assert "combine" in decision.payload.message.casefold()
    assert "check whether" not in decision.payload.message.casefold()
    assert "?" not in decision.payload.message
    assert decision.audit.reason_code is None


def test_f2_same_model_decision_without_batch_is_parallel():
    specs = [
        ("c1", "Edit", _edit_args("a", "b"), "md-1", None),
        ("c2", "Edit", _edit_args("b", "c"), "md-1", None),
    ]
    trace = _tool_trace(specs)
    policy = OnlinePolicyConfig()
    governor = _governor(_session(trace, policy), policy)
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _pre(governor, calls, events, "c1", tool_name="Edit")
    _pre(governor, calls, events, "c2", tool_name="Edit")

    decision = governor._deliver_hit(_hit("F.2", "c2"), turn_id="turn-1")
    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert (
        decision.audit.reason_code
        == "online_f2_same_batch_parallel_writes"
    )


def test_f2_same_batch_different_targets_are_not_suppressed():
    specs = [
        ("c1", "Edit", _edit_args("a", "b", "/repo/a.py"), "md-1", "batch-1"),
        ("c2", "Edit", _edit_args("b", "c", "/repo/b.py"), "md-1", "batch-1"),
    ]
    trace = _tool_trace(specs)
    policy = OnlinePolicyConfig()
    governor = _governor(_session(trace, policy), policy)
    calls, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _pre(governor, calls, events, "c1", tool_name="Edit")
    _pre(governor, calls, events, "c2", tool_name="Edit")

    decision = governor._deliver_hit(_hit("F.2", "c2"), turn_id="turn-1")
    assert decision.action is InterventionAction.GUIDE_POST
    assert decision.payload is not None


# -- 4. strategy_mode baselines ---------------------------------------------


def test_uniform_remind_maps_all_active_subtypes_to_remind():
    caps = frozenset({"pre_tool_deny", "prompt_context", "in_flight_cancel"})
    cfg = OnlinePolicyConfig(strategy_mode="uniform_remind")
    for subtype in sorted(ACTIVE_SUBTYPES):
        normalized = normalize_hit_to_subtype(subtype_override=subtype)
        assert normalized is not None
        for stage in ("pre", "post", "reply", "turn_end"):
            action = cfg.resolve_action(
                normalized,
                stage=stage,  # type: ignore[arg-type]
                host_capabilities=caps,
            )
            assert action is InterventionAction.REMIND_POST, (subtype, stage)


def test_uniform_remind_governor_emits_remind_for_f4():
    governor, _calls, _events = _f4_shell_governor(
        "dsh", tool_name="pwsh", command="Get-Content src/app.py"
    )
    governor._policy = OnlinePolicyConfig(strategy_mode="uniform_remind")
    decision = governor._deliver_hit(_hit("F.4", "c1"), turn_id="turn-1")
    assert decision.action is InterventionAction.REMIND_POST
    assert decision.payload is not None
    folded = decision.payload.message.casefold()
    assert "instead," not in folded
    assert "reuse this output" in folded
    assert "read(app.py)" in decision.payload.message
    assert "check whether" not in folded
    assert "?" not in decision.payload.message


def test_uniform_block_maps_pre_to_block_and_other_stages_to_remind():
    caps = frozenset({"pre_tool_deny", "prompt_context", "in_flight_cancel"})
    cfg = OnlinePolicyConfig(strategy_mode="uniform_block")
    for subtype in sorted(ACTIVE_SUBTYPES):
        normalized = normalize_hit_to_subtype(subtype_override=subtype)
        assert normalized is not None
        assert (
            cfg.resolve_action(
                normalized, stage="pre", host_capabilities=caps
            )
            is InterventionAction.BLOCK_PRE
        )
        for stage in ("post", "reply", "turn_end"):
            assert (
                cfg.resolve_action(
                    normalized,
                    stage=stage,  # type: ignore[arg-type]
                    host_capabilities=caps,
                )
                is InterventionAction.REMIND_POST
            )
    no_deny = frozenset({"prompt_context"})
    assert (
        cfg.resolve_action(
            normalize_hit_to_subtype(subtype_override="F.4"),  # type: ignore[arg-type]
            stage="pre",
            host_capabilities=no_deny,
        )
        is InterventionAction.REMIND_POST
    )


def test_uniform_escalate_first_reminds_then_blocks_later_decision(
    monkeypatch,
):
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    calls = tuple(
        _call(
            f"r{index}",
            "Read",
            dict(READ_INPUT),
            message_index=index - 1,
        )
        for index in range(1, 4)
    )
    events_list: list[ReplayEvent] = [
        _event(
            "prompt",
            0,
            "message",
            role="user",
            origin="human",
            content="Read the same file.",
            visible_text="Read the same file.",
        )
    ]
    order = 1
    for index in range(1, 4):
        events_list.append(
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
            events_list.append(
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
    trace = _trace(calls, tuple(events_list))
    policy = OnlinePolicyConfig(strategy_mode="uniform_escalate")
    governor = _governor(_session(trace, policy), policy)
    calls_by_id, events = _index(trace)

    governor.handle_lifecycle_event(events["prompt"])
    baseline = _pre(governor, calls_by_id, events, "r1", attempt_id="attempt-r1")
    assert baseline.allow_execution is True
    assert baseline.hit is None
    digest = canonical_request_digest(calls_by_id["r1"])
    assert digest is not None
    governor.handle_post_tool_result(
        turn_id="turn-1",
        event=events["r1-result"],
        call_succeeded=True,
        tool_name="Read",
        proof_facts={
            "target": A_PATH,
            "selector": "read",
            "operation": "file_read",
            "digest": digest,
            "ref": "ref-1",
            "status": "success",
            "actor": ACTOR,
            "epoch": 0,
            "expires_at": 4102444800.0,
            "ranges": [[0, 9]],
            "complete": True,
            "truncated": False,
            "inputs": [],
            "input_coverage": True,
            "source_id": "src-1",
        },
    )

    first = _pre(
        governor, calls_by_id, events, "r2", attempt_id="attempt-r2"
    )
    assert first.hit is not None
    assert first.hit.subtype.policy_subtype == "A.1"
    assert first.action is InterventionAction.REMIND_POST
    assert first.allow_execution is True
    assert first.payload is not None
    folded_first = first.payload.message.casefold()
    assert folded_first.strip()
    assert "do not repeat" in folded_first
    assert "check whether" not in folded_first
    assert "?" not in first.payload.message
    target_key = governor._audit_target_key("attempt-r2")
    assert target_key is not None
    assert governor.ack(
        first.payload.delivery_id, stage="written", evidence_id="ev-w-r2"
    )
    assert governor.ack(
        first.payload.delivery_id, stage="host_applied", evidence_id="ev-h-r2"
    )
    assert governor.confirm_delivery(first.payload.delivery_id)

    proof = governor.build_pre_proof(
        attempt_id="attempt-r3",
        call=calls_by_id["r3"],
        facts={
            "target": A_PATH,
            "selector": "read",
            "operation": "file_read",
            "producer": "attempt-r1",
            "required": [[0, 9]],
            "source_id": "src-1",
            "flags": {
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
            },
        },
    )
    assert proof is not None
    second = _pre(
        governor,
        calls_by_id,
        events,
        "r3",
        attempt_id="attempt-r3",
        pre_proof=proof,
    )
    assert second.hit is not None
    assert second.hit.subtype.policy_subtype == "A.1"
    assert second.action is InterventionAction.BLOCK_PRE
    assert second.allow_execution is False
    assert second.payload is not None
    assert "not executed" in second.payload.message.casefold()
    assert "A.1" not in second.payload.message
    assert ("A.1", target_key) in governor._escalated_targets


def test_uniform_escalate_same_model_decision_does_not_block():
    calls = (
        _call(
            "c1",
            "Read",
            dict(READ_INPUT),
            message_index=0,
            model_decision_id="md-1",
            batch_id="batch-1",
        ),
    )
    trace = _trace(
        calls,
        (
            _event(
                "prompt",
                0,
                "message",
                role="user",
                origin="human",
                content="Read.",
                visible_text="Read.",
            ),
            _event(
                "c1-call",
                1,
                "tool_call",
                call_id="c1",
                tool_name_raw="Read",
                arguments=dict(READ_INPUT),
                argument_status="valid",
            ),
        ),
    )
    policy = OnlinePolicyConfig(strategy_mode="uniform_escalate")
    governor = _governor(_session(trace, policy), policy)
    calls_by_id, events = _index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    _pre(governor, calls_by_id, events, "c1", attempt_id="attempt-c1")

    # Record one earlier reminder in this same decision epoch directly: the
    # epoch comparison must not treat it as a later model decision.
    epoch = governor._cooldown_ordinal(
        "turn-1",
        attempt_id="attempt-c1",
        model_decision_id="md-1",
        decision_batch_id="batch-1",
    )
    target_key = governor._audit_target_key("attempt-c1")
    governor._escalated_targets.add(("A.1", target_key))
    governor._escalation_epochs[("A.1", target_key)] = (
        epoch,
        "del-1",
        False,
    )
    assert (
        governor._uniform_escalation_ready("A.1", target_key, epoch + 1)
        is False
    )
    governor._escalation_epochs[("A.1", target_key)] = (epoch, "del-1", True)
    assert (
        governor._uniform_escalation_ready("A.1", target_key, epoch) is False
    )
    assert (
        governor._uniform_escalation_ready("A.1", target_key, epoch + 1)
        is True
    )
    assert ("A.1", target_key) in governor._escalated_targets
