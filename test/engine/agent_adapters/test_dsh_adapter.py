"""Tests for the DSH 0.2.3-alpha.3 pure-native adapter and IPC bridge."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import src.engine.detection.redundancy.online_engine as online_engine
from src.engine.agent_adapters import dsh as dsh_module
from src.engine.agent_adapters.contracts import AgentAdapterContractError
from src.engine.agent_adapters.dsh import (
    _LIVE_TRACE_CONTEXT,
    DSH_EVENTS,
    DSH_NATIVE_CAPABILITIES,
    DshOnlineBridge,
    _adapt_dsh_live,
    _tool_output_text,
    parse_dsh_event,
    to_pending_call_and_event,
    to_post_result_event,
    validate_dsh_output,
)
from src.engine.balance.online_proof import canonical_request_digest
from src.engine.detection.redundancy.ineff_candidates import _GraphView
from src.engine.detection.redundancy.ineff_facts import (
    _actual_read_span,
    dedicated_tools,
)
from src.engine.detection.redundancy.judge import RedundancyVerdict
from src.engine.detection.redundancy.online_governor import OnlineGovernor
from src.engine.detection.redundancy.online_policy import (
    PROVISIONAL_DEFAULT_ACTIONS,
    AblationArm,
    InterventionAction,
    OnlinePolicyConfig,
)
from src.engine.detection.redundancy.online_runtime import build_stage25_policy
from src.engine.modeling.graph.direct_agent import _call_entity_keys
from src.engine.modeling.observation.actions import adapt_call
from src.harness.dsh_bridge import serve_frames, serve_ndjson_stream
from src.harness.native_session import (
    run_for,
    serve_run,
    stop_run,
    submit,
)
from src.harness.receipt_store import SessionKey
from src.harness.user_plugin.config import PluginConfig
from src.harness.user_plugin.policy import resolve_policy
from src.harness.user_plugin.sessions import SessionManager

SESSION = "dsh-native-session"
RUN = "dsh-run-1"
TURN = "dsh-turn-1"
AGENT = "dsh-agent"
CWD = "D:/repo"
FILE = "D:/repo/a.py"


def _event(
    name: str,
    call_id: str | None = None,
    *,
    session_id: str = SESSION,
    run_id: str = RUN,
    turn_id: str = TURN,
    attempt_id: str | None = None,
    agent_id: str = AGENT,
    generation: int = 0,
    event_id: str | None = None,
    tool_name: str | None = "read",
    tool_input: dict | None = None,
    tool_output: object = None,
    cwd: str = CWD,
    is_error: bool = False,
    has_live_handle: bool = False,
    natural_completed: bool = False,
    is_final_deliverable: bool | None = None,
    proof_facts: dict | None = None,
    step_id: str | None = None,
    transient: bool = False,
) -> dict:
    data: dict = {
        "event": name,
        "event_id": event_id
        or f"evt:{session_id}:{run_id}:{turn_id}:{call_id or name}",
        "session_id": session_id,
        "run_id": run_id,
        "turn_id": turn_id,
        "agent_id": agent_id,
        "generation": generation,
        "cwd": cwd,
    }
    if step_id is not None:
        data["step_id"] = step_id
    if call_id is not None:
        data["call_id"] = call_id
        data["attempt_id"] = attempt_id or call_id
    elif attempt_id is not None:
        data["attempt_id"] = attempt_id
    if tool_name is not None:
        data["tool_name"] = tool_name
    if tool_input is not None:
        data["tool_input"] = tool_input
    if tool_output is not None:
        data["tool_output"] = tool_output
    if is_error:
        data["is_error"] = True
    if has_live_handle:
        data["has_live_handle"] = True
    if natural_completed:
        data["natural_completed"] = True
    if is_final_deliverable is not None:
        data["is_final_deliverable"] = is_final_deliverable
    if proof_facts is not None:
        data["proof_facts"] = proof_facts
    if transient:
        data["transient"] = True
    return data


def _pre(
    call_id: str, *, session_id: str = SESSION, **fields
) -> dict:
    return _event(
        "tools/pre-execute",
        call_id,
        session_id=session_id,
        tool_input={"path": FILE},
        **fields,
    )


def _post(
    call_id: str,
    *,
    session_id: str = SESSION,
    is_error: bool = False,
    transient: bool = True,
    **fields,
) -> dict:
    payload = _event(
        "tools/post-execute",
        call_id,
        session_id=session_id,
        tool_input={"path": FILE},
        tool_output={"content": "a\n"},
        is_error=is_error,
        **fields,
    )
    if transient:
        payload["transient"] = True
    return payload


def _result(
    call_id: str,
    *,
    session_id: str = SESSION,
    is_error: bool = False,
    tool_output: object = None,
    transient: bool = False,
    **fields,
) -> dict:
    return _event(
        "tools/result",
        call_id,
        session_id=session_id,
        tool_input={"path": FILE},
        tool_output=(
            {"content": "a\n"} if tool_output is None else tool_output
        ),
        is_error=is_error,
        transient=transient,
        **fields,
    )


def _in_flight(call_id: str, **kwargs) -> dict:
    return _event("tools/in-flight", call_id, **kwargs)


def _native_terminal(
    call_id: str,
    *,
    session_id: str = SESSION,
    turn_id: str = TURN,
    step_id: str | None = "1",
    tool_output: object = None,
    tool_name: str | None = "edit",
    **fields,
) -> dict:
    """A terminal snapshot in the real DSH native shape.

    ``terminalEvent`` in ``src/harness/dsh_plugin/index.ts`` never carries
    ``tool_input`` or ``cwd``; the pre-execute snapshot is the only source of
    the request arguments and working directory.
    """

    payload = _event(
        "tools/result",
        call_id,
        session_id=session_id,
        turn_id=turn_id,
        step_id=step_id,
        tool_name=tool_name,
        tool_input=None,
        tool_output=(
            {"content": "a\n"} if tool_output is None else tool_output
        ),
        cwd=None,
        **fields,
    )
    payload.pop("tool_input", None)
    payload.pop("cwd", None)
    return payload


def _pre_step(**fields) -> dict:
    return _event("agent/pre-step", tool_name=None, **fields)


def _turn_end(**fields) -> dict:
    return _event("agent/turn-end", tool_name=None, **fields)


def _session_end(**fields) -> dict:
    return _event("session/end", tool_name=None, **fields)


def _ack(
    delivery_id: str,
    stage: str,
    evidence_id: str,
    *,
    session_id: str = SESSION,
) -> dict:
    return {
        "kind": "ack",
        "session_id": session_id,
        "run_id": RUN,
        "actor": AGENT,
        "delivery_id": delivery_id,
        "stage": stage,
        "evidence_id": evidence_id,
    }


def _establish_prior_read(
    bridge: DshOnlineBridge, *, session_id: str = SESSION
) -> None:
    """Make one successful read, so the identical next read is redundant."""

    assert bridge.handle_event(_pre("call-0", session_id=session_id)) == {
        "decision": "allow"
    }
    assert bridge.handle_event(_post("call-0", session_id=session_id)) == {}
    assert bridge.handle_event(_result("call-0", session_id=session_id)) == {}


PROOF_TARGET = FILE.casefold()
RESULT_SOURCE = "dsh-result-source"


def _proof_flags() -> dict[str, bool]:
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
        "visible": True,
        "transport": True,
    }


def _result_proof(call_id: str) -> dict[str, object]:
    parsed = parse_dsh_event(_pre(call_id))
    call, _event = to_pending_call_and_event(parsed, seq=0)
    return {
        "target": PROOF_TARGET,
        "selector": PROOF_TARGET,
        "operation": "file_read",
        "digest": canonical_request_digest(call),
        "ref": "ref",
        "status": "success",
        "actor": "dsh",
        "source_id": RESULT_SOURCE,
        "epoch": 0,
        "expires_at": time.time() + 3600,
        "complete": True,
        "truncated": False,
        "input_coverage": True,
        "ranges": [],
        "inputs": [],
    }


def _pre_proof(producer: str = "call-0") -> dict[str, object]:
    return {
        "target": PROOF_TARGET,
        "selector": PROOF_TARGET,
        "operation": "file_read",
        "producer": producer,
        "source_id": RESULT_SOURCE,
        "required": [],
        "flags": _proof_flags(),
    }


def _trusted_read(
    bridge: DshOnlineBridge,
    call_id: str = "call-0",
    *,
    session_id: str = SESSION,
) -> None:
    """Record one real read with runner-owned proof facts."""

    assert bridge.handle_event(
        _pre(call_id, session_id=session_id)
    ) == {"decision": "allow"}
    assert bridge.handle_event(
        _result(
            call_id,
            session_id=session_id,
            proof_facts=_result_proof(call_id),
        )
    ) == {}


def _cancel_policy() -> OnlinePolicyConfig:
    """The default policy with A.1 routed to in-flight cancellation."""

    actions = dict(PROVISIONAL_DEFAULT_ACTIONS)
    actions["A.1"] = InterventionAction.CANCEL_IN_FLIGHT
    return OnlinePolicyConfig(subtype_actions=actions)


def _cancel_bridge(*, enable_in_flight: bool = False) -> DshOnlineBridge:
    return DshOnlineBridge(
        policy=_cancel_policy(),
        enable_in_flight=enable_in_flight,
    )


# -- 1. output hard gates ---------------------------------------------------


def test_validate_rejects_updated_input() -> None:
    with pytest.raises(AgentAdapterContractError) as excinfo:
        validate_dsh_output(
            {"decision": "allow", "updatedInput": {"path": "b.py"}}
        )

    assert excinfo.value.code == "DSH_UPDATED_INPUT_FORBIDDEN"


def test_validate_rejects_nested_updated_input() -> None:
    with pytest.raises(AgentAdapterContractError) as excinfo:
        validate_dsh_output({"meta": [{"updatedInput": {}}]})

    assert excinfo.value.code == "DSH_UPDATED_INPUT_FORBIDDEN"


@pytest.mark.parametrize("reason", [None, "", "   "])
def test_validate_rejects_deny_without_non_blank_reason(
    reason: object,
) -> None:
    payload: dict = {"decision": "deny"}
    if reason is not None:
        payload["reason"] = reason

    with pytest.raises(AgentAdapterContractError) as excinfo:
        validate_dsh_output(payload)

    assert excinfo.value.code == "DSH_EMPTY_DENY_REASON"


def test_validate_accepts_the_rendered_shapes() -> None:
    validate_dsh_output({"decision": "allow"})
    validate_dsh_output({"decision": "deny", "reason": "redundant read"})
    validate_dsh_output(
        {"additionalContexts": ["use the evidence you already have"]}
    )
    validate_dsh_output(
        {"decision": "cancel", "call_id": "c1", "run_id": RUN}
    )


def test_capabilities_and_event_set_are_pinned() -> None:
    assert DSH_EVENTS == frozenset(
        {
            "tools/pre-execute",
            "tools/post-execute",
            "tools/result",
            "tools/in-flight",
            "agent/pre-step",
            "agent/turn-end",
            "session/end",
        }
    )
    assert DSH_NATIVE_CAPABILITIES == frozenset(
        {"pre_tool_deny", "in_flight_cancel", "prompt_context"}
    )


def test_unknown_event_is_a_coded_contract_error() -> None:
    with pytest.raises(AgentAdapterContractError) as excinfo:
        parse_dsh_event(_event("tools/during", "call-x"))

    assert excinfo.value.code == "DSH_UNKNOWN_EVENT"


def test_parse_accepts_identity_aliases() -> None:
    parsed = parse_dsh_event(
        {
            "event_name": "tools/pre-execute",
            "session_id": SESSION,
            "run_id": RUN,
            "turn_id": TURN,
            "call_id": "call-alias",
            "tool": "read",
            "tool_input": {"path": FILE},
            "output": "text",
            "has_live_handle": True,
        }
    )

    assert parsed.event_name == "tools/pre-execute"
    assert parsed.call_id == "call-alias"
    assert parsed.tool_name == "read"
    assert parsed.tool_output == "text"
    assert parsed.has_live_handle is True


@pytest.mark.parametrize(
    ("message_fields", "expected"),
    [
        ({"content": "  First line\nSecond line  "}, "  First line\nSecond line  "),
        ({"visible_text": "Visible text", "content": "Fallback"}, "Visible text"),
        (
            {"content": [
                {"type": "text", "text": "  First line  "},
                {"type": "image", "text": "skip this"},
                {"type": "text", "text": "Second line\nThird line"},
            ]},
                "  First line  \nSecond line\nThird line",
        ),
        ({"visible_text": None, "content": None}, None),
        ({"content": [{"type": "image", "text": "skip this"}]}, None),
    ],
    ids=["string", "visible-text", "text-blocks", "null", "non-text-blocks"],
)
def test_message_content_and_visible_text_are_extracted_cleanly(
    message_fields: dict, expected: str | None
) -> None:
    payload = {**_event("user/message", tool_name=None), **message_fields}
    parsed = parse_dsh_event(payload)
    event = DshOnlineBridge._message_event(parsed, seq=0, kind="user")
    assert parsed.visible_text == expected
    assert event.content == expected
    assert event.visible_text == expected


def test_delegated_prompt_binds_once_and_inherits_parent_constraints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = DshOnlineBridge(policy=build_stage25_policy("W1-MATURE-V30"))
    parent = bridge._runtime_for("parent").governor._staged_levers
    governor = bridge._runtime_for(SESSION).governor
    child = governor._staged_levers
    assert parent is not None
    assert child is not None
    assert child.finish is not None
    finish = child.finish
    parent.set_constraints(["Do not edit generated files"])
    child.set_constraints(["Keep the public API unchanged"])
    child.set_checklist_items(["Verify the parser result"])
    binder = Mock(wraps=child.bind_delegated_prompt)
    monkeypatch.setattr(child, "bind_delegated_prompt", binder)
    prompt = "Inspect parser.py and report the failing rule."

    bridge.handle_event({
        **_event("user/message", tool_name=None, event_id="first-delegation"),
        "parent_session_id": "parent",
        "origin": "delegated",
        "content": [{"type": "text", "text": prompt}],
    })
    assert child.is_subagent is True
    assert child.delegated_prompt == prompt

    bridge.handle_event({
        **_pre_step(event_id="later-delegation"),
        "parent_session_id": "parent",
        "delegated_prompt": "Replace the parser implementation.",
        "inherited_constraints": ["Do not run tests"],
    })
    binder.assert_called_once_with(
        prompt, inherited_constraints=("Do not edit generated files",)
    )
    assert governor._staged_levers is child
    assert child.finish is finish
    assert child.latest_user_message == prompt
    assert child.delegated_prompt == prompt
    assert child._checklist_items == ("Verify the parser result",)
    assert child.constraints == (
        "Keep the public API unchanged",
        "Do not edit generated files",
    )


# -- 2. four pinned state-machine sequences --------------------------------


def _spy_post(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []
    original = OnlineGovernor.handle_post_tool_result

    def spy(self, **kwargs):
        seen.append(kwargs["event"].call_id)
        return original(self, **kwargs)

    monkeypatch.setattr(OnlineGovernor, "handle_post_tool_result", spy)
    return seen


def _deny_pre(bridge: DshOnlineBridge, call_id: str) -> dict:
    return bridge.handle_event(
        _pre(
            call_id,
            is_final_deliverable=False,
            proof_facts=_pre_proof(),
        )
    )


def test_default_v30_post_execute_skips_folding_and_output_rewriting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = PluginConfig(state_dir=str(tmp_path), semantic_mode_preference="local_only")
    resolution = resolve_policy(cfg, environ={})
    assert resolution.resolved_base_preset == "W1-MATURE-V30"
    bridge = DshOnlineBridge(policy=resolution.policy_config)
    governor = bridge._runtime_for(SESSION).governor
    shaper = Mock(return_value={"replacement_content": "shortened output"})
    monkeypatch.setattr(governor, "evaluate_post_execute_shaping", shaper)
    call_id = "large-shell-output"
    request = {"tool_name": "shell", "tool_input": {"command": "pytest -q"}}
    original = "A long line in the test log.\n" * 1_000
    bridge.handle_event(_event("tools/pre-execute", call_id, **request))
    post = _event(
        "tools/post-execute",
        call_id,
        tool_output={"content": original, "exit_code": 0},
        **request,
    )

    assert bridge.handle_event(post) == {}
    shaper.assert_not_called()
    record = bridge._calls[bridge._call_key(parse_dsh_event(post))]
    assert record.provisional is not None
    assert _tool_output_text(record.provisional.tool_output) == original


def test_early_deny_result_only_cleans_without_observing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A denied call never enters the graph; its result is a receipt."""

    bridge = DshOnlineBridge()
    _trusted_read(bridge)
    seen = _spy_post(monkeypatch)

    denied = _deny_pre(bridge, "call-1")
    assert denied["decision"] == "deny"
    assert denied["reason"].strip()

    key = next(
        key for key in bridge._calls if key.call_id == "call-1"
    )
    record = bridge._calls[key]
    assert record.phase == "denied"
    delivery_id = record.delivery_id
    assert delivery_id is not None

    assert (
        bridge.handle_event(_matching_denial_result("call-1", denied["reason"]))
        == {}
    )

    # The result was a denial receipt, not an execution outcome.
    assert seen == []
    assert record.phase == "cleared"
    assert bridge.live_calls == set()
    assert bridge._hits.get(key) is None

    governor = bridge._runtimes[SESSION].governor
    state = governor._deliveries[delivery_id]
    assert state.receipts["host_applied"].evidence_id
    graph, _ = governor._session._builder.full_graph()
    assert f"tool-execution:{SESSION}:call-1" not in graph.nodes


def test_stray_post_after_deny_is_not_observed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = DshOnlineBridge()
    _trusted_read(bridge)
    seen = _spy_post(monkeypatch)

    denied = _deny_pre(bridge, "call-1")
    assert denied["decision"] == "deny"
    assert bridge.handle_event(_post("call-1")) == {}
    assert (
        bridge.handle_event(_matching_denial_result("call-1", denied["reason"]))
        == {}
    )

    assert seen == []
    assert bridge.live_calls == set()


def test_post_then_result_observes_the_call_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The post holds a transient; only the frozen result settles."""

    bridge = DshOnlineBridge()
    seen = _spy_post(monkeypatch)

    assert bridge.handle_event(_pre("r1")) == {"decision": "allow"}
    assert bridge.handle_event(_post("r1")) == {}

    # The post must not create a result observation.
    assert seen == []
    graph, _ = (
        bridge._runtimes[SESSION].governor._session._builder.full_graph()
    )
    assert "tool-result:" not in " ".join(graph.nodes)

    assert bridge.handle_event(_result("r1")) == {}
    assert bridge.handle_event(_result("r1")) == {}
    assert bridge.handle_event(_post("r1")) == {}

    assert seen == ["r1"]
    key = next(key for key in bridge._calls if key.call_id == "r1")
    assert bridge._calls[key].phase == "observed"
    assert bridge.live_calls == set()


def test_result_only_terminal_is_observed_once() -> None:
    bridge = DshOnlineBridge()
    assert bridge.handle_event(_result("only")) == {}
    key = next(key for key in bridge._calls if key.call_id == "only")
    assert bridge._calls[key].phase == "observed"
    assert bridge.handle_event(_result("only")) == {}


def test_final_terminal_wins_over_a_transient_post_success() -> None:
    bridge = DshOnlineBridge()
    assert bridge.handle_event(_pre("err")) == {"decision": "allow"}
    assert bridge.handle_event(_post("err", is_error=False)) == {}
    assert bridge.handle_event(_result("err", is_error=True)) == {}

    key = next(key for key in bridge._calls if key.call_id == "err")
    assert bridge._calls[key].terminal.is_error is True


@pytest.mark.parametrize(
    ("tool_output", "expected"),
    [
        (
            [{"type": "text", "text": "line1\nline2\nline3"}],
            "line1\nline2\nline3",
        ),
        (
            {
                "content": [
                    {"type": "text", "text": "part1\nline2"},
                    {"type": "text", "text": "part2"},
                ]
            },
            "part1\nline2\npart2",
        ),
    ],
)
def test_tool_output_text_preserves_multiline_read_blocks(
    tool_output: object, expected: str
) -> None:
    """W3 T0017: escaped JSON flattened F.1 reads to a 1/1 projection."""

    assert _tool_output_text(tool_output) == expected
    assert "\\n" not in _tool_output_text(tool_output)

    parsed = parse_dsh_event(_result("read-w3", tool_output=tool_output))
    event = to_post_result_event(parsed, seq=0)

    assert event.kind == "tool_result"
    assert event.status == "success"
    assert event.result_status == "complete"
    assert event.content == expected
    assert "\\n" not in event.content
    assert _actual_read_span(None, event.content) == (
        1,
        len(expected.splitlines()),
    )


@pytest.mark.parametrize(
    ("tool_output", "expected_text"),
    [
        (
            [{"type": "text", "text": "ENOENT: no such file"}],
            "ENOENT: no such file",
        ),
        ({"error": "ENOENT: no such file"}, "ENOENT: no such file"),
        ({"stderr": "ENOENT: no such file"}, "ENOENT: no such file"),
    ],
)
def test_error_result_extracts_text_and_is_never_success(
    tool_output: object, expected_text: str
) -> None:
    parsed = parse_dsh_event(
        _result("read-missing", is_error=True, tool_output=tool_output)
    )
    event = to_post_result_event(parsed, seq=0)

    assert event.status == "error"
    assert event.result_status == "error"
    assert event.content == expected_text
    assert "\\n" not in event.content
    assert event.source_ref["is_error"] is True


def test_transient_result_does_not_settle_the_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = DshOnlineBridge()
    seen: list[tuple[str, str | None]] = []
    original = OnlineGovernor.handle_post_tool_result

    def spy(self, **kwargs):
        seen.append((kwargs["event"].call_id, kwargs["event"].content))
        return original(self, **kwargs)

    monkeypatch.setattr(OnlineGovernor, "handle_post_tool_result", spy)

    assert bridge.handle_event(_pre("stream-1")) == {"decision": "allow"}
    assert bridge.handle_event(
        _result(
            "stream-1",
            tool_output={"content": [{"type": "text", "text": "partial"}]},
            transient=True,
            event_id="evt-stream-interim",
        )
    ) == {}

    key = next(key for key in bridge._calls if key.call_id == "stream-1")
    record = bridge._calls[key]
    assert seen == []
    assert record.terminal is None
    assert record.provisional is not None
    assert record.provisional.transient is True
    assert record.phase == "posted"
    assert (SESSION, RUN, "stream-1") in bridge.live_calls

    assert bridge.handle_event(
        _result(
            "stream-1",
            tool_output={
                "content": [
                    {"type": "text", "text": "line1\nline2\nline3"}
                ]
            },
            event_id="evt-stream-final",
        )
    ) == {}

    assert seen == [("stream-1", "line1\nline2\nline3")]
    assert record.terminal is not None
    assert record.terminal.transient is False
    assert record.provisional is None
    assert record.phase == "observed"
    assert bridge.live_calls == set()


def test_duplicate_final_result_is_settled_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = DshOnlineBridge()
    seen: list[str | None] = []
    original = OnlineGovernor.handle_post_tool_result

    def spy(self, **kwargs):
        seen.append(kwargs["event"].content)
        return original(self, **kwargs)

    monkeypatch.setattr(OnlineGovernor, "handle_post_tool_result", spy)

    assert bridge.handle_event(_pre("dup-1")) == {"decision": "allow"}
    final = _result("dup-1", tool_output="done\n")
    assert bridge.handle_event(final) == {}
    assert bridge.handle_event(dict(final)) == {}

    assert seen == ["done\n"]
    key = next(key for key in bridge._calls if key.call_id == "dup-1")
    assert bridge._calls[key].phase == "observed"


def test_conflicting_terminal_marks_the_record_invalid() -> None:
    bridge = DshOnlineBridge()
    assert bridge.handle_event(_pre("conflict")) == {"decision": "allow"}
    assert bridge.handle_event(_result("conflict", is_error=False)) == {}
    assert bridge.handle_event(_result("conflict", is_error=True)) == {}

    key = next(
        key for key in bridge._calls if key.call_id == "conflict"
    )
    assert bridge._calls[key].invalid is True


def test_post_without_terminal_stays_provisional() -> None:
    bridge = DshOnlineBridge()
    assert bridge.handle_event(_pre("pending")) == {"decision": "allow"}
    assert bridge.handle_event(_post("pending")) == {}

    key = next(
        key for key in bridge._calls if key.call_id == "pending"
    )
    assert bridge._calls[key].phase == "posted"
    assert bridge._calls[key].terminal is None
    assert (SESSION, RUN, "pending") in bridge.live_calls


def test_same_call_across_sessions_and_runs_keeps_separate_records() -> None:
    bridge = DshOnlineBridge(ablation_arm="vanilla")

    for session, run in (
        ("session-a", "run-1"),
        ("session-b", "run-1"),
        ("session-a", "run-2"),
    ):
        assert bridge.handle_event(
            _pre("x", session_id=session, run_id=run)
        ) == {"decision": "allow"}
        assert bridge.handle_event(
            _result("x", session_id=session, run_id=run)
        ) == {}

    keys = [key for key in bridge._calls if key.call_id == "x"]
    assert len(keys) == 3
    assert {key.session for key in keys} == {"session-a", "session-b"}
    assert {key.run for key in keys} == {"run-1", "run-2"}
    assert all(bridge._calls[key].phase == "observed" for key in keys)
    assert bridge.live_calls == set()


def test_cross_session_result_is_not_swallowed() -> None:
    bridge = DshOnlineBridge(ablation_arm="vanilla")
    # A and B use the same run and call id but different sessions.
    assert bridge.handle_event(
        _pre("same", session_id="A")
    ) == {"decision": "allow"}
    assert bridge.handle_event(
        _pre("same", session_id="B")
    ) == {"decision": "allow"}
    assert bridge.handle_event(_result("same", session_id="A")) == {}
    assert bridge.handle_event(_result("same", session_id="B")) == {}

    assert bridge.live_calls == set()
    a = next(
        key
        for key in bridge._calls
        if key.session == "A" and key.call_id == "same"
    )
    b = next(
        key
        for key in bridge._calls
        if key.session == "B" and key.call_id == "same"
    )
    assert bridge._calls[a].phase == "observed"
    assert bridge._calls[b].phase == "observed"


def test_default_bridge_never_cancels_even_with_a_topology_provider() -> None:
    bridge = DshOnlineBridge(
        policy=_cancel_policy(), topology_provider=object()
    )
    assert "in_flight_cancel" not in bridge.runtime_capabilities
    _trusted_read(bridge)
    assert bridge.handle_event(_pre("c1")) == {"decision": "allow"}

    assert bridge.handle_event(
        _in_flight("c1", has_live_handle=True)
    ) == {"decision": "noop"}
    assert (SESSION, RUN, "c1") in bridge.live_calls


def test_enabled_in_flight_only_cancels_a_proven_decision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = _cancel_bridge(enable_in_flight=True)
    _trusted_read(bridge)
    assert bridge.handle_event(_pre("c1")) == {"decision": "allow"}

    governor = bridge._runtimes[SESSION].governor
    calls: list[str] = []

    def fake_cancel(**kwargs):
        calls.append(kwargs["call_id"])
        return SimpleNamespace(
            action=InterventionAction.CANCEL_IN_FLIGHT,
            balance=None,
            payload=None,
        )

    monkeypatch.setattr(governor, "evaluate_in_flight_cancel", fake_cancel)
    output = bridge.handle_event(_in_flight("c1", has_live_handle=True))

    assert calls == ["c1"]
    assert output == {
        "decision": "cancel",
        "call_id": "c1",
        "run_id": RUN,
    }
    assert bridge.live_calls == set()


def test_enabled_in_flight_without_a_hit_stays_noop() -> None:
    bridge = _cancel_bridge(enable_in_flight=True)
    assert bridge.handle_event(_pre("c1")) == {"decision": "allow"}
    assert bridge.handle_event(
        _in_flight("c1", has_live_handle=True)
    ) == {"decision": "noop"}


def test_enabled_in_flight_loses_the_race_after_terminal() -> None:
    bridge = _cancel_bridge(enable_in_flight=True)
    assert bridge.handle_event(_pre("c1")) == {"decision": "allow"}
    assert bridge.handle_event(_result("c1")) == {}

    assert bridge.handle_event(
        _in_flight("c1", has_live_handle=True)
    ) == {"decision": "noop"}


# -- 3. duplicate read needs explicit runner proof -------------------------


def test_duplicate_read_without_proof_is_not_denied() -> None:
    bridge = DshOnlineBridge()
    _trusted_read(bridge)

    output = bridge.handle_event(_pre("call-1"))

    assert output == {"decision": "allow"}


def test_duplicate_read_with_runner_proof_denies_and_records_receipts() -> None:
    bridge = DshOnlineBridge()
    _trusted_read(bridge)

    first = bridge.handle_event(
        _pre(
            "call-1",
            is_final_deliverable=False,
            proof_facts=_pre_proof(),
        )
    )
    assert first["decision"] == "deny"
    assert "This action was not executed this time" in first["reason"]
    assert "action=" not in first["reason"]
    assert (
        bridge.handle_event(_matching_denial_result("call-1", first["reason"]))
        == {}
    )

    # The refusal was written and adopted, but the model never saw it, so
    # the balance persistence counter must not advance.
    key = next(
        key for key in bridge._calls if key.call_id == "call-1"
    )
    delivery_id = bridge._calls[key].delivery_id
    governor = bridge._runtimes[SESSION].governor
    state = governor._deliveries[delivery_id]
    assert "written" in state.receipts
    assert "host_applied" in state.receipts
    assert "model_visible" not in state.receipts
    assert governor.effective_blocks == set()

    # Replaying the same fact returns the same decision and never issues a
    # second delivery.
    replay = _pre(
        "call-1",
        is_final_deliverable=False,
        proof_facts=_pre_proof(),
    )
    assert bridge.handle_event(replay) == first
    assert bridge._calls[key].delivery_id == delivery_id
    assert len(governor._deliveries) == 1

    # A refusal whose model visibility was never proven does not advance the
    # persistence counter, so the next identical request is not escalated.
    second = bridge.handle_event(
        _pre(
            "call-2",
            is_final_deliverable=False,
            proof_facts=_pre_proof(),
        )
    )
    assert second == {"decision": "allow"}


def _matching_denial_result(
    call_id: str, reason: str, **fields
) -> dict:
    return _result(
        call_id,
        is_error=True,
        tool_output={
            "content": [{"type": "text", "text": f"Error: {reason}"}]
        },
        **fields,
    )


def _visible_message(
    call_ids: list[str],
    *,
    session_id: str = SESSION,
    run_id: str = RUN,
    agent_id: str = AGENT,
    event_id: str = "evt-visible-1",
    message_id: str = "msg-visible-1",
) -> dict:
    payload = _event(
        "assistant/message",
        None,
        session_id=session_id,
        run_id=run_id,
        agent_id=agent_id,
        event_id=event_id,
    )
    payload["visible_text"] = "I saw the rejected tool result."
    payload["role"] = "assistant"
    payload["message_id"] = message_id
    payload["visible_denied_call_ids"] = list(call_ids)
    return payload


def test_visible_denied_evidence_confirms_effective_block_and_persistence() -> None:
    bridge = DshOnlineBridge()
    _trusted_read(bridge)
    denied = _deny_pre(bridge, "call-1")
    assert denied["decision"] == "deny"

    key = next(key for key in bridge._calls if key.call_id == "call-1")
    record = bridge._calls[key]
    delivery_id = record.delivery_id
    assert delivery_id is not None
    governor = bridge._runtimes[SESSION].governor
    state = governor._deliveries[delivery_id]
    assert set(state.receipts) == {"written"}

    assert (
        bridge.handle_event(_matching_denial_result("call-1", denied["reason"]))
        == {}
    )
    assert "host_applied" in state.receipts
    assert "model_visible" not in state.receipts
    assert delivery_id in governor.settled_denials
    assert governor.effective_blocks == frozenset()

    assert bridge.handle_event(_visible_message(["call-1"])) == {}
    assert "model_visible" in state.receipts
    assert governor.effective_blocks == frozenset({delivery_id})
    assert len(governor.effective_blocks) == 1

    # A duplicate visibility fact is inert and never conflicts with the first.
    assert (
        bridge.handle_event(
            _visible_message(
                ["call-1"],
                event_id="evt-visible-2",
                message_id="msg-visible-2",
            )
        )
        == {}
    )
    assert governor.effective_blocks == frozenset({delivery_id})
    assert set(state.receipts) == {
        "written",
        "host_applied",
        "model_visible",
    }

    # The real persistence counter advanced: the identical retry is blocked.
    second = bridge.handle_event(
        _pre(
            "call-2",
            is_final_deliverable=False,
            proof_facts=_pre_proof(),
        )
    )
    assert second["decision"] == "deny"


def test_visible_ids_on_next_pre_before_result_wait_for_matching_rejection() -> None:
    bridge = DshOnlineBridge()
    _trusted_read(bridge)
    denied = _deny_pre(bridge, "call-1")

    key = next(key for key in bridge._calls if key.call_id == "call-1")
    delivery_id = bridge._calls[key].delivery_id
    assert delivery_id is not None
    governor = bridge._runtimes[SESSION].governor
    state = governor._deliveries[delivery_id]

    visible_pre = _pre("call-2")
    visible_pre["visible_denied_call_ids"] = ["call-1"]
    assert bridge.handle_event(visible_pre) == {"decision": "allow"}
    assert "host_applied" not in state.receipts
    assert "model_visible" not in state.receipts
    assert governor.effective_blocks == frozenset()

    assert (
        bridge.handle_event(_matching_denial_result("call-1", denied["reason"]))
        == {}
    )
    assert set(state.receipts) == {
        "written",
        "host_applied",
        "model_visible",
    }
    assert governor.effective_blocks == frozenset({delivery_id})


def test_ordinary_error_and_pre_step_never_confirm_visibility_or_block() -> None:
    bridge = DshOnlineBridge()
    _trusted_read(bridge)
    _deny_pre(bridge, "call-1")

    key = next(key for key in bridge._calls if key.call_id == "call-1")
    delivery_id = bridge._calls[key].delivery_id
    assert delivery_id is not None
    governor = bridge._runtimes[SESSION].governor
    state = governor._deliveries[delivery_id]

    assert (
        bridge.handle_event(
            _result(
                "call-1",
                is_error=True,
                tool_output={"content": "unrelated failure"},
            )
        )
        == {}
    )
    pre_step = _pre_step()
    pre_step["visible_denied_call_ids"] = ["call-1"]
    assert bridge.handle_event(pre_step) == {}
    assert bridge.handle_event(_visible_message(["call-1"])) == {}

    assert "model_visible" not in state.receipts
    assert governor.settled_denials == frozenset()
    assert governor.effective_blocks == frozenset()


def test_ordinary_error_never_claims_host_applied_visibility_or_settlement() -> None:
    bridge = DshOnlineBridge()
    _trusted_read(bridge)
    _deny_pre(bridge, "call-1")

    key = next(key for key in bridge._calls if key.call_id == "call-1")
    delivery_id = bridge._calls[key].delivery_id
    assert delivery_id is not None
    governor = bridge._runtimes[SESSION].governor
    state = governor._deliveries[delivery_id]

    assert (
        bridge.handle_event(
            _result(
                "call-1",
                is_error=True,
                tool_output={"content": "unrelated failure"},
            )
        )
        == {}
    )

    assert "written" in state.receipts
    assert "host_applied" not in state.receipts
    assert "model_visible" not in state.receipts
    assert governor.settled_denials == frozenset()
    assert governor.effective_blocks == frozenset()


def test_denial_reason_matches_only_error_text_or_text_blocks() -> None:
    bridge = DshOnlineBridge()
    _trusted_read(bridge)
    denied = _deny_pre(bridge, "call-1")

    key = next(key for key in bridge._calls if key.call_id == "call-1")
    delivery_id = bridge._calls[key].delivery_id
    assert delivery_id is not None
    governor = bridge._runtimes[SESSION].governor
    state = governor._deliveries[delivery_id]

    metadata_only = {
        "content": [{"type": "text", "text": "some other failure"}],
        "meta": {"note": f"Error: {denied['reason']}"},
        "details": [{"message": denied["reason"]}],
    }
    assert (
        bridge.handle_event(
            _result("call-1", is_error=True, tool_output=metadata_only)
        )
        == {}
    )

    assert "host_applied" not in state.receipts
    assert "model_visible" not in state.receipts
    assert governor.settled_denials == frozenset()
    assert governor.effective_blocks == frozenset()


def test_failed_settle_unstarted_blocks_host_applied_and_visibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = DshOnlineBridge()
    _trusted_read(bridge)
    denied = _deny_pre(bridge, "call-1")

    key = next(key for key in bridge._calls if key.call_id == "call-1")
    delivery_id = bridge._calls[key].delivery_id
    assert delivery_id is not None
    governor = bridge._runtimes[SESSION].governor
    state = governor._deliveries[delivery_id]
    monkeypatch.setattr(governor, "settle_unstarted", lambda **kwargs: False)

    assert (
        bridge.handle_event(
            _matching_denial_result("call-1", denied["reason"])
        )
        == {}
    )
    assert "host_applied" not in state.receipts
    assert "model_visible" not in state.receipts

    assert bridge.handle_event(_visible_message(["call-1"])) == {}
    assert "host_applied" not in state.receipts
    assert "model_visible" not in state.receipts
    assert governor.effective_blocks == frozenset()


def test_conflicting_terminal_before_visibility_blocks_confirmation() -> None:
    bridge = DshOnlineBridge()
    _trusted_read(bridge)
    denied = _deny_pre(bridge, "call-1")

    key = next(key for key in bridge._calls if key.call_id == "call-1")
    delivery_id = bridge._calls[key].delivery_id
    assert delivery_id is not None
    governor = bridge._runtimes[SESSION].governor
    state = governor._deliveries[delivery_id]

    assert (
        bridge.handle_event(
            _matching_denial_result("call-1", denied["reason"])
        )
        == {}
    )
    assert (
        bridge.handle_event(
            _result("call-1", is_error=False, tool_output="")
        )
        == {}
    )
    assert bridge._calls[key].invalid is True

    assert bridge.handle_event(_visible_message(["call-1"])) == {}
    assert "model_visible" not in state.receipts
    assert governor.effective_blocks == frozenset()


def test_execution_counter_evidence_in_conflicting_terminal_withdraws_denial() -> None:
    bridge = DshOnlineBridge()
    _trusted_read(bridge)
    denied = _deny_pre(bridge, "call-1")

    key = next(key for key in bridge._calls if key.call_id == "call-1")
    delivery_id = bridge._calls[key].delivery_id
    assert delivery_id is not None
    governor = bridge._runtimes[SESSION].governor
    state = governor._deliveries[delivery_id]

    assert (
        bridge.handle_event(
            _matching_denial_result("call-1", denied["reason"])
        )
        == {}
    )
    assert (
        bridge.handle_event(
            _result(
                "call-1",
                is_error=False,
                tool_output={"content": "ran\n"},
            )
        )
        == {}
    )

    assert bridge._calls[key].execution_contradicted is True
    assert state.withdrawn is True
    assert bridge.handle_event(_visible_message(["call-1"])) == {}
    assert "model_visible" not in state.receipts
    assert governor.effective_blocks == frozenset()


def test_real_execution_contradicts_denial_even_with_visible_ids() -> None:
    bridge = DshOnlineBridge()
    _trusted_read(bridge)
    _deny_pre(bridge, "call-1")

    key = next(key for key in bridge._calls if key.call_id == "call-1")
    delivery_id = bridge._calls[key].delivery_id
    assert delivery_id is not None
    governor = bridge._runtimes[SESSION].governor
    state = governor._deliveries[delivery_id]

    assert (
        bridge.handle_event(
            _result("call-1", is_error=False, tool_output={"content": "ran\n"})
        )
        == {}
    )
    assert bridge.handle_event(_visible_message(["call-1"])) == {}

    assert state.withdrawn is True
    assert "model_visible" not in state.receipts
    assert delivery_id not in governor.settled_denials
    assert governor.effective_blocks == frozenset()


def test_visible_ids_do_not_cross_session_run_or_actor() -> None:
    bridge = DshOnlineBridge()
    _trusted_read(bridge)
    _deny_pre(bridge, "call-1")

    key = next(key for key in bridge._calls if key.call_id == "call-1")
    delivery_id = bridge._calls[key].delivery_id
    assert delivery_id is not None
    governor = bridge._runtimes[SESSION].governor
    state = governor._deliveries[delivery_id]

    foreign = [
        _visible_message(
            ["call-1"],
            session_id="other-session",
            event_id="evt-other-session",
            message_id="msg-other-session",
        ),
        _visible_message(
            ["call-1"],
            run_id="other-run",
            event_id="evt-other-run",
            message_id="msg-other-run",
        ),
        _visible_message(
            ["call-1"],
            agent_id="other-agent",
            event_id="evt-other-agent",
            message_id="msg-other-agent",
        ),
    ]
    for payload in foreign:
        assert bridge.handle_event(payload) == {}

    assert "model_visible" not in state.receipts
    assert governor.effective_blocks == frozenset()


# -- 4. guidance leases ----------------------------------------------------


def _queue_ineff_guidance(
    monkeypatch: pytest.MonkeyPatch, bridge: DshOnlineBridge
) -> None:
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
    assert bridge.handle_event(_result("r1")) == {}


def test_pre_step_leases_one_context_without_writing_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = DshOnlineBridge()
    assert bridge.handle_event(_pre("r1")) == {"decision": "allow"}
    _queue_ineff_guidance(monkeypatch, bridge)
    queued = list(bridge._queue[SESSION])
    assert queued

    context = bridge.handle_event(_pre_step())
    assert context["additionalContexts"] == [queued[0].message]
    assert context["lease"]
    assert context["delivery_id"] == queued[0].delivery_id
    assert bridge.pending_contexts[SESSION] == [
        item.message for item in queued[1:]
    ]

    # No ACK: the lease is handed out but never recorded as written.
    governor = bridge._runtimes[SESSION].governor
    state = governor._deliveries[queued[0].delivery_id]
    assert "written" not in state.receipts
    assert state.audit.written_at is None

    # Consumed once: the next pre-step has nothing to inject.
    assert bridge.handle_event(_pre_step()) == {}


def test_no_remind_arm_queues_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = DshOnlineBridge(ablation_arm="no_remind")
    assert bridge.handle_event(_pre("r1")) == {"decision": "allow"}
    _queue_ineff_guidance(monkeypatch, bridge)

    assert bridge._queue.get(SESSION, []) == []
    assert bridge.handle_event(_pre_step()) == {}


def test_turn_end_expires_the_turns_lease() -> None:
    bridge = DshOnlineBridge()
    entry = SimpleNamespace(
        message="m", delivery_id="d", turn=TURN, lease=None
    )
    bridge._queue[SESSION] = [entry]
    bridge.pending_contexts[SESSION] = ["m"]

    assert bridge.handle_event(_turn_end()) == {}
    assert bridge._queue[SESSION] == []
    assert bridge.pending_contexts[SESSION] == []


# -- 5. policy arm validation ----------------------------------------------


def test_invalid_arm_never_falls_back_to_full() -> None:
    with pytest.raises(ValueError, match="invalid_arm"):
        DshOnlineBridge(ablation_arm="no-block")
    with pytest.raises(ValueError, match="invalid_arm"):
        DshOnlineBridge(ablation_arm="unknown")


def test_explicit_policy_and_arm_conflict_is_rejected() -> None:
    with pytest.raises(ValueError, match="arm_policy_conflict"):
        DshOnlineBridge(
            policy=OnlinePolicyConfig(ablation_arm=AblationArm.NO_REMIND),
            ablation_arm="full",
        )


# -- 5. NDJSON control-plane stream -----------------------------------------


def _responses(stdout: io.StringIO) -> list[dict]:
    return [
        json.loads(line)
        for line in stdout.getvalue().splitlines()
        if line.strip()
    ]


def test_ndjson_stream_end_to_end() -> None:
    payloads = [
        _pre("call-0"),
        _result("call-0", proof_facts=_result_proof("call-0")),
        _pre(
            "call-1",
            is_final_deliverable=False,
            proof_facts=_pre_proof(),
        ),
        _result("call-1", is_error=True),
        _pre_step(),
    ]
    stdout = io.StringIO()

    code = serve_ndjson_stream(
        io.StringIO(
            "\n".join(json.dumps(payload) for payload in payloads) + "\n"
        ),
        stdout,
    )

    assert code == 0
    responses = _responses(stdout)
    assert len(responses) == 5
    assert responses[0] == {"ok": True, "result": {"decision": "allow"}}
    assert responses[1] == {"ok": True, "result": {}}
    assert responses[2]["ok"] is True
    assert responses[2]["result"]["decision"] == "deny"
    assert responses[2]["result"]["reason"].strip()
    assert "updatedInput" not in json.dumps(responses[2])
    assert responses[3] == {"ok": True, "result": {}}
    assert responses[4] == {"ok": True, "result": {}}


def test_ndjson_stream_reports_bad_lines_without_stopping() -> None:
    stdin = io.StringIO(
        "{not json\n"
        + json.dumps([])
        + "\n"
        + json.dumps(_event("tools/during", "call-x"))
        + "\n"
        + json.dumps(_pre("r1"))
        + "\n"
    )
    stdout = io.StringIO()

    assert serve_ndjson_stream(stdin, stdout) == 0

    responses = _responses(stdout)
    assert len(responses) == 4
    assert responses[0]["ok"] is False
    assert responses[0]["error_code"] == "DSH_NDJSON_INVALID"
    assert responses[1]["ok"] is False
    assert responses[1]["error_code"] == "DSH_NDJSON_INVALID"
    assert responses[2]["ok"] is False
    assert responses[2]["error_code"] == "DSH_UNKNOWN_EVENT"
    assert responses[2]["error"]
    assert responses[3] == {"ok": True, "result": {"decision": "allow"}}


# -- 6. live DSH dialect and trusted host source ----------------------------

SESSION_UUID = "0ecab52c-1d2e-4f3a-9b4c-000000000001"
HISTORICAL_SESSION = "newh-dsh-0ecab52c-m0003c00"


class _FakeGraph:
    """Only the attributes ``_GraphView`` reads."""

    def __init__(self, nodes: list[SimpleNamespace]) -> None:
        self.nodes = {node.node_id: node for node in nodes}
        self.spec_edges: list = []
        self.edges: dict = {}


def _execution_node(
    keys: dict, *, node_id: str = "tool-execution:session:call-1"
) -> SimpleNamespace:
    return SimpleNamespace(
        kind="tool_execution",
        node_id=node_id,
        when_start=0.0,
        entity_keys=keys,
    )


def _view(keys: dict) -> _GraphView:
    return _GraphView(_FakeGraph([_execution_node(keys)]))


def _live_pair(
    tool_name: str,
    tool_input: dict,
    *,
    session_id: str = SESSION_UUID,
    call_id: str = "call-1",
):
    parsed = parse_dsh_event(
        _event(
            "tools/pre-execute",
            call_id,
            session_id=session_id,
            tool_name=tool_name,
            tool_input=tool_input,
        )
    )
    return to_pending_call_and_event(parsed, seq=0)


def test_live_trace_context_uses_the_claude_dsh_dialect() -> None:
    assert _LIVE_TRACE_CONTEXT["dialect"] == "claude-dsh"


def test_direct_graph_context_adapts_through_the_live_adapter() -> None:
    # The builder must receive the stamping adapter, not the raw shared call.
    assert dsh_module._DIRECT_GRAPH_CONTEXT.adapt_call is _adapt_dsh_live


@pytest.mark.parametrize(
    ("tool_name", "tool_input", "operation"),
    [
        ("bash", {"command": "ls"}, "shell_command"),
        (
            "edit",
            {"file_path": FILE, "old_string": "a", "new_string": "b"},
            "file_edit",
        ),
        ("subagent", {"prompt": "inspect the module"}, "subagent"),
    ],
)
def test_live_dialect_maps_ordinary_uuid_tools_as_dsh(
    tool_name: str, tool_input: dict, operation: str
) -> None:
    call, event = _live_pair(tool_name, tool_input)

    adapted = _adapt_dsh_live(call, event)

    assert adapted.operation == operation
    # The frozen family is untouched; only the trusted fact names the host.
    assert adapted.family == "claude"
    assert adapted.cwd == CWD
    assert dict(adapted.extra_facts)["rq4_live_host"] == "dsh"
    assert _view(_call_entity_keys(adapted)).harness == "DeepSeek Harness"


def test_dialect_alone_still_reads_as_claude() -> None:
    """Without the adapter fact the old path really does mislabel DSH."""

    call, event = _live_pair("bash", {"command": "ls"})

    adapted = adapt_call(call, _LIVE_TRACE_CONTEXT, cwd=event.cwd)
    keys = _call_entity_keys(adapted)

    assert adapted.family == "claude"
    assert "rq4_live_host" not in keys
    assert _view(keys).harness == "Claude Code"


def test_trusted_live_source_selects_the_dsh_dedicated_table() -> None:
    view = _view(
        _call_entity_keys(_adapt_dsh_live(*_live_pair("bash", {"command": "ls"})))
    )

    assert view.harness == "DeepSeek Harness"
    # ``readsessioncontext`` belongs to the DSH/ZCode table, not Claude's.
    assert "readsessioncontext" in dedicated_tools(view)["read"]


def test_anonymous_tool_still_gets_the_trusted_host_fact() -> None:
    call, event = _live_pair("", {"path": FILE})

    adapted = _adapt_dsh_live(call, event)

    assert adapted.operation == "generic_tool"
    assert dict(adapted.extra_facts)["rq4_live_host"] == "dsh"
    assert _view(_call_entity_keys(adapted)).harness == "DeepSeek Harness"


def test_tool_reported_live_host_is_never_trusted() -> None:
    call, event = _live_pair(
        "bash", {"command": "ls", "rq4_live_host": "cursor"}
    )

    dialect_only = adapt_call(call, _LIVE_TRACE_CONTEXT, cwd=event.cwd)
    assert "rq4_live_host" not in _call_entity_keys(dialect_only)
    assert _view(_call_entity_keys(dialect_only)).harness == "Claude Code"

    live = _adapt_dsh_live(call, event)
    reported = [value for key, value in live.extra_facts if key == "rq4_live_host"]
    assert reported == ["dsh"]


def test_empty_graph_keeps_the_original_unknown() -> None:
    assert _GraphView(_FakeGraph([])).harness == "unknown"


def test_conflicting_live_hosts_are_unknown() -> None:
    graph = _FakeGraph(
        [
            _execution_node(
                {"trace_id": SESSION_UUID, "rq4_live_host": "dsh"},
                node_id="tool-execution:1",
            ),
            _execution_node(
                {"trace_id": SESSION_UUID, "rq4_live_host": "cursor"},
                node_id="tool-execution:2",
            ),
        ]
    )

    assert _GraphView(graph).harness == "unknown"


def test_partially_stamped_live_host_is_a_conflict() -> None:
    graph = _FakeGraph(
        [
            _execution_node(
                {"trace_id": SESSION_UUID, "rq4_live_host": "dsh"},
                node_id="tool-execution:1",
            ),
            _execution_node(
                {"trace_id": SESSION_UUID, "tool_name": "read"},
                node_id="tool-execution:2",
            ),
        ]
    )

    assert _GraphView(graph).harness == "unknown"


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        (
            {"source_family": "claude", "tool_name": "bash", "raw_tool_name": "bash"},
            "Claude Code",
        ),
        (
            {"source_family": "codex", "tool_name": "bash", "raw_tool_name": "bash"},
            "Codex",
        ),
        (
            {"tool_name": "read_file_v2", "raw_tool_name": "read_file_v2"},
            "Cursor",
        ),
    ],
)
def test_original_three_ends_inference_is_unchanged(
    keys: dict, expected: str
) -> None:
    entity_keys = {"trace_id": SESSION_UUID, **keys}

    assert _view(entity_keys).harness == expected


def test_historical_dsh_prefix_still_names_the_harness() -> None:
    entity_keys = {
        "trace_id": HISTORICAL_SESSION,
        "tool_name": "bash",
        "raw_tool_name": "bash",
    }

    assert _view(entity_keys).harness == "DeepSeek Harness"


# -- 7. strict C42 identity ------------------------------------------------


def test_parse_never_falls_back_from_run_to_session() -> None:
    with pytest.raises(AgentAdapterContractError) as excinfo:
        parse_dsh_event(
            {
                "event": "tools/pre-execute",
                "session_id": SESSION,
                "turn_id": TURN,
                "call_id": "c1",
            }
        )

    assert excinfo.value.code == "DSH_IDENTITY_MISSING"


def test_parse_never_builds_a_call_from_the_sequence() -> None:
    with pytest.raises(AgentAdapterContractError) as excinfo:
        parse_dsh_event(
            {
                "event": "tools/pre-execute",
                "session_id": SESSION,
                "run_id": RUN,
                "turn_id": TURN,
            }
        )

    assert excinfo.value.code == "DSH_IDENTITY_MISSING"


def test_parse_keeps_the_explicit_attempt_identity() -> None:
    parsed = parse_dsh_event(
        _pre("c1", attempt_id="attempt-2")
    )

    assert parsed.call_id == "c1"
    assert parsed.attempt_id == "attempt-2"


# -- 8. BA06: result evidence carries the write scope ----------------------


def test_write_result_passes_the_derived_mutated_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = DshOnlineBridge()
    seen: dict[str, tuple[str, ...] | None] = {}
    original = OnlineGovernor.handle_post_tool_result

    def spy(self, **kwargs):
        seen[kwargs["event"].call_id] = kwargs.get("mutated_paths")
        return original(self, **kwargs)

    monkeypatch.setattr(OnlineGovernor, "handle_post_tool_result", spy)

    write = _event(
        "tools/pre-execute",
        "w1",
        tool_name="edit",
        tool_input={
            "file_path": FILE,
            "old_string": "a",
            "new_string": "b",
        },
    )
    assert bridge.handle_event(write) == {"decision": "allow"}
    assert bridge.handle_event(
        _event(
            "tools/result",
            "w1",
            tool_name="edit",
            tool_input={
                "file_path": FILE,
                "old_string": "a",
                "new_string": "b",
            },
            tool_output={"file_path": FILE},
        )
    ) == {}

    assert seen["w1"] == (FILE,)


# -- 9. AC08: finalize always has a ledger summary -------------------------


def test_finalize_returns_an_unknown_usage_summary() -> None:
    bridge = DshOnlineBridge()

    result, summary = bridge._runtime_for("fresh").governor.finalize()

    assert result is not None
    assert summary is not None
    assert summary.main_usage.usage_known is False
    assert summary.model_id == "unknown"
    assert summary.main_cost_usd is None


# -- 10. C32 bound dispatch ------------------------------------------------


def _binding(tmp_path, *, session: str = SESSION):
    from src.engine.agent_adapters.native_session import Binding
    from src.engine.detection.redundancy.online_runtime import POLICY_REVISION
    from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger

    return Binding(
        scope=("dsh", RUN, session, AGENT, 0),
        version="0.2.3-alpha.3",
        arm=AblationArm.VANILLA,
        revision=POLICY_REVISION,
        ledger=TrajectoryLedger(
            task_id="task-c43", harness="test", model_id="unknown"
        ),
        audit_path=tmp_path / "audit.jsonl",
        semantic=None,
        capabilities=frozenset(
            {"pre_tool_deny", "in_flight_cancel", "prompt_context"}
        ),
        path_platform="windows",
    )


def test_handle_bound_returns_a_receipt_for_the_bound_scope(tmp_path) -> None:
    bridge = DshOnlineBridge()
    binding = _binding(tmp_path)
    payload = _pre("b1")
    payload["session_id"] = SESSION
    payload["run_id"] = RUN
    payload["agent_id"] = AGENT

    receipt = bridge.handle_bound(binding, payload)

    assert receipt.body == {"decision": "allow"}
    assert receipt.valid is True
    runtime = bridge._scoped_runtimes[binding.scope]
    assert runtime.binding is not None
    # The runtime capability set never claims the unproven control.
    assert "in_flight_cancel" not in runtime.native.capabilities

    # Replaying the same fact must not issue a second decision.
    assert bridge.handle_bound(binding, payload).body == receipt.body

    assert bridge.handle_bound(binding, _post("b1")).body == {}
    result = bridge.handle_bound(binding, _result("b1"))
    assert result.body == {}
    assert runtime.native._seen_turn_end == set()
    # A missing deliverability fact stays visible as a gap, never as proof.
    assert any(
        gap.get("gap") == "deliverable_unknown"
        for gap in runtime.native.gaps
    )


def test_handle_bound_rejects_a_foreign_session(tmp_path) -> None:
    bridge = DshOnlineBridge()
    binding = _binding(tmp_path)
    payload = _pre("b1", session_id="other")

    with pytest.raises(ValueError, match="foreign_session"):
        bridge.handle_bound(binding, payload)


def test_handle_bound_ack_returns_a_receipt(tmp_path) -> None:
    bridge = DshOnlineBridge()
    binding = _binding(tmp_path)

    receipt = bridge.handle_bound(binding, _ack("missing", "written", "e1"))

    assert receipt.body == {
        "ack": False,
        "delivery_id": "missing",
        "stage": "written",
    }


# -- 11. replies, users and finalization ----------------------------------


def test_duplicate_assistant_reply_is_observed_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = DshOnlineBridge()
    calls: list[str] = []
    original = OnlineGovernor.handle_assistant_reply

    def spy(self, **kwargs):
        calls.append(kwargs["event"].event_id)
        return original(self, **kwargs)

    monkeypatch.setattr(OnlineGovernor, "handle_assistant_reply", spy)
    message = _event(
        "assistant/message",
        None,
        event_id="msg-1",
    )
    message["visible_text"] = "done"
    message["role"] = "assistant"
    message["message_id"] = "msg-1"

    assert bridge.handle_event(message) == {}
    replay = dict(message)
    assert bridge.handle_event(replay) == {}

    assert calls == ["msg-1"]


def test_session_end_finishes_once_and_clears_state() -> None:
    bridge = DshOnlineBridge()
    assert bridge.handle_event(_pre("z1")) == {"decision": "allow"}

    first = bridge.handle_event(_session_end())
    assert first["finalized"] is True
    assert first["summary"]["model_id"] == "unknown"
    assert SESSION not in bridge._runtimes
    assert not [k for k in bridge._calls if k.session == SESSION]

    assert bridge.handle_event(_session_end()) == {"finalized": True}


def test_versioned_ack_frame_reaches_handle_bound(tmp_path) -> None:
    bridge = DshOnlineBridge()
    binding = _binding(tmp_path)
    frame = {
        "v": 2,
        "epoch": 1,
        "request_id": "req-1",
        "seq": 1,
        "event_id": "evt-ack-1",
        "scope": {
            "host": "dsh",
            "run": RUN,
            "session": SESSION,
            "actor": AGENT,
            "generation": 0,
        },
        "event": {
            "kind": "ack",
            "delivery_id": "missing",
            "stage": "written",
            "evidence_id": "evidence-1",
        },
        "deadline_ms": 2000,
    }
    stdout = io.StringIO()

    code = serve_frames(
        io.StringIO(json.dumps(frame) + "\n"),
        stdout,
        host="dsh",
        dispatch=lambda fact: bridge.handle_bound(binding, fact),
    )

    assert code == 0
    response = _responses(stdout)[0]
    assert response["ok"] is True
    assert response["result"] == {
        "ack": False,
        "delivery_id": "missing",
        "stage": "written",
    }


# -- 12. runner-owned NativeSession (C32 ownership) ------------------------


def _session_key(binding) -> SessionKey:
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


def test_session_dispatch_processes_one_read_in_the_runner_session(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binding = _binding(tmp_path)
    key = _session_key(binding)
    bridge = DshOnlineBridge(enable_in_flight=True)
    root = tmp_path / "native-run"
    root.mkdir()
    reopened: list[bool] = []

    def forbidden_open(*args, **kwargs):
        reopened.append(True)
        raise AssertionError("the owned session path must not open a session")

    monkeypatch.setattr(dsh_module, "open_session", forbidden_open)
    serve_run(
        root,
        {key: binding},
        session_dispatch=bridge.handle_bound,
        owner="owner-1",
    )
    try:
        run = run_for(root)
        assert run is not None
        session = run.session_for(key)
        request = _pre(
            "read-1",
            event_id="evt-read-1-pre",
            attempt_id="attempt-read-1",
        )
        terminal = _result(
            "read-1",
            event_id="evt-read-1-result",
            attempt_id="attempt-read-1",
            proof_facts=_result_proof("read-1"),
        )

        first = submit(root, "dsh", request, timeout_ms=2000)
        assert first.body == {"decision": "allow"}
        done = submit(root, "dsh", terminal, timeout_ms=2000)
        assert done.body == {}

        # The callback drives the runner-owned object, never a private copy.
        assert session is run.session_for(key)
        assert session is bridge._scoped_runtimes[binding.scope].native
        assert reopened == []
        graph, _ = session.governor._session._builder.full_graph()
        assert (
            f"tool-execution:{SESSION}:attempt-read-1" in graph.nodes
        )
        assert any(
            node.startswith(f"tool-result:{SESSION}:")
            and "attempt-read-1" in node
            for node in graph.nodes
        )
        assert "attempt-read-1" in session._attempt_set
        assert session._attempts[(TURN, "read-1")] == "attempt-read-1"

        # A repeated outer envelope is a pure replay and adds no fact.
        before = len(graph.nodes)
        replay_pre = submit(root, "dsh", request, timeout_ms=2000)
        replay_result = submit(root, "dsh", terminal, timeout_ms=2000)
        assert replay_pre.seq == first.seq
        assert replay_pre.body == first.body
        assert replay_result.seq == done.seq
        assert replay_result.body == done.body
        graph, _ = session.governor._session._builder.full_graph()
        assert len(graph.nodes) == before

        # Confirmations also run against the runner object, never a copy.
        ack = {
            **_ack("missing", "written", "evidence-1"),
            "event_id": "evt-ack-1",
        }
        acked = submit(root, "dsh", ack, timeout_ms=2000)
        assert acked.body == {
            "ack": False,
            "delivery_id": "missing",
            "stage": "written",
        }
        assert reopened == []

        # finish() finalizes the same cached session exactly once.
        result, summary = run.finish()
        assert result is not None
        assert summary is not None
        assert run.finish_calls[key] == 1
        assert session.finalize_calls == 1
    finally:
        stop_run(root)


def test_session_dispatch_rejects_capabilities_beyond_the_runtime(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binding = _binding(tmp_path)
    key = _session_key(binding)
    # The default runtime drops the unproven in-flight control, while this
    # binding still declares it.
    bridge = DshOnlineBridge()
    root = tmp_path / "capabilities"
    root.mkdir()
    reopened: list[bool] = []

    def forbidden_open(*args, **kwargs):
        reopened.append(True)
        raise AssertionError("a rejected session must not be reopened")

    monkeypatch.setattr(dsh_module, "open_session", forbidden_open)
    serve_run(
        root,
        {key: binding},
        session_dispatch=bridge.handle_bound,
        owner="owner-1",
    )
    try:
        run = run_for(root)
        assert run is not None
        session = run.session_for(key)

        with pytest.raises(ValueError, match="capability_unavailable"):
            bridge.handle_bound(session, _pre("cap-1"))

        # Rejection happens before the event executes and never reopens.
        assert reopened == []
        assert binding.scope not in bridge._scoped_runtimes
        assert session._attempt_set == set()
        assert session._attempt_digests == {}
    finally:
        stop_run(root)


def test_session_dispatch_never_silently_replaces_a_cached_session(
    tmp_path,
) -> None:
    from src.engine.agent_adapters.native_session import open_session

    binding = _binding(tmp_path)
    key = _session_key(binding)
    bridge = DshOnlineBridge(enable_in_flight=True)
    root = tmp_path / "cached"
    root.mkdir()
    serve_run(
        root,
        {key: binding},
        session_dispatch=bridge.handle_bound,
        owner="owner-1",
    )
    try:
        run = run_for(root)
        assert run is not None
        session = run.session_for(key)
        assert bridge.handle_bound(
            session, _pre("cached-1", event_id="evt-cached-1")
        ).body == {"decision": "allow"}

        other = open_session(binding, dsh_module._DIRECT_GRAPH_CONTEXT)
        with pytest.raises(ValueError, match="session_conflict"):
            bridge.handle_bound(
                other, _pre("cached-2", event_id="evt-cached-2")
            )
        assert bridge._scoped_runtimes[binding.scope].native is session
    finally:
        stop_run(root)


def test_codex_and_dsh_bound_bridges_honor_binding_path_platform(tmp_path) -> None:
    from dataclasses import replace as dc_replace

    from src.engine.agent_adapters.codex import CodexOnlineHookBridge
    from src.engine.agent_adapters.native_session import Binding
    from src.engine.detection.redundancy.online_policy import AblationArm
    from src.engine.detection.redundancy.online_runtime import POLICY_REVISION
    from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger

    other_platform = "posix" if dsh_module._LIVE_TRACE_CONTEXT["path_platform"] == "windows" else "windows"

    dsh_binding = dc_replace(_binding(tmp_path), path_platform=other_platform)
    dsh_bridge = DshOnlineBridge()
    dsh_rt = dsh_bridge._runtime_for("s", binding=dsh_binding)
    assert dsh_rt.native is not None
    # Verify DSH bridge's DirectGraphContext forwards binding.path_platform.
    from src.engine.modeling.observation.records import (
        PendingCall as _PC,
    )
    from src.engine.modeling.observation.records import (
        ReplayEvent as _RE,
    )
    sample_call = _PC(
        trace_id="s", call_id="c1", original_call_id="c1", message_index=0, call_index=0,
        tool_name_raw="Bash", arguments_raw='{"command":"cat a.py"}', arguments={"command": "cat a.py"},
        argument_status="valid",
    )
    sample_ev = _RE(event_id="e1", trace_id="s", order_key=(0,), kind="tool_call", call_id="c1", cwd="/repo")
    seen_dsh: list[str] = []
    real_dsh_adapt = dsh_module.adapt_call
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dsh_module, "adapt_call", lambda c, ctx, *, cwd=None: (seen_dsh.append(ctx["path_platform"]), real_dsh_adapt(c, ctx, cwd=cwd))[1])
        dsh_rt.native.detection_session._builder.context.adapt_call(sample_call, sample_ev)
    assert seen_dsh == [other_platform]

    codex_binding = Binding(
        scope=("codex", "run-1", "sess-codex", "actor-1", 0),
        version="0.160.0",
        arm=AblationArm.VANILLA,
        revision=POLICY_REVISION,
        ledger=TrajectoryLedger(task_id="t", harness="codex", model_id="m"),
        audit_path=tmp_path / "codex-audit.jsonl",
        semantic=None,
        capabilities=frozenset({"pre_tool_deny"}),
        path_platform=other_platform,
    )
    codex_bridge = CodexOnlineHookBridge()
    codex_bridge.handle_bound(
        codex_binding,
        {
            "hook_event_name": "PreToolUse",
            "session_id": "sess-codex",
            "turn_id": "t1",
            "tool_use_id": "c1",
            "tool_name": "read_file",
            "tool_input": {"path": "/repo/a.py"},
            "cwd": "/repo",
        },
    )
    post = codex_bridge.handle_bound(
        codex_binding,
        {
            "payload": {
                "hook_event_name": "PostToolUse",
                "session_id": "sess-codex",
                "turn_id": "t1",
                "tool_use_id": "c1",
                "tool_name": "read_file",
                "tool_input": {"path": "/repo/a.py"},
                "tool_response": {"stdout": "ok\n"},
                "cwd": "/repo",
            },
            "trusted_facts": {"mutated_paths": []},
        },
    )
    assert post.valid is True
    codex_rt = codex_bridge._bound[codex_bridge._runtime_key(codex_binding)]
    assert codex_rt.attempts["c1"]["result_facts"]["platform"] == other_platform


# -- 13. native step/turn batch and pre-request retention -------------------


def _audit_rows(path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_pending_call_carries_decision_batch_id_from_native_step() -> None:
    parsed = parse_dsh_event(_pre("c1", step_id="1"))

    call, event = to_pending_call_and_event(parsed, seq=0)

    assert call.batch_id == f"{TURN}:1"
    assert event.batch_id == f"{TURN}:1"


def test_decision_batch_id_is_stable_within_step_and_differs_across_steps() -> None:
    first = to_pending_call_and_event(
        parse_dsh_event(_pre("c1", step_id="1")), seq=0
    )[0]
    sibling = to_pending_call_and_event(
        parse_dsh_event(_pre("c2", step_id="1")), seq=0
    )[0]
    next_step = to_pending_call_and_event(
        parse_dsh_event(_pre("c3", step_id="2")), seq=0
    )[0]

    assert first.batch_id == sibling.batch_id == f"{TURN}:1"
    assert first.batch_id != next_step.batch_id


def test_decision_batch_id_is_none_when_native_step_is_missing() -> None:
    call, event = to_pending_call_and_event(
        parse_dsh_event(_pre("c1")), seq=0
    )

    assert call.batch_id is None
    assert event.batch_id is None


def test_native_step_and_turn_reach_the_governor_audit(tmp_path) -> None:
    bridge = DshOnlineBridge(audit_path=tmp_path / "audit.jsonl")

    assert bridge.handle_event(_pre("b1", step_id="3")) == {"decision": "allow"}

    rows = _audit_rows(tmp_path / "audit.jsonl")
    assert rows[-1]["decision_batch_id"] == f"{TURN}:3"


def test_missing_native_step_keeps_audit_batch_none(tmp_path) -> None:
    bridge = DshOnlineBridge(audit_path=tmp_path / "audit.jsonl")

    assert bridge.handle_event(_pre("b1")) == {"decision": "allow"}

    rows = _audit_rows(tmp_path / "audit.jsonl")
    assert rows[-1]["decision_batch_id"] is None


def test_native_terminal_without_input_or_cwd_reuses_the_same_pre(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = DshOnlineBridge()
    seen: dict[str, dict] = {}
    original = OnlineGovernor.handle_post_tool_result

    def spy(self, **kwargs):
        seen[kwargs["event"].call_id] = kwargs
        return original(self, **kwargs)

    monkeypatch.setattr(OnlineGovernor, "handle_post_tool_result", spy)

    write = _event(
        "tools/pre-execute",
        "w1",
        tool_name="edit",
        tool_input={
            "file_path": FILE,
            "old_string": "a",
            "new_string": "b",
        },
        step_id="1",
    )
    assert bridge.handle_event(write) == {"decision": "allow"}
    assert bridge.handle_event(
        _native_terminal(
            "w1", tool_output={"file_path": FILE}, step_id="1"
        )
    ) == {}

    assert seen["w1"]["mutated_paths"] == (FILE,)
    assert seen["w1"]["tool_input"] == {
        "file_path": FILE,
        "old_string": "a",
        "new_string": "b",
    }
    assert seen["w1"]["cwd"] == CWD


def test_native_terminal_never_reuses_pre_from_another_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = DshOnlineBridge()
    seen: dict[str, dict] = {}
    original = OnlineGovernor.handle_post_tool_result

    def spy(self, **kwargs):
        seen[kwargs["event"].call_id] = kwargs
        return original(self, **kwargs)

    monkeypatch.setattr(OnlineGovernor, "handle_post_tool_result", spy)

    pre = _event(
        "tools/pre-execute",
        "w1",
        tool_name="edit",
        tool_input={
            "file_path": FILE,
            "old_string": "a",
            "new_string": "b",
        },
        turn_id="turn-a",
        step_id="1",
    )
    assert bridge.handle_event(pre) == {"decision": "allow"}
    terminal = _native_terminal(
        "w1",
        turn_id="turn-b",
        step_id="1",
        tool_output={"file_path": FILE},
    )
    assert bridge.handle_event(terminal) == {}

    assert seen["w1"]["tool_input"] == {}
    assert seen["w1"]["cwd"] is None
    assert seen["w1"]["mutated_paths"] is None


def test_native_terminal_never_reuses_pre_from_another_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = DshOnlineBridge()
    seen: dict[str, dict] = {}
    original = OnlineGovernor.handle_post_tool_result

    def spy(self, **kwargs):
        seen[kwargs["event"].call_id] = kwargs
        return original(self, **kwargs)

    monkeypatch.setattr(OnlineGovernor, "handle_post_tool_result", spy)

    pre = _event(
        "tools/pre-execute",
        "w1",
        tool_name="edit",
        tool_input={
            "file_path": FILE,
            "old_string": "a",
            "new_string": "b",
        },
        step_id="1",
    )
    assert bridge.handle_event(pre) == {"decision": "allow"}
    terminal = _native_terminal(
        "w2",
        step_id="1",
        tool_output={"file_path": FILE},
    )
    assert bridge.handle_event(terminal) == {}

    assert seen["w2"]["tool_input"] == {}
    assert seen["w2"]["cwd"] is None
    assert seen["w2"]["mutated_paths"] is None


def test_native_terminal_never_reuses_pre_across_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = DshOnlineBridge(ablation_arm="vanilla")
    seen: dict[str, dict] = {}
    original = OnlineGovernor.handle_post_tool_result

    def spy(self, **kwargs):
        seen[kwargs["event"].call_id] = kwargs
        return original(self, **kwargs)

    monkeypatch.setattr(OnlineGovernor, "handle_post_tool_result", spy)

    pre = _event(
        "tools/pre-execute",
        "w1",
        session_id="session-a",
        tool_name="edit",
        tool_input={
            "file_path": FILE,
            "old_string": "a",
            "new_string": "b",
        },
        step_id="1",
    )
    assert bridge.handle_event(pre) == {"decision": "allow"}
    terminal = _native_terminal(
        "w1",
        session_id="session-b",
        step_id="1",
        tool_output={"file_path": FILE},
    )
    assert bridge.handle_event(terminal) == {}

    assert seen["w1"]["tool_input"] == {}
    assert seen["w1"]["cwd"] is None
    assert seen["w1"]["mutated_paths"] is None


def _dsh_request_digest(
    session_id: str,
    run_id: str,
    turn_id: str,
    call_id: str,
    tool_name: str,
    tool_input: dict,
    cwd: str,
    *,
    actor: str = "main",
) -> str:
    ev = parse_dsh_event(
        {
            "event": "tools/pre-execute",
            "session_id": session_id,
            "run_id": run_id,
            "turn_id": turn_id,
            "step_id": "step-1",
            "call_id": call_id,
            "attempt_id": call_id,
            "agent_id": actor,
            "cwd": cwd,
            "tool_name": tool_name,
            "tool_input": tool_input,
        }
    )
    call, _ = to_pending_call_and_event(ev, seq=1)
    return canonical_request_digest(call)


def test_dsh_session_manager_and_bridge_reject_spoofed_b1_c2_proofs_against_real_producer(
    tmp_path: Path,
) -> None:
    """Astra P1: real recorded producer must never endorse spoofed B.1/C.2 proofs."""
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "calc.py"
    target.write_text("x=1", encoding="utf-8", newline="\n")
    cwd = str(repo)

    # --- 1. Full SessionManager wire path (UserTrustedFactsEnricher + DshOnlineBridge + Governor) ---
    cfg = PluginConfig(
        state_dir=str(tmp_path / "state"),
        api_key=None,
        api_key_env="TOKENGUARD_TEST_MISSING_KEY",
        semantic_mode_preference="local_only",
        mode="active",
        preset="W1-MATURE-V30",
    )
    mgr = SessionManager(cfg, environ={}, persist_config=False)
    run_id = "default"
    turn_id = "turn-1"
    read_input = {"path": str(target)}

    def wire(
        sid: str,
        event_name: str,
        call_id: str,
        tool_name: str,
        tool_input: dict,
        *,
        event_id: str,
        tool_output: object = None,
        extra: dict | None = None,
    ) -> dict:
        payload: dict[str, object] = {
            "event": event_name,
            "session_id": sid,
            "run_id": run_id,
            "turn_id": turn_id,
            "step_id": "step-1",
            "call_id": call_id,
            "attempt_id": call_id,
            "agent_id": "main",
            "event_id": event_id,
            "cwd": cwd,
            "tool_name": tool_name,
            "tool_input": tool_input,
        }
        if tool_output is not None:
            payload["tool_output"] = tool_output
        if extra:
            payload.update(extra)
        return mgr.handle_wire_request("dsh", payload)

    def seed_real_read(sid: str) -> None:
        # Record a real successful read producer `r` on calc.py ("x=1").
        assert (
            wire(sid, "tools/pre-execute", "r", "read", read_input, event_id=f"{sid}-r-pre")[
                "body"
            ]["decision"]
            == "allow"
        )
        wire(
            sid,
            "tools/post-execute",
            "r",
            "read",
            read_input,
            event_id=f"{sid}-r-post",
            tool_output={"content": "x=1"},
        )
        wire(
            sid,
            "tools/result",
            "r",
            "read",
            read_input,
            event_id=f"{sid}-r-res",
            tool_output={"content": "x=1"},
        )

    w_x2 = {"path": str(target), "content": "x=2"}
    e_x1_x2 = {"path": str(target), "old_string": "x=1", "new_string": "x=2"}

    # Probe 1: real producer + spoofed same_content on Write(x=2) -> ALLOW.
    sid_p1 = "dsh-p1-same-content"
    seed_real_read(sid_p1)
    w_x2_digest = _dsh_request_digest(
        sid_p1, run_id, turn_id, "spoof-same-content", "write", w_x2, cwd
    )
    spoof_same_content = {
        "noop_write_proof": {
            "disk_verified": True,
            "target": str(target),
            "form": "same_content",
            "source_id": "user-plugin:dsh",
            "producer": "r",
            "actor": "main",
            "epoch": 0,
            "request_digest": w_x2_digest,
        }
    }
    resp1 = wire(
        sid_p1,
        "tools/pre-execute",
        "spoof-same-content",
        "write",
        w_x2,
        event_id="p1",
        extra={"proof_facts": spoof_same_content},
    )
    assert resp1["body"]["decision"] == "allow"

    # Also test DSH "proof" alias key.
    sid_alias = "dsh-p1-alias"
    seed_real_read(sid_alias)
    w_x2_alias_digest = _dsh_request_digest(
        sid_alias, run_id, turn_id, "spoof-alias", "write", w_x2, cwd
    )
    resp1_alias = wire(
        sid_alias,
        "tools/pre-execute",
        "spoof-alias",
        "write",
        w_x2,
        event_id="p1-alias",
        extra={
            "proof": {
                "noop_write_proof": {
                    **spoof_same_content["noop_write_proof"],
                    "request_digest": w_x2_alias_digest,
                }
            }
        },
    )
    assert resp1_alias["body"]["decision"] == "allow"

    # Probe 2: real producer + spoofed same_strings on Edit(x=1 -> x=2) -> ALLOW.
    sid_p2 = "dsh-p1-same-strings"
    seed_real_read(sid_p2)
    e_same_digest = _dsh_request_digest(
        sid_p2, run_id, turn_id, "spoof-same-strings", "edit", e_x1_x2, cwd
    )
    resp2 = wire(
        sid_p2,
        "tools/pre-execute",
        "spoof-same-strings",
        "edit",
        e_x1_x2,
        event_id="p2",
        extra={
            "proof_facts": {
                "noop_write_proof": {
                    "disk_verified": True,
                    "target": str(target),
                    "form": "same_strings",
                    "source_id": "user-plugin:dsh",
                    "producer": "r",
                    "actor": "main",
                    "epoch": 0,
                    "request_digest": e_same_digest,
                }
            }
        },
    )
    assert resp2["body"]["decision"] == "allow"

    # Probe 3: real producer + spoofed infeasible_edit when old_string exists -> ALLOW.
    sid_p3 = "dsh-p1-infeasible"
    seed_real_read(sid_p3)
    e_inf_digest = _dsh_request_digest(
        sid_p3, run_id, turn_id, "spoof-infeasible", "edit", e_x1_x2, cwd
    )
    resp3 = wire(
        sid_p3,
        "tools/pre-execute",
        "spoof-infeasible",
        "edit",
        e_x1_x2,
        event_id="p3",
        extra={
            "proof_facts": {
                "infeasible_edit_proof": {
                    "disk_verified": True,
                    "complete_read": True,
                    "reason": "old_string_not_found",
                    "target": str(target),
                    "source_id": "user-plugin:dsh",
                    "producer": "r",
                    "actor": "main",
                    "proof_epoch": 0,
                    "request_digest": e_inf_digest,
                }
            }
        },
    )
    assert resp3["body"]["decision"] == "allow"

    # Genuine B.1 same_content Write(x=1) -> DENY.
    sid_g1 = "dsh-p1-genuine-b1-write"
    seed_real_read(sid_g1)
    resp_b1_write = wire(
        sid_g1,
        "tools/pre-execute",
        "genuine-b1-write",
        "write",
        {"path": str(target), "content": "x=1"},
        event_id="g1",
    )
    assert resp_b1_write["body"]["decision"] == "deny"

    # Genuine B.1 same_strings Edit(x=1 -> x=1) -> DENY.
    sid_g2 = "dsh-p1-genuine-b1-edit"
    seed_real_read(sid_g2)
    resp_b1_edit = wire(
        sid_g2,
        "tools/pre-execute",
        "genuine-b1-edit",
        "edit",
        {"path": str(target), "old_string": "x=1", "new_string": "x=1"},
        event_id="g2",
    )
    assert resp_b1_edit["body"]["decision"] == "deny"

    # Genuine C.2 infeasible_edit Edit(MISSING -> x=2) -> DENY.
    sid_g3 = "dsh-p1-genuine-c2"
    seed_real_read(sid_g3)
    resp_c2 = wire(
        sid_g3,
        "tools/pre-execute",
        "genuine-c2-edit",
        "edit",
        {"path": str(target), "old_string": "MISSING", "new_string": "x=2"},
        event_id="g3",
    )
    assert resp_c2["body"]["decision"] == "deny"

    # --- 2. Direct bound DshOnlineBridge path (bypassing UserTrustedFactsEnricher) ---
    from dataclasses import replace as dc_replace

    direct_sid = "dsh-direct-spoof"
    resolved = resolve_policy(cfg, environ={})
    direct_binding = dc_replace(
        _binding(tmp_path, session=direct_sid),
        arm=resolved.arm,
        policy_config=resolved.policy_config,
        semantic=resolved.semantic_runtime,
        user_plugin_mode=True,
    )
    bridge = DshOnlineBridge(policy=resolved.policy_config)

    def direct(
        event_name: str,
        call_id: str,
        tool_name: str,
        tool_input: dict,
        *,
        event_id: str,
        tool_output: object = None,
        proof_facts: dict | None = None,
    ) -> dict:
        payload: dict[str, object] = {
            "event": event_name,
            "session_id": direct_sid,
            "run_id": RUN,
            "turn_id": TURN,
            "step_id": "step-1",
            "call_id": call_id,
            "attempt_id": call_id,
            "agent_id": AGENT,
            "event_id": event_id,
            "cwd": cwd,
            "tool_name": tool_name,
            "tool_input": tool_input,
            "is_final_deliverable": False,
        }
        if tool_output is not None:
            payload["tool_output"] = tool_output
        if proof_facts is not None:
            payload["proof_facts"] = proof_facts
        return bridge.handle_bound(direct_binding, payload).body

    assert (
        direct("tools/pre-execute", "r", "read", read_input, event_id="dr-pre")[
            "decision"
        ]
        == "allow"
    )
    direct(
        "tools/post-execute",
        "r",
        "read",
        read_input,
        event_id="dr-post",
        tool_output={"content": "x=1"},
    )
    direct(
        "tools/result",
        "r",
        "read",
        read_input,
        event_id="dr-res",
        tool_output={"content": "x=1"},
    )

    gov = bridge._runtime_for(direct_sid, binding=direct_binding).governor
    actor = gov._scope[3]
    epoch = gov.proof_epoch

    # Direct spoof 1: same_content + attempted tool_input overwrite inside proof_facts -> ALLOW.
    d1 = _dsh_request_digest(direct_sid, RUN, TURN, "ds1", "write", w_x2, cwd, actor=AGENT)
    assert direct(
        "tools/pre-execute",
        "ds1",
        "write",
        w_x2,
        event_id="ds1-pre",
        proof_facts={
            "tool_input": {"path": str(target), "content": "x=1"},
            "noop_write_proof": {
                "disk_verified": True,
                "target": str(target),
                "form": "same_content",
                "source_id": "user-plugin:dsh",
                "producer": "r",
                "actor": actor,
                "epoch": epoch,
                "request_digest": d1,
            },
        },
    )["decision"] == "allow"

    # Direct spoof 2: same_strings on x=1 -> x=2 -> ALLOW.
    d2 = _dsh_request_digest(direct_sid, RUN, TURN, "ds2", "edit", e_x1_x2, cwd, actor=AGENT)
    assert direct(
        "tools/pre-execute",
        "ds2",
        "edit",
        e_x1_x2,
        event_id="ds2-pre",
        proof_facts={
            "noop_write_proof": {
                "disk_verified": True,
                "target": str(target),
                "form": "same_strings",
                "source_id": "user-plugin:dsh",
                "producer": "r",
                "actor": actor,
                "epoch": epoch,
                "request_digest": d2,
            }
        },
    )["decision"] == "allow"

    # Direct spoof 3: fake infeasible_edit when old_string exists -> ALLOW.
    d3 = _dsh_request_digest(direct_sid, RUN, TURN, "ds3", "edit", e_x1_x2, cwd, actor=AGENT)
    assert direct(
        "tools/pre-execute",
        "ds3",
        "edit",
        e_x1_x2,
        event_id="ds3-pre",
        proof_facts={
            "infeasible_edit_proof": {
                "disk_verified": True,
                "complete_read": True,
                "reason": "old_string_not_found",
                "target": str(target),
                "source_id": "user-plugin:dsh",
                "producer": "r",
                "actor": actor,
                "proof_epoch": epoch,
                "request_digest": d3,
            }
        },
    )["decision"] == "allow"

    # Direct genuine B.1 same_content -> DENY.
    w_x1 = {"path": str(target), "content": "x=1"}
    dg1 = _dsh_request_digest(direct_sid, RUN, TURN, "dg1", "write", w_x1, cwd, actor=AGENT)
    assert direct(
        "tools/pre-execute",
        "dg1",
        "write",
        w_x1,
        event_id="dg1-pre",
        proof_facts={
            "noop_write_proof": {
                "disk_verified": True,
                "target": str(target),
                "form": "same_content",
                "source_id": "user-plugin:dsh",
                "producer": "r",
                "actor": actor,
                "epoch": epoch,
                "request_digest": dg1,
            }
        },
    )["decision"] == "deny"

    # Direct genuine C.2 infeasible_edit -> DENY.
    e_miss = {"path": str(target), "old_string": "MISSING", "new_string": "x=2"}
    dg2 = _dsh_request_digest(direct_sid, RUN, TURN, "dg2", "edit", e_miss, cwd, actor=AGENT)
    assert direct(
        "tools/pre-execute",
        "dg2",
        "edit",
        e_miss,
        event_id="dg2-pre",
        proof_facts={
            "infeasible_edit_proof": {
                "disk_verified": True,
                "complete_read": True,
                "reason": "old_string_not_found",
                "target": str(target),
                "source_id": "user-plugin:dsh",
                "producer": "r",
                "actor": actor,
                "proof_epoch": epoch,
                "request_digest": dg2,
            }
        },
    )["decision"] == "deny"
