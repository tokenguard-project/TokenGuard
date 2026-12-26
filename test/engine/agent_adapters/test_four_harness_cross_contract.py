"""Four-harness cross-contract acceptance (Codex review P0-1 / P1-8).

The four native routes — Claude Code 2.1.335.0, Codex 0.160.0, OpenCode
V2.1.2 and DSH 0.2.3-alpha.3 — have different wire formats but one shared
core.  This module feeds each bridge its own native payloads for the same
logical scenario and checks three things at once:

1. the shared ``OnlineGovernor`` reaches the same A.1 duplicate-read verdict
   through every route, and each route still satisfies its own protocol hard
   gate;
2. the three-step balance chain (block -> block with correction -> allow on
   persistence) is identical across all four routes and never labels a
   decision as a false positive;
3. each route keeps its own legal offline identity: Claude and Codex differ
   in the static ``ineff_candidates`` dedicated-tool table by design (Claude
   has dedicated read tools; Codex reads only through the shell), and every
   bridge's declared capability set equals its ``AgentAdapterRegistry``
   profile.

The final test runs both TypeScript plugin entries under Bun.  OpenCode is
driven through its domain-hook install; DSH goes through the host-native
``pre``/``post``/``terminal`` waterfall with a fake host and client, so the
cross-end contract is behavioural rather than a source-string pin.  No
production module or fixture is modified here.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest

from src.engine.agent_adapters.claude_online import (
    CLAUDE_NATIVE_CAPABILITIES,
    ClaudeOnlineHookBridge,
)
from src.engine.agent_adapters.codex import (
    CODEX_NATIVE_CAPABILITIES,
    CodexOnlineHookBridge,
    validate_codex_0160_output,
)
from src.engine.agent_adapters.contracts import (
    AdapterVariant,
    AgentAdapterContractError,
    AgentAdapterKey,
    AgentKind,
)
from src.engine.agent_adapters.dsh import (
    DSH_NATIVE_CAPABILITIES,
    DshOnlineBridge,
    validate_dsh_output,
)
from src.engine.agent_adapters.harness_identity import (
    EXPERIMENT_LOCKED_BINARY_SHA256,
)
from src.engine.agent_adapters.native_session import Binding
from src.engine.agent_adapters.opencode import (
    OPENCODE_NATIVE_CAPABILITIES,
    OPENCODE_V1_FORBIDDEN_EVENTS,
    OPENCODE_V2_EVENTS,
    OpenCodeOnlineBridge,
    parse_opencode_v2_event,
)
from src.engine.agent_adapters.registry import AgentAdapterRegistry
from src.engine.balance.lightweight_loop import BalanceDecisionKind
from src.engine.balance.online_proof import canonical_request_digest
from src.engine.detection.redundancy.ineff_facts import dedicated_tools
from src.engine.detection.redundancy.online_governor import (
    GovernanceDecision,
    OnlineGovernor,
)
from src.engine.detection.redundancy.online_policy import (
    AblationArm,
    InterventionAction,
)
from src.engine.detection.redundancy.online_runtime import (
    POLICY_REVISION,
    SemanticRuntime,
)
from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
from src.engine.modeling.observation.records import PendingCall
from src.harness.receipt_store import SessionKey

REPO_ROOT = Path(__file__).resolve().parents[3]
OPENCODE_PLUGIN = (
    REPO_ROOT / "src" / "harness" / "opencode_v2_plugin" / "index.ts"
)
DSH_PLUGIN = REPO_ROOT / "src" / "harness" / "dsh_plugin" / "index.ts"
BUN = shutil.which("bun")

# The exact six DSH host-native listeners: the three tool waterfall stages,
# the pre-step decision, the llm/stream boundary and the real session event
# stream.  In-flight control and the fabricated agent/turn-end and
# session/end boundaries are gone.
DSH_PLUGIN_EVENTS = (
    "tools/pre-execute",
    "tools/post-execute",
    "tools/result",
    "agent/pre-step",
    "llm/stream",
    "session/event",
)

CWD = "D:/repo"
FILE = "D:/repo/a.py"
READ_COMMAND = f"cat {FILE}"

ENDS = ("claude", "codex", "opencode", "dsh")

# The A.1 sub-category each route reports for the same logical duplicate read.
# All four adapters normalise the verified read before the shared governor, so
# the proven category is the native read class on every route.  A shell read
# is a different (unknown write scope) shape and is covered in the per-end
# codex test, not folded into this cross-end proof.
A1_CATEGORY = {
    "claude": "repeat_read",
    "codex": "repeat_read",
    "opencode": "repeat_read",
    "dsh": "repeat_read",
}


# ---------------------------------------------------------------------------
# Native payload builders
# ---------------------------------------------------------------------------


def _claude_event(name: str, call_id: str, *, output: bool) -> dict:
    payload = {
        "hook_event_name": name,
        "session_id": "claude-cross",
        "turn_id": "claude-cross-turn",
        "cwd": CWD,
        "tool_name": "Read",
        "tool_input": {"file_path": FILE},
        "tool_use_id": call_id,
    }
    if output:
        payload["tool_response"] = {"content": "a\n"}
    return payload


def _codex_event(name: str, call_id: str, *, output: bool) -> dict:
    payload = {
        "hook_event_name": name,
        "session_id": "codex-cross",
        "turn_id": "codex-cross-turn",
        "cwd": CWD,
        "tool_name": "read_file",
        "tool_input": {"path": FILE},
        "tool_use_id": call_id,
    }
    if output:
        payload["tool_response"] = {"stdout": "line\n" * 10}
    return payload


OPENCODE_MESSAGE = "opencode-cross-message"


def _opencode_event(name: str, call_id: str, *, output: bool) -> dict:
    payload = {
        "event": name,
        "session_id": "opencode-cross",
        "turn_id": "opencode-cross-turn",
        "cwd": CWD,
        "call_id": call_id,
        "message_id": OPENCODE_MESSAGE,
        "tool_name": "read",
        # The shared cross-host identity reads the native ``path`` alias.
        "tool_input": {"path": FILE},
    }
    if name == "permission/evaluate":
        payload["effect"] = "allow"
        payload["source"] = {
            "type": "tool",
            "messageID": OPENCODE_MESSAGE,
            "id": call_id,
        }
    if output:
        payload["outcome"] = "completed"
        payload["result"] = {"content": "line\n" * 10}
        payload["is_error"] = False
    return payload


def _opencode_denied_event(call_id: str) -> dict:
    payload = _opencode_event("tool/execute.after", call_id, output=False)
    payload["outcome"] = "error"
    payload["error"] = {"message": "permission denied"}
    payload["is_error"] = True
    return payload


def _dsh_event(name: str, call_id: str, *, output: bool) -> dict:
    payload = {
        "event": name,
        "session_id": "dsh-cross",
        "run_id": "dsh-cross-run",
        "turn_id": "dsh-cross-turn",
        "cwd": CWD,
        "call_id": call_id,
        "attempt_id": call_id,
        "agent_id": "dsh-agent",
        "generation": 0,
        "tool_name": "read",
        "tool_input": {"path": FILE},
        "is_final_deliverable": False,
    }
    if output:
        payload["is_error"] = False
        payload["tool_output"] = {"content": "line\n" * 10}
    return payload


def _dsh_denied_event(call_id: str) -> dict:
    payload = _dsh_event("tools/result", call_id, output=False)
    payload["is_error"] = True
    payload["error"] = {"message": "permission denied"}
    return payload


# ---------------------------------------------------------------------------
# One isolated C32 binding per native end
# ---------------------------------------------------------------------------


class _CountingProvider:
    """A counting intent-provider double with an observable transport."""

    is_available = True
    _model = "deepseek-chat"

    def __init__(self) -> None:
        self.transport = object()
        self.calls: list[object] = []


class _CountingVerifier:
    """A counting F.6 verifier double with a model identity."""

    model_id = "deepseek-flash"

    def __init__(self) -> None:
        self.transport = object()
        self.calls: list[object] = []

    def __call__(self, candidate: object) -> dict[str, str]:
        self.calls.append(candidate)
        return {"verdict": "NO", "reason": "no completion claim"}


_SPECS = {
    "claude": {
        "host": "claude_code",
        "run": "claude-cross-run",
        "session": "claude-cross",
        "actor": "claude-actor",
        "version": "2.1.335.0",
        "capabilities": CLAUDE_NATIVE_CAPABILITIES,
        "tool": "Read",
        "arguments": {"file_path": FILE},
    },
    "codex": {
        "host": "codex",
        "run": "codex-cross-run",
        "session": "codex-cross",
        "actor": "codex-actor",
        "version": "0.160.0",
        "capabilities": CODEX_NATIVE_CAPABILITIES,
        "tool": "read_file",
        "arguments": {"path": FILE},
    },
    "opencode": {
        "host": "opencode",
        "run": "opencode-cross-run",
        "session": "opencode-cross",
        "actor": "opencode-actor",
        "version": "2.1.2",
        "capabilities": OPENCODE_NATIVE_CAPABILITIES,
        "tool": "read",
        "arguments": {"path": FILE},
    },
    "dsh": {
        "host": "dsh",
        "run": "dsh-cross-run",
        "session": "dsh-cross",
        "actor": "dsh-agent",
        "version": "0.2.3-alpha.3",
        "capabilities": DSH_NATIVE_CAPABILITIES,
        "tool": "read",
        "arguments": {"path": FILE},
    },
}

TARGET = FILE.casefold()
PROOF_SOURCE = "cross-source"


@dataclass
class _EndState:
    """One end's bridge, its isolated binding and its counting doubles."""

    end: str
    bridge: object
    binding: Binding
    provider: _CountingProvider
    verifier: _CountingVerifier
    session: str
    tool_name: str
    tool_args: dict
    denied: dict[str, str] = field(default_factory=dict)


def _semantic_runtime(
    provider: _CountingProvider, verifier: _CountingVerifier
) -> SemanticRuntime:
    return SemanticRuntime(
        provider,
        verifier,
        "deepseek-chat",
        "deepseek-flash",
        POLICY_REVISION,
        lambda: time.monotonic() + 60.0,
        lambda row: None,
        lambda: "attempt",
        True,
    )


def _new_bridges() -> dict[str, object]:
    states: dict[str, object] = {}
    for end in ENDS:
        spec = _SPECS[end]
        provider = _CountingProvider()
        verifier = _CountingVerifier()
        binding = Binding(
            scope=(
                spec["host"],
                spec["run"],
                spec["session"],
                spec["actor"],
                0,
            ),
            version=spec["version"],
            arm=AblationArm.FULL,
            revision=POLICY_REVISION,
            ledger=TrajectoryLedger(
                task_id="cross-contract",
                harness=spec["host"],
                model_id="main",
            ),
            audit_path=(
                Path(tempfile.gettempdir())
                / "rq4-c44"
                / f"{end}-{uuid.uuid4().hex}.jsonl"
            ),
            semantic=_semantic_runtime(provider, verifier),
            capabilities=frozenset(spec["capabilities"]),
            path_platform="windows",
        )
        if end == "claude":
            bridge: object = ClaudeOnlineHookBridge(binding=binding)
        elif end == "codex":
            bridge = CodexOnlineHookBridge()
        elif end == "opencode":
            bridge = OpenCodeOnlineBridge(path_platform="windows")
        else:
            bridge = DshOnlineBridge()
        states[end] = _EndState(
            end=end,
            bridge=bridge,
            binding=binding,
            provider=provider,
            verifier=verifier,
            session=spec["session"],
            tool_name=spec["tool"],
            tool_args=dict(spec["arguments"]),
        )
    return states


def _pre_payload(end: str, call_id: str) -> dict:
    if end == "claude":
        return _claude_event("PreToolUse", call_id, output=False)
    if end == "codex":
        return _codex_event("PreToolUse", call_id, output=False)
    if end == "opencode":
        return _opencode_event(
            "tool/execute.before", call_id, output=False
        )
    return _dsh_event("tools/pre-execute", call_id, output=False)


def _success_payload(end: str, call_id: str) -> dict:
    if end == "claude":
        return _claude_event("PostToolUse", call_id, output=True)
    if end == "codex":
        return _codex_event("PostToolUse", call_id, output=True)
    if end == "opencode":
        return _opencode_event("tool/execute.after", call_id, output=True)
    return _dsh_event("tools/result", call_id, output=True)


def _denied_payload(end: str, call_id: str) -> dict:
    if end == "claude":
        payload = _claude_event(
            "PostToolUseFailure", call_id, output=False
        )
        payload["error"] = "permission denied"
        payload["is_interrupt"] = False
        payload["tool_response"] = {"stdout": ""}
        return payload
    if end == "codex":
        payload = _codex_event("PostToolUse", call_id, output=False)
        payload["tool_response"] = {
            "is_error": True,
            "error": "permission denied",
        }
        return payload
    if end == "opencode":
        return _opencode_denied_event(call_id)
    return _dsh_denied_event(call_id)


def _dispatch(
    end: str,
    state: _EndState,
    payload: dict,
    *,
    facts: dict | None = None,
) -> object:
    bridge = state.bridge
    if end == "claude":
        event = {
            "kind": "hook",
            "payload": payload,
            "session_id": state.session,
        }
        if facts is not None:
            event["trusted_facts"] = facts
        return bridge.handle_bound(state.binding, event)
    if end == "codex":
        event = {"payload": payload}
        if facts is not None:
            event["facts"] = facts
        return bridge.handle_bound(state.binding, event)
    if end == "opencode":
        event = dict(payload)
        if facts is not None:
            event["facts"] = facts
        return bridge.handle_bound(state.binding, event)
    event = dict(payload)
    if facts is not None:
        event["proof_facts"] = facts
    return bridge.handle_bound(state.binding, event)


def _request_digest(state: _EndState, call_id: str) -> str:
    call = PendingCall(
        trace_id=state.session,
        call_id=call_id,
        original_call_id=None,
        message_index=0,
        call_index=0,
        tool_name_raw=state.tool_name,
        arguments_raw=json.dumps(state.tool_args, ensure_ascii=False),
        arguments=dict(state.tool_args),
        argument_status="valid",
    )
    digest = canonical_request_digest(call)
    assert digest is not None
    return digest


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
        "deterministic_failure": False,
        "direct_feedback": False,
        "transient_fault": False,
        "diagnostics_equivalent": False,
        "visible": True,
        "transport": True,
    }


def _pre_facts(state: _EndState, producer: str) -> dict:
    if state.end == "codex":
        # The codex bridge fills target/selector/digest from the verified
        # producer result; the retry only names that producer.
        return {
            "producer": producer,
            "required": [],
            "flags": _proof_flags(),
            "is_final_deliverable": False,
        }
    selector = TARGET if state.end == "dsh" else "read"
    required: list = [] if state.end == "dsh" else [[0, 9]]
    return {
        "target": TARGET,
        "selector": selector,
        "operation": "file_read",
        "producer": producer,
        "required": required,
        "source_id": PROOF_SOURCE,
        "flags": _proof_flags(),
        "is_final_deliverable": False,
        "cwd": CWD,
    }


def _result_facts(state: _EndState, producer: str) -> dict:
    if state.end == "codex":
        # A proven no-write is the only way a shell/read result stays reusable.
        return {
            "mutated_paths": [],
            "ref": "ref_1",
            "expires_at": time.time() + 3600.0,
            "input_coverage": True,
        }
    selector = TARGET if state.end == "dsh" else "read"
    ranges: list = [] if state.end == "dsh" else [[0, 9]]
    return {
        "target": TARGET,
        "selector": selector,
        "operation": "file_read",
        "digest": _request_digest(state, producer),
        "ref": "ref_1",
        "status": "success",
        "actor": state.binding.scope[3],
        "epoch": 0,
        "expires_at": time.time() + 3600.0,
        "ranges": ranges,
        "complete": True,
        "truncated": False,
        "inputs": [],
        "input_coverage": True,
        "source_id": PROOF_SOURCE,
        "call_succeeded": True,
        "tool_name": state.tool_name,
        "tool_input": dict(state.tool_args),
        "mutated_paths": [],
        "cwd": CWD,
    }


def _session_for(end: str, state: _EndState):
    if end == "claude":
        return state.bridge._runtime_for_binding(state.binding).session
    if end == "codex":
        return state.bridge.session_for(state.binding)
    if end == "opencode":
        return state.bridge._bound_runtime(state.binding).native
    return state.bridge._scoped_runtimes[state.binding.scope].native


def _feed_pre(
    end: str,
    bridge: object,
    call_id: str,
    *,
    with_proof: bool = True,
) -> dict:
    state = bridge
    assert isinstance(state, _EndState)
    facts = (
        _pre_facts(state, "call-0")
        if with_proof and call_id != "call-0"
        else None
    )
    if end == "opencode":
        # The prediction is computed at the observation hook; the permission
        # hook only answers from that already-computed proposal.
        _dispatch(
            end, state, _pre_payload(end, call_id), facts=facts
        )
        receipt = _dispatch(
            end,
            state,
            _opencode_event(
                "permission/evaluate", call_id, output=False
            ),
        )
        if receipt.delivery_ids:
            state.denied[call_id] = receipt.delivery_ids[0]
        return dict(receipt.body)

    receipt = _dispatch(
        end, state, _pre_payload(end, call_id), facts=facts
    )
    if receipt.delivery_ids:
        state.denied[call_id] = receipt.delivery_ids[0]
    if end == "claude":
        return dict(receipt.body["output"])
    return dict(receipt.body)


def _feed_post(end: str, bridge: object, call_id: str) -> dict:
    state = bridge
    assert isinstance(state, _EndState)
    if call_id in state.denied:
        receipt = _dispatch(
            end, state, _denied_payload(end, call_id)
        )
        session = _session_for(end, state)
        # The runner owns the terminal fact and the three independent
        # receipts; a bridge that already wrote one stage simply dedups.
        session.governor.settle_unstarted(
            attempt_id=call_id,
            reason="host_denied",
            evidence_id=f"{end}:{call_id}:unstarted",
        )
        delivery_id = state.denied[call_id]
        for stage in ("written", "host_applied", "model_visible"):
            session.ack(
                delivery_id,
                stage=stage,
                evidence_id=f"{end}:{call_id}:{stage}",
            )
        if end == "claude":
            return dict(receipt.body["output"])
        return dict(receipt.body)

    receipt = _dispatch(
        end,
        state,
        _success_payload(end, call_id),
        facts=_result_facts(state, call_id),
    )
    if end == "claude":
        return dict(receipt.body["output"])
    return dict(receipt.body)


def _deny_reason(end: str, output: dict) -> str | None:
    if end in {"claude", "codex"}:
        specific = output.get("hookSpecificOutput", {})
        if specific.get("permissionDecision") != "deny":
            return None
        return specific.get("permissionDecisionReason")
    if end == "opencode":
        return output.get("message") if output.get("effect") == "deny" else None
    return output.get("reason") if output.get("decision") == "deny" else None


def _is_allow(end: str, output: dict) -> bool:
    if end == "opencode":
        # ``permission/evaluate`` answers ``{}`` unless a matching proposal is
        # itself a denial.
        return output == {}
    if end == "dsh":
        return output == {"decision": "allow"}
    return output == {}


def _capture_pre_decisions(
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


# ---------------------------------------------------------------------------
# 1. One scenario, four native wire formats, one shared governor
# ---------------------------------------------------------------------------


def test_four_ends_share_the_a1_deny_and_keep_native_hard_gates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _capture_pre_decisions(monkeypatch)
    bridges = _new_bridges()

    for end in ENDS:
        bridge = bridges[end]
        assert _is_allow(end, _feed_pre(end, bridge, "call-0"))
        _feed_post(end, bridge, "call-0")

        start = len(captured)
        output = _feed_pre(end, bridge, "call-1")
        reason = _deny_reason(end, output)
        assert reason is not None and reason.strip()
        assert "not executed this time" in reason
        assert "A.1" not in reason

        denied = [
            decision
            for decision in captured[start:]
            if not decision.allow_execution
        ]
        assert len(denied) == 1
        decision = denied[0]
        # The decision really came from the shared governor, not from a
        # per-route reimplementation.
        assert isinstance(decision, GovernanceDecision)
        assert decision.action == InterventionAction.BLOCK_PRE
        assert decision.hit is not None
        assert decision.hit.subtype.policy_subtype == "A.1"
        assert decision.hit.category == A1_CATEGORY[end]
        assert decision.balance is not None
        assert decision.balance.decision == BalanceDecisionKind.BLOCK_FIRST
        assert decision.balance.is_false_positive is None

        _assert_native_hard_gate(end, output)


def _assert_native_hard_gate(end: str, output: dict) -> None:
    if end == "claude":
        serialized = json.dumps(output, ensure_ascii=False)
        assert "systemMessage" not in serialized
        assert set(output) == {"hookSpecificOutput"}
        specific = output["hookSpecificOutput"]
        assert specific["hookEventName"] == "PreToolUse"
        assert specific["permissionDecision"] == "deny"
        assert specific["permissionDecisionReason"].strip()
        return

    if end == "codex":
        validate_codex_0160_output(output, hook_event_name="PreToolUse")
        serialized = json.dumps(output, ensure_ascii=False)
        assert "updatedMCPToolOutput" not in serialized
        assert '"continue"' not in serialized
        specific = output["hookSpecificOutput"]
        assert specific["permissionDecision"] == "deny"
        assert specific["permissionDecisionReason"].strip()
        return

    if end == "opencode":
        # Only the slash-separated V2 protocol exists on this route.  The
        # plugin consumes ``effect``/``message``; the remaining keys are the
        # correlated decision identity, never a host permission widening.
        assert set(output) <= {
            "effect",
            "message",
            "decision",
            "delivery_id",
        }
        assert output["decision"] == "deny"
        assert output["effect"] == "deny"
        assert output["message"].strip()
        assert all("/" in name for name in OPENCODE_V2_EVENTS)
        assert not OPENCODE_V2_EVENTS & OPENCODE_V1_FORBIDDEN_EVENTS
        assert (
            parse_opencode_v2_event(
                _opencode_event("permission/evaluate", "gate", output=False)
            ).event_name
            == "permission/evaluate"
        )
        with pytest.raises(AgentAdapterContractError) as excinfo:
            parse_opencode_v2_event(
                {
                    "event": "tool.execute.before",
                    "session_id": "opencode-cross",
                }
            )
        assert excinfo.value.code == "OPENCODE_V1_UNSUPPORTED"
        with pytest.raises(AgentAdapterContractError) as excinfo:
            OpenCodeOnlineBridge().handle_event(
                {
                    "event": "tool.execute.before",
                    "session_id": "opencode-cross",
                }
            )
        assert excinfo.value.code == "OPENCODE_V1_UNSUPPORTED"
        return

    validate_dsh_output(output)
    assert set(output) == {"decision", "reason"}
    assert output["decision"] == "deny"
    assert output["reason"].strip()
    assert "updatedInput" not in json.dumps(output, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 2. The three-step balance chain is identical on all four routes
# ---------------------------------------------------------------------------


def test_four_ends_run_the_same_three_step_balance_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _capture_pre_decisions(monkeypatch)
    bridges = _new_bridges()
    sequences: dict[str, tuple[str, str]] = {}

    for end in ENDS:
        bridge = bridges[end]
        assert _is_allow(end, _feed_pre(end, bridge, "call-0"))
        _feed_post(end, bridge, "call-0")

        first_reason = _deny_reason(end, _feed_pre(end, bridge, "call-1"))
        # The refusal only advances the persistence counter after the trusted
        # terminal and the three independent receipts are all in hand.
        _feed_post(end, bridge, "call-1")
        second_reason = _deny_reason(end, _feed_pre(end, bridge, "call-2"))
        _feed_post(end, bridge, "call-2")
        third = _feed_pre(end, bridge, "call-3")

        assert first_reason is not None and first_reason.strip()
        assert second_reason is not None
        assert "already blocked once" in second_reason
        assert _is_allow(end, third)
        sequences[end] = (first_reason, second_reason)

    # The same shared policy text reaches all four hosts, verbatim.
    assert len({first for first, _ in sequences.values()}) == 1
    assert len({second for _, second in sequences.values()}) == 1

    balance_decisions = [
        decision.balance
        for decision in captured
        if decision.balance is not None
    ]
    assert len(balance_decisions) == 12
    assert [item.decision for item in balance_decisions] == [
        BalanceDecisionKind.BLOCK_FIRST,
        BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION,
        BalanceDecisionKind.ALLOW_ON_PERSISTENCE,
    ] * 4
    assert [item.persistence_count for item in balance_decisions] == (
        [1, 2, 3] * 4
    )
    assert [item.allow_execution for item in balance_decisions] == (
        [False, False, True] * 4
    )
    assert all(
        item.is_false_positive is None for item in balance_decisions
    )
    assert all(
        decision.balance is None
        or decision.balance.is_false_positive is None
        for decision in captured
    )


# ---------------------------------------------------------------------------
# 2b. Negative and boundary delivery paths, identical on all four routes
# ---------------------------------------------------------------------------


def test_missing_proof_observes_instead_of_blocking_on_every_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _capture_pre_decisions(monkeypatch)
    bridges = _new_bridges()

    for end in ENDS:
        state = bridges[end]
        assert _is_allow(end, _feed_pre(end, state, "call-0"))
        _feed_post(end, state, "call-0")

        start = len(captured)
        output = _feed_pre(end, state, "call-1", with_proof=False)
        assert _is_allow(end, output)
        assert _deny_reason(end, output) is None

        decisions = captured[start:]
        assert len(decisions) == 1
        decision = decisions[0]
        # A structural hit without a runner-owned proof is observed, never
        # turned into a strong denial.
        assert decision.allow_execution is True
        assert decision.payload is None
        assert decision.balance is None
        # No physical model request is hidden behind the observation.
        assert len(state.binding.ledger.raw_usages) == 0


def test_first_and_untriggered_requests_share_the_neutral_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _capture_pre_decisions(monkeypatch)
    bridges = _new_bridges()

    for end in ENDS:
        state = bridges[end]
        start = len(captured)
        first = _feed_pre(end, state, "call-0")
        untriggered = _feed_pre(end, state, "call-open", with_proof=False)

        # The first request and an untriggered later request both render the
        # host's own neutral shape; nothing is appended to the sent prefix.
        assert first == untriggered
        assert _is_allow(end, untriggered)
        assert all(
            decision.allow_execution for decision in captured[start:]
        )


def test_duplicate_receipts_do_not_settle_twice_on_every_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _capture_pre_decisions(monkeypatch)
    bridges = _new_bridges()

    for end in ENDS:
        state = bridges[end]
        assert _is_allow(end, _feed_pre(end, state, "call-0"))
        _feed_post(end, state, "call-0")
        assert _deny_reason(end, _feed_pre(end, state, "call-1")) is not None
        _feed_post(end, state, "call-1")

        session = _session_for(end, state)
        delivery_id = state.denied["call-1"]
        assert session.governor.effective_blocks == frozenset({delivery_id})
        behavior_before = len(state.binding.ledger.behavior_events)

        # The exact same receipt is idempotent: no second settle, no second
        # behavior event, no extra physical request.
        for stage in ("written", "host_applied", "model_visible"):
            assert (
                session.ack(
                    delivery_id,
                    stage=stage,
                    evidence_id=f"{end}:call-1:{stage}",
                )
                is False
            )
        assert session.governor.effective_blocks == frozenset({delivery_id})
        assert len(state.binding.ledger.behavior_events) == behavior_before
        assert len(state.binding.ledger.raw_usages) == 0

        # The audit stream really recorded the denial, and the final summary
        # is finalized exactly once per actor.
        audit = [
            json.loads(line)
            for line in state.binding.audit_path.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]
        assert any(
            record.get("allow_execution") is False
            and record.get("policy_subtype") == "A.1"
            for record in audit
        )
        _, summary = session.finish()
        assert summary is not None
        assert session.finalize_calls == 1
        session.finish()
        assert session.finalize_calls == 1


def test_a_foreign_session_is_rejected_not_merged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridged = {
        end: _new_bridges()[end] for end in ("opencode", "dsh")
    }
    for end, state in bridged.items():
        if end == "opencode":
            payload = _opencode_event(
                "tool/execute.before", "call-x", output=False
            )
        else:
            payload = _dsh_event(
                "tools/pre-execute", "call-x", output=False
            )
        payload["session_id"] = "some-other-session"
        with pytest.raises(ValueError):
            _dispatch(end, state, payload)
        # A rejected cross-session request leaves no call or delivery behind.
        assert not state.denied


# ---------------------------------------------------------------------------
# 3. Legal agent-kind independence and registry/bridge capability equality
# ---------------------------------------------------------------------------


class _HarnessView:
    """The only attribute ``dedicated_tools`` reads is the harness label."""

    def __init__(self, harness: str) -> None:
        self.harness = harness


def _capability_values(capabilities: object) -> frozenset[str]:
    return frozenset(item.value for item in capabilities)


def test_agent_kind_tool_tables_are_independent_and_profiles_match() -> None:
    claude_tools = dedicated_tools(_HarnessView("Claude Code"))
    codex_tools = dedicated_tools(_HarnessView("Codex"))
    opencode_tools = dedicated_tools(_HarnessView("OpenCode"))
    dsh_tools = dedicated_tools(_HarnessView("DeepSeek Harness"))

    # P0-1: the two harnesses are independent by design, not accidentally
    # broken.  Claude has dedicated read tools; Codex reads only through the
    # shell and writes through apply_patch.  Each table is internally valid.
    assert "read" in claude_tools["read"]
    assert "apply_patch" not in claude_tools["write"]
    assert codex_tools["read"] == frozenset()
    assert codex_tools["search"] == frozenset()
    assert codex_tools["write"] == frozenset({"apply_patch"})
    assert "read" not in codex_tools["read"]

    # OpenCode and DSH keep their own native read tables as well.
    assert "read" in opencode_tools["read"]
    assert "read" in dsh_tools["read"]
    for harness in (
        "Claude Code",
        "Codex",
        "OpenCode",
        "DeepSeek Harness",
    ):
        assert dedicated_tools(_HarnessView(harness))

    registry = AgentAdapterRegistry()
    claude_profile = registry.profile_for(
        AgentAdapterKey(AgentKind.CLAUDE_CODE, AdapterVariant.MODERN)
    )
    codex_profile = registry.profile_for(
        AgentAdapterKey(AgentKind.CODEX, AdapterVariant.DEFAULT)
    )
    opencode_profile = registry.profile_for(
        AgentAdapterKey(AgentKind.OPENCODE, AdapterVariant.DEFAULT)
    )
    dsh_profile = registry.profile_for(
        AgentAdapterKey(AgentKind.DSH, AdapterVariant.DEFAULT)
    )

    # The native-only Claude hook declares two capabilities; the supervised
    # MCP route adds in_flight_cancel, which is exactly the MODERN profile.
    assert frozenset(CLAUDE_NATIVE_CAPABILITIES) == frozenset(
        {"pre_tool_deny", "prompt_context"}
    )
    assert ClaudeOnlineHookBridge()._host_capabilities == frozenset(
        CLAUDE_NATIVE_CAPABILITIES
    )
    assert (
        ClaudeOnlineHookBridge(is_supervised_mcp=True)._host_capabilities
        == _capability_values(claude_profile.capabilities)
    )

    assert (
        frozenset(CODEX_NATIVE_CAPABILITIES)
        == _capability_values(codex_profile.capabilities)
    )
    assert (
        frozenset(OPENCODE_NATIVE_CAPABILITIES)
        == _capability_values(opencode_profile.capabilities)
    )
    assert (
        frozenset(DSH_NATIVE_CAPABILITIES)
        == _capability_values(dsh_profile.capabilities)
    )

    assert CodexOnlineHookBridge()._host_capabilities == frozenset(
        CODEX_NATIVE_CAPABILITIES
    )
    assert OpenCodeOnlineBridge()._host_capabilities == frozenset(
        OPENCODE_NATIVE_CAPABILITIES
    )
    assert DshOnlineBridge()._host_capabilities == frozenset(
        DSH_NATIVE_CAPABILITIES
    )


# ---------------------------------------------------------------------------
# 4. TypeScript plugin contracts: OpenCode is behavioural, DSH stays pinned
# ---------------------------------------------------------------------------

_OPENCODE_BEHAVIOUR_SCRIPT = r'''
import assert from "node:assert/strict";

const mod = await import(process.env.OPENCODE_PLUGIN_URL);
const plugin = mod.default;
assert.equal(plugin.id, "rq4", "the default export carries the plugin id");
assert.equal(typeof plugin.setup, "function", "the default export has setup");
assert.equal(typeof mod.install, "function", "install is a named export");

const handlers = new Map();
const mk = (domain) => ({
  hook: async (name, handler) => {
    handlers.set(domain + "." + name, handler);
    return { dispose: async () => {} };
  },
});
const ctx = { tool: mk("tool"), permission: mk("permission"), session: mk("session") };
const client = {
  request: async (frame) => ({
    v: 2,
    epoch: 1,
    request_id: "r",
    ok: true,
    result: frame.event.event === "permission/evaluate"
      ? { decision: "deny", message: "stop" }
      : {},
    delivery_ids: [],
  }),
  close: async () => {},
};
const cleanup = await mod.install(ctx, client);
assert.equal(typeof cleanup, "function");
assert.deepEqual([...handlers.keys()], [
  "tool.execute.before",
  "tool.execute.after",
  "permission.evaluate",
  "session.prompt",
  "session.context",
  "session.event",
]);

const event = {
  sessionID: "s",
  effect: "allow",
  action: "read",
  resources: {},
  source: { type: "tool", messageID: "m", id: "c" },
};
const ret = await handlers.get("permission.evaluate")(event);
assert.equal(ret, undefined, "a hook callback returns void");
assert.equal(event.effect, "deny", "the deny is written in place");
assert.equal(event.message, "stop");
await cleanup();
console.log("OPENCODE_WIRE_OK");
'''


def _assert_opencode_plugin_behaviour() -> None:
    assert BUN is not None, (
        "the Bun runtime is required for the OpenCode plugin contract"
    )
    assert OPENCODE_PLUGIN.is_file(), f"missing plugin: {OPENCODE_PLUGIN}"
    env = os.environ.copy()
    env["OPENCODE_PLUGIN_URL"] = OPENCODE_PLUGIN.as_uri()
    completed = subprocess.run(
        [BUN, "-e", _OPENCODE_BEHAVIOUR_SCRIPT],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert completed.returncode == 0, (
        "the OpenCode plugin behaviour contract failed\n"
        f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
    )
    assert "OPENCODE_WIRE_OK" in completed.stdout


_DSH_BEHAVIOUR_SCRIPT = r'''
import assert from "node:assert/strict";

const mod = await import(process.env.DSH_PLUGIN_URL);
assert.equal(typeof mod.install, "function", "install is exported");
assert.deepEqual([...mod.DSH_PLUGIN_EVENTS], [
  "tools/pre-execute",
  "tools/post-execute",
  "tools/result",
  "agent/pre-step",
  "llm/stream",
  "session/event",
]);

const handlers = new Map();
const host = {
  on(name, handler) {
    handlers.set(name, handler);
    return { dispose() {} };
  },
};
const frames = [];
const client = {
  async request(frame, deadlineMs) {
    frames.push({ frame, deadlineMs });
    return {
      v: 2,
      epoch: 1,
      request_id: "r",
      ok: true,
      result: { decision: "deny", reason: "A.1 duplicate read" },
      delivery_ids: [],
    };
  },
  async close() {},
};
mod.install(host, client);

const exec = Object.freeze({
  sessionID: "dsh-cross",
  runID: "dsh-cross-run",
  callId: "call-1",
  rootCallId: "root-1",
  name: "read",
  arguments: Object.freeze({ path: "D:/repo/a.py" }),
  agent: Object.freeze({ id: "dsh-agent" }),
  signal: new AbortController().signal,
  token: "process-local-secret",
});
let nextCalls = 0;
const decision = await handlers.get("tools/pre-execute")(
  exec,
  async () => {
    nextCalls += 1;
    return { kind: "allow" };
  },
);
assert.deepEqual(decision, { kind: "deny", reason: "A.1 duplicate read" });
assert.equal(nextCalls, 1, "downstream is delegated exactly once");
assert.equal(frames.length, 1);
const frame = frames[0].frame;
assert.deepEqual(frame.scope, {
  host: "dsh",
  run: "dsh-cross-run",
  session: "dsh-cross",
  actor: "dsh-agent",
  generation: 0,
});
assert.equal(frame.event.kind, "tool");
assert.equal(frame.event.name, "tools/pre-execute");
assert.equal(frame.event.call_id, "call-1");
assert.equal(frame.event.root_call_id, "root-1");
assert.equal(frame.event.tool_name, "read");
assert.deepEqual(frame.event.tool_input, { path: "D:/repo/a.py" });
assert.equal("signal" in frame.event, false);
assert.equal("token" in frame.event, false);
assert.equal(JSON.stringify(frame).includes("process-local-secret"), false);

for (const retired of [
  "agent/turn-end",
  "session/end",
  "tools/in-flight",
  "tools/execute",
]) {
  assert.equal(handlers.has(retired), false, retired + " is not registered");
}

const terminal = handlers.get("tools/result");
const terminalRet = terminal(
  Object.freeze({
    sessionID: "dsh-cross",
    runID: "dsh-cross-run",
    callId: "call-2",
    agent: Object.freeze({ id: "dsh-agent" }),
    name: "read",
  }),
  Object.freeze({ isError: true, error: Object.freeze({ message: "boom" }) }),
);
assert.equal(terminalRet, undefined, "terminal returns undefined");
await new Promise((resolve) => setTimeout(resolve, 10));
assert.equal(frames.length, 2);
assert.equal(frames[1].frame.event.name, "tools/result");
assert.equal(frames[1].frame.event.isError, true);
console.log("DSH_WIRE_OK");
'''


def _assert_dsh_plugin_behaviour() -> None:
    assert BUN is not None, (
        "the Bun runtime is required for the DSH plugin contract"
    )
    assert DSH_PLUGIN.is_file(), f"missing plugin: {DSH_PLUGIN}"
    env = os.environ.copy()
    env["DSH_PLUGIN_URL"] = DSH_PLUGIN.as_uri()
    completed = subprocess.run(
        [BUN, "-e", _DSH_BEHAVIOUR_SCRIPT],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert completed.returncode == 0, (
        "the DSH plugin behaviour contract failed\n"
        f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
    )
    assert "DSH_WIRE_OK" in completed.stdout


def test_typescript_plugin_wire_contracts_are_pinned() -> None:
    _assert_opencode_plugin_behaviour()
    _assert_dsh_plugin_behaviour()

    dsh = DSH_PLUGIN.read_text(encoding="utf-8")

    # Behaviour above is the contract; these pins only keep the retired
    # designs from silently returning.
    for name in DSH_PLUGIN_EVENTS:
        assert name in dsh
    assert "RQ4_PYTHON_BIN" in dsh
    assert "src.harness.dsh_bridge" in dsh
    assert "updatedInput" not in dsh
    assert "AbortController" not in dsh
    assert "abortLiveCall" not in dsh
    assert "tools/in-flight" not in dsh
    assert "node:child_process" not in dsh


# ---------------------------------------------------------------------------
# 5. The production Runner: one observed-version gate, four native routes
# ---------------------------------------------------------------------------

# The launcher-observed executable versions (evidence only, never a live
# probe).  Claude's binding host is the confirmed ``claude_code`` alias, so its
# evidence is keyed by the canonical ``claude`` name.
OBSERVED_VERSIONS = {
    "claude": "2.1.335.0",
    "codex": "0.160.0",
    "opencode": "2.1.2",
    "dsh": "0.2.3-alpha.3",
}
OBSERVED_BINARY_DIGESTS = dict(EXPERIMENT_LOCKED_BINARY_SHA256)

# Capabilities each adapter actually implements on its default runtime path.
# DSH keeps its in-flight cancel switch off, so the proven set is narrower than
# the theoretical host set; the Runner must not silently widen or narrow it.
_RUNNER_CAPABILITIES = frozenset({"pre_tool_deny", "prompt_context"})


def _session_key(binding: Binding) -> SessionKey:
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


def _runner_binding(tmp_path: Path, end: str) -> Binding:
    """One isolated binding whose capability set fits the real adapter."""

    spec = _SPECS[end]
    provider = _CountingProvider()
    verifier = _CountingVerifier()
    return Binding(
        scope=(
            spec["host"],
            spec["run"],
            spec["session"],
            spec["actor"],
            0,
        ),
        version=spec["version"],
        arm=AblationArm.FULL,
        revision=POLICY_REVISION,
        ledger=TrajectoryLedger(
            task_id="cross-contract",
            harness=spec["host"],
            model_id="main",
        ),
        audit_path=tmp_path / f"{end}-audit.jsonl",
        semantic=_semantic_runtime(provider, verifier),
        capabilities=_RUNNER_CAPABILITIES,
        path_platform="windows",
    )


def _runner_envelope(
    end: str, payload: dict, *, facts: dict | None = None
) -> dict:
    """The exact native envelope the existing bridges already consume."""

    if end == "claude":
        event = {
            "kind": "hook",
            "payload": payload,
            "session_id": _SPECS[end]["session"],
        }
        if facts is not None:
            event["trusted_facts"] = facts
    elif end == "codex":
        event = {"payload": payload}
        if facts is not None:
            event["facts"] = facts
    elif end == "opencode":
        event = dict(payload)
        if facts is not None:
            event["facts"] = facts
    else:
        event = dict(payload)
        if facts is not None:
            event["proof_facts"] = facts
    # The runner transport frames one event id/digest around the native body;
    # the adapters ignore these keys, so the native shape is unchanged.
    digest = hashlib.sha256(
        json.dumps(
            event,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    ).hexdigest()
    event["event_id"] = f"runner:{digest[:24]}"
    event["digest"] = digest
    return event


def _runner_submit(run, end: str, payload: dict, *, facts: dict | None = None):
    from src.harness.native_session import submit

    return submit(
        run.root,
        _SPECS[end]["host"],
        _runner_envelope(end, payload, facts=facts),
        timeout_ms=4000,
    )


def _runner_feed_pre(
    run, end: str, state: _EndState, call_id: str
) -> dict:
    facts = (
        _pre_facts(state, "call-0") if call_id != "call-0" else None
    )
    if end == "opencode":
        # The observation hook computes the proposal; the permission hook only
        # answers from it, exactly as the real host does.
        _runner_submit(run, end, _pre_payload(end, call_id), facts=facts)
        receipt = _runner_submit(
            run,
            end,
            _opencode_event(
                "permission/evaluate", call_id, output=False
            ),
        )
        return dict(receipt.body)
    receipt = _runner_submit(run, end, _pre_payload(end, call_id), facts=facts)
    if end == "claude":
        return dict(receipt.body["output"])
    return dict(receipt.body)


def _runner_feed_post(run, end: str, state: _EndState, call_id: str) -> dict:
    receipt = _runner_submit(
        run,
        end,
        _success_payload(end, call_id),
        facts=_result_facts(state, call_id),
    )
    if end == "claude":
        return dict(receipt.body["output"])
    return dict(receipt.body)


def test_runner_serves_four_native_hosts_to_one_completion(tmp_path) -> None:
    """The one production entry runs every host through one completion fate.

    This is the small representative path: the observed launcher evidence is
    validated once, then the real local transport feeds each host's own native
    payload through ``handle_bound`` on the Runner-owned session.  All four
    reach the shared A.1 duplicate read and the same completed trajectory fact;
    no second engine, server or ``NativeSession`` is opened.
    """

    from src.harness.native_session import stop_run
    from src.harness.rq4_native_runner import serve_rq4_run

    bindings: dict[SessionKey, Binding] = {}
    states: dict[str, _EndState] = {}
    for end in ENDS:
        binding = _runner_binding(tmp_path, end)
        bindings[_session_key(binding)] = binding
        states[end] = _EndState(
            end=end,
            bridge=None,
            binding=binding,
            provider=_CountingProvider(),
            verifier=_CountingVerifier(),
            session=binding.scope[2],
            tool_name=_SPECS[end]["tool"],
            tool_args=dict(_SPECS[end]["arguments"]),
        )

    run = serve_rq4_run(
        tmp_path,
        bindings,
        observed_versions=OBSERVED_VERSIONS,
        observed_binary_digests=OBSERVED_BINARY_DIGESTS,
        owner="cross-owner",
    )
    try:
        # Every host is already using the very session the Runner registered.
        for key in bindings:
            assert run.sessions[key].scope == key.fields[:5]
            assert run.sessions[key].version == key.version

        for end in ENDS:
            state = states[end]
            assert _is_allow(end, _runner_feed_pre(run, end, state, "call-0"))
            _runner_feed_post(run, end, state, "call-0")

            output = _runner_feed_pre(run, end, state, "call-1")
            reason = _deny_reason(end, output)
            assert reason is not None and "not executed this time" in reason
            assert "A.1" not in reason

        result, _summary = run.finish()
        assert result.graph is not None

        facts = set()
        for key, binding in bindings.items():
            session = run.sessions[key]
            assert run.finish_calls[key] == 1
            summary = run.trajectory_summaries[id(session.ledger)]
            assert summary is not None
            assert summary.harness == binding.scope[0]
            facts.add((summary.task_id, summary.completed))
        # The identical completion fact reaches the Runner from all four hosts.
        assert facts == {("cross-contract", True)}
    finally:
        stop_run(tmp_path)


def test_runner_rejects_wrong_observed_version_before_listening(
    tmp_path,
) -> None:
    from src.harness.native_session import (
        InstrumentationFailed,
        run_for,
        submit,
    )
    from src.harness.rq4_native_runner import serve_rq4_run

    binding = _runner_binding(tmp_path, "claude")
    key = _session_key(binding)

    wrong = dict(OBSERVED_VERSIONS)
    wrong["claude"] = "2.1.9999.0"
    with pytest.raises(ValueError, match="observed_version"):
        serve_rq4_run(tmp_path, {key: binding}, observed_versions=wrong)

    # No listener was opened, so the run is not registered and cannot accept
    # even a well-formed frame.
    assert run_for(tmp_path) is None
    with pytest.raises(InstrumentationFailed):
        submit(
            tmp_path,
            binding.scope[0],
            {"event_id": "e1", "payload": {}},
            timeout_ms=200,
        )


def test_runner_rejects_missing_and_conflicting_observed_evidence(
    tmp_path,
) -> None:
    from src.harness.native_session import run_for
    from src.harness.rq4_native_runner import serve_rq4_run

    binding = _runner_binding(tmp_path, "codex")
    key = _session_key(binding)

    with pytest.raises(ValueError, match="observed_versions"):
        serve_rq4_run(tmp_path, {key: binding}, observed_versions=None)
    assert run_for(tmp_path) is None

    missing = {name: value for name, value in OBSERVED_VERSIONS.items() if name != "codex"}
    with pytest.raises(ValueError, match="observed_version_missing"):
        serve_rq4_run(tmp_path, {key: binding}, observed_versions=missing)
    assert run_for(tmp_path) is None

    conflict = dict(OBSERVED_VERSIONS)
    conflict["codex"] = "0.171.0"  # locked compat build, not this binding's version
    with pytest.raises(ValueError, match="observed_version_conflict"):
        serve_rq4_run(
            tmp_path,
            {key: binding},
            observed_versions=conflict,
            allow_compat_versions=True,
        )
    assert run_for(tmp_path) is None

    # A known host with an unlocked version cannot be accepted as evidence.
    unsupported = dict(OBSERVED_VERSIONS)
    unsupported["codex"] = "0.999.0"
    with pytest.raises(ValueError, match="observed_version_unsupported"):
        serve_rq4_run(tmp_path, {key: binding}, observed_versions=unsupported)
    assert run_for(tmp_path) is None


def test_runner_rejects_key_binding_identity_drift_before_listening(
    tmp_path,
) -> None:
    from src.harness.native_session import run_for
    from src.harness.rq4_native_runner import serve_rq4_run

    binding = _runner_binding(tmp_path, "dsh")
    drifted = SessionKey(
        host=binding.scope[0],
        run_id=binding.scope[1],
        session_id=binding.scope[2],
        actor="some-other-actor",
        generation=binding.scope[4],
        arm=binding.arm.value,
        revision=binding.revision,
        version=binding.version,
    )
    with pytest.raises(ValueError, match="session_key_mismatch"):
        serve_rq4_run(
            tmp_path,
            {drifted: binding},
            observed_versions=OBSERVED_VERSIONS,
            observed_binary_digests=OBSERVED_BINARY_DIGESTS,
        )
    assert run_for(tmp_path) is None


def _runner_binding_with_host(
    tmp_path: Path, end: str, host: str, **scope_changes: object
) -> Binding:
    """The same real binding, registered under one explicit host spelling."""

    binding = _runner_binding(tmp_path, end)
    _, run, session, actor, generation = binding.scope
    scope = (
        host,
        run,
        session,
        actor,
        generation,
    )
    for field_name, value in scope_changes.items():
        index = {
            "run": 1,
            "session": 2,
            "actor": 3,
            "generation": 4,
        }[field_name]
        scope = (*scope[:index], value, *scope[index + 1 :])
    return replace(binding, scope=scope)


def test_runner_routes_claude_alias_and_canonical_host_both_ways(
    tmp_path,
) -> None:
    """A canonical Claude binding accepts the proven ``claude_code`` submit host.

    ``src/harness/hooks/cli.py`` submits with ``claude_code`` by default while
    the reviewed binding may state the canonical ``claude`` name.  The real
    NativeRun must route both spellings through the shared canonical identity,
    never rewrite the Binding host, and still refuse an unrelated host.
    """

    from src.harness.native_session import (
        InstrumentationFailed,
        stop_run,
        submit,
    )
    from src.harness.rq4_native_runner import serve_rq4_run

    scenarios = (
        # (registered binding host, host the native hook submits)
        ("claude", "claude_code"),
        ("claude_code", "claude"),
    )
    for index, (binding_host, submit_host) in enumerate(scenarios):
        root = tmp_path / f"route-{index}"
        binding = _runner_binding_with_host(
            tmp_path, "claude", binding_host
        )
        key = _session_key(binding)
        run = serve_rq4_run(
            root,
            {key: binding},
            observed_versions=OBSERVED_VERSIONS,
            observed_binary_digests=OBSERVED_BINARY_DIGESTS,
            owner="route-owner",
        )
        try:
            # The binding keeps the spelling the caller registered; routing
            # only compares canonical identities.
            assert run.sessions[key].binding.scope[0] == binding_host
            receipt = submit(
                root,
                submit_host,
                _runner_envelope(
                    "claude", _pre_payload("claude", "call-0")
                ),
                timeout_ms=4000,
            )
            assert _is_allow("claude", dict(receipt.body["output"]))

            # A known but unrelated host is still unknown to this run.
            with pytest.raises(InstrumentationFailed) as wrong:
                submit(
                    root,
                    "codex",
                    _runner_envelope(
                        "claude", _pre_payload("claude", "call-1")
                    ),
                    timeout_ms=4000,
                )
            assert wrong.value.reason == "unknown_host"

            # So is a completely unrecognised host; no spelling is guessed.
            with pytest.raises(InstrumentationFailed) as unknown:
                submit(
                    root,
                    "not-a-harness",
                    _runner_envelope(
                        "claude", _pre_payload("claude", "call-2")
                    ),
                    timeout_ms=4000,
                )
            assert unknown.value.reason == "unknown_host"
        finally:
            stop_run(root)


def test_runner_rejects_duplicate_canonical_scope_across_alias(
    tmp_path,
) -> None:
    """The same full scope may not be registered once per host spelling."""

    from src.harness.native_session import run_for
    from src.harness.rq4_native_runner import serve_rq4_run

    canonical = _runner_binding_with_host(
        tmp_path, "claude", "claude"
    )
    aliased = _runner_binding_with_host(
        tmp_path, "claude", "claude_code"
    )
    with pytest.raises(ValueError, match="duplicate_session_scope"):
        serve_rq4_run(
            tmp_path,
            {
                _session_key(canonical): canonical,
                _session_key(aliased): aliased,
            },
            observed_versions=OBSERVED_VERSIONS,
            observed_binary_digests=OBSERVED_BINARY_DIGESTS,
        )
    # The refusal happens before the listener or any native session exists.
    assert run_for(tmp_path) is None


def test_runner_keeps_two_canonical_claude_actors_distinct(
    tmp_path,
) -> None:
    """Aliasing merges spellings, not actors: two actors still route apart."""

    from src.harness.native_session import (
        InstrumentationFailed,
        stop_run,
        submit,
    )
    from src.harness.rq4_native_runner import serve_rq4_run

    first = _runner_binding_with_host(
        tmp_path, "claude", "claude", actor="actor-1"
    )
    second = _runner_binding_with_host(
        tmp_path, "claude", "claude_code", actor="actor-2"
    )
    bindings = {
        _session_key(first): first,
        _session_key(second): second,
    }
    run = serve_rq4_run(
        tmp_path,
        bindings,
        observed_versions=OBSERVED_VERSIONS,
        observed_binary_digests=OBSERVED_BINARY_DIGESTS,
        owner="actor-owner",
    )
    try:
        # Two canonical Claude candidates: an actor-less frame is ambiguous.
        with pytest.raises(InstrumentationFailed) as ambiguous:
            submit(
                tmp_path,
                "claude",
                _runner_envelope(
                    "claude", _pre_payload("claude", "call-0")
                ),
                timeout_ms=4000,
            )
        assert ambiguous.value.reason == "unknown_host"

        envelope = _runner_envelope(
            "claude", _pre_payload("claude", "call-0")
        )
        envelope["actor"] = "actor-2"
        receipt = submit(tmp_path, "claude_code", envelope, timeout_ms=4000)
        assert _is_allow("claude", dict(receipt.body["output"]))

        envelope = _runner_envelope(
            "claude", _pre_payload("claude", "call-0")
        )
        envelope["actor"] = "actor-1"
        receipt = submit(tmp_path, "claude_code", envelope, timeout_ms=4000)
        assert _is_allow("claude", dict(receipt.body["output"]))

        # An actor that exists under neither spelling stays unknown.
        envelope = _runner_envelope(
            "claude", _pre_payload("claude", "call-1")
        )
        envelope["actor"] = "actor-9"
        with pytest.raises(InstrumentationFailed) as unknown_actor:
            submit(tmp_path, "claude", envelope, timeout_ms=4000)
        assert unknown_actor.value.reason == "unknown_host"

        # Both bindings were served by the one canonical adapter route.
        assert run.sessions[_session_key(first)].scope[3] == "actor-1"
        assert run.sessions[_session_key(second)].scope[3] == "actor-2"
    finally:
        stop_run(tmp_path)
