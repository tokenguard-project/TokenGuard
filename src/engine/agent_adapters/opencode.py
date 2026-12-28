"""Pure-native online boundary for the OpenCode V2.1.2 plugin protocol.

OpenCode V2.1.2 names its native plugin events with a slash separator
(``tool/execute.before``).  The V1 dot-separated names are a different,
retired protocol: accepting them would silently mix two wire contracts, so
this adapter rejects every V1 name with a coded contract error instead of
translating it.

The C40 plugin mutates the host's own domain objects in place.  It forwards
one fixed projection per callback, so this adapter consumes exactly that
projection and never substitutes one host key for another:

* ``tool/execute.before`` -- the call identity (``session_id``,
  ``message_id``, ``call_id``) plus the real tool and input.  This is the one
  observation point that can run a prediction.
* ``permission/evaluate`` -- only a lookup of an already computed proposal
  whose tool source matches.  The adapter answers ``deny`` only when that
  proposal is a denial and the host's own effect is still ``allow``.
* ``tool/execute.after`` -- a terminal outcome.  A real completion is C6
  counter-evidence even after a proposed denial; an error that follows a
  delivered denial is only a receipt, and an unknown outcome stays unknown.
* ``session/context`` -- at most one pending guidance lease.  Nothing is
  marked written until the host later proves it flushed the injection.
* ``session/prompt`` -- a new human turn.  It is held until the host confirms
  the new round; only then is the previous turn ended and the user input
  admitted.

The plugin channel exposes two host capabilities and no more:

* ``pre_tool_deny`` -- ``permission/evaluate`` may answer ``deny``;
* ``prompt_context`` -- ``session/context`` may carry one injection.

There is no in-flight cancel channel, so ``OPENCODE_NATIVE_CAPABILITIES``
never contains ``in_flight_cancel`` and a policy that asks for it degrades to
a reminder, exactly like the other pure-native routes.

Correlation is by ``session_id`` + ``message_id`` + ``call_id``.  The adapter
never fabricates ``opencode-call-<seq>`` identities: a missing identity is
reported as unobservable and produces no prediction, no result and no state.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.engine.agent_adapters.contracts import AgentAdapterContractError
from src.engine.agent_adapters.native_session import Binding, NativeSession
from src.engine.balance.followup import EDIT_TOOL_ALIASES
from src.engine.detection.redundancy.online_governor import (
    GovernanceDecision,
    OnlineGovernor,
)
from src.engine.detection.redundancy.online_policy import (
    InterventionAction,
    OnlinePolicyConfig,
    parse_arm,
)
from src.engine.detection.redundancy.online_runtime import build_governor
from src.engine.modeling.graph.direct_agent import (
    DirectGraphContext,
    DirectGraphDialect,
)
from src.engine.modeling.metrics.rq4_accounting import (
    TrajectoryLedger,
    TrajectorySummary,
)
from src.engine.modeling.observation.actions import adapt_call
from src.engine.modeling.observation.records import PendingCall, ReplayEvent

if TYPE_CHECKING:
    from src.harness.receipt_store import Receipt

__all__ = [
    "OPENCODE_NATIVE_CAPABILITIES",
    "OPENCODE_V1_FORBIDDEN_EVENTS",
    "OPENCODE_V2_EVENTS",
    "OpenCodeOnlineBridge",
    "OpenCodeV2Event",
    "parse_opencode_v2_event",
    "to_pending_call_and_event",
    "to_post_result_event",
]

# The complete V2.1.2 native plugin event set, slash-separated.
OPENCODE_V2_EVENTS = frozenset(
    {
        "permission/evaluate",
        "tool/execute.before",
        "tool/execute.after",
        "session/context",
        "session/prompt",
        "session/end",
    }
)

# The retired V1 protocol names.  Any dotted name is also rejected by shape,
# so an unlisted V1 event cannot slip through.
OPENCODE_V1_FORBIDDEN_EVENTS = frozenset(
    {
        "permission.evaluate",
        "tool.execute.before",
        "tool.execute.after",
        "session.context",
        "session.prompt",
        "session.end",
    }
)

OPENCODE_NATIVE_CAPABILITIES = frozenset({"pre_tool_deny", "prompt_context"})

_V1_UNSUPPORTED_CODE = "OPENCODE_V1_UNSUPPORTED"
_UNKNOWN_EVENT_CODE = "OPENCODE_UNKNOWN_EVENT"

_DELIVERY_ACTIONS = frozenset(
    {
        InterventionAction.REMIND_POST,
        InterventionAction.GUIDE_POST,
    }
)
_PLATFORMS = frozenset({"windows", "posix"})
_SUCCESS_OUTCOMES = frozenset({"completed", "success", "succeeded", "ok"})
_FAILURE_OUTCOMES = frozenset({"error", "failed", "failure"})
# The host effects this adapter may turn into a denial.  ``ask`` and ``deny``
# keep the host's native semantics untouched.
_INTERVENABLE_EFFECTS = frozenset({"allow"})


# A live OpenCode plugin event has no recorded trace, so the shared call
# adaptation is told which recorded dialect it is looking at.  The dialect
# selects OpenCode's tool semantics; the path platform decides whether a path
# key is case-folded the same way the balance loop does it.
_LIVE_TRACE_CONTEXT: Mapping[str, Any] = {
    "source": "github",
    "channel": "opencode-native-plugin",
    "dialect": "entire-opencode",
    "path_platform": "windows" if os.name == "nt" else "posix",
    "cwd": None,
}


def _reject_project_tool() -> Any:
    raise NotImplementedError("live graphs adapt calls directly")


def _graph_context(path_platform: str) -> DirectGraphContext:
    """A context whose recorded dialect matches the proven host platform."""

    trace_context = dict(_LIVE_TRACE_CONTEXT)
    trace_context["path_platform"] = path_platform
    return DirectGraphContext(
        # The empty prefix keeps ``tool-execution:<session>:<call>`` identical
        # to the id the detector projects for a live pending call.
        dialect=DirectGraphDialect(
            node_prefix="",
            source_ref_type="opencode_hook",
            tool_call_ref_type="opencode_tool_use",
            edge_prefix="RQ4",
        ),
        project_tool=lambda *args, **kwargs: _reject_project_tool(),
        scoped_action_key=lambda session_id, run_id, agent_id, call_id: (
            f"{session_id}:{call_id}"
        ),
        adapt_call=lambda call, request_event: adapt_call(
            call,
            trace_context,
            cwd=request_event.cwd if request_event is not None else None,
        ),
    )


_DIRECT_GRAPH_CONTEXT = _graph_context(
    "windows" if os.name == "nt" else "posix"
)


def _mapping(value: object) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _optional_mapping(value: object) -> Mapping[str, Any] | None:
    return value if isinstance(value, Mapping) else None


def _non_blank(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value
    return None


def _text_tuple(value: object) -> tuple[str, ...] | None:
    if isinstance(value, str):
        text = value.strip()
        return (text,) if text else None
    if isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        items = tuple(
            item.strip()
            for item in value
            if isinstance(item, str) and item.strip()
        )
        return items or None
    return None


@dataclass(frozen=True)
class OpenCodeV2Event:
    """One OpenCode V2.1.2 plugin payload, reduced to the fields we drive.

    The identity fields are the C40 projection, never a re-derived sequence.
    ``status`` is the host ``outcome`` (``completed`` / ``error`` /
    ``unknown``); ``effect`` is the permission object's own effect and stays
    exactly as the host reported it.
    """

    event_name: str
    session_id: str
    turn_id: str
    call_id: str | None
    tool_name: str
    tool_input: dict[str, Any]
    tool_output: Any
    cwd: str | None
    is_error: bool
    message_id: str | None = None
    agent: str | None = None
    source: Mapping[str, Any] | None = None
    effect: str | None = None
    status: str | None = None
    prompt: Mapping[str, Any] | None = None
    prompt_text: str | None = None
    delivery: Mapping[str, Any] | None = None
    error_message: str | None = None
    result: Any = None
    tail_closed: bool | None = None
    loss_reason: str | None = None
    mutated_paths: tuple[str, ...] | None = None
    actor: str | None = None
    agent_conflict: bool = False
    assistant_messages: tuple[tuple[str, str], ...] = ()
    host_session_id: str | None = None


def _event_name(data: Mapping[str, Any]) -> str | None:
    for key in ("event", "event_name", "type"):
        name = _non_blank(data.get(key))
        if name is not None:
            return name
    return None


def _error_message(data: Mapping[str, Any]) -> str | None:
    error = data.get("error")
    if isinstance(error, Mapping):
        return _non_blank(error.get("message"))
    return _non_blank(error)


def parse_opencode_v2_event(
    data: Mapping[str, Any],
) -> OpenCodeV2Event:
    """Parse one V2 plugin payload, hard-rejecting the retired V1 protocol.

    ``event_name`` is checked before anything else: a dotted V1 name raises
    :class:`AgentAdapterContractError` with ``OPENCODE_V1_UNSUPPORTED``
    immediately, even if the rest of the payload is malformed.  A slash name
    outside the pinned V2 set is an unknown event, never a best-effort parse.
    """

    if not isinstance(data, Mapping):
        raise TypeError("an OpenCode plugin payload must be a mapping")
    event_name = _event_name(data)
    if event_name is None:
        raise ValueError("OpenCode plugin payload has no event name")
    if event_name in OPENCODE_V1_FORBIDDEN_EVENTS or (
        "/" not in event_name and "." in event_name
    ):
        raise AgentAdapterContractError(
            _V1_UNSUPPORTED_CODE,
            f"{event_name!r} is a V1 event name; OpenCode V2.1.2 uses "
            "slash-separated names",
        )
    if event_name not in OPENCODE_V2_EVENTS:
        raise AgentAdapterContractError(
            _UNKNOWN_EVENT_CODE,
            f"{event_name!r} is not an OpenCode V2.1.2 event",
        )

    session_id = _non_blank(data.get("session_id"))
    if session_id is None:
        raise ValueError("OpenCode plugin payload has no session_id")

    message_id = _non_blank(data.get("message_id"))
    call_id = _non_blank(data.get("call_id"))
    status = _non_blank(data.get("outcome")) or _non_blank(
        data.get("status")
    )
    error_message = _error_message(data)
    is_error = data.get("is_error") is True or (
        status is not None and status.strip().casefold() in _FAILURE_OUTCOMES
    )
    prompt = _optional_mapping(data.get("prompt"))
    prompt_text = (
        _non_blank(prompt.get("text")) if prompt is not None else None
    )
    if prompt_text is None:
        prompt_text = _non_blank(data.get("prompt"))
    result = data.get("result")
    if result is None:
        result = data.get("tool_output")
    tool_output = result
    if tool_output is None:
        tool_output = data.get("output")
    tail_closed = data.get("tail_closed")
    if not isinstance(tail_closed, bool):
        tail_closed = None

    raw_ast = data.get("assistant_messages")
    assistant_messages: list[tuple[str, str]] = []
    if isinstance(raw_ast, (list, tuple)):
        for idx, item in enumerate(raw_ast, start=1):
            if not isinstance(item, Mapping):
                continue
            txt = _non_blank(item.get("text"))
            if txt is None:
                continue
            mid = _non_blank(item.get("message_id")) or f"ast-{idx}"
            assistant_messages.append((mid, txt))

    raw_adopted = data.get("adopted_host_identity")
    host_session_id = (
        _non_blank(raw_adopted.get("session_id"))
        if isinstance(raw_adopted, Mapping)
        else None
    )

    return OpenCodeV2Event(
        event_name=event_name,
        session_id=session_id,
        turn_id=(
            _non_blank(data.get("turn_id"))
            or message_id
            or session_id
        ),
        call_id=call_id,
        tool_name=(
            _non_blank(data.get("tool_name"))
            or _non_blank(data.get("tool"))
            or ""
        ),
        tool_input=_mapping(data.get("tool_input")),
        tool_output=tool_output,
        cwd=_non_blank(data.get("cwd")),
        is_error=is_error,
        message_id=message_id,
        agent=_non_blank(data.get("agent")),
        source=_optional_mapping(data.get("source")),
        effect=_non_blank(data.get("effect")),
        status=status,
        prompt=prompt,
        prompt_text=prompt_text,
        delivery=_optional_mapping(data.get("delivery")),
        error_message=error_message,
        result=result,
        tail_closed=tail_closed,
        loss_reason=_non_blank(data.get("loss_reason")),
        mutated_paths=_text_tuple(
            data.get("mutated_paths", data.get("mutatedPaths"))
        ),
        actor=_non_blank(data.get("actor")),
        agent_conflict=bool(data.get("agent_conflict") is True),
        assistant_messages=tuple(assistant_messages),
        host_session_id=host_session_id,
    )


def _arguments_json(arguments: Mapping[str, Any]) -> str:
    return json.dumps(
        dict(arguments), ensure_ascii=False, sort_keys=True, default=str
    )


def _event_id(ev: OpenCodeV2Event, suffix: str) -> str:
    """The stable id of one call fact; never a transport sequence."""

    return (
        f"opencode:{ev.session_id}:{ev.message_id or ''}:"
        f"{ev.call_id or ''}:{suffix}"
    )


def to_pending_call_and_event(
    ev: OpenCodeV2Event, *, seq: int
) -> tuple[PendingCall, ReplayEvent]:
    """Project one pre-tool event as the shared pending-call pair.

    The attempt identity is the host's own ``call_id``.  ``seq`` only orders
    the event inside the live graph; it never becomes part of an identity.
    A missing call id raises instead of inventing ``opencode-call-<seq>``.
    """

    call_id = ev.call_id
    if call_id is None:
        raise ValueError("OpenCode tool event has no call_id")
    arguments_raw = _arguments_json(ev.tool_input)
    source_ref: dict[str, Any] = {"host": "opencode", "call_id": call_id}
    if ev.message_id is not None:
        source_ref["message_id"] = ev.message_id
    if ev.agent is not None:
        source_ref["agent"] = ev.agent
    call = PendingCall(
        trace_id=ev.session_id,
        call_id=call_id,
        original_call_id=None,
        message_index=seq,
        call_index=0,
        tool_name_raw=ev.tool_name,
        arguments_raw=arguments_raw,
        arguments=dict(ev.tool_input),
        argument_status="valid",
        source_ref=source_ref,
    )
    event = ReplayEvent(
        event_id=_event_id(ev, "call"),
        trace_id=ev.session_id,
        order_key=(seq * 2,),
        kind="tool_call",
        call_id=call_id,
        tool_name_raw=ev.tool_name,
        arguments_raw=arguments_raw,
        arguments=dict(ev.tool_input),
        argument_status="valid",
        cwd=ev.cwd,
        source_ref=source_ref,
    )
    return call, event


def _tool_output_text(output: object) -> str:
    if output is None:
        return ""
    if isinstance(output, str):
        return output
    if isinstance(output, Mapping):
        parts = [
            str(output[key])
            for key in ("content", "stdout", "output", "error", "text")
            if isinstance(output.get(key), str)
        ]
        if parts:
            return "\n".join(parts)
    try:
        return json.dumps(
            output, ensure_ascii=False, sort_keys=True, default=str
        )
    except (TypeError, ValueError):
        return str(output)


def _post_status(ev: OpenCodeV2Event) -> str:
    status = (ev.status or "").strip().casefold()
    if status in _SUCCESS_OUTCOMES:
        return "success"
    if status in _FAILURE_OUTCOMES:
        return "error"
    return "unknown"


def to_post_result_event(ev: OpenCodeV2Event, *, seq: int) -> ReplayEvent:
    """Project one ``tool/execute.after`` event as a result event.

    The original cwd, structured result block and host status are preserved.
    An error keeps the host's error message because the C40 projection never
    substitutes a result body for it.
    """

    call_id = ev.call_id
    if call_id is None:
        raise ValueError("OpenCode result event has no call_id")
    status = _post_status(ev)
    content = _tool_output_text(ev.tool_output)
    if status == "error" and not content:
        content = ev.error_message or ""
    source_ref: dict[str, Any] = {
        "host": "opencode",
        "call_id": call_id,
        "outcome": ev.status,
    }
    if ev.message_id is not None:
        source_ref["message_id"] = ev.message_id
    if ev.agent is not None:
        source_ref["agent"] = ev.agent
    if isinstance(ev.result, Mapping):
        source_ref["result"] = dict(ev.result)
    if ev.error_message is not None:
        source_ref["error"] = ev.error_message
    return ReplayEvent(
        event_id=_event_id(ev, "result"),
        trace_id=ev.session_id,
        order_key=(seq * 2 + 1,),
        kind="tool_result",
        call_id=call_id,
        tool_name_raw=ev.tool_name,
        content=content,
        status=status,
        result_status=(
            "complete" if status == "success"
            else "error" if status == "error"
            else "unknown"
        ),
        cwd=ev.cwd,
        source_ref=source_ref,
    )


def _payload_message(decision: GovernanceDecision) -> str | None:
    payload = decision.payload
    if payload is None:
        return None
    message = payload.message.strip()
    return message or None


def _deny_reason(decision: GovernanceDecision) -> str:
    reason = _payload_message(decision)
    if reason is None and decision.balance is not None:
        reason = decision.balance.reason.strip() or None
    return reason or "The online governor denied this call."


def _policy_for_arm(name: str | None) -> OnlinePolicyConfig:
    """Parse one arm through C2; an unknown name is an error, not FULL."""

    if name is not None and not isinstance(name, str):
        raise ValueError("invalid_arm")
    return OnlinePolicyConfig(ablation_arm=parse_arm(name))


@dataclass
class _PendingPrompt:
    """One human prompt held until the host confirms the new round."""

    turn_id: str
    text: str
    event: ReplayEvent


@dataclass
class _SessionRuntime:
    """The live governor for one session plus the next event sequence.

    ``native`` is present only for the C32 bound dispatch; it owns the shared
    trajectory ledger, the audit sink and the terminal summary.  ``failure``
    is set when a required capability was not supplied: the runtime then owns
    no governor and no formal state, so callbacks stay neutral and explicit.
    """

    governor: OnlineGovernor | None
    seq: int = 0
    native: NativeSession | None = None
    binding: Binding | None = None
    failure: str | None = None
    summary: TrajectorySummary | None = None


class OpenCodeOnlineBridge:
    """Drive :class:`OnlineGovernor` from OpenCode V2.1.2 plugin payloads.

    ``handle_event`` is the in-process test surface; ``handle_bound`` is the
    C32 runner dispatch.  Both share one implementation, so the correlation,
    permission lookup and delivery rules cannot diverge between them.
    """

    def __init__(
        self,
        *,
        ablation_arm: str | None = None,
        policy: OnlinePolicyConfig | None = None,
        semantic: Any | None = None,
        ledger: TrajectoryLedger | None = None,
        audit_jsonl_path: str | Path | None = None,
        path_platform: str | None = None,
    ) -> None:
        if policy is None:
            policy = _policy_for_arm(ablation_arm)
        if not isinstance(policy, OnlinePolicyConfig):
            raise ValueError("invalid_policy")
        self._policy = policy
        self._arm = policy.ablation_arm
        self._semantic = semantic
        self._ledger = ledger
        self._audit_path = (
            Path(audit_jsonl_path) if audit_jsonl_path is not None else None
        )
        if path_platform is None:
            path_platform = "windows" if os.name == "nt" else "posix"
        if path_platform not in _PLATFORMS:
            raise ValueError("invalid_platform")
        self._path_platform = path_platform
        self._host_capabilities = OPENCODE_NATIVE_CAPABILITIES
        # Unbound test runtimes are keyed by session id; bound runtimes keep
        # the full C32 scope so two actors of one session never collide.
        self._runtimes: dict[str, _SessionRuntime] = {}
        self._bound_runtimes: dict[
            tuple[str, str, str, str, int], _SessionRuntime
        ] = {}
        self._current_runtime: _SessionRuntime | None = None
        # One prediction per (session, agent, message, call).
        self._pre_decisions: dict[
            tuple[str, str, str, str], GovernanceDecision
        ] = {}
        self._permission_denials: set[tuple[str, str, str, str]] = set()
        self._denied_channels: set[tuple[str, str, str, str]] = set()
        self._seen_results: set[tuple[str, str, str, str]] = set()
        # Public per-session guidance queue (messages) plus the parallel
        # private delivery ids and the already-rented lease set.
        self.pending_context_by_session: dict[str, list[str]] = {}
        self._pending_guidance: dict[
            str, list[tuple[str, str]]
        ] = {}
        self._leased: dict[str, set[str]] = {}
        self._pending_prompts: dict[str, _PendingPrompt] = {}
        self._committed_prompts: dict[str, list[_PendingPrompt]] = {}
        self._seen_assistant_messages: set[tuple[str, str, str]] = set()
        self._active_turns: dict[str, str] = {}
        self._accepted_prompts: set[tuple[str, str]] = set()
        self._receipt_delivery_ids: list[str] = []
        self._summaries: list[TrajectorySummary] = []
        self._facts_context: Mapping[str, Any] | None = None

    # -- public entry points ------------------------------------------------

    def handle_event(self, data: Mapping[str, Any]) -> dict[str, Any]:
        """Parse, govern, and render one V2 plugin event (test surface)."""

        ev = parse_opencode_v2_event(data)
        runtime = self._runtime_for(ev.session_id)
        if runtime.failure is not None:
            return self._failure_result(runtime.failure)
        seq = runtime.seq
        runtime.seq += 1
        self._current_runtime = runtime
        self._facts_context = _optional_mapping(data.get("facts"))
        try:
            return self._dispatch(runtime, ev, seq, data)
        finally:
            self._current_runtime = None
            self._facts_context = None

    def handle_bound(
        self, bound: Binding | NativeSession, data: Mapping[str, Any]
    ) -> Receipt:
        """C32 runner dispatch: one parsed fact in, one C31 receipt out.

        ``bound`` is either a C32 :class:`Binding` (the original bind-only
        path, where this adapter owns the session it opens) or the
        :class:`NativeSession` the approved runner handed to
        ``NativeRun.session_dispatch``.  In the latter case the runner's
        instance is the single source of truth: it is never reopened or
        replaced, and every detection and confirmation runs on it.

        The receipt carries the private delivery ids emitted by this event so
        the C31 cell can bind later independent acknowledgements.
        """

        if not isinstance(bound, (Binding, NativeSession)):
            raise TypeError("bound must be a Binding or a NativeSession")
        ev = parse_opencode_v2_event(data)
        if isinstance(bound, NativeSession):
            binding = self._validate_runner_session(bound, ev, data)
            runtime = self._bound_runtime(bound)
        else:
            binding = bound
            if ev.session_id != binding.scope[2]:
                raise ValueError("session_mismatch")
            runtime = self._bound_runtime(binding)
        seq = runtime.seq
        runtime.seq += 1
        self._current_runtime = runtime
        self._facts_context = _optional_mapping(data.get("facts"))
        self._receipt_delivery_ids = []
        try:
            result = self._dispatch(runtime, ev, seq, data)
            delivery_ids = tuple(
                dict.fromkeys(self._receipt_delivery_ids)
            )
        finally:
            self._current_runtime = None
            self._facts_context = None

        from src.harness.receipt_store import Receipt as _Receipt

        return _Receipt(
            seq=0,
            body=dict(result or {}),
            delivery_ids=delivery_ids,
        )

    def ack(
        self,
        session_id: str,
        delivery_id: str,
        *,
        stage: str,
        evidence_id: str,
    ) -> bool:
        """Record one independent receipt supplied by the approved runner."""

        runtime = self._runtime_for_session(session_id)
        if runtime is None:
            return False
        if runtime.native is not None:
            return runtime.native.ack(
                delivery_id, stage=stage, evidence_id=evidence_id
            )
        if runtime.governor is None:
            return False
        return runtime.governor.ack(
            delivery_id, stage=stage, evidence_id=evidence_id
        )

    def final_summaries(self) -> tuple[TrajectorySummary, ...]:
        """The terminal summaries produced by bound ``session/end`` calls."""

        return tuple(self._summaries)

    def observe_assistant(
        self,
        session_id: str,
        *,
        message_id: str,
        text: str,
        event_id: str | None = None,
    ) -> dict[str, Any]:
        """Observe one runner-verified assistant message exactly once."""

        runtime = self._runtime_for_session(session_id)
        if runtime is None:
            return self._failure_result("unknown_session")
        if runtime.governor is None:
            return self._failure_result(
                runtime.failure or "capability_unavailable"
            )
        if not isinstance(text, str) or not text.strip():
            return {"observed": False}
        turn = self._active_turns.get(session_id) or message_id
        seq = runtime.seq
        runtime.seq += 1
        event = ReplayEvent(
            event_id=event_id
            or f"opencode:{session_id}:{message_id}:reply",
            trace_id=session_id,
            order_key=(seq * 2,),
            kind="message",
            role="assistant",
            origin="agent",
            content=text,
            visible_text=text,
            source_ref={
                "host": "opencode",
                "message_id": message_id,
                "kind": "assistant",
            },
        )
        if runtime.native is not None:
            decisions = runtime.native.boundary(
                turn=turn, kind="reply", event=event
            )
        else:
            decisions = runtime.governor.handle_assistant_reply(
                turn_id=turn, event=event
            )
        for decision in decisions:
            self._lease_candidate(session_id, decision)
        return {"observed": True}

    # -- runtime ------------------------------------------------------------

    def _runtime_for(self, session_id: str) -> _SessionRuntime:
        runtime = self._runtimes.get(session_id)
        if runtime is not None:
            return runtime
        scope = ("opencode", session_id, session_id, "opencode", 0)
        ledger = self._ledger
        if ledger is None:
            ledger = TrajectoryLedger(
                task_id=session_id,
                harness="opencode",
                model_id="unknown",
            )
        audit_path = (
            self._audit_path
            if self._audit_path is not None
            else Path(os.devnull)
        )
        try:
            governor = build_governor(
                scope=scope,
                arm=self._arm,
                context=_graph_context(self._path_platform),
                capabilities=self._host_capabilities,
                semantic=self._semantic,
                ledger=ledger,
                audit_path=audit_path,
            )
        except ValueError as exc:
            reason = (
                str(exc.args[0]) if exc.args else "capability_unavailable"
            )
            runtime = _SessionRuntime(None, failure=reason)
            self._runtimes[session_id] = runtime
            return runtime
        if governor._policy is not self._policy:
            # An explicitly supplied policy keeps its subtype table and
            # revision; build_governor only chose the arm and detector.
            governor._policy = self._policy
            governor._session._policy = self._policy
        runtime = _SessionRuntime(governor)
        self._runtimes[session_id] = runtime
        return runtime

    def _bound_runtime(
        self, bound: Binding | NativeSession
    ) -> _SessionRuntime:
        """Resolve the one runtime for a binding or the runner's session.

        A runner-owned :class:`NativeSession` is never reopened: its own
        ``binding`` is the sole scope source and the adapter only keeps the
        local per-dispatch state around it.  If this scope is already cached
        with another instance the caller is refused instead of silently
        replacing (or cross-scope reusing) the live session.
        """

        if isinstance(bound, NativeSession):
            binding = bound.binding
            key = binding.scope
            runtime = self._bound_runtimes.get(key)
            if runtime is not None:
                if runtime.native is not bound:
                    raise ValueError("session_conflict")
                return runtime
            runtime = _SessionRuntime(
                bound.governor, native=bound, binding=binding
            )
            self._bound_runtimes[key] = runtime
            return runtime

        key = bound.scope
        runtime = self._bound_runtimes.get(key)
        if runtime is not None:
            return runtime

        from src.engine.agent_adapters.native_session import open_session

        context = _graph_context(
            bound.path_platform or self._path_platform
        )
        native = open_session(bound, context)
        runtime = _SessionRuntime(
            native.governor, native=native, binding=bound
        )
        self._bound_runtimes[key] = runtime
        return runtime

    @staticmethod
    def _validate_runner_session(
        session: NativeSession,
        ev: OpenCodeV2Event,
        data: Mapping[str, Any],
    ) -> Binding:
        """Check the runner session against the event's real identity.

        The host, session, agent and generation are read from the session's
        own binding; the event may only agree with them.  This keeps the
        parallel boundary intact when two actors or generations share one
        session id.
        """

        binding = session.binding
        if not isinstance(binding, Binding):
            raise TypeError("session must carry a Binding")
        scope = binding.scope
        if not isinstance(scope, tuple) or len(scope) != 5:
            raise ValueError("invalid_scope")
        host, _run, session_id, agent, generation = scope
        if host != "opencode":
            raise ValueError("host_mismatch")
        if session.session_id != session_id:
            raise ValueError("session_mismatch")
        if ev.session_id != session_id:
            raise ValueError("session_mismatch")
        if ev.agent is not None and ev.agent != agent:
            raise ValueError("agent_mismatch")
        event_generation = data.get("generation")
        if event_generation is not None and (
            isinstance(event_generation, bool)
            or not isinstance(event_generation, int)
            or event_generation != generation
        ):
            raise ValueError("generation_mismatch")
        return binding

    def _runtime_for_session(
        self, session_id: str
    ) -> _SessionRuntime | None:
        """Resolve a runtime by session id without ever opening one.

        The dispatch's own runtime wins.  An unbound in-process runtime is
        next, and finally the unique bound runtime of that session (two
        actors of one session stay ambiguous and are never guessed).
        """

        runtime = self._current_runtime
        if runtime is not None:
            return runtime
        runtime = self._runtimes.get(session_id)
        if runtime is not None:
            return runtime
        matches = [
            item
            for key, item in self._bound_runtimes.items()
            if key[2] == session_id
        ]
        return matches[0] if len(matches) == 1 else None

    @staticmethod
    def _failure_result(reason: str) -> dict[str, Any]:
        return {
            "observed": False,
            "invalid": True,
            "error_code": reason,
        }

    # -- dispatch -----------------------------------------------------------

    def _dispatch(
        self,
        runtime: _SessionRuntime,
        ev: OpenCodeV2Event,
        seq: int,
        data: Mapping[str, Any],
    ) -> dict[str, Any]:
        governor = runtime.governor
        if governor is None:
            return self._failure_result(
                runtime.failure or "capability_unavailable"
            )
        if ev.event_name == "permission/evaluate":
            return self._dispatch_pre(governor, ev, seq)
        if ev.event_name == "tool/execute.before":
            return self._dispatch_pre_observed(governor, ev, seq)
        if ev.event_name == "tool/execute.after":
            return self._dispatch_after(governor, ev, seq)
        if ev.event_name == "session/context":
            return self._dispatch_context(governor, ev)
        if ev.event_name == "session/prompt":
            return self._dispatch_prompt(governor, ev, seq, data)
        if ev.event_name == "session/end":
            self._dispatch_end(governor, ev)
        return {}

    # -- identity and platform ---------------------------------------------

    @staticmethod
    def _tool_identity(
        ev: OpenCodeV2Event,
    ) -> tuple[str, str, str, str] | None:
        if ev.call_id is None:
            return None
        return (
            ev.session_id,
            ev.agent or "",
            ev.message_id or "",
            ev.call_id,
        )

    @staticmethod
    def _permission_identity(
        ev: OpenCodeV2Event,
    ) -> tuple[str, str, str, str] | None:
        """The permission source must name this exact tool call."""

        source = ev.source
        if not isinstance(source, Mapping):
            return None
        if str(source.get("type") or "").strip().casefold() != "tool":
            return None
        message_id = _non_blank(source.get("messageID"))
        call_id = _non_blank(source.get("id"))
        if message_id is None or call_id is None:
            return None
        if ev.message_id is not None and ev.message_id != message_id:
            return None
        if ev.call_id is not None and ev.call_id != call_id:
            return None
        return (ev.session_id, ev.agent or "", message_id, call_id)

    def _platform(self, ev: OpenCodeV2Event) -> str:
        runtime = self._runtime_for_session(ev.session_id)
        if runtime is not None and runtime.binding is not None:
            return runtime.binding.path_platform or self._path_platform
        return self._path_platform

    def _native(self, ev: OpenCodeV2Event) -> NativeSession | None:
        runtime = self._runtime_for_session(ev.session_id)
        return runtime.native if runtime is not None else None

    def _turn_for(self, ev: OpenCodeV2Event) -> str:
        return (
            self._active_turns.get(ev.session_id)
            or ev.turn_id
            or ev.message_id
            or ev.session_id
        )

    # -- pre-tool -----------------------------------------------------------

    def _pre_decision(
        self,
        governor: OnlineGovernor,
        ev: OpenCodeV2Event,
        seq: int,
    ) -> GovernanceDecision | None:
        """Return the one decision for this call, computing it at most once."""

        key = self._tool_identity(ev)
        if key is None:
            return None
        cached = self._pre_decisions.get(key)
        if cached is not None:
            return cached
        call, event = to_pending_call_and_event(ev, seq=seq)
        facts = self._facts_context
        turn = self._turn_for(ev)
        native = self._native(ev)
        if native is not None:
            decision = native.pre(
                turn=turn,
                attempt=ev.call_id or "",
                call=call,
                event=event,
                facts=facts,
            )
        else:
            pre_proof = (
                governor.build_pre_proof(
                    attempt_id=ev.call_id or "",
                    call=call,
                    facts=facts,
                )
                if facts is not None
                else None
            )
            is_final: bool | None = None
            if facts is not None and isinstance(
                facts.get("is_final_deliverable"), bool
            ):
                is_final = bool(facts["is_final_deliverable"])
            decision = governor.handle_pre_tool_call(
                turn_id=turn,
                attempt_id=ev.call_id or "",
                call=call,
                event=event,
                tool_name=ev.tool_name,
                tool_input=dict(ev.tool_input),
                cwd=ev.cwd,
                is_final_deliverable=is_final,
                pre_proof=pre_proof,
                path_platform=self._platform(ev),
            )
        self._pre_decisions[key] = decision
        return decision

    def _dispatch_pre_observed(
        self,
        governor: OnlineGovernor,
        ev: OpenCodeV2Event,
        seq: int,
    ) -> dict[str, Any]:
        """``tool/execute.before``: the only prediction and observation point.

        It requires a real tool and input.  It never reports a write: the host
        has only been observed here, not made to adopt anything.
        """

        if not ev.tool_name.strip() or not ev.tool_input:
            return {"observed": False}
        decision = self._pre_decision(governor, ev, seq)
        if decision is None:
            return {"observed": False}
        if (
            decision.allow_execution
            and decision.payload is not None
            and decision.payload.action in _DELIVERY_ACTIONS
        ):
            self._lease_candidate(ev.session_id, decision)
        return {"observed": True}

    def _dispatch_pre(
        self,
        governor: OnlineGovernor,
        ev: OpenCodeV2Event,
        seq: int,
    ) -> dict[str, Any]:
        """``permission/evaluate``: answer from an existing matching proposal.

        An approval that arrives before its proposal, a missing source id, a
        source conflict, or a host effect of ``ask``/``deny`` all stay
        neutral.  Only a matching proposal that is itself a denial may turn an
        ordinarily allowed call into a deny with a non-empty reason.
        """

        if ev.agent_conflict or (
            ev.actor is not None
            and ev.agent is not None
            and ev.actor != ev.agent
        ):
            return {}
        key = self._permission_identity(ev)
        if key is None:
            return {}
        effect = (ev.effect or "").strip().casefold()
        if effect and effect not in _INTERVENABLE_EFFECTS:
            return {}
        decision = self._pre_decisions.get(key)
        if decision is None:
            return {}
        if decision.allow_execution:
            return {}
        payload = decision.payload
        if payload is None:
            return {}
        message = _payload_message(decision)
        if message is None:
            message = _deny_reason(decision)
        if key not in self._denied_channels:
            self._denied_channels.add(key)
            self._permission_denials.add(key)
            self._receipt_delivery_ids.append(payload.delivery_id)
        return {
            "decision": "deny",
            "effect": "deny",
            "message": message,
            "delivery_id": payload.delivery_id,
        }

    def _lease_candidate(
        self, session_id: str, decision: GovernanceDecision
    ) -> bool:
        """Queue one deliverable decision for exactly one later context."""

        payload = decision.payload
        if payload is None or payload.action not in _DELIVERY_ACTIONS:
            return False
        message = payload.message.strip()
        if not message:
            return False
        delivery_id = payload.delivery_id
        if delivery_id in self._leased.get(session_id, set()):
            return False
        if any(
            delivery_id == queued_id
            for queued_id, _ in self._pending_guidance.get(session_id, [])
        ):
            return False
        runtime = self._runtime_for_session(session_id)
        if runtime is not None and runtime.native is not None:
            if not runtime.native.queue_once(decision):
                return False
        self._pending_guidance.setdefault(session_id, []).append(
            (delivery_id, message)
        )
        self.pending_context_by_session.setdefault(session_id, []).append(
            message
        )
        return True

    # -- post-tool ----------------------------------------------------------

    def _dispatch_after(
        self,
        governor: OnlineGovernor,
        ev: OpenCodeV2Event,
        seq: int,
    ) -> dict[str, Any]:
        """``tool/execute.after``: settle one real terminal outcome once.

        A completed result is real execution evidence even after a proposed
        denial (C6).  An error that follows an actually-answered denial is the
        interception's own receipt and never becomes a success edge.  A
        missing or unknown terminal state stays unknown and settles nothing.
        """

        key = self._tool_identity(ev)
        if key is None:
            return {"observed": False, "outcome": "unknown"}
        if key in self._seen_results:
            return {"observed": False, "reason": "duplicate"}
        status = _post_status(ev)
        if status == "unknown":
            return {"observed": False, "outcome": "unknown"}

        if status == "error" and key in self._permission_denials:
            governor.settle_unstarted(
                attempt_id=ev.call_id or "",
                reason="host_denied",
                evidence_id=_event_id(ev, "result"),
            )
            self._seen_results.add(key)
            return {"observed": True, "outcome": "intercepted"}

        succeeded = status == "success"
        if succeeded and key in self._permission_denials:
            # The host executed the tool despite our denial reply; revoke the
            # prior pending-denial inference so execution is observed normally.
            self._permission_denials.discard(key)
            self._denied_channels.discard(key)
        event = to_post_result_event(ev, seq=seq)
        mutated_paths = self._mutated_paths(ev, succeeded)
        turn = self._turn_for(ev)
        native = self._native(ev)
        if native is not None:
            facts: dict[str, Any] = dict(self._facts_context or {})
            facts["call_succeeded"] = succeeded
            if mutated_paths is not None:
                facts["mutated_paths"] = list(mutated_paths)
            decisions = native.post(turn=turn, event=event, facts=facts)
        else:
            decisions = governor.handle_post_tool_result(
                turn_id=turn,
                event=event,
                mutated_paths=mutated_paths,
                call_succeeded=succeeded,
                tool_name=ev.tool_name or None,
                tool_input=dict(ev.tool_input) or None,
                cwd=ev.cwd,
                path_platform=self._platform(ev),
                proof_facts=self._facts_context,
            )
        for decision in decisions:
            self._lease_candidate(ev.session_id, decision)
        # Sealed only after the result was fully observed; a transport retry
        # after an exception may still settle it once.
        self._seen_results.add(key)
        return {"observed": True}

    def _mutated_paths(
        self, ev: OpenCodeV2Event, succeeded: bool
    ) -> tuple[str, ...] | None:
        """Merge the original request with the trusted result's writes.

        The OpenCode host spells its edit target ``filePath``; the shared
        identity table does not know that alias, so the adapter must hand the
        proven write scope to the governor explicitly.  A failed call proves
        nothing and never invents a mutation.
        """

        if ev.mutated_paths is not None:
            return ev.mutated_paths
        if not succeeded:
            return None
        if ev.tool_name.strip() not in EDIT_TOOL_ALIASES:
            return None
        paths: list[str] = []
        for key in ("filePath", "file_path", "path", "target_file"):
            value = _non_blank(ev.tool_input.get(key))
            if value is not None:
                paths.append(value)
                break
        for block in (ev.result, ev.tool_output):
            if not isinstance(block, Mapping):
                continue
            for key in ("mutated_paths", "mutatedPaths", "files", "paths"):
                paths.extend(_text_tuple(block.get(key)) or ())
        unique = tuple(dict.fromkeys(paths))
        return unique or None

    # -- context ------------------------------------------------------------

    def _dispatch_context(
        self,
        governor: OnlineGovernor,
        ev: OpenCodeV2Event,
    ) -> dict[str, Any]:
        """Lease at most one pending guidance message to the main request.

        A context whose matching prompt is still pending first confirms the
        new round.  A host-reported loss is never a delivery point, and the
        candidate stays queued.  Nothing here marks a delivery written.
        """

        pending_key = ev.session_id
        pending = self._pending_prompts.get(pending_key)
        if pending is None and ev.host_session_id is not None:
            pending_key = ev.host_session_id
            pending = self._pending_prompts.get(pending_key)
        if pending is not None and (
            ev.message_id is None
            or ev.message_id == pending.turn_id
            or ev.message_id.startswith("ctx-")
        ):
            self._commit_prompt(
                governor,
                ev.session_id,
                pending,
                alias_session_id=ev.host_session_id,
            )
        else:
            runtime = self._runtime_for_session(ev.session_id)
            if runtime is not None and runtime.native is not None:
                try:
                    existing_texts = {
                        ev_obs.content
                        for ev_obs in runtime.native.detection_session._builder.observed_events
                        if ev_obs.kind == "message" and ev_obs.role == "user"
                    }
                except AttributeError:
                    existing_texts = set()
                committed_list = list(self._committed_prompts.get(ev.session_id, ()))
                if ev.host_session_id is not None:
                    committed_list.extend(self._committed_prompts.get(ev.host_session_id, ()))
                for committed in committed_list:
                    if committed.text not in existing_texts:
                        self._observe_user(governor, ev.session_id, committed)
                        existing_texts.add(committed.text)
        for mid, txt in ev.assistant_messages:
            seen_key = (ev.session_id, mid, txt)
            if seen_key in self._seen_assistant_messages:
                continue
            self._seen_assistant_messages.add(seen_key)
            self.observe_assistant(ev.session_id, message_id=mid, text=txt)
        if ev.loss_reason is not None or ev.tail_closed is False:
            return {}

        queue = self._pending_guidance.get(ev.session_id, [])
        while queue:
            delivery_id, message = queue.pop(0)
            self.pending_context_by_session[ev.session_id] = [
                queued for _, queued in queue
            ]
            leased = self._leased.setdefault(ev.session_id, set())
            if delivery_id in leased:
                continue
            leased.add(delivery_id)
            self._receipt_delivery_ids.append(delivery_id)
            return {"inject": {"text": message}}
        self.pending_context_by_session[ev.session_id] = []
        return {}

    # -- session lifecycle --------------------------------------------------

    def _dispatch_prompt(
        self,
        governor: OnlineGovernor,
        ev: OpenCodeV2Event,
        seq: int,
        data: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Hold a prompt until the host confirms the new round.

        A prompt is not delivered merely because the callback fired.  It is
        stored, and the next context for the same message (or an explicit
        host delivery marker) first ends the previous turn and only then
        admits the human input.  A mid-turn steer updates the current round
        without ending it.
        """

        text = (ev.prompt_text or "").strip()
        if not text:
            return {}
        turn_id = ev.message_id or ev.turn_id or ev.session_id
        if (ev.session_id, turn_id) in self._accepted_prompts:
            return {}
        event = ReplayEvent(
            event_id=f"opencode:{ev.session_id}:{turn_id}:prompt",
            trace_id=ev.session_id,
            order_key=(seq * 2,),
            kind="message",
            role="user",
            origin="human",
            content=text,
            cwd=ev.cwd,
            source_ref={
                "host": "opencode",
                "message_id": ev.message_id,
                "agent": ev.agent,
            },
        )
        pending = _PendingPrompt(turn_id=turn_id, text=text, event=event)
        if ev.delivery is not None:
            self._commit_prompt(
                governor,
                ev.session_id,
                pending,
                alias_session_id=ev.host_session_id,
            )
        else:
            self._pending_prompts[ev.session_id] = pending
            if ev.host_session_id is not None:
                self._pending_prompts[ev.host_session_id] = pending
        return {}

    def _commit_prompt(
        self,
        governor: OnlineGovernor,
        session_id: str,
        pending: _PendingPrompt,
        *,
        alias_session_id: str | None = None,
    ) -> None:
        if (session_id, pending.turn_id) in self._accepted_prompts:
            self._pending_prompts.pop(session_id, None)
            if alias_session_id is not None:
                self._pending_prompts.pop(alias_session_id, None)
            return
        active = self._active_turns.get(session_id)
        if active is not None and active != pending.turn_id:
            for decision in self._end_turn(governor, session_id, active):
                self._lease_candidate(session_id, decision)
        self._observe_user(governor, session_id, pending)
        self._committed_prompts.setdefault(session_id, []).append(pending)
        if alias_session_id is not None and alias_session_id != session_id:
            self._committed_prompts.setdefault(alias_session_id, []).append(pending)
        self._accepted_prompts.add((session_id, pending.turn_id))
        self._active_turns[session_id] = pending.turn_id
        self._pending_prompts.pop(session_id, None)
        if alias_session_id is not None:
            self._pending_prompts.pop(alias_session_id, None)

    def _end_turn(
        self,
        governor: OnlineGovernor,
        session_id: str,
        turn_id: str,
    ) -> list[GovernanceDecision]:
        runtime = self._runtime_for_session(session_id)
        if runtime is not None and runtime.native is not None:
            return list(
                runtime.native.boundary(turn=turn_id, kind="turn_end")
            )
        return list(governor.handle_turn_end(turn_id=turn_id))

    def _observe_user(
        self,
        governor: OnlineGovernor,
        session_id: str,
        pending: _PendingPrompt,
    ) -> None:
        runtime = self._runtime_for_session(session_id)
        event = replace(pending.event, trace_id=session_id)
        if runtime is not None:
            commit_seq = runtime.seq
            runtime.seq += 1
            event = replace(event, order_key=(commit_seq * 2,))
        if runtime is not None and runtime.native is not None:
            runtime.native.boundary(
                turn=pending.turn_id, kind="user", event=event
            )
            return
        governor.handle_lifecycle_event(event)

    def _dispatch_end(
        self,
        governor: OnlineGovernor,
        ev: OpenCodeV2Event,
    ) -> None:
        """Finalize the run exactly once, then drop this scope's live state."""

        runtime = self._runtime_for_session(ev.session_id)
        if runtime is not None and runtime.native is not None:
            _result, summary = runtime.native.finish()
            runtime.summary = summary
            if summary is not None:
                self._summaries.append(summary)
        elif governor is not None:
            _result, summary = governor.finalize()
            if summary is not None:
                self._summaries.append(summary)
        self._forget(ev.session_id)

    def _forget(self, session_id: str) -> None:
        self._runtimes.pop(session_id, None)
        for key, runtime in list(self._bound_runtimes.items()):
            if key[2] == session_id and runtime is self._current_runtime:
                self._bound_runtimes.pop(key, None)
            elif key[2] == session_id and self._current_runtime is None:
                self._bound_runtimes.pop(key, None)
        for key in [
            key for key in self._pre_decisions if key[0] == session_id
        ]:
            self._pre_decisions.pop(key, None)
        self._permission_denials = {
            key for key in self._permission_denials if key[0] != session_id
        }
        self._denied_channels = {
            key for key in self._denied_channels if key[0] != session_id
        }
        self._seen_results = {
            key for key in self._seen_results if key[0] != session_id
        }
        self._pending_guidance.pop(session_id, None)
        self._leased.pop(session_id, None)
        self._pending_prompts.pop(session_id, None)
        self._committed_prompts.pop(session_id, None)
        self._seen_assistant_messages = {
            key for key in self._seen_assistant_messages if key[0] != session_id
        }
        self._active_turns.pop(session_id, None)
        self._accepted_prompts = {
            key for key in self._accepted_prompts if key[0] != session_id
        }
        self.pending_context_by_session[session_id] = []
