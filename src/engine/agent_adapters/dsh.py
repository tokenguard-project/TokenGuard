"""Pure-native online boundary for DSH 0.2.3-alpha.3 plugins.

DSH 0.2.3-alpha.3 exposes a native plugin event channel with four tool
stages that matter to the online layer:

* ``tools/pre-execute`` -- the only interception point.  It may answer
  ``{"decision": "deny", "reason": <non-blank>}`` or
  ``{"decision": "allow"}``.  DSH deep-freezes tool arguments before the
  hook runs, so rewriting the input is impossible: this adapter never emits
  or relies on ``updatedInput`` and ``validate_dsh_output`` rejects it as a
  hard contract violation.
* ``tools/post-execute`` -- the normal post-execution observation.
* ``tools/result`` -- the terminal observation.  DSH skips
  ``tools/post-execute`` when ``tools/pre-execute`` denied the call or the
  tool failed early, and a normal path sends both post-execute and result
  for the same call.  Terminal handling is therefore idempotent per
  ``call_id``: post detection and balance accounting must never run twice.
* ``tools/in-flight`` -- an already-running call.  The default boundary
  does not implement cancellation at all: the theoretical host capability
  stays separate from the runtime set and an unproven control is never
  offered.  Only an explicitly approved internal experiment may dispatch a
  cancel, and even then the governor's balance proof decides (P1-4/P2-2).

Every tool fact is identified by a compound :class:`CallKey` built from the
C32 scope plus the call and attempt.  A transient ``tools/post-execute`` is
stored but never settles the call; the frozen ``tools/result`` snapshot
commits it exactly once.  :meth:`DshOnlineBridge.handle_event` remains the
test-only single-process entry, while :meth:`DshOnlineBridge.handle_bound`
serves one C42 fact for one C32 binding and returns a C31 receipt.

Guidance produced after a result is queued per session and delivered at the
next ``agent/pre-step``; the ``written`` receipt is acknowledged only then.
The host's echoed synthetic ``user/message`` confirms ``host_applied`` and the
plugin's real ``llm/stream`` request boundary confirms ``model_visible``.
Returning the same text from ``tools/post-execute`` as well would inject it
twice, so the post stage holds no output of its own.

``DSH_NATIVE_CAPABILITIES`` is the fixed theoretical host set and is never
widened by an option.  The runtime set used by the governor removes
``in_flight_cancel`` unless the internal experiment is explicitly enabled.

A tool fact must carry ``session_id``, ``run_id``, ``turn_id`` and
``call_id``.  A missing identity is isolated with ``DSH_IDENTITY_MISSING``;
the session is never used as the run and the event sequence never becomes
a call id.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from src.engine.agent_adapters.contracts import AgentAdapterContractError
from src.engine.agent_adapters.native_session import (
    Binding,
    NativeSession,
    open_session,
)
from src.engine.balance.followup import tool_path_key
from src.engine.balance.lightweight_loop import (
    LightweightBalanceLoop,
    TopologyFactProvider,
)
from src.engine.detection.redundancy.online_engine import (
    DetectionHit,
    OnlineDetectionSession,
)
from src.engine.detection.redundancy.online_governor import (
    GovernanceDecision,
    OnlineGovernor,
)
from src.engine.detection.redundancy.online_policy import (
    InterventionAction,
    OnlinePolicyConfig,
    parse_arm,
)
from src.engine.detection.redundancy.request_detection import RQ1Detector
from src.engine.modeling.graph.direct_agent import (
    DirectGraphContext,
    DirectGraphDialect,
)
from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
from src.engine.modeling.observation.actions import AdaptedCall, adapt_call
from src.engine.modeling.observation.records import PendingCall, ReplayEvent
from src.harness.receipt_store import Receipt

__all__ = [
    "DSH_EVENTS",
    "DSH_NATIVE_CAPABILITIES",
    "DshEvent",
    "DshOnlineBridge",
    "has_dsh_delegation_marker",
    "is_dsh_synthetic_message",
    "parse_dsh_event",
    "to_pending_call_and_event",
    "to_post_result_event",
    "validate_dsh_output",
]

# The complete DSH 0.2.3-alpha.3 native event set this adapter handles.
DSH_EVENTS = frozenset(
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

# DSH offers pre-execution denial, an AbortSignal in-flight cancel channel
# bounded by the host's live handle, and prompt context injection.
DSH_NATIVE_CAPABILITIES = frozenset(
    {"pre_tool_deny", "in_flight_cancel", "prompt_context"}
)

_UPDATED_INPUT_FORBIDDEN_CODE = "DSH_UPDATED_INPUT_FORBIDDEN"
_EMPTY_DENY_REASON_CODE = "DSH_EMPTY_DENY_REASON"
_OUTPUT_INVALID_CODE = "DSH_OUTPUT_INVALID"
_UNKNOWN_EVENT_CODE = "DSH_UNKNOWN_EVENT"
_IDENTITY_MISSING_CODE = "DSH_IDENTITY_MISSING"
_GUIDANCE_MESSAGE_PREFIX = "rq4-guidance:"

_HOST = "dsh"

# ``session/event`` facts are delivered by the C42 plugin's snapshot path.
# They are not native tool events and stay outside the pinned seven-event set.
DSH_SESSION_EVENTS = frozenset(
    {
        "user/message",
        "assistant/message",
        "assistant/attempt",
    }
)

# The theoretical host set minus the only runtime capability this adapter
# does not implement on the default path.  The host can abort a running call,
# but without an exclusive handle and a cooperative exit the adapter must
# not offer that control.
_DSH_MAIN_CAPABILITIES = frozenset(
    DSH_NATIVE_CAPABILITIES - {"in_flight_cancel"}
)

_TOOL_EVENT_NAMES = frozenset(
    {
        "tools/pre-execute",
        "tools/post-execute",
        "tools/result",
        "tools/in-flight",
    }
)

_DELIVERY_ACTIONS = frozenset(
    {
        InterventionAction.REMIND_POST,
        InterventionAction.GUIDE_POST,
    }
)

# A live DSH plugin event has no recorded trace, so the shared call
# adaptation is told which recorded dialect it is looking at.  The frozen
# ``claude-dsh`` entry keeps the tool mapping identical to offline DSH; it is
# deliberately *not* renamed to something that would bypass the shared table.
# DSH's read tools are mapped through the shared action map; the path platform
# decides whether a path key is case-folded the same way the balance loop does.
_LIVE_TRACE_CONTEXT: Mapping[str, Any] = {
    "source": "github",
    "channel": "dsh-native-plugin",
    "dialect": "claude-dsh",
    "path_platform": "windows" if os.name == "nt" else "posix",
    "cwd": None,
}

_HOST_PATH_PLATFORM = "windows" if os.name == "nt" else "posix"
_PATH_ARGUMENT_KEYS = frozenset(
    {
        "path",
        "file_path",
        "filePath",
        "target_file",
        "directory",
        "dir",
        "cwd",
        "workdir",
    }
)
_WINDOWS_DRIVE_PATH_RE = re.compile(r"^[A-Za-z]:[/\\]")
_WINDOWS_UNC_PATH_RE = re.compile(r"^\\\\[^\\]+\\")
_DSH_FILE_READ_TOOLS = frozenset(
    {
        "read",
        "read_file",
        "view_file",
        "cat",
        "read_image",
        "notebookread",
        "notebook_read",
    }
)
_DSH_TRUNCATION_RE = re.compile(
    r"(?i)(?:\.\.\.\s*\(truncated\)|…\s*\(truncated\)|\[\s*truncated\s*\]|"
    r"output\s+(?:was\s+)?truncated|truncated\s+output|\boutput\s+capped\b|"
    r"\bcapped\s+at\s+\d+|\btruncated\s+at\s+\d+)"
)
_DELEGATED_ORIGINS = frozenset(
    {"delegated", "delegated_prompt", "subagent", "sub-agent", "parent", "task"}
)
_NON_HUMAN_ORIGINS = frozenset(
    {"agent", "assistant", "model", "synthetic", "tool", "system"}
)
_MESSAGE_PROVENANCE_KEYS = (
    "origin",
    "message_origin",
    "messageOrigin",
    "source",
    "role",
)


def _infer_path_platform(
    cwd: object,
    arguments: object = None,
    *,
    fallback: str = _HOST_PATH_PLATFORM,
) -> str:
    """Infer Windows only from an explicit drive or UNC path."""

    def is_windows_path(value: object) -> bool:
        return isinstance(value, str) and bool(
            _WINDOWS_DRIVE_PATH_RE.match(value)
            or _WINDOWS_UNC_PATH_RE.match(value)
        )

    def has_windows_argument(value: object) -> bool:
        if not isinstance(value, Mapping):
            return False
        for key, child in value.items():
            if key in _PATH_ARGUMENT_KEYS and is_windows_path(child):
                return True
            if isinstance(child, Mapping) and has_windows_argument(child):
                return True
        return False

    if is_windows_path(cwd) or has_windows_argument(arguments):
        return "windows"
    return fallback

# The dialect still contains "claude", so the frozen source-family rule alone
# calls a live DSH session "Claude Code".  Only this adapter can mint the
# trusted host fact below; tool input cannot supply it.
_LIVE_HOST_KEY = "rq4_live_host"
_LIVE_HOST_VALUE = "dsh"


def _adapt_dsh_live(
    call: PendingCall,
    request_event: ReplayEvent | None,
    *,
    trace_context: Mapping[str, Any] = _LIVE_TRACE_CONTEXT,
) -> AdaptedCall:
    """Adapt one live DSH call and stamp the trusted host source.

    The recorded ``claude-dsh`` dialect is the frozen mapping, but its source
    family still reads as ``claude``.  The live adapter therefore adds a fact
    no tool parameter can produce: any self-reported ``rq4_live_host`` on the
    call is discarded and replaced with this adapter's own value.
    """

    effective_context = trace_context
    if trace_context is _LIVE_TRACE_CONTEXT:
        effective_context = {
            **trace_context,
            "path_platform": _infer_path_platform(
                request_event.cwd if request_event is not None else None,
                call.arguments,
            ),
        }
    adapted = adapt_call(
        call,
        effective_context,
        cwd=request_event.cwd if request_event is not None else None,
    )
    facts = tuple(
        (key, value)
        for key, value in adapted.extra_facts
        if key != _LIVE_HOST_KEY
    ) + ((_LIVE_HOST_KEY, _LIVE_HOST_VALUE),)
    return replace(adapted, extra_facts=facts)


_DIRECT_GRAPH_CONTEXT = DirectGraphContext(
    # The empty prefix keeps ``tool-execution:<session>:<call>`` identical to
    # the id the detector projects for a live pending call.
    dialect=DirectGraphDialect(
        node_prefix="",
        source_ref_type="dsh_hook",
        tool_call_ref_type="dsh_tool_use",
        edge_prefix="RQ4",
    ),
    project_tool=lambda *args, **kwargs: _reject_project_tool(),
    scoped_action_key=lambda session_id, run_id, agent_id, call_id: (
        f"{session_id}:{call_id}"
    ),
    adapt_call=_adapt_dsh_live,
)


def _graph_context(path_platform: str | None = None) -> DirectGraphContext:
    if path_platform not in {"windows", "posix"}:
        return _DIRECT_GRAPH_CONTEXT
    trace_context = {**_LIVE_TRACE_CONTEXT, "path_platform": path_platform}
    return DirectGraphContext(
        dialect=_DIRECT_GRAPH_CONTEXT.dialect,
        project_tool=_DIRECT_GRAPH_CONTEXT.project_tool,
        scoped_action_key=_DIRECT_GRAPH_CONTEXT.scoped_action_key,
        adapt_call=lambda call, request_event: _adapt_dsh_live(
            call, request_event, trace_context=trace_context
        ),
    )


def _reject_project_tool() -> Any:
    raise NotImplementedError("live graphs adapt calls directly")


def _mapping(value: object) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _non_blank(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value
    return None


def _contains_key(value: object, key: str) -> bool:
    """True when *key* occurs anywhere in a nested JSON value."""

    if isinstance(value, Mapping):
        for child_key, child in value.items():
            if child_key == key or _contains_key(child, key):
                return True
        return False
    if isinstance(value, (list, tuple)):
        return any(_contains_key(child, key) for child in value)
    return False


def validate_dsh_output(payload: Mapping[str, Any]) -> None:
    """Reject an output shape the DSH 0.2.3-alpha.3 host cannot accept.

    Tool inputs are deep-frozen by the host, so an ``updatedInput`` field is
    forbidden anywhere in the output.  A ``deny`` decision always needs a
    non-blank ``reason``.  Violations raise
    :class:`AgentAdapterContractError` with a stable code so a hard-gate
    breach is distinguishable from a rendering bug.
    """

    if not isinstance(payload, Mapping):
        raise AgentAdapterContractError(
            _OUTPUT_INVALID_CODE, "the DSH output must be a mapping"
        )
    if _contains_key(payload, "updatedInput"):
        raise AgentAdapterContractError(
            _UPDATED_INPUT_FORBIDDEN_CODE,
            "DSH deep-freezes tool input; updatedInput is forbidden",
        )
    if payload.get("decision") == "deny" and (
        _non_blank(payload.get("reason")) is None
    ):
        raise AgentAdapterContractError(
            _EMPTY_DENY_REASON_CODE,
            "a deny needs a non-blank reason",
        )


@dataclass(frozen=True)
class DshEvent:
    """One DSH native plugin payload, reduced to the fields we drive.

    The identity fields are always explicit.  A tool fact carries the full
    ``(session, run, turn, call, attempt, agent)`` binding; the adapter never
    fills a missing run from the session and never synthesises a call id from
    an event sequence.
    """

    event_name: str
    session_id: str
    run_id: str
    turn_id: str
    call_id: str | None
    tool_name: str
    tool_input: dict[str, Any]
    tool_output: Any
    cwd: str | None
    is_error: bool
    step_id: str | None = None
    has_live_handle: bool = False
    natural_completed: bool = False
    attempt_id: str = ""
    agent_id: str = ""
    generation: int = 0
    event_id: str = ""
    digest: str = ""
    epoch: int = 0
    root_call_id: str | None = None
    transient: bool = False
    message_id: str | None = None
    visible_text: str | None = None
    visible_denied_call_ids: tuple[str, ...] = ()
    visible_guidance_delivery_ids: tuple[str, ...] = ()
    role: str | None = None
    origin: str | None = None
    proof_facts: Mapping[str, Any] | None = None
    is_final_deliverable: bool | None = None
    raw: Mapping[str, Any] | None = None
    parent_session_id: str | None = None
    delegated_prompt: str | None = None
    is_delegated: bool = False


def _event_name(data: Mapping[str, Any]) -> str | None:
    for key in ("event", "event_name", "type"):
        name = _non_blank(data.get(key))
        if name is not None:
            return name
    return None


def _identity(
    data: Mapping[str, Any], *names: str
) -> str | None:
    for name in names:
        value = _non_blank(data.get(name))
        if value is not None:
            return value
    return None


def _generation(data: Mapping[str, Any]) -> int:
    raw = data.get("generation")
    if raw is None:
        return 0
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise AgentAdapterContractError(
            _IDENTITY_MISSING_CODE,
            "generation must be a non-negative integer",
        )
    return raw


def _extract_text_content(value: object) -> str | None:
    """Extract text from bare strings, text-block mappings, or text-block lists.

    Never stringifies raw lists or mappings via ``str()``.
    """

    if value is None:
        return None
    if isinstance(value, str):
        return _non_blank(value)
    if isinstance(value, Mapping):
        block_type = value.get("type")
        if block_type is not None and block_type != "text":
            return None
        return _non_blank(value.get("text"))
    if isinstance(value, (list, tuple)):
        parts: list[str] = []
        for block in value:
            if isinstance(block, str):
                text = _non_blank(block)
                if text is not None:
                    parts.append(text)
            elif isinstance(block, Mapping):
                block_type = block.get("type")
                if block_type is not None and block_type != "text":
                    continue
                text = _non_blank(block.get("text"))
                if text is not None:
                    parts.append(text)
        return "\n".join(parts) if parts else None
    return None


def _visible_text_of(data: Mapping[str, Any]) -> str | None:
    direct = (
        _non_blank(data.get("visible_text"))
        or _non_blank(data.get("text"))
        or _non_blank(data.get("prompt"))
    )
    if direct is not None:
        return direct
    extracted = _extract_text_content(data.get("content"))
    if extracted is not None:
        return extracted
    return _extract_text_content(data.get("message"))


def has_dsh_delegation_marker(data: Mapping[str, Any]) -> bool:
    return (
        any(data.get(key) for key in ("is_delegated", "isDelegated", "delegated"))
        or _identity(data, "delegated_prompt", "delegatedPrompt") is not None
        or any(
            (_non_blank(data.get(key)) or "").strip().casefold() in _DELEGATED_ORIGINS
            for key in _MESSAGE_PROVENANCE_KEYS
        )
    )


def is_dsh_synthetic_message(data: Mapping[str, Any]) -> bool:
    message_ids = (data.get(key) for key in ("message_id", "messageId", "id", "event_id"))
    return any(
        (_non_blank(data.get(key)) or "").strip().casefold() in _NON_HUMAN_ORIGINS
        for key in _MESSAGE_PROVENANCE_KEYS
    ) or any(
        isinstance(value, str) and value.lstrip().startswith(_GUIDANCE_MESSAGE_PREFIX)
        for value in (
            *message_ids,
            _visible_text_of(data),
            data.get("delegated_prompt"),
            data.get("delegatedPrompt"),
        )
    )


def _visible_denied_ids(data: Mapping[str, Any]) -> tuple[str, ...]:
    raw = data.get("visible_denied_call_ids")
    if raw is None:
        raw = data.get("visibleDeniedCallIds")
    if not isinstance(raw, (list, tuple)):
        return ()
    ids: list[str] = []
    seen: set[str] = set()
    for item in raw:
        value = _non_blank(item)
        if value is not None and value not in seen:
            seen.add(value)
            ids.append(value)
    return tuple(ids)


def _visible_guidance_ids(data: Mapping[str, Any]) -> tuple[str, ...]:
    raw = data.get("visible_guidance_delivery_ids")
    if raw is None:
        raw = data.get("visibleGuidanceDeliveryIds")
    if not isinstance(raw, (list, tuple)):
        return ()
    ids: list[str] = []
    seen: set[str] = set()
    for item in raw:
        value = _non_blank(item)
        if value is not None and value not in seen:
            seen.add(value)
            ids.append(value)
    return tuple(ids)


def parse_dsh_event(data: Mapping[str, Any]) -> DshEvent:
    """Parse one C42 projection without inventing missing identities.

    Only the projection the bridge owns is accepted: the event name plus the
    explicit envelope identity.  A tool fact must carry ``session_id``,
    ``run_id``, ``turn_id`` and ``call_id``; a missing one is isolated with a
    coded contract error.  The attempt is the host's explicit retry identity
    when present and otherwise the call id (one DSH call is one attempt).
    """

    if not isinstance(data, Mapping):
        raise TypeError("a DSH payload must be a mapping")
    event_name = _event_name(data)
    if event_name is None:
        raise ValueError("DSH payload has no event name")
    if event_name not in DSH_EVENTS and event_name not in DSH_SESSION_EVENTS:
        raise AgentAdapterContractError(
            _UNKNOWN_EVENT_CODE,
            f"{event_name!r} is not a DSH 0.2.3-alpha.3 event",
        )

    session_id = _non_blank(data.get("session_id"))
    if session_id is None:
        raise ValueError("DSH payload has no session_id")

    tool_event = event_name in _TOOL_EVENT_NAMES
    run_id = _identity(data, "run_id", "run")
    if run_id is None:
        if tool_event:
            raise AgentAdapterContractError(
                _IDENTITY_MISSING_CODE,
                "a DSH tool fact needs run_id",
            )
        raise AgentAdapterContractError(
            _IDENTITY_MISSING_CODE,
            "a DSH event needs run_id",
        )

    turn_id = _identity(data, "turn_id", "turn")
    step_id = _identity(data, "step_id", "stepId", "step")
    call_id = _identity(data, "call_id", "callId")
    if tool_event:
        if turn_id is None:
            raise AgentAdapterContractError(
                _IDENTITY_MISSING_CODE,
                "a DSH tool fact needs turn_id",
            )
        if call_id is None:
            raise AgentAdapterContractError(
                _IDENTITY_MISSING_CODE,
                "a DSH tool fact needs call_id",
            )
        attempt_id = _identity(data, "attempt_id", "attempt") or call_id
    else:
        turn_id = turn_id or ""
        attempt_id = _identity(data, "attempt_id", "attempt") or ""

    agent_id = _identity(data, "agent_id", "agent", "actor") or ""
    generation = _generation(data)
    event_id = _identity(data, "event_id") or (
        f"dsh:{session_id}:{run_id}:{turn_id}:{call_id or event_name}"
    )
    tool_name = (
        _non_blank(data.get("tool_name"))
        or _non_blank(data.get("tool"))
        or _non_blank(data.get("name"))
        or ""
    )
    cwd = _non_blank(data.get("cwd"))
    tool_output = data.get("tool_output")
    if tool_output is None:
        tool_output = data.get("output")
    if tool_output is None:
        tool_output = data.get("content")
    is_error = data.get("is_error")
    if not isinstance(is_error, bool):
        is_error = data.get("isError")
    role = _non_blank(data.get("role"))
    if role is None and event_name == "assistant/message":
        role = "assistant"
    origin = (
        _non_blank(data.get("origin"))
        or _non_blank(data.get("message_origin"))
        or _non_blank(data.get("messageOrigin"))
        or _non_blank(data.get("source"))
        or role
    )
    return DshEvent(
        event_name=event_name,
        session_id=session_id,
        run_id=run_id,
        turn_id=turn_id,
        call_id=call_id,
        tool_name=tool_name,
        tool_input=_mapping(data.get("tool_input")),
        tool_output=tool_output,
        cwd=cwd,
        is_error=is_error is True,
        step_id=step_id,
        has_live_handle=bool(data.get("has_live_handle")),
        natural_completed=bool(data.get("natural_completed")),
        attempt_id=attempt_id,
        agent_id=agent_id,
        generation=generation,
        event_id=event_id,
        digest=_non_blank(data.get("digest")) or "",
        epoch=(
            data.get("epoch")
            if isinstance(data.get("epoch"), int)
            and not isinstance(data.get("epoch"), bool)
            and data.get("epoch") >= 0
            else 0
        ),
        root_call_id=_identity(data, "root_call_id", "rootCallId"),
        transient=bool(data.get("transient")),
        message_id=_identity(
            data, "message_id", "messageId", "id"
        ),
        visible_text=_visible_text_of(data),
        visible_denied_call_ids=_visible_denied_ids(data),
        visible_guidance_delivery_ids=_visible_guidance_ids(data),
        role=role,
        origin=origin,
        proof_facts=(
            dict(data["proof_facts"])
            if isinstance(data.get("proof_facts"), Mapping)
            else (
                dict(data["proof"])
                if isinstance(data.get("proof"), Mapping)
                else None
            )
        ),
        is_final_deliverable=(
            data.get("is_final_deliverable")
            if isinstance(data.get("is_final_deliverable"), bool)
            else None
        ),
        raw=dict(data),
        parent_session_id=_identity(
            data, "parent_session_id", "parentSession", "parent_session"
        ),
        delegated_prompt=_non_blank(data.get("delegated_prompt"))
        or _non_blank(data.get("delegatedPrompt")),
        is_delegated=bool(
            data.get("is_delegated")
            or data.get("isDelegated")
            or data.get("delegated")
        ),
    )


def _arguments_json(arguments: Mapping[str, Any]) -> str:
    return json.dumps(
        dict(arguments), ensure_ascii=False, sort_keys=True, default=str
    )


def _decision_batch_id(turn_id: str, step_id: str | None) -> str | None:
    """Derive the DSH concurrent sibling batch from native step + turn.

    DSH's native ``step_id`` names one model reply step and ``turn_id`` names
    the turn: every tool call dispatched inside the same step shares one batch,
    and a different step is a different batch.  A missing step cannot be
    fabricated, so the batch stays ``None`` rather than collapsing different
    steps onto a turn-only id.
    """

    if not turn_id or not step_id:
        return None
    return f"{turn_id}:{step_id}"


def to_pending_call_and_event(
    ev: DshEvent, *, seq: int
) -> tuple[PendingCall, ReplayEvent]:
    """Project one pre-execute event as the shared pending-call pair.

    The event carries ``cwd`` as well as the call: ``project_pending`` reads
    the event-level working directory, so dropping it here would make a live
    prediction disagree with the offline replay of the same call.
    """

    call_id = ev.call_id
    if not call_id:
        raise AgentAdapterContractError(
            _IDENTITY_MISSING_CODE, "a pending call needs a call_id"
        )
    arguments_raw = _arguments_json(ev.tool_input)
    batch_id = _decision_batch_id(ev.turn_id, ev.step_id)
    call = PendingCall(
        trace_id=ev.session_id,
        call_id=call_id,
        original_call_id=ev.root_call_id,
        message_index=seq,
        call_index=0,
        tool_name_raw=ev.tool_name,
        arguments_raw=arguments_raw,
        arguments=dict(ev.tool_input),
        argument_status="valid",
        batch_id=batch_id,
        source_ref={
            "host": "dsh",
            "call_id": call_id,
            "run_id": ev.run_id,
            "attempt": ev.attempt_id,
            "agent_id": ev.agent_id,
        },
    )
    event = ReplayEvent(
        event_id=f"dsh:{ev.session_id}:{ev.call_id}:{ev.attempt_id}:call",
        trace_id=ev.session_id,
        order_key=(seq * 2,),
        kind="tool_call",
        call_id=call_id,
        original_call_id=ev.attempt_id,
        tool_name_raw=ev.tool_name,
        arguments_raw=arguments_raw,
        arguments=dict(ev.tool_input),
        argument_status="valid",
        batch_id=batch_id,
        cwd=ev.cwd,
        source_ref={
            "host": "dsh",
            "event_id": ev.event_id,
            "attempt": ev.attempt_id,
        },
    )
    return call, event


_TEXT_KEYS = ("content", "stdout", "stderr", "output", "error", "text")


def _is_output_sequence(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    )


def _extract_output_text_parts(value: object) -> list[str]:
    """Collect text carried by DSH content blocks and output containers."""

    if isinstance(value, str):
        return [value]
    if _is_output_sequence(value):
        parts: list[str] = []
        for elem in value:
            if isinstance(elem, str):
                parts.append(elem)
            elif isinstance(elem, Mapping):
                if isinstance(elem.get("text"), str):
                    parts.append(elem["text"])
                elif isinstance(elem.get("content"), str):
                    parts.append(elem["content"])
                elif isinstance(elem.get("content"), (list, tuple)):
                    parts.extend(
                        _extract_output_text_parts(elem["content"])
                    )
                elif isinstance(elem.get("error"), str):
                    parts.append(elem["error"])
        return parts
    if isinstance(value, Mapping):
        if value.get("type") == "text" and isinstance(
            value.get("text"), str
        ):
            return [value["text"]]
        parts = []
        for key in _TEXT_KEYS:
            item = value.get(key)
            if isinstance(item, str):
                parts.append(item)
            elif _is_output_sequence(item):
                parts.extend(_extract_output_text_parts(item))
            elif isinstance(item, Mapping) and isinstance(
                item.get("text"), str
            ):
                parts.append(item["text"])
        return parts
    return []


def _tool_output_text(output: object) -> str:
    if output is None:
        return ""
    if isinstance(output, str):
        return output
    if (
        isinstance(output, Mapping)
        and output.get("type") == "text"
        and isinstance(output.get("text"), str)
    ):
        return output["text"]
    parts = _extract_output_text_parts(output)
    if parts:
        return "\n".join(parts)
    if _is_output_sequence(output) and len(output) == 0:
        return ""
    try:
        return json.dumps(
            output, ensure_ascii=False, sort_keys=True, default=str
        )
    except (TypeError, ValueError):
        return str(output)


_DSH_EXIT_CODE_FOOTER_RE = re.compile(
    r"(?im)^(?:exit\s*code|process exited with code)\s*[:=]?\s*(-?\d+)\b"
)


def _exit_code_value(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        if re.fullmatch(r"-?\d+", text):
            return int(text)
    return None


def _mapping_exit_code(mapping: object) -> int | None:
    if not isinstance(mapping, Mapping):
        return None
    for key in ("exit_code", "exitCode"):
        value = _exit_code_value(mapping.get(key))
        if value is not None:
            return value
    return None


def _extract_dsh_exit_code(ev: DshEvent) -> int | None:
    """Extract a real process exit code from structured facts or shell text."""

    raw = getattr(ev, "raw", None)
    raw_map = raw if isinstance(raw, Mapping) else {}
    code = _mapping_exit_code(raw_map)
    if code is not None:
        return code
    code = _mapping_exit_code(raw_map.get("value"))
    if code is not None:
        return code
    if isinstance(ev.tool_output, Mapping):
        code = _mapping_exit_code(ev.tool_output)
        if code is not None:
            return code
        code = _mapping_exit_code(ev.tool_output.get("result"))
        if code is not None:
            return code
    error = raw_map.get("error")
    if isinstance(error, Mapping):
        code = _mapping_exit_code(error)
        if code is not None:
            return code
        code = _mapping_exit_code(error.get("info"))
        if code is not None:
            return code
    match = _DSH_EXIT_CODE_FOOTER_RE.search(_tool_output_text(ev.tool_output))
    if match is not None:
        return int(match.group(1))
    return None


def _is_dsh_multimodal_or_truncated(
    tool_output: object,
    output_text: str,
    proof_facts: Mapping[str, Any] | None,
) -> bool:
    if isinstance(proof_facts, Mapping):
        if (
            any(
                proof_facts.get(key) is True
                for key in ("truncated", "isTruncated", "partial")
            )
            or proof_facts.get("complete") is False
            or proof_facts.get("is_error") is True
            or proof_facts.get("isError") is True
            or proof_facts.get("call_succeeded") is False
        ):
            return True
    if isinstance(tool_output, Mapping):
        if (
            any(
                tool_output.get(key) is True
                for key in ("truncated", "isTruncated", "partial")
            )
            or tool_output.get("complete") is False
            or tool_output.get("images")
            or tool_output.get("image")
        ):
            return True
        content = tool_output.get("content")
        if isinstance(content, (list, tuple)):
            for item in content:
                if not isinstance(item, Mapping):
                    continue
                kind = item.get("type")
                if isinstance(kind, str) and kind and kind != "text":
                    return True
    if isinstance(tool_output, (list, tuple)):
        for item in tool_output:
            if not isinstance(item, Mapping):
                continue
            kind = item.get("type")
            if isinstance(kind, str) and kind and kind != "text":
                return True
    return bool(_DSH_TRUNCATION_RE.search(output_text or ""))


def to_post_result_event(ev: DshEvent, *, seq: int) -> ReplayEvent:
    """Project one terminal post/result event as a result event."""

    call_id = ev.call_id
    if not call_id:
        raise AgentAdapterContractError(
            _IDENTITY_MISSING_CODE, "a result event needs a call_id"
        )
    exit_code = _extract_dsh_exit_code(ev)
    failed = bool(ev.is_error) or (exit_code is not None and exit_code != 0)
    source_ref: dict[str, object] = {
        "host": "dsh",
        "event_id": ev.event_id,
        "attempt": ev.attempt_id,
        "is_error": ev.is_error,
    }
    if exit_code is not None:
        source_ref["exit_code"] = exit_code
    return ReplayEvent(
        event_id=f"dsh:{ev.session_id}:{ev.call_id}:{ev.attempt_id}:result",
        trace_id=ev.session_id,
        order_key=(seq * 2 + 1,),
        kind="tool_result",
        call_id=call_id,
        original_call_id=ev.attempt_id,
        tool_name_raw=ev.tool_name,
        content=_tool_output_text(ev.tool_output),
        status="error" if failed else "success",
        result_status="error" if failed else "complete",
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
    """Build the arm policy through C2.

    ``None`` is the only default; every other spelling, including the
    hyphenated ``no-block`` form, is parsed by :func:`parse_arm` and raises
    ``ValueError("invalid_arm")`` instead of silently re-enabling FULL.
    """

    return OnlinePolicyConfig(ablation_arm=parse_arm(name))


@dataclass(frozen=True)
class CallKey:
    """One call attempt inside the full C32 scope.

    The scope tuple order is host, run, session, actor, generation.  The run
    stays in the key (it is part of the scope) and the call/attempt pair is
    never reduced to a bare string or a sequence number.
    """

    host: str
    run: str
    session: str
    actor: str
    generation: int
    call_id: str
    attempt: str


@dataclass
class CallRecord:
    """The per-call lifecycle: proposal, transient post and frozen terminal."""

    phase: str = "proposed"
    provisional: DshEvent | None = None
    terminal: DshEvent | None = None
    delivery_id: str | None = None
    output: dict[str, Any] | None = None
    invalid: bool = False
    request_key: str | None = None
    pre_event: DshEvent | None = None
    denied_reason: str | None = None
    denial_result_matched: bool = False
    denial_result_event_id: str | None = None
    execution_contradicted: bool = False
    pending_visible_event_id: str | None = None
    written_acked: bool = False
    host_applied_acked: bool = False
    unstarted_settled: bool = False
    model_visible_event_id: str | None = None


@dataclass
class _SessionRuntime:
    """The live governor for one scope plus the next event sequence."""

    governor: OnlineGovernor
    seq: int = 0
    native: NativeSession | None = None
    binding: Binding | None = None
    finalized: bool = False
    last_delivery_ids: tuple[str, ...] = ()


@dataclass
class _QueuedDelivery:
    message: str
    delivery_id: str
    turn: str | None
    lease: str | None = None


@dataclass
class _LeasedGuidance:
    delivery_id: str
    lease: str
    actor: str
    run_id: str
    session_id: str
    written_acked: bool = False
    host_applied_acked: bool = False
    model_visible_acked: bool = False
    pending_visible_event_id: str | None = None


class DshOnlineBridge:
    """Drive :class:`OnlineGovernor` from DSH native plugin payloads.

    One governor is kept per scope.  Every call is tracked by a
    :class:`CallKey` in one ``dict[CallKey, CallRecord]``; there is no global
    call-id set.  The post stage stores a transient observation only, and the
    frozen ``tools/result`` snapshot commits the result exactly once.
    """

    def __init__(
        self,
        *,
        ablation_arm: str | None = None,
        policy: OnlinePolicyConfig | None = None,
        topology_provider: TopologyFactProvider | None = None,
        ledger: TrajectoryLedger | None = None,
        audit_path: str | Path | None = None,
        enable_in_flight: bool = False,
    ) -> None:
        if policy is not None and ablation_arm is not None:
            explicit = parse_arm(ablation_arm)
            if policy.ablation_arm is not explicit:
                raise ValueError("arm_policy_conflict")
        self._policy = (
            policy if policy is not None else _policy_for_arm(ablation_arm)
        )
        # The theoretical host set is kept separately from the capabilities
        # this boundary actually offers.  The default path removes the
        # unproven in-flight control; an explicitly approved experiment may
        # opt in with the internal switch below.
        self._host_capabilities = DSH_NATIVE_CAPABILITIES
        self._enable_in_flight = bool(enable_in_flight)
        self._runtime_capabilities = (
            DSH_NATIVE_CAPABILITIES
            if self._enable_in_flight
            else _DSH_MAIN_CAPABILITIES
        )
        self._topology_provider = topology_provider
        self._ledger = (
            ledger
            if ledger is not None
            else TrajectoryLedger(
                task_id="dsh-online", harness=_HOST, model_id="unknown"
            )
        )
        self._audit_path = (
            Path(audit_path) if audit_path is not None else None
        )
        # Legacy test-only runtimes are keyed by session; bound runtimes are
        # keyed by the complete C32 scope tuple.
        self._runtimes: dict[str, _SessionRuntime] = {}
        self._scoped_runtimes: dict[
            tuple[str, str, str, str, int], _SessionRuntime
        ] = {}
        # One record per compound call key.  This replaces the three global
        # call-id sets and the separate live-call set.
        self._calls: dict[CallKey, CallRecord] = {}
        # The pre-stage prediction that may authorise an approved in-flight
        # experiment.  It is scope-keyed and cleared with its call.
        self._hits: dict[CallKey, DetectionHit] = {}
        # Guidance queue, one lease per ``agent/pre-step``.
        self.pending_contexts: dict[str, list[str]] = {}
        self._queue: dict[str, list[_QueuedDelivery]] = {}
        self._leases: dict[str, dict[str, str]] = {}
        self._guidance_leases: dict[
            str, dict[str, _LeasedGuidance]
        ] = {}
        # A finished scope is never finalized a second time, even after its
        # live state has been dropped.
        self._finished: set[str] = set()
        self._seen_replies: set[tuple[str, str, str]] = set()
        self._seen_users: set[tuple[str, str, str]] = set()
        self._delegated_prompts: dict[str, dict[str, Any]] = {}

    # -- public entry points ------------------------------------------------

    @property
    def runtime_capabilities(self) -> frozenset[str]:
        """The capabilities this bridge really offers to its governor."""

        return self._runtime_capabilities

    @property
    def live_calls(self) -> set[tuple[str, str, str]]:
        """Compatibility view of calls that are proposed but not terminal."""

        return {
            (key.session, key.run, key.call_id)
            for key, record in self._calls.items()
            if record.phase in {"proposed", "posted"}
        }

    def handle_event(self, data: Mapping[str, Any]) -> dict[str, Any]:
        """Parse, govern, and render one DSH native event.

        This is the single-process test entry.  Production traffic reaches
        :meth:`handle_bound` through the approved runner instead.
        """

        ev = parse_dsh_event(data)
        runtime = self._runtime_for(ev.session_id)
        seq = runtime.seq
        runtime.seq += 1
        return self._dispatch(runtime, ev, seq)

    def handle_bound(
        self, bound: Binding | NativeSession, data: Mapping[str, Any]
    ) -> Receipt:
        """Serve one C42 fact for one C32 binding and return a C31 receipt.

        A :class:`Binding` keeps the historical behaviour and opens the
        adapter's own session.  A :class:`NativeSession` handed over by the
        approved runner is the only source of identity, detection and
        confirmations: this path never opens or replaces a session.
        """

        binding, session = self._bound_identity(bound)
        if not isinstance(data, Mapping):
            raise TypeError("a DSH payload must be a mapping")
        if data.get("kind") == "ack":
            return self._handle_ack(bound, data)
        ev = parse_dsh_event(data)
        self._check_binding(binding, ev)
        runtime = self._runtime_for(
            ev.session_id, binding=binding, session=session
        )
        seq = runtime.seq
        runtime.seq += 1
        output = self._dispatch(runtime, ev, seq)
        return Receipt(
            seq=0,
            body=dict(output),
            delivery_ids=tuple(runtime.last_delivery_ids),
        )

    @staticmethod
    def _bound_identity(
        bound: Binding | NativeSession,
    ) -> tuple[Binding, NativeSession | None]:
        if isinstance(bound, NativeSession):
            return bound.binding, bound
        if isinstance(bound, Binding):
            return bound, None
        raise TypeError("bound must be a Binding or NativeSession")

    # -- binding and runtime ------------------------------------------------

    @staticmethod
    def _check_binding(binding: Binding, ev: DshEvent) -> None:
        host, run, session, actor, generation = binding.scope
        if host != _HOST:
            raise ValueError("foreign_host")
        if ev.session_id != session:
            raise ValueError("foreign_session")
        if ev.run_id != run:
            raise ValueError("foreign_run")
        if ev.generation != generation:
            raise ValueError("foreign_generation")
        if ev.agent_id and ev.agent_id != actor:
            raise ValueError("foreign_actor")

    def _runtime_for(
        self,
        session_id: str,
        *,
        binding: Binding | None = None,
        session: NativeSession | None = None,
    ) -> _SessionRuntime:
        if session is not None:
            if not isinstance(session, NativeSession):
                raise TypeError("session must be a NativeSession")
            binding = session.binding
            scope = binding.scope
            if scope[2] != session_id:
                raise ValueError("foreign_session")
            # The runner-owned object is authoritative: its declared
            # capabilities must already fit what this boundary really offers.
            # A mismatch is rejected before any event executes; narrowing it
            # would require reopening the session, which this path never does.
            unsupported = (
                frozenset(binding.capabilities) - self._runtime_capabilities
            )
            if unsupported:
                raise ValueError("capability_unavailable")
            runtime = self._scoped_runtimes.get(scope)
            if runtime is not None:
                if (
                    runtime.native is not None
                    and runtime.native is not session
                ):
                    # A different instance for a cached scope cannot silently
                    # replace or be reused as the one already observed.
                    raise ValueError("session_conflict")
                return runtime
            runtime = _SessionRuntime(
                governor=session.governor,
                native=session,
                binding=binding,
            )
            self._scoped_runtimes[scope] = runtime
            return runtime

        if binding is not None:
            scope = binding.scope
            runtime = self._scoped_runtimes.get(scope)
            if runtime is not None:
                return runtime
            capabilities = frozenset(binding.capabilities) & (
                self._runtime_capabilities
            )
            effective = replace(
                binding, capabilities=frozenset(capabilities)
            )
            native = open_session(
                effective, _graph_context(effective.path_platform)
            )
            runtime = _SessionRuntime(
                governor=native.governor,
                native=native,
                binding=effective,
            )
            self._scoped_runtimes[scope] = runtime
            return runtime

        runtime = self._runtimes.get(session_id)
        if runtime is not None:
            return runtime
        governor = OnlineGovernor(
            OnlineDetectionSession(
                _DIRECT_GRAPH_CONTEXT,
                session_id=session_id,
                policy=self._policy,
                detector=RQ1Detector(mode="structure-only"),
            ),
            policy=self._policy,
            host_capabilities=self._runtime_capabilities,
            balance=LightweightBalanceLoop(),
            ledger=self._ledger,
            topology_provider=self._topology_provider,
            audit_jsonl_path=self._audit_path,
            scope=(_HOST, "", session_id, _HOST, 0),
        )
        runtime = _SessionRuntime(governor=governor)
        self._runtimes[session_id] = runtime
        return runtime

    def _runtime_for_event(self, ev: DshEvent) -> _SessionRuntime | None:
        if ev.agent_id:
            key = (
                _HOST,
                ev.run_id,
                ev.session_id,
                ev.agent_id,
                ev.generation,
            )
            runtime = self._scoped_runtimes.get(key)
            if runtime is not None:
                return runtime
        candidates = [
            runtime
            for scope, runtime in self._scoped_runtimes.items()
            if scope[1] == ev.run_id
            and scope[2] == ev.session_id
            and scope[4] == ev.generation
        ]
        if len(candidates) == 1:
            return candidates[0]
        # The single-process test bridge has no binding; its runtime is the
        # one legacy governor of this session.
        return self._runtimes.get(ev.session_id)

    # -- dispatch -----------------------------------------------------------

    def _dispatch(
        self,
        runtime: _SessionRuntime,
        ev: DshEvent,
        seq: int,
    ) -> dict[str, Any]:
        runtime.last_delivery_ids = ()
        governor = runtime.governor
        if ev.event_name == "tools/pre-execute":
            self._apply_visible_denied(runtime, ev)
            self._apply_visible_guidance(runtime, ev)
            reasoning = (ev.raw or {}).get("reasoning")
            if isinstance(reasoning, str):
                governor.observe_model_reasoning(reasoning)
            step_calls = (ev.raw or {}).get("step_tool_calls")
            if isinstance(step_calls, int):
                governor.observe_step_size(
                    _decision_batch_id(ev.turn_id, ev.step_id), step_calls
                )
            return self._dispatch_pre(governor, ev, seq)
        if ev.event_name == "tools/post-execute":
            return self._dispatch_post(governor, ev, seq)
        if ev.event_name == "tools/result":
            return self._dispatch_result(governor, ev, seq)
        if ev.event_name == "tools/in-flight":
            return self._dispatch_in_flight(governor, ev, seq)
        if ev.event_name == "agent/pre-step":
            return self._dispatch_pre_step(runtime, ev)
        if ev.event_name == "agent/turn-end":
            return self._dispatch_turn_end(governor, ev)
        if ev.event_name == "user/message":
            return self._dispatch_user(runtime, ev, seq)
        if ev.event_name == "assistant/message":
            self._apply_visible_denied(runtime, ev)
            self._apply_visible_guidance(runtime, ev)
            return self._dispatch_reply(governor, ev, seq)
        if ev.event_name == "assistant/attempt":
            return {}
        if ev.event_name == "session/end":
            return self._dispatch_end(governor, ev)
        return {}

    # -- keys ---------------------------------------------------------------

    @staticmethod
    def _call_key(ev: DshEvent, *, actor: str = "") -> CallKey:
        if not ev.call_id:
            raise AgentAdapterContractError(
                _IDENTITY_MISSING_CODE, "a tool fact needs a call_id"
            )
        return CallKey(
            host=_HOST,
            run=ev.run_id,
            session=ev.session_id,
            actor=ev.agent_id or actor,
            generation=ev.generation,
            call_id=ev.call_id,
            attempt=ev.attempt_id or ev.call_id,
        )

    def _record_for(self, ev: DshEvent) -> tuple[CallKey, CallRecord]:
        runtime = self._runtime_for_event(ev)
        actor = (
            runtime.binding.scope[3]
            if runtime is not None and runtime.binding is not None
            else ""
        )
        key = self._call_key(ev, actor=actor)
        record = self._calls.get(key)
        if record is None:
            record = CallRecord()
            self._calls[key] = record
        return key, record

    # -- pre-execute --------------------------------------------------------

    def _dispatch_pre(
        self,
        governor: OnlineGovernor,
        ev: DshEvent,
        seq: int,
    ) -> dict[str, Any]:
        """The only interception point: deny with a reason, or allow."""

        key, record = self._record_for(ev)
        runtime = self._runtime_for_event(ev)
        platform = self._path_platform(runtime, ev=ev)

        def path_key(path: str | None) -> str | None:
            if path is None:
                return None
            # Preserve distinct relative or otherwise unprovable paths.
            return tool_path_key(path, path_platform=platform) or path

        request_key = _arguments_json(
            {
                "tool": ev.tool_name,
                "arguments": ev.tool_input,
                "platform": platform,
                "cwd": path_key(ev.cwd),
                "workspace_root": path_key(
                    _identity(ev.raw or {}, "workspace_root", "workspaceRoot")
                ),
                "isolated_work_root": path_key(
                    os.environ.get("RQ4_ISOLATED_WORK_ROOT")
                ),
            }
        )
        if record.output is not None and record.request_key == request_key:
            # The same proposal was replayed; never issue a second decision.
            return dict(record.output)
        if record.output is not None:
            # A different request under the same attempt is not a replay.
            # Let the governor isolate it; it can never inherit the first
            # decision or its delivery.
            record.output = None
            record.delivery_id = None
            record.invalid = True
            record.denied_reason = None
            record.denial_result_matched = False
            record.denial_result_event_id = None
            record.execution_contradicted = False
            record.pending_visible_event_id = None
            record.written_acked = False
            record.host_applied_acked = False
            record.unstarted_settled = False
            record.model_visible_event_id = None
        record.request_key = request_key
        record.pre_event = ev
        call, event = to_pending_call_and_event(ev, seq=seq)
        if runtime is not None and runtime.native is not None:
            decision = runtime.native.pre(
                turn=ev.turn_id,
                attempt=ev.attempt_id or key.call_id,
                call=call,
                event=event,
                facts=self._pre_facts(ev),
            )
        else:
            pre_facts = self._pre_facts(ev)
            decision = governor.handle_pre_tool_call(
                turn_id=ev.turn_id,
                attempt_id=ev.attempt_id or key.call_id,
                call=call,
                event=event,
                tool_name=ev.tool_name,
                tool_input=ev.tool_input,
                cwd=ev.cwd,
                is_final_deliverable=ev.is_final_deliverable,
                pre_proof=governor.build_pre_proof(
                    attempt_id=ev.attempt_id or key.call_id,
                    call=call,
                    facts=pre_facts,
                ),
                path_platform=platform,
            )
        if decision.allow_execution:
            record.phase = "proposed"
            record.provisional = ev
            record.delivery_id = (
                decision.payload.delivery_id
                if decision.payload is not None
                else None
            )
            if decision.hit is not None:
                self._hits[key] = decision.hit
            if decision.payload is not None:
                # An allow may still carry a reminder; it is leased at the
                # next pre-step, never written by the post stage.
                self._queue_once(ev, decision)
            output: dict[str, Any] = {"decision": "allow"}
            if record.delivery_id is not None:
                self._remember_delivery(ev, record.delivery_id)
        else:
            self._hits.pop(key, None)
            record.phase = "denied"
            record.provisional = None
            record.delivery_id = (
                decision.payload.delivery_id
                if decision.payload is not None
                else None
            )
            if record.delivery_id is not None:
                # The rendered denial is the whole output of this request;
                # record that flush as the written receipt.  Adoption still
                # needs the host/result evidence below.
                record.written_acked = self._ack(
                    runtime,
                    record.delivery_id,
                    "written",
                    event.event_id,
                )
                self._remember_delivery(ev, record.delivery_id)
            output = {
                "decision": "deny",
                "reason": _deny_reason(decision),
            }
            record.denied_reason = output["reason"]
        record.output = dict(output)
        validate_dsh_output(output)
        return output

    @staticmethod
    def _request_view(
        ev: DshEvent, record: CallRecord | None
    ) -> DshEvent:
        """Fill a post/result's missing request fields from the same pre.

        Real DSH terminal snapshots omit ``tool_input`` and ``cwd``; the
        frozen pre-execute snapshot is the only source of those request facts.
        The retained pre is used only when the compound call key and the turn
        both match, so a terminal can never inherit another session's, turn's,
        or call's request parameters.
        """

        pre = record.pre_event if record is not None else None
        if (
            pre is None
            or pre.turn_id != ev.turn_id
            or pre.call_id != ev.call_id
        ):
            return ev
        return replace(
            ev,
            tool_name=ev.tool_name or pre.tool_name,
            tool_input=(
                dict(ev.tool_input) if ev.tool_input else dict(pre.tool_input)
            ),
            cwd=ev.cwd or pre.cwd,
        )

    # -- post-execute / result ---------------------------------------------

    def _dispatch_post(
        self,
        governor: OnlineGovernor,
        ev: DshEvent,
        seq: int,
    ) -> dict[str, Any]:
        """Store the transient post observation; never settle the result."""

        _key, record = self._record_for(ev)
        if record.phase == "denied" or record.invalid:
            return {}
        if record.terminal is not None:
            return {}
        if record.provisional is None or record.phase == "proposed":
            record.provisional = ev
            record.phase = "posted"
        raw = getattr(ev, "raw", None)
        raw_map = raw if isinstance(raw, Mapping) else {}
        downstream_kind = raw_map.get("downstream_decision_kind", "accept")
        if downstream_kind is None:
            downstream_kind = "accept"
        downstream_has_value = bool(raw_map.get("downstream_has_value", False))
        if downstream_kind != "accept" or downstream_has_value:
            return {}
        policy = getattr(governor, "_policy", None)
        if not (
            bool(getattr(policy, "enable_post_execute_folding", False))
            or bool(
                getattr(
                    policy, "enable_exact_repeat_pointer_replacement", False
                )
            )
            or bool(
                getattr(policy, "enable_selective_append_narrowing", False)
            )
        ):
            return {}
        shaper = getattr(governor, "evaluate_post_execute_shaping", None)
        if not callable(shaper):
            return {}
        view = self._request_view(ev, record)
        exit_code = _extract_dsh_exit_code(ev)
        failed = bool(ev.is_error) or (
            exit_code is not None and exit_code != 0
        )
        output_text = _tool_output_text(ev.tool_output)
        low_tool = (view.tool_name or "").strip().casefold()
        if failed:
            return {}
        if low_tool in _DSH_FILE_READ_TOOLS:
            return {}
        if _is_dsh_multimodal_or_truncated(
            ev.tool_output,
            output_text,
            getattr(ev, "proof_facts", None),
        ):
            return {}
        shaping = shaper(
            turn_id=view.turn_id,
            attempt_id=view.attempt_id or view.call_id,
            call_id=view.call_id,
            tool_name=view.tool_name,
            tool_input=view.tool_input,
            output_text=output_text,
            is_error=failed,
            cwd=view.cwd,
            proof_facts=getattr(ev, "proof_facts", None),
        )
        if not isinstance(shaping, Mapping):
            return {}
        replacement = shaping.get("replacement_content")
        if not (isinstance(replacement, str) and replacement):
            return {}
        spill_path = shaping.get("spill_path")
        shaping_kind = str(shaping.get("shaping_kind") or "")
        if shaping_kind in {
            "deterministic_log_fold",
            "selective_append_narrowing",
        } and not (
            isinstance(spill_path, str)
            and spill_path
            and Path(spill_path).is_file()
        ):
            return {}
        if (
            isinstance(spill_path, str)
            and spill_path
            and not Path(spill_path).is_file()
        ):
            return {}
        output: dict[str, Any] = {
            "replacement_content": replacement,
            "shaping_kind": shaping_kind,
        }
        if isinstance(spill_path, str) and spill_path:
            output["spill_path"] = spill_path
        if exit_code is not None:
            output["exit_code"] = exit_code
        return output

    def _dispatch_result(
        self,
        governor: OnlineGovernor,
        ev: DshEvent,
        seq: int,
    ) -> dict[str, Any]:
        """Commit one frozen terminal snapshot exactly once."""

        key, record = self._record_for(ev)
        if ev.transient is True:
            # An interim streaming fragment is provisional only: the frozen
            # terminal snapshot alone commits the call exactly once.
            if (
                record.phase == "denied"
                or record.terminal is not None
                or record.invalid
            ):
                return {}
            record.provisional = ev
            if record.phase == "proposed":
                record.phase = "posted"
            return {}
        if record.phase == "denied":
            self._handle_denied_result(key, record, ev)
            record.phase = "cleared"
            record.terminal = ev
            record.provisional = None
            self._forget_call(key)
            return {}
        if record.terminal is not None:
            if record.terminal.is_error != ev.is_error:
                # Two conflicting terminals cannot settle the same call.
                record.invalid = True
                if (
                    record.denied_reason is not None
                    and not record.execution_contradicted
                    and self._execution_evidence(ev)
                ):
                    # Real execution evidence wins over a prior denial
                    # confirmation, regardless of terminal arrival order.
                    self._record_execution_contradiction(key, record, ev)
            return {}
        if record.invalid:
            return {}
        self._observe_result(
            governor, self._request_view(ev, record), seq, key.call_id, key=key
        )
        return {}

    def _handle_denied_result(
        self, key: CallKey, record: CallRecord, ev: DshEvent
    ) -> None:
        """Settle a refusal only from explicit rejection evidence."""

        runtime = self._runtime_for_event(ev)
        if runtime is None:
            return
        if self._execution_evidence(ev):
            # The call really ran: hand the counter-evidence to C6 instead
            # of counting a refusal that the host did not honour.
            self._record_execution_contradiction(key, record, ev)
            return
        reason = record.denied_reason
        if reason is not None and self._result_matches_denial_reason(
            ev, reason
        ):
            record.denial_result_matched = True
            record.denial_result_event_id = ev.event_id
            self._confirm_denied_stages(
                key,
                record,
                runtime,
                model_visible_event_id=record.pending_visible_event_id,
            )
            return
        # A generic error is not proof that our refusal was adopted: it must
        # not record host_applied, settle the attempt, or become model-visible.
        record.pending_visible_event_id = None

    def _record_execution_contradiction(
        self, key: CallKey, record: CallRecord, ev: DshEvent
    ) -> None:
        record.execution_contradicted = True
        record.pending_visible_event_id = None
        runtime = self._runtime_for_event(ev)
        if runtime is not None:
            runtime.governor.observe_start(
                attempt_id=key.attempt,
                evidence_id=ev.event_id,
            )

    def _confirm_denied_stages(
        self,
        key: CallKey,
        record: CallRecord,
        runtime: _SessionRuntime,
        *,
        model_visible_event_id: str | None = None,
    ) -> None:
        """Confirm a proven refusal in written -> applied -> visible order."""

        if (
            not record.written_acked
            or not record.denial_result_matched
            or record.execution_contradicted
            or record.invalid
        ):
            return
        result_event_id = record.denial_result_event_id
        delivery_id = record.delivery_id
        if result_event_id is None or delivery_id is None:
            return
        if not record.unstarted_settled:
            if not runtime.governor.settle_unstarted(
                attempt_id=key.attempt,
                reason="host_denied",
                evidence_id=result_event_id,
            ):
                # Without proven non-execution neither host adoption nor
                # model visibility may advance.
                return
            record.unstarted_settled = True
        if record.execution_contradicted or record.invalid:
            return
        if not record.host_applied_acked:
            if self._ack(
                runtime,
                delivery_id,
                "host_applied",
                result_event_id,
            ):
                record.host_applied_acked = True
        if (
            model_visible_event_id is not None
            and record.model_visible_event_id is None
            and record.host_applied_acked
        ):
            if self._ack(
                runtime,
                delivery_id,
                "model_visible",
                model_visible_event_id,
            ):
                record.model_visible_event_id = model_visible_event_id

    def _apply_visible_denied(
        self, runtime: _SessionRuntime, ev: DshEvent
    ) -> None:
        """Apply the plugin's real model-visibility evidence."""

        for call_id in ev.visible_denied_call_ids:
            found = self._find_denied_record(runtime, ev, call_id)
            if found is None:
                continue
            key, record = found
            if (
                record.execution_contradicted
                or record.invalid
                or record.model_visible_event_id is not None
            ):
                continue
            if record.denial_result_matched:
                self._confirm_denied_stages(
                    key,
                    record,
                    runtime,
                    model_visible_event_id=ev.event_id,
                )
            elif record.terminal is None:
                if record.pending_visible_event_id is None:
                    record.pending_visible_event_id = ev.event_id

    def _apply_visible_guidance(
        self, runtime: _SessionRuntime, ev: DshEvent
    ) -> None:
        """Apply the plugin's real guidance model-visibility evidence."""

        for delivery_id in ev.visible_guidance_delivery_ids:
            record = self._find_leased_guidance(runtime, ev, delivery_id)
            if record is None or record.model_visible_acked:
                continue
            if record.host_applied_acked:
                self._confirm_guidance_model_visible(
                    runtime, record, ev.event_id
                )
            elif record.pending_visible_event_id is None:
                record.pending_visible_event_id = ev.event_id

    def _confirm_guidance_host_applied(
        self,
        runtime: _SessionRuntime,
        ev: DshEvent,
        lease: str,
    ) -> None:
        """Confirm host adoption only for an active leased guidance echo."""

        record = self._guidance_leases.get(ev.session_id, {}).get(lease)
        if record is None or record.lease != lease:
            return
        if record.session_id != ev.session_id or record.run_id != ev.run_id:
            return
        if record.actor != self._scope_actor(runtime, ev):
            return
        if record.host_applied_acked:
            return
        if not record.written_acked:
            if not self._ack(
                runtime, record.delivery_id, "written", ev.event_id
            ):
                return
            record.written_acked = True
        if not self._ack(
            runtime, record.delivery_id, "host_applied", ev.event_id
        ):
            return
        record.host_applied_acked = True
        pending = record.pending_visible_event_id
        if pending is not None and not record.model_visible_acked:
            self._confirm_guidance_model_visible(runtime, record, pending)

    def _confirm_guidance_model_visible(
        self,
        runtime: _SessionRuntime,
        record: _LeasedGuidance,
        evidence_id: str,
    ) -> None:
        if (
            record.model_visible_acked
            or not record.written_acked
            or not record.host_applied_acked
        ):
            return
        if self._ack(runtime, record.delivery_id, "model_visible", evidence_id):
            record.model_visible_acked = True
            record.pending_visible_event_id = None

    def _find_leased_guidance(
        self,
        runtime: _SessionRuntime | None,
        ev: DshEvent,
        delivery_id: str,
    ) -> _LeasedGuidance | None:
        actor = self._scope_actor(runtime, ev)
        if ev.agent_id and actor == "":
            return None
        matches = [
            record
            for record in self._guidance_leases.get(
                ev.session_id, {}
            ).values()
            if record.delivery_id == delivery_id
            and record.session_id == ev.session_id
            and record.run_id == ev.run_id
            and record.actor == actor
        ]
        if len(matches) != 1:
            return None
        return matches[0]

    @staticmethod
    def _scope_actor(
        runtime: _SessionRuntime | None, ev: DshEvent
    ) -> str:
        binding_actor = (
            runtime.binding.scope[3]
            if runtime is not None and runtime.binding is not None
            else ""
        )
        if ev.agent_id and binding_actor and ev.agent_id != binding_actor:
            return ""
        return ev.agent_id or binding_actor

    def _find_denied_record(
        self,
        runtime: _SessionRuntime | None,
        ev: DshEvent,
        call_id: str,
    ) -> tuple[CallKey, CallRecord] | None:
        binding_actor = (
            runtime.binding.scope[3]
            if runtime is not None and runtime.binding is not None
            else ""
        )
        if ev.agent_id and binding_actor and ev.agent_id != binding_actor:
            return None
        actor = ev.agent_id or binding_actor
        matches = [
            (key, record)
            for key, record in self._calls.items()
            if key.host == _HOST
            and key.session == ev.session_id
            and key.run == ev.run_id
            and key.actor == actor
            and key.generation == ev.generation
            and key.call_id == call_id
            and record.delivery_id is not None
            and record.denied_reason is not None
        ]
        if len(matches) != 1:
            return None
        return matches[0]

    @classmethod
    def _result_matches_denial_reason(
        cls, ev: DshEvent, reason: str
    ) -> bool:
        if not ev.is_error:
            return False
        expected = {reason, f"Error: {reason}"}
        for text in cls._error_text_candidates(ev.tool_output):
            if text in expected or text.strip() in expected:
                return True
        return False

    @classmethod
    def _error_text_candidates(cls, value: object) -> list[str]:
        """Only real error text and ``type: text`` content blocks match."""

        if isinstance(value, str):
            return [value]
        if isinstance(value, Mapping):
            found: list[str] = []
            error = value.get("error")
            if isinstance(error, str):
                found.append(error)
            content = value.get("content")
            if isinstance(content, str):
                found.append(content)
            elif isinstance(content, (list, tuple)):
                for block in content:
                    if (
                        isinstance(block, Mapping)
                        and block.get("type") == "text"
                        and isinstance(block.get("text"), str)
                    ):
                        found.append(block["text"])
            if (
                value.get("type") == "text"
                and isinstance(value.get("text"), str)
            ):
                found.append(value["text"])
            return found
        if isinstance(value, (list, tuple)):
            found = []
            for block in value:
                if (
                    isinstance(block, Mapping)
                    and block.get("type") == "text"
                    and isinstance(block.get("text"), str)
                ):
                    found.append(block["text"])
            return found
        return []

    def _observe_result(
        self,
        governor: OnlineGovernor,
        ev: DshEvent,
        seq: int,
        call_id: str,
        *,
        key: CallKey | None = None,
    ) -> None:
        """Observe a real execution result through C32/C6 exactly once."""

        runtime = self._runtime_for_event(ev)
        event = to_post_result_event(ev, seq=seq)
        mutated = self._mutated_paths(ev, seq, runtime=runtime)
        exit_code = _extract_dsh_exit_code(ev)
        failed = bool(ev.is_error) or (exit_code is not None and exit_code != 0)
        facts: dict[str, object] = {}
        if ev.proof_facts:
            facts.update(ev.proof_facts)
        facts["attempt"] = ev.attempt_id or call_id
        facts["call_succeeded"] = not failed
        facts["mutated_paths"] = mutated
        facts["tool_name"] = ev.tool_name
        facts["tool_input"] = ev.tool_input
        facts["cwd"] = ev.cwd
        if exit_code is not None:
            facts["exit_code"] = exit_code
        if runtime is not None and runtime.native is not None:
            decisions = runtime.native.post(
                turn=ev.turn_id, event=event, facts=facts
            )
        else:
            decisions = governor.handle_post_tool_result(
                turn_id=ev.turn_id,
                event=event,
                mutated_paths=mutated,
                call_succeeded=not failed,
                tool_name=ev.tool_name or None,
                tool_input=ev.tool_input,
                cwd=ev.cwd,
                path_platform=self._path_platform(runtime, ev=ev),
                proof_facts=dict(facts),
            )
        record_key = key if key is not None else self._call_key(ev)
        record = self._calls.get(record_key)
        if record is None:
            record = CallRecord()
            self._calls[record_key] = record
        record.phase = "observed"
        record.terminal = ev
        record.provisional = None
        self._forget_call(record_key)
        self._queue_decisions(ev.session_id, decisions, turn=ev.turn_id)

    def _forget_call(self, key: CallKey) -> None:
        record = self._calls.get(key)
        if record is None:
            return
        self._hits.pop(key, None)
        if record.phase in {"proposed", "posted"}:
            record.phase = "abandoned"
        record.provisional = None

    # -- in-flight ----------------------------------------------------------

    def _dispatch_in_flight(
        self,
        governor: OnlineGovernor,
        ev: DshEvent,
        seq: int,
    ) -> dict[str, Any]:
        """The default path has no proven exclusive handle: always a no-op."""

        if not self._enable_in_flight:
            return {"decision": "noop"}
        key, record = self._record_for(ev)
        if (
            ev.natural_completed
            or record.terminal is not None
            or record.phase in {"observed", "denied", "cleared"}
        ):
            self._forget_call(key)
            return {"decision": "noop"}
        if not ev.has_live_handle:
            return {"decision": "noop"}
        # The explicit internal experiment may only cancel a proposal whose
        # prediction is still live; the hit is never rebuilt from a partial
        # event.
        hit = self._hits.get(key)
        if hit is None:
            return {"decision": "noop"}
        decision = governor.evaluate_in_flight_cancel(
            turn_id=ev.turn_id,
            call_id=key.call_id,
            hit=hit,
            has_live_handle=True,
        )
        if decision.action is InterventionAction.CANCEL_IN_FLIGHT:
            self._forget_call(key)
            return {
                "decision": "cancel",
                "call_id": key.call_id,
                "run_id": ev.run_id,
            }
        self._queue_decisions(ev.session_id, [decision], turn=ev.turn_id)
        return {"decision": "noop"}

    # -- context injection --------------------------------------------------

    def _collect_inherited_constraints(
        self, ev: DshEvent
    ) -> tuple[str, ...]:
        collected: list[str] = []
        seen: set[str] = set()

        def _add(raw: object) -> None:
            text = " ".join(str(raw or "").split()).strip()
            if not text:
                return
            key = text.casefold()
            if key not in seen:
                seen.add(key)
                collected.append(text[:120])

        raw = ev.raw if isinstance(ev.raw, Mapping) else {}
        raw_inherited = raw.get("inherited_constraints")
        if isinstance(raw_inherited, (list, tuple)):
            for item in raw_inherited:
                _add(item)
        if ev.parent_session_id:
            parent_runtime = self._runtime_for_event_any(ev.parent_session_id)
            if parent_runtime is not None:
                parent_gov = parent_runtime.governor
                parent_staged = getattr(parent_gov, "_staged_levers", None)
                if parent_staged is not None:
                    for item in getattr(parent_staged, "constraints", ()) or ():
                        _add(item)
                active_bans_fn = getattr(parent_gov, "active_standing_bans", None)
                if callable(active_bans_fn):
                    try:
                        for ban in active_bans_fn() or ():
                            quote = getattr(ban, "quote", None)
                            if isinstance(quote, str) and quote.strip():
                                _add(quote)
                    except Exception:  # noqa: BLE001 - best effort
                        pass
        return tuple(collected)

    def _collect_inherited_bans(self, ev: DshEvent) -> tuple[object, ...]:
        if not ev.parent_session_id:
            return ()
        parent_runtime = self._runtimes.get(ev.parent_session_id)
        if parent_runtime is None:
            return ()
        active_bans_fn = getattr(
            parent_runtime.governor, "active_standing_bans", None
        )
        if not callable(active_bans_fn):
            return ()
        try:
            return tuple(active_bans_fn() or ())
        except Exception:  # noqa: BLE001 - best effort
            return ()

    def _maybe_ingest_delegated_prompt(
        self,
        runtime: _SessionRuntime,
        ev: DshEvent,
    ) -> bool:
        raw = ev.raw or {}
        if not has_dsh_delegation_marker(raw):
            return False
        if is_dsh_synthetic_message(raw):
            return True
        actor = self._scope_actor(runtime, ev)
        has_distinct_parent_session = bool(
            ev.parent_session_id
            and ev.parent_session_id.strip()
            and ev.parent_session_id.strip() != ev.session_id
        )
        governor = runtime.governor
        staged = getattr(governor, "_staged_levers", None)
        has_human_goal = bool(
            staged is not None
            and getattr(staged, "latest_user_message", "")
            and not getattr(staged, "is_subagent", False)
        )
        if (not actor or actor.casefold() == "main") and (
            not has_distinct_parent_session or has_human_goal
        ):
            return True
        delegated_text = ev.delegated_prompt or ev.visible_text
        if not delegated_text or ev.session_id in self._delegated_prompts:
            return True
        turn = ev.turn_id or ev.message_id or ev.event_id or "0"
        identity = (
            ev.session_id,
            turn,
            ev.message_id or ev.event_id,
        )
        if identity in self._seen_users:
            return True
        self._seen_users.add(identity)
        inherited_constraints = self._collect_inherited_constraints(ev)
        inherited_bans = self._collect_inherited_bans(ev)
        self._delegated_prompts[ev.session_id] = {
            "prompt": delegated_text,
            "parent_session_id": ev.parent_session_id,
            "message_id": ev.message_id or ev.event_id,
            "origin": ev.origin or "delegated_prompt",
            "turn_id": turn,
            "inherited_constraints": list(inherited_constraints),
        }
        binder = getattr(staged, "bind_delegated_prompt", None)
        if callable(binder):
            # SessionManager may already have bound this prompt with parent constraints.
            if not getattr(staged, "delegated_prompt", ""):
                binder(
                    delegated_text,
                    inherited_constraints=inherited_constraints,
                )
        else:
            setter = getattr(governor, "set_delegated_request", None)
            if callable(setter):
                setter(delegated_text)
            elif staged is not None:
                if getattr(staged, "_request", "") == "":
                    staged.begin_request(delegated_text)
                else:
                    staged.set_request(delegated_text)
        inheritor = getattr(governor, "inherit_parent_bans", None)
        if callable(inheritor) and inherited_bans:
            inheritor(
                inherited_bans,
                parent_constraints=inherited_constraints,
            )
        return True

    def _dispatch_pre_step(
        self,
        runtime: _SessionRuntime,
        ev: DshEvent,
    ) -> dict[str, Any]:
        """Lease exactly one queued reminder for this real pre-step."""

        self._maybe_ingest_delegated_prompt(runtime, ev)
        queue = self._queue.get(ev.session_id, [])
        if not queue:
            self.pending_contexts[ev.session_id] = []
            return {}
        entry = queue[0]
        self._queue[ev.session_id] = queue[1:]
        self.pending_contexts[ev.session_id] = [
            item.message for item in self._queue[ev.session_id]
        ]
        lease = f"dsh-lease:{entry.delivery_id}:{ev.session_id}"
        entry.lease = lease
        self._leases.setdefault(ev.session_id, {})[lease] = entry.delivery_id
        output = {
            "additionalContexts": [entry.message],
            "lease": lease,
            "delivery_id": entry.delivery_id,
        }
        validate_dsh_output(output)
        if (
            entry.message.strip()
            and lease.strip()
            and entry.delivery_id.strip()
        ):
            self._guidance_leases.setdefault(ev.session_id, {})[
                lease
            ] = _LeasedGuidance(
                delivery_id=entry.delivery_id,
                lease=lease,
                actor=self._scope_actor(runtime, ev),
                run_id=ev.run_id,
                session_id=ev.session_id,
                written_acked=False,
            )
        return output

    def _queue_decisions(
        self,
        session_id: str,
        decisions: list[GovernanceDecision],
        *,
        turn: str | None = None,
    ) -> int:
        queued = 0
        for decision in decisions:
            if self._queue_once_header_only(session_id, decision, turn=turn):
                queued += 1
        return queued

    def _queue_once(
        self, ev: DshEvent, decision: GovernanceDecision
    ) -> bool:
        return self._queue_once_header_only(
            ev.session_id, decision, turn=ev.turn_id
        )

    def _queue_once_header_only(
        self,
        session_id: str,
        decision: GovernanceDecision,
        *,
        turn: str | None,
    ) -> bool:
        payload = decision.payload
        if payload is None or payload.action not in _DELIVERY_ACTIONS:
            return False
        message = payload.message.strip()
        if not message:
            return False
        delivery_id = payload.delivery_id
        if any(
            item.delivery_id == delivery_id
            for item in self._queue.get(session_id, [])
        ):
            return False
        runtime = self._runtime_for_event_any(session_id)
        if runtime is not None and runtime.native is not None:
            if not runtime.native.queue_once(decision):
                return False
        self._queue.setdefault(session_id, []).append(
            _QueuedDelivery(
                message=message, delivery_id=delivery_id, turn=turn
            )
        )
        self.pending_contexts[session_id] = [
            item.message for item in self._queue[session_id]
        ]
        return True

    def _runtime_for_event_any(
        self, session_id: str
    ) -> _SessionRuntime | None:
        runtime = self._runtimes.get(session_id)
        if runtime is not None:
            return runtime
        candidates = [
            runtime
            for scope, runtime in self._scoped_runtimes.items()
            if scope[2] == session_id
        ]
        if len(candidates) == 1:
            return candidates[0]
        return None

    # -- session lifecycle --------------------------------------------------

    def _dispatch_turn_end(
        self,
        governor: OnlineGovernor,
        ev: DshEvent,
    ) -> dict[str, Any]:
        """Settle the real turn and expire its undelivered leases."""

        runtime = self._runtime_for_event(ev)
        if runtime is not None and runtime.native is not None:
            decisions = runtime.native.boundary(
                turn=ev.turn_id, kind="turn_end"
            )
        else:
            decisions = governor.handle_turn_end(turn_id=ev.turn_id)
        self._expire_turn(ev.session_id, ev.turn_id)
        self._queue_decisions(
            ev.session_id, decisions, turn=ev.turn_id
        )
        return {}

    def _expire_turn(self, session_id: str, turn: str) -> None:
        queue = self._queue.get(session_id, [])
        kept = [item for item in queue if item.turn != turn]
        self._queue[session_id] = kept
        self.pending_contexts[session_id] = [
            item.message for item in kept
        ]

    def _dispatch_user(
        self,
        runtime: _SessionRuntime,
        ev: DshEvent,
        seq: int,
    ) -> dict[str, Any]:
        if ev.message_id and ev.message_id.startswith(_GUIDANCE_MESSAGE_PREFIX):
            lease = ev.message_id[len(_GUIDANCE_MESSAGE_PREFIX):]
            if lease.strip():
                self._confirm_guidance_host_applied(runtime, ev, lease)
            return {}
        if ev.event_id.startswith(_GUIDANCE_MESSAGE_PREFIX) or (
            ev.visible_text or ""
        ).lstrip().startswith(_GUIDANCE_MESSAGE_PREFIX):
            return {}
        if self._maybe_ingest_delegated_prompt(runtime, ev):
            return {}
        # A human origin must never override a conflicting source or role.
        raw = ev.raw or {}
        for marker in (
            ev.origin,
            ev.role,
            raw.get("origin"),
            raw.get("message_origin"),
            raw.get("messageOrigin"),
            raw.get("source"),
        ):
            if isinstance(marker, str) and marker.strip().casefold() not in (
                "", "human", "user"
            ):
                return {}
        governor = runtime.governor
        event = self._message_event(ev, seq=seq, kind="user")
        turn = ev.turn_id or ev.message_id or ev.event_id or "0"
        if runtime.native is not None:
            runtime.native.boundary(
                turn=turn, kind="user", event=event
            )
        elif event.visible_text is not None:
            identity = (
                ev.session_id,
                turn,
                ev.message_id or ev.event_id,
            )
            if identity in self._seen_users:
                return {}
            self._seen_users.add(identity)
            governor.handle_lifecycle_event(event)
        return {}

    def _dispatch_reply(
        self,
        governor: OnlineGovernor,
        ev: DshEvent,
        seq: int,
    ) -> dict[str, Any]:
        event = self._message_event(ev, seq=seq, kind="assistant")
        turn = ev.turn_id or ev.message_id or ev.event_id or "0"
        runtime = self._runtime_for_event(ev)
        if runtime is not None and runtime.native is not None:
            decisions = runtime.native.boundary(
                turn=turn, kind="reply", event=event
            )
        else:
            identity = (
                ev.session_id,
                turn,
                ev.message_id or ev.event_id,
            )
            if identity in self._seen_replies:
                return {}
            self._seen_replies.add(identity)
            decisions = governor.handle_assistant_reply(
                turn_id=turn, event=event
            )
        self._queue_decisions(
            ev.session_id, decisions, turn=turn
        )
        return {}

    @staticmethod
    def _message_event(
        ev: DshEvent, *, seq: int, kind: str
    ) -> ReplayEvent:
        role = ev.role or kind
        return ReplayEvent(
            event_id=ev.event_id,
            trace_id=ev.session_id,
            order_key=(seq * 2,),
            kind="message",
            role=role,
            origin=ev.origin or role,
            content=ev.visible_text,
            visible_text=ev.visible_text,
            source_ref={
                "host": _HOST,
                "message_id": ev.message_id or ev.event_id,
                "kind": kind,
                "attempt": ev.attempt_id,
            },
        )

    def _dispatch_end(
        self,
        governor: OnlineGovernor,
        ev: DshEvent,
    ) -> dict[str, Any]:
        """Finish the scope once, drain its queue and drop every handle."""

        if ev.session_id in self._finished:
            return {"finalized": True}
        self._finished.add(ev.session_id)
        runtime = self._runtime_for_event(ev)
        if runtime is None:
            runtime = self._runtime_for(ev.session_id)
        if runtime.finalized:
            return {"finalized": True}
        runtime.finalized = True
        if runtime.native is not None:
            _result, summary = runtime.native.finish()
        else:
            _result, summary = governor.finalize()
        body = {
            "finalized": True,
            "summary": self._summary_payload(summary),
        }
        self._clear_session(ev.session_id)
        return body

    @staticmethod
    def _summary_payload(summary: object) -> dict[str, Any]:
        if summary is None:
            return {
                "usage_known": False,
                "model_id": "unknown",
                "main_attempt_count": 0,
            }
        main = getattr(summary, "main_usage", None)
        return {
            "usage_known": bool(getattr(main, "usage_known", False)),
            "model_id": getattr(summary, "model_id", "") or "unknown",
            "main_attempt_count": int(
                getattr(summary, "main_attempt_count", 0) or 0
            ),
            "unknown_usage_attempts": int(
                getattr(summary, "unknown_usage_attempts", 0) or 0
            ),
        }

    def _clear_session(self, session_id: str) -> None:
        self._runtimes.pop(session_id, None)
        for scope in [
            scope
            for scope in self._scoped_runtimes
            if scope[2] == session_id
        ]:
            self._scoped_runtimes.pop(scope, None)
        self._calls = {
            key: record
            for key, record in self._calls.items()
            if key.session != session_id
        }
        self._hits = {
            key: hit
            for key, hit in self._hits.items()
            if key.session != session_id
        }
        self.pending_contexts[session_id] = []
        self._queue[session_id] = []
        self._leases.pop(session_id, None)
        self._guidance_leases.pop(session_id, None)
        self._delegated_prompts.pop(session_id, None)

    # -- ack ----------------------------------------------------------------

    def _handle_ack(
        self, bound: Binding | NativeSession, data: Mapping[str, Any]
    ) -> Receipt:
        binding, session = self._bound_identity(bound)
        delivery_id = _identity(data, "delivery_id")
        stage = _identity(data, "stage")
        evidence_id = _identity(data, "evidence_id")
        session_id = _identity(data, "session_id")
        if delivery_id is None or stage is None or evidence_id is None:
            raise AgentAdapterContractError(
                _IDENTITY_MISSING_CODE,
                "an ack needs delivery_id, stage and evidence_id",
            )
        if session_id is not None and session_id != binding.scope[2]:
            raise ValueError("foreign_session")
        run_id = _identity(data, "run_id", "run")
        if run_id is not None and run_id != binding.scope[1]:
            raise ValueError("foreign_run")
        actor = _identity(data, "actor", "agent_id", "agent")
        if actor is not None and actor != binding.scope[3]:
            raise ValueError("foreign_actor")
        runtime = self._runtime_for(
            binding.scope[2], binding=binding, session=session
        )
        accepted = self._ack(runtime, delivery_id, stage, evidence_id)
        return Receipt(
            seq=0,
            body={
                "ack": accepted,
                "delivery_id": delivery_id,
                "stage": stage,
            },
            delivery_ids=(),
        )

    def _ack(
        self,
        runtime: _SessionRuntime | None,
        delivery_id: str,
        stage: str,
        evidence_id: str,
    ) -> bool:
        if stage not in {"written", "host_applied", "model_visible"}:
            return False
        if runtime is not None and runtime.native is not None:
            return runtime.native.ack(
                delivery_id, stage=stage, evidence_id=evidence_id
            )
        if runtime is not None:
            return runtime.governor.ack(
                delivery_id, stage=stage, evidence_id=evidence_id
            )
        return False

    def _remember_delivery(self, ev: DshEvent, delivery_id: str) -> None:
        runtime = self._runtime_for_event(ev)
        if runtime is None:
            return
        runtime.last_delivery_ids = tuple(
            dict.fromkeys((*runtime.last_delivery_ids, delivery_id))
        )

    # -- small helpers ------------------------------------------------------

    @staticmethod
    def _path_platform(
        runtime: _SessionRuntime | None,
        *,
        ev: DshEvent | None = None,
    ) -> str:
        if runtime is not None and runtime.binding is not None:
            platform = runtime.binding.path_platform
            if platform in {"windows", "posix"}:
                return platform
        return _infer_path_platform(
            ev.cwd if ev is not None else None,
            ev.tool_input if ev is not None else None,
        )

    @staticmethod
    def _extract_edit_pairs_for_proof(
        tool_name: str, tool_input: Mapping[str, Any]
    ) -> list[tuple[str, str, bool]] | None:
        command = str(tool_input.get("command", "")).strip().casefold()
        if command not in {"", "str_replace", "replace"}:
            return None
        low_name = (tool_name or "").strip().casefold()
        if not (
            low_name in {"edit", "edit_file", "multiedit", "str_replace_editor"}
            or low_name.startswith("str_replace")
        ):
            return None

        def _one_pair(mapping: Mapping[str, Any]) -> tuple[str, str, bool] | None:
            old_val: object = None
            for key in ("old_string", "old_str", "oldText", "old"):
                if key in mapping:
                    old_val = mapping.get(key)
                    break
            new_val: object = None
            for key in ("new_string", "new_str", "newText", "new"):
                if key in mapping:
                    new_val = mapping.get(key)
                    break
            if not isinstance(old_val, str) or not old_val:
                return None
            if not isinstance(new_val, str):
                return None
            raw_replace_all = mapping.get("replace_all", False)
            if not isinstance(raw_replace_all, bool):
                return None
            return old_val, new_val, raw_replace_all

        raw_edits = tool_input.get("edits")
        if low_name == "multiedit" or raw_edits is not None:
            if not isinstance(raw_edits, Sequence) or isinstance(
                raw_edits, (str, bytes, bytearray)
            ) or not raw_edits:
                return None
            pairs: list[tuple[str, str, bool]] = []
            for item in raw_edits:
                if not isinstance(item, Mapping):
                    return None
                pair = _one_pair(item)
                if pair is None:
                    return None
                pairs.append(pair)
            return pairs
        pair = _one_pair(tool_input)
        return [pair] if pair is not None else None

    @classmethod
    def _pre_facts(cls, ev: DshEvent) -> dict[str, object]:
        facts: dict[str, object] = {}
        if ev.proof_facts:
            proof_facts = dict(ev.proof_facts)
            raw_flags = proof_facts.get("flags")
            if isinstance(raw_flags, Mapping):
                flags = dict(raw_flags)
                # A trusted successful producer is not a failure retry.  The
                # proof index still checks the producer's recorded status; a
                # real deterministic failure therefore cannot pass with
                # these conservative success defaults.
                for name in (
                    "transient_fault",
                    "deterministic_failure",
                    "direct_feedback",
                    "diagnostics_equivalent",
                ):
                    flags.setdefault(name, False)
                proof_facts["flags"] = flags
            noop = proof_facts.get("noop_write_proof")
            if isinstance(noop, Mapping):
                form = noop.get("form")
                low_name = (ev.tool_name or "").strip().casefold()
                if form == "same_strings":
                    pairs = cls._extract_edit_pairs_for_proof(
                        ev.tool_name, ev.tool_input
                    )
                    if not pairs or not all(old == new for old, new, _ in pairs):
                        proof_facts.pop("noop_write_proof", None)
                elif form == "same_content":
                    if low_name in {"write", "write_file", "create_file"}:
                        if not any(
                            isinstance(ev.tool_input.get(k), str)
                            for k in ("content", "text", "new_content", "file_text")
                        ):
                            proof_facts.pop("noop_write_proof", None)
                    elif not cls._extract_edit_pairs_for_proof(
                        ev.tool_name, ev.tool_input
                    ):
                        proof_facts.pop("noop_write_proof", None)
                else:
                    proof_facts.pop("noop_write_proof", None)
            infeasible = proof_facts.get("infeasible_edit_proof")
            if isinstance(infeasible, Mapping):
                if not cls._extract_edit_pairs_for_proof(
                    ev.tool_name, ev.tool_input
                ):
                    proof_facts.pop("infeasible_edit_proof", None)
            facts.update(proof_facts)
        # Never allow caller-supplied proof_facts to overwrite real tool inputs
        # or request identity fields.
        facts["tool_name"] = ev.tool_name
        facts["tool_input"] = ev.tool_input
        facts["cwd"] = ev.cwd
        facts["attempt"] = ev.attempt_id or (ev.call_id or "")
        if ev.is_final_deliverable is not None:
            facts["is_final_deliverable"] = ev.is_final_deliverable
        return facts

    def _mutated_paths(
        self,
        ev: DshEvent,
        seq: int,
        *,
        runtime: _SessionRuntime | None = None,
    ) -> tuple[str, ...] | None:
        """Derive the write scope from the request and the trusted result."""

        from src.engine.detection.redundancy.online_governor import (
            is_proven_readonly_shell,
        )

        if is_proven_readonly_shell(ev.tool_name, ev.tool_input):
            return ()
        call, event = to_pending_call_and_event(ev, seq=seq)
        platform = self._path_platform(runtime, ev=ev)
        adapted = _adapt_dsh_live(
            call,
            event,
            trace_context={**_LIVE_TRACE_CONTEXT, "path_platform": platform},
        )
        targets = adapted.write_targets
        if targets is None:
            return None
        paths: list[str] = [path for path in targets if path]
        if not ev.is_error:
            extra = _reported_path(ev.tool_output)
            if extra is not None and extra not in paths:
                paths.append(extra)
        return tuple(paths)

    @staticmethod
    def _execution_evidence(ev: DshEvent) -> bool:
        if ev.is_error:
            return False
        if ev.tool_output is None:
            return False
        return bool(_tool_output_text(ev.tool_output).strip())



def _reported_path(output: object) -> str | None:
    if isinstance(output, Mapping):
        for key in ("path", "file_path", "filePath"):
            value = output.get(key)
            if isinstance(value, str) and value.strip():
                return value
    return None
