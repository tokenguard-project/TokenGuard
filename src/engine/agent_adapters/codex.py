"""Pure-native online boundary for Codex 0.160.0 hooks.

Codex 0.160.0 exposes a native hook channel whose wire contract is narrower
than Claude's, and the Rust output parser is strict about it.  This adapter is
deliberately thin: it translates Codex's native hook JSON into the shared
online records, drives :class:`OnlineGovernor`, and translates the resulting
decision back into the only output shapes that parser accepts.

Three pinned facts shape this module (``output_parser.rs`` L431-439 and the
hook schema):

* The channel can deny a ``PreToolUse`` call and can carry
  ``additionalContext`` guidance, so ``pre_tool_deny`` and ``prompt_context``
  are the whole capability set; there is no in-flight cancel channel.
* ``PreToolUse`` output must not carry ``continue: false`` and a ``deny`` must
  carry a non-blank ``permissionDecisionReason``.
* ``PostToolUse`` output must not carry ``updatedMCPToolOutput``; the parser
  rejects it outright.  ``permissionDecision: allow`` is likewise unsupported,
  so guidance is expressed only through ``additionalContext``.

Each hook invocation is a fresh CLI process.  An optional ``state_dir`` keeps
the session's native event stream in JSONL, so a new bridge instance can
replay the same events and recover the detection graph and the balance
persistence chain.  Only ``PreToolUse`` and post-result events are replayed:
turn boundaries do not change balance state.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from src.engine.agent_adapters.contracts import AgentAdapterContractError
from src.engine.agent_adapters.native_session import (
    Binding,
    NativeSession,
    open_session,
)
from src.engine.balance.lightweight_loop import LightweightBalanceLoop
from src.engine.balance.online_proof import PreProof, canonical_request_digest
from src.engine.detection.redundancy.online_engine import OnlineDetectionSession
from src.engine.detection.redundancy.online_governor import (
    GovernanceDecision,
    OnlineGovernor,
)
from src.engine.detection.redundancy.online_policy import (
    InterventionAction,
    OnlinePolicyConfig,
    parse_arm,
    trusted_reference,
)
from src.engine.detection.redundancy.request_detection import RQ1Detector
from src.engine.modeling.graph.direct_agent import (
    DirectGraphContext,
    DirectGraphDialect,
)
from src.engine.modeling.observation.actions import adapt_call
from src.engine.modeling.observation.records import PendingCall, ReplayEvent

if TYPE_CHECKING:  # pragma: no cover - typing only, no runtime harness import
    from src.harness.receipt_store import Receipt

__all__ = [
    "CODEX_NATIVE_CAPABILITIES",
    "CodexHookEvent",
    "CodexOnlineHookBridge",
    "canonical_hook_tool",
    "parse_codex_hook_payload",
    "render_codex_hook_output",
    "side_observation_key",
    "to_pending_call_and_event",
    "to_post_result_event",
    "validate_codex_0160_output",
]

# The pure-native hook channel: a PreToolUse decision can deny the call, and
# prompt context can reach the conversation as additionalContext.
CODEX_NATIVE_CAPABILITIES = frozenset({"pre_tool_deny", "prompt_context"})

_RESULT_EVENTS = frozenset({"PostToolUse"})

# Native inbound hook names actually emitted by the Codex host.  Neither
# pinned version emits ``PostToolUseFailure`` (a failure arrives as a
# ``PostToolUse`` whose ``tool_response`` is an error), so an inbound payload
# carrying it is a fabricated event rather than a native one.
_NATIVE_TOOL_EVENTS = frozenset({"PreToolUse", "PostToolUse"})
_NATIVE_INPUT_EVENTS = frozenset(
    {
        "PreToolUse",
        "PostToolUse",
        "Stop",
        "SessionEnd",
        "SessionStart",
        "Interrupt",
        "UserPromptSubmit",
        "PreCompact",
        "PostCompact",
        "SubagentStart",
        "SubagentStop",
    }
)

# A full compaction is host-completed only after ``PostCompact``.  ``trigger``
# is the one closed enum the native schema defines; any other value (and any
# missing required field) is refused rather than coerced.  ``transcript_path``
# is required by the rust-v0.160.0 schema but explicitly nullable: its value
# may be a string *or* ``null``, never another JSON type.
_COMPACT_TRIGGERS = frozenset({"manual", "auto"})
_POST_COMPACT_REQUIRED = ("turn_id", "cwd", "model")

_OUTPUT_FORBIDDEN_CODE = "CODEX_0160_OUTPUT_FORBIDDEN"
_UPDATED_MCP_OUTPUT_KEY = "updatedMCPToolOutput"

# A live Codex hook event has no recorded trace, so the shared call adaptation
# is told which recorded dialect it is looking at.  ``adapt_call`` only uses
# the family to pick Codex's tool semantics; the path platform decides whether
# a path key is case-folded the same way the balance loop does it.
_LIVE_TRACE_CONTEXT: Mapping[str, Any] = {
    "source": "github",
    "channel": "codex-native-hook",
    "dialect": "entire-codex",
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


def _adapt_codex_live(
    call: PendingCall,
    request_event: ReplayEvent | None,
    *,
    path_platform: str | None = None,
) -> Any:
    platform = (
        path_platform
        if path_platform in {"windows", "posix"}
        else _infer_path_platform(
            request_event.cwd if request_event is not None else None,
            call.arguments,
        )
    )
    return adapt_call(
        call,
        {**_LIVE_TRACE_CONTEXT, "path_platform": platform},
        cwd=request_event.cwd if request_event is not None else None,
    )

def _graph_context(path_platform: str | None = None) -> DirectGraphContext:
    explicit_platform = (
        path_platform if path_platform in {"windows", "posix"} else None
    )
    return DirectGraphContext(
        # The empty prefix keeps ``tool-execution:<session>:<call>`` identical to
        # the id the detector projects for a live pending call.
        dialect=DirectGraphDialect(
            node_prefix="",
            source_ref_type="codex_hook",
            tool_call_ref_type="codex_tool_use",
            edge_prefix="RQ4",
        ),
        project_tool=lambda *args, **kwargs: _reject_project_tool(),
        scoped_action_key=lambda session_id, run_id, agent_id, call_id: (
            f"{session_id}:{call_id}"
        ),
        adapt_call=lambda call, request_event: _adapt_codex_live(
            call, request_event, path_platform=explicit_platform
        ),
    )


_DIRECT_GRAPH_CONTEXT = _graph_context()


def _reject_project_tool() -> Any:
    raise NotImplementedError("live graphs adapt calls directly")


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


_KNOWN_HOOK_EVENTS = frozenset(
    {
        "PreToolUse",
        "PostToolUse",
        "Stop",
        "SessionEnd",
        "SessionStart",
        "Interrupt",
    }
)

# Generic top-level fields the Codex host can decode on any event.
_COMMON_OUTPUT_FIELDS = frozenset(
    {"continue", "stopReason", "suppressOutput", "systemMessage"}
)
# Legacy top-level decision channel (``decision`` + ``reason``).
_LEGACY_DECISION_FIELDS = frozenset({"decision", "reason"})
_HOOK_SPECIFIC_OUTPUT_FIELD = "hookSpecificOutput"

# The top-level object is closed per event: an unknown or misspelt key is a
# hard-gate breach rather than something the host would silently ignore.
# ``Stop`` and ``SessionEnd`` deliberately have no ``hookSpecificOutput`` slot.
_TOP_LEVEL_FIELDS: Mapping[str, frozenset[str]] = {
    "PreToolUse": (
        _COMMON_OUTPUT_FIELDS
        | _LEGACY_DECISION_FIELDS
        | {_HOOK_SPECIFIC_OUTPUT_FIELD}
    ),
    "PostToolUse": (
        _COMMON_OUTPUT_FIELDS
        | _LEGACY_DECISION_FIELDS
        | {_HOOK_SPECIFIC_OUTPUT_FIELD}
    ),
    "Stop": _COMMON_OUTPUT_FIELDS | _LEGACY_DECISION_FIELDS,
    # SessionEnd, SessionStart, and Interrupt are rendered as empty objects.
    "SessionEnd": frozenset(),
    "SessionStart": frozenset(),
    "Interrupt": frozenset(),
}

# The nested ``hookSpecificOutput`` object is closed per event as well.  A
# result event may only add model-visible context; it cannot decide, rewrite
# the input, or replace the result.
_PRE_SPECIFIC_FIELDS = frozenset(
    {
        "hookEventName",
        "permissionDecision",
        "permissionDecisionReason",
        "updatedInput",
        "additionalContext",
    }
)
_POST_SPECIFIC_FIELDS = frozenset({"hookEventName", "additionalContext"})

_BOOL_FIELDS = ("continue", "suppressOutput")
_STRING_FIELDS = ("stopReason", "systemMessage", "decision", "reason")


def _forbid(message: str) -> NoReturn:
    raise AgentAdapterContractError(_OUTPUT_FORBIDDEN_CODE, message)


def _validate_field_types(payload: Mapping[str, Any]) -> None:
    """Exact scalar types; stringly-typed booleans are a hard-gate breach."""

    for key in _BOOL_FIELDS:
        if key in payload and not isinstance(payload[key], bool):
            _forbid(f"{key} must be a boolean")
    for key in _STRING_FIELDS:
        if key in payload and not isinstance(payload[key], str):
            _forbid(f"{key} must be a string")


def _validate_closed_fields(
    payload: Mapping[str, Any], allowed: frozenset[str], *, where: str
) -> None:
    unknown = sorted(set(payload) - allowed)
    if unknown:
        _forbid(f"unknown {where} field(s): {unknown}")


def _validate_legacy_decision(
    payload: Mapping[str, Any], *, event: str
) -> None:
    """The old top-level ``decision``/``reason`` channel.

    Only ``decision=block`` with a non-blank ``reason`` is meaningful; an
    ``approve`` value and a reason without a block decision are refused.
    """

    if "decision" in payload:
        if payload["decision"] != "block":
            _forbid(
                f"{event} only supports decision=block, "
                f"not {payload['decision']!r}"
            )
        if _non_blank(payload.get("reason")) is None:
            _forbid("decision=block needs a non-blank reason")
        return
    if "reason" in payload:
        _forbid(f"{event} output has a reason without decision=block")


def _validate_specific_event_name(
    specific: Mapping[str, Any], *, event: str
) -> None:
    if specific.get("hookEventName") != event:
        _forbid(f"nested hookEventName must be {event}")


def _validate_pre_tool_use(payload: Mapping[str, Any]) -> None:
    if payload.get("continue") is False:
        _forbid("PreToolUse output must not set continue:false")
    if _non_blank(payload.get("stopReason")) is not None:
        _forbid("PreToolUse output must not set a non-blank stopReason")
    if payload.get("suppressOutput") is True:
        _forbid("PreToolUse output must not set suppressOutput:true")

    _validate_legacy_decision(payload, event="PreToolUse")

    if _HOOK_SPECIFIC_OUTPUT_FIELD not in payload:
        return
    specific = payload[_HOOK_SPECIFIC_OUTPUT_FIELD]
    if not isinstance(specific, Mapping):
        _forbid("hookSpecificOutput must be a mapping")
    _validate_closed_fields(
        specific, _PRE_SPECIFIC_FIELDS, where="hookSpecificOutput"
    )
    _validate_specific_event_name(specific, event="PreToolUse")
    if "permissionDecisionReason" in specific and not isinstance(
        specific["permissionDecisionReason"], str
    ):
        _forbid("permissionDecisionReason must be a string")
    if "additionalContext" in specific and not isinstance(
        specific["additionalContext"], str
    ):
        _forbid("additionalContext must be a string")

    if "permissionDecision" not in specific:
        # A reason or an input rewrite is only meaningful with a decision.
        if "permissionDecisionReason" in specific:
            _forbid("permissionDecisionReason needs a permissionDecision")
        if "updatedInput" in specific:
            _forbid("updatedInput needs permissionDecision:allow")
        return

    decision = specific["permissionDecision"]
    if not isinstance(decision, str) or decision not in {"allow", "deny"}:
        _forbid("permissionDecision must be allow or deny; ask is unsupported")
    if decision == "deny":
        if _non_blank(specific.get("permissionDecisionReason")) is None:
            _forbid("a deny needs a non-blank permissionDecisionReason")
        if "updatedInput" in specific:
            _forbid("updatedInput is only valid with permissionDecision:allow")
        return
    # ``allow`` must replace the input with a non-empty object.
    if "updatedInput" not in specific:
        _forbid("permissionDecision:allow needs an updatedInput value")
    updated = specific["updatedInput"]
    if not isinstance(updated, Mapping) or not updated:
        _forbid(
            "permissionDecision:allow needs a non-empty updatedInput object"
        )


def _validate_post_tool_result(
    payload: Mapping[str, Any], *, event: str
) -> None:
    if payload.get("suppressOutput") is True:
        _forbid(f"{event} output must not set suppressOutput:true")
    _validate_legacy_decision(payload, event=event)

    if _HOOK_SPECIFIC_OUTPUT_FIELD not in payload:
        return
    specific = payload[_HOOK_SPECIFIC_OUTPUT_FIELD]
    if not isinstance(specific, Mapping):
        _forbid("hookSpecificOutput must be a mapping")
    _validate_closed_fields(
        specific, _POST_SPECIFIC_FIELDS, where="hookSpecificOutput"
    )
    _validate_specific_event_name(specific, event=event)
    if "additionalContext" in specific and not isinstance(
        specific["additionalContext"], str
    ):
        _forbid("additionalContext must be a string")


def _validate_stop(payload: Mapping[str, Any]) -> None:
    # ``hookSpecificOutput`` is already refused by the closed top-level set.
    _validate_legacy_decision(payload, event="Stop")


def validate_codex_0160_output(
    payload: Mapping[str, Any], *, hook_event_name: str
) -> None:
    """Reject any output shape the Codex 0.160.0 parser would refuse.

    Validation is event-level and closed.  The top-level object and the
    nested ``hookSpecificOutput`` may only carry the fields that event
    defines, every bool/string field must have the exact type and casing, and
    a nested ``hookEventName`` must equal *hook_event_name*.

    ``PreToolUse`` can deny, allow with a rewritten input, or carry context;
    it can never stop the turn (``continue:false`` / ``stopReason``) or hide
    output.  A result event carries context only and cannot replace the
    result.  ``Stop`` accepts the generic fields plus a legacy
    ``decision=block`` with a reason, and ``SessionEnd`` is the empty object.

    ``updatedMCPToolOutput`` is additionally refused by the product hard gate
    even where the wire schema could decode it; that prohibition is kept
    separate from the host-decodable field set above.

    Violations raise :class:`AgentAdapterContractError` with a stable code so
    the caller can tell a hard-gate breach from a rendering bug.
    """

    if not isinstance(payload, Mapping):
        _forbid("the hook output must be a mapping")
    if hook_event_name not in _KNOWN_HOOK_EVENTS:
        _forbid(f"unknown hook event {hook_event_name!r}")
    # Product hard gate, separate from the per-event wire schema: the pinned
    # Codex parser rejects this field outright.
    if _contains_key(payload, _UPDATED_MCP_OUTPUT_KEY):
        _forbid(
            "updatedMCPToolOutput is rejected by the Codex 0.160.0 parser"
        )

    _validate_closed_fields(
        payload,
        _TOP_LEVEL_FIELDS[hook_event_name],
        where="top-level output",
    )
    _validate_field_types(payload)

    if hook_event_name == "PreToolUse":
        _validate_pre_tool_use(payload)
    elif hook_event_name in _RESULT_EVENTS:
        _validate_post_tool_result(payload, event=hook_event_name)
    elif hook_event_name == "Stop":
        _validate_stop(payload)



@dataclass(frozen=True)
class CodexHookEvent:
    """One Codex native hook payload, reduced to the fields we drive.

    ``tool_input`` and ``tool_response`` keep their decoded JSON value exactly
    as the host sent it.  A non-object input is *not* rewritten to ``{}`` and
    flagged valid: it is preserved verbatim and its ``argument_status`` is
    ``invalid_json`` so the shared layer can distinguish "no arguments" from
    "arguments we could not parse".  ``references`` carries the nullable
    identifiers a host may send (thread/request/attempt and message ids)
    without inventing any missing one.
    """

    hook_event_name: str
    session_id: str
    turn_id: str
    call_id: str | None
    tool_name: str
    tool_input: Any
    tool_response: Any
    cwd: str | None
    is_error: bool
    agent: str | None = None
    model: str | None = None
    permission_mode: str | None = None
    last_assistant_message: str | None = None
    trigger: str | None = None
    references: Mapping[str, Any] = field(default_factory=dict)


_REFERENCE_KEYS = (
    "thread_id",
    "request_id",
    "attempt_number",
    "message_id",
    "prompt_id",
    "event_id",
    "prompt",
    "user_prompt",
    "text",
    "subagent_id",
    "parent_session_id",
)


def _json_value(value: Any) -> Any:
    """Keep a JSON value losslessly; only mappings become plain dicts."""

    if isinstance(value, Mapping):
        return dict(value)
    return value


def _arguments_mapping(value: Any) -> dict[str, Any] | None:
    return dict(value) if isinstance(value, Mapping) else None


def _argument_status(value: Any) -> str:
    return "valid" if isinstance(value, Mapping) else "invalid_json"


def _arguments_json(value: Any) -> str:
    try:
        return json.dumps(
            _json_value(value), ensure_ascii=False, sort_keys=True, default=str
        )
    except (TypeError, ValueError):
        return str(value)


def _batch_id_from(data: Mapping[str, Any]) -> str | None:
    """Return a real non-blank decision batch id, never fabricating one.

    The legacy ``batch_id`` alias is accepted only at the top level, where
    the runner/gateway is authoritative.  Under ``references`` only the
    normalized ``decision_batch_id`` is read; an unverified nested
    ``references.batch_id`` on a raw host payload is never trusted.
    """

    batch_id = _non_blank(data.get("decision_batch_id")) or _non_blank(
        data.get("batch_id")
    )
    if batch_id is not None:
        return batch_id
    nested = data.get("references")
    if isinstance(nested, Mapping):
        return _non_blank(nested.get("decision_batch_id"))
    return None


def _references(data: Mapping[str, Any]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for key in _REFERENCE_KEYS:
        if key in data and data[key] is not None:
            found[key] = data[key]
    batch_id = _batch_id_from(data)
    if batch_id is not None:
        found["decision_batch_id"] = batch_id
    return found


def side_observation_key(ev: CodexHookEvent) -> tuple[str, str, int] | None:
    """The 0.171 side-observation identity, or ``None`` when absent.

    A retry is paired by ``thread_id`` + ``request_id`` + a positive
    ``attempt_number``.  The internal ``lifecycle_id`` is deliberately never
    read here: it is a host bookkeeping field, not metering identity.
    """

    refs = ev.references
    thread_id = refs.get("thread_id")
    request_id = refs.get("request_id")
    attempt_number = refs.get("attempt_number")
    if not isinstance(thread_id, str) or not thread_id:
        return None
    if not isinstance(request_id, str) or not request_id:
        return None
    if (
        isinstance(attempt_number, bool)
        or not isinstance(attempt_number, int)
        or attempt_number < 1
    ):
        return None
    return thread_id, request_id, attempt_number


def parse_codex_hook_payload(data: Mapping[str, Any]) -> CodexHookEvent:
    """Parse one *native* Codex hook object without inventing identities.

    The native boundary is strict: only a real hook event name is accepted,
    and ``event`` / ``call_id`` aliases are rejected (they are internal test
    inputs, never part of the wire contract).  A tool event must carry a
    ``turn_id``, ``tool_use_id``, ``tool_name`` and ``tool_input``; a post
    event must additionally carry ``tool_response``.  ``PostToolUseFailure``
    is not emitted by either pinned version and is refused outright.
    """

    if not isinstance(data, Mapping):
        raise TypeError("a Codex hook payload must be a mapping")
    hook_event_name = _non_blank(data.get("hook_event_name"))
    if hook_event_name is None:
        raise ValueError("Codex hook payload has no hook_event_name")
    if hook_event_name not in _NATIVE_INPUT_EVENTS:
        raise ValueError(
            f"unsupported native Codex hook event {hook_event_name!r}"
        )
    session_id = _non_blank(data.get("session_id"))
    if session_id is None:
        raise ValueError("Codex hook payload has no session_id")

    turn_id = _non_blank(data.get("turn_id")) or session_id
    call_id: str | None = None
    tool_name = ""
    tool_input: Any = None
    tool_response: Any = None
    if hook_event_name in _NATIVE_TOOL_EVENTS:
        if _non_blank(data.get("turn_id")) is None:
            raise ValueError("a tool event must carry a turn_id")
        call_id = _non_blank(data.get("tool_use_id"))
        if call_id is None:
            raise ValueError("a tool event must carry a tool_use_id")
        explicit_name = _non_blank(data.get("tool_name"))
        if explicit_name is None:
            raise ValueError("a tool event must carry a tool_name")
        tool_name = explicit_name
        if "tool_input" not in data:
            raise ValueError("a tool event must carry a tool_input")
        tool_input = _json_value(data.get("tool_input"))
        if hook_event_name == "PostToolUse":
            if "tool_response" not in data:
                raise ValueError(
                    "a PostToolUse event must carry a tool_response"
                )
            tool_response = _json_value(data.get("tool_response"))

    trigger: str | None = None
    if hook_event_name == "PostCompact":
        # Only the host's own completion event may clear earlier results, and
        # it is accepted solely in its native shape.  The full-compaction
        # schema has no per-result loss descriptor, so none is ever read.
        for field_name in _POST_COMPACT_REQUIRED:
            if _non_blank(data.get(field_name)) is None:
                raise ValueError(
                    f"a PostCompact event must carry {field_name}"
                )
        # ``transcript_path`` is mandatory by name but nullable by value: the
        # host may omit the path availability yet still report a real
        # completion, so only the *type* is constrained.
        if "transcript_path" not in data:
            raise ValueError(
                "a PostCompact event must carry transcript_path"
            )
        transcript_path = data.get("transcript_path")
        if transcript_path is not None and not isinstance(
            transcript_path, str
        ):
            raise ValueError(
                "a PostCompact transcript_path must be a string or null"
            )
        trigger = _non_blank(data.get("trigger"))
        if trigger not in _COMPACT_TRIGGERS:
            raise ValueError(
                "a PostCompact event must carry trigger=manual|auto"
            )

    is_error = data.get("is_error") is True
    if isinstance(tool_response, Mapping) and tool_response.get("is_error") is True:
        is_error = True
    return CodexHookEvent(
        hook_event_name=hook_event_name,
        session_id=session_id,
        turn_id=turn_id,
        call_id=call_id,
        tool_name=tool_name,
        tool_input=tool_input,
        tool_response=tool_response,
        cwd=_non_blank(data.get("cwd")),
        is_error=is_error,
        agent=_non_blank(data.get("agent")),
        model=_non_blank(data.get("model")),
        permission_mode=_non_blank(data.get("permission_mode")),
        last_assistant_message=_non_blank(data.get("last_assistant_message")),
        trigger=trigger,
        references=_references(data),
    )


def canonical_hook_tool(
    name: str, args: Mapping[str, Any]
) -> tuple[str, dict[str, Any]]:
    """Normalise only a native ``Bash`` call with a real command string.

    A ``Bash`` call whose ``command`` is a non-empty string is the same
    operation the recorded ``exec_command`` dialect calls ``shell_command``,
    so it is projected under that canonical name and its command field.  Every
    other field is preserved and every other tool is returned unchanged; a
    missing, blank or non-string command is *not* rewritten.
    """

    values = dict(args) if isinstance(args, Mapping) else {}
    if isinstance(name, str) and name.casefold() == "bash":
        command = values.get("command")
        if isinstance(command, str) and command.strip():
            return "shell_command", values
    return name, values


def _source_ref(ev: CodexHookEvent, call_id: str) -> dict[str, Any]:
    """The original native identity, never the canonical projection."""

    ref: dict[str, Any] = {
        "host": "codex",
        "tool_name": ev.tool_name,
        "tool_use_id": call_id,
        "arguments_sha256": hashlib.sha256(
            _arguments_json(ev.tool_input).encode("utf-8")
        ).hexdigest(),
    }
    for key, value in ev.references.items():
        ref[str(key)] = value
    if ev.agent is not None:
        ref["agent"] = ev.agent
    if ev.model is not None:
        ref["model"] = ev.model
    return ref


def _native_projection(
    ev: CodexHookEvent,
) -> tuple[str, dict[str, Any] | None, str, str]:
    """Return ``(canonical_name, canonical_args, raw_json, status)``."""

    raw_json = _arguments_json(ev.tool_input)
    status = _argument_status(ev.tool_input)
    values = _arguments_mapping(ev.tool_input)
    if values is None:
        return ev.tool_name, None, raw_json, status
    name, canonical = canonical_hook_tool(ev.tool_name, values)
    return name, canonical, raw_json, status


def to_pending_call_and_event(
    ev: CodexHookEvent, *, seq: int
) -> tuple[PendingCall, ReplayEvent]:
    """Project one PreToolUse event as the shared pending-call pair.

    The graph projection uses the canonical tool identity so a ``Bash`` call
    and the equivalent ``exec_command`` call are the same operation.  The
    original native name, id and argument digest stay in ``source_ref``.
    """

    call_id = ev.call_id or f"codex-call-{seq}"
    tool_name, arguments, arguments_raw, status = _native_projection(ev)
    ref = _source_ref(ev, call_id)
    batch_id = _non_blank(ev.references.get("decision_batch_id"))
    call = PendingCall(
        trace_id=ev.session_id,
        call_id=call_id,
        original_call_id=None,
        message_index=seq,
        call_index=0,
        tool_name_raw=tool_name,
        arguments_raw=arguments_raw,
        arguments=arguments,
        argument_status=status,
        source_ref=ref,
        batch_id=batch_id,
    )
    event = ReplayEvent(
        event_id=f"codex:{ev.session_id}:{call_id}:call",
        trace_id=ev.session_id,
        order_key=(seq * 2,),
        kind="tool_call",
        call_id=call_id,
        tool_name_raw=tool_name,
        arguments_raw=arguments_raw,
        arguments=arguments,
        argument_status=status,
        cwd=ev.cwd,
        source_ref=ref,
        batch_id=batch_id,
    )
    return call, event


def _tool_response_text(response: object) -> str:
    if response is None:
        return ""
    if isinstance(response, str):
        return response
    if isinstance(response, Mapping):
        parts = [
            str(response[key])
            for key in ("content", "stdout", "output", "error")
            if isinstance(response.get(key), str)
        ]
        if parts:
            return "\n".join(parts)
    try:
        return json.dumps(response, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(response)


# The pinned rust-v0.160.0 ``core/src/tools/context.rs:520`` prefixes an
# oversized tool output with this fixed native notice.  Only that exact header,
# at the very start of the transport text, proves the observation was cut; a
# body that merely quotes the phrase must never be re-labelled.
_NATIVE_TRUNCATION_HEADER = re.compile(
    r"\A[ \t\r\n]*Warning: truncated output \(original token count: \d+\)"
)

# The pinned rust-v0.160.0 unified-exec head/tail buffer keeps a non-empty head
# and tail and drops one whole line in between, formatted as
# ``... <N> bytes omitted ...`` (``head_tail_buffer.rs:106`` /
# ``unified_exec/mod.rs:231``).  ``core/src/tools/context.rs:501`` can put the
# same marker at the start of the body.  Only a standalone line with a
# *positive* byte count is the native marker: an inline quotation, a malformed
# line or a zero count is ordinary output.
_NATIVE_BYTE_OMISSION_LINE = re.compile(
    r"(?m)^\.\.\. [1-9][0-9]* bytes omitted \.\.\.\r?$"
)


def _natively_truncated(text: str) -> bool:
    """True only for Codex 0.160.0's own fixed truncation header."""

    return bool(_NATIVE_TRUNCATION_HEADER.match(text))


def _bash_byte_omission(ev: CodexHookEvent) -> bool:
    """True only for a native Bash string carrying the head/tail marker line.

    The byte-omission line is a unified-exec/Bash signal.  It is read only
    from a plain-string ``tool_response`` of a ``Bash`` call, never from a
    structured wrapper or another tool's output, so this adapter-specific
    marker cannot re-label an unrelated observation.
    """

    if not isinstance(ev.tool_name, str) or ev.tool_name.casefold() != "bash":
        return False
    if not isinstance(ev.tool_response, str):
        return False
    return bool(_NATIVE_BYTE_OMISSION_LINE.search(ev.tool_response))


def _classify_post_result(ev: CodexHookEvent) -> tuple[str, str]:
    """Separate success, approval refusal and execution failure.

    A success whose transport output carries the pinned native truncation
    notice still completed: it keeps ``success`` but is reported with the
    model's existing incomplete result status (``truncated``), so downstream
    evidence never treats the cut content as a complete observation.  The
    same conservative rule covers a native Bash body with the unified-exec
    byte-omission line.  A refusal or execution failure keeps its own semantics
    regardless of either notice.
    """

    response = ev.tool_response
    if isinstance(response, Mapping):
        if response.get("denied") is True or response.get("approved") is False:
            return "denied", "complete"
        if response.get("is_error") is True:
            return "error", "error"
    if ev.is_error:
        return "error", "error"
    text = _tool_response_text(response)
    if _natively_truncated(text) or _bash_byte_omission(ev):
        return "success", "truncated"
    return "success", "complete"


def to_post_result_event(ev: CodexHookEvent, *, seq: int) -> ReplayEvent:
    """Project one PostToolUse event as a result event.

    The result keeps the same canonical identity and native ``source_ref`` as
    the pending call it settles, so the governor can pair them by the real
    ``tool_use_id``.
    """

    call_id = ev.call_id or f"codex-call-{seq}"
    tool_name, arguments, arguments_raw, status = _native_projection(ev)
    status_name, result_status = _classify_post_result(ev)
    # A native structured refusal is a complete notification, not an
    # observation: the host read nothing, so neither the JSON wrapper nor an
    # embedded stdout/content is an execution body.  Only the refusal status
    # proves anything here; carrying text would let the graph mistake it for a
    # real same-path read and mask the genuine prior success.
    content = (
        None if status_name == "denied" else _tool_response_text(ev.tool_response)
    )
    return ReplayEvent(
        event_id=f"codex:{ev.session_id}:{call_id}:result",
        trace_id=ev.session_id,
        order_key=(seq * 2 + 1,),
        kind="tool_result",
        call_id=call_id,
        tool_name_raw=tool_name,
        content=content,
        arguments=arguments,
        arguments_raw=arguments_raw,
        argument_status=status,
        status=status_name,
        result_status=result_status,
        cwd=ev.cwd,
        source_ref=_source_ref(ev, call_id),
        batch_id=_non_blank(ev.references.get("decision_batch_id")),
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


def render_codex_hook_output(
    decision: GovernanceDecision | None, *, hook_event_name: str
) -> dict[str, Any]:
    """Render one governance decision as Codex 0.160.0's native hook JSON.

    ``PreToolUse`` may deny or allow-with-guidance.  A guidance-only answer
    never sets ``permissionDecision: allow`` -- that shape is unsupported by
    the pinned parser -- and post-result events carry guidance through
    ``additionalContext`` only.  ``Stop`` renders an actionable decision as
    the legacy ``decision=block`` channel with its reason.  Every output
    passes the hard-gate validator before it leaves this function.
    """

    output: dict[str, Any] = {}
    if hook_event_name == "PreToolUse":
        if decision is not None and not decision.allow_execution:
            output = {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": _deny_reason(decision),
                }
            }
        elif (
            decision is not None
            and decision.payload is not None
            and decision.payload.action
            in {InterventionAction.REMIND_POST, InterventionAction.GUIDE_POST}
        ):
            message = _payload_message(decision)
            if message is not None:
                output = {
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "additionalContext": message,
                    }
                }
    elif hook_event_name in _RESULT_EVENTS:
        message = _payload_message(decision) if decision is not None else None
        if message is not None:
            output = {
                "hookSpecificOutput": {
                    "hookEventName": hook_event_name,
                    "additionalContext": message,
                }
            }
    elif hook_event_name == "Stop":
        if decision is not None:
            if not decision.allow_execution:
                output = {
                    "decision": "block",
                    "reason": _deny_reason(decision),
                }
            elif (
                decision.payload is not None
                and decision.payload.action
                in {InterventionAction.REMIND_POST, InterventionAction.GUIDE_POST}
            ):
                message = _payload_message(decision)
                if message is not None:
                    output = {"decision": "block", "reason": message}

    validate_codex_0160_output(output, hook_event_name=hook_event_name)
    return output


def _output_delivers(output: Mapping[str, Any]) -> bool:
    specific = output.get("hookSpecificOutput")
    if isinstance(specific, Mapping):
        if _non_blank(specific.get("additionalContext")) is not None:
            return True
        if specific.get("permissionDecision") == "deny":
            return True
    if (
        output.get("decision") == "block"
        and _non_blank(output.get("reason")) is not None
    ):
        return True
    return _non_blank(output.get("stopReason")) is not None


def _rendered_delivery_text(
    decision: GovernanceDecision, *, hook_event_name: str
) -> str | None:
    """Return the rendered text surface a Codex hook output actually carries."""

    rendered = render_codex_hook_output(decision, hook_event_name=hook_event_name)
    specific = rendered.get("hookSpecificOutput")
    if isinstance(specific, Mapping):
        for key in ("permissionDecisionReason", "additionalContext"):
            text = _non_blank(specific.get(key))
            if text is not None:
                return text.strip()
        return None
    if rendered.get("decision") == "block":
        reason = _non_blank(rendered.get("reason"))
        if reason is not None:
            return reason.strip()
    text = _non_blank(rendered.get("stopReason"))
    return text.strip() if text is not None else None


def _policy_for_arm(name: str | None) -> OnlinePolicyConfig:
    """Build the policy through C2; only a missing name defaults to FULL."""

    return OnlinePolicyConfig(ablation_arm=parse_arm(name))


def _platform() -> str:
    return "windows" if os.name == "nt" else "posix"


@dataclass
class _SessionRuntime:
    """The live governor for one session plus the next event sequence."""

    governor: OnlineGovernor
    seq: int = 0
    session: NativeSession | None = None
    scope: tuple[str, str, str, str, int] = ("codex", "local", "", "main", 0)
    attempts: dict[str, dict[str, Any]] = field(default_factory=dict)
    path_platform: str | None = None


class CodexOnlineHookBridge:
    """Drive :class:`OnlineGovernor` from native Codex hook payloads.

    ``handle_native_payload`` is the legacy in-process entry: it owns a
    structure-only governor for one process and never replays a historical
    stream.  ``handle_bound`` is the C32 entry: it opens one
    :class:`NativeSession` per ``Binding``, so identity, facts, receipts and
    the trajectory ledger all come from the approved runner.  Neither path
    ever widens the Codex 0.160.0 native capability set.
    """

    def __init__(
        self,
        *,
        state_dir: str | Path | None = None,
        ablation_arm: str | None = None,
    ) -> None:
        # ``state_dir`` is retained for call-site compatibility; session state
        # is owned by the C32 runner, never replayed from a legacy JSONL file.
        self._state_dir = Path(state_dir) if state_dir is not None else None
        self._policy = _policy_for_arm(ablation_arm)
        self._host_capabilities = CODEX_NATIVE_CAPABILITIES
        self._runtimes: dict[str, _SessionRuntime] = {}
        self._bound: dict[tuple[Any, ...], _SessionRuntime] = {}

    # -- legacy in-process entry -------------------------------------------

    def handle_native_payload(
        self, data: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Parse and govern one native payload without durable state."""

        ev = parse_codex_hook_payload(data)
        runtime = self._runtime_for(ev.session_id)
        seq = runtime.seq
        runtime.seq += 1
        return self._dispatch(runtime, ev, seq)

    # -- C32 bound entry ----------------------------------------------------

    def session_for(self, source: Binding | NativeSession) -> NativeSession:
        """Return the cached C32 session for *source* (built at most once).

        *source* is either a :class:`Binding` or the runner-owned
        :class:`NativeSession`.  A ``Binding`` keeps the historical behaviour
        and opens the bridge's own session on first use; a ``NativeSession``
        is always used as-is, so the runner and the bridge share one engine
        session and ``NativeRun.finish`` sees the same events.
        """

        runtime = self._bound_runtime(source)
        assert runtime.session is not None
        return runtime.session

    def handle_bound(
        self, source: Binding | NativeSession, data: Mapping[str, Any]
    ) -> "Receipt":
        """Govern one native payload inside the C32 bound session.

        ``source`` may be the runner-owned :class:`NativeSession` (the
        ``session_dispatch`` entry) or a bare :class:`Binding` (the legacy
        bind-dispatch entry).  The two paths never open a second engine
        session: a runner session is adopted verbatim, its binding being the
        only identity source.
        """

        from src.harness.receipt_store import Receipt  # noqa: PLC0415

        if isinstance(data, Mapping) and data.get("kind") == "ack":
            # An internal confirmation envelope is recognised before any
            # native payload parsing: it carries no host decision and must
            # never be read as one.
            return self._handle_bound_ack(source, data)

        payload = data.get("payload") if isinstance(data, Mapping) else None
        if not isinstance(payload, Mapping):
            payload = data
        else:
            outer_batch_id = (
                _batch_id_from(data) if isinstance(data, Mapping) else None
            )
            outer_event_id = (
                _non_blank(data.get("event_id"))
                if isinstance(data, Mapping)
                else None
            )
            extra_fields: dict[str, Any] = {}
            if outer_batch_id is not None:
                extra_fields["decision_batch_id"] = outer_batch_id
            if (
                outer_event_id is not None
                and _non_blank(payload.get("event_id")) is None
            ):
                extra_fields["event_id"] = outer_event_id
            if extra_fields:
                payload = {**payload, **extra_fields}
        facts = data.get("facts") if isinstance(data, Mapping) else None
        ev = parse_codex_hook_payload(payload)
        runtime = self._bound_runtime(source)
        seq = runtime.seq
        runtime.seq += 1
        output, decisions = self._dispatch_bound(
            runtime,
            ev,
            seq,
            facts if isinstance(facts, Mapping) else None,
        )
        delivery_ids = tuple(
            decision.payload.delivery_id
            for decision in decisions
            if decision.payload is not None
        )
        written_ids: list[str] = []
        delivery_texts: dict[str, str] = {}
        if output:
            for decision in decisions:
                if decision.payload is None:
                    continue
                rendered_text = _rendered_delivery_text(
                    decision, hook_event_name=ev.hook_event_name
                )
                if rendered_text is not None:
                    did = decision.payload.delivery_id
                    written_ids.append(did)
                    delivery_texts[did] = rendered_text
        return Receipt(
            seq=0,
            body=output,
            delivery_ids=delivery_ids,
            valid=True,
            written_delivery_ids=tuple(written_ids),
            delivery_texts=delivery_texts or None,
        )

    def _handle_bound_ack(
        self, source: Binding | NativeSession, data: Mapping[str, Any]
    ) -> "Receipt":
        """Confirm one already-written delivery on the bound session.

        Only the internal ``written`` stage is accepted, and only when the
        envelope names this exact session, references one non-empty delivery
        and carries non-empty evidence.  Every other stage is left to the
        later evidence tasks: nothing here may manufacture ``host_applied``,
        ``model_visible`` or a successful intervention.  The call goes through
        the session's existing T2 transaction, so the confirmation is folded
        into the same durable commit as the envelope that carried it.
        """

        from src.harness.receipt_store import Receipt  # noqa: PLC0415

        runtime = self._bound_runtime(source)
        session = runtime.session
        assert session is not None
        if self._valid_written_ack(runtime.scope, data):
            session.ack(
                str(data["delivery_id"]),
                stage="written",
                evidence_id=str(data["evidence_id"]),
            )
        return Receipt(seq=0, body={}, delivery_ids=(), valid=True)

    @staticmethod
    def _valid_written_ack(
        scope: tuple[str, str, str, str, int], data: Mapping[str, Any]
    ) -> bool:
        """Validate the internal envelope against the runner-owned identity."""

        if data.get("stage") != "written":
            return False
        event_id = data.get("event_id")
        if not isinstance(event_id, str) or not event_id:
            return False
        session_id = data.get("session_id")
        if not isinstance(session_id, str) or not session_id.strip():
            return False
        if session_id != scope[2]:
            return False
        # Any explicit coordinate must match exactly; a bool is never a
        # session generation even though ``True == 1`` in Python.
        for index, name in (
            (0, "host"),
            (1, "run_id"),
            (3, "actor"),
            (4, "generation"),
        ):
            if name not in data:
                continue
            value = data.get(name)
            expected = scope[index]
            if type(value) is not type(expected) or value != expected:
                return False
        delivery_id = data.get("delivery_id")
        if not isinstance(delivery_id, str) or not delivery_id:
            return False
        evidence_id = data.get("evidence_id")
        if not isinstance(evidence_id, str) or not evidence_id.strip():
            return False
        return True

    @staticmethod
    def _runtime_key(binding: Binding) -> tuple[Any, ...]:
        return (
            binding.scope,
            binding.version,
            binding.arm,
            binding.revision,
        )

    def _bound_runtime(
        self, source: Binding | NativeSession
    ) -> _SessionRuntime:
        if isinstance(source, NativeSession):
            return self._runtime_for_session(source)
        if not isinstance(source, Binding):
            raise TypeError("binding must be a Binding or NativeSession")
        key = self._runtime_key(source)
        runtime = self._bound.get(key)
        if runtime is not None:
            return runtime
        session = open_session(source, _graph_context(source.path_platform))
        runtime = _SessionRuntime(
            governor=session.governor,
            session=session,
            scope=source.scope,
            path_platform=source.path_platform,
        )
        self._bound[key] = runtime
        return runtime

    def _runtime_for_session(
        self, session: NativeSession
    ) -> _SessionRuntime:
        """Adopt the runner-owned session without opening a second engine.

        The session's ``binding`` is the sole identity source.  Adapter-local
        scratch (event sequence, attempt facts) lives in the returned runtime;
        the engine session, its governor and its receipt cell belong to the
        runner.  A cached *different* instance for the same scope is never
        silently swapped out nor reused across scopes: refusing the conflict
        keeps the receipt chain attached to the one authority.
        """

        binding = session.binding
        key = self._runtime_key(binding)
        runtime = self._bound.get(key)
        if runtime is not None:
            if runtime.session is session:
                return runtime
            raise ValueError("session_conflict")
        runtime = _SessionRuntime(
            governor=session.governor,
            session=session,
            scope=binding.scope,
            path_platform=binding.path_platform,
        )
        self._bound[key] = runtime
        return runtime

    # -- legacy runtime -----------------------------------------------------

    def _runtime_for(self, session_id: str) -> _SessionRuntime:
        runtime = self._runtimes.get(session_id)
        if runtime is not None:
            return runtime
        scope = ("codex", "local", session_id, "main", 0)
        governor = OnlineGovernor(
            OnlineDetectionSession(
                _DIRECT_GRAPH_CONTEXT,
                session_id=session_id,
                policy=self._policy,
                detector=RQ1Detector(mode="structure-only"),
            ),
            policy=self._policy,
            host_capabilities=self._host_capabilities,
            balance=LightweightBalanceLoop(),
            scope=scope,
        )
        runtime = _SessionRuntime(governor=governor, scope=scope)
        self._runtimes[session_id] = runtime
        return runtime

    # -- legacy dispatch ----------------------------------------------------

    def _dispatch(
        self,
        runtime: _SessionRuntime,
        ev: CodexHookEvent,
        seq: int,
    ) -> dict[str, Any]:
        governor = runtime.governor
        if ev.hook_event_name == "PreToolUse":
            return self._dispatch_pre(governor, ev, seq)
        if ev.hook_event_name == "PostToolUse":
            return self._dispatch_post(governor, ev, seq)
        if ev.hook_event_name == "Stop":
            return self._render_stop_output(
                ev, self._dispatch_stop_legacy(governor, ev, seq)
            )
        if ev.hook_event_name == "SessionEnd":
            governor.finalize()
            return {}
        if ev.hook_event_name in {"SessionStart", "Interrupt"}:
            return {}
        return {}

    def _dispatch_pre(
        self,
        governor: OnlineGovernor,
        ev: CodexHookEvent,
        seq: int,
    ) -> dict[str, Any]:
        call, event = to_pending_call_and_event(ev, seq=seq)
        decision = governor.handle_pre_tool_call(
            turn_id=ev.turn_id,
            attempt_id=ev.call_id or f"codex-attempt-{seq}",
            call=call,
            event=event,
            tool_name=ev.tool_name,
            tool_input=_arguments_mapping(ev.tool_input),
            cwd=ev.cwd,
            is_final_deliverable=None,
            path_platform=_infer_path_platform(
                ev.cwd, _arguments_mapping(ev.tool_input)
            ),
        )
        output = render_codex_hook_output(
            decision, hook_event_name="PreToolUse"
        )
        if decision.payload is not None and _output_delivers(output):
            governor.mark_written(decision.payload.delivery_id)
        return output

    def _dispatch_post(
        self,
        governor: OnlineGovernor,
        ev: CodexHookEvent,
        seq: int,
    ) -> dict[str, Any]:
        event = to_post_result_event(ev, seq=seq)
        status_name, _ = _classify_post_result(ev)
        decisions = governor.handle_post_tool_result(
            turn_id=ev.turn_id,
            event=event,
            mutated_paths=None,
            call_succeeded=status_name == "success",
            tool_name=ev.tool_name or None,
            tool_input=_arguments_mapping(ev.tool_input),
            cwd=ev.cwd,
            path_platform=_infer_path_platform(
                ev.cwd, _arguments_mapping(ev.tool_input)
            ),
        )
        return self._render_post_output(ev, decisions)

    def _dispatch_stop_legacy(
        self, governor: OnlineGovernor, ev: CodexHookEvent, seq: int = 0
    ) -> list[GovernanceDecision]:
        decisions: list[GovernanceDecision] = []
        message = ev.last_assistant_message
        if message is not None:
            decisions.extend(
                governor.handle_assistant_reply(
                    turn_id=ev.turn_id,
                    event=self._reply_event(ev, message, seq=seq),
                )
            )
        decisions.extend(governor.handle_turn_end(turn_id=ev.turn_id))
        return decisions

    def _reply_event(
        self, ev: CodexHookEvent, message: str, *, seq: int = 0
    ) -> ReplayEvent:
        return ReplayEvent(
            event_id=f"codex:{ev.session_id}:{ev.turn_id}:assistant",
            trace_id=ev.session_id,
            order_key=(seq * 2,),
            kind="message",
            role="assistant",
            origin="agent",
            content=message,
            visible_text=message,
            source_ref={
                "message_id": ev.references.get(
                    "message_id", f"codex-{ev.turn_id}-assistant"
                ),
                "turn_id": ev.turn_id,
            },
        )

    def _render_post_output(
        self, ev: CodexHookEvent, decisions: list[GovernanceDecision]
    ) -> dict[str, Any]:
        messages: list[str] = []
        for decision in decisions:
            output = render_codex_hook_output(
                decision, hook_event_name=ev.hook_event_name
            )
            specific = output.get("hookSpecificOutput")
            if not isinstance(specific, Mapping):
                continue
            message = _non_blank(specific.get("additionalContext"))
            if message is None:
                continue
            messages.append(message)
        if not messages:
            return {}
        output = {
            "hookSpecificOutput": {
                "hookEventName": ev.hook_event_name,
                "additionalContext": "\n\n".join(messages),
            }
        }
        validate_codex_0160_output(
            output, hook_event_name=ev.hook_event_name
        )
        return output

    def _render_stop_output(
        self, ev: CodexHookEvent, decisions: list[GovernanceDecision]
    ) -> dict[str, Any]:
        reasons: list[str] = []
        for decision in decisions:
            output = render_codex_hook_output(
                decision, hook_event_name="Stop"
            )
            if output.get("decision") == "block":
                reason = _non_blank(output.get("reason"))
                if reason is not None:
                    reasons.append(reason.strip())
                continue
            stop_reason = _non_blank(output.get("stopReason"))
            if stop_reason is not None:
                reasons.append(stop_reason.strip())
        if not reasons:
            return {}
        output = {"decision": "block", "reason": "\n\n".join(reasons)}
        validate_codex_0160_output(output, hook_event_name="Stop")
        return output

    # -- C32 bound dispatch ------------------------------------------------

    def _dispatch_bound(
        self,
        runtime: _SessionRuntime,
        ev: CodexHookEvent,
        seq: int,
        facts: Mapping[str, Any] | None,
    ) -> tuple[dict[str, Any], list[GovernanceDecision]]:
        session = runtime.session
        assert session is not None
        if ev.hook_event_name == "PreToolUse":
            return self._bound_pre(runtime, ev, seq, facts)
        if ev.hook_event_name == "PostToolUse":
            return self._bound_post(runtime, ev, seq, facts)
        if ev.hook_event_name == "Stop":
            decisions = self._bound_stop(session, ev, seq)
            return self._render_stop_output(ev, decisions), decisions
        if ev.hook_event_name == "SessionEnd":
            session.finish()
            return {}, []
        if ev.hook_event_name in {"SessionStart", "Interrupt"}:
            return {}, []
        if ev.hook_event_name == "UserPromptSubmit":
            self._bound_user(session, ev, seq)
            return {}, []
        if ev.hook_event_name == "PostCompact":
            self._bound_compaction(session, ev, seq)
            return {}, []
        if ev.hook_event_name == "PreCompact":
            # A PreCompact only announces a planned compaction.  The host may
            # cancel it or fail before completion, so it must never turn into a
            # reset: nothing is cleared without the PostCompact credential.
            return {}, []
        if ev.hook_event_name == "SubagentStart":
            return {}, []
        if ev.hook_event_name == "SubagentStop":
            session.boundary(turn=ev.turn_id, kind="turn_end")
            return {}, []
        return {}, []

    def _bound_pre(
        self,
        runtime: _SessionRuntime,
        ev: CodexHookEvent,
        seq: int,
        facts: Mapping[str, Any] | None,
    ) -> tuple[dict[str, Any], list[GovernanceDecision]]:
        session = runtime.session
        assert session is not None
        call, event = to_pending_call_and_event(ev, seq=seq)
        attempt = ev.call_id or f"codex-attempt-{seq}"
        runtime.attempts[attempt] = {
            "call": call,
            "event": event,
            "turn": ev.turn_id,
            "cwd": ev.cwd,
            "tool_name": ev.tool_name,
            "tool_input": _arguments_mapping(ev.tool_input),
        }
        completed = self._complete_pre_facts(runtime, facts)
        resolver = self._pre_proof_resolver(ev, session, attempt, call, completed)
        decision = session.pre(
            turn=ev.turn_id,
            attempt=attempt,
            call=call,
            event=event,
            facts=completed,
            pre_proof_resolver=resolver,
        )
        output = render_codex_hook_output(
            decision, hook_event_name="PreToolUse"
        )
        return output, [decision]

    def _bound_post(
        self,
        runtime: _SessionRuntime,
        ev: CodexHookEvent,
        seq: int,
        facts: Mapping[str, Any] | None,
    ) -> tuple[dict[str, Any], list[GovernanceDecision]]:
        session = runtime.session
        assert session is not None
        event = to_post_result_event(ev, seq=seq)
        attempt = ev.call_id or f"codex-attempt-{seq}"
        completed = self._complete_post_facts(runtime, attempt, ev, facts)
        decisions = session.post(
            turn=ev.turn_id, event=event, facts=completed
        )
        return self._render_post_output(ev, decisions), decisions

    def _bound_stop(
        self, session: NativeSession, ev: CodexHookEvent, seq: int = 0
    ) -> list[GovernanceDecision]:
        decisions: list[GovernanceDecision] = []
        message = ev.last_assistant_message
        if message is not None:
            decisions.extend(
                session.boundary(
                    turn=ev.turn_id,
                    kind="reply",
                    event=self._reply_event(ev, message, seq=seq),
                )
            )
        decisions.extend(session.boundary(turn=ev.turn_id, kind="turn_end"))
        return decisions

    def _bound_user(
        self, session: NativeSession, ev: CodexHookEvent, seq: int = 0
    ) -> None:
        text = (
            ev.references.get("prompt")
            or ev.references.get("user_prompt")
            or ev.references.get("text")
        )
        if not isinstance(text, str) or not text.strip():
            return
        prompt_key = (
            _non_blank(ev.references.get("prompt_id"))
            or _non_blank(ev.references.get("event_id"))
            or ev.turn_id
        )
        event = ReplayEvent(
            event_id=f"codex:{ev.session_id}:{prompt_key}:user",
            trace_id=ev.session_id,
            order_key=(seq * 2,),
            kind="message",
            role="user",
            origin="human",
            content=text,
            visible_text=text,
            source_ref={
                "message_id": ev.references.get(
                    "message_id", f"codex-{prompt_key}-user"
                ),
                "turn_id": ev.turn_id,
            },
        )
        session.boundary(turn=ev.turn_id, kind="user", event=event)

    def _bound_compaction(
        self, session: NativeSession, ev: CodexHookEvent, seq: int
    ) -> None:
        """Reset the scope once, on the host's completed-compaction event.

        A full compaction clears every earlier result, so it is projected as
        ``context_reset`` (the existing RQ3 full-compaction/reset path).  The
        ``completed_compaction`` marker is internal and only ever set here,
        after a verified native ``PostCompact``; no raw payload field is copied
        into it.  The event id omits the per-process sequence on purpose: the
        native schema has no compaction id, so re-sending the same ``turn_id``
        completion is the same boundary and is replayed by the transaction
        instead of producing a second reset.  No ``compacted_tool_ids`` or
        other partial loss descriptor is invented.
        """

        event = ReplayEvent(
            event_id=f"codex:{ev.session_id}:{ev.turn_id}:compaction",
            trace_id=ev.session_id,
            order_key=(seq * 2,),
            kind="context_reset",
            source_ref={
                "turn_id": ev.turn_id,
                "completed_compaction": True,
            },
        )
        session.boundary(turn=ev.turn_id, kind="reset", event=event)

    # -- runner-fact completion --------------------------------------------

    def _complete_pre_facts(
        self,
        runtime: _SessionRuntime,
        facts: Mapping[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Fill a retry's proof identity from the verified producer result."""

        if not isinstance(facts, Mapping):
            return None
        noop_write_proof = _validated_noop_write_proof(
            facts.get("noop_write_proof")
        )
        producer = facts.get("producer")
        record = (
            runtime.attempts[producer].get("result_facts")
            if isinstance(producer, str) and producer in runtime.attempts
            else None
        )
        if not isinstance(record, Mapping):
            if noop_write_proof is None:
                return None
            completed_noop: dict[str, Any] = {
                "noop_write_proof": noop_write_proof,
                "is_final_deliverable": facts.get("is_final_deliverable"),
            }
            cwd = facts.get("cwd")
            if isinstance(cwd, str) and cwd:
                completed_noop["cwd"] = cwd
            return completed_noop
        # Non-B.1 writes (file_edit without a disk-verified noop_write_proof)
        # fail closed and never assemble a reusable PreProof.
        if record.get("operation") == "file_edit" and noop_write_proof is None:
            return None
        completed = dict(record)
        flags = facts.get("flags")
        completed.update(
            {
                "producer": producer,
                "required": facts.get("required", []),
                "flags": (dict(flags) if isinstance(flags, Mapping) else {}),
                "is_final_deliverable": facts.get("is_final_deliverable"),
            }
        )
        if noop_write_proof is not None:
            completed["noop_write_proof"] = noop_write_proof
        return completed

    def _pre_proof_resolver(
        self,
        ev: CodexHookEvent,
        session: NativeSession,
        attempt: str,
        call: PendingCall,
        completed: Mapping[str, Any] | None,
    ) -> Callable[[str], PreProof | None] | None:
        """Bind a retry's proof to the producer the detector actually names.

        Bound single-target ``file_read``, ``search``, ``shell``, and
        disk-verified B.1 ``file_edit`` operations whose completed facts match
        the current request's canonical operation may supply a resolver.  The
        governor calls it only for a structural repeat already decided to
        block, handing over the producer named by the detection's own evidence
        refs.  A different producer abstains rather than re-pointing the
        facts' proof; an unprovable result never turns into a default
        agreement.
        """

        if not isinstance(completed, Mapping):
            return None
        operation = completed.get("operation")
        if operation not in _RESOLVABLE_PROOF_OPERATIONS:
            return None
        noop_write_proof: dict[str, Any] | None = None
        if operation == "file_edit":
            noop_write_proof = _validated_noop_write_proof(
                completed.get("noop_write_proof")
            )
            if noop_write_proof is None:
                return None
        producer = completed.get("producer")
        if not isinstance(producer, str) or not producer:
            return None
        identity = _identity_for(
            ev.tool_name,
            _arguments_mapping(ev.tool_input),
            ev.cwd,
            path_platform=session.binding.path_platform,
        )
        if identity is None or identity.operation != operation:
            return None
        if (
            noop_write_proof is not None
            and _identity_resource(identity) != noop_write_proof["target"]
        ):
            return None

        def resolve(detector_producer: str) -> PreProof | None:
            if detector_producer != producer:
                return None
            return session.governor.build_pre_proof(
                attempt_id=attempt, call=call, facts=completed
            )

        return resolve

    def _complete_post_facts(
        self,
        runtime: _SessionRuntime,
        attempt: str,
        ev: CodexHookEvent,
        facts: Mapping[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Record the terminal state a later retry may reuse, deduped."""

        prior = runtime.attempts.get(attempt)
        if prior is None:
            return None
        if "result_facts" in prior:
            return None
        runner_facts = facts if isinstance(facts, Mapping) else {}
        status_name, result_status = _classify_post_result(ev)
        is_deterministic_failure = (
            status_name == "error"
            and runner_facts.get("status") == "deterministic_failure"
        )
        if status_name != "success" and not is_deterministic_failure:
            return None
        # A natively truncated result really executed, so its write/execution
        # facts are kept; only the evidence completeness is isolated.  Marking
        # it incomplete stops it from ever supporting an R1 complete
        # replacement without dropping the real execution or write fact.
        raw_truncated = runner_facts.get("truncated")
        truncated = result_status == "truncated" or raw_truncated is True
        # A present-but-non-boolean ``truncated`` flag can never prove the
        # result was not cut, so completeness stays unproven.
        truncated_unproven = "truncated" in runner_facts and not isinstance(
            raw_truncated, bool
        )
        if "complete" in runner_facts:
            # Only an explicit boolean True may keep a result complete; any
            # other value (including non-bool truthy strings) fails closed.
            complete = (
                runner_facts.get("complete") is True
                and not truncated
                and not truncated_unproven
            )
        else:
            complete = (
                result_status == "complete"
                and not truncated
                and not truncated_unproven
            )
        ranges, ranges_valid = _validated_ranges(runner_facts.get("ranges"))
        if not ranges_valid:
            complete = False
        call = prior["call"]
        effective_cwd = ev.cwd or prior["cwd"]
        platform = runtime.path_platform or _infer_path_platform(
            effective_cwd, prior["tool_input"]
        )
        identity = _identity_for(
            prior["tool_name"],
            prior["tool_input"],
            effective_cwd,
            path_platform=platform,
        )
        target = _identity_resource(identity)
        digest = canonical_request_digest(call)
        if target is None or digest is None:
            return None
        adapted = adapt_call(
            call,
            {**_LIVE_TRACE_CONTEXT, "path_platform": platform},
            cwd=effective_cwd,
        )
        raw_ref = runner_facts.get("ref")
        validated_ref = (
            trusted_reference(raw_ref) if isinstance(raw_ref, str) else None
        )
        raw_expires_at = runner_facts.get("expires_at")
        expires_at = (
            float(raw_expires_at)
            if isinstance(raw_expires_at, (int, float))
            and not isinstance(raw_expires_at, bool)
            else None
        )
        raw_input_coverage = runner_facts.get("input_coverage")
        input_coverage = (
            raw_input_coverage
            if isinstance(raw_input_coverage, bool)
            else False
        )
        source_id = (
            _non_blank(runner_facts.get("source_id"))
            or f"codex-source:{attempt}"
        )
        result_facts: dict[str, Any] = {
            "target": target,
            "selector": adapted.operation,
            "operation": identity.operation,
            "digest": digest,
            "ref": validated_ref,
            "status": (
                "deterministic_failure"
                if is_deterministic_failure
                else "success"
            ),
            "actor": runtime.scope[3],
            # A result belongs to the proof generation in force when it
            # completed.  After a completed compaction advances the epoch, a
            # fresh result must carry the new epoch or it could never support a
            # later reuse.
            "epoch": runtime.governor.proof_epoch,
            "expires_at": expires_at,
            "ranges": ranges,
            "complete": complete,
            "truncated": truncated,
            "inputs": [],
            "input_coverage": input_coverage,
            "source_id": source_id,
            "cwd": effective_cwd,
            "call_succeeded": not is_deterministic_failure,
            "tool_name": prior["tool_name"],
            "tool_input": prior["tool_input"],
            "mutated_paths": _mutated_paths(identity, facts),
            "platform": platform,
        }
        if isinstance(runner_facts.get("full_target"), bool):
            result_facts["full_target"] = runner_facts["full_target"]
        for key in ("completeness_kind", "public_anchor", "public_anchor_text"):
            if key in runner_facts:
                result_facts[key] = runner_facts[key]
        prior["result_facts"] = result_facts
        return result_facts


_RESOLVABLE_PROOF_OPERATIONS = frozenset(
    {"file_read", "search", "shell", "file_edit"}
)
_SHELL_IDENTITY_ALIASES = frozenset(
    {
        "bash",
        "sh",
        "zsh",
        "shell",
        "shell_command",
        "powershell",
        "pwsh",
        "terminal",
        "exec_command",
        "run_command",
    }
)
_WRITE_IDENTITY_ALIASES = frozenset({"write_file", "create_file"})
_EDIT_IDENTITY_ALIASES = frozenset(
    {"edit_file", "str_replace_editor", "str_replace"}
)
_WRITE_ALT_CONTENT_KEYS = ("text", "new_content", "file_text")


def _validated_noop_write_proof(value: object) -> dict[str, Any] | None:
    """Accept only a disk-verified B.1 no-op write proof mapping."""

    if not isinstance(value, Mapping):
        return None
    if value.get("disk_verified") is not True:
        return None
    target = value.get("target")
    form = value.get("form")
    if (
        not isinstance(target, str)
        or not target
        or form not in {"same_content", "same_strings"}
    ):
        return None
    return dict(value)


def _identity_for(
    tool_name: str,
    tool_input: Mapping[str, Any] | None,
    cwd: str | None,
    *,
    path_platform: str | None = None,
) -> Any:
    from src.engine.balance.followup import (  # noqa: PLC0415
        generic_tool_identity,
    )

    normalized_name = tool_name
    if isinstance(tool_name, str):
        lowered = tool_name.strip().casefold()
        if lowered in _SHELL_IDENTITY_ALIASES:
            normalized_name = "shell"
        elif lowered in _WRITE_IDENTITY_ALIASES:
            normalized_name = "Write"
        elif lowered in _EDIT_IDENTITY_ALIASES:
            normalized_name = "Edit"
    normalized_input: Mapping[str, Any] | None = tool_input
    if isinstance(tool_input, Mapping) and normalized_name in {"Write", "Edit"}:
        patched: dict[str, Any] | None = None
        if (
            "filePath" in tool_input
            and "file_path" not in tool_input
            and "path" not in tool_input
            and "target_file" not in tool_input
        ):
            patched = dict(tool_input)
            patched["file_path"] = tool_input["filePath"]
        if normalized_name == "Write" and "content" not in tool_input:
            for alt_key in _WRITE_ALT_CONTENT_KEYS:
                if alt_key in tool_input:
                    if patched is None:
                        patched = dict(tool_input)
                    patched["content"] = tool_input[alt_key]
                    break
        if patched is not None:
            normalized_input = patched
    return generic_tool_identity(
        normalized_name,
        normalized_input,
        cwd=cwd,
        path_platform=(
            path_platform
            if path_platform in {"windows", "posix"}
            else _infer_path_platform(cwd, tool_input)
        ),
    )


def _validated_ranges(
    value: object,
) -> tuple[list[tuple[int, int]], bool]:
    """Validate runner-supplied non-negative ``(low, high)`` int spans.

    A missing value is the proven empty span list.  Any supplied value is
    all-or-nothing: a single malformed element (bad shape, non-int, bool,
    negative or inverted bounds) rejects the whole list so a mixed payload
    can never certify its well-formed subset as complete.
    """

    if value is None:
        return [], True
    if not isinstance(value, (list, tuple)):
        return [], False
    ranges: list[tuple[int, int]] = []
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return [], False
        low, high = item
        if isinstance(low, bool) or not isinstance(low, int):
            return [], False
        if isinstance(high, bool) or not isinstance(high, int):
            return [], False
        if low < 0 or high < low:
            return [], False
        ranges.append((int(low), int(high)))
    return ranges, True


def _mutated_paths(
    identity: Any, facts: Mapping[str, Any] | None
) -> object:
    """Only a proven read/search may claim "nothing changed" by default."""

    if isinstance(facts, Mapping) and "mutated_paths" in facts:
        return facts["mutated_paths"]
    if identity is not None and identity.operation in {"file_read", "search"}:
        return ()
    return None


def _identity_resource(identity: Any) -> str | None:
    if identity is None:
        return None
    if identity.operation == "shell":
        return identity.cwd or None
    parts = str(identity.canonical_key).split("\x1f")
    if len(parts) >= 2 and parts[1] and parts[1] != "patch":
        return parts[1]
    return None
