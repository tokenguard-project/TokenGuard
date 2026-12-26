"""Pure-native online boundary for Claude Code 2.1.335.0 hooks (C37).

The adapter is deliberately thin: it translates the Claude Code native hook
JSON into the shared online records, drives the C32 :class:`NativeSession`,
and translates the resulting decision back into the native hook output.  It
never rewrites host configuration and never claims a capability the
pure-native hook channel does not have.

Two host facts shape the contract:

* The native hook channel can deny a ``PreToolUse`` call and can carry
  ``additionalContext`` guidance, so ``pre_tool_deny`` and ``prompt_context``
  are always available.  ``in_flight_cancel`` is only available when the host
  runs through the supervised MCP route.
* Each hook invocation is a short-lived CLI process.  Durable state lives in
  the approved runner C31 receipt cell; the bridge never re-reads an old
  JSONL stream and never re-runs a historical policy.  A bridge that has no
  bound runner is inert: the host keeps its own native permission and the
  experiment cell is marked invalid.

Trusted facts (the R1 read proof, result write evidence, a successful start)
are runner-owned.  They arrive on the event envelope under ``trusted_facts``
and are never read from the model tool input.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.engine.agent_adapters.harness_identity import (
    supports_harness_version,
    supports_user_plugin_version,
)
from src.engine.agent_adapters.native_session import (
    Binding,
    NativeSession,
    open_session,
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
from src.engine.detection.redundancy.staged_levers import (
    evaluate_subagent_dispatch,
)
from src.engine.modeling.graph.direct_agent import (
    DirectGraphContext,
    DirectGraphDialect,
)
from src.engine.modeling.observation.actions import adapt_call
from src.engine.modeling.observation.records import PendingCall, ReplayEvent
from src.engine.semantics.tools import E_KINDS_WRITE_TOOLS
from src.harness.receipt_store import Receipt

__all__ = [
    "CLAUDE_NATIVE_CAPABILITIES",
    "ClaudeHookEvent",
    "ClaudeOnlineHookBridge",
    "parse_claude_hook_payload",
    "render_claude_hook_output",
    "to_pending_call_and_event",
    "to_post_result_event",
]

CLAUDE_NATIVE_CAPABILITIES = frozenset({"pre_tool_deny", "prompt_context"})

_RESULT_EVENTS = frozenset({"PostToolUse", "PostToolUseFailure"})
_STOP_EVENTS = frozenset({"Stop", "SubagentStop"})
_RESET_EVENTS = frozenset({"ContextCompacted", "PostCompact", "CompactCompleted"})
_DELIVERY_ACTIONS = frozenset(
    {InterventionAction.REMIND_POST, InterventionAction.GUIDE_POST}
)
_RECEIPT_STAGES = frozenset({"written", "host_applied", "model_visible"})
_WRITE_INPUT_KEYS = ("file_path", "path", "notebook_path", "target_file", "file")
_NON_HUMAN_ORIGINS = frozenset(
    {
        "agent", "assistant", "model", "synthetic", "tool", "system",
        "delegated", "delegated_prompt", "subagent", "sub-agent", "parent", "task",
    }
)
_DISPATCH_MAX = 128
_DISPATCH_TTL_S = 600.0

SUBAGENT_START_REMINDER = (
    "Stay strictly within your delegated scope, reuse existing evidence, "
    "and return a concise summary after verification."
)
_TEAM_LIFECYCLE_EVENTS = frozenset(
    {"SubagentStart", "SubagentStop", "TeammateIdle", "TaskCompleted"}
)
_NON_BLOCKING_HOOK_EVENTS = frozenset(
    {"Stop", "SubagentStart", "SubagentStop", "TeammateIdle", "TaskCompleted"}
)
_NON_HOOK_SPECIFIC_EVENTS = frozenset(
    {
        "Stop",
        "SubagentStop",
        "SessionEnd",
        "PreCompact",
        "PostCompact",
        "ContextCompacted",
        "CompactCompleted",
        "TeammateIdle",
        "TaskCompleted",
    }
)
_BLOCK_WORDING_PREFIXES = (
    "policy block (not tool error):",
    "policy block:",
    "blocked:",
    "denied:",
)
_DISPATCH_TOOL_NAMES = frozenset({"agent", "task"})
_TEAM_TOOL_NAMES = frozenset({"teamcreate", "agent", "task", "sendmessage"})
_FOLD_ALLOWED_TOOLS = frozenset(
    {
        "bash",
        "shell",
        "exec_command",
        "shell_command",
        "grep",
        "ripgrep",
        "search",
        "grep_search",
        "glob",
        "find_files",
        "webfetch",
        "web_fetch",
    }
)
_FOLD_EXCLUDED_TOOLS = frozenset(
    {
        "read",
        "read_file",
        "view_file",
        "cat",
        "read_image",
        "notebookread",
        "notebook_read",
        "write",
        "edit",
        "multiedit",
        "notebookedit",
        "write_file",
        "edit_file",
        "replace_in_file",
        "apply_patch",
    }
)
_EDIT_TOOL_NAMES = frozenset({"write", "edit", "multiedit", "notebookedit"})
_TRUNCATION_RE = re.compile(
    r"(?i)(?:\.\.\.\s*\(truncated\)|…\s*\(truncated\)|\[\s*truncated\s*\]|"
    r"output\s+(?:was\s+)?truncated|truncated\s+output|\boutput\s+capped\b|"
    r"\bcapped\s+at\s+\d+|\btruncated\s+at\s+\d+)"
)
_USER_ASKED_SUBAGENT_RE = re.compile(
    r"(?i)(?:\b(?:sub-?agents?|delegat(?:e|ed|ing)|"
    r"spawn(?:ed|ing)?\s+(?:an?\s+)?agent|agent\s+teams?|teammates?|"
    r"parallel\s+agents?|use\s+(?:an?|multiple)\s+agents?)\b|"
    r"派发|子代理|子\s*agent|团队)"
)
_TARGET_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[/\\][^\s'\"`,;:)]+|"
    r"(?:\.{0,2}/)?[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)+"
    r"(?:\.[A-Za-z0-9]+)?|"
    r"\b[A-Za-z0-9_\-]+\.(?:py|ts|tsx|js|jsx|md|json|ya?ml|toml|rs|go|java|"
    r"c|cc|cpp|h|hpp|sql|sh|ps1)\b)"
)
_SMALL_TASK_MAX_CHARS = 400
_SMALL_TASK_MAX_PATHS = 1

_LIVE_TRACE_CONTEXT: Mapping[str, Any] = {
    "source": "github",
    "channel": "claude-native-hook",
    "dialect": "entire-claude",
    "cwd": None,
}
_CONTEXTS: dict[str | None, DirectGraphContext] = {}


def _reject_project_tool() -> Any:
    raise NotImplementedError("live graphs adapt calls directly")


def _graph_context(platform: str | None) -> DirectGraphContext:
    """One direct-graph context per proven platform."""

    if platform not in _CONTEXTS:
        resolved = platform or ("windows" if os.name == "nt" else "posix")
        context = {**_LIVE_TRACE_CONTEXT, "path_platform": resolved}
        _CONTEXTS[platform] = DirectGraphContext(
            dialect=DirectGraphDialect(
                node_prefix="",
                source_ref_type="claude_hook",
                tool_call_ref_type="claude_tool_use",
                edge_prefix="RQ4",
            ),
            project_tool=lambda *args, **kwargs: _reject_project_tool(),
            scoped_action_key=lambda session_id, run_id, agent_id, call_id: (
                f"{session_id}:{call_id}"
            ),
            adapt_call=lambda call, request_event: adapt_call(
                call,
                context,
                cwd=request_event.cwd if request_event is not None else None,
            ),
        )
    return _CONTEXTS[platform]


@dataclass(frozen=True)
class ClaudeHookEvent:
    """One Claude Code native hook payload, reduced to the fields we drive."""

    hook_event_name: str
    session_id: str
    turn_id: str
    call_id: str | None
    tool_name: str
    tool_input: dict[str, Any]
    tool_response: Any
    cwd: str | None
    is_error: bool
    prompt_id: str | None = None
    message_id: str | None = None
    agent_id: str | None = None
    agent_type: str | None = None
    parent_agent_id: str | None = None
    permission_mode: str | None = None
    duration_ms: int | float | None = None
    is_interrupt: bool = False
    prompt: str | None = None
    prompt_origin: str | None = None
    last_assistant_message: str | None = None
    stop_hook_active: bool = False
    error: str | None = None
    reason: str | None = None
    background_open: bool = False
    decision_batch_id: str | None = None
    parent_session_id: str | None = None
    parent_tool_use_id: str | None = None
    delegated_prompt: str | None = None
    team_name: str | None = None
    teammate_name: str | None = None
    task_id: str | None = None
    transcript_path: str | None = None
    is_delegated: bool = False


def _mapping(value: object) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _non_blank(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value
    return None


def _duration(value: object) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _is_delegated(data: Mapping[str, Any]) -> bool:
    return any(data.get(key) for key in ("is_delegated", "isDelegated", "delegated"))


def _prompt_origin(data: Mapping[str, Any]) -> str | None:
    origins = [
        value
        for key in ("origin", "source", "message_origin", "messageOrigin", "role")
        if (value := _non_blank(data.get(key)))
    ]
    return next(
        (value for value in origins if value.casefold() in _NON_HUMAN_ORIGINS),
        origins[0] if origins else None,
    )


def parse_claude_hook_payload(data: Mapping[str, Any]) -> ClaudeHookEvent:
    """Parse a Claude Code hook object without inventing missing identities.

    ``session_id`` and ``hook_event_name`` are mandatory: without either, a
    decision cannot be attributed to a session or a host stage.  A native
    turn identity is adopted only when the host supplies one; otherwise the
    bridge increments its own counter on a real human submission.
    """

    if not isinstance(data, Mapping):
        raise TypeError("a Claude hook payload must be a mapping")
    hook_event_name = _non_blank(data.get("hook_event_name"))
    if hook_event_name is None:
        raise ValueError("Claude hook payload has no hook_event_name")
    session_id = _non_blank(data.get("session_id"))
    if session_id is None:
        raise ValueError("Claude hook payload has no session_id")

    raw_error = data.get("error")
    error = _non_blank(raw_error)
    decision_batch_id = (
        _non_blank(data.get("decision_batch_id"))
        or _non_blank(data.get("upstream_response_id"))
        or _non_blank(data.get("message_id"))
    )
    is_interrupt = bool(data.get("is_interrupt"))
    is_error = (
        bool(data.get("is_error"))
        or hook_event_name == "PostToolUseFailure"
        or _error_value_state(raw_error) is not None
        or is_interrupt
    )
    return ClaudeHookEvent(
        hook_event_name=hook_event_name,
        session_id=session_id,
        turn_id=_non_blank(data.get("turn_id")) or session_id,
        call_id=_non_blank(data.get("tool_use_id")),
        tool_name=_non_blank(data.get("tool_name")) or "",
        tool_input=_mapping(data.get("tool_input")),
        tool_response=data.get("tool_response"),
        cwd=_non_blank(data.get("cwd")),
        is_error=is_error,
        prompt_id=_non_blank(data.get("prompt_id")),
        message_id=_non_blank(data.get("message_id")),
        agent_id=_non_blank(data.get("agent_id")),
        agent_type=_non_blank(data.get("agent_type")),
        parent_agent_id=_non_blank(
            data.get("parent_agent_id") or data.get("parent_id")
        ),
        permission_mode=_non_blank(data.get("permission_mode")),
        duration_ms=_duration(data.get("duration_ms")),
        is_interrupt=is_interrupt,
        prompt=_non_blank(data.get("prompt")),
        prompt_origin=_prompt_origin(data),
        is_delegated=_is_delegated(data),
        last_assistant_message=_non_blank(data.get("last_assistant_message")),
        stop_hook_active=bool(data.get("stop_hook_active")),
        error=error,
        reason=_non_blank(data.get("reason")),
        background_open=(
            bool(data.get("background_tasks"))
            or bool(data.get("scheduled"))
            or bool(data.get("wakeup"))
        ),
        decision_batch_id=decision_batch_id,
        parent_session_id=_non_blank(
            data.get("parent_session_id") or data.get("parentSession")
        ),
        parent_tool_use_id=_non_blank(
            data.get("parent_tool_use_id")
            or data.get("parentToolUseId")
            or data.get("dispatch_call_id")
        ),
        delegated_prompt=_non_blank(
            data.get("delegated_prompt") or data.get("delegatedPrompt")
        ),
        team_name=_non_blank(
            data.get("team_name") or data.get("teamName") or data.get("team")
        ),
        teammate_name=_non_blank(
            data.get("teammate_name")
            or data.get("teammateName")
            or data.get("member_name")
            or data.get("name")
        ),
        task_id=_non_blank(data.get("task_id") or data.get("taskId")),
        transcript_path=_non_blank(
            data.get("transcript_path") or data.get("agent_transcript_path")
        ),
    )


def _arguments_json(arguments: Mapping[str, Any]) -> str:
    return json.dumps(
        dict(arguments), ensure_ascii=False, sort_keys=True, default=str
    )


def to_pending_call_and_event(
    ev: ClaudeHookEvent, *, seq: int
) -> tuple[PendingCall, ReplayEvent]:
    """Project one PreToolUse event as the shared pending-call pair.

    The event carries ``cwd`` as well as the call: ``project_pending`` reads
    the event-level working directory, so dropping it here would make a live
    prediction disagree with the offline replay of the same call.  A missing
    native call id is never replaced by the sequence number.
    """

    call_id = ev.call_id or ""
    arguments_raw = _arguments_json(ev.tool_input)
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
        source_ref={"host": "claude_code", "tool_use_id": call_id},
    )
    source_ref: dict[str, Any] = {}
    if ev.prompt_id:
        source_ref["prompt_id"] = ev.prompt_id
    if ev.decision_batch_id is not None:
        source_ref["decision_batch_id"] = ev.decision_batch_id
    event = ReplayEvent(
        event_id=f"claude:{ev.session_id}:{seq}:{call_id}:call",
        trace_id=ev.session_id,
        order_key=(seq * 2,),
        kind="tool_call",
        call_id=call_id or None,
        tool_name_raw=ev.tool_name,
        arguments_raw=arguments_raw,
        arguments=dict(ev.tool_input),
        argument_status="valid",
        cwd=ev.cwd,
        source_ref=source_ref,
        batch_id=ev.decision_batch_id,
    )
    return call, event


_KNOWN_RESULT_KEYS = frozenset(
    {
        "content",
        "stdout",
        "stderr",
        "output",
        "error",
        "attachments",
        "type",
        "mcp_type",
        "files",
        "result",
        "file",
        "filePath",
        "oldString",
        "newString",
        "originalFile",
        "structuredPatch",
        "userModified",
        "replaceAll",
    }
)
_EDIT_RESULT_KEYS = (
    "filePath",
    "oldString",
    "newString",
    "originalFile",
    "structuredPatch",
)


def _read_file_payload(response: object) -> Mapping[str, Any] | None:
    if not isinstance(response, Mapping):
        return None
    file_obj = response.get("file")
    if not isinstance(file_obj, Mapping):
        return None
    if isinstance(file_obj.get("content"), str) or (
        _non_blank(file_obj.get("filePath")) is not None
    ):
        return file_obj
    return None


def _edit_payload(response: object) -> Mapping[str, Any] | None:
    if not isinstance(response, Mapping):
        return None
    if _non_blank(response.get("filePath")) is not None:
        return response
    if any(
        isinstance(response.get(key), str)
        for key in ("oldString", "newString", "originalFile")
    ):
        return response
    patch = response.get("structuredPatch")
    if isinstance(patch, (list, tuple)) and len(patch) > 0:
        return response
    return None


def _explicit_response_error_text(response: object) -> str | None:
    if not isinstance(response, Mapping):
        return None
    raw_error = response.get("error")
    if isinstance(raw_error, str):
        return _non_blank(raw_error)
    if isinstance(raw_error, Mapping) and raw_error:
        message = raw_error.get("message")
        if isinstance(message, str) and message.strip():
            return message
        try:
            return json.dumps(
                dict(raw_error),
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )
        except (TypeError, ValueError):
            return str(raw_error)
    return None


def _error_value_state(value: object) -> str | None:
    """Classify an explicit ``error`` field without ever reading it as success.

    ``None``/``False`` and blank strings mean normal absence; ``True``, a
    non-blank string or a non-empty mapping prove an error; any other non-null
    value is malformed and stays unknown instead of collapsing to success.
    """

    if value is None or value is False:
        return None
    if value is True:
        return "error"
    if isinstance(value, str):
        return "error" if value.strip() else None
    if isinstance(value, Mapping):
        return "error" if value else "unknown"
    return "unknown"


def _response_error_state(response: object) -> str | None:
    if not isinstance(response, Mapping) or "error" not in response:
        return None
    return _error_value_state(response.get("error"))


def _has_explicit_response_error(response: object) -> bool:
    if not isinstance(response, Mapping):
        return False
    if _response_error_state(response) == "error":
        return True
    return (
        response.get("is_error") is True
        or response.get("isError") is True
    )


def _result_text(response: object) -> str:
    if response is None:
        return ""
    if isinstance(response, str):
        return response
    if isinstance(response, Mapping):
        explicit_error = _explicit_response_error_text(response)
        if explicit_error is not None:
            return explicit_error
        parts: list[str] = []
        for key in ("content", "stdout", "stderr", "output", "error"):
            value = response.get(key)
            if isinstance(value, str) and value:
                parts.append(value)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, str):
                        parts.append(item)
                    elif isinstance(item, Mapping) and isinstance(
                        item.get("text"), str
                    ):
                        parts.append(str(item["text"]))
        if parts:
            return "\n".join(parts)
        file_obj = response.get("file")
        if isinstance(file_obj, Mapping):
            file_content = file_obj.get("content")
            if isinstance(file_content, str):
                return file_content
        if _edit_payload(response) is not None:
            file_path = _non_blank(response.get("filePath"))
            patch = response.get("structuredPatch")
            hunk_count = len(patch) if isinstance(patch, (list, tuple)) else 0
            if file_path and hunk_count > 0:
                return f"edited {file_path} ({hunk_count} hunks)"
            if file_path:
                return f"edited {file_path}"
            return "edited"
    try:
        return json.dumps(
            response, ensure_ascii=False, sort_keys=True, default=str
        )
    except (TypeError, ValueError):
        return str(response)


def _attachment_refs(response: Mapping[str, Any]) -> list[str]:
    raw = response.get("attachments")
    if not isinstance(raw, (list, tuple)):
        return []
    refs: list[str] = []
    for item in raw:
        if isinstance(item, str):
            refs.append(f"attachment.name={item}")
        elif isinstance(item, Mapping):
            name = item.get("name") or item.get("filename") or item.get("path")
            if isinstance(name, str) and name:
                refs.append(f"report.name={name}")
            size = item.get("size")
            if isinstance(size, int) and not isinstance(size, bool):
                refs.append(f"report.size={size}")
            kind = item.get("type")
            if isinstance(kind, str) and kind:
                refs.append(f"attachment.type={kind}")
    return refs


def _result_shape(response: object) -> str:
    if response is None:
        return "unknown"
    if isinstance(response, str):
        return "text"
    if isinstance(response, Mapping):
        if not response:
            return "unknown"
        if _read_file_payload(response) is not None:
            return "structured"
        if _edit_payload(response) is not None:
            return "structured"
        if any(
            key in response
            and key != "file"
            and key not in _EDIT_RESULT_KEYS
            and response[key] is not None
            for key in _KNOWN_RESULT_KEYS
        ):
            return "structured"
        return "unknown"
    return "unknown"


def _result_status(ev: ClaudeHookEvent) -> str:
    if ev.is_interrupt:
        return "interrupted"
    response_error = _response_error_state(ev.tool_response)
    event_error = _error_value_state(ev.error)
    if (
        ev.is_error
        or event_error == "error"
        or _has_explicit_response_error(ev.tool_response)
    ):
        return "error"
    if response_error == "unknown" or event_error == "unknown":
        return "unknown"
    if _result_shape(ev.tool_response) == "unknown":
        return "unknown"
    return "complete"


def _source_slot(response: object) -> dict[str, Any]:
    if isinstance(response, Mapping):
        file_obj = response.get("file")
        if isinstance(file_obj, Mapping):
            file_content = file_obj.get("content")
            return {
                "present": True,
                "kind": "file_read",
                "file_path": _non_blank(file_obj.get("filePath")),
                "content_sha256": (
                    _sha(file_content)
                    if isinstance(file_content, str)
                    else None
                ),
                "num_lines": file_obj.get("numLines"),
                "start_line": file_obj.get("startLine"),
                "total_lines": file_obj.get("totalLines"),
            }
        if _edit_payload(response) is not None:
            original = response.get("originalFile")
            patch = response.get("structuredPatch")
            return {
                "present": True,
                "kind": "file_edit",
                "file_path": _non_blank(response.get("filePath")),
                "original_file_sha256": (
                    _sha(original) if isinstance(original, str) else None
                ),
                "structured_patch_hunks": (
                    len(patch) if isinstance(patch, (list, tuple)) else 0
                ),
            }
    return {"present": False}


def _error_slot(
    ev: ClaudeHookEvent, response: object, text: str
) -> dict[str, Any]:
    event_error_state = _error_value_state(ev.error)
    error_text = _non_blank(ev.error)
    if error_text is None:
        error_text = _explicit_response_error_text(response)
    if error_text is None and ev.is_error:
        if isinstance(response, Mapping):
            stderr = response.get("stderr")
            if isinstance(stderr, str) and stderr:
                error_text = stderr
        if error_text is None and text:
            file_obj = (
                response.get("file")
                if isinstance(response, Mapping)
                else None
            )
            file_content = (
                file_obj.get("content")
                if isinstance(file_obj, Mapping)
                else None
            )
            if not (isinstance(file_content, str) and text == file_content):
                error_text = text
    return {
        "present": bool(
            error_text
            or ev.is_error
            or event_error_state is not None
            or _has_explicit_response_error(response)
            or _response_error_state(response) is not None
        ),
        "sha256": _sha(error_text) if error_text else None,
        "message": error_text,
    }


def to_post_result_event(ev: ClaudeHookEvent, *, seq: int) -> ReplayEvent:
    """Project one PostToolUse / PostToolUseFailure event as a result event.

    The source reference keeps only verifiable hashes and presence bits, never
    raw content.  An unknown or interrupted result is never relabelled as a
    complete success, and stderr is never dropped.
    """

    call_id = ev.call_id or ""
    response = ev.tool_response
    text = _result_text(response)
    if ev.is_error and isinstance(ev.error, str) and ev.error and not text:
        text = ev.error
    status = _result_status(ev)
    ref: dict[str, Any] = {
        "host": "claude_code",
        "shape": _result_shape(response),
        "result_status": status,
        "interrupted": ev.is_interrupt,
    }
    if ev.call_id:
        ref["tool_use_id"] = ev.call_id
    if ev.duration_ms is not None:
        ref["duration_ms"] = ev.duration_ms
    if isinstance(ev.error, str) and ev.error.strip():
        ref["error_sha256"] = _sha(ev.error)
    if isinstance(response, Mapping):
        for key in ("content", "stdout", "stderr", "output", "error"):
            value = response.get(key)
            present = isinstance(value, str)
            ref[f"{key}_present"] = present
            if present:
                ref[f"{key}_sha256"] = _sha(str(value))
        attachments = _attachment_refs(response)
        if attachments:
            ref["attachments"] = attachments
        mcp_type = response.get("mcp_type") or response.get("type")
        if isinstance(mcp_type, str) and mcp_type:
            ref["mcp_type"] = mcp_type
    elif isinstance(response, str):
        ref["content_present"] = True
        ref["content_sha256"] = _sha(response)

    ref["status_slot"] = {
        "result_status": status,
        "is_error": status == "error",
        "is_interrupt": bool(ev.is_interrupt),
    }
    ref["body_slot"] = {
        "present": bool(text),
        "sha256": _sha(text) if text else None,
        "line_count": len(text.splitlines()) if text else 0,
    }
    ref["source_slot"] = _source_slot(response)
    ref["error_slot"] = _error_slot(ev, response, text)
    return ReplayEvent(
        event_id=f"claude:{ev.session_id}:{seq}:{call_id}:result",
        trace_id=ev.session_id,
        order_key=(seq * 2 + 1,),
        kind="tool_result",
        call_id=call_id or None,
        tool_name_raw=ev.tool_name,
        content=text,
        status="error" if status in {"error", "interrupted"} else (
            "unknown" if status == "unknown" else "success"
        ),
        result_status=status,
        cwd=ev.cwd,
        source_ref=ref,
    )


def _payload_message(decision: GovernanceDecision) -> str | None:
    payload = decision.payload
    if payload is None:
        return None
    message = payload.message.strip()
    return message or None


def _is_workspace_isolation_decision(
    decision: GovernanceDecision | None,
) -> bool:
    """True when *decision* is a confirmed cross-run workspace isolation refusal."""

    if decision is None or decision.allow_execution:
        return False
    reason_code = getattr(decision, "reason_code", None)
    if reason_code == "cross_run_workspace_isolation":
        return True
    audit = getattr(decision, "audit", None)
    if getattr(audit, "reason_code", None) == "cross_run_workspace_isolation":
        return True
    hit = getattr(decision, "hit", None)
    if hit is not None:
        if (
            getattr(hit, "kind", None) == "isolation_violation"
            or getattr(hit, "category", None) == "cross_run_workspace_access"
        ):
            return True
    return False


def render_claude_hook_output(
    decision: GovernanceDecision | None,
    *,
    hook_event_name: str,
    forbid_deny: bool = False,
) -> dict[str, Any]:
    """Render one governance decision as native hook JSON.

    Only a real refusal emits ``permissionDecision=deny`` with its same-name
    event and a non-empty reason.  Pure guidance carries the same event name
    and ``additionalContext`` only: it never claims an allow, because the
    method removed no restriction.  No action is the empty object.  A
    non-blocking event or an explicit ``forbid_deny`` never emits a denial,
    except that a confirmed workspace isolation refusal on a blocking event
    always takes precedence over ``forbid_deny``.
    """

    if hook_event_name in _NON_HOOK_SPECIFIC_EVENTS:
        return {}
    is_isolation_deny = _is_workspace_isolation_decision(decision)
    no_block = (
        (forbid_deny and not is_isolation_deny)
        or hook_event_name in _NON_BLOCKING_HOOK_EVENTS
    )
    if decision is not None and not decision.allow_execution:
        reason = _payload_message(decision)
        if reason is None and decision.balance is not None:
            reason = decision.balance.reason.strip() or None
        if not no_block:
            return {
                "hookSpecificOutput": {
                    "hookEventName": hook_event_name,
                    "permissionDecision": "deny",
                    "permissionDecisionReason": (
                        reason or "The online governor denied this call."
                    ),
                }
            }
        if reason is None:
            return {}
        # Never emit block/error wording into additionalContext when the hook
        # did NOT actually block execution.
        low_reason = reason.strip().casefold()
        if low_reason == "the online governor denied this call." or any(
            low_reason.startswith(prefix) for prefix in _BLOCK_WORDING_PREFIXES
        ):
            return {}
        return {
            "hookSpecificOutput": {
                "hookEventName": hook_event_name,
                "additionalContext": reason,
            }
        }
    message = _payload_message(decision) if decision is not None else None
    if message is None:
        return {}
    return {
        "hookSpecificOutput": {
            "hookEventName": hook_event_name,
            "additionalContext": message,
        }
    }


def _output_delivers(output: Mapping[str, Any]) -> bool:
    specific = output.get("hookSpecificOutput")
    if not isinstance(specific, Mapping):
        return False
    if _non_blank(specific.get("additionalContext")) is not None:
        return True
    return specific.get("permissionDecision") == "deny"


def _policy_for_arm(name: str | None) -> OnlinePolicyConfig:
    """Build the fixed policy for one arm through the C2 parser.

    ``None`` is the only spelling that defaults to FULL.  Every other
    spelling, including an empty string or a hyphenated alias, raises
    ``invalid_arm`` so a banned arm can never silently become a blocking arm.
    """

    return OnlinePolicyConfig(ablation_arm=parse_arm(name))


def _is_human_prompt(ev: ClaudeHookEvent) -> bool:
    return (
        not ev.is_delegated
        and ev.delegated_prompt is None
        and not (ev.message_id or "").startswith("rq4-guidance:")
        and (ev.prompt_origin or "").casefold() not in _NON_HUMAN_ORIGINS
    )


def _verified_success(ev: ClaudeHookEvent) -> bool:
    return (
        not ev.is_error
        and not ev.is_interrupt
        and _result_status(ev) == "complete"
    )


def _extract_exit_code(response: object) -> int | None:
    if not isinstance(response, Mapping):
        return None
    for key in ("exit_code", "exitCode", "returncode", "return_code"):
        value = response.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            return value
        if isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
            return int(value.strip())
    nested = response.get("result")
    if isinstance(nested, Mapping):
        return _extract_exit_code(nested)
    return None


def _is_multimodal_or_truncated_response(
    response: object,
    text: str,
    facts: Mapping[str, Any] | None,
) -> bool:
    if isinstance(facts, Mapping):
        if (
            any(
                facts.get(key) is True
                for key in ("truncated", "isTruncated", "partial")
            )
            or facts.get("complete") is False
        ):
            return True
    if isinstance(response, Mapping):
        if (
            any(
                response.get(key) is True
                for key in ("truncated", "isTruncated", "partial")
            )
            or response.get("complete") is False
        ):
            return True
        if response.get("images") or response.get("image"):
            return True
        for key in ("content", "output"):
            value = response.get(key)
            if not isinstance(value, (list, tuple)):
                continue
            for item in value:
                if not isinstance(item, Mapping):
                    continue
                kind = item.get("type")
                if isinstance(kind, str) and kind and kind != "text":
                    return True
    return bool(_TRUNCATION_RE.search(text or ""))


def _replace_response_output_text(
    response: object, folded_text: str
) -> Any | None:
    if isinstance(response, str):
        return folded_text
    if isinstance(response, Mapping):
        updated = dict(response)
        if isinstance(updated.get("stdout"), str) and updated["stdout"]:
            updated["stdout"] = folded_text
            return updated
        if isinstance(updated.get("content"), str) and updated["content"]:
            updated["content"] = folded_text
            return updated
        if isinstance(updated.get("output"), str) and updated["output"]:
            updated["output"] = folded_text
            return updated
        content = updated.get("content")
        if isinstance(content, (list, tuple)) and all(
            isinstance(item, str)
            or (
                isinstance(item, Mapping)
                and item.get("type") == "text"
                and isinstance(item.get("text"), str)
            )
            for item in content
        ):
            updated["content"] = [{"type": "text", "text": folded_text}]
            return updated
    return None


def _extract_target_paths(
    prompt_text: str, tool_input: Mapping[str, Any]
) -> tuple[str, ...]:
    raw_paths: list[str] = []
    if isinstance(tool_input, Mapping):
        for key in ("file_path", "path", "target_file", "file"):
            value = tool_input.get(key)
            if isinstance(value, str) and value.strip():
                raw_paths.append(value)
    if isinstance(prompt_text, str):
        raw_paths.extend(
            match.group(0) for match in _TARGET_PATH_RE.finditer(prompt_text)
        )
    paths: list[str] = []
    seen: set[str] = set()
    for raw in raw_paths:
        normalized = raw.strip().replace("\\", "/")
        while normalized.startswith("./"):
            normalized = normalized[2:]
        if not normalized:
            continue
        key = normalized.casefold()
        if key in seen:
            continue
        seen.add(key)
        paths.append(normalized)
    return tuple(paths)


def _normalize_dispatch_scope(
    prompt_text: str, target_paths: tuple[str, ...]
) -> str | None:
    if target_paths:
        parts = sorted(
            path.replace("\\", "/").lstrip("./").casefold()
            for path in target_paths
        )
        return "paths:" + "|".join(parts)
    collapsed = re.sub(r"\s+", " ", prompt_text or "").strip().casefold()
    if len(collapsed) >= 12:
        return "prompt:" + collapsed[:160]
    return None


def _merge_specific_output(
    existing: dict[str, Any],
    *,
    hook_event_name: str,
    updated_tool_output: Any = None,
    additional_context: str | None = None,
    forbid_deny: bool = False,
) -> dict[str, Any]:
    existing_map: dict[str, Any] = (
        dict(existing) if isinstance(existing, Mapping) else {}
    )
    raw_specific = existing_map.pop("hookSpecificOutput", None)
    specific: dict[str, Any] = (
        dict(raw_specific) if isinstance(raw_specific, Mapping) else {}
    )
    specific["hookEventName"] = hook_event_name
    if forbid_deny:
        specific.pop("permissionDecision", None)
        specific.pop("permissionDecisionReason", None)
    if updated_tool_output is not None:
        specific["updatedToolOutput"] = updated_tool_output
    context = _non_blank(additional_context)
    if context is not None:
        previous = _non_blank(specific.get("additionalContext"))
        specific["additionalContext"] = (
            f"{previous}\n\n{context}" if previous is not None else context
        )
    has_context = _non_blank(specific.get("additionalContext")) is not None
    has_output = specific.get("updatedToolOutput") is not None
    has_decision = (
        _non_blank(specific.get("permissionDecision")) is not None
        or _non_blank(specific.get("permissionDecisionReason")) is not None
    )
    if not (has_context or has_output or has_decision):
        return {}
    result = dict(existing_map)
    result["hookSpecificOutput"] = specific
    return result


def _mutated_paths(ev: ClaudeHookEvent) -> tuple[str, ...] | None:
    """Paths a verified write request really changed.

    Only a known file writer with a complete, non-interrupted result and a
    path in the original request yields a path set.  Anything else stays
    unknown (``None``) instead of claiming an empty write.
    """

    if ev.tool_name.casefold() not in E_KINDS_WRITE_TOOLS:
        return None
    if not _verified_success(ev):
        return None
    paths: list[str] = []

    def _collect(source: Mapping[str, Any]) -> None:
        for key in _WRITE_INPUT_KEYS:
            value = source.get(key)
            if (
                isinstance(value, str)
                and value.strip()
                and value not in paths
            ):
                paths.append(value)

    _collect(ev.tool_input)
    edits = ev.tool_input.get("edits")
    if isinstance(edits, (list, tuple)):
        for edit in edits:
            if isinstance(edit, Mapping):
                _collect(edit)
    if not paths and isinstance(ev.tool_response, Mapping):
        file_path = ev.tool_response.get("filePath")
        if isinstance(file_path, str) and file_path.strip():
            paths.append(file_path)
    return tuple(paths) if paths else None


class _UnboundSession(RuntimeError):
    """No approved runner binding exists for this native session."""


@dataclass
class _SessionRuntime:
    """One bound C32 session plus the per-process turn and receipt scratch."""

    binding: Binding
    session: NativeSession
    seq: int = 0
    turn: str = ""
    turn_counter: int = 0
    delivery_ids: list[str] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    facts: Mapping[str, Any] | None = None
    last_reply: dict[str, Any] | None = None
    last_turn_end: bool = False
    last_session_end: dict[str, Any] | None = None
    last_reset: bool = False
    last_user_prompt: str = ""
    user_asked_subagent: bool = False
    pending_dispatches: dict[str, dict[str, Any]] = field(
        default_factory=dict
    )
    dispatched_scopes: dict[str, dict[str, Any]] = field(default_factory=dict)
    dispatched_by_agent_id: dict[str, dict[str, Any]] = field(
        default_factory=dict
    )
    evaluated_dispatch_call_ids: set[str] = field(default_factory=set)
    reminded_dispatch_call_ids: set[str] = field(default_factory=set)
    dispatch_audit_events: list[dict[str, Any]] = field(default_factory=list)
    child_scopes: dict[str, dict[str, Any]] = field(default_factory=dict)
    agent_team_state: dict[str, Any] = field(
        default_factory=lambda: {
            "teams": {},
            "members": {},
            "teammates": {},
            "messages": [],
            "completed_tasks": [],
        }
    )

    @property
    def governor(self) -> OnlineGovernor:
        return self.session.governor


class ClaudeOnlineHookBridge:
    """Drive the C32 session from native Claude hook payloads.

    A bridge is a per-process front end, never the session state.  The C31
    receipt cell owned by the approved runner is the single writer; a bridge
    with no binding is inert and records why.
    """

    def __init__(
        self,
        *,
        state_dir: str | Path | None = None,
        ablation_arm: str | None = None,
        is_supervised_mcp: bool = False,
        binding: Binding | None = None,
    ) -> None:
        self._state_dir = Path(state_dir) if state_dir is not None else None
        policy = _policy_for_arm(ablation_arm)
        if binding is not None:
            if (
                ablation_arm is not None
                and parse_arm(ablation_arm) is not binding.arm
            ):
                raise ValueError("arm_conflict")
            policy = OnlinePolicyConfig(
                ablation_arm=binding.arm,
                policy_revision=binding.revision,
            )
            capabilities = frozenset(binding.capabilities)
        else:
            values = set(CLAUDE_NATIVE_CAPABILITIES)
            if is_supervised_mcp:
                values.add("in_flight_cancel")
            capabilities = frozenset(values)
        self._policy = policy
        self._host_capabilities = capabilities
        self._binding = binding
        self._bindings: dict[tuple, Binding] = {}
        self._runtimes: dict[tuple, _SessionRuntime] = {}
        self._runtime_by_governor: dict[int, _SessionRuntime] = {}
        self._gaps: list[str] = []
        if binding is not None:
            self._register_binding(binding)

    @property
    def gaps(self) -> tuple[str, ...]:
        return tuple(self._gaps)

    @property
    def binding(self) -> Binding | None:
        return self._binding

    # -- binding / runtime -------------------------------------------------

    @staticmethod
    def _binding_key(binding: Binding) -> tuple:
        return (
            binding.scope,
            binding.arm.value,
            binding.revision,
            binding.version,
        )

    def _register_binding(self, binding: Binding) -> None:
        if not isinstance(binding, Binding):
            raise TypeError("binding must be a Binding")
        self._bindings[self._binding_key(binding)] = binding

    def _binding_for(self, session_id: str) -> Binding | None:
        if (
            self._binding is not None
            and self._binding.scope[2] == session_id
        ):
            return self._binding
        candidates = [
            binding
            for binding in self._bindings.values()
            if binding.scope[2] == session_id
        ]
        if len(candidates) == 1:
            return candidates[0]
        return None

    @staticmethod
    def _bound_binding(bound: Binding | NativeSession) -> Binding:
        """The one identity source: the session's binding when one is given."""

        if isinstance(bound, NativeSession):
            binding = bound.binding
            if not isinstance(binding, Binding):
                raise ValueError("invalid_binding")
            return binding
        if isinstance(bound, Binding):
            return bound
        raise ValueError("invalid_binding")

    @staticmethod
    def _check_bound_event(binding: Binding, ev: ClaudeHookEvent) -> None:
        """Reject an event that does not belong to this native session.

        The host/build lock, the session and agent identities and the session
        generation are checked before any governor state can mutate, so a
        foreign event can never be merged into another actor's graph.
        """

        scope = binding.scope
        if not isinstance(scope, tuple) or len(scope) != 5:
            raise ValueError("invalid_scope")
        host, _run, session, actor, generation = scope
        if not isinstance(binding.user_plugin_mode, bool):
            raise ValueError("invalid_user_plugin_mode")
        version_ok = (
            supports_user_plugin_version(host, binding.version)
            if binding.user_plugin_mode
            else supports_harness_version(host, binding.version)
        )
        if not version_ok:
            raise ValueError(
                "unknown_host_version: "
                f"host={host!r} version={binding.version!r}"
            )
        if type(generation) is not int or generation < 0:
            raise ValueError("invalid_scope")
        if ev.session_id != session:
            raise ValueError("foreign_session")
        if (
            ev.agent_id is not None
            and ev.agent_id != actor
            and ev.hook_event_name not in _TEAM_LIFECYCLE_EVENTS
        ):
            raise ValueError("foreign_actor")

    def _runtime_for_binding(
        self, bound: Binding | NativeSession
    ) -> _SessionRuntime:
        """The runtime for one binding or the runner-owned session.

        A ``NativeSession`` from the approved runner is already built: its
        binding is the only identity source and this path must never open a
        second session.  A cached instance is returned only for the very same
        object; a different instance already cached under the same scope is a
        conflict instead of a silent replacement.
        """

        if isinstance(bound, NativeSession):
            return self._runtime_for_session(bound)
        if not isinstance(bound, Binding):
            raise ValueError("invalid_binding")
        key = self._binding_key(bound)
        runtime = self._runtimes.get(key)
        if runtime is not None:
            return runtime
        session = open_session(bound, _graph_context(bound.path_platform))
        runtime = _SessionRuntime(binding=bound, session=session)
        self._runtimes[key] = runtime
        self._runtime_by_governor[id(session.governor)] = runtime
        return runtime

    def _runtime_for_session(self, session: NativeSession) -> _SessionRuntime:
        """Wrap the runner-given session without opening or replacing one."""

        if not isinstance(session, NativeSession):
            raise ValueError("invalid_session")
        binding = session.binding
        if not isinstance(binding, Binding):
            raise ValueError("invalid_binding")
        self._register_binding(binding)
        key = self._binding_key(binding)
        runtime = self._runtimes.get(key)
        if runtime is not None:
            if runtime.session is session:
                return runtime
            # Another session instance already owns this scope; never swap it.
            raise ValueError("session_conflict")
        other = self._runtime_by_governor.get(id(session.governor))
        if other is not None and other.session is not session:
            raise ValueError("session_conflict")
        runtime = _SessionRuntime(binding=binding, session=session)
        self._runtimes[key] = runtime
        self._runtime_by_governor[id(session.governor)] = runtime
        return runtime

    def _runtime_for(self, session_id: str) -> _SessionRuntime:
        binding = self._binding_for(session_id)
        if binding is None:
            raise _UnboundSession(f"unbound_session:{session_id}")
        return self._runtime_for_binding(binding)

    # -- public entry points -----------------------------------------------

    def handle_native_payload(
        self, data: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Keep the native call surface; unbound sessions stay neutral."""

        try:
            ev = parse_claude_hook_payload(data)
        except (TypeError, ValueError) as exc:
            self._gaps.append(f"invalid_event:{type(exc).__name__}")
            return {}
        try:
            runtime = self._runtime_for(ev.session_id)
        except _UnboundSession as exc:
            self._gaps.append(str(exc))
            return {}
        return self._handle_event(runtime, ev, facts=None)["output"]

    def handle_bound(
        self, bound: Binding | NativeSession, data: Mapping[str, Any]
    ) -> Receipt:
        """Dispatch one runner-owned event and return its receipt.

        ``bound`` is either the old :class:`Binding` (the bridge still opens a
        session for it) or the :class:`NativeSession` handed over by the
        approved runner's ``session_dispatch``.  In the latter case the
        session's binding is the only identity source; this method never opens
        a session and detection plus acknowledgements go through that exact
        object.  The envelope kind is ``hook`` for a native payload (optionally
        with runner-owned ``trusted_facts``) or ``ack`` for one delivery stage.
        """

        binding = self._bound_binding(bound)
        if not isinstance(data, Mapping):
            raise ValueError("invalid_event")
        self._register_binding(binding)
        kind = data.get("kind")
        if kind == "ack":
            return self._handle_ack(bound, data)

        payload = data.get("payload")
        if not isinstance(payload, Mapping):
            payload = data
        elif _non_blank(data.get("decision_batch_id")) is not None:
            payload = {
                **payload,
                "decision_batch_id": _non_blank(data.get("decision_batch_id")),
            }
        facts = data.get("trusted_facts")
        if facts is not None and not isinstance(facts, Mapping):
            raise ValueError("invalid_facts")
        ev = parse_claude_hook_payload(payload)
        self._check_bound_event(binding, ev)
        if (
            payload is not data
            and ev.hook_event_name == "UserPromptSubmit"
            and (
                (_prompt_origin(data) or "").casefold() in _NON_HUMAN_ORIGINS
                or _is_delegated(data)
            )
        ):
            return Receipt(seq=0, body={"output": {}}, delivery_ids=(), valid=True)
        runtime = self._runtime_for_binding(bound)
        body = self._handle_event(runtime, ev, facts=facts)
        return Receipt(
            seq=0,
            body=body,
            delivery_ids=tuple(runtime.delivery_ids),
            valid=True,
        )

    def _handle_ack(
        self, bound: Binding | NativeSession, data: Mapping[str, Any]
    ) -> Receipt:
        delivery_id = data.get("delivery_id")
        stage = data.get("stage")
        evidence_id = data.get("evidence_id")
        runtime = self._runtime_for_binding(bound)
        if (
            not isinstance(delivery_id, str)
            or not delivery_id
            or stage not in _RECEIPT_STAGES
            or _non_blank(evidence_id) is None
        ):
            return Receipt(
                seq=0,
                body={"acked": False, "error": "invalid_ack"},
                delivery_ids=(),
            )
        accepted = runtime.session.ack(
            delivery_id, stage=str(stage), evidence_id=str(evidence_id)
        )
        return Receipt(
            seq=0,
            body={
                "acked": bool(accepted),
                "delivery_id": delivery_id,
                "stage": stage,
            },
            delivery_ids=(),
        )

    # -- event handling ----------------------------------------------------

    def _handle_event(
        self,
        runtime: _SessionRuntime,
        ev: ClaudeHookEvent,
        *,
        facts: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        runtime.delivery_ids = []
        runtime.gaps = []
        runtime.facts = facts
        runtime.last_reply = None
        runtime.last_turn_end = False
        runtime.last_session_end = None
        runtime.last_reset = False
        self._prune_dispatches(runtime)
        output = self._dispatch(runtime, ev, runtime.seq)
        self._prune_dispatches(runtime)
        runtime.seq += 1
        body: dict[str, Any] = {
            "output": output,
            "event": ev.hook_event_name,
            "gaps": list(runtime.gaps),
        }
        if ev.hook_event_name in _STOP_EVENTS:
            body["reply"] = runtime.last_reply
            body["turn_end"] = runtime.last_turn_end
        if runtime.last_session_end is not None:
            body["session_end"] = runtime.last_session_end
        if runtime.last_reset:
            body["reset"] = True
        return body

    def _advance_turn(self, runtime: _SessionRuntime, ev: ClaudeHookEvent) -> None:
        name = ev.hook_event_name
        if name == "UserPromptSubmit":
            if not _is_human_prompt(ev):
                return
            if ev.prompt_id is not None:
                runtime.turn = ev.prompt_id
            else:
                runtime.turn_counter += 1
                runtime.turn = f"{ev.session_id}#{runtime.turn_counter}"
        elif ev.prompt_id is not None and ev.prompt_id != runtime.turn:
            runtime.turn = ev.prompt_id

    def _turn(self, runtime: _SessionRuntime, ev: ClaudeHookEvent) -> str:
        return runtime.turn or ev.prompt_id or ev.session_id

    def _dispatch(
        self,
        runtime: _SessionRuntime,
        ev: ClaudeHookEvent,
        seq: int,
    ) -> dict[str, Any]:
        self._advance_turn(runtime, ev)
        name = ev.hook_event_name
        governor = runtime.governor
        if name == "PreToolUse":
            return self._dispatch_pre(governor, ev, seq)
        if name in _RESULT_EVENTS:
            return self._dispatch_post(governor, ev, seq)
        if name == "SubagentStart":
            return self._dispatch_subagent_start(runtime, ev, seq)
        if name == "TeammateIdle":
            return self._dispatch_teammate_idle(runtime, ev, seq)
        if name == "TaskCompleted":
            return self._dispatch_task_completed(runtime, ev, seq)
        if name == "UserPromptSubmit":
            return self._dispatch_user(runtime, ev, seq)
        if name in _STOP_EVENTS:
            return self._dispatch_stop(runtime, ev, seq)
        if name in _RESET_EVENTS:
            return self._dispatch_reset(runtime, ev, seq)
        if name in {"clear", "Clear", "SessionClear", "SessionReset"} or (
            name == "SessionStart" and (ev.prompt_origin or "").casefold() == "clear"
        ):
            self._clear_dispatches(runtime)
            return {}
        if name == "SessionEnd":
            return self._dispatch_session_end(runtime, ev, seq)
        # PreCompact deliberately does not clear the detection graph.
        if name == "PreCompact":
            return {}
        return {}

    def _render_decisions(
        self,
        runtime: _SessionRuntime,
        decisions: list[GovernanceDecision],
        *,
        hook_event_name: str,
        forbid_deny: bool = False,
    ) -> dict[str, Any]:
        messages: list[str] = []
        denial: dict[str, Any] | None = None
        for decision in decisions:
            payload = decision.payload
            if (
                payload is not None
                and decision.allow_execution
                and decision.action in _DELIVERY_ACTIONS
                and not runtime.session.queue_once(decision)
            ):
                continue
            output = render_claude_hook_output(
                decision,
                hook_event_name=hook_event_name,
                forbid_deny=forbid_deny,
            )
            if not _output_delivers(output):
                continue
            specific = output.get("hookSpecificOutput")
            if not isinstance(specific, Mapping):
                continue
            if payload is not None:
                runtime.delivery_ids.append(payload.delivery_id)
            if specific.get("permissionDecision") == "deny":
                if denial is None:
                    denial = output
                continue
            message = _non_blank(specific.get("additionalContext"))
            if message is not None:
                messages.append(message)
        if denial is not None:
            return denial
        if not messages:
            return {}
        return {
            "hookSpecificOutput": {
                "hookEventName": hook_event_name,
                "additionalContext": "\n\n".join(messages),
            }
        }

    def _dispatch_user(
        self,
        runtime: _SessionRuntime,
        ev: ClaudeHookEvent,
        seq: int,
    ) -> dict[str, Any]:
        if ev.prompt is None or not _is_human_prompt(ev):
            runtime.gaps.append("user_unobservable")
            return {}
        runtime.last_user_prompt = ev.prompt
        runtime.user_asked_subagent = bool(
            _USER_ASKED_SUBAGENT_RE.search(ev.prompt)
        )
        event = ReplayEvent(
            event_id=f"claude:{ev.session_id}:{seq}:user",
            trace_id=ev.session_id,
            order_key=(seq * 2,),
            kind="message",
            role="user",
            origin="human",
            content=ev.prompt,
            visible_text=ev.prompt,
            cwd=ev.cwd,
            source_ref=(
                {"prompt_id": ev.prompt_id} if ev.prompt_id else {}
            ),
        )
        decisions = runtime.session.boundary(
            turn=self._turn(runtime, ev), kind="user", event=event
        )
        return self._render_decisions(
            runtime, decisions, hook_event_name=ev.hook_event_name
        )

    def _dispatch_reset(
        self,
        runtime: _SessionRuntime,
        ev: ClaudeHookEvent,
        seq: int,
    ) -> dict[str, Any]:
        event = ReplayEvent(
            event_id=f"claude:{ev.session_id}:{seq}:reset",
            trace_id=ev.session_id,
            order_key=(seq * 2,),
            kind="context_reset",
            cwd=ev.cwd,
            source_ref={"completed_compaction": True},
        )
        runtime.session.boundary(
            turn=self._turn(runtime, ev), kind="reset", event=event
        )
        self._clear_dispatches(runtime)
        staged = getattr(runtime.governor, "_staged_levers", None)
        if staged is not None:
            reset_dispatches = getattr(
                staged, "reset_subagent_dispatches", None
            )
            if callable(reset_dispatches):
                reset_dispatches()
        runtime.last_reset = True
        return {}

    def _dispatch_stop(
        self,
        runtime: _SessionRuntime,
        ev: ClaudeHookEvent,
        seq: int,
    ) -> dict[str, Any]:
        if ev.hook_event_name == "SubagentStop":
            child_key = ev.agent_id or runtime.binding.scope[3]
            child = runtime.child_scopes.setdefault(child_key, {})
            child.update(
                {
                    "status": "stopped",
                    "stop_hook_active": ev.stop_hook_active,
                    "reason": ev.reason,
                    "transcript_path": ev.transcript_path,
                    "last_assistant_message_present": bool(
                        ev.last_assistant_message
                    ),
                }
            )
            if ev.agent_id is None or ev.agent_id == runtime.binding.scope[3]:
                turn = self._turn(runtime, ev)
                if not ev.stop_hook_active and ev.last_assistant_message is not None:
                    message_id = ev.message_id or (
                        f"{turn}:{_sha(ev.last_assistant_message)[:16]}"
                    )
                    reply = ReplayEvent(
                        event_id=f"claude:{ev.session_id}:{seq}:reply:{message_id}",
                        trace_id=ev.session_id,
                        order_key=(seq * 2,),
                        kind="message",
                        role="assistant",
                        origin="agent",
                        content=ev.last_assistant_message,
                        visible_text=ev.last_assistant_message,
                        cwd=ev.cwd,
                        source_ref={"message_id": message_id},
                    )
                    runtime.session.boundary(turn=turn, kind="reply", event=reply)
                    runtime.last_reply = {
                        "message_id": message_id,
                        "observed": True,
                        "delivered": False,
                    }
                if not ev.stop_hook_active and not ev.background_open:
                    runtime.session.boundary(turn=turn, kind="turn_end")
                    runtime.last_turn_end = True
                    if runtime.last_reply is not None:
                        runtime.last_reply["delivered"] = True
            return {}
        turn = self._turn(runtime, ev)
        outputs: list[dict[str, Any]] = []

        if ev.stop_hook_active:
            # The host is already continuing this turn; never force another.
            runtime.gaps.append("stop_hook_active")
        elif ev.last_assistant_message is None:
            runtime.gaps.append("reply_unobservable")
        else:
            message_id = ev.message_id or (
                f"{turn}:{_sha(ev.last_assistant_message)[:16]}"
            )
            reply = ReplayEvent(
                event_id=f"claude:{ev.session_id}:{seq}:reply:{message_id}",
                trace_id=ev.session_id,
                order_key=(seq * 2,),
                kind="message",
                role="assistant",
                origin="agent",
                content=ev.last_assistant_message,
                visible_text=ev.last_assistant_message,
                cwd=ev.cwd,
                source_ref={"message_id": message_id},
            )
            decisions = runtime.session.boundary(
                turn=turn, kind="reply", event=reply
            )
            rendered = self._render_decisions(
                runtime, decisions, hook_event_name=ev.hook_event_name
            )
            if rendered:
                outputs.append(rendered)
            runtime.last_reply = {
                "message_id": message_id,
                "observed": True,
                "delivered": False,
            }

        if ev.stop_hook_active:
            return _merge_outputs(outputs, ev.hook_event_name)

        # A background job or a scheduled wakeup keeps the turn open.
        if ev.background_open:
            runtime.gaps.append("background_turn_open")
            return _merge_outputs(outputs, ev.hook_event_name)

        decisions = runtime.session.boundary(turn=turn, kind="turn_end")
        rendered = self._render_decisions(
            runtime, decisions, hook_event_name=ev.hook_event_name
        )
        if rendered:
            outputs.append(rendered)
        runtime.last_turn_end = True
        if runtime.last_reply is not None:
            runtime.last_reply["delivered"] = True
        return _merge_outputs(outputs, ev.hook_event_name)

    def _dispatch_session_end(
        self,
        runtime: _SessionRuntime,
        ev: ClaudeHookEvent,
        seq: int,
    ) -> dict[str, Any]:
        runtime.session.finish()
        runtime.last_session_end = {"reason": ev.reason or ""}
        return {}

    # -- subagent / agent-team dispatch ------------------------------------

    @staticmethod
    def _dispatch_prompt_text(ev: ClaudeHookEvent) -> str:
        return (
            _non_blank(ev.tool_input.get("prompt"))
            or _non_blank(ev.tool_input.get("description"))
            or ""
        ).strip()

    @staticmethod
    def _dispatch_subagent_type(ev: ClaudeHookEvent) -> str | None:
        for key in ("subagent_type", "agent_type", "type"):
            value = _non_blank(ev.tool_input.get(key))
            if value is not None:
                return value
        return None

    def clear_dispatches(self, session: NativeSession) -> None:
        runtime = self._runtime_by_governor.get(id(session.governor))
        if runtime is not None and runtime.session is session:
            self._clear_dispatches(runtime)

    @staticmethod
    def _clear_dispatches(runtime: _SessionRuntime) -> None:
        runtime.dispatched_scopes.clear()
        runtime.evaluated_dispatch_call_ids.clear()
        runtime.reminded_dispatch_call_ids.clear()
        runtime.pending_dispatches.clear()
        runtime.dispatched_by_agent_id.clear()

    @staticmethod
    def _forget_dispatch(runtime: _SessionRuntime, call_id: str) -> None:
        runtime.pending_dispatches.pop(call_id, None)
        runtime.evaluated_dispatch_call_ids.discard(call_id)
        runtime.reminded_dispatch_call_ids.discard(call_id)
        for agent_id, record in list(runtime.dispatched_by_agent_id.items()):
            if record["call_id"] == call_id:
                del runtime.dispatched_by_agent_id[agent_id]

    @classmethod
    def _prune_dispatches(cls, runtime: _SessionRuntime) -> None:
        cutoff = time.monotonic() - _DISPATCH_TTL_S
        # Both advisory sets are subsets of the pending calls.
        for call_id, record in list(runtime.pending_dispatches.items()):
            if (
                record["created_ts"] < cutoff
                or len(runtime.pending_dispatches) > _DISPATCH_MAX
            ):
                cls._forget_dispatch(runtime, call_id)
        for agent_id, record in list(runtime.dispatched_by_agent_id.items()):
            if (
                record["created_ts"] < cutoff
                or len(runtime.dispatched_by_agent_id) > _DISPATCH_MAX
            ):
                del runtime.dispatched_by_agent_id[agent_id]

    def _dispatch_record(
        self, runtime: _SessionRuntime, ev: ClaudeHookEvent
    ) -> dict[str, Any]:
        prompt_text = self._dispatch_prompt_text(ev)
        target_paths = _extract_target_paths(prompt_text, ev.tool_input)
        return {
            "call_id": ev.call_id,
            "created_ts": time.monotonic(),
            "tool_name": ev.tool_name,
            "prompt": prompt_text,
            "delegated_prompt": prompt_text,
            "target_paths": list(target_paths),
            "scope_key": _normalize_dispatch_scope(prompt_text, target_paths),
            "subagent_type": self._dispatch_subagent_type(ev),
            "agent_id": None,
            "correlated": False,
        }

    def _record_team_tool_event(
        self,
        runtime: _SessionRuntime,
        ev: ClaudeHookEvent,
        *,
        stage: str,
        seq: int,
    ) -> None:
        low_tool = ev.tool_name.casefold()
        team_state = runtime.agent_team_state
        tool_input = ev.tool_input
        if low_tool == "teamcreate":
            if stage == "post" and _verified_success(ev):
                response = (
                    ev.tool_response
                    if isinstance(ev.tool_response, Mapping)
                    else {}
                )
                team_name = (
                    _non_blank(tool_input.get("team_name"))
                    or _non_blank(tool_input.get("name"))
                    or _non_blank(response.get("team_name"))
                    or ev.team_name
                    or "default"
                )
                teams = team_state.setdefault("teams", {})
                teams[team_name] = {
                    "team_name": team_name,
                    "call_id": ev.call_id,
                    "tool_name": ev.tool_name,
                    "seq": seq,
                    "status": "created",
                }
            return
        if low_tool in _DISPATCH_TOOL_NAMES:
            member_name = _non_blank(tool_input.get("name"))
            team_name = (
                _non_blank(tool_input.get("team_name"))
                or _non_blank(tool_input.get("team"))
                or ev.team_name
            )
            if member_name is not None or team_name is not None:
                key = (
                    member_name
                    or team_name
                    or ev.call_id
                    or f"member-{seq}"
                )
                members = team_state.setdefault("members", {})
                members[key] = {
                    "name": member_name,
                    "team_name": team_name,
                    "agent_id": ev.agent_id,
                    "call_id": ev.call_id,
                    "stage": stage,
                    "seq": seq,
                }
            if stage == "post" and isinstance(ev.tool_response, Mapping):
                agent_id = _non_blank(
                    ev.tool_response.get("agentId")
                ) or _non_blank(ev.tool_response.get("agent_id"))
                if agent_id is not None:
                    record = (
                        runtime.pending_dispatches.get(ev.call_id)
                        if ev.call_id is not None
                        else None
                    )
                    if record is not None and record["agent_id"] not in (
                        None, agent_id
                    ):
                        return
                    if record is None:
                        record = self._dispatch_record(runtime, ev)
                        record["correlated"] = True
                        record["agent_id"] = agent_id
                        if ev.call_id is not None:
                            runtime.pending_dispatches[ev.call_id] = record
                    else:
                        record["agent_id"] = agent_id
                        record["correlated"] = True
                    runtime.dispatched_by_agent_id[agent_id] = record
                    child = runtime.child_scopes.setdefault(agent_id, {})
                    child.setdefault("agent_id", agent_id)
                    child.setdefault("status", "started")
            return
        if low_tool == "sendmessage":
            messages = team_state.setdefault("messages", [])
            messages.append(
                {
                    "from": ev.agent_id or runtime.binding.scope[3],
                    "to": _non_blank(tool_input.get("recipient"))
                    or _non_blank(tool_input.get("to")),
                    "call_id": ev.call_id,
                    "stage": stage,
                    "seq": seq,
                }
            )

    def _evaluate_dispatch_advisory(
        self,
        runtime: _SessionRuntime,
        ev: ClaudeHookEvent,
        *,
        stage: str,
    ) -> str | None:
        if stage != "pre":
            return None
        if ev.tool_name.casefold() not in _DISPATCH_TOOL_NAMES:
            return None
        prompt_text = self._dispatch_prompt_text(ev)
        target_paths = _extract_target_paths(prompt_text, ev.tool_input)
        scope_key = _normalize_dispatch_scope(prompt_text, target_paths)
        if (
            ev.call_id is not None
            and ev.call_id not in runtime.pending_dispatches
        ):
            runtime.pending_dispatches[ev.call_id] = (
                self._dispatch_record(runtime, ev)
            )
        if ev.call_id is not None and (
            ev.call_id in runtime.evaluated_dispatch_call_ids
            or ev.call_id in runtime.reminded_dispatch_call_ids
        ):
            return None
        if ev.call_id is not None:
            runtime.evaluated_dispatch_call_ids.add(ev.call_id)

        # Low-frequency semantic drift check via governor (fail-open).
        semantic_drift: tuple[bool, str] = (False, "")
        assessor = getattr(
            runtime.governor, "assess_subagent_dispatch_semantic", None
        )
        if callable(assessor) and prompt_text:
            try:
                res = assessor(prompt_text, call_id=ev.call_id)
                if isinstance(res, tuple) and len(res) == 2:
                    semantic_drift = (bool(res[0]), str(res[1] or ""))
            except Exception:  # noqa: BLE001 - semantic drift must fail open
                semantic_drift = (False, "")

        prior_dispatches: list[dict[str, Any]] = []
        for prev_scope_key, existing in runtime.dispatched_scopes.items():
            known_call_ids = {
                existing.get("call_id"),
                existing.get("first_call_id"),
            }
            if ev.call_id is not None and ev.call_id in known_call_ids:
                continue
            prior_dispatches.append(
                {
                    "dispatch_key": (
                        existing.get("dispatch_key") or prev_scope_key
                    ),
                    "scope_key": prev_scope_key,
                    "prompt": existing.get("prompt", ""),
                    "paths": list(existing.get("target_paths") or ()),
                }
            )

        staged = getattr(runtime.governor, "_staged_levers", None)
        checklist_items = (
            getattr(staged, "_checklist_items", ()) or ()
            if staged is not None
            else ()
        )
        main_request = (
            (getattr(staged, "_request", "") if staged is not None else "")
            or runtime.last_user_prompt
        )
        verdict = evaluate_subagent_dispatch(
            prompt_text,
            checklist_items=checklist_items,
            main_request=main_request,
            user_asked_subagent=runtime.user_asked_subagent,
            prior_dispatches=prior_dispatches,
            f3_max_chars=_SMALL_TASK_MAX_CHARS,
            f3_max_paths=_SMALL_TASK_MAX_PATHS,
            semantic_drift=semantic_drift,
        )

        record_key = scope_key or (verdict.dispatch_key if prompt_text else None)
        if record_key is not None:
            existing = runtime.dispatched_scopes.get(record_key)
            if existing is None:
                runtime.dispatched_scopes[record_key] = {
                    "first_call_id": ev.call_id,
                    "call_id": ev.call_id,
                    "stage": stage,
                    "prompt": prompt_text,
                    "dispatch_key": verdict.dispatch_key,
                    "target_paths": list(target_paths),
                }
            else:
                existing["call_id"] = ev.call_id

        if not verdict.unnecessary or not verdict.message.strip():
            return None
        reminder = verdict.message.strip()
        runtime.dispatch_audit_events.append(
            {
                "event": "dispatch_advisory",
                "stage": stage,
                "call_id": ev.call_id,
                "reasons": list(verdict.reasons),
                "subtype": verdict.subtype,
                "scope_key": record_key,
                "dispatch_key": verdict.dispatch_key,
                "target_paths": list(target_paths),
                "prompt_len": len(prompt_text),
                "action": "remind_non_blocking",
            }
        )
        if ev.call_id is not None:
            runtime.reminded_dispatch_call_ids.add(ev.call_id)
        return reminder

    def _dispatch_subagent_start(
        self,
        runtime: _SessionRuntime,
        ev: ClaudeHookEvent,
        seq: int,
    ) -> dict[str, Any]:
        delegated_prompt = ev.delegated_prompt
        correlated = False
        correlation_source = "uncorrelated"
        record: dict[str, Any] | None = None
        if delegated_prompt is not None:
            correlated = True
            correlation_source = "event"
        else:
            dispatch_key = ev.parent_tool_use_id or ev.call_id
            if dispatch_key is not None:
                record = runtime.pending_dispatches.get(dispatch_key)
                correlation_source = "parent_tool_use_id"
            elif ev.agent_id is not None:
                record = runtime.dispatched_by_agent_id.get(ev.agent_id)
                correlation_source = "agent_id"
            if record is not None and (
                ev.agent_id is None
                or record["agent_id"] not in (None, ev.agent_id)
                or ev.parent_agent_id not in (None, runtime.binding.scope[3])
                or ev.parent_session_id not in (None, runtime.binding.scope[2])
            ):
                record = None
            correlated = record is not None
            if not correlated:
                correlation_source = "uncorrelated"
        if record is not None:
            record["correlated"] = True
            if ev.agent_id is not None:
                record["agent_id"] = ev.agent_id
                runtime.dispatched_by_agent_id.setdefault(
                    ev.agent_id, record
                )
            if delegated_prompt is None:
                delegated_prompt = _non_blank(
                    record.get("delegated_prompt")
                ) or _non_blank(record.get("prompt"))
        if (
            delegated_prompt is not None
            and ev.agent_id is not None
            and ev.agent_id != "main"
            and ev.agent_id == runtime.binding.scope[3]
        ):
            staged = getattr(runtime.governor, "_staged_levers", None)
            binder = getattr(staged, "bind_delegated_prompt", None)
            if (
                callable(binder)
                and getattr(staged, "delegated_prompt", None) != delegated_prompt
            ):
                binder(delegated_prompt)
            # Record the actual delegation as agent context. The E.2 floor
            # requires an observed event even when the child has no user turn.
            runtime.governor.handle_lifecycle_event(
                ReplayEvent(
                    event_id=f"claude:{ev.session_id}:{seq}:delegation",
                    trace_id=ev.session_id,
                    order_key=(seq * 2,),
                    kind="message",
                    role="agent",
                    origin="agent",
                    content=delegated_prompt,
                    visible_text=delegated_prompt,
                    cwd=ev.cwd,
                    source_ref={"kind": "delegation", "agent_id": ev.agent_id},
                )
            )
        child_key = ev.agent_id or ev.parent_tool_use_id or f"subagent-{seq}"
        child = runtime.child_scopes.setdefault(child_key, {})
        child.update(
            {
                "agent_id": ev.agent_id,
                "agent_type": ev.agent_type,
                "parent_session_id": ev.parent_session_id or ev.session_id,
                "parent_agent_id": ev.parent_agent_id
                or runtime.binding.scope[3],
                "delegated_prompt": delegated_prompt,
                "correlated": correlated,
                "correlation_source": correlation_source,
                "team_name": ev.team_name,
                "teammate_name": ev.teammate_name,
                "transcript_path": ev.transcript_path,
                "status": "started",
            }
        )
        return {
            "hookSpecificOutput": {
                "hookEventName": "SubagentStart",
                "additionalContext": SUBAGENT_START_REMINDER,
            }
        }

    def _dispatch_teammate_idle(
        self,
        runtime: _SessionRuntime,
        ev: ClaudeHookEvent,
        seq: int,
    ) -> dict[str, Any]:
        key = ev.agent_id or ev.teammate_name or f"teammate-{seq}"
        teammates = runtime.agent_team_state.setdefault("teammates", {})
        teammates[key] = {
            "status": "idle",
            "agent_id": ev.agent_id,
            "teammate_name": ev.teammate_name,
            "team_name": ev.team_name,
            "reason": ev.reason,
            "seq": seq,
        }
        return {}

    def _dispatch_task_completed(
        self,
        runtime: _SessionRuntime,
        ev: ClaudeHookEvent,
        seq: int,
    ) -> dict[str, Any]:
        completed = runtime.agent_team_state.setdefault(
            "completed_tasks", []
        )
        completed.append(
            {
                "task_id": ev.task_id,
                "agent_id": ev.agent_id,
                "teammate_name": ev.teammate_name,
                "team_name": ev.team_name,
                "reason": ev.reason,
                "seq": seq,
            }
        )
        return {}

    # -- pre / post --------------------------------------------------------

    def _dispatch_pre(
        self,
        governor: OnlineGovernor,
        ev: ClaudeHookEvent,
        seq: int,
    ) -> dict[str, Any]:
        runtime = self._runtime_by_governor[id(governor)]
        if ev.call_id is None:
            # A missing native call id is never replaced by the sequence.
            runtime.gaps.append("missing_call")
            return {}
        low_tool = ev.tool_name.casefold()
        if low_tool in _TEAM_TOOL_NAMES:
            self._record_team_tool_event(runtime, ev, stage="pre", seq=seq)
        call, event = to_pending_call_and_event(ev, seq=seq)
        decision = runtime.session.pre(
            turn=self._turn(runtime, ev),
            attempt=ev.call_id,
            call=call,
            event=event,
            facts=runtime.facts,
        )
        is_isolation_deny = _is_workspace_isolation_decision(decision)
        if low_tool in _DISPATCH_TOOL_NAMES:
            base_output = self._render_decisions(
                runtime,
                [decision],
                hook_event_name="PreToolUse",
                forbid_deny=not is_isolation_deny,
            )
            if is_isolation_deny:
                return base_output
            advisory = self._evaluate_dispatch_advisory(
                runtime, ev, stage="pre"
            )
            return _merge_specific_output(
                base_output,
                hook_event_name="PreToolUse",
                additional_context=advisory,
                forbid_deny=True,
            )
        if low_tool in _TEAM_TOOL_NAMES:
            return self._render_decisions(
                runtime,
                [decision],
                hook_event_name="PreToolUse",
                forbid_deny=not is_isolation_deny,
            )
        return self._render_decisions(
            runtime, [decision], hook_event_name="PreToolUse"
        )

    def _dispatch_post(
        self,
        governor: OnlineGovernor,
        ev: ClaudeHookEvent,
        seq: int,
    ) -> dict[str, Any]:
        runtime = self._runtime_by_governor[id(governor)]
        if ev.call_id is None:
            runtime.gaps.append("missing_call")
        elif ev.hook_event_name == "PostToolUseFailure":
            self._forget_dispatch(runtime, ev.call_id)
        event = to_post_result_event(ev, seq=seq)
        facts: dict[str, Any] = (
            dict(runtime.facts) if isinstance(runtime.facts, Mapping) else {}
        )
        status = _result_status(ev)
        if status in {"error", "interrupted"}:
            facts["call_succeeded"] = False
        elif status == "unknown":
            facts["call_succeeded"] = None
        else:
            facts.setdefault("call_succeeded", _verified_success(ev))
        if ev.call_id is not None:
            facts.setdefault("attempt", ev.call_id)
        if ev.tool_name:
            facts.setdefault("tool_name", ev.tool_name)
        if ev.tool_input:
            facts.setdefault("tool_input", dict(ev.tool_input))
        if ev.cwd:
            facts.setdefault("cwd", ev.cwd)
        if "mutated_paths" not in facts:
            derived = _mutated_paths(ev)
            if derived is not None:
                facts["mutated_paths"] = derived
            elif ev.tool_name.casefold() in E_KINDS_WRITE_TOOLS:
                facts["mutated_paths"] = None
        decisions = runtime.session.post(
            turn=self._turn(runtime, ev),
            event=event,
            facts=facts,
        )
        base_output = self._render_decisions(
            runtime, decisions, hook_event_name=ev.hook_event_name
        )
        low_tool = ev.tool_name.casefold()
        if (
            low_tool in _TEAM_TOOL_NAMES
            and ev.hook_event_name != "PostToolUseFailure"
        ):
            self._record_team_tool_event(runtime, ev, stage="post", seq=seq)
        output = base_output
        policy = getattr(governor, "_policy", None)
        shaper = getattr(governor, "evaluate_post_execute_shaping", None)
        if (
            ev.hook_event_name == "PostToolUse"
            and bool(
                getattr(policy, "enable_post_execute_folding", False)
            )
            and low_tool in _FOLD_ALLOWED_TOOLS
            and low_tool not in _FOLD_EXCLUDED_TOOLS
            and _verified_success(ev)
            and callable(shaper)
        ):
            exit_code = _extract_exit_code(ev.tool_response)
            stderr_val = (
                ev.tool_response.get("stderr")
                if isinstance(ev.tool_response, Mapping)
                else None
            )
            has_large_stderr = (
                isinstance(stderr_val, str) and len(stderr_val.strip()) >= 100
            )
            if (
                (exit_code is None or exit_code == 0)
                and not has_large_stderr
                and not _is_multimodal_or_truncated_response(
                    ev.tool_response, event.content or "", facts
                )
            ):
                shaping = shaper(
                    turn_id=self._turn(runtime, ev),
                    attempt_id=ev.call_id,
                    call_id=ev.call_id,
                    tool_name=ev.tool_name,
                    tool_input=ev.tool_input,
                    output_text=event.content or "",
                    is_error=False,
                    cwd=ev.cwd,
                    proof_facts=facts,
                )
                if isinstance(shaping, Mapping):
                    replacement = shaping.get("replacement_content")
                    spill_path = shaping.get("spill_path")
                    shaping_kind = str(shaping.get("shaping_kind") or "")
                    recoverable = True
                    if isinstance(spill_path, str) and spill_path:
                        recoverable = Path(spill_path).is_file()
                    elif shaping_kind in {
                        "deterministic_log_fold",
                        "selective_append_narrowing",
                    }:
                        recoverable = False
                    if recoverable:
                        updated_payload = _replace_response_output_text(
                            ev.tool_response, replacement
                        )
                        if (
                            isinstance(replacement, str)
                            and replacement
                            and updated_payload is not None
                        ):
                            output = _merge_specific_output(
                                output,
                                hook_event_name=ev.hook_event_name,
                                updated_tool_output=updated_payload,
                                forbid_deny=True,
                            )
        return output


def _merge_outputs(
    outputs: list[dict[str, Any]], hook_event_name: str = "Stop"
) -> dict[str, Any]:
    messages: list[str] = []
    for output in outputs:
        specific = output.get("hookSpecificOutput")
        if not isinstance(specific, Mapping):
            continue
        message = _non_blank(specific.get("additionalContext"))
        if message is not None:
            messages.append(message)
    if not messages:
        return {}
    return {
        "hookSpecificOutput": {
            "hookEventName": hook_event_name,
            "additionalContext": "\n\n".join(messages),
        }
    }
