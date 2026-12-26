"""Adapters for lossless GitHub-hosted Claude and Codex traces."""

from __future__ import annotations

import hashlib
import html
import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.engine import settings

from .event_facts import _user_action_kind, _user_message_class
from .trace import PendingCall, ReplayEvent, TraceBundle, validate_call_index
from .visibility import mark_visible_text
from .background import append_background_ends, complete_missing_results, notification_ends
from .specstory import (RenderedCall, parse_rendered_block, parse_rendered_parts,
                        decode_rendered_arguments, resolve_rendered_edit)
from src.engine.semantics.results import _TRUNCATION

_DIALECTS = {
    "claude": "claude",
    "claude-code": "claude",
    "claude-code-jsonl": "claude",
    "claude-jsonl": "claude",
    "entire-claude": "claude",
    "codex": "codex",
    "codex-jsonl": "codex",
    "codex-rollout-jsonl": "codex",
    "entire-codex": "codex",
    "openclaw-codex": "codex",
    "pi": "pi",
    "pi-jsonl": "pi",
    "pi-session-jsonl": "pi",
    "openclaw-pi": "pi",
    "specstory": "specstory",
    "specstory-markdown": "specstory",
    "cline": "cline",
    "cline-api-json": "cline",
    "cline-paired-json": "cline",
    "opencode": "opencode",
    "entire-opencode": "opencode",
    "antigravity": "antigravity",
    "entire-antigravity": "antigravity",
    "copilot-cli": "copilot_cli",
    "entire-copilot-cli": "copilot_cli",
}

_SPECSTORY_TURN = re.compile(
    r"(?m)^_\*\*(?P<role>User|Assistant|Agent)(?P<meta>(?:\s*\([^)]*\))*)\*\*_$"
)
_SPECSTORY_TOOL = re.compile(
    r"<tool-use\b(?P<attrs>[^>]*)>(?P<body>.*?)</tool-use>", re.DOTALL
)
_SPECSTORY_RESULT = re.compile(
    r"<(?P<tag>tool-result|tool-output|command-output)\b[^>]*>(?P<body>.*?)</(?P=tag)>",
    re.DOTALL | re.IGNORECASE,
)
_TOOL_ATTRIBUTE = re.compile(r'data-tool-(?P<key>type|name)="(?P<value>[^"]*)"')
_CLINE_TASK = re.compile(r"<task>\s*(?P<body>.*?)\s*</task>", re.DOTALL)
_CLINE_ENVIRONMENT = re.compile(
    r"<environment_details>.*?</environment_details>", re.DOTALL
)
_CLINE_PSEUDO = re.compile(r"^\s*(?:\[TASK RESUMPTION\]|\[Response interrupted)")
# A resumed task wraps the user's new words in <user_message>; the rest of the
# block is the client's own continuation wrapper.
_CLINE_TASK_RESUMPTION = re.compile(r"\A\s*\[TASK RESUMPTION\]")
_CLINE_USER_MESSAGE = re.compile(
    r"<user_message>\s*(?P<body>.*?)\s*</user_message>", re.DOTALL
)
_CLINE_XML = re.compile(
    r"<(?P<name>[a-z][a-z0-9_]*)\b(?P<attrs>[^>]*)>(?P<body>.*?)</(?P=name)>",
    re.DOTALL,
)
_CLINE_TOOL_NAMES = {
    "execute_command", "read_file", "write_to_file", "replace_in_file",
    "search_files", "list_files", "list_code_definition_names", "browser_action",
    "use_mcp_tool", "access_mcp_resource", "ask_followup_question", "plan_mode_response",
    "plan_mode_respond", "attempt_completion", "new_task", "load_mcp_documentation",
    "condense", "summarize_task", "report_bug", "new_rule", "web_fetch",
}
_CLINE_TOOL_START = re.compile(
    r"<(?P<name>" + "|".join(sorted(_CLINE_TOOL_NAMES)) + r")\b(?P<attrs>[^>]*)>"
)
_CLINE_TRUNCATED_TOOL = re.compile(_CLINE_TOOL_START.pattern + r".*", re.DOTALL)
_CLINE_INTERRUPTED = re.compile(r"\[Response interrupted by [^\]]*\]\s*\Z")
_CLINE_UNEXECUTED_NOTICE = re.compile(
    r"\A\s*(?:Tool \[(?P<name>[A-Za-z_][\w-]*)\] was not executed because a tool "
    r"has already been used in this message\."
    r"(?: Only one tool may be used per message\. You must assess the first tool's "
    r"result before proceeding to use the next tool\.)?"
    r"|Skipping tool \[(?P<skipped_name>[A-Za-z_][\w-]*)(?: for '[^\n]*')?\] "
    r"due to user rejecting a previous tool\.)\s*\Z"
)
_CLINE_TOOL_OUTPUT = re.compile(
    r"^\s*<(?P<name>files|file|tool_result|tool_output|command_output)\b"
    r"(?P<attrs>[^>]*)>.*?</(?P=name)>\s*$",
    re.DOTALL,
)
_CLINE_NONTOOLS = {
    "task",
    "environment_details",
    "files",
    "file",
    "result",
    "tool_result",
    "thinking",
}
# Text-protocol Cline returns a tool's outcome as the next user message:
# "[read_file for 'path'] Result:" followed by the output (possibly split over
# several text blocks), with any user reply wrapped in <feedback>.
_CLINE_RESULT_HEADER = re.compile(
    r"\A\[(?P<name>[A-Za-z_][\w-]*)(?: for .*?)?\] Result:[ \t]*\n?", re.DOTALL
)
# Only the client's own wrapper, which opens the result, introduces user
# feedback; the same words or a <feedback> tag inside returned data are data.
_CLINE_FEEDBACK = re.compile(
    r"\A\s*(?:The user denied this operation and provided the following feedback:"
    r"|The user has provided feedback on the results\.[^\n]*)\s*"
    r"<feedback>\s*(?P<body>.*?)\s*</feedback>",
    re.DOTALL,
)
_CLINE_RESULT_ERRORS = ("The tool execution failed", "The user denied this operation")


class BlockedTraceError(ValueError):
    """A selected trace cannot be replayed because its original source is absent."""

    status = "blocked"

    def __init__(self, trace_id: str, reason: str):
        self.trace_id = trace_id
        self.reason = reason.strip() or "original source unavailable"
        super().__init__(
            f"GitHub trace {trace_id!r} source unavailable (blocked): {self.reason}"
        )


def _value(row: Any, name: str, default: Any = None) -> Any:
    if isinstance(row, Mapping):
        return row.get(name, default)
    return getattr(row, name, default)


def _text(value: Any) -> str | None:
    if value is None:
        return None
    result = str(value)
    return result if result else None


def _json_text(value: Any) -> str | None:
    if value is None:
        return None
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _decode_arguments(value: Any) -> tuple[str | None, Any, str]:
    raw = _json_text(value)
    if raw is None:
        return None, None, "missing"
    try:
        return raw, json.loads(raw), "valid"
    except (json.JSONDecodeError, TypeError):
        return raw, None, "invalid_json"


def _content_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        pieces: list[str] = []
        for part in value:
            if isinstance(part, Mapping) and isinstance(part.get("text"), str):
                pieces.append(part["text"])
            else:
                pieces.append(json.dumps(part, ensure_ascii=False))
        return "".join(pieces)
    return json.dumps(value, ensure_ascii=False)


_SUCCESS_RESULT_STATUSES = {
    "complete",
    "completed",
    "done",
    "exited",
    "finished",
    "ok",
    "success",
    "succeeded",
}
_ERROR_RESULT_STATUSES = {"error", "failed", "failure", "fault"}


def _result_status(
    value: Any,
    *,
    default: str = "unknown",
    codex: bool = False,
) -> str:
    """Normalize protocol result state without guessing missing state."""

    if isinstance(value, bool):
        return "error" if value else "success"
    if value is None:
        return default
    text = str(value).strip().casefold().replace("-", "_")
    if text in _ERROR_RESULT_STATUSES:
        return "error"
    if text in _SUCCESS_RESULT_STATUSES:
        return "success"
    if codex and text in {"process_failed", "command_failed"}:
        return "error"
    return default


def _exit_code_status(value: Any) -> str:
    if value is None:
        return "unknown"
    try:
        return "success" if int(value) == 0 else "error"
    except (TypeError, ValueError):
        return "unknown"


def _native_status_hint(payload: Mapping[str, Any]) -> Any:
    value = payload.get("is_error", payload.get("status"))
    if "exit_code" in payload:
        exit_status = _exit_code_status(payload.get("exit_code"))
        if exit_status == "error":
            return exit_status
        if value is None and exit_status != "unknown":
            return exit_status
    return value


def _native_result_content(payload: Mapping[str, Any]) -> Any:
    for field in ("output", "stdout", "stderr"):
        if field in payload and payload.get(field) is not None:
            return payload.get(field)
    return None


_CODEX_OUTPUT_HEADER = re.compile(r"\nOutput:\n")
# The wrapper's exit status can be 0 although the command itself reported a
# failure at the very start of its own output.  Only the first output line is
# used, and only a failure marker (never a bare number) turns the call failed.
_CODEX_OUTPUT_FAILURE = re.compile(
    r"^(?:error|fatal):\s|^Traceback \(most recent call last\):|^bwrap: [^\n]*Failed\b"
)


def _codex_output_failed(content: str) -> bool:
    """The command's own output opens with a failure marker."""
    parts = _CODEX_OUTPUT_HEADER.split(content, maxsplit=1)
    output = parts[1] if len(parts) == 2 else content
    first_line = output.lstrip("\r\n").split("\n", 1)[0].strip()
    return bool(_CODEX_OUTPUT_FAILURE.match(first_line))


def _codex_envelope_status(content: Any) -> str:
    """The ``exit_code`` a JSON result envelope declares, at its top level or
    inside ``metadata`` — code-mode ``exec`` scripts serialize the nested
    call's result this way, so it decodes like a native one."""
    parsed = content
    if isinstance(parsed, str):
        try:
            parsed = json.loads(parsed)
        except (ValueError, TypeError):
            return "unknown"
    if not isinstance(parsed, Mapping):
        return "unknown"
    metadata = parsed.get("metadata")
    if isinstance(metadata, Mapping):
        status = _exit_code_status(metadata.get("exit_code"))
        if status != "unknown":
            return status
    return _exit_code_status(parsed.get("exit_code"))


# Only these tools' results are executor receipts, where a fixed-position
# ``Exit code:``/``Process exited with code`` line reports the command's exit.
# ``exec`` is excluded: a code-mode script's own exit line is its JavaScript
# runtime's, not the nested calls' outcome.
_CODEX_RECEIPT_TOOLS = frozenset({
    "exec_command", "shell", "shell_command", "local_shell_call",
    "write_stdin", "apply_patch", "wait",
})


def _codex_result_status(payload: Mapping[str, Any], tool_name: str, content: Any) -> str:
    name = tool_name.rsplit(".", 1)[-1]
    if name == "exec":
        return _codex_envelope_status(content)
    status = _result_status(_native_status_hint(payload), codex=True)
    if status != "unknown":
        return status
    status = _codex_envelope_status(content)
    if status != "unknown":
        return status
    if not isinstance(content, str):
        return "unknown"
    if name in _CODEX_RECEIPT_TOOLS:
        match = re.search(r"(?m)^\s*(?:Process exited with code|Exit code:)\s*(-?\d+)\s*$", content)
        if match:
            exit_status = _exit_code_status(match.group(1))
            if exit_status == "success" and _codex_output_failed(content):
                return "error"
            return exit_status
    if name == "apply_patch" and content.startswith(
        "apply_patch verification failed: Failed to find expected lines"
    ):
        return "error"
    return "unknown"


def _event_origin(role: str, *, sidechain: bool = False) -> str:
    if sidechain:
        return "client"
    if role == "user":
        return "human"
    if role in {"assistant", "agent"}:
        return "agent"
    if role in {"system", "developer", "client"}:
        return "client"
    return "unknown"


def _source(path: Path, **location: Any) -> dict[str, Any]:
    return {"path": str(path), **location}


def _normalize_dialect(value: Any) -> str | None:
    normalized = str(value or "").strip().casefold()
    return _DIALECTS.get(normalized)


def _selected_value(value: Any, trace_id: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized == "true":
            return True
        if normalized == "false":
            return False
    if value is None:
        return False
    raise ValueError(f"GitHub trace {trace_id!r} has invalid selected value {value!r}")


def _raw_path(raw_root: str | Path, raw_ref: str) -> Path:
    path = Path(raw_ref)
    return path if path.is_absolute() else Path(raw_root) / path


def _profile_call_parts(row: PendingCall | Mapping[str, Any]) -> tuple[Any, ...]:
    trace_id = _text(_value(row, "trace_id")) or ""
    call_id = _text(_value(row, "call_id")) or ""
    try:
        message_index = int(_value(row, "message_index"))
        call_index = int(_value(row, "call_index"))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"profile call {call_id!r} has invalid source coordinates"
        ) from exc
    if not trace_id or not call_id or message_index < 0 or call_index < 0:
        raise ValueError(
            "profile calls require an ID and non-negative source coordinates"
        )
    return (
        trace_id,
        call_id,
        message_index,
        call_index,
        _text(_value(row, "original_call_id")),
    )


def _pair_calls(
    trace_id: str,
    raw_calls: Sequence[Mapping[str, Any]],
    profile_calls: Sequence[PendingCall | Mapping[str, Any]],
    path: Path,
) -> tuple[PendingCall, ...]:
    expected = [_profile_call_parts(row) for row in profile_calls]
    expected = [row for row in expected if row[0] == trace_id]
    by_location: dict[tuple[int, int], tuple[Any, ...]] = {}
    for identity in expected:
        location = (identity[2], identity[3])
        if location in by_location:
            raise ValueError(
                f"profile trace {trace_id!r} has duplicate call location {location}"
            )
        by_location[location] = identity

    seen_locations: set[tuple[int, int]] = set()
    result: list[PendingCall] = []
    for raw in sorted(
        raw_calls, key=lambda item: (item["message_index"], item["call_index"])
    ):
        message_index, call_index = raw["message_index"], raw["call_index"]
        location = (message_index, call_index)
        if location in seen_locations:
            raise ValueError(
                f"raw trace {trace_id!r} has duplicate call location {location}"
            )
        seen_locations.add(location)
        original_id = _text(raw.get("original_call_id"))
        identity = by_location.get(location)
        if identity is None:
            # Only a Codex search call (a native call type the frozen profile
            # predates) may sit beyond the index; it keeps the fixed id scheme
            # at its location. Any other unindexed call is still an error.
            if not raw.get("native_search_call"):
                raise ValueError(
                    f"raw trace {trace_id!r} has an unindexed call at {location}"
                )
            call_id = f"{trace_id}-m{message_index:04d}c{call_index:02d}"
        else:
            if original_id != identity[4]:
                raise ValueError(
                    f"raw trace {trace_id!r} call at {location} original_call_id differs "
                    "from the frozen profile"
                )
            call_id = identity[1]
        arguments_raw, arguments, argument_status = _decode_arguments(
            raw.get("arguments")
        )
        result.append(
            PendingCall(
                trace_id=trace_id,
                call_id=call_id,
                original_call_id=original_id,
                message_index=message_index,
                call_index=call_index,
                tool_name_raw=_text(raw.get("tool_name")),
                arguments_raw=arguments_raw,
                arguments=arguments,
                argument_status=argument_status,
                source_ref=_source(path, **raw.get("source_location", {})),
                batch_id=_text(raw.get("batch_id")),
                request_complete=raw.get("request_complete"),
            )
        )

    missing = sorted(set(by_location) - seen_locations)
    if missing:
        raise ValueError(
            f"raw trace {trace_id!r} is missing indexed calls at {missing}"
        )
    return tuple(result)


def _finalize(
    *,
    trace_row: Any,
    path: Path,
    raw_sha256: str,
    raw_calls: Sequence[Mapping[str, Any]],
    event_specs: Sequence[Mapping[str, Any]],
    profile_calls: Sequence[PendingCall | Mapping[str, Any]],
    dialect: str,
    tau_status: str,
) -> TraceBundle:
    trace_id = str(_value(trace_row, "trace_id") or "").strip()
    calls = _pair_calls(trace_id, raw_calls, profile_calls, path)
    call_by_location = {(call.message_index, call.call_index): call for call in calls}
    ids_by_original: dict[str, list[str]] = defaultdict(list)
    raw_id_counts = Counter(_text(raw.get("original_call_id")) for raw in raw_calls)
    for call in calls:
        if call.original_call_id:
            ids_by_original[call.original_call_id].append(call.call_id)

    events: list[ReplayEvent] = []
    # Event ids stay positional. Native search call records sit mid-trace, so
    # their events are numbered after everything the trace already had;
    # otherwise every later event would be renumbered. Specs the reader marked
    # number_after_existing (new or relocated Cline user events) join that
    # trailing group the same way.
    ordered_specs = append_background_ends(raw_calls, event_specs)
    ordered_specs.sort(
        key=lambda spec: (
            bool(spec.get("status_only_result")),
            bool(spec.get("number_after_existing")
                 or (spec.get("source_ref") or {}).get("native_search_call")),
            tuple(spec["order_key"]),
        )
    )
    for ordinal, spec in enumerate(ordered_specs):
        kind = spec["kind"]
        location = spec.get("call_location")
        call = call_by_location.get(location) if location is not None else None
        original_id = _text(spec.get("original_call_id"))
        result_call_id = None
        if (
            kind in {"tool_result", "background_end"}
            and original_id
            and raw_id_counts.get(original_id) == 1
            and len(ids_by_original.get(original_id, ())) == 1
        ):
            result_call_id = ids_by_original[original_id][0]
        events.append(
            ReplayEvent(
                event_id=f"{trace_id}-e{ordinal:06d}",
                trace_id=trace_id,
                order_key=tuple(spec["order_key"]),
                kind=kind,
                role=spec.get("role"),
                origin=spec.get("origin"),
                content=spec.get("content"),
                visible_text=spec.get("visible_text"),
                call_id=call.call_id if call is not None else result_call_id,
                original_call_id=original_id,
                tool_name_raw=call.tool_name_raw
                if call is not None
                else _text(spec.get("tool_name")),
                arguments_raw=call.arguments_raw if call is not None else None,
                arguments=call.arguments if call is not None else None,
                argument_status=call.argument_status if call is not None else None,
                status=spec.get("status"),
                result_status=spec.get("result_status"),
                source_ref=spec["source_ref"],
                batch_id=call.batch_id if call is not None else None,
                timestamp=_text(spec.get("timestamp")),
                cwd=_text(spec.get("cwd")),
            )
        )

    # Batch identity is based on all calls at the same source message, but only
    # where the source protocol represents one native assistant tool-call
    # response. SpecStory and Cline can record several sequential calls in one
    # turn and must keep each intervening event visible.
    protocol = _normalize_dialect(dialect)
    if protocol in {"claude", "codex", "pi"}:
        calls = tuple(
            PendingCall(
                **{
                    **call.__dict__,
                    "batch_id": call.batch_id
                    or f"{trace_id}-m{call.message_index:04d}",
                }
            )
            for call in calls
        )
        batch_by_id = {call.call_id: call.batch_id for call in calls}
        events = [
            ReplayEvent(
                **{**event.__dict__, "batch_id": batch_by_id.get(event.call_id)}
            )
            if event.kind == "tool_call"
            else event
            for event in events
        ]

    events.sort(key=lambda event: event.order_key)
    events = complete_missing_results(events)
    # A client-side history deletion keeps its own partial input gap, in event
    # order right behind the dialect's own note.
    deleted_history_gaps = [
        {
            "status": "partial",
            "reason": "client_deleted_history",
            "deleted_api_requests": event.source_ref.get("deleted_api_requests"),
            "source_ref": event.source_ref,
        }
        for event in events
        if event.kind == "context_reset"
        and (event.source_ref or {}).get("history_deleted")
    ]
    row_source = str(_value(trace_row, "source", "github") or "github")
    raw_ref = str(_value(trace_row, "raw_ref", "") or path)
    bundle = TraceBundle(
        trace_id=trace_id,
        task_id=str(_value(trace_row, "task_id", "") or ""),
        source=row_source,
        channel=str(_value(trace_row, "channel", "") or ""),
        dialect=dialect,
        raw_ref=raw_ref,
        raw_sha256=raw_sha256,
        source_raw_ref=str(
            _value(trace_row, "source_raw_ref", _value(trace_row, "source_ref", ""))
            or ""
        ),
        source_raw_sha256=str(
            _value(trace_row, "source_raw_sha256", _value(trace_row, "source_sha256", ""))
            or ""
        ),
        raw_status="verified" if _value(trace_row, "raw_sha256") else "unverified",
        selected=_selected_value(_value(trace_row, "selected", False), trace_id),
        tau_status=tau_status,
        cwd=_text(_value(trace_row, "cwd")),
        path_platform=_text(_value(trace_row, "path_platform")),
        tool_schema=_value(trace_row, "tool_schema"),
        calls=calls,
        events=tuple(events),
        input_gaps=(
            *(
                (
                    {
                        "status": "partial",
                        "reason": (
                            "cached_tau_omits_original_block_and_lifecycle_details"
                            if protocol in {"claude", "codex", "specstory"}
                            else "cached_source_omits_client_lifecycle_details"
                        ),
                    },
                )
                if tau_status == "partial"
                else ()
            ),
            *deleted_history_gaps,
        ),
    )
    # _pair_calls has already matched every indexed call against the profile
    # (identity, order, none missing); calls beyond the frozen index keep the
    # structural checks here without failing the exact-set comparison.
    validate_call_index(bundle, calls)
    return bundle


def _message_spec(
    trace_id: str,
    path: Path,
    record_index: int,
    block_index: int,
    role: str,
    content: Any,
    *,
    sidechain: bool = False,
) -> dict[str, Any]:
    return {
        "kind": "message",
        "order_key": (record_index, block_index, 0),
        "role": role,
        "origin": _event_origin(role, sidechain=sidechain),
        "content": _content_text(content),
        "source_ref": _source(path, record_index=record_index, block_index=block_index),
    }


def _tool_result_spec(
    path: Path,
    record_index: int,
    block_index: int,
    original_id: Any,
    content: Any,
    is_error: Any,
    *,
    codex: bool = False,
    default_status: str = "unknown",
) -> dict[str, Any]:
    status = _result_status(
        is_error,
        default=default_status if content is not None else "unknown",
        codex=codex,
    )
    text = _content_text(content)
    return {
        "kind": "tool_result",
        "order_key": (record_index, block_index, 2),
        "original_call_id": _text(original_id),
        "content": text,
        "status": status,
        "result_status": ("missing" if content is None else
                          "truncated" if _TRUNCATION.search(text or "") else "complete"),
        "source_ref": _source(path, record_index=record_index, block_index=block_index),
    }


def _structured_result_fields(spec: dict[str, Any], payload: Any) -> None:
    """Keep the client's structured file content behind the p-gaps switch.

    ``originalFile`` is the file before a successful Edit; ``file.content`` is a
    whole Read result.  The rendered transcript may omit or number lines, so the
    structured values are the exact source for known content (G5).
    """
    if not isinstance(payload, Mapping):
        return
    source_ref = spec["source_ref"]
    for field in ("interrupted", "is_error"):
        if isinstance(payload.get(field), bool):
            source_ref[field] = payload[field]
    if payload.get("interrupted") is True or payload.get("is_error") is True:
        spec["status"] = "error"
    elif payload.get("is_error") is False and spec.get("status") == "unknown":
        spec["status"] = "success"
    if not settings.enabled("RQ1_P_C2_ORIGINAL_FILE"):
        return
    original = payload.get("originalFile")
    if isinstance(original, str):
        source_ref["original_file"] = original
    file = payload.get("file")
    if not isinstance(file, Mapping):
        return
    content = file.get("content")
    total = file.get("totalLines")
    lines = file.get("numLines")
    start = file.get("startLine")
    if (isinstance(content, str) and isinstance(total, int) and isinstance(lines, int)
            and start in (None, 1) and lines == total):
        source_ref["file_content"] = content


def _raw_claude(
    records: Sequence[Mapping[str, Any]], path: Path, trace_id: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw_calls: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    first_record: dict[str, int] = {}
    # One model response may be written as several records sharing message.id.
    # A record that re-states a text block already emitted for that same message
    # is the export recording the message twice, not the Agent answering twice.
    assistant_texts: dict[str, set[str]] = {}
    queued: list[tuple[int, Any]] = []
    for record_index, record in enumerate(records):
        top_type = record.get("type")
        sidechain = record.get("isSidechain") is True
        if top_type == "queue-operation":
            if sidechain:
                continue
            operation = record.get("operation")
            if operation == "enqueue":
                queued.append((record_index, record.get("content")))
            elif operation == "dequeue" and queued:
                queued.pop(0)
            elif operation == "popAll":
                queued.clear()
            elif operation == "remove" and queued:
                plain_at = next((index for index, (_, content) in enumerate(queued)
                                 if isinstance(content, str) and content.lstrip()
                                 and not content.lstrip().startswith(("<", "{", "/"))), None)
                enqueue_index, content = queued.pop(plain_at if plain_at is not None else 0)
                if plain_at is not None:
                    spec = _message_spec(trace_id, path, record_index, 0, "user", content)
                    spec["source_ref"]["enqueue_record_index"] = enqueue_index
                    events.append(spec)
            for notice_index, notice in enumerate(notification_ends(record)):
                events.append({"kind": "background_end", "order_key": (record_index, notice_index, 3),
                               "original_call_id": notice["original_call_id"], "status": notice["status"],
                               "source_ref": {**_source(path, record_index=record_index),
                                              **{key: value for key, value in notice.items() if key.startswith("notification_")}}})
            continue
        if top_type == "progress":
            data = record.get("data") if isinstance(record.get("data"), Mapping) else {}
            if str(data.get("type") or "") == "hook_progress":
                events.append({
                    "kind": "hook",
                    "order_key": (record_index, 0, 0),
                    "source_ref": {
                        **_source(path, record_index=record_index),
                        "phase": _text(data.get("hookEvent")) or "progress",
                        "hook_id": (_text(data.get("hookId")) or _text(record.get("uuid"))
                                    or _text(record.get("parentUuid"))),
                        "hook_type": _text(data.get("hookName")) or _text(data.get("hookEvent")),
                        "parent_call_id": _text(data.get("parentToolUseID"))
                                           or _text(record.get("parentToolUseID")),
                        "success": data.get("success"),
                    },
                    **({"timestamp": record.get("timestamp")}
                       if isinstance(record.get("timestamp"), str) else {}),
                })
            continue
        if top_type == "system" and str(record.get("subtype") or "") == "stop_hook_summary":
            events.append({
                "kind": "hook",
                "order_key": (record_index, 0, 0),
                "source_ref": {
                    **_source(path, record_index=record_index),
                    "phase": "stop_summary",
                    "hook_id": _text(record.get("uuid")) or f"stop-hook-{record_index}",
                    "hook_type": "Stop",
                    "success": not bool(record.get("hookErrors")),
                    "hook_count": record.get("hookCount"),
                },
                **({"timestamp": record.get("timestamp")}
                   if isinstance(record.get("timestamp"), str) else {}),
            })
            continue
        if top_type == "system" and str(record.get("subtype") or "") in {
                "api_error", "error", "overloaded"}:
            events.append({
                "kind": "error",
                "order_key": (record_index, 0, 0),
                "source_ref": {
                    **_source(path, record_index=record_index),
                    "error_kind": str(record.get("subtype") or "api_error"),
                    "error_code": _text(record.get("error") or record.get("code")),
                },
                **({"timestamp": record.get("timestamp")}
                   if isinstance(record.get("timestamp"), str) else {}),
            })
            continue
        if top_type == "system" and record.get("subtype") == "microcompact_boundary":
            metadata = record.get("microcompactMetadata")
            compacted = metadata.get("compactedToolIds") if isinstance(metadata, Mapping) else None
            if compacted is None:
                compacted = record.get("compactedToolIds")
            if isinstance(compacted, list) and compacted:
                events.append({
                    "kind": "context_trim",
                    "order_key": (record_index, 0, 0),
                    "content": _content_text(record.get("content")),
                    "source_ref": {**_source(path, record_index=record_index),
                                   "compacted_tool_ids": [str(tool_id) for tool_id in compacted]},
                })
            continue
        if top_type in {"system", "developer"} and str(
            record.get("subtype") or ""
        ).casefold() in {
            "compact_boundary",
            "compact_summary",
            "compaction",
        }:
            events.append(
                {
                    "kind": "context_reset",
                    "order_key": (record_index, 0, 0),
                    "content": _content_text(record.get("content")),
                    "source_ref": _source(path, record_index=record_index),
                }
            )
            continue
        if top_type not in {"user", "assistant", "system", "developer"} or sidechain:
            continue
        message = record.get("message") or {}
        role = str(message.get("role") or top_type)
        message_key = str(message.get("id") or record.get("uuid") or f"record-{record_index}")
        batch_id = f"{trace_id}-claude-response-{message_key}"
        content = message.get("content")
        blocks = content if isinstance(content, list) else [content]
        call_index = 0
        record_event_start = len(events)
        for block_index, block in enumerate(blocks):
            if isinstance(block, Mapping) and block.get("type") == "tool_use":
                raw_calls.append(
                    {
                        "message_index": record_index,
                        "call_index": call_index,
                        "original_call_id": block.get("id"),
                        "tool_name": block.get("name"),
                        "arguments": block.get("input"),
                        "batch_id": batch_id,
                        "source_location": {
                            "record_index": record_index,
                            "block_index": block_index,
                        },
                    }
                )
                events.append(
                    {
                        "kind": "tool_call",
                        "order_key": (record_index, block_index, 1),
                        "call_location": (record_index, call_index),
                        "batch_id": batch_id,
                        "original_call_id": _text(block.get("id")),
                        # The record's own cwd is the working directory when
                        # the request was made; it carries no result (A6).
                        "cwd": record.get("cwd") if isinstance(record.get("cwd"), str) else None,
                        "source_ref": _source(
                            path, record_index=record_index, block_index=block_index
                        ),
                    }
                )
                call_index += 1
            elif isinstance(block, Mapping) and block.get("type") == "tool_result":
                spec = _tool_result_spec(
                    path,
                    record_index,
                    block_index,
                    block.get("tool_use_id"),
                    block.get("content"),
                    block.get("is_error"),
                    default_status="success",
                )
                _structured_result_fields(spec, record.get("toolUseResult"))
                events.append(spec)
            elif isinstance(block, Mapping) and block.get("type") == "text":
                text = block.get("text")
                if role in {"assistant", "agent"} and isinstance(text, str) and text.strip():
                    emitted = assistant_texts.setdefault(message_key, set())
                    if text in emitted:
                        continue  # the same message recorded twice
                    emitted.add(text)
                events.append(
                    _message_spec(
                        trace_id,
                        path,
                        record_index,
                        block_index,
                        role,
                        text,
                    )
                )
            elif isinstance(block, str):
                if role in {"assistant", "agent"} and block.strip():
                    emitted = assistant_texts.setdefault(message_key, set())
                    if block in emitted:
                        continue
                    emitted.add(block)
                events.append(
                    _message_spec(
                        trace_id, path, record_index, block_index, role, block
                    )
                )
        if role == "user":
            for event in events[record_event_start:]:
                if event["kind"] == "message" and event.get("role") == "user":
                    source_ref = event["source_ref"]
                    meta = record.get("isMeta")
                    if isinstance(meta, bool):
                        source_ref["is_meta"] = meta
                    source_id = _text(record.get("sourceToolUseID"))
                    if source_id:
                        source_ref["source_tool_use_id"] = source_id
                    text = event.get("content") or ""
                    action = _user_action_kind(text)
                    if meta is False:
                        continue
                    if meta is True and action is not None:
                        source_ref.update(message_class="user_action_report", user_action_kind=action)
                        continue
                    if meta is None and not source_id and action in {"ide_open_file", "ide_selection"}:
                        context = re.match(r"\s*<ide_(opened_file|selection)>.*?</ide_\1>\s*", text, re.DOTALL)
                        if context is not None and text[context.end():].strip():
                            source_ref["client_context"] = context.group()
                            event["content"] = text[context.end():]
                            continue
                    if action == "slash_command" or text.lstrip().startswith("<bash-input>"):
                        continue
                    if action is not None:
                        event["origin"] = "client"
                        source_ref.update(message_class="user_action_report", user_action_kind=action,
                                          operator="human" if action == "interrupt" else "client")
                    elif meta is True or source_id or _user_message_class(text, source_ref) == "client_template":
                        event["origin"] = "client"
                        source_ref["origin_basis"] = ("is_meta" if meta is True else
                                                      "source_tool_use_id" if source_id else "text_prefix")
                        if text.lstrip().startswith("This session is being continued from a previous conversation"):
                            event["kind"] = "context_reset"
        if role in {"assistant", "agent"}:
            # Claude writes one content block per record; records of one model
            # response share message.id, which is the model-call identity.
            message_key = str(
                message.get("id") or record.get("uuid") or f"record-{record_index}"
            )
            for event in events[record_event_start:]:
                event["source_ref"]["message_key"] = message_key
            first_record.setdefault(message_key, record_index)
    _add_silent_model_messages(events, path, trace_id, first_record)
    mark_visible_text(events, "claude")
    for event in events:
        record_index = event["source_ref"].get("record_index")
        if (event["kind"] == "message" and event.get("role") == "assistant"
                and record_index is not None
                and (records[record_index].get("message") or {}).get("model") == "<synthetic>"):
            event["visible_text"] = None
            event["source_ref"]["synthetic_model"] = True
    return raw_calls, events


def _pi_text(value: Any) -> str | None:
    """Join the text blocks of one pi message; images contribute no text.

    A message carrying only image blocks is still present, so it returns an
    empty string rather than ``None`` (``None`` means the record itself is
    absent).
    """

    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        pieces: list[str] = []
        for part in value:
            if isinstance(part, Mapping):
                text = part.get("text")
                if isinstance(text, str):
                    pieces.append(text)
            elif isinstance(part, str):
                pieces.append(part)
        return "".join(pieces) if pieces else ""
    return json.dumps(value, ensure_ascii=False)


def _pi_timestamp(record: Mapping[str, Any], message: Mapping[str, Any]) -> str | None:
    for value in (message.get("timestamp"), record.get("timestamp")):
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            seconds = value / 1000 if abs(value) > 10_000_000_000 else value
            try:
                return datetime.fromtimestamp(seconds, tz=timezone.utc).isoformat()
            except (OverflowError, OSError, ValueError):
                return None
        if isinstance(value, str) and value:
            return value
    return None


def _pi_active_ids(records: Sequence[Mapping[str, Any]]) -> set[str] | None:
    """The ancestor chain of the last record: pi sessions are append-only trees.

    A retry or compaction can leave an abandoned branch in the same file. Only
    the chain ending at the last record is the conversation that continued.
    """

    by_id = {
        str(record.get("id")): record
        for record in records
        if isinstance(record.get("id"), str) and record.get("id")
    }
    if not by_id or not records:
        return None
    last_id = records[-1].get("id")
    if not isinstance(last_id, str) or last_id not in by_id:
        return None
    active: set[str] = set()
    current: Any = last_id
    while isinstance(current, str) and current in by_id and current not in active:
        active.add(current)
        current = by_id[current].get("parentId")
    return active or None


def _pi_session_cwd(records: Sequence[Mapping[str, Any]]) -> str | None:
    """The file-level session header's cwd, outside any branch's parent chain."""

    for record in records:
        if record.get("type") != "session":
            continue
        if isinstance(record.get("cwd"), str) and record["cwd"]:
            return record["cwd"]
    return None


# Transport truncation notices written by pi tools; the structured
# ``details.truncated``/``details.truncation.truncated`` flags are preferred but
# older results only carry these prompts. A continuation notice for a page the
# request explicitly bounded is normal pagination, not a transport truncation.
_PI_TRANSPORT_TRUNCATION = re.compile(
    r"\[\.\.\.TRUNCATED"
    r"|\d+(?:\.\d+)?\s*KB limit"
    r"|\[Showing last \d+ of \d+ lines",
    re.IGNORECASE,
)
_PI_LIMIT_TRUNCATION = re.compile(
    r"\[[^\]\n]{0,120}(?:matches|lines) limit reached[^\]\n]*\]",
    re.IGNORECASE,
)
_PI_PAGE_CONTINUATION = re.compile(
    r"\[(?:Showing lines \d+-\d+ of \d+|\d+ more lines in file)\b[^\]\n]*\]",
    re.IGNORECASE,
)


def _pi_text_truncated(text: str | None, arguments: Any) -> bool:
    """A pi notice is truncation unless the request itself bounded the page."""

    if not text:
        return False
    if _PI_TRANSPORT_TRUNCATION.search(text):
        return True
    parameters = arguments if isinstance(arguments, Mapping) else {}
    bounded = parameters.get("limit") is not None or parameters.get("offset") is not None
    if bounded:
        return False
    return bool(_PI_LIMIT_TRUNCATION.search(text) or _PI_PAGE_CONTINUATION.search(text))


def _pi_truncation(message: Mapping[str, Any]) -> tuple[bool, dict[str, Any] | None]:
    """Read pi's structured truncation flags; ``details`` may be a list."""

    details = message.get("details")
    if not isinstance(details, Mapping):
        return False, None
    truncation = details.get("truncation")
    if isinstance(truncation, Mapping):
        metadata = {
            key: value for key, value in truncation.items() if key != "content"
        }
        if truncation.get("truncated") is True:
            return True, metadata
    if details.get("truncated") is True:
        return True, None
    return False, None


def _pi_has_non_text(value: Any) -> bool:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return False
    return any(
        isinstance(part, Mapping) and part.get("type") not in {None, "text"}
        for part in value
    )


def _pi_context_spec(
    trace_id: str,
    path: Path,
    record_index: int,
    content: Any,
    record_type: str,
    **extra: Any,
) -> dict[str, Any]:
    """A client-injected, model-visible message, never a human turn (E inputs)."""

    spec = _message_spec(trace_id, path, record_index, 0, "user", content)
    spec["origin"] = "client"
    spec["source_ref"]["record_type"] = record_type
    spec["source_ref"].update(
        {key: value for key, value in extra.items() if value is not None}
    )
    return spec


def _pi_tool_call_ids(
    records: Sequence[Mapping[str, Any]], indices: Sequence[int]
) -> list[str]:
    """Original tool-call ids in the records a compaction removes."""

    result: list[str] = []
    for index in indices:
        record = records[index]
        if record.get("type") != "message":
            continue
        message = record.get("message")
        if not isinstance(message, Mapping):
            continue
        if str(message.get("role") or "") not in {"assistant", "agent"}:
            continue
        content = message.get("content")
        blocks = content if isinstance(content, list) else [content]
        for block in blocks:
            if isinstance(block, Mapping) and block.get("type") == "toolCall":
                call_id = _text(block.get("id"))
                if call_id:
                    result.append(call_id)
    return result


def _raw_pi(
    records: Sequence[Mapping[str, Any]], path: Path, trace_id: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Decode a pi/OpenClaw session JSONL file into calls and event specs.

    Pi stores a linked tree (``id``/``parentId``) of session, model-change,
    message and compaction records. Messages carry ``user``, ``assistant`` and
    ``toolResult`` roles; assistant tool calls are ``toolCall`` content blocks
    and their results are separate ``toolResult`` messages keyed by
    ``toolCallId``. ``isError`` is the result's failure flag. Only the active
    branch (the last record's ancestor chain) is replayed. The session header is
    file-level metadata and is not on that chain, so its cwd is read separately.
    """

    active = _pi_active_ids(records)
    by_id = {
        str(record.get("id")): index
        for index, record in enumerate(records)
        if isinstance(record.get("id"), str) and record.get("id")
    }
    active_indices = [
        index
        for index, record in enumerate(records)
        if active is None
        or not isinstance(record.get("id"), str)
        or not record["id"]
        or record["id"] in active
    ]
    active_position = {index: position for position, index in enumerate(active_indices)}
    call_arguments: dict[str, Any] = {}
    for record in records:
        if record.get("type") != "message":
            continue
        message = record.get("message")
        if not isinstance(message, Mapping):
            continue
        content = message.get("content")
        blocks = content if isinstance(content, list) else [content]
        for block in blocks:
            if isinstance(block, Mapping) and block.get("type") == "toolCall":
                call_id = _text(block.get("id"))
                if call_id:
                    call_arguments[call_id] = block.get("arguments")
    header_cwd = _pi_session_cwd(records)
    raw_calls: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    first_record: dict[str, int] = {}

    for record_index, record in enumerate(records):
        record_id = record.get("id")
        if (
            active is not None
            and isinstance(record_id, str)
            and record_id
            and record_id not in active
        ):
            continue
        top_type = str(record.get("type") or "")
        if top_type == "session":
            continue
        if top_type == "compaction":
            summary = _pi_text(record.get("summary"))
            kept_id = record.get("firstKeptEntryId")
            kept_index = (
                by_id.get(kept_id) if isinstance(kept_id, str) and kept_id else None
            )
            kept_position = (
                active_position.get(kept_index) if kept_index is not None else None
            )
            if kept_position is not None and kept_index <= record_index:
                events.append(
                    {
                        "kind": "context_trim",
                        "order_key": (record_index, 0, 0),
                        "content": summary,
                        "source_ref": {
                            **_source(path, record_index=record_index),
                            "compacted_tool_ids": _pi_tool_call_ids(
                                records, active_indices[:kept_position]
                            ),
                        },
                    }
                )
            else:
                # A missing or broken link cannot identify the retained tail;
                # fall back to dropping all earlier evidence.
                events.append(
                    {
                        "kind": "context_reset",
                        "order_key": (record_index, 0, 0),
                        "content": summary,
                        "source_ref": _source(path, record_index=record_index),
                    }
                )
            if summary is not None:
                spec = _pi_context_spec(trace_id, path, record_index, summary, "compaction")
                spec["timestamp"] = _pi_timestamp(record, {})
                events.append(spec)
            continue
        if top_type in {"custom_message", "branch_summary"}:
            content = _pi_text(record.get("content"))
            if top_type == "branch_summary":
                content = _pi_text(record.get("summary")) or content
            spec = _pi_context_spec(
                trace_id,
                path,
                record_index,
                content,
                top_type,
                custom_type=record.get("customType"),
                display=record.get("display"),
                from_id=record.get("fromId"),
            )
            spec["timestamp"] = _pi_timestamp(record, {})
            events.append(spec)
            continue
        if top_type != "message":
            # model_change, thinking_level_change, custom, session_info:
            # metadata, not visible conversation.
            continue
        message = record.get("message")
        if not isinstance(message, Mapping):
            continue
        role = str(message.get("role") or "unknown")
        timestamp = _pi_timestamp(record, message)

        if role == "toolResult":
            text = _pi_text(message.get("content"))
            structured, truncation = _pi_truncation(message)
            arguments = call_arguments.get(_text(message.get("toolCallId")))
            truncated = structured or _pi_text_truncated(text, arguments)
            non_text = _pi_has_non_text(message.get("content"))
            spec = _tool_result_spec(
                path,
                record_index,
                0,
                message.get("toolCallId"),
                text,
                message.get("isError"),
                default_status="unknown",
            )
            if (truncated or non_text) and text is not None:
                spec["result_status"] = "truncated"
            if truncated:
                spec["source_ref"]["truncated"] = True
            if truncation:
                spec["source_ref"]["truncation"] = truncation
            if non_text:
                spec["source_ref"]["non_text_content"] = True
            spec["timestamp"] = timestamp
            events.append(spec)
            continue

        if role == "user":
            spec = _message_spec(
                trace_id, path, record_index, 0, "user", _pi_text(message.get("content"))
            )
            spec["timestamp"] = timestamp
            events.append(spec)
            continue

        if role not in {"assistant", "agent"}:
            spec = _message_spec(
                trace_id, path, record_index, 0, role, _pi_text(message.get("content"))
            )
            spec["timestamp"] = timestamp
            events.append(spec)
            continue

        message_key = str(record_id or f"record-{record_index}")
        first_record.setdefault(message_key, record_index)
        batch_id = f"{trace_id}-pi-response-{message_key}"
        content = message.get("content")
        blocks = content if isinstance(content, list) else [content]
        call_index = 0
        for block_index, block in enumerate(blocks):
            if isinstance(block, Mapping) and block.get("type") == "toolCall":
                original_call_id = _text(block.get("id"))
                raw_calls.append(
                    {
                        "message_index": record_index,
                        "call_index": call_index,
                        "original_call_id": original_call_id,
                        "tool_name": block.get("name"),
                        "arguments": block.get("arguments"),
                        "batch_id": batch_id,
                        "source_location": {
                            "record_index": record_index,
                            "block_index": block_index,
                        },
                    }
                )
                events.append(
                    {
                        "kind": "tool_call",
                        "order_key": (record_index, block_index, 1),
                        "call_location": (record_index, call_index),
                        "batch_id": batch_id,
                        "original_call_id": original_call_id,
                        "cwd": header_cwd,
                        "timestamp": timestamp,
                        "source_ref": {
                            **_source(path, record_index=record_index, block_index=block_index),
                            "message_key": message_key,
                        },
                    }
                )
                call_index += 1
            elif isinstance(block, Mapping) and block.get("type") == "text":
                spec = _message_spec(
                    trace_id,
                    path,
                    record_index,
                    block_index,
                    role,
                    block.get("text"),
                )
                spec["timestamp"] = timestamp
                spec["source_ref"]["message_key"] = message_key
                events.append(spec)
            elif isinstance(block, str):
                spec = _message_spec(
                    trace_id, path, record_index, block_index, role, block
                )
                spec["timestamp"] = timestamp
                spec["source_ref"]["message_key"] = message_key
                events.append(spec)

    _add_silent_model_messages(events, path, trace_id, first_record)
    for event in events:
        if event.get("timestamp"):
            continue
        index = event.get("source_ref", {}).get("record_index")
        if isinstance(index, int) and 0 <= index < len(records):
            record = records[index]
            message = record.get("message")
            event["timestamp"] = _pi_timestamp(
                record, message if isinstance(message, Mapping) else {}
            )
    return raw_calls, mark_visible_text(events, "pi")


def _add_silent_model_messages(
    events: list[dict[str, Any]],
    path: Path,
    trace_id: str,
    first_record: Mapping[str, int],
) -> None:
    """Give a model call with only thinking/reasoning an empty message event.

    Such a response is still one model call; the empty text keeps it a unit
    without inventing content (as APB already does for empty messages).
    """

    seen = {
        event["source_ref"].get("message_key")
        for event in events
        if event["kind"] in {"message", "tool_call"}
    }
    added = False
    for message_key, record_index in first_record.items():
        if message_key in seen:
            continue
        spec = _message_spec(trace_id, path, record_index, 0, "assistant", "")
        spec["source_ref"]["message_key"] = message_key
        events.append(spec)
        added = True
    if added:
        events.sort(key=lambda event: tuple(event["order_key"]))


def _codex_text_parts(content: Any) -> list[tuple[int, str]]:
    if isinstance(content, str):
        return [(0, content)]
    if not isinstance(content, Sequence) or isinstance(content, (str, bytes)):
        return []
    return [
        (index, str(part.get("text") or ""))
        for index, part in enumerate(content)
        if isinstance(part, Mapping)
        and part.get("type") in {"input_text", "output_text", "text"}
    ]


def _raw_codex(
    records: Sequence[Mapping[str, Any]], path: Path, trace_id: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw_calls: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    user_pair_text: str | None = None
    user_pair_sources: set[str] = set()
    neutral_top_types = {"turn_context", "token_count", "heartbeat"}
    active_native_batch_id: str | None = None
    active_native_calls: list[tuple[dict[str, Any], dict[str, Any]]] = []
    tool_names_by_id: dict[str, str] = {}
    # A web_search_call response_item carries no call_id; the event_msg
    # web_search_end directly before it does. Held until the next response_item
    # consumes or clears it.
    pending_web_search_end: tuple[int, str | None, Any] | None = None
    # Search call events are held out of ``events`` until after the
    # silent-message pass: appending, not inserting, keeps every existing
    # positional event id, and a turn whose only key carrier was its
    # synthesized empty message keeps that message and its unit numbering.
    deferred_search_call_events: list[dict[str, Any]] = []

    def close_native_batch() -> None:
        nonlocal active_native_batch_id
        active_native_batch_id = None
        active_native_calls.clear()

    # One model response is the run of assistant-side response items between
    # two model inputs (user/developer messages, tool outputs, compaction).
    model_turn_key: str | None = None
    model_keys: dict[int, str] = {}

    # Latest working directory announced by a session or turn header (A6).
    header_cwd: str | None = None

    for record_index, record in enumerate(records):
        top_type = str(record.get("type") or "")
        payload = record.get("payload") or {}
        payload_type = str(payload.get("type") or "")
        payload_role = str(payload.get("role") or "")
        if top_type in {"session_meta", "turn_context"} and isinstance(payload.get("cwd"), str) \
                and payload["cwd"]:
            header_cwd = payload["cwd"]
        if top_type == "response_item" and (
            payload_type
            in {"function_call", "local_shell_call", "custom_tool_call", "reasoning"}
            or (payload_type == "message" and payload_role == "assistant")
        ):
            if model_turn_key is None:
                model_turn_key = f"response-{record_index}"
            model_keys[record_index] = model_turn_key
        elif top_type == "response_item" and payload_type in {"web_search_call", "tool_search_call"}:
            # Native search calls only join a turn already open: alone they open
            # no model unit and reset none, so existing unit numbering stays.
            if model_turn_key is not None:
                model_keys[record_index] = model_turn_key
        elif (
            top_type == "event_msg"
            and (
                payload_type == "user_message"
                or payload_type
                in {
                    "context_compacted",
                    "context_compaction",
                    "compaction",
                    "exec_command_end",
                    "command_end",
                    "process_end",
                    "process_finished",
                    "process_exit",
                }
            )
        ) or (
            top_type == "response_item"
            and (payload_type.endswith("_output") or payload_type == "message")
        ):
            model_turn_key = None
        if top_type == "event_msg" and payload_type == "user_message":
            close_native_batch()
            source_kind = "event_msg"
            text = str(payload.get("message") or "")
            if user_pair_text == text and "response_item" in user_pair_sources:
                user_pair_text = None
                user_pair_sources.clear()
            else:
                user_pair_text = text
                user_pair_sources = {source_kind}
                events.append(
                    _message_spec(trace_id, path, record_index, 0, "user", text)
                )
            continue

        if top_type == "event_msg" and payload_type in {
            "context_compacted",
            "context_compaction",
            "compaction",
        }:
            close_native_batch()
            events.append(
                {
                    "kind": "context_reset",
                    "order_key": (record_index, 0, 0),
                    "content": _content_text(payload.get("message")),
                    "source_ref": _source(path, record_index=record_index),
                }
            )
            user_pair_text = None
            user_pair_sources.clear()
            continue

        if top_type == "event_msg" and payload_type in {
            "exec_command_end",
            "command_end",
            "process_end",
            "process_finished",
            "process_exit",
        }:
            close_native_batch()
            user_pair_text = None
            user_pair_sources.clear()
            original_id = _text(payload.get("call_id") or record.get("call_id"))
            content = _native_result_content(payload)
            events.append(
                _tool_result_spec(
                    path,
                    record_index,
                    0,
                    original_id,
                    content,
                    _codex_result_status(payload, tool_names_by_id.get(original_id or "", ""), content),
                    codex=True,
                )
            )
            continue

        if top_type in neutral_top_types:
            continue
        if top_type == "event_msg" and payload_type == "web_search_end":
            pending_web_search_end = (
                record_index, _text(payload.get("call_id")), payload.get("action")
            )
        if top_type != "response_item":
            close_native_batch()
            user_pair_text = None
            user_pair_sources.clear()
            continue

        web_search_end = pending_web_search_end
        pending_web_search_end = None
        if payload_type == "message":
            close_native_batch()
            role = str(payload.get("role") or "unknown")
            parts = _codex_text_parts(payload.get("content"))
            if role == "user":
                text = "".join(part for _, part in parts)
                source_kind = "response_item"
                if user_pair_text == text and "event_msg" in user_pair_sources:
                    user_pair_text = None
                    user_pair_sources.clear()
                else:
                    events.append(
                        _message_spec(trace_id, path, record_index, 0, role, text)
                    )
                    user_pair_text = text
                    user_pair_sources = {source_kind}
            else:
                user_pair_text = None
                user_pair_sources.clear()
                for block_index, text in parts:
                    events.append(
                        _message_spec(
                            trace_id, path, record_index, block_index, role, text
                        )
                    )
            continue

        user_pair_text = None
        user_pair_sources.clear()
        if payload_type in {"function_call", "local_shell_call", "custom_tool_call",
                            "web_search_call", "tool_search_call"}:
            # A web_search_call has no call_id of its own; the event_msg
            # web_search_end directly before it (same action, no response_item
            # in between) carries the id its result side uses. Search calls have
            # no result record of their own, so their status is kept as recorded.
            matched_end = None
            if payload_type == "web_search_call" and web_search_end is not None \
                    and payload.get("action") == web_search_end[2]:
                matched_end = web_search_end
            original_call_id = payload.get("call_id") or payload.get("id")
            if matched_end is not None:
                original_call_id = matched_end[1]
            if active_native_batch_id is None:
                active_native_batch_id = f"{trace_id}-codex-response-{record_index}"
            call_index = 0
            arguments = payload.get("arguments")
            if arguments is None:
                arguments = payload.get("action", payload.get("input"))
            payload_name = payload.get("name") or payload_type
            namespace = payload.get("namespace")
            composite_name = payload_name
            if (isinstance(namespace, str) and namespace
                    and (namespace.casefold().startswith("mcp") or "__" in namespace)):
                composite_name = f"{namespace}.{payload_name}"
            raw_call = {
                "message_index": record_index,
                "call_index": call_index,
                "original_call_id": original_call_id,
                "tool_name": composite_name,
                "arguments": arguments,
                "batch_id": active_native_batch_id,
                "source_location": {"record_index": record_index, "block_index": 0},
            }
            if isinstance(namespace, str) and namespace:
                raw_call["namespace"] = namespace
                raw_call["short_tool_name"] = str(payload_name)
            if payload_type == "custom_tool_call":
                raw_call["input_kind"] = "freeform"
                raw_call["custom_tool_call"] = True
            call_event = {
                "kind": "tool_call",
                "order_key": (record_index, 0, 1),
                "call_location": (record_index, call_index),
                "original_call_id": _text(original_call_id),
                "batch_id": active_native_batch_id,
                "source_ref": _source(
                    path, record_index=record_index, block_index=0
                ),
            }
            call_event["cwd"] = header_cwd
            if payload_type in {"web_search_call", "tool_search_call"}:
                raw_call["native_search_call"] = True
                call_event["source_ref"]["native_search_call"] = True
                call_event["source_ref"]["native_status"] = payload.get("status")
                # With no turn open, the search call is a model turn of its own
                # at its record. Its key stays out of ``model_keys`` so no
                # silent message is synthesized and no event id moves.
                message_key = model_keys.get(record_index) or f"response-{record_index}"
                call_event["source_ref"]["message_key"] = message_key
                deferred_search_call_events.append(call_event)
                if payload_type == "web_search_call" and payload.get("status") is not None:
                    deferred_search_call_events.append({
                        "kind": "tool_result",
                        "status_only_result": True,
                        "order_key": (record_index, 0, 2),
                        "call_location": (record_index, call_index),
                        "original_call_id": _text(original_call_id),
                        "content": "",
                        "status": _result_status(payload["status"], default=str(payload["status"])),
                        "result_status": "missing",
                        "source_ref": {**_source(path, record_index=record_index, block_index=0),
                                       "native_search_call": True, "native_status": payload["status"]},
                    })
            else:
                events.append(call_event)
            if matched_end is not None:
                call_event["source_ref"]["native_end_record_index"] = matched_end[0]
            raw_calls.append(raw_call)
            tool_names_by_id[str(raw_call.get("original_call_id") or "")] = str(raw_call["tool_name"])
            active_native_calls.append((raw_call, call_event))
        elif payload_type.endswith("_output"):
            original_id = _text(payload.get("call_id"))
            events.append(
                _tool_result_spec(
                    path,
                    record_index,
                    0,
                    original_id,
                    payload.get("output"),
                    _codex_result_status(payload, tool_names_by_id.get(original_id or "", ""), payload.get("output")),
                    codex=True,
                )
            )
            close_native_batch()
        else:
            close_native_batch()
    for event in events:
        if event["kind"] not in {"message", "tool_call"}:
            continue
        if event["kind"] == "message" and event.get("role") != "assistant":
            continue
        message_key = model_keys.get(event["source_ref"].get("record_index"))
        if message_key is not None:
            event["source_ref"]["message_key"] = message_key
    first_record: dict[str, int] = {}
    for record_index, message_key in model_keys.items():
        first_record.setdefault(message_key, record_index)
    _add_silent_model_messages(events, path, trace_id, first_record)
    events.extend(deferred_search_call_events)
    results_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    call_counts = Counter(str(call.get("original_call_id") or "") for call in raw_calls)
    for event in events:
        original_id = event.get("original_call_id")
        if event["kind"] == "tool_result" and original_id:
            results_by_id[original_id].append(event)
    dropped: set[int] = set()
    for original_id, results in results_by_id.items():
        if len(results) != 2 or call_counts[original_id] != 1:
            continue
        empty = [event for event in results if event.get("content") in {None, ""}]
        if len(empty) != 1:
            continue
        filled = next(event for event in results if event is not empty[0])
        if filled["order_key"] < empty[0]["order_key"]:
            continue
        if any(event["kind"] == "tool_call" and empty[0]["order_key"] < event["order_key"] < filled["order_key"]
               for event in events):
            continue
        if filled["status"] == "unknown" and empty[0]["status"] != "unknown":
            filled["status"] = empty[0]["status"]
        filled["source_ref"]["duplicate_result_record_indices"] = [
            event["source_ref"]["record_index"] for event in results]
        dropped.add(id(empty[0]))
    events = [event for event in events if id(event) not in dropped]
    return raw_calls, mark_visible_text(events, "codex")


def _opencode_time(value: Any) -> str | None:
    """A recorded epoch field as ISO-8601; millisecond values are told by size."""

    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        seconds = value / 1000 if abs(value) > 10_000_000_000 else value
        try:
            return datetime.fromtimestamp(seconds, tz=timezone.utc).isoformat()
        except (OverflowError, OSError, ValueError):
            return None
    return _text(value)


def _raw_opencode(
    document: Any, path: Path, trace_id: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Decode an Entire checkpoint of an OpenCode session into calls and events.

    The file is one JSON document: the session ``info`` and a flat ``messages``
    list whose entries each carry their own ``info`` (role, id, mode, error)
    and a ``parts`` list. An assistant ``tool`` part holds the call (``callID``,
    ``tool``, ``state.input``) and its recorded outcome (``state.status`` with
    ``output``/``error``, ``metadata.truncated``) in one place, so the result
    event comes straight from the same part. ``reasoning`` parts are read the
    way the Claude reader reads thinking blocks (no event), and ``step-start``,
    ``step-finish`` and ``patch`` parts carry no event either. ``task`` calls
    name their sub-agent session in ``metadata.sessionId``; that session lives
    outside this file, so only the id is kept.
    """

    if not isinstance(document, Mapping):
        raise BlockedTraceError(
            trace_id, "an OpenCode record is one JSON document, not line-based"
        )
    if not isinstance(document.get("info"), Mapping) or not isinstance(
        document.get("messages"), list
    ):
        raise BlockedTraceError(
            trace_id,
            "an OpenCode record needs an info object and a messages list",
        )
    raw_calls: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    first_record: dict[str, int] = {}
    native_errors: dict[str, str] = {}

    for record_index, wrapper in enumerate(document["messages"]):
        if not isinstance(wrapper, Mapping):
            continue
        message = wrapper.get("info") or {}
        if not isinstance(message, Mapping):
            continue
        role = str(message.get("role") or "unknown")
        parts = wrapper.get("parts") or ()
        if role == "user":
            for block_index, part in enumerate(parts):
                if not isinstance(part, Mapping):
                    continue
                part_type = part.get("type")
                if part_type == "compaction":
                    events.append(
                        {
                            "kind": "context_reset",
                            "order_key": (record_index, block_index, 0),
                            "source_ref": {
                                **_source(
                                    path, record_index=record_index, block_index=block_index
                                ),
                                **{
                                    key: part[key]
                                    for key in ("auto", "overflow")
                                    if key in part
                                },
                            },
                        }
                    )
                elif part_type == "text":
                    if part.get("ignored"):
                        # Marked out of the model's view by the client itself.
                        continue
                    spec = _message_spec(
                        trace_id, path, record_index, block_index, "user", part.get("text")
                    )
                    if part.get("synthetic") is True:
                        # The client wrote this text into the turn; not the
                        # user's own words (the Claude reader's isMeta marks).
                        spec["source_ref"]["is_meta"] = True
                    events.append(spec)
                elif part_type == "file":
                    # Attached file content is client-inserted like synthetic
                    # text; it carries no text of its own.
                    spec = _message_spec(trace_id, path, record_index, block_index, "user", None)
                    spec["source_ref"]["is_meta"] = True
                    events.append(spec)
            continue
        if role != "assistant":
            continue
        message_key = str(message.get("id") or f"message-{record_index}")
        first_record.setdefault(message_key, record_index)
        batch_id = f"{trace_id}-opencode-response-{message_key}"
        compaction_summary = (
            message.get("mode") == "compaction" or message.get("summary") is True
        )
        path_info = message.get("path")
        cwd = (
            path_info.get("cwd")
            if isinstance(path_info, Mapping) and isinstance(path_info.get("cwd"), str)
            else None
        )
        time_info = message.get("time")
        created = (
            _opencode_time(time_info.get("created"))
            if isinstance(time_info, Mapping)
            else None
        )
        error = message.get("error")
        error_name = error.get("name") if isinstance(error, Mapping) else None
        if _text(error_name):
            native_errors[message_key] = str(error_name)
        call_index = 0
        for block_index, part in enumerate(parts):
            if not isinstance(part, Mapping):
                continue
            part_type = part.get("type")
            if part_type == "tool":
                state = part.get("state") if isinstance(part.get("state"), Mapping) else {}
                metadata = (
                    state.get("metadata")
                    if isinstance(state.get("metadata"), Mapping)
                    else {}
                )
                state_time = state.get("time") if isinstance(state.get("time"), Mapping) else {}
                original_call_id = _text(part.get("callID"))
                raw_calls.append(
                    {
                        "message_index": record_index,
                        "call_index": call_index,
                        "original_call_id": original_call_id,
                        "tool_name": part.get("tool"),
                        "arguments": state.get("input"),
                        "batch_id": batch_id,
                        "source_location": {
                            "record_index": record_index,
                            "block_index": block_index,
                        },
                    }
                )
                call_event = {
                    "kind": "tool_call",
                    "order_key": (record_index, block_index, 1),
                    "call_location": (record_index, call_index),
                    "batch_id": batch_id,
                    "original_call_id": original_call_id,
                    "cwd": cwd,
                    "source_ref": {
                        **_source(path, record_index=record_index, block_index=block_index),
                        "message_key": message_key,
                    },
                }
                if str(part.get("tool") or "").casefold() == "task" and _text(
                    metadata.get("sessionId")
                ):
                    call_event["source_ref"]["subagent_session_id"] = metadata.get("sessionId")
                status = state.get("status")
                if status not in {"completed", "error"}:
                    # No recorded outcome yet; keep the recorded state as a fact.
                    call_event["source_ref"]["native_status"] = status
                timestamp = _opencode_time(state_time.get("start")) or created
                if timestamp:
                    call_event["timestamp"] = timestamp
                events.append(call_event)
                if status in {"completed", "error"}:
                    content = state.get("output")
                    if content is None and status == "error":
                        content = state.get("error")
                    spec = _tool_result_spec(
                        path, record_index, block_index, original_call_id, content, status
                    )
                    if metadata.get("truncated") is True:
                        spec["result_status"] = "truncated"
                        spec["source_ref"]["truncated"] = True
                    result_time = _opencode_time(state_time.get("end")) or created
                    if result_time:
                        spec["timestamp"] = result_time
                    events.append(spec)
                call_index += 1
            elif part_type == "text":
                spec = _message_spec(
                    trace_id, path, record_index, block_index, "assistant", part.get("text")
                )
                spec["source_ref"]["message_key"] = message_key
                if compaction_summary:
                    # The client's own marker says this reply is the compaction
                    # summary; the message stays a model unit either way.
                    spec["source_ref"]["compaction_summary"] = True
                events.append(spec)
    _add_silent_model_messages(events, path, trace_id, first_record)
    for event in events:
        key = (event.get("source_ref") or {}).get("message_key")
        if key is not None and key in native_errors:
            event["source_ref"]["native_error"] = native_errors[key]
    return raw_calls, mark_visible_text(events, "claude")


# Antigravity records the client's own step type on every result step, and its
# fixed step-type ↔ tool structure says which tool names produce that step type
# (as observed in recorded sessions). Used only to pair a result step with the
# call it answers; tool names outside the table pair only with GENERIC steps.
_ANTIGRAVITY_STEP_TOOLS = {
    "VIEW_FILE": ("view_file", "read_file"),
    "RUN_COMMAND": ("run_command",),
    "CODE_ACTION": (
        "write_to_file",
        "replace_file_content",
        "multi_replace_file_content",
        "edit_file",
        "write_file",
    ),
    "GREP_SEARCH": ("grep_search",),
    "LIST_DIRECTORY": ("list_dir",),
    "SEARCH_WEB": ("search_web",),
    "READ_URL_CONTENT": ("read_url_content",),
    "ASK_QUESTION": ("ask_question",),
    "BROWSER_SUBAGENT": ("browser_subagent",),
}
# Client bookkeeping steps: never tool results, and they do not close the run
# of steps in which a planner response's results pair with its calls.
_ANTIGRAVITY_BOOKKEEPING_TYPES = {
    "SYSTEM_MESSAGE",
    "EPHEMERAL_MESSAGE",
    "ERROR_MESSAGE",
    "CHECKPOINT",
    "CONVERSATION_HISTORY",
    "KNOWLEDGE_ARTIFACTS",
}
# The client's fixed wrapper around the user's own request text.
_ANTIGRAVITY_USER_REQUEST = re.compile(r"<USER_REQUEST>(.*?)</USER_REQUEST>", re.DOTALL)
# The client announces its own tool-call parse failure in the record's error
# field with this fixed opening (no error_code value is known for these);
# without the field, a fixed error line opens the message content.
_ANTIGRAVITY_INVALID_CALL_ERROR = "There was a problem parsing the tool call."
_ANTIGRAVITY_INVALID_CALL_PREFIX = "Error invalid tool call:"


def _antigravity_type_matches(step_type: str, tool_name: str) -> bool:
    """Whether a result step type can answer a call of this tool name."""

    if step_type == "GENERIC":
        return True
    return tool_name in _ANTIGRAVITY_STEP_TOOLS.get(step_type, ())


def _antigravity_ref(
    path: Path, record: Mapping[str, Any], record_index: int, **extra: Any
) -> dict[str, Any]:
    """The record's location plus the raw fields every event keeps as facts."""

    ref = _source(path, record_index=record_index, **extra)
    if "step_index" in record:
        ref["step_index"] = record["step_index"]
    return ref


def _antigravity_result_status(record: Mapping[str, Any]) -> str:
    """DONE without error and exit 0/absent succeeded; ERROR, an error or a
    non-zero exit failed; RUNNING was still running when recorded, so its
    outcome stays unknown."""

    status = str(record.get("status") or "").casefold()
    if status == "running":
        return "unknown"
    failed = status == "error" or record.get("error") is not None
    exit_code = record.get("exit_code")
    if not failed and exit_code is not None:
        try:
            failed = int(exit_code) != 0
        except (TypeError, ValueError):
            failed = False
    if failed:
        return "error"
    if status == "done":
        return "success"
    return "unknown"


def _antigravity_invalid_call_error(record: Mapping[str, Any]) -> bool:
    """Whether an ERROR_MESSAGE record says the model's tool call was malformed.

    Identified by the client's own fields: the error field's fixed opening
    (no error_code value is known for these failures), else the fixed error
    line at the start of the message content.
    """

    error = record.get("error")
    if isinstance(error, str) and error.startswith(_ANTIGRAVITY_INVALID_CALL_ERROR):
        return True
    content = record.get("content")
    return isinstance(content, str) and content.startswith(_ANTIGRAVITY_INVALID_CALL_PREFIX)


def _antigravity_time_order(records: Sequence[Mapping[str, Any]]) -> list[int] | None:
    """The walk order over the whole trace: (created_at, step_index, line).

    created_at is compared as the timezone-aware moment it records, not as
    text. None keeps the file order: one record without a parsable
    created_at or without an integer step_index makes the whole trace
    unorderable.
    """

    keys: list[tuple[datetime, int, int]] = []
    for record_index, record in enumerate(records):
        step_index = record.get("step_index")
        created = record.get("created_at")
        moment = None
        if (
            isinstance(created, str)
            and isinstance(step_index, int)
            and not isinstance(step_index, bool)
        ):
            try:
                parsed = datetime.fromisoformat(created)
            except ValueError:
                parsed = None
            if parsed is not None and parsed.tzinfo is not None:
                moment = parsed
        if moment is None:
            return None
        keys.append((moment, step_index, record_index))
    return sorted(range(len(records)), key=lambda index: keys[index])


def _raw_antigravity(
    records: Sequence[Mapping[str, Any]], path: Path, trace_id: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Decode an Entire checkpoint of an Antigravity session into calls and events.

    One JSONL line is one step. Calls carry no ids, so both the call id
    (``<trace>-mNNNNcKK``, KK the index in ``tool_calls``) and the
    ``original_call_id`` (``stepNNNN-KK``) are synthesized at the
    PLANNER_RESPONSE line; ``step_index`` is kept as a source fact only, since
    it rarely equals the line number. Result steps can sit before their
    planner response in the file, so the trace is walked in
    (created_at, step_index, line) order when every record carries a parsable
    timestamp and an integer step_index; the ids stay keyed at the original
    lines and only the walk order and the event order keys follow it. A
    result step pairs with the first unpaired call of its planner response
    whose step type matches (GENERIC matches any call), counting from the
    planner response until the next one or the next user input; client
    bookkeeping steps in between do not break the run. The client's own
    tool-call parse failure behind a planner response with one open call is
    that call's failed result. Redundancy is never judged here.
    """

    raw_calls: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    first_record: dict[str, int] = {}
    planner_count = 0
    segment_open = False
    # The planner response's not-yet-paired calls as [raw_call, paired] while
    # its results may still follow.
    open_calls: list[list[Any]] = []
    walk_order = _antigravity_time_order(records)
    reordered = walk_order is not None
    if not reordered:
        # Some record lacks a usable created_at or integer step_index: the
        # whole trace stays in file order, exactly as without the sort.
        walk_order = range(len(records))

    for position, record_index in enumerate(walk_order):
        record = records[record_index]
        step_type = str(record.get("type") or "")
        if step_type == "USER_INPUT":
            segment_open = False
            open_calls = []
            content = record.get("content")
            match = _ANTIGRAVITY_USER_REQUEST.search(content if isinstance(content, str) else "")
            if match is None:
                # No wrapper: the whole text is the user's own words.
                spec = _message_spec(trace_id, path, position, 0, "user", content)
                spec["source_ref"] = _antigravity_ref(path, record, record_index, block_index=0)
                events.append(spec)
                continue
            spec = _message_spec(trace_id, path, position, 0, "user", match.group(1))
            spec["source_ref"] = _antigravity_ref(path, record, record_index, block_index=0)
            events.append(spec)
            outside = (content[:match.start()] + content[match.end():]).strip()
            if outside:
                # The text around the wrapper is client-inserted (r9b's is_meta).
                spec = _message_spec(trace_id, path, position, 1, "user", outside)
                spec["source_ref"] = _antigravity_ref(path, record, record_index, block_index=1)
                spec["source_ref"]["is_meta"] = True
                events.append(spec)
            continue

        if step_type == "PLANNER_RESPONSE":
            segment_open = True
            open_calls = []
            planner_count += 1
            message_key = f"step-{record_index}"
            first_record.setdefault(message_key, record_index)
            batch_id = f"{trace_id}-antigravity-step-{record_index}"
            content = record.get("content")
            if isinstance(content, str) and content:
                spec = _message_spec(trace_id, path, position, 0, "assistant", content)
                spec["source_ref"] = {
                    **_antigravity_ref(path, record, record_index, block_index=0),
                    "message_key": message_key,
                }
                events.append(spec)
            # thinking is no event, like the Claude reader's thinking blocks.
            timestamp = _opencode_time(record.get("created_at"))
            for call_index, item in enumerate(record.get("tool_calls") or ()):
                if not isinstance(item, Mapping):
                    continue
                original_call_id = f"step{record_index}-{call_index}"
                raw_calls.append(
                    {
                        "message_index": record_index,
                        "call_index": call_index,
                        "original_call_id": original_call_id,
                        "tool_name": item.get("name"),
                        "arguments": item.get("args"),
                        "batch_id": batch_id,
                        "source_location": {
                            "record_index": record_index,
                            "block_index": call_index + 1,
                        },
                    }
                )
                call_event = {
                    "kind": "tool_call",
                    "order_key": (position, call_index + 1, 1),
                    "call_location": (record_index, call_index),
                    "batch_id": batch_id,
                    "original_call_id": original_call_id,
                    "source_ref": {
                        **_antigravity_ref(
                            path, record, record_index, block_index=call_index + 1
                        ),
                        "message_key": message_key,
                        "call_id_synthesized": True,
                    },
                }
                if timestamp:
                    call_event["timestamp"] = timestamp
                events.append(call_event)
                open_calls.append([raw_calls[-1], False])
            continue

        if step_type in _ANTIGRAVITY_BOOKKEEPING_TYPES:
            if step_type in {"SYSTEM_MESSAGE", "EPHEMERAL_MESSAGE"}:
                spec = _message_spec(trace_id, path, position, 0, "system", record.get("content"))
                spec["source_ref"] = _antigravity_ref(path, record, record_index, block_index=0)
                events.append(spec)
            elif step_type == "ERROR_MESSAGE":
                unpaired_calls = [entry for entry in open_calls if not entry[1]]
                if (
                    segment_open
                    and len(unpaired_calls) == 1
                    and _antigravity_invalid_call_error(record)
                ):
                    # The client's own tool-call parse failure is the one
                    # still-open call's failed result, not a system message.
                    unpaired_calls[0][1] = True
                    spec = _tool_result_spec(
                        path,
                        position,
                        0,
                        unpaired_calls[0][0].get("original_call_id"),
                        record.get("content"),
                        "error",
                    )
                    spec["source_ref"] = _antigravity_ref(path, record, record_index, block_index=0)
                    if "error_code" in record:
                        spec["source_ref"]["error_code"] = record["error_code"]
                    if "error" in record:
                        spec["source_ref"]["error"] = record["error"]
                    spec["source_ref"]["from_error_message"] = True
                    timestamp = _opencode_time(record.get("created_at"))
                    if timestamp:
                        spec["timestamp"] = timestamp
                    events.append(spec)
                    events.append({
                        "kind": "error",
                        "order_key": (position, 0, 1),
                        "call_id": unpaired_calls[0][0].get("original_call_id"),
                        "source_ref": {
                            **_antigravity_ref(path, record, record_index, block_index=0),
                            "error_kind": "invalid_tool_call",
                            "error_code": _text(record.get("error_code")),
                        },
                        **({"timestamp": timestamp} if timestamp else {}),
                    })
                    continue
                spec = _message_spec(trace_id, path, position, 0, "system", record.get("content"))
                spec["source_ref"] = _antigravity_ref(path, record, record_index, block_index=0)
                if "error_code" in record:
                    spec["source_ref"]["error_code"] = record["error_code"]
                if "error" in record:
                    spec["source_ref"]["error"] = record["error"]
                events.append(spec)
                events.append({
                    "kind": "error",
                    "order_key": (position, 0, 1),
                    "source_ref": {
                        **_antigravity_ref(path, record, record_index, block_index=0),
                        "error_kind": "error_message",
                        "error_code": _text(record.get("error_code")),
                    },
                    **({"timestamp": _opencode_time(record.get("created_at"))}
                       if _opencode_time(record.get("created_at")) else {}),
                })
            elif step_type == "CHECKPOINT":
                events.append(
                    {
                        "kind": "context_reset",
                        "order_key": (position, 0, 0),
                        "content": _content_text(record.get("content")),
                        "source_ref": _antigravity_ref(
                            path, record, record_index,
                            planner_responses_before=planner_count,
                        ),
                    }
                )
            # CONVERSATION_HISTORY and KNOWLEDGE_ARTIFACTS carry no event.
            continue

        # Any other step type is a result step. Before the first planner
        # response (or after a user input) there is no call it could answer,
        # so it produces no event at all.
        if not segment_open:
            continue
        paired_call = None
        for entry in open_calls:
            call, is_paired = entry
            if is_paired:
                continue
            name = str(call.get("tool_name") or "")
            if _antigravity_type_matches(step_type, name):
                entry[1] = True
                paired_call = call
                break
        spec = _tool_result_spec(
            path,
            position,
            0,
            paired_call.get("original_call_id") if paired_call is not None else None,
            record.get("content"),
            _antigravity_result_status(record),
        )
        spec["source_ref"] = _antigravity_ref(path, record, record_index, block_index=0)
        if "status" in record:
            spec["source_ref"]["native_status"] = record["status"]
        if "exit_code" in record:
            spec["source_ref"]["exit_code"] = record["exit_code"]
        if paired_call is None:
            spec["source_ref"]["unpaired"] = True
        timestamp = _opencode_time(record.get("created_at"))
        if timestamp:
            spec["timestamp"] = timestamp
        events.append(spec)

    _add_silent_model_messages(events, path, trace_id, first_record)
    if reordered:
        # The silent-message pass keyed its specs at the original line; the
        # walk position rules every order key, theirs included.
        line_position = {index: spot for spot, index in enumerate(walk_order)}
        for event in events:
            ref = event["source_ref"]
            if (
                ref.get("message_key") in first_record
                and event["order_key"][0] != line_position[ref["record_index"]]
            ):
                event["order_key"] = (
                    line_position[ref["record_index"]], *event["order_key"][1:],
                )
    return raw_calls, mark_visible_text(events, "claude")


def _raw_copilot_cli(
    records: Sequence[Mapping[str, Any]],
    path: Path,
    trace_id: str,
    *,
    agent_id: str | None = None,
    agent_task_text: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Decode a Copilot CLI session log (JSONL, one event per line) into calls and events.

    Main-session events carry no top-level ``agentId``; a subagent's events do,
    and one trace is read per ``agentId`` from a same-length list whose other
    positions hold ``{}`` (r6's embedded scheme), so record indexes stay the
    main file's line numbers. Calls are ``<trace>-mNNNNcKK``: NNNN is the
    ``assistant.message`` line, KK the index in its ``toolRequests``; one model
    unit and one batch per ``assistant.message`` (message_key =
    ``data.messageId``). An ``execution_start`` makes no event and only marks
    its line on the call; every ``execution_complete`` makes one result paired
    by ``toolCallId``. Most completions record only success or failure - the
    source omits the result body, which stays missing. Redundancy is never
    judged here.
    """

    raw_calls: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    first_record: dict[str, int] = {}
    # Call events by toolCallId so a later execution_start can mark its line.
    call_events_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    execution_starts: dict[str, int] = {}
    header_cwd: str | None = None

    for record_index, record in enumerate(records):
        record_agent_id = record.get("agentId")
        if agent_id is None:
            if record_agent_id is not None:
                continue
        elif record_agent_id != agent_id:
            continue
        event_type = str(record.get("type") or "")
        data = record.get("data")
        if not isinstance(data, Mapping):
            data = {}
        timestamp = _opencode_time(record.get("timestamp"))

        if event_type in {"hook.start", "hook.end"}:
            phase = "start" if event_type == "hook.start" else "end"
            events.append({
                "kind": "hook",
                "order_key": (record_index, 0, 0),
                "source_ref": {
                    **_source(path, record_index=record_index),
                    "phase": phase,
                    "hook_id": _text(data.get("hookInvocationId")) or _text(record.get("id")),
                    "hook_type": _text(data.get("hookType")),
                    "parent_call_id": _text(record.get("parentId")),
                    "success": data.get("success"),
                },
                **({"timestamp": timestamp} if timestamp else {}),
            })
            continue

        if event_type in {"permission.requested", "permission.completed"}:
            phase = "requested" if event_type.endswith("requested") else "completed"
            request = data.get("permissionRequest")
            request_map = request if isinstance(request, Mapping) else {}
            call_id = (_text(request_map.get("toolCallId")) or _text(data.get("toolCallId")))
            decision = data.get("result")
            if isinstance(decision, Mapping):
                decision = decision.get("decision") or decision.get("result")
            events.append({
                "kind": "permission",
                "order_key": (record_index, 0, 0),
                "call_id": call_id,
                "source_ref": {
                    **_source(path, record_index=record_index),
                    "phase": phase,
                    "request_id": _text(data.get("requestId")),
                    "decision": _text(decision),
                    "decision_source": _text(data.get("decisionSource")),
                    "permission_mode": _text(data.get("permissionMode")),
                },
                **({"timestamp": timestamp} if timestamp else {}),
            })
            continue

        if event_type == "session.error":
            events.append({
                "kind": "error",
                "order_key": (record_index, 0, 0),
                "source_ref": {
                    **_source(path, record_index=record_index),
                    "error_kind": _text(data.get("errorType")) or "session",
                    "error_code": _text(data.get("code")),
                },
                **({"timestamp": timestamp} if timestamp else {}),
            })
            continue

        if event_type in {"subagent.started", "subagent.completed", "subagent.selected",
                          "session.notification", "system.notification"}:
            phase = event_type.rsplit(".", 1)[-1]
            lifecycle_kind = "subagent" if event_type.startswith("subagent.") else "notification"
            events.append({
                "kind": "lifecycle",
                "order_key": (record_index, 0, 0),
                "source_ref": {
                    **_source(path, record_index=record_index),
                    "lifecycle_kind": lifecycle_kind,
                    "phase": phase,
                    "run_id": (_text(data.get("agentId")) or _text(data.get("agentName"))
                               or _text(data.get("sessionId"))),
                },
                **({"timestamp": timestamp} if timestamp else {}),
            })
            if event_type.startswith("subagent."):
                # The task-text message below still belongs to the start record.
                if event_type == "subagent.started" and agent_task_text:
                    spec = _message_spec(trace_id, path, record_index, 0, "user",
                                         agent_task_text)
                    spec["source_ref"]["from_parent_call"] = True
                    if timestamp:
                        spec["timestamp"] = timestamp
                    events.append(spec)
                    agent_task_text = None
                continue

        if event_type == "session.start":
            context = data.get("context")
            if isinstance(context, Mapping) and isinstance(context.get("cwd"), str) \
                    and context["cwd"]:
                header_cwd = context["cwd"]
            continue

        if event_type == "user.message":
            spec = _message_spec(trace_id, path, record_index, 0, "user", data.get("content"))
            if "transformedContent" in data:
                spec["source_ref"]["transformed_content"] = True
            attachments = data.get("attachments")
            if isinstance(attachments, list):
                spec["source_ref"]["attachment_count"] = len(attachments)
            if timestamp:
                spec["timestamp"] = timestamp
            events.append(spec)
            continue

        if event_type == "assistant.message":
            message_key = _text(data.get("messageId")) or f"record-{record_index}"
            first_record.setdefault(message_key, record_index)
            batch_id = f"{trace_id}-copilot-response-{message_key}"
            content = _text(data.get("content"))
            if content is not None:
                spec = _message_spec(trace_id, path, record_index, 0, "assistant", content)
                spec["source_ref"]["message_key"] = message_key
                if timestamp:
                    spec["timestamp"] = timestamp
                events.append(spec)
            # reasoningText is read like the Claude reader's thinking blocks: no event.
            for call_index, item in enumerate(data.get("toolRequests") or ()):
                if not isinstance(item, Mapping):
                    continue
                original_call_id = _text(item.get("toolCallId"))
                raw_calls.append(
                    {
                        "message_index": record_index,
                        "call_index": call_index,
                        "original_call_id": original_call_id,
                        "tool_name": item.get("name"),
                        "arguments": item.get("arguments"),
                        "batch_id": batch_id,
                        "source_location": {
                            "record_index": record_index,
                            "block_index": call_index + 1,
                        },
                    }
                )
                call_event = {
                    "kind": "tool_call",
                    "order_key": (record_index, call_index + 1, 1),
                    "call_location": (record_index, call_index),
                    "batch_id": batch_id,
                    "original_call_id": original_call_id,
                    "cwd": header_cwd,
                    "source_ref": {
                        **_source(path, record_index=record_index, block_index=call_index + 1),
                        "message_key": message_key,
                    },
                }
                if timestamp:
                    call_event["timestamp"] = timestamp
                events.append(call_event)
                if original_call_id is not None:
                    call_events_by_id[original_call_id].append(call_event)
            continue

        if event_type == "tool.execution_start":
            start_id = _text(data.get("toolCallId"))
            if start_id is not None:
                execution_starts.setdefault(start_id, record_index)
            continue

        if event_type == "tool.execution_complete":
            original_call_id = _text(data.get("toolCallId"))
            success = data.get("success")
            # The result spec takes the Codex is_error convention: invert.
            is_error = None if not isinstance(success, bool) else not success
            result = data.get("result")
            content = None
            if isinstance(result, Mapping):
                content = result.get("content")
                if content is None:
                    content = result.get("detailedContent")
            if content is None and success is False and isinstance(data.get("error"), Mapping):
                content = data["error"].get("message")
            spec = _tool_result_spec(
                path, record_index, 0, original_call_id, content, is_error
            )
            if content is None:
                # The source never recorded a body for this call.
                spec["source_ref"]["content_recorded"] = False
            if timestamp:
                spec["timestamp"] = timestamp
            events.append(spec)
            continue

        if event_type == "session.compaction_start":
            events.append(
                {
                    "kind": "context_reset",
                    "order_key": (record_index, 0, 0),
                    "content": _content_text(data.get("content")),
                    "source_ref": _source(path, record_index=record_index),
                    **({"timestamp": timestamp} if timestamp else {}),
                }
            )
            continue

        if event_type == "session.compaction_complete":
            summary = data.get("summaryContent", data.get("summary"))
            message_key = _text(data.get("messageId")) or f"record-{record_index}"
            first_record.setdefault(message_key, record_index)
            spec = _message_spec(trace_id, path, record_index, 0, "assistant", summary)
            spec["source_ref"] = {
                **_source(path, record_index=record_index),
                "message_key": message_key,
                "compaction_summary": True,
            }
            if timestamp:
                spec["timestamp"] = timestamp
            events.append(spec)
            continue

        if event_type == "system.message":
            spec = _message_spec(
                trace_id, path, record_index, 0, str(data.get("role") or "system"),
                data.get("content"),
            )
            if timestamp:
                spec["timestamp"] = timestamp
            events.append(spec)
            continue

        if event_type == "system.notification":
            # A notice the client sent to the model: client-inserted content.
            spec = _message_spec(trace_id, path, record_index, 0, "user", data.get("content"))
            spec["source_ref"]["is_meta"] = True
            kind = data.get("kind")
            if isinstance(kind, Mapping) and "type" in kind:
                spec["source_ref"]["notification_kind_type"] = kind.get("type")
            if timestamp:
                spec["timestamp"] = timestamp
            events.append(spec)
            continue

        if event_type == "subagent.started" and agent_task_text:
            # The child's task text, taken from the spawning call's arguments;
            # placed on the subagent.started line (r6's agent_task message).
            spec = _message_spec(trace_id, path, record_index, 0, "user", agent_task_text)
            spec["source_ref"]["from_parent_call"] = True
            if timestamp:
                spec["timestamp"] = timestamp
            events.append(spec)
            agent_task_text = None

    for start_id, start_index in execution_starts.items():
        for call_event in call_events_by_id.get(start_id, ()):
            call_event["source_ref"]["execution_start_record_index"] = start_index
    for call_event in (
        event
        for call_events in call_events_by_id.values()
        for event in call_events
    ):
        if "execution_start_record_index" not in call_event["source_ref"]:
            call_event["source_ref"]["executed"] = False

    _add_silent_model_messages(events, path, trace_id, first_record)
    return raw_calls, mark_visible_text(events, "claude")


def _add_specstory_text_event(
    events: list[dict[str, Any]],
    *,
    trace_id: str,
    path: Path,
    message_index: int,
    role: str,
    text: str,
    start: int,
    end: int,
    segment_index: int,
    order_phase: int = 0,
    sidechain: bool = False,
) -> None:
    if not text.strip():
        return
    spec = _message_spec(
        trace_id,
        path,
        message_index,
        segment_index,
        "assistant" if role == "agent" else role,
        text,
        sidechain=sidechain,
    )
    spec["order_key"] = (message_index, start, order_phase, end)
    spec["source_ref"] = _source(
        path,
        turn_index=message_index,
        text_start=start,
        text_end=end,
    )
    events.append(spec)


_SPECSTORY_SIDECHAIN = re.compile(r"(?m)^_\*\*(?:User|Assistant|Agent) - sidechain\b[^\n]*\*\*_[ \t]*$")
# A block the export split in two carries its result in the kept half.  Only
# read/search/list/terminal calls get the resulting success; an edit's outcome
# is never inferred from a rendered body.
_SPECSTORY_SPLIT_SUCCESS = frozenset({
    "read_file", "read_file_v2", "copilot_readFile", "Read",
    "list_dir", "list_dir_v2", "list_directory", "copilot_listDirectory",
    "glob_file_search", "file_search", "ripgrep_raw_search", "grep", "grep_search",
    "copilot_findTextInFiles", "codebase_search", "copilot_searchCodebase", "Grep",
    "run_terminal_cmd", "run_terminal_command_v2", "run_in_terminal", "command",
})
# RQ1_P_A1_SPECSTORY_STATUS: a listing or terminal block with output and no
# error marker completed, split in two or not.  Searches and file reads keep
# needing an explicit marker: their exports can drop the range or the query.
_SPECSTORY_INFERRED_SUCCESS = frozenset({
    "list_dir", "list_dir_v2", "list_directory", "copilot_listDirectory",
    "run_terminal_cmd", "run_terminal_command_v2", "run_in_terminal", "command",
})


def _specstory_raw(
    messages: Sequence[Mapping[str, Any]],
    tau_calls: Sequence[Mapping[str, Any]],
    path: Path,
    trace_id: str,
    *,
    raw_root: Path | None = None,
    result_rows: Sequence[Mapping[str, Any]] = (),
    legacy_blocks: Mapping[int, Sequence[_SpecStoryBlock]] | None = None,
    discarded_locations: set[tuple[int, int]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split SpecStory turns around markup blocks, whose bodies may contain output.

    ``legacy_blocks`` carries the tool segments of exports without
    ``<tool-use>`` markup, already parsed per turn index.
    """

    discarded = discarded_locations if discarded_locations is not None else set()
    calls_by_message: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for call in tau_calls:
        try:
            calls_by_message[int(call["message_index"])].append(call)
        except (KeyError, TypeError, ValueError) as exc:
            raise BlockedTraceError(
                trace_id, "SpecStory call lacks a turn index"
            ) from exc
    for rows in calls_by_message.values():
        rows.sort(key=lambda row: int(row.get("call_index", 0)))

    raw_calls: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    seen_messages: set[int] = set()
    for message in messages:
        try:
            message_index = int(message["index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise BlockedTraceError(
                trace_id, "SpecStory message lacks a turn index"
            ) from exc
        if message_index in seen_messages:
            raise BlockedTraceError(
                trace_id, f"duplicate SpecStory turn index {message_index}"
            )
        seen_messages.add(message_index)
        role = str(message.get("role") or "unknown")
        text = str(message.get("text") or "")
        sidechain = bool(message.get("sidechain"))
        legacy = legacy_blocks.get(message_index) if legacy_blocks is not None else None
        blocks = (
            list(legacy)
            if legacy is not None
            else [_SpecStoryBlock.from_match(m) for m in _SPECSTORY_TOOL.finditer(text)]
        )
        indexed_calls = calls_by_message.pop(message_index, [])
        if len(blocks) != len(indexed_calls):
            raise BlockedTraceError(
                trace_id,
                f"SpecStory turn {message_index} has {len(blocks)} tool blocks but "
                f"{len(indexed_calls)} indexed calls",
            )
        paired_blocks = [(i, block, call) for i, (block, call) in enumerate(zip(blocks, indexed_calls))]
        if legacy is None and any("<tool-use" in block.body for block in blocks):
            ranges: list[tuple[int, int, int, int]] = []
            depth = 0
            cut = len(text)
            tokens = sorted(
                [*re.finditer(r"<tool-use\b[^>]*>|</tool-use>", text),
                 *_SPECSTORY_SIDECHAIN.finditer(text)], key=lambda token: token.start())
            for tag in tokens:
                if tag.group().startswith('_**'):
                    if depth == 0:
                        cut = tag.start()
                        break
                    continue
                if tag.group() == "</tool-use>":
                    if depth == 0:
                        raise BlockedTraceError(trace_id, "SpecStory tool markup is unbalanced")
                    depth -= 1
                    if depth == 0:
                        ranges.append((start, tag.end(), body_start, tag.start()))
                else:
                    if depth == 0:
                        start, body_start = tag.start(), tag.end()
                    depth += 1
            if depth:
                raise BlockedTraceError(trace_id, "SpecStory tool markup is unbalanced")
            paired_blocks = []
            range_index = 0
            for block_index, (block, indexed_call) in enumerate(zip(blocks, indexed_calls)):
                if block.start >= cut:
                    discarded.add((message_index, int(indexed_call["call_index"])))
                    continue
                while block.start >= ranges[range_index][1]:
                    range_index += 1
                start, end, body_start, body_end = ranges[range_index]
                if block.start != start:
                    discarded.add((message_index, int(indexed_call["call_index"])))
                    continue
                block = _SpecStoryBlock(start, end, text[body_start:body_end], block.attrs)
                paired_blocks.append((block_index, block, indexed_call))
        else:
            cut = next((marker.start() for marker in _SPECSTORY_SIDECHAIN.finditer(text)
                        if not any(block.start <= marker.start() < block.end for _, block, _ in paired_blocks)), len(text))
        # The export can write one tool block twice: the block carrying the
        # request and its result, then an empty copy with only the header.
        # The empty copy is the same call's second half, not another call.
        merged_blocks: list[tuple[int, _SpecStoryBlock, Mapping[str, Any]]] = []
        split_completed: set[tuple[int, int]] = set()
        previous_name: str | None = None
        for block_index, block, indexed_call in paired_blocks:
            attributes = {
                item.group("key"): item.group("value")
                for item in _TOOL_ATTRIBUTE.finditer(block.attrs)
            }
            tool_name = (
                _text(indexed_call.get("tool_name"))
                or attributes.get("name")
                or attributes.get("type")
            )
            rendered = None if block.legacy else parse_rendered_block(block.body, tool_name)
            empty_half = (
                not block.legacy
                and previous_name is not None
                and tool_name == previous_name
                and rendered is not None
                and not rendered.arguments
                and not (rendered.output or "").strip()
            )
            if empty_half:
                dropped = (message_index, int(indexed_call["call_index"]))
                discarded.add(dropped)
                if merged_blocks:
                    _, previous, previous_call = merged_blocks[-1]
                    if previous_name in _SPECSTORY_SPLIT_SUCCESS:
                        split_completed.add(
                            (message_index, int(previous_call["call_index"])))
                    merged_blocks[-1] = (
                        block_index,
                        _SpecStoryBlock(
                            previous.start, block.end, previous.body, previous.attrs
                        ),
                        previous_call,
                    )
                continue
            merged_blocks.append((block_index, block, indexed_call))
            previous_name = tool_name
        paired_blocks = merged_blocks
        cursor = 0
        for block_index, block, indexed_call in paired_blocks:
            if block.start >= cut:
                discarded.add((message_index, int(indexed_call["call_index"])))
                continue
            _add_specstory_text_event(
                events,
                trace_id=trace_id,
                path=path,
                message_index=message_index,
                role=role,
                text=text[cursor : block.start],
                start=cursor,
                end=block.start,
                segment_index=block_index * 2,
                order_phase=2 if block_index else 0,
                sidechain=sidechain,
            )
            try:
                call_index = int(indexed_call["call_index"])
            except (KeyError, TypeError, ValueError) as exc:
                raise BlockedTraceError(
                    trace_id,
                    f"SpecStory turn {message_index} has an invalid call index",
                ) from exc
            call_location = (message_index, call_index)
            tool_name = _text(indexed_call.get("tool_name"))
            attributes = {
                item.group("key"): item.group("value")
                for item in _TOOL_ATTRIBUTE.finditer(block.attrs)
            }
            tool_name = tool_name or attributes.get("name") or attributes.get("type")
            rendered = None if block.legacy else parse_rendered_block(block.body, tool_name)
            arguments = indexed_call.get("arguments")
            argument_path = None
            argument_ref = indexed_call.get("arguments_ref")
            if raw_root is not None and argument_ref not in {None, "inline", "missing"}:
                arguments, argument_path = _read_sidecar(raw_root, argument_ref)
            if _rendered_text(arguments):
                # Cached exports repeat the rendered block (sidecars cut at
                # 8,000 characters) in the arguments field; it carries the
                # output and is not the original parameter JSON.
                # Keep the cache location as provenance, while parsing the
                # actual request from the original block rather than its output.
                arguments = None
            request_complete = arguments is not None
            if block.legacy:
                arguments, request_complete = block.arguments, block.request_complete
            elif arguments is None and rendered is not None:
                arguments, request_complete = rendered.arguments, rendered.request_complete
            arguments = decode_rendered_arguments(arguments)
            if tool_name == "textEditGroup" and isinstance(arguments, dict):
                arguments = resolve_rendered_edit(arguments, raw_calls)
            raw_calls.append(
                {
                    "message_index": message_index,
                    "call_index": call_index,
                    "original_call_id": indexed_call.get("original_call_id"),
                    "tool_name": tool_name,
                    "arguments": arguments,
                    "request_complete": request_complete,
                    "source_location": {
                        "turn_index": message_index,
                        "block_index": block_index,
                        "text_start": block.start,
                        "text_end": block.end,
                        **({"arguments_path": argument_path} if argument_path else {}),
                    },
                }
            )
            events.append(
                {
                    "kind": "tool_call",
                    "order_key": (message_index, block.start, 1, block_index),
                    "call_location": call_location,
                    "original_call_id": _text(indexed_call.get("original_call_id")),
                    "tool_name": tool_name,
                    "result_status": "missing",
                    "source_ref": _source(
                        path,
                        turn_index=message_index,
                        block_index=block_index,
                        text_start=block.start,
                        text_end=block.end,
                    ),
                }
            )
            if block.legacy:
                result_content, result_path = block.result, None
                result_state = block.result_status
            else:
                result_content, result_path, result_state = _specstory_tool_result(
                    block.body, indexed_call, raw_root, rendered
                )
            if ((message_index, call_index) in split_completed
                    and result_content is not None and result_state == "unknown"):
                result_state = "success"
            if (result_content is not None and result_state == "unknown"
                    and tool_name in _SPECSTORY_INFERRED_SUCCESS
                    and settings.enabled("RQ1_P_A1_SPECSTORY_STATUS")):
                # A rendered listing or terminal block with output and no error
                # marker is a completed observation, split in two or not.
                result_state = "success"
            if result_content is not None:
                events.append(
                    {
                        "kind": "tool_result",
                        "order_key": (message_index, block.end, 1, block_index),
                        "call_location": call_location,
                        "content": result_content,
                        "status": result_state,
                        "result_status": "complete",
                        "source_ref": _source(
                            result_path or path,
                            turn_index=message_index,
                            block_index=block_index,
                            **({"result_path": result_path} if result_path else {}),
                        ),
                    }
                )
            cursor = block.end
        _add_specstory_text_event(
            events,
            trace_id=trace_id,
            path=path,
            message_index=message_index,
            role=role,
            text=text[cursor:cut],
            start=cursor,
            end=cut,
            segment_index=len(blocks) * 2,
            order_phase=2 if blocks else 0,
            sidechain=sidechain,
        )

    if calls_by_message:
        missing = sorted(calls_by_message)
        raise BlockedTraceError(
            trace_id, f"SpecStory calls reference missing turn(s): {missing}"
        )
    result_rows_by_id: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for result in result_rows:
        original_id = _text(result.get("original_call_id"))
        if original_id:
            result_rows_by_id[original_id].append(result)
    for call in tau_calls:
        if not isinstance(call, Mapping):
            continue
        if (int(call["message_index"]), int(call["call_index"])) in discarded:
            continue
        original_id = _text(call.get("original_call_id"))
        results = result_rows_by_id.get(original_id or (), ())
        if not original_id or len(results) != 1:
            continue
        try:
            message_index = int(results[0]["message_index"])
            call_index = int(call["call_index"])
        except (KeyError, TypeError, ValueError):
            continue
        if any(
            event.get("kind") == "tool_result"
            and event.get("call_location") == (int(call["message_index"]), call_index)
            for event in events
        ):
            continue
        content = results[0].get("output")
        result_ref = call.get("result_ref")
        result_path = None
        if raw_root is not None and result_ref not in {None, "inline", "missing"}:
            sidecar, result_path = _read_sidecar(raw_root, result_ref)
            if sidecar is not None:
                content = sidecar
        if content is None and call.get("result_inline") is not None:
            content = call.get("result_inline")
        content = _content_text(content)
        if content is None:
            continue
        calls_at_location = [
            item
            for item in tau_calls
            if isinstance(item, Mapping)
            and item.get("original_call_id") == original_id
            and len(results) == 1
        ]
        if len(calls_at_location) != 1:
            continue
        location = (int(call["message_index"]), call_index)
        events.append(
            {
                "kind": "tool_result",
                "order_key": (message_index, 0, 1, call_index),
                "call_location": location,
                "content": content,
                "status": str(results[0].get("status") or "unknown"),
                "result_status": "complete",
                "source_ref": _source(
                    Path(result_path) if result_path else path,
                    record_index=message_index,
                    **({"result_path": result_path} if result_path else {}),
                ),
            }
        )
    return raw_calls, mark_visible_text(events, "specstory")


def _rendered_text(value: Any) -> bool:
    """A string holding a rendered SpecStory block rather than parameter JSON."""
    if not isinstance(value, str):
        return False
    folded = value.casefold()
    return "<tool-use" in folded or "<details" in folded or "tool use: **" in folded


def _specstory_tool_result(
    body: str,
    call: Mapping[str, Any],
    raw_root: Path | None,
    rendered: RenderedCall | None,
) -> tuple[str | None, str | None, str]:
    """(content, sidecar path, status); the rendered output is the last source."""
    result_ref = call.get("result_ref")
    if raw_root is not None and result_ref not in {None, "inline", "missing"}:
        content, path = _read_sidecar(raw_root, result_ref)
        if content is not None:
            return content, path, "unknown"
    inline = call.get("result_inline")
    if inline is not None:
        return _content_text(inline), None, "unknown"
    explicit_result = _SPECSTORY_RESULT.search(body)
    if explicit_result is not None:
        content = re.sub(r"<[^>]+>", "", explicit_result.group("body"))
        return html.unescape(content).strip(), None, "unknown"
    if rendered is not None:
        return rendered.output, None, rendered.status
    diffs = re.findall(r"```diff\s*(.*?)```", body, re.DOTALL)
    if diffs:
        return "\n".join(diffs), None, "unknown"
    return None, None, "unknown"


@dataclass(frozen=True)
class _SpecStoryBlock:
    """One rendered tool call inside a SpecStory turn, with offsets into the turn text."""

    start: int
    end: int
    body: str
    attrs: str = ""
    tool_name: str | None = None
    arguments: Any = None
    result: str | None = None
    result_status: str = "unknown"
    legacy: bool = False
    request_complete: bool = False

    @classmethod
    def from_match(cls, match: re.Match[str]) -> _SpecStoryBlock:
        return cls(match.start(), match.end(), match.group("body"), match.group("attrs"))


# Exports without <tool-use> markup render each tool call as its own segment
# between "---" lines: Cursor-style summaries, "Read file:" lines, bare diff
# or shell fences, one-line failure notices, or a "Tool use: **name**" header
# (also used for Claude Code sessions, with "Result:"/"Error:" fences).
_LEGACY_FILLER = re.compile(r"\A(?:[ \t]*_\*\*\*\*_[ \t]*\n|[ \t]*\n)+")
_LEGACY_TOOL_HEADER = re.compile(r"\ATool use: \*\*(?P<name>[\w.-]+)\*\*[ \t]*(?P<rest>[^\n]*)")
_LEGACY_RESULT_LABEL = re.compile(r"(?m)^(?P<label>Result|Error):[ \t]*$")
_LEGACY_QUOTED = re.compile(r'"(?P<value>[^"]*)"')
_LEGACY_SUMMARIES: tuple[tuple[re.Pattern[str], str | None, str | None], ...] = (
    (re.compile(r"^Searched codebase\b"), "codebase_search", "query"),
    (re.compile(r"^Searched files\b"), "file_search", "query"),
    (re.compile(r"^Searched web\b"), "web_search", "query"),
    (re.compile(r"^Grep (?:search )?for\b"), "grep_search", "query"),
    (re.compile(r"^Listed current directory\b"), "list_dir", None),
    (re.compile(r"^Listed directory\s+(?P<path>[^•]+?)\s+•"), "list_dir", "path"),
    (re.compile(r"^Listed directory\b"), "list_dir", None),
    (re.compile(r"^Edit file:\s*(?P<path>.+)$"), "edit_file", "path"),
    (re.compile(r"^Apply patch for\s+(?P<path>.+)$"), "apply_patch", "path"),
    (re.compile(r"^Read file:\s*(?P<path>.+)$"), "read_file", "path"),
    (re.compile(r"^Read lints\b"), "read_lints", None),
    (re.compile(r"^Memory Updated\b"), "update_memory", None),
    (re.compile(r"^MCP tool call\b"), None, None),
)
_LEGACY_FAILURES: tuple[tuple[re.Pattern[str], str | None], ...] = (
    (re.compile(r"^Cancelled$"), None),
    (re.compile(r"^Error calling tool '(?P<name>[^']+)'"), None),
    (re.compile(r"^Error calling tool\.$"), None),
    (re.compile(r"^Model provided non-existent directory$"), "list_dir"),
    (re.compile(r"^The string to replace was not found in the file"), "search_replace"),
    (re.compile(r"^Model provided invalid arguments to find/replace tool"), "search_replace"),
    (re.compile(r"^Model provided invalid arguments to terminal tool"), "run_terminal_cmd"),
    (re.compile(r"^Model provided invalid arguments"), None),
    (re.compile(r"^Could not find file\b"), "read_file"),
    (re.compile(r"^Could not resolve URI\b"), None),
    (re.compile(r"^Cannot edit files blocked by globalIgnore$"), "edit_file"),
)
_LEGACY_SHELL_FENCES = {"bash", "sh", "shell", "zsh", "powershell", "ps1", "pwsh", "cmd", "console"}

# (tool_name, arguments, result, result_status, request_complete) for one rendered call.
_LegacyCall = tuple[str | None, Any, str | None, str, bool]


def _legacy_segments(body: str) -> list[tuple[int, int]]:
    """Spans between segment separators.

    The exporter writes a "---" line between blank lines; a "---" line printed
    by a command inside an output fence has neighbouring output lines.
    """

    spans: list[tuple[int, int]] = []
    lines = body.split("\n")
    start = position = 0
    for index, line in enumerate(lines):
        if (
            line.strip() == "---"
            and (index == 0 or not lines[index - 1].strip())
            and (index + 1 == len(lines) or not lines[index + 1].strip())
        ):
            spans.append((start, position))
            start = position + len(line) + 1
        position += len(line) + 1
    spans.append((start, len(body)))
    return spans


def _legacy_fences(text: str) -> list[tuple[str, str]] | None:
    """Return (language, content) for a segment made only of fenced blocks."""

    fences: list[tuple[str, str]] = []
    language: str | None = None
    lines: list[str] = []
    for line in text.split("\n"):
        if language is None:
            if line.startswith("```"):
                language, lines = line[3:].strip(), []
            elif line.strip():
                return None
        elif line.rstrip() == "```":
            # Indented fences are diff context or nested Markdown, not the close.
            fences.append((language, "\n".join(lines)))
            language = None
        else:
            lines.append(line)
    return fences if fences and language is None else None


def _legacy_rendering(text: str) -> list[_LegacyCall]:
    """Calls proven by one Cursor-style rendered segment; empty for prose."""

    if not text or text.startswith("<think"):
        return []
    if text.startswith("<details"):
        summary = re.search(r"<summary>(?P<text>.*?)</summary>", text, re.DOTALL)
        if summary is None:
            return []
        visible = " ".join(
            html.unescape(re.sub(r"<[^>]+>", " ", summary.group("text"))).split()
        )
        if visible.startswith("Thought Process"):
            return []
        body = text[summary.end() :]
        body = re.sub(r"</details>\s*\Z", "", body.strip()).strip()
        # Newer exports name the tool inside the summary: "Tool use: **x** • Read file: p".
        named = re.match(r"Tool use: \*\*(?P<name>[\w.-]+)\*\*\s*(?:•\s*(?P<rest>.*))?$", visible)
        if named is not None:
            visible = (named.group("rest") or "").strip()
        for pattern, name, key in _LEGACY_SUMMARIES:
            match = pattern.match(visible)
            if match is None:
                continue
            tool = named.group("name") if named else name
            rendered = parse_rendered_parts(tool, visible, body)
            arguments = rendered.arguments or None
            if key == "path" and not arguments:
                arguments = {"path": match.group("path").strip().strip("`\"'")}
            elif key == "query":
                quoted = _LEGACY_QUOTED.search(visible)
                arguments = {"query": quoted.group("value")} if quoted else None
            return [(tool, arguments, rendered.output, rendered.status, rendered.request_complete)]
        if named is not None:
            rendered = parse_rendered_parts(named.group("name"), visible, body)
            return [(named.group("name"), rendered.arguments or None, rendered.output,
                     rendered.status, rendered.request_complete)]
        # Any other collapsible block is prose.
        return []
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if lines and all(line.startswith("Read file:") for line in lines):
        calls: list[_LegacyCall] = []
        for line in lines:
            target = line[len("Read file:") :].strip().strip("`\"'")
            arguments = {"path": target} if target and target != "undefined" else None
            calls.append(("read_file", arguments, None, "unknown", False))
        return calls
    fences = _legacy_fences(text)
    if fences:
        language, content = fences[0]
        rest = "\n".join(item[1] for item in fences[1:]) or None
        if language == "diff":
            return [("edit_file", None, "\n".join(item[1] for item in fences), "unknown", False)]
        if language.casefold() in _LEGACY_SHELL_FENCES:
            return [("run_terminal_cmd", {"command": content.strip()}, rest, "unknown", True)]
        return []
    # A diff cut short (never closed) is still a rendered edit; its text is
    # kept verbatim as the result. Shell segments whose output fences cannot
    # be parsed strictly are left as text: command output may itself contain
    # fence lines, so what was executed cannot be told from prose.
    first = text.split("\n", 1)
    language = first[0][3:].strip().casefold() if first[0].startswith("```") else None
    rest_lines = first[1].split("\n") if len(first) > 1 else []
    if language == "diff" and not any(line.rstrip() == "```" for line in rest_lines):
        return [("edit_file", None, first[1] if len(first) > 1 else None, "unknown", False)]
    # A failure notice is one line, optionally followed by a list of suggestions.
    if lines and all(line.startswith("- ") for line in lines[1:]):
        for pattern, name in _LEGACY_FAILURES:
            match = pattern.match(lines[0])
            if match is not None:
                name = match.groupdict().get("name") or name
                return [(name, None, "\n".join(lines), "error", False)]
    return []


def _legacy_header_call(name: str, rest: str, body: str) -> _LegacyCall:
    """A "Tool use: **name**" segment: rendered input, then an optional result."""

    rendered = _legacy_rendering(body)
    if len(rendered) == 1:
        _, arguments, result, status, complete = rendered[0]
        return name, arguments, result, status, complete
    parsed = parse_rendered_parts(name, rest.strip(), body)
    return name, parsed.arguments or None, parsed.output, parsed.status, parsed.request_complete


def _specstory_legacy_blocks(body: str) -> list[_SpecStoryBlock]:
    """Tool segments of one turn in an export without <tool-use> markup."""

    blocks: list[_SpecStoryBlock] = []
    # A bare header segment whose outcome is rendered as the next segment's notice.
    open_header: int | None = None
    for seg_start, seg_end in _legacy_segments(body):
        segment = body[seg_start:seg_end]
        filler = _LEGACY_FILLER.match(segment)
        offset = seg_start + (filler.end() if filler else 0)
        text = body[offset:seg_end].rstrip()
        if not text.strip():
            continue
        header = _LEGACY_TOOL_HEADER.match(text)
        if header is not None:
            calls = [
                _legacy_header_call(
                    header.group("name"), header.group("rest"), text[header.end() :].strip()
                )
            ]
        else:
            calls = _legacy_rendering(text)
            if (
                open_header is not None
                and len(calls) == 1
                and calls[0][1] is None
                and calls[0][3] == "error"
            ):
                # The call now spans through the notice, so the notice is its
                # result and not part of the surrounding assistant text.
                header_block = blocks[open_header]
                blocks[open_header] = _SpecStoryBlock(
                    **{
                        **header_block.__dict__,
                        "end": offset + len(text),
                        "body": body[header_block.start : offset + len(text)],
                        "result": calls[0][2],
                        "result_status": "error",
                    }
                )
                open_header = None
                continue
        open_header = None
        if header is not None and calls[0][1] is None and calls[0][2] is None:
            open_header = len(blocks)
        for name, arguments, result, status, complete in calls:
            blocks.append(
                _SpecStoryBlock(
                    start=offset,
                    end=offset + len(text),
                    body=text,
                    tool_name=name,
                    arguments=arguments,
                    result=result,
                    result_status=status,
                    legacy=True,
                    request_complete=complete,
                )
            )
    return blocks


def _raw_specstory_markdown(
    text: str, path: Path, trace_id: str,
    *, discarded_locations: set[tuple[int, int]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    markers = list(_SPECSTORY_TURN.finditer(text))
    if not markers:
        raise BlockedTraceError(
            trace_id, "SpecStory Markdown has no recognized turn markers"
        )
    legacy = _SPECSTORY_TOOL.search(text) is None
    legacy_blocks: dict[int, list[_SpecStoryBlock]] = {}
    messages: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    for message_index, marker in enumerate(markers):
        end = (
            markers[message_index + 1].start()
            if message_index + 1 < len(markers)
            else len(text)
        )
        role = marker.group("role").casefold()
        body = text[marker.end() : end].strip()
        messages.append(
            {
                "index": message_index,
                "role": role,
                "text": body,
                "sidechain": "(sidechain)" in marker.group("meta"),
            }
        )
        if legacy:
            blocks = _specstory_legacy_blocks(body) if role != "user" else []
            legacy_blocks[message_index] = blocks
        else:
            blocks = [_SpecStoryBlock.from_match(m) for m in _SPECSTORY_TOOL.finditer(body)]
        for call_index, block in enumerate(blocks):
            attributes = {
                item.group("key"): item.group("value")
                for item in _TOOL_ATTRIBUTE.finditer(block.attrs)
            }
            calls.append(
                {
                    "message_index": message_index,
                    "call_index": call_index,
                    "original_call_id": None,
                    "tool_name": block.tool_name
                    or attributes.get("name")
                    or attributes.get("type"),
                    "arguments": block.arguments,
                    "source_location": {
                        "turn_index": message_index,
                        "block_index": call_index,
                        "text_start": block.start,
                        "text_end": block.end,
                    },
                }
            )
    return _specstory_raw(
        messages, calls, path, trace_id, legacy_blocks=legacy_blocks if legacy else None,
        discarded_locations=discarded_locations,
    )


def _cline_human_text(text: str) -> str | None:
    task = _CLINE_TASK.search(text)
    if task:
        text = task.group("body")
    text = _CLINE_ENVIRONMENT.sub("", text).strip()
    if not text or _CLINE_PSEUDO.match(text):
        return None
    return text


def _xml_call_id(attributes: str) -> str | None:
    match = re.search(r"(?:call_id|id)=['\"]([^'\"]+)['\"]", attributes)
    return match.group(1) if match else None


def _cline_message_event(
    trace_id: str,
    path: Path,
    record_index: int,
    block_index: int,
    role: str,
    content: str,
    order_key: tuple[int, ...],
) -> dict[str, Any]:
    spec = _message_spec(trace_id, path, record_index, block_index, role, content)
    spec["order_key"] = order_key
    return spec


def _raw_cline(
    api_messages: Sequence[Mapping[str, Any]],
    ui_messages: Sequence[Any],
    path: Path,
    trace_id: str,
    ui_path: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw_calls: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    api_human_texts: set[str] = set()
    ui_human_texts: set[str] = set()
    # In the UI log, "say: text" is the assistant's text except for the task,
    # which comes before the first API request; users speak via user_feedback.
    ui_human_indexes: list[int] = []
    for ui_index, item in enumerate(ui_messages):
        if not isinstance(item, Mapping) or item.get("type") != "say":
            continue
        if item.get("say") == "api_req_started":
            break
        if item.get("say") == "text":
            ui_human_indexes.append(ui_index)
    ui_human_indexes += [
        ui_index
        for ui_index, item in enumerate(ui_messages)
        if isinstance(item, Mapping)
        and item.get("type") == "say"
        and item.get("say") == "user_feedback"
    ]
    for ui_index in ui_human_indexes:
        prompt = _cline_human_text(str(ui_messages[ui_index].get("text") or ""))
        if prompt:
            ui_human_texts.add(prompt)
    # Text-protocol calls of the latest assistant message still awaiting a result.
    pending_calls: list[tuple[tuple[int, int], str]] = []

    def flush_result(result: dict[str, Any] | None) -> None:
        if result is None:
            return
        content = result.pop("text").strip()
        failed = bool(_CLINE_UNEXECUTED_NOTICE.match(content)) or any(
            marker in content for marker in _CLINE_RESULT_ERRORS
        )
        spec = _tool_result_spec(
            path,
            result["record_index"],
            result["block_index"],
            None,
            content,
            True if failed else None,
        )
        spec["order_key"] = (result["record_index"], result["block_index"], 0, 0)
        if result["location"] is not None:
            spec["call_location"] = result["location"]
        events.append(spec)
        for feedback in filter(None, [_CLINE_FEEDBACK.match(content)]):
            prompt = _cline_human_text(feedback.group("body"))
            if not prompt:
                continue
            message = _cline_message_event(
                trace_id,
                path,
                result["record_index"],
                result["block_index"],
                "user",
                prompt,
                (result["record_index"], result["block_index"], 1, feedback.start()),
            )
            message["origin"] = "human"
            api_human_texts.add(prompt)
            events.append(message)

    for record_index, record in enumerate(api_messages):
        role = str(record.get("role") or "unknown")
        content = record.get("content")
        blocks = (
            content
            if isinstance(content, list)
            else ([{"type": "text", "text": content}] if content else [])
        )
        call_index = 0
        if role == "assistant":
            pending_calls = []
            batch_id = f"{trace_id}-cline-response-{record_index}"
        open_result: dict[str, Any] | None = None
        for block_index, block in enumerate(blocks):
            if not isinstance(block, Mapping):
                continue
            block_type = block.get("type")
            if block_type == "tool_result":
                events.append(
                    _tool_result_spec(
                        path,
                        record_index,
                        block_index,
                        block.get("tool_use_id"),
                        block.get("content"),
                        block.get("is_error"),
                    )
                )
                continue
            if block_type == "tool_use" and role == "assistant":
                call_location = (record_index, call_index)
                raw_calls.append(
                    {
                        "message_index": record_index,
                        "call_index": call_index,
                        "original_call_id": block.get("id"),
                        "tool_name": block.get("name"),
                        "arguments": block.get("input"),
                        "batch_id": batch_id,
                        "source_location": {
                            "record_index": record_index,
                            "block_index": block_index,
                        },
                    }
                )
                events.append(
                    {
                        "kind": "tool_call",
                        "order_key": (record_index, block_index, 1, call_index),
                        "call_location": call_location,
                        "batch_id": batch_id,
                        "original_call_id": _text(block.get("id")),
                        "source_ref": _source(
                            path, record_index=record_index, block_index=block_index
                        ),
                    }
                )
                call_index += 1
                continue

            if block_type != "text" or not isinstance(block.get("text"), str):
                continue
            text = block["text"]
            if role == "user":
                notice = _CLINE_UNEXECUTED_NOTICE.match(text)
                if notice is not None:
                    flush_result(open_result)
                    open_result = None
                    name = notice.group("name") or notice.group("skipped_name")
                    chosen = next((item for item in pending_calls if item[1] == name), None)
                    if chosen is not None:
                        pending_calls.remove(chosen)
                    flush_result({
                        "record_index": record_index,
                        "block_index": block_index,
                        "location": chosen[0] if chosen else None,
                        "text": text,
                    })
                    continue
                header = _CLINE_RESULT_HEADER.match(text)
                if header is not None:
                    flush_result(open_result)
                    name = header.group("name")
                    chosen = next((item for item in pending_calls if item[1] == name), None)
                    if chosen is not None:
                        pending_calls.remove(chosen)
                    open_result = {
                        "record_index": record_index,
                        "block_index": block_index,
                        "location": chosen[0] if chosen else None,
                        "text": text[header.end() :],
                    }
                    continue
                if open_result is not None:
                    remainder = _CLINE_ENVIRONMENT.sub("", text).strip()
                    if remainder:
                        open_result["text"] += "\n" + remainder
                    continue
                tool_output = _CLINE_TOOL_OUTPUT.match(text)
                if tool_output:
                    events.append(
                        _tool_result_spec(
                            path,
                            record_index,
                            block_index,
                            _xml_call_id(tool_output.group("attrs")),
                            text,
                            None,
                        )
                    )
                    continue
                if _CLINE_TASK_RESUMPTION.match(text):
                    instructions = _CLINE_USER_MESSAGE.search(text)
                    if instructions is not None:
                        prompt = _cline_human_text(instructions.group("body"))
                        if prompt:
                            spec = _cline_message_event(
                                trace_id,
                                path,
                                record_index,
                                block_index,
                                "user",
                                prompt,
                                (record_index, block_index, 0, 0),
                            )
                            spec["origin"] = "human"
                            spec["source_ref"]["task_resumption"] = True
                            spec["number_after_existing"] = True
                            api_human_texts.add(prompt)
                            events.append(spec)
                        continue
                prompt = _cline_human_text(text)
                if prompt:
                    confirmed_human = bool(_CLINE_TASK.search(text)) or (
                        prompt in ui_human_texts
                    )
                    spec = _cline_message_event(
                        trace_id,
                        path,
                        record_index,
                        block_index,
                        "user",
                        prompt,
                        (record_index, block_index, 0, 0),
                    )
                    spec["origin"] = "human" if confirmed_human else "client"
                    if confirmed_human:
                        api_human_texts.add(prompt)
                    events.append(spec)
                continue
            if role != "assistant":
                events.append(
                    _cline_message_event(
                        trace_id,
                        path,
                        record_index,
                        block_index,
                        role,
                        text,
                        (record_index, block_index, 0, 0),
                    )
                )
                continue

            matches = [
                match
                for match in _CLINE_XML.finditer(text)
                if match.group("name") not in _CLINE_NONTOOLS
            ]
            for start in _CLINE_TOOL_START.finditer(text):
                if any(match.start() <= start.start() < match.end() for match in matches):
                    continue
                if f"</{start.group('name')}>" in text[start.end():]:
                    continue
                interrupted = _CLINE_INTERRUPTED.search(text, start.end())
                end = interrupted.start() if interrupted else len(text)
                truncated = _CLINE_TRUNCATED_TOOL.match(text, start.start(), end)
                matches = [match for match in matches if match.start() < start.start()]
                matches.append(truncated)
                break
            cursor = 0
            for match_index, match in enumerate(matches):
                prefix = text[cursor : match.start()]
                if prefix.strip():
                    events.append(
                        _cline_message_event(
                            trace_id,
                            path,
                            record_index,
                            block_index,
                            "assistant",
                            prefix,
                            (record_index, block_index, cursor, 0),
                        )
                    )
                call_location = (record_index, call_index)
                call_id = _xml_call_id(match.group("attrs"))
                raw_calls.append(
                    {
                        "message_index": record_index,
                        "call_index": call_index,
                        "original_call_id": call_id,
                        "tool_name": match.group("name"),
                        "arguments": match.group(0),
                        "batch_id": batch_id,
                        "source_location": {
                            "record_index": record_index,
                            "block_index": block_index,
                            "text_start": match.start(),
                            "text_end": match.end(),
                        },
                    }
                )
                events.append(
                    {
                        "kind": "tool_call",
                        "order_key": (record_index, block_index, match.start(), 1),
                        "call_location": call_location,
                        "batch_id": batch_id,
                        "original_call_id": call_id,
                        "result_status": "missing",
                        "source_ref": _source(
                            path,
                            record_index=record_index,
                            block_index=block_index,
                            text_start=match.start(),
                            text_end=match.end(),
                        ),
                    }
                )
                pending_calls.append((call_location, match.group("name")))
                call_index += 1
                cursor = match.end()
            suffix = text[cursor:]
            if suffix.strip():
                events.append(
                    _cline_message_event(
                        trace_id,
                        path,
                        record_index,
                        block_index,
                        "assistant",
                        suffix,
                        (record_index, block_index, cursor, 0),
                    )
                )
        flush_result(open_result)

    api_has_task = any(
        isinstance(block, Mapping)
        and isinstance(block.get("text"), str)
        and _CLINE_TASK.search(block["text"])
        for record in api_messages
        if record.get("role") == "user" and isinstance(record.get("content"), list)
        for block in record["content"]
    )
    # With numeric ts on every API record and the UI entry, a UI-only user
    # message keeps its place before the first later API record instead of the
    # tail; otherwise the record order is the only available position.
    api_ts = [record.get("ts") for record in api_messages]
    api_timed = all(
        isinstance(ts, (int, float)) and not isinstance(ts, bool) for ts in api_ts
    )

    def ui_user_order(ui_index: int, ui_ts: Any) -> tuple[int, int, int, int] | None:
        if (
            not api_timed
            or not isinstance(ui_ts, (int, float))
            or isinstance(ui_ts, bool)
        ):
            return None
        for record_index, ts in enumerate(api_ts):
            if ts > ui_ts:
                return (record_index, -1, 0, ui_index)
        return None

    for ui_index in ui_human_indexes:
        item = ui_messages[ui_index]
        if api_has_task and item.get("say") == "text":
            continue
        prompt = _cline_human_text(str(item.get("text") or ""))
        if not prompt or prompt in api_human_texts:
            continue
        ui_order = ui_user_order(ui_index, item.get("ts"))
        moved = ui_order is not None
        if ui_order is None:
            ui_order = (len(api_messages) + ui_index, 0, 0, ui_index)
        events.append(
            {
                "kind": "message",
                "order_key": ui_order,
                "role": "user",
                "origin": "human",
                "content": prompt,
                "timestamp": _text(item.get("ts")),
                "source_ref": _source(ui_path or path, ui_message_index=ui_index),
                # The tail keeps the numbering it already had; a mid-trace
                # placement must not renumber the events around it.
                **({"number_after_existing": True} if moved else {}),
            }
        )
        api_human_texts.add(prompt)
    # Trimmed requests leave no marker in the API history. While the roles
    # alternate one user one assistant, requests the UI logged between two
    # adjacent records beyond the expected one (none after a user record, one
    # after an assistant record) were deleted with their history.
    roles = [str(record.get("role") or "") for record in api_messages]
    if api_timed and roles and all(
        role in {"user", "assistant"} for role in roles
    ) and all(roles[k] != roles[k + 1] for k in range(len(roles) - 1)):
        request_ts = [
            item.get("ts")
            for item in ui_messages
            if isinstance(item, Mapping) and item.get("say") == "api_req_started"
        ]
        for k in range(len(api_messages) - 1):
            expected = 0 if roles[k] == "user" else 1
            deleted = sum(
                1
                for ts in request_ts
                if isinstance(ts, (int, float))
                and not isinstance(ts, bool)
                and api_ts[k] < ts < api_ts[k + 1]
            ) - expected
            if deleted > 0:
                events.append(
                    {
                        "kind": "context_reset",
                        "order_key": (k + 1, -1, 1, 0),
                        "content": None,
                        "source_ref": _source(
                            path,
                            record_index=k + 1,
                            history_deleted=True,
                            deleted_api_requests=deleted,
                        ),
                        "number_after_existing": True,
                    }
                )
    mark_visible_text(events, "cline")
    first_calls = {}
    for event in events:
        if event["kind"] == "tool_call":
            order = event["order_key"]
            first_calls.setdefault(order[0], order)
    for event in events:
        if event["kind"] == "message" and event.get("role") == "assistant":
            order = event["order_key"]
            if order[0] in first_calls and order > first_calls[order[0]]:
                event["visible_text"] = None
    return raw_calls, events


def _load_cline_ui_messages(
    trace_row: Any, raw_root: Path, api_path: Path, trace_id: str
) -> tuple[list[Any], Path | None]:
    ui_ref = _text(_value(trace_row, "ui_ref"))
    ui_path = (
        _raw_path(raw_root, ui_ref)
        if ui_ref
        else api_path.with_name("ui_messages.json")
        if api_path.name == "api_conversation_history.json"
        else None
    )
    if ui_path is None:
        return [], None
    if not ui_path.is_file():
        if ui_ref:
            raise BlockedTraceError(trace_id, f"Cline UI source is missing: {ui_path}")
        return [], None
    raw = ui_path.read_bytes()
    expected_hash = str(_value(trace_row, "ui_sha256", "") or "").strip().casefold()
    actual_hash = hashlib.sha256(raw).hexdigest()
    if expected_hash and expected_hash != actual_hash:
        raise ValueError(
            f"Cline UI source SHA-256 changed: expected {expected_hash}, got {actual_hash}"
        )
    try:
        messages = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BlockedTraceError(
            trace_id, f"invalid Cline UI messages file: {ui_path}"
        ) from exc
    if not isinstance(messages, list):
        raise BlockedTraceError(
            trace_id, f"Cline UI messages are not a list: {ui_path}"
        )
    return messages, ui_path


def _read_sidecar(raw_root: Path, reference: Any) -> tuple[str | None, str | None]:
    ref = _text(reference)
    if not ref or ref in {"inline", "missing"}:
        return None, None
    path = _raw_path(raw_root, ref)
    if not path.is_file():
        return None, str(path)
    return path.read_text(encoding="utf-8"), str(path)


def _tau_result_status(
    result: Mapping[str, Any],
    content: Any,
    *,
    codex: bool,
) -> tuple[str, str]:
    status_value = result.get("status")
    if status_value is None:
        status_value = result.get("terminal_status", result.get("process_status"))
    if status_value is None and "is_error" in result:
        status_value = result.get("is_error")
    if status_value is None and "exit_code" in result:
        status_value = _exit_code_status(result.get("exit_code"))
    status = _result_status(status_value, codex=codex)

    result_status = result.get("result_status")
    if result_status is None:
        normalized_result_status = "complete" if content is not None else "missing"
    else:
        normalized_result_status = str(result_status).strip().casefold()
        if not normalized_result_status:
            normalized_result_status = "complete" if content is not None else "missing"
    return status, normalized_result_status


def _tau_source_ref(
    path: Path, result: Mapping[str, Any], message_index: int
) -> dict[str, Any]:
    location = result.get("source_ref", result.get("source_location"))
    if isinstance(location, Mapping):
        source = dict(location)
        source.setdefault("path", str(path))
        source.setdefault("record_index", message_index)
        return source
    return _source(path, record_index=message_index)


def _tau_raw(
    document: Mapping[str, Any],
    path: Path,
    raw_root: Path,
    trace_id: str,
    dialect: str,
    *, discarded_locations: set[tuple[int, int]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if dialect == "specstory":
        messages = [
            row for row in (document.get("messages") or ()) if isinstance(row, Mapping)
        ]
        calls = [
            row for row in (document.get("calls") or ()) if isinstance(row, Mapping)
        ]
        return _specstory_raw(
            messages,
            calls,
            path,
            trace_id,
            raw_root=raw_root,
            discarded_locations=discarded_locations,
            result_rows=tuple(
                row
                for row in (document.get("results") or ())
                if isinstance(row, Mapping)
            ),
        )

    raw_calls: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    for message in document.get("messages") or ():
        if not isinstance(message, Mapping):
            continue
        try:
            message_index = int(message["index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Tau trace {trace_id!r} has a message without a valid index"
            ) from exc
        role = str(message.get("role") or "unknown")
        events.append(
            _message_spec(
                trace_id,
                path,
                message_index,
                0,
                "assistant" if role == "agent" else role,
                message.get("text"),
            )
        )

    tau_calls = document.get("calls") or ()
    for call in tau_calls:
        if not isinstance(call, Mapping):
            continue
        try:
            message_index = int(call["message_index"])
            call_index = int(call["call_index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Tau trace {trace_id!r} has a call without valid coordinates"
            ) from exc
        arguments = call.get("arguments")
        argument_ref = call.get("arguments_ref")
        sidecar_path = None
        if argument_ref not in {None, "inline", "missing"}:
            sidecar, sidecar_path = _read_sidecar(raw_root, argument_ref)
            if sidecar is not None:
                arguments = sidecar
            else:
                arguments = None
        raw_calls.append(
            {
                "message_index": message_index,
                "call_index": call_index,
                "original_call_id": call.get("original_call_id"),
                "tool_name": call.get("tool_name"),
                "arguments": arguments,
                "source_location": {
                    "record_index": message_index,
                    "call_index": call_index,
                    **({"arguments_path": sidecar_path} if sidecar_path else {}),
                },
            }
        )
        events.append(
            {
                "kind": "tool_call",
                "order_key": (message_index, call_index + 1, 1),
                "call_location": (message_index, call_index),
                "original_call_id": _text(call.get("original_call_id")),
                "source_ref": _source(
                    path, record_index=message_index, call_index=call_index
                ),
            }
        )

    result_rows = [
        row for row in (document.get("results") or ()) if isinstance(row, Mapping)
    ]
    call_rows_by_id: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for call in tau_calls:
        if isinstance(call, Mapping) and _text(call.get("original_call_id")):
            call_rows_by_id[str(call["original_call_id"])].append(call)
    result_counts = Counter(_text(row.get("original_call_id")) for row in result_rows)
    for result in result_rows:
        original_id = _text(result.get("original_call_id"))
        try:
            message_index = int(result["message_index"])
        except (KeyError, TypeError, ValueError):
            continue
        content = result.get("output")
        matching_calls = call_rows_by_id.get(original_id or "", ())
        if (
            original_id
            and len(matching_calls) == 1
            and result_counts.get(original_id) == 1
        ):
            call_row = matching_calls[0]
            result_ref = call_row.get("result_ref")
            sidecar, _ = _read_sidecar(raw_root, result_ref)
            if sidecar is not None:
                content = sidecar
            elif result_ref == "inline" and call_row.get("result_inline") is not None:
                content = call_row.get("result_inline")
        status, result_status = _tau_result_status(
            result,
            content,
            codex=dialect == "codex",
        )
        events.append(
            {
                "kind": "tool_result",
                "order_key": (message_index, 0, 2),
                "original_call_id": original_id,
                "content": _content_text(content),
                "status": status,
                "result_status": result_status,
                "source_ref": _tau_source_ref(path, result, message_index),
            }
        )
    return raw_calls, events


def load_github_trace(
    trace_row: Any,
    profile_calls: Sequence[PendingCall | Mapping[str, Any]],
    raw_root: str | Path,
) -> TraceBundle:
    """Load one explicitly typed GitHub trace and preserve its indexed calls.

    A direct Claude/Codex JSONL file is replayed as complete source data. The
    intermediate Tau JSON extraction is accepted as a fallback, but is always
    marked partial because it omits source lifecycle and block details.
    """

    trace_id = str(_value(trace_row, "trace_id") or "").strip()
    if not trace_id:
        raise ValueError("GitHub trace rows require a non-empty trace_id")
    source = str(_value(trace_row, "source", "github") or "").strip().casefold()
    if source != "github":
        raise ValueError(f"trace {trace_id!r} is not a GitHub trace")
    raw_ref = str(_value(trace_row, "raw_ref", "") or "").strip()
    if not raw_ref:
        raise ValueError(f"GitHub trace {trace_id!r} has no raw_ref")
    path = _raw_path(raw_root, raw_ref)
    if not path.is_file():
        raise BlockedTraceError(trace_id, f"raw source is missing: {path}")
    raw_bytes = path.read_bytes()
    raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    expected_hash = str(_value(trace_row, "raw_sha256", "") or "").strip().casefold()
    if expected_hash and expected_hash != raw_sha256:
        raise ValueError(
            f"trace {trace_id!r} raw source SHA-256 changed: "
            f"expected {expected_hash}, got {raw_sha256}"
        )

    row_dialect = _normalize_dialect(_value(trace_row, "dialect"))
    try:
        whole_document = json.loads(raw_bytes.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        whole_document = None
    is_tau = (
        isinstance(whole_document, Mapping)
        and isinstance(whole_document.get("trace_id"), str)
        and isinstance(whole_document.get("messages"), list)
        and isinstance(whole_document.get("calls"), list)
        and isinstance(whole_document.get("dialect"), str)
    )

    if (
        isinstance(whole_document, Mapping)
        and whole_document.get("trace_id") == trace_id
        and whole_document.get("error")
        and not is_tau
    ):
        raise BlockedTraceError(trace_id, str(whole_document.get("error")))

    discarded_locations: set[tuple[int, int]] = set()
    pi_header_cwd: str | None = None
    if is_tau:
        embedded_dialect = _normalize_dialect(whole_document.get("dialect"))
        if embedded_dialect is None:
            raise ValueError(
                f"GitHub trace {trace_id!r} has unsupported explicit Tau dialect "
                f"{whole_document.get('dialect')!r}"
            )
        if row_dialect is not None and row_dialect != embedded_dialect:
            raise ValueError(f"GitHub trace {trace_id!r} profile/Tau dialect mismatch")
        dialect_label = str(whole_document.get("dialect")).strip()
        if whole_document.get("trace_id") != trace_id:
            raise ValueError(f"GitHub Tau document trace_id differs for {trace_id!r}")
        raw_calls, event_specs = _tau_raw(
            whole_document, path, Path(raw_root), trace_id, embedded_dialect,
            discarded_locations=discarded_locations,
        )
        tau_status = "partial"
    else:
        if row_dialect is None:
            raise ValueError(
                f"GitHub trace {trace_id!r} requires an explicit supported dialect; "
                "the channel name does not identify Claude or Codex"
            )
        dialect_format = row_dialect
        dialect_label = str(_value(trace_row, "dialect") or "").strip()
        if dialect_format == "specstory":
            try:
                markdown = raw_bytes.decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                raise BlockedTraceError(
                    trace_id, "SpecStory Markdown is not UTF-8"
                ) from exc
            raw_calls, event_specs = _raw_specstory_markdown(
                markdown, path, trace_id, discarded_locations=discarded_locations
            )
            tau_status = "complete"
        elif dialect_format == "cline" and isinstance(whole_document, Mapping):
            api_messages = whole_document.get("api_conversation_history")
            ui_messages = whole_document.get("ui_messages")
            if ui_messages is None:
                ui_messages = []
            if not isinstance(api_messages, list) or not isinstance(ui_messages, list):
                raise BlockedTraceError(
                    trace_id, "Cline paired document requires API and UI message lists"
                )
            if any(not isinstance(record, Mapping) for record in api_messages):
                raise BlockedTraceError(
                    trace_id, "Cline API history contains a non-object message"
                )
            raw_calls, event_specs = _raw_cline(
                api_messages, ui_messages, path, trace_id
            )
            tau_status = "partial"
        elif dialect_format == "opencode":
            # One JSON document (whole_document stays None when the file is
            # not JSON at all); _raw_opencode blocks on either shape.
            raw_calls, event_specs = _raw_opencode(whole_document, path, trace_id)
            tau_status = "complete"
        elif dialect_format == "cline" and isinstance(whole_document, list):
            if any(not isinstance(record, Mapping) for record in whole_document):
                raise BlockedTraceError(
                    trace_id, "Cline API history contains a non-object message"
                )
            ui_messages, ui_path = _load_cline_ui_messages(
                trace_row, Path(raw_root), path, trace_id
            )
            raw_calls, event_specs = _raw_cline(
                whole_document, ui_messages, path, trace_id, ui_path
            )
            tau_status = "partial"
        else:
            records: list[Mapping[str, Any]] = []
            for record_index, line in enumerate(raw_bytes.splitlines()):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line.decode("utf-8-sig"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError(
                        f"GitHub trace {trace_id!r} record {record_index} is invalid JSON"
                    ) from exc
                if not isinstance(record, Mapping):
                    raise TypeError(
                        f"GitHub trace {trace_id!r} record {record_index} must be an object"
                    )
                records.append(record)
            if dialect_format == "claude":
                raw_calls, event_specs = _raw_claude(records, path, trace_id)
            elif dialect_format == "codex":
                raw_calls, event_specs = _raw_codex(records, path, trace_id)
            elif dialect_format == "pi":
                raw_calls, event_specs = _raw_pi(records, path, trace_id)
                pi_header_cwd = _pi_session_cwd(records)
            elif dialect_format == "antigravity":
                raw_calls, event_specs = _raw_antigravity(records, path, trace_id)
            elif dialect_format == "copilot_cli":
                raw_calls, event_specs = _raw_copilot_cli(records, path, trace_id)
            elif dialect_format == "cline":
                ui_messages, ui_path = _load_cline_ui_messages(
                    trace_row, Path(raw_root), path, trace_id
                )
                raw_calls, event_specs = _raw_cline(
                    records, ui_messages, path, trace_id, ui_path
                )
            else:
                raise ValueError(
                    f"GitHub trace {trace_id!r} has unsupported raw dialect"
                )
            tau_status = "partial" if dialect_format == "cline" else "complete"

    if discarded_locations:
        profile_calls = [
            row for row in profile_calls
            if _profile_call_parts(row)[0] != trace_id
            or (_profile_call_parts(row)[2], _profile_call_parts(row)[3]) not in discarded_locations
        ]
    bundle = _finalize(
        trace_row=trace_row,
        path=path,
        raw_sha256=raw_sha256,
        raw_calls=raw_calls,
        event_specs=event_specs,
        profile_calls=profile_calls,
        dialect=dialect_label,
        tau_status=tau_status,
    )
    if pi_header_cwd is not None and bundle.cwd is None:
        bundle = replace(bundle, cwd=pi_header_cwd)
    return bundle
