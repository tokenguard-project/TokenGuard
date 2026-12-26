"""Frozen profile inputs and ordered, annotation-free replay events."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .visibility import agent_visible_text

from src.engine.modeling.observation.records import ArgumentStatus, EventKind, PendingCall, ReplayEvent, TraceBundle


def _selected_value(value: Any, *, trace_id: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized == "true":
            return True
        if normalized == "false":
            return False
    raise ValueError(
        f"trace {trace_id!r} has invalid selected value {value!r}; "
        "expected true or false"
    )


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text != "" else None


def _parse_index(value: Any, *, field_name: str, call_id: str) -> int:
    try:
        index = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"call {call_id!r} has invalid {field_name}") from exc
    if index < 0:
        raise ValueError(f"call {call_id!r} has negative {field_name}")
    return index


def _decode_arguments(value: Any) -> tuple[str | None, Any, ArgumentStatus]:
    if value is None:
        return None, None, "missing"
    raw = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return raw, None, "invalid_json"
    return raw, parsed, "valid"


def _call_from_row(
    row: Mapping[str, Any], *, source_ref: Mapping[str, Any]
) -> PendingCall:
    trace_id = str(row.get("trace_id") or "").strip()
    call_id = str(row.get("call_id") or "").strip()
    if not trace_id or not call_id:
        raise ValueError("calls.jsonl rows require non-empty trace_id and call_id")

    raw_arguments = row.get("arguments_raw", row.get("arguments"))
    arguments_raw, arguments, argument_status = _decode_arguments(raw_arguments)
    return PendingCall(
        trace_id=trace_id,
        call_id=call_id,
        original_call_id=_optional_text(row.get("original_call_id")),
        message_index=_parse_index(
            row.get("message_index"), field_name="message_index", call_id=call_id
        ),
        call_index=_parse_index(
            row.get("call_index"), field_name="call_index", call_id=call_id
        ),
        tool_name_raw=_optional_text(row.get("tool_name_raw", row.get("tool_name"))),
        arguments_raw=arguments_raw,
        arguments=arguments,
        argument_status=argument_status,
        source_ref=dict(source_ref),
        batch_id=_optional_text(row.get("batch_id")),
        request_complete=row.get("request_complete"),
    )


def _raw_path(profile_dir: Path, raw_ref: str) -> Path:
    path = Path(raw_ref)
    return path if path.is_absolute() else profile_dir / path


def _raw_status(profile_dir: Path, trace: TraceBundle) -> str:
    if not trace.raw_ref:
        return "unavailable"
    if " total_index=" in trace.raw_ref:
        return "unverified"
    path = _raw_path(profile_dir, trace.raw_ref)
    if not path.is_file():
        return "missing"
    if not trace.raw_sha256:
        return "unverified"
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = trace.raw_sha256.casefold()
    if actual != expected:
        raise ValueError(
            f"trace {trace.trace_id!r} raw source SHA-256 changed: "
            f"expected {expected}, got {actual}"
        )
    return "verified"


def load_profile(profile_dir: str | Path) -> tuple[TraceBundle, ...]:
    """Load the frozen traces.csv and calls.jsonl profile contract.

    Input fields are copied through an explicit allowlist. Annotation columns
    such as screening reasons and final labels never enter events or calls.
    """

    root = Path(profile_dir)
    traces_path = root / "traces.csv"
    calls_path = root / "calls.jsonl"
    if not traces_path.is_file() or not calls_path.is_file():
        missing = [
            str(path.name) for path in (traces_path, calls_path) if not path.is_file()
        ]
        raise FileNotFoundError(
            f"profile is missing required input(s): {', '.join(missing)}"
        )

    trace_rows: list[dict[str, str]] = []
    with traces_path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"trace_id", "selected"}.issubset(
            reader.fieldnames
        ):
            raise ValueError("traces.csv requires trace_id and selected columns")
        trace_rows.extend(reader)

    traces: dict[str, TraceBundle] = {}
    for row_number, row in enumerate(trace_rows, start=2):
        trace_id = str(row.get("trace_id") or "").strip()
        if not trace_id:
            raise ValueError(f"traces.csv row {row_number} has an empty trace_id")
        if trace_id in traces:
            raise ValueError(f"traces.csv contains duplicate trace_id {trace_id!r}")
        raw_sha256 = str(row.get("raw_sha256") or "").strip()
        if raw_sha256 and (
            len(raw_sha256) != 64
            or any(
                character not in "0123456789abcdefABCDEF" for character in raw_sha256
            )
        ):
            raise ValueError(f"trace {trace_id!r} has invalid raw_sha256")
        raw_ref = str(row.get("raw_ref") or "").strip()
        tool_schema_raw = row.get("tool_schema")
        tool_schema = None
        if tool_schema_raw:
            try:
                tool_schema = json.loads(tool_schema_raw)
            except json.JSONDecodeError:
                tool_schema = tool_schema_raw
        traces[trace_id] = TraceBundle(
            trace_id=trace_id,
            task_id=str(row.get("task_id") or ""),
            source=str(row.get("source") or ""),
            channel=str(row.get("channel") or ""),
            dialect=str(row.get("dialect") or ""),
            raw_ref=raw_ref,
            raw_sha256=raw_sha256,
            source_raw_ref=str(row.get("source_raw_ref") or row.get("source_ref") or ""),
            source_raw_sha256=str(row.get("source_raw_sha256") or ""),
            selected=_selected_value(row.get("selected"), trace_id=trace_id),
            tau_status=str(row.get("tau_status") or "unknown"),
            cwd=_optional_text(row.get("cwd")),
            path_platform=_optional_text(row.get("path_platform")),
            tool_schema=tool_schema,
        )

    calls_by_trace: dict[str, list[PendingCall]] = {trace_id: [] for trace_id in traces}
    seen_call_ids: set[str] = set()
    with calls_path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"calls.jsonl line {line_number} is invalid JSON"
                ) from exc
            if not isinstance(row, Mapping):
                raise ValueError(  # noqa: TRY004 - preserve the profile parser's ValueError contract
                    f"calls.jsonl line {line_number} must be an object"
                )
            call = _call_from_row(
                row,
                source_ref={"path": str(calls_path), "line": line_number},
            )
            if call.call_id in seen_call_ids:
                raise ValueError(f"duplicate call_id {call.call_id!r}")
            seen_call_ids.add(call.call_id)
            if call.trace_id not in traces:
                raise ValueError(
                    f"calls.jsonl line {line_number} references unknown trace "
                    f"{call.trace_id!r}"
                )
            calls_by_trace[call.trace_id].append(call)

    bundles: list[TraceBundle] = []
    for trace_id, trace in traces.items():
        calls = tuple(calls_by_trace[trace_id])
        bundle = TraceBundle(**{**trace.__dict__, "calls": calls})
        validate_call_index(bundle, calls)
        bundle = TraceBundle(
            **{**bundle.__dict__, "raw_status": _raw_status(root, bundle)}
        )
        bundles.append(bundle)
    return tuple(bundles)


def _profile_call_identity(row: PendingCall | Mapping[str, Any]) -> tuple[str, str]:
    if isinstance(row, PendingCall):
        trace_id, call_id = row.trace_id, row.call_id
    else:
        trace_id = str(row.get("trace_id") or "").strip()
        call_id = str(row.get("call_id") or "").strip()
    if not trace_id or not call_id:
        raise ValueError("profile calls require non-empty trace_id and call_id")
    return trace_id, call_id


def validate_call_index(
    trace: TraceBundle,
    profile_calls: Sequence[PendingCall | Mapping[str, Any]],
) -> None:
    """Require exact, ordered call identity and valid event references."""

    trace_call_ids = [call.call_id for call in trace.calls]
    if any(call.trace_id != trace.trace_id for call in trace.calls):
        raise ValueError(f"trace {trace.trace_id!r} contains a call from another trace")
    if len(trace_call_ids) != len(set(trace_call_ids)):
        raise ValueError(f"trace {trace.trace_id!r} contains duplicate call_id")
    locations = [(call.message_index, call.call_index) for call in trace.calls]
    if len(locations) != len(set(locations)):
        raise ValueError(f"trace {trace.trace_id!r} contains duplicate call location")

    expected: list[str] = []
    for row in profile_calls:
        row_trace_id, call_id = _profile_call_identity(row)
        if row_trace_id == trace.trace_id:
            expected.append(call_id)
    if len(expected) != len(set(expected)):
        raise ValueError(
            f"profile contains duplicate call_id for trace {trace.trace_id!r}"
        )
    if trace_call_ids != expected:
        missing = [call_id for call_id in expected if call_id not in trace_call_ids]
        extra = [call_id for call_id in trace_call_ids if call_id not in expected]
        raise ValueError(
            f"trace {trace.trace_id!r} call set/order differs from profile index; "
            f"missing={missing}, extra={extra}"
        )

    event_ids: set[str] = set()
    event_call_ids: list[str] = []
    call_id_set = set(trace_call_ids)
    for event in trace.events:
        if event.trace_id != trace.trace_id:
            raise ValueError(
                f"trace {trace.trace_id!r} contains an event from another trace"
            )
        if not event.event_id or event.event_id in event_ids:
            raise ValueError(
                f"trace {trace.trace_id!r} contains duplicate or empty event_id"
            )
        event_ids.add(event.event_id)
        if event.kind in {"tool_call", "tool_result"} and event.call_id:
            if event.call_id not in call_id_set:
                raise ValueError(
                    f"trace {trace.trace_id!r} has dangling call reference "
                    f"{event.call_id!r}"
                )
        elif event.kind == "tool_call":
            raise ValueError(
                f"trace {trace.trace_id!r} has a tool_call without call_id"
            )
        if event.kind == "tool_call" and event.call_id:
            event_call_ids.append(event.call_id)

    if len(event_call_ids) != len(set(event_call_ids)) or (
        trace.events and set(event_call_ids) != call_id_set
    ):
        raise ValueError(f"trace {trace.trace_id!r} event/profile call set differs")


def _normalize_apb_subset(subset: str) -> str:
    normalized = subset.strip().casefold().replace("-", "_")
    if normalized in {"hotpotqa", "apb_hotpotqa"}:
        return "hotpotqa"
    if normalized in {"gaia", "gaia_dev", "apb_gaia", "apb_gaia_dev"}:
        return "gaia_dev"
    if normalized in {"bfcl", "apb_bfcl"}:
        return "bfcl"
    if normalized in {"tau2", "apb_tau2"}:
        return "tau2"
    raise ValueError(f"unsupported APB subset {subset!r}")


def _apb_channel_matches(channel: str, subset: str) -> bool:
    normalized = channel.strip().casefold().replace("-", "_")
    if subset == "hotpotqa":
        return normalized in {"hotpotqa", "apb_hotpotqa"}
    if subset == "gaia_dev":
        return normalized in {"gaia", "gaia_dev", "apb_gaia", "apb_gaia_dev"}
    if subset == "bfcl":
        return normalized in {"bfcl", "apb_bfcl"}
    if subset == "tau2":
        return normalized in {"tau2", "apb_tau2"}
    return False


def _apb_content(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        text_parts: list[str] = []
        for part in value:
            if isinstance(part, Mapping):
                text = part.get("text")
                if isinstance(text, str):
                    text_parts.append(text)
        return "".join(text_parts) if text_parts else None
    if isinstance(value, Mapping):
        text = value.get("text")
        if isinstance(text, str):
            return text
        return json.dumps(value, ensure_ascii=False)
    return str(value)


# APB's runner writes this fixed notice as a user-role message when the model
# answers without calling a tool. The source row carries no separate role or
# origin field, so the exact template is the only structural marker available.
_APB_ENVIRONMENT_NOTICES = frozenset({
    "No effective tool call detected. Please call a tool using the provided schema.",
})

# BFCL records some calls only in the assistant text, one JSON object per tag.
_APB_TEXT_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def _apb_text_call_parts(content: str | None) -> list[dict[str, Any]]:
    """Split one BFCL assistant text into calls; an unreadable block is kept."""
    calls: list[dict[str, Any]] = []
    for segment in _APB_TEXT_CALL.findall(content or ""):
        text = segment.strip()
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            payload = None
        if not isinstance(payload, Mapping) or _optional_text(payload.get("name")) is None:
            calls.append({"tool_name_raw": None, "arguments_raw": text})
            continue
        arguments = payload.get("arguments")
        if isinstance(arguments, str):
            arguments_raw = arguments
        elif "arguments" in payload:
            arguments_raw = json.dumps(arguments, ensure_ascii=False)
        else:
            arguments_raw = None
        calls.append({
            "tool_name_raw": _optional_text(payload.get("name")),
            "arguments_raw": arguments_raw,
        })
    return calls


def apb_agent_call_rows(
    trace_id: str, messages: Sequence[Any], subset: str
) -> list[dict[str, Any]]:
    """Return the agent's APB calls in source order, with stable call IDs."""
    normalized_subset = _normalize_apb_subset(subset) if subset.strip() else ""
    rows: list[dict[str, Any]] = []
    for message_index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            continue
        role = str(message.get("role") or "unknown")
        # tau2 writes the simulated user's actions as user-role tool calls.
        if normalized_subset == "tau2" and role == "user":
            continue
        tool_calls = message.get("tool_calls") or ()
        if not isinstance(tool_calls, Sequence) or isinstance(tool_calls, (str, bytes)):
            raise ValueError(  # noqa: TRY004 - malformed source rows use ValueError
                f"APB trace {trace_id!r} message {message_index} has invalid tool_calls"
            )
        batch_id = f"{trace_id}-m{message_index:04d}"
        for call_index, raw_call in enumerate(tool_calls):
            if not isinstance(raw_call, Mapping):
                raise ValueError(  # noqa: TRY004 - malformed source rows use ValueError
                    f"APB trace {trace_id!r} message {message_index} "
                    "tool call must be an object"
                )
            function = raw_call.get("function") or {}
            if not isinstance(function, Mapping):
                function = {}
            rows.append({
                "trace_id": trace_id,
                "call_id": f"{trace_id}-m{message_index:04d}c{call_index:02d}",
                "original_call_id": _optional_text(raw_call.get("id")),
                "message_index": message_index,
                "call_index": call_index,
                "tool_name_raw": _optional_text(function.get("name")),
                "arguments_raw": function.get("arguments"),
                "batch_id": batch_id,
            })
        if (
            normalized_subset == "bfcl"
            and role == "assistant"
            and not tool_calls
        ):
            for call_index, text_call in enumerate(
                _apb_text_call_parts(_apb_content(message.get("content")))
            ):
                rows.append({
                    "trace_id": trace_id,
                    "call_id": f"{trace_id}-m{message_index:04d}c{call_index:02d}",
                    "original_call_id": None,
                    "message_index": message_index,
                    "call_index": call_index,
                    "tool_name_raw": text_call["tool_name_raw"],
                    "arguments_raw": text_call["arguments_raw"],
                    "batch_id": batch_id,
                })
    return rows


def _apb_origin(
    role: str,
    message_index: int,
    first_user_index: int | None,
    content: str | None = None,
    subset: str = "",
) -> str:
    if role == "user":
        if content is not None and content.strip() in _APB_ENVIRONMENT_NOTICES:
            return "environment"
        # BFCL and tau2 simulate the whole conversation: every user turn is
        # written by that simulated user, not only the first prompt.
        if subset in {"bfcl", "tau2"}:
            return "human"
        return "human" if message_index == first_user_index else "client"
    if role in {"system", "developer"}:
        return "client"
    if role == "assistant":
        return "agent"
    if role == "tool":
        return "tool"
    return "unknown"


# Error styles found in the first batch's APB returns (A8): a JSON envelope
# with "error" or an HTTP status >= 400, content starting with "Error:", and
# fetch_url summaries that report an HTTP 4xx/5xx near their start.
_APB_HTTP_ERROR = re.compile(
    r"\b(?:returned|returns|resulted in)\b[^\n]{0,80}?\b[45]\d\d\b"
    r"|\b[45]\d\d (?:Not Found|Forbidden|Too Many Requests|Bad Request|Internal Server Error"
    r"|Service Unavailable)\b|\"Page not found\"",
    re.IGNORECASE,
)
_APB_FETCH_UNCLEAR = re.compile(
    r"\battempt(?:ed|s)?\b[^\n]{0,200}?\b(?:unsuccessful|failed|fail)\b|\brequest failed\b"
    r"|\bwas unsuccessful\b|\bcould not (?:be )?retriev",
    re.IGNORECASE,
)
_APB_FETCH_FAILED = re.compile(
    r"\b(?:the )?(?:tool|fetch|request)\b[^\n]{0,80}?\bfailed\b[^\n]{0,40}?"
    r"\b(?:to )?(?:retrieve|fetch|access|get)\b"
    r"|\bcould not (?:be )?(?:retrieved|fetched|accessed)\b",
    re.IGNORECASE,
)
# A fetch that came back with only the site's shell (navigation/placeholder)
# returned no page; its own summary says so.
_APB_EMPTY_SHELL = re.compile(
    r"\b(?:retrieved|fetched|page) content\b[^\n]{0,240}?"
    r"\b(?:navigation (?:links|menu)|interface elements|placeholder text|site polic(?:y|ies))",
    re.IGNORECASE,
)


def _apb_result_status(tool_name: str | None, content: str | None) -> str:
    """Success only for a non-empty return that matches no batch error style.

    A fetch_url summary states the fetch's outcome in prose; the whole summary
    is read, so a failure written after the opening lines is still recognised.
    """
    text = (content or "").strip()
    if not text:
        return "unknown"
    if text.startswith("{"):
        try:
            envelope = json.loads(text)
        except json.JSONDecodeError:
            envelope = None
        if isinstance(envelope, Mapping):
            status_code = envelope.get("status_code")
            inner = envelope.get("content")
            if "error" in envelope or (isinstance(status_code, int) and status_code >= 400):
                return "error"
            if isinstance(inner, str) and inner.lstrip().startswith("Error:"):
                return "error"
    if text.startswith("Error:"):
        return "error"
    if tool_name == "fetch_url":
        summary_at = text.find("## Summary")
        head = text[:400]
        summary = text[summary_at:] if summary_at >= 0 else ""
        if (_APB_HTTP_ERROR.search(head) or _APB_HTTP_ERROR.search(summary)
                or _APB_FETCH_FAILED.search(text)):
            return "error"
        if _APB_FETCH_UNCLEAR.search(head):
            return "unknown"
        if _APB_EMPTY_SHELL.search(text):
            return "error"
    return "success"


def _apb_tau2_user_calls(
    messages: Sequence[Any],
) -> tuple[dict[int, list[dict[str, Any]]], set[int]]:
    """Collect tau2 user-role calls and the result messages they consume."""
    calls_by_message: dict[int, list[dict[str, Any]]] = {}
    pending: dict[str, list[dict[str, Any]]] = {}
    for message_index, message in enumerate(messages):
        if not isinstance(message, Mapping) or message.get("role") != "user":
            continue
        tool_calls = message.get("tool_calls") or ()
        if not isinstance(tool_calls, Sequence) or isinstance(tool_calls, (str, bytes)):
            raise ValueError(  # noqa: TRY004 - malformed source rows use ValueError
                f"APB message {message_index} has invalid tool_calls"
            )
        for raw_call in tool_calls:
            if not isinstance(raw_call, Mapping):
                raise ValueError(  # noqa: TRY004 - malformed source rows use ValueError
                    f"APB message {message_index} tool call must be an object"
                )
            function = raw_call.get("function") or {}
            if not isinstance(function, Mapping):
                function = {}
            arguments_raw, _, _ = _decode_arguments(function.get("arguments"))
            item = {
                "original_call_id": _optional_text(raw_call.get("id")),
                "tool_name": _optional_text(function.get("name")),
                "arguments_raw": arguments_raw,
                "result_message_index": None,
                "result_content": None,
            }
            calls_by_message.setdefault(message_index, []).append(item)
            if item["original_call_id"]:
                pending.setdefault(item["original_call_id"], []).append(item)

    consumed: set[int] = set()
    for message_index, message in enumerate(messages):
        if not isinstance(message, Mapping) or message.get("role") != "tool":
            continue
        original_call_id = _optional_text(message.get("tool_call_id"))
        queue = pending.get(original_call_id or "")
        if not queue:
            continue
        item = queue.pop(0)
        item["result_message_index"] = message_index
        item["result_content"] = _apb_content(message.get("content"))
        consumed.add(message_index)
    return calls_by_message, consumed


def _apb_events(
    *,
    trace_id: str,
    messages: Sequence[Any],
    source_path: Path,
    line_number: int,
    subset: str = "",
) -> tuple[tuple[PendingCall, ...], tuple[ReplayEvent, ...]]:
    normalized_subset = _normalize_apb_subset(subset) if subset.strip() else ""
    user_indexes = [
        index
        for index, message in enumerate(messages)
        if isinstance(message, Mapping) and message.get("role") == "user"
    ]
    first_user_index = user_indexes[0] if user_indexes else None
    calls: list[PendingCall] = []
    events: list[ReplayEvent] = []

    rows = apb_agent_call_rows(trace_id, messages, subset)
    rows_by_message: dict[int, list[dict[str, Any]]] = {}
    original_id_counts: dict[str, int] = {}
    for row in rows:
        rows_by_message.setdefault(int(row["message_index"]), []).append(row)
        original_call_id = row["original_call_id"]
        if original_call_id:
            original_id_counts[original_call_id] = (
                original_id_counts.get(original_call_id, 0) + 1
            )

    user_calls_by_message: dict[int, list[dict[str, Any]]] = {}
    consumed_user_results: set[int] = set()
    if normalized_subset == "tau2":
        user_calls_by_message, consumed_user_results = _apb_tau2_user_calls(messages)

    seen_original_ids: dict[str, list[str]] = {}
    call_names: dict[str, str | None] = {}
    pending_text_calls: list[str] = []
    for message_index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise ValueError(  # noqa: TRY004 - malformed source rows use ValueError
                f"APB trace {trace_id!r} message {message_index} must be an object"
            )
        role = str(message.get("role") or "unknown")
        content = _apb_content(message.get("content"))
        source_ref = {
            "path": str(source_path),
            "line": line_number,
            "message_index": message_index,
        }

        if role == "tool":
            original_call_id = _optional_text(message.get("tool_call_id"))
            # The user action stays one user message, so later read
            # invalidation still fires; its result is not the agent's to see.
            if message_index in consumed_user_results:
                continue
            call_id = None
            if not original_call_id and pending_text_calls:
                call_id = pending_text_calls.pop(0)
            else:
                matching_ids = seen_original_ids.get(original_call_id or "", [])
                call_id = (
                    matching_ids[0]
                    if original_call_id
                    and original_id_counts.get(original_call_id) == 1
                    and len(matching_ids) == 1
                    else None
                )
            if original_call_id:
                pending_text_calls = []
            has_content = "content" in message and message.get("content") is not None
            if message.get("is_error") is True:
                status = "error"
            elif message.get("is_error") is False:
                status = "success"
            else:
                status = _apb_result_status(call_names.get(call_id or ""), content)
            events.append(
                ReplayEvent(
                    event_id=f"{trace_id}-m{message_index:04d}-result",
                    trace_id=trace_id,
                    order_key=(message_index, 0, 1),
                    kind="tool_result",
                    content=content,
                    call_id=call_id,
                    original_call_id=original_call_id,
                    status=status,
                    result_status="complete" if has_content else "missing",
                    source_ref=source_ref,
                )
            )
            continue

        pending_text_calls = []
        origin = _apb_origin(
            role, message_index, first_user_index, content, normalized_subset
        )
        if role == "user":
            if message_index in user_calls_by_message:
                source_ref["user_tool_calls"] = user_calls_by_message[message_index]
            if normalized_subset in {"bfcl", "tau2"} and origin == "human":
                source_ref["operator"] = "simulated_user"

        events.append(
            ReplayEvent(
                event_id=f"{trace_id}-m{message_index:04d}-message",
                trace_id=trace_id,
                order_key=(message_index, 0, 0),
                kind="message",
                role=role,
                origin=origin,
                content=content,
                visible_text=agent_visible_text(content, "apb") if role in {"assistant", "agent"} else None,
                source_ref=source_ref,
            )
        )

        message_rows = rows_by_message.get(message_index, ())
        structured_calls = message.get("tool_calls") or ()
        text_calls = (
            normalized_subset == "bfcl"
            and role == "assistant"
            and not structured_calls
            and bool(message_rows)
        )
        for row in message_rows:
            call_index = int(row["call_index"])
            call_id = str(row["call_id"])
            original_call_id = row["original_call_id"]
            arguments_raw, arguments, argument_status = _decode_arguments(
                row["arguments_raw"]
            )
            call_source_ref = {**source_ref, "call_index": call_index}
            if text_calls:
                call_source_ref["call_recorded_in_text"] = True
            call = PendingCall(
                trace_id=trace_id,
                call_id=call_id,
                original_call_id=original_call_id,
                message_index=message_index,
                call_index=call_index,
                tool_name_raw=row["tool_name_raw"],
                arguments_raw=arguments_raw,
                arguments=arguments,
                argument_status=argument_status,
                source_ref=call_source_ref,
                batch_id=str(row["batch_id"]),
            )
            calls.append(call)
            call_names[call_id] = call.tool_name_raw
            if original_call_id:
                seen_original_ids.setdefault(original_call_id, []).append(call_id)
            events.append(
                ReplayEvent(
                    event_id=f"{trace_id}-m{message_index:04d}-c{call_index:02d}-call",
                    trace_id=trace_id,
                    order_key=(message_index, call_index + 1, 1),
                    kind="tool_call",
                    call_id=call_id,
                    original_call_id=original_call_id,
                    tool_name_raw=call.tool_name_raw,
                    arguments_raw=arguments_raw,
                    arguments=arguments,
                    argument_status=argument_status,
                    source_ref=call_source_ref,
                    batch_id=str(row["batch_id"]),
                )
            )
        if text_calls:
            pending_text_calls = [str(row["call_id"]) for row in message_rows]

    return tuple(calls), tuple(events)


def iter_apb_traces(
    path: str | Path,
    subset: str,
    profile_index: Iterable[TraceBundle],
) -> Iterator[TraceBundle]:
    """Decode APB messages into ordered events for selected profile traces.

    Labels, step evaluations, ground truth, and dataset answer fields are
    intentionally ignored. Call IDs are reconstructed only from the frozen
    trace ID and original message/call positions, then checked against the
    profile index before a trace is yielded.
    """

    normalized_subset = _normalize_apb_subset(subset)
    expected: dict[str, TraceBundle] = {}
    for trace in profile_index:
        if (
            trace.selected
            and trace.source.strip().casefold() == "apb"
            and _apb_channel_matches(trace.channel, normalized_subset)
        ):
            if trace.trace_id in expected:
                raise ValueError(f"duplicate profile trace_id {trace.trace_id!r}")
            expected[trace.trace_id] = trace

    source_path = Path(path)
    seen_trace_ids: set[str] = set()
    found_trace_ids: set[str] = set()
    with source_path.open("rb") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            if not raw_line.strip():
                continue
            try:
                row = json.loads(raw_line.decode("utf-8-sig"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"APB input {source_path} line {line_number} is invalid JSON"
                ) from exc
            if not isinstance(row, Mapping):
                raise ValueError(  # noqa: TRY004 - malformed source rows use ValueError
                    f"APB input line {line_number} must be an object"
                )
            try:
                total_index = int(row["total_index"])
                query_index = int(row["query_index"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"APB input line {line_number} lacks valid total_index/query_index"
                ) from exc
            trace_id = f"apb-{normalized_subset}-{total_index:04d}"
            if trace_id in seen_trace_ids:
                raise ValueError(f"APB input contains duplicate trace_id {trace_id!r}")
            seen_trace_ids.add(trace_id)
            profile_trace = expected.get(trace_id)
            if profile_trace is None:
                continue

            task_id = f"apb-{normalized_subset}-q{query_index:03d}"
            if profile_trace.task_id != task_id:
                raise ValueError(
                    f"APB trace {trace_id!r} task_id differs from the profile index"
                )
            raw_sha256 = hashlib.sha256(raw_line).hexdigest()
            if (
                profile_trace.raw_sha256
                and raw_sha256 != profile_trace.raw_sha256.casefold()
            ):
                raise ValueError(
                    f"APB trace {trace_id!r} raw source SHA-256 changed: "
                    f"expected {profile_trace.raw_sha256}, got {raw_sha256}"
                )
            messages = row.get("messages") or ()
            if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
                raise ValueError(  # noqa: TRY004 - malformed source rows use ValueError
                    f"APB trace {trace_id!r} messages must be a list"
                )
            calls, events = _apb_events(
                trace_id=trace_id,
                messages=messages,
                source_path=source_path,
                line_number=line_number,
                subset=normalized_subset,
            )
            bundle = TraceBundle(
                trace_id=trace_id,
                task_id=task_id,
                source="apb",
                channel=profile_trace.channel,
                dialect="apb",
                raw_ref=profile_trace.raw_ref or str(source_path),
                raw_sha256=raw_sha256,
                raw_status=("verified" if profile_trace.raw_sha256 else "unverified"),
                selected=True,
                tau_status=profile_trace.tau_status,
                cwd=profile_trace.cwd,
                path_platform=profile_trace.path_platform,
                tool_schema=row.get("tools"),
                calls=calls,
                events=events,
            )
            validate_call_index(bundle, profile_trace.calls)
            found_trace_ids.add(trace_id)
            yield bundle

    missing = sorted(set(expected) - found_trace_ids)
    if missing:
        raise ValueError(
            f"selected APB profile trace(s) are missing from the raw input: {missing}"
        )
