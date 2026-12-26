"""Raw event parser: JSONL → RawEvent with source location and minimal event type inference.

Supports both full-file parsing and append-only tail parsing that only consumes
complete JSONL records.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

# ── Recognised lifecycle event types ──

LIFECYCLE_EVENT_TYPES = frozenset({
    "tool_call_before",
    "tool_call_after",
    "subagent_start",
    "subagent_stop",
    "advisory_injected",
})

# ── Known message roles ──

_KNOWN_ROLES = frozenset({"user", "assistant", "toolResult"})


class RawEvent(BaseModel):
    """A single JSONL event with source location and minimal identification."""

    id: str
    source_path: str | None = None
    source_line: int
    event_type: str | None = None
    role: str | None = None
    message_id: str | None = None
    parent_message_id: str | None = None
    created_at: datetime | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class TailParseResult(BaseModel):
    events: list[RawEvent] = Field(default_factory=list)
    last_source_line: int | None = None
    last_source_offset: int | None = None
    partial_tail: bool = False


def parse_raw_events(
    text: str,
    *,
    source_path: str | None = None,
    start_line: int = 1,
    start_offset: int = 0,
) -> list[RawEvent]:
    """Parse JSONL text into RawEvent objects, one per non-empty line."""
    events: list[RawEvent] = []
    offset = start_offset
    for line_number, raw_line in enumerate(text.splitlines(keepends=True), start_line):
        line_offset = offset
        offset += len(raw_line.encode("utf-8"))
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {line_number}: invalid JSON — {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(
                f"Line {line_number}: expected JSON object, got {type(obj).__name__}"
            )
        events.append(_build_raw_event(obj, line_number, source_path, line_offset))
    return events


def parse_appended_raw_events(
    path: Path,
    *,
    source_path: str | None = None,
    start_line: int = 1,
    start_offset: int = 0,
) -> TailParseResult:
    data = path.read_bytes()
    if start_offset > len(data):
        raise ValueError("append offset exceeds current file size")

    appended = data[start_offset:]
    if not appended:
        return TailParseResult(
            events=[],
            last_source_line=start_line - 1,
            last_source_offset=start_offset,
            partial_tail=False,
        )

    lines = appended.splitlines(keepends=True)
    complete_lines: list[bytes] = []
    partial_tail = False

    for index, line in enumerate(lines):
        is_last = index == len(lines) - 1
        if not is_last or line.endswith((b"\n", b"\r")):
            complete_lines.append(line)
            continue

        stripped = line.strip()
        if not stripped:
            partial_tail = True
            continue

        try:
            json.loads(stripped.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            partial_tail = True
            continue

        complete_lines.append(line)

    consumed_bytes = sum(len(line) for line in complete_lines)
    if not complete_lines:
        return TailParseResult(
            events=[],
            last_source_line=start_line - 1,
            last_source_offset=start_offset,
            partial_tail=partial_tail,
        )

    complete_text = b"".join(complete_lines).decode("utf-8")
    events = parse_raw_events(
        complete_text,
        source_path=source_path,
        start_line=start_line,
        start_offset=start_offset,
    )
    return TailParseResult(
        events=events,
        last_source_line=start_line + len(complete_lines) - 1,
        last_source_offset=start_offset + consumed_bytes,
        partial_tail=partial_tail,
    )


def infer_event_type(event: dict[str, Any]) -> str:
    """Infer the OpenClaw event type from a raw JSONL object.

    Supports two formats:
      - Synthetic/fixture: role at root level, optional event_type at root
      - Real TBKY OpenClaw: type at root (e.g. "message"), role inside message.role

    Returns one of:
      - Lifecycle event type (tool_call_before, subagent_start, etc.)
      - "user_message" / "assistant_message" / "tool_result"
      - "unknown_event" when neither role nor event_type is recognised
    """
    # Lifecycle events (synthetic fixture format: event_type at root)
    explicit = event.get("event_type")
    if explicit is not None and explicit in LIFECYCLE_EVENT_TYPES:
        return explicit

    # Real TBKY format: type:"message" with message.role nested
    if event.get("type") == "message":
        msg = event.get("message", {})
        role = msg.get("role") if isinstance(msg, dict) else None
        if role == "user":
            return "user_message"
        if role == "assistant":
            return "assistant_message"
        if role == "toolResult":
            return "tool_result"
        if role is not None:
            return "unknown_event"
        return "unknown_event"

    # Real TBKY non-message events (session, model_change, thinking_level_change, custom)
    if event.get("type") is not None and event.get("type") != "message":
        return event["type"]  # pass through: normalizer decides how to handle

    # Synthetic fixture format: role at root level
    role = event.get("role")
    if role == "user":
        return "user_message"
    if role == "assistant":
        return "assistant_message"
    if role == "toolResult":
        return "tool_result"

    # Explicit event_type outside lifecycle set (could be extension)
    if explicit is not None:
        return "unknown_event"

    # Unrecognised role
    if role is not None and role not in _KNOWN_ROLES:
        return "unknown_event"

    return "unknown_event"


def _extract_role(obj: dict[str, Any]) -> str | None:
    """Extract role from either synthetic (root .role) or real TBKY (message.role) format."""
    role = obj.get("role")
    if role is not None:
        return role
    msg = obj.get("message")
    if isinstance(msg, dict):
        return msg.get("role")
    return None


def _extract_timestamp(obj: dict[str, Any]) -> datetime | None:
    """Extract timestamp from synthetic (created) or real TBKY (timestamp) format."""
    for key in ("created", "timestamp"):
        ts_str = obj.get(key)
        if isinstance(ts_str, str):
            try:
                return datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
            except (ValueError, TypeError):
                pass
    return None


def _build_raw_event(
    obj: dict[str, Any], line_number: int, source_path: str | None, _line_offset: int
) -> RawEvent:
    event_type = infer_event_type(obj)

    return RawEvent(
        id=obj.get("id", f"line_{line_number}"),
        source_path=source_path,
        source_line=line_number,
        event_type=event_type,
        role=_extract_role(obj),
        message_id=obj.get("id"),
        parent_message_id=obj.get("parentId") or obj.get("parent_message_id"),
        created_at=_extract_timestamp(obj),
        raw=obj,
    )
