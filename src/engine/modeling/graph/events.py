"""Shared ordered events for direct-agent graph construction.

Optional source_ref["field_status"] entries describe unavailable field evidence:
missing means the source has no such item; not_collected means the source has it
but we did not collect it; hash_only means only a hash is available; truncated
means only part was seen; unreadable means referenced external content cannot
be read. Truly empty values keep their empty value with no status entry.
Unknown evidence must never be treated as a successful empty result.

For truncated fields, source_ref["field_observed_range"] records [start, end)
character offsets in the original text. Do not invent a range when it is unknown.
Status metadata remains part of source_ref's existing equality and serialization;
legacy events gain no keys unless set_field_status is explicitly called.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

EventKind = Literal["message", "tool_call", "tool_result", "background_end", "context_reset", "context_trim"]
ArgumentStatus = Literal["valid", "missing", "invalid_json"]

FIELD_STATUS_MISSING = "missing"
FIELD_STATUS_NOT_COLLECTED = "not_collected"
FIELD_STATUS_HASH_ONLY = "hash_only"
FIELD_STATUS_TRUNCATED = "truncated"
FIELD_STATUS_UNREADABLE = "unreadable"
FIELD_STATUSES = frozenset({
    FIELD_STATUS_MISSING, FIELD_STATUS_NOT_COLLECTED, FIELD_STATUS_HASH_ONLY,
    FIELD_STATUS_TRUNCATED, FIELD_STATUS_UNREADABLE,
})


@dataclass(frozen=True)
class AgentEvent:
    """A single event that was visible at a point in the original trace."""

    event_id: str
    trace_id: str
    order_key: tuple[int, ...]
    kind: EventKind
    role: str | None = None
    origin: str | None = None
    content: str | None = None
    call_id: str | None = None
    original_call_id: str | None = None
    tool_name_raw: str | None = None
    arguments_raw: str | None = None
    arguments: Any = None
    argument_status: ArgumentStatus | None = None
    status: str | None = None
    result_status: str | None = None
    source_ref: Mapping[str, Any] = field(default_factory=dict)
    batch_id: str | None = None
    timestamp: str | None = None
    cwd: str | None = None
    """Working directory the raw record gave for a tool_call request (A6)."""
    visible_text: str | None = None
    agent_run: str | None = None
    reply: str | None = None
    request_result_ids: tuple[str, ...] | None = None


ReplayEvent = AgentEvent


def set_field_status(
    event: AgentEvent, field_name: str, status: str, *,
    observed_range: tuple[int, int] | None = None,
) -> AgentEvent:
    """Return a new event with field evidence status, preserving the original.

    Truncated evidence requires the observed character range; other statuses
    have no range. Replacing a truncated status removes its old range.
    """

    if field_name not in AgentEvent.__dataclass_fields__:
        raise ValueError(f"unknown event field: {field_name!r}")
    if status not in FIELD_STATUSES:
        raise ValueError(f"unknown field status: {status!r}")
    if status == FIELD_STATUS_TRUNCATED:
        if observed_range is None or not (0 <= observed_range[0] <= observed_range[1]):
            raise ValueError("truncated evidence requires an observed [start, end) range")
    elif observed_range is not None:
        raise ValueError("only truncated evidence has an observed range")

    source_ref = dict(event.source_ref)
    statuses = dict(source_ref.get("field_status", {}))
    statuses[field_name] = status
    source_ref["field_status"] = statuses
    ranges = dict(source_ref.get("field_observed_range", {}))
    if observed_range is not None:
        ranges[field_name] = list(observed_range)
    else:
        ranges.pop(field_name, None)
    if ranges:
        source_ref["field_observed_range"] = ranges
    else:
        source_ref.pop("field_observed_range", None)
    return replace(event, source_ref=source_ref)


def get_field_status(event: AgentEvent, field_name: str) -> str | None:
    """Return the recorded field status, or None when none was recorded."""

    return event.source_ref.get("field_status", {}).get(field_name)
