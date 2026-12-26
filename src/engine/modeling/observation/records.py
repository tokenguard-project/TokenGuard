"""Shared observation records for product and evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from src.engine.modeling.graph.events import AgentEvent, ArgumentStatus, EventKind, ReplayEvent


@dataclass(frozen=True)
class PendingCall:
    """One profile-indexed tool call, without its future result or label."""

    trace_id: str
    call_id: str
    original_call_id: str | None
    message_index: int
    call_index: int
    tool_name_raw: str | None
    arguments_raw: str | None
    arguments: Any
    argument_status: ArgumentStatus
    source_ref: Mapping[str, Any] = field(default_factory=dict)
    batch_id: str | None = None
    request_complete: bool | None = None
    """False when the export lacks a parameter that shapes the result (A1);
    such a request is never compared as the same request. None: not stated."""


@dataclass(frozen=True)
class TraceBundle:
    """One profile trace and the exact calls indexed for that trace."""

    trace_id: str
    task_id: str = ""
    source: str = ""
    channel: str = ""
    dialect: str = ""
    raw_ref: str = ""
    raw_sha256: str = ""
    source_raw_ref: str = ""
    source_raw_sha256: str = ""
    raw_status: Literal["verified", "unverified", "missing", "unavailable"] = (
        "unavailable"
    )
    selected: bool = False
    tau_status: str = "unknown"
    cwd: str | None = None
    path_platform: str | None = None
    tool_schema: Any = None
    calls: tuple[PendingCall, ...] = ()
    events: tuple[ReplayEvent, ...] = ()
    input_gaps: tuple[Mapping[str, Any], ...] = ()
    segment_of: str | None = None
    segment_index: int = 0
    parent_trace_id: str | None = None
    parent_call_ids: tuple[str, ...] = ()
    agent_id: str | None = None
    subagent_source: str | None = None
    parent_binding: str | None = None
