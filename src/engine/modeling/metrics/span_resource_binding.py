"""Retrospective span → resource attribution (source-neutral core).

Phase 1 contract: only a UNIQUE exact PID match may receive resource cost.
Every other case returns an explicit :class:`ResourceBindingOutcome` whose
``ResourceVector`` is empty and whose ``reason_code`` explains why — the
module never aggregates samples across PIDs to fabricate a binding.

+---------------------------+----------------------+-------------------------------------+-------+
| span type                 | evidence             | binding_method                      | state |
+===========================+======================+=====================================+=======+
| llm_request / model_call  | remote inference     | unavailable (REMOTE_INFERENCE)      | n/a   |
| tool_execution in-process | no local subprocess  | unavailable (IN_PROCESS_TOOL)       | n/a   |
| exec / subprocess tool    | unique cmdline match | command_match                       | bound |
| exec / subprocess tool    | zero matches         | unavailable (…PID_NOT_FOUND)        | unav. |
| exec / subprocess tool    | multiple matches     | unavailable (…PID_AMBIGUOUS)        | unav. |
| exec without command      | no action identity   | unavailable (IDENTITY_MISSING)      | unav. |
| unknown span.type         | —                    | unavailable (UNSUPPORTED_SPAN_TYPE) | unav. |
+---------------------------+----------------------+-------------------------------------+-------+

Span → ORM row mapping assumptions
------------------------------------
OTel-only sessions may not have been projected to ``Segment``/``APICall``/
``AgentAction`` rows at the time of binding.  The OTel projection in
:mod:`src.engine.modeling.metrics.otel_resource_binding` therefore operates on
the ``OtelSpan`` ORM row and only writes back to the projected entity tables
when a matching row (identified by ``span_id``) is found.  If no projected row
exists the projection still returns the computed values so callers can store
them elsewhere (e.g. a causal BehaviorNode).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from sqlalchemy.orm import Session

from src.engine.collection.monitoring.process_sampler import aggregate_samples
from src.engine.modeling.normalizer.schemas import (
    Confidence,
    ProcessBinding,
    ResourceSample,
    ResourceVector,
)
from src.engine.modeling.tool_action_identity import ToolActionIdentity, process_matches_action
from src.engine.platform.storage.models import ResourceSampleRecord

if TYPE_CHECKING:
    from src.engine.collection.monitoring.session_resource_monitor import SessionResourceMonitor

_logger = logging.getLogger(__name__)


class ResourceBindingState(str, Enum):
    """Explicit binding outcome: real cost, no local process, or no evidence."""

    BOUND = "bound"
    NOT_APPLICABLE = "not_applicable"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class ResourceBindingOutcome:
    """Result of one resource-binding attempt.

    ``resource`` is a real, PID-scoped vector only when ``state is BOUND``;
    otherwise it is an empty vector whose ``missing_reason`` equals
    ``reason_code``.
    """

    state: ResourceBindingState
    resource: ResourceVector
    process_binding: ProcessBinding
    reason_code: str


def _empty_resource(reason_code: str) -> ResourceVector:
    return ResourceVector(confidence="low", missing_reason=reason_code)


def _unavailable(reason_code: str) -> ResourceBindingOutcome:
    return ResourceBindingOutcome(
        state=ResourceBindingState.UNAVAILABLE,
        resource=_empty_resource(reason_code),
        process_binding=ProcessBinding(binding_method="unavailable", confidence="low"),
        reason_code=reason_code,
    )


def _not_applicable(reason_code: str) -> ResourceBindingOutcome:
    return ResourceBindingOutcome(
        state=ResourceBindingState.NOT_APPLICABLE,
        resource=_empty_resource(reason_code),
        process_binding=ProcessBinding(binding_method="unavailable", confidence="low"),
        reason_code=reason_code,
    )


def _bound(
    matched_pid: int,
    samples: list[ResourceSample],
    t_start: float,
    t_end: float,
    confidence: Confidence,
) -> ResourceBindingOutcome:
    pid_samples = [s for s in samples if s.pid == matched_pid]
    rv = aggregate_samples(pid_samples, t_start, t_end)
    rv.confidence = confidence
    return ResourceBindingOutcome(
        state=ResourceBindingState.BOUND,
        resource=rv,
        process_binding=ProcessBinding(
            pid=matched_pid,
            binding_method="command_match",
            confidence=confidence,
        ),
        reason_code="COMMAND_MATCH",
    )


def bind_action_window_resources(
    db: Session,
    *,
    session_id: str,
    started_at: float | None,
    ended_at: float | None,
    action: ToolActionIdentity,
    monitor: SessionResourceMonitor | None = None,
    cmdline_map: dict[int, list[str]] | None = None,
) -> tuple[ResourceVector, ProcessBinding]:
    """Bind a source-neutral action to samples in its exact session window."""
    outcome = resolve_action_window_resources(
        db,
        session_id=session_id,
        started_at=started_at,
        ended_at=ended_at,
        action=action,
        monitor=monitor,
        cmdline_map=cmdline_map,
    )
    return outcome.resource, outcome.process_binding


def resolve_action_window_resources(
    db: Session,
    *,
    session_id: str,
    started_at: float | None,
    ended_at: float | None,
    action: ToolActionIdentity,
    monitor: SessionResourceMonitor | None = None,
    cmdline_map: dict[int, list[str]] | None = None,
) -> ResourceBindingOutcome:
    """Resolve a source-neutral action to a binding outcome (no writes)."""
    if started_at is None or ended_at is None or ended_at < started_at:
        return _unavailable("INVALID_SPAN_WINDOW")

    if action.execution_mode == "in_process":
        return _not_applicable("IN_PROCESS_TOOL")
    if action.execution_mode == "remote":
        return _not_applicable("REMOTE_INFERENCE")
    if action.execution_mode != "external":
        return _not_applicable("ACTION_NOT_EXTERNAL")
    if not action.command or not action.action_identity:
        return _unavailable("EXTERNAL_ACTION_IDENTITY_MISSING")

    window_expand_s = 0.2
    rows = (
        db.query(ResourceSampleRecord)
        .filter(
            ResourceSampleRecord.session_id == session_id,
            ResourceSampleRecord.ts >= started_at - window_expand_s,
            ResourceSampleRecord.ts <= ended_at + window_expand_s,
        )
        .all()
    )
    if not rows:
        return _unavailable("NO_RESOURCE_SAMPLES")

    samples = [_row_to_sample(row) for row in rows]
    candidate_pids = {row.pid for row in rows}
    matching_pids = sorted(
        pid for pid in candidate_pids
        if process_matches_action(_get_cmdline(pid, monitor, cmdline_map), action)
    )
    if len(matching_pids) > 1:
        return _unavailable("EXTERNAL_ACTION_PID_AMBIGUOUS")
    if len(matching_pids) == 1:
        return _bound(matching_pids[0], samples, started_at, ended_at, "high")
    return _unavailable("EXTERNAL_ACTION_PID_NOT_FOUND")


# ── Helpers ───────────────────────────────────────────────────────────────────


def _row_to_sample(row: ResourceSampleRecord) -> ResourceSample:
    return ResourceSample(
        span_id=row.span_id,
        ts=row.ts,
        pid=row.pid,
        cpu_percent=row.cpu_percent,
        rss_bytes=row.rss_bytes,
        thread_count=row.thread_count,
        liveness=row.liveness,
        read_bytes=row.read_bytes,
        write_bytes=row.write_bytes,
        rx_packets=row.rx_packets,
        tx_packets=row.tx_packets,
    )


def _get_cmdline(
    pid: int,
    monitor: SessionResourceMonitor | None,
    cmdline_map: dict[int, list[str]] | None,
) -> list[str]:
    """Resolve cmdline for *pid*, preferring *cmdline_map* then *monitor*."""
    if cmdline_map and pid in cmdline_map:
        return cmdline_map[pid]
    if monitor is not None:
        return monitor.get_cmdline(pid)
    return []
