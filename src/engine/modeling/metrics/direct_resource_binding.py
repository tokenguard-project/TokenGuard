"""Source-neutral resource binding for direct AgentActions.

The Phase 1 contract holds for every direct source: call/result correlation is
explicit — an unmatched side is a visible ``Pending`` entry in the batch
report, a duplicated side raises the correlation error, and only a unique exact
PID match can put resource cost on an action.

What differs between sources is only how one tool call is projected, how a raw
command line is normalized, and how a scoped action key is derived.  All three
arrive from the caller as a :class:`DirectBindingProtocol`; nothing here selects
a behaviour by source kind, and a missing piece is a coded contract error
rather than a silent fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Mapping

from sqlalchemy.orm import Session

from src.engine.collection.ingestion.direct_agent_events import (
    DirectAgentEvent,
    DirectCommittedBatch,
    DirectCorrelationError,
    DirectEventContractError,
    committed_batch_source_identity,
)
from src.engine.modeling.metrics.span_resource_binding import (
    ResourceBindingOutcome,
    resolve_action_window_resources,
)
from src.engine.modeling.tool_action_identity import ToolActionIdentity

# Every direct source persists into the same event table, whose model keeps its
# historical name: renaming it is a migration, and this phase has none.
from src.engine.platform.storage.direct_agent_records import DirectAgentEventRecord
from src.engine.platform.storage.models import AgentAction

ActionKey = tuple[str, str, str | None, str]

# (tool_name, tool_category, target, event data) → the action the resolver may
# bind.  The payload is passed through because a source may already have been
# given a bounded action identity by its own runtime.
DirectActionProjector = Callable[
    [str, str, "str | None", Mapping[str, Any]], ToolActionIdentity
]
# (session_id, run_id, agent_id, raw_tool_call_id) → DB action id.
DirectScopedActionKey = Callable[[str, str, "str | None", str], str]
# A command line as the OS reports it → the command line to match on.
DirectCmdlineNormalizer = Callable[[list[str]], list[str]]


@dataclass(frozen=True)
class DirectBindingProtocol:
    """The caller-supplied boundary for one direct source.

    ``project_action`` is mandatory.  ``normalize_argv`` is mandatory as well:
    a binder that skipped it would match a wrapped command line the source
    itself does not consider the action.  ``scoped_action_key`` is only needed
    when the caller does not pass an explicit ``action_id``.
    """

    project_action: DirectActionProjector | None = None
    scoped_action_key: DirectScopedActionKey | None = None
    normalize_argv: DirectCmdlineNormalizer | None = None


@dataclass(frozen=True)
class DirectBindingBatchReport:
    """Which direct actions got a binding and which are still awaiting a peer."""

    bound_action_keys: frozenset[ActionKey]
    pending_action_keys: frozenset[ActionKey]


def _require_project_action(
    protocol: DirectBindingProtocol | None,
) -> DirectActionProjector:
    projection = protocol.project_action if protocol is not None else None
    if projection is None:
        raise DirectEventContractError(
            "MISSING_ACTION_PROJECTION",
            "direct resource binding requires a caller-supplied action projection",
        )
    return projection


def _require_normalize_argv(
    protocol: DirectBindingProtocol | None,
) -> DirectCmdlineNormalizer:
    normalize = protocol.normalize_argv if protocol is not None else None
    if normalize is None:
        raise DirectEventContractError(
            "MISSING_CMDLINE_NORMALIZER",
            "direct resource binding requires a caller-supplied command-line "
            "normalizer",
        )
    return normalize


def _require_scoped_action_key(
    protocol: DirectBindingProtocol | None,
) -> DirectScopedActionKey:
    scoped_key = protocol.scoped_action_key if protocol is not None else None
    if scoped_key is None:
        raise DirectEventContractError(
            "MISSING_SCOPED_ACTION_KEY",
            "direct resource binding requires a caller-supplied scoped action "
            "key or an explicit action_id",
        )
    return scoped_key


def bind_direct_action_resources(
    db: Session,
    *,
    session_id: str,
    run_id: str,
    agent_id: str | None,
    raw_tool_call_id: str,
    tool_name: str,
    tool_category: str,
    target: str | None,
    protocol: DirectBindingProtocol | None = None,
    tool_data: Mapping[str, Any] | None = None,
    started_at_iso: str | None = None,
    ended_at_iso: str | None = None,
    action_id: str | None = None,
    monitor=None,
    cmdline_map: dict[int, list[str]] | None = None,
) -> ResourceBindingOutcome:
    """Bind one direct action through the shared session/window core.

    Writes exactly the strict outcome — for UNAVAILABLE/NOT_APPLICABLE that is
    an empty vector plus a queryable reason code, never an aggregate.
    """
    project_action = _require_project_action(protocol)
    normalize_argv = _require_normalize_argv(protocol)
    normalized_cmdline_map = (
        {pid: normalize_argv(argv) for pid, argv in cmdline_map.items()}
        if cmdline_map is not None
        else None
    )
    normalized_monitor = (
        _NormalizingCmdlineMonitor(monitor, normalize_argv)
        if monitor is not None
        else None
    )
    outcome = resolve_action_window_resources(
        db,
        session_id=session_id,
        started_at=_iso_timestamp(started_at_iso),
        ended_at=_iso_timestamp(ended_at_iso),
        action=project_action(tool_name, tool_category, target, tool_data or {}),
        monitor=normalized_monitor,
        cmdline_map=normalized_cmdline_map,
    )

    if not action_id:
        action_id = _require_scoped_action_key(protocol)(
            session_id,
            run_id,
            agent_id,
            raw_tool_call_id,
        )
    projected_action = db.get(AgentAction, action_id)
    if projected_action is not None:
        projected_action.resource_usage = outcome.resource.model_dump()
        projected_action.process_binding = outcome.process_binding.model_dump()
        db.flush()
    return outcome


def bind_direct_batch_resources(
    batch: DirectCommittedBatch,
    *,
    session_factory,
    protocol: DirectBindingProtocol | None = None,
    monitor=None,
    cmdline_map: dict[int, list[str]] | None = None,
) -> DirectBindingBatchReport:
    """Bind the committed direct tool calls of the dispatch replay scope.

    The replay scope is the batch's ``dispatch_session_ids`` against the
    PERSISTED direct records of the batch's own canonical source identity —
    never ``inserted_event_ids`` — so a duplicate replay can still close a
    pair whose other side arrived in an earlier delivery.  Per touched
    (session, run, agent, tool_call_id) scope: zero calls or zero results →
    Pending (visible, no resource written); exactly one of each → bind; more
    than one of either → the correlation error.
    """
    identity = committed_batch_source_identity(batch)
    db = session_factory()
    try:
        rows = (
            db.query(DirectAgentEventRecord)
            .filter(
                DirectAgentEventRecord.session_id.in_(
                    sorted(batch.dispatch_session_ids)
                ),
                (
                    DirectAgentEventRecord.agent_kind == identity.agent_kind.value
                    if identity.agent_kind is not None
                    else DirectAgentEventRecord.agent_kind.is_(None)
                ),
                DirectAgentEventRecord.ingress_kind == identity.ingress_kind.value,
                DirectAgentEventRecord.event_type.in_(
                    {"tool_call", "tool_result"}
                ),
            )
            .all()
        )
        events_by_scope: dict[ActionKey, list[DirectAgentEvent]] = {}
        for row in rows:
            tool_call_id = (row.data_json or {}).get("tool_call_id")
            if not tool_call_id:
                # The event contract guarantees correlation ids on persisted
                # call/result rows; reaching this point means an invariant
                # broke.
                raise DirectEventContractError(
                    "MISSING_TOOL_CALL_ID",
                    f"persisted {row.event_type} event {row.event_id!r} has no "
                    f"data.tool_call_id",
                )
            scope = (row.session_id, row.run_id, row.agent_id, str(tool_call_id))
            events_by_scope.setdefault(scope, []).append(
                DirectAgentEvent.model_validate(row.raw_json)
            )

        bound: set[ActionKey] = set()
        pending: set[ActionKey] = set()
        for key in sorted(events_by_scope):
            events = events_by_scope[key]
            calls = [event for event in events if event.event_type == "tool_call"]
            results = [event for event in events if event.event_type == "tool_result"]
            if len(calls) > 1:
                raise DirectCorrelationError(
                    "DUPLICATE_TOOL_CALL",
                    f"scope {key} has {len(calls)} tool_call events for one "
                    f"tool_call_id",
                )
            if len(results) > 1:
                raise DirectCorrelationError(
                    "DUPLICATE_TOOL_RESULT",
                    f"scope {key} has {len(results)} tool_result events for one "
                    f"tool_call_id",
                )
            if not calls or not results:
                pending.add(key)
                continue
            call, result = calls[0], results[0]
            session_id, run_id, agent_id, tool_call_id = key
            bind_direct_action_resources(
                db,
                session_id=session_id,
                run_id=run_id or "",
                agent_id=agent_id,
                raw_tool_call_id=tool_call_id,
                tool_name=str(call.data.get("tool_name") or ""),
                tool_category=str(call.data.get("tool_category") or ""),
                target=call.data.get("target"),
                protocol=protocol,
                tool_data=call.data,
                started_at_iso=call.started_at,
                ended_at_iso=result.ended_at or result.started_at,
                monitor=monitor,
                cmdline_map=cmdline_map,
            )
            bound.add(key)
        db.commit()
        return DirectBindingBatchReport(
            bound_action_keys=frozenset(bound),
            pending_action_keys=frozenset(pending),
        )
    except (DirectCorrelationError, DirectEventContractError):
        db.rollback()
        raise
    finally:
        db.close()


def _iso_timestamp(value: str | None) -> float | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


class _NormalizingCmdlineMonitor:
    """Narrow adapter that normalizes only cmdlines read by this binder."""

    def __init__(self, monitor, normalize_argv: DirectCmdlineNormalizer) -> None:
        self._monitor = monitor
        self._normalize_argv = normalize_argv

    def get_cmdline(self, pid: int) -> list[str]:
        return self._normalize_argv(self._monitor.get_cmdline(pid))
