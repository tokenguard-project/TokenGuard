"""Persist cleanup intent before invoking destructive process control."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.engine.detection.redundancy.storage import persist_findings
from src.engine.platform.storage.models import CausalChainOutcome

if TYPE_CHECKING:
    from src.engine.detection.redundancy.realtime.dispositions import Disposition
    from src.harness.process_controller import ProcessController, ProcessControlResult

_logger = logging.getLogger(__name__)


@dataclass
class ExecutionResult:
    """Outcome of executing one disposition."""

    node_id: str
    action: str
    killed_pids: list[int] = field(default_factory=list)
    terminated_pids: list[int] = field(default_factory=list)
    resumed_pids: list[int] = field(default_factory=list)
    status: str = "completed"
    outcome: str | None = None
    operation_id: str | None = None
    message: str = ""


def execute_disposition(
    db: Session,
    controller: "ProcessController",
    disp: "Disposition",
    *,
    pattern_id: str | None = None,
    operation_id: str | None = None,
) -> ExecutionResult:
    """Persist a cleanup intent, commit it, then perform OS action.

    A pending outcome is durable before a kill is attempted.  A terminal or
    pending row for the same operation ID is authoritative: terminal rows
    are replayed and pending rows return ``unknown`` without a second kill.
    """
    effective_pattern_id = pattern_id or disp.pattern_id

    if disp.action in {"kill", "not_killable"}:
        return _execute_confirmed(
            db,
            controller,
            disp,
            pattern_id=effective_pattern_id,
            operation_id=operation_id,
        )

    if disp.action in {"resume", "undecidable"}:
        result = controller.resume_tree(list(disp.pids)) if disp.pids else None
        resumed = list(result.resumed_pids) if result is not None else []
        return ExecutionResult(
            node_id=disp.node_id,
            action=disp.action,
            resumed_pids=resumed,
        )

    result = controller.resume_tree(list(disp.pids)) if disp.pids else None
    resumed = list(result.resumed_pids) if result is not None else []
    return ExecutionResult(
        node_id=disp.node_id,
        action=disp.action,
        resumed_pids=resumed,
    )


def _execute_confirmed(
    db: Session,
    controller: "ProcessController",
    disp: "Disposition",
    *,
    pattern_id: str | None,
    operation_id: str | None,
) -> ExecutionResult:
    if operation_id is not None:
        existing = _find_operation(db, operation_id)
        if existing is not None:
            return _replay_existing(disp, existing)

    pending: CausalChainOutcome | None = None
    try:
        if disp.finding is not None:
            persist_findings(db, [disp.finding])

        if pattern_id is not None:
            wasted_tokens = disp.finding.wasted_tokens if disp.finding else None
            estimated_reduced_tokens = (
                wasted_tokens
                if isinstance(wasted_tokens, int)
                and not isinstance(wasted_tokens, bool)
                and wasted_tokens >= 0
                else None
            )
            pending = CausalChainOutcome(
                pattern_id=pattern_id,
                session_id=disp.finding.session_id if disp.finding else "",
                span_id=disp.finding.span_id if disp.finding else None,
                outcome="pending",
                operation_id=operation_id,
                estimated_reduced_tokens=estimated_reduced_tokens,
            )
            db.add(pending)
        db.flush()
        db.commit()
    except IntegrityError:
        db.rollback()
        if operation_id is not None:
            existing = _find_operation(db, operation_id)
            if existing is not None:
                return _replay_existing(disp, existing)
        raise
    except Exception:
        db.rollback()
        raise

    if disp.action == "not_killable" or not disp.pids:
        outcome = "not_killable"
        _finalize_outcome(db, pending, outcome)
        return ExecutionResult(
            node_id=disp.node_id,
            action=disp.action,
            status="completed",
            outcome=outcome,
            operation_id=operation_id,
        )

    control_result: "ProcessControlResult | None" = None
    failure_message = ""
    try:
        control_result = controller.terminate_tree(list(disp.pids))
    except Exception as exc:
        failure_message = str(exc)

    if failure_message:
        outcome = "failed"
    elif control_result is not None and control_result.status == "executed":
        outcome = "killed"
    elif control_result is not None and control_result.status == "failed":
        outcome = "failed"
    else:
        outcome = "not_killable"

    _finalize_outcome(db, pending, outcome)
    terminated = list(control_result.terminated_pids) if control_result else []
    killed = list(control_result.killed_pids) if control_result else []
    return ExecutionResult(
        node_id=disp.node_id,
        action=disp.action,
        terminated_pids=terminated,
        killed_pids=killed,
        status="failed" if outcome == "failed" else "completed",
        outcome=outcome,
        operation_id=operation_id,
        message=failure_message or (control_result.message if control_result else ""),
    )


def _find_operation(db: Session, operation_id: str) -> CausalChainOutcome | None:
    return (
        db.query(CausalChainOutcome)
        .filter(CausalChainOutcome.operation_id == operation_id)
        .one_or_none()
    )


def _replay_existing(
    disp: "Disposition", outcome: CausalChainOutcome
) -> ExecutionResult:
    if outcome.outcome == "pending":
        status = "unknown"
    elif outcome.outcome == "failed":
        status = "failed"
    else:
        status = "completed"
    return ExecutionResult(
        node_id=disp.node_id,
        action=disp.action,
        status=status,
        outcome=outcome.outcome,
        operation_id=outcome.operation_id,
        message="replayed existing operation",
    )


def _finalize_outcome(
    db: Session,
    pending: CausalChainOutcome | None,
    outcome: str,
) -> None:
    if pending is None:
        if outcome != "not_killable":
            _logger.warning(
                "execute_disposition: no outcome row for outcome=%r", outcome
            )
        return
    pending.outcome = outcome
    try:
        db.commit()
    except Exception:
        db.rollback()
        raise
