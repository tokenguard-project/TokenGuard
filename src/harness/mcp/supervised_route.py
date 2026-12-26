"""Host route helpers for the supervised execution service.

The service owns the process, its monitoring, cleanup arbitration and owned
tree termination; which host it serves only changes two things, kept here:

- how a proven cancellation is confirmed (a :data:`CancelConfirmer`):
  Claude MODERN rebuilds its IN_FLIGHT_CANCEL plans through the Claude
  adapter and Store (moved verbatim from the service); OpenClaw supplies its
  own callback;
- whether an execution must be tied to a trusted host call (an
  :class:`ExecutionBinder`): OpenClaw verifies the registered call and its
  recorded command before launch and writes ``call -> execution_id`` into
  the call's evidence in the same transaction as the running record.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Literal, Protocol

from sqlalchemy.orm import Session

from src.engine.agent_adapters.claude import (
    ClaudeAdapterError,
    ClaudePlanRequest,
    register_claude_route,
)
from src.engine.agent_adapters.contracts import AdapterVariant, InterventionCapability
from src.engine.agent_adapters.intervention_planner import InterventionPlanningError
from src.engine.agent_adapters.intervention_target_store import (
    InterventionTargetSource,
    InterventionTargetStoreError,
)
from src.engine.agent_adapters.openclaw_tool_evidence import OpenClawToolEvidenceRecorder
from src.engine.agent_adapters.registry import AgentAdapterRegistry
from src.engine.platform.storage.models import OpenClawActionCorrelationRecord

CancelConfirmation = tuple[Literal["delivered", "rejected"] | None, str | None, str | None]

# The trusted host call id travels in the tools/call request's _meta, set by
# the host-side tool wrapper -- never in the model's arguments.
HOST_CALL_META_KEY = "tokenreduce/host-tool-call-id"


@dataclass(frozen=True)
class CancelFacts:
    """What the service proved about one cancelled execution."""

    action_identity: str | None
    command: str
    execution_id: str
    cleanup_request_id: str | None
    cleanup_target_id: str | None


CancelConfirmer = Callable[[CancelFacts], CancelConfirmation]


class ExecutionBindingError(ValueError):
    code: str

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        super().__init__(code if not detail else f"{code}: {detail}")


class ExecutionBinder(Protocol):
    def verify(self, db: Session, host_call_id: str, action_identity: str) -> None: ...

    def bind(self, db: Session, host_call_id: str, execution_id: str, now: datetime) -> None: ...


def claude_modern_confirmer(
    session_factory: Callable[[], Session],
    *,
    session_id: str,
    finding_ids: tuple[str, ...],
    policy_revision: str,
) -> CancelConfirmer:
    """Claude MODERN: record the runtime identity through its IN_FLIGHT_CANCEL plans.

    Only "unplanned / conflict / corrupt structured target" becomes an
    explicit rejected result; any other exception propagates -- a lost
    confirmation is never disguised as delivered.
    """

    def confirm(facts: CancelFacts) -> CancelConfirmation:
        registry = AgentAdapterRegistry()
        adapter = register_claude_route(registry, AdapterVariant.MODERN)
        request = ClaudePlanRequest(
            session_id=session_id,
            finding_ids=finding_ids,
            policy_revision=policy_revision,
            capability=InterventionCapability.IN_FLIGHT_CANCEL,
            confirmation_source=InterventionTargetSource.CANCEL,
        )
        db = session_factory()
        try:
            receipt = adapter.record_confirmed_action(db, request, facts.action_identity)
            db.commit()
        except (
            ClaudeAdapterError,
            InterventionPlanningError,
            InterventionTargetStoreError,
        ) as exc:
            db.rollback()
            return "rejected", exc.code, None
        finally:
            db.close()
        return "delivered", None, receipt.external_receipt_id

    return confirm


def openclaw_cancel_confirmer(
    session_factory: Callable[[], Session], *, session_id: str
) -> CancelConfirmer:
    """OpenClaw: confirm only the operator-requested cancel of this execution.

    Coded refusals (no or another request, a deny-only kind, an unplanned
    identity or capability, a Store conflict) become an explicit rejected
    result; anything else propagates -- never a disguised delivery.
    """
    from src.engine.agent_adapters.contracts import AgentAdapterContractError  # noqa: PLC0415
    from src.engine.agent_adapters.openclaw import (  # noqa: PLC0415
        OpenClawAdapterError,
        register_openclaw_route,
    )

    def confirm(facts: CancelFacts) -> CancelConfirmation:
        adapter = register_openclaw_route(AgentAdapterRegistry())
        db = session_factory()
        try:
            receipt = adapter.record_confirmed_action(
                db,
                session_id,
                action_identity=facts.action_identity,
                execution_id=facts.execution_id,
                cleanup_request_id=facts.cleanup_request_id,
                cleanup_target_id=facts.cleanup_target_id,
            )
            db.commit()
        except (
            OpenClawAdapterError,
            AgentAdapterContractError,
            InterventionPlanningError,
            InterventionTargetStoreError,
        ) as exc:
            db.rollback()
            return "rejected", exc.code, None
        finally:
            db.close()
        return "delivered", None, receipt.external_receipt_id

    return confirm


class OpenClawExecutionBinder:
    """Tie one supervised execution to one registered OpenClaw call."""

    def __init__(self, *, session_id: str) -> None:
        self._session_id = session_id

    def _record(self, db: Session, host_call_id: str) -> OpenClawActionCorrelationRecord:
        record = (
            db.query(OpenClawActionCorrelationRecord)
            .filter(OpenClawActionCorrelationRecord.tool_call_id == host_call_id)
            .one_or_none()
        )
        if (
            record is None
            or record.session_id != self._session_id
            or record.state not in ("pending", "bound")
        ):
            raise ExecutionBindingError(
                "OPENCLAW_SUPERVISED_CALL_UNREGISTERED",
                f"call {host_call_id!r} is not registered for this session",
            )
        return record

    def verify(self, db: Session, host_call_id: str, action_identity: str) -> None:
        record = self._record(db, host_call_id)
        evidence = record.tool_evidence_json or {}
        if OpenClawToolEvidenceRecorder.strong_identity(evidence) != action_identity:
            raise ExecutionBindingError(
                "OPENCLAW_SUPERVISED_CALL_MISMATCH",
                f"call {host_call_id!r} has no recorded before for this command",
            )
        if evidence.get("execution"):
            raise ExecutionBindingError(
                "OPENCLAW_SUPERVISED_CALL_DUPLICATE",
                f"call {host_call_id!r} already started an execution",
            )

    def bind(self, db: Session, host_call_id: str, execution_id: str, now: datetime) -> None:
        record = self._record(db, host_call_id)
        evidence = copy.deepcopy(record.tool_evidence_json) or {}
        if evidence.get("execution"):
            raise ExecutionBindingError(
                "OPENCLAW_SUPERVISED_CALL_DUPLICATE",
                f"call {host_call_id!r} already started an execution",
            )
        evidence["execution"] = {"execution_id": execution_id, "bound_at": now.isoformat()}
        record.tool_evidence_json = evidence
        db.flush()


__all__ = [
    "CancelConfirmation",
    "CancelConfirmer",
    "CancelFacts",
    "ExecutionBinder",
    "ExecutionBindingError",
    "HOST_CALL_META_KEY",
    "OpenClawExecutionBinder",
    "claude_modern_confirmer",
    "openclaw_cancel_confirmer",
]
