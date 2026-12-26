"""HTTP endpoints for persisted session redundancy analysis."""

from __future__ import annotations

import os
from concurrent.futures import TimeoutError as FutureTimeoutError

from fastapi import APIRouter, Request
from sqlalchemy.exc import IntegrityError

from src.engine.agent_adapters.contracts import AdapterVariant
from src.engine.detection.redundancy.client_service import RedundancyClientError
from src.engine.platform.api.deps import DbSession
from src.engine.platform.foundation.error_handlers import AppError, NotFoundError
from src.engine.platform.schemas.redundancy import (
    ClientClaudeLaunchBundleResponse,
    ClientConstraintBundleResponse,
    ClientExecutionReportResponse,
    ClientPreviewResponse,
    ClientSessionStateResponse,
    CompileConstraintsRequest,
    ExecutePreviewRequest,
    FindingSelectionRequest,
)
from src.engine.platform.storage.direct_agent_records import (
    LEGACY_READ_ONLY,
    LegacyDirectIdentityContractError,
    classify_legacy_direct_record,
)
from src.engine.platform.storage.models import OtelLog, OtelMetric, OtelSpan, Session

router = APIRouter()


def _require_session(db, session_id: str) -> None:
    session = (
        db.query(Session)
        .filter(Session.id == session_id, Session.deleted_at.is_(None))
        .one_or_none()
    )
    if session is not None:
        return

    has_otel_signal = any(
        db.query(model.id).filter(model.session_id == session_id).first() is not None
        for model in (OtelSpan, OtelLog, OtelMetric)
    )
    if not has_otel_signal:
        raise NotFoundError(
            code="SESSION_NOT_FOUND",
            message="Session not found",
        )

    # Historical databases predate canonical Session creation during OTLP
    # ingestion.  Materialize those rows lazily on first client access.
    db.add(Session(id=session_id, source_kind="otel_raw", status="running"))
    try:
        db.commit()
    except IntegrityError:
        # A concurrent request may have created the same shell first.
        db.rollback()
        session = db.get(Session, session_id)
        if session is None:
            raise


def _read_existing_session(db, session_id: str) -> Session | None:
    """Read-only session lookup for the compile route.

    Phase 6 compile never materializes session shells — an unknown or
    category-only request is answered with ``SESSION_NOT_FOUND`` instead of
    a created row.  The caller classifies native-direct sessions with the
    SAME ``source_kind`` predicate the service itself uses, so endpoint and
    service can never disagree about the route.
    """
    return (
        db.query(Session)
        .filter(Session.id == session_id, Session.deleted_at.is_(None))
        .one_or_none()
    )


def _analysis_failed(exc: Exception) -> AppError:
    return AppError(
        code="ANALYSIS_FAILED",
        message="Redundancy analysis failed",
        status_code=500,
    )


def _client_error(exc: RedundancyClientError) -> AppError:
    return AppError(
        code=exc.code,
        message=exc.message,
        status_code=exc.status_code,
    )


def _identity_conflict_error(exc: LegacyDirectIdentityContractError) -> AppError:
    """Map a polluted historic identity to its fixed 409 contract."""
    return AppError(
        code=exc.error_code,
        message=str(exc),
        status_code=409,
    )


@router.post(
    "/{session_id}/redundancy/analyze",
    response_model=ClientSessionStateResponse,
)
def analyze_redundancy(
    session_id: str,
    request: Request,
    db: DbSession,
):
    """Run analysis once and return the service's latest persisted state."""
    _require_session(db, session_id)
    service = request.app.state.redundancy_service
    scheduler = request.app.state.causal_scheduler
    try:
        timeout = float(
            os.environ.get("REDUNDANCY_ANALYSIS_REQUEST_TIMEOUT_SECONDS", "120")
        )
        db.commit()
        scheduler.request(session_id).result(timeout=timeout)
        db.expire_all()
        return service.get_state(db, session_id)
    except FutureTimeoutError as exc:
        raise AppError(
            code="ANALYSIS_TIMEOUT",
            message="Redundancy analysis timed out",
            status_code=504,
        ) from exc
    except AppError:
        raise
    except RedundancyClientError as exc:
        raise _client_error(exc) from exc
    except Exception as exc:
        raise _analysis_failed(exc) from exc


@router.get(
    "/{session_id}/redundancy",
    response_model=ClientSessionStateResponse,
)
def get_redundancy_state(
    session_id: str,
    request: Request,
    db: DbSession,
):
    """Return the persisted analysis state for one session."""
    _require_session(db, session_id)
    service = request.app.state.redundancy_service
    try:
        return service.get_state(db, session_id)
    except AppError:
        raise
    except Exception as exc:
        raise _analysis_failed(exc) from exc


@router.post(
    "/{session_id}/redundancy/supervised-executions/{execution_id}/cancel",
    response_model=None,
)
def cancel_supervised_execution(
    session_id: str,
    execution_id: str,
    request: Request,
    db: DbSession,
):
    """Cancel a running supervised execution by id (Line-B B2 self-cancel).

    The eval watcher calls this when it observes a running supervised repeat in
    the DB.  The product creates and activates a B2 cleanup request; the
    supervised MCP server's poll loop claims it and self-terminates.  No
    redundancy finding is required -- the running supervised record is the
    evidence.
    """
    _require_session(db, session_id)
    service = request.app.state.redundancy_service
    try:
        return service.request_supervised_cancel(db, session_id, execution_id)
    except AppError:
        raise
    except LegacyDirectIdentityContractError as exc:
        raise _identity_conflict_error(exc) from exc
    except RedundancyClientError as exc:
        raise _client_error(exc) from exc
    except Exception as exc:
        raise _analysis_failed(exc) from exc


@router.post(
    "/{session_id}/redundancy/current-state/preview",
    response_model=ClientPreviewResponse,
)
def preview_redundancy_current_state(
    session_id: str,
    payload: FindingSelectionRequest,
    request: Request,
    db: DbSession,
):
    _require_session(db, session_id)
    service = request.app.state.redundancy_service
    try:
        # The current-state route is the explicit legacy PROCESS_KILL route:
        # the wire contract already pinned adapter_variant to "legacy" and
        # the validated policy_revision rides along to the service, so the
        # route facts are frozen before any process I/O.
        return service.preview_current(
            db,
            session_id,
            payload.finding_ids,
            adapter_variant=AdapterVariant.LEGACY,
            policy_revision=payload.policy_revision,
        )
    except LegacyDirectIdentityContractError as exc:
        raise _identity_conflict_error(exc) from exc
    except RedundancyClientError as exc:
        raise _client_error(exc) from exc
    except AppError:
        raise
    except Exception as exc:
        raise AppError(
            code="PREVIEW_FAILED",
            message="Redundancy preview failed",
            status_code=500,
        ) from exc


@router.post(
    "/{session_id}/redundancy/current-state/execute",
    response_model=ClientExecutionReportResponse,
)
def execute_redundancy_current_state(
    session_id: str,
    payload: ExecutePreviewRequest,
    request: Request,
    db: DbSession,
):
    _require_session(db, session_id)
    service = request.app.state.redundancy_service
    try:
        return service.execute_preview(db, session_id, payload.preview_id)
    except LegacyDirectIdentityContractError as exc:
        raise _identity_conflict_error(exc) from exc
    except RedundancyClientError as exc:
        raise _client_error(exc) from exc
    except AppError:
        raise
    except Exception as exc:
        raise AppError(
            code="PREVIEW_EXECUTION_UNKNOWN",
            message="Preview execution result is unknown",
            status_code=409,
        ) from exc


def _validate_claude_compile_request(
    payload: CompileConstraintsRequest,
) -> None:
    """Endpoint-level Claude route contract, BEFORE any service call.

    The generic compile route is Claude-only: the endpoint demands an explicit
    ``adapter_variant`` and non-blank ``policy_revision`` for every request —
    never a default — and enforces the modern/legacy field exclusivity here.
    Invalid requests never reach ``service.compile_constraints``.
    """
    if payload.adapter_variant is None:
        raise AppError(
            code="CLAUDE_ADAPTER_VARIANT_REQUIRED",
            message="Claude compile requires an explicit adapter_variant",
            status_code=422,
        )
    if not payload.policy_revision or not payload.policy_revision.strip():
        raise AppError(
            code="CLAUDE_POLICY_REVISION_REQUIRED",
            message="Claude compile requires a non-blank policy_revision",
            status_code=422,
        )
    if payload.adapter_variant == "modern":
        if not payload.finding_ids:
            raise AppError(
                code="CLAUDE_MODERN_FINDINGS_REQUIRED",
                message="modern Claude compile requires at least one finding id",
                status_code=422,
            )
        if payload.categories or payload.hook_options is not None:
            raise AppError(
                code="CLAUDE_MODERN_FIELD_FORBIDDEN",
                message="modern Claude compile rejects categories and hook_options",
                status_code=422,
            )
        if payload.carriers.b2 and payload.runtime is None:
            # Defense-in-depth for direct callers: over the wire the Pydantic
            # model already rejects b2-without-runtime before this runs.
            raise AppError(
                code="RUNTIME_REQUIRED",
                message="carriers.b2 requires runtime session facts",
                status_code=422,
            )
        return
    # legacy: the compile route is o2-only by capability profile.
    if payload.carriers.a1 or payload.carriers.b2 or not payload.carriers.o2:
        raise AppError(
            code="UNSUPPORTED_INTERVENTION_CAPABILITY",
            message="the legacy compile route supports only the o2 carrier",
            status_code=422,
        )
    if payload.adapter_variant == "modern":
        if not payload.finding_ids:
            raise AppError(
                code="CLAUDE_MODERN_FINDINGS_REQUIRED",
                message="modern Claude compile requires at least one finding id",
                status_code=422,
            )
        if payload.categories or payload.hook_options is not None:
            raise AppError(
                code="CLAUDE_MODERN_FIELD_FORBIDDEN",
                message="modern Claude compile rejects categories and hook_options",
                status_code=422,
            )
        if payload.carriers.b2 and payload.runtime is None:
            # Defense-in-depth for direct callers: over the wire the Pydantic
            # model already rejects b2-without-runtime before this runs.
            raise AppError(
                code="RUNTIME_REQUIRED",
                message="carriers.b2 requires runtime session facts",
                status_code=422,
            )
        return
    # legacy: the compile route is o2-only by capability profile.
    if payload.carriers.a1 or payload.carriers.b2 or not payload.carriers.o2:
        raise AppError(
            code="UNSUPPORTED_INTERVENTION_CAPABILITY",
            message="the legacy compile route supports only the o2 carrier",
            status_code=422,
        )


@router.post(
    "/{session_id}/redundancy/constraints/compile",
    response_model=ClientConstraintBundleResponse,
)
def compile_redundancy_constraints(
    session_id: str,
    payload: CompileConstraintsRequest,
    request: Request,
    db: DbSession,
):
    session = _read_existing_session(db, session_id)
    if session is None:
        raise NotFoundError(
            code="SESSION_NOT_FOUND",
            message="Session not found",
        )

    # Route boundary, before any service call: only Claude takes the generic
    # compile route. Historic direct sessions are read-only (410) and a
    # polluted historic identity is a conflict (409); active Hermes/OpenClaw
    # sessions compile through their own adapter routes (422 here).
    try:
        classification = classify_legacy_direct_record(
            session.source_kind, session.agent_kind, session.ingress_kind
        )
    except LegacyDirectIdentityContractError as exc:
        raise AppError(
            code=exc.error_code,
            message=str(exc),
            status_code=409,
        ) from exc
    if classification == LEGACY_READ_ONLY:
        raise AppError(
            code="LEGACY_DIRECT_SESSION_READ_ONLY",
            message="historic direct sessions are read-only and cannot compile",
            status_code=410,
        )
    if session.agent_kind in ("hermes", "openclaw"):
        raise AppError(
            code="INTERVENTION_ROUTE_UNSUPPORTED",
            message=(
                f"agent {session.agent_kind!r} does not use the generic compile "
                "route; it compiles through its own adapter"
            ),
            status_code=422,
        )

    _validate_claude_compile_request(payload)

    service = request.app.state.redundancy_service
    try:
        artifact = service.compile_constraints(
            db,
            session_id,
            payload.finding_ids,
            payload.level,
            adapter_variant=payload.adapter_variant,
            policy_revision=payload.policy_revision,
            categories=tuple(payload.categories),
            carriers={
                "a1": payload.carriers.a1,
                "o2": payload.carriers.o2,
                "b2": payload.carriers.b2,
            },
            runtime=payload.runtime,
            audit_dir=payload.audit_dir,
            hook_options=payload.hook_options,
        )
        if artifact.artifact_schema_version == 3:
            return ClientClaudeLaunchBundleResponse(
                deployment_id=artifact.deployment_id,
                artifact_schema_version=artifact.artifact_schema_version,
                source_session_id=artifact.source_session_id,
                level=artifact.level,
                selected_finding_ids=artifact.selected_finding_ids,
                prompt_text=artifact.prompt_text,
                session_scoped=artifact.session_scoped,
                status=artifact.status,
                adapter_variant=artifact.adapter_variant,
                policy_revision=artifact.policy_revision,
                delivery_receipt_ids=artifact.delivery_receipt_ids,
                settings_json=artifact.settings_json,
                hook_runner_argv=artifact.hook_runner_argv,
                pattern_summary=artifact.pattern_summary,
                skill_actions=artifact.skill_actions,
                mcp_config_json=artifact.mcp_config_json,
                supervised_mode=artifact.supervised_mode,
                carriers=artifact.carriers,
                canonical_json=artifact.canonical_json,
            )
        # Only schema 3 exists now: anything else is a service error, never
        # a shape downgrade.
        raise ValueError(
            f"unsupported constraint artifact schema: {artifact.artifact_schema_version}"
        )
    except RedundancyClientError as exc:
        raise _client_error(exc) from exc
    except AppError:
        raise
    except Exception as exc:
        raise AppError(
            code="CONSTRAINT_COMPILE_FAILED",
            message="Constraint compilation failed",
            status_code=500,
        ) from exc


__all__ = ["router"]
