"""Authenticated OpenClaw bridge: correlation, gate, context and health.

The wire layer of the OpenClaw route. It authenticates the call, validates
the wire shape, delegates to the correlation coordinator (8A) and the typed
OpenClaw adapter (gate/context/health), and maps coded errors onto HTTP. It
never reads telemetry rows, never renders decisions, and never accepts
diagnostic events, prompt text, trace ids or run ids. Tool names and params
enter only through the versioned ``openclaw-tool-events-v1`` route, for an
already registered call, and are stored only as normalized evidence; the v1
correlation protocol still carries the identity pair alone.
"""

from __future__ import annotations

import logging
import os
import secrets
from datetime import datetime, timezone
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)
from sqlalchemy.exc import SQLAlchemyError

from src.engine.agent_adapters.openclaw import (
    OpenClawAdapterError,
    OpenClawClientHealthReport,
)
from src.engine.agent_adapters.openclaw_correlation import (
    OpenClawCorrelationCoordinator,
    OpenClawCorrelationError,
    OpenClawCorrelationRegistration,
)
from src.engine.agent_adapters.openclaw_intervention import OpenClawInterventionService
from src.engine.agent_adapters.openclaw_tool_evidence import (
    OpenClawToolEvent,
    OpenClawToolEvidenceError,
    OpenClawToolEvidenceRecorder,
)
from src.engine.collection.ingestion.otel_persistence import advance_analysis_revisions
from src.engine.platform.api.deps import DbSession
from src.engine.platform.api.telemetry import _maybe_submit_for_analysis
from src.engine.platform.foundation.config import Settings

router = APIRouter(prefix="/openclaw-bridge", tags=["openclaw-bridge"])
logger = logging.getLogger(__name__)
_TOOL_EVIDENCE = OpenClawToolEvidenceRecorder()


class _StrictBridgeModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OpenClawCorrelationRequest(_StrictBridgeModel):
    schema_version: Literal["openclaw-bridge-v1"]
    session_id: str = Field(min_length=1)
    tool_call_id: str = Field(min_length=1)


class OpenClawStatusResponse(_StrictBridgeModel):
    schema_version: Literal["openclaw-bridge-v1"] = "openclaw-bridge-v1"
    ready: bool
    reason_code: str | None = None
    adapter_health_status: Literal["healthy", "degraded", "unavailable"] | None = None
    adapter_health_reason_code: str | None = None
    client_failed_request_count: int = 0


class OpenClawClientHealthPayload(_StrictBridgeModel):
    client_instance_id: str = Field(min_length=1)
    status: Literal["healthy", "degraded", "unavailable"]
    reason_code: str | None = None
    failed_request_count: int = Field(ge=0)

    @model_validator(mode="after")
    def _reason_matches_status(self) -> "OpenClawClientHealthPayload":
        if self.status == "healthy":
            if self.reason_code is not None:
                raise ValueError(
                    "a healthy client report must not carry a reason_code"
                )
        elif not self.reason_code or not self.reason_code.strip():
            raise ValueError(f"{self.status!r} requires a non-blank reason_code")
        return self


class OpenClawHealthRequest(_StrictBridgeModel):
    schema_version: Literal["openclaw-bridge-v1"]
    client_instance_id: str = Field(min_length=1)
    status: Literal["healthy", "degraded", "unavailable"]
    reason_code: str | None = None
    failed_request_count: int = Field(ge=0)

    @model_validator(mode="after")
    def _reason_matches_status(self) -> "OpenClawHealthRequest":
        if self.status == "healthy":
            if self.reason_code is not None:
                raise ValueError(
                    "a healthy client report must not carry a reason_code"
                )
        elif not self.reason_code or not self.reason_code.strip():
            raise ValueError(f"{self.status!r} requires a non-blank reason_code")
        return self


class OpenClawHealthResponse(_StrictBridgeModel):
    """The outbound health reply the plugin validates strictly (Phase 11 §1.4).

    ``accepted`` is always exactly ``True`` — the bridge never emits a
    not-accepted 200 — and the status/reason pairing mirrors the request's
    own rule, so the backend cannot produce a 200 the plugin must reject.
    """

    schema_version: Literal["openclaw-bridge-v1"] = "openclaw-bridge-v1"
    accepted: Literal[True] = True
    adapter_health_status: Literal["healthy", "degraded", "unavailable"]
    adapter_health_reason_code: str | None = None

    @model_validator(mode="after")
    def _reason_matches_status(self) -> "OpenClawHealthResponse":
        if self.adapter_health_status == "healthy":
            if self.adapter_health_reason_code is not None:
                raise ValueError(
                    "a healthy health reply must not carry a reason_code"
                )
        elif (
            not self.adapter_health_reason_code
            or not self.adapter_health_reason_code.strip()
        ):
            raise ValueError(
                f"{self.adapter_health_status!r} requires a non-blank "
                "reason_code"
            )
        return self


class OpenClawContextResponse(_StrictBridgeModel):
    schema_version: Literal["openclaw-bridge-v1"] = "openclaw-bridge-v1"
    session_id: str
    analysis_revision: int
    status: Literal["not_ready", "empty", "prompt", "error"]
    prompt_text: str | None = None
    prompt_sha256: str | None = None
    error_code: str | None = None


class OpenClawGateResponse(_StrictBridgeModel):
    schema_version: Literal["openclaw-bridge-v1"] = "openclaw-bridge-v1"
    session_id: str
    decision: Literal["allow", "block"]
    message: str | None = None


class OpenClawToolEventRequest(_StrictBridgeModel):
    """One forwarded host tool event (``openclaw-tool-events-v1``)."""

    schema_version: Literal["openclaw-tool-events-v1"]
    tool_call_id: str = Field(min_length=1)
    phase: Literal["before", "after"]
    tool_name: str = Field(min_length=1)
    params: dict
    host_sequence: int = Field(ge=0)
    workspace_dir: str | None = None
    tool_kind: str | None = None
    tool_input_kind: str | None = None
    status: str | None = None
    exit_code: int | None = None
    duration_ms: float | None = Field(default=None, ge=0)
    output: str | None = None
    error: str | None = None

    @model_validator(mode="after")
    def _phase_fields(self) -> "OpenClawToolEventRequest":
        after_fields = (self.status, self.exit_code, self.duration_ms, self.output, self.error)
        if self.phase == "before" and any(value is not None for value in after_fields):
            raise ValueError("a before event carries no result fields")
        if self.phase == "after" and not (self.status and self.status.strip()):
            raise ValueError("an after event requires the host status")
        return self


class OpenClawToolEventResponse(_StrictBridgeModel):
    schema_version: Literal["openclaw-tool-events-v1"] = "openclaw-tool-events-v1"
    session_id: str
    tool_call_id: str
    phase: Literal["before", "after"]
    state: Literal["pending", "bound"]
    recorded: bool


class OpenClawInterventionRequest(_StrictBridgeModel):
    """The operator's whole intervention configuration for one session."""

    schema_version: Literal["openclaw-intervention-v1"]
    enabled: bool
    finding_ids: list[str] = Field(default_factory=list)
    policy_revision: str | None = None
    level: str | None = None
    workspace_dir: str | None = None
    balance_followup: Literal["off", "observe"] = "off"
    followup_state_path: str | None = None

    @model_validator(mode="after")
    def _enabled_needs_a_selection(self) -> "OpenClawInterventionRequest":
        if self.enabled and not (self.finding_ids and self.policy_revision and self.level):
            raise ValueError("enabling requires finding_ids, policy_revision and level")
        if self.balance_followup == "off":
            if self.followup_state_path is not None:
                raise ValueError("followup_state_path requires balance_followup")
        elif not self.enabled:
            raise ValueError("balance_followup requires an enabled configuration")
        elif not (self.followup_state_path and os.path.isabs(self.followup_state_path)):
            raise ValueError("balance_followup requires an absolute followup_state_path")
        return self


class OpenClawInterventionResponse(_StrictBridgeModel):
    schema_version: Literal["openclaw-intervention-v1"] = "openclaw-intervention-v1"
    session_id: str
    status: Literal["none", "disabled", "not_ready", "stale", "active"]
    config: dict | None = None
    reason_code: str | None = None


class OpenClawToolCheckRequest(_StrictBridgeModel):
    schema_version: Literal["openclaw-tool-check-v1"]
    tool_call_id: str = Field(min_length=1)


class OpenClawToolCheckResponse(_StrictBridgeModel):
    schema_version: Literal["openclaw-tool-check-v1"] = "openclaw-tool-check-v1"
    session_id: str
    tool_call_id: str
    decision: Literal["allow", "deny", "ask", "annotate", "unsupported"]
    intervention_status: Literal["none", "disabled", "not_ready", "stale", "active"]
    host_reply: dict | None = None
    context_text: str | None = None
    reason_code: str | None = None


class OpenClawUserTurnRequest(_StrictBridgeModel):
    """One user message's run boundary; it carries no conversation content."""

    schema_version: Literal["openclaw-user-turn-v1"]


class OpenClawUserTurnResponse(_StrictBridgeModel):
    schema_version: Literal["openclaw-user-turn-v1"] = "openclaw-user-turn-v1"
    session_id: str
    observed: bool


class OpenClawSupervisedCancelRequest(_StrictBridgeModel):
    schema_version: Literal["openclaw-supervised-cancel-v1"]
    tool_call_id: str = Field(min_length=1)


class OpenClawSupervisedCancelResponse(_StrictBridgeModel):
    schema_version: Literal["openclaw-supervised-cancel-v1"] = "openclaw-supervised-cancel-v1"
    session_id: str
    tool_call_id: str
    execution_id: str
    cleanup_request_id: str
    cleanup_target_id: str


class OpenClawCorrelationResponse(_StrictBridgeModel):
    schema_version: Literal["openclaw-bridge-v1"] = "openclaw-bridge-v1"
    session_id: str
    tool_call_id: str
    state: Literal["pending", "bound"]


def _authenticate(request: Request) -> None:
    configured = getattr(request.app.state, "settings", None)
    if configured is None:
        configured = Settings()
    expected = configured.openclaw_bridge_token
    if not expected:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "OPENCLAW_BRIDGE_AUTH_UNCONFIGURED",
                "detail": "OpenClaw bridge authentication is not configured.",
            },
        )

    authorization = request.headers.get("authorization")
    prefix = "Bearer "
    supplied = (
        authorization[len(prefix) :]
        if isinstance(authorization, str) and authorization.startswith(prefix)
        else ""
    )
    if not supplied or not secrets.compare_digest(supplied, expected):
        raise HTTPException(
            status_code=401,
            detail={"code": "OPENCLAW_BRIDGE_AUTH_REJECTED",
                    "detail": "Invalid bridge authentication."},
        )


BridgeAuth = Annotated[None, Depends(_authenticate)]


def _route_coordinator(request: Request) -> OpenClawCorrelationCoordinator:
    coordinator = getattr(
        request.app.state, "openclaw_correlation_coordinator", None
    )
    if coordinator is None:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "OPENCLAW_CORRELATION_ROUTE_UNCONFIGURED",
                "detail": "no OpenClaw correlation coordinator is configured"
                " on this route",
            },
        )
    return coordinator


def _contract_422(exc: OpenClawCorrelationError) -> HTTPException:
    return HTTPException(
        status_code=422,
        detail={"code": exc.code, "detail": str(exc)},
    )


def _payload_422(exc: Exception) -> HTTPException:
    return HTTPException(
        status_code=422,
        detail={
            "code": "OPENCLAW_BRIDGE_PAYLOAD_INVALID",
            "detail": str(exc),
        },
    )


def _adapter_reply_422(detail: str) -> HTTPException:
    return HTTPException(
        status_code=422,
        detail={"code": "OPENCLAW_ADAPTER_REPLY_INVALID", "detail": detail},
    )


def _route_adapter(request: Request):
    """The injected OpenClaw adapter, or a coded 503 when the route is absent."""
    adapter = getattr(request.app.state, "openclaw_adapter", None)
    if adapter is None:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "OPENCLAW_ROUTE_ADAPTER_UNCONFIGURED",
                "detail": "no OpenClaw adapter is configured on this route",
            },
        )
    return adapter


def _adapter_health_dict(adapter) -> dict:
    """Project the adapter's typed health, refusing unknown shapes."""
    health = adapter.health()
    status = getattr(getattr(health, "status", None), "value", None)
    if status not in ("healthy", "degraded", "unavailable"):
        raise _adapter_reply_422(f"unknown adapter health status {status!r}")
    return {
        "adapter_health_status": status,
        "adapter_health_reason_code": getattr(health, "reason_code", None),
    }


def _transient_503(adapter, exc: Exception) -> HTTPException:
    """The ONLY 503 path: a temporary backend failure, surfaced in health."""
    try:
        adapter.mark_backend_degraded("OPENCLAW_BRIDGE_UNAVAILABLE")
    except OpenClawAdapterError:
        pass
    return HTTPException(
        status_code=503,
        detail={
            "code": "OPENCLAW_BRIDGE_BACKEND_UNAVAILABLE",
            "detail": f"temporary OpenClaw backend failure: {exc}",
        },
    )


@router.post("/correlations", response_model=OpenClawCorrelationResponse)
async def post_correlation(
    request: Request,
    db: DbSession,
    _auth: BridgeAuth,
) -> OpenClawCorrelationResponse:
    coordinator = _route_coordinator(request)
    try:
        raw_payload = await request.json()
        payload = OpenClawCorrelationRequest.model_validate(raw_payload)
    except (ValueError, TypeError, ValidationError) as exc:
        raise _payload_422(exc) from exc
    try:
        result = coordinator.register(
            db,
            OpenClawCorrelationRegistration(
                session_id=payload.session_id,
                tool_call_id=payload.tool_call_id,
            ),
        )
        db.commit()
    except OpenClawCorrelationError as exc:
        db.rollback()
        raise _contract_422(exc) from exc
    except (OSError, SQLAlchemyError) as exc:
        db.rollback()
        raise HTTPException(
            status_code=503,
            detail={
                "code": "OPENCLAW_CORRELATION_BACKEND_UNAVAILABLE",
                "detail": f"temporary OpenClaw correlation backend failure: {exc}",
            },
        ) from exc

    # Only after a successful commit may analysis be offered the newly
    # attributed sessions; a failed commit never reaches the scheduler.
    if result.changed_session_ids:
        _maybe_submit_for_analysis(request, set(result.changed_session_ids))

    return OpenClawCorrelationResponse(
        session_id=result.session_id,
        tool_call_id=result.tool_call_id,
        state=result.state,
    )


@router.post(
    "/sessions/{session_id}/tool-events",
    response_model=OpenClawToolEventResponse,
)
async def post_tool_event(
    session_id: str,
    request: Request,
    db: DbSession,
    _auth: BridgeAuth,
) -> OpenClawToolEventResponse:
    """Record one verified tool event of a registered call.

    Only after the evidence commits does a bound call's session get a new
    analysis input revision and an analysis offer; a pending call waits for
    its binding.
    """
    _route_coordinator(request)
    try:
        payload = OpenClawToolEventRequest.model_validate(await request.json())
    except (ValueError, TypeError, ValidationError) as exc:
        raise _payload_422(exc) from exc
    if not session_id.strip():
        raise _payload_422("session_id must be a non-blank string")
    try:
        result = _TOOL_EVIDENCE.record(
            db,
            OpenClawToolEvent(
                session_id=session_id,
                tool_call_id=payload.tool_call_id,
                phase=payload.phase,
                host_tool_name=payload.tool_name,
                params=payload.params,
                host_sequence=payload.host_sequence,
                workspace_dir=payload.workspace_dir,
                tool_kind=payload.tool_kind,
                tool_input_kind=payload.tool_input_kind,
                status=payload.status,
                exit_code=payload.exit_code,
                duration_ms=payload.duration_ms,
                output=payload.output,
                error=payload.error,
            ),
        )
        if result.changed_session_ids:
            advance_analysis_revisions(db, set(result.changed_session_ids))
        db.commit()
    except OpenClawToolEvidenceError as exc:
        db.rollback()
        raise HTTPException(
            status_code=422, detail={"code": exc.code, "detail": str(exc)}
        ) from exc
    except (OSError, SQLAlchemyError) as exc:
        db.rollback()
        raise HTTPException(
            status_code=503,
            detail={
                "code": "OPENCLAW_TOOL_EVENTS_BACKEND_UNAVAILABLE",
                "detail": f"temporary OpenClaw tool-event backend failure: {exc}",
            },
        ) from exc
    if result.changed_session_ids:
        _maybe_submit_for_analysis(request, set(result.changed_session_ids))
    if result.recorded:
        OpenClawInterventionService.observe_tool_event(
            db, session_id, payload.tool_call_id, payload.phase,
            workspace_dir=payload.workspace_dir,
        )
    return OpenClawToolEventResponse(
        session_id=session_id,
        tool_call_id=payload.tool_call_id,
        phase=payload.phase,
        state=result.state,
        recorded=result.recorded,
    )


def _intervention_reply(service, db, session_id: str) -> OpenClawInterventionResponse:
    state = service.state(db, session_id)
    return OpenClawInterventionResponse(
        session_id=session_id,
        status=state.status,
        config=state.config,
        reason_code=state.reason_code,
    )


def _intervention_error(exc: ValueError) -> HTTPException:
    return HTTPException(
        status_code=422,
        detail={
            "code": getattr(exc, "code", "OPENCLAW_INTERVENTION_INVALID"),
            "detail": str(exc),
        },
    )


@router.put(
    "/sessions/{session_id}/intervention",
    response_model=OpenClawInterventionResponse,
)
async def put_intervention(
    session_id: str,
    request: Request,
    db: DbSession,
    _auth: BridgeAuth,
) -> OpenClawInterventionResponse:
    """Replace (or disable) the operator's intervention configuration.

    Operator-only: it is not a model tool and it never goes through the
    Claude-only compile path.
    """
    adapter = _route_adapter(request)
    try:
        payload = OpenClawInterventionRequest.model_validate(await request.json())
    except (ValueError, TypeError, ValidationError) as exc:
        raise _payload_422(exc) from exc
    service = OpenClawInterventionService(adapter)
    try:
        if payload.enabled:
            service.activate(
                db,
                session_id,
                finding_ids=tuple(payload.finding_ids),
                policy_revision=payload.policy_revision,
                level=payload.level,
                workspace_dir=payload.workspace_dir,
                now=datetime.now(timezone.utc).replace(tzinfo=None),
                followup_state_path=(
                    payload.followup_state_path
                    if payload.balance_followup == "observe" else None
                ),
            )
        else:
            service.disable(db, session_id)
        db.commit()
        return _intervention_reply(service, db, session_id)
    except ValueError as exc:
        db.rollback()
        raise _intervention_error(exc) from exc
    except (OSError, SQLAlchemyError) as exc:
        db.rollback()
        raise _transient_503(adapter, exc) from exc


@router.get(
    "/sessions/{session_id}/intervention",
    response_model=OpenClawInterventionResponse,
)
def get_intervention(
    session_id: str,
    request: Request,
    db: DbSession,
    _auth: BridgeAuth,
) -> OpenClawInterventionResponse:
    """Read the configuration back with its current status."""
    adapter = _route_adapter(request)
    try:
        return _intervention_reply(OpenClawInterventionService(adapter), db, session_id)
    except ValueError as exc:
        raise _intervention_error(exc) from exc
    except (OSError, SQLAlchemyError) as exc:
        raise _transient_503(adapter, exc) from exc


@router.post(
    "/sessions/{session_id}/tool-check",
    response_model=OpenClawToolCheckResponse,
)
async def post_tool_check(
    session_id: str,
    request: Request,
    db: DbSession,
    _auth: BridgeAuth,
) -> OpenClawToolCheckResponse:
    """Gate one registered call from its recorded before evidence.

    The decision is the shared evaluator's; the configuration, confirmations
    and ledger come from the server, never from the request.
    """
    adapter = _route_adapter(request)
    try:
        payload = OpenClawToolCheckRequest.model_validate(await request.json())
    except (ValueError, TypeError, ValidationError) as exc:
        raise _payload_422(exc) from exc
    try:
        check = OpenClawInterventionService(adapter).check_tool_call(
            db, session_id, payload.tool_call_id
        )
    except ValueError as exc:
        raise _intervention_error(exc) from exc
    except (OSError, SQLAlchemyError) as exc:
        raise _transient_503(adapter, exc) from exc
    if check.decision == "deny":
        OpenClawInterventionService.observe_gate_deny(
            db, session_id, payload.tool_call_id, check.host_reply["blockReason"]
        )
    return OpenClawToolCheckResponse(
        session_id=session_id,
        tool_call_id=payload.tool_call_id,
        decision=check.decision,
        intervention_status=check.intervention_status,
        host_reply=check.host_reply,
        context_text=check.context_text,
        reason_code=check.reason_code,
    )


@router.post(
    "/sessions/{session_id}/user-turns",
    response_model=OpenClawUserTurnResponse,
)
async def post_user_turn(
    session_id: str,
    request: Request,
    db: DbSession,
    _auth: BridgeAuth,
) -> OpenClawUserTurnResponse:
    """One user message's run boundary: the followup's turn advances.

    ``observed`` says only whether the session observes; followup never
    fails this call.
    """
    try:
        OpenClawUserTurnRequest.model_validate(await request.json())
    except (ValueError, TypeError, ValidationError) as exc:
        raise _payload_422(exc) from exc
    observed = OpenClawInterventionService.observe_user_turn(db, session_id)
    return OpenClawUserTurnResponse(session_id=session_id, observed=observed)


@router.post(
    "/sessions/{session_id}/supervised-cancel",
    response_model=OpenClawSupervisedCancelResponse,
)
async def post_supervised_cancel(
    session_id: str,
    request: Request,
    db: DbSession,
    _auth: BridgeAuth,
) -> OpenClawSupervisedCancelResponse:
    """Ask the supervised executor to cancel one call's running execution.

    Operator-side: the authorization comes from the session's active
    selection, never from the request; the executor's own claim loop does
    the termination.
    """
    adapter = _route_adapter(request)
    try:
        payload = OpenClawSupervisedCancelRequest.model_validate(await request.json())
    except (ValueError, TypeError, ValidationError) as exc:
        raise _payload_422(exc) from exc
    try:
        snapshot = OpenClawInterventionService(adapter).request_supervised_cancel(
            db,
            session_id,
            payload.tool_call_id,
            now=datetime.now(timezone.utc),
        )
        db.commit()
    except ValueError as exc:
        db.rollback()
        raise _intervention_error(exc) from exc
    except (OSError, SQLAlchemyError) as exc:
        db.rollback()
        raise _transient_503(adapter, exc) from exc
    return OpenClawSupervisedCancelResponse(
        session_id=session_id,
        tool_call_id=payload.tool_call_id,
        execution_id=snapshot["execution_id"],
        cleanup_request_id=snapshot["request_id"],
        cleanup_target_id=snapshot["target_id"],
    )


@router.get("/status", response_model=OpenClawStatusResponse)
def get_status(request: Request, _auth: BridgeAuth) -> OpenClawStatusResponse:
    """Report readiness without ever lying: correlation and adapter halves."""
    state = request.app.state
    coordinator = getattr(state, "openclaw_correlation_coordinator", None)
    adapter = getattr(state, "openclaw_adapter", None)
    if coordinator is None:
        return OpenClawStatusResponse(
            ready=False,
            reason_code="OPENCLAW_CORRELATION_ROUTE_UNCONFIGURED",
            adapter_health_status="unavailable",
            adapter_health_reason_code="OPENCLAW_CORRELATION_ROUTE_UNCONFIGURED",
        )
    if adapter is None:
        return OpenClawStatusResponse(
            ready=False,
            reason_code="OPENCLAW_ROUTE_ADAPTER_UNCONFIGURED",
            adapter_health_status="unavailable",
            adapter_health_reason_code="OPENCLAW_ROUTE_ADAPTER_UNCONFIGURED",
            client_failed_request_count=int(
                getattr(
                    state, "openclaw_last_client_failed_request_count", 0
                )
                or 0
            ),
        )
    health_fields = _adapter_health_dict(adapter)
    client_failed = getattr(adapter, "failed_request_count", None)
    if client_failed is None:
        client_failed = getattr(
            state, "openclaw_last_client_failed_request_count", 0
        )
    return OpenClawStatusResponse(
        ready=True,
        reason_code=None,
        client_failed_request_count=int(client_failed),
        **health_fields,
    )


@router.post("/health", response_model=OpenClawHealthResponse)
def post_health(
    payload: OpenClawHealthRequest,
    request: Request,
    _auth: BridgeAuth,
) -> OpenClawHealthResponse:
    """Record the plugin's health snapshot; only degradation moves downward."""
    adapter = _route_adapter(request)
    report = OpenClawClientHealthReport(
        client_instance_id=payload.client_instance_id,
        status=payload.status,
        reason_code=payload.reason_code,
        failed_request_count=payload.failed_request_count,
    )
    try:
        health = adapter.report_client_health(report)
    except OpenClawAdapterError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": exc.code, "detail": str(exc)},
        ) from exc
    except (OSError, SQLAlchemyError) as exc:
        raise _transient_503(adapter, exc) from exc
    request.app.state.openclaw_last_client_failed_request_count = int(
        payload.failed_request_count
    )
    status = getattr(getattr(health, "status", None), "value", None)
    if status not in ("healthy", "degraded", "unavailable"):
        raise _adapter_reply_422(f"unknown adapter health status {status!r}")
    try:
        return OpenClawHealthResponse(
            adapter_health_status=status,
            adapter_health_reason_code=getattr(health, "reason_code", None),
        )
    except ValidationError as exc:
        # An adapter health that violates the reply pairing can never be
        # serialized as a success 200 the plugin would have to reject.
        raise HTTPException(
            status_code=500,
            detail={
                "code": "OPENCLAW_HEALTH_REPLY_INVALID",
                "detail": str(exc),
            },
        ) from exc


@router.get(
    "/sessions/{session_id}/context",
    response_model=OpenClawContextResponse,
)
def get_context(
    session_id: str,
    request: Request,
    db: DbSession,
    _auth: BridgeAuth,
) -> OpenClawContextResponse:
    """Delegate to the adapter's typed context result and nothing else."""
    adapter = _route_adapter(request)
    if not session_id.strip():
        raise _payload_422("session_id must be a non-blank string")
    try:
        result = adapter.build_context(db, session_id)
    except OpenClawAdapterError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": exc.code, "detail": str(exc)},
        ) from exc
    except (OSError, SQLAlchemyError) as exc:
        raise _transient_503(adapter, exc) from exc
    status = getattr(result, "status", None)
    if status not in ("not_ready", "empty", "prompt", "error"):
        raise _adapter_reply_422(f"unknown context status {status!r}")
    return OpenClawContextResponse(
        session_id=result.session_id,
        analysis_revision=int(result.analysis_revision),
        status=status,
        prompt_text=result.prompt_text,
        prompt_sha256=result.prompt_sha256,
        error_code=result.error_code,
    )


@router.get(
    "/sessions/{session_id}/tool-gate",
    response_model=OpenClawGateResponse,
)
def get_tool_gate(
    session_id: str,
    request: Request,
    db: DbSession,
    _auth: BridgeAuth,
    action_identity: str,
) -> OpenClawGateResponse:
    """Answer one gate query; ``action_identity`` is the only decision input."""
    adapter = _route_adapter(request)
    if not session_id.strip():
        raise _payload_422("session_id must be a non-blank string")
    if not action_identity.strip():
        raise _payload_422("action_identity must be a non-blank string")
    try:
        result = adapter.gate(db, session_id, action_identity)
    except OpenClawAdapterError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": exc.code, "detail": str(exc)},
        ) from exc
    except (OSError, SQLAlchemyError) as exc:
        raise _transient_503(adapter, exc) from exc
    decision = getattr(result, "decision", None)
    if decision not in ("allow", "block"):
        raise _adapter_reply_422(f"unknown gate decision {decision!r}")
    return OpenClawGateResponse(
        session_id=result.session_id,
        decision=decision,
        message=result.message,
    )


__all__ = ["router"]
