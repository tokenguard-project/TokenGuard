"""Authenticated Hermes bridge: wire validation and error mapping only.

Every decision lives behind the injected :class:`~src.engine.agent_adapters.hermes.HermesAdapter`
(events commit → ingress coordinator, context, gate, health).  This module
authenticates the call, validates the Pydantic wire shape, and maps coded
errors onto HTTP responses: a contract error is a 422 ``{code, detail}``,
and only an ``OSError``/``SQLAlchemyError`` — a temporary backend failure —
degrades the adapter's health and answers 503.  It never reads or writes
``Intervention.result`` JSON and never renders deny copy of its own.
"""

from __future__ import annotations

import hashlib
import logging
import secrets
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.exc import SQLAlchemyError

from src.engine.agent_adapters.contracts import AdapterHealth, AdapterHealthStatus
from src.engine.agent_adapters.hermes import (
    HermesAdapterError,
    HermesClientHealthReport,
    HermesContextResult,
)
from src.engine.collection.ingestion.direct_agent_events import (
    DirectAgentEvent,
    DirectCorrelationError,
    DirectDispatchStateConflict,
    DirectEventContractError,
    commit_direct_agent_events,
)
from src.engine.platform.api.deps import DbSession
from src.engine.platform.foundation.config import Settings
from src.engine.platform.storage.models import Session

router = APIRouter(prefix="/hermes-bridge", tags=["hermes-bridge"])
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
_enterprise_trace_logger = logging.getLogger("src.engine.platform.enterprise_trace")


class _StrictBridgeModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HermesClientHealthPayload(_StrictBridgeModel):
    client_instance_id: str = Field(min_length=1)
    status: Literal["healthy", "degraded", "unavailable"]
    reason_code: str | None = None
    queued_event_count: int = Field(ge=0)
    dropped_event_count: int = Field(ge=0)


class HermesEventsRequest(_StrictBridgeModel):
    schema_version: Literal["hermes-bridge-v1"]
    events: list[DirectAgentEvent] = Field(min_length=1, max_length=64)
    client_health: HermesClientHealthPayload | None = None


class HermesEventsResponse(_StrictBridgeModel):
    schema_version: Literal["hermes-bridge-v1"] = "hermes-bridge-v1"
    signal_type: Literal["hermes_diagnostics"] = "hermes_diagnostics"
    new_count: int
    duplicate_count: int
    error_count: int


class HermesStatusResponse(_StrictBridgeModel):
    schema_version: Literal["hermes-bridge-v1"] = "hermes-bridge-v1"
    ready: bool
    adapter_health_status: Literal["healthy", "degraded", "unavailable"] | None = None
    adapter_health_reason_code: str | None = None
    client_dropped_event_count: int = 0


class HermesContextResponse(_StrictBridgeModel):
    session_id: str
    analysis_revision: int
    status: Literal["not_ready", "empty", "prompt", "error"]
    prompt_text: str | None = None
    prompt_sha256: str | None = None
    error_code: str | None = None
    schema_version: Literal["hermes-bridge-v1"] = "hermes-bridge-v1"
    level: Literal["L3"] = "L3"


class HermesToolGateResponse(_StrictBridgeModel):
    session_id: str
    decision: Literal["allow", "block"]
    message: str | None = None
    schema_version: Literal["hermes-bridge-v1"] = "hermes-bridge-v1"


def _authenticate(request: Request) -> None:
    configured = getattr(request.app.state, "settings", None)
    if configured is None:
        configured = Settings()
    expected = configured.hermes_bridge_token
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="Hermes bridge authentication is not configured.",
        )

    authorization = request.headers.get("authorization")
    prefix = "Bearer "
    supplied = (
        authorization[len(prefix) :]
        if isinstance(authorization, str) and authorization.startswith(prefix)
        else ""
    )
    if not supplied or not secrets.compare_digest(supplied, expected):
        raise HTTPException(status_code=401, detail="Invalid bridge authentication.")


BridgeAuth = Annotated[None, Depends(_authenticate)]


def _settings_for(request: Request) -> Settings:
    configured = getattr(request.app.state, "settings", None)
    return configured if configured is not None else Settings()


def _session_revision(db, session_id: str) -> int:
    session = db.get(Session, session_id)
    return int(session.analysis_input_revision or 0) if session is not None else 0


def _route_adapter(request: Request):
    """The injected Hermes adapter, or a coded 503 when the route is absent.

    ``ready`` never lies: without an adapter *and* a coordinator on app state
    this bridge has no Hermes route, and nothing below may improvise one.
    """
    state = request.app.state
    adapter = getattr(state, "hermes_adapter", None)
    coordinator = getattr(state, "hermes_ingress_coordinator", None)
    if adapter is None or coordinator is None:
        raise HTTPException(
            status_code=503,
            detail={"code": "HERMES_ROUTE_UNCONFIGURED",
                    "detail": "no Hermes adapter is configured on this route"},
        )
    return adapter, coordinator


def _contract_422(exc: Exception) -> HTTPException:
    code = getattr(exc, "code", type(exc).__name__)
    return HTTPException(
        status_code=422,
        detail={"code": code, "detail": str(exc)},
    )


# The degradation marker THIS bridge owns.  Only a failure carrying it can be
# healed by this bridge's own later success; a degradation from any other
# source (e.g. the plugin's own health report) is never silently healed.
_BRIDGE_DEGRADED_REASON = "HERMES_BACKEND_UNAVAILABLE"


def _transient_503(adapter, exc: Exception) -> HTTPException:
    """The ONLY 503 path: a temporary backend failure, surfaced in health."""
    adapter.mark_backend_degraded(_BRIDGE_DEGRADED_REASON)
    return HTTPException(
        status_code=503,
        detail={"code": _BRIDGE_DEGRADED_REASON,
                "detail": f"temporary Hermes backend failure: {exc}"},
    )


def _restore_bridge_degradation(adapter) -> None:
    """Heal exactly the transient degradation this bridge itself marked.

    The bridge is the outer runtime that owns the adapter's health
    transitions: its own ``HERMES_BACKEND_UNAVAILABLE`` marker means the last
    failure was a temporary backend failure, so a fully successful dispatch —
    raw commit plus the coordinator's whole watermark ladder — is the proof
    the backend is back.  A degraded state from any other source is left
    untouched; health never silently heals a foreign reason.
    """
    health = adapter.health()
    if (
        getattr(health.status, "value", None) == "degraded"
        and health.reason_code == _BRIDGE_DEGRADED_REASON
    ):
        adapter._health = AdapterHealth(
            adapter_key=adapter.key,
            status=AdapterHealthStatus.HEALTHY,
            reason_code=None,
        )


def _context_response(result: HermesContextResult) -> HermesContextResponse:
    return HermesContextResponse(
        session_id=result.session_id,
        analysis_revision=result.analysis_revision,
        status=result.status,
        prompt_text=result.prompt_text,
        prompt_sha256=result.prompt_sha256,
        error_code=result.error_code,
    )


# ── Exposure log (wire-side audit only; not a decision input) ────────────────


def _ensure_context_exposure_handler() -> None:
    if logger.hasHandlers():
        return

    handler = logging.StreamHandler()
    handler.setLevel(logging.INFO)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    logger.addHandler(handler)
    logger.propagate = False


def _log_context_exposure(
    *,
    session_id: str,
    mode: str,
    candidate_status: str,
    candidate_revision: int,
    candidate_sha256: str | None,
    delivered_status: str,
    delivered_revision: int,
    delivered_sha256: str | None,
    error_code: str | None,
) -> None:
    _ensure_context_exposure_handler()
    logger.info(
        "hermes_context_exposure session_id=%s mode=%s "
        "candidate_status=%s candidate_revision=%s candidate_sha256=%s "
        "delivered_status=%s delivered_revision=%s delivered_sha256=%s "
        "error_code=%s",
        session_id,
        mode,
        candidate_status,
        candidate_revision,
        candidate_sha256,
        delivered_status,
        delivered_revision,
        delivered_sha256,
        error_code,
    )


def _schedule_enterprise_trace_capture(request: Request, batch: object) -> None:
    """Hand committed diagnostics to an optional fail-open background service."""
    service = getattr(request.app.state, "enterprise_trace_capture_service", None)
    if service is None:
        return
    try:
        service.submit_batch(batch)
    except Exception:  # noqa: BLE001 - trace capture must never alter LongWork delivery.
        _enterprise_trace_logger.warning(
            "enterprise_trace.capture_submit_failed", exc_info=True
        )
        return


@router.get("/status", response_model=HermesStatusResponse)
def get_status(request: Request, _auth: BridgeAuth) -> HermesStatusResponse:
    state = request.app.state
    adapter = getattr(state, "hermes_adapter", None)
    coordinator = getattr(state, "hermes_ingress_coordinator", None)
    if adapter is None or coordinator is None:
        return HermesStatusResponse(
            ready=False,
            adapter_health_status="unavailable",
            adapter_health_reason_code="HERMES_ROUTE_UNCONFIGURED",
        )
    health = adapter.health()
    client_health = adapter.client_health
    return HermesStatusResponse(
        ready=True,
        adapter_health_status=health.status.value,
        adapter_health_reason_code=health.reason_code,
        client_dropped_event_count=(
            client_health.dropped_event_count if client_health is not None else 0
        ),
    )


@router.post("/events", response_model=HermesEventsResponse)
def post_events(
    payload: HermesEventsRequest,
    request: Request,
    db: DbSession,
    _auth: BridgeAuth,
) -> HermesEventsResponse:
    adapter, coordinator = _route_adapter(request)

    if payload.client_health is not None:
        # Shape was validated by Pydantic; the healthy/degraded reason
        # combination is the adapter's own contract and is refused as 422.
        try:
            adapter.report_client_health(
                HermesClientHealthReport(
                    client_instance_id=payload.client_health.client_instance_id,
                    status=payload.client_health.status,
                    reason_code=payload.client_health.reason_code,
                    queued_event_count=payload.client_health.queued_event_count,
                    dropped_event_count=payload.client_health.dropped_event_count,
                )
            )
        except HermesAdapterError as exc:
            raise _contract_422(exc) from exc

    try:
        batch = commit_direct_agent_events(
            db,
            payload.events,
            delivery_mode="api",
            source_kind="hermes_diagnostics",
        )
        db.commit()
    except (DirectEventContractError, DirectCorrelationError) as exc:
        db.rollback()
        raise _contract_422(exc) from exc
    except (OSError, SQLAlchemyError) as exc:
        db.rollback()
        raise _transient_503(adapter, exc) from exc

    try:
        coordinator.dispatch(batch)
    except (
        DirectEventContractError,
        DirectCorrelationError,
        HermesAdapterError,
    ) as exc:
        raise _contract_422(exc) from exc
    except (OSError, SQLAlchemyError, DirectDispatchStateConflict) as exc:
        # Phase 11 §1.3: an infrastructure or dispatch-state failure after the
        # raw commit is a recoverable 503 with degraded health — never a fake
        # success and never swallowed as a duplicate.  The committed events
        # and their ledger watermarks stay exactly where the failure left
        # them, so the retry finds them.
        raise _transient_503(adapter, exc) from exc

    _restore_bridge_degradation(adapter)

    _schedule_enterprise_trace_capture(request, batch)

    new_count = len(batch.inserted_event_ids)
    return HermesEventsResponse(
        new_count=new_count,
        duplicate_count=len(batch.events) - new_count - batch.error_count,
        error_count=batch.error_count,
    )


@router.get(
    "/sessions/{session_id}/context",
    response_model=HermesContextResponse,
)
def get_context(
    session_id: str,
    request: Request,
    db: DbSession,
    _auth: BridgeAuth,
) -> HermesContextResponse:
    configured = _settings_for(request)
    mode = configured.hermes_context_mode
    current_revision = _session_revision(db, session_id)

    # An explicit operator override is its own delivery, not a fallback: it
    # answers with the configured text (or a coded error when it is blank)
    # before the adapter is ever consulted.
    if mode == "override":
        override_text = configured.hermes_context_override_text
        if not override_text.strip():
            result = HermesContextResult(
                session_id=session_id,
                analysis_revision=current_revision,
                status="error",
                error_code="HERMES_CONTEXT_OVERRIDE_EMPTY",
            )
            _log_context_exposure(
                session_id=session_id,
                mode=mode,
                candidate_status="not_run",
                candidate_revision=current_revision,
                candidate_sha256=None,
                delivered_status=result.status,
                delivered_revision=result.analysis_revision,
                delivered_sha256=None,
                error_code=result.error_code,
            )
            return _context_response(result)

        prompt_sha256 = hashlib.sha256(override_text.encode("utf-8")).hexdigest()
        result = HermesContextResult(
            session_id=session_id,
            analysis_revision=current_revision,
            status="prompt",
            prompt_text=override_text,
            prompt_sha256=prompt_sha256,
        )
        _log_context_exposure(
            session_id=session_id,
            mode=mode,
            candidate_status="not_run",
            candidate_revision=current_revision,
            candidate_sha256=None,
            delivered_status=result.status,
            delivered_revision=result.analysis_revision,
            delivered_sha256=result.prompt_sha256,
            error_code=None,
        )
        return _context_response(result)

    adapter, _coordinator = _route_adapter(request)
    try:
        candidate = adapter.build_context(db, session_id)
    except HermesAdapterError as exc:
        _log_context_exposure(
            session_id=session_id,
            mode=mode,
            candidate_status="error",
            candidate_revision=current_revision,
            candidate_sha256=None,
            delivered_status="error",
            delivered_revision=current_revision,
            delivered_sha256=None,
            error_code=getattr(exc, "code", None),
        )
        raise _contract_422(exc) from exc
    except (OSError, SQLAlchemyError) as exc:
        _log_context_exposure(
            session_id=session_id,
            mode=mode,
            candidate_status="error",
            candidate_revision=current_revision,
            candidate_sha256=None,
            delivered_status="error",
            delivered_revision=current_revision,
            delivered_sha256=None,
            error_code="HERMES_BACKEND_UNAVAILABLE",
        )
        raise _transient_503(adapter, exc) from exc

    # "off" is an explicit delivery decision: the candidate was built (and is
    # logged), but an empty prompt is what the wire carries.
    delivered = (
        HermesContextResult(
            session_id=session_id,
            analysis_revision=candidate.analysis_revision,
            status="empty",
        )
        if mode == "off"
        else candidate
    )
    _log_context_exposure(
        session_id=session_id,
        mode=mode,
        candidate_status=candidate.status,
        candidate_revision=candidate.analysis_revision,
        candidate_sha256=candidate.prompt_sha256,
        delivered_status=delivered.status,
        delivered_revision=delivered.analysis_revision,
        delivered_sha256=delivered.prompt_sha256,
        error_code=candidate.error_code,
    )
    return _context_response(delivered)


@router.get(
    "/sessions/{session_id}/tool-gate",
    response_model=HermesToolGateResponse,
)
def get_tool_gate(
    session_id: str,
    request: Request,
    db: DbSession,
    _auth: BridgeAuth,
    tool: str,
    action_identity: str,
) -> HermesToolGateResponse:
    """Answer one ``pre_tool_call`` gate query.

    ``action_identity`` is the only decision input — the plugin-supplied
    canonical id; ``tool`` rides along as wire audit context and never
    participates in matching.  The block message is the persisted Store
    deny text, verbatim.
    """
    adapter, _coordinator = _route_adapter(request)
    try:
        decision = adapter.gate(db, session_id, action_identity)
    except HermesAdapterError as exc:
        raise _contract_422(exc) from exc
    except (OSError, SQLAlchemyError) as exc:
        raise _transient_503(adapter, exc) from exc
    return HermesToolGateResponse(
        session_id=decision.session_id,
        decision=decision.decision,
        message=decision.message,
    )


__all__ = ["router"]
