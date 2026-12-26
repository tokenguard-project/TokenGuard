"""Telemetry API — OTLP receiver and status endpoints."""

import asyncio
import gzip
import hashlib
import ipaddress
import json
import logging
import time
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from src.engine.collection.ingestion.otel_persistence import (
    advance_analysis_revisions,
    persist_logs,
    persist_metrics,
    persist_spans,
)
from src.engine.collection.monitoring.process_identity import (
    ProcessIdentity,
    RootCandidate,
)
from src.engine.collection.telemetry.event_bus import (
    get_event_bus,
    publish_ingestion_error,
    publish_receiver_status,
    publish_session_created,
    publish_session_updated,
)
from src.engine.modeling.normalizer.otel_decoder import (
    decode_log_export,
    decode_metric_export,
    decode_trace_export,
)
from src.engine.modeling.tool_action_identity import extract_tool_action
from src.engine.platform.api.deps import DbSession
from src.engine.platform.schemas.otel import DecodedLogRecord
from src.engine.platform.schemas.telemetry import (
    IngestResult,
    TelemetrySource,
    TelemetrySourcesResponse,
    TelemetryStatusResponse,
)
from src.engine.platform.storage.database import database_write_lock
from src.engine.platform.storage.models import Session as SessionModel
from src.engine.platform.storage.repositories.otel import (
    get_otel_checkpoint,
    session_has_any_span,
)

logger = logging.getLogger(__name__)


def _run_write_with_busy_retry(db, write, *, attempts: int = 8):
    """Retry one complete short SQLite write transaction after busy/locked."""
    for attempt in range(attempts):
        with database_write_lock:
            try:
                return write()
            except OperationalError as exc:
                message = str(exc).lower()
                db.rollback()
                if attempt + 1 >= attempts or not (
                    "database is locked" in message or "database is busy" in message
                ):
                    raise
        if attempt + 1 < attempts:
            time.sleep(0.02 * (2**attempt))
    raise AssertionError("unreachable")

# OTLP receiver routes use a separate router without /api prefix
receiver_router = APIRouter(tags=["otel-receiver"])

# Telemetry info routes under /api
telemetry_router = APIRouter(prefix="/telemetry", tags=["telemetry"])

_LIVE_HOOK_MAX_BODY_BYTES = 65_536
_LIVE_HOOK_FORBIDDEN_AUTHORITY_FIELDS = frozenset(
    {"pid", "root_pid", "child_pid", "process_id", "create_time"}
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _publish_receiver_status_from_db(db: Session, *, error_count: int = 0) -> None:
    """Publish receiver_status with counts read from all signal type checkpoints."""
    span_count = 0
    log_count = 0
    metric_count = 0

    for st in ("traces", "logs", "metrics"):
        cp = get_otel_checkpoint(db, st)
        if cp:
            if st == "traces":
                span_count = cp.processed_count
            elif st == "logs":
                log_count = cp.processed_count
            elif st == "metrics":
                metric_count = cp.processed_count

    publish_receiver_status(
        connected=True,
        span_count=span_count,
        log_count=log_count,
        metric_count=metric_count,
        error_count=error_count,
    )


# ── OTLP Receiver ──

# Every OTel batch is offered to HistoryAnalysisScheduler. Its pending queue handles
# burst deduplication while preserving a trailing pass for later data.
def _maybe_submit_for_analysis(request: Request, session_ids: set[str]) -> None:
    """Offer every affected session to the scheduler.

    Only *changed* session IDs (genuinely new spans or logs) are passed in by
    the caller.  Pending submissions are deduplicated by the scheduler.
    Re-offering each batch guarantees that data received during analysis gets
    a trailing pass.

    Scheduler exceptions are caught and logged — the OTel data has already
    been committed at this point and must not be rolled back.
    """
    scheduler = getattr(request.app.state, "causal_scheduler", None)
    if scheduler is None:
        return
    for sid in sorted(session_ids):
        try:
            scheduler.submit(sid)
        except Exception:
            logger.warning(
                "Failed to submit session %s for redundancy analysis",
                sid,
                exc_info=True,
            )


def _decode_body(body: bytes, content_encoding: str | None) -> bytes:
    """Handle gzip decompression if the Collector sent compressed data."""
    if content_encoding and "gzip" in content_encoding.lower():
        try:
            return gzip.decompress(body)
        except Exception:
            pass
    return body


def _extract_span_session_id(span) -> str | None:
    # Only the real ``session.id`` transport attribute (Claude Code) yields a
    # session here. OpenClaw spans carry no session identity — their Session
    # is created solely by the correlation coordinator (phase 8A).
    sid = span.resource_attributes.get("session.id") or (
        span.attributes.get("session.id") if span.attributes else None
    )
    return str(sid) if sid else None


def _extract_root_pid(resource_attributes: dict) -> int | None:
    """Extract a usable process PID from OTel resource attributes."""
    for key in ("process.pid", "resource.process.pid"):
        raw_pid = resource_attributes.get(key)
        if raw_pid is None:
            continue
        try:
            pid = int(raw_pid)
        except (ValueError, TypeError):
            logger.warning("OTel resource sampling skipped invalid %s=%r", key, raw_pid)
            return None
        if pid > 0:
            return pid
        logger.warning("OTel resource sampling skipped non-positive %s=%r", key, raw_pid)
        return None
    return None


# ── Fail-closed session root resolution (Plan 11 Task 9) ────────────────

_scan_candidate_cache: dict[
    tuple[str, int, float],
    tuple[float, RootCandidate],
] = {}
_OS_PID_CACHE_TTL = 30.0


def _is_claude_process(name: str, argv: tuple[str, ...]) -> bool:
    lowered_name = name.lower()
    if lowered_name in {"claude", "claude.exe"}:
        return True
    if lowered_name not in {"node", "node.exe"}:
        return False
    command = " ".join(argv).lower()
    return "claude-code" in command or "@anthropic/claude" in command


def _process_identity_for_pid(
    pid: int,
    *,
    require_claude: bool = False,
) -> ProcessIdentity | None:
    try:
        import psutil  # noqa: PLC0415
        process = psutil.Process(pid)
        argv = tuple(process.cmdline() or ())
        if require_claude and not _is_claude_process(process.name() or "", argv):
            return None
        create_time = float(process.create_time())
        if create_time <= 0:
            return None
        return ProcessIdentity(
            pid=pid,
            create_time=create_time,
            ppid=process.ppid(),
            argv=argv,
        )
    except Exception:
        return None


def _endpoint(value) -> tuple[str, int] | None:
    if not value:
        return None
    host = getattr(value, "ip", None) or getattr(value, "host", None)
    port = getattr(value, "port", None)
    if host is None and isinstance(value, (tuple, list)) and len(value) >= 2:
        host, port = value[0], value[1]
    try:
        address = ipaddress.ip_address(str(host))
        normalized = getattr(address, "ipv4_mapped", None) or address
        return (str(normalized), int(port))
    except (ValueError, TypeError):
        return None


def _request_peer_pids(request: Request) -> tuple[int, ...]:
    client = _endpoint(getattr(request, "client", None))
    server = _endpoint(getattr(request, "scope", {}).get("server"))
    if client is None or server is None:
        return ()
    try:
        import psutil  # noqa: PLC0415
        matches: set[int] = set()
        for connection in psutil.net_connections(kind="tcp"):
            if connection.pid is None:
                continue
            if getattr(connection, "status", None) != getattr(
                psutil,
                "CONN_ESTABLISHED",
                "ESTABLISHED",
            ):
                continue
            if _endpoint(connection.laddr) != client or _endpoint(connection.raddr) != server:
                continue
            matches.add(int(connection.pid))
        return tuple(sorted(matches))
    except Exception:
        return ()


def _root_candidate_from_request_peer(request: Request) -> RootCandidate | None:
    matches: list[RootCandidate] = []
    for pid in _request_peer_pids(request):
        identity = _process_identity_for_pid(pid, require_claude=True)
        if identity is not None:
            matches.append(RootCandidate(identity, "transport_peer_pid"))
    unique = {
        (candidate.identity.pid, candidate.identity.create_time): candidate
        for candidate in matches
    }
    return next(iter(unique.values())) if len(unique) == 1 else None


def _root_candidate_from_hook_request_peer(request: Request) -> RootCandidate | None:
    peer_pids = _request_peer_pids(request)
    if len(peer_pids) != 1:
        return None

    current = _process_identity_for_pid(peer_pids[0])
    claude_ancestors: dict[tuple[int, float], ProcessIdentity] = {}
    visited: set[tuple[int, float]] = set()
    for _depth in range(16):
        if current is None:
            break
        stable_key = (current.pid, current.create_time)
        if stable_key in visited:
            return None
        visited.add(stable_key)

        claude_identity = _process_identity_for_pid(
            current.pid,
            require_claude=True,
        )
        if claude_identity is not None:
            if (
                claude_identity.pid != current.pid
                or claude_identity.create_time != current.create_time
                or claude_identity.ppid != current.ppid
            ):
                return None
            claude_ancestors[stable_key] = claude_identity

        if current.ppid <= 0 or current.ppid == current.pid:
            break
        current = _process_identity_for_pid(current.ppid)

    if len(claude_ancestors) != 1:
        return None
    identity = next(iter(claude_ancestors.values()))
    return RootCandidate(identity, "launcher_or_hook_pid")


def _scan_for_claude_code_candidates(
    session_id: str,
) -> tuple[RootCandidate, ...]:
    now = time.monotonic()
    cached: list[RootCandidate] = []
    for key, (cached_at, candidate) in list(_scan_candidate_cache.items()):
        cached_session, pid, create_time = key
        if cached_session != session_id:
            continue
        current = _process_identity_for_pid(pid, require_claude=True)
        if (
            now - cached_at < _OS_PID_CACHE_TTL
            and current is not None
            and current.create_time == create_time
        ):
            cached.append(candidate)
        else:
            _scan_candidate_cache.pop(key, None)
    if cached:
        return tuple(
            sorted(cached, key=lambda item: (item.identity.pid, item.identity.create_time))
        )
    candidates: dict[tuple[int, float], RootCandidate] = {}
    try:
        import psutil  # noqa: PLC0415
        for process in psutil.process_iter(["pid", "name", "cmdline"]):
            info = process.info
            argv = tuple(info.get("cmdline") or ())
            if not _is_claude_process(info.get("name") or "", argv):
                continue
            identity = _process_identity_for_pid(int(info["pid"]), require_claude=True)
            if identity is not None:
                candidates[(identity.pid, identity.create_time)] = RootCandidate(
                    identity,
                    "process_scan",
                )
    except Exception:
        logger.warning("live_root.process_scan_failed", exc_info=True)
    result = tuple(candidates[key] for key in sorted(candidates))
    for candidate in result:
        identity = candidate.identity
        _scan_candidate_cache[(session_id, identity.pid, identity.create_time)] = (
            now,
            candidate,
        )
    return result


def _root_candidates_from_signals(
    request: Request,
    signals: list[object],
) -> dict[str, tuple[RootCandidate, ...]]:
    candidates: dict[str, list[RootCandidate]] = {}
    claude_sessions: set[str] = set()
    for signal in signals:
        sid = getattr(signal, "session_id", None)
        if sid is None and hasattr(signal, "resource_attributes"):
            sid = _extract_span_session_id(signal)
        if not sid:
            continue
        session_id = str(sid)
        resource = getattr(signal, "resource_attributes", {}) or {}
        if resource.get("service.name") == "claude-code":
            claude_sessions.add(session_id)
        pid = _extract_root_pid(resource)
        if pid is not None:
            identity = _process_identity_for_pid(pid)
            if identity is not None:
                candidates.setdefault(session_id, []).append(
                    RootCandidate(identity, "otel_resource_process_pid")
                )

    missing = claude_sessions - set(candidates)
    if missing:
        peer = _root_candidate_from_request_peer(request)
        for session_id in missing:
            fallback = (
                (peer,)
                if peer is not None
                else _scan_for_claude_code_candidates(session_id)
            )
            candidates.setdefault(session_id, []).extend(fallback)
    return {
        session_id: tuple(session_candidates)
        for session_id, session_candidates in candidates.items()
    }


def _bind_resource_roots(request: Request, signals: list[object]):
    try:
        candidates = _root_candidates_from_signals(request, signals)
    except Exception:
        logger.warning("live_root.candidate_resolution_failed", exc_info=True)
        return {}
    if not candidates:
        return {}
    monitor = getattr(request.app.state, "session_resource_monitor", None)
    if monitor is None:
        logger.warning("live_root.monitor_unavailable sessions=%d", len(candidates))
        return {}
    try:
        bindings = monitor.bind_root_candidates(candidates)
    except Exception:
        logger.warning("live_root.batch_binding_failed", exc_info=True)
        return {}
    registry = getattr(request.app.state, "live_action_registry", None)
    for session_id in sorted(bindings):
        binding = bindings[session_id]
        if binding.status in {"unavailable", "ambiguous"}:
            provenance = sorted({
                candidate.provenance
                for candidate in candidates.get(session_id, ())
            })
            logger.warning(
                "event=live_action.root_%s session=%s candidates=%d provenance=%s",
                binding.status,
                session_id[:12],
                len(candidates.get(session_id, ())),
                ",".join(provenance) or "none",
            )
        if registry is not None:
            try:
                registry.observe_root_binding(binding)
            except Exception:
                logger.warning(
                    "live_root.registry_delivery_failed session=%s",
                    session_id[:12],
                    exc_info=True,
                )
    return bindings


@telemetry_router.post("/live-hook")
async def receive_live_hook(request: Request) -> dict[str, object]:
    """Accept a Claude Code hook without trusting process identity from JSON.

    The request socket identifies the short-lived hook process.  Its stable
    Claude ancestor is the sole source of root authority; payload PID fields
    are rejected.  Root delivery intentionally precedes action delivery so a
    newly observed subprocess can never be associated with an untrusted root.
    """
    content_type = request.headers.get("content-type", "")
    if "application/json" not in content_type.lower():
        raise HTTPException(status_code=415, detail="Expected application/json.")

    body = await request.body()
    if len(body) > _LIVE_HOOK_MAX_BODY_BYTES:
        raise HTTPException(status_code=413, detail="Hook payload is too large.")
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=422, detail="Invalid hook JSON.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="Expected a JSON object.")
    if _LIVE_HOOK_FORBIDDEN_AUTHORITY_FIELDS.intersection(payload):
        raise HTTPException(
            status_code=422,
            detail="Process identity is derived from the request transport.",
        )

    session_id = payload.get("session_id")
    hook_event_name = payload.get("hook_event_name")
    if not isinstance(session_id, str) or not session_id.strip():
        raise HTTPException(status_code=422, detail="Missing session_id.")
    if hook_event_name not in {"PreToolUse", "PostToolUse"}:
        raise HTTPException(status_code=422, detail="Unsupported hook_event_name.")
    session_id = session_id.strip()

    root_status = "unavailable"
    root_provenance = "none"
    candidate = _root_candidate_from_hook_request_peer(request)
    monitor = getattr(request.app.state, "session_resource_monitor", None)
    registry = getattr(request.app.state, "live_action_registry", None)
    registry_ready = registry is not None
    if candidate is not None and monitor is not None:
        try:
            bindings = monitor.bind_root_candidates({session_id: (candidate,)})
            binding = bindings.get(session_id)
        except Exception:
            logger.warning(
                "live_hook.root_binding_failed session=%s",
                session_id[:12],
                exc_info=True,
            )
            binding = None
        if binding is not None:
            root_status = binding.status
            root_provenance = binding.provenance
            if registry is not None:
                try:
                    registry.observe_root_binding(binding)
                except Exception:
                    registry_ready = False
                    logger.warning(
                        "live_hook.root_registry_delivery_failed session=%s",
                        session_id[:12],
                    )

    event_registered = False
    tool_use_id = payload.get("tool_use_id")
    tool_name = payload.get("tool_name")
    tool_input = payload.get("tool_input")
    if (
        registry_ready
        and isinstance(tool_use_id, str)
        and tool_use_id.strip()
        and isinstance(tool_name, str)
        and tool_name.strip()
        and isinstance(tool_input, dict)
    ):
        attrs: dict[str, object] = {
            "event.name": (
                "tool_decision" if hook_event_name == "PreToolUse" else "tool_result"
            ),
            "tool_use_id": tool_use_id.strip(),
            "tool_name": tool_name.strip(),
            "tool_input": json.dumps(tool_input, sort_keys=True, separators=(",", ":")),
        }
        if hook_event_name == "PreToolUse":
            attrs["decision"] = "accept"
        now = _utcnow()
        events = normalize_live_tool_events(
            [DecodedLogRecord(session_id=session_id, attributes=attrs)],
            received_at=now,
        )
        try:
            for event in events:
                registry.observe_tool_event(event)
            event_registered = bool(events)
        except Exception:
            logger.warning(
                "live_hook.event_registry_delivery_failed session=%s tool_use=%s",
                session_id[:12],
                tool_use_id[:12],
            )

    return {
        "accepted": True,
        "root_status": root_status,
        "root_provenance": root_provenance,
        "event_registered": event_registered,
    }


def _log_trace_resource_diagnostics(
    *,
    span_count: int,
    affected_sessions: set[str],
    session_root_pids: dict[str, int],
    spans_with_pid: int,
    service_names: set[str],
) -> None:
    names = ", ".join(sorted(service_names)[:5]) or "unknown"
    logger.info(
        "OTel trace resource diagnostics: spans=%d sessions=%d pid_sessions=%d "
        "pid_spans=%d services=%s",
        span_count,
        len(affected_sessions),
        len(session_root_pids),
        spans_with_pid,
        names,
    )
    if affected_sessions and not session_root_pids:
        logger.warning(
            "OTel resource sampling not started: no process.pid/resource.process.pid "
            "found in this trace batch"
        )


@receiver_router.post("/v1/traces")
async def receive_traces(request: Request, db: DbSession):
    """Receive OTLP/HTTP protobuf trace export, decode and persist."""
    body = await request.body()
    content_encoding = request.headers.get("Content-Encoding")
    content_type = request.headers.get("Content-Type", "")
    logger.debug("POST /v1/traces Content-Type=%s Content-Encoding=%s len=%d",
                 content_type, content_encoding, len(body))

    body = _decode_body(body, content_encoding)
    try:
        spans = decode_trace_export(body)
    except Exception as exc:
        publish_ingestion_error("traces", str(exc))
        return Response(
            status_code=400,
            content=json.dumps(
                {"error": f"decode failed: {exc}",
                 "content_type": content_type,
                 "content_encoding": content_encoding or "none",
                 "body_len": len(body)}
            ),
            media_type="application/json",
        )

    # Phase 8A: an OpenClaw batch may only enter storage through the
    # correlation coordinator — decided strictly before any raw write.
    openclaw_batch = any(span.name.startswith("openclaw.") for span in spans)
    coordinator = None
    if openclaw_batch:
        coordinator = getattr(
            request.app.state, "openclaw_correlation_coordinator", None
        )
        if coordinator is None:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "OPENCLAW_CORRELATION_ROUTE_UNCONFIGURED",
                    "detail": (
                        "no OpenClaw correlation coordinator is configured;"
                        " uncorrelated OpenClaw telemetry is not accepted"
                    ),
                },
            )

    affected_sessions: set[str] = set()
    spans_with_pid = 0
    service_names: set[str] = set()
    for span in spans:
        service_name = span.resource_attributes.get("service.name")
        if service_name:
            service_names.add(str(service_name))
        pid = _extract_root_pid(span.resource_attributes)
        if pid is not None:
            spans_with_pid += 1
        sid = _extract_span_session_id(span)
        if sid:
            affected_sessions.add(sid)

    # Detect new sessions (no existing spans in DB)
    new_sessions: set[str] = set()
    for sid in affected_sessions:
        if not session_has_any_span(db, sid):
            new_sessions.add(sid)

    correlation_error_codes: tuple[str, ...] = ()
    correlation_changed_sessions: set[str] = set()

    def persist_trace_batch():
        nonlocal correlation_error_codes, correlation_changed_sessions
        value = persist_spans(db, spans)
        if coordinator is not None:
            reconcile = coordinator.reconcile_persisted_spans(db, tuple(spans))
            correlation_error_codes = reconcile.error_codes
            correlation_changed_sessions = set(reconcile.changed_session_ids)
        advance_analysis_revisions(
            db, value.changed_session_ids | correlation_changed_sessions
        )
        db.commit()
        return value

    result = _run_write_with_busy_retry(db, persist_trace_batch)

    for code in correlation_error_codes:
        publish_ingestion_error("traces", f"openclaw_correlation: {code}")
    for sid in sorted(correlation_changed_sessions):
        session_row = db.get(SessionModel, sid)
        if session_row is not None and (
            (session_row.analysis_input_revision or 0) <= 1
        ):
            publish_session_created(sid)

    error_count = result.error_count + len(correlation_error_codes)

    root_bindings = _bind_resource_roots(request, spans)
    session_root_pids = {
        session_id: binding.pid
        for session_id, binding in root_bindings.items()
        if binding.pid is not None
    }
    _log_trace_resource_diagnostics(
        span_count=len(spans),
        affected_sessions=affected_sessions,
        session_root_pids=session_root_pids,
        spans_with_pid=spans_with_pid,
        service_names=service_names,
    )

    # Publish session events (created before updated for new sessions)
    for sid in new_sessions:
        publish_session_created(sid)
    for sid in affected_sessions | correlation_changed_sessions:
        publish_session_updated(sid)

    _publish_receiver_status_from_db(db, error_count=error_count)

    # Submit only sessions that received genuinely new spans for redundancy
    # analysis (duplicates and metrics do not produce graph input).
    _maybe_submit_for_analysis(
        request, result.changed_session_ids | correlation_changed_sessions
    )

    return IngestResult(
        signal_type="traces",
        new_count=result.new_count,
        duplicate_count=result.duplicate_count,
        error_count=error_count,
    )


@receiver_router.post("/v1/metrics")
async def receive_metrics(request: Request, db: DbSession):
    """Receive OTLP/HTTP protobuf metric export, decode and persist."""
    body = await request.body()
    body = _decode_body(body, request.headers.get("Content-Encoding"))
    try:
        metrics = decode_metric_export(body)
    except Exception as exc:
        publish_ingestion_error("metrics", str(exc))
        return Response(
            status_code=400,
            content=json.dumps(
                {"error": f"decode failed: {exc}",
                 "content_type": request.headers.get("Content-Type", ""),
                 "content_encoding": request.headers.get("Content-Encoding", "none")}
            ),
            media_type="application/json",
        )

    affected_sessions: set[str] = {m.session_id for m in metrics if m.session_id}
    def persist_metric_batch():
        value = persist_metrics(db, metrics)
        db.commit()
        return value

    result = _run_write_with_busy_retry(db, persist_metric_batch)
    _bind_resource_roots(request, metrics)

    for sid in affected_sessions:
        publish_session_updated(sid)

    _publish_receiver_status_from_db(db, error_count=result.error_count)
    # Metrics do not produce graph input — never submit to redundancy scheduler.

    return IngestResult(
        signal_type="metrics",
        new_count=result.new_count,
        duplicate_count=result.duplicate_count,
        error_count=result.error_count,
    )


@receiver_router.post("/v1/logs")
async def receive_logs(request: Request, db: DbSession):
    """Receive OTLP/HTTP protobuf log export, decode and persist."""
    body = await request.body()
    body = _decode_body(body, request.headers.get("Content-Encoding"))
    try:
        logs = decode_log_export(body)
    except Exception as exc:
        publish_ingestion_error("logs", str(exc))
        return Response(
            status_code=400,
            content=json.dumps(
                {"error": f"decode failed: {exc}",
                 "content_type": request.headers.get("Content-Type", ""),
                 "content_encoding": request.headers.get("Content-Encoding", "none")}
            ),
            media_type="application/json",
        )

    affected_sessions: set[str] = {log.session_id for log in logs if log.session_id}
    received_at = datetime.now(timezone.utc)

    def persist_log_batch():
        value = persist_logs(db, logs)
        advance_analysis_revisions(db, value.changed_session_ids)
        db.commit()
        return value

    result = _run_write_with_busy_retry(db, persist_log_batch)

    _bind_resource_roots(request, logs)
    _feed_live_action_registry(request, logs, received_at)

    for sid in affected_sessions:
        publish_session_updated(sid)

    _publish_receiver_status_from_db(db, error_count=result.error_count)
    _maybe_submit_for_analysis(request, result.changed_session_ids)

    return IngestResult(
        signal_type="logs",
        new_count=result.new_count,
        duplicate_count=result.duplicate_count,
        error_count=result.error_count,
    )


# ── Telemetry Status ──


@telemetry_router.get("/status", response_model=TelemetryStatusResponse)
async def telemetry_status(db: DbSession):
    """Return receiver health and OTel ingestion checkpoint summary."""
    checkpoints = {}
    for signal_type in ("traces", "logs", "metrics"):
        cp = get_otel_checkpoint(db, signal_type)
        if cp:
            checkpoints[signal_type] = cp

    receiver_connected = any(
        cp.status == "active" and cp.last_received_at is not None
        for cp in checkpoints.values()
    )
    last_at = None
    for cp in checkpoints.values():
        if cp.last_received_at:
            if last_at is None or cp.last_received_at > last_at:
                last_at = cp.last_received_at

    return TelemetryStatusResponse(
        receiver_connected=receiver_connected,
        last_received_at=last_at.isoformat() if last_at else None,
        ingested_span_count=(
            checkpoints.get("traces", None) and checkpoints["traces"].processed_count or 0
        ),
        ingested_log_count=(
            checkpoints.get("logs", None) and checkpoints["logs"].processed_count or 0
        ),
        ingested_metric_count=(
            checkpoints.get("metrics", None)
            and checkpoints["metrics"].processed_count
            or 0
        ),
        decode_error_count=sum(
            cp.decode_error_count for cp in checkpoints.values()
        ),
        sources=[
            TelemetrySource(
                type="otel",
                status="active" if receiver_connected else "idle",
                last_seen=last_at,
                session_count=0,
            ),
        ],
    )


@telemetry_router.get("/sources", response_model=TelemetrySourcesResponse)
async def telemetry_sources(db: DbSession):
    """List known data sources and their status."""
    cp = get_otel_checkpoint(db, "traces")
    otel_active = cp is not None and cp.status == "active" and cp.last_received_at is not None

    return TelemetrySourcesResponse(
        sources=[
            TelemetrySource(
                type="otel",
                status="active" if otel_active else "idle",
                last_seen=cp.last_received_at if cp else None,
                session_count=0,
            ),
            TelemetrySource(
                type="jsonl_legacy",
                status="idle",
                session_count=0,
            ),
        ]
    )


@telemetry_router.get("/stream")
async def telemetry_stream(request: Request):
    """SSE endpoint for real-time telemetry events.

    Streams session_created, session_updated, receiver_status, and
    ingestion_error events to connected clients. Sends a keepalive
    comment every 15 seconds to prevent proxy timeouts.
    """
    bus = get_event_bus()

    async def event_generator():
        # Send initial connected event
        connected_payload = json.dumps(
            {"status": "connected", "subscribers": bus.subscriber_count}
        )
        yield f"event: connected\ndata: {connected_payload}\n\n"

        # Subscribe to telemetry events
        event_task = asyncio.ensure_future(_consume_events(bus))
        keepalive_task = asyncio.ensure_future(_keepalive(request))

        try:
            while True:
                if await request.is_disconnected():
                    break
                # Wait for either an event or a keepalive
                done, _ = await asyncio.wait(
                    [event_task, keepalive_task],
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in done:
                    if task is event_task:
                        try:
                            sse_text = task.result()
                            if sse_text:
                                yield sse_text
                        except Exception:
                            pass
                        event_task = asyncio.ensure_future(_consume_events(bus))
                    elif task is keepalive_task:
                        try:
                            sse_text = task.result()
                            if sse_text:
                                yield sse_text
                        except Exception:
                            pass
                        keepalive_task = asyncio.ensure_future(_keepalive(request))
        finally:
            event_task.cancel()
            keepalive_task.cancel()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


async def _consume_events(bus) -> str | None:
    """Wait for the next event from the bus and return SSE text."""
    async for event in bus.subscribe():
        return event.to_sse()
    return None


# ── Plan 11: Live action registry integration ──────────────────────────────────


def normalize_live_tool_events(
    logs: list,
    *,
    received_at: datetime,
) -> list:
    """Normalize OTel log records into tool events for the live action registry.

    Only processes events where ``attributes["event.name"]`` is
    ``"tool_decision"`` or ``"tool_result"`` (Plan 11 §10).

    Returns a list of dicts ready for ``NormalizedToolEvent`` construction.
    Callers feed these into the registry's ``observe_tool_event``.
    """
    from src.engine.detection.redundancy.realtime.live_action_registry import NormalizedToolEvent

    events: list[NormalizedToolEvent] = []
    for log in logs:
        attrs = getattr(log, "attributes", None) or {}
        if not isinstance(attrs, dict):
            continue
        event_name = attrs.get("event.name")
        if event_name not in ("tool_decision", "tool_result"):
            continue

        session_id = getattr(log, "session_id", None) or ""
        tool_use_id = attrs.get("tool_use_id")
        if not tool_use_id or not session_id:
            logger.warning(
                "live_action.normalize_rejected reason=missing_identity event=%s session=%s",
                event_name,
                str(session_id)[:12],
            )
            continue

        tool_use_id = str(tool_use_id)
        tool_action = extract_tool_action(attrs)

        # Resolve event_at with fallback chain
        event_at = _parse_event_timestamp(attrs, log, received_at=received_at)

        decision = None
        if event_name == "tool_decision":
            d = attrs.get("decision")
            if isinstance(d, str) and d.lower() == "accept":
                decision = "accept"
            elif isinstance(d, str) and d.lower() == "reject":
                decision = "reject"
            else:
                logger.warning(
                    "live_action.normalize_rejected reason=unknown_decision session=%s tool_use=%s",
                    str(session_id)[:12], tool_use_id[:12],
                )
                continue  # unknown decision → skip

        success = None
        if event_name == "tool_result":
            s = attrs.get("success")
            if isinstance(s, bool):
                success = s
            elif isinstance(s, str) and s.lower() in {"true", "false"}:
                success = s.lower() == "true"

        event_seq = attrs.get("event.sequence", getattr(log, "event_sequence", None))
        if event_seq is not None:
            try:
                event_seq = int(event_seq)
            except (ValueError, TypeError):
                event_seq = None
        if event_seq is None:
            stable_fields = {
                "event_name": event_name,
                "session_id": str(session_id),
                "tool_use_id": tool_use_id,
                "tool_name": tool_action.tool_name,
                "action_identity": tool_action.action_identity,
                "decision": decision,
                "success": success,
                "event_time_source": (
                    attrs.get("event.timestamp")
                    or getattr(log, "time_unix_nano", None)
                    or getattr(log, "observed_time_unix_nano", None)
                ),
            }
            digest = hashlib.sha256(
                json.dumps(stable_fields, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).digest()
            event_seq = int.from_bytes(digest[:8], "big", signed=False)

        try:
            event = NormalizedToolEvent(
                kind="decision" if event_name == "tool_decision" else "result",
                session_id=session_id,
                tool_use_id=tool_use_id,
                event_sequence=event_seq,
                event_at=event_at,
                received_at=received_at,
                tool_action=tool_action,
                decision=decision,  # type: ignore[arg-type]
                success=success,
            )
            events.append(event)
        except Exception:
            logger.debug(
                "live_action: failed to normalize tool event session=%s tool_use=%s",
                session_id[:12], tool_use_id[:12], exc_info=True,
            )

    return events


def _parse_event_timestamp(
    attrs: dict,
    log,
    *,
    received_at: datetime,
) -> datetime:
    """Resolve event_at with Plan 11 §10 fallback chain."""
    # event.timestamp → time_unix_nano → observed_time_unix_nano → now
    ts = attrs.get("event.timestamp")
    if isinstance(ts, str):
        try:
            parsed = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            return parsed.astimezone(timezone.utc)
        except ValueError:
            logger.warning("live_action.invalid_event_timestamp type=iso8601")
    for ts in (
        ts,
        getattr(log, "time_unix_nano", None),
        getattr(log, "observed_time_unix_nano", None),
    ):
        if not ts:
            continue
        try:
            ts_int = int(ts)
            if ts_int >= 1_000_000_000_000_000_000:  # nanoseconds
                return datetime.fromtimestamp(ts_int / 1e9, tz=timezone.utc)
            elif ts_int >= 1_000_000_000_000:  # milliseconds
                return datetime.fromtimestamp(ts_int / 1000, tz=timezone.utc)
            elif ts_int >= 1_000_000_000:  # seconds
                return datetime.fromtimestamp(ts_int, tz=timezone.utc)
        except (ValueError, TypeError, OSError):
            continue
    return received_at


def _feed_live_action_registry(request: Request, logs: list, received_at: datetime) -> None:
    """Plan 11 Task 10: feed normalized tool events to live action registry."""
    registry = getattr(request.app.state, "live_action_registry", None)
    if registry is None:
        return
    try:
        events = normalize_live_tool_events(logs, received_at=received_at)
    except Exception:
        logger.warning("live_action.normalization_failed", exc_info=True)
        return
    for event in events:
        try:
            registry.observe_tool_event(event)
        except Exception:
            logger.warning(
                "live_action.registry_event_failed session=%s tool_use=%s",
                event.session_id[:12], event.tool_use_id[:12], exc_info=True,
            )
    if events:
        logger.debug("live_action: fed %d tool events to registry", len(events))


async def _keepalive(request: Request) -> str | None:
    """Send a keepalive comment every 15 seconds."""
    await asyncio.sleep(15)
    if await request.is_disconnected():
        return None
    return ": keepalive\n\n"
