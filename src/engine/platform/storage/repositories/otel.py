"""OTel Raw Telemetry Repository — low-level DB operations for otel_spans / logs / metrics."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy.orm import Session

from src.engine.platform.storage.models import (
    OtelIngestionCheckpoint,
    OtelLog,
    OtelMetric,
    OtelSpan,
)

_OTEL_MAPPER_VERSION = "1.0"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ── Span persistence ──


def span_exists(db: Session, trace_id: str, span_id: str) -> bool:
    return (
        db.query(OtelSpan.id)
        .filter(OtelSpan.trace_id == trace_id, OtelSpan.span_id == span_id)
        .first()
        is not None
    )


def session_has_any_span(db: Session, session_id: str) -> bool:
    """Return True if at least one span exists with this session_id."""
    return (
        db.query(OtelSpan.id)
        .filter(OtelSpan.session_id == session_id)
        .first()
        is not None
    )


def insert_span(
    db: Session,
    *,
    trace_id: str,
    span_id: str,
    parent_span_id: str | None = None,
    span_name: str = "",
    span_kind: int | None = None,
    start_time_unix_nano: int = 0,
    end_time_unix_nano: int = 0,
    status_code: int = 0,
    status_message: str = "",
    attributes_json: dict | None = None,
    resource_attributes_json: dict | None = None,
    dropped_attributes_count: int = 0,
    events_json: list[dict] | None = None,
    session_id: str | None = None,
) -> OtelSpan:
    span = OtelSpan(
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=parent_span_id,
        span_name=span_name,
        span_kind=str(span_kind) if span_kind is not None else None,
        start_time_unix_nano=start_time_unix_nano,
        end_time_unix_nano=end_time_unix_nano,
        status_code=str(status_code),
        status_message=status_message,
        attributes_json=attributes_json,
        resource_attributes_json=resource_attributes_json,
        dropped_attributes_count=dropped_attributes_count,
        events_json=events_json,
        session_id=session_id,
        mapper_version=_OTEL_MAPPER_VERSION,
    )
    db.add(span)
    db.flush()
    return span


# ── Log persistence ──


def log_hash_exists(db: Session, identity_hash: str) -> bool:
    return (
        db.query(OtelLog.id)
        .filter(OtelLog.identity_hash == identity_hash)
        .first()
        is not None
    )


def insert_log(
    db: Session,
    *,
    identity_hash: str,
    trace_id: str | None = None,
    span_id: str | None = None,
    event_id: str | None = None,
    event_sequence: int | None = None,
    session_id: str | None = None,
    log_body_json: dict | None = None,
    severity_text: str | None = None,
    severity_number: int | None = None,
    attributes_json: dict | None = None,
    resource_attributes_json: dict | None = None,
    time_unix_nano: int = 0,
    observed_time_unix_nano: int = 0,
) -> OtelLog:
    log = OtelLog(
        identity_hash=identity_hash,
        trace_id=trace_id,
        span_id=span_id,
        event_id=event_id,
        event_sequence=event_sequence,
        session_id=session_id,
        log_body_json=log_body_json,
        severity_text=severity_text,
        severity_number=severity_number,
        attributes_json=attributes_json,
        resource_attributes_json=resource_attributes_json,
        time_unix_nano=time_unix_nano,
        observed_time_unix_nano=observed_time_unix_nano,
        mapper_version=_OTEL_MAPPER_VERSION,
    )
    db.add(log)
    db.flush()
    return log


# ── Metric persistence ──


def metric_hash_exists(db: Session, identity_hash: str) -> bool:
    return (
        db.query(OtelMetric.id)
        .filter(OtelMetric.identity_hash == identity_hash)
        .first()
        is not None
    )


def insert_metric(
    db: Session,
    *,
    identity_hash: str,
    metric_name: str,
    metric_description: str = "",
    metric_unit: str = "",
    data_type: str = "gauge",
    attributes_json: dict | None = None,
    resource_attributes_json: dict | None = None,
    value_json: dict | None = None,
    time_unix_nano: int = 0,
    start_time_unix_nano: int = 0,
    session_id: str | None = None,
) -> OtelMetric:
    metric = OtelMetric(
        identity_hash=identity_hash,
        metric_name=metric_name,
        metric_description=metric_description,
        metric_unit=metric_unit,
        data_type=data_type,
        attributes_json=attributes_json,
        resource_attributes_json=resource_attributes_json,
        value_json=value_json,
        time_unix_nano=time_unix_nano,
        start_time_unix_nano=start_time_unix_nano,
        session_id=session_id,
    )
    db.add(metric)
    db.flush()
    return metric


# ── Checkpoint management ──


def get_otel_checkpoint(db: Session, signal_type: str) -> OtelIngestionCheckpoint | None:
    return (
        db.query(OtelIngestionCheckpoint)
        .filter(OtelIngestionCheckpoint.signal_type == signal_type)
        .first()
    )


def upsert_otel_checkpoint(
    db: Session,
    *,
    signal_type: str,
    last_received_at: datetime | None = None,
    last_processed_raw_id: str | None = None,
    processed_count: int | None = None,
    dropped_count: int | None = None,
    decode_error_count: int | None = None,
    status: str | None = None,
    error_message: str | None = None,
) -> OtelIngestionCheckpoint:
    cp = get_otel_checkpoint(db, signal_type)
    if cp is None:
        cp = OtelIngestionCheckpoint(
            signal_type=signal_type,
            status=status or "idle",
        )
        db.add(cp)

    if last_received_at is not None:
        cp.last_received_at = last_received_at
    if last_processed_raw_id is not None:
        cp.last_processed_raw_id = last_processed_raw_id
    if processed_count is not None:
        cp.processed_count = processed_count
    if dropped_count is not None:
        cp.dropped_count = dropped_count
    if decode_error_count is not None:
        cp.decode_error_count = decode_error_count
    if status is not None:
        cp.status = status
    if error_message is not None:
        cp.error_message = error_message
    cp.mapper_version = _OTEL_MAPPER_VERSION
    cp.updated_at = _utcnow()

    db.flush()
    return cp
