"""OTel Ingestion Persistence — write decoded telemetry to raw storage tables.

Orchestrates decoder output → DB write with:
- Idempotency: spans by (trace_id, span_id), logs/metrics by identity_hash.
- Checkpoint: per-signal-type progress tracking in otel_ingestion_checkpoints.
- Extraction: session_id from resource_attributes for cross-table linking.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone

from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from src.engine.agent_adapters.contracts import IngressKind
from src.engine.platform.schemas.otel import DecodedLogRecord, DecodedMetricPoint, DecodedSpan
from src.engine.platform.storage.models import Session as SessionModel
from src.engine.platform.storage.repositories import otel as repo


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class OtelPersistenceContractError(ValueError):
    """An OTel persistence input violated its structural contract."""

    code: str

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        message = code if not detail else f"{code}: {detail}"
        super().__init__(message)


def _preflight_otel_session_ingress(db: Session, session_ids) -> None:
    """Reject already-stored ``otel_raw`` sessions whose ingress contradicts OTel.

    Called before any savepoint, raw row or checkpoint write: a batch that
    names even one conflicting session fails whole, never partially.
    """
    for session_id in sorted({sid for sid in session_ids if sid}):
        session = db.get(SessionModel, session_id)
        if session is None or session.source_kind != "otel_raw":
            continue
        if (
            session.ingress_kind is not None
            and session.ingress_kind != IngressKind.OTEL.value
        ):
            raise OtelPersistenceContractError(
                "OTEL_SESSION_INGRESS_CONFLICT",
                f"session {session_id!r} already has ingress_kind="
                f"{session.ingress_kind!r}; it cannot also be written as "
                f"OTel raw",
            )


def _is_sqlite_busy(exc: OperationalError) -> bool:
    message = str(exc).lower()
    return "database is locked" in message or "database is busy" in message


def _datetime_from_unix_ns(value: int | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromtimestamp(value / 1_000_000_000, tz=timezone.utc)


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None or value.tzinfo is not None:
        return value
    return value.replace(tzinfo=timezone.utc)


def _ensure_otel_session(
    db: Session,
    session_id: str | None,
    *,
    started_ns: int | None = None,
    ended_ns: int | None = None,
) -> None:
    if not session_id:
        return
    session = db.get(SessionModel, session_id)
    started_at = _datetime_from_unix_ns(started_ns)
    ended_at = _datetime_from_unix_ns(ended_ns)
    if session is None:
        # OTel raw writes only ever confirm the ingress protocol; the Agent
        # kind stays unknown (None) until a real adapter provides evidence.
        session = SessionModel(
            id=session_id,
            source_kind="otel_raw",
            agent_kind=None,
            ingress_kind=IngressKind.OTEL.value,
            started_at=started_at or ended_at,
            ended_at=ended_at,
            status="running",
        )
        db.add(session)
        db.flush()
        return
    if session.source_kind != "otel_raw":
        return
    if (
        session.ingress_kind is not None
        and session.ingress_kind != IngressKind.OTEL.value
    ):
        # Same rule as the preflight, re-checked at the write site: state can
        # change between the two points and must not be silently overwritten.
        raise OtelPersistenceContractError(
            "OTEL_SESSION_INGRESS_CONFLICT",
            f"session {session_id!r} already has ingress_kind="
            f"{session.ingress_kind!r}; it cannot also be written as "
            f"OTel raw",
        )
    if session.ingress_kind is None:
        session.ingress_kind = IngressKind.OTEL.value
    current_started_at = _as_utc(session.started_at)
    current_ended_at = _as_utc(session.ended_at)
    if started_at is not None and (
        current_started_at is None or started_at < current_started_at
    ):
        session.started_at = started_at
    if ended_at is not None and (current_ended_at is None or ended_at > current_ended_at):
        session.ended_at = ended_at


# ── Identity hashing ──


_CLAUDE_CODE_EVENT_PREFIX = "claude_code."


def _normalize_event_name(name: object) -> str | None:
    if not isinstance(name, str):
        return None
    normalized = name.strip()
    if not normalized:
        return None
    if normalized.startswith(_CLAUDE_CODE_EVENT_PREFIX):
        stripped = normalized[len(_CLAUDE_CODE_EVENT_PREFIX):]
        if stripped:
            return stripped
    return normalized


def _normalize_log_attributes(record: DecodedLogRecord) -> dict:
    attrs = dict(record.attributes) if record.attributes else {}
    raw_event_name = attrs.get("event.name")
    if not raw_event_name:
        raw_event_name = getattr(record, "event_name", None)
    normalized_event_name = _normalize_event_name(raw_event_name)
    if normalized_event_name:
        attrs["event.name"] = normalized_event_name
    return attrs


def _extract_record_session_id(
    explicit_session_id: str | None,
    record_attrs: dict | None,
    resource_attrs: dict | None,
) -> str | None:
    """Resolve session.id for logs/metrics with record-level priority,
    falling back to resource_attributes['session.id']."""
    if explicit_session_id:
        return explicit_session_id
    if record_attrs:
        sid = record_attrs.get("session.id")
        if sid:
            return sid
    if resource_attrs:
        sid = resource_attrs.get("session.id")
        if sid:
            return sid
    return None


def compute_log_identity_hash(record: DecodedLogRecord) -> str:
    """Compute an idempotency hash for a log record.

    Priority: (event_id, event_sequence, session_id) if all three are present.
    Fallback: hash of (time_unix_nano, severity_number, body, sorted attr keys).
    """
    attrs = _normalize_log_attributes(record)
    session_id = _extract_record_session_id(
        record.session_id,
        attrs,
        record.resource_attributes,
    )
    if record.event_id and record.event_sequence is not None and session_id:
        raw = f"{record.event_id}|{record.event_sequence}|{session_id}"
        return hashlib.sha256(raw.encode()).hexdigest()

    parts = [
        str(record.time_unix_nano),
        str(record.severity_number),
        record.body or "",
        json.dumps(sorted(attrs.keys())) if attrs else "{}",
    ]
    raw = "|".join(parts)
    return hashlib.sha256(raw.encode()).hexdigest()


def compute_metric_identity_hash(metric: DecodedMetricPoint) -> str:
    """Compute an idempotency hash for a metric data point.

    Uses: metric_name + sorted resource attrs + sorted point attrs + time_unix_nano.
    """
    parts = [
        metric.metric_name,
        json.dumps(sorted(metric.resource_attributes.items()))
        if metric.resource_attributes else "{}",
        json.dumps(sorted(metric.attributes.items()))
        if metric.attributes else "{}",
        str(metric.time_unix_nano),
    ]
    raw = "|".join(parts)
    return hashlib.sha256(raw.encode()).hexdigest()


# ── Persistence result ──


def advance_analysis_revisions(
    db: Session,
    session_ids: set[str],
) -> None:
    """Atomically increment ``analysis_input_revision`` for each session in *session_ids*.

    Metrics batches and duplicates are excluded by the caller — only sessions
    that received at least one genuinely new span or log should be passed in.
    """
    for sid in sorted(session_ids):
        db.query(SessionModel).filter(SessionModel.id == sid).update(
            {SessionModel.analysis_input_revision: SessionModel.analysis_input_revision + 1},
            synchronize_session=False,
        )


@dataclass
class OtelPersistenceResult:
    new_count: int = 0
    duplicate_count: int = 0
    error_count: int = 0
    errors: list[str] = field(default_factory=list)
    changed_session_ids: set[str] = field(default_factory=set)


# ── Span persistence ──


def _extract_session_id(resource_attrs: dict, span_attrs: dict | None = None) -> str | None:
    """Extract the real ``session.id`` transport attribute.

    Only Claude Code puts ``session.id`` on its spans. Real OpenClaw
    v2026.9.2 telemetry carries no session identity anywhere, so OpenClaw
    spans stay anonymous here — their Session can only be created by the
    phase 8A correlation coordinator after an exact toolCallId match.
    """
    # Check resource attributes first
    sid = resource_attrs.get("session.id")
    if sid:
        return sid
    if span_attrs:
        # Claude Code: session.id
        sid = span_attrs.get("session.id")
        if sid:
            return sid
    return None


def persist_spans(
    db: Session,
    spans: list[DecodedSpan],
    *,
    update_checkpoint: bool = True,
) -> OtelPersistenceResult:
    """Persist decoded spans to otel_spans with idempotency on (trace_id, span_id)."""
    result = OtelPersistenceResult()
    now = _utcnow()

    # Identity preflight must fail the whole batch before any savepoint, raw
    # row or checkpoint write happens.
    _preflight_otel_session_ingress(
        db,
        (
            _extract_session_id(span.resource_attributes, span.attributes)
            for span in spans
        ),
    )

    for span in spans:
        savepoint = db.begin_nested()
        try:
            session_id = _extract_session_id(span.resource_attributes, span.attributes)
            _ensure_otel_session(
                db,
                session_id,
                started_ns=span.start_time_unix_nano,
                ended_ns=span.end_time_unix_nano,
            )
            if repo.span_exists(db, span.trace_id, span.span_id):
                result.duplicate_count += 1
                savepoint.commit()
                continue

            repo.insert_span(
                db,
                trace_id=span.trace_id,
                span_id=span.span_id,
                parent_span_id=span.parent_span_id,
                span_name=span.name,
                span_kind=span.kind,
                start_time_unix_nano=span.start_time_unix_nano,
                end_time_unix_nano=span.end_time_unix_nano,
                status_code=span.status_code,
                status_message=span.status_message,
                attributes_json=span.attributes or None,
                resource_attributes_json=span.resource_attributes or None,
                dropped_attributes_count=span.dropped_attributes_count,
                events_json=span.events or None,
                session_id=session_id,
            )
            result.new_count += 1
            if session_id:
                result.changed_session_ids.add(session_id)
            savepoint.commit()
        except OperationalError as exc:
            savepoint.rollback()
            if _is_sqlite_busy(exc):
                raise
            result.error_count += 1
            result.errors.append(f"span {span.span_id}: {exc}")
        except OtelPersistenceContractError:
            savepoint.rollback()
            raise
        except Exception as exc:
            savepoint.rollback()
            result.error_count += 1
            result.errors.append(f"span {span.span_id}: {exc}")

    if update_checkpoint:
        cp = repo.upsert_otel_checkpoint(db, signal_type="traces")
        repo.upsert_otel_checkpoint(
            db,
            signal_type="traces",
            last_received_at=now,
            processed_count=(cp.processed_count + result.new_count),
            dropped_count=(cp.dropped_count + result.duplicate_count),
            status="active",
        )

    return result


# ── Log persistence ──


def persist_logs(
    db: Session,
    logs: list[DecodedLogRecord],
    *,
    update_checkpoint: bool = True,
) -> OtelPersistenceResult:
    """Persist decoded log records to otel_logs with idempotency on identity_hash."""
    result = OtelPersistenceResult()
    now = _utcnow()

    # Identity preflight must fail the whole batch before any savepoint, raw
    # row or checkpoint write happens.
    _preflight_otel_session_ingress(
        db,
        (
            _extract_record_session_id(
                log.session_id,
                log.attributes,
                log.resource_attributes,
            )
            for log in logs
        ),
    )

    for log in logs:
        savepoint = db.begin_nested()
        try:
            attrs = _normalize_log_attributes(log)
            session_id = _extract_record_session_id(
                log.session_id,
                attrs,
                log.resource_attributes,
            )
            _ensure_otel_session(
                db,
                session_id,
                started_ns=log.time_unix_nano,
                ended_ns=log.observed_time_unix_nano or log.time_unix_nano,
            )
            identity_hash = compute_log_identity_hash(log)

            if repo.log_hash_exists(db, identity_hash):
                result.duplicate_count += 1
                savepoint.commit()
                continue

            repo.insert_log(
                db,
                identity_hash=identity_hash,
                trace_id=log.trace_id,
                span_id=log.span_id,
                event_id=log.event_id,
                event_sequence=log.event_sequence,
                session_id=session_id,
                log_body_json=log.body_json,
                severity_text=log.severity_text,
                severity_number=log.severity_number,
                attributes_json=attrs or None,
                resource_attributes_json=log.resource_attributes or None,
                time_unix_nano=log.time_unix_nano,
                observed_time_unix_nano=log.observed_time_unix_nano,
            )
            result.new_count += 1
            if session_id:
                result.changed_session_ids.add(session_id)
            savepoint.commit()
        except OperationalError as exc:
            savepoint.rollback()
            if _is_sqlite_busy(exc):
                raise
            result.error_count += 1
            result.errors.append(f"log record: {exc}")
        except OtelPersistenceContractError:
            savepoint.rollback()
            raise
        except Exception as exc:
            savepoint.rollback()
            result.error_count += 1
            result.errors.append(f"log record: {exc}")

    if update_checkpoint:
        cp = repo.upsert_otel_checkpoint(db, signal_type="logs")
        repo.upsert_otel_checkpoint(
            db,
            signal_type="logs",
            last_received_at=now,
            processed_count=(cp.processed_count + result.new_count),
            dropped_count=(cp.dropped_count + result.duplicate_count),
            status="active",
        )

    return result


# ── Metric persistence ──


def persist_metrics(
    db: Session,
    metrics: list[DecodedMetricPoint],
    *,
    update_checkpoint: bool = True,
) -> OtelPersistenceResult:
    """Persist decoded metric points to otel_metrics with idempotency on identity_hash."""
    result = OtelPersistenceResult()
    now = _utcnow()

    # Identity preflight must fail the whole batch before any raw row or
    # checkpoint write happens.
    _preflight_otel_session_ingress(
        db,
        (
            _extract_record_session_id(
                metric.session_id,
                metric.attributes,
                metric.resource_attributes,
            )
            for metric in metrics
        ),
    )

    for metric in metrics:
        # Phase 11 Task 14: each metric gets the SAME per-record nested
        # savepoint boundary as persist_spans/persist_logs — a failed record
        # (e.g. a real unique-key race) rolls back its own savepoint and is
        # counted, never poisoning the session for the rest of the batch.
        savepoint = db.begin_nested()
        try:
            session_id = _extract_record_session_id(
                metric.session_id,
                metric.attributes,
                metric.resource_attributes,
            )
            _ensure_otel_session(
                db,
                session_id,
                started_ns=metric.start_time_unix_nano or metric.time_unix_nano,
                ended_ns=metric.time_unix_nano,
            )
            identity_hash = compute_metric_identity_hash(metric)

            if repo.metric_hash_exists(db, identity_hash):
                result.duplicate_count += 1
                savepoint.commit()
                continue

            value_json: dict | None = None
            if metric.value is not None or metric.count is not None or metric.sum is not None:
                value_json = {}
                if metric.value is not None:
                    value_json["value"] = metric.value
                if metric.count is not None:
                    value_json["count"] = metric.count
                if metric.sum is not None:
                    value_json["sum"] = metric.sum

            repo.insert_metric(
                db,
                identity_hash=identity_hash,
                metric_name=metric.metric_name,
                metric_description=metric.metric_description,
                metric_unit=metric.metric_unit,
                data_type=metric.data_type,
                attributes_json=metric.attributes or None,
                resource_attributes_json=metric.resource_attributes or None,
                value_json=value_json,
                time_unix_nano=metric.time_unix_nano,
                start_time_unix_nano=metric.start_time_unix_nano,
                session_id=session_id,
            )
            result.new_count += 1
            savepoint.commit()
        except OperationalError as exc:
            savepoint.rollback()
            if _is_sqlite_busy(exc):
                raise
            result.error_count += 1
            result.errors.append(f"metric {metric.metric_name}: {exc}")
        except OtelPersistenceContractError:
            savepoint.rollback()
            raise
        except Exception as exc:
            savepoint.rollback()
            result.error_count += 1
            result.errors.append(f"metric {metric.metric_name}: {exc}")

    if update_checkpoint:
        cp = repo.upsert_otel_checkpoint(db, signal_type="metrics")
        repo.upsert_otel_checkpoint(
            db,
            signal_type="metrics",
            last_received_at=now,
            processed_count=(cp.processed_count + result.new_count),
            dropped_count=(cp.dropped_count + result.duplicate_count),
            status="active",
        )

    return result
