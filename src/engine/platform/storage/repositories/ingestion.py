"""Ingestion Repository — checkpoint and diagnostic DB operations."""

from __future__ import annotations

from sqlalchemy.orm import Session

from src.engine.modeling.normalizer.schemas import NormalizedSessionBundle
from src.engine.platform.schemas.ingestion import (
    IngestionCheckpointCreate,
    IngestionCompletion,
)
from src.engine.platform.storage.models import IngestionCheckpoint


def get_checkpoint_by_fingerprint(
    db: Session,
    fingerprint: str,
    normalizer_name: str,
    normalizer_version: str,
) -> IngestionCheckpoint | None:
    return (
        db.query(IngestionCheckpoint)
        .filter(
            IngestionCheckpoint.source_fingerprint == fingerprint,
            IngestionCheckpoint.normalizer_name == normalizer_name,
            IngestionCheckpoint.normalizer_version == normalizer_version,
        )
        .first()
    )


def get_checkpoint_by_source_path(
    db: Session,
    source_path: str,
    normalizer_name: str,
    normalizer_version: str,
) -> IngestionCheckpoint | None:
    return (
        db.query(IngestionCheckpoint)
        .filter(
            IngestionCheckpoint.source_path == source_path,
            IngestionCheckpoint.normalizer_name == normalizer_name,
            IngestionCheckpoint.normalizer_version == normalizer_version,
        )
        .first()
    )


def create_checkpoint(
    db: Session,
    data: IngestionCheckpointCreate,
) -> IngestionCheckpoint:
    cp = IngestionCheckpoint(
        source_path=data.source_path,
        source_fingerprint=data.source_fingerprint,
        normalizer_name=data.normalizer_name,
        normalizer_version=data.normalizer_version,
        session_id=data.session_id,
        status=data.status,
        last_source_line=data.last_source_line,
        last_source_offset=data.last_source_offset,
        source_size_bytes=data.source_size_bytes,
        source_mtime_ns=data.source_mtime_ns,
        event_count=data.event_count,
        diagnostic_count=data.diagnostic_count,
        unknown_event_count=data.unknown_event_count,
        resume_state_json=data.resume_state_json,
    )
    db.add(cp)
    db.flush()
    return cp


def mark_checkpoint_completed(
    db: Session,
    checkpoint_id: str,
    result: IngestionCompletion,
) -> IngestionCheckpoint:
    cp = db.query(IngestionCheckpoint).filter(IngestionCheckpoint.id == checkpoint_id).one()
    cp.status = "completed"
    cp.session_id = result.session_id
    cp.event_count = result.event_count
    cp.diagnostic_count = result.diagnostic_count
    cp.unknown_event_count = result.unknown_event_count
    cp.counts_json = result.counts.model_dump()
    cp.last_source_line = result.last_source_line
    cp.last_source_offset = result.last_source_offset
    cp.source_size_bytes = result.source_size_bytes
    cp.source_mtime_ns = result.source_mtime_ns
    cp.resume_state_json = (
        result.resume_state.model_dump() if result.resume_state is not None else None
    )
    cp.error_message = None
    return cp


def mark_checkpoint_failed(
    db: Session,
    checkpoint_id: str,
    error: Exception | str,
) -> IngestionCheckpoint:
    cp = db.query(IngestionCheckpoint).filter(IngestionCheckpoint.id == checkpoint_id).one()
    cp.status = "failed"
    cp.error_message = str(error)[:2000]
    return cp


def record_ingestion_diagnostics(
    db: Session,
    checkpoint_id: str,
    bundle: NormalizedSessionBundle,
) -> int:
    """Store the diagnostics / unknown event counts.

    In the current v1, this only updates the checkpoint counters.
    Full diagnostic records (ingestion_diagnostics table) are deferred.
    """
    cp = db.query(IngestionCheckpoint).filter(IngestionCheckpoint.id == checkpoint_id).one()
    cp.diagnostic_count = len(bundle.diagnostics)
    cp.unknown_event_count = len(bundle.unknown_events)
    return len(bundle.diagnostics) + len(bundle.unknown_events)
