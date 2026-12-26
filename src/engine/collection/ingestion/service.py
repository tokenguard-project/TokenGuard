"""Ingestion Service — orchestrate normalizer + fingerprint + repository."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from sqlalchemy.orm import Session

from src.engine.collection.ingestion.fingerprints import (
    build_ingestion_key,
    compute_file_fingerprint,
    compute_text_sha256,
)
from src.engine.modeling.normalizer.openclaw import normalize_openclaw_events
from src.engine.modeling.normalizer.raw_events import parse_appended_raw_events, parse_raw_events
from src.engine.modeling.normalizer.schemas import NormalizerResumeState
from src.engine.platform.schemas.ingestion import (
    IngestionCheckpointCreate,
    IngestionCompletion,
    IngestionResult,
    SourceFingerprint,
)
from src.engine.platform.storage.repositories.execution_tree import (
    append_execution_tree_bundle,
    delete_execution_tree_session,
    get_execution_tree_counts,
    persist_execution_tree_bundle,
)
from src.engine.platform.storage.repositories.ingestion import (
    create_checkpoint,
    get_checkpoint_by_source_path,
    mark_checkpoint_completed,
    mark_checkpoint_failed,
)

IngestionMode = Literal["skip_existing", "replace_existing"]
_EXCLUDED_SESSION_FILE_MARKERS = (".deleted.", ".trajectory.", ".checkpoint.")


def _count_bundle_events(bundle) -> int:
    return (
        len(bundle.turns)
        + len(bundle.runs)
        + len(bundle.segments)
        + len(bundle.api_calls)
        + len(bundle.actions)
        + len(bundle.responses)
    )


def _reset_checkpoint_for_retry(checkpoint, source_fingerprint: SourceFingerprint, bundle) -> None:
    checkpoint.status = "pending"
    checkpoint.source_path = source_fingerprint.source_path
    checkpoint.source_fingerprint = source_fingerprint.content_sha256
    checkpoint.source_size_bytes = source_fingerprint.source_size_bytes
    checkpoint.source_mtime_ns = source_fingerprint.source_mtime_ns
    checkpoint.event_count = _count_bundle_events(bundle)
    checkpoint.diagnostic_count = len(bundle.diagnostics)
    checkpoint.unknown_event_count = len(bundle.unknown_events)
    checkpoint.error_message = None
    checkpoint.counts_json = None
    checkpoint.resume_state_json = None
    checkpoint.last_source_line = None
    checkpoint.last_source_offset = None


def _count_source_lines(text: str) -> int:
    return len(text.splitlines())


def _count_execution_tree_rows(counts) -> int:
    return (
        counts.turns
        + counts.agent_runs
        + counts.segments
        + counts.api_calls
        + counts.actions
        + counts.responses
    )


def _load_resume_state(checkpoint) -> NormalizerResumeState | None:
    if not checkpoint.resume_state_json:
        return None
    return NormalizerResumeState.model_validate(checkpoint.resume_state_json)


def _compute_consumed_prefix_hash(path: Path, offset: int) -> str:
    prefix = path.read_bytes()[:offset]
    return compute_text_sha256(prefix.decode("utf-8").replace("\r\n", "\n"))


def _should_attempt_append(
    checkpoint,
    source_fingerprint: SourceFingerprint,
    path: Path,
    mode: IngestionMode,
) -> bool:
    if checkpoint is None or mode == "replace_existing":
        return False
    if checkpoint.status != "completed" or checkpoint.session_id is None:
        return False
    if checkpoint.last_source_offset is None or checkpoint.resume_state_json is None:
        return False
    if source_fingerprint.source_size_bytes is None:
        return False
    if checkpoint.source_size_bytes is not None and (
        source_fingerprint.source_size_bytes < checkpoint.source_size_bytes
    ):
        return False
    if (
        checkpoint.source_mtime_ns is not None
        and source_fingerprint.source_mtime_ns is not None
        and source_fingerprint.source_mtime_ns < checkpoint.source_mtime_ns
    ):
        return False
    if source_fingerprint.source_size_bytes <= checkpoint.last_source_offset:
        return False
    return (
        _compute_consumed_prefix_hash(path, checkpoint.last_source_offset)
        == checkpoint.source_fingerprint
    )


def _attempt_append_ingestion(
    db: Session,
    path: Path,
    checkpoint,
    source_fingerprint: SourceFingerprint,
) -> IngestionResult | None:
    resume_state = _load_resume_state(checkpoint)
    if resume_state is None:
        return None

    tail = parse_appended_raw_events(
        path,
        source_path=source_fingerprint.source_path,
        start_line=(checkpoint.last_source_line or 0) + 1,
        start_offset=checkpoint.last_source_offset or 0,
    )

    if not tail.events:
        return IngestionResult(
            status="skipped_existing",
            session_id=checkpoint.session_id,
            checkpoint_id=checkpoint.id,
            source_fingerprint=build_ingestion_key(source_fingerprint),
            diagnostic_count=checkpoint.diagnostic_count or 0,
            unknown_event_count=checkpoint.unknown_event_count or 0,
        )

    bundle = normalize_openclaw_events(
        tail.events,
        fixture_id=path.stem,
        source_path=source_fingerprint.source_path,
        resume_state=resume_state,
    )

    savepoint = db.begin_nested()
    try:
        persist_result = append_execution_tree_bundle(db, bundle)
        savepoint.commit()
    except Exception:
        savepoint.rollback()
        return None

    total_counts = get_execution_tree_counts(db, checkpoint.session_id)
    checkpoint.source_fingerprint = _compute_consumed_prefix_hash(
        path,
        tail.last_source_offset or 0,
    )
    mark_checkpoint_completed(
        db,
        checkpoint.id,
        IngestionCompletion(
            session_id=checkpoint.session_id,
            event_count=_count_execution_tree_rows(total_counts),
            diagnostic_count=(checkpoint.diagnostic_count or 0) + len(bundle.diagnostics),
            unknown_event_count=(checkpoint.unknown_event_count or 0) + len(bundle.unknown_events),
            counts=total_counts,
            last_source_line=tail.last_source_line,
            last_source_offset=tail.last_source_offset,
            source_size_bytes=source_fingerprint.source_size_bytes,
            source_mtime_ns=source_fingerprint.source_mtime_ns,
            resume_state=bundle.resume_state,
        ),
    )

    return IngestionResult(
        status="completed",
        session_id=checkpoint.session_id,
        checkpoint_id=checkpoint.id,
        source_fingerprint=build_ingestion_key(source_fingerprint),
        counts=persist_result.inserted,
        diagnostic_count=len(bundle.diagnostics),
        unknown_event_count=len(bundle.unknown_events),
    )


def ingest_normalized_bundle(
    db: Session,
    bundle,
    *,
    source_fingerprint: SourceFingerprint,
    mode: IngestionMode = "skip_existing",
    last_source_line: int | None = None,
    last_source_offset: int | None = None,
) -> IngestionResult:
    """Persist a NormalizedSessionBundle with idempotency and checkpoint tracking."""
    ingestion_key = build_ingestion_key(source_fingerprint)
    session_id = bundle.session.id
    is_same_source_content = False

    # ── Idempotency check ──
    existing = get_checkpoint_by_source_path(
        db,
        source_fingerprint.source_path,
        source_fingerprint.normalizer_name,
        source_fingerprint.normalizer_version,
    )
    if existing:
        is_same_source_content = (
            existing.source_fingerprint == source_fingerprint.content_sha256
        )

    if (
        existing
        and existing.status == "completed"
        and is_same_source_content
        and mode == "skip_existing"
    ):
        return IngestionResult(
            status="skipped_existing",
            session_id=session_id,
            checkpoint_id=existing.id,
            source_fingerprint=ingestion_key,
            diagnostic_count=existing.diagnostic_count or 0,
            unknown_event_count=existing.unknown_event_count or 0,
        )

    # ── Session ID collision/existence check ──
    from src.engine.platform.storage.models import Session as SessionModel
    conflict_session = db.query(SessionModel).filter(SessionModel.id == session_id).one_or_none()

    if existing is None and conflict_session and mode == "skip_existing":
        return IngestionResult(
            status="skipped_existing",
            session_id=session_id,
            checkpoint_id=None,
            source_fingerprint=ingestion_key,
            diagnostic_count=0,
            unknown_event_count=0,
        )

    replace_existing = mode == "replace_existing" or (
        existing is not None and not is_same_source_content
    )
    if replace_existing and existing:
        existing.session_id = None
        db.flush()
    if replace_existing or (conflict_session and mode == "replace_existing"):
        delete_execution_tree_session(db, session_id)

    # ── Create or reuse checkpoint record ──
    total_events = _count_bundle_events(bundle)
    if existing and replace_existing:
        # Reuse the existing checkpoint to avoid violating the unique
        # constraint on (source_fingerprint, normalizer_name, normalizer_version).
        checkpoint = existing
        _reset_checkpoint_for_retry(checkpoint, source_fingerprint, bundle)
        db.flush()
    else:
        checkpoint = create_checkpoint(
            db,
            IngestionCheckpointCreate(
                source_path=source_fingerprint.source_path,
                source_fingerprint=source_fingerprint.content_sha256,
                normalizer_name=source_fingerprint.normalizer_name,
                normalizer_version=source_fingerprint.normalizer_version,
                session_id=None,
                status="pending",
                source_size_bytes=source_fingerprint.source_size_bytes,
                source_mtime_ns=source_fingerprint.source_mtime_ns,
                event_count=total_events,
                diagnostic_count=len(bundle.diagnostics),
                unknown_event_count=len(bundle.unknown_events),
                resume_state_json=(
                    bundle.resume_state.model_dump()
                    if getattr(bundle, "resume_state", None) is not None
                    else None
                ),
            ),
        )

    # ── Persist execution tree (with savepoint for clean rollback) ──
    savepoint = db.begin_nested()
    try:
        persist_result = persist_execution_tree_bundle(
            db, bundle, replace_existing=False  # already handled above
        )
        savepoint.commit()
    except Exception as exc:
        savepoint.rollback()
        mark_checkpoint_failed(db, checkpoint.id, exc)
        db.flush()
        return IngestionResult(
            status="failed",
            session_id=session_id,
            checkpoint_id=checkpoint.id,
            source_fingerprint=ingestion_key,
            error_message=str(exc),
        )

    # ── Mark checkpoint completed ──
    mark_checkpoint_completed(
        db,
        checkpoint.id,
        IngestionCompletion(
            session_id=session_id,
            event_count=total_events,
            diagnostic_count=len(bundle.diagnostics),
            unknown_event_count=len(bundle.unknown_events),
            counts=persist_result.inserted,
            last_source_line=last_source_line,
            last_source_offset=last_source_offset,
            source_size_bytes=source_fingerprint.source_size_bytes,
            source_mtime_ns=source_fingerprint.source_mtime_ns,
            resume_state=getattr(bundle, "resume_state", None),
        ),
    )

    return IngestionResult(
        status="replaced" if replace_existing else "completed",
        session_id=session_id,
        checkpoint_id=checkpoint.id,
        source_fingerprint=ingestion_key,
        counts=persist_result.inserted,
        diagnostic_count=len(bundle.diagnostics),
        unknown_event_count=len(bundle.unknown_events),
    )


def discover_session_files(root: Path) -> list[Path]:
    """Return supported top-level OpenClaw session files in stable name order."""
    return sorted(
        (
            path
            for path in root.iterdir()
            if path.is_file()
            and path.suffix == ".jsonl"
            and not any(marker in path.name for marker in _EXCLUDED_SESSION_FILE_MARKERS)
        ),
        key=lambda path: path.name,
    )


def ingest_session_file(
    db: Session,
    path: Path,
    *,
    mode: IngestionMode = "skip_existing",
) -> IngestionResult:
    """Load, normalize, and persist a real OpenClaw JSONL session file."""
    source_fingerprint = compute_file_fingerprint(path)
    existing = get_checkpoint_by_source_path(
        db,
        source_fingerprint.source_path,
        source_fingerprint.normalizer_name,
        source_fingerprint.normalizer_version,
    )

    if _should_attempt_append(existing, source_fingerprint, path, mode):
        append_result = _attempt_append_ingestion(db, path, existing, source_fingerprint)
        if append_result is not None:
            return append_result

    text = path.read_text(encoding="utf-8")
    events = parse_raw_events(text, source_path=source_fingerprint.source_path)
    bundle = normalize_openclaw_events(
        events,
        fixture_id=path.stem,
        source_path=source_fingerprint.source_path,
    )
    return ingest_normalized_bundle(
        db,
        bundle,
        source_fingerprint=source_fingerprint,
        mode=mode,
        last_source_line=_count_source_lines(text),
        last_source_offset=source_fingerprint.source_size_bytes,
    )
