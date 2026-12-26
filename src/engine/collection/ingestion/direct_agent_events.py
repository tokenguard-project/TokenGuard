"""Direct-agent event ingestion.

Stores diagnostic JSON events pushed by a directly-connected agent runtime as
their own source, without pretending they are OTLP spans.  The declared
``source_kind`` decides the canonical identity every row is stamped with.
The only active source is ``hermes_diagnostics``; the historic direct source
is retired and rejected before any database access.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Sequence

from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.engine.agent_adapters.contracts import AgentKind, IngressKind
from src.engine.modeling.direct_agent_action import legacy_direct_action_identity
from src.engine.platform.storage.direct_agent_records import (
    LEGACY_DIRECT_SOURCE,
    DirectAgentEventRecord,
)
from src.engine.platform.storage.models import (
    AgentAction,
    AgentRun,
    APICall,
    DirectIngressDispatchRecord,
    Segment,
    Turn,
)
from src.engine.platform.storage.models import (
    Session as SessionModel,
)

DirectAgentSourceKind = Literal["hermes_diagnostics"]

ACTIVE_DIRECT_SOURCE: DirectAgentSourceKind = "hermes_diagnostics"


class DirectEventContractError(ValueError):
    """A diagnostic event (or batch) violates its structural contract."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        message = code if not detail else f"{code}: {detail}"
        super().__init__(message)


@dataclass(frozen=True)
class DirectSourceIdentity:
    """Canonical identity a declared direct source maps onto (§1.3)."""

    agent_kind: AgentKind | None
    ingress_kind: IngressKind


# The single source→identity mapping for the active direct source.  The
# historic direct source is retired: it is rejected before any database
# access, never resolved to an identity again.
DIRECT_SOURCE_IDENTITIES = {
    "hermes_diagnostics": DirectSourceIdentity(AgentKind.HERMES, IngressKind.DIRECT),
}
SUPPORTED_DIRECT_SOURCE_KINDS = frozenset(DIRECT_SOURCE_IDENTITIES)


def resolve_direct_source_identity(source_kind: str) -> DirectSourceIdentity:
    identity = DIRECT_SOURCE_IDENTITIES.get(source_kind)
    if identity is None:
        raise DirectEventContractError(
            "UNSUPPORTED_DIRECT_SOURCE",
            f"source_kind {source_kind!r} is not a direct diagnostics source",
        )
    return identity


def precheck_direct_source(source_kind: Any) -> None:
    """Reject unusable direct sources before any query, write or side effect.

    Fixed order: a missing or non-string source is ``DIRECT_SOURCE_REQUIRED``;
    the retired historic source is ``LEGACY_DIRECT_SOURCE_RETIRED``; anything
    else that is not the active source is ``UNSUPPORTED_DIRECT_SOURCE``.
    """
    if not isinstance(source_kind, str) or not source_kind:
        raise DirectEventContractError(
            "DIRECT_SOURCE_REQUIRED",
            "direct event delivery must declare its source explicitly",
        )
    if source_kind == LEGACY_DIRECT_SOURCE:
        raise DirectEventContractError(
            "LEGACY_DIRECT_SOURCE_RETIRED",
            f"source_kind {source_kind!r} is a retired direct source; historic "
            f"rows remain read-only and no new events are accepted",
        )
    if source_kind != ACTIVE_DIRECT_SOURCE:
        raise DirectEventContractError(
            "UNSUPPORTED_DIRECT_SOURCE",
            f"source_kind {source_kind!r} is not a direct diagnostics source",
        )


def precheck_direct_delivery(
    source_kind: Any, delivery_mode: Any
) -> None:
    """Full precheck for a committed delivery: source checks, then mode.

    Only the ``api`` delivery mode is active; every other mode is retired and
    rejected before the savepoint opens.
    """
    precheck_direct_source(source_kind)
    if delivery_mode != "api":
        raise DirectEventContractError(
            "DIRECT_DELIVERY_MODE_RETIRED",
            f"delivery_mode {delivery_mode!r} is retired; only 'api' remains",
        )


def validate_direct_source_kind(source_kind: str) -> None:
    resolve_direct_source_identity(source_kind)


def _validate_existing_session_sources(
    db: Session,
    events: Sequence[DirectAgentEvent],
    source_kind: str,
) -> None:
    """Reject a delivery that would re-stamp a Session owned by another source.

    Historic sessions (e.g. the retired direct source) are read-only: before
    any row is written, every touched session's existing ``source_kind`` must
    be either unset or equal to the declared source.  A mismatch is a
    ``DIRECT_SESSION_IDENTITY_CONFLICT`` — the delivery is refused, never
    merged into the historic session.
    """
    for session_id in {event.session_id for event in events}:
        session = db.get(SessionModel, session_id)
        if (
            session is not None
            and session.source_kind is not None
            and session.source_kind != source_kind
        ):
            raise DirectEventContractError(
                "DIRECT_SESSION_IDENTITY_CONFLICT",
                f"Session {session_id!r} already has source_kind="
                f"{session.source_kind!r}; a {source_kind!r} delivery "
                f"cannot re-stamp it",
            )


def _apply_direct_identity(
    row: "SessionModel | DirectAgentEventRecord",
    identity: DirectSourceIdentity,
    *,
    error_code: str,
    source_kind: str | None = None,
) -> None:
    """Validate *row*'s existing canonical identity, then fill missing values.

    Fixed §1.3 semantics: an existing non-null ingress must be ``direct``;
    an existing non-null agent must equal the expected agent — and when the
    expected agent is unknown (``None``), any existing non-null agent
    conflicts and is never cleared.  A Session row that already belongs to a
    different ``source_kind`` is historic and read-only: it is never
    re-stamped, it conflicts.  Missing values are stamped from *identity*
    only after all checks pass.
    """
    expected_agent = (
        identity.agent_kind.value if identity.agent_kind is not None else None
    )
    existing_source = getattr(row, "source_kind", None)
    if (
        source_kind is not None
        and existing_source is not None
        and existing_source != source_kind
    ):
        raise DirectEventContractError(
            error_code,
            f"{type(row).__name__} {row.id!r} already has source_kind="
            f"{existing_source!r}; a {source_kind!r} delivery cannot "
            f"re-stamp it",
        )
    if row.ingress_kind is not None and row.ingress_kind != IngressKind.DIRECT.value:
        raise DirectEventContractError(
            error_code,
            f"{type(row).__name__} {row.id!r} already has ingress_kind="
            f"{row.ingress_kind!r}; a direct source cannot re-stamp it",
        )
    if row.agent_kind is not None and row.agent_kind != expected_agent:
        raise DirectEventContractError(
            error_code,
            f"{type(row).__name__} {row.id!r} already has agent_kind="
            f"{row.agent_kind!r}; expected {expected_agent!r} for this "
            f"direct source",
        )
    if row.agent_kind is None:
        row.agent_kind = expected_agent
    if row.ingress_kind is None:
        row.ingress_kind = identity.ingress_kind.value


def reconcile_direct_session_sources(
    db: Session,
    event_ids: set[str],
    *,
    source_kind: DirectAgentSourceKind,
) -> None:
    """Update source identity from persisted event ownership without reprojecting."""
    if not event_ids:
        return
    identity = resolve_direct_source_identity(source_kind)
    event_rows = (
        db.query(DirectAgentEventRecord)
        .filter(DirectAgentEventRecord.event_id.in_(event_ids))
        .all()
    )
    # Validate every raw event and associated session first; no row is
    # rewritten until the whole batch is known to be identity-consistent.
    for event_row in event_rows:
        _apply_direct_identity(
            event_row, identity, error_code="DIRECT_EVENT_IDENTITY_CONFLICT"
        )
    sessions = []
    for session_id in {event_row.session_id for event_row in event_rows}:
        session = db.get(SessionModel, session_id)
        if session is None:
            continue
        _apply_direct_identity(
            session,
            identity,
            error_code="DIRECT_SESSION_IDENTITY_CONFLICT",
            source_kind=source_kind,
        )
        sessions.append(session)
    for session in sessions:
        session.source_kind = source_kind
        session.source_path = source_kind


class DirectAgentEvent(BaseModel):
    schema_version: str
    event_id: str
    event_type: str
    session_id: str
    run_id: str | None = None
    turn_id: str | None = None
    parent_event_id: str | None = None
    root_event_id: str | None = None
    agent_id: str | None = None
    started_at: str | None = None
    ended_at: str | None = None
    duration_ms: int | None = None
    status: str = "unknown"
    source: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class DirectCorrelationError(ValueError):
    """A tool_call/tool_result scope is ambiguous (duplicates for one id)."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        message = code if not detail else f"{code}: {detail}"
        super().__init__(message)


class DirectDispatchStateConflict(RuntimeError):
    """The dispatch ledger's persisted watermarks are corrupted (§1.3).

    Negative or out-of-order watermark generations are a database-state
    conflict, raised as ``DIRECT_INGRESS_DISPATCH_STATE_CONFLICT`` BEFORE any
    watermark is modified.  Infrastructure/database errors are never mapped
    into this — they propagate unchanged.
    """

    code = "DIRECT_INGRESS_DISPATCH_STATE_CONFLICT"

    def __init__(self, detail: str) -> None:
        super().__init__(f"{self.code}: {detail}")


def canonical_direct_event(event: DirectAgentEvent) -> dict[str, Any]:
    """Canonical JSON value of *event* — the identity used for dedup/conflict."""
    return event.model_dump(mode="json", exclude_none=False)


_REQUIRED_EVENT_FIELDS = {
    "model_call": (("run_id", "MISSING_RUN_ID"), ("turn_id", "MISSING_TURN_ID")),
    "tool_call": (
        ("run_id", "MISSING_RUN_ID"),
        ("turn_id", "MISSING_TURN_ID"),
        (("data", "tool_call_id"), "MISSING_TOOL_CALL_ID"),
        (("data", "tool_name"), "MISSING_TOOL_NAME"),
        (("data", "tool_category"), "MISSING_TOOL_CATEGORY"),
    ),
    "tool_result": (
        ("run_id", "MISSING_RUN_ID"),
        (("data", "tool_call_id"), "MISSING_TOOL_CALL_ID"),
    ),
}


def _field_value(event: DirectAgentEvent, key: str | tuple[str, str]) -> Any:
    if isinstance(key, tuple):
        return event.data.get(key[1])
    return getattr(event, key)


def validate_direct_event(event: DirectAgentEvent) -> None:
    """Validate one event; raise :class:`DirectEventContractError` on violation.

    Every event type requires non-empty ``schema_version``/``event_id``/
    ``event_type``/``session_id``; timestamps, when present, must parse.
    Per-type required correlation fields are listed in
    ``_REQUIRED_EVENT_FIELDS``.  Optional descriptive fields (``source``,
    ``target``, ``prompt_text``, tool-result extras) are deliberately NOT
    required.
    """
    universal = (
        ("schema_version", "MISSING_SCHEMA_VERSION"),
        ("event_id", "MISSING_EVENT_ID"),
        ("event_type", "MISSING_EVENT_TYPE"),
        ("session_id", "MISSING_SESSION_ID"),
    )
    for key, code in universal:
        if not getattr(event, key):
            raise DirectEventContractError(
                code, f"event {event.event_id!r} has empty {key}"
            )
    for key, code in _REQUIRED_EVENT_FIELDS.get(event.event_type, ()):
        if not _field_value(event, key):
            raise DirectEventContractError(
                code, f"{event.event_type} event {event.event_id!r} missing {key}"
            )
    for ts_field in ("started_at", "ended_at"):
        raw = getattr(event, ts_field)
        if raw is not None:
            try:
                _parse_iso_datetime(raw)
            except ValueError as exc:
                raise DirectEventContractError(
                    "INVALID_TIMESTAMP",
                    f"event {event.event_id!r} field {ts_field}={raw!r}: {exc}",
                ) from exc


def validate_direct_batch(events: Sequence[DirectAgentEvent]) -> None:
    """Prevalidate a whole batch before any ORM row is written.

    Every event must pass :func:`validate_direct_event`.  The same
    ``event_id`` appearing twice with the same canonical payload is an
    idempotent redelivery; with a different payload it is a
    ``CONFLICTING_EVENT_ID`` contract error.
    """
    seen: dict[str, dict[str, Any]] = {}
    for event in events:
        validate_direct_event(event)
        canonical = canonical_direct_event(event)
        previous = seen.get(event.event_id)
        if previous is not None and previous != canonical:
            raise DirectEventContractError(
                "CONFLICTING_EVENT_ID",
                f"event_id {event.event_id!r} appears twice in one batch "
                f"with different content",
            )
        seen[event.event_id] = canonical


@dataclass
class DirectPersistenceResult:
    new_count: int = 0
    duplicate_count: int = 0
    error_count: int = 0
    errors: list[str] = field(default_factory=list)
    inserted_event_ids: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class DirectCommittedBatch:
    delivery_mode: Literal["api"]
    # tuple[DirectAgentEvent, ...] — but frozen dataclass won't let us type-hint
    # tuple[DirectAgentEvent, ...] cleanly
    events: tuple
    inserted_event_ids: frozenset[str]
    changed_session_ids: frozenset[str]
    received_at: datetime
    # Declared owner of this batch, so a consumer can refuse one that was not
    # committed for it.  Never inferred from the events themselves.
    source_kind: DirectAgentSourceKind
    error_count: int = 0
    # Phase 11 §1.3: every input session whose dispatch ledger still has
    # ``scheduler_generation < generation`` after this commit — the replay
    # scope for the binder/coordinator.  A session whose delivery was all
    # duplicates can still be incomplete and must appear here, so this set
    # is NEVER derived from ``inserted_event_ids``.
    dispatch_session_ids: frozenset[str] = frozenset()


def compute_direct_event_identity_hash(event: DirectAgentEvent) -> str:
    raw = "|".join([
        event.source or "",
        event.schema_version,
        event.event_id,
    ])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    normalized = value.replace("Z", "+00:00")
    return _as_utc_naive(datetime.fromisoformat(normalized))


def _event_exists(db: Session, event_id: str) -> bool:
    return _find_stored_event(db, event_id) is not None


def _find_stored_event(db: Session, event_id: str) -> DirectAgentEventRecord | None:
    return (
        db.query(DirectAgentEventRecord)
        .filter(DirectAgentEventRecord.event_id == event_id)
        .first()
    )


def _stored_row(
    event: DirectAgentEvent, identity: DirectSourceIdentity
) -> DirectAgentEventRecord:
    return DirectAgentEventRecord(
        event_id=event.event_id,
        schema_version=event.schema_version,
        event_type=event.event_type,
        session_id=event.session_id,
        agent_kind=(
            identity.agent_kind.value if identity.agent_kind is not None else None
        ),
        ingress_kind=identity.ingress_kind.value,
        run_id=event.run_id,
        turn_id=event.turn_id,
        parent_event_id=event.parent_event_id,
        root_event_id=event.root_event_id,
        agent_id=event.agent_id,
        started_at=_parse_iso_datetime(event.started_at),
        ended_at=_parse_iso_datetime(event.ended_at),
        duration_ms=event.duration_ms,
        status=event.status,
        source=event.source,
        data_json=event.data,
        raw_json=json.loads(event.model_dump_json()),
        identity_hash=compute_direct_event_identity_hash(event),
    )


def persist_direct_events(
    db: Session,
    events: list[DirectAgentEvent],
    *,
    source_kind: DirectAgentSourceKind,
) -> DirectPersistenceResult:
    """Persist one delivery atomically: all events or none.

    The declared ``source_kind`` is required and prechecked before any
    database access; it is then resolved to its canonical identity before any
    row is written; every inserted raw event is stamped with it, and an
    already-stored ``event_id`` with the same canonical payload first passes
    the same identity check (``DIRECT_EVENT_IDENTITY_CONFLICT`` otherwise)
    before counting as an idempotent duplicate.  A stored ``event_id`` with
    different content raises ``CONFLICTING_EVENT_ID`` and rolls back the
    whole batch.  On success ``error_count`` is always 0 and ``errors``
    always empty — the fields exist only for the Hermes v1 response shape.
    """
    precheck_direct_source(source_kind)
    identity = resolve_direct_source_identity(source_kind)
    validate_direct_batch(events)
    _validate_existing_session_sources(db, events, source_kind)
    result = DirectPersistenceResult()
    inserted: list[str] = []

    with db.begin_nested():
        for event in events:
            existing = _find_stored_event(db, event.event_id)
            if existing is not None:
                if existing.raw_json == canonical_direct_event(event):
                    _apply_direct_identity(
                        existing,
                        identity,
                        error_code="DIRECT_EVENT_IDENTITY_CONFLICT",
                    )
                    result.duplicate_count += 1
                    continue
                raise DirectEventContractError(
                    "CONFLICTING_EVENT_ID",
                    f"event_id {event.event_id!r} is already stored with "
                    f"different content",
                )
            try:
                with db.begin_nested():
                    db.add(_stored_row(event, identity))
                    db.flush()
            except IntegrityError:
                # Unique-constraint race: the inner savepoint has rolled
                # back, the outer batch savepoint is still usable.  Re-read
                # the row another writer committed (direct query — this
                # compensation path must see the real row even if the
                # pre-write lookup was defeated).
                raced = (
                    db.query(DirectAgentEventRecord)
                    .filter(DirectAgentEventRecord.event_id == event.event_id)
                    .first()
                )
                if raced is None:
                    raise
                if raced.raw_json == canonical_direct_event(event):
                    _apply_direct_identity(
                        raced,
                        identity,
                        error_code="DIRECT_EVENT_IDENTITY_CONFLICT",
                    )
                    result.duplicate_count += 1
                    continue
                raise DirectEventContractError(
                    "CONFLICTING_EVENT_ID",
                    f"event_id {event.event_id!r} raced with different content",
                )
            result.new_count += 1
            inserted.append(event.event_id)

    result.inserted_event_ids = frozenset(inserted)
    return result


def project_direct_events_to_entities(
    db: Session,
    events: list[DirectAgentEvent],
    *,
    source_kind: DirectAgentSourceKind,
) -> None:
    """Project direct-agent events into existing token-tree entities.

    Batch-independent: turn/run/segment summaries are recomputed from current
    DB facts, not from the delivery list.  Each delivery only upserts the
    rows that correspond to its own events.

    Session/Turn/AgentRun rows are pre-created before any entity insert
    to satisfy FK constraints.
    """
    precheck_direct_source(source_kind)
    if not events:
        return

    for event in events:
        _ensure_session_exists(db, event.session_id, source_kind)
        if event.turn_id:
            _ensure_turn_exists(db, event.turn_id, event.session_id)
        if event.run_id and event.turn_id:
            _ensure_run_exists(db, event.run_id, event.session_id, event.turn_id)
            _ensure_segment_exists(db, event)

    for event in events:
        if event.event_type == "model_call":
            _upsert_api_call(db, event)
        elif event.event_type == "tool_call":
            _upsert_tool_call(db, event)
        elif event.event_type == "tool_result":
            _apply_tool_result(db, event)

    # Recompute summaries from DB facts for every touched session
    for session_id in {e.session_id for e in events}:
        _refresh_session_from_db(db, session_id, source_kind)


def _dispatch_watermarks_in_order(row: DirectIngressDispatchRecord) -> bool:
    """The persisted watermark order ``0 <= scheduler <= revision <= binding <= generation``."""
    generations = (
        row.generation,
        row.binding_generation,
        row.revision_generation,
        row.scheduler_generation,
    )
    if any(value is None or value < 0 for value in generations):
        return False
    return (
        0
        <= row.scheduler_generation
        <= row.revision_generation
        <= row.binding_generation
        <= row.generation
    )


def _enroll_direct_dispatch_sessions(
    db: Session,
    identity: DirectSourceIdentity,
    *,
    new_session_ids: set[str],
    all_session_ids: set[str],
) -> frozenset[str]:
    """Same-transaction dispatch-ledger enrollment for committed sessions.

    Runs INSIDE the commit savepoint: the ledger row lives or dies with the
    raw events of the same delivery.  ``generation`` advances exactly once
    per session that has truly-new events in this delivery (pure duplicates
    never increment).  Every input session's existing ledger row is validated
    BEFORE any watermark is touched — negative or out-of-order watermarks are
    a :class:`DirectDispatchStateConflict`.  Returns the §1.3 replay scope:
    every input session whose ``scheduler_generation`` still lags its
    ``generation``.
    """
    agent_kind = identity.agent_kind.value
    ingress_kind = identity.ingress_kind.value
    rows: dict[str, DirectIngressDispatchRecord | None] = {}
    for session_id in sorted(all_session_ids):
        row = (
            db.query(DirectIngressDispatchRecord)
            .filter(
                DirectIngressDispatchRecord.session_id == session_id,
                DirectIngressDispatchRecord.agent_kind == agent_kind,
                DirectIngressDispatchRecord.ingress_kind == ingress_kind,
            )
            .one_or_none()
        )
        if row is not None and not _dispatch_watermarks_in_order(row):
            raise DirectDispatchStateConflict(
                f"ledger row for session {session_id!r} ({agent_kind}/{ingress_kind}) "
                "has negative or out-of-order watermarks"
            )
        rows[session_id] = row

    dispatch: set[str] = set()
    for session_id in sorted(all_session_ids):
        row = rows[session_id]
        if row is None:
            row = DirectIngressDispatchRecord(
                session_id=session_id,
                agent_kind=agent_kind,
                ingress_kind=ingress_kind,
                generation=0,
            )
            db.add(row)
            db.flush()
        if session_id in new_session_ids:
            row.generation += 1
            db.flush()
        if row.scheduler_generation < row.generation:
            dispatch.add(session_id)
    return frozenset(dispatch)


def committed_batch_source_identity(
    batch: "DirectCommittedBatch",
) -> DirectSourceIdentity:
    """The canonical identity of the source that committed *batch*.

    Consumers outside this module (e.g. the shared-core binder) use this
    accessor instead of reading the batch's owner field directly.
    """
    return resolve_direct_source_identity(batch.source_kind)


def commit_direct_agent_events(
    db: Session,
    events: list[DirectAgentEvent],
    *,
    delivery_mode: Literal["api"],
    source_kind: DirectAgentSourceKind,
) -> DirectCommittedBatch:
    """Persist, project and reconcile one delivery in a single savepoint.

    This is the whole commit core: it does not commit (the caller owns the
    outer transaction) and it knows nothing about endpoints, checkpoints or
    any other transport.  ``source_kind`` and ``delivery_mode`` are prechecked
    before the savepoint opens, so an unusable delivery fails before any row
    is written, and the source is carried on the returned batch so consumers
    can refuse a batch that was not committed for them.
    """
    precheck_direct_delivery(source_kind, delivery_mode)
    identity = resolve_direct_source_identity(source_kind)
    with db.begin_nested():
        persistence_result = persist_direct_events(db, events, source_kind=source_kind)
        inserted_event_ids = persistence_result.inserted_event_ids
        inserted_events = [
            event for event in events if event.event_id in inserted_event_ids
        ]
        project_direct_events_to_entities(db, inserted_events, source_kind=source_kind)
        reconcile_direct_session_sources(
            db,
            {event.event_id for event in events},
            source_kind=source_kind,
        )
        dispatch_session_ids = _enroll_direct_dispatch_sessions(
            db,
            identity,
            new_session_ids={event.session_id for event in inserted_events},
            all_session_ids={event.session_id for event in events},
        )

    return DirectCommittedBatch(
        delivery_mode=delivery_mode,
        events=tuple(events),
        inserted_event_ids=inserted_event_ids,
        changed_session_ids=frozenset(
            {event.session_id for event in inserted_events}
        ),
        received_at=datetime.now(timezone.utc),
        source_kind=source_kind,
        error_count=persistence_result.error_count,
        dispatch_session_ids=dispatch_session_ids,
    )


def _ensure_session_exists(
    db: Session,
    session_id: str,
    source_kind: DirectAgentSourceKind,
) -> SessionModel:
    identity = resolve_direct_source_identity(source_kind)
    session = db.get(SessionModel, session_id)
    if session is None:
        session = SessionModel(
            id=session_id,
            source_kind=source_kind,
            source_path=source_kind,
            agent_kind=(
                identity.agent_kind.value if identity.agent_kind is not None else None
            ),
            ingress_kind=identity.ingress_kind.value,
        )
        db.add(session)
        db.flush()
        return session
    _apply_direct_identity(
        session,
        identity,
        error_code="DIRECT_SESSION_IDENTITY_CONFLICT",
        source_kind=source_kind,
    )
    return session


def _ensure_turn_exists(db: Session, turn_id: str, session_id: str) -> Turn:
    turn = db.get(Turn, turn_id)
    if turn is None:
        turn = Turn(id=turn_id, session_id=session_id)
        db.add(turn)
        db.flush()
    return turn


def _ensure_run_exists(db: Session, run_id: str, session_id: str, turn_id: str) -> AgentRun:
    run = db.get(AgentRun, run_id)
    if run is None:
        run = AgentRun(id=run_id, session_id=session_id, turn_id=turn_id)
        db.add(run)
        db.flush()
    return run


def _segment_id(session_id: str, run_id: str) -> str:
    digest = hashlib.sha256(f"{session_id}|{run_id}".encode("utf-8")).hexdigest()[:32]
    # The historic "taowork-segment-" prefix is frozen (Phase 8 handoff,
    # Phase 9 §1.4): re-projecting events must land on the same Segment ids,
    # so the shared projection keeps the original prefix and labels.
    return f"taowork-segment-{digest}"


def _ensure_segment_exists(db: Session, event: DirectAgentEvent) -> Segment:
    segment_id = _segment_id(event.session_id, event.run_id or "")
    segment = db.get(Segment, segment_id)
    if segment is None:
        segment = Segment(
            id=segment_id,
            session_id=event.session_id,
            turn_id=event.turn_id,
            run_id=event.run_id,
            segment_type="execution",
            title="TaoWork agent run",
            boundary_source="taowork_run",
        )
        db.add(segment)
        db.flush()
    return segment


def _resolve_direct_action_row(
    db: Session,
    session_id: str,
    run_id: str,
    agent_id: str | None,
    raw_tool_call_id: str,
) -> AgentAction | None:
    """Find or create the scoped AgentAction row for a tool_call.

    1. Try scoped key first.
    2. Then resolve a unique same-scope raw call and its legacy source_event_id.
    3. Return None when zero or multiple raw call events are found (abstain).
    """
    scoped_key = legacy_direct_action_identity(session_id, run_id, agent_id, raw_tool_call_id)
    action = db.get(AgentAction, scoped_key)
    if action is not None:
        return action

    call_rows = (
        db.query(DirectAgentEventRecord)
        .filter(
            DirectAgentEventRecord.session_id == session_id,
            DirectAgentEventRecord.run_id == run_id,
            DirectAgentEventRecord.agent_id == agent_id,
            DirectAgentEventRecord.event_type == "tool_call",
        )
        .all()
    )
    matching_call_ids = [
        row.event_id for row in call_rows
        if (row.data_json or {}).get("tool_call_id") == raw_tool_call_id
    ]
    if len(matching_call_ids) != 1:
        return None
    return (
        db.query(AgentAction)
        .filter(
            AgentAction.session_id == session_id,
            AgentAction.source_event_id == matching_call_ids[0],
        )
        .one_or_none()
    )


def _latest_api_call_id(db: Session, event: DirectAgentEvent) -> str | None:
    query = (
        db.query(APICall.id)
        .join(
            DirectAgentEventRecord,
            DirectAgentEventRecord.event_id == APICall.source_event_id,
        )
        .filter(
            APICall.session_id == event.session_id,
            APICall.run_id == event.run_id,
            DirectAgentEventRecord.agent_id == event.agent_id,
            DirectAgentEventRecord.event_type == "model_call",
        )
    )
    started_at = _parse_iso_datetime(event.started_at)
    if started_at is not None:
        query = query.filter(DirectAgentEventRecord.started_at <= started_at)
    row = query.order_by(
        DirectAgentEventRecord.started_at.desc(),
        DirectAgentEventRecord.event_id.desc(),
    ).first()
    return row[0] if row else None


def _upsert_tool_call(db: Session, event: DirectAgentEvent) -> None:
    """Upsert AgentAction from a tool_call event using scoped action key."""
    if not event.run_id:
        raise DirectEventContractError(
            "MISSING_RUN_ID",
            f"tool_call event {event.event_id!r} reached projection without run_id",
        )
    data = event.data
    raw_tool_call_id = data.get("tool_call_id")
    if not raw_tool_call_id:
        raise DirectEventContractError(
            "MISSING_TOOL_CALL_ID",
            f"tool_call event {event.event_id!r} reached projection without "
            f"data.tool_call_id",
        )

    scoped_key = legacy_direct_action_identity(
        event.session_id, event.run_id, event.agent_id, raw_tool_call_id,
    )

    action = _resolve_direct_action_row(
        db, event.session_id, event.run_id, event.agent_id,
        raw_tool_call_id,
    )

    if action is None:
        action = AgentAction(
            id=scoped_key,
            session_id=event.session_id,
            turn_id=event.turn_id,
            run_id=event.run_id,
            action_type=data.get("tool_category") or "unknown",
            name=data.get("tool_name") or "unknown",
        )
        db.add(action)

    action.source_event_id = event.event_id
    action.tool_call_id = raw_tool_call_id
    action.segment_id = _segment_id(event.session_id, event.run_id)
    action.api_call_id = _latest_api_call_id(db, event)
    action.action_type = data.get("tool_category") or action.action_type
    action.name = data.get("tool_name") or action.name
    action.target = data.get("target")
    action.arguments_json = {
        "tool_input_size_bytes": data.get("tool_input_size_bytes"),
        "tool_input_hash": data.get("tool_input_hash"),
    }
    action.started_at = _parse_iso_datetime(event.started_at)
    action.ended_at = _parse_iso_datetime(event.ended_at)
    action.status = event.status
    # STOP writing parent_event_id to parent_span_id
    action.parent_span_id = None
    db.flush()

    stored_results = (
        db.query(DirectAgentEventRecord)
        .filter(
            DirectAgentEventRecord.session_id == event.session_id,
            DirectAgentEventRecord.run_id == event.run_id,
            DirectAgentEventRecord.agent_id == event.agent_id,
            DirectAgentEventRecord.event_type == "tool_result",
        )
        .order_by(
            DirectAgentEventRecord.started_at.asc(),
            DirectAgentEventRecord.event_id.asc(),
        )
        .all()
    )
    matching_results = [
        row for row in stored_results
        if (row.data_json or {}).get("tool_call_id") == raw_tool_call_id
    ]
    if len(matching_results) == 1:
        _apply_tool_result(
            db,
            DirectAgentEvent.model_validate(matching_results[0].raw_json),
        )


def _apply_tool_result(db: Session, event: DirectAgentEvent) -> None:
    """Apply tool_result to its scoped AgentAction row."""
    data = event.data
    raw_tool_call_id = data.get("tool_call_id")
    if not raw_tool_call_id or not event.run_id:
        raise DirectEventContractError(
            "MISSING_TOOL_CALL_ID" if not raw_tool_call_id else "MISSING_RUN_ID",
            f"tool_result event {event.event_id!r} reached projection without "
            f"required correlation fields",
        )

    action = _resolve_direct_action_row(
        db, event.session_id, event.run_id, event.agent_id,
        raw_tool_call_id,
    )
    if action is None:
        return

    success = bool(data.get("success"))
    result_size = int(data.get("result_size_bytes") or 0)
    result_hash = data.get("result_hash")
    action.ended_at = _parse_iso_datetime(event.ended_at)
    action.status = "ok" if success else "error"
    action.error_message = None if success else event.status
    action.estimated_result_tokens = result_size // 4
    action.result_summary = f"size={result_size} hash={result_hash}"
    db.flush()


def _upsert_api_call(db: Session, event: DirectAgentEvent) -> None:
    """Upsert APICall from a model_call event."""
    if not event.run_id or not event.turn_id:
        return
    data = event.data
    api_call = db.get(APICall, event.event_id)
    if api_call is None:
        api_call = APICall(
            id=event.event_id,
            session_id=event.session_id,
            turn_id=event.turn_id,
            run_id=event.run_id,
        )
        db.add(api_call)
    api_call.source_event_id = event.event_id
    api_call.segment_id = _segment_id(event.session_id, event.run_id)
    api_call.provider = data.get("provider")
    api_call.model = data.get("model")
    api_call.stop_reason = data.get("stop_reason")
    api_call.started_at = _parse_iso_datetime(event.started_at)
    api_call.input_tokens = int(data.get("input_tokens") or 0)
    api_call.output_tokens = int(data.get("output_tokens") or 0)
    api_call.cache_read_tokens = int(data.get("cache_read_tokens") or 0)
    api_call.cache_write_tokens = int(data.get("cache_write_tokens") or 0)
    api_call.total_tokens = int(data.get("total_tokens") or 0)
    # STOP writing parent_event_id to parent_span_id
    api_call.parent_span_id = None
    db.flush()


def _refresh_session_from_db(
    db: Session,
    session_id: str,
    source_kind: DirectAgentSourceKind,
) -> None:
    """Recompute Session/Turn/AgentRun summaries from current DB facts.

    This replaces the old batch-dependent logic. Every entity row is
    refreshed from the actual database state, so whether events arrived
    in one batch or one-at-a-time via SSE, the result is the same.
    """
    session = db.get(SessionModel, session_id)
    if session is None:
        session = SessionModel(
            id=session_id,
            source_kind=source_kind,
            source_path=source_kind,
        )
        db.add(session)
        db.flush()
    if session.source_kind is not None and session.source_kind != source_kind:
        # Defense-in-depth: a session owned by another source is historic and
        # read-only; never re-stamp it while refreshing summaries.
        raise DirectEventContractError(
            "DIRECT_SESSION_IDENTITY_CONFLICT",
            f"Session {session_id!r} already has source_kind="
            f"{session.source_kind!r}; a {source_kind!r} delivery "
            f"cannot re-stamp it",
        )

    session.source_kind = source_kind
    session.source_path = source_kind

    raw_events = (
        db.query(DirectAgentEventRecord)
        .filter(DirectAgentEventRecord.session_id == session_id)
        .all()
    )
    ordered_events = sorted(
        raw_events,
        key=lambda event: (
            _as_utc_naive(event.started_at) or datetime.max,
            event.event_id,
        ),
    )
    if ordered_events:
        first_event = ordered_events[0]
        first_prompt = next(
            (event for event in ordered_events if event.event_type == "user_prompt"),
            first_event,
        )
        session.source_event_id = first_prompt.event_id
        event_starts = [
            value for value in (_as_utc_naive(event.started_at) for event in ordered_events)
            if value is not None
        ]
        event_ends = [
            value
            for value in (
                _as_utc_naive(event.ended_at) or _as_utc_naive(event.started_at)
                for event in ordered_events
            )
            if value is not None
        ]
        if event_starts:
            session.started_at = min(event_starts)

        latest_main_event = next(
            (event for event in reversed(ordered_events) if event.agent_id == "main"),
            None,
        )
        latest_main_run_id = (
            latest_main_event.run_id if latest_main_event is not None else None
        )
        main_terminal = next(
            (
                event
                for event in reversed(ordered_events)
                if event.agent_id == "main"
                and event.run_id == latest_main_run_id
                and event.event_type == "agent_run"
            ),
            None,
        )
        if main_terminal is not None:
            session.ended_at = (
                _as_utc_naive(main_terminal.ended_at)
                or _as_utc_naive(main_terminal.started_at)
            )
            session.status = str(
                (main_terminal.data_json or {}).get("outcome") or main_terminal.status
            )
        else:
            session.ended_at = max(event_ends) if event_ends else None
            session.status = "running"

    # Refresh session-level tokens from all APICalls
    api_calls = db.query(APICall).filter(APICall.session_id == session_id).all()
    totals = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "total_tokens": 0,
    }
    for ac in api_calls:
        totals["input_tokens"] += ac.input_tokens or 0
        totals["output_tokens"] += ac.output_tokens or 0
        totals["cache_read_tokens"] += ac.cache_read_tokens or 0
        totals["cache_write_tokens"] += ac.cache_write_tokens or 0
        totals["total_tokens"] += ac.total_tokens or 0
    _set_token_totals(session, totals)

    if api_calls:
        times = [(ac.started_at, ac.started_at) for ac in api_calls if ac.started_at]
        if times:
            session.started_at = _min_datetime(session.started_at, min(t[0] for t in times))
            session.ended_at = _max_datetime(session.ended_at, max(t[1] for t in times))

    # Refresh turns
    turn_ids = {ac.turn_id for ac in api_calls if ac.turn_id}
    turn_ids.update(event.turn_id for event in ordered_events if event.turn_id)
    for turn_id in sorted(turn_ids):
        turn = db.get(Turn, turn_id)
        if turn is None:
            turn = Turn(id=turn_id, session_id=session_id)
            db.add(turn)
            db.flush()
        turn.index = _parse_turn_index(turn_id)
        turn_ac = [ac for ac in api_calls if ac.turn_id == turn_id]
        if turn_ac:
            turn_totals = {
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "total_tokens": 0,
            }
            for ac in turn_ac:
                for k in turn_totals:
                    turn_totals[k] += getattr(ac, k) or 0
            _set_token_totals(turn, turn_totals)

        turn_events = [event for event in ordered_events if event.turn_id == turn_id]
        if turn_events:
            turn.source_event_id = turn_events[0].event_id
            turn_starts = [
                value for value in (_as_utc_naive(event.started_at) for event in turn_events)
                if value is not None
            ]
            turn_ends = [
                value
                for value in (
                    _as_utc_naive(event.ended_at) or _as_utc_naive(event.started_at)
                    for event in turn_events
                )
                if value is not None
            ]
            turn.started_at = min(turn_starts) if turn_starts else None
            turn.ended_at = max(turn_ends) if turn_ends else None
            prompt_event = next(
                (event for event in turn_events if event.event_type == "user_prompt"),
                None,
            )
            prompt_text = (
                (prompt_event.data_json or {}).get("prompt_text") if prompt_event else None
            )
            if isinstance(prompt_text, str) and prompt_text.strip():
                turn.prompt_summary = prompt_text.strip()

    # Refresh runs — scoped by (session_id, run_id) from all actions
    actions = db.query(AgentAction).filter(AgentAction.session_id == session_id).all()
    run_ids = (
        {a.run_id for a in actions if a.run_id}
        | {ac.run_id for ac in api_calls if ac.run_id}
        | {event.run_id for event in ordered_events if event.run_id}
    )
    for run_id in sorted(run_ids, key=str):
        run = db.get(AgentRun, run_id)
        if run is None:
            run = AgentRun(id=run_id, session_id=session_id)
            db.add(run)
            db.flush()
        run_ac = [ac for ac in api_calls if ac.run_id == run_id]
        run_actions = [a for a in actions if a.run_id == run_id]
        run.api_call_count = len(run_ac)
        run.action_count = len(run_actions)
        run_totals = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
            "total_tokens": 0,
        }
        for ac in run_ac:
            for k in run_totals:
                run_totals[k] += getattr(ac, k) or 0
        _set_token_totals(run, run_totals)

        if run_ac:
            run_times = [(ac.started_at, ac.started_at) for ac in run_ac if ac.started_at]
            if run_times:
                run.started_at = _min_datetime(run.started_at, min(t[0] for t in run_times))
                run.ended_at = _max_datetime(run.ended_at, max(t[1] for t in run_times))

        run_events = [event for event in ordered_events if event.run_id == run_id]
        if run_events:
            first_run_event = run_events[0]
            if first_run_event.turn_id:
                run.turn_id = first_run_event.turn_id
            run_starts = [
                value for value in (_as_utc_naive(event.started_at) for event in run_events)
                if value is not None
            ]
            if run_starts:
                run.started_at = min(run_starts)
            terminal = next(
                (event for event in reversed(run_events) if event.event_type == "agent_run"),
                None,
            )
            if terminal is not None:
                run.source_event_id = terminal.event_id
                run.ended_at = (
                    _as_utc_naive(terminal.ended_at) or _as_utc_naive(terminal.started_at)
                )
                run.status = str((terminal.data_json or {}).get("outcome") or terminal.status)
            else:
                run.status = "running"


def _set_token_totals(target: Any, totals: dict[str, int]) -> None:
    target.total_input_tokens = totals["input_tokens"]
    target.total_output_tokens = totals["output_tokens"]
    target.total_cache_read_tokens = totals["cache_read_tokens"]
    target.total_cache_write_tokens = totals["cache_write_tokens"]
    target.total_tokens = totals["total_tokens"]


def _parse_turn_index(turn_id: str) -> int:
    match = re.search(r"turn(\d+)$", turn_id)
    return int(match.group(1)) if match else 0


def _min_datetime(left: datetime | None, right: datetime | None) -> datetime | None:
    left = _as_utc_naive(left)
    right = _as_utc_naive(right)
    if left is None:
        return right
    if right is None:
        return left
    return min(left, right)


def _max_datetime(left: datetime | None, right: datetime | None) -> datetime | None:
    left = _as_utc_naive(left)
    right = _as_utc_naive(right)
    if left is None:
        return right
    if right is None:
        return left
    return max(left, right)


def _as_utc_naive(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value
    return value.astimezone(timezone.utc).replace(tzinfo=None)
