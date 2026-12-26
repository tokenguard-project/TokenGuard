"""OpenClaw action-to-trace correlation coordinator (phase 8A).

The coordinator owns the ``openclaw_action_correlations`` ledger. A typed
OpenClaw plugin attests a binary identity pair — the host's ``sessionId`` and
``toolCallId`` — and this module, and only this module, decides when that
attestation may bind to persisted OTel evidence:

- the one join key is an exact, byte-for-byte ``tool_call_id`` equality with
  the ``gen_ai.tool.call.id`` attribute of exactly one persisted
  ``openclaw.tool.execution`` span;
- the OTel trace of that span is the action's observation closure: binding
  attributes only the ``openclaw.*`` spans of that trace to one Session;
- zero matches legally stay pending; ambiguity and ownership conflicts are
  visible terminal failures with fixed error codes — never silent picks;
- the host hook's diagnostic trace id is a different id domain and is never
  an input here;
- a pending record expires once its ``expires_at`` has passed, and nothing
  else is consulted: the evidence recorder moves that deadline to a 24-hour
  cap when a call's before arrives (the call is running) and back to the
  5-minute binding window when its after arrives; a call with no events
  keeps the window it was registered with.

All work happens inside the caller's transaction; this module never commits,
never schedules analysis itself, and knows nothing about any downstream
semantic pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Literal, cast

from sqlalchemy.orm import Session as DbSession

from src.engine.agent_adapters.openclaw_correlation_policy import (
    CORRELATION_IN_FLIGHT_MAX_SECONDS,
    CORRELATION_TTL_SECONDS,
)
from src.engine.agent_adapters.openclaw_tool_evidence import has_tool_evidence
from src.engine.platform.schemas.otel import DecodedSpan
from src.engine.platform.storage.models import (
    OpenClawActionCorrelationRecord,
    OtelSpan,
)
from src.engine.platform.storage.models import Session as SessionModel

TOOL_SPAN_NAME = "openclaw.tool.execution"
OPENCLAW_PREFIX = "openclaw."
TOOL_CALL_ATTRIBUTE = "gen_ai.tool.call.id"

STATE_PENDING = "pending"
STATE_BOUND = "bound"
STATE_EXPIRED = "expired"
STATE_FAILED = "failed"

ERROR_CONTRACT = "OPENCLAW_CORRELATION_CONTRACT_ERROR"
ERROR_EXPIRED = "OPENCLAW_CORRELATION_EXPIRED"
ERROR_TERMINAL = "OPENCLAW_CORRELATION_TERMINAL"
ERROR_SESSION_CONFLICT = "OPENCLAW_TOOL_CALL_SESSION_CONFLICT"
ERROR_MULTIPLE_TOOL_SPANS = "OPENCLAW_CORRELATION_MULTIPLE_TOOL_SPANS"
ERROR_TOOL_SPAN_CONFLICT = "OPENCLAW_TOOL_SPAN_CORRELATION_CONFLICT"
ERROR_TRACE_OWNERSHIP = "OPENCLAW_CORRELATION_TRACE_OWNERSHIP_CONFLICT"
ERROR_IDENTITY_CONFLICT = "OPENCLAW_CORRELATION_SESSION_IDENTITY_CONFLICT"

_COMPATIBLE_SOURCE_KINDS = ("otel_raw",)
_COMPATIBLE_AGENT_KINDS = (None, "openclaw")
_COMPATIBLE_INGRESS_KINDS = (None, "otel")


class OpenClawCorrelationError(ValueError):
    """A registration request violated its identity contract."""

    code: str

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        message = code if not detail else f"{code}: {detail}"
        super().__init__(message)


@dataclass(frozen=True)
class OpenClawCorrelationRegistration:
    """The only registration input: the host-provided identity pair."""

    session_id: str
    tool_call_id: str


@dataclass(frozen=True)
class OpenClawCorrelationResult:
    session_id: str
    tool_call_id: str
    state: Literal["pending", "bound"]
    changed_session_ids: frozenset[str]


@dataclass(frozen=True)
class OpenClawCorrelationReconcileResult:
    changed_session_ids: frozenset[str]
    error_codes: tuple[str, ...]


def _default_clock() -> datetime:
    return datetime.now(timezone.utc)


def _is_nonblank_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _tool_call_id_of(span: OtelSpan) -> str | None:
    attributes = span.attributes_json
    if not isinstance(attributes, dict):
        return None
    value = attributes.get(TOOL_CALL_ATTRIBUTE)
    return value if isinstance(value, str) and value else None


def _session_identity_is_compatible(session: SessionModel) -> bool:
    return (
        session.source_kind in _COMPATIBLE_SOURCE_KINDS
        and session.agent_kind in _COMPATIBLE_AGENT_KINDS
        and session.ingress_kind in _COMPATIBLE_INGRESS_KINDS
    )


class OpenClawCorrelationCoordinator:
    """Register identity attestations and bind them to persisted OTel facts."""

    def __init__(self, clock: Callable[[], datetime] | None = None) -> None:
        self._clock = clock or _default_clock

    # ── Public API ───────────────────────────────────────────────────────

    def register(
        self,
        db: DbSession,
        registration: OpenClawCorrelationRegistration,
    ) -> OpenClawCorrelationResult:
        if not isinstance(registration, OpenClawCorrelationRegistration):
            raise OpenClawCorrelationError(ERROR_CONTRACT, "wrong carrier type")
        if not _is_nonblank_string(registration.session_id) or not _is_nonblank_string(
            registration.tool_call_id
        ):
            raise OpenClawCorrelationError(
                ERROR_CONTRACT,
                "session_id and tool_call_id must be nonblank strings",
            )

        session_id = registration.session_id
        tool_call_id = registration.tool_call_id
        now = self._clock()
        self._expire_due_pendings(db, now)

        existing_session = db.get(SessionModel, session_id)
        if existing_session is not None and not _session_identity_is_compatible(
            existing_session
        ):
            # Fail fast before any ledger row exists: zero partial writes.
            raise OpenClawCorrelationError(
                ERROR_IDENTITY_CONFLICT,
                f"session {session_id!r} already exists with an incompatible"
                f" identity (source_kind={existing_session.source_kind!r},"
                f" agent_kind={existing_session.agent_kind!r},"
                f" ingress_kind={existing_session.ingress_kind!r})",
            )

        record = (
            db.query(OpenClawActionCorrelationRecord)
            .filter(OpenClawActionCorrelationRecord.tool_call_id == tool_call_id)
            .one_or_none()
        )
        if record is not None:
            if record.session_id != session_id:
                raise OpenClawCorrelationError(
                    ERROR_SESSION_CONFLICT,
                    f"tool_call_id {tool_call_id!r} is already registered for"
                    f" another session",
                )
            if record.state in (STATE_EXPIRED, STATE_FAILED):
                raise OpenClawCorrelationError(
                    ERROR_TERMINAL,
                    f"correlation record is {record.state}"
                    f" ({record.failure_code})",
                )
        else:
            record = OpenClawActionCorrelationRecord(
                session_id=session_id,
                tool_call_id=tool_call_id,
                state=STATE_PENDING,
                registered_at=now,
                expires_at=now + timedelta(seconds=CORRELATION_TTL_SECONDS),
            )
            db.add(record)
            db.flush()

        changed: frozenset[str] = frozenset()
        if record.state == STATE_PENDING:
            bound, newly_attributed = self._bind_pending_record(db, record, now)
            if bound and newly_attributed:
                changed = frozenset({session_id})
        return OpenClawCorrelationResult(
            session_id=session_id,
            tool_call_id=tool_call_id,
            state="bound" if record.state == STATE_BOUND else "pending",
            changed_session_ids=changed,
        )

    def reconcile_persisted_spans(
        self,
        db: DbSession,
        spans: tuple[DecodedSpan, ...],
    ) -> OpenClawCorrelationReconcileResult:
        now = self._clock()
        self._expire_due_pendings(db, now)

        changed: set[str] = set()
        error_codes: list[str] = []

        openclaw_trace_ids = sorted(
            {
                span.trace_id
                for span in spans
                if isinstance(span, DecodedSpan)
                and span.name.startswith(OPENCLAW_PREFIX)
                and span.trace_id
            }
        )
        for trace_id in openclaw_trace_ids:
            changed.update(self._attach_late_spans_on_bound_trace(db, trace_id))

        candidate_call_ids = sorted(
            {
                call_id
                for span in spans
                if isinstance(span, DecodedSpan)
                and span.name == TOOL_SPAN_NAME
                and _is_nonblank_string(
                    (span.attributes or {}).get(TOOL_CALL_ATTRIBUTE)
                )
                for call_id in (
                    (span.attributes or {})[TOOL_CALL_ATTRIBUTE],
                )
            }
        )
        for call_id in candidate_call_ids:
            record = (
                db.query(OpenClawActionCorrelationRecord)
                .filter(OpenClawActionCorrelationRecord.tool_call_id == call_id)
                .one_or_none()
            )
            if record is None:
                continue
            if record.state == STATE_PENDING:
                bound, newly_attributed = self._bind_pending_record(
                    db, record, now, error_codes
                )
                if bound and newly_attributed:
                    changed.add(cast(str, record.session_id))
            elif record.state in (STATE_EXPIRED, STATE_FAILED) and (
                record.failure_code
            ):
                # Keep a known terminal failure visible on every pass that
                # still sees its tool call id in real evidence.
                error_codes.append(cast(str, record.failure_code))

        return OpenClawCorrelationReconcileResult(
            changed_session_ids=frozenset(changed),
            error_codes=tuple(error_codes),
        )

    # ── Internals ────────────────────────────────────────────────────────

    def _expire_due_pendings(self, db: DbSession, now: datetime) -> None:
        due = (
            db.query(OpenClawActionCorrelationRecord)
            .filter(
                OpenClawActionCorrelationRecord.state == STATE_PENDING,
                OpenClawActionCorrelationRecord.expires_at <= now,
            )
            .all()
        )
        for record in due:
            # Column-mapped attributes are plain values at runtime; setattr is
            # the instrumented write path, identical to attribute assignment.
            setattr(record, "state", STATE_EXPIRED)
            setattr(record, "failure_code", ERROR_EXPIRED)
        if due:
            db.flush()

    def _fail(
        self,
        record: OpenClawActionCorrelationRecord,
        code: str,
        error_codes: list[str],
    ) -> None:
        setattr(record, "state", STATE_FAILED)
        setattr(record, "failure_code", code)
        error_codes.append(code)

    def _bind_pending_record(
        self,
        db: DbSession,
        record: OpenClawActionCorrelationRecord,
        now: datetime,
        error_codes: list[str] | None = None,
    ) -> tuple[bool, bool]:
        """Try to bind one pending record against persisted evidence.

        Returns ``(bound, newly_attributed)``. Reconciliation conflicts are
        written as visible terminal failures and reported through
        ``error_codes`` when provided — the raw OTel evidence stays exactly
        as it is.
        """
        codes = error_codes if error_codes is not None else []

        matches = [
            span
            for span in db.query(OtelSpan)
            .filter(OtelSpan.span_name == TOOL_SPAN_NAME)
            .all()
            if _tool_call_id_of(span) == record.tool_call_id
        ]
        if len(matches) > 1:
            self._fail(record, ERROR_MULTIPLE_TOOL_SPANS, codes)
            db.flush()
            return False, False
        if not matches:
            return False, False
        tool_span = matches[0]

        span_claim = (
            db.query(OpenClawActionCorrelationRecord)
            .filter(
                OpenClawActionCorrelationRecord.trace_id == tool_span.trace_id,
                OpenClawActionCorrelationRecord.tool_span_id == tool_span.span_id,
                OpenClawActionCorrelationRecord.state == STATE_BOUND,
                OpenClawActionCorrelationRecord.id != record.id,
            )
            .one_or_none()
        )
        if span_claim is not None:
            self._fail(record, ERROR_TOOL_SPAN_CONFLICT, codes)
            db.flush()
            return False, False

        trace_spans = (
            db.query(OtelSpan)
            .filter(
                OtelSpan.trace_id == tool_span.trace_id,
                OtelSpan.span_name.like(f"{OPENCLAW_PREFIX}%"),
            )
            .all()
        )
        foreign_span = next(
            (
                span
                for span in trace_spans
                if span.session_id is not None
                and span.session_id != record.session_id
            ),
            None,
        )
        trace_claim = (
            db.query(OpenClawActionCorrelationRecord)
            .filter(
                OpenClawActionCorrelationRecord.trace_id == tool_span.trace_id,
                OpenClawActionCorrelationRecord.state == STATE_BOUND,
                OpenClawActionCorrelationRecord.session_id != record.session_id,
                OpenClawActionCorrelationRecord.id != record.id,
            )
            .one_or_none()
        )
        if foreign_span is not None or trace_claim is not None:
            self._fail(record, ERROR_TRACE_OWNERSHIP, codes)
            db.flush()
            return False, False

        session = db.get(SessionModel, record.session_id)
        if session is not None and not _session_identity_is_compatible(session):
            self._fail(record, ERROR_IDENTITY_CONFLICT, codes)
            db.flush()
            return False, False

        if session is None:
            # Created exactly here: a bound record is the only proof that this
            # session id names a real OpenClaw OTel session.
            session = SessionModel(
                id=record.session_id,
                source_kind="otel_raw",
                agent_kind="openclaw",
                ingress_kind="otel",
                status="running",
            )
            db.add(session)
        else:
            setattr(session, "agent_kind", "openclaw")
            setattr(session, "ingress_kind", "otel")

        newly_attributed = 0
        for span in trace_spans:
            if span.session_id is None:
                span.session_id = record.session_id
                newly_attributed += 1

        setattr(record, "state", STATE_BOUND)
        record.trace_id = tool_span.trace_id
        record.tool_span_id = tool_span.span_id
        setattr(record, "bound_at", now)
        db.flush()
        # Tool evidence recorded while the call was pending becomes analysis
        # input only now, so the binding itself is a change for the session.
        return True, newly_attributed > 0 or has_tool_evidence(record.tool_evidence_json)

    def _attach_late_spans_on_bound_trace(
        self,
        db: DbSession,
        trace_id: str,
    ) -> set[str]:
        """Attach newly persisted ``openclaw.*`` spans of an already bound
        trace to that record's session; other sessions may never join."""
        changed: set[str] = set()
        records = (
            db.query(OpenClawActionCorrelationRecord)
            .filter(
                OpenClawActionCorrelationRecord.trace_id == trace_id,
                OpenClawActionCorrelationRecord.state == STATE_BOUND,
            )
            .all()
        )
        for record in records:
            unattributed = (
                db.query(OtelSpan)
                .filter(
                    OtelSpan.trace_id == trace_id,
                    OtelSpan.span_name.like(f"{OPENCLAW_PREFIX}%"),
                    OtelSpan.session_id.is_(None),
                )
                .all()
            )
            for span in unattributed:
                span.session_id = record.session_id
            if unattributed:
                db.flush()
                changed.add(cast(str, record.session_id))
        return changed


__all__ = [
    "CORRELATION_IN_FLIGHT_MAX_SECONDS",
    "CORRELATION_TTL_SECONDS",
    "OpenClawCorrelationCoordinator",
    "OpenClawCorrelationError",
    "OpenClawCorrelationRegistration",
    "OpenClawCorrelationResult",
    "OpenClawCorrelationReconcileResult",
]
