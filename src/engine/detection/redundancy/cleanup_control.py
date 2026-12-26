"""Persistent, per-target arbitration for cleanup actions.

This module deliberately owns no database session and performs no process actions.
It only records and atomically arbitrates cleanup ownership.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, not_, select, true, update
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session, aliased

from src.engine.platform.storage.models import (
    AgentSdkActiveTurnRecord,
    CleanupRequestRecord,
    CleanupTargetRecord,
    RedundancyFindingRecord,
    SupervisedExecutionRecord,
)
from src.engine.platform.storage.models import (
    Session as SessionRecord,
)

REQUEST_TTL = timedelta(seconds=60)
CLAIM_LEASE = timedelta(seconds=15)
CLAIM_RENEWAL = timedelta(seconds=5)
TERMINAL_TARGET_STATES = frozenset({"completed", "expired", "failed"})


class CleanupControlConflict(ValueError):
    """A preview or completion identifier is already bound to different work."""


@dataclass(frozen=True)
class CleanupTargetSpec:
    finding_id: str
    target_kind: str
    action_identity: str
    source_tool_use_id: str | None = None
    supervised_execution_id: str | None = None
    host_turn_id: str | None = None
    observed_lifecycle: str | None = None

    def __post_init__(self) -> None:
        if not _nonblank(self.finding_id):
            raise ValueError("finding_id must be nonblank")
        if self.target_kind not in {"tool_execution", "generation"}:
            raise ValueError("target_kind must be tool_execution or generation")
        if not _valid_action_identity(self.action_identity):
            raise ValueError("action_identity must be exactly 64 characters")
        for field_name in ("source_tool_use_id", "supervised_execution_id", "host_turn_id"):
            value = getattr(self, field_name)
            if value is not None and not _nonblank(value):
                raise ValueError(f"{field_name} must be nonblank when supplied")
        if self.observed_lifecycle is not None and not _nonblank(self.observed_lifecycle):
            raise ValueError("observed_lifecycle must be nonblank when supplied")
        bindings = (
            self.source_tool_use_id,
            self.supervised_execution_id,
            self.host_turn_id,
        )
        if sum(value is not None for value in bindings) != 1:
            raise ValueError("cleanup target must have exactly one mechanism binding")
        if self.target_kind == "tool_execution" and self.host_turn_id is not None:
            raise ValueError("tool_execution target cannot use host_turn_id")
        if self.target_kind == "generation" and (
            self.source_tool_use_id is not None or self.supervised_execution_id is not None
        ):
            raise ValueError("generation target must use host_turn_id only")


@dataclass(frozen=True)
class CleanupTargetSnapshot:
    target_id: str
    finding_id: str
    target_kind: str
    action_identity: str
    source_tool_use_id: str | None
    supervised_execution_id: str | None
    host_turn_id: str | None
    observed_lifecycle: str | None
    state: str
    claimed_by: str | None
    claim_token: str | None
    lease_until: datetime | None
    completion_id: str | None
    outcome: str | None
    failure_reason: str | None


@dataclass(frozen=True)
class CleanupRequestSnapshot:
    request_id: str
    session_id: str
    preview_id: str
    state: str
    expires_at: datetime
    created_at: datetime
    settled_at: datetime | None
    targets: tuple[CleanupTargetSnapshot, ...]


@dataclass(frozen=True)
class CleanupClaim:
    target_id: str
    claim_token: str
    lease_until: datetime


@dataclass(frozen=True)
class CleanupCompletion:
    target_id: str
    state: str
    completion_id: str
    outcome: str
    failure_reason: str | None


class CleanupControlService:
    """Arbitrate cleanup targets using conditional updates in an injected ORM session."""

    def __init__(self, session: Session):
        self._session = session

    def create_request(
        self,
        session_id: str,
        preview_id: str,
        targets: list[CleanupTargetSpec] | tuple[CleanupTargetSpec, ...],
        now: datetime,
        request_id: str | None = None,
    ) -> CleanupRequestSnapshot:
        _require_nonblank("session_id", session_id)
        _require_nonblank("preview_id", preview_id)
        self._require_clean_create_session()
        now = _utc_now(now)
        specs = tuple(targets)

        existing = self._request_for_preview(preview_id)
        if existing is not None:
            return self._existing_preview_or_conflict(existing, session_id, specs)
        _validate_target_specs(specs)
        self._validate_persistent_targets(session_id, specs, now)
        try:
            self._lock_cleanup_session(session_id)
        except OperationalError as error:
            raise CleanupControlConflict("could not securely reserve cleanup creation") from error
        existing = self._request_for_preview(preview_id)
        if existing is not None:
            return self._existing_preview_or_conflict(existing, session_id, specs)
        if self._has_existing_target_binding(session_id, specs):
            raise CleanupControlConflict(
                "cleanup target binding is already managed by another preview"
            )

        try:
            with self._session.begin_nested():
                record = CleanupRequestRecord(
                    request_id=request_id or uuid.uuid4().hex,
                    session_id=session_id,
                    preview_id=preview_id,
                    state="requested",
                    expires_at=now + REQUEST_TTL,
                    created_at=now,
                )
                self._session.add(record)
                for spec in specs:
                    self._session.add(
                        CleanupTargetRecord(
                            target_id=uuid.uuid4().hex,
                            request_id=record.request_id,
                            finding_id=spec.finding_id,
                            target_kind=spec.target_kind,
                            source_tool_use_id=spec.source_tool_use_id,
                            action_identity=spec.action_identity,
                            supervised_execution_id=spec.supervised_execution_id,
                            host_turn_id=spec.host_turn_id,
                            observed_lifecycle=spec.observed_lifecycle,
                            state="pending",
                        )
                    )
                self._session.flush()
        except IntegrityError as error:
            existing = self._request_for_preview(preview_id)
            if existing is not None and existing.session_id == session_id and _spec_fields(
                specs
            ) == _stored_spec_fields(self._targets_for(existing.request_id)):
                return self._snapshot(existing)
            raise CleanupControlConflict(
                "preview_id is already bound to different cleanup targets"
            ) from error
        except OperationalError as error:
            raise CleanupControlConflict("could not securely create cleanup request") from error
        return self._snapshot(record)

    def activate_request(
        self, session_id: str, request_id: str, now: datetime
    ) -> CleanupRequestSnapshot | None:
        if not _nonblank(session_id) or not _nonblank(request_id):
            return None
        now = _utc_now(now)
        self.expire(now)
        result = self._session.execute(
            update(CleanupRequestRecord)
            .where(
                CleanupRequestRecord.request_id == request_id,
                CleanupRequestRecord.session_id == session_id,
                CleanupRequestRecord.state == "requested",
                CleanupRequestRecord.expires_at > now,
            )
            .values(state="active")
        )
        if result.rowcount != 1:
            return None
        self._session.flush()
        record = self._session.get(CleanupRequestRecord, request_id)
        return self._snapshot(record)

    def claim_b1(
        self, session_id: str, source_tool_use_id: str, action_identity: str, now: datetime
    ) -> CleanupClaim | None:
        return self._claim(
            "B1",
            session_id,
            action_identity,
            now,
            target_kind="tool_execution",
            source_tool_use_id=source_tool_use_id,
        )

    def claim_b2(
        self,
        session_id: str,
        supervised_execution_id: str,
        action_identity: str,
        now: datetime,
    ) -> CleanupClaim | None:
        return self._claim(
            "B2",
            session_id,
            action_identity,
            now,
            target_kind="tool_execution",
            supervised_execution_id=supervised_execution_id,
        )

    def renew_claim(
        self, session_id: str, target_id: str, claim_token: str, now: datetime
    ) -> CleanupClaim | None:
        if not all(_nonblank(value) for value in (session_id, target_id, claim_token)):
            return None
        now = _utc_now(now)
        lease_until = now + CLAIM_LEASE
        result = self._session.execute(
            update(CleanupTargetRecord)
            .where(
                CleanupTargetRecord.target_id == target_id,
                CleanupTargetRecord.state == "claimed",
                CleanupTargetRecord.claim_token == claim_token,
                CleanupTargetRecord.lease_until > now,
                CleanupTargetRecord.request_id.in_(
                    select(CleanupRequestRecord.request_id).where(
                        CleanupRequestRecord.session_id == session_id,
                        CleanupRequestRecord.state == "active",
                        CleanupRequestRecord.expires_at > now,
                    )
                ),
            )
            .values(lease_until=lease_until)
        )
        if result.rowcount != 1:
            return None
        self._session.flush()
        return CleanupClaim(target_id=target_id, claim_token=claim_token, lease_until=lease_until)

    def complete_claim(
        self,
        session_id: str,
        target_id: str,
        claim_token: str,
        completion_id: str,
        outcome: str,
        now: datetime,
        failure_reason: str | None = None,
    ) -> CleanupCompletion | None:
        _require_nonblank("completion_id", completion_id)
        _require_nonblank("outcome", outcome)
        if not all(_nonblank(value) for value in (session_id, target_id, claim_token)):
            return None
        now = _utc_now(now)
        reason = _optional_nonblank(failure_reason)
        existing = self._target_for_completion(completion_id)
        if existing is not None:
            if _completion_matches(
                existing, target_id, session_id, claim_token, completion_id, outcome, reason, self
            ):
                return _completion(existing)
            if existing.target_id != target_id:
                raise CleanupControlConflict(
                    "completion_id is already bound to another cleanup target"
                )
            return None

        state = "failed" if reason is not None else "completed"
        try:
            with self._session.begin_nested():
                result = self._session.execute(
                    update(CleanupTargetRecord)
                    .where(
                        CleanupTargetRecord.target_id == target_id,
                        CleanupTargetRecord.state == "claimed",
                        CleanupTargetRecord.claim_token == claim_token,
                        CleanupTargetRecord.lease_until > now,
                        CleanupTargetRecord.request_id.in_(
                            select(CleanupRequestRecord.request_id).where(
                                CleanupRequestRecord.session_id == session_id,
                                CleanupRequestRecord.state == "active",
                            )
                        ),
                    )
                    .values(
                        state=state,
                        completion_id=completion_id,
                        outcome=outcome,
                        failure_reason=reason,
                        lease_until=None,
                    )
                )
                if result.rowcount == 1:
                    self._session.flush()
        except IntegrityError as error:
            existing = self._target_for_completion(completion_id)
            if _completion_matches(
                existing, target_id, session_id, claim_token, completion_id, outcome, reason, self
            ):
                return _completion(existing)
            if existing is not None and existing.target_id != target_id:
                raise CleanupControlConflict(
                    "completion_id is already bound to another cleanup target"
                ) from error
            return None
        if result.rowcount != 1:
            existing = self._target_for_completion(completion_id)
            if _completion_matches(
                existing, target_id, session_id, claim_token, completion_id, outcome, reason, self
            ):
                return _completion(existing)
            if existing is not None and existing.target_id != target_id:
                raise CleanupControlConflict(
                    "completion_id is already bound to another cleanup target"
                )
            return None
        record = self._target_for_id(target_id)
        self._settle_ready(now)
        return _completion(record)

    def expire(self, now: datetime) -> None:
        """Apply deterministic TTL/lease expiry and settle only fully terminal requests."""
        now = _utc_now(now)
        self._session.execute(
            update(AgentSdkActiveTurnRecord)
            .execution_options(synchronize_session=False)
            .where(
                AgentSdkActiveTurnRecord.state == "active",
                AgentSdkActiveTurnRecord.lease_until <= now,
            )
            .values(state="expired", closed_at=now)
        )
        expired_requests = select(CleanupRequestRecord.request_id).where(
            CleanupRequestRecord.state.in_(("requested", "active")),
            CleanupRequestRecord.expires_at <= now,
        )
        claim_lease_requests = select(CleanupRequestRecord.request_id).where(
            CleanupRequestRecord.state.in_(("requested", "active"))
        )
        self._session.execute(
            update(CleanupTargetRecord)
            .execution_options(synchronize_session=False)
            .where(
                CleanupTargetRecord.request_id.in_(expired_requests),
                CleanupTargetRecord.state == "pending",
            )
            .values(
                state="expired",
                outcome="cleanup_request_expired_not_cancelled",
                failure_reason="cleanup request TTL expired before cancellation completed",
            )
        )
        self._session.execute(
            update(CleanupTargetRecord)
            .execution_options(synchronize_session=False)
            .where(
                CleanupTargetRecord.request_id.in_(claim_lease_requests),
                CleanupTargetRecord.state == "claimed",
                CleanupTargetRecord.lease_until <= now,
            )
            .values(
                state="expired",
                claim_token=None,
                lease_until=None,
                outcome="cleanup_request_expired_not_cancelled",
                failure_reason="cleanup claim lease expired before cancellation completed",
            )
        )
        self._session.flush()
        self._settle_ready(now)

    def get_request(
        self, session_id: str, request_id: str, now: datetime
    ) -> CleanupRequestSnapshot | None:
        if not _nonblank(session_id) or not _nonblank(request_id):
            return None
        self.expire(now)
        record = self._session.scalar(
            select(CleanupRequestRecord).where(
                CleanupRequestRecord.request_id == request_id,
                CleanupRequestRecord.session_id == session_id,
            )
        )
        return None if record is None else self._snapshot(record)

    def _existing_preview_or_conflict(
        self,
        existing: CleanupRequestRecord,
        session_id: str,
        specs: tuple[CleanupTargetSpec, ...],
    ) -> CleanupRequestSnapshot:
        if existing.session_id == session_id and _spec_fields(specs) == _stored_spec_fields(
            self._targets_for(existing.request_id)
        ):
            return self._snapshot(existing)
        raise CleanupControlConflict("preview_id is already bound to different cleanup targets")

    def _require_clean_create_session(self) -> None:
        """Avoid flushing caller-owned pending work before taking the DB lock."""
        if self._session.new or self._session.dirty or self._session.deleted:
            raise CleanupControlConflict(
                "cleanup creation requires a clean database session"
            )

    def _lock_cleanup_session(self, session_id: str) -> None:
        """Serialize normal creates per session with a no-op persisted row update.

        The nested transaction contains a lock ``OperationalError`` so an injected caller
        session remains usable without a rollback.  SQLite needs an explicit physical outer
        transaction before a savepoint: otherwise releasing its first savepoint commits the
        no-op UPDATE and releases its writer lock.  PostgreSQL already creates the outer
        transaction for the savepoint.  In both cases a successful UPDATE keeps the lock until
        the caller's outer transaction commits.  The following binding query therefore observes
        a prior service create before a second preview can insert.  Claim-time cardinality
        checks remain the fail-closed guard for rows written outside this service.
        """
        connection = self._session.connection()
        if (
            connection.dialect.name == "sqlite"
            and not connection.connection.driver_connection.in_transaction
        ):
            connection.exec_driver_sql("BEGIN")
        with self._session.begin_nested():
            result = self._session.execute(
                update(SessionRecord)
                .where(SessionRecord.id == session_id)
                .values(analysis_input_revision=SessionRecord.analysis_input_revision)
            )
            if result.rowcount != 1:
                raise ValueError("cleanup request session must be persisted")

    def _has_existing_target_binding(
        self, session_id: str, specs: tuple[CleanupTargetSpec, ...]
    ) -> bool:
        for spec in specs:
            claimant = _claimant_for_spec(spec)
            if self._session.scalar(
                select(CleanupTargetRecord.target_id)
                .join(
                    CleanupRequestRecord,
                    CleanupTargetRecord.request_id == CleanupRequestRecord.request_id,
                )
                .where(
                    CleanupRequestRecord.session_id == session_id,
                    *_binding_conflict_clauses(
                        CleanupTargetRecord,
                        claimant,
                        spec.action_identity,
                        source_tool_use_id=spec.source_tool_use_id,
                        supervised_execution_id=spec.supervised_execution_id,
                        host_turn_id=spec.host_turn_id,
                    ),
                )
                .limit(1)
                .with_for_update()
            ) is not None:
                return True
        return False

    def _validate_persistent_targets(
        self,
        session_id: str,
        specs: tuple[CleanupTargetSpec, ...],
        now: datetime,
    ) -> None:
        # B2 supervised-cancel specs are evidenced by a *running* supervised
        # execution (validated below), not by a persisted redundancy finding:
        # the eval watcher observes the running repeat in the DB directly (the
        # real-time signal OTel cannot deliver inside the blocking-call window),
        # so its finding_id is a synthetic label with no RedundancyFindingRecord.
        # Only non-B2 specs must reference a real finding in this session.
        finding_specs = [spec for spec in specs if spec.supervised_execution_id is None]
        findings = {
            finding.id: finding
            for finding in self._session.scalars(
                select(RedundancyFindingRecord).where(
                    RedundancyFindingRecord.id.in_([spec.finding_id for spec in finding_specs])
                )
            )
        }
        if any(
            (finding := findings.get(spec.finding_id)) is None or finding.session_id != session_id
            for spec in finding_specs
        ):
            raise ValueError("each cleanup finding must belong to the request session")
        b2_specs = [spec for spec in specs if spec.supervised_execution_id is not None]
        executions = {
            execution.execution_id: execution
            for execution in self._session.scalars(
                select(SupervisedExecutionRecord).where(
                    SupervisedExecutionRecord.execution_id.in_(
                        [spec.supervised_execution_id for spec in b2_specs]
                    )
                )
            )
        }
        if any(
            (execution := executions.get(spec.supervised_execution_id)) is None
            or execution.session_id != session_id
            or execution.action_identity != spec.action_identity
            or execution.state != "running"
            for spec in b2_specs
        ):
            raise ValueError("B2 target requires a matching supervised execution")
        d2_specs = [spec for spec in specs if spec.host_turn_id is not None]
        active_turns = {
            turn.host_turn_id: turn
            for turn in self._session.scalars(
                select(AgentSdkActiveTurnRecord).where(
                    AgentSdkActiveTurnRecord.session_id == session_id,
                    AgentSdkActiveTurnRecord.host_turn_id.in_(
                        [spec.host_turn_id for spec in d2_specs]
                    ),
                )
            )
        }
        if any(
            (turn := active_turns.get(spec.host_turn_id)) is None
            or turn.action_identity != spec.action_identity
            or turn.state != "active"
            or _aware(turn.lease_until) <= now
            for spec in d2_specs
        ):
            raise ValueError("D2 target requires a matching active Agent SDK turn")

    def _claim(
        self,
        claimant: str,
        session_id: str,
        action_identity: str,
        now: datetime,
        *,
        target_kind: str,
        source_tool_use_id: str | None = None,
        supervised_execution_id: str | None = None,
        host_turn_id: str | None = None,
    ) -> CleanupClaim | None:
        selector = source_tool_use_id or supervised_execution_id or host_turn_id
        if not _nonblank(session_id) or not _nonblank(selector) or not _valid_action_identity(
            action_identity
        ):
            return None
        now = _utc_now(now)
        self.expire(now)
        if target_kind != _target_kind_for_claimant(claimant):
            return None
        supervised_execution_ids = None
        active_host_turn_ids = None
        if claimant == "B2":
            supervised_execution_ids = select(SupervisedExecutionRecord.execution_id).where(
                SupervisedExecutionRecord.execution_id == supervised_execution_id,
                SupervisedExecutionRecord.session_id == session_id,
                SupervisedExecutionRecord.action_identity == action_identity,
                SupervisedExecutionRecord.state == "running",
            )
        if claimant == "D2":
            active_host_turn_ids = select(AgentSdkActiveTurnRecord.host_turn_id).where(
                AgentSdkActiveTurnRecord.session_id == session_id,
                AgentSdkActiveTurnRecord.host_turn_id == host_turn_id,
                AgentSdkActiveTurnRecord.action_identity == action_identity,
                AgentSdkActiveTurnRecord.state == "active",
                AgentSdkActiveTurnRecord.lease_until > now,
            )
        try:
            binding_clauses = _binding_clauses(
                CleanupTargetRecord,
                claimant,
                action_identity,
                source_tool_use_id=source_tool_use_id,
                supervised_execution_id=supervised_execution_id,
                host_turn_id=host_turn_id,
            )
        except ValueError:
            return None
        eligibility_clauses = ()
        if claimant == "B2":
            eligibility_clauses = (
                CleanupTargetRecord.supervised_execution_id.in_(supervised_execution_ids),
            )
        if claimant == "D2":
            eligibility_clauses = (
                CleanupTargetRecord.host_turn_id.in_(active_host_turn_ids),
            )
        duplicate_target = aliased(CleanupTargetRecord)
        duplicate_request = aliased(CleanupRequestRecord)
        binding_count = (
            select(func.count(duplicate_target.target_id))
            .join(
                duplicate_request,
                duplicate_target.request_id == duplicate_request.request_id,
            )
            .where(
                duplicate_request.session_id == session_id,
                *_binding_conflict_clauses(
                    duplicate_target,
                    claimant,
                    action_identity,
                    source_tool_use_id=source_tool_use_id,
                    supervised_execution_id=supervised_execution_id,
                    host_turn_id=host_turn_id,
                ),
            )
            .scalar_subquery()
        )
        if claimant == "B2":
            # B2 eligibility is the running supervised execution itself (bound
            # above via supervised_execution_ids / eligibility_clauses).  Its
            # finding_id is a synthetic label with no RedundancyFindingRecord --
            # the running supervised record is the evidence -- so the claim is not
            # gated on finding ownership, mirroring the create-time relaxation in
            # _validate_persistent_targets.
            finding_belongs_to_session = true()
        else:
            finding_belongs_to_session = CleanupTargetRecord.finding_id.in_(
                select(RedundancyFindingRecord.id).where(
                    RedundancyFindingRecord.session_id == session_id
                )
            )
        candidates = list(
            self._session.scalars(
                select(CleanupTargetRecord.target_id)
                .join(
                    CleanupRequestRecord,
                    CleanupTargetRecord.request_id == CleanupRequestRecord.request_id,
                )
                .where(
                    CleanupRequestRecord.session_id == session_id,
                    CleanupRequestRecord.state == "active",
                    CleanupRequestRecord.expires_at > now,
                    CleanupTargetRecord.state.in_(("pending", "claimed")),
                    (CleanupTargetRecord.state == "pending")
                    | (CleanupTargetRecord.lease_until <= now),
                    binding_count == 1,
                    finding_belongs_to_session,
                    *binding_clauses,
                    *eligibility_clauses,
                )
            )
        )
        if len(candidates) != 1:
            return None
        target_id = candidates[0]
        token = uuid.uuid4().hex
        lease_until = now + CLAIM_LEASE
        result = self._session.execute(
            update(CleanupTargetRecord)
            .where(
                CleanupTargetRecord.target_id == target_id,
                CleanupTargetRecord.state.in_(("pending", "claimed")),
                (CleanupTargetRecord.state == "pending")
                | (CleanupTargetRecord.lease_until <= now),
                CleanupTargetRecord.request_id.in_(
                    select(CleanupRequestRecord.request_id).where(
                        CleanupRequestRecord.session_id == session_id,
                        CleanupRequestRecord.state == "active",
                        CleanupRequestRecord.expires_at > now,
                    )
                ),
                binding_count == 1,
                finding_belongs_to_session,
                *binding_clauses,
                *eligibility_clauses,
            )
            .values(
                state="claimed",
                claimed_by=claimant,
                claim_token=token,
                lease_until=lease_until,
            )
        )
        if result.rowcount != 1:
            return None
        self._session.flush()
        return CleanupClaim(target_id=target_id, claim_token=token, lease_until=lease_until)

    def _settle_ready(self, now: datetime) -> None:
        for record in self._session.scalars(
            select(CleanupRequestRecord).where(CleanupRequestRecord.state != "settled")
        ):
            has_open_target = self._session.scalar(
                select(CleanupTargetRecord.target_id)
                .where(
                    CleanupTargetRecord.request_id == record.request_id,
                    not_(CleanupTargetRecord.state.in_(TERMINAL_TARGET_STATES)),
                )
                .limit(1)
            )
            if has_open_target is None:
                record.state = "settled"
                record.settled_at = now
        self._session.flush()

    def _targets_for(self, request_id: str) -> list[CleanupTargetRecord]:
        return list(
            self._session.scalars(
                select(CleanupTargetRecord)
                .where(CleanupTargetRecord.request_id == request_id)
                .order_by(CleanupTargetRecord.target_id)
                .execution_options(populate_existing=True)
            )
        )

    def _request_for_preview(self, preview_id: str) -> CleanupRequestRecord | None:
        return self._session.scalar(
            select(CleanupRequestRecord)
            .where(CleanupRequestRecord.preview_id == preview_id)
            .execution_options(populate_existing=True)
        )

    def _target_for_completion(self, completion_id: str) -> CleanupTargetRecord | None:
        return self._session.scalar(
            select(CleanupTargetRecord)
            .where(CleanupTargetRecord.completion_id == completion_id)
            .execution_options(populate_existing=True)
        )

    def _target_for_id(self, target_id: str) -> CleanupTargetRecord | None:
        return self._session.scalar(
            select(CleanupTargetRecord)
            .where(CleanupTargetRecord.target_id == target_id)
            .execution_options(populate_existing=True)
        )

    def _snapshot(self, record: CleanupRequestRecord) -> CleanupRequestSnapshot:
        return CleanupRequestSnapshot(
            request_id=record.request_id,
            session_id=record.session_id,
            preview_id=record.preview_id,
            state=record.state,
            expires_at=_aware(record.expires_at),
            created_at=_aware(record.created_at),
            settled_at=_aware(record.settled_at),
            targets=tuple(
                _target_snapshot(target) for target in self._targets_for(record.request_id)
            ),
        )

    def _target_belongs_to(self, target: CleanupTargetRecord, session_id: str) -> bool:
        return self._session.scalar(
            select(CleanupRequestRecord.request_id).where(
                CleanupRequestRecord.request_id == target.request_id,
                CleanupRequestRecord.session_id == session_id,
            )
        ) is not None


def _target_snapshot(record: CleanupTargetRecord) -> CleanupTargetSnapshot:
    return CleanupTargetSnapshot(
        target_id=record.target_id,
        finding_id=record.finding_id,
        target_kind=record.target_kind,
        action_identity=record.action_identity,
        source_tool_use_id=record.source_tool_use_id,
        supervised_execution_id=record.supervised_execution_id,
        host_turn_id=record.host_turn_id,
        observed_lifecycle=record.observed_lifecycle,
        state=record.state,
        claimed_by=record.claimed_by,
        claim_token=record.claim_token,
        lease_until=_aware(record.lease_until),
        completion_id=record.completion_id,
        outcome=record.outcome,
        failure_reason=record.failure_reason,
    )


def _completion(record: CleanupTargetRecord) -> CleanupCompletion:
    return CleanupCompletion(
        target_id=record.target_id,
        state=record.state,
        completion_id=record.completion_id,
        outcome=record.outcome,
        failure_reason=record.failure_reason,
    )


def _completion_matches(
    record: CleanupTargetRecord | None,
    target_id: str,
    session_id: str,
    claim_token: str,
    completion_id: str,
    outcome: str,
    failure_reason: str | None,
    service: CleanupControlService,
) -> bool:
    return (
        record is not None
        and record.target_id == target_id
        and service._target_belongs_to(record, session_id)
        and record.state in TERMINAL_TARGET_STATES
        and record.claim_token == claim_token
        and record.completion_id == completion_id
        and record.outcome == outcome
        and record.failure_reason == failure_reason
    )


def _target_kind_for_claimant(claimant: str) -> str:
    if claimant in {"B1", "B2"}:
        return "tool_execution"
    if claimant == "D2":
        return "generation"
    raise ValueError(f"unknown cleanup claimant: {claimant}")


def _claimant_for_spec(spec: CleanupTargetSpec) -> str:
    if spec.source_tool_use_id is not None:
        return "B1"
    if spec.supervised_execution_id is not None:
        return "B2"
    if spec.host_turn_id is not None:
        return "D2"
    raise ValueError("cleanup target has no mechanism binding")


def _binding_clauses(
    target,
    claimant: str,
    action_identity: str,
    *,
    source_tool_use_id: str | None = None,
    supervised_execution_id: str | None = None,
    host_turn_id: str | None = None,
) -> tuple[object, ...]:
    if claimant == "B1" and _nonblank(source_tool_use_id):
        return (
            target.target_kind == "tool_execution",
            target.action_identity == action_identity,
            target.source_tool_use_id == source_tool_use_id,
            target.supervised_execution_id.is_(None),
            target.host_turn_id.is_(None),
        )
    if claimant == "B2" and _nonblank(supervised_execution_id):
        return (
            target.target_kind == "tool_execution",
            target.action_identity == action_identity,
            target.source_tool_use_id.is_(None),
            target.supervised_execution_id == supervised_execution_id,
            target.host_turn_id.is_(None),
        )
    if claimant == "D2" and _nonblank(host_turn_id):
        return (
            target.target_kind == "generation",
            target.action_identity == action_identity,
            target.source_tool_use_id.is_(None),
            target.supervised_execution_id.is_(None),
            target.host_turn_id == host_turn_id,
        )
    raise ValueError("cleanup binding does not match its claimant")


def _binding_conflict_clauses(
    target,
    claimant: str,
    action_identity: str,
    *,
    source_tool_use_id: str | None = None,
    supervised_execution_id: str | None = None,
    host_turn_id: str | None = None,
) -> tuple[object, ...]:
    """Match every historical row that owns the same external binding.

    This intentionally does not check target kind or the other mechanism fields.  A malformed
    hybrid must block a new cleanup path just like a well-formed historical target does.
    """
    if claimant == "B1" and _nonblank(source_tool_use_id):
        return (
            target.action_identity == action_identity,
            target.source_tool_use_id == source_tool_use_id,
        )
    if claimant == "B2" and _nonblank(supervised_execution_id):
        return (
            target.action_identity == action_identity,
            target.supervised_execution_id == supervised_execution_id,
        )
    if claimant == "D2" and _nonblank(host_turn_id):
        return (
            target.action_identity == action_identity,
            target.host_turn_id == host_turn_id,
        )
    raise ValueError("cleanup binding does not match its claimant")


def _binding_key(spec: CleanupTargetSpec) -> tuple[str, str, str]:
    claimant = _claimant_for_spec(spec)
    selector = (
        spec.source_tool_use_id or spec.supervised_execution_id or spec.host_turn_id
    )
    return claimant, spec.action_identity, selector


def _validate_target_specs(specs: tuple[CleanupTargetSpec, ...]) -> None:
    if not specs:
        raise ValueError("cleanup request must have at least one target")
    if len({spec.finding_id for spec in specs}) != len(specs):
        raise ValueError("finding_id values must be unique within a request")
    if len({_binding_key(spec) for spec in specs}) != len(specs):
        raise ValueError("cleanup target bindings must be unique within a request")


def _spec_fields(specs: tuple[CleanupTargetSpec, ...]) -> frozenset[tuple[object, ...]]:
    return frozenset(
        (
            spec.finding_id,
            spec.target_kind,
            spec.action_identity,
            spec.source_tool_use_id,
            spec.supervised_execution_id,
            spec.host_turn_id,
            spec.observed_lifecycle,
        )
        for spec in specs
    )


def _stored_spec_fields(records: list[CleanupTargetRecord]) -> frozenset[tuple[object, ...]]:
    return frozenset(
        (
            record.finding_id,
            record.target_kind,
            record.action_identity,
            record.source_tool_use_id,
            record.supervised_execution_id,
            record.host_turn_id,
            record.observed_lifecycle,
        )
        for record in records
    )


def _nonblank(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _require_nonblank(name: str, value: object) -> None:
    if not _nonblank(value):
        raise ValueError(f"{name} must be nonblank")


def _optional_nonblank(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("failure_reason must be a string when supplied")
    return value.strip() or None


def _valid_action_identity(value: object) -> bool:
    return _nonblank(value) and len(value) == 64


def _utc_now(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("now must be an aware UTC datetime")
    if value.utcoffset() != timedelta(0):
        raise ValueError("now must be in UTC")
    return value


def _aware(value: datetime | None) -> datetime | None:
    if value is None or value.tzinfo is not None:
        return value
    return value.replace(tzinfo=timezone.utc)
