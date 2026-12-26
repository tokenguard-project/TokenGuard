"""Persist confirmed intervention targets as strict structured rows (§1.3).

The store is the shared core that turns an already-validated
:class:`InterventionPlan` into exactly one ``intervention_targets`` row per
target, keyed by ``(session_id, action_identity)``.  Its fixed order of work:

1. Preflight the whole plan's logical references up front (session, finding,
   finding/target category agreement, behavior node, the node's
   ``entity_keys['action_identity']``); any failure means ZERO writes for the
   whole plan.
2. Compare existing rows for the whole plan's keys: equal content is
   idempotent, any content difference is a coded
   ``INTERVENTION_TARGET_CONTENT_CONFLICT`` — never overwrite, merge or
   keep-first-as-success.
3. Only then insert all missing rows inside ONE ``db.begin_nested()``
   savepoint.  A lost unique race is resolved by rolling back that savepoint,
   re-querying and returning the winner when content-equal; IntegrityError is
   never swallowed.

The store never commits and never rolls back the caller's outer transaction;
it reads and writes only the structured ``intervention_targets`` table — no
legacy ``Intervention`` JSON, no inference, no defaulted fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import cast

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session as DBSession

from src.engine.agent_adapters.contracts import (
    ActionIdentity,
    InterventionPlan,
    InterventionTarget,
)
from src.engine.platform.storage.models import (
    BehaviorNodeRecord,
    InterventionTargetRecord,
    RedundancyFindingRecord,
)
from src.engine.platform.storage.models import (
    Session as SessionRecord,
)

# The exact content tuple compared for idempotency, in fixed order.
# ``record_id`` and ``confirmed_at`` are never compared.
_SEMANTIC_FIELDS = (
    "finding_id",
    "category",
    "source",
    "deny_text",
    "policy_revision",
    "kind",
)


def _compared_fields(
    row: InterventionTargetRecord,
    stored_content: tuple,
    requested_content: tuple,
):
    """The (field, stored, requested) triples the content check compares.

    A row stored before the ``kind`` column existed carries ``kind = NULL``,
    which states nothing about the finding's kind, so such a row is
    compatible with any requested kind; the NULL is never backfilled.  Two
    non-NULL kinds still compare like every other field.
    """
    pairs = list(zip(_SEMANTIC_FIELDS, stored_content, requested_content))
    if row.kind is None:
        return [pair for pair in pairs if pair[0] != "kind"]
    return pairs


class InterventionTargetStoreError(ValueError):
    """An intervention target request, row or reference was invalid."""

    code: str

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        message = code if not detail else f"{code}: {detail}"
        super().__init__(message)


class InterventionTargetSource(StrEnum):
    """Who confirmed the target; mirrors the table's CHECK constraint."""

    CANCEL = "cancel"
    KILL = "kill"
    MANUAL = "manual"


@dataclass(frozen=True)
class StoredInterventionTarget:
    """One persisted target row reconstructed as structured contract data."""

    record_id: str
    target: InterventionTarget
    source: InterventionTargetSource
    policy_revision: str
    confirmed_at: datetime


def _is_blank(value: object) -> bool:
    """Return True when *value* is missing or whitespace-only."""
    return not isinstance(value, str) or not value.strip()


class InterventionTargetStore:
    """Record and query confirmed intervention targets, structured only."""

    def record_confirmed(
        self,
        db: DBSession,
        plan: InterventionPlan,
        *,
        source: InterventionTargetSource,
    ) -> tuple[StoredInterventionTarget, ...]:
        """Persist one row per plan target; idempotent per action identity.

        All of §1.3.1 preflight runs before any add/flush, so a failure
        anywhere leaves zero writes for the whole plan.  The caller owns the
        outer transaction: this method only opens and closes savepoints.
        """
        # 1. The confirmation source is an explicit enum value; a raw string,
        #    the forbidden 'seed' marker or anything else is refused.
        if not isinstance(source, InterventionTargetSource):
            raise InterventionTargetStoreError(
                "INVALID_INTERVENTION_TARGET_SOURCE",
                f"source {source!r} must be an InterventionTargetSource",
            )

        # 2. The plan's session must exist.  Logical reference validation
        #    only: no reliance on DB foreign keys anywhere below.
        if db.get(SessionRecord, plan.session_id) is None:
            raise InterventionTargetStoreError(
                "INTERVENTION_TARGET_SESSION_NOT_FOUND",
                f"session {plan.session_id!r} does not exist",
            )

        # 3-6. Per-target reference validation, all up front, before any
        #      write: finding exists, belongs to this session, agrees with
        #      the target's category, its node exists exactly once and its
        #      entity_keys carry exactly this action identity.  Nothing is
        #      inferred from transport provenance and no identity is ever
        #      guessed.
        for target in plan.targets:
            finding = db.get(RedundancyFindingRecord, target.finding_id)
            if finding is None:
                raise InterventionTargetStoreError(
                    "INTERVENTION_TARGET_FINDING_NOT_FOUND",
                    f"finding {target.finding_id!r} does not exist",
                )
            if finding.session_id != plan.session_id:
                raise InterventionTargetStoreError(
                    "INTERVENTION_TARGET_FINDING_SESSION_MISMATCH",
                    f"finding {target.finding_id!r} belongs to session "
                    f"{finding.session_id!r}, not {plan.session_id!r}",
                )
            if finding.category != target.category:
                raise InterventionTargetStoreError(
                    "INTERVENTION_TARGET_CATEGORY_MISMATCH",
                    f"finding {target.finding_id!r} has category "
                    f"{finding.category!r}, target says {target.category!r}",
                )
            if target.kind is not None and finding.kind != target.kind:
                raise InterventionTargetStoreError(
                    "INTERVENTION_TARGET_KIND_MISMATCH",
                    f"finding {target.finding_id!r} has kind "
                    f"{finding.kind!r}, target says {target.kind!r}",
                )
            nodes = list(
                db.scalars(
                    select(BehaviorNodeRecord).where(
                        BehaviorNodeRecord.session_id == plan.session_id,
                        BehaviorNodeRecord.node_id == finding.node_id,
                    )
                ).all()
            )
            if len(nodes) != 1:
                raise InterventionTargetStoreError(
                    "INTERVENTION_TARGET_NODE_NOT_FOUND",
                    f"expected exactly one behavior node "
                    f"({plan.session_id!r}, {finding.node_id!r}), "
                    f"found {len(nodes)}",
                )
            entity_keys = nodes[0].entity_keys
            action_identity = (
                entity_keys.get("action_identity")
                if isinstance(entity_keys, dict)
                else None
            )
            if (
                not isinstance(action_identity, str)
                or _is_blank(action_identity)
                or action_identity != target.action.action_id
            ):
                raise InterventionTargetStoreError(
                    "INTERVENTION_TARGET_ACTION_IDENTITY_MISMATCH",
                    f"node {finding.node_id!r} entity_keys action_identity "
                    f"{action_identity!r} does not match target action "
                    f"{target.action.action_id!r}",
                )

        # Compare existing rows for the whole plan's keys.  SQLAlchemy
        # instruments Column-mapped attributes to return the plain Python
        # value at runtime; the casts state that runtime fact to the checker.
        action_ids = [target.action.action_id for target in plan.targets]
        existing_rows = list(
            db.scalars(
                select(InterventionTargetRecord).where(
                    InterventionTargetRecord.session_id == plan.session_id,
                    InterventionTargetRecord.action_identity.in_(action_ids),
                )
            ).all()
        )
        existing_by_action = {
            cast(str, row.action_identity): row for row in existing_rows
        }

        fresh_rows: list[InterventionTargetRecord] = []
        fresh_by_action: dict[str, InterventionTargetRecord] = {}
        won_by_action: dict[str, InterventionTargetRecord] = {}
        for target in plan.targets:
            action = target.action
            existing = existing_by_action.get(action.action_id)
            if existing is None:
                # Only the semantic/schema fields; the ORM generates
                # ``id`` and ``confirmed_at``.  No Intervention audit row.
                fresh = InterventionTargetRecord(
                    session_id=action.session_id,
                    action_identity=action.action_id,
                    finding_id=target.finding_id,
                    category=target.category,
                    source=source.value,
                    deny_text=target.deny_text,
                    policy_revision=plan.policy_revision,
                    kind=target.kind,
                )
                fresh_rows.append(fresh)
                fresh_by_action[action.action_id] = fresh
            else:
                self._assert_same_content(
                    action, existing, target=target, source=source, plan=plan
                )
                won_by_action[action.action_id] = existing

        # One savepoint for all missing rows of the whole plan; a conflict or
        # flush failure rolls it back while the outer transaction survives.
        if fresh_rows:
            try:
                self._insert_rows_in_one_savepoint(db, fresh_rows)
            except IntegrityError as first_error:
                # Lost a unique race: roll back (done), re-query the WHOLE
                # plan's keys and re-compare every now-present row.
                racer_rows = list(
                    db.scalars(
                        select(InterventionTargetRecord).where(
                            InterventionTargetRecord.session_id == plan.session_id,
                            InterventionTargetRecord.action_identity.in_(action_ids),
                        )
                    ).all()
                )
                racer_by_action = {
                    cast(str, row.action_identity): row for row in racer_rows
                }
                still_missing: list[InterventionTargetRecord] = []
                for target in plan.targets:
                    action = target.action
                    winner = racer_by_action.get(action.action_id)
                    if winner is None:
                        still_missing.append(fresh_by_action[action.action_id])
                        continue
                    self._assert_same_content(
                        action, winner, target=target, source=source, plan=plan
                    )
                    won_by_action[action.action_id] = winner
                if still_missing:
                    # Exactly one new savepoint for exactly the still-missing
                    # rows; a second IntegrityError or any other DB failure
                    # re-raises the original error.
                    try:
                        self._insert_rows_in_one_savepoint(db, still_missing)
                    except IntegrityError:
                        raise first_error from None

        # One stored result per plan target, in plan order (inserted or
        # pre-existing).
        stored: list[StoredInterventionTarget] = []
        for target in plan.targets:
            row = won_by_action.get(target.action.action_id)
            if row is None:
                row = fresh_by_action[target.action.action_id]
            stored.append(
                StoredInterventionTarget(
                    record_id=cast(str, row.id),
                    target=target,
                    source=source,
                    policy_revision=cast(str, row.policy_revision),
                    confirmed_at=cast(datetime, row.confirmed_at),
                )
            )
        return tuple(stored)

    def list_confirmed(
        self, db: DBSession, session_id: str
    ) -> tuple[StoredInterventionTarget, ...]:
        """Return the session's confirmed targets in (confirmed_at, id) order.

        Any row the contract objects cannot represent — an unknown category,
        a source outside cancel/kill/manual, a blank deny text, a broken
        timestamp — raises ``CORRUPT_INTERVENTION_TARGET_RECORD`` naming the
        offending row; a corrupt row is never skipped, repaired or hidden
        behind a partial result.
        """
        if _is_blank(session_id):
            raise InterventionTargetStoreError(
                "INVALID_INTERVENTION_TARGET_QUERY",
                "session_id must be a non-blank string",
            )
        if db.get(SessionRecord, session_id) is None:
            raise InterventionTargetStoreError(
                "INTERVENTION_TARGET_SESSION_NOT_FOUND",
                f"session {session_id!r} does not exist",
            )
        rows = list(
            db.scalars(
                select(InterventionTargetRecord)
                .where(InterventionTargetRecord.session_id == session_id)
                .order_by(
                    InterventionTargetRecord.confirmed_at.asc(),
                    InterventionTargetRecord.id.asc(),
                )
            ).all()
        )
        stored: list[StoredInterventionTarget] = []
        for row in rows:
            try:
                # Column-mapped attributes carry plain values at runtime; a
                # corrupt row still fails inside the contract constructors.
                action = ActionIdentity(
                    cast(str, row.session_id), cast(str, row.action_identity)
                )
                target = InterventionTarget(
                    finding_id=cast(str, row.finding_id),
                    category=cast(str, row.category),
                    action=action,
                    deny_text=cast(str, row.deny_text),
                    kind=row.kind,
                )
                source = InterventionTargetSource(cast(str, row.source))
                confirmed_at = row.confirmed_at
                if not isinstance(confirmed_at, datetime):
                    raise TypeError(
                        f"confirmed_at must be a datetime, got "
                        f"{type(confirmed_at).__name__}"
                    )
            except (ValueError, TypeError) as error:
                raise InterventionTargetStoreError(
                    "CORRUPT_INTERVENTION_TARGET_RECORD",
                    f"row id={row.id!r} (session {row.session_id!r}, "
                    f"action_identity {row.action_identity!r}) cannot be "
                    f"reconstructed as a structured target: {error}",
                ) from error
            stored.append(
                StoredInterventionTarget(
                    record_id=row.id,
                    target=target,
                    source=source,
                    policy_revision=row.policy_revision,
                    confirmed_at=confirmed_at,
                )
            )
        return tuple(stored)

    @staticmethod
    def _assert_same_content(
        action: ActionIdentity,
        row: InterventionTargetRecord,
        *,
        target: InterventionTarget,
        source: InterventionTargetSource,
        plan: InterventionPlan,
    ) -> None:
        """Raise the content conflict naming the key and every differing field."""
        stored_content = (
            row.finding_id,
            row.category,
            row.source,
            row.deny_text,
            row.policy_revision,
            row.kind,
        )
        requested_content = (
            target.finding_id,
            target.category,
            source.value,
            target.deny_text,
            plan.policy_revision,
            target.kind,
        )
        differences = [
            f"{field} (stored {stored!r}, requested {requested!r})"
            for field, stored, requested in _compared_fields(row, stored_content,
                                                             requested_content)
            if stored != requested
        ]
        if differences:
            raise InterventionTargetStoreError(
                "INTERVENTION_TARGET_CONTENT_CONFLICT",
                f"key ({action.session_id!r}, {action.action_id!r}) already "
                f"confirmed with different content: " + "; ".join(differences),
            )

    @staticmethod
    def _insert_rows_in_one_savepoint(
        db: DBSession, rows: list[InterventionTargetRecord]
    ) -> None:
        """Add and flush *rows* inside exactly one savepoint.

        On IntegrityError the savepoint is rolled back (expunging the failed
        rows from the session, so nothing partial survives) and the error
        propagates; on success the savepoint is released and the outer
        transaction stays open, owned by the caller.
        """
        savepoint = db.begin_nested()
        try:
            for row in rows:
                db.add(row)
            db.flush()
        except IntegrityError:
            savepoint.rollback()
            raise
        savepoint.commit()
