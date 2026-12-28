"""Repository for causal chain KB operations.

Provides store, query, and outcome-writeback for
:class:`CausalChainPattern` and :class:`CausalChainOutcome` tables.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy.orm import Session as DBSession

from src.engine.mining.causal.schemas import (
    CausalChainOutcomeCreate,
    CausalChainPatternCreate,
    ChainPatternMatch,
)
from src.engine.platform.storage.models import (
    CausalChainOutcome as OutcomeModel,
)
from src.engine.platform.storage.models import (
    CausalChainPattern as PatternModel,
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Store / upsert
# ---------------------------------------------------------------------------


def store_chain_pattern(
    db: DBSession,
    pattern: CausalChainPatternCreate,
) -> PatternModel:
    """Store or update a causal chain pattern.

    If a pattern with the same *chain_signature* already exists, updates its
    ``occurrence_count``, ``observed_sessions``, ``verdict_confidence``, and
    ``updated_at``.  Otherwise creates a new row.

    Returns:
        The persisted :class:`CausalChainPattern` ORM object.
    """
    existing = (
        db.query(PatternModel)
        .filter(PatternModel.chain_signature == pattern.chain_signature)
        .first()
    )

    if existing is not None:
        # Update existing
        existing.occurrence_count = (existing.occurrence_count or 1) + 1
        existing.verdict_confidence = max(
            existing.verdict_confidence or 0.0, pattern.verdict_confidence
        )
        existing.verdict = pattern.verdict
        existing.last_seen_session_id = pattern.session_id
        observed = list(existing.observed_sessions or [])
        if pattern.session_id and pattern.session_id not in observed:
            observed.append(pattern.session_id)
        existing.observed_sessions = observed
        existing.resource_profile = pattern.resource_profile
        existing.nodes_to_clear = pattern.nodes_to_clear
        existing.prompt_hint = pattern.prompt_hint
        existing.hook_rule = pattern.hook_rule
        existing.l1_l5_config = pattern.l1_l5_config
        existing.updated_at = _utcnow()
        db.flush()
        return existing

    # Create new
    orm = PatternModel(
        chain_signature=pattern.chain_signature,
        pattern_class=pattern.pattern_class,
        verdict=pattern.verdict,
        verdict_confidence=pattern.verdict_confidence,
        resource_profile=pattern.resource_profile,
        nodes_to_clear=pattern.nodes_to_clear,
        prompt_hint=pattern.prompt_hint,
        hook_rule=pattern.hook_rule,
        l1_l5_config=pattern.l1_l5_config,
        root_prompt_summary=pattern.root_prompt_summary,
        chain_summary=pattern.chain_summary,
        occurrence_count=1,
        first_seen_session_id=pattern.session_id,
        last_seen_session_id=pattern.session_id,
        observed_sessions=[pattern.session_id] if pattern.session_id else [],
        false_positive_count=0,
        enabled=True,
    )
    db.add(orm)
    db.flush()
    return orm


# ---------------------------------------------------------------------------
# Query
# ---------------------------------------------------------------------------


def _orm_to_match(orm: PatternModel, match_type: str) -> ChainPatternMatch:
    """Convert an ORM pattern row to a :class:`ChainPatternMatch`.

    Computes effective confidence using the plan-specified formula:
    ``effective = verdict_confidence * max(0.0, 1.0 - fp_count * 0.2)``
    """
    verdict_confidence = orm.verdict_confidence or 0.0
    occurrence_count = orm.occurrence_count or 1
    fp_count = orm.false_positive_count or 0

    # T6: effective confidence factoring in false positive history
    # formula: effective = verdict_confidence * max(0.0, 1.0 - fp_count * 0.2)
    fp_multiplier = max(0.0, 1.0 - fp_count * 0.2)
    effective_confidence = verdict_confidence * fp_multiplier
    effective_confidence = min(effective_confidence, 1.0)

    # When fp_count >= 3, the match is "downgraded" — Plan 5 must not
    # produce cleanup/terminate actions for it.
    downgraded = fp_count >= 3

    return ChainPatternMatch(
        pattern_id=orm.id or "",
        chain_signature=orm.chain_signature or "",
        match_type=match_type,
        match_confidence=round(effective_confidence, 4),
        verdict=orm.verdict or "not_redundant",
        verdict_confidence=verdict_confidence,
        occurrence_count=occurrence_count,
        nodes_to_clear=list(orm.nodes_to_clear or []),
        prompt_hint=orm.prompt_hint or "",
        hook_rule=orm.hook_rule or "",
        l1_l5_config=orm.l1_l5_config or "",
        resource_profile=dict(orm.resource_profile or {}),
        downgraded=downgraded,
    )


def query_chain_pattern(
    db: DBSession,
    signature_fragment: str,
    *,
    match_type: str = "prefix",
    min_confidence: float = 0.0,
    limit: int = 50,
) -> list[ChainPatternMatch]:
    """Query KB for patterns matching *signature_fragment*.

    Parameters:
        db: Active DB session.
        signature_fragment: The signature or partial signature to match.
        match_type: One of ``"exact"``, ``"prefix"``, ``"structural"``.
            - ``exact``: full signature equality
            - ``prefix``: signature starts with fragment
            - ``structural``: fragment is a substring of signature
        min_confidence: Minimum ``verdict_confidence`` for returned patterns.
        limit: Maximum number of results.

    Returns:
        List of :class:`ChainPatternMatch`, sorted by
        ``verdict_confidence × occurrence_count`` descending.
    """
    q = db.query(PatternModel).filter(PatternModel.enabled.is_(True))

    if match_type == "exact":
        q = q.filter(PatternModel.chain_signature == signature_fragment)
    elif match_type == "prefix":
        q = q.filter(PatternModel.chain_signature.startswith(signature_fragment))
    elif match_type == "structural":
        q = q.filter(PatternModel.chain_signature.contains(signature_fragment))
    else:
        raise ValueError(f"Unknown match_type: {match_type!r}")

    if min_confidence > 0.0:
        q = q.filter(PatternModel.verdict_confidence >= min_confidence)

    # Order by verdict_confidence × occurrence_count descending
    rows = (
        q.order_by(
            (PatternModel.verdict_confidence * PatternModel.occurrence_count).desc()
        )
        .limit(limit)
        .all()
    )

    # Post-query: filter by effective match_confidence (which accounts
    # for false_positive_count).  The SQL-level filter on verdict_confidence
    # is a pre-filter; this second pass ensures downgraded patterns are
    # excluded when their effective confidence falls below the threshold.
    results = []
    for r in rows:
        if (r.verdict_confidence or 0.0) * (r.occurrence_count or 0) < 0:
            continue
        match = _orm_to_match(r, match_type)
        if match.match_confidence < min_confidence:
            continue
        results.append(match)
    return results


# ---------------------------------------------------------------------------
# Outcome writeback
# ---------------------------------------------------------------------------


def record_outcome(
    db: DBSession,
    outcome: CausalChainOutcomeCreate,
) -> OutcomeModel:
    """Record an intervention outcome and update pattern confidence.

    If *is_false_positive* is ``True``, increments the associated pattern's
    ``false_positive_count`` and reduces its effective confidence.
    """
    orm = OutcomeModel(
        pattern_id=outcome.pattern_id,
        session_id=outcome.session_id,
        span_id=outcome.span_id,
        outcome=outcome.outcome,
        is_false_positive=outcome.is_false_positive,
        notes=outcome.notes,
    )
    db.add(orm)

    # Update pattern false_positive_count if needed
    if outcome.is_false_positive:
        pattern = db.query(PatternModel).filter(
            PatternModel.id == outcome.pattern_id
        ).first()
        if pattern is not None:
            pattern.false_positive_count = (pattern.false_positive_count or 0) + 1
            pattern.updated_at = _utcnow()

    db.flush()
    return orm
