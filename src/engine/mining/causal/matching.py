"""Match running spans against the causal chain KB (T13) with inferred risk gate (T14).

Chain-level matching (fixed 2026-06-23):
- Candidates WITH chain context (≥2 nodes in chain_signature) → direct KB hit
  → merged into ``nodes_to_clear``.
- Candidates WITHOUT chain context (single span only) → structural match using
  ``direct_node_label`` → goes to ``inferred_risk_nodes`` ONLY, never
  ``merged_nodes_to_clear``.

This prevents the failure condition: "把单个 span 相似度命中当成链模式命中."
"""

from __future__ import annotations

from sqlalchemy.orm import Session as DBSession

from src.engine.mining.causal.query_service import query_chain_pattern_service
from src.engine.mining.causal.schemas import (
    ChainPatternMatch,
    MatchRunningSpansOutput,
    RunningChainCandidate,
    SpanMatchDetail,
)

# Minimum number of chain nodes (counted by " → " separator + 1) required
# for a candidate to qualify for a direct KB match.
_MIN_CHAIN_NODES_FOR_DIRECT_MATCH = 2


# ---------------------------------------------------------------------------
# T13: match_running_spans (chain-level)
# ---------------------------------------------------------------------------


def match_running_spans(
    db: DBSession,
    candidates: list[RunningChainCandidate],
    *,
    session_id: str = "",
    min_confidence: float = 0.0,
) -> MatchRunningSpansOutput:
    """Match running spans against the causal chain KB using chain-level matching.

    Matching rules:

    1. **Chain-level match** — candidate has ``has_chain_context=True``
       and ``chain_signature`` contains at least
       :data:`_MIN_CHAIN_NODES_FOR_DIRECT_MATCH` nodes.  Queries KB with
       ``prefix`` match using the full chain signature.
       → Hit: merged into ``nodes_to_clear``, ``prompt_hints``, etc.
       → Miss: falls through to inferred risk check.

    2. **Single-span fallback** — candidate lacks chain context (only
       ``direct_node_label`` available).  Queries KB with ``structural``
       match using the direct label.
       → Hit: goes to ``inferred_risk_nodes`` ONLY.  NEVER merged into
         ``nodes_to_clear``.
       → Miss: no action.

    3. **Inferred risk by association** — a candidate with chain context
       that did NOT directly match, but whose ``direct_node_label`` shares
       a kind prefix with another candidate that DID hit (chain-level),
       is flagged as inferred risk.

    Parameters:
        db: Active DB session.
        candidates: Running span candidates with optional chain context.
        session_id: Current session identifier.
        min_confidence: Minimum ``verdict_confidence`` for KB queries.

    Returns:
        :class:`MatchRunningSpansOutput` with per-span matches, merged
        results (chain-level hits only), and inferred-risk nodes.
    """
    span_matches: list[SpanMatchDetail] = []

    # Track which span_ids got a chain-level direct hit
    chain_hit_span_ids: set[str] = set()

    # Accumulators for chain-level merged outputs
    merged_nodes_to_clear: dict[str, None] = {}
    merged_prompt_hints: dict[str, None] = {}
    merged_hook_rules: dict[str, None] = {}
    merged_l1_l5_configs: dict[str, None] = {}

    # ------------------------------------------------------------------
    # Pass 1: match each candidate
    # ------------------------------------------------------------------
    for c in candidates:
        detail = _match_one_candidate(db, c, min_confidence=min_confidence)
        span_matches.append(detail)

        # Only chain-level hits contribute to merged outputs.
        # Downgraded matches (false_positive_count >= 3) are excluded
        # from merge — Plan 5 must not produce cleanup/terminate actions
        # for them.
        if detail.match_level == "chain" and detail.matches:
            chain_hit_span_ids.add(c.span_id)
            for m in detail.matches:
                if m.downgraded:
                    continue
                for label in m.nodes_to_clear:
                    merged_nodes_to_clear[label] = None
                if m.prompt_hint:
                    merged_prompt_hints[m.prompt_hint] = None
                if m.hook_rule:
                    merged_hook_rules[m.hook_rule] = None
                if m.l1_l5_config:
                    merged_l1_l5_configs[m.l1_l5_config] = None

    # ------------------------------------------------------------------
    # Pass 2: inferred risk — candidates that did NOT get a chain-level
    # hit but (a) got a single-span hit, or (b) share kind with a
    # chain-level hit candidate
    # ------------------------------------------------------------------
    inferred_risk_nodes: list[SpanMatchDetail] = []

    for c in candidates:
        if c.span_id in chain_hit_span_ids:
            continue

        # Case A: single-span hit (structural match via direct_node_label)
        sd = _match_one_candidate(db, c, min_confidence=min_confidence)
        if sd.match_level == "single_span" and sd.matches:
            inferred_risk_nodes.append(sd)
            continue

        # Case B: same-kind association with a chain-level hit
        if _shares_kind_with_any(c, candidates, chain_hit_span_ids):
            inferred_risk_nodes.append(
                SpanMatchDetail(
                    span_id=c.span_id,
                    chain_signature=c.chain_signature,
                    matched_signature="",
                    matches=[],  # No direct match — inferred only
                    match_level="single_span",
                )
            )

    # Inferred risk MUST NOT contribute to merged outputs (guarantee by
    # only adding to inferred_risk_nodes, never to merged_* dicts).

    # ------------------------------------------------------------------
    # Pass 3: cause-to-effect propagation
    # ------------------------------------------------------------------
    # For each chain-level hit, find candidates that are downstream on
    # the same trigger/dataflow chain (their chain_signature starts with
    # the hit candidate's chain_signature) and add them to
    # propagated_clear_candidates with reduced confidence.
    propagated_clear_candidates: list[SpanMatchDetail] = []
    propagated_span_ids: set[str] = set()

    for hit_candidate in candidates:
        if hit_candidate.span_id not in chain_hit_span_ids:
            continue
        if not hit_candidate.chain_signature:
            continue

        # Walk downstream candidates
        for other in candidates:
            if other.span_id is hit_candidate.span_id:
                continue  # same span
            if other.span_id in propagated_span_ids:
                continue  # already propagated
            if not other.has_chain_context:
                continue  # must have chain context for propagation
            if not other.chain_signature:
                continue

            # Check if other is downstream: its chain starts with the
            # hit candidate's chain but is longer (contains more nodes).
            # Note: even if "other" also got its own direct KB hit via
            # prefix matching, cause-to-effect propagation still applies
            # as an additional indicator with reduced confidence.
            if (
                other.chain_signature.startswith(hit_candidate.chain_signature)
                and len(other.chain_signature) > len(hit_candidate.chain_signature)
            ):
                # Find the hit detail for confidence computation
                hit_detail = next(
                    (d for d in span_matches if d.span_id == hit_candidate.span_id),
                    None,
                )
                hit_confidence = (
                    hit_detail.matches[0].match_confidence
                    if hit_detail and hit_detail.matches
                    else 0.9
                )
                propagated_confidence = round(hit_confidence * 0.7, 4)

                # Build a SpanMatchDetail for the propagated candidate
                propagated_detail = SpanMatchDetail(
                    span_id=other.span_id,
                    chain_signature=other.chain_signature,
                    matched_signature=hit_candidate.chain_signature,
                    matches=[],  # no direct KB match
                    match_level="single_span",
                )
                # Inject the propagated confidence via a synthetic match
                propagated_detail.matches.append(
                    ChainPatternMatch(
                        pattern_id="propagated",
                        chain_signature=hit_candidate.chain_signature,
                        match_type="structural",
                        match_confidence=propagated_confidence,
                        verdict="likely_redundant",
                        verdict_confidence=propagated_confidence,
                        occurrence_count=1,
                    )
                )
                propagated_clear_candidates.append(propagated_detail)
                propagated_span_ids.add(other.span_id)

    return MatchRunningSpansOutput(
        span_matches=span_matches,
        merged_nodes_to_clear=list(merged_nodes_to_clear.keys()),
        merged_prompt_hints=list(merged_prompt_hints.keys()),
        merged_hook_rules=list(merged_hook_rules.keys()),
        merged_l1_l5_configs=list(merged_l1_l5_configs.keys()),
        inferred_risk_nodes=inferred_risk_nodes,
        propagated_clear_candidates=propagated_clear_candidates,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _chain_node_count(chain_signature: str) -> int:
    """Count the number of nodes in a chain signature string.

    Uses ``" → "`` as delimiter.  Returns 0 for empty string, 1 for a
    single label, N for ``"A → B → C"`` etc.
    """
    if not chain_signature.strip():
        return 0
    return chain_signature.count(" → ") + 1


def _chain_prefixes(chain_signature: str) -> list[str]:
    """Generate progressively shorter prefixes of *chain_signature*.

    ``"A → B → C → D"`` → ``["A → B → C → D", "A → B → C", "A → B"]``
    Returns prefixes with at least :data:`_MIN_CHAIN_NODES_FOR_DIRECT_MATCH`
    nodes, from longest to shortest.
    """
    labels = chain_signature.split(" → ")
    if len(labels) <= _MIN_CHAIN_NODES_FOR_DIRECT_MATCH:
        return [chain_signature]
    prefixes: list[str] = []
    for i in range(len(labels), _MIN_CHAIN_NODES_FOR_DIRECT_MATCH - 1, -1):
        prefixes.append(" → ".join(labels[:i]))
    return prefixes


def _match_one_candidate(
    db: DBSession,
    candidate: RunningChainCandidate,
    *,
    min_confidence: float = 0.0,
) -> SpanMatchDetail:
    """Match a single candidate against the KB.

    Returns a :class:`SpanMatchDetail` with ``match_level`` set to
    ``"chain"`` or ``"single_span"``.
    """
    if (
        candidate.has_chain_context
        and _chain_node_count(candidate.chain_signature)
        >= _MIN_CHAIN_NODES_FOR_DIRECT_MATCH
    ):
        # P2 fix: try progressively shorter prefixes so that a stored
        # pattern that is a prefix of the *current* chain is also found.
        # Example: KB has "A → B → C", current chain is "A → B → C → D"
        # → try "A → B → C → D" (no match), then "A → B → C" (match!).
        # The DB filter is ``stored.startswith(query)`` so we must query
        # with a prefix of the current chain to find stored patterns that
        # are a sub-chain of what's currently running.
        prefixes = _chain_prefixes(candidate.chain_signature)
        for prefix in prefixes:
            matches = query_chain_pattern_service(
                db,
                prefix,
                match_type="prefix",
                min_confidence=min_confidence,
                limit=10,
            )
            if matches:
                return SpanMatchDetail(
                    span_id=candidate.span_id,
                    chain_signature=candidate.chain_signature,
                    matched_signature=matches[0].chain_signature,
                    matches=matches,
                    match_level="chain",
                )
        # Chain-level miss: fall through to return empty (inferred risk
        # will be handled by Pass 2).

    # Single-span fallback: use direct_node_label, structural match.
    # This only goes to inferred_risk — never merged.
    if candidate.direct_node_label:
        matches = query_chain_pattern_service(
            db,
            candidate.direct_node_label,
            match_type="structural",
            min_confidence=min_confidence,
            limit=10,
        )
        if matches:
            return SpanMatchDetail(
                span_id=candidate.span_id,
                chain_signature=candidate.chain_signature,
                matched_signature=matches[0].chain_signature,
                matches=matches,
                match_level="single_span",
            )

    # No match at all
    return SpanMatchDetail(
        span_id=candidate.span_id,
        chain_signature=candidate.chain_signature,
        matched_signature="",
        matches=[],
        match_level="single_span",
    )


def _shares_kind_with_any(
    candidate: RunningChainCandidate,
    all_candidates: list[RunningChainCandidate],
    chain_hit_ids: set[str],
) -> bool:
    """Check if *candidate* shares a kind prefix with any chain-level hit."""
    if candidate.span_id in chain_hit_ids:
        return True

    kind = _extract_kind(candidate.direct_node_label)
    if not kind:
        return False

    for other in all_candidates:
        if other.span_id not in chain_hit_ids:
            continue
        other_kind = _extract_kind(other.direct_node_label)
        if kind == other_kind:
            return True
    return False


def _extract_kind(label: str) -> str:
    """Extract the kind prefix from a node label.

    ``"tool_decision:Grep"`` → ``"tool_decision"``
    ``"prompt:Write code"`` → ``"prompt"``
    """
    if not label:
        return ""
    return label.split(":", 1)[0] if ":" in label else label
