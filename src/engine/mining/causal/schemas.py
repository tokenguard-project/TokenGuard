"""Causal chain knowledge base schemas.

Defines the typed contracts for storing, querying, and matching causal chain
patterns as specified in docs/specs/ (原 bozhou/03 §3.3 和 bozhou/04-harness/03 §2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

# ---------------------------------------------------------------------------
# Chain verdict / match types
# ---------------------------------------------------------------------------

RedundancyVerdict = Literal[
    "confirmed_redundant",
    "likely_redundant",
    "not_redundant",
]
"""Verdict from the redundancy judge about a causal chain."""

MatchType = Literal[
    "exact",
    "prefix",
    "structural",
    "semantic",
]
"""How a KB pattern matched a query."""

OutcomeKind = Literal[
    "killed",
    "denied",
    "injected",
    "allowed",
]
"""Recorded intervention outcome for a pattern."""


# ---------------------------------------------------------------------------
# Core schemas
# ---------------------------------------------------------------------------


@dataclass
class CausalChainPatternCreate:
    """Input to store a new or updated causal chain pattern in the KB.

    Attributes:
        chain_signature: Abstracted chain representation (no span_ids).
        pattern_class: Broad category — ``"high_resource"`` or ``"redundant"``.
        verdict: Redundancy determination from the judge.
        verdict_confidence: Confidence in [0.0, 1.0].
        resource_profile: Dict of resource dimension → p95 ratio during the
            observed incident.
        nodes_to_clear: Ordered list of kind + tool/target abstract labels
            that should be cleared when this pattern matches.
        prompt_hint: Natural-language suggestion for prompt injection
            (将来态用；第一版可为空字符串).
        hook_rule: Natural-language hook rule description
            (将来态用；第一版可为空字符串).
        l1_l5_config: Natural-language L1-L5 per-level action hint
            (将来态用；第一版可为空字符串).
        root_prompt_summary: One-line summary of the root prompt.
        chain_summary: One-line summary of the full chain.
        session_id: Session where this pattern was first observed.
        evidence_keys: Supporting keys (tool_use_ids etc.).
    """

    chain_signature: str
    pattern_class: Literal["high_resource", "redundant"]
    verdict: RedundancyVerdict
    verdict_confidence: float
    resource_profile: dict[str, float] = field(default_factory=dict)
    nodes_to_clear: list[str] = field(default_factory=list)
    prompt_hint: str = ""
    hook_rule: str = ""
    l1_l5_config: str = ""
    root_prompt_summary: str = ""
    chain_summary: str = ""
    session_id: str = ""
    evidence_keys: list[str] = field(default_factory=list)


@dataclass
class ChainPatternMatch:
    """A single KB match result returned by :func:`query_chain_pattern`.

    Attributes:
        pattern_id: DB id of the matched pattern.
        chain_signature: The matched signature.
        match_type: How the match was achieved.
        match_confidence: Adjusted confidence factoring in match_type and
            pattern history.
        verdict: Redundancy verdict stored in the pattern.
        verdict_confidence: Original confidence from the pattern.
        occurrence_count: How many times this pattern has been observed.
        nodes_to_clear: Labels of nodes to clear.
        prompt_hint: Prompt injection hint.
        hook_rule: Hook rule description.
        l1_l5_config: L1-L5 config hint.
        resource_profile: Resource ratios.
        downgraded: ``True`` when ``false_positive_count >= 3`` — Plan 5
            must not produce cleanup/terminate actions for downgraded matches.
    """

    pattern_id: str
    chain_signature: str
    match_type: MatchType
    match_confidence: float
    verdict: RedundancyVerdict
    verdict_confidence: float
    occurrence_count: int
    nodes_to_clear: list[str] = field(default_factory=list)
    prompt_hint: str = ""
    hook_rule: str = ""
    l1_l5_config: str = ""
    resource_profile: dict[str, float] = field(default_factory=dict)
    downgraded: bool = False


@dataclass
class RunningChainCandidate:
    """A single running-span candidate for chain-level KB matching.

    Carries the span's own identity plus the causal chain context derived
    from the current session's :class:`CausalGraph`.  The chain context is
    what enables the KB to match at the *chain* level, not at the single-span
    level.

    Attributes:
        span_id: The running span id.
        node_id: The graph node id for this span (for lookups).
        chain_signature: Full upstream chain signature from the root prompt
            down to (and including) this node.  Must contain at least 2
            node labels (``" → "`` as separator) to qualify for a direct
            KB match.
        direct_node_label: The kind-scoped label of this specific span
            (e.g. ``"tool_decision:Grep"``).  Used only when chain context
            is unavailable.
        has_chain_context: ``True`` if *chain_signature* was derived from
            an actual :class:`CausalGraph` traversal (at least 2 nodes).
    """

    span_id: str
    node_id: str = ""
    chain_signature: str = ""
    direct_node_label: str = ""
    has_chain_context: bool = False


@dataclass
class MatchRunningSpansInput:
    """Input for :func:`match_running_spans`.

    Attributes:
        candidates: Running spans with optional chain context.
        session_id: Current session identifier.
    """

    candidates: list[RunningChainCandidate] = field(default_factory=list)
    session_id: str = ""


@dataclass
class SpanMatchDetail:
    """Per-span match detail returned by :func:`match_running_spans`.

    Attributes:
        span_id: The matched span.
        chain_signature: The chain signature used for matching (empty if
            single-span only).
        matched_signature: The KB pattern signature that was matched.
        matches: KB patterns that matched this span.
        match_level: ``"chain"`` if matched using full chain context,
            ``"single_span"`` if matched using only direct_node_label.
    """

    span_id: str
    chain_signature: str = ""
    matched_signature: str = ""
    matches: list[ChainPatternMatch] = field(default_factory=list)
    match_level: str = "single_span"


@dataclass
class MatchRunningSpansOutput:
    """Output from :func:`match_running_spans`.

    Attributes:
        span_matches: Per-span match details.
        merged_nodes_to_clear: Deduplicated list of node labels to clear.
        merged_prompt_hints: Deduplicated prompt hints.
        merged_hook_rules: Deduplicated hook rules.
        merged_l1_l5_configs: Deduplicated L1-L5 configs.
        inferred_risk_nodes: Spans whose upstream cause hit a KB pattern
            but were not directly matched.  Must NOT be merged into
            ``merged_nodes_to_clear``.
    """

    span_matches: list[SpanMatchDetail] = field(default_factory=list)
    merged_nodes_to_clear: list[str] = field(default_factory=list)
    merged_prompt_hints: list[str] = field(default_factory=list)
    merged_hook_rules: list[str] = field(default_factory=list)
    merged_l1_l5_configs: list[str] = field(default_factory=list)
    inferred_risk_nodes: list[SpanMatchDetail] = field(default_factory=list)
    propagated_clear_candidates: list[SpanMatchDetail] = field(default_factory=list)


@dataclass
class CausalChainOutcomeCreate:
    """Record an intervention outcome for a KB pattern.

    Attributes:
        pattern_id: DB id of the causal chain pattern.
        session_id: Session where the intervention happened.
        span_id: Span that was acted upon.
        outcome: What happened — killed, denied, injected, or allowed.
        is_false_positive: Whether a human marked this as false positive.
        notes: Optional free-text notes.
    """

    pattern_id: str
    session_id: str
    span_id: str
    outcome: OutcomeKind
    is_false_positive: bool = False
    notes: str = ""
