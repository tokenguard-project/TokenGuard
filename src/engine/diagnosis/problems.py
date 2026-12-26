"""Current-state session problem list (CUR-PROBLEM, CUR-KB).

Consumes :func:`match_running_spans` output and produces a unified
:class:`SessionProblemList` that downstream skills and APIs read — no
module repeats the KB query.

Architecture (per CUR-PROBLEM, 原 bozhou/04 §3):
    match_running_spans → build_problem_list → SessionProblemList
      → cleanup skill reads problems / candidate_risks
      → /api/interventions records cleanup actions
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.engine.mining.causal.schemas import (
    MatchRunningSpansOutput,
    SpanMatchDetail,
)

# ---------------------------------------------------------------------------
# Verdict priority for sorting
# ---------------------------------------------------------------------------

_VERDICT_PRIORITY: dict[str, int] = {
    "confirmed_redundant": 3,
    "likely_redundant": 2,
    "not_redundant": 1,
}


def _verdict_rank(verdict: str) -> int:
    """Numeric rank for verdict-based sort (higher = more urgent)."""
    return _VERDICT_PRIORITY.get(verdict, 0)


def _extract_pressure(resource_profile: dict[str, float]) -> float:
    """Extract a single pressure value from a resource profile dict.

    Uses the maximum value across all dimensions as the summary pressure.
    Returns 0.0 for an empty or all-zero profile.
    """
    if not resource_profile:
        return 0.0
    return max(resource_profile.values())


# ---------------------------------------------------------------------------
# Problem / risk schemas
# ---------------------------------------------------------------------------


@dataclass
class SessionProblem:
    """A confirmed problem from a KB chain-level direct hit.

    These come from :attr:`MatchRunningSpansOutput.span_matches` entries
    whose ``match_level == "chain"`` and ``matches`` is non-empty.
    """

    chain_signature: str
    """The chain signature that triggered the KB match."""

    pattern_id: str
    """DB id of the matching :class:`CausalChainPattern`."""

    verdict: str
    """Redundancy verdict: ``"confirmed_redundant"`` or ``"likely_redundant"``."""

    verdict_confidence: float
    """Confidence [0.0, 1.0] from the KB pattern."""

    nodes_to_clear: list[str] = field(default_factory=list)
    """Node labels (kind + tool/target) that should be cleared.

    These are **pattern labels** (e.g. ``"[tool_decision:Grep]"``), NOT
    span ids.  They describe what *kind* of node to clear.  In the
    current-state phase without full causal graph integration, these
    cannot be resolved to specific span ids and must be treated as
    informational / warning-only — they MUST NOT be passed as ``span_ids``
    to the intervention API.
    """

    matched_spans: list[str] = field(default_factory=list)
    """Span ids that matched this pattern (actionable targets)."""

    current_pressure: float = 0.0
    """Current resource pressure (max ratio across dimensions) at the time
    this problem was detected.  Extracted from ``resource_profile``."""

    prompt_hint: str = ""
    """Prompt injection hint from the KB pattern (将来态用)."""

    hook_rule: str = ""
    """Hook rule description from the KB pattern (将来态用)."""

    l1_l5_config: str = ""
    """L1-L5 config hint from the KB pattern (将来态用)."""

    resource_profile: dict[str, float] = field(default_factory=dict)
    """Resource dimension → p95 ratio from the observed incident."""

    match_type: str = "prefix"
    """How the KB match was achieved: ``"exact"`` | ``"prefix"`` |
    ``"structural"`` | ``"semantic"``."""

    occurrence_count: int = 0
    """How many times this pattern has been observed historically."""


@dataclass
class CandidateRisk:
    """An inferred risk that did NOT get a chain-level direct KB hit.

    Populated from :attr:`MatchRunningSpansOutput.inferred_risk_nodes`.
    These MUST NOT be merged into ``nodes_to_clear`` and MUST NOT trigger
    automatic cleanup.  They are presented to the user as lower-confidence
    leads.
    """

    span_id: str
    """The span flagged as potential risk."""

    chain_signature: str = ""
    """The chain signature at the time of inference (may be empty for
    single-span matches)."""

    reason: str = ""
    """Why this is flagged: ``"single_span_match"``, ``"kind_association"``,
    or a human-readable explanation."""

    matched_pattern_id: str = ""
    """Pattern id from the single-span structural match, if any."""

    confidence: float = 0.0
    """Adjusted confidence — lower than direct hits."""


@dataclass
class SessionProblemList:
    """Unified current-state problem list for a session.

    This is the **single source of truth** consumed by all downstream
    modules (cleanup skill, intervention API, future policy engine).
    No module should re-query the KB independently.

    Attributes:
        session_id: The session these problems belong to.
        problems: Confirmed problems from chain-level KB direct hits.
        candidate_risks: Inferred risks from single-span matches or
            kind-association.  MUST NOT trigger automatic cleanup.
        merged_nodes_to_clear: Deduplicated node labels to clear across
            all confirmed problems (informational — NOT span ids).
        merged_prompt_hints: Deduplicated prompt hints (将来态用).
    """

    session_id: str = ""
    problems: list[SessionProblem] = field(default_factory=list)
    candidate_risks: list[CandidateRisk] = field(default_factory=list)
    merged_nodes_to_clear: list[str] = field(default_factory=list)
    merged_prompt_hints: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Convenience queries
    # ------------------------------------------------------------------

    @property
    def has_problems(self) -> bool:
        """True if there is at least one confirmed problem."""
        return len(self.problems) > 0

    @property
    def has_risks(self) -> bool:
        """True if there is at least one candidate risk."""
        return len(self.candidate_risks) > 0

    @property
    def is_clean(self) -> bool:
        """True if no problems AND no candidate risks."""
        return not self.has_problems and not self.has_risks

    @property
    def total_estimated_saving_tokens(self) -> int:
        """Sum of occurrence_count across all confirmed problems.

        This is a rough heuristic — real token savings depend on what
        nodes are actually cleared at runtime.
        """
        return sum(p.occurrence_count for p in self.problems)

    @property
    def high_confidence_problems(self) -> list[SessionProblem]:
        """Problems with verdict_confidence >= 0.8."""
        return [p for p in self.problems if p.verdict_confidence >= 0.8]

    @property
    def all_span_ids_to_clear(self) -> list[str]:
        """All unique span ids across confirmed problems (actionable targets only).

        This explicitly EXCLUDES ``nodes_to_clear`` labels.
        """
        seen: set[str] = set()
        result: list[str] = []
        for p in self.problems:
            for sid in p.matched_spans:
                if sid not in seen:
                    seen.add(sid)
                    result.append(sid)
        return result


# ---------------------------------------------------------------------------
# Builder: MatchRunningSpansOutput → SessionProblemList
# ---------------------------------------------------------------------------


def build_problem_list(
    match_output: MatchRunningSpansOutput,
    *,
    session_id: str = "",
) -> SessionProblemList:
    """Build a :class:`SessionProblemList` from :func:`match_running_spans` output.

    Mapping rules (per CUR-PROBLEM, 原 bozhou/04 §3):

    1. **Confirmed problems** — ``span_matches`` with ``match_level == "chain"``
       and non-empty ``matches``.  Each unique pattern becomes one
       :class:`SessionProblem`.  Multiple spans hitting the same pattern are
       merged (spans grouped under ``matched_spans``).

    2. **Candidate risks** — ``inferred_risk_nodes`` become
       :class:`CandidateRisk` entries.  They NEVER enter
       ``merged_nodes_to_clear``.

    3. **Merged outputs** — ``merged_nodes_to_clear`` and
       ``merged_prompt_hints`` are carried through verbatim.

    4. **Deduplication** — problems are deduplicated by ``pattern_id``.
       Empty input produces an empty (clean) list.

    5. **Sorting** — problems sorted by:
       1. verdict priority (confirmed_redundant > likely_redundant > not_redundant)
       2. current_pressure desc (max ratio from resource_profile)
       3. verdict_confidence desc
       4. occurrence_count desc
       Candidate risks sorted by confidence desc.
    """
    # ── Build problems from chain-level direct hits ──────────────────
    problems_by_pattern: dict[str, SessionProblem] = {}

    for sd in match_output.span_matches:
        if sd.match_level != "chain" or not sd.matches:
            continue
        for m in sd.matches:
            pid = m.pattern_id
            if pid in problems_by_pattern:
                # Merge: add this span to existing problem
                if sd.span_id not in problems_by_pattern[pid].matched_spans:
                    problems_by_pattern[pid].matched_spans.append(sd.span_id)
            else:
                problems_by_pattern[pid] = SessionProblem(
                    chain_signature=m.chain_signature,
                    pattern_id=pid,
                    verdict=m.verdict,
                    verdict_confidence=m.verdict_confidence,
                    nodes_to_clear=list(m.nodes_to_clear),
                    matched_spans=[sd.span_id],
                    current_pressure=_extract_pressure(m.resource_profile),
                    prompt_hint=m.prompt_hint,
                    hook_rule=m.hook_rule,
                    l1_l5_config=m.l1_l5_config,
                    resource_profile=dict(m.resource_profile),
                    match_type=m.match_type,
                    occurrence_count=m.occurrence_count,
                )

    # Sort: verdict priority > pressure > confidence > occurrence
    problems = sorted(
        problems_by_pattern.values(),
        key=lambda p: (
            _verdict_rank(p.verdict),
            p.current_pressure,
            p.verdict_confidence,
            p.occurrence_count,
        ),
        reverse=True,
    )

    # ── Build candidate risks from inferred_risk_nodes ───────────────
    risks: list[CandidateRisk] = []
    for inferred in match_output.inferred_risk_nodes:
        reason = _classify_inferred_risk(inferred)
        best_match = inferred.matches[0] if inferred.matches else None
        risks.append(
            CandidateRisk(
                span_id=inferred.span_id,
                chain_signature=inferred.chain_signature,
                reason=reason,
                matched_pattern_id=best_match.pattern_id if best_match else "",
                confidence=best_match.match_confidence if best_match else 0.3,
            )
        )

    risks.sort(key=lambda r: r.confidence, reverse=True)

    return SessionProblemList(
        session_id=session_id,
        problems=problems,
        candidate_risks=risks,
        merged_nodes_to_clear=list(match_output.merged_nodes_to_clear),
        merged_prompt_hints=list(match_output.merged_prompt_hints),
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _classify_inferred_risk(detail: SpanMatchDetail) -> str:
    """Classify why an inferred risk node was flagged."""
    if detail.matches:
        return f"single_span_match({detail.matches[0].pattern_id[:12]})"
    if detail.chain_signature:
        return "kind_association"
    return "unknown"
