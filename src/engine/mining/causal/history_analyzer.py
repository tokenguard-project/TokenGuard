"""History-state causal chain analyzer.

Selects high-resource nodes from a :class:`CausalGraph`, extracts causal
subchains, judges redundancy, writes confirmed/likely-redundant chains to
the KB, and saves findings for all high-resource hits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from sqlalchemy.orm import Session as DBSession

from src.engine.mining.causal.analysis_provider import DeepSeekProvider
from src.engine.mining.causal.extractor import CausalSubchain, extract_causal_subchain
from src.engine.mining.causal.schemas import (
    CausalChainPatternCreate,
    RedundancyVerdict,
)
from src.engine.mining.causal.signature import build_chain_signature
from src.engine.modeling.graph.edges import CausalGraph
from src.engine.modeling.graph.nodes import BehaviorNode
from src.engine.modeling.graph.queries import counterfactual
from src.engine.platform.storage.repositories.causal_chain_patterns import (
    store_chain_pattern,
)

# ---------------------------------------------------------------------------
# Injectable pressure provider
# ---------------------------------------------------------------------------


class PressureProvider(Protocol):
    """Injectable provider that computes resource pressure for a node."""

    def __call__(self, node: BehaviorNode) -> float | None:
        """Return total_pressure in [0, ∞) or None if unavailable."""
        ...


def _default_pressure_provider(node: BehaviorNode) -> float | None:
    """Default provider: return None (no resource data available)."""
    return None


# ---------------------------------------------------------------------------
# Redundancy judge
# ---------------------------------------------------------------------------


@dataclass
class RedundancyJudgement:
    """Result of judging whether a causal chain is redundant.

    Attributes:
        verdict: The redundancy classification.
        confidence: Confidence in [0.0, 1.0].
        reason: Human-readable explanation.
    """

    verdict: RedundancyVerdict
    confidence: float
    reason: str = ""


class RedundancyJudge(Protocol):
    """Injectable judge that determines whether a causal chain is redundant.

    Input: root prompt summary, chain summary, counterfactual result.
    Output: RedundancyJudgement with verdict and confidence.
    """

    def __call__(
        self,
        root_prompt_summary: str,
        chain_summary: str,
        counterfactual_has_alternative: bool,
    ) -> RedundancyJudgement:
        ...


class ProviderRedundancyJudge:
    """Adapts :class:`AnalysisProvider` to the :class:`RedundancyJudge` protocol.

    Uses ``provider.analyze_chain()`` (which returns a string verdict) and
    returns a :class:`RedundancyJudgement`.  When the provider returns
    ``"analysis_unavailable"``, the judge returns ``"not_redundant"``
    with confidence 0.0 — the caller must decide how to handle unavailability.
    """

    def __init__(self, provider) -> None:
        self._provider = provider

    def __call__(
        self,
        root_prompt_summary: str,
        chain_summary: str,
        counterfactual_has_alternative: bool,
    ) -> RedundancyJudgement:
        verdict_str = self._provider.analyze_chain(
            root_prompt_summary,
            chain_summary,
            counterfactual_has_alternative,
        )
        if verdict_str == "analysis_unavailable":
            return RedundancyJudgement(
                verdict="not_redundant",
                confidence=0.0,
                reason="Analysis provider unavailable",
            )
        return RedundancyJudgement(
            verdict=verdict_str,
            confidence=0.7,  # Default confidence for provider-based analysis
            reason=f"Provider analysis: {verdict_str}",
        )


def _resolve_default_judge() -> RedundancyJudge:
    """Resolve the default redundancy judge for production.

    If a DeepSeek API key is configured — via repo-root ``config.py``
    (``ANALYSIS_API_KEY``) or the matching env var — wraps a
    :class:`DeepSeekProvider` in :class:`ProviderRedundancyJudge`.  Otherwise
    returns :class:`FakeRedundancyJudge` that judges nothing redundant (so an
    unconfigured deployment never fabricates verdicts).
    """
    provider = DeepSeekProvider()
    if provider.is_available:
        return ProviderRedundancyJudge(provider)
    return FakeRedundancyJudge(
        verdict="not_redundant",  # Don't fake conclusions in production
        confidence=0.0,
    )


class FakeRedundancyJudge:
    """Fake redundancy judge for testing — always returns a fixed verdict.

    No network calls.  Customizable verdict and confidence.
    """

    def __init__(
        self,
        verdict: RedundancyVerdict = "likely_redundant",
        confidence: float = 0.7,
    ) -> None:
        self._verdict = verdict
        self._confidence = confidence

    def __call__(
        self,
        root_prompt_summary: str,
        chain_summary: str,
        counterfactual_has_alternative: bool,
    ) -> RedundancyJudgement:
        return RedundancyJudgement(
            verdict=self._verdict,
            confidence=self._confidence,
            reason=f"Fake judge: {chain_summary[:60]}",
        )


# ---------------------------------------------------------------------------
# T8: High-resource candidate selection
# ---------------------------------------------------------------------------


@dataclass
class HighResourceCandidate:
    """A node flagged as having high resource pressure."""

    node: BehaviorNode
    total_pressure: float
    dominant_dim: str


def select_high_pressure_nodes(
    graph: CausalGraph,
    *,
    pressure_threshold: float = 1.5,
    pressure_provider: PressureProvider = _default_pressure_provider,
) -> list[HighResourceCandidate]:
    """Select nodes from *graph* whose pressure exceeds *pressure_threshold*.

    Parameters:
        graph: The causal graph to scan.
        pressure_threshold: Minimum ``total_pressure`` ratio for a node to
            be considered high-resource.
        pressure_provider: Injectable function that computes pressure for
            a node.  Returns ``None`` for nodes without resource data.

    Returns:
        List of :class:`HighResourceCandidate`, sorted by pressure descending.
    """
    candidates: list[HighResourceCandidate] = []
    skipped_no_data = 0

    for node in graph.nodes.values():
        pressure = pressure_provider(node)
        if pressure is None:
            skipped_no_data += 1
            continue
        if pressure >= pressure_threshold:
            candidates.append(
                HighResourceCandidate(
                    node=node,
                    total_pressure=pressure,
                    dominant_dim=_dominant_from_resource(node.resource_usage),
                )
            )

    candidates.sort(key=lambda c: c.total_pressure, reverse=True)
    return candidates


def _dominant_from_resource(resource_usage: dict | None) -> str:
    """Heuristic: pick the resource dimension with the highest value."""
    if not resource_usage:
        return "unknown"
    max_dim = "token"
    max_val = 0.0
    for dim in ("token", "memory", "cpu", "disk", "network"):
        val = resource_usage.get(dim, 0) or 0
        if val > max_val:
            max_val = val
            max_dim = dim
    return max_dim


# ---------------------------------------------------------------------------
# T9-T10: Analyze graph → KB write
# ---------------------------------------------------------------------------


@dataclass
class AnalysisResult:
    """Output of :func:`analyze_causal_graph`.

    Attributes:
        candidates: All high-resource candidates found.
        subchains: Extracted subchain for each candidate.
        judgements: Redundancy judgement for each candidate.
        kb_written: Patterns that were written to the KB (redundant only).
        skipped_not_redundant: Candidates judged not_redundant — not in KB.
    """

    candidates: list[HighResourceCandidate] = field(default_factory=list)
    subchains: dict[str, CausalSubchain] = field(default_factory=dict)
    judgements: dict[str, RedundancyJudgement] = field(default_factory=dict)
    kb_written: list[str] = field(default_factory=list)
    skipped_not_redundant: list[str] = field(default_factory=list)


def analyze_causal_graph(
    db: DBSession,
    graph: CausalGraph,
    *,
    session_id: str = "",
    pressure_threshold: float = 1.5,
    pressure_provider: PressureProvider = _default_pressure_provider,
    judge: RedundancyJudge | None = None,
) -> AnalysisResult:
    """Analyze a completed session's causal graph for high-resource patterns.

    1. Select high-pressure nodes (T8).
    2. Extract causal subchain for each (T3).
    3. Judge redundancy (T9).
    4. Write confirmed/likely redundant chains to KB (T10).
    5. Skip not_redundant chains (do NOT pollute KB).

    Parameters:
        db: Active DB session for KB writes.
        graph: The causal graph for a completed session.
        session_id: Session identifier.
        pressure_threshold: Minimum pressure ratio to flag.
        pressure_provider: Injectable pressure function.
        judge: Injectable redundancy judge.  If ``None``, uses
            :class:`FakeRedundancyJudge` with ``"likely_redundant"``.

    Returns:
        :class:`AnalysisResult` with all findings.
    """
    if judge is None:
        judge = _resolve_default_judge()

    result = AnalysisResult()
    candidates = select_high_pressure_nodes(
        graph,
        pressure_threshold=pressure_threshold,
        pressure_provider=pressure_provider,
    )
    result.candidates = candidates

    for c in candidates:
        subchain = extract_causal_subchain(graph, c.node.node_id)
        result.subchains[c.node.node_id] = subchain

        # Build chain summary for judge
        chain_signature = build_chain_signature(subchain.upstream_chain)
        root_summary = (
            subchain.upstream_chain[0].what
            if subchain.upstream_chain
            else "unknown prompt"
        )
        chain_summary = f"{len(subchain.upstream_chain)} nodes: {chain_signature[:120]}"

        # Counterfactual: are there alternative trigger paths to the symptom?
        alt_paths = counterfactual(graph, c.node.node_id)
        has_alternative = len(alt_paths) > 1

        # Judge redundancy
        judgement = judge(root_summary, chain_summary, has_alternative)
        result.judgements[c.node.node_id] = judgement

        # T10: only write redundant chains to KB
        if judgement.verdict in ("confirmed_redundant", "likely_redundant"):
            pattern = CausalChainPatternCreate(
                chain_signature=chain_signature,
                pattern_class=(
                    "redundant"
                    if judgement.verdict == "confirmed_redundant"
                    else "high_resource"
                ),
                verdict=judgement.verdict,
                verdict_confidence=judgement.confidence,
                resource_profile=c.node.resource_usage or {},
                nodes_to_clear=[
                    n.what or n.kind for n in subchain.nodes_to_clear
                ],
                root_prompt_summary=root_summary[:200],
                chain_summary=chain_summary[:200],
                session_id=session_id,
                evidence_keys=[c.node.node_id],
            )
            store_chain_pattern(db, pattern)
            result.kb_written.append(c.node.node_id)
        else:
            result.skipped_not_redundant.append(c.node.node_id)

    db.commit()
    return result
