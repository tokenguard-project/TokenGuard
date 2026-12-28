"""Semantic weighting layer for causal edges.

Provides:
- ``SemanticJudge`` Protocol:  injectable interface for LLM-based confidence scoring
- ``FakeSemanticJudge``:      deterministic fake for tests (no API key / network)
- ``semantic_weight``:        guard logic that routes deterministic edges straight
  through and only calls the judge for heuristic / semantic edges

Implements Tasks T10 and T11 from the causal-behavior-graph plan.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.engine.modeling.graph.edges import CausalEdge
from src.engine.modeling.graph.nodes import BehaviorNode

# ---------------------------------------------------------------------------
# SemanticJudge Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class SemanticJudge(Protocol):
    """Injectable interface for semantically weighting a causal edge.

    The judge receives **only local context**: the edge itself and a short
    summary string for each endpoint node.  It MUST NOT receive the full
    graph or any global state.  This keeps the interface cheap to call and
    prevents over-reliance on broad context.
    """

    def judge(
        self,
        edge: CausalEdge,
        source_what: str,
        target_what: str,
    ) -> tuple[float, str]:
        """Return ``(confidence, reason)`` for the causal relationship.

        Args:
            edge: The :class:`CausalEdge` being evaluated.
            source_what: Human-readable summary of the source node.
            target_what: Human-readable summary of the target node.

        Returns:
            A ``(confidence, reason)`` tuple where *confidence* is in
            ``[0.0, 1.0]`` and *reason* is a human-readable explanation.
        """
        ...


# ---------------------------------------------------------------------------
# FakeSemanticJudge
# ---------------------------------------------------------------------------


class FakeSemanticJudge:
    """A fake judge that returns fixed *confidence* and *reason* values.

    Records every invocation in ``self.calls`` so tests can assert on the
    judge's inputs and call count.  No API key or network is required.
    """

    def __init__(
        self,
        default_confidence: float = 0.5,
        default_reason: str = "fake semantic judgement",
    ) -> None:
        self.default_confidence = default_confidence
        self.default_reason = default_reason
        self.calls: list[dict] = []

    def judge(
        self,
        edge: CausalEdge,
        source_what: str,
        target_what: str,
    ) -> tuple[float, str]:
        """Record the call and return the fixed confidence / reason."""
        self.calls.append(
            {
                "edge_id": edge.edge_id,
                "source_node_id": edge.source_node_id,
                "target_node_id": edge.target_node_id,
                "source_confidence": edge.source_confidence,
                "source_what": source_what,
                "target_what": target_what,
            }
        )
        return (self.default_confidence, self.default_reason)


# ---------------------------------------------------------------------------
# semantic_weight — guard logic
# ---------------------------------------------------------------------------


def semantic_weight(
    edges: list[CausalEdge],
    nodes: dict[str, BehaviorNode],
    judge: SemanticJudge | None = None,
    batch_size: int = 10,
) -> list[CausalEdge]:
    """Apply semantic weighting to edges that need it.

    Guard rules (T11):
        - ``deterministic`` edges are passed through **unchanged** — the judge
          is never called for them.
        - Edges with ``source_confidence`` in ``{"heuristic", "semantic"}``
          are candidates for the judge.
        - When *judge* is ``None`` those candidates also pass through
          unchanged.
        - *batch_size* is silently clamped to at most 10.

    The returned list contains **new** :class:`CausalEdge` objects when
    confidence is updated; input edges are never mutated in place.

    Args:
        edges: Flat list of edges from the deterministic skeleton builder.
        nodes: *node_id* → :class:`BehaviorNode` lookup for local summaries.
        judge: Optional :class:`SemanticJudge` implementation.
        batch_size: Maximum batch size (clamped to 10).

    Returns:
        A list of :class:`CausalEdge` objects with possibly updated
        *confidence* and *direction_reason*.
    """
    batch_size = min(batch_size, 10)

    result: list[CausalEdge] = []

    for edge in edges:
        if edge.source_confidence == "deterministic":
            # Deterministic edges: pass through unmodified
            result.append(edge)
            continue

        # source_confidence in {"heuristic", "semantic"}
        if judge is None:
            # No judge available → pass through unmodified
            result.append(edge)
            continue

        # Resolve local summaries from nodes dict
        source_node = nodes.get(edge.source_node_id)
        target_node = nodes.get(edge.target_node_id)
        source_what = (
            source_node.what if source_node else f"unknown:{edge.source_node_id}"
        )
        target_what = (
            target_node.what if target_node else f"unknown:{edge.target_node_id}"
        )

        confidence, reason = judge.judge(edge, source_what, target_what)

        # Create updated edge with judge's confidence and augmented reason
        updated = CausalEdge(
            edge_id=edge.edge_id,
            source_node_id=edge.source_node_id,
            target_node_id=edge.target_node_id,
            edge_type=edge.edge_type,
            source_confidence=edge.source_confidence,
            confidence=confidence,
            direction_reason=f"{edge.direction_reason} | semantic: {reason}",
            evidence_keys=list(edge.evidence_keys),
            session_id=edge.session_id,
            ambiguity_reason=edge.ambiguity_reason,
            rule_id=edge.rule_id,
        )
        result.append(updated)

    return result
