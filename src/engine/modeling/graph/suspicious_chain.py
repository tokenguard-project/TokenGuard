"""Suspicious causal chain extraction for current-state diagnosis.

Provides lightweight chain extraction that works without any model/provider
access.  The entry point is :func:`extract_suspicious_causal_chain`, which
resolves a suspicious span/node to graph nodes and returns an MCP-ready
:class:`SuspiciousCausalChainSummary`.

Implements Plan 2 Tasks 1–3 from the causal-behavior-graph-modification plan.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.engine.modeling.graph.edges import CausalEdge, CausalGraph
from src.engine.modeling.graph.nodes import BehaviorNode
from src.engine.modeling.graph.queries import why_event

# ---------------------------------------------------------------------------
# Chain summary schemas (Task 1)
# ---------------------------------------------------------------------------


@dataclass
class ChainNodeSummary:
    """Simplified view of a :class:`BehaviorNode` for chain display.

    Attributes:
        node_id: Original node identifier.
        label: Human-readable summary (from ``BehaviorNode.what``).
        kind: Node kind string (e.g. ``"prompt"``, ``"tool_execution"``).
        span_id: Most-representative OTel span id, if any.
        resource_refs: Optional resource usage snapshot.
        confidence: Node confidence in ``[0.0, 1.0]``.
    """

    node_id: str
    label: str
    kind: str
    span_id: str | None = None
    resource_refs: dict[str, object] = field(default_factory=dict)
    confidence: float = 1.0


@dataclass
class ChainEdgeSummary:
    """Simplified view of a :class:`CausalEdge` for chain display.

    Attributes:
        source_node_id: Source (cause) node identifier.
        target_node_id: Target (effect) node identifier.
        edge_type: Edge type string (e.g. ``"trigger"``, ``"dataflow"``).
        confidence: Edge confidence in ``[0.0, 1.0]``.
        reason: Human-readable explanation of direction.
    """

    source_node_id: str
    target_node_id: str
    edge_type: str
    confidence: float
    reason: str


@dataclass
class SuspiciousCausalChainSummary:
    """MCP-ready summary of causal chains around a suspicious node.

    Attributes:
        session_id: Session identifier.
        target_node_id: The suspicious node being analyzed.
        target_span_id: OTel span id of the target node, if any.
        upstream_nodes: Nodes in the upstream trigger chain, root-first.
        upstream_edges: Edges in the upstream trigger chain.
        downstream_nodes: Nodes in the downstream effect chain.
        downstream_edges: Edges in the downstream effect chain.
        missing_evidence: List of human-readable descriptions of missing
            evidence (e.g. no upstream trigger path).
    """

    session_id: str
    target_node_id: str
    target_span_id: str | None = None
    upstream_nodes: list[ChainNodeSummary] = field(default_factory=list)
    upstream_edges: list[ChainEdgeSummary] = field(default_factory=list)
    downstream_nodes: list[ChainNodeSummary] = field(default_factory=list)
    downstream_edges: list[ChainEdgeSummary] = field(default_factory=list)
    missing_evidence: list[str] = field(default_factory=list)

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _node_to_summary(node: BehaviorNode) -> ChainNodeSummary:
    """Convert a :class:`BehaviorNode` to a :class:`ChainNodeSummary`."""
    return ChainNodeSummary(
        node_id=node.node_id,
        label=node.what,
        kind=node.kind,
        span_id=node.primary_span_id,
        resource_refs=dict(node.resource_usage) if node.resource_usage else {},
        confidence=node.confidence,
    )


def _edge_to_summary(edge: CausalEdge) -> ChainEdgeSummary:
    """Convert a :class:`CausalEdge` to a :class:`ChainEdgeSummary`."""
    return ChainEdgeSummary(
        source_node_id=edge.source_node_id,
        target_node_id=edge.target_node_id,
        edge_type=edge.edge_type,
        confidence=edge.confidence,
        reason=edge.direction_reason,
    )


def _find_edge(
    graph: CausalGraph,
    source_node_id: str,
    target_node_id: str,
    edge_type: str | None = None,
    min_confidence: float = 0.0,
) -> CausalEdge | None:
    """Find the best edge between two nodes.

    Filters by *edge_type* and *min_confidence*.  When multiple edges match,
    returns the one with the highest confidence.

    Args:
        graph: The causal graph to search.
        source_node_id: Source node identifier.
        target_node_id: Target node identifier.
        edge_type: Optional edge type filter.
        min_confidence: Minimum edge confidence (inclusive).

    Returns:
        The highest-confidence matching edge, or ``None`` if no edge matches.
    """
    best: CausalEdge | None = None
    for edge in graph.out_edges_of(source_node_id):
        if edge.target_node_id != target_node_id:
            continue
        if edge_type is not None and edge.edge_type != edge_type:
            continue
        if edge.confidence < min_confidence:
            continue
        if best is None or edge.confidence > best.confidence:
            best = edge
    return best


# ---------------------------------------------------------------------------
# Node resolution (Task 2)
# ---------------------------------------------------------------------------


def _resolve_target_node(
    graph: CausalGraph,
    *,
    node_id: str | None = None,
    span_id: str | None = None,
) -> str:
    """Resolve a target node identifier from *node_id* or *span_id*.

    When both are provided, *node_id* takes precedence.  When only *span_id*
    is provided, searches all nodes for one whose ``primary_span_id`` matches.

    Raises:
        ValueError: If neither *node_id* nor *span_id* is provided.
        KeyError: If the specified node or span cannot be found.
    """
    if node_id is not None:
        if node_id not in graph.nodes:
            raise KeyError(f"Node {node_id!r} not in graph")
        return node_id

    if span_id is not None:
        for nid, node in graph.nodes.items():
            if node.primary_span_id == span_id:
                return nid
        raise KeyError(
            f"No node with primary_span_id={span_id!r} in graph"
        )

    raise ValueError("Either node_id or span_id must be provided")


# ---------------------------------------------------------------------------
# Upstream chain building (Task 2)
# ---------------------------------------------------------------------------


def _build_upstream_chain(
    graph: CausalGraph,
    node_id: str,
    *,
    min_confidence: float = 0.0,
) -> tuple[list[ChainNodeSummary], list[ChainEdgeSummary], list[str]]:
    """Build upstream chain summaries from trigger paths.

    Uses :func:`why_event` to find all upstream trigger paths.  Returns
    ``(nodes, edges, missing_evidence)`` where *nodes* are ordered root-first
    and *missing_evidence* describes gaps (empty list when a trigger path
    exists).
    """
    paths = why_event(graph, node_id, min_confidence=min_confidence)

    # Determine if any path contains more than just the target node.
    # why_event returns [[node_id]] when the node has no incoming trigger
    # edges — i.e. it is its own root.  We treat this as "no meaningful
    # upstream trigger chain" and report missing evidence.
    has_real_path = any(len(p) > 1 for p in paths)

    if not paths or not has_real_path:
        target = graph.nodes[node_id]
        return (
            [_node_to_summary(target)],
            [],
            [f"No upstream trigger path found for node {node_id!r}"],
        )

    # Collect unique nodes and edges across all paths.
    # Nodes are ordered by topological depth (minimum position in any path)
    # so roots appear first and the target appears last.  Depth ties are
    # broken by node_id for deterministic output.
    seen_nodes: dict[str, ChainNodeSummary] = {}
    seen_edge_ids: dict[str, ChainEdgeSummary] = {}
    node_min_depth: dict[str, int] = {}

    for path in paths:
        for i, nid in enumerate(path):
            if nid not in seen_nodes:
                seen_nodes[nid] = _node_to_summary(graph.nodes[nid])
            prev = node_min_depth.get(nid)
            if prev is None or i < prev:
                node_min_depth[nid] = i
        for i in range(len(path) - 1):
            src, tgt = path[i], path[i + 1]
            edge = _find_edge(
                graph, src, tgt, edge_type="trigger",
                min_confidence=min_confidence,
            )
            if edge is not None and edge.edge_id not in seen_edge_ids:
                seen_edge_ids[edge.edge_id] = _edge_to_summary(edge)

    ordered_nodes = sorted(
        seen_nodes.values(),
        key=lambda n: (node_min_depth.get(n.node_id, 999), n.node_id),
    )

    return ordered_nodes, list(seen_edge_ids.values()), []


# ---------------------------------------------------------------------------
# Downstream effects traversal (Task 3)
# ---------------------------------------------------------------------------

_INCLUDED_DOWNSTREAM_EDGE_TYPES: frozenset[str] = frozenset(
    {"trigger", "dataflow", "feedback"}
)


def _downstream_effects(
    graph: CausalGraph,
    node_id: str,
    *,
    max_depth: int = 6,
    min_confidence: float = 0.0,
) -> tuple[list[ChainNodeSummary], list[ChainEdgeSummary]]:
    """BFS downstream from *node_id*, returning effect nodes and edges.

    Traverses ``trigger``, ``dataflow``, and ``feedback`` edge types.
    ``contains`` edges are always excluded.  Traversal is bounded by
    *max_depth* and uses a ``visited`` set to prevent infinite loops from
    cycles.

    Args:
        graph: The causal graph to traverse.
        node_id: Starting node identifier.
        max_depth: Maximum traversal depth (number of edge hops).
        min_confidence: Minimum edge confidence (inclusive).

    Returns:
        ``(nodes, edges)`` tuple.  *nodes* are in BFS discovery order
        (excluding the start node).  *edges* are all traversed edges.
    """
    visited: set[str] = {node_id}
    collected_edges: dict[str, ChainEdgeSummary] = {}
    ordered_nodes: list[ChainNodeSummary] = []

    # BFS queue: (current_node_id, depth)
    queue: list[tuple[str, int]] = [(node_id, 0)]
    head = 0

    while head < len(queue):
        current, depth = queue[head]
        head += 1

        if depth >= max_depth:
            continue

        for edge in graph.out_edges_of(current):
            # Skip excluded edge types
            if edge.edge_type not in _INCLUDED_DOWNSTREAM_EDGE_TYPES:
                continue
            # Skip edges below confidence threshold
            if edge.confidence < min_confidence:
                continue

            tgt = edge.target_node_id

            # Record edge (first time seen)
            if edge.edge_id not in collected_edges:
                collected_edges[edge.edge_id] = _edge_to_summary(edge)

            # Visit target if not yet seen
            if tgt not in visited:
                visited.add(tgt)
                ordered_nodes.append(_node_to_summary(graph.nodes[tgt]))
                queue.append((tgt, depth + 1))

    return ordered_nodes, list(collected_edges.values())


# ---------------------------------------------------------------------------
# Public API: extract_suspicious_causal_chain (Task 2–3)
# ---------------------------------------------------------------------------


def extract_suspicious_causal_chain(
    graph: CausalGraph,
    *,
    session_id: str,
    node_id: str | None = None,
    span_id: str | None = None,
    min_confidence: float = 0.0,
) -> SuspiciousCausalChainSummary:
    """Extract causal chains around a suspicious node or span.

    Resolves the target node by *node_id* (preferred) or *span_id*, then
    extracts:

    * **Upstream chain**: trigger path(s) from root cause(s) to the target,
      using :func:`why_event`.  ``contains`` edges are never included.
    * **Downstream chain**: effect nodes reachable via trigger, dataflow, or
      feedback edges, bounded to *max_depth* (default 6) with cycle
      detection.

    Works with **no model/provider access** — requires only an in-memory
    :class:`CausalGraph`.

    Args:
        graph: The causal graph to query.
        session_id: Session identifier for the returned summary.
        node_id: Target node identifier (takes precedence over *span_id*).
        span_id: Resolve target by ``primary_span_id``.
        min_confidence: Minimum edge confidence for both upstream and
            downstream traversal.

    Returns:
        A :class:`SuspiciousCausalChainSummary` with upstream and downstream
        chain data.

    Raises:
        ValueError: If neither *node_id* nor *span_id* is provided.
        KeyError: If the target node cannot be found.
    """
    # Resolve target
    target_id = _resolve_target_node(graph, node_id=node_id, span_id=span_id)
    target_node = graph.nodes[target_id]

    # Upstream
    upstream_nodes, upstream_edges, missing = _build_upstream_chain(
        graph, target_id, min_confidence=min_confidence,
    )

    # Downstream
    downstream_nodes, downstream_edges = _downstream_effects(
        graph, target_id, min_confidence=min_confidence,
    )

    return SuspiciousCausalChainSummary(
        session_id=session_id,
        target_node_id=target_id,
        target_span_id=target_node.primary_span_id,
        upstream_nodes=upstream_nodes,
        upstream_edges=upstream_edges,
        downstream_nodes=downstream_nodes,
        downstream_edges=downstream_edges,
        missing_evidence=missing,
    )
