"""Causal sub-chain extraction from a :class:`CausalGraph`.

Given a symptom node (e.g. a high-resource node), extracts the upstream
trigger chain and downstream impact nodes, producing a list of nodes that
are candidates for clearance.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from src.engine.modeling.graph.edges import CausalGraph
from src.engine.modeling.graph.nodes import BehaviorNode, NodeKind
from src.engine.modeling.graph.queries import why_event as query_why_event

# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass
class CausalSubchain:
    """A causal subchain extracted around a symptom node.

    Attributes:
        symptom_node_id: The node that triggered extraction.
        upstream_chain: Ordered list of nodes forming the trigger chain
            from root prompt to the symptom (inclusive).  Traversed via
            ``trigger`` edges only.
        downstream_nodes: Nodes downstream of the symptom via outgoing
            ``trigger`` edges (impact nodes, excluding the symptom itself).
        nodes_to_clear: Ordered candidate nodes for clearance — the symptom
            plus its downstream impact, in causal order.
    """

    symptom_node_id: str
    upstream_chain: list[BehaviorNode] = field(default_factory=list)
    downstream_nodes: list[BehaviorNode] = field(default_factory=list)
    nodes_to_clear: list[BehaviorNode] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------


def _upstream_trigger_chain(
    graph: CausalGraph,
    symptom_id: str,
    min_confidence: float = 0.0,
) -> list[BehaviorNode]:
    """Walk trigger edges backward from *symptom_id* to the root prompt.

    Uses :func:`why_event` and keeps only ``trigger`` edges.  Returns nodes
    in root-to-symptom order.
    """
    paths = query_why_event(graph, symptom_id, min_confidence=min_confidence)
    if not paths or not paths[0]:
        node = graph.get_node(symptom_id)
        return [node] if node else []

    # why_event returns paths in root-first order: [root, ..., symptom].
    # No reversal needed.
    first_path = paths[0]

    nodes: list[BehaviorNode] = []
    for nid in first_path:
        node = graph.get_node(nid)
        if node is not None:
            nodes.append(node)

    # Ensure symptom is at the end
    if not nodes or nodes[-1].node_id != symptom_id:
        symptom = graph.get_node(symptom_id)
        if symptom is not None:
            nodes.append(symptom)

    return nodes


def _downstream_impact(
    graph: CausalGraph,
    symptom_id: str,
    min_confidence: float = 0.0,
) -> list[BehaviorNode]:
    """Collect nodes downstream from *symptom_id* via trigger edges.

    Uses BFS over outgoing trigger edges.  Returns nodes in BFS order
    (symptom excluded).
    """
    result: list[BehaviorNode] = []
    visited: set[str] = {symptom_id}
    queue: deque[str] = deque()

    # Seed with direct trigger-successors
    for edge in graph.out_edges_of(symptom_id):
        if edge.edge_type == "trigger" and edge.confidence >= min_confidence:
            if edge.target_node_id not in visited:
                queue.append(edge.target_node_id)
                visited.add(edge.target_node_id)

    while queue:
        nid = queue.popleft()
        node = graph.get_node(nid)
        if node is not None:
            result.append(node)

        for edge in graph.out_edges_of(nid):
            if edge.edge_type == "trigger" and edge.confidence >= min_confidence:
                if edge.target_node_id not in visited:
                    queue.append(edge.target_node_id)
                    visited.add(edge.target_node_id)

    return result


def _derive_nodes_to_clear(
    symptom: BehaviorNode,
    downstream: list[BehaviorNode],
) -> list[BehaviorNode]:
    """Derive clearance candidates: symptom + executable/decision downstream nodes.

    Excludes pure lifecycle, error, and feedback nodes — those are not
    directly clearable.
    """
    clearable_kinds: set[NodeKind] = {
        "tool_decision",
        "tool_execution",
        "tool_result",
        "llm_decision",
        "prompt",
        "hook",
    }
    candidates: list[BehaviorNode] = []

    if symptom.kind in clearable_kinds:
        candidates.append(symptom)

    for node in downstream:
        if node.kind in clearable_kinds:
            candidates.append(node)

    return candidates


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def extract_causal_subchain(
    graph: CausalGraph,
    symptom_node_id: str,
    *,
    min_confidence: float = 0.0,
) -> CausalSubchain:
    """Extract the causal subchain around a symptom node.

    Parameters:
        graph: The causal graph to traverse.
        symptom_node_id: The node that triggered extraction (e.g. a
            high-pressure or redundant-candidate node).
        min_confidence: Minimum edge confidence for traversal (inclusive).

    Returns:
        A :class:`CausalSubchain` with upstream chain, downstream impact,
        and nodes-to-clear candidates.

    Notes:
        Only ``trigger`` edges are traversed.  ``contains`` edges are
        never used for causal inference.
    """
    symptom = graph.get_node(symptom_node_id)
    if symptom is None:
        return CausalSubchain(symptom_node_id=symptom_node_id)

    upstream = _upstream_trigger_chain(graph, symptom_node_id, min_confidence)
    downstream = _downstream_impact(graph, symptom_node_id, min_confidence)
    to_clear = _derive_nodes_to_clear(symptom, downstream)

    return CausalSubchain(
        symptom_node_id=symptom_node_id,
        upstream_chain=upstream,
        downstream_nodes=downstream,
        nodes_to_clear=to_clear,
    )
