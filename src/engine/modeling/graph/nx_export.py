"""NetworkX export adapter for causal behavior graphs.

Provides conversion from in-memory CausalGraph objects to NetworkX MultiDiGraph
for visualization, analysis, and integration with NetworkX-based tools.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import networkx as nx

    from src.engine.modeling.graph.edges import CausalGraph


def to_networkx(graph: CausalGraph) -> "nx.MultiDiGraph":
    """Convert a CausalGraph to a NetworkX MultiDiGraph.

    This function creates a NetworkX MultiDiGraph representation suitable for
    visualization and analysis. The graph preserves all node and edge attributes
    from the original CausalGraph, enabling round-trip compatibility with
    downstream analysis tools.

    Nodes are keyed by node_id and carry attributes:
    - kind: Node kind (from NodeKind literal)
    - node_mode: Node mode (from NodeMode literal)
    - what: Human-readable summary
    - when_start: Unix nano timestamp of earliest moment
    - when_end: Unix nano timestamp of latest moment
    - status: Execution status (from NodeStatus literal)
    - session_id: Session identifier
    - entity_keys: Mapping of entity key names to opaque ids

    Edges use edge_id as the MultiDiGraph edge key and carry attributes:
    - edge_type: Causal edge type (trigger, contains, dataflow, feedback)
    - source_confidence: Confidence class of edge derivation
    - confidence: Confidence weight in [0.0, 1.0]
    - direction_reason: Human-readable explanation of direction
    - evidence_keys: Keys supporting this edge
    - ambiguity_reason: Optional explanation of reduced confidence or ambiguity
    - rule_id: Rule identifier (optional, may be populated by concurrent tasks)

    Args:
        graph: A CausalGraph instance to convert.

    Returns:
        A NetworkX MultiDiGraph with nodes and edges populated from *graph*.

    Raises:
        ImportError: If NetworkX is not installed. The error message includes
            installation instructions.

    Example::

        graph = CausalGraph()
        # ... populate graph with nodes and edges ...
        g = to_networkx(graph)
        print(f"Nodes: {g.number_of_nodes()}, Edges: {g.number_of_edges()}")
    """
    try:
        import networkx as nx
    except ImportError as e:
        raise ImportError(
            "NetworkX is required for graph export. "
            "Install it with: python -m pip install networkx"
        ) from e

    # Create MultiDiGraph to support parallel edges (e.g., trigger and dataflow
    # can coexist between the same node pair)
    g = nx.MultiDiGraph()

    # Add all nodes with their attributes
    for node_id, node in graph.nodes.items():
        g.add_node(
            node_id,
            kind=node.kind,
            node_mode=node.node_mode,
            what=node.what,
            when_start=node.when_start,
            when_end=node.when_end,
            status=node.status,
            session_id=node.session_id,
            entity_keys=node.entity_keys,
        )

    # Add all edges with their attributes
    for edge_id, edge in graph.edges.items():
        # Use edge_id as the key in MultiDiGraph to preserve edge identity
        g.add_edge(
            edge.source_node_id,
            edge.target_node_id,
            key=edge_id,
            edge_type=edge.edge_type,
            source_confidence=edge.source_confidence,
            confidence=edge.confidence,
            direction_reason=edge.direction_reason,
            evidence_keys=edge.evidence_keys,
            ambiguity_reason=edge.ambiguity_reason,
            rule_id=getattr(edge, "rule_id", ""),
        )

    return g
