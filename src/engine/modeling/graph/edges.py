"""CausalEdge, CausalGraph, and supporting type aliases.

Defines the edge and graph-layer types for the causal behavior graph as
specified in bozhou.  All types are plain Python dataclasses / classes
(not Pydantic, not SQLAlchemy) for lightweight in-memory use.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from src.engine.modeling.graph.nodes import BehaviorNode

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

EdgeType = Literal[
    "trigger",
    "contains",
    "dataflow",
    "feedback",
    "coaccess",
    "consume",
]
"""Six causal edge types:
- ``trigger``:  source node caused the target node to happen
- ``contains``: source node structurally contains the target
- ``dataflow``:  data produced by source flows into target
- ``feedback``:  target provides feedback that influences source
- ``coaccess``:  two calls observed on the same resource
- ``consume``:   a result consumed downstream
"""

# trigger
SUBKIND_DISPATCH = "dispatch"            # 派出
SUBKIND_PAIR = "pair"                    # 配对
SUBKIND_FEED = "feed"                    # 送入
SUBKIND_START = "start"                  # 开始
SUBKIND_ORDER = "order"                  # 只是记录顺序，规格里没有这一类，见下
# feedback
SUBKIND_SAME_RETRY = "same_retry"        # 原样重试
SUBKIND_CHANGED_RETRY = "changed_retry"  # 改参重试
# evidence
EVIDENCE_KEY = "key"
EVIDENCE_ORDER = "order"
EVIDENCE_CONTENT = "content"

SourceConfidence = Literal[
    "deterministic",
    "heuristic",
    "semantic",
]
"""Confidence class for the **source** of an edge derivation:
- ``deterministic``:  derived from a provable join (e.g. shared trace id)
- ``heuristic``:      inferred from structural patterns (e.g. time-window)
- ``semantic``:       inferred from NL understanding (e.g. LLM analysis)
"""

# ---------------------------------------------------------------------------
# CausalEdge (dataclass)
# ---------------------------------------------------------------------------


@dataclass
class CausalEdge:
    """A causal edge connecting two behavior nodes in the causal graph.

    Attributes:
        edge_id: Unique edge identifier.
        source_node_id: node_id of the source (cause).
        target_node_id: node_id of the target (effect).
        edge_type: One of the six :data:`EdgeType` values.
        source_confidence: How this edge was derived.
        confidence: Confidence weight in [0.0, 1.0].
        direction_reason: Human-readable explanation of direction.
        evidence_keys: Keys (e.g. ``tool_use_id``, ``request_id``) that
            support this edge.
        session_id: Owning session identifier.
        ambiguity_reason: Optional human-readable explanation of why this
            edge has reduced confidence or ambiguity (e.g.
            ``"path_match_not_content"`` for file-path dataflow edges, or
            ``"body_missing"`` when API bodies were unavailable).
        rule_id: Identifier of the rule that produced this edge (e.g.
            ``"C1"``, ``"D2"``, ``"FB1"``, ``"CONTAINS"``).  Empty string
            when the edge predates rule tagging or the producing rule is
            unknown.
        subkind: Subclass of the edge type (e.g. ``"dispatch"`` for a
            trigger, ``"same_retry"`` for feedback).  Empty string when the
            edge is not labelled.
        evidence: Evidence tier (``"key"``, ``"order"`` or ``"content"``).
            Empty string when the edge is not labelled.
        attributes: Extra structural attributes of the edge (e.g. the
            interval relation of a ``coaccess`` edge).
    """

    edge_id: str
    source_node_id: str
    target_node_id: str
    edge_type: EdgeType
    source_confidence: SourceConfidence
    confidence: float
    direction_reason: str
    evidence_keys: list[str]
    session_id: str = ""
    ambiguity_reason: str | None = None
    rule_id: str = ""
    subkind: str = ""
    evidence: str = ""
    attributes: dict[str, Any] = field(default_factory=dict)


class SpecEdgeStore:
    """Edges the spec adds; older readers of ``graph.edges`` never see them.

    ``base`` lets one projected call add its edges without touching the shared store.
    """

    def __init__(self, base: SpecEdgeStore | None = None) -> None:
        self._base = base
        self._edges: dict[str, CausalEdge] = {}
        self._in_adj: dict[str, list[CausalEdge]] = {}
        self._out_adj: dict[str, list[CausalEdge]] = {}

    def _has_edge(self, edge_id: str) -> bool:
        return edge_id in self._edges or (
            self._base is not None and self._base._has_edge(edge_id)
        )

    def add(self, edge: CausalEdge) -> None:
        if self._has_edge(edge.edge_id):
            raise ValueError(f"Edge {edge.edge_id!r} already exists in spec store")
        self._edges[edge.edge_id] = edge
        self._in_adj.setdefault(edge.target_node_id, []).append(edge)
        self._out_adj.setdefault(edge.source_node_id, []).append(edge)

    def in_edges(self, node_id: str, edge_type=None, subkind=None) -> list[CausalEdge]:
        found = self._base.in_edges(node_id, edge_type, subkind) if self._base is not None else []
        found.extend(edge for edge in self._in_adj.get(node_id, ())
                     if (edge_type is None or edge.edge_type == edge_type)
                     and (subkind is None or edge.subkind == subkind))
        return found

    def out_edges(self, node_id: str, edge_type=None, subkind=None) -> list[CausalEdge]:
        found = self._base.out_edges(node_id, edge_type, subkind) if self._base is not None else []
        found.extend(edge for edge in self._out_adj.get(node_id, ())
                     if (edge_type is None or edge.edge_type == edge_type)
                     and (subkind is None or edge.subkind == subkind))
        return found

    def __iter__(self):
        if self._base is not None:
            yield from self._base
        yield from self._edges.values()

    def __len__(self):
        return len(self._edges) + (len(self._base) if self._base is not None else 0)


# ---------------------------------------------------------------------------
# CausalGraph (plain class — mutable indices)
# ---------------------------------------------------------------------------


class CausalGraph:
    """In-memory causal behavior graph.

    Maintains node and edge registries plus adjacency indices for fast
    traversal.  This is a plain class (not a dataclass) because it manages
    mutable internal state.

    Usage::

        g = CausalGraph()
        g.add_node(node)
        g.add_edge(edge)
        for e in g.out_edges_of(node.node_id):
            print(e.edge_type)
    """

    nodes: dict[str, BehaviorNode]

    def __init__(self) -> None:
        self.nodes = {}
        self.edges: dict[str, CausalEdge] = {}
        self.spec_edges = SpecEdgeStore()
        self.facts = None

        # Adjacency indices: node_id -> list[edge_id]
        self._in_adj: dict[str, list[str]] = {}
        self._out_adj: dict[str, list[str]] = {}

    # ------------------------------------------------------------------
    # Node operations
    # ------------------------------------------------------------------

    def add_node(self, node: BehaviorNode) -> None:
        """Register a behavior node in the graph.

        Raises:
            ValueError: If a node with the same *node_id* already exists.
        """
        if node.node_id in self.nodes:
            raise ValueError(f"Node {node.node_id!r} already exists in graph")
        self.nodes[node.node_id] = node
        self._in_adj.setdefault(node.node_id, [])
        self._out_adj.setdefault(node.node_id, [])

    def get_node(self, node_id: str) -> BehaviorNode | None:
        """Return the node for *node_id*, or ``None`` if not found."""
        return self.nodes.get(node_id)

    def remove_node(self, node_id: str) -> None:
        """Remove a node and all edges incident to it.

        Raises:
            KeyError: If *node_id* is not in the graph.
        """
        if node_id not in self.nodes:
            raise KeyError(f"Node {node_id!r} not in graph")

        # Collect edge ids to remove (copy to avoid mutation-during-iteration)
        to_remove: list[str] = []
        to_remove.extend(self._in_adj.get(node_id, []))
        to_remove.extend(self._out_adj.get(node_id, []))

        for edge_id in to_remove:
            self.remove_edge(edge_id)

        del self.nodes[node_id]
        del self._in_adj[node_id]
        del self._out_adj[node_id]

    # ------------------------------------------------------------------
    # Edge operations
    # ------------------------------------------------------------------

    def add_edge(self, edge: CausalEdge) -> None:
        """Register a causal edge in the graph.

        Raises:
            ValueError: If an edge with the same *edge_id* already exists.
            KeyError: If *source_node_id* or *target_node_id* does not
                reference a registered node.
        """
        if edge.edge_id in self.edges:
            raise ValueError(f"Edge {edge.edge_id!r} already exists in graph")
        if edge.source_node_id not in self.nodes:
            raise KeyError(
                f"Source node {edge.source_node_id!r} not in graph"
            )
        if edge.target_node_id not in self.nodes:
            raise KeyError(
                f"Target node {edge.target_node_id!r} not in graph"
            )

        self.edges[edge.edge_id] = edge
        self._out_adj.setdefault(edge.source_node_id, []).append(edge.edge_id)
        self._in_adj.setdefault(edge.target_node_id, []).append(edge.edge_id)

    def in_edges_of(self, node_id: str) -> list[CausalEdge]:
        """Return all edges where *node_id* is the target."""
        edge_ids = self._in_adj.get(node_id, [])
        return [self.edges[eid] for eid in edge_ids]

    def out_edges_of(self, node_id: str) -> list[CausalEdge]:
        """Return all edges where *node_id* is the source."""
        edge_ids = self._out_adj.get(node_id, [])
        return [self.edges[eid] for eid in edge_ids]

    def remove_edge(self, edge_id: str) -> None:
        """Remove an edge from the graph.

        Raises:
            KeyError: If *edge_id* is not in the graph.
        """
        edge = self.edges.get(edge_id)
        if edge is None:
            raise KeyError(f"Edge {edge_id!r} not in graph")

        # Remove from adjacency indices
        out_list = self._out_adj.get(edge.source_node_id, [])
        if edge_id in out_list:
            out_list.remove(edge_id)
        in_list = self._in_adj.get(edge.target_node_id, [])
        if edge_id in in_list:
            in_list.remove(edge_id)

        del self.edges[edge_id]
