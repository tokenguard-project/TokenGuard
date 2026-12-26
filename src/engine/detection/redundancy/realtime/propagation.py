"""Propagation: is a current behavior triggered by an already-redundant one?

Pure graph-reachability fact — no scores, no thresholds. A node is
"triggered by redundant" when it is reachable from some node already in
*redundant_set* by walking forward along ``trigger``/``dataflow`` edges
(equivalently: the candidate is reachable from a redundant ancestor by
reversing those edges and walking backward from the candidate). This
lets one confirmed-redundant node's downstream continuations get killed
without needing their own KB/structural match — if the cause was
redundant, everything it caused for the sole purpose of continuing that
redundant work is redundant too.

The root prompt is never treated as a redundant source (the prompt is the
user's actual intent — it cannot itself be "caused by" a redundant
action, and ``compute_structural_facts`` / recall already exempt it from
ever being flagged).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import networkx as nx

    from src.engine.modeling.graph.edges import CausalGraph

_PROPAGATING_EDGE_TYPES = ("trigger", "dataflow")


def redundant_forward_closure(
    graph: "CausalGraph", redundant_set: set[str], nxg: "nx.MultiDiGraph | None" = None
) -> set[str]:
    """Return the set of node ids forward-reachable from *redundant_set*
    along trigger/dataflow edges (i.e. every node that "is triggered by
    redundant" per :func:`is_triggered_by_redundant`, computed in one BFS
    instead of one BFS per candidate node).

    This performs the EXACT same traversal semantics as
    ``is_triggered_by_redundant`` but walks FORWARD once from every seed in
    *redundant_set* (instead of backward once per candidate) — the two
    directions visit the same edges, just from opposite ends, so the
    resulting reachability relation is identical. Prompt nodes are never
    included (mirrors the skip in ``is_triggered_by_redundant``) and are
    never treated as seeds project-wide (the prompt is never placed in
    ``redundant_set`` by callers, per the module docstring).

    Args:
        graph: The causal graph to traverse.
        redundant_set: Node ids already confirmed redundant.
        nxg: Optional pre-built NetworkX export of *graph*. When ``None``,
            it is built internally.

    Returns:
        The set of node ids reachable from any seed in *redundant_set* via
        forward trigger/dataflow edges. Seeds themselves are NOT included
        unless also reachable from another seed (mirrors
        ``is_triggered_by_redundant``'s contract: a node in
        *redundant_set* is not itself "triggered by" redundant — that
        question is answered by membership in *redundant_set* directly,
        handled by the caller's short-circuit order).
    """
    closure: set[str] = set()
    if not redundant_set:
        return closure

    if nxg is None:
        from src.engine.modeling.graph.nx_export import to_networkx  # noqa: PLC0415

        nxg = to_networkx(graph)

    stack = [seed for seed in redundant_set if seed in nxg]
    visited: set[str] = set()
    while stack:
        current = stack.pop()
        for _src, succ, data in nxg.out_edges(current, data=True):
            if data.get("edge_type") not in _PROPAGATING_EDGE_TYPES:
                continue
            if succ in visited:
                continue
            node = graph.nodes.get(succ)
            if node is not None and node.kind == "prompt":
                continue
            visited.add(succ)
            closure.add(succ)
            stack.append(succ)

    return closure


def is_triggered_by_redundant(
    graph: "CausalGraph",
    node_id: str,
    redundant_set: set[str],
    nxg: "nx.MultiDiGraph | None" = None,
) -> bool:
    """Return True if *node_id* is reachable, via reverse trigger/dataflow
    traversal, from any node in *redundant_set*.

    Traversal direction: a node's "upstream" (what caused it) is the
    source of any trigger/dataflow edge pointing AT it. We walk backward
    from *node_id* along those edges; if we ever reach a node that is in
    *redundant_set*, the candidate is a downstream continuation of
    already-confirmed-redundant work.

    Args:
        graph: The causal graph to traverse.
        node_id: The candidate node under judgment.
        redundant_set: Node ids already confirmed redundant (this cycle or
            a prior one, e.g. from persisted ``RedundancyFindingRecord``
            rows).
        nxg: Optional pre-built NetworkX export of *graph*. When ``None``,
            it is built internally (backward compatible with existing
            callers).

    Returns:
        ``False`` when *node_id* is itself in *redundant_set* (propagation
        answers "was this CAUSED BY a redundant node", not "is this
        redundant" — the caller's short-circuit order handles the
        already-redundant case separately) or when *node_id* is not in the
        graph.
    """
    if not redundant_set:
        return False
    if node_id not in graph.nodes:
        return False

    if nxg is None:
        from src.engine.modeling.graph.nx_export import to_networkx  # noqa: PLC0415

        nxg = to_networkx(graph)
    if node_id not in nxg:
        return False

    visited: set[str] = set()
    stack = [node_id]
    while stack:
        current = stack.pop()
        for pred, _tgt, data in nxg.in_edges(current, data=True):
            if data.get("edge_type") not in _PROPAGATING_EDGE_TYPES:
                continue
            if pred in visited:
                continue
            node = graph.nodes.get(pred)
            if node is not None and node.kind == "prompt":
                continue
            if pred in redundant_set:
                return True
            visited.add(pred)
            stack.append(pred)

    return False
