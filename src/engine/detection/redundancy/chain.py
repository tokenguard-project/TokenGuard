"""Chain extraction: build a bounded UPSTREAM-ONLY view around a candidate
node for the redundancy judge.

Zero-downstream by construction: this module never collects or returns
downstream nodes. Real-time monitoring cannot depend on the future — a
suspicious node has no downstream yet at judgment time — so ``extract_chain``
only ever walks backward (trigger/dataflow/feedback, reversed) to the root
prompt.

Uses the NetworkX view (``to_networkx``) for traversal since it supports
multi-edge, edge-type-filtered reachability that the raw ``CausalGraph``
adjacency does not expose directly. Node DATA (resource_usage,
primary_span_id, entity_keys, status) is read from ``graph.nodes`` because
the nx view does not carry those attributes.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from src.engine.modeling.graph.nodes import is_silent_reply
from src.engine.modeling.graph.queries import GraphIndex

if TYPE_CHECKING:
    from src.engine.modeling.graph.edges import CausalGraph
    from src.engine.modeling.graph.nodes import BehaviorNode


@dataclass
class ChainNode:
    """A lightweight, judge-facing summary of one node in the chain."""

    node_id: str
    kind: str
    what: str
    status: str
    entity_keys: dict[str, str]
    primary_span_id: str | None
    resource_usage_summary: dict = field(default_factory=dict)
    when_start: float = 0.0


@dataclass
class ChainEdgeSummary:
    """A lightweight, judge-facing summary of one edge in the chain."""

    source: str
    target: str
    edge_type: str
    rule_id: str


@dataclass
class ChainSummary:
    """Bounded UPSTREAM-ONLY context around a candidate node.

    ``downstream`` remains as a field for backward-compatible shape (e.g.
    prompt-dict serialization) but is ALWAYS empty — this module never
    populates it. No judge may read it as a source of truth.
    """

    target_node_id: str
    target: ChainNode | None = None
    upstream: list[ChainNode] = field(default_factory=list)
    downstream: list[ChainNode] = field(default_factory=list)
    edges: list[ChainEdgeSummary] = field(default_factory=list)
    contains_context: dict[str, str] = field(default_factory=dict)
    root_prompt_summary: str = ""
    target_when_start: float = 0.0


def _summarize_resource_usage(resource_usage: dict | None) -> dict:
    """Produce a compact summary of resource_usage for the judge prompt.

    The shape of ``resource_usage`` varies by node kind (token counts for
    LLM nodes, duration/pid for tool/exec nodes) — this passes through
    whatever is present without inventing fields.
    """
    if not resource_usage:
        return {}
    return dict(resource_usage)


def _to_chain_node(node: "BehaviorNode", silent_times: tuple[float, ...] = ()) -> ChainNode:
    keys = dict(node.entity_keys or {})
    if silent_times:
        # Cache/prompt coordinates exclude inserted replies; graph coordinates stay intact.
        for name in ("request_at", "call_first_result_at", "call_status_known_at",
                     "call_execution_ended_at"):
            if name in keys:
                when = float(keys[name])
                keys[name] = str(when - bisect_left(silent_times, when))
    return ChainNode(
        node_id=node.node_id,
        kind=node.kind,
        what=node.what or "",
        status=node.status,
        entity_keys=keys,
        primary_span_id=node.primary_span_id,
        resource_usage_summary=_summarize_resource_usage(node.resource_usage),
        when_start=node.when_start,
    )


def extract_chain(
    graph: "CausalGraph", target_node_id: str, *, idx: GraphIndex | None = None,
) -> ChainSummary:
    """Build a bounded, UPSTREAM-ONLY chain summary around *target_node_id*.

    Args:
        graph: The causal graph to traverse.
        target_node_id: The candidate node to build context around.

    Upstream traversal walks all the way to the root prompt node (data-source
    lineage must be included in full, not truncated). Downstream is never
    collected.

    Raises:
        KeyError: If *target_node_id* is not in the graph.
    """
    if idx is None:
        idx = GraphIndex(graph)
    if not idx.has_node(target_node_id):
        raise KeyError(f"Node {target_node_id!r} not in graph")

    nxg = _indexed_chain_graph(idx)

    upstream_ids = _collect_upstream(nxg, target_node_id)
    silent_times = tuple(sorted(node.when_start for node in idx.all_nodes()
                                if is_silent_reply(node)))

    upstream = [
        _to_chain_node(idx.require(n), silent_times) for n in upstream_ids if idx.has_node(n)
    ]

    all_ids = set(upstream_ids) | {target_node_id}
    edges = _collect_edges(nxg, all_ids)
    contains_context = _collect_contains_context(graph, all_ids, idx=idx)
    root_prompt_summary = _root_prompt_summary(graph, target_node_id, upstream_ids, idx=idx)

    return ChainSummary(
        target_node_id=target_node_id,
        target=_to_chain_node(idx.require(target_node_id), silent_times),
        upstream=upstream,
        downstream=[],
        edges=edges,
        contains_context=contains_context,
        root_prompt_summary=root_prompt_summary,
        target_when_start=idx.require(target_node_id).when_start,
    )


def _indexed_chain_graph(idx: GraphIndex):
    try:
        import networkx as nx
    except ImportError as e:
        raise ImportError(
            "NetworkX is required for graph export. "
            "Install it with: python -m pip install networkx"
        ) from e

    # Keep NetworkX's node/neighbor/parallel-edge grouping, not raw edge order.
    nxg = nx.MultiDiGraph()
    nxg.add_nodes_from(node.node_id for node in idx.all_nodes())
    for edge in idx.all_edges():
        nxg.add_edge(
            edge.source_node_id, edge.target_node_id, key=edge.edge_id,
            edge_type=edge.edge_type, rule_id=getattr(edge, "rule_id", ""),
        )
    silent = {node.node_id for node in idx.all_nodes() if is_silent_reply(node)}
    if not silent:
        return nxg

    # Project the old causal links without changing the recorded graph.
    projected = nx.MultiDiGraph()
    projected.add_nodes_from(node_id for node_id in nxg if node_id not in silent)
    for edge in idx.all_edges():
        if edge.target_node_id in silent:
            continue
        pending = [edge.source_node_id]
        visited: set[str] = set()
        while pending:
            source = pending.pop()
            if source in visited:
                continue
            visited.add(source)
            if source in silent:
                if edge.edge_type in ("trigger", "dataflow", "feedback"):
                    pending.extend(reversed([
                        pred for pred, _, data in nxg.in_edges(source, data=True)
                        if data.get("edge_type") in ("trigger", "dataflow", "feedback")
                    ]))
                continue
            projected.add_edge(
                source, edge.target_node_id, key=edge.edge_id,
                edge_type=edge.edge_type, rule_id=getattr(edge, "rule_id", ""),
            )
    return projected


def _collect_upstream(nxg, target_node_id: str) -> list[str]:
    """Reverse traversal along trigger, dataflow, AND feedback edges up to
    the root prompt node. Data-source lineage (dataflow) must be included.
    Feedback is included because a node reached ONLY via an incoming
    feedback edge (e.g. a blind_retry candidate whose sole predecessor is
    the failed node that triggered it) would otherwise have no path back to
    the root prompt at all, leaving the judge with an empty upstream and no
    root_prompt_summary despite the retry clearly being downstream of a real
    prompt-triggered chain."""
    visited: set[str] = set()
    order: list[str] = []
    stack = [target_node_id]
    while stack:
        current = stack.pop()
        for pred, _tgt, data in nxg.in_edges(current, data=True):
            if data.get("edge_type") not in ("trigger", "dataflow", "feedback"):
                continue
            if pred in visited:
                continue
            visited.add(pred)
            order.append(pred)
            stack.append(pred)
    return order


def _collect_edges(nxg, node_ids: set[str]) -> list[ChainEdgeSummary]:
    summaries: list[ChainEdgeSummary] = []
    for u, v, data in nxg.edges(data=True):
        if u not in node_ids or v not in node_ids:
            continue
        summaries.append(
            ChainEdgeSummary(
                source=u,
                target=v,
                edge_type=data.get("edge_type", ""),
                rule_id=data.get("rule_id", "") or "",
            )
        )
    return summaries


def _collect_contains_context(
    graph: "CausalGraph", node_ids: set[str], *, idx: GraphIndex | None = None,
) -> dict[str, str]:
    """Map each chain node id to its structural ``contains`` parent, if any."""
    context: dict[str, str] = {}
    if idx is None:
        idx = GraphIndex(graph)
    for edge in idx.all_edges():
        if edge.edge_type != "contains":
            continue
        if edge.target_node_id in node_ids:
            context[edge.target_node_id] = edge.source_node_id
    return context


# ---------------------------------------------------------------------------
# compact_chain: focused, bounded view for LLM prompt-building
# ---------------------------------------------------------------------------

_WHAT_TRUNCATE_LEN = 120


def _truncate_what(what: str) -> str:
    if len(what) <= _WHAT_TRUNCATE_LEN:
        return what
    return what[: _WHAT_TRUNCATE_LEN - 3] + "..."


def _compact_node(node: ChainNode) -> ChainNode:
    return ChainNode(
        node_id=node.node_id,
        kind=node.kind,
        what=_truncate_what(node.what),
        status=node.status,
        entity_keys=node.entity_keys,
        primary_span_id=node.primary_span_id,
        resource_usage_summary=node.resource_usage_summary,
        when_start=node.when_start,
    )


def compact_chain(
    chain: ChainSummary,
    focus: str,
    *,
    motif_node_ids: set[str] | None = None,
    max_nodes: int = 8,
) -> ChainSummary:
    """Return a minimal, focused, UPSTREAM-ONLY view of *chain* for LLM
    prompt-building.

    Always keeps ``root_prompt_summary`` (the sole intent anchor). Truncates
    each kept node's ``what`` to a bounded length. Drops upstream nodes far
    from the candidate, capped at *max_nodes*. ``downstream`` is always
    empty (this module never populates it).

    ``focus`` selects what to keep:
        - ``"idle"``: keep only upstream nodes belonging to the motif
          occurrences (pass their ids via *motif_node_ids* — e.g. from a
          candidate's ``occurrence_node_groups`` evidence); falls back to
          the nearest *max_nodes* upstream nodes if not supplied.
        - anything else (including the intent judge's default): nearest
          *max_nodes* upstream nodes (generic, bounded fallback).

    Edge list is filtered to only edges between nodes that survive.
    """
    if focus == "idle" and motif_node_ids:
        upstream = [n for n in chain.upstream if n.node_id in motif_node_ids][:max_nodes]
    else:
        upstream = chain.upstream[:max_nodes]

    kept_ids = {n.node_id for n in upstream} | {chain.target_node_id}

    compact_upstream = [_compact_node(n) for n in upstream]
    compact_edges = [
        e for e in chain.edges if e.source in kept_ids and e.target in kept_ids
    ]
    compact_contains = {
        k: v for k, v in chain.contains_context.items() if k in kept_ids
    }

    return ChainSummary(
        target_node_id=chain.target_node_id,
        target=_compact_node(chain.target) if chain.target is not None else None,
        upstream=compact_upstream,
        downstream=[],
        edges=compact_edges,
        contains_context=compact_contains,
        root_prompt_summary=chain.root_prompt_summary,
        target_when_start=chain.target_when_start,
    )


def _is_user_prompt(node: "BehaviorNode") -> bool:
    """Only a human prompt carries user intent; client/system notices do not."""
    return (
        node.kind == "prompt"
        and (node.entity_keys or {}).get("intent_source") == "user_prompt"
    )


def _root_prompt_summary(
    graph: "CausalGraph", target_node_id: str, upstream_ids: list[str],
    *, idx: GraphIndex | None = None,
) -> str:
    """Find a proven user-intent anchor without treating contains as cause.

    A direct/ancestral ``contains`` relation proves which interaction owns a
    candidate even though it does not establish causal direction. Prefer its
    one unambiguous prompt for judge context. Only then use a prompt already
    reached through a causal upstream edge. Never fall back to an unrelated
    prompt elsewhere in the session. Environment/client notices are prompt
    nodes in the replay graph but not user intent, so they are skipped.
    """
    if idx is None:
        idx = GraphIndex(graph)
    target = idx.node(target_node_id)
    target_start = target.when_start if target is not None else float("inf")
    pending = [target_node_id]
    visited: set[str] = set()
    containing_prompts: list[str] = []
    while pending:
        current = pending.pop()
        if current in visited:
            continue
        visited.add(current)
        for edge in idx.in_edges(current):
            if edge.edge_type != "contains":
                continue
            parent = idx.node(edge.source_node_id)
            if parent is None or parent.when_start > target_start:
                continue
            if _is_user_prompt(parent):
                containing_prompts.append(parent.node_id)
            elif parent.kind != "prompt":
                pending.append(parent.node_id)

    unique_containing_prompts = list(dict.fromkeys(containing_prompts))
    if len(unique_containing_prompts) == 1:
        prompt = idx.require(unique_containing_prompts[0])
        return prompt.what or ""

    for node_id in upstream_ids:
        node = idx.node(node_id)
        if node is not None and _is_user_prompt(node):
            return node.what or ""
    return ""
