"""Production bridge: current-session spans → KB match → problem list (P1 fix).

Wires together the causal graph, KB matching, and problem-list building into
a single call that the Harness can invoke on the current session.  Before this
module, :func:`~engine.mining.causal.matching.match_running_spans` and
:func:`~engine.diagnosis.problems.build_problem_list` existed but no
production code constructed :class:`~engine.mining.causal.schemas.RunningChainCandidate`
objects from a live session's spans — the bridge was only exercised in tests.
"""

from __future__ import annotations

import logging

from sqlalchemy.orm import Session as DBSession

from src.engine.diagnosis.problems import SessionProblemList, build_problem_list
from src.engine.mining.causal.matching import match_running_spans
from src.engine.mining.causal.schemas import RunningChainCandidate
from src.engine.mining.causal.signature import _abstract_label, build_chain_signature
from src.engine.modeling.graph.builder import build_graph_for_session
from src.engine.modeling.graph.edges import CausalGraph
from src.engine.modeling.graph.nodes import BehaviorNode
from src.engine.modeling.graph.queries import why_event
from src.engine.modeling.metrics.resource_risk import SuspiciousResourceCandidate

logger = logging.getLogger(__name__)


def build_running_candidates(
    graph: CausalGraph,
    node_ids: list[str],
) -> list[RunningChainCandidate]:
    """Convert graph nodes into :class:`RunningChainCandidate` objects.

    For each *node_id*, walks the upstream trigger chain (root → node),
    builds a chain signature via :func:`build_chain_signature`, and derives
    a ``direct_node_label`` for single-span fallback matching.

    Parameters:
        graph: The causal graph for the current session.
        node_ids: Graph node ids to convert (e.g. the subset of nodes whose
            spans are currently running / active).

    Returns:
        One :class:`RunningChainCandidate` per valid *node_id* that exists
        in *graph*.  Nodes not found are silently skipped.
    """
    candidates: list[RunningChainCandidate] = []

    for nid in node_ids:
        node = graph.get_node(nid)
        if node is None:
            continue

        # Extract upstream trigger chain
        upstream = _upstream_chain(graph, nid)

        # Build chain signature (span_id-free, collapse repeats)
        chain_sig = build_chain_signature(upstream) if upstream else ""

        # Direct label for single-span fallback
        direct_label = _direct_label(node)

        has_context = len(upstream) >= 2

        candidates.append(
            RunningChainCandidate(
                span_id=node.primary_span_id or nid,
                node_id=nid,
                chain_signature=chain_sig,
                direct_node_label=direct_label,
                has_chain_context=has_context,
            )
        )

    return candidates


def diagnose_current_session(
    db: DBSession,
    session_id: str,
    *,
    running_span_ids: list[str] | None = None,
    suspicious_candidates: list[SuspiciousResourceCandidate] | None = None,
    min_confidence: float = 0.0,
) -> SessionProblemList:
    """Run the full current-state diagnostic pipeline for a session.

    1. Builds (or reloads) the causal graph for *session_id*.
    2. Resolves node ids from *suspicious_candidates* (priority 1),
       *running_span_ids* (priority 2), or all graph nodes (fallback).
    3. Converts nodes into :class:`RunningChainCandidate` objects.
    4. Matches candidates against the causal-chain KB.
    5. Builds and returns a :class:`SessionProblemList`.

    This is the single entry point the Harness should call to obtain the
    current-session problem list.  Downstream skills and APIs consume the
    returned list — no module should re-query the KB independently.

    Parameters:
        db: Active DB session.
        session_id: The session to diagnose.
        running_span_ids: Span ids currently active / running.
        suspicious_candidates: Resource-pressure-based suspicious candidates.
            Takes priority over *running_span_ids* when provided.
        min_confidence: Minimum KB verdict_confidence for matching.

    Returns:
        :class:`SessionProblemList` — may be empty (``is_clean == True``)
        if no KB patterns matched the current session's chains.
    """
    # 1. Build graph
    graph = build_graph_for_session(db, session_id, persist=False)
    if not graph.nodes:
        logger.debug("No graph nodes for session %s — returning clean list.", session_id)
        return SessionProblemList(session_id=session_id)

    # 2. Resolve node ids — priority: suspicious_candidates > running_span_ids > all nodes
    if suspicious_candidates is not None:
        node_ids = _resolve_candidate_node_ids(suspicious_candidates, graph)
        if not node_ids:
            logger.debug(
                "Suspicious candidates provided but none mapped to graph nodes for session %s.",
                session_id,
            )
    elif running_span_ids is not None:
        # Map span_ids → graph node_ids via primary_span_id lookup
        span_to_node: dict[str, str] = {}
        for nid, node in graph.nodes.items():
            if node.primary_span_id:
                span_to_node[node.primary_span_id] = nid
        node_ids = [span_to_node[sid] for sid in running_span_ids if sid in span_to_node]
    else:
        # All graph nodes
        node_ids = list(graph.nodes.keys())

    if not node_ids:
        logger.debug("No running nodes mapped for session %s.", session_id)
        return SessionProblemList(session_id=session_id)

    # 3. Build RunningChainCandidate list
    candidates = build_running_candidates(graph, node_ids)

    # 4. Match against KB
    match_output = match_running_spans(
        db,
        candidates,
        session_id=session_id,
        min_confidence=min_confidence,
    )

    # 5. Build problem list
    return build_problem_list(match_output, session_id=session_id)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _upstream_chain(
    graph: CausalGraph,
    node_id: str,
    *,
    min_confidence: float = 0.0,
) -> list[BehaviorNode]:
    """Walk trigger edges backward from *node_id* to the root prompt.

    Returns nodes in root-to-node order.  Falls back to a single-element
    list containing only the node itself when no upstream path exists.
    """
    paths = why_event(graph, node_id, min_confidence=min_confidence)
    if not paths or not paths[0]:
        node = graph.get_node(node_id)
        return [node] if node else []

    # why_event returns paths root-first: [root, ..., node_id]
    first_path = paths[0]
    nodes: list[BehaviorNode] = []
    for nid in first_path:
        n = graph.get_node(nid)
        if n is not None:
            nodes.append(n)

    # Ensure the target node is at the end
    if not nodes or nodes[-1].node_id != node_id:
        target = graph.get_node(node_id)
        if target is not None:
            nodes.append(target)

    return nodes


def _direct_label(node: BehaviorNode) -> str:
    """Derive a single-span label from *node* for structural KB matching."""
    return _abstract_label(node)


def _resolve_candidate_node_ids(
    candidates: list[SuspiciousResourceCandidate],
    graph: CausalGraph,
) -> list[str]:
    """Map suspicious candidates to graph node ids.

    Resolution rules (per candidate):
        - If ``node_id`` is set and exists in the graph → use it directly.
        - If ``span_id`` is set → look up the graph node whose
          ``primary_span_id`` matches.
        - Unmappable candidates are silently skipped (logged at debug level).

    Returns a deduplicated list of graph node ids in first-encounter order.
    """
    ordered: list[str] = []
    seen: set[str] = set()
    span_to_node: dict[str, str] = {}
    for nid, node in graph.nodes.items():
        if node.primary_span_id:
            span_to_node[node.primary_span_id] = nid

    for c in candidates:
        # Direct node_id mapping (highest priority)
        if c.node_id and c.node_id in graph.nodes:
            if c.node_id not in seen:
                seen.add(c.node_id)
                ordered.append(c.node_id)
            continue

        # Span_id → primary_span_id lookup
        if c.span_id and c.span_id in span_to_node:
            nid = span_to_node[c.span_id]
            if nid not in seen:
                seen.add(nid)
                ordered.append(nid)
            continue

        # Unmappable — logged and skipped
        logger.debug(
            "Suspicious candidate (span=%s, node=%s) could not be mapped to any graph node.",
            c.span_id,
            c.node_id,
        )

    return ordered
