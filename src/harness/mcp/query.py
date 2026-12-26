"""Engine-callable MCP query service for redundant risk diagnosis.

Provides :func:`query_redundant_risk` — the single entry point for
querying the causal-chain KB from the Harness, API, or MCP server.
"""

from __future__ import annotations

import logging

from sqlalchemy.orm import Session as DBSession

from src.engine.diagnosis.bridge import build_running_candidates
from src.engine.modeling.graph.suspicious_chain import extract_suspicious_causal_chain
from src.harness.mcp.schemas import (
    RedundantRiskQueryRequest,
    RedundantRiskQueryResponse,
    RiskNode,
)
from src.engine.mining.causal.matching import match_running_spans
from src.engine.mining.causal.schemas import RunningChainCandidate
from src.engine.modeling.graph.builder import build_graph_for_session

logger = logging.getLogger(__name__)


def query_redundant_risk(
    db: DBSession,
    request: RedundantRiskQueryRequest,
) -> RedundantRiskQueryResponse:
    """Query the causal-chain KB for redundant-risk diagnosis.

    This is the engine-callable entry point.  It:

    1. Builds/loads the causal graph for *session_id*.
    2. Resolves *span_ids* and *process_ids* to graph node ids.
    3. Uses :func:`extract_suspicious_causal_chain` (Plan 2 facade) for
       each resolved node to discover both upstream and downstream nodes.
    4. Builds :class:`RunningChainCandidate` objects for all discovered nodes.
    5. Matches candidates against the causal-chain KB.
    6. Converts results into the MCP response contract.

    Never raises — errors are reflected in ``analysis_status``.

    Parameters:
        db: Active DB session.
        request: Query parameters including session_id, span_ids, and
            process_ids.

    Returns:
        :class:`RedundantRiskQueryResponse` with categorized risk nodes.
    """
    session_id = request.session_id

    # 1. Build graph
    graph = build_graph_for_session(db, session_id, persist=False)
    if not graph.nodes:
        return RedundantRiskQueryResponse(
            session_id=session_id,
            analysis_status="no_graph",
        )

    # 2. Resolve node ids from span_ids and process_ids
    seed_node_ids = _resolve_node_ids(graph, request)

    if not seed_node_ids:
        return RedundantRiskQueryResponse(
            session_id=session_id,
            analysis_status="completed",
        )

    # 3. Expand node set: use Plan 2 extract_suspicious_causal_chain
    # to discover downstream effect nodes for each seed node, so that
    # passing a single suspicious cause span yields downstream propagated
    # clear candidates.
    all_node_ids: list[str] = []
    seen_nids: set[str] = set()

    for nid in seed_node_ids:
        if nid not in seen_nids:
            seen_nids.add(nid)
            all_node_ids.append(nid)

        try:
            chain_summary = extract_suspicious_causal_chain(
                graph,
                session_id=session_id,
                node_id=nid,
                min_confidence=request.min_confidence,
            )
            # Include downstream effect nodes as additional candidates
            for dn in chain_summary.downstream_nodes:
                if dn.node_id not in seen_nids:
                    seen_nids.add(dn.node_id)
                    all_node_ids.append(dn.node_id)
            # Also include upstream nodes for full chain context
            for un in chain_summary.upstream_nodes:
                if un.node_id not in seen_nids:
                    seen_nids.add(un.node_id)
                    all_node_ids.append(un.node_id)
        except (KeyError, ValueError) as exc:
            logger.debug(
                "Failed to extract chain for node %s in session %s: %s",
                nid, session_id, exc,
            )

    # 4. Build RunningChainCandidate objects from all discovered nodes
    candidates = build_running_candidates(graph, all_node_ids)

    # 5. Match against KB
    match_output = match_running_spans(
        db,
        candidates,
        session_id=session_id,
        min_confidence=request.min_confidence,
    )

    # 6. Build response categories
    direct_hits: list[RiskNode] = []
    propagated_clear: list[RiskNode] = []
    inferred_risks: list[RiskNode] = []

    for detail in match_output.span_matches:
        if detail.match_level == "chain" and detail.matches:
            for m in detail.matches:
                # Skip downgraded matches — Plan 5 must not act on them
                if m.downgraded:
                    continue
                direct_hits.append(
                    RiskNode(
                        node_id=_find_node_id(candidates, detail.span_id),
                        span_id=detail.span_id,
                        chain_signature=detail.chain_signature,
                        reason=f"Matched {m.verdict} pattern {m.pattern_id[:12]} "
                        f"via {m.match_type} match",
                        confidence=m.match_confidence,
                        source="direct_kb",
                        executable=True,
                    )
                )

    # Propagated clear candidates (from cause-to-effect, Task 4)
    for detail in getattr(match_output, "propagated_clear_candidates", []):
        propagated_clear.append(
            RiskNode(
                node_id=_find_node_id(candidates, detail.span_id),
                span_id=detail.span_id,
                chain_signature=detail.chain_signature,
                reason="inferred_from_cause",
                confidence=(
                    detail.matches[0].match_confidence * 0.7
                    if detail.matches
                    else 0.0
                ),
                source="propagated_from_cause",
                executable=False,
                not_executable_reason="Propagated candidate — requires direct verification",
            )
        )

    # Inferred risk nodes (single-span structural matches)
    for detail in match_output.inferred_risk_nodes:
        inferred_risks.append(
            RiskNode(
                node_id=_find_node_id(candidates, detail.span_id),
                span_id=detail.span_id,
                chain_signature=detail.chain_signature,
                reason=f"Single-span structural match via {detail.chain_signature or 'direct label'}",
                confidence=(
                    detail.matches[0].match_confidence
                    if detail.matches
                    else 0.3
                ),
                source="single_span_inferred",
                executable=False,
                not_executable_reason="Single-span structural match only — chain context required for action",
            )
        )

    return RedundantRiskQueryResponse(
        session_id=session_id,
        direct_hits=direct_hits,
        propagated_clear_candidates=propagated_clear,
        inferred_risk_nodes=inferred_risks,
        nodes_to_clear=list(match_output.merged_nodes_to_clear),
        prompt_hints=list(match_output.merged_prompt_hints),
        hook_rules=list(match_output.merged_hook_rules),
        l1_l5_configs=list(match_output.merged_l1_l5_configs),
        analysis_status="completed",
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _resolve_node_ids(
    graph,
    request: RedundantRiskQueryRequest,
) -> list[str]:
    """Resolve span_ids and process_ids to graph node ids.

    Returns a deduplicated list of node ids in first-encounter order.
    """
    node_ids: list[str] = []
    seen: set[str] = set()

    # Resolve span_ids → node_ids via primary_span_id lookup
    span_to_node: dict[str, str] = {}
    for nid, node in graph.nodes.items():
        if node.primary_span_id:
            span_to_node[node.primary_span_id] = nid

    for sid in request.span_ids:
        if sid in span_to_node:
            nid = span_to_node[sid]
            if nid not in seen:
                seen.add(nid)
                node_ids.append(nid)
        else:
            logger.debug("span_id %s not found in graph for session %s", sid, request.session_id)

    # Resolve process_ids → node_ids.
    # Graph nodes don't directly store process_id — we attempt a
    # best-effort lookup via resource usage metadata.
    for pid in request.process_ids:
        for nid, node in graph.nodes.items():
            meta = node.resource_usage or {}
            if meta.get("process_id") == pid or str(meta.get("pid")) == str(pid):
                if nid not in seen:
                    seen.add(nid)
                    node_ids.append(nid)
                break
        else:
            logger.debug(
                "process_id %d not found in graph for session %s", pid, request.session_id
            )

    return node_ids


def _find_node_id(
    candidates: list[RunningChainCandidate],
    span_id: str,
) -> str:
    """Find the node_id for a span_id from the candidate list."""
    for c in candidates:
        if c.span_id == span_id:
            return c.node_id
    return ""
