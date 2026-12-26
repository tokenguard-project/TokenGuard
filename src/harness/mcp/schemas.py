"""MCP query schemas for redundant risk diagnosis.

Defines request/response contracts for the ``query_redundant_risk`` tool.
These are the stable public boundary between the engine and any MCP consumer
(stdio server, HTTP API, CLI, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class RedundantRiskQueryRequest:
    """Query the causal-chain KB for redundant-risk diagnosis.

    Attributes:
        session_id: The session to diagnose.
        span_ids: Specific span ids to look up.
        process_ids: OS process ids to look up.
        intervention_level: Desired intervention level (L1-L5).
        min_confidence: Minimum KB verdict_confidence for matching.
    """

    session_id: str
    span_ids: list[str] = field(default_factory=list)
    process_ids: list[int] = field(default_factory=list)
    intervention_level: str = "L1"
    min_confidence: float = 0.0


@dataclass
class RiskNode:
    """A single risk node reported by :func:`query_redundant_risk`.

    Attributes:
        node_id: Graph node id (for lookups).
        span_id: The associated span id, if any.
        chain_signature: The causal chain signature this node belongs to.
        reason: Human-readable reason for the risk flag.
        confidence: Confidence in [0.0, 1.0].
        source: How this risk was identified — direct KB hit, propagated
            from an upstream cause, or inferred from a single span.
        executable: Whether this risk can be acted on directly.
        not_executable_reason: If not executable, why.
    """

    node_id: str
    span_id: str | None = None
    chain_signature: str = ""
    reason: str = ""
    confidence: float = 0.0
    source: Literal[
        "direct_kb", "propagated_from_cause", "single_span_inferred"
    ] = "single_span_inferred"
    executable: bool = False
    not_executable_reason: str | None = None


@dataclass
class RedundantRiskQueryResponse:
    """Response from :func:`query_redundant_risk`.

    Attributes:
        session_id: The diagnosed session.
        direct_hits: Span/nodes that directly matched a KB pattern at the
            chain level.  These are actionable cleanup targets.
        propagated_clear_candidates: Nodes downstream from a direct cause hit
            that are candidates for clearance by propagation.
        inferred_risk_nodes: Single-span structural matches — informational
            only, never actionable.
        nodes_to_clear: Deduplicated list of node-kind labels to clear.
        prompt_hints: Natural-language prompt injection hints.
        hook_rules: Natural-language hook rule descriptions.
        l1_l5_configs: Per-level action config hints.
        analysis_status: Current analysis state — ``"not_requested"``,
            ``"no_graph"``, ``"analysis_unavailable"``, ``"completed"``.
    """

    session_id: str
    direct_hits: list[RiskNode] = field(default_factory=list)
    propagated_clear_candidates: list[RiskNode] = field(default_factory=list)
    inferred_risk_nodes: list[RiskNode] = field(default_factory=list)
    nodes_to_clear: list[str] = field(default_factory=list)
    prompt_hints: list[str] = field(default_factory=list)
    hook_rules: list[str] = field(default_factory=list)
    l1_l5_configs: list[str] = field(default_factory=list)
    analysis_status: str = "not_requested"
