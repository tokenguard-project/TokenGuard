"""BehaviorNode, SourceRef, and supporting type aliases.

Defines the core in-memory types for the causal behavior graph as specified
in bozhou §2.5. All types are plain dataclasses (not Pydantic) for lightweight
in-memory use without validation overhead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

# ---------------------------------------------------------------------------
# Type aliases for enumerations
# ---------------------------------------------------------------------------

NodeKind = Literal[
    "prompt",
    "llm_decision",
    "tool_decision",
    "tool_execution",
    "tool_result",
    "permission_wait",
    "hook",
    "lifecycle_event",
    "error_event",
    "feedback_event",
]
"""All 10 node kinds from bozhou §2.5."""

NodeMode = Literal[
    "normalized",
    "log_only",
    "span_only",
    "derived",
]
"""Four node modes describing how a node was constructed."""

NodeStatus = Literal[
    "completed",
    "failed",
    "blocked",
    "unknown",
]
"""Execution status of a behavior node."""


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class SourceRef:
    """A reference to the raw telemetry record(s) that back a behavior node.

    Attributes:
        ref_type: Source type — one of ``"otel_span"``, ``"otel_log"``,
            ``"api_body"``, ``"jsonl"``, ``"derived"``.
        ref_id: Identifier of the raw record (e.g. span id, log id).
        role: ``"primary"`` or ``"supplementary"``.
        join_strategy: How this source was linked — ``"deterministic"``
            (e.g. shared trace id) or ``"heuristic"`` (e.g. time-window).
        confidence: Confidence weight in [0.0, 1.0].
    """

    ref_type: str
    ref_id: str
    role: str = "primary"
    join_strategy: str = "deterministic"
    confidence: float = 1.0


@dataclass
class BehaviorNode:
    """A single behavior node in the causal graph.

    Each node represents a discrete observable action or event from a
    session.  Nodes are linked into a causal DAG by the graph layer.

    Attributes:
        node_id: Semantic entity key, e.g. ``"llm:<request_id>"``.
        kind: One of the 10 :data:`NodeKind` values.
        node_mode: How this node was constructed.
        what: Human-readable summary.
        entity_keys: Mapping of key names to opaque entity ids
            (``request_id``, ``tool_use_id``, ``prompt_id``, ``trace_id``,
            ``span_id``, etc.).
        source_refs: Ordered list of :class:`SourceRef` records.
        when_start: Unix nano timestamp of the earliest recorded moment.
        when_end: Unix nano timestamp of the latest recorded moment.
        primary_span_id: OTel span id most representative of this node.
        trace_ids: OTel trace ids associated with this node.
        resource_usage: Optional JSON-compatible resource snapshot.
        status: Execution outcome — defaults to ``"unknown"``.
        confidence: Confidence in [0.0, 1.0] — defaults to ``1.0``.
        session_id: Session identifier string.
    """

    node_id: str
    kind: NodeKind
    node_mode: NodeMode
    what: str
    entity_keys: dict[str, str]
    source_refs: list[SourceRef]
    when_start: float
    when_end: float
    primary_span_id: str | None = None
    trace_ids: list[str] = field(default_factory=list)
    resource_usage: dict | None = None
    status: NodeStatus = "unknown"
    confidence: float = 1.0
    session_id: str = ""


def is_silent_reply(node: BehaviorNode) -> bool:
    """Whether the reader supplied a reply with no recorded text."""
    return node.kind == "llm_decision" and any(
        ref.ref_type == "silent_reply" for ref in node.source_refs
    )
