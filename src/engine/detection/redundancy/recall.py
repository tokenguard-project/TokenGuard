"""Resource-driven recall over agent work nodes, ranked by cost desc.

Prompt and permission-wait nodes are observation context rather than
independently removable agent work, so they are never candidates. For every
other node kind, the only recall gate is ``resource_cost > 0``. No structural
rules gate recall. Structural facts (repetition_read, verification_gap,
blind_retry, idle_loop) live in ``structural_facts.py`` and are consulted
later, per-candidate, by :class:`StructuralJudge` — they never decide WHETHER
a node is recalled, only how it is JUDGED once recalled.

This is deliberate for real-time monitoring: a suspicious node has no
downstream yet, so recall cannot lean on any forward-looking or
past-pattern structural condition. Cost is the only past-provable,
future-free recall signal available the instant a node completes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from src.engine.detection.redundancy.storage import node_resource_cost

if TYPE_CHECKING:
    from src.engine.modeling.graph.edges import CausalGraph


_RECALL_EXEMPT_KINDS = frozenset({"prompt", "permission_wait"})


@dataclass
class Candidate:
    """A recalled redundancy candidate awaiting judgment.

    Attributes:
        node_id: The node recalled for judgment.
        resource_cost: Generalized resource cost (see
            ``storage.node_resource_cost``) — the sole recall/ranking key.
        category: One of ``"goal_inflation"``, ``"idle_loop"``,
            ``"irrelevant_read"``. Assigned later by a judge (structural
            facts assign it up front; the intent judge falls back to
            ``"goal_inflation"`` when unset).
        evidence: Judge-populated evidence (rationale inputs, etc.) — never
            a numeric score.
        kind: The versioned redundancy kind a candidate rule already
            attached (``kinds.py``), or ``None`` for an ordinary recall.
    """

    node_id: str
    resource_cost: int
    category: str | None = None
    evidence: dict = field(default_factory=dict)
    kind: str | None = None


def recall_candidates(graph: "CausalGraph") -> list[Candidate]:
    """Recall every eligible work node with ``node_resource_cost > 0``,
    sorted by resource cost descending.

    ``prompt`` carries user intent. ``permission_wait`` measures the parent
    tool's permission-decision delay. Both stay in the causal graph, but
    neither is an independently removable action and neither is recalled.
    """
    candidates: list[Candidate] = []
    for node in graph.nodes.values():
        if node.kind in _RECALL_EXEMPT_KINDS:
            continue
        cost = node_resource_cost(node.resource_usage)
        if cost <= 0:
            continue
        # Carry the node's OWN description onto the candidate. The chain a
        # judge receives is upstream-only (real-time: no downstream), and the
        # target node is never in its own upstream — so without this the
        # IntentJudge has no text to map against the checklist and would fall
        # back to the node_id. entity_keys (e.g. file_path) sharpen read-type
        # intent judgments. This is judge context, not a structural verdict.
        candidates.append(
            Candidate(
                node_id=node.node_id,
                resource_cost=cost,
                evidence={
                    "what": node.what or "",
                    "entity_keys": dict(node.entity_keys or {}),
                },
            )
        )

    candidates.sort(key=lambda c: c.resource_cost, reverse=True)
    return candidates
