"""Node-level PID enrichment — join span→process bindings onto graph nodes.

Design context: ``bind_otel_span_resources`` (src/engine/modeling/metrics/
otel_resource_binding.py) already resolves a ``ProcessBinding`` (pid,
child_pids, binding_method, confidence) for an ``OtelSpan`` row, but the
causal behavior graph (``BehaviorNode``) has no ``pid`` field of its own —
process identity lives only on the entity-table side (Segment/APICall/
AgentAction), not on graph nodes.

This module closes that gap by joining, for each node with a
``primary_span_id``, the corresponding ``OtelSpan`` row and calling
``bind_otel_span_resources`` to obtain a ``ProcessBinding``. The resulting pid
(and supporting fields) are written into ``node.resource_usage["pid"]`` /
``["binding_method"]`` / ``["confidence"]`` / ``["child_pids"]``, additive to
whatever token/duration keys ``builder.py`` already populated there.

Nodes without a ``primary_span_id``, without a resolvable span, or whose
binding resolves to a ``None`` pid (e.g. remote inference spans, missing
resource samples) are skipped — their ``resource_usage`` is left exactly as
it was (including ``None``), so this pass never fabricates a truthy
resource_usage dict out of a purely absent-pid result. These are modeled
no-observation outcomes, not errors: an actual failure raised by
``bind_otel_span_resources`` propagates to the caller instead of being
swallowed.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from sqlalchemy.orm import Session

from src.engine.modeling.graph.nodes import BehaviorNode
from src.engine.modeling.metrics.otel_resource_binding import bind_otel_span_resources
from src.engine.modeling.metrics.span_resource_binding import ProcessBinding
from src.engine.platform.storage.models import AgentAction, OtelSpan

if TYPE_CHECKING:
    from src.engine.collection.monitoring.session_resource_monitor import SessionResourceMonitor

_logger = logging.getLogger(__name__)


def enrich_nodes_with_pid(
    graph,
    db: Session,
    *,
    monitor: "SessionResourceMonitor | None" = None,
    cmdline_map: dict[int, list[str]] | None = None,
) -> int:
    """Join process-binding ``pid`` info onto graph nodes, in place.

    For every node in *graph* that carries a ``primary_span_id``, looks up
    the matching ``OtelSpan`` row (by ``span_id``) and calls
    ``bind_otel_span_resources`` to compute a ``ProcessBinding``. When the
    binding yields a non-``None`` pid, writes ``pid``, ``binding_method``,
    ``confidence``, and ``child_pids`` into ``node.resource_usage``,
    preserving any pre-existing keys (e.g. ``token``, ``duration_ms``) that
    ``builder.py`` already populated there.

    Nodes with no ``primary_span_id``, an unresolvable span, or a binding
    that resolves to ``pid is None`` are skipped without modifying
    ``resource_usage`` — a purely-absent pid never causes an empty dict to
    be created out of a previously-``None`` value.

    Args:
        graph: A ``CausalGraph``-like object exposing ``nodes`` — either an
            iterable of :class:`BehaviorNode`, or an object with a
            ``.nodes`` iterable/mapping of :class:`BehaviorNode` values
            (networkx-style ``.nodes(data=True)`` is also tolerated via the
            ``"node"`` data key).
        db: SQLAlchemy session used to query ``OtelSpan`` rows and (via
            ``bind_otel_span_resources``) write back resource/process data to
            projected entity rows.
        monitor: Optional live ``SessionResourceMonitor`` forwarded to
            ``bind_otel_span_resources`` for cmdline resolution.
        cmdline_map: Optional ``{pid: cmdline_argv}`` override forwarded to
            ``bind_otel_span_resources``.

    Returns:
        Count of nodes successfully enriched with a non-``None`` pid.
    """
    enriched_count = 0

    for node in _iter_behavior_nodes(graph):
        span_id = node.primary_span_id
        if span_id:
            span = db.query(OtelSpan).filter(OtelSpan.span_id == span_id).first()
            if span is None:
                _logger.debug(
                    "enrich_nodes_with_pid: no OtelSpan row for span_id=%s "
                    "(node_id=%s) — skipped",
                    span_id, node.node_id,
                )
                continue
            _, process_binding = bind_otel_span_resources(
                db, span, monitor=monitor, cmdline_map=cmdline_map
            )
        else:
            process_binding = _legacy_action_binding(node, db)

        if process_binding is None or process_binding.pid is None:
            # Do not fabricate resource_usage out of an absent pid.
            continue

        resource_usage = dict(node.resource_usage) if node.resource_usage else {}
        resource_usage["pid"] = process_binding.pid
        resource_usage["binding_method"] = process_binding.binding_method
        resource_usage["confidence"] = process_binding.confidence
        resource_usage["child_pids"] = list(process_binding.child_pids)
        node.resource_usage = resource_usage

        enriched_count += 1

    return enriched_count


def _legacy_action_binding(
    node: BehaviorNode,
    db: Session,
) -> ProcessBinding | None:
    action_id = node.entity_keys.get("tool_use_id")
    if not action_id or not action_id.startswith("tw:action:v1:"):
        return None
    action = db.get(AgentAction, action_id)
    if (
        action is None
        or action.session_id != node.session_id
        or not action.process_binding
    ):
        return None
    return ProcessBinding.model_validate(action.process_binding)


def _iter_behavior_nodes(graph):
    """Yield :class:`BehaviorNode` instances from *graph* regardless of shape.

    Supports:
      * a plain iterable of ``BehaviorNode``,
      * ``CausalGraph`` (src/engine/modeling/graph/edges.py), whose
        ``.nodes`` is a ``dict[str, BehaviorNode]``,
      * an object exposing ``.nodes`` as an iterable of ``BehaviorNode``,
      * a networkx-style graph whose ``.nodes(data=True)`` yields
        ``(node_id, {"node": BehaviorNode, ...})`` pairs.
    """
    nodes_attr = getattr(graph, "nodes", None)
    if nodes_attr is None:
        candidates = graph
    else:
        candidates = nodes_attr

    if isinstance(candidates, dict):
        candidates = candidates.values()
    # networkx: calling .nodes(data=True) returns a NodeDataView of (id, data) pairs.
    elif callable(candidates):
        candidates = candidates(data=True)

    for item in candidates:
        if isinstance(item, BehaviorNode):
            yield item
        elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], dict):
            data = item[1]
            node = data.get("node", data.get("data"))
            if isinstance(node, BehaviorNode):
                yield node
        elif isinstance(item, dict):
            node = item.get("node", item.get("data"))
            if isinstance(node, BehaviorNode):
                yield node
