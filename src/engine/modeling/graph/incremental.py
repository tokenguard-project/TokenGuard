"""Incremental extension for the causal behavior graph.

The builder retains raw identity and partition indexes across batches. New
records close over their trace, strong-key, span-link and file-path partitions;
only those records/nodes/edges are rebuilt when the closure is safely bounded.
If the closure exceeds 25% of retained input (or 500 records), or a partial
rebuild cannot preserve graph invariants, the builder returns an explicit full
fallback. The full builder remains the correctness reference used by shadow
verification.

Equivalence is defined over stable first-arrival order. This matters for the
existing trace-collision rule, where the first record owning a strong key keeps
the unsuffixed node id and later traces receive ``@trace_id`` suffixes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.engine.modeling.graph.builder import build_edges, build_graph, build_nodes
from src.engine.modeling.graph.edges import CausalGraph
from src.engine.modeling.graph.nodes import BehaviorNode

# ---------------------------------------------------------------------------
# Record identity (dedup keys)
# ---------------------------------------------------------------------------


def _get_attr(source: Any, name: str, default: Any = None) -> Any:
    """Duck-type attribute (ORM) or key (dict) access — mirrors builder.py."""
    if isinstance(source, dict):
        return source.get(name, default)
    return getattr(source, name, default)


_PARTITION_KEY_ALIASES = {
    "tool_use_id": "tool_use_id",
    "tool.use_id": "tool_use_id",
    "request_id": "request_id",
    "request.id": "request_id",
    "prompt_id": "prompt_id",
    "prompt.id": "prompt_id",
    "file_path": "file_path",
    "file.path": "file_path",
    "trace_id": "trace_id",
}


def _walk_key_values(value: Any):
    if isinstance(value, dict):
        for key, item in value.items():
            canonical = _PARTITION_KEY_ALIASES.get(key)
            if canonical and item not in (None, ""):
                yield canonical, str(item)
            yield from _walk_key_values(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _walk_key_values(item)


def _record_partitions(record: Any, kind: str) -> set[tuple[str, str]]:
    partitions: set[tuple[str, str]] = set()
    trace_id = _get_attr(record, "trace_id")
    if trace_id:
        partitions.add(("trace_id", str(trace_id)))
    for attribute_name in (
        "attributes_json", "resource_attributes_json", "log_body_json", "events_json"
    ):
        partitions.update(_walk_key_values(_get_attr(record, attribute_name) or {}))
    span_id = _get_attr(record, "span_id")
    parent_span_id = _get_attr(record, "parent_span_id")
    if span_id:
        partitions.add(("span_link", str(span_id)))
    if parent_span_id:
        partitions.add(("span_link", str(parent_span_id)))
    if kind == "log":
        event_id = _get_attr(record, "event_id")
        if event_id:
            partitions.add(("event_id", str(event_id)))
        event_sequence = _get_attr(record, "event_sequence")
        if event_sequence is not None:
            # Several log-only node ids fall back to ``kind:event_sequence``.
            # Claude Code restarts the sequence when a session is resumed, so
            # a later trace can collide with an earlier trace even though they
            # share no prompt/request/tool key. Rebuild both owners together
            # so trace suffix allocation remains identical to a full build.
            partitions.add(("event_sequence", str(event_sequence)))
    return partitions


def _raw_reference_ids(spans: list[Any], logs: list[Any]) -> set[str]:
    values: set[str] = set()
    for record in [*spans, *logs]:
        for attribute_name in ("id", "span_id", "event_id", "identity_hash"):
            value = _get_attr(record, attribute_name)
            if value:
                values.add(str(value))
    return values


def _node_in_partitions(
    node: BehaviorNode,
    partitions: set[tuple[str, str]],
    raw_refs: set[str],
) -> bool:
    for key, value in (node.entity_keys or {}).items():
        if (key, str(value)) in partitions:
            return True
    if any(("trace_id", str(trace_id)) in partitions for trace_id in node.trace_ids):
        return True
    if node.primary_span_id and node.primary_span_id in raw_refs:
        return True
    return any(ref.ref_id in raw_refs for ref in node.source_refs)


def _edge_in_partitions(
    edge: Any,
    affected_node_ids: set[str],
    partitions: set[tuple[str, str]],
) -> bool:
    if (
        edge.source_node_id in affected_node_ids
        or edge.target_node_id in affected_node_ids
    ):
        return True
    evidence = set(edge.evidence_keys or ())
    return any(f"{key}:{value}" in evidence for key, value in partitions)


def _span_identity(span: Any) -> tuple:
    """Stable dedup key for an OTel span record.

    ``OtelSpan`` has a DB-level unique constraint on ``(trace_id, span_id)``
    (see ``src/engine/platform/storage/models.py``), so that pair is the
    correct identity — it is stable regardless of whether the record is an
    ORM row or a plain mock dict, and does not depend on a surrogate ``id``
    that mock/test data usually omits.
    """
    return (
        "span",
        str(_get_attr(span, "trace_id") or ""),
        str(_get_attr(span, "span_id") or ""),
    )


def _log_identity(log: Any) -> tuple:
    """Stable dedup key for an OTel log record.

    ``OtelLog`` has a DB-level unique constraint on ``identity_hash``. When
    that field is present (real ORM rows) it is used directly. Mock/test
    data (see ``mock_metadata.py``) is plain dicts that never set
    ``identity_hash`` or a surrogate ``id`` — for those we fall back to a
    content fingerprint (session/trace/sequence/event-name/body/attrs) that
    is stable across repeated feeds of the *same* record but distinguishes
    genuinely different records.
    """
    identity_hash = _get_attr(log, "identity_hash")
    if identity_hash:
        return ("log_hash", str(identity_hash))

    raw_id = _get_attr(log, "id") or _get_attr(log, "log_id")
    if raw_id:
        return ("log_id", str(raw_id))

    attrs = _get_attr(log, "attributes_json") or {}
    body = _get_attr(log, "log_body_json") or {}
    return (
        "log_fp",
        str(_get_attr(log, "session_id") or ""),
        str(_get_attr(log, "trace_id") or ""),
        _get_attr(log, "event_sequence"),
        _get_attr(log, "time_unix_nano"),
        repr(sorted(attrs.items())) if isinstance(attrs, dict) else repr(attrs),
        repr(sorted(body.items())) if isinstance(body, dict) else repr(body),
    )


# ---------------------------------------------------------------------------
# Node content fingerprint (for updated_node_ids diffing)
# ---------------------------------------------------------------------------


def _node_fingerprint(node: BehaviorNode) -> tuple:
    """A stable fingerprint of a node's semantically-relevant fields.

    Two nodes with the same ``node_id`` are considered "updated" between
    graph versions when this fingerprint differs — e.g. a ``log_only`` node
    that got merged into a ``normalized`` node once its matching span
    arrived in a later batch.

    Deliberately excludes nothing that would spuriously flag a node as
    "updated" on a no-op rebuild (rebuilding from the identical accumulated
    record set is idempotent), while catching every field mutation
    documented in ``_merge_nodes`` / ``_merge_span_nodes`` /
    ``_collapse_tool_execution``: ``node_mode``, ``status``,
    ``resource_usage``, ``entity_keys``, ``primary_span_id``, and the
    *count* of ``source_refs`` (a merge always changes this).
    """
    return (
        node.kind,
        node.node_mode,
        node.status,
        node.primary_span_id,
        tuple(sorted(node.entity_keys.items())),
        len(node.source_refs),
        tuple(sorted(node.trace_ids)),
        _resource_usage_fingerprint(node.resource_usage),
        node.confidence,
        node.session_id,
    )


def _resource_usage_fingerprint(resource_usage: dict | None) -> tuple | None:
    if resource_usage is None:
        return None
    if not isinstance(resource_usage, dict):
        return (repr(resource_usage),)
    return tuple(sorted((k, repr(v)) for k, v in resource_usage.items()))


# ---------------------------------------------------------------------------
# Public result type
# ---------------------------------------------------------------------------


@dataclass
class ExtendResult:
    """The delta produced by one :meth:`IncrementalGraphBuilder.extend` call."""

    new_node_ids: list[str] = field(default_factory=list)
    updated_node_ids: list[str] = field(default_factory=list)
    removed_node_ids: list[str] = field(default_factory=list)
    new_edge_ids: list[str] = field(default_factory=list)
    updated_edge_ids: list[str] = field(default_factory=list)
    removed_edge_ids: list[str] = field(default_factory=list)
    changed_edge_endpoint_ids: list[str] = field(default_factory=list)
    graph: CausalGraph | None = None
    build_mode: str = "no_op"
    fallback_reason: str | None = None
    affected_record_count: int = 0


# ---------------------------------------------------------------------------
# IncrementalGraphBuilder
# ---------------------------------------------------------------------------


class IncrementalGraphBuilder:
    """Session-level accumulator that turns batches of new spans/logs into
    graph deltas.

    See the module docstring for the "accumulate-and-diff" design and its
    O(full-history) cost per :meth:`extend` call — this is a deliberate
    correctness-first trade-off, not an oversight.
    """

    def __init__(self, judge: Any | None = None) -> None:
        self._judge = judge
        self._spans: list[Any] = []
        self._logs: list[Any] = []
        self._seen_span_keys: set[tuple] = set()
        self._seen_log_keys: set[tuple] = set()
        self._graph: CausalGraph = CausalGraph()
        self._records: dict[tuple, Any] = {}
        self._record_partitions: dict[tuple, frozenset[tuple[str, str]]] = {}
        self._partition_records: dict[tuple[str, str], set[tuple]] = {}
        self.last_fallback_reason: str | None = None
        self.last_build_mode = "no_op"
        self.last_affected_record_count = 0

    @property
    def graph(self) -> CausalGraph:
        """The current full graph (equivalent to build_graph(all records))."""
        return self._graph

    def extend(self, new_spans: list[Any], new_logs: list[Any]) -> ExtendResult:
        """Append *new_spans*/*new_logs* (deduped) and return the resulting delta.

        Records already seen (by stable identity — see ``_span_identity`` /
        ``_log_identity``) are silently skipped, so feeding the same record
        twice (in the same or a different batch) is a no-op the second time.
        """
        added_any = False
        new_record_keys: list[tuple] = []

        for span in new_spans:
            key = _span_identity(span)
            if key in self._seen_span_keys:
                continue
            self._seen_span_keys.add(key)
            self._spans.append(span)
            self._index_record(key, span, "span")
            new_record_keys.append(key)
            added_any = True

        for log in new_logs:
            key = _log_identity(log)
            if key in self._seen_log_keys:
                continue
            self._seen_log_keys.add(key)
            self._logs.append(log)
            self._index_record(key, log, "log")
            new_record_keys.append(key)
            added_any = True

        if not added_any:
            return ExtendResult(graph=self._graph)

        old_graph = self._graph
        new_graph, mode, fallback_reason, affected_count = self._rebuild(
            new_record_keys
        )

        delta = _diff_graphs(old_graph, new_graph)
        delta.build_mode = mode
        delta.fallback_reason = fallback_reason
        delta.affected_record_count = affected_count
        self._graph = new_graph
        self.last_build_mode = mode
        self.last_fallback_reason = fallback_reason
        self.last_affected_record_count = affected_count
        return delta

    def build_full_graph(self) -> CausalGraph:
        """Build the correctness reference from the retained raw records."""
        return build_graph(self._spans, self._logs, judge=self._judge)

    def adopt_graph(
        self,
        graph: CausalGraph,
        previous_graph: CausalGraph,
        *,
        mode: str,
        fallback_reason: str | None,
    ) -> ExtendResult:
        """Replace the candidate graph with a verified full/shadow result."""
        delta = _diff_graphs(previous_graph, graph)
        delta.build_mode = mode
        delta.fallback_reason = fallback_reason
        delta.affected_record_count = len(self._records)
        self._graph = graph
        self.last_build_mode = mode
        self.last_fallback_reason = fallback_reason
        self.last_affected_record_count = len(self._records)
        return delta

    def _index_record(self, identity: tuple, record: Any, kind: str) -> None:
        partitions = _record_partitions(record, kind)
        self._records[identity] = record
        self._record_partitions[identity] = frozenset(partitions)
        for partition in partitions:
            self._partition_records.setdefault(partition, set()).add(identity)

    def _rebuild(
        self, new_record_keys: list[tuple]
    ) -> tuple[CausalGraph, str, str | None, int]:
        if not self._graph.nodes:
            return (
                build_graph(self._spans, self._logs, judge=self._judge),
                "full",
                "initial_build",
                len(self._records),
            )
        affected = self._affected_record_closure(new_record_keys)
        total = len(self._records)
        limit = min(500, max(1.0, total * 0.25))
        if any(not self._record_partitions[key] for key in new_record_keys):
            reason = "unkeyed_record"
        elif len(affected) > limit:
            reason = "affected_partition_too_large"
        else:
            try:
                graph = self._rebuild_partitions(affected)
                return graph, "incremental", None, len(affected)
            except (KeyError, ValueError, TypeError) as exc:
                reason = f"unsafe_partition:{type(exc).__name__}"
        return (
            build_graph(self._spans, self._logs, judge=self._judge),
            "full_fallback",
            reason,
            len(affected),
        )

    def _affected_record_closure(self, seeds: list[tuple]) -> set[tuple]:
        affected = set(seeds)
        queue = list(seeds)
        while queue:
            identity = queue.pop()
            for partition in self._record_partitions.get(identity, ()):
                for related in self._partition_records.get(partition, ()):
                    if related not in affected:
                        affected.add(related)
                        queue.append(related)
        return affected

    def _rebuild_partitions(self, affected: set[tuple]) -> CausalGraph:
        affected_spans = [
            record for key, record in self._records.items()
            if key in affected and key[0] == "span"
        ]
        affected_logs = [
            record for key, record in self._records.items()
            if key in affected and key[0] != "span"
        ]
        partial_nodes = build_nodes(affected_spans, affected_logs)
        partitions = {
            partition
            for key in affected
            for partition in self._record_partitions.get(key, ())
        }
        raw_refs = _raw_reference_ids(affected_spans, affected_logs)
        affected_node_ids = {
            node_id
            for node_id, node in self._graph.nodes.items()
            if _node_in_partitions(node, partitions, raw_refs)
        }
        affected_node_ids.update(partial_nodes)

        graph = CausalGraph()
        for node_id, node in self._graph.nodes.items():
            if node_id not in affected_node_ids:
                graph.add_node(node)
        for node in partial_nodes.values():
            graph.add_node(node)

        rebuilt_edges = build_edges(graph.nodes, affected_spans, affected_logs)
        for edge in self._graph.edges.values():
            if not _edge_in_partitions(edge, affected_node_ids, partitions):
                graph.add_edge(edge)
        for edge in rebuilt_edges:
            if _edge_in_partitions(edge, affected_node_ids, partitions):
                if edge.edge_id in graph.edges:
                    graph.remove_edge(edge.edge_id)
                graph.add_edge(edge)
        return graph


def extend_graph(
    builder: IncrementalGraphBuilder, new_spans: list[Any], new_logs: list[Any]
) -> ExtendResult:
    """Functional-style wrapper around :meth:`IncrementalGraphBuilder.extend`."""
    return builder.extend(new_spans, new_logs)


# ---------------------------------------------------------------------------
# Diff helpers
# ---------------------------------------------------------------------------


def _diff_graphs(old_graph: CausalGraph, new_graph: CausalGraph) -> ExtendResult:
    old_node_ids = set(old_graph.nodes.keys())
    new_node_ids_set = set(new_graph.nodes.keys())

    new_node_ids = sorted(new_node_ids_set - old_node_ids)
    removed_node_ids = sorted(old_node_ids - new_node_ids_set)

    updated_node_ids = sorted(
        node_id
        for node_id in (new_node_ids_set & old_node_ids)
        if _node_fingerprint(old_graph.nodes[node_id])
        != _node_fingerprint(new_graph.nodes[node_id])
    )

    old_edge_ids = set(old_graph.edges.keys())
    new_edge_ids_set = set(new_graph.edges.keys())

    new_edge_ids = sorted(new_edge_ids_set - old_edge_ids)
    removed_edge_ids = sorted(old_edge_ids - new_edge_ids_set)
    updated_edge_ids = sorted(
        edge_id
        for edge_id in (old_edge_ids & new_edge_ids_set)
        if _edge_fingerprint(old_graph.edges[edge_id])
        != _edge_fingerprint(new_graph.edges[edge_id])
    )
    changed_endpoints: set[str] = set()
    for edge_id in new_edge_ids + updated_edge_ids:
        edge = new_graph.edges[edge_id]
        changed_endpoints.update((edge.source_node_id, edge.target_node_id))
    for edge_id in removed_edge_ids + updated_edge_ids:
        edge = old_graph.edges[edge_id]
        changed_endpoints.update((edge.source_node_id, edge.target_node_id))

    return ExtendResult(
        new_node_ids=new_node_ids,
        updated_node_ids=updated_node_ids,
        removed_node_ids=removed_node_ids,
        new_edge_ids=new_edge_ids,
        updated_edge_ids=updated_edge_ids,
        removed_edge_ids=removed_edge_ids,
        changed_edge_endpoint_ids=sorted(changed_endpoints),
        graph=new_graph,
    )
def _edge_fingerprint(edge) -> tuple:
    return (
        edge.source_node_id,
        edge.target_node_id,
        edge.edge_type,
        edge.source_confidence,
        edge.confidence,
        edge.direction_reason,
        tuple(edge.evidence_keys),
        edge.rule_id,
        edge.session_id,
    )
