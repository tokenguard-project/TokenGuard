"""Persistence layer for the causal behavior graph.

Provides functions to persist and load :class:`BehaviorNode`,
:class:`CausalEdge`, and :class:`CausalGraph` objects via the
SQLAlchemy ORM models :class:`BehaviorNodeRecord` and
:class:`CausalEdgeRecord`.
"""

from __future__ import annotations

from dataclasses import asdict

from sqlalchemy.orm import Session

from src.engine.modeling.graph.edges import CausalEdge, CausalGraph
from src.engine.modeling.graph.nodes import BehaviorNode, SourceRef
from src.engine.platform.storage.models import BehaviorNodeRecord, CausalEdgeRecord

# ---------------------------------------------------------------------------
# Internal helpers — serialization
# ---------------------------------------------------------------------------


def _node_to_record(node: BehaviorNode) -> BehaviorNodeRecord:
    """Convert an in-memory :class:`BehaviorNode` to an ORM record."""
    return BehaviorNodeRecord(
        node_id=node.node_id,
        session_id=node.session_id,
        kind=node.kind,
        node_mode=node.node_mode,
        what=node.what,
        entity_keys=node.entity_keys or None,
        source_refs=[asdict(ref) for ref in node.source_refs] if node.source_refs else None,
        primary_span_id=node.primary_span_id,
        trace_ids=node.trace_ids or None,
        when_start=node.when_start,
        when_end=node.when_end,
        resource_usage=node.resource_usage,
        status=node.status,
        confidence=node.confidence,
    )


def _record_to_node(record: BehaviorNodeRecord) -> BehaviorNode:
    """Convert an ORM :class:`BehaviorNodeRecord` back to a :class:`BehaviorNode`."""
    source_refs_raw = record.source_refs or []
    source_refs = [
        SourceRef(
            ref_type=ref["ref_type"],
            ref_id=ref["ref_id"],
            role=ref.get("role", "primary"),
            join_strategy=ref.get("join_strategy", "deterministic"),
            confidence=ref.get("confidence", 1.0),
        )
        for ref in source_refs_raw
    ]

    return BehaviorNode(
        node_id=record.node_id,
        kind=record.kind,  # type: ignore[arg-type]
        node_mode=record.node_mode,  # type: ignore[arg-type]
        what=record.what or "",
        entity_keys=record.entity_keys or {},
        source_refs=source_refs,
        when_start=record.when_start,
        when_end=record.when_end,
        primary_span_id=record.primary_span_id,
        trace_ids=record.trace_ids or [],
        resource_usage=record.resource_usage,
        status=record.status or "unknown",  # type: ignore[arg-type]
        confidence=record.confidence,
        session_id=record.session_id,
    )


def _edge_to_record(edge: CausalEdge) -> CausalEdgeRecord:
    """Convert an in-memory :class:`CausalEdge` to an ORM record."""
    return CausalEdgeRecord(
        edge_id=edge.edge_id,
        session_id=edge.session_id,
        source_node_id=edge.source_node_id,
        target_node_id=edge.target_node_id,
        edge_type=edge.edge_type,
        source_confidence=edge.source_confidence,
        confidence=edge.confidence,
        direction_reason=edge.direction_reason,
        evidence_keys=edge.evidence_keys or None,
        rule_id=edge.rule_id or None,
    )


def _record_to_edge(record: CausalEdgeRecord) -> CausalEdge:
    """Convert an ORM :class:`CausalEdgeRecord` back to a :class:`CausalEdge`."""
    return CausalEdge(
        edge_id=record.edge_id,
        source_node_id=record.source_node_id,
        target_node_id=record.target_node_id,
        edge_type=record.edge_type,  # type: ignore[arg-type]
        source_confidence=record.source_confidence,  # type: ignore[arg-type]
        confidence=record.confidence,
        direction_reason=record.direction_reason or "",
        evidence_keys=record.evidence_keys or [],
        session_id=record.session_id,
        rule_id=record.rule_id or "",
    )


# ---------------------------------------------------------------------------
# Public API — persist
# ---------------------------------------------------------------------------


def persist_graph(
    db_session: Session,
    nodes: dict[str, BehaviorNode],
    edges: list[CausalEdge],
) -> None:
    """Persist (upsert) a set of nodes and edges into the database.

    Upsert logic: for each node, check if *(session_id, node_id)* already
    exists — update if so, insert if not.  Same for edges with
    *(session_id, edge_id)*.
    """
    # ---- Upsert nodes ----
    for node in nodes.values():
        existing = (
            db_session.query(BehaviorNodeRecord)
            .filter(
                BehaviorNodeRecord.session_id == node.session_id,
                BehaviorNodeRecord.node_id == node.node_id,
            )
            .first()
        )
        if existing is not None:
            # Update all fields on the existing record.
            existing.kind = node.kind
            existing.node_mode = node.node_mode
            existing.what = node.what
            existing.entity_keys = node.entity_keys or None
            existing.source_refs = (
                [asdict(ref) for ref in node.source_refs]
                if node.source_refs
                else None
            )
            existing.primary_span_id = node.primary_span_id
            existing.trace_ids = node.trace_ids or None
            existing.when_start = node.when_start
            existing.when_end = node.when_end
            existing.resource_usage = node.resource_usage
            existing.status = node.status
            existing.confidence = node.confidence
        else:
            db_session.add(_node_to_record(node))

    # ---- Upsert edges ----
    for edge in edges:
        existing = (
            db_session.query(CausalEdgeRecord)
            .filter(
                CausalEdgeRecord.session_id == edge.session_id,
                CausalEdgeRecord.edge_id == edge.edge_id,
            )
            .first()
        )
        if existing is not None:
            existing.source_node_id = edge.source_node_id
            existing.target_node_id = edge.target_node_id
            existing.edge_type = edge.edge_type
            existing.source_confidence = edge.source_confidence
            existing.confidence = edge.confidence
            existing.direction_reason = edge.direction_reason
            existing.evidence_keys = edge.evidence_keys or None
            existing.rule_id = edge.rule_id or None
        else:
            db_session.add(_edge_to_record(edge))

    db_session.flush()


def _update_node_record(record: BehaviorNodeRecord, node: BehaviorNode) -> None:
    fresh = _node_to_record(node)
    for name in (
        "kind", "node_mode", "what", "entity_keys", "source_refs",
        "primary_span_id", "trace_ids", "when_start", "when_end",
        "resource_usage", "status", "confidence",
    ):
        setattr(record, name, getattr(fresh, name))


def _update_edge_record(record: CausalEdgeRecord, edge: CausalEdge) -> None:
    fresh = _edge_to_record(edge)
    for name in (
        "source_node_id", "target_node_id", "edge_type", "source_confidence",
        "confidence", "direction_reason", "evidence_keys", "rule_id",
    ):
        setattr(record, name, getattr(fresh, name))


def replace_session_graph(
    db_session: Session, session_id: str, graph: CausalGraph
) -> None:
    """Replace one session graph using two bulk loads and no per-item SELECT."""
    node_rows = {
        row.node_id: row
        for row in db_session.query(BehaviorNodeRecord)
        .filter_by(session_id=session_id)
        .all()
    }
    edge_rows = {
        row.edge_id: row
        for row in db_session.query(CausalEdgeRecord)
        .filter_by(session_id=session_id)
        .all()
    }
    for edge_id, row in edge_rows.items():
        if edge_id not in graph.edges:
            db_session.delete(row)
    for node_id, row in node_rows.items():
        if node_id not in graph.nodes:
            db_session.delete(row)
    for node_id, node in graph.nodes.items():
        row = node_rows.get(node_id)
        if row is None:
            db_session.add(_node_to_record(node))
        else:
            _update_node_record(row, node)
    for edge_id, edge in graph.edges.items():
        row = edge_rows.get(edge_id)
        if row is None:
            db_session.add(_edge_to_record(edge))
        else:
            _update_edge_record(row, edge)
    db_session.flush()


def apply_graph_delta(
    db_session: Session,
    session_id: str,
    graph: CausalGraph,
    delta,
) -> None:
    """Apply a complete graph delta, deleting references before nodes."""
    node_rows = {
        row.node_id: row
        for row in db_session.query(BehaviorNodeRecord)
        .filter_by(session_id=session_id)
        .all()
    }
    edge_rows = {
        row.edge_id: row
        for row in db_session.query(CausalEdgeRecord)
        .filter_by(session_id=session_id)
        .all()
    }
    removed_nodes = set(delta.removed_node_ids)
    removed_edges = set(delta.removed_edge_ids)
    removed_edges.update(
        edge_id
        for edge_id, row in edge_rows.items()
        if row.source_node_id in removed_nodes or row.target_node_id in removed_nodes
    )
    for edge_id in removed_edges:
        row = edge_rows.get(edge_id)
        if row is not None:
            db_session.delete(row)
    for node_id in removed_nodes:
        row = node_rows.get(node_id)
        if row is not None:
            db_session.delete(row)
    for node_id in set(delta.new_node_ids) | set(delta.updated_node_ids):
        node = graph.nodes.get(node_id)
        if node is None:
            continue
        row = node_rows.get(node_id)
        if row is None:
            db_session.add(_node_to_record(node))
        else:
            _update_node_record(row, node)
    for edge_id in set(delta.new_edge_ids) | set(delta.updated_edge_ids):
        edge = graph.edges.get(edge_id)
        if edge is None:
            continue
        row = edge_rows.get(edge_id)
        if row is None:
            db_session.add(_edge_to_record(edge))
        else:
            _update_edge_record(row, edge)
    db_session.flush()


# ---------------------------------------------------------------------------
# Public API — load
# ---------------------------------------------------------------------------


def load_nodes(db_session: Session, session_id: str) -> list[BehaviorNode]:
    """Load all behavior nodes for *session_id* from the database."""
    records = (
        db_session.query(BehaviorNodeRecord)
        .filter(BehaviorNodeRecord.session_id == session_id)
        .all()
    )
    return [_record_to_node(r) for r in records]


def load_edges(db_session: Session, session_id: str) -> list[CausalEdge]:
    """Load all causal edges for *session_id* from the database."""
    records = (
        db_session.query(CausalEdgeRecord)
        .filter(CausalEdgeRecord.session_id == session_id)
        .all()
    )
    return [_record_to_edge(r) for r in records]


def load_graph(db_session: Session, session_id: str) -> CausalGraph:
    """Reconstruct a full :class:`CausalGraph` for *session_id*.

    Loads all nodes and edges for the session and assembles them into a
    :class:`CausalGraph` instance with adjacency indices populated.
    """
    graph = CausalGraph()

    for node in load_nodes(db_session, session_id):
        try:
            graph.add_node(node)
        except ValueError:
            # Duplicate node_id in DB — keep the first seen.
            pass

    for edge in load_edges(db_session, session_id):
        try:
            graph.add_edge(edge)
        except (ValueError, KeyError):
            # Duplicate edge_id or orphan edge — skip gracefully.
            pass

    return graph
