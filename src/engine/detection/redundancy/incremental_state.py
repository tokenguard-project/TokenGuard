from __future__ import annotations

import copy
import hashlib
import json
import os
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from types import SimpleNamespace

from sqlalchemy import and_, or_

from src.engine.detection.redundancy.realtime.fact_cache import IncrementalFactCache
from src.engine.modeling.graph.incremental import IncrementalGraphBuilder
from src.engine.platform.storage.models import OtelLog, OtelSpan


@dataclass
class SessionAnalysisCache:
    builder: IncrementalGraphBuilder
    fact_cache: IncrementalFactCache
    graph_revision: int = 0
    located_revision: int = 0
    span_cursor: tuple[datetime, str] | None = None
    log_cursor: tuple[datetime, str] | None = None
    direct_cursor: tuple[datetime, str] | None = None
    seen_span_count: int = 0
    seen_log_count: int = 0
    seen_direct_count: int = 0
    source_kind: str = "otel"
    previous_intent_turns: tuple = ()
    previous_candidate_ids: frozenset[str] = frozenset()
    pending_affected_node_ids: set[str] = field(default_factory=set)
    retry_node_ids: set[str] = field(default_factory=set)
    # E-r2 first node id -> evidence digest from the last plan, so a redo
    # arriving later brings its untouched first trip back for judgment.
    previous_premise_rework: dict[str, str] = field(default_factory=dict)
    # A later call's error arriving later brings its untouched execution back.
    previous_repeat_error: dict[str, str] = field(default_factory=dict)
    algorithm_version: str = ""

    def clone(self) -> "SessionAnalysisCache":
        return copy.deepcopy(self)


@dataclass(frozen=True)
class RawDeltaLoad:
    spans: tuple = ()
    logs: tuple = ()
    direct_events: tuple = ()
    cold: bool = False
    span_cursor: tuple[datetime, str] | None = None
    log_cursor: tuple[datetime, str] | None = None
    direct_cursor: tuple[datetime, str] | None = None
    span_count: int = 0
    log_count: int = 0
    direct_count: int = 0


@dataclass(frozen=True)
class GraphIncrementalConfig:
    enabled: bool
    shadow_compare: bool
    shadow_sample_rate: float
    full_rebuild_every: int


@dataclass(frozen=True)
class GraphShadowResult:
    delta: object
    sampled: bool
    mismatch: bool
    used_full_graph: bool
    fallback_reason: str | None
    node_difference_count: int = 0
    edge_difference_count: int = 0


def load_graph_incremental_config() -> GraphIncrementalConfig:
    return GraphIncrementalConfig(
        enabled=os.environ.get("REDUNDANCY_GRAPH_INCREMENTAL_ENABLED", "1") == "1",
        shadow_compare=os.environ.get("REDUNDANCY_GRAPH_SHADOW_COMPARE", "1") == "1",
        shadow_sample_rate=min(
            1.0,
            max(
                0.0,
                float(os.environ.get("REDUNDANCY_GRAPH_SHADOW_SAMPLE_RATE", "0.05")),
            ),
        ),
        full_rebuild_every=max(
            1, int(os.environ.get("REDUNDANCY_GRAPH_FULL_REBUILD_EVERY", "20"))
        ),
    )


def graph_fingerprint(graph) -> str:
    payload = {
        "nodes": [
            (node_id, asdict(graph.nodes[node_id]))
            for node_id in sorted(graph.nodes)
        ],
        "edges": [
            (edge_id, asdict(graph.edges[edge_id]))
            for edge_id in sorted(graph.edges)
        ],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def should_shadow_compare(
    session_id: str,
    revision: int,
    config: GraphIncrementalConfig,
) -> bool:
    if not config.shadow_compare:
        return False
    if revision > 0 and revision % config.full_rebuild_every == 0:
        return True
    digest = hashlib.sha256(f"{session_id}:{revision}".encode("utf-8")).digest()
    sample = int.from_bytes(digest[:8], "big") / float(2**64)
    return sample < config.shadow_sample_rate


def guard_incremental_graph(
    builder: IncrementalGraphBuilder,
    previous_graph,
    delta,
    *,
    session_id: str,
    revision: int,
    config: GraphIncrementalConfig,
    force_full: bool = False,
) -> GraphShadowResult:
    sampled = force_full or should_shadow_compare(session_id, revision, config)
    periodic = revision > 0 and revision % config.full_rebuild_every == 0
    if config.enabled and not sampled and not periodic:
        return GraphShadowResult(delta, False, False, False, delta.fallback_reason)

    full_graph = builder.build_full_graph()
    candidate_graph = builder.graph
    candidate_nodes = set(candidate_graph.nodes)
    full_nodes = set(full_graph.nodes)
    candidate_edges = set(candidate_graph.edges)
    full_edges = set(full_graph.edges)
    node_differences = (
        0
        if candidate_graph is full_graph
        else sum(
            1
            for node_id in candidate_nodes | full_nodes
            if node_id not in candidate_graph.nodes
            or node_id not in full_graph.nodes
            or asdict(candidate_graph.nodes[node_id])
            != asdict(full_graph.nodes[node_id])
        )
    )
    edge_differences = (
        0
        if candidate_graph is full_graph
        else sum(
            1
            for edge_id in candidate_edges | full_edges
            if edge_id not in candidate_graph.edges
            or edge_id not in full_graph.edges
            or asdict(candidate_graph.edges[edge_id])
            != asdict(full_graph.edges[edge_id])
        )
    )
    mismatch = (
        candidate_graph is not full_graph
        and graph_fingerprint(candidate_graph) != graph_fingerprint(full_graph)
    )
    use_full = not config.enabled or mismatch or periodic or force_full
    reason = delta.fallback_reason
    if mismatch:
        reason = "shadow_mismatch"
    elif not config.enabled:
        reason = "incremental_disabled"
    elif periodic:
        reason = "periodic_full_rebuild"
    elif force_full:
        reason = "session_completion"
    guarded_delta = (
        builder.adopt_graph(
            full_graph,
            previous_graph,
            mode="shadow_full" if sampled else "full",
            fallback_reason=reason,
        )
        if use_full
        else delta
    )
    return GraphShadowResult(
        guarded_delta,
        sampled,
        mismatch,
        use_full,
        reason,
        node_differences,
        edge_differences,
    )


def _ordered_query(db, model, session_id: str):
    return (
        db.query(model)
        .filter(model.session_id == session_id)
        .order_by(model.received_at.asc(), model.id.asc())
    )


def _after_cursor(query, model, cursor):
    if cursor is None:
        return query
    received_at, row_id = cursor
    return query.filter(
        or_(
            model.received_at > received_at,
            and_(model.received_at == received_at, model.id > row_id),
        )
    )


def _cursor(rows) -> tuple[datetime, str] | None:
    if not rows:
        return None
    row = rows[-1]
    return row.received_at, row.id


def _snapshot_row(row):
    """Detach an OTel row before it enters a cross-transaction cache."""
    return SimpleNamespace(
        **{
            column.name: copy.deepcopy(getattr(row, column.name))
            for column in row.__table__.columns
        }
    )


def load_raw_delta(db, session_id: str, cache: SessionAnalysisCache | None) -> RawDeltaLoad:
    span_query = _ordered_query(db, OtelSpan, session_id)
    log_query = _ordered_query(db, OtelLog, session_id)
    span_count = span_query.count()
    log_count = log_query.count()
    cold = cache is None
    if cache is not None:
        spans = _after_cursor(span_query, OtelSpan, cache.span_cursor).all()
        logs = _after_cursor(log_query, OtelLog, cache.log_cursor).all()
        if (
            cache.seen_span_count + len(spans) != span_count
            or cache.seen_log_count + len(logs) != log_count
        ):
            cold = True
    if cold:
        spans = span_query.all()
        logs = log_query.all()
    span_cursor = _cursor(spans) if cold else (_cursor(spans) or cache.span_cursor)
    log_cursor = _cursor(logs) if cold else (_cursor(logs) or cache.log_cursor)
    return RawDeltaLoad(
        tuple(_snapshot_row(row) for row in spans),
        tuple(_snapshot_row(row) for row in logs),
        cold=cold,
        span_cursor=span_cursor,
        log_cursor=log_cursor,
        span_count=span_count,
        log_count=log_count,
    )


def load_direct_raw_delta(
    db,
    session_id: str,
    cache: SessionAnalysisCache | None,
) -> RawDeltaLoad:
    """Load the direct-event delta for a session from the shared event table."""
    from src.engine.collection.ingestion.direct_agent_events import DirectAgentEvent
    from src.engine.platform.storage.direct_agent_records import DirectAgentEventRecord
    query = _ordered_query(db, DirectAgentEventRecord, session_id)
    event_count = query.count()
    cold = cache is None
    if cache is not None:
        events = _after_cursor(query, DirectAgentEventRecord, cache.direct_cursor).all()
        if cache.seen_direct_count + len(events) != event_count:
            cold = True
    if cold:
        events = query.all()
    direct_cursor = _cursor(events) if cold else (_cursor(events) or cache.direct_cursor)
    return RawDeltaLoad(
        direct_events=tuple(
            DirectAgentEvent.model_validate(copy.deepcopy(row.raw_json))
            for row in events
        ),
        cold=cold,
        direct_cursor=direct_cursor,
        direct_count=event_count,
    )


@dataclass
class _Entry:
    value: SessionAnalysisCache
    touched_at: float
    leases: int = 0


class SessionAnalysisCacheStore:
    def __init__(
        self,
        *,
        capacity: int | None = None,
        ttl_seconds: float | None = None,
        clock=time.monotonic,
    ) -> None:
        self._capacity = (
            capacity
            if capacity is not None
            else int(os.environ.get("REDUNDANCY_SESSION_CACHE_CAPACITY", "32"))
        )
        self._ttl = (
            ttl_seconds
            if ttl_seconds is not None
            else float(os.environ.get("REDUNDANCY_SESSION_CACHE_TTL_SECONDS", "1800"))
        )
        self._clock = clock
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self._invalidated: set[str] = set()

    def acquire(
        self, session_id: str, *, algorithm_version: str
    ) -> SessionAnalysisCache | None:
        with self._lock:
            self._evict()
            entry = self._entries.get(session_id)
            if session_id in self._invalidated:
                return None
            if entry is None or entry.value.algorithm_version != algorithm_version:
                if entry is not None and entry.leases == 0:
                    self._entries.pop(session_id, None)
                return None
            entry.leases += 1
            entry.touched_at = self._clock()
            self._entries.move_to_end(session_id)
            return entry.value

    def release(self, session_id: str) -> None:
        with self._lock:
            entry = self._entries.get(session_id)
            if entry is not None:
                entry.leases = max(0, entry.leases - 1)
                if entry.leases == 0 and session_id in self._invalidated:
                    self._entries.pop(session_id, None)
                    self._invalidated.discard(session_id)
            self._evict()

    def publish(self, session_id: str, value: SessionAnalysisCache) -> None:
        with self._lock:
            previous = self._entries.get(session_id)
            leases = previous.leases if previous is not None else 0
            self._entries[session_id] = _Entry(value, self._clock(), leases)
            self._invalidated.discard(session_id)
            self._entries.move_to_end(session_id)
            self._evict()

    def discard(self, session_id: str) -> None:
        with self._lock:
            entry = self._entries.get(session_id)
            if entry is not None and entry.leases > 0:
                self._invalidated.add(session_id)
            else:
                self._entries.pop(session_id, None)
                self._invalidated.discard(session_id)

    def _evict(self) -> None:
        now = self._clock()
        for key, entry in list(self._entries.items()):
            if entry.leases == 0 and now - entry.touched_at > self._ttl:
                self._entries.pop(key, None)
        while len(self._entries) > self._capacity:
            victim = next(
                (key for key, entry in self._entries.items() if entry.leases == 0),
                None,
            )
            if victim is None:
                break
            self._entries.pop(victim, None)
