"""Direct-agent graph builder for ordered AgentEvent and Hermes events.

The ordered-event path owns the RQ1 nodes and evidence, with call adaptation
and result fingerprints supplied through DirectGraphContext. The Hermes
DirectAgentEvent build/extend path remains alongside it until step 5. Both
paths produce BehaviorNode and CausalGraph objects without OTel spans.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import ChainMap, defaultdict
from copy import copy, deepcopy
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, Mapping

from src.engine import settings
from src.engine.balance.graph_replay import actions_from_graph
from src.engine.balance.replay import COMPACTION, FILE_READ, ReplayAction
from src.engine.modeling.graph.builder import _set_result_excerpt, _write_content_hash
from src.engine.modeling.graph.edges import (
    CausalEdge,
    CausalGraph,
    SpecEdgeStore,
    EVIDENCE_CONTENT,
    EVIDENCE_KEY,
    EVIDENCE_ORDER,
    SUBKIND_DISPATCH,
    SUBKIND_FEED,
    SUBKIND_ORDER,
    SUBKIND_PAIR,
    SUBKIND_SAME_RETRY,
    SUBKIND_START,
)
from src.engine.modeling.graph.events import AgentEvent
from src.engine.modeling.graph.facts import GraphFacts
from src.engine.modeling.graph.spec_edges import SpecEdgeBuilder
from src.engine.modeling.graph.nodes import (
    BehaviorNode,
    NodeKind,
    NodeMode,
    NodeStatus,
    SourceRef,
)
from src.engine.modeling.observation.actions import AdaptedCall
from src.engine.modeling.observation.background import command_background, poll_target
from src.engine.modeling.observation.call_state import (
    CallState,
    PrefixCallStates,
    _call_state_keys,
    _synthesize_call_state,
    call_states_as_of,
)
from src.engine.modeling.observation.evidence import (
    _adapted_single_path,
    _has_other_control_chars,
    _known_file_content,
    _signature_parameters,
    call_evidence,
    d1_removes_added_lines,
    d1_replaces_prior_new,
    d1_restores_prior_old,
    d1_write_evidence,
    full_file_content_known,
    is_human_message,
    is_user_intent_message,
    normalize_path,
    repeated_poll,
    request_range_map,
    seen_search,
    write_prediction,
)
from src.engine.modeling.observation.records import PendingCall
from src.engine.modeling.observation.request_format import _get, _mapping, _text
from src.engine.modeling.tool_result import (
    TOOL_CALL_CANCELLED,
    tool_result_answer_kind,
    tool_result_async_accepted,
    tool_result_plan_decision,
    tool_result_refusal_comment,
    tool_result_user_answer,
    tool_result_user_text,
)
from src.engine.semantics.results import TOOL_RESULT_FAILURE

if TYPE_CHECKING:
    from src.engine.collection.ingestion.direct_agent_events import DirectAgentEvent

# ── Dialect ───────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class DirectGraphDialect:
    """Naming and identity conventions for one direct source.

    The values are the *only* thing that differs between two direct sources,
    so each keeps its own ids while sharing every causal rule below.
    """

    node_prefix: str
    source_ref_type: str
    tool_call_ref_type: str
    edge_prefix: str

    def node(self, kind: str, identifier: str) -> str:
        if not self.node_prefix:
            return f"{kind}:{identifier}"
        return f"{self.node_prefix}:{kind}:{identifier}"

    def rule(self, name: str) -> str:
        return f"{self.edge_prefix}-{name}"

    def edge(self, digest: str) -> str:
        return f"{self.node_prefix}:edge:{digest}"


@dataclass(frozen=True)
class DirectToolProjection:
    """What the builder needs to know about one projected tool call."""

    raw_tool_name: str
    semantic_label: str
    semantic_target: str | None
    canonical_tool_name: str
    action_command: str | None
    action_identity: str | None


# (tool_name, tool_category, target, event data) → projection.  The facade or
# adapter owns the mapping tables; the builder only consumes the result.
DirectToolProjector = Callable[
    [str, str, "str | None", Mapping[str, Any]], DirectToolProjection
]

# (session_id, run_id, agent_id, raw_tool_call_id) → scoped action key.  The
# key encodes the call's scope so identical raw ids in different agent scopes
# stay distinct; the format is the caller's, so the ids do not change.
ScopedActionKey = Callable[[str, str, "str | None", str], str]


@dataclass(frozen=True)
class DirectGraphContext:
    """The product boundary.

    Everything product-specific reaches the builder through here: how names
    are formed (:class:`DirectGraphDialect`), how a tool call is projected, and
    how a raw tool call becomes a scoped action key.  The scoped key belongs to
    the caller because each source keeps its own historical id format.
    """

    dialect: DirectGraphDialect
    project_tool: DirectToolProjector
    scoped_action_key: ScopedActionKey
    adapt_call: Callable[[Any, AgentEvent | None], AdaptedCall] | None = None
    result_fingerprint: Callable[[str], str] | None = None


# ── Node ids per event type ───────────────────────────────────────────────────

_NODE_KIND_BY_EVENT_TYPE: dict[str, str] = {
    "user_prompt": "prompt",
    "context_assembled": "context",
    "model_call": "llm",
    "turn_end": "turn-end",
    "compaction": "compaction",
    "retry_or_loop": "retry",
    "agent_run": "agent-run",
    "exec_process": "exec",
    "file_change": "filechange",
}

_DEFAULT_NODE_KIND = "lifecycle"


def _iso_to_ns(value: str | None) -> float:
    """Convert ISO8601 string to nanosecond float (OTel convention)."""
    if not value:
        return 0.0
    try:
        normalized = value.replace("Z", "+00:00")
        dt = datetime.fromisoformat(normalized)
        return dt.timestamp() * 1e9
    except (ValueError, TypeError):
        return 0.0


def _event_status(value: str) -> NodeStatus:
    if value == "ok":
        return "completed"
    if value == "error":
        return "failed"
    if value == "cancelled":
        return "blocked"
    return "unknown"


def _make_source_ref(
    context: DirectGraphContext,
    event_id: str,
    role: str = "primary",
    confidence: float = 1.0,
) -> SourceRef:
    return SourceRef(
        ref_type=context.dialect.source_ref_type,
        ref_id=event_id,
        role=role,
        join_strategy="deterministic",
        confidence=confidence,
    )


def _make_tool_call_source_ref(
    context: DirectGraphContext, raw_tool_call_id: str
) -> SourceRef:
    return SourceRef(
        ref_type=context.dialect.tool_call_ref_type,
        ref_id=raw_tool_call_id,
        role="supplementary",
        join_strategy="deterministic",
        confidence=1.0,
    )


def _index_tool_call_provenance(
    context: DirectGraphContext,
    nodes: list[BehaviorNode],
) -> dict[tuple[str, str], dict[NodeKind, list[BehaviorNode]]]:
    index: dict[
        tuple[str, str],
        dict[NodeKind, list[BehaviorNode]],
    ] = {}
    for node in nodes:
        if node.kind not in {"tool_execution", "tool_result"}:
            continue
        for source in node.source_refs:
            if source.ref_type != context.dialect.tool_call_ref_type:
                continue
            candidates = index.setdefault(
                (node.session_id, source.ref_id),
                {},
            )
            candidates.setdefault(node.kind, []).append(node)
    return index


def parse_subagent_parent_tool_call_id(run_id: str) -> str | None:
    """Return the parent tool_call_id of a subagent run id, if it encodes one."""
    if "::sub::" in run_id:
        return run_id.rsplit("::sub::", 1)[-1]
    return None


@dataclass(frozen=True)
class ProjectedPrefix:
    """The observed prefix plus one temporary, not-yet-executed call."""

    graph: CausalGraph
    rule1_state: tuple[ReplayAction, ...]
    prefix_hash: str
    pending_call: AdaptedCall
    pending_node_id: str


@dataclass
class _ConfirmedPrefixSnapshot:
    """Private, incrementally advanced state used only by isolated projections."""

    builder: "DirectAgentGraphBuilder"
    graph: CausalGraph
    prefix_states: PrefixCallStates
    latest_user_prompt_id: str | None
    frontier: tuple[str, ...]
    rule1_state: tuple[ReplayAction, ...]
    prefix_hash_state: Any
    prefix_hash: str
    event_count: int
    config_key: tuple[Any, ...]
    known_cwd: str | None
    known_records: list[dict[str, Any]]
    known_versions: dict[str, dict[str, Any]]
    known_resets: list[tuple[int, ...]]
    feedback_latest: dict[str, list[str]]
    feedback_statuses: dict[str, set[str]]
    feedback_first_failure: dict[str, str]
    feedback_histories: dict[str, list[tuple[float, AgentEvent]]]


class _ReadOnlyObjectView:
    """Expose query methods of an index without exposing its mutators."""

    __slots__ = ("_target", "_blocked")

    def __init__(self, target: Any, blocked: tuple[str, ...]) -> None:
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_blocked", frozenset(blocked))

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or name in self._blocked:
            raise AttributeError(name)
        value = getattr(object.__getattribute__(self, "_target"), name)
        if not callable(value):
            return deepcopy(value)

        def query(*args, **kwargs):
            return deepcopy(value(*args, **kwargs))

        return query

    def __setattr__(self, name: str, value: Any) -> None:
        raise TypeError("projected graph facts are read-only")


class _ReadOnlyFactsView:
    """A distinct, non-mutating facts facade for a projected graph.

    Query execution uses a shallow GraphFacts fork, so lazy query caches never
    land on the confirmed snapshot.  Append-only indexes are shared internally
    but are exposed through query-only facades.
    """

    __slots__ = ("_facts", "events", "adapted", "resources", "runs", "run_events")

    def __init__(self, facts: GraphFacts) -> None:
        fork = copy(facts)
        # These fields are lazily materialized by query methods.  Give the
        # projection its own containers so querying it cannot warm the base.
        for name in ("_named_source_index", "_script_sources", "_session_polls"):
            if hasattr(fork, name):
                value = getattr(fork, name)
                setattr(fork, name, None if value is None else deepcopy(value))
        object.__setattr__(self, "_facts", fork)
        object.__setattr__(self, "events", tuple(fork.events))
        object.__setattr__(self, "adapted", MappingProxyType(dict(fork.adapted)))
        object.__setattr__(self, "resources", _ReadOnlyObjectView(
            fork.resources, ("add", "add_alias")))
        object.__setattr__(self, "runs", _ReadOnlyObjectView(fork.runs, ("touch",)))
        object.__setattr__(self, "run_events", _ReadOnlyObjectView(fork.run_events, ("add",)))

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or name == "observe":
            raise AttributeError(name)
        value = getattr(object.__getattribute__(self, "_facts"), name)
        if not callable(value):
            return deepcopy(value)

        def query(*args, **kwargs):
            return deepcopy(value(*args, **kwargs))

        return query

    def __setattr__(self, name: str, value: Any) -> None:
        raise TypeError("projected graph facts are read-only")


def _copy_edge(edge: CausalEdge) -> CausalEdge:
    return replace(
        edge,
        evidence_keys=list(edge.evidence_keys),
        attributes=deepcopy(edge.attributes),
    )


class _IsolatedSpecEdgeStore(SpecEdgeStore):
    """A writable overlay whose reads never expose cached edge objects."""

    def in_edges(self, node_id: str, edge_type=None, subkind=None) -> list[CausalEdge]:
        return [_copy_edge(edge) for edge in super().in_edges(node_id, edge_type, subkind)]

    def out_edges(self, node_id: str, edge_type=None, subkind=None) -> list[CausalEdge]:
        return [_copy_edge(edge) for edge in super().out_edges(node_id, edge_type, subkind)]

    def __iter__(self):
        for edge in super().__iter__():
            yield _copy_edge(edge)


def _source_ref(event: AgentEvent) -> list[SourceRef]:
    refs = [SourceRef(ref_type="jsonl", ref_id=event.event_id)]
    if event.source_ref.get("silent_reply") is True:
        refs.append(SourceRef(ref_type="silent_reply", ref_id=event.event_id, role="supplementary"))
    return refs


def _call_node_id(trace_id: str, call_id: str) -> str:
    return f"tool-execution:{trace_id}:{call_id}"


def _result_node_id(trace_id: str, event_id: str) -> str:
    return f"tool-result:{trace_id}:{event_id}"


def _prompt_node_id(trace_id: str, event_id: str) -> str:
    return f"prompt:{trace_id}:{event_id}"


def _json_detail(value: Any) -> str:
    try:
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
    except (TypeError, ValueError):
        return json.dumps(str(value), ensure_ascii=False)


def _call_entity_keys(adapted: AdaptedCall) -> dict[str, str]:
    call = adapted.call
    call_id = str(_get(call, "call_id") or "")
    original_call_id = _text(_get(call, "original_call_id"))
    name = (
        adapted.tool_action.tool_name or _text(_get(call, "tool_name_raw")) or "unknown"
    )
    keys = {
        "trace_id": str(_get(call, "trace_id") or ""),
        "session_id": str(_get(call, "trace_id") or ""),
        "call_id": call_id,
        "tool_use_id": f"{_get(call, 'trace_id')}:{call_id}",
        "tool_name": name,
        "operation": adapted.operation,
        "evidence_protocol": "rq1-v1",
        "call_background": str(command_background(adapted.parameters)).lower(),
        "action_detail": _json_detail(adapted.parameters),
        "request_signature": hashlib.sha256(_json_detail({
            "tool_name": _get(call, "tool_name_raw"), "parameters": _signature_parameters(adapted),
            "cwd": adapted.cwd, "path_platform": adapted.path_platform,
        }).encode("utf-8")).hexdigest(),
    }
    if adapted.provider:
        keys["provider"] = adapted.provider
    if adapted.registered_action:
        keys["registered_action"] = adapted.registered_action
    raw_name = _text(_get(call, "tool_name_raw"))
    if raw_name:
        keys["raw_tool_name"] = raw_name
    keys["argument_status"] = adapted.parameter_status
    for key, value in adapted.extra_facts:
        if value is not None and value != "":
            keys[key] = value
    if not adapted.request_complete:
        # An incomplete export never names the same request as another call (A1).
        del keys["request_signature"]
        keys["request_complete"] = "false"
    evidence = call_evidence(adapted)
    keys["evidence_change"] = evidence.change
    keys["evidence_read_paths"] = json.dumps(
        None if evidence.read_paths is None else [normalize_path(path, adapted.cwd) for path in evidence.read_paths],
        ensure_ascii=False,
    )
    if evidence.observation is not None:
        keys["evidence_observation"] = evidence.observation
    if evidence.observation == "file_read":
        keys["evidence_request_ranges"] = json.dumps(request_range_map(adapted), sort_keys=True)
    if adapted.parameter_status == "valid":
        content_hash = _write_content_hash(name, adapted.parameters)
        if content_hash is not None:
            keys["write_content_hash"] = content_hash
    optional = {
        "source_family": adapted.family or None,
        "original_call_id": original_call_id,
        "tool_input_hash": adapted.tool_action.tool_input_hash,
        "action_identity": adapted.tool_action.action_identity,
        "action_command": adapted.tool_action.command,
        "cwd": adapted.cwd,
        "path_platform": adapted.path_platform,
    }
    keys.update(
        {key: str(value) for key, value in optional.items() if value is not None}
    )
    parameters = _mapping(adapted.parameters)
    if parameters is not None:
        for key in ("file_path", "notebook_path"):
            value = parameters.get(key)
            if isinstance(value, str) and value:
                keys[key] = normalize_path(value, adapted.cwd)
    from types import SimpleNamespace  # noqa: PLC0415
    from src.engine.detection.redundancy.e_kinds import action_kind, deleted_paths  # noqa: PLC0415

    node = SimpleNamespace(kind="tool_execution", entity_keys=keys)
    if action_kind(node) == "delete":
        paths = deleted_paths(node)
        if paths:
            # Removing a resource writes that path and everything below it.
            keys["resource_delete_writes"] = json.dumps(
                [normalize_path(path, adapted.cwd) for path in paths], ensure_ascii=False,
            )
    if adapted.write_targets and (adapted.operation == "patch" or len(adapted.write_targets) > 1):
        # Certain writes, unlike product ``touched_file_paths`` (named, maybe
        # rewritten). A multi-file patch has no single ``file_path``, so the
        # single-file write pairings (B.1, D.3) never see it.
        keys["write_paths"] = json.dumps(
            [normalize_path(path, adapted.cwd) for path in adapted.write_targets], ensure_ascii=False,
        )
        if len(adapted.write_targets) > 1:
            return keys
    if adapted.shell_read is not None:
        # A shell read is still a Bash call to shared detectors; its files
        # live only in the evidence keys.
        return keys
    targets = adapted.read_targets or adapted.write_targets or ()
    if targets and not any(key in keys for key in ("file_path", "notebook_path")):
        keys["file_path"] = normalize_path(targets[0], adapted.cwd)
    return keys


def _node_time(index: int) -> float:
    return float(index)


def _trigger_labels(source_kind: str, target_kind: str) -> tuple[str, str]:
    """Return ``(subkind, evidence)`` for a trigger edge from its endpoint kinds.

    Dispatch can only carry ``order`` evidence right now: events do not have
    a ``reply`` yet (it appears only after the read layer merges).

    The fallback row is not in the spec.  When a reply without text produces
    no node, its result connects straight to the next call; those edges must
    stay because the model judge reads them as the context chain, and
    dropping them would change the request bytes.  This is a known deviation
    from the spec signature; most of them disappear once the read layer adds
    text-less replies.
    """
    if source_kind == "prompt" and target_kind == "llm_decision":
        return SUBKIND_START, EVIDENCE_KEY
    if source_kind == "llm_decision" and target_kind == "tool_execution":
        return SUBKIND_DISPATCH, EVIDENCE_ORDER
    if source_kind == "tool_execution" and target_kind == "tool_result":
        return SUBKIND_PAIR, EVIDENCE_KEY
    if source_kind == "tool_result" and target_kind == "llm_decision":
        return SUBKIND_FEED, EVIDENCE_ORDER
    return SUBKIND_ORDER, EVIDENCE_ORDER


def _add_trigger(
    graph: CausalGraph,
    *,
    source_node_id: str,
    target_node_id: str,
    edge_id: str,
    session_id: str,
    reason: str,
    evidence_keys: tuple[str, ...] = (),
) -> None:
    source = graph.nodes.get(source_node_id)
    target = graph.nodes.get(target_node_id)
    if source is None or target is None:
        return
    subkind, evidence = _trigger_labels(source.kind, target.kind)
    graph.add_edge(
        CausalEdge(
            edge_id=edge_id,
            source_node_id=source_node_id,
            target_node_id=target_node_id,
            edge_type="trigger",
            source_confidence="deterministic",
            confidence=1.0,
            direction_reason=reason,
            evidence_keys=list(evidence_keys),
            session_id=session_id,
            subkind=subkind,
            evidence=evidence,
        )
    )


# ── Builder ───────────────────────────────────────────────────────────────────


class DirectAgentGraphBuilder:
    """Builds a CausalGraph from direct-agent events for one dialect.

    Use::

        builder = DirectAgentGraphBuilder(context)
        graph = builder.build(events)
    """

    def __init__(
        self, context: DirectGraphContext, session_id: str = "",
        message_units: Mapping[str, str] | None = None,
        *, cache_call_facts: bool = False,
    ) -> None:
        self.context = context
        self.session_id = session_id
        self._events: list[DirectAgentEvent] = []
        # message_units maps an event id to the agent-message unit it belongs to;
        # without one no event is attributed to a message.
        self.observed_events: list[AgentEvent] = []
        self._event_ids: set[str] = set()
        self._observed_call_ids: set[str] = set()
        self._last_order_key: tuple[int, ...] | None = None
        self._calls_by_id = {}
        # Adaptation and request-derived keys are computed once per arrived call.
        self._adapted = {}
        self._request_keys: dict[str, dict[str, str]] = {}
        self._message_units: Mapping[str, str] = {} if message_units is None else message_units
        self._evidence_cache: dict[str, Any] = {}
        # One raw call_facts result per confirmed call, keyed by its exact
        # inputs.  Only add_known_premise_facts reads it; history-dependent
        # reconstruction and final graphs are never cached here.
        self._call_facts_cache: dict[str, tuple[tuple, dict[str, Any]]] | None = (
            {} if cache_call_facts else None
        )
        # Optional read-only view of another (confirmed) builder's raw facts,
        # consulted by private projections.  Never written, evicted or mutated;
        # hits are copied before any history-dependent evidence is attached.
        self._call_facts_source: Mapping[str, tuple[tuple, dict[str, Any]]] | None = None
        self.facts = GraphFacts(self.observed_events, self._adapted)
        self._spec_edges = SpecEdgeStore()
        self._spec_builder = SpecEdgeBuilder(
            self.facts, self.context.dialect, self.session_id, _call_entity_keys)
        self._confirmed_projection: _ConfirmedPrefixSnapshot | None = None

    def extend(self, events: list[DirectAgentEvent]) -> CausalGraph:
        """Add *events* and return the rebuilt full graph."""
        self._events.extend(events)
        return self.build(self._events)

    def build(self, events: list[DirectAgentEvent] | None = None) -> CausalGraph:
        """Build a CausalGraph from the given (or accumulated) events."""
        if events is None:
            events = self._events

        graph = CausalGraph()
        if not events:
            return graph

        nodes = build_nodes(self.context, events)
        for n in nodes:
            graph.add_node(n)

        edges = build_edges(self.context, events, nodes)
        for e in edges:
            try:
                graph.add_edge(e)
            except ValueError:
                # Duplicate edge — can happen when per-run and cross-agent
                # sections both attempt to create the same edge
                pass

        return graph

    def register_call(self, call: PendingCall) -> None:
        self._calls_by_id[call.call_id] = call

    def project_isolated(
        self, call: PendingCall, request_event: AgentEvent | None = None,
    ) -> ProjectedPrefix:
        """Project one pending call over an incremental private prefix.

        Confirmed events are mirrored once.  The ordinary online delta (one
        completed call followed by the next prediction) updates that mirror
        directly; semantic corner cases atomically replace it with an exact
        full replay.  Pending adaptation and every returned mutable container
        remain private to this invocation.
        """

        # Rejecting an already-confirmed id must not partially advance or
        # contaminate the private snapshot.
        if call.call_id in self._observed_call_ids:
            raise ValueError(f"call {call.call_id!r} is already in the observed prefix")
        snapshot = self._sync_confirmed_projection()
        return self._project_from_snapshot(snapshot, call, request_event)

    @staticmethod
    def _json_config(value: Any) -> str:
        try:
            return json.dumps(value, ensure_ascii=False, sort_keys=True, default=repr)
        except (TypeError, ValueError, RecursionError):
            return repr(value)

    def _projection_config_key(self) -> tuple[Any, ...]:
        trace = getattr(self, "trace", None)
        cwd = getattr(trace, "cwd", getattr(self, "known_premise_cwd", None))
        schema = getattr(
            trace, "tool_schema", getattr(self, "known_premise_schema", None))
        return (
            cwd,
            self._json_config(schema),
            self._json_config(dict(self._message_units)),
            tuple((name, settings.enabled(name)) for name in settings.READINGS),
        )

    @staticmethod
    def _prefix_hash_item(event: AgentEvent) -> bytes:
        visible = {
            "order_key": event.order_key,
            "kind": event.kind,
            "role": event.role,
            "origin": event.origin,
            "content": event.content,
            "call_id": event.call_id,
            "tool_name_raw": event.tool_name_raw,
            "arguments_raw": event.arguments_raw,
            "argument_status": event.argument_status,
            "status": event.status,
            "result_status": event.result_status,
        }
        return json.dumps(
            visible, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")

    @classmethod
    def _new_prefix_hash_state(cls, events: list[AgentEvent]):
        state = hashlib.sha256()
        state.update(b"[")
        for index, event in enumerate(events):
            if index:
                state.update(b",")
            state.update(cls._prefix_hash_item(event))
        return state

    @staticmethod
    def _finish_prefix_hash(state: Any) -> str:
        finished = state.copy()
        finished.update(b"]")
        return finished.hexdigest()

    def _copy_projection_config(self, target: "DirectAgentGraphBuilder") -> None:
        for attribute in ("known_premise_schema", "known_premise_cwd", "trace"):
            if hasattr(self, attribute):
                setattr(target, attribute, getattr(self, attribute))

    def _rebuild_confirmed_projection(
        self, config_key: tuple[Any, ...], *, reuse_adapted: bool = True,
    ) -> _ConfirmedPrefixSnapshot:
        shadow = DirectAgentGraphBuilder(
            self.context,
            session_id=self.session_id,
            message_units=self._message_units,
            cache_call_facts=True,
        )
        self._copy_projection_config(shadow)
        shadow._call_facts_source = self._call_facts_cache
        for event in self.observed_events:
            if event.kind == "tool_call" and event.call_id:
                registered = self._calls_by_id.get(event.call_id)
                if registered is not None:
                    shadow.register_call(registered)
                # Confirmed calls were already adapted by the live builder.
                # Reusing the immutable AdaptedCall avoids invoking adapters
                # during projection while keeping the mirror's table private.
                adapted = self._adapted.get(event.call_id)
                if reuse_adapted and adapted is not None:
                    shadow._adapted[event.call_id] = adapted
            shadow.observe(event)
        prefix_states = PrefixCallStates(shadow.observed_events)
        graph, latest_prompt, frontier = shadow._build_observed_graph(
            prefix_states=prefix_states)
        states = prefix_states.states
        rule1_state = shadow._rule1_state(graph, states)
        hash_state = self._new_prefix_hash_state(shadow.observed_events)
        latest, statuses, first_failure, histories = shadow._feedback_state()
        from src.engine.modeling.graph.known_premise import ishuman

        cwd = config_key[0]
        known_records: list[dict[str, Any]] = []
        known_versions: dict[str, dict[str, Any]] = {}
        known_resets: list[tuple[int, ...]] = []
        for event in shadow.observed_events:
            if event.kind in ("context_reset", "context_trim") or ishuman(asdict(event)):
                known_resets.append(event.order_key)
            if event.kind != "tool_call" or not event.call_id:
                continue
            node = graph.nodes.get(shadow.context.dialect.node(
                "tool-execution", f"{shadow.session_id}:{event.call_id}"))
            if node is None:
                continue
            encoded = node.entity_keys.get("known_premise_facts")
            if not encoded:
                continue
            try:
                record = json.loads(encoded)
            except (TypeError, ValueError):
                continue
            for key in ("request_at", "completed_at", "state_at"):
                if isinstance(record.get(key), list):
                    record[key] = tuple(record[key])
            known_records.append(record)
            paths = record.get("resource_key") or ()
            if len(paths) == 1 and record.get("content_version") is not None:
                known_versions[paths[0]] = record
            if record.get("cwd_transition"):
                cwd = record.get("next_cwd") or cwd
        return _ConfirmedPrefixSnapshot(
            builder=shadow,
            graph=graph,
            prefix_states=prefix_states,
            latest_user_prompt_id=latest_prompt,
            frontier=frontier,
            rule1_state=rule1_state,
            prefix_hash_state=hash_state,
            prefix_hash=self._finish_prefix_hash(hash_state),
            event_count=len(self.observed_events),
            config_key=config_key,
            known_cwd=cwd,
            known_records=known_records,
            known_versions=known_versions,
            known_resets=known_resets,
            feedback_latest=latest,
            feedback_statuses=statuses,
            feedback_first_failure=first_failure,
            feedback_histories=histories,
        )

    def _feedback_state(self):
        latest: dict[str, list[str]] = {}
        statuses: dict[str, set[str]] = {}
        first_failure: dict[str, str] = {}
        histories: dict[str, list[tuple[float, AgentEvent]]] = {}
        for index, event in enumerate(self.observed_events):
            if is_human_message(event) or (
                event.kind == "tool_result"
                and tool_result_user_text(event.content or "")
            ):
                latest.clear()
            if event.kind == "tool_call" and event.call_id:
                signature = self._call_keys(event.call_id).get("request_signature")
                if signature:
                    latest.setdefault(signature, []).append(event.call_id)
            elif event.kind == "tool_result" and event.call_id:
                histories.setdefault(event.call_id, []).append((float(index), event))
                if (TOOL_CALL_CANCELLED.search(event.content or "")
                        or event.status not in {"success", "error"}):
                    continue
                statuses.setdefault(event.call_id, set()).add(event.status)
                if event.status == "error":
                    first_failure.setdefault(
                        event.call_id,
                        self.context.dialect.node(
                            "tool-result", f"{self.session_id}:{event.event_id}"),
                    )
        return latest, statuses, first_failure, histories

    @staticmethod
    def _known_record_safe_for_delta(record: dict[str, Any]) -> bool:
        return bool(
            record.get("record_failed") is False
            and not record.get("cwd_transition")
        )

    def _prepare_fast_delta(
        self,
        snapshot: _ConfirmedPrefixSnapshot,
        delta: list[AgentEvent],
    ) -> dict[str, dict[str, Any]] | None:
        """Return final known-premise records for the ordinary online delta."""
        if not delta or any(event.kind not in {"tool_call", "tool_result"}
                            for event in delta):
            return None
        calls = [event for event in delta if event.kind == "tool_call"]
        call_names = {
            event.call_id: event.tool_name_raw
            for event in calls if event.call_id is not None
        }
        results: dict[str, list[AgentEvent]] = {}
        for event in delta:
            if event.batch_id is not None or event.source_ref.get("call_completions"):
                return None
            if event.kind == "tool_result":
                if (not event.call_id or event.status != "success"
                        or event.result_status != "complete"
                        or TOOL_CALL_CANCELLED.search(event.content or "")
                        or TOOL_RESULT_FAILURE.search(event.content or "")
                        or tool_result_user_text(event.content or "")
                        or tool_result_user_answer(
                            event.content or "", call_names.get(event.call_id))
                        or tool_result_plan_decision(event.content or "") is not None
                        or tool_result_refusal_comment(event.content or "")
                        or tool_result_async_accepted(
                            event.content or "", call_names.get(event.call_id))):
                    return None
                results.setdefault(event.call_id, []).append(event)
        if not calls or any(
            not event.call_id or len(results.get(event.call_id, ())) != 1
            for event in calls
        ):
            return None
        if set(results) != {event.call_id for event in calls}:
            return None
        if any(command_background(
            self._adapted[event.call_id].parameters
        ) for event in calls if event.call_id):
            return None

        from src.engine.modeling.graph.known_premise import _cached_call_facts, _stable

        prepared: dict[str, dict[str, Any]] = {}
        current_cwd = snapshot.known_cwd
        sim_records = list(snapshot.known_records)
        sim_versions = dict(snapshot.known_versions)
        scratch: dict[str, tuple[tuple, dict[str, Any]]] = {}
        for event in calls:
            assert event.call_id is not None
            request = asdict(event)
            indexed = self._calls_by_id.get(event.call_id)
            if indexed is not None:
                for field in ("tool_name_raw", "arguments", "arguments_raw"):
                    if request.get(field) is None:
                        request[field] = getattr(indexed, field, None)
            paired = results[event.call_id]
            facts = _cached_call_facts(
                scratch,
                event.call_id,
                request,
                [asdict(result) for result in paired],
                current_cwd,
                source=self._call_facts_cache,
            )
            if not self._known_record_safe_for_delta(facts):
                return None
            result_nodes = [
                self.context.dialect.node(
                    "tool-result", f"{self.session_id}:{result.event_id}")
                for result in paired
            ]
            facts.update(
                request_at=event.order_key,
                completed_at=max(result.order_key for result in paired),
                batch_id=event.batch_id,
                node_id=self.context.dialect.node(
                    "tool-execution", f"{self.session_id}:{event.call_id}"),
                result_nodes=result_nodes,
            )
            facts["state_at"] = facts["completed_at"]
            facts["evidence_node"] = result_nodes[-1]
            paths = facts.get("resource_key") or ()
            if (
                len(paths) == 1
                and facts.get("content_version") is None
                and facts.get("record_failed") is False
                and facts.get("changes")
                and paths[0] in sim_versions
            ):
                path = paths[0]
                prior = sim_versions[path]
                if _stable(prior, facts, sim_records, snapshot.known_resets, resource=path):
                    text = prior["content_version"]
                    for old, new in facts["changes"]:
                        count = text.count(old) if old else 0
                        replace_all = (
                            facts["arguments"].get("replace_all") is True
                            or facts["arguments"].get("replaceAll") is True
                        )
                        if count != 1 and not (replace_all and count > 0):
                            break
                        text = text.replace(old, new, -1 if replace_all else 1)
                    else:
                        facts["content_version"] = text
                        facts["complete"] = True
                        facts["total_lines"] = len(text.splitlines())
            sim_records.append(facts)
            if len(paths) == 1 and facts.get("content_version") is not None:
                sim_versions[paths[0]] = facts
            prepared[event.call_id] = facts
        return prepared

    def _sync_confirmed_projection(self) -> _ConfirmedPrefixSnapshot:
        config_key = self._projection_config_key()
        snapshot = self._confirmed_projection
        if (snapshot is None or snapshot.config_key != config_key
                or snapshot.event_count > len(self.observed_events)):
            snapshot = self._rebuild_confirmed_projection(
                config_key,
                reuse_adapted=(snapshot is None),
            )
            self._confirmed_projection = snapshot
            return snapshot
        if snapshot.event_count == len(self.observed_events):
            return snapshot

        delta = self.observed_events[snapshot.event_count:]
        prepared = self._prepare_fast_delta(snapshot, delta)
        if prepared is None:
            snapshot = self._rebuild_confirmed_projection(config_key)
            self._confirmed_projection = snapshot
            return snapshot

        shadow = snapshot.builder
        start = snapshot.event_count
        for event in delta:
            if event.kind == "tool_call" and event.call_id:
                registered = self._calls_by_id.get(event.call_id)
                if registered is not None:
                    shadow.register_call(registered)
                shadow._adapted[event.call_id] = self._adapted[event.call_id]
            shadow.observe(event)
        for offset, event in enumerate(delta):
            self._append_fast_event(snapshot, event, start + offset)
            if start + offset:
                snapshot.prefix_hash_state.update(b",")
            snapshot.prefix_hash_state.update(self._prefix_hash_item(event))
        snapshot.prefix_states.advance_to(len(shadow.observed_events))
        self._attach_fast_known_records(snapshot, prepared)
        snapshot.rule1_state += self._fast_rule1_actions(
            snapshot, tuple(prepared))
        snapshot.prefix_hash = self._finish_prefix_hash(snapshot.prefix_hash_state)
        snapshot.event_count = len(self.observed_events)
        return snapshot

    def _fast_rule1_actions(
        self,
        snapshot: _ConfirmedPrefixSnapshot,
        call_ids: tuple[str, ...],
    ) -> tuple[ReplayAction, ...]:
        """Derive Rule 1 actions only for newly completed occurrences."""
        mini = CausalGraph()
        wanted = set(call_ids)
        for node in snapshot.graph.nodes.values():
            call_id = node.entity_keys.get("call_id")
            if (node.kind == "prompt"
                    and node.entity_keys.get("intent_source") == "user_prompt"):
                mini.add_node(node)
            elif call_id in wanted and node.kind in {
                "tool_execution", "tool_result",
            }:
                mini.add_node(node)
        actions = actions_from_graph(mini)
        states = snapshot.prefix_states.states
        projected: list[ReplayAction] = []
        for action in actions:
            raw_id = action.action_id.removeprefix(f"{self.session_id}:")
            outcome = states.get(raw_id)
            if (outcome is None or outcome.background
                    or outcome.execution_ended_at is None
                    or outcome.status not in {"success", "error"}):
                continue
            projected.append(replace(
                action,
                truth_deletable=None,
                terminal_event=(
                    "tool_result:"
                    + ("completed" if outcome.status == "success" else "failed")
                ),
                observable=(outcome.status == "success"
                            if action.subtype == FILE_READ else True),
            ))
        return tuple(projected)

    def _feedback_request(
        self,
        snapshot: _ConfirmedPrefixSnapshot,
        graph: CausalGraph,
        call_id: str,
        keys: Mapping[str, str],
        *,
        remember: bool,
    ) -> None:
        signature = keys.get("request_signature")
        if not signature:
            return
        prior = next((
            item
            for item in reversed(snapshot.feedback_latest.get(signature, ()))
            if item not in snapshot.feedback_histories
            or _synthesize_call_state(snapshot.feedback_histories[item]).status
            != "not_executed"
        ), None)
        if prior and snapshot.feedback_statuses.get(prior) == {"error"}:
            source_id = snapshot.feedback_first_failure[prior]
            target_id = self.context.dialect.node(
                "tool-execution", f"{self.session_id}:{call_id}")
            edge_id = f"rq1-feedback:{source_id}:{target_id}"
            if edge_id not in graph.edges:
                graph.add_edge(CausalEdge(
                    edge_id=edge_id,
                    source_node_id=source_id,
                    target_node_id=target_id,
                    edge_type="feedback",
                    source_confidence="deterministic",
                    confidence=1.0,
                    direction_reason=(
                        "known failure followed by the next identical request "
                        "in this user turn"
                    ),
                    evidence_keys=["request_signature", "tool_use_id"],
                    session_id=self.session_id,
                    rule_id="RQ1-C1",
                    subkind=SUBKIND_SAME_RETRY,
                    evidence=EVIDENCE_CONTENT,
                ))
        if remember:
            snapshot.feedback_latest.setdefault(signature, []).append(call_id)

    def _append_fast_event(
        self,
        snapshot: _ConfirmedPrefixSnapshot,
        event: AgentEvent,
        index: int,
    ) -> None:
        """Append one validated ordinary call/result to the cached graph."""
        shadow = snapshot.builder
        graph = snapshot.graph
        when = _node_time(index)
        if event.kind == "tool_call" and event.call_id:
            adapted = shadow._adapted[event.call_id]
            node_id = self.context.dialect.node(
                "tool-execution", f"{self.session_id}:{event.call_id}")
            keys = shadow._call_keys(event.call_id)
            keys.update(shadow._agent_message_keys(event))
            if snapshot.latest_user_prompt_id is not None:
                keys["prompt_id"] = snapshot.latest_user_prompt_id
            node = BehaviorNode(
                node_id=node_id,
                kind="tool_execution",
                node_mode="normalized",
                what=f"{adapted.tool_action.tool_name}: {adapted.operation}",
                entity_keys=keys,
                source_refs=_source_ref(event),
                when_start=when,
                when_end=when,
                status="unknown",
                resource_usage=None,
                session_id=self.session_id,
            )
            graph.add_node(node)
            for parent_id in snapshot.frontier:
                _add_trigger(
                    graph,
                    source_node_id=parent_id,
                    target_node_id=node_id,
                    edge_id=f"trigger:{parent_id}:{node_id}",
                    session_id=self.session_id,
                    reason="call follows the recorded protocol history",
                )
            snapshot.frontier = (node_id,)
            self._feedback_request(
                snapshot, graph, event.call_id, keys, remember=True)
            return

        assert event.kind == "tool_result" and event.call_id
        call_id = event.call_id
        adapted = shadow._adapted[call_id]
        outcome = snapshot.prefix_states.advance_to(index + 1).get(call_id)
        node_id = self.context.dialect.node(
            "tool-result", f"{self.session_id}:{event.event_id}")
        keys = {
            "trace_id": self.session_id,
            "session_id": self.session_id,
            "event_id": event.event_id,
        }
        call_keys = shadow._call_keys(call_id)
        keys.update({
            key: call_keys[key]
            for key in (
                "call_id", "tool_use_id", "tool_name", "operation",
                "request_signature",
            )
            if key in call_keys
        })
        call_node_id = self.context.dialect.node(
            "tool-execution", f"{self.session_id}:{call_id}")
        call_node = graph.nodes[call_node_id]
        keys["request_at"] = str(call_node.when_start)
        if outcome is not None:
            keys.update(_call_state_keys(outcome))
            keys["call_countable_result"] = str(
                outcome.status == "success"
                and outcome.status_known_at == when
                and outcome.execution_ended_at is not None
            ).lower()
        if event.content is not None and event.result_status == "complete":
            fingerprint = (
                self.context.result_fingerprint(event.content)
                if self.context.result_fingerprint is not None
                else event.content
            )
            keys["result_hash"] = hashlib.sha256(
                fingerprint.encode("utf-8")).hexdigest()
        _set_result_excerpt(keys, {"content": event.content})
        status = (
            "completed" if event.status == "success"
            else "failed" if event.status == "error"
            or TOOL_RESULT_FAILURE.search(event.content or "")
            else "unknown"
        )
        graph.add_node(BehaviorNode(
            node_id=node_id,
            kind="tool_result",
            node_mode="normalized",
            what=("tool result: " + event.content)
            if event.content is not None else "tool result",
            entity_keys=keys,
            source_refs=_source_ref(event),
            when_start=when,
            when_end=when,
            status=status,
            session_id=self.session_id,
        ))
        _add_trigger(
            graph,
            source_node_id=call_node_id,
            target_node_id=node_id,
            edge_id=f"trigger:{call_node_id}:{node_id}",
            session_id=self.session_id,
            reason="paired tool_use_id result",
            evidence_keys=("tool_use_id",),
        )
        if outcome is not None:
            call_node.status = {
                "success": "completed", "error": "failed",
            }.get(outcome.status, "unknown")
            for name in (
                "call_status_known_at", "call_execution_ended_at",
                "call_execution_status",
            ):
                call_node.entity_keys.pop(name, None)
            call_node.entity_keys.update(_call_state_keys(outcome))
            call_node.when_end = (
                outcome.execution_ended_at
                if outcome.execution_ended_at is not None
                else call_node.when_start
            )
        frontier = list(snapshot.frontier)
        if call_node_id in frontier:
            frontier.remove(call_node_id)
        if node_id not in frontier:
            frontier.append(node_id)
        snapshot.frontier = tuple(frontier)
        snapshot.feedback_histories.setdefault(call_id, []).append((when, event))
        snapshot.feedback_statuses.setdefault(call_id, set()).add(event.status)
        if event.status == "error":
            snapshot.feedback_first_failure.setdefault(call_id, node_id)

    def _attach_fast_known_records(
        self,
        snapshot: _ConfirmedPrefixSnapshot,
        records: Mapping[str, dict[str, Any]],
    ) -> None:
        from src.engine.modeling.graph.known_premise import KNOWN_PREMISE_KEYS

        graph = snapshot.graph
        for record in records.values():
            snapshot.known_records.append(record)
            paths = record.get("resource_key") or ()
            if len(paths) == 1 and record.get("content_version") is not None:
                snapshot.known_versions[paths[0]] = record
            encoded = json.dumps(record, ensure_ascii=False, sort_keys=True)
            for node_id in (record["node_id"], *record["result_nodes"]):
                node = graph.nodes.get(node_id)
                if node is None:
                    continue
                for key in KNOWN_PREMISE_KEYS:
                    node.entity_keys.pop(key, None)
                node.entity_keys["known_premise_facts"] = encoded
                for key in KNOWN_PREMISE_KEYS - {
                    "known_premise_facts", "tool_contract",
                }:
                    if key in record:
                        node.entity_keys[key] = json.dumps(
                            record[key], ensure_ascii=False, sort_keys=True)
        if graph.nodes:
            schema_node = min(graph.nodes.values(), key=lambda node: node.when_start)
            trace = getattr(self, "trace", None)
            schema = getattr(
                trace, "tool_schema", getattr(self, "known_premise_schema", None))
            schema_node.entity_keys["tool_contract"] = json.dumps(
                schema or [], ensure_ascii=False, sort_keys=True)

    @staticmethod
    def _copy_graph(graph: CausalGraph) -> CausalGraph:
        cloned = CausalGraph()
        cloned.nodes = {
            node_id: replace(
                node,
                entity_keys=dict(node.entity_keys),
                source_refs=[replace(source) for source in node.source_refs],
                trace_ids=list(node.trace_ids),
                resource_usage=deepcopy(node.resource_usage),
            )
            for node_id, node in graph.nodes.items()
        }
        cloned.edges = {
            edge_id: _copy_edge(edge) for edge_id, edge in graph.edges.items()
        }
        cloned._in_adj = {
            node_id: list(edge_ids) for node_id, edge_ids in graph._in_adj.items()
        }
        cloned._out_adj = {
            node_id: list(edge_ids) for node_id, edge_ids in graph._out_adj.items()
        }
        return cloned

    @staticmethod
    def _valid_observations_from(
        facts: GraphFacts,
        session_id: str,
        call_id: str,
        request_at: int,
        states: Mapping[str, CallState],
    ) -> str:
        entries = facts.valid_observations(call_id, request_at, states=states)
        for entry in entries:
            if entry.get("result_confirmed") and "ranges" in entry:
                from src.engine.detection.redundancy.result_comparison import returned_read_ranges

                entry["ranges"] = returned_read_ranges(
                    [event for _, event in facts.results_of(
                        entry["call_id"], request_at)],
                    entry["ranges"],
                )
            entry["tool_use_id"] = f"{session_id}:{entry.pop('call_id')}"
        return json.dumps(entries, ensure_ascii=False, sort_keys=True)

    def _project_from_snapshot(
        self,
        snapshot: _ConfirmedPrefixSnapshot,
        call: PendingCall,
        request_event: AgentEvent | None,
    ) -> ProjectedPrefix:
        shadow = snapshot.builder
        adapted = self.context.adapt_call(call, request_event)
        adapted_view = ChainMap({call.call_id: adapted}, shadow._adapted)
        facts = copy(shadow.facts)
        facts.adapted = adapted_view
        graph = self._copy_graph(snapshot.graph)
        node_id = self.context.dialect.node(
            "tool-execution", f"{self.session_id}:{call.call_id}")
        keys = _call_entity_keys(adapted)
        if request_event is not None:
            keys.update(shadow._agent_message_keys(request_event))
        if snapshot.latest_user_prompt_id is not None:
            keys["prompt_id"] = snapshot.latest_user_prompt_id
        request_at = snapshot.event_count
        states = snapshot.prefix_states.states
        keys["evidence_valid_observations"] = self._valid_observations_from(
            facts, self.session_id, call.call_id, request_at, states)
        prediction = write_prediction(
            shadow.observed_events,
            adapted_view,
            states,
            pending_call_id=call.call_id,
            request_at=request_at,
            cache={},
        )
        if prediction is not None:
            if "source" in prediction:
                prediction["source"] = f"{self.session_id}:{prediction['source']}"
            keys["evidence_write_prediction"] = json.dumps(
                prediction, ensure_ascii=False, sort_keys=True)
        when = _node_time(request_at)
        graph.add_node(BehaviorNode(
            node_id=node_id,
            kind="tool_execution",
            node_mode="derived",
            what=f"{adapted.tool_action.tool_name}: {adapted.operation}",
            entity_keys=keys,
            source_refs=[SourceRef(ref_type="derived", ref_id=call.call_id)],
            when_start=when,
            when_end=when,
            status="unknown",
            resource_usage=None,
            session_id=self.session_id,
        ))
        for parent_id in snapshot.frontier:
            _add_trigger(
                graph,
                source_node_id=parent_id,
                target_node_id=node_id,
                edge_id=f"trigger:{parent_id}:{node_id}",
                session_id=self.session_id,
                reason="pending call follows the visible protocol history",
            )
        self._feedback_request(snapshot, graph, call.call_id, keys, remember=False)
        graph.spec_edges = _IsolatedSpecEdgeStore(base=shadow._spec_edges)
        shadow._spec_builder.project_pending(
            call, adapted, request_event, request_at, graph.spec_edges)
        graph.facts = _ReadOnlyFactsView(facts)
        return ProjectedPrefix(
            graph=graph,
            rule1_state=snapshot.rule1_state,
            prefix_hash=snapshot.prefix_hash,
            pending_call=adapted,
            pending_node_id=node_id,
        )

    def _adapt(self, call_id: str, call: PendingCall, request_event: AgentEvent | None) -> AdaptedCall:
        if call_id not in self._adapted:
            self._adapted[call_id] = self.context.adapt_call(call, request_event)
        return self._adapted[call_id]

    def _agent_message_keys(self, event: AgentEvent) -> dict[str, str]:
        unit = self._message_units.get(event.event_id)
        return {} if unit is None else {"agent_message_unit": unit}

    def _call_keys(self, call_id: str) -> dict[str, str]:
        if call_id not in self._request_keys:
            self._request_keys[call_id] = _call_entity_keys(self._adapted[call_id])
        return dict(self._request_keys[call_id])

    def _valid_observations_key(
        self, call_id: str, request_at: int, states: Mapping[str, CallState] | None = None,
    ) -> str:
        """The §4.1 evidence list for one call, as of its own request."""
        entries = self.facts.valid_observations(call_id, request_at, states=states)
        for entry in entries:
            if entry.get("result_confirmed") and "ranges" in entry:
                from src.engine.detection.redundancy.result_comparison import returned_read_ranges

                entry["ranges"] = returned_read_ranges(
                    [event for _, event in self.facts.results_of(entry["call_id"], request_at)],
                    entry["ranges"],
                )
            entry["tool_use_id"] = f"{self.session_id}:{entry.pop('call_id')}"
        return json.dumps(entries, ensure_ascii=False, sort_keys=True)

    def _validate_event(self, event: AgentEvent) -> None:
        if event.trace_id != self.session_id:
            raise ValueError(f"event {event.event_id!r} belongs to another trace")
        if not event.event_id or event.event_id in self._event_ids:
            raise ValueError(f"duplicate or empty event_id {event.event_id!r}")
        if self._last_order_key is not None and event.order_key < self._last_order_key:
            raise ValueError(f"event {event.event_id!r} is out of order")

    def observe(self, event: AgentEvent) -> None:
        """Append one arrived event; requests do not imply completed observations."""

        self._validate_event(event)
        if event.kind == "tool_call":
            if event.call_id in self._observed_call_ids:
                raise ValueError(f"duplicate tool_call for {event.call_id!r}")
            call = self._calls_by_id.get(event.call_id)
            if call is None:
                call = PendingCall(
                    trace_id=event.trace_id, call_id=event.call_id,
                    original_call_id=event.original_call_id, message_index=0, call_index=0,
                    tool_name_raw=event.tool_name_raw, arguments_raw=event.arguments_raw,
                    arguments=event.arguments, argument_status=event.argument_status,
                    source_ref=event.source_ref, batch_id=event.batch_id,
                )
            self._adapt(event.call_id, call, event)
            self._observed_call_ids.add(event.call_id)
        self._event_ids.add(event.event_id)
        self._last_order_key = event.order_key
        self.observed_events.append(event)
        self.facts.observe(event, len(self.observed_events) - 1)
        self._spec_builder.observe(event, len(self.observed_events) - 1, self._spec_edges)

    def observe_call_requests(self, events: tuple[AgentEvent, ...]) -> None:
        for event in events:
            if event.kind != "tool_call":
                raise ValueError("observe_call_requests accepts tool_call events only")
            self.observe(event)

    def _prefix_hash(self) -> str:
        visible = [
            {
                "order_key": event.order_key,
                "kind": event.kind,
                "role": event.role,
                "origin": event.origin,
                "content": event.content,
                "call_id": event.call_id,
                "tool_name_raw": event.tool_name_raw,
                "arguments_raw": event.arguments_raw,
                "argument_status": event.argument_status,
                "status": event.status,
                "result_status": event.result_status,
            }
            for event in self.observed_events
        ]
        payload = json.dumps(visible, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _add_failure_feedback(self, graph: CausalGraph, pending_call_id: str | None = None) -> None:
        """Link a known failure to the next identical request, at that request's cutoff."""
        latest: dict[str, list[str]] = {}
        statuses: dict[str, set[str]] = {}
        first_failure: dict[str, str] = {}
        histories: dict[str, list[tuple[float, AgentEvent]]] = {}

        def request(call_id: str) -> None:
            signature = self._call_keys(call_id).get("request_signature")
            if not signature:
                return
            prior = next((item for item in reversed(latest.get(signature, []))
                          if item not in histories or _synthesize_call_state(histories[item]).status != "not_executed"), None)
            if prior and statuses.get(prior) == {"error"}:
                source_id = first_failure[prior]
                target_id = self.context.dialect.node("tool-execution", f"{self.session_id}:{call_id}")
                edge_id = f"rq1-feedback:{source_id}:{target_id}"
                if edge_id not in graph.edges:
                    graph.add_edge(CausalEdge(
                        edge_id=edge_id, source_node_id=source_id, target_node_id=target_id,
                        edge_type="feedback", source_confidence="deterministic", confidence=1.0,
                        direction_reason="known failure followed by the next identical request in this user turn",
                        evidence_keys=["request_signature", "tool_use_id"], session_id=self.session_id,
                        rule_id="RQ1-C1", subkind=SUBKIND_SAME_RETRY, evidence=EVIDENCE_CONTENT,
                    ))
            latest.setdefault(signature, []).append(call_id)

        for index, event in enumerate(self.observed_events):
            if is_human_message(event) or (event.kind == "tool_result"
                                           and tool_result_user_text(event.content or "")):
                latest.clear()
            if event.kind == "tool_call" and event.call_id:
                request(event.call_id)
            elif event.kind == "tool_result" and event.call_id:
                histories.setdefault(event.call_id, []).append((float(index), event))
                if TOOL_CALL_CANCELLED.search(event.content or "") or event.status not in {"success", "error"}:
                    continue
                statuses.setdefault(event.call_id, set()).add(event.status)
                if event.status == "error":
                    first_failure.setdefault(event.call_id, self.context.dialect.node("tool-result", f"{self.session_id}:{event.event_id}"))
        if pending_call_id is not None:
            request(pending_call_id)

    def _add_known_content_evidence(
        self,
        node: BehaviorNode,
        call_id: str,
        request_at: int,
        states: Mapping[str, CallState],
    ) -> None:
        """Record a failed edit only when the whole file was known beforehand."""
        if not settings.enabled("RQ1_A3_KNOWN_CONTENT"):
            return
        adapted = self._adapted[call_id]
        if (adapted.tool_action.tool_name not in {
                "Edit", "MultiEdit", "Write", "NotebookEdit"}
                and adapted.operation not in {
                    "file_edit", "file_write", "patch", "notebook_edit"}):
            return
        path = _adapted_single_path(adapted)
        if not path:
            return
        known = _known_file_content(
            self.observed_events, self._adapted, states,
            path=path, request_at=request_at, cache=self._evidence_cache, broad=True,
        )
        if known is not None:
            node.entity_keys["evidence_known_full_content"] = "true"
            if _has_other_control_chars(known[0]):
                node.entity_keys["evidence_known_content_control"] = "true"
            return
        if full_file_content_known(
            self.observed_events, self._adapted, states,
            path=path, request_at=request_at, cache=self._evidence_cache,
        ):
            node.entity_keys["evidence_known_full_content"] = "true"

    def _add_d1_evidence(
        self,
        keys: dict[str, str],
        call_id: str,
        request_at: int,
        states: Mapping[str, CallState],
        writes: list[BehaviorNode],
    ) -> None:
        if len(self.observed_events) > 20_000:
            return
        try:
            detail = json.loads(keys.get("action_detail") or "{}")
        except (TypeError, ValueError):
            detail = {}
        if not isinstance(detail, Mapping):
            detail = {}
        if detail.get("run_in_background"):
            # A background write's effect is not ordered before later events:
            # neither its content nor a later "replacement" is provable.
            return
        evidence = d1_write_evidence(
            self.observed_events, self._adapted, states,
            pending_call_id=call_id, request_at=request_at, cache=self._evidence_cache)
        if evidence is None:
            return
        path = evidence.get("path")
        added = evidence.get("added_lines") or []
        content_lines = evidence.get("content_lines")
        if path:
            keys["evidence_d1_path"] = path
        if added:
            keys["evidence_d1_added_lines"] = json.dumps(added, sort_keys=True)
        if evidence.get("whole_file"):
            keys["evidence_d1_whole_file"] = "true"
        prior_units = []
        content_hashes = set(content_lines or ())

        def same_path(first: object, second: object) -> bool:
            if not isinstance(first, str) or not isinstance(second, str):
                return False
            def normalize(value: str) -> str:
                value = value.replace("\\", "/").casefold().rstrip("/")
                if re.match(r"^/[a-z]/", value):
                    value = value[1:2] + ":" + value[2:]
                return value
            return normalize(first) == normalize(second)

        def is_d1_write(other: "BehaviorNode") -> bool:
            keys = other.entity_keys or {}
            return bool(
                keys.get("evidence_d1_path")
                or keys.get("operation") in {
                    "file_write", "file_edit", "patch", "notebook_edit"}
                or keys.get("tool_name") in {"Write", "Edit", "MultiEdit"}
            )

        for prior in writes:
            prior_keys = prior.entity_keys or {}
            prior_path = prior_keys.get("file_path") or prior_keys.get("evidence_d1_path")
            if not path or not prior_path or not same_path(prior_path, path):
                continue
            unit = prior_keys.get("call_id")
            if not unit:
                continue
            if not is_d1_write(prior):
                continue
            if (prior_keys.get("record_failed") == "true"
                    or prior_keys.get("environment_failure") == "true"):
                continue
            between = [
                other for other in writes
                if other is not prior
                and other.kind == "tool_execution"
                and prior.when_start < other.when_start < _node_time(request_at)
                and other.status != "failed"
                and is_d1_write(other)
                and same_path(
                    (other.entity_keys or {}).get("file_path")
                    or (other.entity_keys or {}).get("evidence_d1_path"), path)
            ]
            intervening = bool(between)
            # Only an intervening write that provably removed the prior's added
            # lines supersedes this pairing; an edit elsewhere in the file left
            # those lines for the pending write to remove.
            blocker = any(
                (other.entity_keys or {}).get("evidence_d1_whole_file")
                or d1_removes_added_lines(
                    prior_keys.get("action_detail"),
                    (other.entity_keys or {}).get("action_detail"))
                for other in between
            )
            prior_added = prior_keys.get("evidence_d1_added_lines")
            try:
                prior_hashes = set(json.loads(prior_added)) if prior_added else set()
            except (TypeError, ValueError):
                prior_hashes = set()
            if evidence.get("whole_file"):
                # Only a rewrite that keeps every earlier added line preserved
                # the write wholesale; dropping any of them overwrote it.
                if intervening or (content_lines is not None
                                   and prior_hashes and prior_hashes <= content_hashes):
                    continue
                prior_units.append(unit)
                continue
            if not prior_hashes:
                continue
            hashes = prior_hashes
            removed = (
                (content_lines is not None and not (hashes & content_hashes))
                or (content_lines is None and d1_removes_added_lines(
                    prior_keys.get("action_detail"), keys.get("action_detail")))
            )
            if removed and (
                not blocker
                or d1_restores_prior_old(
                    prior_keys.get("action_detail"), keys.get("action_detail"))
                or d1_replaces_prior_new(
                    prior_keys.get("action_detail"), keys.get("action_detail"))
            ):
                prior_units.append(unit)
        if prior_units:
            keys["evidence_d1_overwritten_units"] = json.dumps(
                sorted(set(prior_units)), ensure_ascii=False)

    def _build_observed_graph(
        self,
        *,
        include_d1: bool = False,
        prefix_states: PrefixCallStates | None = None,
    ) -> tuple[CausalGraph, str | None, tuple[str, ...]]:
        graph = CausalGraph()
        latest_user_prompt_id: str | None = None
        writes: list[BehaviorNode] = []
        observed_calls: dict[str, AdaptedCall] = {}
        result_histories: dict[str, list[tuple[float, AgentEvent]]] = {}
        # Prefix aggregates at any event position, advanced monotonically as
        # the loop below reaches each tool call (was rebuilt per call).
        if prefix_states is None:
            prefix_states = PrefixCallStates(self.observed_events)
        # The frontier tracks recorded execution branches. Parallel calls
        # share the same incoming frontier; their results replace their own
        # call nodes and merge when a later message is observed.
        frontier: list[str] = []
        batch_origins: dict[str, tuple[str, ...]] = {}
        batch_nodes: dict[str, list[str]] = {}

        for index, event in enumerate(self.observed_events):
            when = _node_time(index)
            if event.kind == "message":
                role = str(event.role or "unknown").casefold()
                origin = str(event.origin or "unknown").casefold()
                is_user_prompt = is_human_message(event)
                node_id = self.context.dialect.node("prompt", f"{self.session_id}:{event.event_id}")
                keys = {
                    "trace_id": self.session_id,
                    "session_id": self.session_id,
                    "prompt_id": event.event_id,
                    "origin": origin,
                    "role": role,
                }
                if is_user_prompt and is_user_intent_message(event):
                    keys["intent_source"] = "user_prompt"
                if role in {"assistant", "agent"}:
                    keys.update(self._agent_message_keys(event))
                    keys["text_visibility_protocol"] = "rq1-v1"
                    if event.visible_text is not None:
                        keys["visible_text"] = event.visible_text
                graph.add_node(
                    BehaviorNode(
                        node_id=node_id,
                        kind=(
                            "prompt"
                            if role != "assistant" and role != "agent"
                            else "llm_decision"
                        ),
                        node_mode="normalized",
                        what=("prompt: " + (event.content or ""))
                        if role != "assistant" and role != "agent"
                        else event.content or "",
                        entity_keys=keys,
                        source_refs=_source_ref(event),
                        when_start=when,
                        when_end=when,
                        status="completed",
                        session_id=self.session_id,
                    )
                )
                for parent_id in frontier:
                    _add_trigger(
                        graph,
                        source_node_id=parent_id,
                        target_node_id=node_id,
                        edge_id=f"trigger:{parent_id}:{node_id}",
                        session_id=self.session_id,
                        reason="recorded protocol event order",
                    )
                frontier = [node_id]
                if is_user_prompt:
                    latest_user_prompt_id = event.event_id
                continue

            if event.kind == "context_reset":
                node_id = self.context.dialect.node("context-reset", f"{self.session_id}:{event.event_id}")
                graph.add_node(
                    BehaviorNode(
                        node_id=node_id,
                        kind="lifecycle_event",
                        node_mode="normalized",
                        what="compaction",
                        entity_keys={
                            "trace_id": self.session_id,
                            "session_id": self.session_id,
                            "event_id": event.event_id,
                            "reset_kind": "context_reset",
                        },
                        source_refs=_source_ref(event),
                        when_start=when,
                        when_end=when,
                        status="completed",
                        session_id=self.session_id,
                    )
                )
                for parent_id in frontier:
                    _add_trigger(
                        graph,
                        source_node_id=parent_id,
                        target_node_id=node_id,
                        edge_id=f"trigger:{parent_id}:{node_id}",
                        session_id=self.session_id,
                        reason="recorded lifecycle event order",
                    )
                frontier = [node_id]
                continue

            if event.kind == "context_trim":
                node_id = self.context.dialect.node(
                    "context-trim", f"{self.session_id}:{event.event_id}")
                compacted = event.source_ref.get("compacted_tool_ids") or []
                keys = {
                    "trace_id": self.session_id,
                    "session_id": self.session_id,
                    "event_id": event.event_id,
                    "reset_kind": "context_trim",
                    "lifecycle_kind": "context_trim",
                }
                if compacted:
                    keys["compacted_tool_ids"] = json.dumps(
                        [str(value) for value in compacted], ensure_ascii=False)
                    keys["trim_scope"] = "tool_ids"
                graph.add_node(
                    BehaviorNode(
                        node_id=node_id,
                        kind="lifecycle_event",
                        node_mode="normalized",
                        what="context trim",
                        entity_keys=keys,
                        source_refs=_source_ref(event),
                        when_start=when,
                        when_end=when,
                        status="completed",
                        session_id=self.session_id,
                    )
                )
                for parent_id in frontier:
                    _add_trigger(
                        graph,
                        source_node_id=parent_id,
                        target_node_id=node_id,
                        edge_id=f"trigger:{parent_id}:{node_id}",
                        session_id=self.session_id,
                        reason="recorded lifecycle event order",
                    )
                continue

            if event.kind == "tool_call" and event.call_id is not None:
                adapted = self._adapted[event.call_id]
                observed_calls[event.call_id] = adapted
                node_id = self.context.dialect.node("tool-execution", f"{self.session_id}:{event.call_id}")
                keys = self._call_keys(event.call_id)
                keys.update(self._agent_message_keys(event))
                if latest_user_prompt_id is not None:
                    keys["prompt_id"] = latest_user_prompt_id
                if include_d1 and settings.enabled("RQ1_A3_D1_SPEC"):
                    self._add_d1_evidence(
                        keys, event.call_id, index,
                        prefix_states.advance_to(index),
                        writes,
                    )
                node = BehaviorNode(
                    node_id=node_id,
                    kind="tool_execution",
                    node_mode="normalized",
                    what=f"{adapted.tool_action.tool_name}: {adapted.operation}",
                    entity_keys=keys,
                    source_refs=_source_ref(event),
                    when_start=when,
                    when_end=when,
                    status="unknown",
                    resource_usage=None,
                    session_id=self.session_id,
                )
                graph.add_node(node)
                if (include_d1 and settings.enabled("RQ1_A3_D1_SPEC")
                        and (keys.get("evidence_d1_path")
                             or keys.get("operation") in {
                                 "file_write", "file_edit", "patch", "notebook_edit"}
                             or keys.get("tool_name") in {"Write", "Edit", "MultiEdit"})):
                    writes.append(node)
                if event.batch_id is None:
                    parents = tuple(frontier)
                else:
                    parents = batch_origins.setdefault(
                        event.batch_id, tuple(frontier)
                    )
                    batch_nodes.setdefault(event.batch_id, [])
                for parent_id in parents:
                    _add_trigger(
                        graph,
                        source_node_id=parent_id,
                        target_node_id=node_id,
                        edge_id=f"trigger:{parent_id}:{node_id}",
                        session_id=self.session_id,
                        reason=(
                            "parallel calls share the recorded assistant request"
                            if event.batch_id is not None
                            else "call follows the recorded protocol history"
                        ),
                    )
                if event.batch_id is None:
                    frontier = [node_id]
                else:
                    siblings = batch_nodes[event.batch_id]
                    siblings.append(node_id)
                    frontier = list(siblings)
                continue

            if event.kind in {"hook", "permission", "error", "lifecycle"}:
                native = event.kind
                source = event.source_ref or {}
                if native == "hook":
                    node_id = self.context.dialect.node(
                        "hook", f"{self.session_id}:{event.event_id}")
                    keys = {
                        "trace_id": self.session_id,
                        "session_id": self.session_id,
                        "event_id": event.event_id,
                        "hook_id": str(source.get("hook_id") or event.event_id),
                        "phase": str(source.get("phase") or "unknown"),
                        "hook_type": str(source.get("hook_type") or ""),
                    }
                    parent_call = source.get("parent_call_id")
                    if parent_call:
                        keys["parent_call_id"] = str(parent_call)
                    node_kind = "hook"
                    what = f"hook {keys['hook_type']} {keys['phase']}".strip()
                    status = ("failed" if source.get("success") is False
                              else "completed" if source.get("success") is True
                              else "unknown")
                elif native == "permission":
                    node_id = self.context.dialect.node(
                        "permission-wait", f"{self.session_id}:{event.event_id}")
                    keys = {
                        "trace_id": self.session_id,
                        "session_id": self.session_id,
                        "event_id": event.event_id,
                        "request_id": str(source.get("request_id") or event.event_id),
                        "phase": str(source.get("phase") or "unknown"),
                    }
                    if event.call_id:
                        keys["call_id"] = event.call_id
                    decision = source.get("decision")
                    if decision:
                        keys["decision"] = str(decision)
                    node_kind = "permission_wait"
                    what = f"permission {keys['phase']}"
                    status = ("completed" if decision else "unknown")
                elif native == "error":
                    node_id = self.context.dialect.node(
                        "error", f"{self.session_id}:{event.event_id}")
                    keys = {
                        "trace_id": self.session_id,
                        "session_id": self.session_id,
                        "event_id": event.event_id,
                        "error_kind": str(source.get("error_kind") or "unknown"),
                    }
                    if event.call_id:
                        keys["call_id"] = event.call_id
                    node_kind = "error_event"
                    what = f"error {keys['error_kind']}"
                    status = "failed"
                else:
                    node_id = self.context.dialect.node(
                        "lifecycle", f"{self.session_id}:{event.event_id}")
                    keys = {
                        "trace_id": self.session_id,
                        "session_id": self.session_id,
                        "event_id": event.event_id,
                        "lifecycle_kind": str(source.get("lifecycle_kind") or "lifecycle"),
                        "phase": str(source.get("phase") or ""),
                    }
                    run_id = source.get("run_id")
                    if run_id:
                        keys["run_id"] = str(run_id)
                    node_kind = "lifecycle_event"
                    what = f"lifecycle {keys['lifecycle_kind']} {keys['phase']}".strip()
                    status = "completed"
                graph.add_node(
                    BehaviorNode(
                        node_id=node_id,
                        kind=node_kind,
                        node_mode="normalized",
                        what=what,
                        entity_keys=keys,
                        source_refs=_source_ref(event),
                        when_start=when,
                        when_end=when,
                        status=status,
                        session_id=self.session_id,
                    )
                )
                for parent_id in frontier:
                    _add_trigger(
                        graph,
                        source_node_id=parent_id,
                        target_node_id=node_id,
                        edge_id=f"trigger:{parent_id}:{node_id}",
                        session_id=self.session_id,
                        reason="recorded native control event order",
                    )
                linked_call = (self.context.dialect.node(
                    "tool-execution", f"{self.session_id}:{event.call_id}")
                    if event.call_id else None)
                if native == "hook" and keys.get("parent_call_id"):
                    parent_node = self.context.dialect.node(
                        "tool-execution",
                        f"{self.session_id}:{keys['parent_call_id']}")
                    if parent_node in graph.nodes:
                        try:
                            graph.add_edge(CausalEdge(
                                edge_id=f"contains:{parent_node}:{node_id}",
                                source_node_id=parent_node,
                                target_node_id=node_id,
                                edge_type="contains",
                                source_confidence="deterministic",
                                confidence=1.0,
                                direction_reason="hook parentToolUseID",
                                evidence_keys=["parent_call_id"],
                                session_id=self.session_id,
                                rule_id="CONTAINS",
                            ))
                        except ValueError:
                            pass
                if native == "permission" and keys.get("decision") and linked_call in graph.nodes:
                    try:
                        graph.add_edge(CausalEdge(
                            edge_id=f"feedback:{node_id}:{linked_call}",
                            source_node_id=node_id,
                            target_node_id=linked_call,
                            edge_type="feedback",
                            source_confidence="deterministic",
                            confidence=1.0,
                            direction_reason="permission decision for the paired call",
                            evidence_keys=["request_id", "call_id"],
                            session_id=self.session_id,
                            rule_id="FB-PERMISSION",
                        ))
                    except ValueError:
                        pass
                if native == "error" and linked_call in graph.nodes:
                    try:
                        graph.add_edge(CausalEdge(
                            edge_id=f"feedback:{node_id}:{linked_call}",
                            source_node_id=node_id,
                            target_node_id=linked_call,
                            edge_type="feedback",
                            source_confidence="deterministic",
                            confidence=1.0,
                            direction_reason="recorded error names the call",
                            evidence_keys=["call_id"],
                            session_id=self.session_id,
                            rule_id="FB-ERROR",
                        ))
                    except ValueError:
                        pass
                if native == "lifecycle" and source.get("phase") == "completed":
                    frontier = [node_id]
                continue

            if event.kind == "tool_result":
                outcome = None
                if event.call_id:
                    history = result_histories.setdefault(event.call_id, [])
                    history.append((when, event))
                    known_call = observed_calls.get(event.call_id)
                    outcome = _synthesize_call_state(
                        history, tool_name=str(_get(known_call.call, "tool_name_raw") or "") if known_call else "",
                    )
                adapted = (
                    observed_calls.get(event.call_id or "")
                    if event.call_id is not None
                    else None
                )
                node_id = self.context.dialect.node("tool-result", f"{self.session_id}:{event.event_id}")
                keys = {
                    "trace_id": self.session_id,
                    "session_id": self.session_id,
                    "event_id": event.event_id,
                }
                if adapted is not None:
                    call_keys = self._call_keys(event.call_id or "")
                    keys.update(
                        {
                            key: call_keys[key]
                            for key in (
                                "call_id",
                                "tool_use_id",
                                "tool_name",
                                "operation",
                                "request_signature",
                            )
                            if key in call_keys
                        }
                    )
                    call_node = graph.nodes.get(self.context.dialect.node("tool-execution", f"{self.session_id}:{event.call_id or ''}"))
                    if call_node is not None:
                        keys["request_at"] = str(call_node.when_start)
                    if tool_result_user_answer(event.content or "", call_keys.get("tool_name")):
                        keys["user_answer"] = "true"
                        keys["origin"] = "human"
                        keys["pair_call_id"] = event.call_id or ""
                        keys["source_event_id"] = event.event_id
                        answer_kind = tool_result_answer_kind(
                            event.content or "", call_keys.get("tool_name"))
                        if answer_kind:
                            keys["answer_kind"] = answer_kind
                        answer_text = tool_result_user_answer(
                            event.content or "", call_keys.get("tool_name")) or ""
                        if answer_text:
                            keys["user_text"] = answer_text[:800]
                        for question_key in ("question_id", "question_ids", "request_id"):
                            if question_key in call_keys:
                                keys[question_key] = call_keys[question_key]
                    else:
                        plan = tool_result_plan_decision(event.content or "")
                        if plan is not None:
                            decision, comment = plan
                            keys["decision"] = decision
                            keys["plan_decision"] = decision
                            keys["request_id"] = event.call_id or ""
                            keys["source_event_id"] = event.event_id
                            keys["feedback_to"] = event.call_id or ""
                            if comment:
                                keys["user_comment"] = comment[:800]
                                keys["user_text"] = comment[:800]
                        refusal = tool_result_refusal_comment(event.content or "")
                        if refusal and "user_comment" not in keys:
                            keys["decision"] = "deny"
                            keys["user_comment"] = refusal[:800]
                            keys["user_text"] = refusal[:800]
                            keys["request_id"] = event.call_id or ""
                            keys["source_event_id"] = event.event_id
                            keys["feedback_to"] = event.call_id or ""
                        if tool_result_async_accepted(
                                event.content or "", call_keys.get("tool_name")):
                            keys["receipt_kind"] = "accepted"
                            keys["request_id"] = event.call_id or ""
                            keys["call_background"] = "true"
                            keys["call_countable_result"] = "false"
                elif event.original_call_id:
                    keys["original_call_id"] = event.original_call_id
                if outcome is not None:
                    keys.update(_call_state_keys(outcome))
                    keys["call_countable_result"] = str(
                        outcome.status == "success" and outcome.status_known_at == when
                        and outcome.execution_ended_at is not None
                    ).lower()
                result_hash = None
                if event.content is not None and event.result_status == "complete":
                    result_hash = hashlib.sha256(
                        (self.context.result_fingerprint(event.content)
                         if self.context.result_fingerprint is not None else event.content).encode("utf-8")
                    ).hexdigest()
                    keys["result_hash"] = result_hash
                _set_result_excerpt(keys, {"content": event.content})
                status = (
                    "completed"
                    if event.status == "success"
                    else "failed"
                    if event.status == "error" or TOOL_RESULT_FAILURE.search(event.content or "")
                    else "unknown"
                )
                graph.add_node(
                    BehaviorNode(
                        node_id=node_id,
                        kind="tool_result",
                        node_mode="normalized",
                        what=("tool result: " + event.content)
                        if event.content is not None
                        else "tool result",
                        entity_keys=keys,
                        source_refs=_source_ref(event),
                        when_start=when,
                        when_end=when,
                        status=status,
                        session_id=self.session_id,
                    )
                )
                if adapted is not None:
                    call_node_id = self.context.dialect.node("tool-execution", f"{self.session_id}:{event.call_id or ''}")
                    _add_trigger(
                        graph,
                        source_node_id=call_node_id,
                        target_node_id=node_id,
                        edge_id=f"trigger:{call_node_id}:{node_id}",
                        session_id=self.session_id,
                        reason="paired tool_use_id result",
                        evidence_keys=("tool_use_id",),
                    )
                    if call_node_id in graph.nodes:
                        call_node = graph.nodes[call_node_id]
                        if outcome is not None:
                            call_node.status = {"success": "completed", "error": "failed"}.get(outcome.status, "unknown")
                            for name in ("call_status_known_at", "call_execution_ended_at"):
                                call_node.entity_keys.pop(name, None)
                            call_node.entity_keys.update(_call_state_keys(outcome))
                            call_node.when_end = outcome.execution_ended_at or call_node.when_start
                        if call_node_id in frontier:
                            frontier.remove(call_node_id)
                    if node_id not in frontier:
                        frontier.append(node_id)
                else:
                    for parent_id in frontier:
                        _add_trigger(
                            graph,
                            source_node_id=parent_id,
                            target_node_id=node_id,
                            edge_id=f"trigger:{parent_id}:{node_id}",
                            session_id=self.session_id,
                            reason="unpaired result follows the recorded event order",
                        )
                    frontier = [node_id]

        # Completion proof is a lifecycle fact, never a tool observation. It
        # updates this cutoff's derived call view without changing raw events.
        outcomes = prefix_states.advance_to(len(self.observed_events))
        for call_id, outcome in outcomes.items():
            call_node = graph.nodes.get(self.context.dialect.node("tool-execution", f"{self.session_id}:{call_id}"))
            if call_node is None:
                continue
            for key in ("call_execution_ended_at", "call_execution_status"):
                call_node.entity_keys.pop(key, None)
            call_node.entity_keys.update(_call_state_keys(outcome))
            call_node.when_end = (outcome.execution_ended_at if outcome.execution_ended_at is not None
                                  else call_node.when_start)
        for event_index, event in enumerate(self.observed_events):
            outcome = outcomes.get(event.call_id or "")
            if event.kind == "tool_result" and outcome is not None and outcome.background:
                result = graph.nodes.get(self.context.dialect.node("tool-result", f"{self.session_id}:{event.event_id}"))
                if result is not None:
                    result.entity_keys["call_background"] = "true"
                    result.entity_keys["call_countable_result"] = "false"
            if event.kind == "background_end":
                node_id = self.context.dialect.node("background-end", f"{self.session_id}:{event.event_id}")
                keys = {"trace_id": self.session_id, "session_id": self.session_id,
                        "event_id": event.event_id, "lifecycle_kind": "background_end"}
                if event.call_id:
                    keys["call_id"] = event.call_id
                graph.add_node(BehaviorNode(
                    node_id=node_id, kind="lifecycle_event", node_mode="normalized",
                    what="background execution ended", entity_keys=keys, source_refs=_source_ref(event),
                    when_start=float(event_index), when_end=float(event_index),
                    status="failed" if event.status == "error" else "completed",
                    session_id=self.session_id,
                ))
        self._add_failure_feedback(graph)
        graph.spec_edges = self._spec_edges
        graph.facts = self.facts
        from src.engine.modeling.graph.known_premise import add_known_premise_facts

        trace = getattr(self, 'trace', None)
        add_known_premise_facts(
            graph, self.observed_events, session_id=self.session_id,
            dialect=self.context.dialect,
            cwd=getattr(trace, 'cwd', getattr(self, 'known_premise_cwd', None)),
            schema=getattr(trace, 'tool_schema', getattr(self, 'known_premise_schema', None)),
            calls=self._calls_by_id,
            cache=self._call_facts_cache,
            source=self._call_facts_source,
        )
        from src.engine.modeling.graph.reply_relations import add_reply_relations

        add_reply_relations(graph, self.observed_events, session_id=self.session_id)
        return graph, latest_user_prompt_id, tuple(frontier)

    def _rule1_state(
        self, graph: CausalGraph, states: Mapping[str, CallState] | None = None,
    ) -> tuple[ReplayAction, ...]:
        content_complete = {}
        for event in self.observed_events:
            if event.kind == "tool_result" and event.call_id and event.content is not None:
                content_complete[f"{self.session_id}:{event.call_id}"] = event.result_status == "complete"
        if states is None:
            states = call_states_as_of(self.observed_events)
        outcomes = {
            f"{self.session_id}:{call_id}": outcome
            for call_id, outcome in states.items()
            if not outcome.background and outcome.execution_ended_at is not None
            and outcome.status in {"success", "error"}
        }
        actions = actions_from_graph(graph)
        return tuple(
            replace(
                action,
                truth_deletable=None,
                terminal_event=(
                    "tool_result:" + ("completed" if outcomes[action.action_id].status == "success" else "failed")
                    if action.action_id in outcomes else action.terminal_event
                ),
                observable=(
                    outcomes[action.action_id].status == "success" and content_complete.get(action.action_id, False)
                    if action.subtype == FILE_READ and action.action_id in outcomes
                    else True if action.action_id in outcomes
                    else action.observable
                ),
            )
            for action in actions
            if action.subtype == COMPACTION
            or action.action_id in outcomes
        )

    def full_graph(self) -> tuple[CausalGraph, tuple[ReplayAction, ...]]:
        """Return the graph of every observed event, for the after-completion pass.

        Nodes keep their event positions, so each judgment can still be
        limited to earlier records.
        """

        graph, _latest_user_prompt_id, _frontier = self._build_observed_graph(include_d1=True)
        prefix_states = PrefixCallStates(self.observed_events)
        for index, event in enumerate(self.observed_events):
            if event.kind != "tool_call" or not event.call_id:
                continue
            node = graph.nodes.get(self.context.dialect.node("tool-execution", f"{self.session_id}:{event.call_id}"))
            if node is not None:
                states = prefix_states.advance_to(index)
                node.entity_keys["evidence_valid_observations"] = self._valid_observations_key(
                    event.call_id, index, states)
                if (node.entity_keys.get("evidence_observation") == "file_read"
                        and any(entry.get("result_confirmed") for entry in json.loads(
                            node.entity_keys["evidence_valid_observations"]))):
                    from src.engine.detection.redundancy.result_comparison import returned_read_ranges

                    node.entity_keys["evidence_request_ranges"] = json.dumps(returned_read_ranges(
                        [result for _, result in self.facts.results_of(event.call_id)],
                        json.loads(node.entity_keys["evidence_request_ranges"]),
                    ), sort_keys=True)
                self._add_known_content_evidence(node, event.call_id, index, states)
                adapted = self._adapted[event.call_id]
                if poll_target(adapted.tool_action.tool_name, adapted.parameters, adapted.family) is not None:
                    previous = repeated_poll(
                        self.observed_events, self._adapted, call_id=event.call_id,
                        fingerprint=self.context.result_fingerprint if self.context.result_fingerprint is not None else lambda text: text)
                    if previous is not None:
                        node.entity_keys["evidence_poll_repeat"] = f"{self.session_id}:{previous}"
                if adapted.operation == "remote_search":
                    previous = seen_search(
                        self.observed_events, self._adapted,
                        states, call_id=event.call_id, request_at=index)
                    if previous is not None:
                        node.entity_keys["evidence_search_seen"] = json.dumps(
                            [f"{self.session_id}:{identifier}" for identifier in previous])
        return graph, self._rule1_state(
            graph, prefix_states.advance_to(len(self.observed_events)))

    def project_pending(self, call: PendingCall, request_event: AgentEvent | None = None) -> ProjectedPrefix:
        """Build a fresh prefix graph with only ``call`` projected as pending."""

        adapted = self._adapt(call.call_id, call, request_event)
        # The observed build already aggregates the call states; its final
        # cutoff is exactly the pending request's cutoff, so judgments reuse it.
        prefix_states = PrefixCallStates(self.observed_events)
        graph, latest_user_prompt_id, frontier = self._build_observed_graph(
            prefix_states=prefix_states)
        states = prefix_states.states
        rule1_state = self._rule1_state(graph, states)
        node_id = self.context.dialect.node("tool-execution", f"{self.session_id}:{call.call_id}")
        if node_id in graph.nodes:
            raise ValueError(f"call {call.call_id!r} is already in the observed prefix")
        keys = self._call_keys(call.call_id)
        if request_event is not None:
            keys.update(self._agent_message_keys(request_event))
        if latest_user_prompt_id is not None:
            keys["prompt_id"] = latest_user_prompt_id
        request_at = len(self.observed_events)
        keys["evidence_valid_observations"] = self._valid_observations_key(
            call.call_id, request_at, states)
        prediction = write_prediction(
            self.observed_events, self._adapted, states,
            pending_call_id=call.call_id, request_at=request_at, cache=self._evidence_cache)
        if prediction is not None:
            if "source" in prediction:
                prediction["source"] = f"{self.session_id}:{prediction['source']}"
            keys["evidence_write_prediction"] = json.dumps(prediction, ensure_ascii=False, sort_keys=True)
        when = _node_time(len(self.observed_events))
        graph.add_node(
            BehaviorNode(
                node_id=node_id,
                kind="tool_execution",
                node_mode="derived",
                what=f"{adapted.tool_action.tool_name}: {adapted.operation}",
                entity_keys=keys,
                source_refs=[SourceRef(ref_type="derived", ref_id=call.call_id)],
                when_start=when,
                when_end=when,
                status="unknown",
                resource_usage=None,
                session_id=self.session_id,
            )
        )
        for parent_id in frontier:
            _add_trigger(
                graph,
                source_node_id=parent_id,
                target_node_id=node_id,
                edge_id=f"trigger:{parent_id}:{node_id}",
                session_id=self.session_id,
                reason="pending call follows the visible protocol history",
            )
        self._add_failure_feedback(graph, call.call_id)
        graph.spec_edges = SpecEdgeStore(base=self._spec_edges)
        self._spec_builder.project_pending(call, adapted, request_event, request_at, graph.spec_edges)
        return ProjectedPrefix(
            graph=graph,
            rule1_state=rule1_state,
            prefix_hash=self._prefix_hash(),
            pending_call=adapted,
            pending_node_id=node_id,
        )


# ── Node construction ─────────────────────────────────────────────────────────


def build_nodes(
    context: DirectGraphContext,
    events: list[DirectAgentEvent],
) -> list[BehaviorNode]:
    """Convert all events to BehaviorNodes per §5.4 mapping."""
    nodes: list[BehaviorNode] = []
    # Index: (session_id, run_id, agent_scope, raw_tool_call_id) → scoped_action_key
    scoped_keys: dict[tuple, str] = {}
    results_by_key: dict[str, list[DirectAgentEvent]] = defaultdict(list)
    for event in events:
        if event.event_type == "tool_result" and event.data.get("tool_call_id"):
            results_by_key[_scoped_key_for(context, event)].append(event)

    for event in events:
        if event.event_type == "tool_call":
            # tool_call produces two nodes: decision + execution
            candidates = results_by_key.get(_scoped_key_for(context, event), [])
            paired_result = candidates[0] if len(candidates) == 1 else None
            dec_node, exec_node = _tool_call_nodes(
                context,
                event,
                scoped_keys,
                paired_result=paired_result,
            )
            nodes.append(dec_node)
            nodes.append(exec_node)
        else:
            node = _event_to_node(context, event, scoped_keys)
            if node is not None:
                nodes.append(node)

    return nodes


def _event_to_node(
    context: DirectGraphContext,
    event: DirectAgentEvent,
    scoped_keys: dict[tuple, str],
) -> BehaviorNode | None:
    """Map a single event to one or more BehaviorNodes."""
    etype = event.event_type
    eid = event.event_id
    kind = _NODE_KIND_BY_EVENT_TYPE.get(etype, _DEFAULT_NODE_KIND)
    prefix = f"{context.dialect.node_prefix}:{kind}"
    when_ns = _iso_to_ns(event.started_at)

    if etype == "user_prompt":
        return _make_node(
            context,
            node_id=f"{prefix}:{eid}",
            kind="prompt",
            what=_prompt_what(event),
            entity_keys=_prompt_entity_keys(event),
            when_ns=when_ns,
            event=event,
        )

    if etype == "context_assembled":
        return _make_node(
            context,
            node_id=f"{prefix}:{eid}",
            kind="lifecycle_event",
            what="context_assembled",
            entity_keys={},
            when_ns=when_ns,
            event=event,
            resource_usage={
                "context": {
                    "context_tokens": int(event.data.get("context_tokens") or 0),
                    "source_breakdown": event.data.get("source_breakdown", {}),
                    "truncated": bool(event.data.get("truncated", False)),
                }
            },
        )

    if etype == "model_call":
        return _make_model_call_node(context, event, when_ns)

    if etype == "tool_result":
        return _make_tool_result_node(context, event, scoped_keys, when_ns)

    if etype == "turn_end":
        return _make_node(
            context,
            node_id=f"{prefix}:{eid}",
            kind="lifecycle_event",
            what=f"turn_end finish={event.data.get('finish_reason', '?')}",
            entity_keys={},
            when_ns=when_ns,
            event=event,
        )

    if etype == "compaction":
        return _make_node(
            context,
            node_id=f"{prefix}:{eid}",
            kind="lifecycle_event",
            what="compaction",
            entity_keys={},
            when_ns=when_ns,
            event=event,
            resource_usage={
                "compaction": {
                    "old_message_count": int(event.data.get("old_message_count") or 0),
                    "new_message_count": int(event.data.get("new_message_count") or 0),
                    "summary_size_tokens": int(event.data.get("summary_size_tokens") or 0),
                }
            },
        )

    if etype == "retry_or_loop":
        return _make_node(
            context,
            node_id=f"{prefix}:{eid}",
            kind="feedback_event",
            what=(
                f"retry reason={event.data.get('reason', '?')} "
                f"iter={event.data.get('iteration', '?')}"
            ),
            entity_keys={},
            when_ns=when_ns,
            event=event,
        )

    if etype == "agent_run":
        outcome = event.data.get("outcome", event.status)
        node_kind: NodeKind = (
            "error_event" if outcome in ("error", "failed", "aborted") else "lifecycle_event"
        )
        return _make_node(
            context,
            node_id=f"{prefix}:{eid}",
            kind=node_kind,
            what=f"agent_run outcome={outcome}",
            entity_keys={"run_id": event.data.get("run_id", event.run_id or "")},
            when_ns=when_ns,
            event=event,
        )

    # exec_process and file_change are handled as supplementary sources,
    # not standalone nodes.
    return None


def _tool_call_entity_keys(
    context: DirectGraphContext,
    event: DirectAgentEvent,
    scoped_key: str,
    *,
    tool_category: str,
) -> tuple[dict[str, str], DirectToolProjection]:
    """Entity keys of the tool decision/execution pair, plus the projection."""
    data = event.data
    tool_info = context.project_tool(
        data.get("tool_name", "unknown"),
        tool_category,
        data.get("target"),
        data,
    )
    entity_keys: dict[str, str] = {
        "tool_use_id": scoped_key,
        "tool_name": tool_info.raw_tool_name,
    }
    if tool_info.action_command is not None:
        entity_keys["action_command"] = tool_info.action_command
    if tool_info.action_identity is not None:
        entity_keys["action_identity"] = tool_info.action_identity
    # A generic MCP tool reports a bounded, already-redacted target even when
    # it does not map to one of the filesystem canonical names. Preserve that
    # semantic identity for profile resolution without treating a web or
    # command target as a filesystem path.
    if tool_info.semantic_target:
        entity_keys["semantic_target"] = tool_info.semantic_target
    if (
        tool_info.semantic_target
        and tool_info.canonical_tool_name
        in {"Read", "ListDirectory", "Glob", "Grep", "Write", "Edit"}
    ):
        entity_keys["file_path"] = tool_info.semantic_target

    # A shell/code tool reports the already-redacted artifact identities its
    # command text named. Keep them as a separate key, never as ``file_path``:
    # the command is not a filesystem read or write of that artifact, it is
    # only proof that the artifact may have been rewritten. Downstream this is
    # allowed to CANCEL a repeated-read finding and nothing else.
    touched = data.get("touched_artifact_targets")
    if isinstance(touched, list):
        cleaned = sorted({
            value.strip()
            for value in touched
            if isinstance(value, str) and value.strip()
        })
        if cleaned:
            entity_keys["touched_file_paths"] = json.dumps(
                cleaned, ensure_ascii=False
            )
    return entity_keys, tool_info


def _tool_call_nodes(
    context: DirectGraphContext,
    event: DirectAgentEvent,
    scoped_keys: dict[tuple, str],
    *,
    paired_result: DirectAgentEvent | None = None,
) -> tuple[BehaviorNode, BehaviorNode]:
    """Create tool_decision + tool_execution node pair from a tool_call event."""
    data = event.data
    raw_tcid = data.get("tool_call_id", "")
    scoped_key = _scoped_key_for(context, event)
    scoped_keys[
        (event.session_id, event.run_id or "", event.agent_id or "main", raw_tcid)
    ] = scoped_key

    when_ns = _iso_to_ns(event.started_at)
    entity_keys, tool_info = _tool_call_entity_keys(
        context,
        event,
        scoped_key,
        tool_category=data.get("tool_category", "unknown"),
    )

    # tool_decision
    dec_node = _make_node(
        context,
        node_id=context.dialect.node("tool-decision", scoped_key),
        kind="tool_decision",
        what=tool_info.semantic_label,
        entity_keys=entity_keys,
        when_ns=when_ns,
        event=event,
        node_mode="derived",
    )
    dec_node.source_refs.append(_make_tool_call_source_ref(context, raw_tcid))

    # tool_execution
    exec_node = _make_node(
        context,
        node_id=context.dialect.node("tool-execution", scoped_key),
        kind="tool_execution",
        what=tool_info.semantic_label,
        entity_keys=entity_keys,
        when_ns=when_ns,
        event=event,
        node_mode="derived",
        resource_usage={
            "execution": {"duration_ms": _paired_duration_ms(event, paired_result)}
        } if paired_result is not None else None,
    )
    exec_node.source_refs.append(_make_tool_call_source_ref(context, raw_tcid))
    if paired_result is not None:
        exec_node.when_end = _iso_to_ns(
            paired_result.ended_at or paired_result.started_at
        )
        exec_node.status = (
            "completed" if paired_result.data.get("success") else "failed"
        )
        exec_node.source_refs.append(
            _make_source_ref(
                context,
                paired_result.event_id,
                role="supplementary",
                confidence=1.0,
            )
        )

    return dec_node, exec_node


def _paired_duration_ms(
    call: DirectAgentEvent,
    result: DirectAgentEvent | None,
) -> int:
    if result is None:
        return 0
    started_ns = _iso_to_ns(call.started_at)
    ended_ns = _iso_to_ns(result.ended_at or result.started_at)
    if not started_ns or ended_ns < started_ns:
        return 0
    return int((ended_ns - started_ns) / 1_000_000)


def _make_tool_result_node(
    context: DirectGraphContext,
    event: DirectAgentEvent,
    scoped_keys: dict[tuple, str],
    when_ns: float,
) -> BehaviorNode | None:
    """Create a tool_result node that closes the corresponding execution."""
    data = event.data
    raw_tcid = data.get("tool_call_id", "")
    key_tuple = (event.session_id, event.run_id or "", event.agent_id or "main", raw_tcid)
    scoped_key = scoped_keys.get(key_tuple)
    if not scoped_key:
        scoped_key = _scoped_key_for(context, event)
        scoped_keys[key_tuple] = scoped_key

    tool_info = context.project_tool(
        data.get("tool_name", "unknown"),
        "unknown",
        data.get("target"),
        data,
    )

    # A result node carries only the identity that pairs it back to its call:
    # the file/action keys belong to the decision/execution pair.
    entity_keys: dict[str, str] = {
        "tool_use_id": scoped_key,
        "tool_name": tool_info.raw_tool_name,
    }
    if data.get("result_hash"):
        entity_keys["result_hash"] = str(data["result_hash"])

    result_node = _make_node(
        context,
        node_id=context.dialect.node("tool-result", scoped_key),
        kind="tool_result",
        what=f"result {tool_info.raw_tool_name} success={data.get('success')}",
        entity_keys=entity_keys,
        when_ns=when_ns,
        event=event,
        node_mode="derived",
    )
    result_node.source_refs.append(_make_tool_call_source_ref(context, raw_tcid))
    return result_node


def _make_model_call_node(
    context: DirectGraphContext,
    event: DirectAgentEvent,
    when_ns: float,
) -> BehaviorNode:
    """Create an llm_decision node with token resource_usage."""
    data = event.data
    return _make_node(
        context,
        node_id=context.dialect.node("llm", event.event_id),
        kind="llm_decision",
        what=f"model={data.get('model', '?')}",
        entity_keys={"request_id": event.event_id},
        when_ns=when_ns,
        event=event,
        resource_usage={
            "token": {
                "input_tokens": int(data.get("input_tokens") or 0),
                "output_tokens": int(data.get("output_tokens") or 0),
                "cache_read_tokens": int(data.get("cache_read_tokens") or 0),
                "cache_write_tokens": int(data.get("cache_write_tokens") or 0),
                "total_tokens": int(data.get("total_tokens") or 0),
            }
        },
    )


_PROMPT_WHAT_MAX_CHARS = 4000


def _prompt_what(event: DirectAgentEvent) -> str:
    data = event.data
    text = data.get("prompt_text")
    if isinstance(text, str) and text.strip():
        if len(text) > _PROMPT_WHAT_MAX_CHARS:
            text = text[: _PROMPT_WHAT_MAX_CHARS - 1] + "…"
        return f"prompt: {text}"

    prompt_hash = data.get("prompt_text_hash")
    hash_text = str(prompt_hash)[:12] if prompt_hash else "?"
    return f"prompt: hash={hash_text}"


def _prompt_entity_keys(event: DirectAgentEvent) -> dict[str, str]:
    # A user_prompt event is the only user-originated intent signal in a
    # direct-agent graph. Keep explicit provenance so intent.py can exclude
    # agent/tool nodes while still building the next-turn checklist.
    keys: dict[str, str] = {"intent_source": "user_prompt"}
    ph = event.data.get("prompt_text_hash")
    if ph:
        keys["prompt_id"] = str(ph)
    return keys


# ── Shared node factory ───────────────────────────────────────────────────────


def _make_node(
    context: DirectGraphContext,
    *,
    node_id: str,
    kind: NodeKind,
    what: str,
    entity_keys: dict[str, str],
    when_ns: float,
    event: DirectAgentEvent,
    node_mode: NodeMode = "normalized",
    resource_usage: dict | None = None,
) -> BehaviorNode:
    return BehaviorNode(
        node_id=node_id,
        kind=kind,
        node_mode=node_mode,
        what=what,
        entity_keys=entity_keys,
        source_refs=[_make_source_ref(context, event.event_id)],
        when_start=when_ns,
        when_end=_iso_to_ns(event.ended_at),
        primary_span_id=None,
        trace_ids=[],
        resource_usage=resource_usage,
        status=_event_status(event.status),
        confidence=1.0,
        session_id=event.session_id,
    )


# ── Edge construction (§5.5) ──────────────────────────────────────────────────


def build_edges(
    context: DirectGraphContext,
    events: list[DirectAgentEvent],
    nodes: list[BehaviorNode],
) -> list:
    """Build causal edges following §5.5 rule set."""
    dialect = context.dialect
    edges: list[CausalEdge] = []
    node_by_id = {n.node_id: n for n in nodes}
    event_by_id = {event.event_id: event for event in events}
    tool_call_provenance = _index_tool_call_provenance(context, nodes)

    # ── Index events by agent scope ───────────────────────────────────────
    # Group events: (session_id, run_id) → ordered events
    run_map: dict[tuple[str, str], list[DirectAgentEvent]] = {}
    for e in events:
        key = (e.session_id, e.run_id or "")
        run_map.setdefault(key, []).append(e)

    # Agent scope → list of runs
    agent_runs: dict[str, list[str]] = {}
    for (sid, rid), evs in run_map.items():
        agent_id = _normalize_agent_scope(evs[0].agent_id)
        agent_runs.setdefault(agent_id, []).append(rid)

    # ── Per-run edge construction ─────────────────────────────────────────
    for (sid, rid), run_events in run_map.items():
        ordered = sorted(run_events, key=lambda e: (e.started_at or "", e.event_id))
        previous_model_by_event: dict[str, DirectAgentEvent | None] = {}
        previous_model: DirectAgentEvent | None = None
        for event in ordered:
            previous_model_by_event[event.event_id] = previous_model
            if event.event_type == "model_call":
                previous_model = event

        next_model_by_event: dict[str, DirectAgentEvent | None] = {}
        next_actionable_by_event: dict[str, DirectAgentEvent | None] = {}
        next_model: DirectAgentEvent | None = None
        next_actionable: DirectAgentEvent | None = None
        for event in reversed(ordered):
            next_model_by_event[event.event_id] = next_model
            next_actionable_by_event[event.event_id] = next_actionable
            if event.event_type == "model_call":
                next_model = event
                next_actionable = event
            elif event.event_type == "tool_call":
                next_actionable = event

        # Map event_type → node_ids for quick lookup
        prompt_event_ids = {
            event.event_id for event in ordered if event.event_type == "user_prompt"
        }
        llm_event_ids = {
            event.event_id for event in ordered if event.event_type == "model_call"
        }
        prompt_nodes = [
            node_by_id[dialect.node("prompt", event_id)]
            for event_id in prompt_event_ids
            if dialect.node("prompt", event_id) in node_by_id
        ]
        llm_nodes = [
            node_by_id[dialect.node("llm", event_id)]
            for event_id in llm_event_ids
            if dialect.node("llm", event_id) in node_by_id
        ]
        scoped_tool_keys = {
            _scoped_key_for(context, event)
            for event in ordered
            if event.event_type in {"tool_call", "tool_result"}
        }
        tool_exec_nodes = [
            node_by_id[node_id]
            for key in scoped_tool_keys
            if (node_id := dialect.node("tool-execution", key)) in node_by_id
        ]
        llm_nodes_by_turn: dict[str | None, list[BehaviorNode]] = defaultdict(list)
        tool_nodes_by_turn: dict[str | None, list[BehaviorNode]] = defaultdict(list)
        for node in llm_nodes:
            llm_nodes_by_turn[event_by_id[_extract_event_id(context, node)].turn_id].append(node)
        for node in tool_exec_nodes:
            tool_nodes_by_turn[event_by_id[node.source_refs[0].ref_id].turn_id].append(node)

        # TW-K1: agent-scope root/prompt → scope nodes (contains)
        for prompt_n in prompt_nodes:
            prompt_event = event_by_id[_extract_event_id(context, prompt_n)]
            same_turn_targets = [
                *llm_nodes_by_turn[prompt_event.turn_id],
                *tool_nodes_by_turn[prompt_event.turn_id],
            ]
            for target_n in same_turn_targets:
                edges.append(_edge(context, "K1", "contains", "deterministic",
                                   prompt_n.node_id, target_n.node_id, sid,
                                   evidence="root_event_id"))

        # TW-C1: prompt → first model call (trigger)
        if prompt_nodes and llm_nodes:
            for pn in prompt_nodes:
                prompt_event = event_by_id[_extract_event_id(context, pn)]
                same_turn_llms = llm_nodes_by_turn[prompt_event.turn_id]
                if not same_turn_llms:
                    continue
                first_llm = min(same_turn_llms, key=lambda node: node.when_start)
                edges.append(_edge(context, "C1", "trigger", "deterministic",
                                   pn.node_id, first_llm.node_id, sid,
                                   evidence="run/turn order"))

        # TW-C2: model call → tool decision (trigger, via parent chain)
        # TW-C3: tool decision → tool execution → tool result (trigger, via tool_call_id)
        # TW-C4: tool result → next model call (trigger, heuristic)
        # Pair tool_call with tool_result by scoped action key
        tc_pairs: dict[str, tuple] = {}
        for e in ordered:
            if e.event_type == "tool_call":
                scoped_key = _scoped_key_for(context, e)
                tc_pairs[scoped_key] = (e, None)
            elif e.event_type == "tool_result":
                scoped_key = _scoped_key_for(context, e)
                if scoped_key in tc_pairs:
                    tc_pairs[scoped_key] = (tc_pairs[scoped_key][0], e)

        # TW-C3: tool decision → execution → result
        for scoped_key, (tc_ev, tr_ev) in tc_pairs.items():
            dec_id = dialect.node("tool-decision", scoped_key)
            exec_id = dialect.node("tool-execution", scoped_key)
            res_id = dialect.node("tool-result", scoped_key)

            if dec_id in node_by_id and exec_id in node_by_id:
                edges.append(_edge(context, "C3", "trigger", "deterministic",
                                   dec_id, exec_id, sid, evidence="tool_call_id"))
            if tr_ev and exec_id in node_by_id and res_id in node_by_id:
                edges.append(_edge(context, "C3", "trigger", "deterministic",
                                   exec_id, res_id, sid, evidence="tool_call_id"))

        # TW-C2: last model call before each tool_call → tool decision
        for scoped_key, (tc_ev, _) in tc_pairs.items():
            dec_id = dialect.node("tool-decision", scoped_key)
            prev_llm = previous_model_by_event[tc_ev.event_id]
            if prev_llm:
                llm_id = dialect.node("llm", prev_llm.event_id)
                if dec_id in node_by_id and llm_id in node_by_id:
                    edges.append(_edge(context, "C2", "trigger", "deterministic",
                                       llm_id, dec_id, sid, evidence="parent chain"))

        # TW-C4: tool result → next model call
        for i, (scoped_key, (tc_ev, tr_ev)) in enumerate(list(tc_pairs.items())):
            if tr_ev is None:
                continue
            res_id = dialect.node("tool-result", scoped_key)
            next_llm = next_model_by_event[tr_ev.event_id]
            if next_llm:
                llm_id = dialect.node("llm", next_llm.event_id)
                if res_id in node_by_id and llm_id in node_by_id:
                    edges.append(_edge(context, "C4", "trigger", "heuristic",
                                       res_id, llm_id, sid, evidence="turn order"))

        # TW-D1: prompt → model call (dataflow)
        for pn in prompt_nodes:
            prompt_event = event_by_id[_extract_event_id(context, pn)]
            for llm_n in llm_nodes_by_turn[prompt_event.turn_id]:
                edges.append(_edge(context, "D1", "dataflow", "deterministic",
                                   pn.node_id, llm_n.node_id, sid,
                                   evidence="context assembly"))

        # TW-D3: same-file read → write (dataflow)
        # TW-D4: write → subsequent read (dataflow)
        reads: list[BehaviorNode] = []
        writes: list[BehaviorNode] = []
        for n in tool_exec_nodes:
            fp = n.entity_keys.get("file_path")
            if not fp:
                continue
            what = n.what
            if (
                what.startswith("Read:")
                or what.startswith("ListDirectory:")
                or what.startswith("Glob:")
                or what.startswith("Grep:")
            ):
                reads.append(n)
            elif what.startswith("Write:") or ("render_docx" in what.lower()):
                writes.append(n)

        for rn in reads:
            for wn in writes:
                if rn.entity_keys.get("file_path") == wn.entity_keys.get("file_path"):
                    if rn.when_start < wn.when_start:
                        edges.append(_edge(context, "D3", "dataflow", "heuristic",
                                           rn.node_id, wn.node_id, sid,
                                           evidence="same file target"))
                    elif wn.when_start < rn.when_start:
                        edges.append(_edge(context, "D4", "dataflow", "heuristic",
                                           wn.node_id, rn.node_id, sid,
                                           evidence="same file target"))

        # TW-F1: failed tool result → subsequent same tool/target decision
        for i, (scoped_key_i, (tc_i, tr_i)) in enumerate(tc_pairs.items()):
            if tr_i is None:
                continue
            success = tr_i.data.get("success", True)
            if success:
                continue
            for scoped_key_j, (tc_j, _) in tc_pairs.items():
                if scoped_key_j == scoped_key_i:
                    continue
                if (tc_j.data.get("tool_name") == tc_i.data.get("tool_name")
                        and tc_j.data.get("target") == tc_i.data.get("target")
                        and (tc_j.started_at or "") > (tr_i.started_at or "")):
                    dec_j = dialect.node("tool-decision", scoped_key_j)
                    res_i = dialect.node("tool-result", scoped_key_i)
                    if res_i in node_by_id and dec_j in node_by_id:
                        edges.append(_edge(context, "F1", "feedback", "heuristic",
                                           res_i, dec_j, sid,
                                           evidence="failed → same tool/target"))

        # TW-F2: retry_or_loop → next model/tool
        for e in ordered:
            if e.event_type == "retry_or_loop":
                retry_id = dialect.node("retry", e.event_id)
                next_e = next_actionable_by_event[e.event_id]
                if next_e is None:
                    continue
                if next_e.event_type == "model_call":
                    target_id = dialect.node("llm", next_e.event_id)
                else:
                    target_id = dialect.node("tool-decision", _scoped_key_for(context, next_e))
                if retry_id in node_by_id and target_id in node_by_id:
                    edges.append(_edge(context, "F2", "feedback", "deterministic",
                                       retry_id, target_id, sid,
                                       evidence="retry event"))

    # ── Cross-agent edges via run_id::sub:: ────────────────────────────
    # TW-C5: parent subagent execution → first child node
    # TW-C6: child last → parent subagent result
    # TW-K2: parent subagent execution → child nodes (contains)
    for (sid, rid), run_events in run_map.items():
        if "::sub::" not in rid:
            continue
        # This is a subagent run — find parent tool_call_id
        parent_tcid = parse_subagent_parent_tool_call_id(rid)
        if not parent_tcid:
            continue

        # Ambiguous raw-call provenance cannot establish a parent occurrence.
        parent_candidates = tool_call_provenance.get((sid, parent_tcid), {})
        parent_executions = parent_candidates.get("tool_execution", [])
        parent_results = parent_candidates.get("tool_result", [])
        if len(parent_executions) != 1 or len(parent_results) != 1:
            continue
        parent_exec = parent_executions[0]
        parent_res = parent_results[0]
        parent_tool_use_id = parent_exec.entity_keys.get("tool_use_id")
        if (
            not parent_tool_use_id
            or parent_res.entity_keys.get("tool_use_id") != parent_tool_use_id
        ):
            continue

        # TW-C5: parent execution → first child node
        # Build an event_id→run_id map to identify which nodes belong to this subagent run
        event_to_rid: dict[str, str] = {}
        for e in events:
            event_to_rid[e.event_id] = e.run_id or ""
        child_nodes_sorted = sorted(
            [n for n in nodes
             if n.session_id == sid
             and any(
                 sr.ref_type == dialect.source_ref_type
                 and sr.ref_id in event_to_rid
                 and event_to_rid[sr.ref_id] == rid
                 for sr in n.source_refs
             )],
            key=lambda n: n.when_start,
        )
        first_child = child_nodes_sorted[0] if child_nodes_sorted else None
        if first_child is not None:
            if parent_exec.node_id in node_by_id and first_child.node_id in node_by_id:
                edges.append(_edge(context, "C5", "trigger", "deterministic",
                                   parent_exec.node_id, first_child.node_id, sid,
                                   evidence=f"explicit_call_key: {parent_tcid}"))

        # TW-C6: child last → parent result
        if parent_res and child_nodes_sorted:
            last_child = child_nodes_sorted[-1]
            edges.append(_edge(context, "C6", "trigger", "deterministic",
                               last_child.node_id, parent_res.node_id, sid,
                               evidence=f"explicit_call_key: {parent_tcid}"))

        # TW-K2: parent execution → child tool/model nodes (contains)
        for cn in child_nodes_sorted:
            if cn.kind in ("llm_decision", "tool_execution", "tool_result"):
                edges.append(_edge(context, "K2", "contains", "deterministic",
                                   parent_exec.node_id, cn.node_id, sid,
                                   evidence=f"explicit_call_key: {parent_tcid}"))

        # TW-K2: parent execution → all child nodes (contains)
        for cn in child_nodes_sorted:
            if cn.kind in ("llm_decision", "tool_execution", "tool_result"):
                edges.append(_edge(context, "K2", "contains", "deterministic",
                                   parent_exec.node_id, cn.node_id, sid,
                                   evidence=f"explicit_call_key: {parent_tcid}"))

    return edges


def _edge(
    context: DirectGraphContext,
    rule_name: str,
    edge_type,
    confidence_str: str,
    source_id: str,
    target_id: str,
    session_id: str,
    evidence: str = "",
) -> object:
    from src.engine.modeling.graph.edges import CausalEdge
    rule_id = context.dialect.rule(rule_name)
    edge_hash = hashlib.sha256(
        f"{rule_id}\x00{source_id}\x00{target_id}".encode()
    ).hexdigest()[:16]
    return CausalEdge(
        edge_id=context.dialect.edge(edge_hash),
        source_node_id=source_id,
        target_node_id=target_id,
        edge_type=edge_type,
        source_confidence=confidence_str,
        confidence=1.0 if confidence_str == "deterministic" else 0.7,
        direction_reason=f"{rule_id}: {evidence}" if evidence else rule_id,
        evidence_keys={},
        session_id=session_id,
        rule_id=rule_id,
    )


def _normalize_agent_scope(agent_id: str | None) -> str:
    return agent_id or "main"


def _extract_event_id(context: DirectGraphContext, node: BehaviorNode) -> str:
    for sr in node.source_refs:
        if sr.ref_type == context.dialect.source_ref_type:
            return sr.ref_id
    return ""


def _scoped_key_for(context: DirectGraphContext, event: DirectAgentEvent) -> str:
    return context.scoped_action_key(
        event.session_id,
        event.run_id or "",
        event.agent_id,
        event.data.get("tool_call_id", ""),
    )
