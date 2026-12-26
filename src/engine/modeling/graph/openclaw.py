"""Bound-only OpenClaw OTel graph dialect (phase 8 continuation).

Private to the OpenClaw observation side. It maps already attributed raw
:class:`OtelSpan` rows plus their ``bound`` correlation records into the
existing :class:`CausalGraph` / :class:`ActionResourceObservation` objects —
nothing else. The mapping proves only what the telemetry proves:

- lifecycle, model-call and exec spans become structural observations;
- one ``openclaw.tool.execution`` span becomes one ``tool_decision`` node and
  one ``tool_execution`` node, joined by the single ``trigger`` edge and
  identified by the fixed action-identity byte recipe -- unless the bound
  call carries a recorded before whose input normalizes to a supported
  shared identity: then that identity and command replace the recipe (kept
  as ``host_call_identity``), and the after's excerpt/hash, outcome and the
  span (or host) duration join the execution node;
- every other edge is a deterministic ``contains`` edge derived from a real
  ``parent_span_id`` relation; sibling model calls are never promoted into
  action causes, and redacted counts never become intent text;
- every actionable tool execution carries the explicit
  ``UNAVAILABLE`` / ``OPENCLAW_ACTION_PID_UNOBSERVABLE`` resource outcome —
  an honest statement that no PID observation exists, never an invitation
  to scan the live OS.

Validation fails loudly, before any graph is returned, with fixed error
codes; no partial graph is ever produced.
"""

from __future__ import annotations

import hashlib
import json

from src.engine.agent_adapters.contracts import (
    ActionIdentity,
    ActionResourceObservation,
    ObservationResourceState,
)
from src.engine.modeling.graph.edges import CausalEdge, CausalGraph
from src.engine.modeling.graph.nodes import BehaviorNode, SourceRef
from src.engine.modeling.metrics.span_resource_binding import (
    ResourceBindingOutcome,
    ResourceBindingState,
    ResourceVector,
)
from src.engine.modeling.normalizer.schemas import ProcessBinding
from src.engine.platform.storage.models import (
    OpenClawActionCorrelationRecord,
    OtelSpan,
)

TOOL_SPAN_NAME = "openclaw.tool.execution"
TOOL_CALL_ATTRIBUTE = "gen_ai.tool.call.id"
TOOL_NAME_ATTRIBUTE = "gen_ai.tool.name"
PID_UNOBSERVABLE = "OPENCLAW_ACTION_PID_UNOBSERVABLE"

CODE_SESSION_REQUIRED = "OPENCLAW_GRAPH_SESSION_REQUIRED"
CODE_INPUT_INVALID = "OPENCLAW_GRAPH_INPUT_INVALID"
CODE_SPAN_NOT_OWNED = "OPENCLAW_GRAPH_SPAN_NOT_OWNED"
CODE_UNKNOWN_SPAN = "OPENCLAW_GRAPH_UNKNOWN_SPAN"
CODE_TIME_INVALID = "OPENCLAW_GRAPH_TIME_INVALID"
CODE_ATTRIBUTES_INVALID = "OPENCLAW_GRAPH_ATTRIBUTES_INVALID"
CODE_TOOL_FACTS_INVALID = "OPENCLAW_GRAPH_TOOL_FACTS_INVALID"
CODE_CROSS_TRACE = "OPENCLAW_GRAPH_CROSS_TRACE"
CODE_CORRELATION_REQUIRED = "OPENCLAW_ACTION_CORRELATION_REQUIRED"
CODE_CORRELATION_AMBIGUOUS = "OPENCLAW_ACTION_CORRELATION_AMBIGUOUS"
CODE_CORRELATION_TOOL_CALL_MISMATCH = (
    "OPENCLAW_ACTION_CORRELATION_TOOL_CALL_MISMATCH"
)

# Span name → the behavior kinds it may legitimately become.
_KINDS_BY_SPAN: dict[str, str | tuple[str, str]] = {
    "openclaw.harness.run": "lifecycle_event",
    "openclaw.run": "lifecycle_event",
    "openclaw.context.assembled": "lifecycle_event",
    "openclaw.model.call": "llm_decision",
    "openclaw.exec": "lifecycle_event",
    TOOL_SPAN_NAME: ("tool_decision", "tool_execution"),
}

_NODE_WHAT: dict[str, str] = {
    "openclaw.harness.run": "OpenClaw harness run",
    "openclaw.run": "OpenClaw run",
    "openclaw.context.assembled": "OpenClaw context assembled",
    "openclaw.model.call": "OpenClaw model call",
    "openclaw.exec": "OpenClaw exec",
}


class OpenClawOtelGraphError(ValueError):
    """A dialect input violated its structural or evidence contract."""

    code: str

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        message = code if not detail else f"{code}: {detail}"
        super().__init__(message)


def _nonblank(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def openclaw_action_identity(session_id: str, tool_call_id: str) -> str:
    """The only OpenClaw action identity: a fixed byte recipe, no fallbacks."""
    if not _nonblank(session_id) or not _nonblank(tool_call_id):
        raise OpenClawOtelGraphError(
            CODE_SESSION_REQUIRED,
            "action identity needs a nonblank session id and tool call id",
        )
    payload = (
        b"openclaw-tool-action-v1\x00"
        + session_id.encode("utf-8")
        + b"\x00"
        + tool_call_id.encode("utf-8")
    )
    return "openclaw:action:v1:" + hashlib.sha256(payload).hexdigest()


def _proven_tool_input(evidence: object) -> dict | None:
    """The normalized input a recorded before proves, or None.

    Only a before whose normalization is ``supported`` proves an action
    identity; an after alone, a read, or any unsupported input proves
    nothing, and old rows without evidence keep the call-id recipe.
    """
    if not isinstance(evidence, dict):
        return None
    before = evidence.get("before")
    normalized = before.get("normalized") if isinstance(before, dict) else None
    if not isinstance(normalized, dict) or normalized.get("status") != "supported":
        return None
    if not all(
        _nonblank(normalized.get(key)) for key in ("tool_name", "command", "action_identity")
    ):
        return None
    return normalized


def _span_attributes(span: OtelSpan) -> dict:
    attributes = span.attributes_json
    if attributes is None:
        return {}
    if not isinstance(attributes, dict):
        raise OpenClawOtelGraphError(
            CODE_ATTRIBUTES_INVALID,
            f"span {span.span_id} attributes must decode to a dict",
        )
    return attributes


def _validate_span_shape(span: OtelSpan, session_id: str) -> None:
    if span.session_id != session_id:
        raise OpenClawOtelGraphError(
            CODE_SPAN_NOT_OWNED,
            f"span {span.span_id} is not attributed to session {session_id!r}",
        )
    if span.span_name not in _KINDS_BY_SPAN:
        raise OpenClawOtelGraphError(
            CODE_UNKNOWN_SPAN,
            f"span name {span.span_name!r} is not a mapped OpenClaw span",
        )
    _span_attributes(span)
    start = span.start_time_unix_nano
    end = span.end_time_unix_nano
    if not isinstance(start, int) or not isinstance(end, int) or start > end:
        raise OpenClawOtelGraphError(
            CODE_TIME_INVALID,
            f"span {span.span_id} has inverted or missing times",
        )


def _tool_facts(span: OtelSpan) -> tuple[str, str]:
    attributes = _span_attributes(span)
    call_id = attributes.get(TOOL_CALL_ATTRIBUTE)
    tool_name = attributes.get(TOOL_NAME_ATTRIBUTE)
    if not _nonblank(call_id) or not _nonblank(tool_name):
        raise OpenClawOtelGraphError(
            CODE_TOOL_FACTS_INVALID,
            f"tool span {span.span_id} lacks a nonblank call id and tool name",
        )
    return call_id, tool_name


def _edge_id(source: str, target: str, edge_type: str, evidence: list[str]) -> str:
    canonical = json.dumps(
        {"evidence": evidence, "source": source, "target": target, "type": edge_type},
        sort_keys=True,
        separators=(",", ":"),
    )
    return "openclaw:v2:edge:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _node_for(
    span: OtelSpan,
    session_id: str,
    kind: str,
    suffix: str,
    *,
    what: str,
    entity_keys: dict[str, str],
    resource_usage: dict | None,
    status: str = "completed",
) -> BehaviorNode:
    return BehaviorNode(
        node_id=f"openclaw:v2:{kind}:{span.trace_id}:{span.span_id}{suffix}",
        kind=kind,
        node_mode="span_only",
        what=what,
        entity_keys=entity_keys,
        source_refs=[
            SourceRef(ref_type="otel_span", ref_id=span.span_id),
        ],
        when_start=float(span.start_time_unix_nano),
        when_end=float(span.end_time_unix_nano),
        primary_span_id=span.span_id,
        trace_ids=[span.trace_id],
        resource_usage=resource_usage,
        status=status,
        confidence=1.0,
        session_id=session_id,
    )


def build_openclaw_otel_graph(
    *,
    session_id: str,
    spans: tuple[OtelSpan, ...],
    correlations: tuple[OpenClawActionCorrelationRecord, ...],
) -> tuple[CausalGraph, tuple[ActionResourceObservation, ...]]:
    """Map attributed OpenClaw spans plus bound records into a graph."""
    if not _nonblank(session_id):
        raise OpenClawOtelGraphError(
            CODE_SESSION_REQUIRED, "session_id must be a nonblank string"
        )
    if not isinstance(spans, tuple) or not all(
        isinstance(span, OtelSpan) for span in spans
    ):
        raise OpenClawOtelGraphError(
            CODE_INPUT_INVALID, "spans must be a tuple of decoded OtelSpan rows"
        )
    if not isinstance(correlations, tuple) or not all(
        isinstance(record, OpenClawActionCorrelationRecord)
        for record in correlations
    ):
        raise OpenClawOtelGraphError(
            CODE_INPUT_INVALID,
            "correlations must be a tuple of OpenClawActionCorrelationRecord rows",
        )
    if not spans:
        raise OpenClawOtelGraphError(CODE_INPUT_INVALID, "spans must not be empty")

    for span in spans:
        _validate_span_shape(span, session_id)
    trace_ids = {span.trace_id for span in spans}
    if len(trace_ids) != 1:
        raise OpenClawOtelGraphError(
            CODE_CROSS_TRACE, "the mapped spans span more than one trace"
        )

    # Bound-record cardinality per tool span, before any node is created.
    tool_records: dict[str, OpenClawActionCorrelationRecord] = {}
    for span in spans:
        if span.span_name != TOOL_SPAN_NAME:
            continue
        call_id, tool_name = _tool_facts(span)
        matching = [
            record
            for record in correlations
            if record.state == "bound"
            and record.trace_id == span.trace_id
            and record.tool_span_id == span.span_id
        ]
        own = [record for record in matching if record.session_id == session_id]
        if not own:
            raise OpenClawOtelGraphError(
                CODE_CORRELATION_REQUIRED,
                f"tool span {span.span_id} has no own bound correlation record",
            )
        if len(own) > 1:
            raise OpenClawOtelGraphError(
                CODE_CORRELATION_AMBIGUOUS,
                f"tool span {span.span_id} has {len(own)} bound records",
            )
        record = own[0]
        # Phase 11 §1.4: the bound record must prove THIS tool call — its
        # tool_call_id must equal the span's own gen_ai.tool.call.id, or the
        # provenance chain is broken and no graph may be produced.
        if record.tool_call_id != call_id:
            raise OpenClawOtelGraphError(
                CODE_CORRELATION_TOOL_CALL_MISMATCH,
                f"bound record tool_call_id {record.tool_call_id!r} does not "
                f"match tool span {span.span_id}'s {TOOL_CALL_ATTRIBUTE} "
                f"{call_id!r}",
            )
        tool_records[span.span_id] = (call_id, tool_name, record)

    graph = CausalGraph()
    node_ids_by_span: dict[str, list[str]] = {}
    for span in spans:
        kinds = _KINDS_BY_SPAN[span.span_name]
        attributes = _span_attributes(span)
        if isinstance(kinds, tuple):
            call_id, tool_name, record = tool_records[span.span_id]
            identity = openclaw_action_identity(session_id, call_id)
            entity_keys = {
                "trace_id": span.trace_id,
                "span_id": span.span_id,
                "tool_call_id": call_id,
                "tool_name": tool_name,
                "action_identity": identity,
                # Deterministic display built only from proven span facts.
                "action_command": f"{tool_name}:{call_id}",
            }
            execution_keys: dict[str, str] = {}
            execution_usage: dict | None = None
            execution_status = "completed"
            proven = _proven_tool_input(record.tool_evidence_json)
            if proven is not None:
                # Bound evidence proves the host input: the shared action
                # identity replaces the call-id recipe (kept as
                # host_call_identity), and the host's own result facts join.
                entity_keys.update(
                    host_call_identity=identity,
                    host_tool_name=tool_name,
                    tool_name=proven["tool_name"],
                    action_identity=proven["action_identity"],
                    action_command=proven["command"],
                    tool_use_id=call_id,
                )
                after = record.tool_evidence_json.get("after") or {}
                for source_key, key in (
                    ("output_excerpt", "result_excerpt"),
                    ("output_excerpt_truncated", "result_excerpt_truncated"),
                    ("result_hash", "result_hash"),
                ):
                    if isinstance(after.get(source_key), str):
                        execution_keys[key] = after[source_key]
                if after.get("outcome") in ("failed", "blocked"):
                    execution_status = "failed"
                duration_ms = (
                    span.end_time_unix_nano - span.start_time_unix_nano
                ) / 1_000_000
                if duration_ms <= 0 and isinstance(after.get("duration_ms"), (int, float)):
                    duration_ms = float(after["duration_ms"])
                if duration_ms > 0:
                    execution_usage = {"execution": {"duration_ms": duration_ms}}
            decision = _node_for(
                span,
                session_id,
                kinds[0],
                ":decision",
                what=f"OpenClaw tool decision ({tool_name})",
                entity_keys=dict(entity_keys),
                resource_usage=None,
            )
            execution = _node_for(
                span,
                session_id,
                kinds[1],
                ":execution",
                what=f"OpenClaw tool execution ({tool_name})",
                entity_keys={**entity_keys, **execution_keys},
                resource_usage=execution_usage,
                status=execution_status,
            )
            graph.add_node(decision)
            graph.add_node(execution)
            node_ids_by_span[span.span_id] = [decision.node_id, execution.node_id]
            continue
        resource_usage: dict | None = None
        if span.span_name == "openclaw.context.assembled":
            resource_usage = {
                key: value
                for key, value in attributes.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }
        elif span.span_name == "openclaw.model.call":
            resource_usage = {
                key: value
                for key, value in attributes.items()
                if key.startswith(("openclaw.model_call.usage.", "gen_ai.usage."))
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
            }
        elif span.span_name == "openclaw.exec":
            resource_usage = {
                key: value
                for key, value in attributes.items()
                if key in ("openclaw.exec.exit_code", "openclaw.exec.mode")
            }
        node = _node_for(
            span,
            session_id,
            kinds,
            "",
            what=_NODE_WHAT[span.span_name],
            entity_keys={"trace_id": span.trace_id, "span_id": span.span_id},
            resource_usage=resource_usage,
        )
        graph.add_node(node)
        node_ids_by_span[span.span_id] = [node.node_id]

    # Deterministic contains edges from real parent relations; the single
    # trigger edge per tool call from its own bound record.
    by_span_id = {span.span_id: span for span in spans}
    for span in spans:
        targets = node_ids_by_span[span.span_id]
        parent_id = span.parent_span_id
        if parent_id and parent_id in by_span_id:
            for target_node_id in targets:
                evidence = [f"parent_span_id:{parent_id}"]
                graph.add_edge(
                    CausalEdge(
                        edge_id=_edge_id(
                            node_ids_by_span[parent_id][0],
                            target_node_id,
                            "contains",
                            evidence,
                        ),
                        source_node_id=node_ids_by_span[parent_id][0],
                        target_node_id=target_node_id,
                        edge_type="contains",
                        source_confidence="deterministic",
                        confidence=1.0,
                        direction_reason="real parent_span_id relation",
                        evidence_keys=evidence,
                        session_id=session_id,
                        rule_id="CONTAINS",
                    )
                )
        if span.span_name == TOOL_SPAN_NAME:
            call_id, _tool_name, _record = tool_records[span.span_id]
            evidence = [f"{TOOL_CALL_ATTRIBUTE}:{call_id}"]
            decision_node_id, execution_node_id = targets
            graph.add_edge(
                CausalEdge(
                    edge_id=_edge_id(
                        decision_node_id, execution_node_id, "trigger", evidence
                    ),
                    source_node_id=decision_node_id,
                    target_node_id=execution_node_id,
                    edge_type="trigger",
                    source_confidence="deterministic",
                    confidence=1.0,
                    direction_reason="bound correlation record for this tool call",
                    evidence_keys=evidence,
                    session_id=session_id,
                    rule_id="TRIGGER",
                )
            )

    observations: list[ActionResourceObservation] = []
    for span in spans:
        if span.span_name != TOOL_SPAN_NAME:
            continue
        call_id, _tool_name, record = tool_records[span.span_id]
        identity = openclaw_action_identity(session_id, call_id)
        vector = ResourceVector(confidence="low", missing_reason=PID_UNOBSERVABLE)
        binding = ProcessBinding(binding_method="unavailable", confidence="low")
        # Positional per the frozen dataclass field order:
        # (state, resource, binding, reason code) per the frozen field order.
        outcome = ResourceBindingOutcome(
            ResourceBindingState.UNAVAILABLE, vector, binding, PID_UNOBSERVABLE
        )
        observations.append(
            ActionResourceObservation(
                action=ActionIdentity(session_id=session_id, action_id=identity),
                state=ObservationResourceState.UNAVAILABLE,
                reason_code=PID_UNOBSERVABLE,
                outcome=outcome,
            )
        )

    return graph, tuple(observations)


__all__ = [
    "OpenClawOtelGraphError",
    "openclaw_action_identity",
    "build_openclaw_otel_graph",
]
