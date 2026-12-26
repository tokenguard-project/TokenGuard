"""Offline replay validation over the product direct-agent graph builder."""

from __future__ import annotations

from collections.abc import Mapping

from src.engine.agent_adapters.offline import _result_fingerprint_text, offline_graph_context
from src.engine.balance.replay import ReplayAction
from src.engine.modeling.graph.direct_agent import (
    DirectAgentGraphBuilder,
    ProjectedPrefix,
    _add_trigger,
    _call_entity_keys,
    _call_node_id,
    _json_detail,
    _node_time,
    _prompt_node_id,
    _result_node_id,
    _source_ref,
)
from src.engine.modeling.graph.edges import CausalGraph
from src.engine.modeling.observation.records import PendingCall, ReplayEvent, TraceBundle


class ReplayState(DirectAgentGraphBuilder):
    """One trace-local ledger with the frozen offline call and event index."""

    def __init__(self, trace: TraceBundle, message_units: Mapping[str, str] | None = None):
        self.trace = trace
        super().__init__(offline_graph_context(trace), session_id=trace.trace_id, message_units=message_units)
        for call in trace.calls:
            self.register_call(call)
        self._request_events = {event.call_id: event for event in trace.events if event.kind == "tool_call"}

    def _validate_event(self, event: ReplayEvent) -> None:
        super()._validate_event(event)
        if event.kind == "tool_call":
            if not event.call_id or event.call_id not in self._calls_by_id:
                raise ValueError(
                    f"tool_call event {event.event_id!r} has no indexed call"
                )

    def full_graph(self) -> tuple[CausalGraph, tuple[ReplayAction, ...]]:
        if len(self.observed_events) != len(self.trace.events):
            raise ValueError(
                f"trace {self.trace.trace_id!r} has unobserved events"
            )
        return super().full_graph()

    def project_pending(self, call: PendingCall) -> ProjectedPrefix:
        if (
            call.trace_id != self.trace.trace_id
            or call.call_id not in self._calls_by_id
        ):
            raise ValueError(f"call {call.call_id!r} does not belong to this trace")
        if self._calls_by_id[call.call_id] != call:
            raise ValueError(
                f"call {call.call_id!r} differs from the frozen call index"
            )
        return super().project_pending(call, self._request_events.get(call.call_id))
