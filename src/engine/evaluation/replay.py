"""Small semantic adapters for recorded tool calls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.engine.evaluation.trace import (
    PendingCall,
    ReplayEvent,
    TraceBundle,
    validate_call_index,
)
from src.engine.evaluation.background import command_background, poll_target
from src.engine.evaluation.evidence import (
    _signature_parameters, call_evidence, is_human_message,
    is_user_intent_message, normalize_path,
    request_range_map,
    write_prediction, repeated_poll, seen_search,
)
from src.engine.modeling.observation.request_format import (
    _XML_FIELD,
    _XML_ROOT,
    _cline_xml_parameters,
    _get,
    _mapping,
    _parameters,
    _text,
)

from src.engine.modeling.observation.actions import (
    _CLAUDE_TOOLS,
    _PATCH_MARKERS,
    _PATCH_PATH,
    _SPECSTORY_TOOLS,
    AdaptedCall,
    _argv_command,
    _first_string,
    _patch_targets,
    _patch_text,
    _source_family,
    _targets,
    _tool_action,
    adapt_call,
)

from src.engine.modeling.observation.builder import (
    ProjectedPrefix,
    _add_trigger,
    _call_entity_keys,
    _call_node_id,
    _json_detail,
    _node_time,
    _prompt_node_id,
    _result_fingerprint_text,
    _result_node_id,
    _source_ref,
)
from src.engine.modeling.observation.builder import ReplayState as _ObservationReplayState


@dataclass(frozen=True)
class ReplayPrediction:
    trace_id: str
    call_id: str
    prefix_hash: str
    call_identity: tuple[str | None, ...]
    prediction: Any


@dataclass(frozen=True)
class ReplayTraceResult:
    trace_id: str
    predictions: tuple[ReplayPrediction, ...]
    state: ReplayState


from src.engine.modeling.observation.call_state import (
    CallState,
    _background_receipt,
    _call_state_keys,
    _synthesize_call_state,
    call_states_as_of,
)


def _event_position(event: ReplayEvent) -> tuple[tuple[int, ...], str]:
    return event.order_key, event.event_id


class ReplayState(_ObservationReplayState):
    """Evaluation entry: the shared builder plus the scorer's agent-message units."""

    def __init__(self, trace: TraceBundle):
        from src.engine.evaluation.units import agent_message_indices, model_message_id

        super().__init__(trace, message_units={
            event_id: model_message_id(trace.trace_id, index)
            for event_id, index in agent_message_indices(trace, strict=False).items()
        })


def replay_trace(trace: TraceBundle, detector: Any, on_prediction=None) -> ReplayTraceResult:
    """Replay each call against its visible prefix without consuming its result."""

    validate_call_index(trace, trace.calls)
    if trace.calls and not trace.events:
        raise ValueError(
            f"trace {trace.trace_id!r} has calls but no ordered replay events"
        )
    state = ReplayState(trace)
    calls_by_id = {call.call_id: call for call in trace.calls}
    events = tuple(sorted(trace.events, key=_event_position))
    predictions: list[ReplayPrediction] = []
    predicted_call_ids: set[str] = set()
    index = 0
    while index < len(events):
        event = events[index]
        if event.kind != "tool_call":
            state.observe(event)
            index += 1
            continue

        for call_event in (event,):
            call_id = call_event.call_id
            if not call_id or call_id not in calls_by_id:
                raise ValueError(
                    f"trace {trace.trace_id!r} has an unindexed tool_call event"
                )
            if call_id in predicted_call_ids:
                raise ValueError(f"call {call_id!r} was predicted more than once")
            projected = state.project_pending(calls_by_id[call_id])
            prediction = detector.predict(
                projected.graph,
                projected.pending_call,
                projected.rule1_state,
            )
            predictions.append(
                ReplayPrediction(
                    trace_id=trace.trace_id,
                    call_id=call_id,
                    prefix_hash=projected.prefix_hash,
                    call_identity=projected.pending_call.identity_key,
                    prediction=prediction,
                )
            )
            if on_prediction is not None:
                on_prediction(predictions[-1])
            predicted_call_ids.add(call_id)

        state.observe(event)
        index += 1

    if predicted_call_ids != set(calls_by_id):
        missing = sorted(set(calls_by_id) - predicted_call_ids)
        raise ValueError(f"trace {trace.trace_id!r} calls were not replayed: {missing}")
    return ReplayTraceResult(
        trace_id=trace.trace_id,
        predictions=tuple(predictions),
        state=state,
    )
