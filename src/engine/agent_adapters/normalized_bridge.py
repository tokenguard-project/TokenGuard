"""Project normalized product hook events onto an already bound native session."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any
from weakref import WeakKeyDictionary

from src.engine.agent_adapters.harness_identity import canonical_user_plugin_host
from src.engine.agent_adapters.native_session import NativeSession
from src.engine.agent_adapters.normalized_event import NormalizedEvent
from src.engine.detection.redundancy.online_governor import GovernanceDecision
from src.engine.detection.redundancy.online_policy import InterventionAction
from src.engine.modeling.graph.direct_agent import (
    DirectGraphContext,
    DirectGraphDialect,
    DirectToolProjection,
)
from src.engine.modeling.graph.events import set_field_status
from src.engine.modeling.observation.actions import adapt_call
from src.engine.modeling.observation.records import PendingCall, ReplayEvent
from src.harness.user_plugin.host_contracts import CoreDecision

__all__ = [
    "NormalizedBridge", "normalized_graph_context", "normalized_tool_call_id",
    "normalized_tool_name",
]

# These names share the graph's existing structured tool argument vocabulary.
_GRAPH_TOOL_NAMES: Mapping[str, str] = {
    "shell": "Bash",
    "file_read": "Read",
    "file_write": "Write",
    "file_edit": "Edit",
    "file_delete": "delete_file",
    "search": "Grep",
    "glob": "Glob",
    "web_search": "web_search",
    "subagent_dispatch": "Task",
    "task_control": "TodoWrite",
}


def normalized_tool_name(name: str | None, native: str | None) -> str | None:
    if name in {"mcp", "subagent_control"}:
        return native or name
    return _GRAPH_TOOL_NAMES.get(name, name) if name and name != "other" else None


def normalized_tool_call_id(turn: str, native_id: str | None) -> str | None:
    # Native IDs can recur on a later turn.
    if native_id:
        return json.dumps([turn, native_id], ensure_ascii=False, separators=(",", ":"))
    return None


def _output_text(output: Any) -> str | None:
    if isinstance(output, str):
        return output
    if not isinstance(output, Mapping):
        return None
    streams = [output[key] for key in ("stdout", "stderr") if isinstance(output.get(key), str)]
    for key in ("content", "text", "output", "result", "body"):
        value = output.get(key)
        if isinstance(value, str) and (value or not any(streams)):
            return value
    if streams:
        return "\n".join(text for text in streams if text)
    file = output.get("file")
    if isinstance(file, Mapping) and isinstance(file.get("content"), str):
        return file["content"]
    return None


def _host_id(host: str) -> str:
    canonical = canonical_user_plugin_host(host)
    if canonical is None:
        raise ValueError(f"unknown_user_plugin_host: {host!r}")
    return canonical


def _reject_project_tool(
    _name: str, _category: str, _target: str | None, _data: Mapping[str, Any]
) -> DirectToolProjection:
    raise NotImplementedError("normalized events use direct call adaptation")


def normalized_graph_context(host: str, platform: str = "win32") -> DirectGraphContext:
    """Build the direct graph context for one user-plugin host and path platform."""
    canonical = _host_id(host)
    path_platform = "windows" if platform in {"win32", "windows", "nt"} else "posix"
    # The SpecStory projection already accepts normalized command and path keys.
    # Graph node references still carry the live host's identity.
    trace_context = {
        "source": "github",
        "channel": f"{canonical}-native-hook",
        "dialect": "specstory",
        "path_platform": path_platform,
    }
    return DirectGraphContext(
        dialect=DirectGraphDialect(
            node_prefix="",
            source_ref_type=f"{canonical}_hook",
            tool_call_ref_type=f"{canonical}_tool_use",
            edge_prefix="RQ4",
        ),
        project_tool=_reject_project_tool,
        scoped_action_key=lambda session_id, _run_id, _actor_id, call_id: (
            f"{session_id}:{call_id}"
        ),
        adapt_call=lambda call, request: adapt_call(
            call, trace_context, cwd=request.cwd if request is not None else None
        ),
    )


@dataclass
class _SessionEvents:
    turn: str | None = None
    latest_prompt_sequence: int = -1
    positions: dict[str, tuple[str, int]] = field(default_factory=dict)

    def position(self, event: NormalizedEvent, session_id: str) -> tuple[str, int]:
        position = self.positions.get(event.event_id)
        if position is None:
            fallback_turn = (
                event.event_id
                if event.event_type == "user_prompt"
                else self.turn or session_id
            )
            position = (event.turn_id or fallback_turn, len(self.positions))
            self.positions[event.event_id] = position
        return position


def _to_core_decision(
    decisions: Sequence[GovernanceDecision], *, is_pre: bool = False
) -> CoreDecision:
    if is_pre:
        for decision in decisions:
            if (
                not decision.allow_execution
                and decision.action == InterventionAction.BLOCK_PRE
            ):
                payload = decision.payload
                message = payload.message if payload is not None else None
                return CoreDecision(
                    action="deny_pre",
                    subtype=decision.audit.policy_subtype,
                    reason_code=decision.audit.reason_code,
                    agent_text=message,
                    user_text=message,
                    delivery_ids=(payload.delivery_id,) if payload is not None else (),
                )

    guidance = []
    for decision in decisions:
        payload = decision.payload
        if (
            decision.action in {InterventionAction.REMIND_POST, InterventionAction.GUIDE_POST}
            and payload is not None
            and payload.message.strip()
        ):
            guidance.append((decision, payload))
    if not guidance:
        return CoreDecision()

    first, _ = guidance[0]
    return CoreDecision(
        action="inject_context",
        subtype=first.audit.policy_subtype,
        reason_code=first.audit.reason_code,
        context="\n\n".join(dict.fromkeys(payload.message for _, payload in guidance)),
        delivery_ids=tuple(dict.fromkeys(payload.delivery_id for _, payload in guidance)),
    )


class NormalizedBridge:
    """Dispatch serialized adapter events in the order received for each session.

    The adapter supplies stable event IDs, canonical arguments and trusted
    lifecycle evidence. Text from tool output is treated as the observed body. Set
    ``metadata["output_truncated"]`` when the body is incomplete. A tool name
    map can classify native names when the event omits its canonical name.
    Map values can be canonical categories or names recognized by the engine.
    """

    def __init__(self, *, host: str, tool_name_map: Mapping[str, str] | None = None) -> None:
        self._host = _host_id(host)
        self._tool_name_map = dict(tool_name_map or {})
        self._events: WeakKeyDictionary[NativeSession, _SessionEvents] = WeakKeyDictionary()

    def handle_bound(
        self,
        session: NativeSession,
        event: NormalizedEvent,
        facts: Mapping[str, Any] | None = None,
    ) -> CoreDecision:
        """Send one event to its bound session and return the deliverable decision."""
        host, _, conversation_id, actor_id, generation = session.scope
        if (
            canonical_user_plugin_host(host) != self._host
            or canonical_user_plugin_host(event.host) != self._host
            or event.conversation_id != conversation_id
            or event.actor_id != actor_id
            or event.generation != generation
        ):
            raise ValueError("foreign_normalized_event")

        kind = event.event_type
        if kind in {"session_start", "subagent_start", "subagent_stop"}:
            return CoreDecision()
        trusted_prompt = event.user_prompt if event.is_trusted_human_input else None
        if kind == "user_prompt" and not (trusted_prompt and trusted_prompt.strip()):
            return CoreDecision()

        state = self._events.get(session)
        if state is None:
            state = _SessionEvents()
            self._events[session] = state
        turn, sequence = state.position(event, session.session_id)
        if kind == "turn_end":
            return _to_core_decision(session.boundary(turn=turn, kind="turn_end"))

        replay = ReplayEvent(
            event_id=event.event_id,
            trace_id=session.session_id,
            order_key=(sequence,),
            kind="message",
            cwd=event.cwd,
            source_ref={
                "host": self._host,
                "surface": event.surface,
                "turn_id": turn,
                "step_index": event.step_index,
                "native_event_name": event.native_event_name,
            },
        )
        if kind == "user_prompt":
            replay = replace(
                replay,
                role="user",
                origin="human",
                content=trusted_prompt,
                visible_text=trusted_prompt,
            )
            decisions = session.boundary(turn=turn, kind="user", event=replay)
            if sequence > state.latest_prompt_sequence:
                state.turn = turn
                state.latest_prompt_sequence = sequence
            return _to_core_decision(decisions)
        if kind == "assistant_reply":
            replay = replace(
                replay,
                role="assistant",
                origin="agent",
                content=event.assistant_text,
                visible_text=event.assistant_text,
            )
            return _to_core_decision(session.boundary(turn=turn, kind="reply", event=replay))
        if kind == "context_reset":
            replay = replace(replay, kind="context_reset")
            return _to_core_decision(session.boundary(turn=turn, kind="reset", event=replay))
        if kind in {"tool_pre", "tool_post", "tool_failure"}:
            return self._handle_tool(
                session, event, replay, turn=turn, sequence=sequence, facts=facts
            )
        return CoreDecision()

    def _handle_tool(
        self,
        session: NativeSession,
        event: NormalizedEvent,
        replay: ReplayEvent,
        *,
        turn: str,
        sequence: int,
        facts: Mapping[str, Any] | None = None,
    ) -> CoreDecision:
        name = event.canonical_tool_name or self._tool_name_map.get(event.native_tool_name or "")
        tool_name = normalized_tool_name(name, event.native_tool_name)

        call_id = normalized_tool_call_id(turn, event.tool_call_id)
        arguments = dict(event.arguments)
        replay = replace(
            replay,
            call_id=call_id,
            tool_name_raw=tool_name,
            arguments=arguments,
            argument_status="valid",
            source_ref={
                **replay.source_ref,
                "native_tool_name": event.native_tool_name,
                "tool_use_id": event.tool_call_id,
            },
        )
        if event.event_type == "tool_pre":
            call_id = call_id or event.event_id
            replay = replace(replay, kind="tool_call", call_id=call_id)
            call = PendingCall(
                trace_id=replay.trace_id,
                call_id=call_id,
                original_call_id=None,
                message_index=sequence,
                call_index=0,
                tool_name_raw=tool_name,
                arguments_raw=None,
                arguments=arguments,
                argument_status="valid",
                source_ref=replay.source_ref,
            )
            decision = session.pre(
                turn=turn,
                attempt=event.event_id,
                call=call,
                event=replay,
                facts=dict(facts) if isinstance(facts, Mapping) else None,
            )
            return _to_core_decision((decision,), is_pre=True)

        succeeded = event.tool_succeeded
        if event.event_type == "tool_failure" or event.tool_error:
            succeeded = False
        output = event.tool_output
        text = _output_text(output)
        if text is None and output is not None:
            try:
                text = json.dumps(output, ensure_ascii=False, sort_keys=True, default=str)
            except (TypeError, ValueError):
                text = str(output)
        if text is None:
            text = _output_text(event.metadata.get("result_details"))
        has_output = output is not None or text is not None
        if text is None:
            text = event.tool_error
        truncated = event.metadata.get("output_truncated") is True
        status = result_status = "unknown"
        if succeeded is False:
            status = result_status = "error"
        else:
            if succeeded is True:
                status = "success"
                if has_output:
                    result_status = "complete"
            if truncated:
                result_status = "partial"
        replay = replace(
            replay,
            kind="tool_result",
            content=text,
            status=status,
            result_status=result_status,
            source_ref={**replay.source_ref, "partial": True} if truncated else replay.source_ref,
        )
        if text is None:
            replay = set_field_status(replay, "content", "missing")
        post_facts: dict[str, Any] = dict(facts) if isinstance(facts, Mapping) else {}
        post_facts.setdefault("call_succeeded", succeeded)
        return _to_core_decision(
            session.post(turn=turn, event=replay, facts=post_facts)
        )
