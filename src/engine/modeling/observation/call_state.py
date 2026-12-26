"""Shared call-outcome derivation for recorded tool calls."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from src.engine.modeling.observation.background import command_background, receipt_identity
from src.engine.modeling.observation.records import ReplayEvent
from src.engine.modeling.tool_result import TOOL_CALL_CANCELLED, tool_result_async_accepted
from src.engine.semantics.results import TOOL_RESULT_FAILURE

# fix1126-d (attr-pri2 P2-2): explicit apply_patch rejection wording.
_PATCH_FAILED = re.compile(
    r"(?i)(?:^|:\s*)apply_patch verification failed:"
    r"|(?:^|:\s*)failed to find expected lines"
    r"|(?:^|:\s*)failed to find context")


@dataclass(frozen=True)
class CallState:
    """Read-only facts known from a call's result history at one cutoff."""

    status: str
    content: str | None
    first_result_at: float
    status_known_at: float | None
    execution_ended_at: float | None
    background: bool
    execution_status: str | None = None


def _synthesize_call_state(
    history: Sequence[tuple[float, ReplayEvent]], *,
    background_end: float | None = None,
    tool_name: str = "",
    forced_background: bool = False,
    execution_status: str | None = None,
) -> CallState:
    explicit = set()
    content = None
    known_at = None
    background = forced_background
    executed = False
    patch_failed = False
    accepted_only = False
    for when, event in history:
        if TOOL_CALL_CANCELLED.search(event.content or ""):
            continue
        if tool_result_async_accepted(event.content or "", tool_name):
            # An async ask's accepted receipt is not an execution result and
            # never supplies a completion time (G04).
            accepted_only = True
            content = event.content
            background = True
            continue
        executed = True
        if event.status in {"success", "error"}:
            explicit.add(event.status)
            if known_at is None:
                known_at = when
        elif TOOL_RESULT_FAILURE.search(event.content or ""):
            explicit.add("error")
            if known_at is None:
                known_at = when
        if event.content:
            content = event.content
            background = background or _background_receipt(event.content, tool_name)
            if _PATCH_FAILED.search(event.content):
                # fix1126-d (attr-pri2 P2-2): a rejected apply_patch is an
                # explicit failure even when the harness envelope says only
                # "Script completed"; later write/read decisions read this state.
                patch_failed = True
    status = (next(iter(explicit)) if len(explicit) == 1 else "unknown") if executed else "not_executed"
    if patch_failed and status != "error":
        status = "error"
    if accepted_only and not executed:
        status = "unknown"
        known_at = None
    return CallState(
        status=status,
        content=content, first_result_at=history[0][0], status_known_at=known_at,
        execution_ended_at=(None if accepted_only and not executed
                            else background_end if background else history[0][0]),
        background=background,
        execution_status=execution_status,
    )


def _background_receipt(content: str, tool_name: str) -> bool:
    return receipt_identity(content, tool_name) is not None


def completion_call_state(when: float, status: str) -> CallState:
    """An end proof has no returned content and does not imply success."""
    return CallState(status=status, content=None, first_result_at=when,
                     status_known_at=when if status in {"success", "error"} else None,
                     execution_ended_at=when, background=False, execution_status=status)


def call_states_as_of(
    events: Sequence[ReplayEvent], *, before: float | None = None,
    background_ends: Mapping[str, float] | None = None,
) -> dict[str, CallState]:
    """Aggregate only results already visible before a graph position.

    Content completeness and explicit outcome are independent. Background
    closure is supplied by the lifecycle adapter, never inferred from a
    successful launch receipt or from the absence of later output.
    """
    histories: dict[str, list[tuple[float, ReplayEvent]]] = {}
    tool_names = {}
    forced_background = set()
    endings = dict(background_ends or {})
    execution_statuses = {}
    completions = {}
    for index, event in enumerate(events):
        when = float(index)
        if before is not None and when >= before:
            break
        if event.kind == "tool_call" and event.call_id:
            tool_names[event.call_id] = event.tool_name_raw or ""
            if command_background(event.arguments if event.arguments is not None else event.arguments_raw):
                forced_background.add(event.call_id)
        if event.kind == "background_end" and event.call_id:
            endings.setdefault(event.call_id, when)
            execution_statuses.setdefault(event.call_id, event.status)
        if event.kind == "tool_result" and event.call_id:
            histories.setdefault(event.call_id, []).append((when, event))
        for completion in event.source_ref.get("call_completions", ()):
            completions.setdefault(completion["call_id"], (when, completion["status"]))
    states = {}
    for call_id, history in histories.items():
        ended_at = endings.get(call_id)
        if before is not None and ended_at is not None and ended_at >= before:
            ended_at = None
        states[call_id] = _synthesize_call_state(history, background_end=ended_at,
                                                 tool_name=tool_names.get(call_id, ""),
                                                 forced_background=call_id in forced_background,
                                                 execution_status=execution_statuses.get(call_id))
    for call_id, (when, status) in completions.items():
        if call_id not in states:
            states[call_id] = completion_call_state(when, status)
    return states


class PrefixCallStates:
    """``call_states_as_of(events, before=position)`` at an advancing position.

    Builders ask for the same prefix aggregate at every tool call.  Rebuilding
    it from the event list each time is quadratic in the trace length; this
    keeps the aggregation state and recomputes only the calls whose own result
    history changed since the last cutoff.  The returned mapping is the same
    live dict; callers only read it during the call.
    """

    def __init__(self, events: Sequence[ReplayEvent]) -> None:
        self._events = events
        self._position = 0
        self._tool_names: dict[str, str] = {}
        self._forced_background: set[str] = set()
        self._histories: dict[str, list[tuple[float, ReplayEvent]]] = {}
        self._endings: dict[str, float] = {}
        self._execution_statuses: dict[str, str] = {}
        self._completions: dict[str, tuple[float, str]] = {}
        self._dirty: set[str] = set()
        self.states: dict[str, CallState] = {}

    @property
    def position(self) -> int:
        return self._position

    def advance_to(self, position: int) -> dict[str, CallState]:
        """Advance the prefix to *position*; positions never move backwards."""
        if position < self._position:
            raise ValueError("PrefixCallStates positions must not move backwards")
        events = self._events
        while self._position < position:
            index = self._position
            event = events[index]
            when = float(index)
            if event.kind == "tool_call" and event.call_id:
                self._tool_names[event.call_id] = event.tool_name_raw or ""
                if command_background(
                    event.arguments if event.arguments is not None else event.arguments_raw
                ):
                    self._forced_background.add(event.call_id)
            if event.kind == "background_end" and event.call_id:
                if event.call_id not in self._endings:
                    self._endings[event.call_id] = when
                    self._execution_statuses[event.call_id] = event.status
                self._dirty.add(event.call_id)
            if event.kind == "tool_result" and event.call_id:
                self._histories.setdefault(event.call_id, []).append((when, event))
                self._dirty.add(event.call_id)
            for completion in event.source_ref.get("call_completions", ()):
                call_id = completion["call_id"]
                if call_id not in self._completions:
                    self._completions[call_id] = (when, completion["status"])
                    self._dirty.add(call_id)
            self._position += 1
        for call_id in self._dirty:
            history = self._histories.get(call_id)
            if history:
                self.states[call_id] = _synthesize_call_state(
                    history,
                    background_end=self._endings.get(call_id),
                    tool_name=self._tool_names.get(call_id, ""),
                    forced_background=call_id in self._forced_background,
                    execution_status=self._execution_statuses.get(call_id),
                )
            elif call_id in self._completions:
                self.states[call_id] = completion_call_state(*self._completions[call_id])
            else:
                self.states.pop(call_id, None)
        self._dirty.clear()
        return self.states


def _call_state_keys(state: CallState) -> dict[str, str]:
    keys = {"evidence_protocol": "rq1-v1", "call_status": state.status,
            "call_first_result_at": str(state.first_result_at),
            "call_background": str(state.background).lower()}
    if state.execution_status is not None:
        keys["call_execution_status"] = state.execution_status
    for name, value in (("call_status_known_at", state.status_known_at),
                        ("call_execution_ended_at", state.execution_ended_at)):
        if value is not None:
            keys[name] = str(value)
    return keys
