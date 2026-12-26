"""Per-event provenance and result-visibility facts (RQ1 steps 2 and 4).

Only facts recorded in the source are restored here; nothing is judged.
Every new value lands in ``source_ref`` so the frozen event fields stay as the
readers produced them.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

from src.engine.evaluation.units import _message_identity, is_agent_message
from src.engine.modeling.observation.call_state import _background_receipt
from src.engine.semantics.results import (
    _PARTIAL_VIEW,
    _TRUNCATION,
    _UNCHANGED_STUB,
)
from src.engine.modeling.observation.records import ReplayEvent, TraceBundle

_AGENT_ROLES = frozenset({"assistant", "agent"})
_CLIENT_ROLES = frozenset({"system", "developer", "client"})

_USER_ACTION_PREFIXES: tuple[tuple[str, str], ...] = (
    ("<command-name>", "slash_command"),
    ("<command-message>", "slash_command"),
    ("<bash-input>", "user_shell"),
    ("<bash-stdout>", "user_shell"),
    ("<bash-stderr>", "user_shell"),
    ("<local-command-stdout>", "local_command_output"),
    ("<local-command-stderr>", "local_command_output"),
    ("<ide_opened_file>", "ide_open_file"),
    ("<ide_selection>", "ide_selection"),
    ("<turn_aborted>", "interrupt"),
    ("[Request interrupted", "interrupt"),
)

# Tags are matched by their opening text; the next character must close the
# tag or start its attributes, so ``<skillfoo`` never matches ``<skill``.
_CLIENT_TEMPLATE_TAGS = (
    "<task-notification",
    "<teammate-message",
    "<system-reminder",
    "<local-command-caveat",
    "<skill",
    "<recommended_plugins",
    "<command-args",
    "<environment_context",
    "<user_instructions",
    "<permissions instructions",
    "<INSTRUCTIONS",
)

_CLIENT_TEMPLATE_PREFIXES = (
    "Caveat: The messages below were generated",
    "This session is being continued from a previous conversation",
    "# AGENTS.md instructions",
    "Base directory for this skill:",
)

_ANY_OPEN_TAG = re.compile(r"<[^<>]+>")
_COMMAND_NAME = re.compile(r"<command-name>(.*?)</command-name>", re.DOTALL)
_OMITTED_COUNT = re.compile(r"(\d+) (tokens|lines|characters) truncated")


def _starts_with_tag(text: str, tag: str) -> bool:
    if not text.startswith(tag):
        return False
    rest = text[len(tag):]
    return bool(rest) and (rest[0] == ">" or rest[0].isspace())


def _user_message_class(text: str, source_ref: dict[str, Any]) -> str:
    stripped = text.lstrip()
    if any(stripped.startswith(tag) for tag, _kind in _USER_ACTION_PREFIXES):
        return "user_action_report"
    if source_ref.get("is_meta") is True:
        return "client_template"
    if source_ref.get("is_meta") is False:
        return "user_written"
    if any(_starts_with_tag(stripped, tag) for tag in _CLIENT_TEMPLATE_TAGS):
        return "client_template"
    if any(stripped.startswith(prefix) for prefix in _CLIENT_TEMPLATE_PREFIXES):
        return "client_template"
    if (
        _ANY_OPEN_TAG.match(stripped)
        or stripped.startswith("[Image")
        or "AGENTS.md instructions" in text
        or "CLAUDE.md instructions" in text
    ):
        return "unresolved"
    return "user_written"


def _user_action_kind(text: str) -> str | None:
    stripped = text.lstrip()
    for prefix, kind in _USER_ACTION_PREFIXES:
        if stripped.startswith(prefix):
            return kind
    return None


def _slash_command(text: str) -> str | None:
    match = _COMMAND_NAME.search(text)
    if match is None:
        return None
    return match.group(1) or None


def _user_facts(
    bundle: TraceBundle, event: ReplayEvent, source_ref: dict[str, Any]
) -> tuple[str, str, str | None, str | None]:
    """Return ``(message_class, operator, user_action_kind, slash_command)``."""
    source = bundle.source.strip().casefold()
    is_cline = "cline" in bundle.dialect.casefold()
    text = event.content or ""
    if source == "apb" or is_cline:
        if event.origin == "human":
            message_class = "user_written"
            operator = "simulated_user" if source == "apb" else "human"
        else:
            message_class = "client_template"
            operator = "client"
        return message_class, operator, None, None
    if event.origin != "human":
        return "client_template", "client", None, None

    message_class = _user_message_class(text, source_ref)
    operator = {
        "user_written": "human",
        "user_action_report": "human",
        "client_template": "client",
        "unresolved": "unknown",
    }[message_class]
    user_action_kind = None
    slash_command = None
    if message_class == "user_action_report":
        user_action_kind = _user_action_kind(text)
        if user_action_kind == "slash_command":
            slash_command = _slash_command(text)
    return message_class, operator, user_action_kind, slash_command


def _operator(event: ReplayEvent, source_ref: dict[str, Any]) -> str:
    role = str(event.role or "").casefold()
    if event.kind == "message" and role in _AGENT_ROLES:
        return "client" if source_ref.get("synthetic_model") else "agent"
    if event.kind == "message" and role in _CLIENT_ROLES:
        return "client"
    if event.kind == "tool_call":
        return "agent"
    if event.kind in {"tool_result", "background_end"}:
        return "tool"
    if event.kind in {"context_reset", "context_trim"}:
        return "client"
    return "unknown"


def _visible_ranges(content: str) -> list[list[int]]:
    """Character spans the Agent actually saw, truncation notices removed."""
    if not content:
        return []
    ranges: list[list[int]] = []
    cursor = 0
    for match in _TRUNCATION.finditer(content):
        if match.start() > cursor:
            ranges.append([cursor, match.start()])
        cursor = max(cursor, match.end())
    if len(content) > cursor:
        ranges.append([cursor, len(content)])
    return ranges


def _omitted(content: str) -> dict[str, Any] | None:
    for match in _TRUNCATION.finditer(content):
        counted = _OMITTED_COUNT.search(match.group())
        if counted is not None:
            return {"unit": counted.group(2), "count": int(counted.group(1))}
    return None


def _result_view(
    event: ReplayEvent, tool_name: str | None
) -> dict[str, Any]:
    content = event.content or ""
    if event.result_status == "missing" or not content:
        state = "missing"
    elif _UNCHANGED_STUB.match(content):
        state = "placeholder"
    elif tool_name is not None and _background_receipt(content, tool_name):
        state = "running"
    elif (
        event.result_status == "truncated"
        or _TRUNCATION.search(content)
        or _PARTIAL_VIEW.search(content)
    ):
        state = "truncated"
    else:
        state = "full"
    view: dict[str, Any] = {
        "state": state,
        "visible_chars": len(content),
        "visible_ranges": _visible_ranges(content),
        "omitted": _omitted(content),
    }
    partial = _PARTIAL_VIEW.search(content)
    if partial is not None:
        view["visible_lines"] = [int(partial.group(1)), int(partial.group(2))]
    return view


def _silent_reply_order_key(
    previous: tuple[int, ...] | None, following: tuple[int, ...]
) -> tuple[int, ...]:
    if not following or (previous is not None and previous >= following):
        raise ValueError(f"no strict order_key between {previous!r} and {following!r}")
    if previous is None:
        return following[:-1] + (following[-1] - 1,)
    if following[:len(previous)] == previous:
        return previous + (following[len(previous)] - 1,)
    return previous + (0,)


def with_silent_replies(bundle: TraceBundle) -> TraceBundle:
    """Restore one empty Agent message for a reply represented only by calls."""
    messages = {
        _message_identity(event, bundle)[0]
        for event in bundle.events
        if is_agent_message(event)
    }
    events: list[ReplayEvent] = []
    for event in bundle.events:
        # Native search calls join a turn already open; the synthesized reply
        # keeps sitting before the first call it had, so unit numbers stay.
        if event.kind == "tool_call" and not (event.source_ref or {}).get("native_search_call"):
            key, _index = _message_identity(event, bundle)
            if key not in messages:
                previous = events[-1].order_key if events else None
                try:
                    order_key = _silent_reply_order_key(previous, event.order_key)
                except ValueError as exc:
                    raise ValueError(
                        f"silent reply in trace {bundle.trace_id!r} before "
                        f"event {event.event_id!r}: {exc}"
                    ) from exc
                events.append(ReplayEvent(
                    event_id=f"{event.event_id}-reply",
                    trace_id=bundle.trace_id,
                    order_key=order_key,
                    kind="message",
                    role="assistant",
                    origin="agent",
                    content="",
                    visible_text="",
                    source_ref={**event.source_ref, "silent_reply": True},
                    timestamp=event.timestamp,
                ))
                messages.add(key)
        events.append(event)
    return replace(bundle, events=tuple(events))


def split_at_clear(bundle: TraceBundle) -> tuple[TraceBundle, ...]:
    """Split recorded user /clear commands while keeping original unit ids."""
    remaining_units = sum(
        is_agent_message(event) or event.kind == "tool_call" for event in bundle.events
    )
    groups: list[list[ReplayEvent]] = [[]]
    has_unit = False
    for event in bundle.events:
        if (
            event.kind == "message"
            and str(event.role or "").casefold() == "user"
            and event.source_ref.get("slash_command") == "/clear"
            and has_unit
            and remaining_units
        ):
            groups.append([])
            has_unit = False
        groups[-1].append(event)
        if is_agent_message(event) or event.kind == "tool_call":
            has_unit = True
            remaining_units -= 1
    if len(groups) == 1:
        return (bundle,)

    trace_ids = [bundle.trace_id] + [
        f"{bundle.trace_id}-clear-{index}" for index in range(1, len(groups))
    ]
    call_segments = {
        event.call_id: index
        for index, events in enumerate(groups)
        for event in events
        if event.kind == "tool_call" and event.call_id is not None
    }
    events_by_segment: list[list[ReplayEvent]] = [[] for _ in groups]
    for index, events in enumerate(groups):
        for event in events:
            owner = (
                call_segments.get(event.call_id, index)
                if event.kind in {"tool_result", "background_end"} else index
            )
            events_by_segment[owner].append(replace(event, trace_id=trace_ids[owner]))
    return tuple(
        replace(
            bundle, trace_id=trace_id, segment_of=bundle.trace_id, segment_index=index,
            events=tuple(events_by_segment[index]),
            calls=tuple(
                replace(call, trace_id=trace_id) for call in bundle.calls
                if call_segments[call.call_id] == index
            ),
            input_gaps=bundle.input_gaps if index == 0 else (),
        )
        for index, trace_id in enumerate(trace_ids)
    )


def with_event_facts(bundle: TraceBundle) -> TraceBundle:
    """Return a copy of ``bundle`` with provenance facts added to every event.

    Existing ``source_ref`` keys always win, so readers that already recorded a
    fact (APB's simulated-user operator) keep their value.
    """
    tool_names: dict[str, str] = {}
    for event in bundle.events:
        if event.kind == "tool_call" and event.call_id and event.tool_name_raw:
            tool_names[str(event.call_id)] = event.tool_name_raw

    events: list[ReplayEvent] = []
    for event in bundle.events:
        source_ref = dict(event.source_ref or {})
        role = str(event.role or "").casefold()
        facts: dict[str, Any] = {}
        if event.kind == "message" and role == "user":
            (
                message_class,
                operator,
                user_action_kind,
                slash_command,
            ) = _user_facts(bundle, event, source_ref)
            if bundle.parent_trace_id is not None and message_class == "user_written":
                message_class, operator = "agent_task", "parent_agent"
            facts["operator"] = operator
            facts["message_class"] = message_class
            if user_action_kind is not None:
                facts["user_action_kind"] = user_action_kind
            if slash_command is not None:
                facts["slash_command"] = slash_command
        else:
            facts["operator"] = _operator(event, source_ref)
            if bundle.parent_trace_id is not None and facts["operator"] == "agent":
                facts["operator"] = "subagent"
        if event.kind == "tool_result":
            facts["result_view"] = _result_view(
                event, tool_names.get(str(event.call_id)) if event.call_id else None
            )
        events.append(replace(event, source_ref={**facts, **source_ref}))
    return replace(bundle, events=tuple(events))
