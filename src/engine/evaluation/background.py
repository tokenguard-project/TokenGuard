"""Conservative background lifecycle evidence, without rewriting result events."""

from __future__ import annotations

import re
from dataclasses import replace
from collections.abc import Mapping
from typing import Any

from src.engine.modeling.graph.events import AgentEvent
from src.engine.modeling.observation.background import (
    _EXIT,
    _POLL_TOOLS,
    _pair_notification,
    append_background_ends,
    arguments_dict,
    command_background,
    poll_target,
    poll_shows_end,
    receipt_identity,
)


def complete_missing_results(events):
    """Record completion evidence without inventing a tool result."""
    ordered = sorted(events, key=lambda event: (event.order_key, event.event_id))
    returned = {event.call_id for event in ordered if event.kind == "tool_result"}
    returned.update(completion["call_id"] for event in ordered
                    for completion in event.source_ref.get("call_completions", ()))
    pending = []
    output = []
    for event in ordered:
        completions = list(event.source_ref.get("call_completions", ()))
        next_step = event.kind == "tool_call" or (
            event.kind == "message" and event.role in {"assistant", "agent"}
            and event.origin != "client")
        if next_step:
            remaining = []
            for call in pending:
                same_batch = call.batch_id and (call.batch_id == event.batch_id or (
                    call.order_key[0] == event.order_key[0]))
                if (call.agent_run or "main") != (event.agent_run or "main") or same_batch:
                    remaining.append(call)
                    continue
                completions.append({"call_id":call.call_id, "status":"unknown",
                                    "completion_evidence":"next_agent_step"})
            pending = remaining
        if completions != event.source_ref.get("call_completions", []):
            event = replace(event, source_ref={**event.source_ref, "call_completions":completions})
        output.append(event)
        if event.kind != "tool_call" or not event.call_id or event.call_id in returned:
            continue
        if command_background(event.arguments if event.arguments is not None else event.arguments_raw):
            continue
        ref = event.source_ref
        status = None
        if ref.get("exit_code") is not None:
            try:
                status = "success" if int(ref["exit_code"]) == 0 else "error"
            except (TypeError, ValueError):
                pass
        native_value = ref.get("native_status", event.status)
        if ref.get("is_error") is True or native_value is True:
            status = "error"
        elif status is None and (ref.get("is_error") is False or native_value is False):
            status = "success"
        native = str(native_value or "").casefold()
        if status is None and native in {"running", "in_progress", "pending"}:
            continue
        if status is None and native in {"completed", "success", "done", "failed", "error", "cancelled"}:
            status = "success" if native in {"completed", "success", "done"} else "error"
        if status is None and (ref.get("native_error") or ref.get("error")):
            status = "error"
        if status is None:
            pending.append(event)
        else:
            completions.append({"call_id":event.call_id, "status":status,
                                "completion_evidence":"recorded_outcome"})
            output[-1] = replace(event, source_ref={**ref, "call_completions":completions})
    return output


def complete_background_results(events):
    """Apply body-based completion to frozen inputs while retaining existing events."""
    if not any(event.kind == "tool_result" and "Tool is running as a background task with task id:"
               in (event.content or "") for event in events):
        return list(events)
    raw_calls, specs = [], []
    closed = {event.call_id for event in events if event.kind == "background_end"}
    for index, event in enumerate(events):
        spec = {"kind":event.kind, "order_key":event.order_key, "original_call_id":event.call_id,
                "content":event.content, "source_ref":{**event.source_ref, "source_event_id":event.event_id}}
        if event.kind == "tool_call":
            raw_calls.append({"message_index":index, "call_index":0, "tool_name":event.tool_name_raw,
                              "arguments":event.arguments if event.arguments is not None else event.arguments_raw})
            spec["call_location"] = (index,0)
        specs.append(spec)
    output = list(events)
    for spec in append_background_ends(raw_calls,specs):
        ref = spec.get("source_ref") or {}
        call_id = spec.get("original_call_id")
        if (spec["kind"] != "background_end" or not spec.get("number_after_existing")
                or ref.get("background_kind") != "antigravity" or call_id in closed):
            continue
        closed.add(call_id)
        output.append(AgentEvent(
            event_id=ref["source_event_id"] + "-background-end-" + call_id,
            trace_id=events[0].trace_id, order_key=tuple(spec["order_key"]),
            kind="background_end", call_id=call_id, status=spec.get("status"), source_ref=ref,
        ))
    return sorted(output,key=lambda event:(event.order_key,event.event_id))


def notification_ends(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Only queue notifications count; later attachment delivery is a duplicate."""
    if record.get("type") != "queue-operation" or record.get("isSidechain") is True:
        return []
    def strings(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, Mapping):
            for item in value.values():
                yield from strings(item)
        elif isinstance(value, list):
            for item in value:
                yield from strings(item)
    found = []
    for text in strings(record):
        for block in re.findall(r"<task-notification>[\s\S]*?</task-notification>", text):
            call = re.search(r"<tool-use-id>\s*([^<]+?)\s*</tool-use-id>", block)
            task = re.search(r"<task-id>\s*([^<]+?)\s*</task-id>", block)
            status = re.search(r"<status>\s*(completed|failed|killed)\s*</status>", block)
            if status:
                found.append({"original_call_id": call.group(1) if call else None,
                              "status": "success" if status.group(1) == "completed" else "error",
                              "notification_tool_use_id": call.group(1) if call else None,
                              "notification_task_id": task.group(1) if task else None,
                              "notification_status": status.group(1)})
    return found
