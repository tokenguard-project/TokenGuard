"""Tool profile aggregator — per-session tool-level metrics from otel_spans.

Consumes claude_code.tool + claude_code.tool.execution spans.
Outputs ToolProfile instances. NOT redundancy findings.
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from sqlalchemy.orm import Session as DBSession

from src.engine.platform.schemas.tool_profile import ToolProfile
from src.engine.platform.storage.models import AgentAction, OtelSpan


def _parse_attrs(attributes_json: Any) -> dict[str, Any]:
    if attributes_json is None:
        return {}
    if isinstance(attributes_json, str):
        return json.loads(attributes_json)
    return dict(attributes_json)


def _parse_events(events_json: Any) -> list[dict[str, Any]]:
    if events_json is None:
        return []
    if isinstance(events_json, str):
        return json.loads(events_json)
    if isinstance(events_json, list):
        return events_json
    return []


def _get_tool_output_size(events: list[dict[str, Any]]) -> int | None:
    """Extract tool output content length from span events.

    Claude Code stores OTEL_LOG_TOOL_CONTENT output in a tool.output span event.
    Depending on exporter/version, the actual payload key may be tool.output,
    output, content, result, or text. Treat the existence of the event as proof
    that events_json is available even when the output is empty.
    """
    output_keys = ("tool.output", "output", "content", "result", "text")
    for e in events:
        if e.get("name") != "tool.output":
            continue
        attrs = e.get("attributes", {}) or {}
        for key in output_keys:
            content = attrs.get(key)
            if isinstance(content, str):
                return len(content)
        return 0
    return None


def _get_oc_tool_name(attrs: dict[str, Any]) -> str:
    return attrs.get("openclaw.toolName") or attrs.get("gen_ai.tool.name", "unknown")


def _get_oc_target(attrs: dict[str, Any]) -> str:
    """Extract target path from OpenClaw tool.params.* attributes."""
    for key, val in attrs.items():
        if key.startswith("openclaw.tool.params.") and isinstance(val, str):
            return val
    return ""


def compute_tool_profiles(db: DBSession, session_id: str) -> list[ToolProfile]:
    spans = (
        db.query(OtelSpan)
        .filter(OtelSpan.session_id == session_id)
        .order_by(OtelSpan.start_time_unix_nano, OtelSpan.received_at)
        .all()
    )

    if not spans:
        return _compute_action_tool_profiles(db, session_id)

    # Per-tool accumulators
    tool_stats: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "call_count": 0,
        "error_count": 0,
        "durations_ms": [],
        "result_sizes": [],
        "targets": [],  # (target, is_error) per call in order
        "targets_flat": [],
        "errors": [],
    })

    # Walk spans in order, pairing tool → execution
    for span in spans:
        if span.span_name == "claude_code.tool":
            attrs = _parse_attrs(span.attributes_json)
            tool_name = attrs.get("tool_name", "unknown")
            target = attrs.get("file_path", "")
            stats = tool_stats[tool_name]
            stats["call_count"] += 1
            stats["targets"].append((target, False))  # error flag filled by execution

            # Check events_json for tool.output content size
            evts = _parse_events(span.events_json)
            size = _get_tool_output_size(evts)
            if size is not None:
                stats["result_sizes"].append(size)

        elif span.span_name == "claude_code.tool.execution":
            attrs = _parse_attrs(span.attributes_json)
            success = attrs.get("success", True)
            duration = attrs.get("duration_ms", 0)
            is_error = isinstance(success, (bool,)) and not success

            # Find the last tool span to attribute this execution to
            # In practice tool+execution are interleaved, so find the last tool_name
            # by scanning backwards for the most recent tool span without an execution yet
            tool_name = None
            for prev in reversed(tool_stats.keys()):
                stats = tool_stats[prev]
                if stats["call_count"] > len(stats["durations_ms"]):
                    tool_name = prev
                    break
            if tool_name is None:
                # Fallback: use the last tool span seen
                tool_names = list(tool_stats.keys())
                if tool_names:
                    tool_name = tool_names[-1]

            stats = tool_stats[tool_name]
            stats["durations_ms"].append(duration)
            if is_error:
                stats["error_count"] += 1
                error_message = (
                    attrs.get("error")
                    or attrs.get("error_message")
                    or span.status_message
                    or "ERROR"
                )
                stats["errors"].append(str(error_message))
                # Mark the last target as error
                if stats["targets"]:
                    last_target, _ = stats["targets"][-1]
                    stats["targets"][-1] = (last_target, True)

        elif span.span_name == "openclaw.tool.execution":
            attrs = _parse_attrs(span.attributes_json)
            tool_name = _get_oc_tool_name(attrs)
            target = _get_oc_target(attrs)
            error_category = attrs.get("openclaw.errorCategory")
            is_error = bool(error_category)

            duration = attrs.get("duration_ms", 0)
            if not duration and span.start_time_unix_nano and span.end_time_unix_nano:
                duration = (span.end_time_unix_nano - span.start_time_unix_nano) / 1_000_000

            stats = tool_stats[tool_name]
            stats["call_count"] += 1
            stats["targets"].append((target, is_error))
            stats["durations_ms"].append(duration)

            if is_error:
                stats["error_count"] += 1
                stats["errors"].append(str(error_category))

            evts = _parse_events(span.events_json)
            size = _get_tool_output_size(evts)
            if size is not None:
                stats["result_sizes"].append(size)

    # ── Build ToolProfile list ──
    profiles: list[ToolProfile] = []
    for tool_name, stats in sorted(tool_stats.items()):
        call_count = stats["call_count"]
        error_count = stats["error_count"]
        durations = stats["durations_ms"]
        result_sizes = stats["result_sizes"]

        # retry_count_by_target: max consecutive same (target, is_error)
        max_consecutive = 0
        current_streak = 0
        prev_target: tuple[str, bool] | None = None
        for tgt in stats["targets"]:
            if prev_target is not None and tgt == prev_target:
                current_streak += 1
            else:
                current_streak = 1
            if current_streak > max_consecutive:
                max_consecutive = current_streak
            prev_target = tgt

        max_same_error_repeat = 0
        current_error_streak = 0
        prev_error: str | None = None
        for error in stats["errors"]:
            if prev_error is not None and error == prev_error:
                current_error_streak += 1
            else:
                current_error_streak = 1
            max_same_error_repeat = max(max_same_error_repeat, current_error_streak)
            prev_error = error

        # Find the most common target
        targets_only = [t[0] for t in stats["targets"] if t[0]]
        top_target = max(set(targets_only), key=targets_only.count) if targets_only else None
        has_result_size_data = len(result_sizes) > 0

        profiles.append(ToolProfile(
            session_id=session_id,
            tool_name=tool_name,
            target=top_target,
            call_count=call_count,
            error_count=error_count,
            error_rate=error_count / call_count if call_count > 0 else 0.0,
            avg_duration_ms=sum(durations) / len(durations) if durations else None,
            max_duration_ms=max(durations) if durations else None,
            avg_result_size=sum(result_sizes) / len(result_sizes) if has_result_size_data else None,
            empty_result_rate=sum(1 for s in result_sizes if s < 10) / len(result_sizes)
            if has_result_size_data else None,
            empty_result_source="events_json" if has_result_size_data else "unknown",
            retry_count=max_consecutive,
            retry_count_by_target=max_consecutive,
            same_error_repeat_count=max_same_error_repeat,
        ))

    return profiles


def _compute_action_tool_profiles(db: DBSession, session_id: str) -> list[ToolProfile]:
    actions = (
        db.query(AgentAction)
        .filter(AgentAction.session_id == session_id)
        .order_by(AgentAction.started_at.asc(), AgentAction.id.asc())
        .all()
    )
    if not actions:
        return []

    tool_stats: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "call_count": 0,
        "error_count": 0,
        "durations_ms": [],
        "result_sizes": [],
        "targets": [],
        "errors": [],
    })

    for action in actions:
        tool_name = action.name or action.action_type or "unknown"
        target = action.target or ""
        is_error = action.status not in (None, "ok", "success", "completed")
        stats = tool_stats[tool_name]
        stats["call_count"] += 1
        stats["targets"].append((target, is_error))
        if is_error:
            stats["error_count"] += 1
            stats["errors"].append(action.error_message or action.status or "error")
        if action.started_at is not None and action.ended_at is not None:
            duration_ms = (action.ended_at - action.started_at).total_seconds() * 1000
            stats["durations_ms"].append(duration_ms)
        if action.estimated_result_tokens:
            stats["result_sizes"].append(action.estimated_result_tokens * 4)

    profiles: list[ToolProfile] = []
    for tool_name, stats in sorted(tool_stats.items()):
        targets_only = [target for target, _ in stats["targets"] if target]
        top_target = max(set(targets_only), key=targets_only.count) if targets_only else None
        durations = stats["durations_ms"]
        result_sizes = stats["result_sizes"]

        max_consecutive = 0
        current_streak = 0
        previous_target: tuple[str, bool] | None = None
        for target in stats["targets"]:
            if previous_target is not None and target == previous_target:
                current_streak += 1
            else:
                current_streak = 1
            max_consecutive = max(max_consecutive, current_streak)
            previous_target = target

        max_same_error_repeat = 0
        current_error_streak = 0
        previous_error: str | None = None
        for error in stats["errors"]:
            if previous_error is not None and error == previous_error:
                current_error_streak += 1
            else:
                current_error_streak = 1
            max_same_error_repeat = max(max_same_error_repeat, current_error_streak)
            previous_error = error

        profiles.append(ToolProfile(
            session_id=session_id,
            tool_name=tool_name,
            target=top_target,
            call_count=stats["call_count"],
            error_count=stats["error_count"],
            error_rate=stats["error_count"] / stats["call_count"] if stats["call_count"] else 0.0,
            avg_duration_ms=sum(durations) / len(durations) if durations else None,
            max_duration_ms=int(max(durations)) if durations else None,
            avg_result_size=sum(result_sizes) / len(result_sizes) if result_sizes else None,
            empty_result_rate=sum(1 for size in result_sizes if size < 10) / len(result_sizes)
            if result_sizes else None,
            empty_result_source="estimated_result_tokens" if result_sizes else "unknown",
            retry_count=max_consecutive,
            retry_count_by_target=max_consecutive,
            same_error_repeat_count=max_same_error_repeat,
        ))

    return profiles
