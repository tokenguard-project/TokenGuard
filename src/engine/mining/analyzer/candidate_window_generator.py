"""Candidate window generator — high-recall, low-precision screening.

Scans otel_spans for suspicious behavior fragments. Outputs NoProgressCandidate
instances. These are NOT confirmed redundancy findings — they are input to
manual annotation (redundancy_annotation.v2) or future v2 detectors.

Strategy: walk spans in time order, detect 5 signal patterns.
"""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy.orm import Session as DBSession

from src.engine.mining.analyzer.outcome_classifier import classify_session_outcome
from src.engine.platform.schemas.no_progress_candidate import NoProgressCandidate
from src.engine.platform.storage.models import OtelSpan

# Tools that indicate concrete output / progress
_PROGRESS_TOOLS = {"Write", "Edit", "NotebookEdit"}

# Tools that indicate information gathering (new hypothesis formation)
_INFO_TOOLS = {"Read", "Grep", "WebSearch", "WebFetch", "Glob"}

_READ_ONLY_TOOLS = _PROGRESS_TOOLS | _INFO_TOOLS | {
    "Bash", "PowerShell", "Task", "TodoWrite", "Skill", "AskUserQuestion"
}


def _parse_attrs(attributes_json: Any) -> dict[str, Any]:
    if attributes_json is None:
        return {}
    if isinstance(attributes_json, str):
        return json.loads(attributes_json)
    return dict(attributes_json)


def _span_tokens(attrs: dict[str, Any]) -> int:
    """Sum all token-related fields on a span's attributes (CC + OpenClaw)."""
    total = 0
    for key in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens"):
        val = attrs.get(key, 0)
        if isinstance(val, (int, float)):
            total += int(val)
    for key in ("openclaw.tokens.input", "openclaw.tokens.output",
                "openclaw.tokens.cache_read", "openclaw.tokens.cache_write"):
        val = attrs.get(key, 0)
        if isinstance(val, (int, float)):
            total += int(val)
    return total


def _get_tool_name(attrs: dict[str, Any]) -> str:
    """Extract tool name from either Claude Code or OpenClaw attributes."""
    return (
        attrs.get("tool_name")
        or attrs.get("openclaw.toolName")
        or attrs.get("gen_ai.tool.name", "")
    )


def _is_llm_span(name: str) -> bool:
    return name in ("claude_code.llm_request", "openclaw.model.call", "openclaw.model.usage")


def _is_tool_call_span(name: str) -> bool:
    return name in ("claude_code.tool", "openclaw.tool.execution")


def _is_tool_exec_span(name: str) -> bool:
    """CC has separate execution spans; OC tool.execution doubles as both."""
    return name in ("claude_code.tool.execution", "openclaw.tool.execution")


def _is_interaction_span(name: str) -> bool:
    return name in ("claude_code.interaction", "openclaw.context.assembled")


def generate_candidate_windows(db: DBSession, session_id: str) -> list[NoProgressCandidate]:
    spans = (
        db.query(OtelSpan)
        .filter(OtelSpan.session_id == session_id)
        .order_by(OtelSpan.start_time_unix_nano)
        .all()
    )

    if not spans:
        return []

    candidates: list[NoProgressCandidate] = []
    cid_counter = 0

    def _next_id() -> str:
        nonlocal cid_counter
        cid_counter += 1
        return f"{session_id}-cw-{cid_counter:03d}"

    candidates.extend(_detect_high_tokens_without_artifact(spans, session_id, _next_id))
    candidates.extend(_detect_repeated_failure_without_info(spans, session_id, _next_id))
    candidates.extend(_detect_planning_loop(spans, session_id, _next_id, db))
    candidates.extend(_detect_blocked_without_completion(spans, session_id, _next_id, db))
    candidates.extend(_detect_subagent_without_parent_progress(spans, session_id, _next_id))

    return candidates


# ── Detector 1: high tokens without artifact ──

def _detect_high_tokens_without_artifact(
    spans: list[OtelSpan], session_id: str, next_id: callable
) -> list[NoProgressCandidate]:
    results: list[NoProgressCandidate] = []
    window_spans: list[OtelSpan] = []
    window_tokens = 0
    window_errors = 0

    def flush():
        nonlocal window_spans, window_tokens, window_errors
        if len(window_spans) >= 5 and window_tokens > 10000:
            results.append(NoProgressCandidate(
                candidate_id=next_id(),
                session_id=session_id,
                trace_id=window_spans[0].trace_id,
                span_ids=[s.span_id for s in window_spans],
                total_tokens=window_tokens,
                tool_call_count=len([s for s in window_spans if _is_tool_call_span(s.span_name)]),
                error_count=window_errors,
                progress_signal_count=0,
                reason_code="high_tokens_without_artifact",
                evidence_level="high",
                detectability="otel_only",
                token_attribution_method="direct_span_usage",
            ))
        window_spans = []
        window_tokens = 0
        window_errors = 0

    for span in spans:
        attrs = _parse_attrs(span.attributes_json)
        tool_name = _get_tool_name(attrs)

        if span.span_name == "openclaw.tool.execution":
            # Combined tool call + execution
            if tool_name in _PROGRESS_TOOLS:
                flush()
                continue
            window_spans.append(span)
            if attrs.get("openclaw.errorCategory"):
                window_errors += 1

        elif span.span_name == "claude_code.tool":
            if tool_name in _PROGRESS_TOOLS:
                flush()
                continue
            window_spans.append(span)

        elif span.span_name == "claude_code.tool.execution":
            window_spans.append(span)
            if attrs.get("success") is False:
                window_errors += 1

        elif _is_llm_span(span.span_name):
            window_spans.append(span)
            window_tokens += _span_tokens(attrs)

        elif _is_interaction_span(span.span_name):
            flush()

    flush()
    return results


# ── Detector 2: repeated failed tool without new information ──

def _detect_repeated_failure_without_info(
    spans: list[OtelSpan], session_id: str, next_id: callable
) -> list[NoProgressCandidate]:
    results: list[NoProgressCandidate] = []
    fail_spans: list[OtelSpan] = []
    fail_tool_name = ""
    fail_target = ""
    fail_tokens = 0
    saw_info_between = False

    def flush_fails():
        nonlocal fail_spans, fail_tool_name, fail_target, fail_tokens, saw_info_between
        if len(fail_spans) >= 3 and not saw_info_between:
            results.append(NoProgressCandidate(
                candidate_id=next_id(),
                session_id=session_id,
                trace_id=fail_spans[0].trace_id,
                span_ids=[s.span_id for s in fail_spans],
                total_tokens=fail_tokens,
                tool_call_count=len(fail_spans),
                error_count=len(fail_spans),
                progress_signal_count=0,
                reason_code="repeated_failed_tool_without_new_hypothesis",
                evidence_level="high",
                detectability="otel_only",
                token_attribution_method="direct_span_usage",
            ))
        fail_spans = []
        fail_tool_name = ""
        fail_target = ""
        fail_tokens = 0
        saw_info_between = False

    for span in spans:
        attrs = _parse_attrs(span.attributes_json)
        tool_name = _get_tool_name(attrs)
        target = attrs.get("file_path") or attrs.get("full_command") or ""
        # OpenClaw target from params
        if not target:
            for key, val in attrs.items():
                if key.startswith("openclaw.tool.params.") and isinstance(val, str):
                    target = val
                    break

        if span.span_name == "openclaw.tool.execution":
            # Combined tool call + execution
            if tool_name in _INFO_TOOLS:
                if fail_spans:
                    saw_info_between = True
            error_category = attrs.get("openclaw.errorCategory")
            is_error = bool(error_category)
            if tool_name in ("Bash", "PowerShell"):
                is_error = False

            if is_error:
                current = (tool_name, target)
                if fail_spans and current != (fail_tool_name, fail_target):
                    flush_fails()
                if not fail_spans:
                    fail_tool_name = tool_name
                    fail_target = target
                    saw_info_between = False
                fail_spans.append(span)
            else:
                if fail_spans:
                    flush_fails()

        elif span.span_name == "claude_code.tool":
            if tool_name in _INFO_TOOLS:
                if fail_spans:
                    saw_info_between = True

        elif span.span_name == "claude_code.tool.execution":
            success = attrs.get("success", True)
            is_error = isinstance(success, (bool,)) and not success
            # Exclude Bash/PowerShell exit codes
            if tool_name in ("Bash", "PowerShell"):
                is_error = False

            if is_error:
                current = (tool_name, target)
                if fail_spans and current != (fail_tool_name, fail_target):
                    flush_fails()
                if not fail_spans:
                    fail_tool_name = tool_name
                    fail_target = target
                    saw_info_between = False
                fail_spans.append(span)
            else:
                if fail_spans:
                    flush_fails()

        elif _is_llm_span(span.span_name):
            if fail_spans:
                fail_tokens += _span_tokens(attrs)

        elif _is_interaction_span(span.span_name):
            if fail_spans:
                flush_fails()

    flush_fails()
    return results


# ── Detector 3: planning loop without plan artifact ──

def _detect_planning_loop(
    spans: list[OtelSpan], session_id: str, next_id: callable, db: DBSession
) -> list[NoProgressCandidate]:
    outcome = classify_session_outcome(db, session_id)
    if outcome.outcome in ("done",):
        return []

    results: list[NoProgressCandidate] = []
    window_spans: list[OtelSpan] = []
    window_tokens = 0
    window_errors = 0

    def flush_planning():
        nonlocal window_spans, window_tokens, window_errors
        if len(window_spans) >= 8:
            results.append(NoProgressCandidate(
                candidate_id=next_id(),
                session_id=session_id,
                trace_id=window_spans[0].trace_id,
                span_ids=[s.span_id for s in window_spans],
                total_tokens=window_tokens,
                tool_call_count=len([s for s in window_spans if _is_tool_call_span(s.span_name)]),
                error_count=window_errors,
                progress_signal_count=0,
                reason_code="planning_loop_without_plan_artifact",
                evidence_level="medium",
                detectability="otel_only",
                token_attribution_method="direct_span_usage",
            ))
        window_spans = []
        window_tokens = 0
        window_errors = 0

    for span in spans:
        attrs = _parse_attrs(span.attributes_json)
        tool_name = _get_tool_name(attrs)

        if span.span_name == "openclaw.tool.execution":
            # Combined tool call + execution
            if tool_name in _PROGRESS_TOOLS:
                flush_planning()
                continue
            window_spans.append(span)
            if attrs.get("openclaw.errorCategory"):
                window_errors += 1

        elif span.span_name == "claude_code.tool":
            if tool_name in _PROGRESS_TOOLS:
                flush_planning()
                continue
            window_spans.append(span)

        elif span.span_name == "claude_code.tool.execution":
            window_spans.append(span)
            if attrs.get("success") is False:
                window_errors += 1

        elif _is_llm_span(span.span_name):
            window_spans.append(span)
            window_tokens += _span_tokens(attrs)

        elif _is_interaction_span(span.span_name):
            flush_planning()

    flush_planning()
    return results


# ── Detector 4: long blocked/idle without completion ──

def _detect_blocked_without_completion(
    spans: list[OtelSpan], session_id: str, next_id: callable, db: DBSession
) -> list[NoProgressCandidate]:
    outcome = classify_session_outcome(db, session_id)
    if outcome.outcome not in ("blocked", "unclear"):
        return []

    results: list[NoProgressCandidate] = []

    for span in spans:
        if span.span_name != "claude_code.tool.blocked_on_user":
            continue

        blocked_start_ns = span.start_time_unix_nano or 0
        # Find the next tool call after this blocked span
        next_tool_ns = None
        for later in spans:
            if later.start_time_unix_nano and later.start_time_unix_nano > blocked_start_ns:
                if _is_tool_call_span(later.span_name):
                    next_tool_ns = later.start_time_unix_nano
                    break

        if next_tool_ns is None:
            # No tool after blocked — use the last span end time
            for later in reversed(spans):
                if later.end_time_unix_nano:
                    next_tool_ns = later.end_time_unix_nano
                    break

        if next_tool_ns:
            gap_ms = (next_tool_ns - blocked_start_ns) / 1_000_000
            if gap_ms >= 120_000:  # 2 minutes
                results.append(NoProgressCandidate(
                    candidate_id=next_id(),
                    session_id=session_id,
                    trace_id=span.trace_id,
                    span_ids=[span.span_id],
                    total_tokens=0,
                    duration_ms=int(gap_ms),
                    tool_call_count=0,
                    error_count=0,
                    progress_signal_count=0,
                    reason_code="long_blocked_or_idle_without_completion",
                    evidence_level="medium",
                    detectability="otel_only",
                    token_attribution_method="unknown",
                ))

    return results


# ── Detector 5: subagent cost without parent progress ──

def _detect_subagent_without_parent_progress(
    spans: list[OtelSpan], session_id: str, next_id: callable
) -> list[NoProgressCandidate]:
    results: list[NoProgressCandidate] = []

    # Find Task tool spans (both CC tool and OC tool.execution)
    task_spans: list[tuple[OtelSpan, int]] = []  # (span, end_index)
    for i, span in enumerate(spans):
        if _is_tool_call_span(span.span_name):
            attrs = _parse_attrs(span.attributes_json)
            if _get_tool_name(attrs) == "Task":
                task_spans.append((span, i))

    for task_span, start_idx in task_spans:
        attrs = _parse_attrs(task_span.attributes_json)
        subagent_type = attrs.get("subagent_type", "")

        # Sum tokens from llm_request / model.call spans between Task start and end
        window_tokens = 0
        task_end_ns = task_span.end_time_unix_nano or 0
        window_span_ids = [task_span.span_id]

        after_spans = spans[start_idx + 1:]
        saw_progress = False
        for later in after_spans:
            if (
                task_end_ns
                and later.start_time_unix_nano
                and later.start_time_unix_nano > task_end_ns
            ):
                attrs2 = _parse_attrs(later.attributes_json)
                if _is_tool_call_span(later.span_name):
                    if _get_tool_name(attrs2) in _PROGRESS_TOOLS:
                        saw_progress = True
                        break
                elif _is_llm_span(later.span_name):
                    # Check if this llm_request is between task start and end
                    if later.start_time_unix_nano and task_end_ns:
                        if later.start_time_unix_nano < task_end_ns:
                            window_tokens += _span_tokens(attrs2)
                            window_span_ids.append(later.span_id)

        if not saw_progress and window_tokens > 20000 and subagent_type:
            results.append(NoProgressCandidate(
                candidate_id=next_id(),
                session_id=session_id,
                trace_id=task_span.trace_id,
                span_ids=window_span_ids,
                total_tokens=window_tokens,
                tool_call_count=1,
                error_count=0,
                progress_signal_count=0,
                reason_code="subagent_cost_without_parent_progress",
                evidence_level="low",
                detectability="otel_only",
                token_attribution_method="direct_span_usage",
            ))

    return results
