"""Session flag computer — session-level anomaly labels.

Produces SessionFlag instances from OTel span data.
Flags are observations, NOT confirmed redundancy findings.
"""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy.orm import Session as DBSession

from src.engine.platform.schemas.session_flag import SessionFlag
from src.engine.platform.storage.models import OtelSpan
from src.engine.platform.storage.models import Session as SessionModel

# ── Thresholds (v1 temporary; to be replaced with dynamic percentile) ──

_TOKEN_HIGH_THRESHOLD = 300_000
_CACHE_HIT_LOW_RATIO = 0.3
_TOOL_ERROR_HIGH_RATE = 0.3
_REPEATED_FAILURE_MIN = 3
_BLOCKED_TIME_HIGH_RATIO = 0.2
_PROGRESS_MIN_TOOL_CALLS = 3


def _parse_attrs(attributes_json: Any) -> dict[str, Any]:
    if attributes_json is None:
        return {}
    if isinstance(attributes_json, str):
        return json.loads(attributes_json)
    return dict(attributes_json)


def compute_session_flags(db: DBSession, session_id: str) -> list[SessionFlag]:
    spans = (
        db.query(OtelSpan)
        .filter(OtelSpan.session_id == session_id)
        .order_by(OtelSpan.start_time_unix_nano)
        .all()
    )

    if not spans:
        return []

    # Get session token totals
    session = db.query(SessionModel).filter(SessionModel.id == session_id).first()
    total_tokens = session.total_tokens if session else 0

    flags: list[SessionFlag] = []

    # ── Pre-compute aggregates ──

    tool_calls: list[tuple[str, str, bool]] = []  # (tool_name, target, is_error)
    llm_tokens: list[dict[str, int]] = []
    blocked_count = 0
    blocked_duration_ms = 0
    total_duration_ms = 0
    has_write_or_edit = False
    has_task_tool = False

    for span in spans:
        attrs = _parse_attrs(span.attributes_json)
        status = str(span.status_code) if span.status_code is not None else "0"

        dur = 0
        if span.end_time_unix_nano and span.start_time_unix_nano:
            dur = (span.end_time_unix_nano - span.start_time_unix_nano) / 1_000_000
        total_duration_ms += dur

        if span.span_name == "claude_code.tool":
            tool_name = attrs.get("tool_name", "unknown")
            target = attrs.get("target", "") or ""
            is_error = False
            tool_calls.append((tool_name, target, is_error))

        if span.span_name == "claude_code.tool.execution":
            is_error = status in ("2", "ERROR")
            # Bash/PowerShell exit codes are NOT tool errors
            if tool_calls and tool_calls[-1][0] in ("Bash", "PowerShell"):
                is_error = False
            if tool_calls:
                last = list(tool_calls[-1])
                tool_calls[-1] = (last[0], last[1], is_error)

        if span.span_name == "claude_code.tool.blocked_on_user":
            blocked_count += 1
            blocked_duration_ms += dur

        if span.span_name == "claude_code.llm_request":
            input_t = attrs.get("input_tokens", 0) or 0
            output_t = attrs.get("output_tokens", 0) or 0
            cache_read = attrs.get("cache_read_tokens", 0) or 0
            cache_write = attrs.get("cache_creation_tokens", 0) or 0
            llm_tokens.append({
                "input": int(input_t),
                "output": int(output_t),
                "cache_read": int(cache_read),
                "cache_write": int(cache_write),
            })

        if span.span_name in ("claude_code.tool", "claude_code.tool.execution"):
            tool_name = attrs.get("tool_name", "")
            if tool_name in ("Write", "Edit", "NotebookEdit"):
                has_write_or_edit = True
            if tool_name == "Task":
                has_task_tool = True

    # ── Flag 1: high_token_cost ──

    if total_tokens > _TOKEN_HIGH_THRESHOLD:
        flags.append(SessionFlag(
            code="high_token_cost",
            severity="warning",
            value=total_tokens,
            threshold=_TOKEN_HIGH_THRESHOLD,
            evidence_span_ids=[],
            reason=(
                f"Session total tokens ({total_tokens}) "
                f"exceeds threshold ({_TOKEN_HIGH_THRESHOLD})."
            ),
        ))

    # ── Flag 2: low_cache_hit ──

    total_cache_read = sum(t["cache_read"] for t in llm_tokens)
    total_cache_write = sum(t["cache_write"] for t in llm_tokens)
    if (
        total_tokens > 0
        and (total_cache_read + total_cache_write) / total_tokens < _CACHE_HIT_LOW_RATIO
    ):
        flags.append(SessionFlag(
            code="low_cache_hit",
            severity="info",
            value=(total_cache_read + total_cache_write) / total_tokens if total_tokens else 0,
            threshold=_CACHE_HIT_LOW_RATIO,
            evidence_span_ids=[],
            reason=(
                f"Cache hit ratio ({(total_cache_read + total_cache_write) / total_tokens:.2%}) "
                f"below threshold ({_CACHE_HIT_LOW_RATIO:.0%})."
            ),
        ))

    # ── Flag 3: high_tool_error_rate ──

    if tool_calls:
        tool_errors = sum(1 for _, _, is_err in tool_calls if is_err)
        error_rate = tool_errors / len(tool_calls)
        if error_rate > _TOOL_ERROR_HIGH_RATE:
            flags.append(SessionFlag(
                code="high_tool_error_rate",
                severity="warning" if error_rate > 0.5 else "info",
                value=error_rate,
                threshold=_TOOL_ERROR_HIGH_RATE,
                evidence_span_ids=[],
                reason=(
                f"Tool error rate ({error_rate:.0%}, {tool_errors}/{len(tool_calls)}) "
                f"exceeds threshold ({_TOOL_ERROR_HIGH_RATE:.0%})."
            ),
            ))

    # ── Flag 4: repeated_tool_failure ──

    consecutive = 0
    max_consecutive = 0
    last_was_error = False
    for _, _, is_err in tool_calls:
        if is_err and last_was_error:
            consecutive += 1
        elif is_err:
            consecutive = 1
        else:
            consecutive = 0
        if consecutive > max_consecutive:
            max_consecutive = consecutive
        last_was_error = is_err

    if max_consecutive >= _REPEATED_FAILURE_MIN:
        flags.append(SessionFlag(
            code="repeated_tool_failure",
            severity="critical" if max_consecutive >= 5 else "warning",
            value=max_consecutive,
            threshold=_REPEATED_FAILURE_MIN,
            evidence_span_ids=[],
            reason=f"{max_consecutive} consecutive tool failures detected.",
        ))

    # ── Flag 5: high_idle_or_blocked_time ──

    if total_duration_ms > 0 and blocked_count > 0:
        blocked_ratio = blocked_duration_ms / total_duration_ms
        if blocked_ratio > _BLOCKED_TIME_HIGH_RATIO:
            flags.append(SessionFlag(
                code="high_idle_or_blocked_time",
                severity="info",
                value=blocked_ratio,
                threshold=_BLOCKED_TIME_HIGH_RATIO,
                evidence_span_ids=[],
                reason=(
                f"Blocked/idle time ratio ({blocked_ratio:.0%}, {blocked_count} blocks) "
                f"exceeds threshold ({_BLOCKED_TIME_HIGH_RATIO:.0%})."
            ),
            ))

    # ── Flag 6: context_waterline_high ──

    # Claude Code does not export context.assembled spans.
    # This flag cannot be computed from available OTel data.
    # Intentionally left as not emitted (no false signal).

    # ── Flag 7: subagent_present ──

    if has_task_tool:
        flags.append(SessionFlag(
            code="subagent_present",
            severity="info",
            value=True,
            evidence_span_ids=[],
            reason="Task tool (sub-agent spawn) detected in session.",
        ))

    # ── Flag 8: no_progress_signal ──

    if len(tool_calls) >= _PROGRESS_MIN_TOOL_CALLS and not has_write_or_edit:
        flags.append(SessionFlag(
            code="no_progress_signal",
            severity="warning",
            value=True,
            threshold=_PROGRESS_MIN_TOOL_CALLS,
            evidence_span_ids=[],
            reason=(
                f"{len(tool_calls)} tool calls but no Write/Edit output detected — "
                f"possible no-progress session."
            ),
        ))

    return flags
