"""Outcome classifier — lightweight session outcome labelling.

Consumes OTel spans to produce session-level outcome tags:
done | partial | failed | blocked | unclear

NOT a quality judge. Outcome is a diagnostic context variable, not a redundancy finding.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session as DBSession

from src.engine.platform.storage.models import OtelSpan


@dataclass
class SessionOutcome:
    session_id: str
    outcome: str  # done | partial | failed | blocked | unclear
    confidence: float
    evidence_span_ids: list[str]
    evidence_log_ids: list[str]
    reason_code: str
    reason_summary: str
    computed_at: str
    version: str = "1.0"


def _parse_attrs(attributes_json: Any) -> dict[str, Any]:
    if attributes_json is None:
        return {}
    if isinstance(attributes_json, str):
        return json.loads(attributes_json)
    return dict(attributes_json)


def _span_count(spans: list[OtelSpan], name: str) -> int:
    return sum(1 for s in spans if s.span_name == name)


def classify_session_outcome(db: DBSession, session_id: str) -> SessionOutcome:
    spans = (
        db.query(OtelSpan)
        .filter(OtelSpan.session_id == session_id)
        .order_by(OtelSpan.start_time_unix_nano)
        .all()
    )

    evidence_span_ids: list[str] = []
    reason_codes: list[str] = []
    reason_parts: list[str] = []

    if not spans:
        return SessionOutcome(
            session_id=session_id,
            outcome="unclear",
            confidence=0.0,
            evidence_span_ids=[],
            evidence_log_ids=[],
            reason_code="no_spans",
            reason_summary="No OTel spans found for this session.",
            computed_at=datetime.now(timezone.utc).isoformat(),
        )

    # ── Collect signals ──

    has_interaction = False
    tool_error_count = 0
    tool_total = 0
    blocked_count = 0
    blocked_duration_ms = 0
    consecutive_failures = 0
    max_consecutive_failures = 0
    has_completion_signal = False
    last_error_tool: str | None = None

    # Track parent tool_name for tool.execution spans (span tree order)
    _current_tool: str | None = None

    for span in spans:
        attrs = _parse_attrs(span.attributes_json)
        status = str(span.status_code) if span.status_code is not None else "0"

        if span.span_name == "claude_code.interaction":
            has_interaction = True
            evidence_span_ids.append(span.span_id)

        if span.span_name == "claude_code.tool":
            tool_total += 1
            _current_tool = attrs.get("tool_name", "")

        if span.span_name == "claude_code.tool.execution":
            is_error = status in ("2", "ERROR")
            # Bash/PowerShell exit codes are NOT tool errors (test failures etc.)
            if _current_tool in ("Bash", "PowerShell", None, ""):
                is_error = False
            if is_error:
                tool_error_count += 1
                if _current_tool == last_error_tool:
                    consecutive_failures += 1
                else:
                    consecutive_failures = 1
                last_error_tool = _current_tool
                if consecutive_failures > max_consecutive_failures:
                    max_consecutive_failures = consecutive_failures
                if span.span_id not in evidence_span_ids:
                    evidence_span_ids.append(span.span_id)
            else:
                consecutive_failures = 0
                last_error_tool = None

        if span.span_name == "claude_code.tool.blocked_on_user":
            blocked_count += 1
            if span.end_time_unix_nano and span.start_time_unix_nano:
                blocked_duration_ms += (
                    span.end_time_unix_nano - span.start_time_unix_nano
                ) / 1_000_000
            if span.span_id not in evidence_span_ids:
                evidence_span_ids.append(span.span_id)

        if span.span_name == "claude_code.llm_request":
            llm_attrs = _parse_attrs(span.attributes_json)
            success = llm_attrs.get("success")
            stop_reason = llm_attrs.get("stop_reason", "")
            if success and stop_reason == "end_turn":
                has_completion_signal = True
                evidence_span_ids.append(span.span_id)

        if span.span_name == "openclaw.session.stuck":
            reason_codes.append("openclaw_stuck")
            reason_parts.append("OpenClaw session stuck span detected")
            evidence_span_ids.append(span.span_id)

    # ── Classify ──

    if not has_interaction and tool_total == 0:
        return SessionOutcome(
            session_id=session_id,
            outcome="unclear",
            confidence=0.3,
            evidence_span_ids=evidence_span_ids,
            evidence_log_ids=[],
            reason_code="no_interaction_span",
            reason_summary=(
                "No interaction span or tool calls found. "
                "Session may be incomplete or from unsupported source."
            ),
            computed_at=datetime.now(timezone.utc).isoformat(),
        )

    # Blocked: user interaction blocking dominated
    if blocked_count >= 2 and tool_total > 0 and not has_completion_signal:
        reason_codes.append("blocked_on_user")
        reason_parts.append(f"{blocked_count} blocked_on_user spans, no completion signal")
        return SessionOutcome(
            session_id=session_id,
            outcome="blocked",
            confidence=min(0.9, 0.5 + blocked_count * 0.1),
            evidence_span_ids=evidence_span_ids,
            evidence_log_ids=[],
            reason_code="+".join(reason_codes) if reason_codes else "blocked_on_user",
            reason_summary="; ".join(reason_parts),
            computed_at=datetime.now(timezone.utc).isoformat(),
        )

    # Failed: tool errors and no completion
    if tool_error_count > 0 and not has_completion_signal:
        reason_codes.append("tool_errors_no_completion")
        reason_parts.append(
            f"{tool_error_count}/{tool_total} tool executions failed, "
            f"max consecutive failures={max_consecutive_failures}, no completion signal"
        )
        return SessionOutcome(
            session_id=session_id,
            outcome="failed",
            confidence=min(0.9, 0.5 + tool_error_count * 0.1),
            evidence_span_ids=evidence_span_ids,
            evidence_log_ids=[],
            reason_code="+".join(reason_codes) if reason_codes else "tool_errors_no_completion",
            reason_summary="; ".join(reason_parts),
            computed_at=datetime.now(timezone.utc).isoformat(),
        )

    # Failed: repeated consecutive tool failures
    if max_consecutive_failures >= 3:
        reason_codes.append("repeated_tool_failure")
        reason_parts.append(f"{max_consecutive_failures} consecutive tool failures")
        return SessionOutcome(
            session_id=session_id,
            outcome="failed",
            confidence=0.85,
            evidence_span_ids=evidence_span_ids,
            evidence_log_ids=[],
            reason_code="+".join(reason_codes),
            reason_summary="; ".join(reason_parts),
            computed_at=datetime.now(timezone.utc).isoformat(),
        )

    # Partial: has interaction but tool errors exist (with completion)
    if tool_error_count > 0 and has_completion_signal:
        reason_codes.append("partial_with_errors")
        reason_parts.append(
            f"{tool_error_count} tool errors but completion signal present"
        )
        return SessionOutcome(
            session_id=session_id,
            outcome="partial",
            confidence=0.6,
            evidence_span_ids=evidence_span_ids,
            evidence_log_ids=[],
            reason_code="+".join(reason_codes),
            reason_summary="; ".join(reason_parts),
            computed_at=datetime.now(timezone.utc).isoformat(),
        )

    # Done: has completion signal, no blocking issues
    if has_completion_signal:
        if tool_error_count > 0:
            return SessionOutcome(
                session_id=session_id,
                outcome="partial",
                confidence=0.7,
                evidence_span_ids=evidence_span_ids,
                evidence_log_ids=[],
                reason_code="done_with_errors",
                reason_summary=f"Completion signal present but {tool_error_count} tool errors.",
                computed_at=datetime.now(timezone.utc).isoformat(),
            )
        return SessionOutcome(
            session_id=session_id,
            outcome="done",
            confidence=0.85,
            evidence_span_ids=evidence_span_ids,
            evidence_log_ids=[],
            reason_code="completion_signal",
            reason_summary="Completion signal detected, no errors.",
            computed_at=datetime.now(timezone.utc).isoformat(),
        )

    # Fallback
    return SessionOutcome(
        session_id=session_id,
        outcome="unclear",
        confidence=0.3,
        evidence_span_ids=evidence_span_ids,
        evidence_log_ids=[],
        reason_code="insufficient_signals",
        reason_summary="Could not determine outcome from available span signals.",
        computed_at=datetime.now(timezone.utc).isoformat(),
    )
