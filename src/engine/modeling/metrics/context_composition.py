"""Context composition — per-session token attribution breakdown.

Consumes otel_spans to estimate where tokens were spent:
assistant, cache, user prompts, tool results, and unknown overhead.

Uses char→token factor 3.5 for content-based estimates.
Fields unsupported by Claude Code OTel are left as None.
"""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy.orm import Session as DBSession

from src.engine.platform.schemas.context_composition import ContextComposition
from src.engine.platform.storage.direct_agent_records import DirectAgentEventRecord
from src.engine.platform.storage.models import OtelSpan

# Rough char→token factor for English-heavy content (3.5 chars/token).
# For CJK-heavy content this would be ~1.5, but our data is mixed.
_CHAR_PER_TOKEN = 3.5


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


def _compute_direct_context_composition(
    session_id: str,
    events: list[DirectAgentEventRecord],
) -> ContextComposition:
    system_tokens = 0
    skill_body_tokens = 0
    tool_listing_tokens = 0
    unknown_tokens = 0
    context_final_tokens = 0
    assistant_tokens = 0
    cache_read_tokens = 0
    cache_write_tokens = 0
    has_context = False
    has_model_call = False

    for event in events:
        data = event.data_json or {}
        if event.event_type == "context_assembled":
            has_context = True
            breakdown = data.get("source_breakdown") or {}
            system_tokens += int(breakdown.get("system") or 0)
            system_tokens += int(breakdown.get("expert") or 0)
            skill_body_tokens += int(breakdown.get("fragments") or 0)
            tool_listing_tokens += int(breakdown.get("manifest") or 0)
            unknown_tokens += int(breakdown.get("memory") or 0)
            unknown_tokens += int(breakdown.get("history") or 0)
            context_tokens = int(data.get("context_tokens") or 0)
            accounted = sum(int(breakdown.get(key) or 0) for key in (
                "system", "expert", "fragments", "memory", "manifest", "history",
            ))
            unknown_tokens += max(0, context_tokens - accounted)
            context_final_tokens += context_tokens
        elif event.event_type == "model_call":
            has_model_call = True
            assistant_tokens += int(data.get("output_tokens") or 0)
            cache_read_tokens += int(data.get("cache_read_tokens") or 0)
            cache_write_tokens += int(data.get("cache_write_tokens") or 0)

    return ContextComposition(
        session_id=session_id,
        system_tokens=system_tokens if has_context else None,
        developer_tokens=None,
        skill_body_tokens=skill_body_tokens if has_context else None,
        tool_listing_tokens=tool_listing_tokens if has_context else None,
        user_tokens=None,
        assistant_tokens=assistant_tokens if has_model_call else None,
        tool_result_tokens=None,
        cache_read_tokens=cache_read_tokens if has_model_call else None,
        cache_write_tokens=cache_write_tokens if has_model_call else None,
        context_final_tokens=context_final_tokens if has_context else None,
        unknown_tokens=unknown_tokens if has_context else None,
    )


def compute_context_composition(db: DBSession, session_id: str) -> ContextComposition:
    direct_events = (
        db.query(DirectAgentEventRecord)
        .filter(DirectAgentEventRecord.session_id == session_id)
        .order_by(DirectAgentEventRecord.started_at, DirectAgentEventRecord.event_id)
        .all()
    )
    if direct_events:
        return _compute_direct_context_composition(session_id, direct_events)

    spans = (
        db.query(OtelSpan)
        .filter(OtelSpan.session_id == session_id)
        .order_by(OtelSpan.start_time_unix_nano)
        .all()
    )

    assistant_tokens = 0
    cache_read_tokens = 0
    cache_write_tokens = 0
    user_tokens_est: int | None = None
    tool_result_chars = 0
    total_input_tokens = 0

    for span in spans:
        attrs = _parse_attrs(span.attributes_json)

        if span.span_name == "claude_code.llm_request":
            assistant_tokens += int(attrs.get("output_tokens", 0) or 0)
            cache_read_tokens += int(attrs.get("cache_read_tokens", 0) or 0)
            cache_write_tokens += int(attrs.get("cache_creation_tokens", 0) or 0)
            total_input_tokens += int(attrs.get("input_tokens", 0) or 0)

        elif span.span_name == "claude_code.interaction":
            prompt_len = attrs.get("user_prompt_length")
            if isinstance(prompt_len, (int, float)) and prompt_len > 0:
                est = int(prompt_len / _CHAR_PER_TOKEN)
                if user_tokens_est is None:
                    user_tokens_est = 0
                user_tokens_est += est

        elif span.span_name == "claude_code.tool":
            evts = _parse_events(span.events_json)
            for e in evts:
                if e.get("name") == "tool.output":
                    content = e.get("attributes", {}).get("content", "")
                    if isinstance(content, str):
                        tool_result_chars += len(content)

        elif span.span_name == "openclaw.model.usage":
            assistant_tokens += int(attrs.get("openclaw.tokens.output", 0) or 0)
            cache_read_tokens += int(attrs.get("openclaw.tokens.cache_read", 0) or 0)
            cache_write_tokens += int(attrs.get("openclaw.tokens.cache_write", 0) or 0)
            total_input_tokens += int(attrs.get("openclaw.tokens.input", 0) or 0)

        elif span.span_name == "openclaw.context.assembled":
            prompt_size = attrs.get("openclaw.prompt.size")
            if isinstance(prompt_size, (int, float)) and prompt_size > 0:
                est = int(prompt_size / _CHAR_PER_TOKEN)
                if user_tokens_est is None:
                    user_tokens_est = 0
                user_tokens_est += est

        elif span.span_name == "openclaw.tool.execution":
            evts = _parse_events(span.events_json)
            for e in evts:
                if e.get("name") == "tool.output":
                    content = e.get("attributes", {}).get("content", "")
                    if isinstance(content, str):
                        tool_result_chars += len(content)

    # Estimate tool result tokens
    tool_result_tokens: int | None = None
    if tool_result_chars > 0:
        tool_result_tokens = int(tool_result_chars / _CHAR_PER_TOKEN)

    # Unknown = what's left after attributing known categories
    known = 0
    known += assistant_tokens
    known += cache_read_tokens
    known += cache_write_tokens
    if user_tokens_est:
        known += user_tokens_est
    if tool_result_tokens:
        known += tool_result_tokens

    # Sum span-derived tokens (including input side)
    total_input = total_input_tokens

    # Use total_input as the denominator for unknown
    unknown_tokens = max(0, total_input - known) if total_input > 0 else None

    return ContextComposition(
        session_id=session_id,
        system_tokens=None,
        developer_tokens=None,
        skill_body_tokens=None,
        tool_listing_tokens=None,
        user_tokens=user_tokens_est,
        assistant_tokens=assistant_tokens,
        tool_result_tokens=tool_result_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        context_final_tokens=None,
        unknown_tokens=unknown_tokens,
    )
