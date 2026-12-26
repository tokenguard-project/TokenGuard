"""OpenClaw Normalizer Adapter — RawEvent → NormalizedSessionBundle.

Supports two event formats:
  - Synthetic fixture: role/parts/usage at root level
  - Real TBKY OpenClaw: type:"message" with message.role/content/usage nested

Minimal v1 rules:
  - 1 fixture → 1 session
  - user_message starts a new Turn
  - 1 AgentRun per Turn
  - 1 default Segment per Turn
  - assistant_message with usage → APICall
  - tool_call/toolCall part → NormalizedAgentAction
  - text/thinking part → NormalizedResponse
  - tool_result back-fills action via toolCallId
  - lifecycle events preserved, not silently dropped
  - unknown events preserved with reason
  - usage diagnostics: missing_usage, partial_usage, usage_total_missing,
    usage_total_mismatch, usage_cost_zero_provider, legacy_usage_fields,
    unknown_usage_format
  - total_tokens = input + output + cache_read + cache_write
  - raw cost 0 is diagnostic, not estimated cost
"""

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Protocol

from src.engine.modeling.normalizer.raw_events import RawEvent
from src.engine.modeling.normalizer.schemas import (
    NormalizedActionPatch,
    NormalizedAgentAction,
    NormalizedAgentRun,
    NormalizedAPICall,
    NormalizedResponse,
    NormalizedSegment,
    NormalizedSession,
    NormalizedSessionBundle,
    NormalizedTurn,
    NormalizedUnknownEvent,
    NormalizerResumeState,
    ParserDiagnostic,
)
from src.engine.platform.schemas.fixture import (
    OPENCLAW_LEGACY_USAGE_FIELD_MAP,
    OPENCLAW_SHORT_USAGE_FIELD_MAP,
    normalize_openclaw_usage_for_fixture,
)

_SUMMARY_MAX_CHARS = 120
_LIFECYCLE_EVENT_TYPES = frozenset({
    "tool_call_before",
    "tool_call_after",
    "subagent_start",
    "subagent_stop",
    "advisory_injected",
})
_SESSION_METADATA_TYPES = frozenset({
    "session",
    "model_change",
    "thinking_level_change",
    "custom",
})
_SHORT_USAGE_KEYS = tuple(src for src, _ in OPENCLAW_SHORT_USAGE_FIELD_MAP)
_LEGACY_USAGE_KEYS = tuple(src for src, _ in OPENCLAW_LEGACY_USAGE_FIELD_MAP)

# Recognised tool-call part type names in both synthetic and real formats
_TOOL_CALL_PART_TYPES = frozenset({"tool_call", "toolCall"})
_TEXT_PART_TYPES = frozenset({"text", "thinking"})


@dataclass
class _NormalizerContext:
    turn_index: int = -1
    run_index: int = -1
    next_api_call_index: int = 0
    next_action_index: int = 0
    next_response_index: int = 0
    current_turn_id: str = ""
    current_run_id: str = ""
    current_segment_id: str = ""


class _TokenTotalsTarget(Protocol):
    total_input_tokens: int
    total_output_tokens: int
    total_cache_read_tokens: int
    total_cache_write_tokens: int
    total_tokens: int


# ── Dual-format helpers ─────────────────────────────────────────────────────


def _get_message_parts(e: RawEvent) -> list[dict[str, Any]]:
    """Extract message parts from synthetic (.parts) or real TBKY (.message.content) format."""
    parts = e.raw.get("parts")
    if isinstance(parts, list):
        return parts
    msg = e.raw.get("message")
    if isinstance(msg, dict):
        content = msg.get("content")
        if isinstance(content, list):
            return content
    return []


def _get_usage_raw(e: RawEvent) -> dict[str, Any]:
    """Extract usage dict from synthetic (root .usage) or real TBKY (.message.usage) format."""
    usage = e.raw.get("usage")
    if isinstance(usage, dict):
        return usage
    msg = e.raw.get("message")
    if isinstance(msg, dict):
        usage = msg.get("usage")
        if isinstance(usage, dict):
            return usage
    return {}


def _clean_prompt_text(text: str) -> str:
    if not text:
        return ""
    # 1. 移除 "Sender (untrusted metadata):\n```json\n...\n```" 块（支持跨行匹配）
    cleaned = re.sub(
        r'(?i)Sender \(untrusted metadata\):[\s\S]*?```(?:json)?\s*[\s\S]*?```',
        '',
        text,
    )
    # 2. 移除常用的时间戳形式，例如 [Tue 2026-05-12 19:11 GMT+8] 或 [2026-05-12 19:11:33] 等
    cleaned = re.sub(
        r'\[[A-Za-z]{3}\s+\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}(?::\d{2})?\s+GMT[+-]\d+\]',
        '',
        cleaned,
    )
    # 3. 移除工作目录
    cleaned = re.sub(r'(?i)\[working folder:\s*.*?\]', '', cleaned)
    # 4. 移除各种可能遗留的方括号包裹
    cleaned = re.sub(r'\[.*?\]', '', cleaned)
    # 5. 回车、换行等多余空格的微排
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned


def _get_prompt_text(e: RawEvent) -> str:
    """Extract user prompt text from either format for Turn prompt_summary."""
    for part in _get_message_parts(e):
        if part.get("type") in _TEXT_PART_TYPES:
            raw_text = part.get("text", "") or part.get("thinking", "")
            return _clean_prompt_text(raw_text)
    return ""


def normalize_openclaw_events(
    events: list[RawEvent],
    *,
    fixture_id: str = "session",
    source_path: str | None = None,
    resume_state: NormalizerResumeState | None = None,
) -> NormalizedSessionBundle:
    """Convert a sequence of RawEvents into a NormalizedSessionBundle."""
    diags: list[ParserDiagnostic] = []

    # ── Pre-index one-pass event metadata ──
    tool_results: dict[str, dict[str, Any]] = {}
    lifecycle_events: list[str] = []

    for e in events:
        if e.event_type in _LIFECYCLE_EVENT_TYPES:
            lifecycle_events.append(e.event_type)
        if e.event_type == "tool_result":
            _index_tool_result(e, tool_results)

    # ── Build entities ──
    session = _build_session(events, fixture_id, source_path)

    context = _build_context_from_resume_state(resume_state)

    turns: list[NormalizedTurn] = []
    runs: list[NormalizedAgentRun] = []
    segments: list[NormalizedSegment] = []
    api_calls: list[NormalizedAPICall] = []
    actions: list[NormalizedAgentAction] = []
    responses: list[NormalizedResponse] = []
    action_patches: list[NormalizedActionPatch] = []
    unknown_events: list[NormalizedUnknownEvent] = []
    matched_tool_call_ids: set[str] = set()

    for e in events:
        # ── Unknown events ──
        if e.event_type == "unknown_event":
            unknown_events.append(_build_unknown_event(e, source_path))
            continue

        # ── Session metadata (silently skip) ──
        if e.event_type in _SESSION_METADATA_TYPES:
            continue

        # ── User message starts new Turn ──
        if e.event_type == "user_message":
            _start_turn_context(e, fixture_id, session.id, context, turns, runs, segments)
            continue

        # ── Lifecycle events (already captured, but may carry no message) ──
        if e.event_type in _LIFECYCLE_EVENT_TYPES:
            continue

        # ── toolResult messages (already indexed) ──
        if e.event_type == "tool_result":
            continue

        # ── Assistant messages ──
        if e.event_type == "assistant_message":
            # Ensure we have a turn/run/segment context (robustness)
            if not context.current_turn_id:
                _start_turn_context(e, fixture_id, session.id, context, turns, runs, segments)

            msg_parts = _get_message_parts(e)
            usage_raw = _get_usage_raw(e)
            api_call_id = f"{fixture_id}_api_{context.next_api_call_index}"
            context.next_api_call_index += 1

            # ── APICall ──
            ac = _build_api_call(
                e, usage_raw, api_call_id,
                session.id, context.current_turn_id, context.current_run_id,
                context.current_segment_id,
            )
            api_calls.append(ac)

            _append_usage_diagnostic(e, usage_raw, diags)

            # ── Actions from tool_call parts ──
            for part in msg_parts:
                if part.get("type") in _TOOL_CALL_PART_TYPES:
                    tc_id = part.get("toolCallId") or part.get("id", "")
                    tr = tool_results.get(tc_id, {})
                    action = _build_action(
                        part, tr, tc_id, f"{fixture_id}_act_{context.next_action_index}",
                        session.id, context.current_turn_id, context.current_run_id,
                        context.current_segment_id, api_call_id,
                    )
                    actions.append(action)
                    context.next_action_index += 1
                    if tc_id:
                        matched_tool_call_ids.add(tc_id)
                    if tc_id and tc_id not in tool_results:
                        diags.append(ParserDiagnostic(
                            level="warning", code="unmatched_tool_call",
                            message=f"toolCall {tc_id} has no matching toolResult",
                            source_line=e.source_line,
                        ))

            # ── Responses from text / thinking parts ──
            context.next_response_index = _build_responses_from_parts(
                msg_parts,
                fixture_id,
                context.next_response_index,
                session.id,
                context.current_turn_id,
                context.current_run_id,
                context.current_segment_id,
                api_call_id,
                ac.output_tokens,
                responses,
            )

    for tc_id, tool_result in tool_results.items():
        if tc_id in matched_tool_call_ids:
            continue
        action_patches.append(_build_action_patch(tc_id, tool_result))

    _aggregate_bundle_counts(session, turns, runs, segments, api_calls, actions, responses)

    return NormalizedSessionBundle(
        session=session,
        turns=turns,
        runs=runs,
        segments=segments,
        api_calls=api_calls,
        actions=actions,
        responses=responses,
        action_patches=action_patches,
        unknown_events=unknown_events,
        lifecycle_events=lifecycle_events,
        diagnostics=diags,
        resume_state=_build_resume_state(context),
    )


def _build_context_from_resume_state(
    resume_state: NormalizerResumeState | None,
) -> _NormalizerContext:
    if resume_state is None:
        return _NormalizerContext()

    return _NormalizerContext(
        turn_index=resume_state.next_turn_index - 1,
        run_index=resume_state.next_run_index - 1,
        next_api_call_index=resume_state.next_api_call_index,
        next_action_index=resume_state.next_action_index,
        next_response_index=resume_state.next_response_index,
        current_turn_id=resume_state.current_turn_id or "",
        current_run_id=resume_state.current_run_id or "",
        current_segment_id=resume_state.current_segment_id or "",
    )


def _build_resume_state(context: _NormalizerContext) -> NormalizerResumeState:
    return NormalizerResumeState(
        next_turn_index=context.turn_index + 1,
        next_run_index=context.run_index + 1,
        next_api_call_index=context.next_api_call_index,
        next_action_index=context.next_action_index,
        next_response_index=context.next_response_index,
        current_turn_id=context.current_turn_id or None,
        current_run_id=context.current_run_id or None,
        current_segment_id=context.current_segment_id or None,
    )


# ── Aggregation ────────────────────────────────────────────────────────────


def _aggregate_bundle_counts(
    session: NormalizedSession,
    turns: list[NormalizedTurn],
    runs: list[NormalizedAgentRun],
    segments: list[NormalizedSegment],
    api_calls: list[NormalizedAPICall],
    actions: list[NormalizedAgentAction],
    responses: list[NormalizedResponse],
) -> None:
    api_calls_by_turn: dict[str, list[NormalizedAPICall]] = defaultdict(list)
    api_calls_by_run: dict[str, list[NormalizedAPICall]] = defaultdict(list)
    api_calls_by_segment: dict[str, list[NormalizedAPICall]] = defaultdict(list)
    actions_by_run: dict[str, list[NormalizedAgentAction]] = defaultdict(list)
    actions_by_segment: dict[str, list[NormalizedAgentAction]] = defaultdict(list)
    responses_by_run: dict[str, list[NormalizedResponse]] = defaultdict(list)

    for api_call in api_calls:
        _add_token_totals(session, api_call)
        api_calls_by_turn[api_call.turn_id].append(api_call)
        api_calls_by_run[api_call.run_id].append(api_call)
        if api_call.segment_id is not None:
            api_calls_by_segment[api_call.segment_id].append(api_call)

    for action in actions:
        if action.run_id is not None:
            actions_by_run[action.run_id].append(action)
        if action.segment_id is not None:
            actions_by_segment[action.segment_id].append(action)

    for response in responses:
        if response.run_id is not None:
            responses_by_run[response.run_id].append(response)

    for turn in turns:
        for api_call in api_calls_by_turn[turn.id]:
            _add_token_totals(turn, api_call)

    for run in runs:
        run_api_calls = api_calls_by_run[run.id]
        run.api_call_count = len(run_api_calls)
        run.action_count = len(actions_by_run[run.id])
        run.total_tokens = sum(api_call.total_tokens for api_call in run_api_calls)
        run_responses = responses_by_run[run.id]
        visible_responses = [response for response in run_responses if response.is_user_visible]
        run.final_response_id = visible_responses[-1].id if visible_responses else None
        run.intermediate_response_count = len(run_responses) - (1 if visible_responses else 0)

    for segment in segments:
        segment_api_calls = api_calls_by_segment[segment.id]
        segment.api_call_count = len(segment_api_calls)
        segment.action_count = len(actions_by_segment[segment.id])
        for api_call in segment_api_calls:
            _add_token_totals(segment, api_call)


def _add_token_totals(target: _TokenTotalsTarget, api_call: NormalizedAPICall) -> None:
    target.total_input_tokens += api_call.input_tokens
    target.total_output_tokens += api_call.output_tokens
    target.total_cache_read_tokens += api_call.cache_read_tokens
    target.total_cache_write_tokens += api_call.cache_write_tokens
    target.total_tokens += api_call.total_tokens


# ── Context management ─────────────────────────────────────────────────────


def _start_turn_context(
    e: RawEvent,
    fixture_id: str,
    session_id: str,
    context: _NormalizerContext,
    turns: list[NormalizedTurn],
    runs: list[NormalizedAgentRun],
    segments: list[NormalizedSegment],
) -> None:
    context.turn_index += 1
    context.current_turn_id = f"{fixture_id}_turn_{context.turn_index}"
    turns.append(_build_turn(e, session_id, context.current_turn_id, context.turn_index))

    context.run_index += 1
    context.current_run_id = f"{fixture_id}_run_{context.run_index}"
    runs.append(_build_run(e, session_id, context.current_turn_id, context.current_run_id))

    context.current_segment_id = f"{fixture_id}_seg_{context.turn_index}_0"
    segments.append(
        _build_segment(
            context.current_segment_id,
            session_id,
            context.current_turn_id,
            context.current_run_id,
            0,
        )
    )


# ── Helper builders ────────────────────────────────────────────────────────


def _build_session(
    events: list[RawEvent], fixture_id: str, source_path: str | None,
) -> NormalizedSession:
    timestamps = [e.created_at for e in events if e.created_at is not None]
    return NormalizedSession(
        id=fixture_id,
        source_path=source_path,
        started_at=timestamps[0] if timestamps else None,
        ended_at=timestamps[-1] if timestamps else None,
        status="completed",
    )


def _build_turn(e: RawEvent, session_id: str, turn_id: str, index: int) -> NormalizedTurn:
    text = _get_prompt_text(e)
    return NormalizedTurn(
        id=turn_id,
        session_id=session_id,
        user_message_id=e.id,
        index=index,
        prompt_summary=_truncate(text),
        started_at=e.created_at,
        ended_at=e.created_at,
        status="completed",
    )


def _build_run(e: RawEvent, session_id: str, turn_id: str, run_id: str) -> NormalizedAgentRun:
    return NormalizedAgentRun(
        id=run_id,
        session_id=session_id,
        turn_id=turn_id,
        started_at=e.created_at,
        status="completed",
    )


def _build_segment(
    seg_id: str, session_id: str, turn_id: str, run_id: str, index: int,
) -> NormalizedSegment:
    return NormalizedSegment(
        id=seg_id,
        session_id=session_id,
        turn_id=turn_id,
        run_id=run_id,
        index=index,
        segment_type="execution",
        title=f"Turn segment {index}",
        boundary_source="parser_default",
    )


def _build_api_call(
    e: RawEvent, usage_raw: dict[str, Any],
    api_call_id: str, session_id: str, turn_id: str, run_id: str, segment_id: str,
) -> NormalizedAPICall:
    normalized = normalize_openclaw_usage_for_fixture(usage_raw)
    return NormalizedAPICall(
        id=api_call_id,
        session_id=session_id,
        turn_id=turn_id,
        run_id=run_id,
        segment_id=segment_id,
        message_id=e.id,
        started_at=e.created_at,
        input_tokens=normalized.input_tokens,
        output_tokens=normalized.output_tokens,
        cache_read_tokens=normalized.cache_read_tokens,
        cache_write_tokens=normalized.cache_write_tokens,
        total_tokens=normalized.total_tokens,
    )


def _build_responses_from_parts(
    msg_parts: list[dict[str, Any]],
    fixture_id: str,
    resp_start_idx: int,
    session_id: str,
    turn_id: str,
    run_id: str,
    segment_id: str,
    api_call_id: str,
    output_tokens: int,
    responses: list[NormalizedResponse],
) -> int:
    """Build one response per text/thinking part. Thinking → non-visible, text → visible."""
    has_tool_calls = any(part.get("type") in _TOOL_CALL_PART_TYPES for part in msg_parts)
    idx = resp_start_idx

    for part in msg_parts:
        part_type = part.get("type", "")
        if part_type == "thinking":
            thinking_text = part.get("thinking", "")
            if thinking_text:
                responses.append(NormalizedResponse(
                    id=f"{fixture_id}_resp_{idx}",
                    session_id=session_id,
                    turn_id=turn_id,
                    run_id=run_id,
                    segment_id=segment_id,
                    api_call_id=api_call_id,
                    response_type="thinking",
                    content_summary=_truncate(thinking_text),
                    output_tokens=0,  # thinking tokens are internal
                    is_user_visible=False,
                ))
                idx += 1
        elif part_type == "text":
            text = part.get("text", "")
            if text:
                responses.append(NormalizedResponse(
                    id=f"{fixture_id}_resp_{idx}",
                    session_id=session_id,
                    turn_id=turn_id,
                    run_id=run_id,
                    segment_id=segment_id,
                    api_call_id=api_call_id,
                    response_type="text",
                    content_summary=_truncate(text),
                    output_tokens=output_tokens if not has_tool_calls else 0,
                    is_user_visible=True,
                ))
                idx += 1

    return idx


def _build_action(
    part: dict[str, Any], tool_result: dict[str, Any],
    tc_id: str, action_id: str,
    session_id: str, turn_id: str, run_id: str, segment_id: str, api_call_id: str,
) -> NormalizedAgentAction:
    result_content = tool_result.get("content", "")
    status, error_message = _infer_action_result_status(result_content)

    return NormalizedAgentAction(
        id=action_id,
        session_id=session_id,
        turn_id=turn_id,
        run_id=run_id,
        segment_id=segment_id,
        api_call_id=api_call_id,
        tool_call_id=tc_id,
        result_message_id=tool_result.get("message_id"),
        action_type=_map_tool_name(part.get("name", "")),
        name=part.get("name", ""),
        target=(
            part.get("arguments", {}).get("filePath")
            or part.get("arguments", {}).get("path")
            or part.get("arguments", {}).get("command")
        ),
        arguments_json=part.get("arguments"),
        result_summary=_truncate(result_content),
        started_at=None,
        ended_at=None,
        status=status,
        error_message=error_message,
        estimated_result_tokens=len(result_content) // 4 if result_content else 0,
    )


def _build_action_patch(
    tc_id: str,
    tool_result: dict[str, Any],
) -> NormalizedActionPatch:
    result_content = tool_result.get("content", "")
    status, error_message = _infer_action_result_status(result_content)
    return NormalizedActionPatch(
        tool_call_id=tc_id,
        result_message_id=tool_result.get("message_id"),
        result_summary=_truncate(result_content),
        status=status,
        error_message=error_message,
        estimated_result_tokens=len(result_content) // 4 if result_content else 0,
    )


def _infer_action_result_status(result_content: Any) -> tuple[str, str | None]:
    if isinstance(result_content, str) and "ERROR" in result_content:
        return "failed", _truncate(result_content, 200)
    return "completed", None


def _index_tool_result(e: RawEvent, index: dict[str, dict[str, Any]]) -> None:
    # Synthetic format: parts[].toolCallId with parts[].content
    parts = e.raw.get("parts")
    if isinstance(parts, list):
        for part in parts:
            tc_id = part.get("toolCallId", "")
            if tc_id:
                content = part.get("content", "")
                content_str = (
                    content.get("text", content)
                    if isinstance(content, dict)
                    else str(content)
                )
                index[tc_id] = {
                    "content": content_str,
                    "message_id": e.id,
                }
                return  # synthetic: one toolCallId per toolResult message

    # Real TBKY format: message.toolCallId, message.content is list of parts
    msg = e.raw.get("message")
    if isinstance(msg, dict):
        tc_id = msg.get("toolCallId", "")
        if tc_id:
            content_parts = msg.get("content") or []
            combined = " ".join(
                p.get("text", "") for p in content_parts
                if isinstance(p, dict) and p.get("type") == "text"
            )
            index[tc_id] = {
                "content": combined,
                "message_id": e.id,
            }


def _append_usage_diagnostic(
    e: RawEvent,
    usage_raw: dict[str, Any],
    diagnostics: list[ParserDiagnostic],
) -> None:
    if not isinstance(usage_raw, dict) or not usage_raw:
        diagnostics.append(ParserDiagnostic(
            level="warning",
            code="missing_usage",
            message=f"No usage field on assistant message {e.id}",
            source_line=e.source_line,
        ))
        return

    normalized = normalize_openclaw_usage_for_fixture(usage_raw)

    # ── Check for zero cost (TBKY provider) ──
    if normalized.raw_cost is not None:
        cost_values = [v for v in normalized.raw_cost.values() if isinstance(v, (int, float))]
        if cost_values and all(v == 0 for v in cost_values):
            diagnostics.append(ParserDiagnostic(
                level="info",
                code="usage_cost_zero_provider",
                message=f"Provider-reported cost is all zero on {e.id} (TBKY API characteristic)",
                source_line=e.source_line,
            ))

    # ── Check format variant ──
    if normalized.format_variant == "legacy_tokens":
        diagnostics.append(ParserDiagnostic(
            level="info",
            code="legacy_usage_fields",
            message=f"Legacy usage fields (inputTokens/outputTokens) on {e.id}",
            source_line=e.source_line,
        ))
    elif normalized.format_variant == "unknown":
        diagnostics.append(ParserDiagnostic(
            level="warning",
            code="unknown_usage_format",
            message=f"Unknown usage format on {e.id}: no recognised token fields",
            source_line=e.source_line,
        ))
        return  # can't check further

    # ── Check completeness (active format) ──
    if normalized.format_variant in ("real_short", "mixed"):
        active_keys = _SHORT_USAGE_KEYS
    else:
        active_keys = _LEGACY_USAGE_KEYS

    present_fields = {key for key in active_keys if key in usage_raw}
    if len(present_fields) < len(active_keys):
        diagnostics.append(ParserDiagnostic(
            level="warning",
            code="partial_usage",
            message=(
                f"Partial usage on {e.id}: {sorted(present_fields)}/{len(active_keys)} fields "
                f"(format={normalized.format_variant})"
            ),
            source_line=e.source_line,
        ))

    # ── Raw total consistency ──
    if normalized.consistency_status == "computed_missing_raw_total":
        diagnostics.append(ParserDiagnostic(
            level="info",
            code="usage_total_missing",
            message=f"Raw totalTokens missing on {e.id}; computed total={normalized.total_tokens}",
            source_line=e.source_line,
        ))
    elif normalized.consistency_status == "mismatch":
        diagnostics.append(ParserDiagnostic(
            level="warning",
            code="usage_total_mismatch",
            message=(
                f"Raw totalTokens={normalized.raw_total_tokens} != computed sum "
                f"{normalized.total_tokens} on {e.id}"
            ),
            source_line=e.source_line,
        ))


def _build_unknown_event(e: RawEvent, source_path: str | None) -> NormalizedUnknownEvent:
    raw_keys = list(e.raw.keys())
    return NormalizedUnknownEvent(
        id=e.id,
        source_path=source_path or e.source_path,
        source_line=e.source_line,
        event_type=e.event_type,
        reason=_unknown_reason(e),
        raw_summary=_truncate(str({k: e.raw.get(k) for k in raw_keys[:5]})),
    )


def _unknown_reason(e: RawEvent) -> str:
    role = e.role
    if role is None:
        return "missing role"
    if role not in ("user", "assistant", "toolResult"):
        return f"unrecognised role: {role}"
    return "unrecognised event"


# ── Utilities ──────────────────────────────────────────────────────────────


def _truncate(text: str, max_len: int = _SUMMARY_MAX_CHARS) -> str:
    if len(text) <= max_len:
        return text
    return text[:max_len] + "..."


def _map_tool_name(name: str) -> str:
    """Map OpenClaw tool names to action_type."""
    mapping = {
        "read_file": "file_read",
        "read": "file_read",
        "write_file": "file_write",
        "write": "file_write",
        "shell_command": "shell_command",
        "exec": "shell_command",
        "search": "search",
        "web_search": "search_query",
        "web_fetch": "file_read",
    }
    return mapping.get(name, name)
