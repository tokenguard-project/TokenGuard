"""Metrics Service — combine repository, tree builder, and costing into stable DTOs."""

from __future__ import annotations

import logging
import re
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import PurePosixPath

from sqlalchemy import func, or_
from sqlalchemy.orm import Session as DBSession

from src.engine.collection.monitoring.service import (
    format_display_path,
    resolve_effective_monitoring_settings,
)
from src.engine.mining.analyzer.findings_repository import count_by_session as count_findings
from src.engine.mining.analyzer.findings_repository import get_by_session as list_findings
from src.engine.modeling.metrics.costing import (
    DEEPSEEK_FLASH_PRICING_VERSION,
    DEEPSEEK_PRO_PRICING_VERSION,
    PRICING_SOURCE_URL,
    PRICING_VERSION,
    component_cost_amounts,
    estimate_cost,
    estimate_cost_amount,
    estimate_deepseek_flash_cost_amount,
    estimate_deepseek_pro_cost_amount,
)
from src.engine.modeling.metrics.otel_aggregator import (
    build_otel_session_tree,
    detect_otel_session_source,
    extract_metric_tokens,
    extract_span_tokens,
    get_otel_session_token_totals,
    list_otel_sessions,
)
from src.engine.modeling.metrics.tree import build_execution_tree as _build_tree
from src.engine.platform.foundation.error_handlers import NotFoundError
from src.engine.platform.schemas.common import PaginatedResponse
from src.engine.platform.schemas.finding import FindingSummary
from src.engine.platform.schemas.metrics import (
    ConfirmedRedundantSpan,
    CostEstimate,
    CumulativeCleanup,
    LiveMetricsSummary,
    LiveSnapshot,
    LiveSnapshotPricing,
    LiveSnapshotSession,
    PressureSummary,
    ResourceSnapshot,
    SessionTokenCosts,
    SessionTopConsumer,
    TokenComponentCost,
    TokenTotals,
)
from src.engine.platform.schemas.session import (
    SessionDetail,
    SessionSummary,
    TreeNode,
)
from src.engine.platform.storage.direct_agent_records import DirectAgentEventRecord
from src.engine.platform.storage.models import (
    AgentAction,
    CausalChainOutcome,
    OtelIngestionCheckpoint,
    OtelLog,
    OtelMetric,
    OtelSpan,
    ResourceSampleRecord,
    Turn,
)
from src.engine.platform.storage.models import Session as SessionModel
from src.engine.platform.storage.repositories.metrics import (
    get_execution_tree_rows,
    get_live_metrics_rows,
    get_session_by_id,
    list_sessions_with_counts,
)
from src.harness.mcp.query import query_redundant_risk
from src.harness.mcp.schemas import RedundantRiskQueryRequest

logger = logging.getLogger(__name__)

# A session is still running if its last span ended within this threshold.
_SESSION_RUNNING_THRESHOLD_NS = 5 * 60 * 10**9
_NS_PER_SECOND = 10**9
_CURRENT_TOKEN_WINDOW_SECONDS = 10
_CURRENT_TOKEN_HOT_THRESHOLD = 5_000
_TOKEN_ACTIVITY_SPAN_NAMES = {
    "claude_code.llm_request",
    "claude_code.interaction",
    "openclaw.llm_request",
}
_TOKEN_ACTIVITY_LOG_EVENTS = {"api_request", "user_prompt"}
_TOKEN_METRIC_NAMES = {"claude_code.token.usage", "openclaw.tokens"}
_DIRECT_TOKEN_ACTIVITY_EVENTS = {"user_prompt", "context_assembled", "model_call"}

try:
    import psutil
except ImportError:
    psutil = None  # type: ignore[assignment]


def _safe_share(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def _format_token_compact(tokens: int) -> str:
    if tokens >= 1_000_000:
        return f"{tokens / 1_000_000:.1f}M"
    if tokens >= 1_000:
        return f"{tokens / 1_000:.1f}K"
    return str(tokens)


def _severity_for_tokens(tokens: int) -> tuple[str, str]:
    if tokens >= 10_000:
        return "high", "高"
    if tokens >= 1_000:
        return "medium", "中"
    return "low", "低"


def _pressure_status(pressure_pct: int) -> tuple[str, str]:
    if pressure_pct <= 0:
        return "idle", "空闲"
    if pressure_pct >= 85:
        return "hot", "高压"
    if pressure_pct >= 60:
        return "warm", "偏热"
    return "normal", "正常"


def _duration_minutes(started_at, ended_at) -> float | None:
    if started_at is None:
        return None
    end = ended_at or datetime.now(timezone.utc)
    if started_at.tzinfo is None and end.tzinfo is not None:
        end = end.replace(tzinfo=None)
    if started_at.tzinfo is not None and end.tzinfo is None:
        started_at = started_at.replace(tzinfo=None)
    seconds = (end - started_at).total_seconds()
    if seconds <= 0:
        return None
    return max(seconds / 60.0, 1.0)


def _token_rate(total: int, minutes: float | None) -> int | None:
    if minutes is None or total <= 0:
        return None
    return int(total / minutes)


def _window_token_rate(total: int, window_seconds: int) -> int | None:
    if total <= 0 or window_seconds <= 0:
        return None
    return int(total * 60 / window_seconds)


def _format_token_rate_label(total: int, minutes: float | None) -> str:
    rate = _token_rate(total, minutes)
    if rate is None:
        return "--"
    return f"{_format_token_compact(rate)}/min"


def _datetime_to_unix_ns(value: datetime | None) -> int | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return int(value.timestamp() * _NS_PER_SECOND)


def _add_token_totals(target: TokenTotals, delta: TokenTotals) -> None:
    target.input_tokens += delta.input_tokens
    target.output_tokens += delta.output_tokens
    target.cache_read_tokens += delta.cache_read_tokens
    target.cache_write_tokens += delta.cache_write_tokens
    target.total_tokens += delta.total_tokens


def _max_token_totals(*candidates: TokenTotals) -> TokenTotals:
    if not candidates:
        return TokenTotals()
    selected = max(candidates, key=lambda candidate: candidate.total_tokens)
    return TokenTotals(
        input_tokens=selected.input_tokens,
        output_tokens=selected.output_tokens,
        cache_read_tokens=selected.cache_read_tokens,
        cache_write_tokens=selected.cache_write_tokens,
        total_tokens=selected.total_tokens,
    )


def _latest_observed_unix_ns(
    *values: int | None,
    received_at: datetime | None = None,
    now_ns: int | None = None,
) -> int | None:
    candidates = [value for value in values if value is not None]
    received_ns = _datetime_to_unix_ns(received_at)
    if received_ns is not None:
        candidates.append(received_ns)
    if now_ns is not None:
        candidates = [value for value in candidates if value <= now_ns]
    return max(candidates, default=None)


def _span_observed_unix_ns(span: OtelSpan, *, now_ns: int | None = None) -> int | None:
    return _latest_observed_unix_ns(
        span.end_time_unix_nano,
        span.start_time_unix_nano,
        now_ns=now_ns,
    )


def _log_observed_unix_ns(log: OtelLog, *, now_ns: int | None = None) -> int | None:
    return _latest_observed_unix_ns(
        log.observed_time_unix_nano,
        log.time_unix_nano,
        now_ns=now_ns,
    )


def _metric_observed_unix_ns(metric: OtelMetric, *, now_ns: int | None = None) -> int | None:
    return _latest_observed_unix_ns(
        metric.time_unix_nano,
        metric.start_time_unix_nano,
        now_ns=now_ns,
    )


def _direct_observed_unix_ns(
    event: DirectAgentEventRecord,
    *,
    now_ns: int | None = None,
) -> int | None:
    return _latest_observed_unix_ns(
        _datetime_to_unix_ns(event.ended_at),
        _datetime_to_unix_ns(event.started_at),
        now_ns=now_ns,
    )


def _extract_direct_tokens(event: DirectAgentEventRecord) -> TokenTotals:
    data = event.data_json or {}
    return TokenTotals(
        input_tokens=int(data.get("input_tokens") or 0),
        output_tokens=int(data.get("output_tokens") or 0),
        cache_read_tokens=int(data.get("cache_read_tokens") or 0),
        cache_write_tokens=int(data.get("cache_write_tokens") or 0),
        total_tokens=int(data.get("total_tokens") or 0),
    )


def _is_in_current_window(observed_ns: int | None, *, cutoff_ns: int, now_ns: int) -> bool:
    return observed_ns is not None and cutoff_ns <= observed_ns <= now_ns


def _has_current_window_activity(
    db: DBSession,
    session_id: str,
    *,
    window_seconds: int = _CURRENT_TOKEN_WINDOW_SECONDS,
    now_ns: int | None = None,
) -> bool:
    now_ns = now_ns if now_ns is not None else int(time.time() * _NS_PER_SECOND)
    cutoff_ns = now_ns - int(window_seconds * _NS_PER_SECOND)

    for span in db.query(OtelSpan).filter(OtelSpan.session_id == session_id).all():
        if span.span_name not in _TOKEN_ACTIVITY_SPAN_NAMES:
            continue
        if _is_in_current_window(
            _span_observed_unix_ns(span, now_ns=now_ns),
            cutoff_ns=cutoff_ns,
            now_ns=now_ns,
        ):
            return True

    for log in db.query(OtelLog).filter(OtelLog.session_id == session_id).all():
        if (log.attributes_json or {}).get("event.name") not in _TOKEN_ACTIVITY_LOG_EVENTS:
            continue
        if _is_in_current_window(
            _log_observed_unix_ns(log, now_ns=now_ns),
            cutoff_ns=cutoff_ns,
            now_ns=now_ns,
        ):
            return True

    for metric in db.query(OtelMetric).filter(OtelMetric.session_id == session_id).all():
        if metric.metric_name not in _TOKEN_METRIC_NAMES:
            continue
        if _is_in_current_window(
            _metric_observed_unix_ns(metric, now_ns=now_ns),
            cutoff_ns=cutoff_ns,
            now_ns=now_ns,
        ):
            return True

    direct_events = (
        db.query(DirectAgentEventRecord)
        .filter(
            DirectAgentEventRecord.session_id == session_id,
            DirectAgentEventRecord.event_type.in_(_DIRECT_TOKEN_ACTIVITY_EVENTS),
        )
        .all()
    )
    for event in direct_events:
        if _is_in_current_window(
            _direct_observed_unix_ns(event, now_ns=now_ns),
            cutoff_ns=cutoff_ns,
            now_ns=now_ns,
        ):
            return True

    recent_resource_sample = (
        db.query(ResourceSampleRecord.id)
        .filter(
            ResourceSampleRecord.session_id == session_id,
            ResourceSampleRecord.ts >= cutoff_ns / _NS_PER_SECOND,
            ResourceSampleRecord.ts <= now_ns / _NS_PER_SECOND,
        )
        .first()
    )
    if recent_resource_sample is not None:
        return True

    return False


def _current_token_state(
    db: DBSession,
    session_id: str,
    current_tokens: TokenTotals,
    *,
    window_seconds: int = _CURRENT_TOKEN_WINDOW_SECONDS,
    now_ns: int | None = None,
) -> str:
    if current_tokens.total_tokens > 0:
        return "observed"
    if _has_current_window_activity(
        db,
        session_id,
        window_seconds=window_seconds,
        now_ns=now_ns,
    ):
        return "pending"
    return "idle"


def _list_current_window_spans(
    db: DBSession,
    session_id: str,
    *,
    window_seconds: int = _CURRENT_TOKEN_WINDOW_SECONDS,
    now_ns: int | None = None,
) -> list[OtelSpan]:
    now_ns = now_ns if now_ns is not None else int(time.time() * _NS_PER_SECOND)
    cutoff_ns = now_ns - int(window_seconds * _NS_PER_SECOND)
    spans = db.query(OtelSpan).filter(OtelSpan.session_id == session_id).all()
    return [
        span
        for span in spans
        if _is_in_current_window(
            _span_observed_unix_ns(span, now_ns=now_ns),
            cutoff_ns=cutoff_ns,
            now_ns=now_ns,
        )
    ]


def _summarize_current_window_tokens(
    db: DBSession,
    session_id: str,
    *,
    window_seconds: int = _CURRENT_TOKEN_WINDOW_SECONDS,
    now_ns: int | None = None,
) -> TokenTotals:
    now_ns = now_ns if now_ns is not None else int(time.time() * _NS_PER_SECOND)
    cutoff_ns = now_ns - int(window_seconds * _NS_PER_SECOND)

    span_totals = TokenTotals()
    for span in _list_current_window_spans(
        db,
        session_id,
        window_seconds=window_seconds,
        now_ns=now_ns,
    ):
        _add_token_totals(span_totals, extract_span_tokens(span.attributes_json))

    log_totals = TokenTotals()
    logs = db.query(OtelLog).filter(OtelLog.session_id == session_id).all()
    for log in logs:
        if not _is_in_current_window(
            _log_observed_unix_ns(log, now_ns=now_ns),
            cutoff_ns=cutoff_ns,
            now_ns=now_ns,
        ):
            continue
        attrs = log.attributes_json or {}
        if attrs.get("event.name") == "api_request":
            _add_token_totals(log_totals, extract_span_tokens(attrs))

    metric_totals = TokenTotals()
    metrics = (
        db.query(OtelMetric)
        .filter(
            OtelMetric.session_id == session_id,
            OtelMetric.metric_name.in_(_TOKEN_METRIC_NAMES),
        )
        .all()
    )
    for metric in metrics:
        if not _is_in_current_window(
            _metric_observed_unix_ns(metric, now_ns=now_ns),
            cutoff_ns=cutoff_ns,
            now_ns=now_ns,
        ):
            continue
        _add_token_totals(
            metric_totals,
            extract_metric_tokens(metric.metric_name, metric.attributes_json, metric.value_json),
        )

    direct_totals = TokenTotals()
    direct_events = (
        db.query(DirectAgentEventRecord)
        .filter(
            DirectAgentEventRecord.session_id == session_id,
            DirectAgentEventRecord.event_type == "model_call",
        )
        .all()
    )
    for event in direct_events:
        if not _is_in_current_window(
            _direct_observed_unix_ns(event, now_ns=now_ns),
            cutoff_ns=cutoff_ns,
            now_ns=now_ns,
        ):
            continue
        _add_token_totals(direct_totals, _extract_direct_tokens(event))

    return _max_token_totals(span_totals, log_totals, metric_totals, direct_totals)


def get_confirmed_redundant_top_spans(
    db: DBSession,
    session_id: str,
    *,
    limit: int = 3,
    window_seconds: int = _CURRENT_TOKEN_WINDOW_SECONDS,
    now_ns: int | None = None,
    min_confidence: float = 0.7,
) -> list[ConfirmedRedundantSpan]:
    window_spans = _list_current_window_spans(
        db,
        session_id,
        window_seconds=window_seconds,
        now_ns=now_ns,
    )
    if not window_spans:
        return []

    spans_by_id = {span.span_id: span for span in window_spans if span.span_id}
    tokens_by_span_id = {
        span_id: extract_span_tokens(span.attributes_json)
        for span_id, span in spans_by_id.items()
    }
    span_ids = list(spans_by_id.keys())
    if not span_ids:
        return []

    response = query_redundant_risk(
        db,
        RedundantRiskQueryRequest(
            session_id=session_id,
            span_ids=span_ids,
            min_confidence=min_confidence,
        ),
    )

    result: list[ConfirmedRedundantSpan] = []
    seen_span_ids: set[str] = set()
    for hit in response.direct_hits:
        if hit.source != "direct_kb" or not hit.executable or not hit.span_id:
            continue
        if hit.span_id in seen_span_ids or hit.span_id not in tokens_by_span_id:
            continue

        tokens = tokens_by_span_id[hit.span_id]
        if tokens.total_tokens <= 0:
            continue

        seen_span_ids.add(hit.span_id)
        span = spans_by_id[hit.span_id]
        result.append(
            ConfirmedRedundantSpan(
                span_id=hit.span_id,
                node_id=hit.node_id,
                label=span.span_name,
                reason=hit.reason,
                confidence=hit.confidence,
                chain_signature=hit.chain_signature,
                estimated_saving_tokens=tokens.total_tokens,
                estimated_saving_cost=estimate_cost(tokens),
                input_tokens=tokens.input_tokens,
                output_tokens=tokens.output_tokens,
                cache_read_tokens=tokens.cache_read_tokens,
                cache_write_tokens=tokens.cache_write_tokens,
            )
        )

    result.sort(
        key=lambda item: (
            item.estimated_saving_tokens,
            item.confidence,
            item.span_id,
        ),
        reverse=True,
    )
    return result[:limit]


def _get_first_turn_prompt_summary(db: DBSession, session_id: str) -> str | None:
    row = (
        db.query(Turn.prompt_summary)
        .filter(Turn.session_id == session_id)
        .order_by(Turn.index.asc(), Turn.created_at.asc())
        .first()
    )
    return row[0] if row else None


def _get_first_otel_user_prompt(db: DBSession, session_id: str) -> str | None:
    """Extract the first user prompt from OTel interaction spans."""
    row = (
        db.query(OtelSpan.attributes_json)
        .filter(
            OtelSpan.session_id == session_id,
            OtelSpan.span_name == "claude_code.interaction",
            OtelSpan.attributes_json.isnot(None),
        )
        .order_by(OtelSpan.start_time_unix_nano.asc())
        .first()
    )
    if row and row[0]:
        prompt = row[0].get("user_prompt")
        if isinstance(prompt, str) and prompt.strip():
            return prompt.strip()
    return None


def _otel_session_is_running(max_end_ns: int | None) -> bool:
    """A session is still running if its last span ended within 5 minutes."""
    if max_end_ns is None:
        return False
    now_ns = int(time.time() * 1e9)
    return (now_ns - max_end_ns) < _SESSION_RUNNING_THRESHOLD_NS


def _count_otel_candidate_windows(db: DBSession, session_id: str) -> int:
    from src.engine.mining.analyzer.candidate_window_generator import generate_candidate_windows

    return len(generate_candidate_windows(db, session_id))


def _clean_title(text: str | None) -> str | None:
    if not text:
        return text
    # 1. 移除 "Sender (untrusted metadata):\n```json\n...\n```" 块（支持跨行匹配）
    cleaned = re.sub(
        r'(?i)Sender \(untrusted metadata\):[\s\S]*?```(?:json)?\s*[\s\S]*?```',
        '',
        text,
    )
    # 2. 移除常用时间戳形式，例如 [Tue 2026-05-12 19:11 GMT+8] 或 [2026-05-12 19:11:33] 等
    cleaned = re.sub(
        r'\[[A-Za-z]{3}\s+\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}(?::\d{2})?\s+GMT[+-]\d+\]',
        '',
        cleaned,
    )
    # 3. 移除工作目录
    cleaned = re.sub(r'(?i)\[working folder:\s*.*?\]', '', cleaned)
    # 4. 移除行首/尾可能遗漏的方括号包裹
    cleaned = re.sub(r'\[.*?\]', '', cleaned)
    # 5. 回车、换行等多余空格的微排
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned


def _build_source_label(source_path: str | None) -> str | None:
    if not source_path:
        return None

    parts = [part for part in PurePosixPath(source_path).parts if part not in {"/", "\\"}]
    if not parts:
        return source_path

    file_name = parts[-1]
    if file_name.lower() == "session.jsonl" and len(parts) >= 2:
        return "/".join(parts[-2:])
    return file_name


def _build_display_title(
    prompt_summary: str | None,
    source_label: str | None,
    session_id: str,
) -> str:
    cleaned_prompt = _clean_title(prompt_summary)
    for candidate in (cleaned_prompt, source_label, session_id):
        if candidate is not None and candidate.strip():
            return candidate.strip()
    return session_id


def _estimate_otel_cost_amount(otel) -> float:
    pricing_profile = getattr(otel, "pricing_profile", "fallback")
    if pricing_profile == "deepseek_v4_pro":
        return estimate_deepseek_pro_cost_amount(
            input_tokens=otel.total_input_tokens,
            output_tokens=otel.total_output_tokens,
            cache_read_tokens=otel.total_cache_read_tokens,
            cache_write_tokens=otel.total_cache_write_tokens,
        )
    if pricing_profile == "deepseek_v4_flash":
        return estimate_deepseek_flash_cost_amount(
            input_tokens=otel.total_input_tokens,
            output_tokens=otel.total_output_tokens,
            cache_read_tokens=otel.total_cache_read_tokens,
            cache_write_tokens=otel.total_cache_write_tokens,
        )
    return estimate_cost_amount(
        input_tokens=otel.total_input_tokens,
        output_tokens=otel.total_output_tokens,
        cache_read_tokens=otel.total_cache_read_tokens,
        cache_write_tokens=otel.total_cache_write_tokens,
    )


def _enrich_otel_session(db: DBSession, summary: SessionSummary) -> None:
    """Attach outcome and flags to an OTel SessionSummary/Detail in-place."""
    if not summary.source_kind.startswith("otel"):
        return
    try:
        from src.engine.mining.analyzer.outcome_classifier import classify_session_outcome
        from src.engine.modeling.metrics.session_flags import compute_session_flags

        outcome = classify_session_outcome(db, summary.id)
        summary.outcome = outcome.outcome
        summary.outcome_confidence = outcome.confidence
        summary.flags = compute_session_flags(db, summary.id)
    except Exception:
        logger.warning("session enrichment failed", exc_info=True)
        summary.outcome = "unclear"
        summary.outcome_confidence = 0.0
        summary.flags = []


def build_session_tree(db: DBSession, session_id: str) -> TreeNode:
    # Try legacy first
    rows = get_execution_tree_rows(db, session_id)
    if rows is not None and rows.session.source_kind != "otel_raw":
        effective = resolve_effective_monitoring_settings(db)
        tree = _build_tree(rows)
        tree.label = (
            format_display_path(
                rows.session.source_path,
                redact_sensitive=effective.redact_sensitive,
            )
            or rows.session.id
        )
        findings = list_findings(db, session_id)
        _apply_finding_counts(tree, _build_finding_count_index(rows, findings))
        return tree

    # Try OTel path
    otel_tree = build_otel_session_tree(db, session_id)
    if otel_tree is not None:
        return otel_tree

    raise NotFoundError(
        code="SESSION_NOT_FOUND",
        message=f"Session {session_id!r} not found",
    )


def list_session_summaries(
    db: DBSession,
    *,
    limit: int = 50,
    offset: int = 0,
) -> PaginatedResponse[SessionSummary]:
    effective = resolve_effective_monitoring_settings(db)

    # ── Legacy sessions (from sessions table) ──
    # Fetch all; pagination applied after merging with OTel sessions
    legacy_results, legacy_total = list_sessions_with_counts(db, limit=10_000, offset=0)
    legacy_items: list[SessionSummary] = []
    for r in legacy_results:
        s = r.session
        if s.source_kind == "otel_raw":
            continue
        display_path = format_display_path(
            s.source_path, redact_sensitive=effective.redact_sensitive,
        )
        source_label = _build_source_label(display_path)
        display_title = _build_display_title(
            _get_first_turn_prompt_summary(db, s.id), source_label, s.id,
        )
        cost = 0.0 if s.total_tokens == 0 else estimate_cost_amount_via_session(s)
        legacy_items.append(
            SessionSummary(
                id=s.id,
                source_kind=s.source_kind or "jsonl_legacy",
                display_title=display_title,
                source_label=source_label,
                source_path=display_path,
                trace_id=s.trace_id,
                span_id=s.span_id,
                turn_count=r.turn_count,
                started_at=s.started_at,
                ended_at=s.ended_at,
                status=s.status,
                total_tokens=s.total_tokens,
                estimated_cost=cost,
                finding_count=count_findings(db, s.id),
                estimated_saving_tokens=0,
                total_input_tokens=s.total_input_tokens,
                total_output_tokens=s.total_output_tokens,
                total_cache_read_tokens=s.total_cache_read_tokens,
                total_cache_write_tokens=s.total_cache_write_tokens,
            )
        )

    # ── OTel sessions (from otel_spans) ──
    # Fetch all; pagination applied after merging with legacy sessions
    otel_results = list_otel_sessions(db, limit=10_000, offset=0)
    otel_items: list[SessionSummary] = []
    for otel in otel_results:
        started_at = None
        if otel.min_start_ns is not None:
            started_at = datetime.fromtimestamp(otel.min_start_ns / 1e9, tz=timezone.utc)
        ended_at = None
        if otel.max_end_ns is not None:
            ended_at = datetime.fromtimestamp(otel.max_end_ns / 1e9, tz=timezone.utc)

        first_prompt = _get_first_otel_user_prompt(db, otel.session_id)
        display_title = _build_display_title(first_prompt, otel.source_label, otel.session_id)
        is_running = _otel_session_is_running(otel.max_end_ns)

        otel_items.append(
            SessionSummary(
                id=otel.session_id,
                source_kind=otel.source_kind,
                display_title=display_title,
                source_label=otel.source_label,
                source_path=None,
                trace_id=None,
                span_id=None,
                turn_count=otel.trace_count,
                started_at=started_at,
                ended_at=ended_at,
                status="running" if is_running else "completed",
                total_tokens=otel.total_tokens,
                estimated_cost=_estimate_otel_cost_amount(otel),
                finding_count=_count_otel_candidate_windows(db, otel.session_id),
                estimated_saving_tokens=0,
                total_input_tokens=otel.total_input_tokens,
                total_output_tokens=otel.total_output_tokens,
                total_cache_read_tokens=otel.total_cache_read_tokens,
                total_cache_write_tokens=otel.total_cache_write_tokens,
            )
        )

    # ── Merge and sort by time (newest first) ──
    all_items = legacy_items + otel_items
    all_items.sort(
        key=lambda x: x.started_at.replace(tzinfo=None) if x.started_at else datetime(1970, 1, 1),
        reverse=True,
    )

    # ── Enrich OTel sessions with outcome + flags ──
    for item in all_items:
        _enrich_otel_session(db, item)

    total = len(all_items)
    items = all_items[offset:offset + limit]
    return PaginatedResponse(items=items, total=total)


def get_session_detail(db: DBSession, session_id: str) -> SessionDetail:
    # Try legacy first
    session = get_session_by_id(db, session_id)
    if session is not None and session.source_kind != "otel_raw":
        effective = resolve_effective_monitoring_settings(db)
        display_path = format_display_path(
            session.source_path, redact_sensitive=effective.redact_sensitive,
        )
        source_label = _build_source_label(display_path)
        return SessionDetail(
            id=session.id,
            source_kind=session.source_kind or "jsonl_legacy",
            display_title=_build_display_title(
                _get_first_turn_prompt_summary(db, session.id), source_label, session.id,
            ),
            source_label=source_label,
            source_path=display_path,
            trace_id=session.trace_id,
            span_id=session.span_id,
            turn_count=db.query(Turn).filter(Turn.session_id == session.id).count(),
            started_at=session.started_at,
            ended_at=session.ended_at,
            status=session.status,
            total_tokens=session.total_tokens,
            estimated_cost=estimate_cost_amount_via_session(session),
            finding_count=count_findings(db, session.id),
            estimated_saving_tokens=0,
            total_input_tokens=session.total_input_tokens,
            total_output_tokens=session.total_output_tokens,
            total_cache_read_tokens=session.total_cache_read_tokens,
            total_cache_write_tokens=session.total_cache_write_tokens,
        )

    # Try OTel path: find the session from otel_spans
    otel_sessions = list_otel_sessions(db, limit=10_000, offset=0)
    otel = next((s for s in otel_sessions if s.session_id == session_id), None)
    if otel is None:
        raise NotFoundError(
            code="SESSION_NOT_FOUND",
            message=f"Session {session_id!r} not found",
        )

    started_at = None
    if otel.min_start_ns is not None:
        started_at = datetime.fromtimestamp(otel.min_start_ns / 1e9, tz=timezone.utc)
    ended_at = None
    if otel.max_end_ns is not None:
        ended_at = datetime.fromtimestamp(otel.max_end_ns / 1e9, tz=timezone.utc)

    first_prompt = _get_first_otel_user_prompt(db, otel.session_id)
    display_title = _build_display_title(first_prompt, otel.source_label, otel.session_id)
    is_running = _otel_session_is_running(otel.max_end_ns)

    detail = SessionDetail(
        id=otel.session_id,
        source_kind=otel.source_kind,
        display_title=display_title,
        source_label=otel.source_label,
        source_path=None,
        trace_id=None,
        span_id=None,
        turn_count=otel.trace_count,
        started_at=started_at,
        ended_at=ended_at,
        status="running" if is_running else "completed",
        total_tokens=otel.total_tokens,
        estimated_cost=_estimate_otel_cost_amount(otel),
        finding_count=_count_otel_candidate_windows(db, otel.session_id),
        estimated_saving_tokens=0,
        total_input_tokens=otel.total_input_tokens,
        total_output_tokens=otel.total_output_tokens,
        total_cache_read_tokens=otel.total_cache_read_tokens,
        total_cache_write_tokens=otel.total_cache_write_tokens,
    )
    _enrich_otel_session(db, detail)  # type: ignore[arg-type]
    return detail


def get_live_metrics(db: DBSession) -> LiveMetricsSummary:
    live = get_live_metrics_rows(db)

    # Sum the four token columns across all non-deleted legacy sessions.
    base = db.query(SessionModel).filter(SessionModel.deleted_at.is_(None))
    agg = base.with_entities(
        func.coalesce(func.sum(SessionModel.total_input_tokens), 0),
        func.coalesce(func.sum(SessionModel.total_output_tokens), 0),
        func.coalesce(func.sum(SessionModel.total_cache_read_tokens), 0),
        func.coalesce(func.sum(SessionModel.total_cache_write_tokens), 0),
    ).one_or_none()

    if agg:
        agg_totals = TokenTotals(
            input_tokens=int(agg[0]),
            output_tokens=int(agg[1]),
            cache_read_tokens=int(agg[2]),
            cache_write_tokens=int(agg[3]),
            total_tokens=live.total_tokens,
        )
    else:
        agg_totals = TokenTotals()

    # OTel is the primary ingestion path after migration. Live metrics must include
    # raw OTel sessions because they are intentionally not written to legacy tables.
    otel_sessions = list_otel_sessions(db, limit=10_000, offset=0)
    otel_totals = TokenTotals()
    otel_cost_amount = 0.0
    for otel in otel_sessions:
        otel_totals.input_tokens += otel.total_input_tokens
        otel_totals.output_tokens += otel.total_output_tokens
        otel_totals.cache_read_tokens += otel.total_cache_read_tokens
        otel_totals.cache_write_tokens += otel.total_cache_write_tokens
        otel_totals.total_tokens += otel.total_tokens
        otel_cost_amount += _estimate_otel_cost_amount(otel)

    legacy_cost = estimate_cost(agg_totals)
    pricing_version = legacy_cost.pricing_version
    if otel_sessions:
        pricing_version = f"{legacy_cost.pricing_version}+otel_source_aware_v1"
    total_cost = CostEstimate(
        amount=legacy_cost.amount + otel_cost_amount,
        currency=legacy_cost.currency,
        pricing_version=pricing_version,
    )

    agg_totals.input_tokens += otel_totals.input_tokens
    agg_totals.output_tokens += otel_totals.output_tokens
    agg_totals.cache_read_tokens += otel_totals.cache_read_tokens
    agg_totals.cache_write_tokens += otel_totals.cache_write_tokens
    agg_totals.total_tokens += otel_totals.total_tokens

    otel_latest = (
        db.query(OtelSpan)
        .filter(OtelSpan.session_id.isnot(None))
        .order_by(OtelSpan.received_at.desc(), OtelSpan.start_time_unix_nano.desc())
        .first()
    )
    latest_session_id = live.latest_session_id
    if otel_latest is not None:
        latest_session_id = otel_latest.session_id

    # Query OTel ingestion checkpoints for receiver health. Receiver health is
    # separate from task liveness: a connected OTLP receiver does not mean any
    # session is currently running.
    receiver_connected = False
    last_otel_received_at = None
    last_otel_received_dt = None
    ingested_span_count = 0
    ingested_log_count = 0
    ingested_metric_count = 0
    decode_error_count = 0
    try:
        checkpoints = db.query(OtelIngestionCheckpoint).all()
        for cp in checkpoints:
            if cp.status == "active" and cp.last_received_at is not None:
                receiver_connected = True
                if last_otel_received_dt is None or cp.last_received_at > last_otel_received_dt:
                    last_otel_received_dt = cp.last_received_at
                    last_otel_received_at = cp.last_received_at.isoformat()
            if cp.signal_type == "traces":
                ingested_span_count = cp.processed_count
            elif cp.signal_type == "logs":
                ingested_log_count = cp.processed_count
            elif cp.signal_type == "metrics":
                ingested_metric_count = cp.processed_count
            decode_error_count += cp.decode_error_count
    except Exception:
        logger.warning("Failed to read OTel checkpoints", exc_info=True)

    # Count running OTel sessions (last span within 5 minutes).
    otel_running_count = sum(1 for o in otel_sessions if _otel_session_is_running(o.max_end_ns))

    return LiveMetricsSummary(
        session_count=live.session_count + len(otel_sessions),
        running_session_count=live.running_session_count + int(otel_running_count),
        total_tokens=agg_totals.total_tokens,
        estimated_cost=total_cost,
        latest_session_id=latest_session_id,
        receiver_connected=receiver_connected,
        last_otel_received_at=last_otel_received_at,
        ingested_span_count=ingested_span_count,
        ingested_log_count=ingested_log_count,
        ingested_metric_count=ingested_metric_count,
        decode_error_count=decode_error_count,
    )


# ── System resource snapshot (cached, short TTL) ──────────────────────────────

_RESOURCE_SAMPLE_LOOKBACK_ROWS = 500
_RESOURCE_SAMPLE_RATE_WINDOW_S = 5.0


# ── Pressure summary ──────────────────────────────────────────────────────────


def _logical_cpu_count() -> int:
    if psutil is None:
        return 1
    try:
        return max(int(psutil.cpu_count() or 1), 1)
    except Exception:
        logger.debug("logical CPU count lookup failed", exc_info=True)
        return 1


def _normalize_process_tree_cpu_percent(raw_cpu_percent: float) -> float:
    normalized = raw_cpu_percent / _logical_cpu_count()
    return round(min(max(normalized, 0.0), 100.0), 1)


def _summarize_resource_sample_rows(
    rows,
    *,
    total_memory_bytes: int | None = None,
) -> dict:
    """Summarize recent session resource samples for floating-window cards."""
    result: dict = {"cpu_percent": None, "memory_percent": None, "disk_rw_mbps": None}
    rows = list(rows)
    if not rows:
        return result

    latest_ts = max(row.ts for row in rows if row.ts is not None)
    rows = [
        row for row in rows
        if row.ts is not None and latest_ts - row.ts <= _RESOURCE_SAMPLE_RATE_WINDOW_S
    ]
    latest_rows = [row for row in rows if row.ts == latest_ts]

    cpu_values = [row.cpu_percent for row in latest_rows if row.cpu_percent is not None]
    if cpu_values:
        result["cpu_percent"] = _normalize_process_tree_cpu_percent(sum(cpu_values))

    rss_values = [row.rss_bytes for row in latest_rows if row.rss_bytes is not None]
    if rss_values:
        if total_memory_bytes is None and psutil is not None:
            try:
                total_memory_bytes = psutil.virtual_memory().total
            except Exception:
                logger.debug("virtual memory total lookup failed", exc_info=True)
        if total_memory_bytes and total_memory_bytes > 0:
            result["memory_percent"] = round(sum(rss_values) / total_memory_bytes * 100, 1)

    by_pid: dict[int, list] = defaultdict(list)
    for row in rows:
        by_pid[row.pid].append(row)

    total_delta_bytes = 0
    min_ts: float | None = None
    max_ts: float | None = None
    has_disk_delta = False
    for pid_rows in by_pid.values():
        ordered = sorted(pid_rows, key=lambda row: row.ts)
        first = ordered[0]
        last = ordered[-1]
        if first.ts is None or last.ts is None or last.ts <= first.ts:
            continue
        first_total = (first.read_bytes or 0) + (first.write_bytes or 0)
        last_total = (last.read_bytes or 0) + (last.write_bytes or 0)
        delta = last_total - first_total
        if delta < 0:
            continue
        total_delta_bytes += delta
        min_ts = first.ts if min_ts is None else min(min_ts, first.ts)
        max_ts = last.ts if max_ts is None else max(max_ts, last.ts)
        has_disk_delta = True

    if has_disk_delta and min_ts is not None and max_ts is not None and max_ts > min_ts:
        result["disk_rw_mbps"] = round(total_delta_bytes / (max_ts - min_ts) / (1024 * 1024), 2)

    return result


def _summarize_resource_sample_rows_bytes(rows) -> dict:
    """Bytes-level counterpart of _summarize_resource_sample_rows.

    Same 5s window and per-pid delta rules, but reports rss bytes and
    separate read/write rates for the floating client's v2 contract.
    Missing data stays None — a rate needs at least two samples.
    """
    result: dict = {
        "cpu_percent": None,
        "memory_used_bytes": None,
        "disk_read_bytes_per_second": None,
        "disk_write_bytes_per_second": None,
    }
    rows = [row for row in rows if row.ts is not None]
    if not rows:
        return result

    latest_ts = max(row.ts for row in rows)
    rows = [row for row in rows if latest_ts - row.ts <= _RESOURCE_SAMPLE_RATE_WINDOW_S]
    latest_rows = [row for row in rows if row.ts == latest_ts]

    cpu_values = [row.cpu_percent for row in latest_rows if row.cpu_percent is not None]
    if cpu_values:
        result["cpu_percent"] = _normalize_process_tree_cpu_percent(sum(cpu_values))

    rss_values = [row.rss_bytes for row in latest_rows if row.rss_bytes is not None]
    if rss_values:
        result["memory_used_bytes"] = int(sum(rss_values))

    by_pid: dict[int, list] = defaultdict(list)
    for row in rows:
        by_pid[row.pid].append(row)

    read_delta = 0
    write_delta = 0
    min_ts: float | None = None
    max_ts: float | None = None
    has_delta = False
    for pid_rows in by_pid.values():
        ordered = sorted(pid_rows, key=lambda row: row.ts)
        first = ordered[0]
        last = ordered[-1]
        if last.ts <= first.ts:
            continue
        pid_read = (last.read_bytes or 0) - (first.read_bytes or 0)
        pid_write = (last.write_bytes or 0) - (first.write_bytes or 0)
        if pid_read < 0 or pid_write < 0:
            continue
        read_delta += pid_read
        write_delta += pid_write
        min_ts = first.ts if min_ts is None else min(min_ts, first.ts)
        max_ts = last.ts if max_ts is None else max(max_ts, last.ts)
        has_delta = True

    if has_delta and min_ts is not None and max_ts is not None and max_ts > min_ts:
        span_s = max_ts - min_ts
        result["disk_read_bytes_per_second"] = round(read_delta / span_s, 2)
        result["disk_write_bytes_per_second"] = round(write_delta / span_s, 2)

    return result


def _sample_session_resources(db: DBSession, session_id: str) -> dict:
    rows = (
        db.query(ResourceSampleRecord)
        .filter(ResourceSampleRecord.session_id == session_id)
        .order_by(ResourceSampleRecord.ts.desc())
        .limit(_RESOURCE_SAMPLE_LOOKBACK_ROWS)
        .all()
    )
    if not rows:
        logger.debug(
            "resource summary unavailable for session=%s: no resource_samples rows",
            session_id,
        )
        return {"cpu_percent": None, "memory_percent": None, "disk_rw_mbps": None}
    summary = _summarize_resource_sample_rows(rows)
    logger.debug(
        "resource summary for session=%s from %d sample rows: cpu=%s memory=%s disk=%s",
        session_id,
        len(rows),
        summary["cpu_percent"],
        summary["memory_percent"],
        summary["disk_rw_mbps"],
    )
    return summary


def _latest_pressure_session_id(db: DBSession) -> str | None:
    candidates: list[tuple[float, str]] = []

    legacy = (
        db.query(SessionModel)
        .filter(SessionModel.deleted_at.is_(None))
        .order_by(
            func.coalesce(SessionModel.started_at, SessionModel.created_at).desc(),
            SessionModel.id.desc(),
        )
        .first()
    )
    if legacy is not None:
        observed_at = legacy.started_at or legacy.created_at
        observed_ns = _datetime_to_unix_ns(observed_at)
        candidates.append(((observed_ns or 0) / _NS_PER_SECOND, legacy.id))

    otel_sources = (
        (OtelSpan, OtelSpan.end_time_unix_nano),
        (OtelLog, OtelLog.observed_time_unix_nano),
        (OtelMetric, OtelMetric.time_unix_nano),
    )
    for model, event_time_column in otel_sources:
        row = (
            db.query(model)
            .filter(model.session_id.isnot(None))
            .order_by(model.received_at.desc(), event_time_column.desc())
            .first()
        )
        if row is None:
            continue
        received_at = row.received_at
        received_ns = _datetime_to_unix_ns(received_at)
        sort_key = (received_ns or 0) / _NS_PER_SECOND
        event_time_ns = getattr(row, event_time_column.key, None)
        if sort_key == 0.0 and event_time_ns is not None:
            sort_key = int(event_time_ns) / _NS_PER_SECOND
        candidates.append((sort_key, row.session_id))

    direct_event = (
        db.query(DirectAgentEventRecord)
        .order_by(
            DirectAgentEventRecord.received_at.desc(),
            DirectAgentEventRecord.ended_at.desc(),
            DirectAgentEventRecord.started_at.desc(),
            DirectAgentEventRecord.event_id.desc(),
        )
        .first()
    )
    if direct_event is not None:
        observed_ns = _latest_observed_unix_ns(
            _datetime_to_unix_ns(direct_event.ended_at),
            _datetime_to_unix_ns(direct_event.started_at),
            received_at=direct_event.received_at,
        )
        candidates.append(((observed_ns or 0) / _NS_PER_SECOND, direct_event.session_id))

    if not candidates:
        return None
    return max(candidates, key=lambda candidate: candidate[0])[1]


def _pressure_session_totals(db: DBSession, session_id: str) -> TokenTotals:
    legacy = db.get(SessionModel, session_id)
    if legacy is not None and legacy.source_kind != "otel_raw":
        return TokenTotals(
            input_tokens=legacy.total_input_tokens or 0,
            output_tokens=legacy.total_output_tokens or 0,
            cache_read_tokens=legacy.total_cache_read_tokens or 0,
            cache_write_tokens=legacy.total_cache_write_tokens or 0,
            total_tokens=legacy.total_tokens or 0,
        )
    return get_otel_session_token_totals(db, session_id)


def _pressure_pricing_profile(db: DBSession, session_id: str) -> str:
    legacy = db.get(SessionModel, session_id)
    if legacy is not None and legacy.source_kind != "otel_raw":
        return "fallback"
    return detect_otel_session_source(db, session_id).pricing_profile


def get_pressure_summary(db: DBSession, *, include_redundant: bool = True) -> PressureSummary:
    sampled_at = datetime.now(timezone.utc).isoformat()
    latest_session_id = _latest_pressure_session_id(db)

    if latest_session_id is None:
        return PressureSummary(sampled_at=sampled_at)

    try:
        cumulative_tokens = _pressure_session_totals(db, latest_session_id)
    except NotFoundError:
        return PressureSummary(
            latest_session_id=latest_session_id,
            status_level="offline",
            status_label="离线",
            sampled_at=sampled_at,
        )

    now_ns = int(time.time() * _NS_PER_SECOND)
    current_tokens = _summarize_current_window_tokens(
        db,
        latest_session_id,
        window_seconds=_CURRENT_TOKEN_WINDOW_SECONDS,
        now_ns=now_ns,
    )
    current_costs = component_cost_amounts(
        input_tokens=current_tokens.input_tokens,
        output_tokens=current_tokens.output_tokens,
        cache_read_tokens=current_tokens.cache_read_tokens,
        cache_write_tokens=current_tokens.cache_write_tokens,
        pricing_profile=_pressure_pricing_profile(db, latest_session_id),
    )
    confirmed_redundant_top3 = []
    if include_redundant:
        try:
            confirmed_redundant_top3 = get_confirmed_redundant_top_spans(
                db,
                latest_session_id,
                limit=3,
                window_seconds=_CURRENT_TOKEN_WINDOW_SECONDS,
                now_ns=now_ns,
            )
        except Exception:
            logger.warning(
                "failed to compute confirmed redundant spans for session=%s",
                latest_session_id,
                exc_info=True,
            )
    pressure_pct = min(
        100,
        int(current_tokens.total_tokens * 100 / _CURRENT_TOKEN_HOT_THRESHOLD),
    )
    status_level, status_label = _pressure_status(pressure_pct)

    # Read live session resource metrics for the floating-window cards.
    sys_res = _sample_session_resources(db, latest_session_id)

    return PressureSummary(
        pressure_pct=pressure_pct,
        status_level=status_level,
        status_label=status_label,
        latest_session_id=latest_session_id,
        total_input_tokens=cumulative_tokens.input_tokens,
        total_output_tokens=cumulative_tokens.output_tokens,
        total_cache_read_tokens=cumulative_tokens.cache_read_tokens,
        total_cache_write_tokens=cumulative_tokens.cache_write_tokens,
        current_window_seconds=_CURRENT_TOKEN_WINDOW_SECONDS,
        current_token_state=_current_token_state(
            db,
            latest_session_id,
            current_tokens,
            window_seconds=_CURRENT_TOKEN_WINDOW_SECONDS,
            now_ns=now_ns,
        ),
        current_total_tokens=current_tokens.total_tokens,
        current_input_tokens=current_tokens.input_tokens,
        current_output_tokens=current_tokens.output_tokens,
        current_cache_read_tokens=current_tokens.cache_read_tokens,
        current_cache_write_tokens=current_tokens.cache_write_tokens,
        current_total_cost_cny=sum(current_costs.values()),
        current_input_cost_cny=current_costs["input"],
        current_output_cost_cny=current_costs["output"],
        current_cache_read_cost_cny=current_costs["cache_read"],
        current_cache_write_cost_cny=current_costs["cache_write"],
        confirmed_redundant_top3=confirmed_redundant_top3,
        token_input_per_min=_window_token_rate(
            current_tokens.input_tokens,
            _CURRENT_TOKEN_WINDOW_SECONDS,
        ),
        token_output_per_min=_window_token_rate(
            current_tokens.output_tokens,
            _CURRENT_TOKEN_WINDOW_SECONDS,
        ),
        cpu_percent=sys_res["cpu_percent"],
        disk_rw_mbps=sys_res["disk_rw_mbps"],
        memory_percent=sys_res["memory_percent"],
        sampled_at=sampled_at,
    )


def _consumer_from_tree_node(
    *,
    session_id: str,
    node: TreeNode,
    rate_minutes: float | None = None,
) -> SessionTopConsumer:
    severity_level, severity_label = _severity_for_tokens(node.total_tokens)
    cpu_label = _build_cpu_label(node.resource_usage)
    memory_label = _build_memory_label(node.resource_usage)
    return SessionTopConsumer(
        id=node.id,
        label=node.label or node.id,
        consumption_label=f"{_format_token_compact(node.total_tokens)} tokens",
        severity_level=severity_level,  # type: ignore[arg-type]
        severity_label=severity_label,  # type: ignore[arg-type]
        detail_path=f"/sessions/{session_id}",
        can_request_stop=node.type in {"api_call", "action", "segment"},
        total_tokens=node.total_tokens,
        token_rate_label=_format_token_rate_label(node.total_tokens, rate_minutes),
        cpu_label=cpu_label,
        memory_label=memory_label,
    )


def _has_display_resource_usage(resource_usage: dict | None) -> bool:
    if not isinstance(resource_usage, dict):
        return False

    cpu = resource_usage.get("cpu")
    if isinstance(cpu, dict) and cpu.get("system_percent") is not None:
        return True

    memory = resource_usage.get("memory")
    if isinstance(memory, dict) and (
        memory.get("rss_peak_bytes") is not None
        or memory.get("rss_avg_bytes") is not None
    ):
        return True

    disk = resource_usage.get("disk")
    if isinstance(disk, dict) and (
        disk.get("read_bytes") is not None
        or disk.get("write_bytes") is not None
    ):
        return True

    network = resource_usage.get("network")
    if isinstance(network, dict) and (
        network.get("rx_packets") is not None
        or network.get("tx_packets") is not None
    ):
        return True

    return False


def _build_cpu_label(resource_usage: dict | None) -> str:
    """Extract CPU label from stored ResourceVector JSON."""
    if not resource_usage:
        return "--"
    cpu = resource_usage.get("cpu") if isinstance(resource_usage, dict) else {}
    if not isinstance(cpu, dict):
        return "--"
    pct = cpu.get("system_percent")
    if pct is None:
        return "--"
    return f"{pct:.1f}%"


def _build_memory_label(resource_usage: dict | None) -> str:
    """Extract memory label from stored ResourceVector JSON."""
    if not resource_usage:
        return "--"
    mem = resource_usage.get("memory") if isinstance(resource_usage, dict) else {}
    if not isinstance(mem, dict):
        return "--"
    rss = mem.get("rss_peak_bytes") or mem.get("rss_avg_bytes")
    if rss is None:
        return "--"
    if rss >= 1024 * 1024 * 1024:
        return f"{rss / (1024 ** 3):.1f}GB"
    return f"{rss / (1024 ** 2):.0f}MB"


def get_session_top_consumers(
    db: DBSession,
    session_id: str,
    *,
    limit: int = 6,
) -> list[SessionTopConsumer]:
    tree = build_session_tree(db, session_id)
    try:
        detail = get_session_detail(db, session_id)
        rate_minutes = _duration_minutes(detail.started_at, detail.ended_at)
    except NotFoundError:
        rate_minutes = None
    candidates: list[TreeNode] = []

    def visit(node: TreeNode) -> None:
        if node.id != session_id and (
            node.total_tokens > 0 or _has_display_resource_usage(node.resource_usage)
        ):
            candidates.append(node)
        for child in node.children:
            visit(child)

    visit(tree)
    candidates.sort(key=lambda n: (n.total_tokens, n.id), reverse=True)
    return [
        _consumer_from_tree_node(
            session_id=session_id,
            node=node,
            rate_minutes=rate_minutes,
        )
        for node in candidates[:limit]
    ]


# ── Live snapshot (floating client BackendLiveDataSource feed) ────────────────

_PROFILE_PRICING_LABELS = {
    "deepseek_v4_flash": ("deepseek-v4-flash", DEEPSEEK_FLASH_PRICING_VERSION),
    "deepseek_v4_pro": ("deepseek-v4-pro", DEEPSEEK_PRO_PRICING_VERSION),
}


def _session_resource_sample_rows(db: DBSession, session_id: str):
    return (
        db.query(ResourceSampleRecord)
        .filter(ResourceSampleRecord.session_id == session_id)
        .order_by(ResourceSampleRecord.ts.desc())
        .limit(_RESOURCE_SAMPLE_LOOKBACK_ROWS)
        .all()
    )


def _snapshot_token_costs(totals, *, pricing_profile: str) -> SessionTokenCosts:
    input_tokens = int(totals.total_input_tokens or 0)
    output_tokens = int(totals.total_output_tokens or 0)
    cache_read_tokens = int(totals.total_cache_read_tokens or 0)
    cache_write_tokens = int(totals.total_cache_write_tokens or 0)
    components = component_cost_amounts(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        pricing_profile=pricing_profile,
    )
    return SessionTokenCosts(
        total=TokenComponentCost(
            tokens=int(totals.total_tokens or 0),
            cost_cny=sum(components.values()),
        ),
        input=TokenComponentCost(tokens=input_tokens, cost_cny=components["input"]),
        output=TokenComponentCost(tokens=output_tokens, cost_cny=components["output"]),
        cache_read=TokenComponentCost(
            tokens=cache_read_tokens, cost_cny=components["cache_read"],
        ),
        cache_write=TokenComponentCost(
            tokens=cache_write_tokens, cost_cny=components["cache_write"],
        ),
    )


def _snapshot_session(
    db: DBSession,
    *,
    session_id: str,
    display_title: str,
    source_kind: str,
    started_at: datetime | None,
    totals,
    pricing_profile: str,
    memory_total_bytes: int | None,
    observed_at: str,
) -> LiveSnapshotSession:
    resources = _summarize_resource_sample_rows_bytes(
        _session_resource_sample_rows(db, session_id)
    )
    if started_at is not None and started_at.tzinfo is None:
        # Legacy rows store naive UTC stamps; the v2 client schema requires RFC3339.
        started_at = started_at.replace(tzinfo=timezone.utc)
    return LiveSnapshotSession(
        session_id=session_id,
        display_title=display_title,
        source_kind=source_kind,
        started_at=started_at.isoformat() if started_at else None,
        system_resources=ResourceSnapshot(
            cpu_percent=resources["cpu_percent"],
            memory_used_bytes=resources["memory_used_bytes"],
            memory_total_bytes=memory_total_bytes,
            disk_read_bytes_per_second=resources["disk_read_bytes_per_second"],
            disk_write_bytes_per_second=resources["disk_write_bytes_per_second"],
            observed_at=observed_at,
        ),
        token_usage=_snapshot_token_costs(totals, pricing_profile=pricing_profile),
    )


# A box turn ends with a terminal event, so the whole session flips to
# "completed" the moment the model stops talking - even while a tool it just
# launched keeps burning tokens. Keep such a session on the live panel for a
# short grace period after it goes quiet.
LIVE_SESSION_GRACE_SECONDS = 120

# An action denied by the tool gate never reports a result, so it sits at
# "running" forever. Without an age limit those dead rows would keep their
# session on the panel for good.
LIVE_ACTION_STALE_SECONDS = 1800


def get_live_snapshot(db: DBSession) -> LiveSnapshot:
    """Aggregate running sessions with bytes-level resources and priced tokens.

    Feeds the Electron main-process BackendLiveDataSource (plan-16 T2.1).
    Missing readings stay None so the client can degrade honestly.
    """
    observed_at = datetime.now(timezone.utc).isoformat()

    memory_total_bytes: int | None = None
    memory_used_bytes: int | None = None
    global_cpu_percent: float | None = None
    if psutil is not None:
        try:
            global_cpu_percent = round(float(psutil.cpu_percent()), 1)
            vm = psutil.virtual_memory()
            memory_used_bytes = int(vm.used)
            memory_total_bytes = int(vm.total)
        except Exception:
            logger.debug("global resource sample failed", exc_info=True)

    sessions: list[LiveSnapshotSession] = []
    profiles: set[str] = set()

    effective = resolve_effective_monitoring_settings(db)
    # Sessions holding a tool that never reported back are still live no matter
    # what their status column says: a box run_task can run for 20+ minutes
    # inside a session already marked "completed".
    now_naive = datetime.now(timezone.utc).replace(tzinfo=None)
    unfinished_session_ids = {
        row[0]
        for row in db.query(AgentAction.session_id)
        .filter(
            AgentAction.status == "running",
            AgentAction.started_at
            >= now_naive - timedelta(seconds=LIVE_ACTION_STALE_SECONDS),
        )
        .distinct()
        .all()
        if row[0]
    }
    quiet_since = now_naive - timedelta(seconds=LIVE_SESSION_GRACE_SECONDS)
    legacy_rows = (
        db.query(SessionModel)
        .filter(
            SessionModel.deleted_at.is_(None),
            SessionModel.source_kind != "otel_raw",
            or_(
                SessionModel.status == "running",
                SessionModel.id.in_(unfinished_session_ids),
                SessionModel.ended_at >= quiet_since,
            ),
        )
        .all()
    )
    for s in legacy_rows:
        display_path = format_display_path(
            s.source_path, redact_sensitive=effective.redact_sensitive,
        )
        source_label = _build_source_label(display_path)
        display_title = _build_display_title(
            _get_first_turn_prompt_summary(db, s.id), source_label, s.id,
        )
        profiles.add("fallback")
        sessions.append(
            _snapshot_session(
                db,
                session_id=s.id,
                display_title=display_title,
                source_kind=s.source_kind or "jsonl_legacy",
                started_at=s.started_at,
                totals=s,
                pricing_profile="fallback",
                memory_total_bytes=memory_total_bytes,
                observed_at=observed_at,
            )
        )

    for otel in list_otel_sessions(db, limit=10_000, offset=0):
        if not _otel_session_is_running(otel.max_end_ns):
            continue
        started_at = None
        if otel.min_start_ns is not None:
            started_at = datetime.fromtimestamp(otel.min_start_ns / 1e9, tz=timezone.utc)
        display_title = _build_display_title(
            _get_first_otel_user_prompt(db, otel.session_id),
            otel.source_label,
            otel.session_id,
        )
        profiles.add(otel.pricing_profile)
        sessions.append(
            _snapshot_session(
                db,
                session_id=otel.session_id,
                display_title=display_title,
                source_kind=otel.source_kind,
                started_at=started_at,
                totals=otel,
                pricing_profile=otel.pricing_profile,
                memory_total_bytes=memory_total_bytes,
                observed_at=observed_at,
            )
        )

    if not profiles:
        model_profile, pricing_version = _PROFILE_PRICING_LABELS["deepseek_v4_flash"]
    elif len(profiles) == 1:
        model_profile, pricing_version = _PROFILE_PRICING_LABELS.get(
            next(iter(profiles)), ("fallback", PRICING_VERSION),
        )
    else:
        model_profile, pricing_version = "mixed", PRICING_VERSION

    disk_read_bps: float | None = None
    disk_write_bps: float | None = None
    session_ids = [item.session_id for item in sessions]
    if session_ids:
        rows = (
            db.query(ResourceSampleRecord)
            .filter(ResourceSampleRecord.session_id.in_(session_ids))
            .order_by(ResourceSampleRecord.ts.desc())
            .limit(_RESOURCE_SAMPLE_LOOKBACK_ROWS)
            .all()
        )
        disk = _summarize_resource_sample_rows_bytes(rows)
        disk_read_bps = disk["disk_read_bytes_per_second"]
        disk_write_bps = disk["disk_write_bytes_per_second"]

    cumulative_cleanup: CumulativeCleanup | None
    try:
        total_reduced, cleanup_count, cleanup_count_with_tokens = (
            db.query(
                func.coalesce(func.sum(CausalChainOutcome.estimated_reduced_tokens), 0),
                func.count(CausalChainOutcome.id),
                func.count(CausalChainOutcome.estimated_reduced_tokens),
            )
            .filter(
                CausalChainOutcome.outcome == "killed",
                (
                    CausalChainOutcome.is_false_positive.is_(False)
                    | CausalChainOutcome.is_false_positive.is_(None)
                ),
            )
            .one()
        )
        if cleanup_count != cleanup_count_with_tokens:
            cumulative_cleanup = None
        else:
            cumulative_cleanup = CumulativeCleanup(
                confirmed_reduced_tokens=max(0, int(total_reduced or 0)),
                confirmed_cleanup_count=max(0, int(cleanup_count or 0)),
                estimated_saved_cny=None,
            )
    except Exception:
        logger.debug("cumulative cleanup aggregation unavailable", exc_info=True)
        cumulative_cleanup = None

    return LiveSnapshot(
        observed_at=observed_at,
        pricing=LiveSnapshotPricing(
            model_profile=model_profile,
            pricing_version=pricing_version,
            source_url=PRICING_SOURCE_URL,
        ),
        global_resources=ResourceSnapshot(
            cpu_percent=global_cpu_percent,
            memory_used_bytes=memory_used_bytes,
            memory_total_bytes=memory_total_bytes,
            disk_read_bytes_per_second=disk_read_bps,
            disk_write_bytes_per_second=disk_write_bps,
            observed_at=observed_at,
        ),
        sessions=sessions,
        cumulative_cleanup=cumulative_cleanup,
    )


def estimate_cost_amount_via_session(session: SessionModel) -> float:
    """Compute estimated cost from a session ORM row's token fields."""
    return estimate_cost_amount(
        input_tokens=session.total_input_tokens,
        output_tokens=session.total_output_tokens,
        cache_read_tokens=session.total_cache_read_tokens,
        cache_write_tokens=session.total_cache_write_tokens,
    )


def _build_finding_count_index(rows, findings: list[FindingSummary]) -> dict[str, int]:
    counts: dict[str, set[str]] = defaultdict(set)

    segments_by_id = {segment.id: segment for segment in rows.segments}
    actions_by_id = {action.id: action for action in rows.actions}

    for finding in findings:
        related_node_ids: set[str] = {rows.session.id}

        if finding.segment_id and finding.segment_id in segments_by_id:
            segment = segments_by_id[finding.segment_id]
            related_node_ids.update({
                segment.id,
                segment.run_id,
                segment.turn_id,
            })

        for event_id in finding.evidence_event_ids or []:
            action = actions_by_id.get(event_id)
            if action is None:
                continue
            related_node_ids.add(action.id)
            if action.api_call_id:
                related_node_ids.add(action.api_call_id)
            if action.segment_id:
                related_node_ids.add(action.segment_id)
            if action.run_id:
                related_node_ids.add(action.run_id)
            if action.turn_id:
                related_node_ids.add(action.turn_id)

        for node_id in related_node_ids:
            counts[node_id].add(finding.id)

    return {node_id: len(finding_ids) for node_id, finding_ids in counts.items()}


def _apply_finding_counts(node: TreeNode, count_index: dict[str, int]) -> None:
    node.finding_count = count_index.get(node.id, 0)
    for child in node.children:
        _apply_finding_counts(child, count_index)
