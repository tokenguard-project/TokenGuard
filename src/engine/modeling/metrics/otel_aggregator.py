"""OTel Aggregator — query otel_spans to produce session summaries, token totals,
and execution trees without relying on the legacy entity tables.

All functions read from otel_spans (and otel_metrics for cross-validation).
No writes to sessions/turns/agent_runs/etc.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import func, select, union
from sqlalchemy.orm import Session as DBSession

from src.engine.modeling.metrics.otel_resource_binding import bind_otel_span_resources
from src.engine.platform.schemas.metrics import TokenTotals
from src.engine.platform.schemas.session import TreeNode
from src.engine.platform.storage.models import OtelLog, OtelMetric, OtelSpan

# ── Token field mapping (Claude Code vs OpenClaw) ──

_CC_TOKEN_KEYS = {
    "input": ("input_tokens", "gen_ai.usage.input_tokens"),
    "output": ("output_tokens", "gen_ai.usage.output_tokens"),
    "cache_read": ("cache_read_tokens", "gen_ai.usage.cache_read_tokens"),
    "cache_write": (
        "cache_creation_tokens",
        "cache_write_tokens",
        "gen_ai.usage.cache_creation_tokens",
        "gen_ai.usage.cache_write_tokens",
    ),
}

_OC_TOKEN_KEYS = {
    "input": ("openclaw.tokens.input",),
    "output": ("openclaw.tokens.output",),
    "cache_read": ("openclaw.tokens.cache_read",),
    "cache_write": ("openclaw.tokens.cache_write",),
}


@dataclass
class OtelSourceInfo:
    source_kind: str
    source_label: str
    pricing_profile: str


UNKNOWN_OTEL_SOURCE = OtelSourceInfo(
    source_kind="otel",
    source_label="OTel",
    pricing_profile="fallback",
)


_CLAUDE_CODE_EVENT_PREFIX = "claude_code."


def _normalize_event_name(name: Any) -> str | None:
    if not isinstance(name, str):
        return None
    normalized = name.strip()
    if not normalized:
        return None
    if normalized.startswith(_CLAUDE_CODE_EVENT_PREFIX):
        stripped = normalized[len(_CLAUDE_CODE_EVENT_PREFIX):]
        if stripped:
            return stripped
    return normalized


def _has_openclaw_signal(
    attrs: dict[str, Any] | None, resource: dict[str, Any] | None = None
) -> bool:
    """Detect OpenClaw source by specific token keys or service.name resource attr.

    Does NOT scan user-content attributes (e.g. user_prompt) to avoid false
    positives when the user happens to mention "openclaw" in a message.
    """
    attrs = attrs or {}
    resource = resource or {}
    if any(key in attrs for key in _OC_TOKEN_KEYS["input"]):
        return True
    service_name = str(resource.get("service.name", "")).lower()
    return "openclaw" in service_name


def _has_claude_code_signal(
    attrs: dict[str, Any] | None, resource: dict[str, Any] | None = None
) -> bool:
    """Detect Claude Code source by specific token keys or service.name resource attr.

    Does NOT scan user-content attributes (e.g. user_prompt) to avoid false
    positives when span attributes happen to contain "claude_code" as a substring.
    """
    attrs = attrs or {}
    resource = resource or {}
    if any(key in attrs for keys in _CC_TOKEN_KEYS.values() for key in keys):
        return True
    event_name = attrs.get("event.name")
    if isinstance(event_name, str) and event_name.startswith(_CLAUDE_CODE_EVENT_PREFIX):
        return True
    service_name = str(resource.get("service.name", "")).lower()
    return "claude_code" in service_name or "claude-code" in service_name


def _detect_deepseek_pricing_profile(
    attrs: dict[str, Any] | None, resource: dict[str, Any] | None = None
) -> str:
    attrs = attrs or {}
    resource = resource or {}
    model_values = [
        attrs.get("gen_ai.request.model"),
        attrs.get("gen_ai.response.model"),
        attrs.get("model"),
        attrs.get("llm.model"),
        resource.get("gen_ai.request.model"),
        resource.get("model"),
    ]
    combined = " ".join(str(v).lower() for v in model_values if v is not None)
    if "v4-pro" in combined or "deepseek-v4-pro" in combined:
        return "deepseek_v4_pro"
    # Compatibility aliases currently map to deepseek-v4-flash per official docs.
    if (
        "v4-flash" in combined
        or "deepseek-v4-flash" in combined
        or "deepseek-chat" in combined
        or "deepseek-reasoner" in combined
    ):
        return "deepseek_v4_flash"
    # Claude Code through DeepSeek is flash unless the model explicitly says pro.
    return "deepseek_v4_flash"


def detect_otel_source_from_attrs(
    attrs: dict[str, Any] | None, resource: dict[str, Any] | None = None
) -> OtelSourceInfo:
    """Classify whether an OTel session was produced by OpenClaw or Claude Code."""
    if _has_openclaw_signal(attrs, resource):
        return OtelSourceInfo(
            source_kind="otel_openclaw",
            source_label="OpenClaw OTel",
            pricing_profile="openclaw_fallback",
        )
    if _has_claude_code_signal(attrs, resource):
        pricing_profile = _detect_deepseek_pricing_profile(attrs, resource)
        return OtelSourceInfo(
            source_kind="otel_claude_code",
            source_label="Claude Code OTel",
            pricing_profile=pricing_profile,
        )
    return UNKNOWN_OTEL_SOURCE


def _merge_claude_code_source(
    current: OtelSourceInfo, candidate: OtelSourceInfo
) -> OtelSourceInfo:
    if current.source_kind != "otel_claude_code":
        return candidate
    if candidate.pricing_profile == "deepseek_v4_pro":
        return candidate
    return current


def detect_otel_session_source(db: DBSession, session_id: str) -> OtelSourceInfo:
    span_rows = (
        db.query(OtelSpan.attributes_json, OtelSpan.resource_attributes_json)
        .filter(OtelSpan.session_id == session_id)
        .order_by(OtelSpan.start_time_unix_nano)
        .all()
    )
    best = UNKNOWN_OTEL_SOURCE
    for attrs_json, resource_json in span_rows:
        source = detect_otel_source_from_attrs(attrs_json, resource_json)
        if source.source_kind == "otel_openclaw":
            return source
        if source.source_kind == "otel_claude_code":
            best = _merge_claude_code_source(best, source)

    log_rows = (
        db.query(OtelLog.attributes_json, OtelLog.resource_attributes_json)
        .filter(OtelLog.session_id == session_id)
        .order_by(OtelLog.time_unix_nano)
        .all()
    )
    for attrs_json, resource_json in log_rows:
        source = detect_otel_source_from_attrs(attrs_json, resource_json)
        if source.source_kind == "otel_openclaw":
            return source
        if source.source_kind == "otel_claude_code":
            best = _merge_claude_code_source(best, source)

    metric_rows = (
        db.query(
            OtelMetric.metric_name,
            OtelMetric.attributes_json,
            OtelMetric.resource_attributes_json,
        )
        .filter(OtelMetric.session_id == session_id)
        .order_by(OtelMetric.time_unix_nano)
        .all()
    )
    for metric_name, attrs_json, resource_json in metric_rows:
        source = detect_otel_source_from_attrs(attrs_json, resource_json)
        if source.source_kind == "otel_openclaw":
            return source
        if source.source_kind == "otel_claude_code":
            best = _merge_claude_code_source(best, source)
            continue
        name_lower = (metric_name or "").lower()
        if name_lower.startswith("openclaw."):
            return OtelSourceInfo(
                source_kind="otel_openclaw",
                source_label="OpenClaw OTel",
                pricing_profile="openclaw_fallback",
            )
        if name_lower.startswith("claude_code."):
            best = _merge_claude_code_source(
                best,
                OtelSourceInfo(
                    source_kind="otel_claude_code",
                    source_label="Claude Code OTel",
                    pricing_profile=_detect_deepseek_pricing_profile(
                        attrs_json, resource_json
                    ),
                ),
            )
    return best


def _get_attr_int(attrs: dict | None, keys: tuple[str, ...]) -> int:
    if attrs is None:
        return 0
    for key in keys:
        val = attrs.get(key)
        if isinstance(val, (int, float)):
            return int(val)
    return 0


def extract_span_tokens(attributes: dict[str, Any] | None) -> TokenTotals:
    """Extract token usage from a span/log attributes dict.

    Handles both Claude Code and OpenClaw naming conventions.
    OpenClaw format takes priority (checked first).
    """
    if not attributes:
        return TokenTotals()

    # Detect format: OpenClaw has openclaw.tokens.input
    if "openclaw.tokens.input" in attributes:
        keys = _OC_TOKEN_KEYS
    else:
        keys = _CC_TOKEN_KEYS

    input_tokens = _get_attr_int(attributes, keys["input"])
    output_tokens = _get_attr_int(attributes, keys["output"])
    cache_read = _get_attr_int(attributes, keys["cache_read"])
    cache_write = _get_attr_int(attributes, keys["cache_write"])

    return TokenTotals(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        total_tokens=input_tokens + output_tokens + cache_read + cache_write,
    )


def _add_totals(target: TokenTotals, delta: TokenTotals) -> None:
    target.input_tokens += delta.input_tokens
    target.output_tokens += delta.output_tokens
    target.cache_read_tokens += delta.cache_read_tokens
    target.cache_write_tokens += delta.cache_write_tokens
    target.total_tokens += delta.total_tokens


def _max_totals(*candidates: TokenTotals) -> TokenTotals:
    """Merge independent token signals without double-counting mirrored exports."""
    result = TokenTotals(
        input_tokens=max((c.input_tokens for c in candidates), default=0),
        output_tokens=max((c.output_tokens for c in candidates), default=0),
        cache_read_tokens=max((c.cache_read_tokens for c in candidates), default=0),
        cache_write_tokens=max((c.cache_write_tokens for c in candidates), default=0),
    )
    result.total_tokens = (
        result.input_tokens
        + result.output_tokens
        + result.cache_read_tokens
        + result.cache_write_tokens
    )
    return result


def extract_metric_tokens(
    metric_name: str, attributes: dict[str, Any] | None, value: dict | None
) -> TokenTotals:
    """Extract token usage from OTel metric points."""
    if not attributes or not value:
        return TokenTotals()

    raw_value = value.get("value")
    if not isinstance(raw_value, (int, float)):
        return TokenTotals()
    token_value = int(raw_value)

    if metric_name == "claude_code.token.usage":
        token_type = attributes.get("type")
        if token_type == "input":
            return TokenTotals(input_tokens=token_value, total_tokens=token_value)
        if token_type == "output":
            return TokenTotals(output_tokens=token_value, total_tokens=token_value)
        if token_type == "cacheRead":
            return TokenTotals(cache_read_tokens=token_value, total_tokens=token_value)
        if token_type in {"cacheCreation", "cacheWrite", "cache_creation"}:
            return TokenTotals(cache_write_tokens=token_value, total_tokens=token_value)

    if metric_name == "openclaw.tokens":
        token_type = attributes.get("type")
        if token_type == "input":
            return TokenTotals(input_tokens=token_value, total_tokens=token_value)
        if token_type == "output":
            return TokenTotals(output_tokens=token_value, total_tokens=token_value)
        if token_type in {"cache_read", "cacheRead"}:
            return TokenTotals(cache_read_tokens=token_value, total_tokens=token_value)
        if token_type in {"cache_write", "cacheWrite", "cacheCreation"}:
            return TokenTotals(cache_write_tokens=token_value, total_tokens=token_value)

    return TokenTotals()


# ── Session discovery ──


def get_otel_session_token_totals(db: DBSession, session_id: str) -> TokenTotals:
    """Return session token totals from spans, logs, and metrics.

    Claude Code mirrors token usage across trace spans, api_request log events,
    and claude_code.token.usage metrics. Some deployments may only populate
    cache creation/write in logs or metrics, so using spans alone undercounts.
    We take the maximum per token component across signals to avoid double
    counting mirrored exports while still accepting whichever signal has the
    most complete component.
    """
    span_totals = TokenTotals()
    for (attrs_json,) in (
        db.query(OtelSpan.attributes_json)
        .filter(
            OtelSpan.session_id == session_id,
            OtelSpan.attributes_json.isnot(None),
        )
        .all()
    ):
        _add_totals(span_totals, extract_span_tokens(attrs_json))

    log_totals = TokenTotals()
    for (attrs_json,) in (
        db.query(OtelLog.attributes_json)
        .filter(
            OtelLog.session_id == session_id,
            OtelLog.attributes_json.isnot(None),
        )
        .all()
    ):
        attrs = attrs_json or {}
        if _normalize_event_name(attrs.get("event.name")) == "api_request":
            _add_totals(log_totals, extract_span_tokens(attrs))

    metric_totals = TokenTotals()
    for metric_name, attrs_json, value_json in (
        db.query(
            OtelMetric.metric_name,
            OtelMetric.attributes_json,
            OtelMetric.value_json,
        )
        .filter(
            OtelMetric.session_id == session_id,
            OtelMetric.metric_name.in_([
                "claude_code.token.usage",
                "openclaw.tokens",
            ]),
        )
        .all()
    ):
        _add_totals(metric_totals, extract_metric_tokens(metric_name, attrs_json, value_json))

    return _max_totals(span_totals, log_totals, metric_totals)


@dataclass
class OtelSessionRef:
    session_id: str
    trace_count: int = 0
    span_count: int = 0
    min_start_ns: int | None = None
    max_end_ns: int | None = None
    source_kind: str = "otel"
    source_label: str = "OTel"
    pricing_profile: str = "fallback"
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cache_read_tokens: int = 0
    total_cache_write_tokens: int = 0
    total_tokens: int = 0


def list_otel_sessions(
    db: DBSession,
    *,
    limit: int = 50,
    offset: int = 0,
) -> list[OtelSessionRef]:
    """Discover distinct session_ids across otel_spans, otel_logs, and otel_metrics.

    Token totals are aggregated from spans, logs, and metrics via
    get_otel_session_token_totals, which takes the max per component across
    signals. Standard GA Claude Code exports logs and metrics without beta
    traces, so session discovery must include all three OTel tables.
    """
    session_union = union(
        select(OtelSpan.session_id.label("session_id")).where(
            OtelSpan.session_id.isnot(None),
            OtelSpan.session_id != "",
        ),
        select(OtelLog.session_id.label("session_id")).where(
            OtelLog.session_id.isnot(None),
            OtelLog.session_id != "",
        ),
        select(OtelMetric.session_id.label("session_id")).where(
            OtelMetric.session_id.isnot(None),
            OtelMetric.session_id != "",
        ),
    ).subquery()

    session_ids = [
        row[0]
        for row in db.execute(
            select(session_union.c.session_id)
            .order_by(session_union.c.session_id)
            .offset(offset)
            .limit(limit)
        ).all()
    ]

    results: list[OtelSessionRef] = []
    for sid in session_ids:
        span_agg = db.query(
            func.count(OtelSpan.id),
            func.min(OtelSpan.start_time_unix_nano),
            func.max(OtelSpan.end_time_unix_nano),
            func.count(func.distinct(OtelSpan.trace_id)),
        ).filter(OtelSpan.session_id == sid).one()
        span_count, span_min_start, span_max_end, trace_count = span_agg

        log_agg = db.query(
            func.min(func.nullif(OtelLog.time_unix_nano, 0)),
            func.min(func.nullif(OtelLog.observed_time_unix_nano, 0)),
            func.max(func.nullif(OtelLog.time_unix_nano, 0)),
            func.max(func.nullif(OtelLog.observed_time_unix_nano, 0)),
        ).filter(OtelLog.session_id == sid).one()
        log_min_time, log_min_obs, log_max_time, log_max_obs = log_agg

        metric_agg = db.query(
            func.min(func.nullif(OtelMetric.start_time_unix_nano, 0)),
            func.min(func.nullif(OtelMetric.time_unix_nano, 0)),
            func.max(func.nullif(OtelMetric.start_time_unix_nano, 0)),
            func.max(func.nullif(OtelMetric.time_unix_nano, 0)),
        ).filter(OtelMetric.session_id == sid).one()
        metric_min_start, metric_min_time, metric_max_start, metric_max_time = metric_agg

        start_candidates = [
            ts
            for ts in (
                span_min_start,
                log_min_time,
                log_min_obs,
                metric_min_start,
                metric_min_time,
            )
            if ts is not None and ts > 0
        ]
        end_candidates = [
            ts
            for ts in (
                span_max_end,
                log_max_obs,
                log_max_time,
                metric_max_time,
                metric_max_start,
            )
            if ts is not None and ts > 0
        ]
        min_start = min(start_candidates) if start_candidates else span_min_start
        max_end = max(end_candidates) if end_candidates else span_max_end

        totals = get_otel_session_token_totals(db, sid)
        source = detect_otel_session_source(db, sid)

        results.append(OtelSessionRef(
            session_id=sid,
            trace_count=trace_count or 0,
            span_count=span_count or 0,
            min_start_ns=min_start,
            max_end_ns=max_end,
            source_kind=source.source_kind,
            source_label=source.source_label,
            pricing_profile=source.pricing_profile,
            total_input_tokens=totals.input_tokens,
            total_output_tokens=totals.output_tokens,
            total_cache_read_tokens=totals.cache_read_tokens,
            total_cache_write_tokens=totals.cache_write_tokens,
            total_tokens=totals.total_tokens,
        ))

    return results


# ── Session tree building ──


def _span_row_to_node(db: DBSession, span: OtelSpan) -> TreeNode:
    """Convert an OtelSpan row into a TreeNode for the tree API."""
    label = span.span_name
    attrs = span.attributes_json or {}

    # Use classifier-like logic to determine node type
    if "gen_ai.system" in attrs or "gen_ai.request.model" in attrs:
        node_type = "api_call"
        model = attrs.get("gen_ai.request.model") or attrs.get("model") or ""
        label = f"LLM: {model}"
    elif ".tool" in span.span_name:
        node_type = "action"
    elif ".exec" in span.span_name:
        node_type = "action"
    elif ".interaction" in span.span_name or ".run" in span.span_name:
        label = f"Session: {span.span_name}"
        node_type = "turn"
    else:
        node_type = "segment"

    tokens = extract_span_tokens(attrs)
    resource_usage = None
    if span.start_time_unix_nano and span.end_time_unix_nano:
        resource_vector, _process_binding = bind_otel_span_resources(db, span)
        resource_usage = resource_vector.model_dump()

    return TreeNode(
        id=span.span_id,
        type=node_type,  # type: ignore
        label=label,
        total_tokens=tokens.total_tokens,
        input_tokens=tokens.input_tokens,
        output_tokens=tokens.output_tokens,
        cache_read_tokens=tokens.cache_read_tokens,
        cache_write_tokens=tokens.cache_write_tokens,
        segment_type=span.span_name,
        resource_usage=resource_usage,
    )


def _roll_up_tree_tokens(node: TreeNode) -> TokenTotals:
    """Roll child token totals up to every ancestor in the OTel span tree."""
    totals = TokenTotals(
        input_tokens=node.input_tokens,
        output_tokens=node.output_tokens,
        cache_read_tokens=node.cache_read_tokens,
        cache_write_tokens=node.cache_write_tokens,
        total_tokens=node.total_tokens,
    )
    for child in node.children:
        child_totals = _roll_up_tree_tokens(child)
        totals.input_tokens += child_totals.input_tokens
        totals.output_tokens += child_totals.output_tokens
        totals.cache_read_tokens += child_totals.cache_read_tokens
        totals.cache_write_tokens += child_totals.cache_write_tokens
        totals.total_tokens += child_totals.total_tokens

    node.input_tokens = totals.input_tokens
    node.output_tokens = totals.output_tokens
    node.cache_read_tokens = totals.cache_read_tokens
    node.cache_write_tokens = totals.cache_write_tokens
    node.total_tokens = totals.total_tokens
    return totals


def build_otel_session_tree(db: DBSession, session_id: str) -> TreeNode | None:
    """Build an execution tree from otel_spans for a given session_id.

    Groups spans by trace_id, then builds parent-child relationships within
    each trace using parent_span_id. Returns a synthetic root node whose children
    are the trace-root spans.
    """
    spans = (
        db.query(OtelSpan)
        .filter(OtelSpan.session_id == session_id)
        .order_by(OtelSpan.trace_id, OtelSpan.start_time_unix_nano)
        .all()
    )

    if not spans:
        return None

    # Group by trace_id
    traces: dict[str, list[OtelSpan]] = {}
    for s in spans:
        traces.setdefault(s.trace_id, []).append(s)

    # Build trees within each trace
    trace_roots: list[TreeNode] = []
    session_total = TokenTotals()

    for trace_id, trace_spans in traces.items():
        nodes: dict[str, TreeNode] = {}
        for s in trace_spans:
            node = _span_row_to_node(db, s)
            nodes[s.span_id] = node

        # Link parents. Some real Claude Code exports contain multiple root spans
        # under the same trace_id, so keep every parentless span instead of letting
        # the last one overwrite the previous trace root.
        current_trace_roots: list[TreeNode] = []
        for s in trace_spans:
            node = nodes[s.span_id]
            if s.parent_span_id and s.parent_span_id in nodes:
                nodes[s.parent_span_id].children.append(node)
            else:
                current_trace_roots.append(node)

        for trace_root in current_trace_roots:
            trace_roots.append(trace_root)
            trace_totals = _roll_up_tree_tokens(trace_root)
            session_total.input_tokens += trace_totals.input_tokens
            session_total.output_tokens += trace_totals.output_tokens
            session_total.cache_read_tokens += trace_totals.cache_read_tokens
            session_total.cache_write_tokens += trace_totals.cache_write_tokens
            session_total.total_tokens += trace_totals.total_tokens

    # Logs/metrics may carry token components that are missing from spans
    # (notably Claude Code cacheCreation). Use complete session totals for the
    # synthetic root while preserving raw span attribution in child nodes.
    session_total = _max_totals(session_total, get_otel_session_token_totals(db, session_id))

    # Build synthetic root
    root = TreeNode(
        id=session_id,
        type="session",
        label=session_id,
        total_tokens=session_total.total_tokens,
        input_tokens=session_total.input_tokens,
        output_tokens=session_total.output_tokens,
        cache_read_tokens=session_total.cache_read_tokens,
        cache_write_tokens=session_total.cache_write_tokens,
        children=trace_roots,
    )
    return root
