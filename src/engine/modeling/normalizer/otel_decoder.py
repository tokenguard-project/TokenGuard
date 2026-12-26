"""OTLP protobuf decoder — pure functions that parse OTLP/HTTP protobuf bytes
into canonical Python dicts (DecodedSpan / DecodedLogRecord / DecodedMetricPoint).

No side effects. No DB writes. No classification — that's span_classifier's job.
"""

from __future__ import annotations

from typing import Any

from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
    ExportLogsServiceRequest,
)
from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import (
    ExportMetricsServiceRequest,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
)

from src.engine.platform.schemas.otel import DecodedLogRecord, DecodedMetricPoint, DecodedSpan

# ── Protobuf value decoding ──


def _decode_anyvalue(v: Any) -> Any:
    """Decode an OTel protobuf AnyValue to a Python native type."""
    kind = v.WhichOneof("value")
    if kind == "string_value":
        return v.string_value
    if kind == "int_value":
        return int(v.int_value)
    if kind == "double_value":
        return float(v.double_value)
    if kind == "bool_value":
        return bool(v.bool_value)
    if kind == "array_value":
        return [_decode_anyvalue(x) for x in v.array_value.values]
    if kind == "kvlist_value":
        return {kv.key: _decode_anyvalue(kv.value) for kv in v.kvlist_value.values}
    return None


def _decode_attributes(attrs: list) -> dict[str, Any]:
    """Decode a repeated KeyValue list into a plain dict."""
    return {a.key: _decode_anyvalue(a.value) for a in attrs}


def _decode_events(events: list) -> list[dict[str, Any]]:
    """Decode span events into a list of dicts with name, time, attributes."""
    result: list[dict[str, Any]] = []
    for ev in events:
        result.append({
            "name": ev.name,
            "time_unix_nano": int(ev.time_unix_nano),
            "attributes": _decode_attributes(ev.attributes),
            "dropped_attributes_count": int(ev.dropped_attributes_count),
        })
    return result


def _fmt_bytes(b: bytes) -> str:
    """Format protobuf bytes as a lowercase hex string."""
    return b.hex() if b else ""


_CLAUDE_CODE_EVENT_PREFIX = "claude_code."
_OTLP_LOG_EVENT_NAME_FIELD_NUMBER = 12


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


def _extract_log_record_event_name(log: Any) -> str | None:
    """Extract OTLP LogRecord.event_name (field 12), supporting older protobuf schemas."""
    direct = getattr(log, "event_name", None)
    if isinstance(direct, str) and direct.strip():
        return direct
    unknown_fields_fn = getattr(log, "UnknownFields", None)
    if callable(unknown_fields_fn):
        try:
            for field in unknown_fields_fn():
                if (
                    getattr(field, "field_number", None)
                    == _OTLP_LOG_EVENT_NAME_FIELD_NUMBER
                    and getattr(field, "wire_type", None) == 2
                ):
                    data = getattr(field, "data", None)
                    if isinstance(data, bytes):
                        decoded = data.decode("utf-8", errors="ignore").strip()
                        if decoded:
                            return decoded
        except Exception:
            pass
    return None


def _resolve_session_id(
    attrs: dict[str, Any], resource_attrs: dict[str, Any]
) -> str | None:
    sid = attrs.get("session.id")
    if sid:
        return sid
    sid = resource_attrs.get("session.id")
    if sid:
        return sid
    return None


# ── Span decoder ──


def decode_trace_export(body: bytes) -> list[DecodedSpan]:
    """Parse an ExportTraceServiceRequest protobuf and return decoded spans.

    Flattens the three-level nesting (resource_spans → scope_spans → spans)
    into a flat list. Each span inherits its parent resource and scope attrs.
    """
    req = ExportTraceServiceRequest.FromString(body)
    spans: list[DecodedSpan] = []

    for rs in req.resource_spans:
        resource_attrs = _decode_attributes(rs.resource.attributes)
        for ss in rs.scope_spans:
            scope_name = ss.scope.name if ss.scope else ""
            for span in ss.spans:
                spans.append(
                    DecodedSpan(
                        trace_id=_fmt_bytes(span.trace_id),
                        span_id=_fmt_bytes(span.span_id),
                        parent_span_id=_fmt_bytes(span.parent_span_id)
                        if span.parent_span_id
                        else None,
                        name=span.name,
                        kind=int(span.kind),
                        start_time_unix_nano=int(span.start_time_unix_nano),
                        end_time_unix_nano=int(span.end_time_unix_nano),
                        status_code=int(span.status.code),
                        status_message=span.status.message or "",
                        resource_attributes=resource_attrs,
                        scope_name=scope_name,
                        attributes=_decode_attributes(span.attributes),
                        dropped_attributes_count=int(span.dropped_attributes_count),
                        events=_decode_events(span.events),
                    )
                )

    return spans


# ── Log decoder ──


def _decode_log_body(v: Any) -> tuple[str | None, dict[str, Any] | None]:
    """Extract string body and/or JSON body from an AnyValue."""
    kind = v.WhichOneof("value")
    if kind == "string_value":
        return v.string_value, None
    if kind == "kvlist_value":
        body_dict = {kv.key: _decode_anyvalue(kv.value) for kv in v.kvlist_value.values}
        return None, body_dict
    return None, None


def decode_log_export(body: bytes) -> list[DecodedLogRecord]:
    """Parse an ExportLogsServiceRequest protobuf and return decoded log records."""
    req = ExportLogsServiceRequest.FromString(body)
    logs: list[DecodedLogRecord] = []

    for rl in req.resource_logs:
        resource_attrs = _decode_attributes(rl.resource.attributes)
        for sl in rl.scope_logs:
            scope_name = sl.scope.name if sl.scope else ""
            for log in sl.log_records:
                body_str, body_json = _decode_log_body(log.body)
                attrs = _decode_attributes(log.attributes)

                raw_event_name = attrs.get("event.name")
                if not raw_event_name:
                    raw_event_name = _extract_log_record_event_name(log)
                normalized_event_name = _normalize_event_name(raw_event_name)
                if normalized_event_name:
                    attrs["event.name"] = normalized_event_name

                session_id = _resolve_session_id(attrs, resource_attrs)
                event_id = attrs.get("event.id")
                event_seq = attrs.get("event.sequence")

                logs.append(
                    DecodedLogRecord(
                        trace_id=_fmt_bytes(log.trace_id) if log.trace_id else None,
                        span_id=_fmt_bytes(log.span_id) if log.span_id else None,
                        event_id=event_id,
                        event_sequence=int(event_seq) if event_seq is not None else None,
                        session_id=session_id,
                        body=body_str,
                        body_json=body_json,
                        severity_text=log.severity_text or None,
                        severity_number=int(log.severity_number),
                        time_unix_nano=int(log.time_unix_nano),
                        observed_time_unix_nano=int(log.observed_time_unix_nano),
                        resource_attributes=resource_attrs,
                        scope_name=scope_name,
                        attributes=attrs,
                    )
                )

    return logs


# ── Metric decoder ──


def _build_number_point(
    dp: Any,
    metric_name: str,
    metric_desc: str,
    metric_unit: str,
    data_type: str,
    resource_attrs: dict[str, Any],
    scope_name: str,
) -> DecodedMetricPoint:
    """Build a DecodedMetricPoint from a NumberDataPoint (gauge or sum)."""
    attrs = _decode_attributes(dp.attributes)
    session_id = _resolve_session_id(attrs, resource_attrs)

    value: int | float | None = None
    kind = dp.WhichOneof("value")
    if kind == "as_int":
        value = int(dp.as_int)
    elif kind == "as_double":
        value = float(dp.as_double)

    return DecodedMetricPoint(
        metric_name=metric_name,
        metric_description=metric_desc or "",
        metric_unit=metric_unit or "",
        data_type=data_type,
        value=value,
        count=None,
        sum=None,
        start_time_unix_nano=int(dp.start_time_unix_nano),
        time_unix_nano=int(dp.time_unix_nano),
        resource_attributes=resource_attrs,
        scope_name=scope_name,
        attributes=attrs,
        session_id=session_id,
    )


def _build_histogram_point(
    dp: Any,
    metric_name: str,
    metric_desc: str,
    metric_unit: str,
    resource_attrs: dict[str, Any],
    scope_name: str,
) -> DecodedMetricPoint:
    """Build a DecodedMetricPoint from a HistogramDataPoint."""
    attrs = _decode_attributes(dp.attributes)
    session_id = _resolve_session_id(attrs, resource_attrs)

    return DecodedMetricPoint(
        metric_name=metric_name,
        metric_description=metric_desc or "",
        metric_unit=metric_unit or "",
        data_type="histogram",
        value=None,
        count=int(dp.count),
        sum=float(dp.sum) if dp.HasField("sum") else None,
        start_time_unix_nano=int(dp.start_time_unix_nano),
        time_unix_nano=int(dp.time_unix_nano),
        resource_attributes=resource_attrs,
        scope_name=scope_name,
        attributes=attrs,
        session_id=session_id,
    )


def decode_metric_export(body: bytes) -> list[DecodedMetricPoint]:
    """Parse an ExportMetricsServiceRequest protobuf and return decoded metrics."""
    req = ExportMetricsServiceRequest.FromString(body)
    points: list[DecodedMetricPoint] = []

    for rm in req.resource_metrics:
        resource_attrs = _decode_attributes(rm.resource.attributes)
        for sm in rm.scope_metrics:
            scope_name = sm.scope.name if sm.scope else ""
            for metric in sm.metrics:
                data = metric.WhichOneof("data")
                dps: list = []
                if data == "gauge":
                    for dp in metric.gauge.data_points:
                        dps.append(
                            _build_number_point(
                                dp, metric.name, metric.description, metric.unit,
                                "gauge", resource_attrs, scope_name,
                            )
                        )
                elif data == "sum":
                    for dp in metric.sum.data_points:
                        dps.append(
                            _build_number_point(
                                dp, metric.name, metric.description, metric.unit,
                                "sum", resource_attrs, scope_name,
                            )
                        )
                elif data == "histogram":
                    for dp in metric.histogram.data_points:
                        p = _build_histogram_point(
                            dp, metric.name, metric.description, metric.unit,
                            resource_attrs, scope_name,
                        )
                        points.append(p)
                        continue

                points.extend(dps)

    return points
