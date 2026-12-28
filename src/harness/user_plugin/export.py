"""RQ5 dataset exporter producing flat redacted JSONL, CSV, and summary JSON."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.harness.user_plugin.config import (
    apply_restrictive_permissions,
    atomic_write_json,
)
from src.harness.user_plugin.host_metadata import PRODUCT_HOSTS
from src.harness.user_plugin.savings import summarize_savings
from src.harness.user_plugin.telemetry import (
    SessionLedgerStore,
    TelemetryLogger,
    _utc_now_iso,
    read_fail_open_summary,
    scrub_text,
)
from src.harness.user_plugin.usage import (
    PRICE_VERSION,
    UsageSnapshot,
    diff_usage,
    estimate_cost_usd,
    extract_session_usage,
)

EXPORT_JSONL_FILENAME: str = "rq5_sessions_export.jsonl"
EXPORT_CSV_FILENAME: str = "rq5_sessions_export.csv"
EXPORT_SUMMARY_FILENAME: str = "rq5_summary.json"

EXPORT_COLUMNS: tuple[str, ...] = (
    "root_session_id",
    "host",
    "participant_id",
    "period",
    "sequence",
    "task_id",
    "condition",
    "semantic_mode",
    "effective_preset",
    "policy_digest",
    "harness_version",
    "enrolled_at",
    "truncated",
    "truncated_reason",
    "model",
    "price_version",
    "usage_coverage",
    "measurement_kind",
    "pricing_confidence",
    "estimation_method",
    "missing_reason",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "reasoning_tokens",
    "total_tokens",
    "main_cost_usd",
    "aux_input_tokens",
    "aux_output_tokens",
    "aux_cost_usd",
    "total_cost_usd",
    "event_count",
    "proposed_count",
    "written_count",
    "acked_count",
    "suppressed_stop_block_count",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "daemon_fail_open_count",
)

_SUPPORTED_HOSTS = frozenset(PRODUCT_HOSTS)


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        value = ordered[lower]
    else:
        frac = rank - lower
        value = ordered[lower] + (ordered[upper] - ordered[lower]) * frac
    return round(value, 3)


def _safe_str(val: Any) -> str | None:
    if val is None:
        return None
    return scrub_text(str(val), redact=True)


def _sum_optional_ints(values: list[int]) -> int | None:
    return sum(values) if values else None


def _sum_optional_floats(values: list[float]) -> float | None:
    return round(sum(values), 8) if values else None


def _is_finite_number(val: Any) -> bool:
    return type(val) in (int, float) and math.isfinite(val)


def export_rq5_dataset(
    state_dir: Path | str,
    output_dir: Path | str,
    *,
    search_roots: Mapping[str, Path] | None = None,
    pricing_version: str | None = None,
) -> dict[str, Any]:
    sessions = SessionLedgerStore(state_dir).list_sessions()
    events = TelemetryLogger(state_dir).read_events()
    fail_open_summary = read_fail_open_summary(state_dir)
    savings_summary = summarize_savings(state_dir)

    events_by_session: dict[Any, list[dict[str, Any]]] = {}
    for ev in events:
        events_by_session.setdefault(ev.get("root_session_id"), []).append(ev)

    eff_price_version = pricing_version or PRICE_VERSION
    rows: list[dict[str, Any]] = []

    for sess in sessions:
        sid = str(sess["root_session_id"])
        host = str(sess.get("host") or "").strip().lower()
        log_path = (
            Path(sess["native_log_path"]) if sess.get("native_log_path") else None
        )
        search_root = search_roots.get(host) if search_roots else None

        if host in _SUPPORTED_HOSTS:
            current = extract_session_usage(
                host, sid, log_path=log_path, search_root=search_root
            )
            delta = diff_usage(current, sess.get("baseline_usage"))
        else:
            delta = UsageSnapshot(
                host=host,
                session_id=sid,
                source_path=None,
                input_tokens=None,
                output_tokens=None,
                cache_read_tokens=None,
                cache_write_tokens=None,
                reasoning_tokens=None,
                total_tokens=None,
                model=None,
                usage_coverage="missing",
                missing_reason=f"unsupported_host:{host}",
            )

        main_cost_usd, used_price_version = estimate_cost_usd(
            delta.model,
            input_tokens=delta.input_tokens,
            output_tokens=delta.output_tokens,
            cache_read_tokens=delta.cache_read_tokens,
            cache_write_tokens=delta.cache_write_tokens,
            pricing_version=eff_price_version,
        )

        sess_events = events_by_session.get(sid, [])
        event_count = len(sess_events)
        proposed_count = sum(
            v
            for ev in sess_events
            if type(v := ev.get("proposed_count")) is int and v >= 0
        )
        written_count = sum(
            v
            for ev in sess_events
            if type(v := ev.get("written_count")) is int and v >= 0
        )
        acked_count = sum(
            v
            for ev in sess_events
            if type(v := ev.get("acked_count")) is int and v >= 0
        )

        suppressed_stop_block_count = 0
        for ev in sess_events:
            v = ev.get("suppressed_stop_block")
            if isinstance(v, bool):
                suppressed_stop_block_count += 1 if v else 0
            elif type(v) is int and v >= 0:
                suppressed_stop_block_count += v

        latencies: list[float] = []
        for ev in sess_events:
            v = ev.get("latency_ms")
            if _is_finite_number(v) and v >= 0:
                latencies.append(float(v))

        daemon_fail_open_count = sum(
            1
            for ev in sess_events
            if isinstance(ev.get("fail_open_reason"), str)
            and ev["fail_open_reason"].strip()
        )

        aux_in_values: list[int] = []
        aux_out_values: list[int] = []
        aux_cost_values: list[float] = []
        aux_cost_unknown = False
        for ev in sess_events:
            aux_cost_unknown |= ev.get("aux_cost_known") is False
            v = ev.get("aux_input_tokens")
            if type(v) is int and v >= 0:
                aux_in_values.append(v)
            v = ev.get("aux_output_tokens")
            if type(v) is int and v >= 0:
                aux_out_values.append(v)
            v = ev.get("aux_cost_usd")
            if _is_finite_number(v):
                aux_cost_values.append(float(v))

        aux_usage = (
            sess.get("aux_usage")
            if isinstance(sess.get("aux_usage"), Mapping)
            else None
        )
        if aux_usage is not None:
            aux_cost_unknown |= (
                aux_usage.get("cost_known") is False or aux_usage.get("aux_cost_known") is False
            )
            if not aux_in_values:
                v = aux_usage.get("aux_input_tokens")
                if not (type(v) is int and v >= 0):
                    v = aux_usage.get("input_tokens")
                if type(v) is int and v >= 0:
                    aux_in_values.append(v)
            if not aux_out_values:
                v = aux_usage.get("aux_output_tokens")
                if not (type(v) is int and v >= 0):
                    v = aux_usage.get("output_tokens")
                if type(v) is int and v >= 0:
                    aux_out_values.append(v)
            if not aux_cost_values:
                v = aux_usage.get("aux_cost_usd")
                if not _is_finite_number(v):
                    v = aux_usage.get("cost_usd")
                if _is_finite_number(v):
                    aux_cost_values.append(float(v))

        aux_input_tokens = _sum_optional_ints(aux_in_values)
        aux_output_tokens = _sum_optional_ints(aux_out_values)
        aux_cost_usd = None if aux_cost_unknown else _sum_optional_floats(aux_cost_values)

        if main_cost_usd is not None and aux_cost_usd is not None:
            total_cost_usd: float | None = round(main_cost_usd + aux_cost_usd, 8)
        elif main_cost_usd is not None and not aux_cost_unknown and not (aux_input_tokens or aux_output_tokens):
            total_cost_usd = round(main_cost_usd, 8)
        else:
            total_cost_usd = None

        row = {
            "root_session_id": _safe_str(sess.get("root_session_id")),
            "host": _safe_str(sess.get("host")),
            "participant_id": _safe_str(sess.get("participant_id")),
            "period": _safe_str(sess.get("period")),
            "sequence": _safe_str(sess.get("sequence")),
            "task_id": _safe_str(sess.get("task_id")),
            "condition": _safe_str(sess.get("condition")),
            "semantic_mode": _safe_str(sess.get("semantic_mode")),
            "effective_preset": _safe_str(sess.get("effective_preset")),
            "policy_digest": _safe_str(sess.get("policy_digest")),
            "harness_version": _safe_str(sess.get("harness_version")),
            "enrolled_at": _safe_str(sess.get("enrolled_at")),
            "truncated": bool(sess.get("truncated")),
            "truncated_reason": _safe_str(sess.get("truncated_reason")),
            "model": _safe_str(delta.model),
            "price_version": _safe_str(used_price_version),
            "usage_coverage": _safe_str(delta.usage_coverage),
            "measurement_kind": _safe_str(delta.measurement_kind),
            "pricing_confidence": _safe_str(delta.pricing_confidence),
            "estimation_method": _safe_str(delta.estimation_method),
            "missing_reason": _safe_str(delta.missing_reason),
            "input_tokens": delta.input_tokens,
            "output_tokens": delta.output_tokens,
            "cache_read_tokens": delta.cache_read_tokens,
            "cache_write_tokens": delta.cache_write_tokens,
            "reasoning_tokens": delta.reasoning_tokens,
            "total_tokens": delta.total_tokens,
            "main_cost_usd": main_cost_usd,
            "aux_input_tokens": aux_input_tokens,
            "aux_output_tokens": aux_output_tokens,
            "aux_cost_usd": aux_cost_usd,
            "total_cost_usd": total_cost_usd,
            "event_count": event_count,
            "proposed_count": proposed_count,
            "written_count": written_count,
            "acked_count": acked_count,
            "suppressed_stop_block_count": suppressed_stop_block_count,
            "latency_p50_ms": _percentile(latencies, 50.0),
            "latency_p95_ms": _percentile(latencies, 95.0),
            "latency_p99_ms": _percentile(latencies, 99.0),
            "daemon_fail_open_count": daemon_fail_open_count,
        }
        rows.append(row)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_restrictive_permissions(out_dir)

    jsonl_path = out_dir / EXPORT_JSONL_FILENAME
    with jsonl_path.open("w", encoding="utf-8", newline="") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
    apply_restrictive_permissions(jsonl_path)

    csv_path = out_dir / EXPORT_CSV_FILENAME
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=EXPORT_COLUMNS, extrasaction="ignore"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {key: ("" if row.get(key) is None else row.get(key)) for key in EXPORT_COLUMNS}
            )
    apply_restrictive_permissions(csv_path)

    summary_path = out_dir / EXPORT_SUMMARY_FILENAME
    summary = {
        "schema_version": 1,
        "generated_at": _utc_now_iso(),
        "price_version": eff_price_version,
        "total_sessions": len(rows),
        "by_host": dict(Counter(r["host"] or "unknown" for r in rows)),
        "by_condition": dict(Counter(r["condition"] or "unknown" for r in rows)),
        "by_semantic_mode": dict(
            Counter(r["semantic_mode"] or "unknown" for r in rows)
        ),
        "truncated_sessions": sum(1 for r in rows if r["truncated"]),
        "usage_coverage": {
            "full": sum(1 for r in rows if r["usage_coverage"] == "full"),
            "partial": sum(1 for r in rows if r["usage_coverage"] == "partial"),
            "missing": sum(1 for r in rows if r["usage_coverage"] == "missing"),
        },
        "fail_open": fail_open_summary,
        "savings_summary": savings_summary,
        "files": {
            "jsonl": str(jsonl_path),
            "csv": str(csv_path),
            "summary": str(summary_path),
        },
    }
    atomic_write_json(summary_path, summary)
    return summary


__all__ = [
    "EXPORT_COLUMNS",
    "EXPORT_CSV_FILENAME",
    "EXPORT_JSONL_FILENAME",
    "EXPORT_SUMMARY_FILENAME",
    "export_rq5_dataset",
]
