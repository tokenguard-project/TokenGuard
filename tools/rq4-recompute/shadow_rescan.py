"""Homogeneous pre-compression shadow rescan for offline recompute (WS2-11 / M-08 / M-09).

Reconstructs the causal graph and Layer 1/2 structural verdicts strictly from
immutable native telemetry event streams (``events.jsonl``) via
:class:`OnlineDetectionSession`, preserving pre-compression spans and reading
``receipts.sqlite3`` strictly via SQLite read-only URI mode (``?mode=ro``).
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.engine.agent_adapters.harness_identity import canonical_harness_name
from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.detection.redundancy.online_engine import (
    DetectionHit,
    IncrementalUnitDelta,
    OnlineDetectionSession,
)
from src.engine.detection.redundancy.online_policy import (
    AblationArm,
    OnlinePolicyConfig,
)
from src.engine.detection.redundancy.request_detection import RQ1Detector
from src.engine.modeling.graph.events import AgentEvent
from src.engine.modeling.observation.records import PendingCall, TraceBundle
from src.harness.native_session import _HOST_DIALECT_SPECS


def read_jsonl_records(
    path: Path, *, strict: bool = False
) -> tuple[list[dict[str, Any]], list[str]]:
    """Read UTF-8 JSONL rows; optionally tolerate malformed rows when non-strict."""
    if not path.is_file():
        if strict:
            raise FileNotFoundError(f"missing_jsonl: {path}")
        return [], []
    rows: list[dict[str, Any]] = []
    issues: list[str] = []
    for lineno, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        text = raw_line.strip()
        if not text:
            continue
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            if strict:
                raise ValueError(
                    f"invalid_jsonl:{path.name}:{lineno}:{exc}"
                ) from exc
            issues.append(f"json_decode:{path.name}:{lineno}")
            continue
        if not isinstance(obj, dict):
            if strict:
                raise ValueError(f"non_object_jsonl:{path.name}:{lineno}")
            issues.append(f"non_object:{path.name}:{lineno}")
            continue
        rows.append(obj)
    return rows, issues


def _inspect_receipts_readonly(sqlite_path: Path) -> tuple[bool, int, str | None]:
    """Verify ``receipts.sqlite3`` using read-only SQLite URI (``?mode=ro``)."""
    if not sqlite_path.is_file():
        return False, 0, "sqlite_missing"
    uri = f"file:{sqlite_path.resolve().as_posix()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True)
    except sqlite3.Error as exc:
        return False, 0, f"sqlite_open_failed:{exc}"
    try:
        cur = conn.cursor()
        ver_row = cur.execute("PRAGMA user_version").fetchone()
        user_version = int(ver_row[0]) if ver_row else 0
        if user_version != 2:
            return (
                False,
                0,
                f"sqlite_schema_version_invalid:{user_version}",
            )
        row = cur.execute("SELECT COUNT(*) FROM events").fetchone()
        count = int(row[0]) if row else 0
        return True, count, None
    except sqlite3.Error as exc:
        return False, 0, f"sqlite_query_failed:{exc}"
    finally:
        conn.close()


def _to_order_key(raw: object, fallback_idx: int) -> tuple[int, ...]:
    if isinstance(raw, (list, tuple)) and raw:
        parts: list[int] = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, int):
                return (fallback_idx,)
            parts.append(item)
        return tuple(parts)
    return (fallback_idx,)


def _to_agent_event(
    row: Mapping[str, Any], *, trace_id: str, index: int
) -> AgentEvent:
    raw_source = row.get("source_ref")
    source_ref = dict(raw_source) if isinstance(raw_source, Mapping) else {}
    raw_status = row.get("status") if isinstance(row.get("status"), str) else None
    raw_result_status = (
        row.get("result_status")
        if isinstance(row.get("result_status"), str)
        else None
    )
    if row.get("kind") == "tool_result":
        if raw_status == "ok":
            raw_status = "success"
        if raw_result_status == "ok":
            raw_result_status = "complete"

    return AgentEvent(
        event_id=str(row.get("event_id") or f"ev-{index}"),
        trace_id=str(row.get("trace_id") or trace_id),
        order_key=_to_order_key(row.get("order_key"), index),
        kind=str(row.get("kind") or "message"),  # type: ignore[arg-type]
        role=row.get("role") if isinstance(row.get("role"), str) else None,
        origin=row.get("origin") if isinstance(row.get("origin"), str) else None,
        content=(
            row["pre_compression_content"]
            if isinstance(row.get("pre_compression_content"), str)
            else (
                row.get("content")
                if isinstance(row.get("content"), str)
                else None
            )
        ),
        call_id=row.get("call_id") if isinstance(row.get("call_id"), str) else None,
        original_call_id=(
            row.get("original_call_id")
            if isinstance(row.get("original_call_id"), str)
            else None
        ),
        tool_name_raw=(
            row.get("tool_name_raw")
            if isinstance(row.get("tool_name_raw"), str)
            else None
        ),
        arguments_raw=(
            row.get("arguments_raw")
            if isinstance(row.get("arguments_raw"), str)
            else None
        ),
        arguments=row.get("arguments"),
        argument_status=(
            row.get("argument_status")
            if row.get("argument_status") in {"valid", "missing", "invalid_json"}
            else None
        ),
        status=raw_status,
        result_status=raw_result_status,
        source_ref=source_ref,
        batch_id=(
            row.get("batch_id") if isinstance(row.get("batch_id"), str) else None
        ),
        cwd=row.get("cwd") if isinstance(row.get("cwd"), str) else None,
        visible_text=(
            row.get("visible_text")
            if isinstance(row.get("visible_text"), str)
            else None
        ),
    )


def _apply_delta_to_unit_hits(
    unit_hits: dict[str, str], delta: IncrementalUnitDelta
) -> None:
    """Apply added, revoked, and replaced=(old, new) pairs onto residual unit hits."""
    for old_hit in delta.revoked:
        unit_hits.pop(old_hit.unit_id, None)
    for old_hit, new_hit in delta.replaced:
        unit_hits.pop(old_hit.unit_id, None)
        unit_hits[new_hit.unit_id] = new_hit.subtype.policy_subtype
    for hit in delta.added:
        unit_hits[hit.unit_id] = hit.subtype.policy_subtype


def _event_actor(row_or_ev: AgentEvent) -> str:
    ref = row_or_ev.source_ref or {}
    actor = ref.get("actor")
    if isinstance(actor, str) and actor.strip():
        return actor.strip()
    return "main"


def _infer_path_platform(
    events: list[AgentEvent], metadata: Mapping[str, Any]
) -> str:
    explicit = metadata.get("path_platform")
    if explicit in {"windows", "posix"}:
        return str(explicit)
    for ev in events:
        cwd = ev.cwd
        if isinstance(cwd, str) and cwd.strip():
            s = cwd.strip()
            if (len(s) >= 2 and s[1] == ":" and s[0].isalpha()) or "\\" in s:
                return "windows"
            if s.startswith("/"):
                return "posix"
    return "windows" if os.name == "nt" else "posix"


def _scan_stream(
    *,
    stream_trace_id: str,
    task_id: str,
    dialect_name: str,
    channel: str,
    events: list[AgentEvent],
    path_platform: str | None = None,
) -> dict[str, str]:
    calls_by_id: dict[str, PendingCall] = {}
    calls: list[PendingCall] = []
    for call_idx, ev in enumerate(events):
        if ev.kind == "tool_call" and ev.call_id:
            call = PendingCall(
                trace_id=ev.trace_id,
                call_id=ev.call_id,
                original_call_id=ev.original_call_id,
                message_index=len(calls),
                call_index=0,
                tool_name_raw=ev.tool_name_raw,
                arguments_raw=ev.arguments_raw,
                arguments=ev.arguments,
                argument_status=ev.argument_status or "valid",
                source_ref=ev.source_ref,
                batch_id=ev.batch_id,
            )
            calls.append(call)
            calls_by_id[ev.call_id] = call

    default_cwd = next(
        (ev.cwd for ev in events if isinstance(ev.cwd, str) and ev.cwd.strip()),
        None,
    )
    trace = TraceBundle(
        trace_id=stream_trace_id,
        task_id=task_id,
        source="github",
        channel=channel,
        dialect=dialect_name,
        cwd=default_cwd,
        path_platform=path_platform,
        calls=tuple(calls),
        events=tuple(events),
    )
    pre_hits: dict[str, str] = {}
    revoked_units: set[str] = set()
    post_hits: dict[str, str] = {}
    policy = OnlinePolicyConfig(
        ablation_arm=AblationArm.FULL,
        enable_f6_online=False,
        enable_f6_online_llm=False,
    )
    session = OnlineDetectionSession(
        offline_graph_context(trace),
        session_id=stream_trace_id,
        policy=policy,
        detector=RQ1Detector(mode="structure-only"),
    )
    for ev in events:
        if ev.kind == "tool_call" and ev.call_id in calls_by_id:
            call = calls_by_id[ev.call_id]
            step = session.predict_pre_tool(call, ev)
            if step.hit is not None:
                pre_hits[step.hit.unit_id] = step.hit.subtype.policy_subtype
            session.commit_tool_call(call, ev)
        elif ev.kind == "tool_result":
            delta = session.on_post_tool_result(ev)
            for old_hit in delta.revoked:
                revoked_units.add(old_hit.unit_id)
            for old_hit, _new_hit in delta.replaced:
                revoked_units.add(old_hit.unit_id)
            _apply_delta_to_unit_hits(post_hits, delta)
        elif ev.kind == "message" and ev.role == "assistant":
            delta = session.on_assistant_reply(ev)
            for old_hit in delta.revoked:
                revoked_units.add(old_hit.unit_id)
            for old_hit, _new_hit in delta.replaced:
                revoked_units.add(old_hit.unit_id)
            _apply_delta_to_unit_hits(post_hits, delta)
        else:
            session.on_lifecycle_event(ev)
    final = session.finalize(mode="structure-only")
    # Pre-tool hits come from predict_pre_tool; post/reply/finalize outcomes
    # take authoritative precedence from final.final_hits_by_unit so
    # revoked/replaced hits cannot linger and finalized overrides win.
    merged = {unit: sub for unit, sub in pre_hits.items() if unit not in revoked_units}
    for unit, hit in final.final_hits_by_unit.items():
        merged[unit] = hit.subtype.policy_subtype
    return merged


def shadow_rescan_run(
    run_dir: Path, *, strict: bool = False
) -> dict[str, Any]:
    """Run homogeneous pre-compression structural rescan for one run directory."""
    telemetry_dir = run_dir / "telemetry"
    event_rows, event_issues = read_jsonl_records(
        telemetry_dir / "events.jsonl", strict=strict
    )
    denied_rows, denied_issues = read_jsonl_records(
        telemetry_dir / "denied_attempts.jsonl", strict=strict
    )

    metadata: dict[str, Any] = {}
    meta_path = telemetry_dir / "run_metadata.json"
    if strict and not meta_path.is_file():
        raise FileNotFoundError(f"missing_run_metadata: {meta_path}")
    if meta_path.is_file():
        loaded = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            metadata = loaded

    raw_host = metadata.get("host")
    if raw_host is None and not strict:
        raw_host = metadata.get("harness")
    canonical_host = canonical_harness_name(raw_host)
    if canonical_host is None or canonical_host not in _HOST_DIALECT_SPECS:
        raise ValueError(f"unsupported_or_missing_host: {raw_host!r}")
    dialect_name, channel, _, _ = _HOST_DIALECT_SPECS[canonical_host]

    missing_pre_compression = [
        idx
        for idx, row in enumerate(event_rows)
        if (
            row.get("compressed") is True
            or row.get("is_compressed") is True
            or row.get("content") == "[COMPRESSED]"
        )
        and not (
            isinstance(row.get("pre_compression_content"), str)
            and row["pre_compression_content"].strip()
        )
    ]
    if strict and missing_pre_compression:
        raise RuntimeError(
            f"missing_pre_compression_content: rows={missing_pre_compression}"
        )

    events_source = metadata.get("events_source")
    usage_source = metadata.get("usage_source")
    has_sources = (
        isinstance(events_source, str)
        and bool(events_source.strip())
        and isinstance(usage_source, str)
        and bool(usage_source.strip())
    )
    if strict and not has_sources:
        raise ValueError("missing_homogeneous_source_provenance")

    default_trace_id = str(metadata.get("run_id") or run_dir.name)
    raw_events = [
        _to_agent_event(row, trace_id=default_trace_id, index=idx)
        for idx, row in enumerate(event_rows)
    ]

    # Exclude tool calls confirmed refused before execution unless contradicted
    # by a genuine non-denied execution result.
    executed_call_ids = {
        ev.call_id
        for ev in raw_events
        if ev.kind == "tool_result" and ev.call_id and ev.status != "denied"
    }
    denied_call_ids: set[str] = set()
    for row in denied_rows:
        if row.get("denied_before_start", True) is not True:
            continue
        for key in ("call_id", "original_call_id"):
            val = row.get(key)
            if isinstance(val, str) and val and val not in executed_call_ids:
                denied_call_ids.add(val)
    for row in event_rows:
        if row.get("denied_before_start") is True:
            val = row.get("call_id")
            if isinstance(val, str) and val and val not in executed_call_ids:
                denied_call_ids.add(val)

    events: list[AgentEvent] = []
    excluded_denied_call_count = 0
    for ev in raw_events:
        if ev.call_id and ev.call_id in denied_call_ids:
            if ev.kind == "tool_call":
                excluded_denied_call_count += 1
                continue
            if ev.kind == "tool_result" and ev.status == "denied":
                continue
        events.append(ev)
    events.sort(key=lambda ev: ev.order_key)

    pre_compression_count = sum(
        1
        for row in event_rows
        if row.get("pre_compression") is True
        or isinstance(row.get("pre_compression_content"), str)
    )

    # Scan each (trace_id, actor) stream independently so parallel actors or
    # multiple sessions inside a single run never collapse or collide.
    streams: dict[tuple[str, str], list[AgentEvent]] = {}
    for ev in events:
        streams.setdefault((ev.trace_id, _event_actor(ev)), []).append(ev)

    scoped_hits: dict[str, str] = {}
    task_id = str(metadata.get("task_id") or "")
    path_platform = _infer_path_platform(events, metadata)
    for (stream_trace_id, actor), stream_events in streams.items():
        stream_hits = _scan_stream(
            stream_trace_id=stream_trace_id,
            task_id=task_id,
            dialect_name=dialect_name,
            channel=channel,
            events=stream_events,
            path_platform=path_platform,
        )
        for unit, subtype in stream_hits.items():
            scoped_hits[f"{stream_trace_id}|{actor}|{unit}"] = subtype

    subtype_counts = dict(sorted(Counter(scoped_hits.values()).items()))

    receipt_capability = str(metadata.get("receipt_capability") or "active")
    receipts_path = telemetry_dir / "receipts.sqlite3"
    if receipt_capability == "not_applicable" and not receipts_path.is_file():
        ro_ok, receipt_count, ro_error = True, 0, None
    else:
        ro_ok, receipt_count, ro_error = _inspect_receipts_readonly(receipts_path)
    if strict and ro_error is not None:
        raise RuntimeError(ro_error)

    homogeneous_inputs = bool(
        not missing_pre_compression
        and not event_issues
        and (has_sources or not strict)
    )

    return {
        "run_id": str(metadata.get("run_id") or run_dir.name),
        "task_id": task_id,
        "host": canonical_host,
        "harness": canonical_host,
        "arm": str(metadata.get("arm") or ""),
        "receipt_capability": receipt_capability,
        "events_source": events_source if isinstance(events_source, str) else None,
        "usage_source": usage_source if isinstance(usage_source, str) else None,
        "homogeneous_inputs": homogeneous_inputs,
        "pre_compression_recoverable": not missing_pre_compression,
        "mode": "structure-only",
        "semantic_subtypes_status": {
            "E.1": "not_evaluated",
            "E.2": "not_evaluated",
            "E.3": "not_evaluated",
            "F.6": "structural_only",
        },
        "strict": strict,
        "total_event_count": len(events),
        "excluded_denied_call_count": excluded_denied_call_count,
        "pre_compression_event_count": pre_compression_count,
        "denied_attempt_count": len(denied_rows),
        "subtype_counts": subtype_counts,
        "receipt_store_readonly_ok": ro_ok,
        "receipt_row_count": receipt_count,
        "receipt_readonly_error": ro_error,
        "parse_issues": [*event_issues, *denied_issues],
    }


def shadow_rescan_external_events(
    events_jsonl: Path,
    *,
    trace_id: str,
    task_id: str,
    metadata: Mapping[str, Any] | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Run the same strict pre-compression shadow rescan pipeline on external baseline events."""
    event_rows, event_issues = read_jsonl_records(events_jsonl, strict=strict)
    if strict and event_issues:
        raise RuntimeError(f"parse_issues: {event_issues}")

    missing_pre_compression = [
        idx
        for idx, row in enumerate(event_rows)
        if (
            row.get("compressed") is True
            or row.get("is_compressed") is True
            or row.get("content") == "[COMPRESSED]"
            or (row.get("kind") == "tool_result" and row.get("pre_compression") is not True)
        )
        and not (
            isinstance(row.get("pre_compression_content"), str)
            and row["pre_compression_content"].strip()
            and row.get("pre_compression") is True
        )
    ]
    if strict and missing_pre_compression:
        raise RuntimeError(
            f"missing_pre_compression_content: rows={missing_pre_compression}"
        )

    raw_events = []
    for idx, raw in enumerate(event_rows):
        row = dict(raw)
        if (
            row.get("kind") == "tool_call"
            and str(row.get("tool_name_raw") or "") == "str_replace_based_edit_tool"
        ):
            raw_args = row.get("arguments")
            if isinstance(raw_args, Mapping):
                args = dict(raw_args)
                if str(args.get("command") or "").strip().casefold() == "create":
                    row["tool_name_raw"] = "create_file"
                    for empty_key in ("old_str", "new_str"):
                        if args.get(empty_key) == "":
                            args.pop(empty_key, None)
                    row["arguments"] = args
        raw_events.append(_to_agent_event(row, trace_id=trace_id, index=idx))
    executed_call_ids = {
        ev.call_id
        for ev in raw_events
        if ev.kind == "tool_result" and ev.call_id and ev.status != "denied"
    }
    denied_call_ids: set[str] = set()
    for row in event_rows:
        if row.get("denied_before_start") is True:
            val = row.get("call_id")
            if isinstance(val, str) and val and val not in executed_call_ids:
                denied_call_ids.add(val)

    events: list[AgentEvent] = []
    excluded_denied_call_count = 0
    for ev in raw_events:
        if ev.call_id and ev.call_id in denied_call_ids:
            if ev.kind == "tool_call":
                excluded_denied_call_count += 1
                continue
            if ev.kind == "tool_result" and ev.status == "denied":
                continue
        events.append(ev)
    events.sort(key=lambda ev: ev.order_key)

    streams: dict[tuple[str, str], list[AgentEvent]] = {}
    for ev in events:
        streams.setdefault((ev.trace_id, _event_actor(ev)), []).append(ev)

    meta = dict(metadata or {})
    path_platform = _infer_path_platform(events, meta)
    dialect_name, channel, _, _ = _HOST_DIALECT_SPECS["codex"]
    scoped_hits: dict[str, str] = {}
    for (stream_trace_id, actor), stream_events in streams.items():
        stream_hits = _scan_stream(
            stream_trace_id=stream_trace_id,
            task_id=task_id,
            dialect_name=dialect_name,
            channel=channel,
            events=stream_events,
            path_platform=path_platform,
        )
        for unit, subtype in stream_hits.items():
            scoped_hits[f"{stream_trace_id}|{actor}|{unit}"] = subtype

    subtype_counts = dict(sorted(Counter(scoped_hits.values()).items()))
    return {
        "trace_id": trace_id,
        "task_id": task_id,
        "mode": "structure-only",
        "strict": strict,
        "total_hits": len(scoped_hits),
        "subtype_counts": subtype_counts,
        "total_event_count": len(events),
        "excluded_denied_call_count": excluded_denied_call_count,
        "pre_compression_recoverable": not missing_pre_compression,
        "parse_issues": event_issues,
    }
