"""Homogeneous native log converters for RQ4 hosts (S1-02 / S1-03).

All experiment arms (``vanilla``, ``empty_plugin``, ``no_*``, ``full``) run
through the exact same host-native log conversion pipeline so ``events.jsonl``
and ``telemetry/physical_requests.jsonl`` share identical provenance.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.engine.agent_adapters.harness_identity import canonical_harness_name
from src.engine.modeling.metrics.rq4_accounting import UsageRole, make_attempt_id

__all__ = [
    "ConvertedRunTelemetry",
    "apply_denied_attempts",
    "build_event_row",
    "build_physical_request_row",
    "convert_claude_native_logs",
    "convert_codex_native_logs",
    "convert_host_native_logs",
    "merge_tool_overhead_requests",
    "non_neg_int",
    "parse_json_arguments",
    "read_ndjson_records",
]


@dataclass(frozen=True)
class ConvertedRunTelemetry:
    """Normalized homogeneous events and physical LLM attempts for one run."""

    host: str
    run_id: str
    session_id: str
    events: tuple[dict[str, Any], ...]
    physical_requests: tuple[dict[str, Any], ...]
    final_response_text: str
    events_source: str = "host_native_session_log"
    usage_source: str = "host_native_provider_usage"
    conversion_warnings: tuple[str, ...] = ()


def non_neg_int(value: object) -> int | None:
    """Return *value* if it is a non-negative integer (excluding bools)."""
    if type(value) is not int or value < 0:
        return None
    return value


def _non_blank(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _normalize_assistant_text(text: str) -> str:
    return " ".join(text.split())


def _text_from_content(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                if item.get("type") in {"text", "output_text", "input_text"}:
                    t = item.get("text")
                    if isinstance(t, str):
                        parts.append(t)
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "\n".join(p for p in parts if p)
    if isinstance(content, Mapping):
        for key in ("text", "content", "output", "stdout"):
            val = content.get(key)
            if isinstance(val, str):
                return val
    return ""


def parse_json_arguments(raw: object) -> tuple[dict[str, Any] | None, str | None, str]:
    """Normalize tool arguments to ``(dict_or_none, raw_json_str, status)``."""
    if isinstance(raw, Mapping):
        d = dict(raw)
        return d, json.dumps(d, ensure_ascii=False, sort_keys=True), "valid"
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return {}, "{}", "valid"
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return None, raw, "invalid_json"
        if isinstance(parsed, Mapping):
            d = dict(parsed)
            return d, stripped, "valid"
        return {"value": parsed}, stripped, "valid"
    if raw is None:
        return None, None, "missing"
    return {"value": raw}, json.dumps(raw, ensure_ascii=False), "valid"


def read_ndjson_records(
    path: Path, warnings: list[str] | None = None
) -> list[tuple[int, dict[str, Any]]]:
    """Read line-numbered JSON objects from an NDJSON/JSONL file."""
    if not path.is_file():
        return []
    rows: list[tuple[int, dict[str, Any]]] = []
    for lineno, raw_line in enumerate(
        path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
    ):
        text = raw_line.strip()
        if not text:
            continue
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            if warnings is not None:
                warnings.append(f"json_decode:{path.name}:{lineno}")
            continue
        if isinstance(obj, dict):
            rows.append((lineno, obj))
    return rows


def build_event_row(
    *,
    event_id: str,
    trace_id: str,
    seq_major: int,
    seq_minor: int = 0,
    kind: str,
    host: str,
    actor: str,
    native_line: int,
    role: str | None = None,
    origin: str | None = None,
    content: str | None = None,
    pre_compression_content: str | None = None,
    call_id: str | None = None,
    original_call_id: str | None = None,
    tool_name_raw: str | None = None,
    arguments: dict[str, Any] | None = None,
    arguments_raw: str | None = None,
    argument_status: str | None = None,
    status: str | None = None,
    result_status: str | None = None,
    cwd: str | None = None,
    visible_text: str | None = None,
    exit_code: int | None = None,
    tool_call_runtime_started: bool = False,
    runtime_started: bool = False,
    extra_source_ref: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct one homogeneous ``events.jsonl`` row."""
    source_ref: dict[str, Any] = {
        "actor": actor,
        "host": host,
        "native_line": native_line,
    }
    if extra_source_ref:
        source_ref.update(extra_source_ref)

    resolved_pre = (
        pre_compression_content
        if isinstance(pre_compression_content, str) and pre_compression_content
        else (content if isinstance(content, str) and content else None)
    )
    row: dict[str, Any] = {
        "event_id": event_id,
        "trace_id": trace_id,
        "order_key": [seq_major, seq_minor],
        "kind": kind,
        "pre_compression": True,
        "source_ref": source_ref,
    }
    if resolved_pre is not None:
        row["pre_compression_content"] = resolved_pre
    if role is not None:
        row["role"] = role
    if origin is not None:
        row["origin"] = origin
    if content is not None:
        row["content"] = content
    if call_id is not None:
        row["call_id"] = call_id
    if original_call_id is not None:
        row["original_call_id"] = original_call_id
    if tool_name_raw is not None:
        row["tool_name_raw"] = tool_name_raw
    if arguments is not None:
        row["arguments"] = arguments
    if arguments_raw is not None:
        row["arguments_raw"] = arguments_raw
    if argument_status is not None:
        row["argument_status"] = argument_status
    if status is not None:
        row["status"] = status
    if result_status is not None:
        row["result_status"] = result_status
    if cwd is not None:
        row["cwd"] = cwd
    if visible_text is not None:
        row["visible_text"] = visible_text
    if type(exit_code) is int:
        row["exit_code"] = exit_code
    if tool_call_runtime_started is True:
        row["tool_call_runtime_started"] = True
    if runtime_started is True:
        row["runtime_started"] = True
    return row


def build_physical_request_row(
    *,
    run_id: str,
    actor_id: str,
    request_id: str,
    attempt_no: int,
    role: UsageRole | str,
    model_id: str,
    price_version: str,
    status: str = "ok",
    input_tokens: int | None,
    output_tokens: int | None,
    cache_read_tokens: int | None,
    cache_write_tokens: int | None,
    input_includes_cache: bool,
    read_applicable: bool,
    write_applicable: bool,
    provider_request_id: str | None = None,
    latency_ms: float | None = None,
    revision: int = 1,
    lifecycle: str = "terminal",
) -> dict[str, Any]:
    """Construct one homogeneous ``physical_requests.jsonl`` row."""
    role_val = role.value if isinstance(role, UsageRole) else str(role)
    attempt_id_str = make_attempt_id(run_id, actor_id, request_id, attempt_no)
    row: dict[str, Any] = {
        "attempt_id": attempt_id_str,
        "role": role_val,
        "model_id": model_id,
        "model_revision": model_id,
        "price_version": price_version,
        "revision": revision,
        "lifecycle": lifecycle,
        "status": status,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_tokens": cache_read_tokens,
            "cache_write_tokens": cache_write_tokens,
            "input_includes_cache": input_includes_cache,
            "read_applicable": read_applicable,
            "write_applicable": write_applicable,
        },
    }
    if provider_request_id is not None:
        row["provider_request_id"] = provider_request_id
    if latency_ms is not None:
        row["latency_ms"] = latency_ms
    return row


def _is_non_executed_denied_result(ev: Mapping[str, Any]) -> bool:
    """Return True when a native tool_result reflects a pre-execution denial."""
    status = str(ev.get("status") or "").strip().casefold()
    if status in {"denied", "blocked", "cancelled", "unstarted"}:
        return True
    if status == "error":
        text = str(
            ev.get("content") or ev.get("pre_compression_content") or ""
        ).casefold()
        return any(
            marker in text
            for marker in (
                "hook error",
                "not executed",
                "pretooluse",
                "permission denied",
                "action was not executed",
                "blocked by hook",
            )
        )
    return False


def apply_denied_attempts(
    events: list[dict[str, Any]],
    denied_attempts: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], ...]:
    """Reconcile pre-execution denials onto native events without inventing executions."""
    executed_call_ids = {
        str(ev["call_id"])
        for ev in events
        if ev.get("kind") == "tool_result"
        and isinstance(ev.get("call_id"), str)
        and ev.get("call_id")
        and not _is_non_executed_denied_result(ev)
    }
    denied_call_ids: set[str] = set()
    for row in denied_attempts:
        if row.get("denied_before_start", True) is not True:
            continue
        for key in ("call_id", "original_call_id"):
            val = row.get(key)
            if isinstance(val, str) and val and val not in executed_call_ids:
                denied_call_ids.add(val)

    reconciled: list[dict[str, Any]] = []
    for ev in events:
        copied = dict(ev)
        cid = copied.get("call_id")
        if isinstance(cid, str) and cid in denied_call_ids:
            copied["denied_before_start"] = True
            if copied.get("kind") == "tool_result":
                copied["status"] = "denied"
                copied["result_status"] = "denied"
        reconciled.append(copied)
    return tuple(reconciled)


def _serialize_attempt_key(raw: object) -> str:
    if isinstance(raw, (list, tuple)):
        return json.dumps(list(raw), separators=(",", ":"), ensure_ascii=False)
    return str(raw or "")


def merge_tool_overhead_requests(
    host_requests: Sequence[Mapping[str, Any]],
    tool_overhead_requests: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], ...]:
    """Merge bucket S tool-overhead requests onto host bucket M requests."""
    merged: list[dict[str, Any]] = [dict(r) for r in host_requests]
    seen_keys: set[tuple[str, int]] = set()
    for r in merged:
        aid = _serialize_attempt_key(r.get("attempt_id"))
        rev = int(r.get("revision") if r.get("revision") is not None else 1)
        seen_keys.add((aid, rev))

    for row in tool_overhead_requests:
        copied = dict(row)
        aid = _serialize_attempt_key(copied.get("attempt_id"))
        copied["attempt_id"] = aid
        rev = int(copied.get("revision") if copied.get("revision") is not None else 1)
        key = (aid, rev)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        merged.append(copied)
    return tuple(merged)


# ---------------------------------------------------------------------------
# Claude Code (2.1.335.0)
# ---------------------------------------------------------------------------


def _claude_actor_and_role(
    row: Mapping[str, Any], path: Path
) -> tuple[str, UsageRole]:
    subtype = _non_blank(row.get("subtype"))
    if row.get("type") == "summary" or row.get("isCompactSummary") is True or subtype == "compact_boundary":
        return "compaction", UsageRole.COMPACTION
    if subtype == "title" or row.get("type") == "title":
        return "title", UsageRole.TITLE
    is_sidechain = row.get("isSidechain") is True or path.parent.name == "subagents"
    agent_id = _non_blank(row.get("agentId")) or _non_blank(row.get("agent_id"))
    if is_sidechain or agent_id is not None:
        return agent_id or path.stem, UsageRole.SUBAGENT
    return "main", UsageRole.MAIN_AGENT


def _claude_usage_fields(
    usage: Mapping[str, Any], warnings: list[str]
) -> tuple[int | None, int | None, int | None, int | None]:
    in_tok = non_neg_int(usage.get("input_tokens"))
    read_tok = non_neg_int(usage.get("cache_read_input_tokens"))
    write_tok = non_neg_int(usage.get("cache_creation_input_tokens"))
    out_tok = non_neg_int(usage.get("output_tokens"))
    breakdown = usage.get("cache_creation")
    if isinstance(breakdown, Mapping):
        m5 = non_neg_int(breakdown.get("ephemeral_5m_input_tokens"))
        h1 = non_neg_int(breakdown.get("ephemeral_1h_input_tokens"))
        if m5 is not None and h1 is not None:
            split_sum = m5 + h1
            if write_tok is None:
                write_tok = split_sum
            elif write_tok != split_sum:
                warnings.append("claude_cache_write_detail_mismatch")
    return in_tok, read_tok, write_tok, out_tok


def _claude_hook_denial_meta(
    row: Mapping[str, Any], tool_use_id: str
) -> Mapping[str, Any] | None:
    """Return the matching ``tool_result_meta`` entry iff Claude proved a hook denial."""
    raw_meta = row.get("tool_result_meta")
    if not isinstance(raw_meta, list) or not tool_use_id:
        return None
    for item in raw_meta:
        if not isinstance(item, Mapping):
            continue
        if _non_blank(item.get("id")) != tool_use_id:
            continue
        refused_by = str(item.get("refused_by") or "").strip().casefold()
        if refused_by == "hook":
            return item
        pdec = item.get("permission_decision")
        if isinstance(pdec, Mapping):
            decision = str(pdec.get("decision") or "").strip().casefold()
            source = str(pdec.get("source") or "").strip().casefold()
            if decision in {"reject", "deny"} and source == "hook":
                return item
    return None


def _apply_claude_hook_denial_meta(
    ev: dict[str, Any], hook_meta: Mapping[str, Any]
) -> None:
    ev["status"] = "denied"
    ev["result_status"] = "denied"
    ev["denied_before_start"] = True
    ev["confirmed_unstarted"] = True
    ev["executed"] = False
    ev["permission_decision"] = "deny"
    ev["refused_by"] = "hook"
    non_exec_kind = _non_blank(hook_meta.get("non_execution_kind"))
    if non_exec_kind is not None:
        ev["non_execution_kind"] = non_exec_kind


def convert_claude_native_logs(
    *,
    run_id: str,
    model_revision: str,
    price_version: str,
    stream_json_path: Path | None = None,
    session_jsonl_paths: Sequence[Path] = (),
    denied_attempts: Sequence[Mapping[str, Any]] = (),
    initial_prompt: str | None = None,
    default_cwd: str | None = None,
) -> ConvertedRunTelemetry:
    """Convert Claude Code stream-json + session jsonl logs to homogeneous telemetry."""
    del initial_prompt, default_cwd
    warnings: list[str] = []
    tagged_paths: list[tuple[Path, bool]] = []
    seen_path_set: set[Path] = set()
    main_session_paths = [
        p
        for p in session_jsonl_paths
        if p.parent.name != "subagents" and "subagent" not in p.name.lower()
    ]
    subagent_session_paths = [
        p for p in session_jsonl_paths if p not in main_session_paths
    ]
    # Main session JSONL is primary source; stream-json only fills missing items; subagents follow.
    for p in main_session_paths:
        if p not in seen_path_set:
            seen_path_set.add(p)
            tagged_paths.append((p, True))
    if stream_json_path is not None and stream_json_path not in seen_path_set:
        seen_path_set.add(stream_json_path)
        tagged_paths.append((stream_json_path, not bool(main_session_paths)))
    for p in subagent_session_paths:
        if p not in seen_path_set:
            seen_path_set.add(p)
            tagged_paths.append((p, True))

    detected_session_id = ""
    # Preserve insertion order for streaming assistant snapshots keyed by (actor, msg_key)
    assistant_snapshots: dict[tuple[str, str], dict[str, Any]] = {}
    seen_tool_result_rows: dict[tuple[str, str], dict[str, Any]] = {}
    seen_event_uuids: set[tuple[str, str]] = set()
    primary_user_text_rem: dict[tuple[str, str], int] = {}
    primary_compaction_rem: dict[tuple[str, str], int] = {}
    ordered_items: list[tuple[str, Any]] = []
    seq_counter = 0

    for path, is_primary in tagged_paths:
        for lineno, row in read_ndjson_records(path, warnings):
            sid = _non_blank(row.get("session_id")) or _non_blank(row.get("sessionId"))
            if sid and not detected_session_id:
                detected_session_id = sid
            actor, role = _claude_actor_and_role(row, path)
            rtype = row.get("type")
            msg = row.get("message") if isinstance(row.get("message"), Mapping) else row
            row_uuid = _non_blank(row.get("uuid")) or (
                _non_blank(msg.get("id")) if isinstance(msg, Mapping) else None
            )

            if rtype == "summary" or row.get("isCompactSummary") is True or row.get("subtype") == "compact_boundary":
                pre_txt = (
                    row.get("pre_compression_content")
                    or row.get("summary")
                    or _text_from_content(msg.get("content") if isinstance(msg, Mapping) else None)
                    or ""
                )
                comp_fp = (actor, str(pre_txt))
                if row_uuid is not None:
                    ukey = (actor, f"comp:{row_uuid}")
                    if ukey in seen_event_uuids:
                        continue
                    seen_event_uuids.add(ukey)
                if is_primary:
                    primary_compaction_rem[comp_fp] = primary_compaction_rem.get(comp_fp, 0) + 1
                elif primary_compaction_rem.get(comp_fp, 0) > 0:
                    primary_compaction_rem[comp_fp] -= 1
                    continue
                seq_counter += 1
                ordered_items.append(
                    (
                        "event",
                        build_event_row(
                            event_id=f"cl-comp-{seq_counter}",
                            trace_id=sid or run_id,
                            seq_major=seq_counter,
                            kind="compaction",
                            host="claude",
                            actor=actor,
                            native_line=lineno,
                            role="system",
                            origin="compaction",
                            content=str(row.get("summary") or pre_txt),
                            pre_compression_content=str(pre_txt),
                        ),
                    )
                )
                continue

            if rtype == "assistant" and isinstance(msg, Mapping):
                msg_key = (
                    _non_blank(msg.get("id"))
                    or _non_blank(row.get("requestId"))
                    or f"line-{path.name}-{lineno}"
                )
                dedup_key = (actor, msg_key)
                prev = assistant_snapshots.get(dedup_key)
                # Merge content blocks preserving tool_use ids & final usage/stop_reason
                merged_blocks: list[dict[str, Any]] = []
                seen_tool_ids: set[str] = set()
                if prev is not None:
                    for blk in prev.get("blocks", ()):
                        if isinstance(blk, Mapping) and blk.get("type") == "tool_use":
                            tid = _non_blank(blk.get("id"))
                            if tid:
                                seen_tool_ids.add(tid)
                        merged_blocks.append(dict(blk))
                raw_content = msg.get("content")
                if isinstance(raw_content, list):
                    # Replace text blocks with latest snapshot's text, merge new tool_use
                    merged_blocks = [
                        b for b in merged_blocks if b.get("type") == "tool_use"
                    ]
                    for blk in raw_content:
                        if not isinstance(blk, Mapping):
                            continue
                        if blk.get("type") == "tool_use":
                            tid = _non_blank(blk.get("id"))
                            if tid and tid in seen_tool_ids:
                                continue
                            if tid:
                                seen_tool_ids.add(tid)
                            merged_blocks.append(dict(blk))
                        else:
                            merged_blocks.append(dict(blk))

                entry = {
                    "actor": actor,
                    "role": role,
                    "msg_key": msg_key,
                    "request_id": _non_blank(row.get("requestId")) or msg_key,
                    "session_id": sid or detected_session_id or run_id,
                    "lineno": lineno,
                    "cwd": _non_blank(row.get("cwd")),
                    "model": _non_blank(msg.get("model")) or model_revision,
                    "stop_reason": msg.get("stop_reason"),
                    "usage": msg.get("usage") if isinstance(msg.get("usage"), Mapping) else {},
                    "blocks": merged_blocks,
                }
                if prev is None:
                    ordered_items.append(("assistant", dedup_key))
                assistant_snapshots[dedup_key] = entry
                continue

            if rtype == "user" and isinstance(msg, Mapping):
                raw_content = msg.get("content")
                cwd = _non_blank(row.get("cwd"))
                if isinstance(raw_content, list):
                    for idx, blk in enumerate(raw_content):
                        if not isinstance(blk, Mapping):
                            continue
                        if blk.get("type") == "tool_result":
                            tid = _non_blank(blk.get("tool_use_id")) or f"tu-{seq_counter + 1}"
                            tr_key = (actor, tid)
                            is_err = blk.get("is_error") is True
                            if tr_key in seen_tool_result_rows:
                                existing = seen_tool_result_rows[tr_key]
                                if is_err and existing.get("status") == "error":
                                    hook_meta = _claude_hook_denial_meta(row, tid)
                                    if hook_meta is not None:
                                        _apply_claude_hook_denial_meta(existing, hook_meta)
                                continue
                            seq_counter += 1
                            is_trunc = blk.get("is_truncated") is True or blk.get("truncated") is True
                            txt = _text_from_content(blk.get("content"))
                            ev = build_event_row(
                                event_id=f"cl-tr-{tid}-{seq_counter}",
                                trace_id=sid or run_id,
                                seq_major=seq_counter,
                                seq_minor=idx,
                                kind="tool_result",
                                host="claude",
                                actor=actor,
                                native_line=lineno,
                                role="tool",
                                origin="tool",
                                content=txt,
                                pre_compression_content=txt,
                                call_id=tid,
                                status="error" if is_err else "success",
                                result_status=(
                                    "error"
                                    if is_err
                                    else ("truncated" if is_trunc else "complete")
                                ),
                                cwd=cwd,
                            )
                            if is_err:
                                hook_meta = _claude_hook_denial_meta(row, tid)
                                if hook_meta is not None:
                                    _apply_claude_hook_denial_meta(ev, hook_meta)
                            seen_tool_result_rows[tr_key] = ev
                            ordered_items.append(("event", ev))
                        elif blk.get("type") == "text":
                            txt = _text_from_content(blk)
                            if txt:
                                user_fp = (actor, txt)
                                if row_uuid is not None:
                                    ukey = (actor, f"usr:{row_uuid}:{idx}")
                                    if ukey in seen_event_uuids:
                                        continue
                                    seen_event_uuids.add(ukey)
                                if is_primary:
                                    primary_user_text_rem[user_fp] = primary_user_text_rem.get(user_fp, 0) + 1
                                elif primary_user_text_rem.get(user_fp, 0) > 0:
                                    primary_user_text_rem[user_fp] -= 1
                                    continue
                                seq_counter += 1
                                ordered_items.append(
                                    (
                                        "event",
                                        build_event_row(
                                            event_id=f"cl-usr-{seq_counter}",
                                            trace_id=sid or run_id,
                                            seq_major=seq_counter,
                                            seq_minor=idx,
                                            kind="message",
                                            host="claude",
                                            actor=actor,
                                            native_line=lineno,
                                            role="user",
                                            origin="human",
                                            content=txt,
                                            pre_compression_content=txt,
                                            cwd=cwd,
                                        ),
                                    )
                                )
                elif isinstance(raw_content, str) and raw_content.strip():
                    user_fp = (actor, raw_content)
                    if row_uuid is not None:
                        ukey = (actor, f"usr:{row_uuid}")
                        if ukey in seen_event_uuids:
                            continue
                        seen_event_uuids.add(ukey)
                    if is_primary:
                        primary_user_text_rem[user_fp] = primary_user_text_rem.get(user_fp, 0) + 1
                    elif primary_user_text_rem.get(user_fp, 0) > 0:
                        primary_user_text_rem[user_fp] -= 1
                        continue
                    seq_counter += 1
                    ordered_items.append(
                        (
                            "event",
                            build_event_row(
                                event_id=f"cl-usr-{seq_counter}",
                                trace_id=sid or run_id,
                                seq_major=seq_counter,
                                kind="message",
                                host="claude",
                                actor=actor,
                                native_line=lineno,
                                role="user",
                                origin="human",
                                content=raw_content,
                                pre_compression_content=raw_content,
                                cwd=cwd,
                            ),
                        )
                    )

    session_id = detected_session_id or run_id
    events: list[dict[str, Any]] = []
    physical_requests: list[dict[str, Any]] = []
    final_response_text = ""
    order_seq = 0
    attempt_counters: dict[tuple[str, str], int] = {}

    for item_kind, payload in ordered_items:
        if item_kind == "event":
            order_seq += 1
            ev = dict(payload)
            ev["trace_id"] = session_id
            ev["order_key"] = [order_seq, 0]
            events.append(ev)
            continue

        snap = assistant_snapshots[payload]
        actor = snap["actor"]
        role: UsageRole = snap["role"]
        req_id = snap["request_id"]
        attempt_counters[(actor, req_id)] = attempt_counters.get((actor, req_id), 0) + 1
        attempt_no = attempt_counters[(actor, req_id)]

        usage = snap["usage"]
        in_tok, read_tok, write_tok, out_tok = _claude_usage_fields(usage, warnings)
        physical_requests.append(
            build_physical_request_row(
                run_id=run_id,
                actor_id=actor,
                request_id=req_id,
                attempt_no=attempt_no,
                role=role,
                model_id=snap["model"],
                price_version=price_version,
                status="ok",
                input_tokens=in_tok,
                output_tokens=out_tok,
                cache_read_tokens=read_tok,
                cache_write_tokens=write_tok,
                input_includes_cache=False,
                read_applicable=True,
                write_applicable=True,
                provider_request_id=req_id,
            )
        )

        text_parts: list[str] = []
        for idx, blk in enumerate(snap["blocks"]):
            if blk.get("type") == "text":
                t = blk.get("text")
                if isinstance(t, str) and t:
                    text_parts.append(t)
            elif blk.get("type") == "tool_use":
                order_seq += 1
                tid = _non_blank(blk.get("id")) or f"tu-{order_seq}"
                tname = _non_blank(blk.get("name")) or "unknown"
                args_dict, args_raw, arg_status = parse_json_arguments(blk.get("input"))
                events.append(
                    build_event_row(
                        event_id=f"cl-tc-{tid}",
                        trace_id=session_id,
                        seq_major=order_seq,
                        seq_minor=idx,
                        kind="tool_call",
                        host="claude",
                        actor=actor,
                        native_line=snap["lineno"],
                        role="assistant",
                        origin="assistant",
                        call_id=tid,
                        tool_name_raw=tname,
                        arguments=args_dict,
                        arguments_raw=args_raw,
                        argument_status=arg_status,
                        cwd=snap["cwd"],
                    )
                )
        combined_text = "\n".join(text_parts).strip()
        if combined_text:
            order_seq += 1
            events.append(
                build_event_row(
                    event_id=f"cl-asst-{snap['msg_key']}",
                    trace_id=session_id,
                    seq_major=order_seq,
                    kind="message",
                    host="claude",
                    actor=actor,
                    native_line=snap["lineno"],
                    role="assistant",
                    origin="assistant" if role == UsageRole.MAIN_AGENT else "subagent",
                    content=combined_text,
                    pre_compression_content=combined_text,
                    visible_text=combined_text,
                    cwd=snap["cwd"],
                )
            )
            if role == UsageRole.MAIN_AGENT:
                final_response_text = combined_text

    reconciled_events = apply_denied_attempts(events, denied_attempts)
    return ConvertedRunTelemetry(
        host="claude",
        run_id=run_id,
        session_id=session_id,
        events=reconciled_events,
        physical_requests=tuple(physical_requests),
        final_response_text=final_response_text,
        conversion_warnings=tuple(warnings),
    )


# ---------------------------------------------------------------------------
# Codex CLI (0.160.0)
# ---------------------------------------------------------------------------


def _codex_message_ids(
    payload: Mapping[str, Any], row: Mapping[str, Any]
) -> set[str]:
    ids: set[str] = set()
    for source in (payload, row):
        if not isinstance(source, Mapping):
            continue
        for key in ("id", "item_id", "message_id", "event_id"):
            val = _non_blank(source.get(key))
            if val:
                ids.add(val)
    return ids


def _latest_main_assistant_content(
    events: Sequence[Mapping[str, Any]],
) -> str:
    latest = ""
    for ev in events:
        if ev.get("kind") != "message" or ev.get("role") != "assistant":
            continue
        source_ref = ev.get("source_ref")
        actor = (
            source_ref.get("actor")
            if isinstance(source_ref, Mapping)
            else None
        )
        if actor != "main":
            continue
        content = ev.get("content")
        if isinstance(content, str) and content:
            latest = content
    return latest


def convert_codex_native_logs(
    *,
    run_id: str,
    model_revision: str,
    price_version: str,
    exec_json_path: Path | None = None,
    rollout_jsonl_paths: Sequence[Path] = (),
    denied_attempts: Sequence[Mapping[str, Any]] = (),
    initial_prompt: str | None = None,
    default_cwd: str | None = None,
) -> ConvertedRunTelemetry:
    """Convert Codex ``exec --json`` and rollout ``.jsonl`` to homogeneous telemetry."""
    warnings: list[str] = []
    detected_session_id = ""
    eff_default_cwd: str | None = _non_blank(default_cwd)
    events: list[dict[str, Any]] = []
    physical_requests: list[dict[str, Any]] = []
    final_response_text = ""
    order_seq = 0
    seen_call_ids: set[str] = set()
    seen_result_ids: set[str] = set()
    has_user_message = False
    rollout_call_event_indices: dict[str, list[int]] = {}
    rollout_assistant_records: list[dict[str, Any]] = []

    # Track per-(session_id, actor_id) previous cumulative token usage tuple:
    # (input, cached_input, output, reasoning, cache_write)
    prev_cumulative: dict[
        tuple[str, str], tuple[int, int, int, int | None, int | None]
    ] = {}
    attempt_seq: dict[tuple[str, str], int] = {}
    rollout_usage_coverage: set[tuple[str, str]] = set()
    actor_primary_session: dict[str, str] = {}

    def _next_order() -> int:
        nonlocal order_seq
        order_seq += 1
        return order_seq

    def _rollout_request_id(actor_name: str, session_name: str, idx: int) -> str:
        primary = actor_primary_session.setdefault(actor_name, session_name)
        if session_name and primary != session_name:
            return f"codex-turn-{idx}-{session_name}"
        return f"codex-turn-{idx}"

    # 1. Process rollout jsonl files first (authoritative cumulative token_count + compaction)
    for rpath in rollout_jsonl_paths:
        actor_default = "main"
        rollout_rows = read_ndjson_records(rpath, warnings)
        file_session_id = ""
        for _meta_lineno, meta_row in rollout_rows:
            if meta_row.get("type") != "session_meta":
                continue
            meta_payload = (
                meta_row.get("payload")
                if isinstance(meta_row.get("payload"), Mapping)
                else meta_row
            )
            if not isinstance(meta_payload, Mapping):
                continue
            sid_val = _non_blank(meta_payload.get("id")) or _non_blank(
                meta_payload.get("session_id")
            )
            if sid_val:
                file_session_id = sid_val
                break
        for lineno, row in rollout_rows:
            rtype = row.get("type")
            payload = row.get("payload") if isinstance(row.get("payload"), Mapping) else row
            if rtype == "session_meta" and isinstance(payload, Mapping):
                sid = _non_blank(payload.get("id")) or _non_blank(payload.get("session_id"))
                if sid:
                    if not file_session_id:
                        file_session_id = sid
                    if not detected_session_id:
                        detected_session_id = sid
                cwd = _non_blank(payload.get("cwd"))
                if cwd and eff_default_cwd is None:
                    eff_default_cwd = cwd
                parent_id = _non_blank(payload.get("parent_id")) or _non_blank(payload.get("parent_session_id"))
                agent_id = _non_blank(payload.get("agent_id"))
                if agent_id:
                    actor_default = agent_id
                elif parent_id:
                    actor_default = f"subagent:{sid or rpath.stem}"
                continue

            actor = (
                _non_blank(payload.get("agent_id") if isinstance(payload, Mapping) else None)
                or _non_blank(row.get("agent_id"))
                or actor_default
            )
            role = (
                UsageRole.SUBAGENT
                if actor != "main"
                else UsageRole.MAIN_AGENT
            )

            if rtype == "compacted" and isinstance(payload, Mapping):
                pre_txt = (
                    payload.get("pre_compression_content")
                    or payload.get("original_content")
                    or payload.get("message")
                    or ""
                )
                if not isinstance(pre_txt, str) or not pre_txt.strip() or pre_txt == "[COMPRESSED]":
                    warnings.append("codex_compacted_missing_pre_compression_content")
                events.append(
                    build_event_row(
                        event_id=f"cx-comp-{_next_order()}",
                        trace_id=detected_session_id or run_id,
                        seq_major=order_seq,
                        kind="compaction",
                        host="codex",
                        actor="compaction",
                        native_line=lineno,
                        role="system",
                        origin="compaction",
                        content=str(payload.get("message") or pre_txt),
                        pre_compression_content=str(pre_txt),
                        cwd=eff_default_cwd,
                    )
                )
                continue

            if rtype == "event_msg" and isinstance(payload, Mapping):
                ptype = payload.get("type")
                if ptype == "token_count":
                    info = payload.get("info") if isinstance(payload.get("info"), Mapping) else {}
                    total_u = info.get("total_token_usage") if isinstance(info.get("total_token_usage"), Mapping) else None
                    last_u = info.get("last_token_usage") if isinstance(info.get("last_token_usage"), Mapping) else None
                    usage_key = (file_session_id or detected_session_id or "", actor)

                    def _append_unknown_codex_request() -> None:
                        attempt_seq[usage_key] = attempt_seq.get(usage_key, 0) + 1
                        idx_u = attempt_seq[usage_key]
                        physical_requests.append(
                            build_physical_request_row(
                                run_id=run_id,
                                actor_id=actor,
                                request_id=_rollout_request_id(
                                    actor, usage_key[0], idx_u
                                ),
                                attempt_no=1,
                                role=role,
                                model_id=model_revision,
                                price_version=price_version,
                                status="unknown",
                                input_tokens=None,
                                output_tokens=None,
                                cache_read_tokens=None,
                                cache_write_tokens=None,
                                input_includes_cache=True,
                                read_applicable=True,
                                write_applicable=False,
                            )
                        )

                    if total_u is None:
                        warnings.append(f"codex_missing_total_usage:{lineno}")
                        _append_unknown_codex_request()
                        continue
                    c_in = non_neg_int(total_u.get("input_tokens"))
                    c_cached = non_neg_int(total_u.get("cached_input_tokens"))
                    c_out = non_neg_int(total_u.get("output_tokens"))
                    c_reason = non_neg_int(total_u.get("reasoning_output_tokens"))
                    c_write = non_neg_int(total_u.get("cache_write_input_tokens"))
                    if c_in is None or c_out is None:
                        warnings.append(f"codex_incomplete_total_usage:{lineno}")
                        _append_unknown_codex_request()
                        continue
                    c_cached_eff = 0 if c_cached is None else c_cached
                    rollout_usage_coverage.add(usage_key)
                    prev = prev_cumulative.get(usage_key)
                    if prev is None:
                        d_in, d_cached, d_out = c_in, c_cached_eff, c_out
                        d_reason = c_reason
                        d_write = c_write
                        is_dup = (
                            d_in == 0
                            and d_cached == 0
                            and d_out == 0
                            and (d_reason in (None, 0))
                            and (d_write in (None, 0))
                        )
                        regressed = False
                    else:
                        p_in, p_cached, p_out, p_reason, p_write = prev
                        regressed = (
                            c_in < p_in
                            or c_cached_eff < p_cached
                            or c_out < p_out
                            or (c_reason is not None and p_reason is not None and c_reason < p_reason)
                            or (c_write is not None and p_write is not None and c_write < p_write)
                        )
                        if regressed:
                            warnings.append(f"codex_cumulative_rollback:{lineno}")
                            _append_unknown_codex_request()
                            continue
                        d_in = c_in - p_in
                        d_cached = c_cached_eff - p_cached
                        d_out = c_out - p_out
                        d_reason = (
                            (c_reason - p_reason)
                            if (c_reason is not None and p_reason is not None)
                            else c_reason
                        )
                        d_write = (
                            (c_write - p_write)
                            if (c_write is not None and p_write is not None)
                            else c_write
                        )
                        is_dup = (
                            d_in == 0
                            and d_cached == 0
                            and d_out == 0
                            and (d_reason is None or d_reason == 0)
                            and (d_write is None or d_write == 0)
                        )
                    if is_dup:
                        if prev is None:
                            prev_cumulative[usage_key] = (
                                c_in,
                                c_cached_eff,
                                c_out,
                                c_reason,
                                c_write,
                            )
                        continue
                    if last_u is not None:
                        l_in = non_neg_int(last_u.get("input_tokens"))
                        l_out = non_neg_int(last_u.get("output_tokens"))
                        l_cached = non_neg_int(last_u.get("cached_input_tokens"))
                        l_reason = non_neg_int(
                            last_u.get("reasoning_output_tokens")
                        )
                        l_write = non_neg_int(
                            last_u.get("cache_write_input_tokens")
                        )
                        last_mismatch = (
                            (l_in is not None and l_in != d_in)
                            or (l_out is not None and l_out != d_out)
                            or (
                                l_cached is not None
                                and l_cached != d_cached
                            )
                            or (
                                l_reason is not None
                                and d_reason is not None
                                and l_reason != d_reason
                            )
                            or (
                                l_write is not None
                                and d_write is not None
                                and l_write != d_write
                            )
                        )
                        if last_mismatch:
                            warnings.append(f"codex_delta_last_mismatch:{lineno}")
                            # The snapshot split disagrees with cumulative delta. Preserve
                            # this increment as an explicit gap instead of fabricating
                            # tokens from either side, and advance the cumulative baseline.
                            prev_cumulative[usage_key] = (
                                c_in,
                                c_cached_eff,
                                c_out,
                                c_reason,
                                c_write,
                            )
                            _append_unknown_codex_request()
                            continue
                    prev_cumulative[usage_key] = (c_in, c_cached_eff, c_out, c_reason, c_write)
                    if d_reason is not None and d_reason > d_out:
                        warnings.append(f"codex_reasoning_exceeds_output:{lineno}")
                    attempt_seq[usage_key] = attempt_seq.get(usage_key, 0) + 1
                    idx = attempt_seq[usage_key]
                    # Output already includes reasoning per OpenAI/Codex contract; never add reasoning again.
                    physical_requests.append(
                        build_physical_request_row(
                            run_id=run_id,
                            actor_id=actor,
                            request_id=_rollout_request_id(
                                actor, usage_key[0], idx
                            ),
                            attempt_no=1,
                            role=role,
                            model_id=model_revision,
                            price_version=price_version,
                            status="ok",
                            input_tokens=d_in,
                            output_tokens=d_out,
                            cache_read_tokens=c_cached if c_cached is None else d_cached,
                            cache_write_tokens=d_write,
                            input_includes_cache=True,
                            read_applicable=True,
                            write_applicable=(c_write is not None),
                        )
                    )
                elif ptype == "user_message":
                    txt = _text_from_content(payload.get("message") or payload.get("content"))
                    if txt:
                        has_user_message = True
                        events.append(
                            build_event_row(
                                event_id=f"cx-usr-{_next_order()}",
                                trace_id=detected_session_id or run_id,
                                seq_major=order_seq,
                                kind="message",
                                host="codex",
                                actor=actor,
                                native_line=lineno,
                                role="user",
                                origin="human",
                                content=txt,
                                pre_compression_content=txt,
                                cwd=eff_default_cwd,
                            )
                        )
                elif ptype == "agent_message":
                    txt = _text_from_content(payload.get("message") or payload.get("content"))
                    if txt:
                        ev_seq = _next_order()
                        ev_row = build_event_row(
                            event_id=f"cx-asst-{ev_seq}",
                            trace_id=detected_session_id or run_id,
                            seq_major=ev_seq,
                            kind="message",
                            host="codex",
                            actor=actor,
                            native_line=lineno,
                            role="assistant",
                            origin="assistant",
                            content=txt,
                            pre_compression_content=txt,
                            visible_text=txt,
                            cwd=eff_default_cwd,
                        )
                        ev_index = len(events)
                        events.append(ev_row)
                        if actor == "main":
                            msg_ids = _codex_message_ids(payload, row)
                            ev_id = ev_row.get("event_id")
                            if isinstance(ev_id, str) and ev_id:
                                msg_ids.add(ev_id)
                            rollout_assistant_records.append(
                                {
                                    "index": ev_index,
                                    "ids": msg_ids,
                                    "norm_text": _normalize_assistant_text(txt),
                                    "consumed": False,
                                }
                            )
                        if role == UsageRole.MAIN_AGENT:
                            final_response_text = txt
                continue

            if rtype == "response_item" and isinstance(payload, Mapping):
                itype = payload.get("type")
                if itype in {"function_call", "custom_tool_call", "local_shell_call"}:
                    cid = _non_blank(payload.get("call_id")) or _non_blank(payload.get("id")) or f"cx-call-{_next_order()}"
                    if cid not in seen_call_ids:
                        seen_call_ids.add(cid)
                        tname = _non_blank(payload.get("name")) or ("shell" if itype == "local_shell_call" else itype)
                        raw_args = payload.get("arguments") if "arguments" in payload else payload.get("input") or payload.get("action")
                        args_d, args_raw, arg_status = parse_json_arguments(raw_args)
                        events.append(
                            build_event_row(
                                event_id=f"cx-tc-{cid}",
                                trace_id=detected_session_id or run_id,
                                seq_major=_next_order(),
                                kind="tool_call",
                                host="codex",
                                actor=actor,
                                native_line=lineno,
                                role="assistant",
                                origin="assistant",
                                call_id=cid,
                                tool_name_raw=tname,
                                arguments=args_d,
                                arguments_raw=args_raw,
                                argument_status=arg_status,
                                cwd=eff_default_cwd,
                            )
                        )
                        rollout_call_event_indices.setdefault(cid, []).append(
                            len(events) - 1
                        )
                elif itype in {"function_call_output", "custom_tool_call_output"}:
                    cid = _non_blank(payload.get("call_id")) or _non_blank(payload.get("id"))
                    if cid and cid not in seen_result_ids:
                        seen_result_ids.add(cid)
                        txt = _text_from_content(payload.get("output"))
                        is_trunc = payload.get("truncated") is True or payload.get("is_truncated") is True
                        rollout_exit_raw = payload.get("exit_code")
                        if type(rollout_exit_raw) is not int:
                            rollout_exit_raw = row.get("exit_code")
                        rollout_exit_code = (
                            rollout_exit_raw if type(rollout_exit_raw) is int else None
                        )
                        events.append(
                            build_event_row(
                                event_id=f"cx-tr-{cid}",
                                trace_id=detected_session_id or run_id,
                                seq_major=_next_order(),
                                kind="tool_result",
                                host="codex",
                                actor=actor,
                                native_line=lineno,
                                role="tool",
                                origin="tool",
                                content=txt,
                                pre_compression_content=txt,
                                call_id=cid,
                                status="success",
                                result_status="truncated" if is_trunc else "complete",
                                cwd=eff_default_cwd,
                                exit_code=rollout_exit_code,
                                tool_call_runtime_started=(
                                    payload.get("tool_call_runtime_started") is True
                                    or row.get("tool_call_runtime_started") is True
                                ),
                                runtime_started=(
                                    payload.get("runtime_started") is True
                                    or row.get("runtime_started") is True
                                ),
                            )
                        )
                        rollout_call_event_indices.setdefault(cid, []).append(
                            len(events) - 1
                        )

    # 1b. Build 1-based turn spans over the rollout events so exec-only messages
    # are always placed within their own turn and never backfilled before an
    # earlier turn's user prompt.
    rollout_turn_spans: dict[int, tuple[int, int]] = {}
    rollout_turn_starts: list[int] = []
    for idx, ev in enumerate(events):
        if ev.get("kind") == "message" and ev.get("role") == "user":
            rollout_turn_starts.append(idx)
        elif ev.get("kind") == "turn_started":
            rollout_turn_starts.append(idx)
    for span_i, start_idx in enumerate(rollout_turn_starts, start=1):
        end_idx = (
            rollout_turn_starts[span_i]
            if span_i < len(rollout_turn_starts)
            else len(events)
        )
        rollout_turn_spans[span_i] = (start_idx, end_idx)

    # 2. Process exec --json stdout NDJSON (thread_id, fallback items if rollout lacks events, fallback usage)
    # Rollout token_count coverage is tracked per (session_id, actor_id) so one
    # actor's rollout usage never suppresses another actor's stdout usage, while
    # the same session/actor is never double-counted between rollout and stdout.
    has_rollout_events = any(
        ev.get("kind") in {"tool_call", "tool_result", "message"} for ev in events
    )
    rollout_event_count = len(events)
    exec_turn_idx = 0
    current_exec_thread = detected_session_id or "__default_thread__"
    prev_exec_cum_by_thread: dict[str, tuple[int, int, int, int | None, int | None]] = {}
    turn_steps = 0
    open_reasoning_step = False
    exec_turn_no = 0
    exec_item_order = 0
    seen_exec_item_ids: set[tuple[str | None, str]] = set()
    exec_rollout_anchors: list[tuple[int, int, int, int]] = []
    merged_message_candidates: list[dict[str, Any]] = []
    if exec_json_path is not None:
        for lineno, row in read_ndjson_records(exec_json_path, warnings):
            etype = row.get("type")
            if etype == "thread.started":
                tid = _non_blank(row.get("thread_id"))
                if tid:
                    current_exec_thread = tid
                    if not detected_session_id:
                        detected_session_id = tid
                continue
            if etype == "turn.started":
                exec_turn_no += 1
                turn_steps = 0
                open_reasoning_step = False
                continue
            if etype == "item.completed" and isinstance(row.get("item"), Mapping):
                item = row["item"]
                itype = item.get("type")
                exec_item_order += 1
                if itype == "reasoning":
                    turn_steps += 1
                    open_reasoning_step = True
                    continue
                if itype == "agent_message":
                    txt = _text_from_content(item.get("text"))
                    item_id = _non_blank(item.get("id"))
                    phase = _non_blank(item.get("phase"))
                    if item_id is not None and txt:
                        exec_item_key = (current_exec_thread, item_id)
                        if exec_item_key in seen_exec_item_ids:
                            continue
                        seen_exec_item_ids.add(exec_item_key)
                    if not open_reasoning_step:
                        turn_steps += 1
                    open_reasoning_step = False
                    if txt:
                        norm_txt = _normalize_assistant_text(txt)
                        matched_record: dict[str, Any] | None = None
                        if item_id is not None:
                            id_matches = [
                                rec
                                for rec in rollout_assistant_records
                                if not rec["consumed"] and item_id in rec["ids"]
                            ]
                            if len(id_matches) == 1:
                                matched_record = id_matches[0]
                        if matched_record is None:
                            turn_span = rollout_turn_spans.get(exec_turn_no)
                            for rec in rollout_assistant_records:
                                if rec["consumed"] or rec["norm_text"] != norm_txt:
                                    continue
                                if turn_span is not None and not (
                                    turn_span[0] <= rec["index"] < turn_span[1]
                                ):
                                    continue
                                matched_record = rec
                                break
                        if matched_record is not None:
                            matched_record["consumed"] = True
                            matched_idx = matched_record["index"]
                            exec_rollout_anchors.append(
                                (
                                    exec_turn_no,
                                    exec_item_order,
                                    matched_idx,
                                    matched_idx,
                                )
                            )
                            if phase is not None:
                                matched_ev = events[matched_idx]
                                source_ref = matched_ev.get("source_ref")
                                if isinstance(source_ref, dict):
                                    source_ref.setdefault("phase", phase)
                        elif has_rollout_events:
                            merged_message_candidates.append(
                                {
                                    "turn": exec_turn_no,
                                    "item_order": exec_item_order,
                                    "txt": txt,
                                    "item_id": item_id,
                                    "phase": phase,
                                    "lineno": lineno,
                                }
                            )
                        else:
                            events.append(
                                build_event_row(
                                    event_id=f"cx-exec-msg-{item_id or _next_order()}",
                                    trace_id=detected_session_id or run_id,
                                    seq_major=_next_order(),
                                    kind="message",
                                    host="codex",
                                    actor="main",
                                    native_line=lineno,
                                    role="assistant",
                                    origin="assistant",
                                    content=txt,
                                    pre_compression_content=txt,
                                    visible_text=txt,
                                    cwd=eff_default_cwd,
                                )
                            )
                            final_response_text = txt
                elif itype in {"command_execution", "mcp_tool_call", "file_change", "web_search"}:
                    if open_reasoning_step:
                        open_reasoning_step = False
                    else:
                        turn_steps += 1
                    item_cid = _non_blank(item.get("id"))
                    if item_cid is not None and item_cid in rollout_call_event_indices:
                        call_indices = rollout_call_event_indices[item_cid]
                        exec_rollout_anchors.append(
                            (
                                exec_turn_no,
                                exec_item_order,
                                min(call_indices),
                                max(call_indices),
                            )
                        )
                    if has_rollout_events:
                        continue
                    cid = item_cid or f"cx-item-{_next_order()}"
                    if cid not in seen_call_ids:
                        seen_call_ids.add(cid)
                        if itype == "command_execution":
                            tname = "shell_command"
                            raw_args: Any = {"command": item.get("command")}
                        elif itype == "web_search":
                            tname = _non_blank(item.get("tool")) or "web_search"
                            raw_args = (
                                item.get("arguments")
                                if isinstance(item.get("arguments"), Mapping)
                                else {"query": item.get("query") or item.get("action") or ""}
                            )
                        else:
                            tname = _non_blank(item.get("tool")) or str(itype)
                            raw_args = item.get("arguments") or item
                        args_d, args_raw, arg_status = parse_json_arguments(raw_args)
                        events.append(
                            build_event_row(
                                event_id=f"cx-exec-tc-{cid}",
                                trace_id=detected_session_id or run_id,
                                seq_major=_next_order(),
                                kind="tool_call",
                                host="codex",
                                actor="main",
                                native_line=lineno,
                                role="assistant",
                                origin="assistant",
                                call_id=cid,
                                tool_name_raw=tname,
                                arguments=args_d,
                                arguments_raw=args_raw,
                                argument_status=arg_status,
                                cwd=eff_default_cwd,
                            )
                        )
                    if cid not in seen_result_ids:
                        seen_result_ids.add(cid)
                        out_txt = _text_from_content(
                            item.get("aggregated_output")
                            or item.get("results")
                            or item.get("result")
                            or item.get("output")
                            or (item.get("query") if itype == "web_search" else None)
                        )
                        exit_code_raw = item.get("exit_code")
                        if type(exit_code_raw) is not int:
                            exit_code_raw = row.get("exit_code")
                        exit_code = (
                            exit_code_raw if type(exit_code_raw) is int else None
                        )
                        is_err = (
                            (exit_code is not None and exit_code != 0)
                            or item.get("is_error") is True
                        )
                        is_trunc = item.get("truncated") is True or item.get("is_truncated") is True
                        events.append(
                            build_event_row(
                                event_id=f"cx-exec-tr-{cid}",
                                trace_id=detected_session_id or run_id,
                                seq_major=_next_order(),
                                kind="tool_result",
                                host="codex",
                                actor="main",
                                native_line=lineno,
                                role="tool",
                                origin="tool",
                                content=out_txt,
                                pre_compression_content=out_txt,
                                call_id=cid,
                                status="error" if is_err else "success",
                                result_status=(
                                    "error"
                                    if is_err
                                    else ("truncated" if is_trunc else "complete")
                                ),
                                cwd=eff_default_cwd,
                                exit_code=exit_code,
                                tool_call_runtime_started=(
                                    item.get("tool_call_runtime_started") is True
                                    or row.get("tool_call_runtime_started") is True
                                ),
                                runtime_started=(
                                    item.get("runtime_started") is True
                                    or row.get("runtime_started") is True
                                ),
                            )
                        )
            elif etype == "turn.completed":
                stdout_usage_key = (current_exec_thread, "main")
                if (
                    isinstance(row.get("usage"), Mapping)
                    and stdout_usage_key not in rollout_usage_coverage
                ):
                    u = row["usage"]
                    in_tok = non_neg_int(u.get("input_tokens"))
                    cached_tok = non_neg_int(u.get("cached_input_tokens"))
                    out_tok = non_neg_int(u.get("output_tokens"))
                    reason_tok = non_neg_int(u.get("reasoning_output_tokens"))
                    write_tok = non_neg_int(u.get("cache_write_input_tokens"))
                    cached_eff = 0 if cached_tok is None else cached_tok
                    prev_ex = prev_exec_cum_by_thread.get(current_exec_thread)
                    is_dup = False
                    if prev_ex is not None and in_tok is not None and out_tok is not None:
                        p_in, p_cached, p_out, p_reason, p_write = prev_ex
                        monotonic = (
                            in_tok >= p_in
                            and cached_eff >= p_cached
                            and out_tok >= p_out
                            and (reason_tok is None or p_reason is None or reason_tok >= p_reason)
                            and (write_tok is None or p_write is None or write_tok >= p_write)
                        )
                        if monotonic:
                            d_in = in_tok - p_in
                            d_cached = cached_eff - p_cached
                            d_out = out_tok - p_out
                            d_write = (
                                (write_tok - p_write)
                                if (write_tok is not None and p_write is not None)
                                else write_tok
                            )
                            is_dup = (
                                d_in == 0
                                and d_cached == 0
                                and d_out == 0
                                and (d_write is None or d_write == 0)
                            )
                        else:
                            d_in, d_cached, d_out, d_write = in_tok, cached_eff, out_tok, write_tok
                    else:
                        d_in, d_cached, d_out, d_write = in_tok, cached_eff, out_tok, write_tok
                    if in_tok is not None and out_tok is not None:
                        prev_exec_cum_by_thread[current_exec_thread] = (
                            in_tok,
                            cached_eff,
                            out_tok,
                            reason_tok,
                            write_tok,
                        )
                    if not is_dup:
                        exec_turn_idx += 1
                        steps_for_turn = max(1, turn_steps)
                        if steps_for_turn > 1:
                            warnings.append("codex_exec_usage_turn_level_split_to_steps")
                        for step_i in range(1, steps_for_turn):
                            physical_requests.append(
                                build_physical_request_row(
                                    run_id=run_id,
                                    actor_id="main",
                                    request_id=f"codex-exec-turn-{exec_turn_idx}-step-{step_i}",
                                    attempt_no=1,
                                    role=UsageRole.MAIN_AGENT,
                                    model_id=model_revision,
                                    price_version=price_version,
                                    status="ok",
                                    input_tokens=0 if in_tok is not None else None,
                                    output_tokens=0 if out_tok is not None else None,
                                    cache_read_tokens=None if cached_tok is None else 0,
                                    cache_write_tokens=None,
                                    input_includes_cache=True,
                                    read_applicable=True,
                                    write_applicable=False,
                                )
                            )
                        physical_requests.append(
                            build_physical_request_row(
                                run_id=run_id,
                                actor_id="main",
                                request_id=(
                                    f"codex-exec-turn-{exec_turn_idx}"
                                    if steps_for_turn == 1
                                    else f"codex-exec-turn-{exec_turn_idx}-step-{steps_for_turn}"
                                ),
                                attempt_no=1,
                                role=UsageRole.MAIN_AGENT,
                                model_id=model_revision,
                                price_version=price_version,
                                status="ok",
                                input_tokens=d_in,
                                output_tokens=d_out,
                                cache_read_tokens=None if cached_tok is None else d_cached,
                                cache_write_tokens=d_write,
                                input_includes_cache=True,
                                read_applicable=True,
                                write_applicable=(write_tok is not None),
                            )
                        )
                turn_steps = 0
                open_reasoning_step = False

    if merged_message_candidates:
        def _resolve_anchor_boundary(turn_no: int, item_order: int) -> int:
            span = rollout_turn_spans.get(turn_no)
            if span is not None:
                start_idx, end_idx = span
                same_turn = [
                    anchor
                    for anchor in exec_rollout_anchors
                    if anchor[0] == turn_no
                    and start_idx <= anchor[2]
                    and anchor[3] < end_idx
                ]
                preceding_same_turn = [
                    anchor for anchor in same_turn if anchor[1] < item_order
                ]
                if preceding_same_turn:
                    last = max(preceding_same_turn, key=lambda a: (a[1], a[3]))
                    return min(last[3] + 1, end_idx)
                following_same_turn = [
                    anchor for anchor in same_turn if anchor[1] > item_order
                ]
                if following_same_turn:
                    first = min(following_same_turn, key=lambda a: a[1])
                    return max(start_idx + 1, min(first[2], end_idx))
                return end_idx
            if len(rollout_turn_spans) < turn_no:
                return rollout_event_count
            preceding_same_turn = [
                anchor
                for anchor in exec_rollout_anchors
                if anchor[0] == turn_no and anchor[1] < item_order
            ]
            if preceding_same_turn:
                last = max(preceding_same_turn, key=lambda a: (a[1], a[3]))
                return min(last[3] + 1, rollout_event_count)
            following_same_turn = [
                anchor
                for anchor in exec_rollout_anchors
                if anchor[0] == turn_no and anchor[1] > item_order
            ]
            if following_same_turn:
                first = min(following_same_turn, key=lambda a: a[1])
                return max(0, min(first[2], rollout_event_count))
            return rollout_event_count

        boundary_inserts: dict[int, list[tuple[int, dict[str, Any]]]] = {}
        for cand in merged_message_candidates:
            boundary = _resolve_anchor_boundary(cand["turn"], cand["item_order"])
            extra_source_ref: dict[str, Any] = {
                "source": "codex_exec_json_merged",
            }
            if cand["item_id"] is not None:
                extra_source_ref["item_id"] = cand["item_id"]
            if cand["phase"] is not None:
                extra_source_ref["phase"] = cand["phase"]
            merged_row = build_event_row(
                event_id=f"cx-exec-msg-{cand['item_id'] or _next_order()}",
                trace_id=detected_session_id or run_id,
                seq_major=_next_order(),
                kind="message",
                host="codex",
                actor="main",
                native_line=cand["lineno"],
                role="assistant",
                origin="assistant",
                content=cand["txt"],
                pre_compression_content=cand["txt"],
                visible_text=cand["txt"],
                cwd=eff_default_cwd,
                extra_source_ref=extra_source_ref,
            )
            boundary_inserts.setdefault(boundary, []).append(
                (cand["item_order"], merged_row)
            )
        rebuilt_events: list[dict[str, Any]] = []
        for boundary in range(rollout_event_count + 1):
            for _item_order, merged_row in sorted(
                boundary_inserts.get(boundary, []), key=lambda pair: pair[0]
            ):
                rebuilt_events.append(merged_row)
            if boundary < rollout_event_count:
                rebuilt_events.append(events[boundary])
        events = rebuilt_events

    session_id = detected_session_id or run_id
    if not has_user_message and isinstance(initial_prompt, str) and initial_prompt.strip():
        events.insert(
            0,
            build_event_row(
                event_id="cx-usr-initial",
                trace_id=session_id,
                seq_major=1,
                kind="message",
                host="codex",
                actor="main",
                native_line=0,
                role="user",
                origin="human",
                content=initial_prompt,
                pre_compression_content=initial_prompt,
                cwd=eff_default_cwd,
            ),
        )
    final_response_text = _latest_main_assistant_content(events)
    for idx, ev in enumerate(events, start=1):
        ev["trace_id"] = session_id
        ev["order_key"] = [idx, 0]
    reconciled_events = apply_denied_attempts(events, denied_attempts)
    return ConvertedRunTelemetry(
        host="codex",
        run_id=run_id,
        session_id=session_id,
        events=reconciled_events,
        physical_requests=tuple(physical_requests),
        final_response_text=final_response_text,
        conversion_warnings=tuple(warnings),
    )


def convert_host_native_logs(
    host: str,
    *,
    run_id: str,
    model_revision: str,
    price_version: str,
    primary_stream_path: Path | None = None,
    extra_log_paths: Sequence[Path] = (),
    denied_attempts: Sequence[Mapping[str, Any]] = (),
    tool_overhead_requests: Sequence[Mapping[str, Any]] = (),
    initial_prompt: str | None = None,
    default_cwd: str | None = None,
    timed_out: bool = False,
) -> ConvertedRunTelemetry:
    """Unified dispatcher for converting any of the 4 pinned host logs."""
    canonical = canonical_harness_name(host)
    if canonical == "claude":
        result = convert_claude_native_logs(
            run_id=run_id,
            model_revision=model_revision,
            price_version=price_version,
            stream_json_path=primary_stream_path,
            session_jsonl_paths=extra_log_paths,
            denied_attempts=denied_attempts,
            initial_prompt=initial_prompt,
            default_cwd=default_cwd,
        )
    elif canonical == "codex":
        result = convert_codex_native_logs(
            run_id=run_id,
            model_revision=model_revision,
            price_version=price_version,
            exec_json_path=primary_stream_path,
            rollout_jsonl_paths=extra_log_paths,
            denied_attempts=denied_attempts,
            initial_prompt=initial_prompt,
            default_cwd=default_cwd,
        )
    elif canonical in {"opencode", "dsh"}:
        from src.harness.native_log_converter_oss import (
            convert_dsh_native_logs,
            convert_opencode_native_logs,
        )

        if canonical == "opencode":
            result = convert_opencode_native_logs(
                run_id=run_id,
                model_revision=model_revision,
                price_version=price_version,
                stdout_json_path=primary_stream_path,
                session_export_paths=extra_log_paths,
                denied_attempts=denied_attempts,
                initial_prompt=initial_prompt,
                default_cwd=default_cwd,
                timed_out=timed_out,
            )
        else:
            result = convert_dsh_native_logs(
                run_id=run_id,
                model_revision=model_revision,
                price_version=price_version,
                headless_json_path=primary_stream_path,
                session_jsonl_paths=extra_log_paths,
                denied_attempts=denied_attempts,
                initial_prompt=initial_prompt,
                default_cwd=default_cwd,
            )
    else:
        raise ValueError(f"unsupported_host: {host!r}")

    if not tool_overhead_requests:
        return result
    merged_reqs = merge_tool_overhead_requests(
        result.physical_requests, tool_overhead_requests
    )
    return ConvertedRunTelemetry(
        host=result.host,
        run_id=result.run_id,
        session_id=result.session_id,
        events=result.events,
        physical_requests=merged_reqs,
        final_response_text=result.final_response_text,
        events_source=result.events_source,
        usage_source=result.usage_source,
        conversion_warnings=result.conversion_warnings,
    )
