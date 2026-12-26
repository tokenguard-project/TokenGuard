"""List traces whose tool calls repeat the calls of another trace.

A call is identified by ``(original_call_id, tool_name_raw, arguments_raw)``.
Calls without an ``original_call_id`` are never compared, because no stable
identity exists for them.  The module only restores the fact that two traces
share calls (and where their model texts stop matching); it decides nothing
about redundancy.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_CallIdentity = tuple[str, Any, Any]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"required JSONL file is missing: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path.name} line {line_number} is invalid JSON"
                ) from exc
            if not isinstance(row, dict):
                raise TypeError(f"{path.name} line {line_number} must be an object")
            rows.append(row)
    return rows


def _identity(row: dict[str, Any]) -> _CallIdentity:
    return (
        str(row["original_call_id"]),
        row.get("tool_name_raw"),
        row.get("arguments_raw"),
    )


def _load_calls(
    input_dirs: Sequence[Path],
) -> dict[str, list[dict[str, Any]]]:
    calls_by_trace: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for directory in input_dirs:
        for row in _read_jsonl(directory / "call_map.jsonl"):
            if not row.get("replayable") or not row.get("original_call_id"):
                continue
            calls_by_trace[str(row["trace_id"])].append(
                {
                    "call_id": str(row["call_id"]),
                    "identity": _identity(row),
                    "message_index": int(row.get("message_index") or 0),
                    "call_index": int(row.get("call_index") or 0),
                }
            )
    for calls in calls_by_trace.values():
        calls.sort(key=lambda call: (call["message_index"], call["call_index"]))
    return calls_by_trace


def _distinct_calls(calls: Sequence[dict[str, Any]]) -> dict[_CallIdentity, dict[str, Any]]:
    """Return one call per identity, keeping the first occurrence in call order."""

    distinct: dict[_CallIdentity, dict[str, Any]] = {}
    for call in calls:
        distinct.setdefault(call["identity"], call)
    return distinct


def _model_rows(
    input_dirs: Sequence[Path],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str], dict[str, str]]:
    units_by_trace: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    content_by_event: dict[str, str] = {}
    original_call_id_by_call: dict[str, str] = {}
    for directory in input_dirs:
        for row in _read_jsonl(directory / "unit_map.jsonl"):
            if row.get("unit_kind") == "model":
                units_by_trace[str(row["trace_id"])][str(row["call_id"])] = row
        for row in _read_jsonl(directory / "events.jsonl"):
            event_id = str(row["event_id"])
            content_by_event.setdefault(event_id, str(row.get("content") or ""))
        for row in _read_jsonl(directory / "call_map.jsonl"):
            original_call_id_by_call[str(row["call_id"])] = str(
                row.get("original_call_id") or ""
            )
    ordered: dict[str, list[dict[str, Any]]] = {}
    for trace_id, units in units_by_trace.items():
        ordered[trace_id] = sorted(
            units.values(), key=lambda row: int(row.get("message_index") or 0)
        )
    return ordered, content_by_event, original_call_id_by_call


def _model_fingerprint(
    unit: dict[str, Any],
    content_by_event: dict[str, str],
    original_call_id_by_call: dict[str, str],
) -> str:
    # Encode the two lists as JSON so that different splits of the same text never collide.
    texts = [
        content_by_event.get(str(event_id), "")
        for event_id in unit.get("event_ids") or ()
    ]
    call_ids = [
        original_call_id_by_call.get(str(call_id), "")
        for call_id in unit.get("tool_call_ids") or ()
    ]
    payload = json.dumps([texts, call_ids], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _model_pairs(
    copy_trace: str,
    original_trace: str,
    units_by_trace: dict[str, list[dict[str, Any]]],
    content_by_event: dict[str, str],
    original_call_id_by_call: dict[str, str],
) -> list[list[str]]:
    pairs: list[list[str]] = []
    copy_units = units_by_trace.get(copy_trace, [])
    original_units = units_by_trace.get(original_trace, [])
    for copy_unit, original_unit in zip(copy_units, original_units):
        if _model_fingerprint(
            copy_unit, content_by_event, original_call_id_by_call
        ) != _model_fingerprint(
            original_unit, content_by_event, original_call_id_by_call
        ):
            break
        pairs.append([str(copy_unit["call_id"]), str(original_unit["call_id"])])
    return pairs


def _is_prefix(
    first: dict[_CallIdentity, dict[str, Any]],
    second: dict[_CallIdentity, dict[str, Any]],
    shared: set[_CallIdentity],
) -> bool:
    count = len(shared)
    first_ids = list(first)[:count]
    second_ids = list(second)[:count]
    return set(first_ids) == shared and set(second_ids) == shared


def find_duplicates(input_dirs: Sequence[Path]) -> list[dict[str, Any]]:
    directories = [Path(directory) for directory in input_dirs]
    calls_by_trace = _load_calls(directories)
    order = sorted(
        calls_by_trace,
        key=lambda trace_id: (-len(calls_by_trace[trace_id]), trace_id),
    )
    distinct_by_trace = {
        trace_id: _distinct_calls(calls_by_trace[trace_id]) for trace_id in order
    }

    # The first trace in call-count/trace-id order owns an identity; every
    # later trace that repeats it is a copy of the owner.
    owner: dict[_CallIdentity, str] = {}
    for trace_id in order:
        for identity in distinct_by_trace[trace_id]:
            owner.setdefault(identity, trace_id)

    shared_by_pair: dict[tuple[str, str], set[_CallIdentity]] = defaultdict(set)
    for trace_id in order:
        for identity in distinct_by_trace[trace_id]:
            original_trace = owner[identity]
            if original_trace != trace_id:
                shared_by_pair[(trace_id, original_trace)].add(identity)

    pairs = sorted(shared_by_pair)
    units_by_trace: dict[str, list[dict[str, Any]]] = {}
    content_by_event: dict[str, str] = {}
    original_call_id_by_call: dict[str, str] = {}
    if pairs:
        units_by_trace, content_by_event, original_call_id_by_call = _model_rows(
            directories
        )

    rows: list[dict[str, Any]] = []
    for trace_id, original_trace in pairs:
        shared = shared_by_pair[(trace_id, original_trace)]
        copy_calls = distinct_by_trace[trace_id]
        original_calls = distinct_by_trace[original_trace]
        rows.append(
            {
                "trace_id": trace_id,
                "duplicate_of": original_trace,
                "shared_calls": len(shared),
                "trace_calls": len(calls_by_trace[trace_id]),
                "original_calls": len(calls_by_trace[original_trace]),
                "is_prefix": _is_prefix(copy_calls, original_calls, shared),
                "call_pairs": [
                    [copy_calls[identity]["call_id"], original_calls[identity]["call_id"]]
                    for identity in copy_calls
                    if identity in shared
                ],
                "model_pairs": _model_pairs(
                    trace_id,
                    original_trace,
                    units_by_trace,
                    content_by_event,
                    original_call_id_by_call,
                ),
            }
        )
    rows.sort(key=lambda row: (row["trace_id"], row["duplicate_of"]))
    return rows
