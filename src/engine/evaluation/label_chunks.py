"""Chunk normalized long sessions into annotation-sized blocks.

The table only restores where records sit: which segment and block each event
belongs to, which units fall into it, and which earlier calls and whole-session
user messages the annotation must carry. It makes no redundancy judgment and
does not render the annotation text.

Segmenting follows ``context_reset`` events, not ``context_trim`` (micro
compaction keeps no summary). Blocks are cut only between original records
(events sharing ``order_key[0]``), so one record never spans two blocks.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

_USER_MESSAGE_CLASSES = frozenset({"user_written", "user_action_report"})
_MESSAGE_CLIP = 3_000
_SYSTEM_CLIP = 1_200
_ARGUMENT_CLIP = 1_200
_RESULT_CLIP = 2_000


def _text(value: Any, limit: int) -> str:
    """Same clipping as the current annotation rendering (bj_prep2.py)."""

    value = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    value = (value or "").strip()
    return (
        value
        if len(value) <= limit
        else value[:limit] + f" …[cut, {len(value)} chars in all]"
    )


def rendered_chars(
    event: Mapping[str, Any], results: Mapping[str, Mapping[str, Any]]
) -> int:
    """Rendered characters (including the newline) of one event.

    A message is one line; a call is its request line plus, when recorded, the
    result line. Result, reset, trim and background events count zero.
    """

    kind = event.get("kind")
    order_key = event["order_key"]
    if kind == "message":
        role = event.get("role")
        body = event.get("visible_text") or event.get("content")
        line = (
            f"[m{int(order_key[0]):04d}] {str(role or '').upper()}: "
            + _text(body, _SYSTEM_CLIP if role == "system" else _MESSAGE_CLIP)
        )
        return len(line) + 1
    if kind == "tool_call":
        trace_id = str(event.get("trace_id") or "")
        call_id = str(event.get("call_id") or "")
        prefix = f"{trace_id}-"
        short = call_id[len(prefix):] if trace_id and call_id.startswith(prefix) else call_id
        arguments = event.get("arguments")
        if arguments is None:
            arguments = event.get("arguments_raw")
        total = (
            len(f"[{short}] TOOL {event.get('tool_name_raw')} " + _text(arguments, _ARGUMENT_CLIP))
            + 1
        )
        result = results.get(call_id)
        if result is not None:
            status = str(result.get("result_status") or result.get("status") or "")
            total += (
                len(
                    f"    RESULT ({status}): "
                    + _text(result.get("content"), _RESULT_CLIP)
                )
                + 1
            )
        return total
    return 0


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _resolve_root(
    trace_id: str,
    trace_rows: Mapping[str, Mapping[str, Any]],
    cache: dict[str, str],
) -> str:
    """The session a trace belongs to: its parent (subagent) then segment_of."""

    if trace_id in cache:
        return cache[trace_id]
    row = trace_rows.get(trace_id)
    if row is None:
        cache[trace_id] = trace_id
        return trace_id
    parent = row.get("parent_trace_id") or row.get("segment_of")
    if not parent:
        cache[trace_id] = trace_id
        return trace_id
    parent = str(parent)
    if parent not in trace_rows:
        raise ValueError(f"trace {trace_id!r} refers to unknown trace {parent!r}")
    cache[trace_id] = _resolve_root(parent, trace_rows, cache)
    return cache[trace_id]


def _session_user_messages(
    events_by_trace: Mapping[str, list[dict[str, Any]]],
    trace_rows: Mapping[str, Mapping[str, Any]],
    roots: Mapping[str, str],
) -> dict[str, list[str]]:
    ordered: dict[str, list[tuple[int, tuple[Any, ...], str]]] = defaultdict(list)
    for trace_id, events in events_by_trace.items():
        row = trace_rows.get(trace_id) or {}
        segment_index = int(row.get("segment_index") or 0)
        for event in events:
            source_ref = event.get("source_ref") or {}
            if (
                event.get("kind") == "message"
                and str(event.get("role") or "").casefold() == "user"
                and source_ref.get("message_class") in _USER_MESSAGE_CLASSES
            ):
                ordered[roots[trace_id]].append(
                    (
                        segment_index,
                        tuple(event["order_key"]),
                        str(event["event_id"]),
                    )
                )
    return {
        root: [event_id for _segment, _order, event_id in sorted(rows)]
        for root, rows in ordered.items()
    }


def _segments(events: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    """Split at ``context_reset``; the reset event itself belongs to no segment."""

    segments: dict[int, list[dict[str, Any]]] = defaultdict(list)
    segment = 0
    for event in events:
        if event.get("kind") == "context_reset":
            segment += 1
            continue
        segments[segment].append(event)
    return dict(segments)


def _records(events: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    records: list[list[dict[str, Any]]] = []
    current: int | None = None
    for event in events:
        index = int(event["order_key"][0])
        if index != current:
            records.append([])
            current = index
        records[-1].append(event)
    return records


def _limit_chunks(
    records: list[tuple[list[dict[str, Any]], int]], limit: int
) -> list[tuple[list[dict[str, Any]], int, bool]]:
    chunks: list[tuple[list[dict[str, Any]], int, bool]] = []
    current: list[dict[str, Any]] = []
    current_chars = 0
    for record, record_chars in records:
        if current and current_chars + record_chars > limit:
            chunks.append((current, current_chars, False))
            current, current_chars = [], 0
        if not current and record_chars > limit:
            chunks.append((record, record_chars, True))
            continue
        current.extend(record)
        current_chars += record_chars
    if current:
        chunks.append((current, current_chars, False))
    return chunks


def _parts_chunks(
    records: list[tuple[list[dict[str, Any]], int]], parts: int
) -> list[tuple[list[dict[str, Any]], int, bool]]:
    count = len(records)
    if not count:
        return []
    total = sum(chars for _record, chars in records)
    prefix: list[int] = []
    running = 0
    for _record, chars in records:
        running += chars
        prefix.append(running)

    boundaries: list[int] = []
    last = 0
    for k in range(1, parts):
        if last + 1 >= count:
            break
        # A boundary before record i sits after ``prefix[i - 1]`` characters.
        # Compare scaled distances so equal distances pick the earlier one.
        best = min(
            range(last + 1, count),
            key=lambda i: (
                abs(prefix[i - 1] * parts - k * total),
                prefix[i - 1],
                i,
            ),
        )
        boundaries.append(best)
        last = best

    cuts = [0, *boundaries, count]
    chunks: list[tuple[list[dict[str, Any]], int, bool]] = []
    for start, end in zip(cuts, cuts[1:]):
        selected = [
            event
            for record, _chars in records[start:end]
            for event in record
        ]
        chars = sum(chars for _record, chars in records[start:end])
        chunks.append((selected, chars, False))
    return chunks


def chunk_normalized(
    input_dir: Path,
    *,
    limit: int | None = 90_000,
    parts: int | None = None,
    size: Callable[
        [Mapping[str, Any], Mapping[str, Mapping[str, Any]]], int
    ] = rendered_chars,
) -> list[dict[str, Any]]:
    """Return one row per annotation block of a normalized part directory.

    Exactly one of ``limit`` and ``parts`` must be given. The default limit
    yields to an explicit ``parts``; asking for a different limit together with
    ``parts`` is an error. ``limit`` cuts before the record that would exceed
    it; a single oversized record becomes its own block. ``parts`` cuts each
    segment into at most N blocks near equal chars.
    """

    if parts is not None:
        if limit is not None and limit != 90_000:
            raise ValueError("give exactly one of limit and parts")
        limit = None
    elif limit is None:
        raise ValueError("give exactly one of limit and parts")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    if parts is not None and parts <= 0:
        raise ValueError("parts must be positive")

    input_dir = Path(input_dir)
    trace_rows = {
        str(row["trace_id"]): row
        for row in _read_jsonl(input_dir / "trace_index.jsonl")
    }
    event_rows = _read_jsonl(input_dir / "events.jsonl")
    unit_rows = _read_jsonl(input_dir / "unit_map.jsonl")

    events_by_trace: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in event_rows:
        events_by_trace[str(row["trace_id"])].append(row)
    for events in events_by_trace.values():
        events.sort(key=lambda event: (tuple(event["order_key"]), str(event["event_id"])))

    results_by_trace: dict[str, dict[str, dict[str, Any]]] = {}
    event_by_id: dict[str, dict[str, Any]] = {}
    call_events: dict[str, dict[str, Any]] = {}
    for trace_id, events in events_by_trace.items():
        results_by_trace[trace_id] = {
            str(event["call_id"]): event
            for event in events
            if event.get("kind") == "tool_result" and event.get("call_id")
        }
        for event in events:
            event_by_id[str(event["event_id"])] = event
            if event.get("kind") == "tool_call" and event.get("call_id"):
                call_events[str(event["call_id"])] = event

    cache: dict[str, str] = {}
    roots = {
        trace_id: _resolve_root(trace_id, trace_rows, cache)
        for trace_id in events_by_trace
    }
    user_messages = _session_user_messages(events_by_trace, trace_rows, roots)

    rows: list[dict[str, Any]] = []
    chunk_by_key: dict[tuple[str, int, int], dict[str, Any]] = {}
    event_chunk: dict[str, tuple[str, int, int]] = {}
    for trace_id in sorted(events_by_trace):
        events = events_by_trace[trace_id]
        results = results_by_trace[trace_id]
        sizes = {
            str(event["event_id"]): size(event, results) for event in events
        }
        for segment, segment_events in sorted(_segments(events).items()):
            records = [
                (record, sum(sizes[str(event["event_id"])] for event in record))
                for record in _records(segment_events)
            ]
            chunks = (
                _limit_chunks(records, limit)
                if limit is not None
                else _parts_chunks(records, parts)
            )
            prior_call_ids: list[str] = []
            for chunk_index, (chunk_events, chars, oversize) in enumerate(chunks):
                key = (trace_id, segment, chunk_index)
                first, last = chunk_events[0], chunk_events[-1]
                row = {
                    "chunk_id": f"{trace_id}#s{segment}c{chunk_index}",
                    "session_id": roots[trace_id],
                    "trace_id": trace_id,
                    "segment": segment,
                    "chunk": chunk_index,
                    "first_event_id": str(first["event_id"]),
                    "last_event_id": str(last["event_id"]),
                    "first_message_index": int(first["order_key"][0]),
                    "last_message_index": int(last["order_key"][0]),
                    "event_count": len(chunk_events),
                    "chars": chars,
                    "oversize": oversize,
                    "unit_ids": [],
                    "prior_call_ids": list(prior_call_ids),
                    "user_message_ids": list(user_messages.get(roots[trace_id], ())),
                }
                rows.append(row)
                chunk_by_key[key] = row
                for event in chunk_events:
                    event_chunk[str(event["event_id"])] = key
                prior_call_ids.extend(
                    str(event["call_id"])
                    for event in chunk_events
                    if event.get("kind") == "tool_call" and event.get("call_id")
                )

    for unit in unit_rows:
        trace_id = str(unit["trace_id"])
        if unit.get("unit_kind") == "tool":
            first = call_events.get(str(unit["call_id"]))
            if first is None:
                raise ValueError(
                    f"tool unit {unit['call_id']!r} has no tool_call event"
                )
        else:
            candidates = [
                event_by_id[str(event_id)]
                for event_id in unit.get("event_ids") or ()
                if str(event_id) in event_by_id
            ]
            if not candidates:
                raise ValueError(
                    f"model unit {unit['call_id']!r} has no event"
                )
            first = min(
                candidates,
                key=lambda event: (tuple(event["order_key"]), str(event["event_id"])),
            )
        if first.get("kind") == "context_reset":
            raise ValueError(
                f"unit {unit['call_id']!r} starts on a context_reset event"
            )
        key = event_chunk.get(str(first["event_id"]))
        if key is None:
            raise ValueError(
                f"unit {unit['call_id']!r} points at trace {trace_id!r} without a block"
            )
        chunk_by_key[key]["unit_ids"].append(str(unit["call_id"]))

    for row in rows:
        row["unit_ids"].sort()
    rows.sort(key=lambda row: (row["trace_id"], row["segment"], row["chunk"]))
    return rows
