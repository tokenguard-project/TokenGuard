"""Restore Claude and Copilot CLI subagent traces (files, progress, embedded)."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from src.engine.evaluation.github import (
    _finalize,
    _message_spec,
    _normalize_dialect,
    _raw_claude,
    _raw_copilot_cli,
    _raw_path,
)
from src.engine.modeling.observation.records import TraceBundle


def _read_records(path: Path) -> tuple[list[Mapping[str, Any]], str]:
    raw_bytes = path.read_bytes()
    records: list[Mapping[str, Any]] = []
    for record_index, line in enumerate(raw_bytes.splitlines()):
        if not line.strip():
            continue
        try:
            record = json.loads(line.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"subagent source {path} record {record_index} is invalid JSON") from exc
        if not isinstance(record, Mapping):
            raise TypeError(f"subagent source {path} record {record_index} must be an object")
        records.append(record)
    return records, hashlib.sha256(raw_bytes).hexdigest()


def load_subagent_traces(main: TraceBundle, raw_root: str | Path) -> tuple[TraceBundle, ...]:
    protocol = _normalize_dialect(main.dialect)
    if protocol == "claude":
        if main.tau_status != "complete":
            return ()
        return _claude_subagent_traces(main, raw_root)
    if protocol == "copilot_cli" and main.tau_status == "complete":
        return _copilot_cli_subagent_traces(main, raw_root)
    return ()


def _claude_subagent_traces(main: TraceBundle, raw_root: str | Path) -> tuple[TraceBundle, ...]:
    main_path = _raw_path(raw_root, main.raw_ref)
    records, main_hash = _read_records(main_path)
    files = {
        path.stem.removeprefix("agent-"): path
        for path in (main_path.with_suffix("") / "subagents").glob("agent-*.jsonl")
    }
    progress: dict[str, list[tuple[int, Mapping[str, Any]]]] = defaultdict(list)
    for index, record in enumerate(records):
        data = record.get("data")
        if (record.get("type") == "progress" and isinstance(data, Mapping)
                and data.get("type") == "agent_progress"):
            agent_id = data.get("agentId")
            if isinstance(agent_id, str) and agent_id:
                progress[agent_id].append((index, record))

    main_ids: dict[str, list[str]] = defaultdict(list)
    for call in main.calls:
        if call.original_call_id:
            main_ids[call.original_call_id].append(call.call_id)

    children: list[TraceBundle] = []
    for agent_id in sorted(files.keys() | progress.keys()):
        trace_id = f"{main.trace_id}-sub-{agent_id}"
        if agent_id in files:
            path = files[agent_id]
            child_records, raw_hash = _read_records(path)
            child_records = [
                {key: value for key, value in record.items() if key != "isSidechain"}
                for record in child_records
            ]
            source = "file"
        else:
            path, raw_hash = main_path, main_hash
            child_records = [{} for _ in records]
            for index, record in progress[agent_id]:
                message = record["data"].get("message")
                if not isinstance(message, Mapping):
                    raise TypeError(f"subagent {trace_id!r} record {index} message must be an object")
                child_records[index] = {**message, "cwd": record.get("cwd")}
            source = "progress"

        parent_original_ids = []
        binding = "progress" if agent_id in progress else "tool_use_result"
        if agent_id in progress:
            parent_original_ids = [
                record.get("parentToolUseID") for _, record in progress[agent_id]
            ]
        else:
            for record in records:
                result = record.get("toolUseResult")
                if not isinstance(result, Mapping) or result.get("agentId") != agent_id:
                    continue
                message = record.get("message")
                content = message.get("content") if isinstance(message, Mapping) else None
                if isinstance(content, list):
                    parent_original_ids.extend(
                        block.get("tool_use_id") for block in content
                        if isinstance(block, Mapping) and block.get("type") == "tool_result"
                    )
        parent_call_ids = tuple(dict.fromkeys(
            main_ids[original_id][0] for original_id in parent_original_ids
            if isinstance(original_id, str) and len(main_ids.get(original_id, ())) == 1
        ))

        raw_calls, event_specs = _raw_claude(child_records, path, trace_id)
        profile_calls = [
            {"trace_id": trace_id,
             "call_id": f"{trace_id}-m{call['message_index']:04d}c{call['call_index']:02d}",
             "original_call_id": call.get("original_call_id"),
             "message_index": call["message_index"], "call_index": call["call_index"]}
            for call in raw_calls
        ]
        trace_row = {
            **{key: getattr(main, key) for key in (
                "task_id", "source", "channel", "dialect", "selected", "cwd",
                "path_platform", "tool_schema", "source_raw_ref", "source_raw_sha256",
            )},
            "trace_id": trace_id, "raw_ref": str(path), "raw_sha256": raw_hash,
        }
        child = _finalize(
            trace_row=trace_row, path=path, raw_sha256=raw_hash, raw_calls=raw_calls,
            event_specs=event_specs, profile_calls=profile_calls,
            dialect=main.dialect, tau_status=main.tau_status,
        )
        children.append(replace(
            child, parent_trace_id=main.trace_id, parent_call_ids=parent_call_ids,
            agent_id=agent_id, subagent_source=source,
            parent_binding=binding if parent_call_ids else None,
            tau_status="partial" if source == "progress" else main.tau_status,
            input_gaps=({"status": "partial",
                         "reason": "embedded_subagent_records_omit_agent_text"},)
            if source == "progress" else (),
        ))
    return tuple(children)


def _copilot_task_text(arguments: Any) -> str | None:
    """The child's task text is the spawning call's ``prompt`` argument."""

    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (json.JSONDecodeError, TypeError):
            return None
    if isinstance(arguments, Mapping):
        prompt = arguments.get("prompt")
        if isinstance(prompt, str) and prompt:
            return prompt
    return None


def _copilot_cli_subagent_traces(main: TraceBundle, raw_root: str | Path) -> tuple[TraceBundle, ...]:
    """Copilot CLI subagents: one trace per top-level ``agentId``.

    A subagent's events are embedded in the main file and carry that
    ``agentId``; each child reads a same-length record list holding its own
    records at the main file's positions (r6's embedded scheme), so line
    numbers stay the main file's. The initiating call is named by
    ``subagent.started.data.toolCallId`` and may sit in another subagent
    (nested agents); links resolve only against exactly one call. The task
    text comes from that call's ``prompt`` argument.
    """

    main_path = _raw_path(raw_root, main.raw_ref)
    records, main_hash = _read_records(main_path)
    members: dict[str, list[int]] = defaultdict(list)
    started: dict[str, tuple[int, Mapping[str, Any]]] = {}
    for index, record in enumerate(records):
        agent_id = record.get("agentId")
        if not (isinstance(agent_id, str) and agent_id):
            continue
        members[agent_id].append(index)
        if record.get("type") == "subagent.started" and agent_id not in started:
            data = record.get("data")
            started[agent_id] = (index, data if isinstance(data, Mapping) else {})

    parsed: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    for agent_id in sorted(members):
        child_trace_id = f"{main.trace_id}-sub-{agent_id}"
        sparse = [{} for _ in records]
        for index in members[agent_id]:
            sparse[index] = records[index]
        parsed[agent_id] = _raw_copilot_cli(
            sparse, main_path, child_trace_id, agent_id=agent_id
        )

    # Initiating calls by original id across the main trace and every child;
    # a child links only when exactly one call owns the id (no guessing).
    calls_by_original: dict[str, list[tuple[str, str, Any]]] = defaultdict(list)
    for call in main.calls:
        if call.original_call_id:
            calls_by_original[call.original_call_id].append(
                (main.trace_id, call.call_id, call.arguments)
            )
    for agent_id, (raw_calls, _event_specs) in parsed.items():
        child_trace_id = f"{main.trace_id}-sub-{agent_id}"
        for call in raw_calls:
            original_id = call.get("original_call_id")
            if isinstance(original_id, str) and original_id:
                calls_by_original[original_id].append(
                    (child_trace_id,
                     f"{child_trace_id}-m{call['message_index']:04d}c{call['call_index']:02d}",
                     call.get("arguments"))
                )

    children: list[TraceBundle] = []
    for agent_id in sorted(members):
        child_trace_id = f"{main.trace_id}-sub-{agent_id}"
        raw_calls, event_specs = parsed[agent_id]
        parent_trace_id = None
        parent_call_ids: tuple[str, ...] = ()
        task_text = None
        if agent_id in started:
            started_index, started_data = started[agent_id]
            spawn_id = started_data.get("toolCallId") or started_data.get("parentToolCallId")
            owners = calls_by_original.get(spawn_id, ()) if isinstance(spawn_id, str) else ()
            if len(owners) == 1:
                parent_trace_id, parent_call_id, parent_arguments = owners[0]
                parent_call_ids = (parent_call_id,)
                task_text = _copilot_task_text(parent_arguments)
        if task_text:
            spec = _message_spec(
                child_trace_id, main_path, started_index, 0, "user", task_text
            )
            spec["source_ref"]["from_parent_call"] = True
            event_specs.append(spec)
            event_specs.sort(key=lambda spec: tuple(spec["order_key"]))
        profile_calls = [
            {"trace_id": child_trace_id,
             "call_id": f"{child_trace_id}-m{call['message_index']:04d}c{call['call_index']:02d}",
             "original_call_id": call.get("original_call_id"),
             "message_index": call["message_index"], "call_index": call["call_index"]}
            for call in raw_calls
        ]
        trace_row = {
            **{key: getattr(main, key) for key in (
                "task_id", "source", "channel", "dialect", "selected", "cwd",
                "path_platform", "tool_schema", "source_raw_ref", "source_raw_sha256",
            )},
            "trace_id": child_trace_id, "raw_ref": str(main_path), "raw_sha256": main_hash,
        }
        child = _finalize(
            trace_row=trace_row, path=main_path, raw_sha256=main_hash, raw_calls=raw_calls,
            event_specs=event_specs, profile_calls=profile_calls,
            dialect=main.dialect, tau_status=main.tau_status,
        )
        children.append(replace(
            child, parent_trace_id=parent_trace_id, parent_call_ids=parent_call_ids,
            agent_id=agent_id, subagent_source="embedded",
        ))
    return tuple(children)
