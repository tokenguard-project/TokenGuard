"""Thin WildClaw evidence → shared-graph input mapping (phase 3, task 2).

This module only *projects* what the frozen phase-1 bundle recorded, through
the shared :class:`DirectAgentGraphBuilder` path.  It never re-implements a
detector, never registers WildClaw as an online source, and never invents a
fact the recording does not contain.

Four rules are enforced here because the shared builder cannot enforce them:

1. **Tool identity is canonicalised explicitly.**  WildClaw records ``read`` /
   ``write`` / ``edit`` / ``exec``; the shared detectors key on the product
   vocabulary (``Read`` / ``Write`` / ``Edit`` / ``Bash``), the same way the
   engine's own corpus adapter does.  A tool that is *not* in the table keeps
   its recorded name and therefore acquires no file target — an unknown tool
   never becomes a ``Read``, and the ``image`` vision channel never becomes a
   read of the image file.
2. **A result status is never defaulted.**  The shared builder treats a
   missing ``success`` as failure in one place and as success in another; both
   directions fabricate.  Here the status is derived from the recording
   (structured ``details.status`` / ``details.error`` first, then ``isError``),
   and a result whose status cannot be determined is kept in the sidecar,
   excluded from the graph, and reported as a limitation.  One call gets one
   graph result even when the recording splits it into several content blocks,
   because a second candidate makes the builder treat the call as unpaired and
   silently drop the status it did record.
3. **Read ranges survive in the evidence.**  ``DirectToolProjection`` has no
   ``action_detail`` channel, so a read's ``offset``/``limit`` and an edit's
   old/new strings cannot reach the graph.  They are preserved verbatim in the
   sidecar and the loss is declared, instead of being silently dropped or
   re-injected by rewriting graph nodes after the fact.
4. **Time is the recorded clock, and ordering is checked.**  ``started_at`` is
   the recorded message millisecond; two events may share a millisecond, so a
   sub-millisecond tie-break taken from the recorded order keeps the graph
   ordering equal to the recording.  A recording whose order and clock
   disagree fails loudly rather than being silently re-sorted.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.engine.collection.ingestion.direct_agent_events import DirectAgentEvent
from src.engine.modeling.graph.direct_agent import (
    DirectAgentGraphBuilder,
    DirectGraphContext,
    DirectGraphDialect,
    DirectToolProjection,
)
from src.engine.modeling.graph.edges import CausalGraph
from src.engine.modeling.tool_action_identity import extract_tool_action

SCHEMA_VERSION = "wildclaw-phase1-v1"

# Research source namespace: deliberately not Hermes/OpenClaw/SWE-chat, so no
# shared rule id, node prefix or source-ref type is shared with an online source.
DIALECT = DirectGraphDialect(
    node_prefix="wildclaw",
    source_ref_type="wildclaw_event",
    tool_call_ref_type="wildclaw_tool_call",
    edge_prefix="WC",
)

# Recorded name → shared vocabulary.  Mirrors the engine's own corpus adapter
# (``balance.corpus_replay._TOOL_ALIASES``): the graph carries the canonical
# name, the sidecar keeps the recorded one.  Anything absent from this table is
# projected under its recorded name and acquires no file target.
CANONICAL_TOOL_NAMES: Mapping[str, str] = {
    "read": "Read",
    "write": "Write",
    "edit": "Edit",
    "exec": "Bash",
}

_TOOL_CATEGORIES: Mapping[str, str] = {
    "Read": "read",
    "Write": "write",
    "Edit": "write",
    "Bash": "execute",
}

# Argument spellings observed in the frozen bundle.  Order is precedence.
_FILE_PATH_KEYS = ("file_path", "path")
_EDIT_CHANGE_KEYS = (("old_string", "new_string"), ("oldText", "newText"))
_TARGET_KEYS: Mapping[str, tuple[str, ...]] = {
    "Read": _FILE_PATH_KEYS,
    "Write": _FILE_PATH_KEYS,
    "Edit": _FILE_PATH_KEYS,
    "web_fetch": ("url",),
    "web_search": ("query",),
    "process": ("sessionId",),
    "image": ("image",),
}

_PROJECTED_KINDS = ("user", "tool_call", "tool_result")

# The shared builder bounds a prompt node's display string at 4000 characters
# (``direct_agent._PROMPT_WHAT_MAX_CHARS``).  The adapter hands over the full
# recorded text; when the builder shortens the display, that is declared rather
# than passed off as the whole constraint.  Kept as a local mirror on purpose:
# the research tool must notice a change in the shared bound, not silently
# inherit a different one.
PROMPT_DISPLAY_MAX_CHARS = 4000

# Recorded tool names this adapter has a position on.  A name outside this set
# is reported as unknown rather than quietly mapped onto a file tool.
KNOWN_RAW_TOOLS = frozenset(
    {"read", "write", "edit", "exec", "process", "web_search", "web_fetch",
     "image", "write_file"}
)


class AdaptationError(RuntimeError):
    """The frozen evidence cannot be projected without inventing a graph fact."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        super().__init__(code if not detail else f"{code}: {detail}")


@dataclass(frozen=True)
class AdaptedRun:
    """One run's projected events plus the provenance of everything else."""

    run_id: str
    task_id: str
    events: tuple[DirectAgentEvent, ...]
    sidecar: Mapping[str, dict]
    derived: Mapping[str, dict]
    excluded: Mapping[str, str]
    limitations: tuple[str, ...]
    stats: Mapping[str, Any]


# ── identity ─────────────────────────────────────────────────────────────────


def canonical_tool_name(raw_name: object) -> str:
    """Shared-vocabulary name for a recorded tool name; unknown names pass through."""
    if not isinstance(raw_name, str) or not raw_name.strip():
        return "unknown"
    name = raw_name.strip()
    return CANONICAL_TOOL_NAMES.get(name, name)


def _scoped_action_key(
    session_id: str, run_id: str, agent_id: str | None, raw_tool_call_id: str
) -> str:
    """Call-scoped identity: the same raw call id in two runs stays distinct."""
    scope = "main" if not agent_id or agent_id == "main" else agent_id
    canonical = json.dumps(
        [session_id, run_id, scope, raw_tool_call_id],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"wildclaw:call:v1:{digest}"


def _project_tool(
    tool_name: str,
    tool_category: str,
    target: str | None,
    data: Mapping[str, Any],
) -> DirectToolProjection:
    """Project one call onto the graph's entity keys.

    ``data['tool_name']`` is already canonical (set by this adapter), so the
    projection cannot silently rename a tool.  Action command and identity are
    passed through **only** when this module derived them from the recording.
    """
    semantic_target = (
        target.strip() if isinstance(target, str) and target.strip() else None
    )
    command = data.get("action_command")
    identity = data.get("action_identity")
    return DirectToolProjection(
        raw_tool_name=tool_name if isinstance(tool_name, str) and tool_name else "unknown",
        semantic_label=(
            f"{tool_name}: {semantic_target}" if semantic_target else str(tool_name)
        ),
        semantic_target=semantic_target,
        canonical_tool_name=str(tool_name),
        action_command=command if isinstance(command, str) and command else None,
        action_identity=identity if isinstance(identity, str) and identity else None,
    )


GRAPH_CONTEXT = DirectGraphContext(
    dialect=DIALECT,
    project_tool=_project_tool,
    scoped_action_key=_scoped_action_key,
)


# ── reading the frozen packet ────────────────────────────────────────────────


def load_packet(packet_dir: Path) -> tuple[dict, list[dict]]:
    """Return ``(manifest, events)`` for one frozen phase-1 packet."""
    packet_dir = Path(packet_dir)
    manifest_path = packet_dir / "manifest.json"
    events_path = packet_dir / "events.jsonl"
    if not manifest_path.is_file() or not events_path.is_file():
        raise AdaptationError("WILDCLAW_PACKET_INCOMPLETE", str(packet_dir))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    events = [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return manifest, events


# ── per-event extraction (verbatim evidence only) ────────────────────────────


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _first_string(args: Mapping[str, Any], keys: Sequence[str]) -> str | None:
    for key in keys:
        found = _text(args.get(key))
        if found is not None:
            return found
    return None


def _arguments(event: Mapping[str, Any]) -> dict[str, Any]:
    payload = event.get("payload")
    if not isinstance(payload, dict):
        return {}
    args = payload.get("arguments")
    return dict(args) if isinstance(args, dict) else {}


def _tool_target(canonical: str, args: Mapping[str, Any]) -> str | None:
    keys = _TARGET_KEYS.get(canonical)
    if keys is not None:
        found = _first_string(args, keys)
        if found is not None:
            return found
    if canonical == "image":
        images = args.get("images")
        if isinstance(images, list):
            for item in images:
                found = _text(item)
                if found is not None:
                    return found
    return None


def _read_request(args: Mapping[str, Any]) -> dict[str, Any] | None:
    path = _first_string(args, _FILE_PATH_KEYS)
    if path is None:
        return None
    return {"path": path, "offset": args.get("offset"), "limit": args.get("limit")}


def _edit_change(args: Mapping[str, Any]) -> tuple[str, str] | None:
    for old_key, new_key in _EDIT_CHANGE_KEYS:
        old = _text(args.get(old_key))
        new = _text(args.get(new_key))
        if old is not None and new is not None:
            return (old, new)
    return None


def _command_evidence(
    canonical: str, args: Mapping[str, Any]
) -> tuple[str | None, str | None]:
    """Canonical command text and identity, from the recording only.

    Uses the engine's own identity helper (the same one its corpus adapter
    calls) rather than a home-grown comparison, and returns ``(None, None)``
    when the recording carries no command — never a target-derived stand-in.
    """
    command = _text(args.get("command"))
    if command is None:
        return None, None
    identity = extract_tool_action(
        {
            "tool_name": canonical,
            "tool_input": json.dumps(
                dict(args), ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ),
        }
    )
    return identity.command, identity.action_identity


def _result_status(meta: Mapping[str, Any] | None) -> tuple[bool | None, dict]:
    """Recorded success/failure, or ``None`` when the recording is silent.

    The structured tool detail outranks the harness flag: several recorded
    results carry ``isError=false`` next to an explicit ``status: error`` plus
    an error message, and taking the flag would turn a failed read into a
    successful one.  A disagreement is returned as ``conflict`` so it stays
    visible in the coverage report.
    """
    meta = meta if isinstance(meta, dict) else {}
    is_error = meta.get("isError")
    is_error = is_error if isinstance(is_error, bool) else None
    details = meta.get("details")
    details = details if isinstance(details, dict) else {}
    detail_status = _text(details.get("status"))
    error_text = _text(details.get("error"))

    if detail_status == "error" or error_text is not None:
        success: bool | None = False
    elif is_error is not None:
        success = not is_error
    else:
        success = None

    # The flag and the evidence agree exactly when they do not point opposite ways.
    conflict = is_error is not None and success is not None and is_error == success
    return success, {
        "is_error_flag": is_error,
        "detail_status": detail_status,
        "error": error_text,
        "success": success,
        "conflict": conflict,
    }


# ── run adaptation ───────────────────────────────────────────────────────────


def _turn_ids(events: Sequence[Mapping[str, Any]], run_id: str) -> dict[str, str]:
    """Turn id per user message; one recorded source line is one user turn."""
    turns: dict[str, str] = {}
    index = 0
    last_user_line: int | None = None
    for event in events:
        if event.get("kind") == "user":
            line = event.get("source_line")
            if line != last_user_line:
                index += 1
                last_user_line = line
        turns[str(event.get("event_id"))] = f"{run_id}:t{index}"
    return turns


def _usage_data(meta: Mapping[str, Any] | None, model: object) -> tuple[dict, bool]:
    meta = meta if isinstance(meta, dict) else {}
    usage = meta.get("usage")
    data: dict[str, Any] = {}
    if isinstance(model, str) and model:
        data["model"] = model
    if not isinstance(usage, dict):
        return data, True
    mapping = {
        "input": "input_tokens",
        "output": "output_tokens",
        "cacheRead": "cache_read_tokens",
        "cacheWrite": "cache_write_tokens",
        "totalTokens": "total_tokens",
    }
    missing = False
    for source_key, target_key in mapping.items():
        value = usage.get(source_key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            data[target_key] = int(value)
        else:
            missing = True
    return data, missing


def _result_call_key(event: Mapping[str, Any]) -> str:
    meta = event.get("message_meta")
    call_id = _text(event.get("call_id")) or _text(
        meta.get("toolCallId") if isinstance(meta, dict) else None
    )
    return call_id or f"__unpaired__:{event.get('event_id')}"


def _select_result_blocks(
    source_events: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, str], dict[str, str]]:
    """Pick exactly one graph result per recorded call.

    The bundle records one event per *content block*, so a single result
    message that carries both prose and an image yields two events sharing one
    ``call_id``.  The shared builder refuses to pair an ambiguous call (two
    candidate results make it treat the call as unpaired and drop the recorded
    status), and it raises on the duplicate result node.  Collapsing the blocks
    of one message is therefore a projection decision, taken here and written
    down, rather than a silent drop: the chosen block is recorded, the others
    stay in the sidecar with the reason.

    Returns ``(chosen_by_call, dropped_event_reasons)``.
    """
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for event in source_events:
        if event.get("kind") != "tool_result":
            continue
        groups.setdefault(_result_call_key(event), []).append(event)

    chosen: dict[str, str] = {}
    dropped: dict[str, str] = {}
    for key, members in groups.items():
        if len(members) == 1:
            chosen[key] = str(members[0].get("event_id"))
            continue
        statuses = {_result_status(member.get("message_meta"))[0] for member in members}
        if len(statuses) != 1:
            for member in members:
                dropped[str(member.get("event_id"))] = "ambiguous_result_status_for_call"
            continue
        pick = next(
            (
                member
                for member in members
                if (member.get("payload") or {}).get("type") == "text"
            ),
            members[0],
        )
        chosen[key] = str(pick.get("event_id"))
        for member in members:
            if member is not pick:
                dropped[str(member.get("event_id"))] = "duplicate_result_block_for_call"
    return chosen, dropped


def _iso_at(ms: int, bump_us: int) -> str:
    seconds, rem_ms = divmod(int(ms), 1000)
    moment = datetime.fromtimestamp(seconds, tz=timezone.utc) + timedelta(
        milliseconds=rem_ms, microseconds=bump_us
    )
    return moment.isoformat()


def _assign_times(
    ordered: Sequence[tuple[int | None, list[DirectAgentEvent]]],
) -> dict[str, str]:
    """Strictly increasing timestamps from the recorded milliseconds.

    Returns ``{event_id: iso}``.  The millisecond is the recorded one; the
    microsecond part is the position inside that millisecond, taken from the
    recorded order — an ordering tie-break, never a clock reading.
    """
    assigned: dict[str, str] = {}
    last_ms: int | None = None
    bump = -1
    for ms, events in ordered:
        if ms is None:
            event_ids = ", ".join(event.event_id for event in events)
            raise AdaptationError(
                "WILDCLAW_GRAPH_TIME_MISSING",
                f"no recorded message time for {event_ids}",
            )
        if last_ms is not None and ms < last_ms:
            event_ids = ", ".join(event.event_id for event in events)
            raise AdaptationError(
                "WILDCLAW_GRAPH_TIME_ORDER_CONFLICT",
                f"recorded time goes backwards at {event_ids}",
            )
        bump = bump + 1 if ms == last_ms else 0
        last_ms = ms
        stamp = _iso_at(ms, bump)
        for event in events:
            assigned[event.event_id] = stamp
    return assigned


def adapt_run(packet_dir: Path, run_id: str) -> AdaptedRun:
    """Project one frozen packet into shared-graph input plus full provenance."""
    manifest, source_events = load_packet(Path(packet_dir))
    task_id = str(manifest.get("task_id") or "")
    turns = _turn_ids(source_events, run_id)
    chosen_result_ids, dropped_result_reasons = _select_result_blocks(source_events)
    graph_result_ids = set(chosen_result_ids.values())

    sidecar: dict[str, dict] = {}
    derived: dict[str, dict] = {}
    excluded: dict[str, str] = {}
    limitations: set[str] = set()
    # (recorded position, recorded millisecond, the events it projects to)
    ordered: list[tuple[int, int | None, list[DirectAgentEvent]]] = []
    stats = {
        "source_events": len(source_events),
        "tool_calls": 0,
        "tool_results": 0,
        "user_prompts": 0,
        "model_calls": 0,
        "excluded": 0,
    }

    for event_index, event in enumerate(source_events):
        event_id = str(event.get("event_id"))
        kind = event.get("kind")
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        meta = event.get("message_meta") if isinstance(event.get("message_meta"), dict) else None
        time_raw = event.get("time_raw") if isinstance(event.get("time_raw"), dict) else {}
        ms = time_raw.get("message")
        ms = int(ms) if isinstance(ms, (int, float)) and not isinstance(ms, bool) else None
        args = _arguments(event)
        record: dict[str, Any] = {
            "source_event_id": event_id,
            "kind": kind,
            "sequence": event.get("sequence"),
            "source_line": event.get("source_line"),
            "json_pointer": event.get("json_pointer"),
            "raw_tool_name": event.get("tool_name"),
            "projected_tool_name": None,
            "call_id": event.get("call_id"),
            "payload_type": payload.get("type"),
            "payload_text": _text(payload.get("text")),
            "payload": payload,
            "raw_arguments": args or None,
            "recorded_message_ms": ms,
            "graph_event_id": None,
            "graph_event_type": None,
            "excluded_reason": None,
            "read_request": None,
            "edit_change": None,
            "result_status": None,
        }
        sidecar[event_id] = record

        if kind not in _PROJECTED_KINDS:
            record["excluded_reason"] = "not_graph_input"
            excluded[event_id] = "not_graph_input"
            stats["excluded"] += 1
            continue

        produced: list[DirectAgentEvent] = []

        if kind == "user":
            text = _text(payload.get("text"))
            if payload.get("type") != "text" or text is None:
                record["excluded_reason"] = "non_text_user_block"
                excluded[event_id] = "non_text_user_block"
                stats["excluded"] += 1
                continue
            if len(text) > PROMPT_DISPLAY_MAX_CHARS:
                limitations.add("prompt_display_bounded_by_builder")
            produced.append(
                DirectAgentEvent(
                    schema_version=SCHEMA_VERSION,
                    event_id=event_id,
                    event_type="user_prompt",
                    session_id=run_id,
                    run_id=run_id,
                    turn_id=turns[event_id],
                    agent_id=None,
                    status="unknown",
                    data={
                        "prompt_text": text,
                        "prompt_text_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    },
                )
            )
            stats["user_prompts"] += 1

        elif kind == "tool_result":
            call_id = _text(event.get("call_id")) or _text(meta.get("toolCallId") if meta else None)
            if event_id not in graph_result_ids:
                reason = dropped_result_reasons.get(
                    event_id, "duplicate_result_block_for_call"
                )
                record["excluded_reason"] = reason
                excluded[event_id] = reason
                limitations.add(reason)
                stats["excluded"] += 1
                continue
            success, status_record = _result_status(meta)
            record["result_status"] = status_record
            if status_record["conflict"]:
                limitations.add("result_status_conflict")
            if status_record["detail_status"] == "running":
                limitations.add("background_session_running")
            if payload.get("type") == "image":
                limitations.add("image_payload_not_decoded")
            if success is None:
                record["excluded_reason"] = "missing_result_status"
                excluded[event_id] = "missing_result_status"
                limitations.add("missing_result_status")
                stats["excluded"] += 1
                continue
            canonical = canonical_tool_name(event.get("tool_name"))
            record["projected_tool_name"] = canonical
            produced.append(
                DirectAgentEvent(
                    schema_version=SCHEMA_VERSION,
                    event_id=event_id,
                    event_type="tool_result",
                    session_id=run_id,
                    run_id=run_id,
                    turn_id=turns[event_id],
                    agent_id=None,
                    status="ok" if success else "error",
                    data={
                        "tool_call_id": call_id or "",
                        "tool_name": canonical,
                        "success": success,
                    },
                )
            )
            stats["tool_results"] += 1

        else:  # tool_call
            call_id = _text(event.get("call_id")) or _text(payload.get("id"))
            raw_name = str(event.get("tool_name") or "")
            canonical = canonical_tool_name(event.get("tool_name"))
            record["projected_tool_name"] = canonical
            if raw_name not in KNOWN_RAW_TOOLS:
                limitations.add(f"unknown_tool:{raw_name or 'unnamed'}")
            target = _tool_target(canonical, args)
            command, identity = _command_evidence(canonical, args)
            if canonical == "Read":
                record["read_request"] = _read_request(args)
                if record["read_request"] and (
                    record["read_request"]["offset"] is not None
                    or record["read_request"]["limit"] is not None
                ):
                    limitations.add("action_detail_not_projectable")
            if canonical == "Edit":
                change = _edit_change(args)
                record["edit_change"] = list(change) if change else None
                if record["edit_change"]:
                    limitations.add("action_detail_not_projectable")
            data: dict[str, Any] = {
                "tool_call_id": call_id or "",
                "tool_name": canonical,
                "tool_category": _TOOL_CATEGORIES.get(canonical, "unknown"),
            }
            if target is not None:
                data["target"] = target
            if command is not None:
                data["action_command"] = command
            if identity is not None:
                data["action_identity"] = identity
            produced.append(
                DirectAgentEvent(
                    schema_version=SCHEMA_VERSION,
                    event_id=event_id,
                    event_type="tool_call",
                    session_id=run_id,
                    run_id=run_id,
                    turn_id=turns[event_id],
                    agent_id=None,
                    status="unknown",
                    data=data,
                )
            )
            stats["tool_calls"] += 1

        if produced:
            record["graph_event_id"] = produced[0].event_id
            record["graph_event_type"] = produced[0].event_type
            ordered.append((event_index, ms, produced))

    ordered.extend(
        _derived_model_calls(source_events, run_id, turns, derived, limitations, stats)
    )
    ordered.sort(key=lambda unit: unit[0])

    stamps = _assign_times([(ms, events) for _, ms, events in ordered])
    finalised: list[DirectAgentEvent] = []
    for _, _, events in ordered:
        for event in events:
            event.started_at = stamps[event.event_id]
            finalised.append(event)

    stats["projected_events"] = len(finalised)
    return AdaptedRun(
        run_id=run_id,
        task_id=task_id,
        events=tuple(finalised),
        sidecar=sidecar,
        derived=derived,
        excluded=excluded,
        limitations=tuple(sorted(limitations)),
        stats=stats,
    )


def _derived_model_calls(
    source_events: Sequence[Mapping[str, Any]],
    run_id: str,
    turns: Mapping[str, str],
    derived: dict[str, dict],
    limitations: set[str],
    stats: dict,
) -> list[tuple[int, int | None, list[DirectAgentEvent]]]:
    """One model call per recorded assistant message.

    The bundle records content blocks, not requests; an assistant message is
    the request boundary, and its ``message_meta.usage`` is the recorded cost.
    The call is ranked at the position of its message's first block, so it
    precedes the tool calls that message produced.
    """
    units: list[tuple[int, int | None, list[DirectAgentEvent]]] = []
    first_block_at: dict[int, int] = {}
    for index, event in enumerate(source_events):
        meta = event.get("message_meta")
        if not isinstance(meta, dict) or meta.get("role") != "assistant":
            continue
        line = event.get("source_line")
        if line is None or line in first_block_at:
            continue
        first_block_at[line] = index
        time_raw = event.get("time_raw") if isinstance(event.get("time_raw"), dict) else {}
        ms = time_raw.get("message")
        ms = int(ms) if isinstance(ms, (int, float)) and not isinstance(ms, bool) else None
        data, usage_missing = _usage_data(meta, meta.get("model"))
        if usage_missing:
            limitations.add("model_usage_unknown")
        event_id = f"{run_id}:{line}:model-call"
        call = DirectAgentEvent(
            schema_version=SCHEMA_VERSION,
            event_id=event_id,
            event_type="model_call",
            session_id=run_id,
            run_id=run_id,
            turn_id=turns.get(str(event.get("event_id")), f"{run_id}:t0"),
            agent_id=None,
            status="unknown",
            data=data,
        )
        derived[event_id] = {
            "source_event_id": event_id,
            "derived": True,
            "derivation": "one model call per recorded assistant message",
            "source_line": line,
            "recorded_message_ms": ms,
            "usage_unknown": usage_missing,
        }
        stats["model_calls"] += 1
        units.append((index, ms, [call]))
    return units


def build_graph(adapted: AdaptedRun) -> CausalGraph:
    """Build the shared graph through the pure builder path only."""
    builder = DirectAgentGraphBuilder(GRAPH_CONTEXT, session_id=adapted.run_id)
    return builder.build(list(adapted.events))


def nodes_to_source_events(
    graph: CausalGraph, adapted: AdaptedRun
) -> dict[str, list[str]]:
    """Map every graph node back to the recorded evidence that produced it.

    Raises :class:`AdaptationError` when a node cannot be traced to the frozen
    evidence — a graph fact with no recorded source is exactly the fabrication
    this adapter exists to prevent.
    """
    sources: dict[str, list[str]] = {}
    for node in graph.nodes.values():
        refs = [
            ref.ref_id
            for ref in node.source_refs
            if ref.ref_type == DIALECT.source_ref_type
        ]
        if not refs:
            raise AdaptationError("WILDCLAW_NODE_WITHOUT_SOURCE", node.node_id)
        unknown = [
            ref_id
            for ref_id in refs
            if ref_id not in adapted.sidecar and ref_id not in adapted.derived
        ]
        if unknown:
            raise AdaptationError("WILDCLAW_NODE_SOURCE_UNKNOWN", ", ".join(unknown))
        sources[node.node_id] = refs
    return sources


def iter_packet_runs(phase1_dir: Path) -> Iterable[str]:
    """Run ids of the frozen bundle, in manifest order."""
    packets = Path(phase1_dir) / "packets"
    return tuple(
        sorted(path.name for path in packets.iterdir() if path.is_dir() and not path.name.startswith("prefix-"))
    )
