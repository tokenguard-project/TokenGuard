"""RQ1 counting units: tool calls plus the Agent messages (model calls) of a trace.

A tool unit is one indexed tool call; its request node and every result node
belong to it. A model unit is one original Agent message. Formats that split a
message into several text segments or records map all of them to one unit, so
units are counted by message identity, never by normalized event count.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

from src.engine.evaluation.trace import ReplayEvent, TraceBundle, _APB_TEXT_CALL, _apb_channel_matches

UNIT_SCHEMA_VERSION = "rq1-units-1"
_AGENT_ROLES = frozenset({"assistant", "agent"})

# ineff-1124: kind -> paper small type -> one of the three classes.
# A behaviour belongs to exactly one class: a unit already judged redundant or
# intent-drifting is never reported as low-efficiency (plan 1).  The low
# efficiency kinds are named in detection/redundancy/kinds.py.
SUBTYPE_TO_TIER = MappingProxyType({
    "A.1": "冗余", "B.1": "冗余", "C.1": "冗余", "C.2": "冗余", "D.1": "冗余",
    "A.2": "低效", "F.1": "低效", "F.2": "低效", "F.3": "低效", "F.4": "低效",
    "F.5": "低效", "F.6": "低效",
    "E.1": "意图漂移", "E.2": "意图漂移", "E.3": "意图漂移",
})


def tier_for_subtype(subtype: str | None) -> str | None:
    """The one of the three paper classes a small type belongs to."""
    return SUBTYPE_TO_TIER.get(str(subtype)) if subtype is not None else None


def taxonomy_variant(layer: str | None, kind: str | None, action_class: str | None,
                     rationale: str | None = None) -> str | None:
    """Expansion 2.1: product categories never determine the paper variant."""
    if layer == "agent":
        return "AgenticEscalation"
    if kind == "E-r2:v1":
        return "C.2"
    if kind == "known_premise:v1":
        return "C.1" if (rationale or "").startswith("structural: known_premise C.1;") else "C.2"
    fixed = {"blind_retry:v1": "C.1", "idle_loop:v1": "C.1", "zero_info_undo:v1": "B.1",
             "verification_gap:v1": "D.1", "zero_info_repeat:v1": "A.1", "web_repeat:v1": "A.1",
             "contract_violation:v1": "C.2", "replace_mismatch:v1": "C.2",
             "contract_violation_stale:v1": "C.2",
             "contract_violation_same_premise:v1": "C.2",
             "noop_write:v1": "B.1", "poll_repeat:v1": "A.1", "search_seen:v1": "A.1",
             "reply_repeat:v1": "A.1", "subagent_task_repeat:v1": "A.1",
             "create_existing:v1": "B.1", "repeat_error:v1": "C.2",
             "reply_repeat:v2": "A.1", "repeat_error:v2": "C.2",  # rq1-algo-2; v1 kept for older runs
             "reply_repeat:v3": "A.1", "asked_again:v1": "A.1",
             "intent_violation:v1": "E.2", "intent_beyond:v1": "E.1",
             "intent_reply_only:v1": "E.3",
             # ineff-1124 low-efficiency small types (A.2, F.1-F.6)
             "reuse_missed:v1": "A.2", "overfetch:v1": "F.1", "oversplit:v1": "F.2",
             "subagent_overdispatch:v1": "F.3", "detour:v1": "F.4",
             "ask_findable:v1": "F.5", "unverified_claim:v1": "F.6"}
    if kind in fixed:
        return fixed[kind]
    if layer == "rule1" or kind == "repetition_read:v1":
        return "A.1" if action_class in {
            "file_read", "search", "read_only_command", "check_command", "web"} else None
    return "E.1" if layer == "llm" else None


def _action_class(call, trace: TraceBundle, cwd: str | None) -> str:
    from src.engine.evaluation.replay import adapt_call
    from src.engine.evaluation.evidence import call_evidence
    evidence = call_evidence(adapt_call(call, trace, cwd=cwd))
    if evidence.observation:
        return evidence.observation
    return "write" if evidence.change == "files" else "unknown"
# Stable display order when two hits sit at the same record position.
_LAYER_RANK = {"rule1": 0, "structural": 1, "llm": 2, "agent": 3}


def is_agent_message(event: ReplayEvent) -> bool:
    """Agent messages are exactly the events the replay graph makes llm_decision."""

    return event.kind == "message" and str(event.role or "").casefold() in _AGENT_ROLES


def model_message_id(trace_id: str, message_index: int) -> str:
    return f"model:{trace_id}:m{message_index:04d}"


def _is_tau_trace(trace: TraceBundle) -> bool:
    return trace.raw_ref.replace("\\", "/").startswith("work/tau/")


def _message_identity(event: ReplayEvent, trace: TraceBundle) -> tuple[str, int]:
    """Return ``(message key, original message index)`` for an Agent-side event."""

    ref = event.source_ref or {}
    if trace.source.casefold() == "apb":
        index = int(ref["message_index"])
        return f"apb-{index}", index
    if ref.get("message_key") is not None:
        return str(ref["message_key"]), int(ref["record_index"])
    if "turn_index" in ref:
        index = int(ref["turn_index"])
        return f"turn-{index}", index
    if _is_tau_trace(trace) and "record_index" in ref:
        index = int(ref["record_index"])
        return f"tau-{index}", index
    # Each Cline API history record is one message, split only around its calls.
    if "cline" in trace.dialect.casefold() and "record_index" in ref:
        index = int(ref["record_index"])
        return f"cline-{index}", index
    raise ValueError(
        f"event {event.event_id!r} in trace {trace.trace_id!r} has no Agent "
        "message identity"
    )


def agent_message_indices(trace: TraceBundle, *, strict: bool = True) -> dict[str, int]:
    """Map Agent event ids to the minimum original index of their message key."""

    identities: dict[str, tuple[str, int]] = {}
    indices: dict[str, int] = {}
    search_indices: dict[str, int] = {}
    for event in trace.events:
        if not (is_agent_message(event) or event.kind == "tool_call"):
            continue
        try:
            key, index = _message_identity(event, trace)
        except (KeyError, TypeError, ValueError):
            if strict:
                raise
            continue
        identities[event.event_id] = (key, index)
        # Native search calls join a turn already open; they never carry the
        # earliest record of it, so the model unit keeps its number. A search
        # call that opened no turn is its own unit, numbered at its record.
        if event.kind == "tool_call" and (event.source_ref or {}).get("native_search_call"):
            search_indices[key] = min(search_indices.get(key, index), index)
            continue
        indices[key] = min(indices.get(key, index), index)
    for key, index in search_indices.items():
        indices.setdefault(key, index)
    return {event_id: indices[key] for event_id, (key, _index) in identities.items()}


def filter_bfcl_text_call_models(
    units: Sequence[dict[str, Any]], traces: Iterable[TraceBundle]
) -> list[dict[str, Any]]:
    """Count BFCL text-only tool calls on their tool units, including frozen inputs."""
    excluded: set[str] = set()
    for trace in traces:
        if not (trace.source.casefold() == "apb" and _apb_channel_matches(trace.channel, "bfcl")):
            continue
        for event in trace.events:
            content = event.content or ""
            if (is_agent_message(event) and _APB_TEXT_CALL.search(content)
                    and not _APB_TEXT_CALL.sub("", content).strip()):
                _key, index = _message_identity(event, trace)
                excluded.add(model_message_id(trace.segment_of or trace.trace_id, index))
    # Keep the original message identity on tool rows; only model rows vanish.
    return [row for row in units
            if row["unit_kind"] != "model" or row["call_id"] not in excluded]


def build_unit_rows(
    trace: TraceBundle, call_rows: Sequence[Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build one row per tool call and one per Agent message of ``trace``.

    Tool rows keep the frozen ``call_id``; model rows use ``message_id`` as
    their ``call_id`` so scoring keeps one key space. Returns the rows and the
    counts of ignored events by reason.
    """

    trace_id = trace.trace_id
    events = sorted(trace.events, key=lambda event: (event.order_key, event.event_id))
    message_indices = agent_message_indices(trace)
    messages: dict[str, dict[str, Any]] = {}
    parent_by_call: dict[str, str] = {}
    search_sources: dict[str, dict[str, Any]] = {}
    ignored: dict[str, int] = {}

    def message_row(key: str, index: int) -> dict[str, Any]:
        row = messages.get(key)
        if row is None:
            row = {
                "call_id": None,
                "unit_kind": "model",
                "trace_id": trace_id,
                "task_id": trace.task_id,
                "message_id": None,
                "message_key": key,
                "message_index": index,
                "source_ref": None,
                "node_ids": [],
                "event_ids": [],
                "tool_call_ids": [],
                "has_text": False,
            }
            messages[key] = row
        return row

    for event in events:
        if is_agent_message(event):
            key, index = _message_identity(event, trace)
            row = message_row(key, message_indices[event.event_id])
            row["node_ids"].append(f"prompt:{trace_id}:{event.event_id}")
            row["event_ids"].append(event.event_id)
            row["source_ref"] = row["source_ref"] or dict(event.source_ref)
            row["has_text"] = row["has_text"] or bool((event.content or "").strip())
        elif event.kind == "tool_call":
            key, index = _message_identity(event, trace)
            row = message_row(key, message_indices[event.event_id])
            row["event_ids"].append(event.event_id)
            row["tool_call_ids"].append(str(event.call_id))
            # Native search calls join a turn already open; the unit keeps the
            # source of the event that carried it first.
            if not (event.source_ref or {}).get("native_search_call"):
                row["source_ref"] = row["source_ref"] or dict(event.source_ref)
            else:
                search_sources.setdefault(key, dict(event.source_ref))
            parent_by_call[str(event.call_id)] = key
        elif event.kind != "tool_result":
            reason = (
                event.kind if event.kind in {"context_reset", "context_trim"} else "non_agent_message"
            )
            ignored[reason] = ignored.get(reason, 0) + 1

    # A unit made only of search calls takes its source from the first one.
    for key, source in search_sources.items():
        if messages[key]["source_ref"] is None:
            messages[key]["source_ref"] = source
    model_rows = sorted(messages.values(), key=lambda row: row["message_index"])
    seen_ids: set[str] = set()
    message_id_by_key: dict[str, str] = {}
    for row in model_rows:
        message_id = model_message_id(trace.segment_of or trace_id, row["message_index"])
        if message_id in seen_ids:
            raise ValueError(f"duplicate model unit {message_id!r} in {trace_id!r}")
        seen_ids.add(message_id)
        row["call_id"] = message_id
        row["message_id"] = message_id
        message_key = row.pop("message_key")
        if not row["node_ids"]:
            # A tool-only Agent message: no visible text node exists, and none
            # is invented. It stays a unit that feedback can point to.
            row["unit_note"] = "tool_only_message_without_text_node"
        message_id_by_key[message_key] = message_id

    tool_rows: list[dict[str, Any]] = []
    indexed_calls = {call.call_id: call for call in trace.calls}
    call_cwds = {event.call_id: event.cwd for event in trace.events if event.kind == "tool_call"}
    for call in call_rows:
        call_id = str(call["call_id"])
        parent_key = parent_by_call.get(call_id)
        if parent_key is None:
            raise ValueError(f"call {call_id!r} has no tool_call event in {trace_id!r}")
        tool_rows.append(
            {
                "call_id": call_id,
                "unit_kind": "tool",
                "trace_id": trace_id,
                "task_id": trace.task_id,
                "message_id": None,
                "parent_message_id": message_id_by_key[parent_key],
                "source_ref": call.get("source_ref"),
                "node_ids": [
                    str(call.get("graph_call_node_id")),
                    *[str(node_id) for node_id in call.get("result_node_ids") or ()],
                ],
                "source": call.get("source"),
                "subset": call.get("subset"),
                "channel": call.get("channel"),
                "client": call.get("client"),
                "dialect": call.get("dialect"),
                "tool_name_raw": call.get("tool_name_raw"),
                "tool_family": call.get("tool_family"),
                "action_class": _action_class(indexed_calls[call_id], trace, call_cwds.get(call_id))
                if call_id in indexed_calls else "unknown",
            }
        )
    first_call = call_rows[0] if call_rows else {}
    for row in model_rows:
        row.update(
            {
                "source": trace.source,
                "subset": first_call.get("subset"),
                "channel": trace.channel,
                "client": first_call.get("client"),
                "dialect": trace.dialect,
                "tool_name_raw": None,
                "tool_family": "model_call",
            }
        )
    return filter_bfcl_text_call_models(tool_rows + model_rows, [trace]), ignored


def unit_by_node(units: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """Map every graph node id that belongs to a unit onto that unit's call_id."""

    mapping: dict[str, str] = {}
    for unit in units:
        for node_id in unit.get("node_ids") or ():
            previous = mapping.setdefault(str(node_id), str(unit["call_id"]))
            if previous != unit["call_id"]:
                raise ValueError(f"node {node_id!r} belongs to two units")
    return mapping


def merge_unit_predictions(
    units: Sequence[Mapping[str, Any]],
    pre_rows: Mapping[str, Mapping[str, Any]],
    post_by_trace: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Union pre-execution and after-completion detections per unit.

    A unit is REDUNDANT when any valid judgment at either timing flags it.
    Otherwise the pre verdict (tool units) or the post candidate verdict is
    kept. Model units have no pre judgment, and none is invented.
    """

    known_units = {str(unit["call_id"]) for unit in units}
    # A completion call is the model's own answer, not an action of its own.
    completion_tools = frozenset({"attempt_completion"})
    moved_hits: dict[str, list[dict[str, Any]]] = {}
    merged: list[dict[str, Any]] = []
    for unit in units:
        call_id = str(unit["call_id"])
        trace_id = str(unit["trace_id"])
        post = post_by_trace.get(trace_id)
        if post is None:
            raise ValueError(f"trace {trace_id!r} has no after-completion result")
        pre = pre_rows.get(call_id) if unit["unit_kind"] == "tool" else None
        if unit["unit_kind"] == "tool" and pre is None:
            raise ValueError(f"tool unit {call_id!r} has no pre-execution prediction")
        post_candidates = [row for row in post.get("candidates") or ()
                           if row.get("unit_call_id") == call_id]
        post_fallback = next((row for row in reversed(post_candidates)
                              if row.get("user_visible_text")),
                             post_candidates[0] if post_candidates else None)
        invalidated_pre = any(row.get("invalidates_pre") for row in post_candidates)
        node_time = post.get("node_times") or {}
        hits: list[dict[str, Any]] = []
        if pre is not None and pre.get("verdict") == "REDUNDANT" and not invalidated_pre:
            node_id = f"tool-execution:{trace_id}:{call_id}"
            hit = {
                "timing": "pre",
                "node_id": node_id,
                "position": node_time.get(node_id),
                "decided_by": pre.get("decided_by"),
                "category": pre.get("category"),
                "kind": pre.get("kind"),
                "rationale": pre.get("rationale"),
                "evidence_refs": list(pre.get("evidence_refs") or ()),
                "source": "pre_prediction",
            }
            parent = unit.get("parent_message_id")
            tool = str(unit.get("tool_name_raw") or "").casefold()
            kind = pre.get("kind")
            intent = pre.get("decided_by") == "llm" and (
                kind is None or str(kind).startswith("intent_"))
            if (intent and parent in known_units
                    and parent != call_id
                    and tool in completion_tools):
                # A completion call carries the model's own answer, so its
                # intent is counted on the message, not on the tool call.
                moved = dict(hit, unit_call_id=parent, source="pre_prediction_message")
                moved_hits.setdefault(parent, []).append(moved)
            else:
                hits.append(hit)
        hits.extend(
            {"timing": "post", **hit}
            for hit in post.get("hits") or ()
            if hit.get("unit_call_id") == call_id
        )
        hits.extend(moved_hits.get(call_id, ()))
        hits.sort(
            key=lambda hit: (
                float("inf") if hit.get("position") is None else hit["position"],
                _LAYER_RANK.get(str(hit.get("decided_by")), 9),
                str(hit.get("node_id")),
                hit["timing"],
            )
        )
        action_class = unit.get("action_class")
        for hit in hits:
            hit["action_class"] = action_class
            hit["variant"] = taxonomy_variant(hit.get("decided_by"), hit.get("kind"), action_class, hit.get("rationale"))
        if hits:
            verdict = "REDUNDANT"
            shown = hits[0]
            kind = shown.get("kind")
            decided_by, category, rationale = (
                shown.get("decided_by"),
                shown.get("category"),
                shown.get("rationale"),
            )
        else:
            fallback = pre if pre is not None and not invalidated_pre else (
                post_fallback
            )
            kind = (fallback or {}).get("kind")
            if fallback is None:
                verdict, decided_by, category, rationale = (
                    "NOT_REDUNDANT",
                    "none",
                    None,
                    "no node of this unit is a detection candidate",
                )
            else:
                verdict = str(fallback.get("verdict"))
                if verdict == "REDUNDANT":
                    # A redundant candidate whose verdict names other nodes.
                    verdict = "NOT_REDUNDANT"
                decided_by = fallback.get("decided_by")
                category = fallback.get("category")
                rationale = fallback.get("rationale")
        error_reason = None
        if verdict == "CANNOT_DECIDE":
            source = pre if pre is not None and not invalidated_pre else (post_fallback or {})
            error_reason = source.get("error_reason") or rationale or "cannot_decide"
        merged.append(
            {
                "call_id": call_id,
                "unit_kind": unit["unit_kind"],
                "trace_id": trace_id,
                "task_id": unit.get("task_id"),
                "message_id": unit.get("message_id"),
                "verdict": verdict,
                "predicted": verdict == "REDUNDANT",
                "decided_by": decided_by,
                "detector_type": decided_by,
                "category": category,
                "kind": kind,
                "action_class": action_class,
                "variant": taxonomy_variant(decided_by, kind, action_class, rationale),
                "rationale": rationale,
                "error_reason": error_reason,
                "hit_timings": sorted({hit["timing"] for hit in hits}),
                "hits": hits,
                "pre": None
                if pre is None
                else {
                    key: pre.get(key)
                    for key in (
                        "verdict",
                        "decided_by",
                        "category",
                        "kind",
                        "rationale",
                        "error_reason",
                        "prefix_hash",
                    )
                },
                "post_candidates": post_candidates,
                "incomplete": bool((pre or {}).get("incomplete"))
                or bool(post.get("incomplete")),
                **{
                    key: unit.get(key)
                    for key in (
                        "source",
                        "subset",
                        "channel",
                        "client",
                        "dialect",
                        "tool_name_raw",
                        "tool_family",
                    )
                },
                **({
                    "operation": pre["operation"],
                    "tool_family": pre["operation"] or "unclassified",
                } if pre is not None and "operation" in pre else {
                    "operation": unit.get("operation", unit.get("tool_family")),
                }),
            }
        )
    return merged


_RULE_LAYERS = frozenset({"rule1", "structural"})


def rule_records(merged: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One row per unit and timing with only what the rule layers decided.

    Timings and model fields are left out, so a structure-only run and a full
    run over the same inputs must produce identical rows (plan v4 A9). Tool
    units have a pre and a post row; model units only a post row.
    """

    records: list[dict[str, Any]] = []
    for row in merged:
        timings = ("pre", "post") if row["unit_kind"] == "tool" else ("post",)
        for timing in timings:
            hits = [
                hit
                for hit in row.get("hits") or ()
                if hit["timing"] == timing and hit.get("decided_by") in _RULE_LAYERS
            ]
            evidence = {
                str(ref)
                for hit in hits
                for ref in (
                    hit.get("node_id"),
                    hit.get("fact_node_id"),
                    hit.get("source_candidate_node_id"),
                    *(hit.get("evidence_refs") or ()),
                )
                if ref
            }
            records.append(
                {
                    "trace_id": row["trace_id"],
                    "call_id": row["call_id"],
                    "unit_kind": row["unit_kind"],
                    "timing": timing,
                    "hit": bool(hits),
                    "kinds": sorted({str(hit.get("kind")) for hit in hits}),
                    "decided_by": sorted({str(hit["decided_by"]) for hit in hits}),
                    "operation": row.get("operation", row.get("tool_family")),
                    "tool_family": row.get("tool_family"),
                    "action_class": row.get("action_class"),
                    "variants": sorted({variant for hit in hits if (variant := taxonomy_variant(
                        hit.get("decided_by"), hit.get("kind"), row.get("action_class"), hit.get("rationale"))) is not None}),
                    "evidence_nodes": sorted(evidence),
                }
            )
    return records
