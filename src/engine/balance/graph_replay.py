"""Adapt causal-graph facts into source-neutral Rule ① replay actions.

The adapter deliberately never calls ``structural_facts``.  A2/B1 come from
tool identity and target writes; the independent label comes only from a tool
result's deterministic dataflow consumers and result-content replacement.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace

from src.engine.balance.replay import (
    COMMAND_RETRY,
    COMPACTION,
    FILE_READ,
    WRITE,
    ReplayAction,
)
from src.engine.modeling.graph.edges import CausalEdge, CausalGraph
from src.engine.modeling.graph.nodes import BehaviorNode
from src.engine.modeling.tool_action_identity import compute_core_action_identity
from src.engine.semantics.tools import _FILE_READ_TOOLS, _FILE_WRITE_TOOLS

_COMMAND_TOOLS = frozenset({"Bash", "WorkspaceBash"})
_TERMINAL_STATUSES = frozenset({"completed", "failed"})


@dataclass(frozen=True)
class _Occurrence:
    """One collapsed tool call from its decision/execution/result nodes."""

    action_id: str
    anchor: BehaviorNode
    result: BehaviorNode | None
    keys: dict[str, str]


def _node_order(node: BehaviorNode) -> tuple[float, float, str]:
    return (node.when_start, node.when_end, node.node_id)


def _collapse_occurrences(graph: CausalGraph) -> tuple[_Occurrence, ...]:
    grouped: dict[str, list[BehaviorNode]] = {}
    for node in graph.nodes.values():
        if node.kind not in {"tool_decision", "tool_execution", "tool_result"}:
            continue
        tool_use_id = (node.entity_keys or {}).get("tool_use_id")
        key = f"tool:{tool_use_id}" if tool_use_id else f"node:{node.node_id}"
        grouped.setdefault(key, []).append(node)

    occurrences: list[_Occurrence] = []
    for nodes in grouped.values():
        execution_nodes = [node for node in nodes if node.kind == "tool_execution"]
        decision_nodes = [node for node in nodes if node.kind == "tool_decision"]
        result_nodes = [node for node in nodes if node.kind == "tool_result"]
        anchor = min(execution_nodes or decision_nodes or result_nodes, key=_node_order)
        result = max(result_nodes, key=_node_order) if result_nodes else None

        keys: dict[str, str] = dict(anchor.entity_keys or {})
        for node in sorted(nodes, key=_node_order):
            for key, value in (node.entity_keys or {}).items():
                keys.setdefault(key, value)
        action_id = keys.get("tool_use_id") or anchor.node_id
        occurrences.append(
            _Occurrence(
                action_id=action_id,
                anchor=anchor,
                result=result,
                keys=keys,
            )
        )

    return tuple(sorted(occurrences, key=lambda item: _node_order(item.anchor)))


def _detail_payload(keys: dict[str, str]) -> dict:
    detail = keys.get("action_detail")
    if not detail:
        return {}
    try:
        parsed = json.loads(detail)
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _file_target(keys: dict[str, str]) -> str | None:
    for key in ("file_path", "notebook_path"):
        value = keys.get(key)
        if value:
            return str(value)

    payload = _detail_payload(keys)
    for key in ("file_path", "notebook_path"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            return value
    path = payload.get("path")
    pattern = payload.get("pattern")
    if path or pattern:
        return f"{path or ''}\x00{pattern or ''}"
    return None


def _write_paths(keys: dict[str, str]) -> tuple[str, ...]:
    """Paths an adapter proved written (``write_paths``, a JSON list)."""
    try:
        paths = json.loads(keys.get("write_paths") or "[]")
    except (TypeError, ValueError):
        return ()
    if not isinstance(paths, list):
        return ()
    return tuple(path for path in paths if isinstance(path, str) and path)


def _terminal_fields(result: BehaviorNode | None) -> tuple[str, bool]:
    if result is None or result.status not in _TERMINAL_STATUSES:
        return "", False
    return f"tool_result:{result.status}", True


def _deterministic_dataflow_from(
    graph: CausalGraph,
    node: BehaviorNode,
) -> tuple[list[CausalEdge], bool]:
    edges = [edge for edge in graph.out_edges_of(node.node_id) if edge.edge_type == "dataflow"]
    deterministic = [
        edge for edge in edges if edge.source_confidence == "deterministic"
    ]
    has_unproven_dataflow = bool(edges) and len(deterministic) != len(edges)
    return deterministic, has_unproven_dataflow


def _has_prior_same_content_source(
    graph: CausalGraph,
    *,
    current: BehaviorNode,
    consumer_id: str,
    result_hash: str,
) -> bool:
    for edge in graph.in_edges_of(consumer_id):
        if edge.edge_type != "dataflow" or edge.source_confidence != "deterministic":
            continue
        if edge.source_node_id == current.node_id:
            continue
        source = graph.get_node(edge.source_node_id)
        if source is None or source.kind != "tool_result":
            continue
        if source.entity_keys.get("result_hash") != result_hash:
            continue
        if _node_order(source) < _node_order(current):
            return True
    return False


def _truth_from_contribution(
    graph: CausalGraph,
    result: BehaviorNode | None,
) -> bool | None:
    """Return independent contribution truth, or ``None`` if evidence is incomplete."""

    terminal_event, _ = _terminal_fields(result)
    if not terminal_event or result is None:
        return None

    consumers, has_unproven_dataflow = _deterministic_dataflow_from(graph, result)
    if not consumers:
        return None if has_unproven_dataflow else True

    result_hash = result.entity_keys.get("result_hash")
    if not result_hash:
        return None
    if has_unproven_dataflow:
        return None
    if all(
        _has_prior_same_content_source(
            graph,
            current=result,
            consumer_id=edge.target_node_id,
            result_hash=result_hash,
        )
        for edge in consumers
    ):
        return True
    return False


_PROMPT_TEXT_PREFIX = "prompt: "

PromptEntry = tuple[tuple[float, float, str], str]


def _user_prompt_texts(graph: CausalGraph) -> tuple[PromptEntry, ...]:
    """Ordered ``(order_key, text)`` for user-authored prompt nodes (issue #73).

    Only nodes tagged ``intent_source == "user_prompt"`` count, so agent/tool
    activity cannot masquerade as a user request.  The leading ``"prompt: "``
    marker written by the graph builder is stripped, leaving the raw user text
    for verbatim matching.
    """

    prompts: list[PromptEntry] = []
    for node in graph.nodes.values():
        if node.kind != "prompt":
            continue
        if (node.entity_keys or {}).get("intent_source") != "user_prompt":
            continue
        text = node.what or ""
        if text.startswith(_PROMPT_TEXT_PREFIX):
            text = text[len(_PROMPT_TEXT_PREFIX) :]
        prompts.append((_node_order(node), text))
    prompts.sort(key=lambda item: item[0])
    return tuple(prompts)


def _latest_user_prompt_text(
    prompts: tuple[PromptEntry, ...],
    anchor_order: tuple[float, float, str],
) -> str:
    """Text of the most recent user prompt at or before ``anchor_order``.

    Scopes the verbatim match to the current user turn, so a stale mention in
    an earlier message cannot suppress a later redundant reread.
    """

    latest = ""
    for order, text in prompts:
        if order <= anchor_order:
            latest = text
        else:
            break
    return latest


def _named_verbatim(text: str, needles: tuple[str, ...]) -> bool:
    if not text:
        return False
    return any(needle and needle in text for needle in needles)


def _read_needles(target: str | None) -> tuple[str, ...]:
    """Verbatim strings a user could type to name a read target: path + base."""

    if not target:
        return ()
    needles: list[str] = []
    for part in target.split("\x00"):
        part = part.strip()
        if not part:
            continue
        needles.append(part)
        base = os.path.basename(part)
        if base and base != part:
            needles.append(base)
    return tuple(needles)


def _action_from_occurrence(
    graph: CausalGraph,
    occurrence: _Occurrence,
    prompts: tuple[PromptEntry, ...],
) -> ReplayAction | None:
    keys = occurrence.keys
    tool_name = keys.get("tool_name", "")
    terminal_event, observable = _terminal_fields(occurrence.result)
    tool_use_id = keys.get("tool_use_id") or None

    if tool_name in _FILE_WRITE_TOOLS:
        return ReplayAction(
            action_id=occurrence.action_id,
            subtype=WRITE,
            target=_file_target(keys),
            tool_use_id=tool_use_id,
        )

    prompt_text = _latest_user_prompt_text(prompts, _node_order(occurrence.anchor))

    if tool_name in _FILE_READ_TOOLS:
        target = _file_target(keys)
        return ReplayAction(
            action_id=occurrence.action_id,
            subtype=FILE_READ,
            target=target,
            strict_identity=keys.get("tool_input_hash"),
            terminal_event=terminal_event,
            observable=observable,
            truth_deletable=_truth_from_contribution(graph, occurrence.result),
            tool_use_id=tool_use_id,
            user_requested=_named_verbatim(prompt_text, _read_needles(target)),
        )

    if tool_name in _COMMAND_TOOLS:
        strict_identity = keys.get("action_identity")
        command = keys.get("action_command")
        relaxed_identity = compute_core_action_identity(tool_name, command)
        target_identity = relaxed_identity or strict_identity
        needles = tuple(n for n in (command, target_identity) if n)
        return ReplayAction(
            action_id=occurrence.action_id,
            subtype=COMMAND_RETRY,
            target=f"command:{target_identity}" if target_identity else None,
            strict_identity=strict_identity,
            relaxed_identity=relaxed_identity,
            terminal_event=terminal_event,
            observable=observable,
            truth_deletable=_truth_from_contribution(graph, occurrence.result),
            tool_use_id=tool_use_id,
            user_requested=_named_verbatim(prompt_text, needles),
        )

    return None


def actions_from_graph(graph: CausalGraph) -> tuple[ReplayAction, ...]:
    """Return ordered Rule ① candidate/write facts from an existing graph.

    Only file reads, known file writes, and external command executions enter
    this first experiment.  Other tools and redundancy types are intentionally
    deferred instead of being coerced into either the detector or the truth.

    Compaction lifecycle nodes (issue #73) are interleaved as ``COMPACTION``
    marker actions so the offline scorer applies the same global read-
    invalidation barrier the live hook does; user prompts that name a target
    verbatim in the current turn set ``user_requested`` on that action.
    """

    prompts = _user_prompt_texts(graph)
    ordered: list[tuple[tuple[float, float, str], ReplayAction]] = []
    for occurrence in _collapse_occurrences(graph):
        action = _action_from_occurrence(graph, occurrence, prompts)
        if action is None:
            continue
        write_paths = _write_paths(occurrence.keys) if action.subtype == WRITE else None
        if write_paths:
            # One certain write per patched file, all owned by the same call.
            for path in write_paths:
                ordered.append((_node_order(occurrence.anchor), replace(action, target=path)))
            continue
        ordered.append((_node_order(occurrence.anchor), action))
    for node in graph.nodes.values():
        if node.kind != "lifecycle_event" or node.what != "compaction":
            continue
        ordered.append(
            (
                _node_order(node),
                ReplayAction(
                    action_id=node.node_id,
                    subtype=COMPACTION,
                    target=None,
                ),
            )
        )
    ordered.sort(key=lambda item: item[0])
    return tuple(action for _, action in ordered)
