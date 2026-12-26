from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterable, Mapping

from src.engine.detection.redundancy.premise_rework import scan_premise_rework
from src.engine.detection.redundancy.recall import recall_candidates
from src.engine.detection.redundancy.structural_facts import scan_repeat_error

if TYPE_CHECKING:
    from src.engine.detection.redundancy.premise_rework import PremiseReworkScan
    from src.engine.detection.redundancy.structural_facts import RepeatErrorCandidate


@dataclass(frozen=True)
class AffectedCandidatePlan:
    affected_candidate_node_ids: frozenset[str]
    no_longer_candidate_node_ids: frozenset[str]
    # E-r2 first node id -> digest of its evidence, to diff on the next pass.
    premise_rework_state: dict[str, str] = field(default_factory=dict)
    # Repeat-error later node id -> digest of its evidence.
    repeat_error_state: dict[str, str] = field(default_factory=dict)


def premise_rework_state(
    graph,
    scan: "PremiseReworkScan | None" = None,
) -> dict[str, str]:
    """Each current E-r2 candidate's first node id -> digest of its evidence.

    A plain recompute over the graph seen so far; a redo arriving in a later
    delta never touches the first trip itself, so this diff is what brings
    the first trip back for judgment.  Callers that already scanned the same
    graph pass *scan* and spare the second full walk.
    """
    state: dict[str, str] = {}
    current_scan = scan_premise_rework(graph) if scan is None else scan
    for first_id, found in current_scan.candidates.items():
        payload = [
            found.failure_node_id,
            found.result_hash,
            found.result_excerpt,
            found.redo_node_id,
            found.redo_command,
            found.evidence_available_at,
            [ref.node_id for ref in found.prefix_evidence],
        ]
        state[first_id] = hashlib.sha256(
            json.dumps(payload, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
    return state


def repeat_error_state(
    graph,
    scan: "dict[str, RepeatErrorCandidate] | None" = None,
) -> dict[str, str]:
    """Each current repeat-error candidate's later node id -> evidence digest.

    A later call's error arriving in a delta does not touch the execution
    node itself, so this diff is what brings that node back for judgment.
    """
    state: dict[str, str] = {}
    current_scan = scan_repeat_error(graph) if scan is None else scan
    for later_id, found in current_scan.items():
        payload = [
            found.earlier_call_id,
            found.earlier_error_id,
            list(found.between_node_ids),
        ]
        state[later_id] = hashlib.sha256(
            json.dumps(payload, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
    return state


def plan_affected_candidates(
    graph,
    delta,
    *,
    fact_changed_node_ids: Iterable[str] = (),
    previous_candidate_ids: Iterable[str] = (),
    previous_finding_node_ids: Iterable[str] = (),
    retry_node_ids: Iterable[str] = (),
    previous_intent_turns: Iterable[object] = (),
    current_intent_turns: Iterable[object] = (),
    previous_premise_rework: Mapping[str, str] | None = None,
    premise_rework_scan: "PremiseReworkScan | None" = None,
    previous_repeat_error: Mapping[str, str] | None = None,
    repeat_error_scan: "dict[str, RepeatErrorCandidate] | None" = None,
) -> AffectedCandidatePlan:
    """Conservatively invalidate candidates touched by graph/fact changes."""
    current_candidates = {candidate.node_id for candidate in recall_candidates(graph)}
    previous = set(previous_candidate_ids)
    previous_premise_rework = previous_premise_rework or {}
    current_premise_rework = premise_rework_state(graph, scan=premise_rework_scan)
    previous_repeat_error = previous_repeat_error or {}
    current_repeat_error = repeat_error_state(graph, scan=repeat_error_scan)
    touched = (
        set(delta.new_node_ids)
        | set(delta.updated_node_ids)
        | set(delta.removed_node_ids)
        | set(delta.changed_edge_endpoint_ids)
        | set(fact_changed_node_ids)
        | set(previous_finding_node_ids)
        | set(retry_node_ids)
        | {
            first_id
            for first_id in set(previous_premise_rework) | set(current_premise_rework)
            if previous_premise_rework.get(first_id) != current_premise_rework.get(first_id)
        }
        | {
            later_id
            for later_id in set(previous_repeat_error) | set(current_repeat_error)
            if previous_repeat_error.get(later_id) != current_repeat_error.get(later_id)
        }
    )

    queue = list(set(delta.changed_edge_endpoint_ids))
    downstream = set(queue)
    while queue:
        node_id = queue.pop()
        if node_id not in graph.nodes:
            continue
        for edge in graph.out_edges_of(node_id):
            target = edge.target_node_id
            if target not in downstream:
                downstream.add(target)
                queue.append(target)
    touched.update(downstream)

    new_prompt_times = [
        graph.nodes[node_id].when_start
        for node_id in delta.new_node_ids
        if node_id in graph.nodes and graph.nodes[node_id].kind == "prompt"
    ]
    if new_prompt_times:
        earliest = min(new_prompt_times)
        touched.update(
            node_id
            for node_id in current_candidates
            if graph.nodes[node_id].when_start >= earliest
        )

    previous_turns = tuple(previous_intent_turns)
    current_turns = tuple(current_intent_turns)
    if previous_turns and previous_turns != current_turns:
        first_difference = next(
            (
                index
                for index, pair in enumerate(zip(previous_turns, current_turns))
                if pair[0] != pair[1]
            ),
            min(len(previous_turns), len(current_turns)),
        )
        changed_times = [
            turn.when_start
            for turns in (previous_turns, current_turns)
            for turn in turns[first_difference:first_difference + 1]
        ]
        if changed_times:
            cutoff = min(changed_times)
            touched.update(
                node_id
                for node_id in current_candidates
                if graph.nodes[node_id].when_start >= cutoff
            )

    return AffectedCandidatePlan(
        affected_candidate_node_ids=frozenset(touched & current_candidates),
        no_longer_candidate_node_ids=frozenset(previous - current_candidates),
        premise_rework_state=current_premise_rework,
        repeat_error_state=current_repeat_error,
    )
