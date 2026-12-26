"""After-completion RQ1 pass: locate redundant nodes once on the complete graph.

Candidates are every ``tool_execution`` and ``llm_decision`` node, built
directly because replayed nodes carry no token or latency cost. The steps
after candidate selection reuse the locator pipeline: structural facts,
upstream-only chains, ``StructuralJudge``, one session ``IntentModel`` whose
checklists are cut at each candidate's position, and ``build_locator_report``.
Structural facts keyed on ``tool_result`` nodes (``zero_info_repeat``) are
kept as their own hits, because no execution candidate looks them up.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from src.engine.balance.replay import ReplayAction
from src.engine.detection.redundancy.completion_detection import (
    CompletionJudgment,
    _CANDIDATE_KINDS,
    _cannot_decide,
    judge_completed_graph,
)
from src.engine.detection.redundancy.intent import IntentChecklist
from src.engine.detection.redundancy.e_scope import e_scope_class
from src.engine.evaluation.detector import _INCOMPLETE_PROVIDER_ERRORS
from src.engine.modeling.graph.edges import CausalGraph
from src.engine.modeling.graph.nodes import is_silent_reply

POST_DETECTION_VERSION = "rq1-post-2"  # rq1-algo-2: repeat_error:v2, reply_repeat:v2 defaults


@dataclass
class PostResult:
    trace_id: str
    candidates: list[dict[str, Any]] = field(default_factory=list)
    hits: list[dict[str, Any]] = field(default_factory=list)
    node_times: dict[str, float] = field(default_factory=dict)
    provider_errors: list[dict[str, Any]] = field(default_factory=list)
    incomplete: bool = False
    stats: dict[str, Any] = field(default_factory=dict)
    new_checklists: dict[str, IntentChecklist] = field(default_factory=dict)
    new_checklist_failures: dict[str, str] = field(default_factory=dict)


def locate_after_completion(
    trace_id: str,
    graph: CausalGraph,
    rule1_state: tuple[ReplayAction, ...],
    unit_of_node: Mapping[str, str],
    *,
    provider: Any | None,
    mode: str,
    checklists: Mapping[str, IntentChecklist] | None = None,
    failed_checklists: Mapping[str, str] | None = None,
    pre_predictions: Mapping[str, Mapping[str, Any]] | None = None,
) -> PostResult:
    started = time.monotonic()
    result = PostResult(
        trace_id=trace_id,
        node_times={node_id: node.when_start for node_id, node in graph.nodes.items()},
    )
    pre_predictions = pre_predictions or {}
    judgment = judge_completed_graph(
        trace_id, graph, provider=provider, mode=mode,
        checklists=checklists, failed_checklists=failed_checklists,
        pre_by_node={node_id: pre_predictions[unit] for node_id, unit in unit_of_node.items()
                     if unit in pre_predictions},
    )
    facts = judgment.facts
    premise_scan = judgment.premise_scan
    repeat_error_candidates = judgment.repeat_error_candidates
    low_yield_candidates = judgment.low_yield_candidates
    result_counts = judgment.result_counts
    premise_candidates = judgment.premise_candidates
    premise_excluded = judgment.premise_excluded
    prepared = judgment.prepared
    resolved = judgment.resolved
    semantic = judgment.semantic
    reused = judgment.reused
    scope_sent = judgment.scope_sent
    scope_skipped = judgment.scope_skipped
    recording = judgment.recording
    llm_stats = judgment.llm_stats
    report = judgment.report
    result.new_checklists = judgment.new_checklists
    result.new_checklist_failures = judgment.new_checklist_failures

    for item in prepared:
        node_id = item.candidate.node_id
        if node_id in reused:
            pre = reused[node_id]
            result.candidates.append({
                "node_id": node_id, "node_kind": graph.nodes[node_id].kind,
                **({"user_visible_text": e_scope_class(graph.nodes[node_id]) == "user_visible_text"}
                   if graph.nodes[node_id].kind == "llm_decision" else {}),
                "unit_call_id": unit_of_node.get(node_id),
                "position": graph.nodes[node_id].when_start,
                **{key: pre.get(key) for key in ("verdict", "decided_by", "category", "kind", "rationale", "error_reason")},
                "reused_from_pre": True,
            })
            continue
        verdict, decided_by = resolved.get(
            node_id, (_cannot_decide("missing_detector_verdict"), "none")
        )
        result.candidates.append(
            {
                "node_id": node_id,
                "node_kind": graph.nodes[node_id].kind,
                **({"user_visible_text": e_scope_class(graph.nodes[node_id]) == "user_visible_text"}
                   if graph.nodes[node_id].kind == "llm_decision" else {}),
                "unit_call_id": unit_of_node.get(node_id),
                "position": graph.nodes[node_id].when_start,
                "verdict": verdict.verdict,
                "decided_by": decided_by,
                "category": verdict.category,
                "kind": verdict.kind,
                "rationale": verdict.rationale,
                "redundant_node_ids": list(verdict.redundant_node_ids),
                **({"invalidates_pre": True} if node_id in judgment.invalidated_pre else {}),
            }
        )

    seen: set[str] = set()
    known_units = set(unit_of_node.values())

    def hit_unit(node_id: str, decided_by: str | None, kind: str | None) -> str | None:
        """A completion call is the model's own answer; other intent stays on its tool call."""
        intent = decided_by == "llm" and (
            kind is None or str(kind).startswith("intent_"))
        if intent:
            keys = graph.nodes[node_id].entity_keys
            message = keys.get("agent_message_unit")
            tool = str(keys.get("tool_name") or "").casefold()
            if message in known_units and tool == "attempt_completion":
                return message
        return unit_of_node.get(node_id)

    for finding in report.findings:
        seen.add(finding.node_id)
        result.hits.append(
            {
                "node_id": finding.node_id,
                "unit_call_id": hit_unit(finding.node_id, finding.decided_by, finding.kind),
                "position": graph.nodes[finding.node_id].when_start,
                "decided_by": finding.decided_by,
                "category": finding.category,
                "kind": finding.kind,
                "rationale": finding.rationale,
                "source": "candidate",
                "source_candidate_node_id": finding.criteria.get(
                    "source_candidate_node_id"
                ),
            }
        )
    for fact_node_id, verdict in sorted(facts.items()):
        if verdict.verdict != "REDUNDANT":
            continue
        for node_id in verdict.redundant_node_ids:
            if node_id in seen or node_id not in graph.nodes:
                continue
            if graph.nodes[node_id].kind == "prompt":
                continue
            if is_silent_reply(graph.nodes[node_id]):
                continue
            seen.add(node_id)
            result.hits.append(
                {
                    "node_id": node_id,
                    "unit_call_id": unit_of_node.get(node_id),
                    "position": graph.nodes[node_id].when_start,
                    "decided_by": "structural",
                    "category": verdict.category,
                    "kind": verdict.kind,
                    "rationale": verdict.rationale,
                    "source": "structural_fact",
                    "fact_node_id": fact_node_id,
                }
            )

    model_hits = {hit["unit_call_id"] for hit in result.hits if hit["kind"] == "idle_loop:v1"}
    for hit in list(result.hits):
        node = graph.nodes[hit["node_id"]]
        message = node.entity_keys.get("agent_message_unit")
        if hit["kind"] != "idle_loop:v1" or node.kind != "tool_execution" or not message or message in model_hits:
            continue
        model_hits.add(message)
        result.hits.append({**hit, "unit_call_id": message, "source": "idle_loop_round"})

    result.provider_errors = [
        {
            "stage": error.stage,
            "error_kind": error.error_kind,
            "intent_prefix_id": error.intent_prefix_id,
            "candidate_id": error.candidate_id,
            "http_status": error.http_status,
        }
        for error in recording.errors
    ]
    result.incomplete = any(
        error.error_kind in _INCOMPLETE_PROVIDER_ERRORS for error in recording.errors
    )
    decided = {}
    for row in result.candidates:
        key = f"{row['decided_by']}:{row['verdict']}"
        decided[key] = decided.get(key, 0) + 1
    result.stats = {
        "requests_by_stage": dict(recording.requests_by_stage),
        "format_retry_count_by_stage": dict(recording.format_retry_count_by_stage),
        "format_retry_recovered_by_stage": dict(recording.format_retry_recovered_by_stage),
        "checklist_cache_hits": 0,
        "checklist_failure_cache_hits": 0,
        "reused_from_pre_count": len(reused),
        "e_scope_sent_by_class": dict(sorted(scope_sent.items())),
        "e_scope_skipped_by_class": dict(sorted(scope_skipped.items())),
        "candidate_count": len(prepared),
        "premise_rework_candidate_count": len(premise_candidates),
        "premise_rework_multi_result_call_count": sum(count > 1 for count in result_counts.values()),
        "premise_rework_multi_result_ambiguous_failure_count": sum(
            "shared by several recorded calls" in reason for _, reason in premise_scan.unknown),
        "premise_rework_whole_call_excluded_count": len(premise_excluded),
        "premise_rework_whole_call_excluded_node_ids": premise_excluded,
        "premise_rework_unknown": list(premise_scan.unknown),
        "premise_rework_coverage_notes": list(premise_scan.notes),
        "repeat_error_candidate_count": len(repeat_error_candidates),
        "low_yield_candidate_count": len(low_yield_candidates),
        "structural_candidate_count": sum(
            1 for item in prepared if item.structural_verdict is not None
        ),
        "semantic_candidate_count": len(semantic),
        "empty_model_text_count": sum(
            1 for row in result.candidates if row["rationale"] == "empty_model_text"
        ),
        "result_fact_hit_count": sum(
            1 for hit in result.hits if hit["source"] == "structural_fact"
        ),
        "hit_count": len(result.hits),
        "unmapped_hit_count": sum(1 for hit in result.hits if not hit["unit_call_id"]),
        "verdicts_by_layer": dict(sorted(decided.items())),
        "seconds": round(time.monotonic() - started, 3),
        **llm_stats,
    }
    return result
