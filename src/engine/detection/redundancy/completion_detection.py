"""Node-level after-completion judgment on a complete graph: candidates, rules and the model judge."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from src.engine import settings
from src.engine.balance.shell_forms import premise_rework_eligible
from src.engine.detection.redundancy.chain import extract_chain
from src.engine.detection.redundancy.e_scope import e_scope_class, e_scope_reason
from src.engine.detection.redundancy.intent import IntentChecklist, build_intent_model
from src.engine.detection.redundancy.judge import (
    IntentJudge,
    RedundancyVerdict,
    StructuralJudge,
)
from src.engine.detection.redundancy.pipeline import (
    LocatorReport,
    PreparedCandidate,
    _low_yield_evidence,
    _premise_rework_evidence,
    _repeat_error_evidence,
    build_locator_report,
    resolve_prepared_candidates,
)
from src.engine.detection.redundancy.premise_rework import (
    PremiseReworkCandidate,
    PremiseReworkScan,
    scan_premise_rework,
)
from src.engine.detection.redundancy.provider_runtime import _RecordingProvider
from src.engine.detection.redundancy.recall import Candidate
from src.engine.detection.redundancy.request_detection import RQ1_POST_DETECTORS
from src.engine.detection.redundancy.result_comparison import changed_result, result_dependent
from src.engine.detection.redundancy.structural_facts import (
    LowYieldCandidate,
    RepeatErrorCandidate,
    compute_structural_facts,
    scan_low_yield,
    scan_repeat_error,
)
from src.engine.modeling.graph.edges import CausalGraph
from src.engine.modeling.graph.nodes import is_silent_reply
from src.engine.modeling.graph.queries import GraphIndex

_CANDIDATE_KINDS = frozenset({"tool_execution", "llm_decision"})


def _cannot_decide(rationale: str) -> RedundancyVerdict:
    return RedundancyVerdict(
        "CANNOT_DECIDE", category="goal_inflation", rationale=rationale
    )


@dataclass
class CompletionJudgment:
    facts: dict[str, RedundancyVerdict]
    premise_scan: PremiseReworkScan
    repeat_error_candidates: dict[str, RepeatErrorCandidate]
    low_yield_candidates: dict[str, LowYieldCandidate]
    result_counts: Counter[tuple[str, Any]]
    premise_candidates: dict[str, PremiseReworkCandidate]
    premise_excluded: list[str]
    prepared: list[PreparedCandidate]
    resolved: dict[str, tuple[RedundancyVerdict, str]]
    semantic: list[PreparedCandidate]
    reused: dict[str, Mapping[str, Any]]
    scope_sent: Counter[str]
    scope_skipped: Counter[str]
    recording: _RecordingProvider
    llm_stats: dict[str, Any]
    report: LocatorReport
    new_checklists: dict[str, IntentChecklist] = field(default_factory=dict)
    new_checklist_failures: dict[str, str] = field(default_factory=dict)
    invalidated_pre: set[str] = field(default_factory=set)


def judge_completed_graph(
    trace_id: str,
    graph: CausalGraph,
    *,
    provider: Any | None,
    mode: str,
    checklists: Mapping[str, IntentChecklist] | None = None,
    failed_checklists: Mapping[str, str] | None = None,
    pre_by_node: Mapping[str, Mapping[str, Any]] | None = None,
) -> CompletionJudgment:
    """Judge every candidate node of a complete graph; no evaluation units involved.

    ``pre_by_node`` maps a node id to the call-time verdict already recorded for it;
    a plain tool node with one is reused instead of being judged again.
    """
    idx = GraphIndex(graph)
    new_checklists: dict[str, IntentChecklist] = {}
    new_checklist_failures: dict[str, str] = {}
    # The whole graph, with the detectors that fire after completion. Reads without a
    # successful result never enter an evidence list, so they cover nothing. A4: the
    # failed-edit and command/bookkeeping forms are only visible once results exist.
    post_detectors = list(RQ1_POST_DETECTORS)
    if settings.enabled("RQ1_A3_KNOWN_CONTENT"):
        post_detectors.append("replace_mismatch")
    if settings.enabled("RQ1_A3_B1_SPEC"):
        post_detectors.append("noop_write")
    facts = compute_structural_facts(graph, detectors=post_detectors)
    from src.engine.detection.redundancy.request_detection import _rule1_from_node

    confirmed = {node.node_id for node in idx.protocol_executions("rq1-v1")
                 if any(entry.get("result_confirmed") for entry in json.loads(
                     node.entity_keys.get("evidence_valid_observations") or "[]"))}
    repeats = compute_structural_facts(graph, detectors=["repetition_read"]) if confirmed else {}
    for node_id in confirmed:
        if node_id in facts:
            continue
        if node_id in repeats:
            facts[node_id] = repeats[node_id]
            continue
        decision = _rule1_from_node(graph, idx.require(node_id), idx=idx)
        if decision is not None and decision[1].deletable:
            facts[node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[node_id], category="irrelevant_read",
                kind="repetition_read:v1", rationale="structural: prior read confirmed by its own result")
    changed = {node.node_id for node in idx.protocol_executions("rq1-v1")
               if changed_result(graph, node, idx=idx)}
    facts = {node_id: verdict for node_id, verdict in facts.items()
             if not any(node in changed and result_dependent({"kind": verdict.kind}, idx.node(node))
                        for node in verdict.redundant_node_ids)}
    invalidated_pre = {node_id for node_id, pre in (pre_by_node or {}).items()
                       if node_id in changed and pre.get("verdict") == "REDUNDANT"
                       and result_dependent(pre, idx.node(node_id))}
    structural_judge = StructuralJudge(facts)
    premise_scan = scan_premise_rework(graph)
    repeat_error_candidates = scan_repeat_error(graph, idx=idx)
    low_yield_candidates = scan_low_yield(graph, idx=idx)
    result_counts = Counter((node.session_id, node.entity_keys.get("tool_use_id"))
                            for node in idx.nodes_of_kind("tool_result")
                            if node.entity_keys.get("tool_use_id"))
    premise_candidates = {}
    premise_excluded = []
    for node_id, found in premise_scan.candidates.items():
        missing = found.premise.get("identity") if found.premise.get("kind") == "missing_binary" else None
        if premise_rework_eligible(found.first_command, missing):
            premise_candidates[node_id] = found
        else:
            premise_excluded.append(node_id)

    nodes = sorted(
        (node for node in idx.nodes_of_kind(*_CANDIDATE_KINDS) if not is_silent_reply(node)),
        key=lambda node: (node.when_start, node.node_id),
    )
    prepared: list[PreparedCandidate] = []
    resolved: dict[str, tuple[RedundancyVerdict, str]] = {}
    semantic: list[PreparedCandidate] = []
    reused: dict[str, Mapping[str, Any]] = {}
    scope_sent = Counter()
    scope_skipped = Counter()
    for order, node in enumerate(nodes):
        structural_verdict = structural_judge.judge_or_abstain(node.node_id)
        premise = premise_candidates.get(node.node_id) if structural_verdict is None else None
        repeat = (
            repeat_error_candidates.get(node.node_id)
            if structural_verdict is None and premise is None
            else None
        )
        low = (
            low_yield_candidates.get(node.node_id)
            if structural_verdict is None and premise is None and repeat is None
            else None
        )
        candidate = Candidate(
            node_id=node.node_id,
            resource_cost=0,
            evidence={
                "what": node.what or "",
                "kind": node.kind,
                "entity_keys": dict(node.entity_keys or {}),
                **({"premise_rework": _premise_rework_evidence(graph, premise)} if premise is not None else {}),
                **({"repeat_error": _repeat_error_evidence(graph, repeat)} if repeat is not None else {}),
                **({"low_yield": _low_yield_evidence(graph, low)} if low is not None else {}),
            },
            kind=(
                premise.kind if premise is not None
                else repeat.kind if repeat is not None
                else low.kind if low is not None
                else None
            ),
            category=(
                premise.category if premise is not None
                else "idle_loop" if repeat is not None
                else low.category if low is not None
                else "goal_inflation"
            ),
        )
        item = PreparedCandidate(
            order=order,
            candidate=candidate,
            chain=extract_chain(graph, node.node_id, idx=idx),
            structural_verdict=structural_verdict,
        )
        prepared.append(item)
        if item.structural_verdict is not None:
            continue
        pre = (pre_by_node or {}).get(node.node_id)
        if node.node_id in invalidated_pre:
            pre = None
        if (node.kind == "tool_execution" and premise is None and repeat is None
                and low is None and pre is not None):
            reused[node.node_id] = pre
            continue
        scope = e_scope_class(node)
        reason = (
            e_scope_reason(node)
            if premise is None and repeat is None and low is None
            else None
        )
        if (node.kind == "llm_decision" and
                node.entity_keys.get("text_visibility_protocol") == "rq1-v1" and
                "visible_text" in node.entity_keys):
            candidate.evidence["what"] = node.entity_keys["visible_text"]
        if reason:
            scope_skipped[scope] += 1
            resolved[node.node_id] = (_cannot_decide(reason), "none")
        elif node.kind == "llm_decision" and not (node.what or "").strip():
            # An Agent message without visible text gives the judge nothing
            # to map; it is not sent and stays an abstention.
            resolved[node.node_id] = (_cannot_decide("empty_model_text"), "none")
            scope_skipped["empty_model_text"] += 1
        elif mode != "full":
            if premise is None and repeat is None and low is None:
                scope_skipped[scope] += 1
            if premise is not None:
                verdict = RedundancyVerdict(
                    "CANNOT_DECIDE", category="goal_inflation", kind=premise.kind,
                    rationale="premise_rework_second_stage_disabled",
                )
            elif repeat is not None:
                verdict = RedundancyVerdict(
                    "CANNOT_DECIDE", category="idle_loop", kind=repeat.kind,
                    rationale="repeat_error_second_stage_disabled",
                )
            elif low is not None:
                verdict = RedundancyVerdict(
                    "CANNOT_DECIDE", category="irrelevant_read", kind=low.kind,
                    rationale="low_yield_second_stage_disabled",
                )
            else:
                verdict = _cannot_decide("semantic_detection_disabled")
            resolved[node.node_id] = (verdict, "none")
        else:
            if premise is None and repeat is None and low is None:
                scope_sent[scope] += 1
            semantic.append(item)

    recording = _RecordingProvider(provider, f"post:{trace_id}")
    llm_stats: dict[str, Any] = {}
    if semantic:
        intent_model = build_intent_model(graph, recording, idx=idx)
        intent_model.seed_persisted_checklists(dict(checklists or {}), dict(failed_checklists or {}))
        judge = IntentJudge(recording, intent_model)
        try:
            resolved.update(resolve_prepared_candidates(semantic, judge))
        except Exception:  # noqa: BLE001 -- keep failures as run evidence.
            recording._record(stage="post_intent_resolution", error_kind="unexpected_error")
            for item in semantic:
                resolved[item.candidate.node_id] = (
                    _cannot_decide("unexpected_error"),
                    "llm",
                )
        new_checklists = intent_model.new_checklists
        new_checklist_failures = intent_model.new_checklist_failures
        llm_stats = {
            "checklist_cache_hits": intent_model.checklist_cache_hit_count,
            "checklist_failure_cache_hits": intent_model.checklist_failure_cache_hit_count,
            "checklist_request_count": intent_model.checklist_request_count,
            "records_request_count": intent_model.checklist_request_count,
            "mapping_request_count": judge.mapping_request_count,
            "confirm_request_count": judge.confirm_request_count,
            "trigger_request_count": judge.trigger_request_count,
            "trigger_skipped_by_filter": judge.trigger_skipped_by_filter,
            "llm_candidate_count": judge.llm_candidate_count,
        }
    for item in prepared:
        if item.structural_verdict is not None:
            resolved[item.candidate.node_id] = (item.structural_verdict, "structural")

    report = build_locator_report(
        graph, [item for item in prepared if item.candidate.node_id not in reused], resolved, trace_id
    )

    return CompletionJudgment(
        facts=facts,
        premise_scan=premise_scan,
        repeat_error_candidates=repeat_error_candidates,
        low_yield_candidates=low_yield_candidates,
        result_counts=result_counts,
        premise_candidates=premise_candidates,
        premise_excluded=premise_excluded,
        prepared=prepared,
        resolved=resolved,
        semantic=semantic,
        reused=reused,
        scope_sent=scope_sent,
        scope_skipped=scope_skipped,
        recording=recording,
        llm_stats=llm_stats,
        report=report,
        new_checklists=new_checklists,
        new_checklist_failures=new_checklist_failures,
        invalidated_pre=invalidated_pre,
    )
