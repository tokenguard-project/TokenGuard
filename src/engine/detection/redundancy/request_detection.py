"""Request-time RQ1 detection shared by evaluation and detection."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, Literal

from src.engine.balance.graph_replay import actions_from_graph
from src.engine.balance.registry import BalanceCandidate, PriorObservation, evaluate_rule1
from src.engine.balance.replay import (
    COMMAND_RETRY,
    FILE_READ,
    ReplayAction,
)
from src.engine.detection.redundancy.chain import extract_chain
from src.engine.detection.redundancy.intent import IntentChecklist, build_intent_model
from src.engine.detection.redundancy.judge import (
    IntentJudge,
    RedundancyVerdict,
    StructuralJudge,
    online_diagnostic_scope,
)
from src.engine.detection.redundancy.pipeline import (
    PreparedCandidate,
    resolve_prepared_candidates,
)
from src.engine.detection.redundancy.provider_runtime import (
    DetectorPrediction,
    ProviderErrorRecord,
    ProviderUnavailableError,
    _RecordingProvider,
    _prediction,
)
from src.engine.detection.redundancy.recall import Candidate
from src.engine.detection.redundancy.structural_facts import (
    _protocol_blind_retry_for,
    _protocol_read_cover,
    _query_result_in_progress,
    compute_structural_facts,
)
from src.engine.modeling.graph.edges import CausalGraph
from src.engine.modeling.graph.nodes import BehaviorNode
from src.engine.modeling.graph.queries import GraphIndex
from src.engine.modeling.observation.actions import AdaptedCall


DetectionMode = Literal["full", "structure-only"]


# Structural detectors RQ1 runs at each timing (plan v4 §4.0). The others
# cannot fire at that timing; whole-round idle_loop needs completed retry results.
RQ1_PRE_DETECTORS = ("repetition_read", "blind_retry", "zero_info_undo", "web_repeat", "replace_mismatch", "noop_write", "subagent_task_repeat", "create_existing", "write_read_back")
RQ1_POST_DETECTORS = ("verification_gap", "zero_info_undo", "zero_info_repeat", "idle_loop", "contract_violation", "poll_repeat", "search_seen", "reply_repeat", "write_read_back", "known_premise", "reply_conditions")


def _node_by_tool_use_id(
    graph: CausalGraph, *, idx: GraphIndex | None = None,
) -> dict[str, BehaviorNode]:
    if idx is None:
        idx = GraphIndex(graph)
    return idx.executions_by_tool_use_id()


_RULE1_OBSERVATIONS = frozenset({"file_read", "search", "read_only_command", "check_command"})


def _rule1_from_evidence(
    graph: CausalGraph,
    pending_call: AdaptedCall,
    *, idx: GraphIndex | None = None,
) -> tuple[ReplayAction, Any] | None:
    """Rule ① on the adapter's valid observations (§4.1), for protocol nodes.

    The candidate's only identity is the RQ1 request signature: no relaxed
    identity, so ``echo x >> a`` twice never matches. Every listed prior is
    already proven still valid, so write epochs and the compaction counter
    stay equal and Rule ① itself decides A2 and C2. A truncated prior is
    usable only because the identity match requires the identical request.
    """
    if idx is None:
        idx = GraphIndex(graph)
    call_id = str(getattr(pending_call.call, "call_id", ""))
    trace_id = str(getattr(pending_call.call, "trace_id", ""))
    tool_use_id = f"{trace_id}:{call_id}"
    node = idx.node(f"tool-execution:{trace_id}:{call_id}")
    return _rule1_from_node(graph, node, idx=idx, operation=pending_call.operation,
                            tool_use_id=tool_use_id)


def _rule1_from_node(graph, node, *, idx, operation=None, tool_use_id=None):
    """The same evidence rule for a request or a result-confirmed read node."""
    keys = node.entity_keys if node is not None else {}
    tool_use_id = tool_use_id if tool_use_id is not None else keys.get("tool_use_id")
    operation = operation if operation is not None else keys.get("operation")
    observation = keys.get("evidence_observation")
    raw = keys.get("evidence_valid_observations")
    signature = keys.get("request_signature")
    failed_command_retry = (operation == "shell_command" and node is not None
                            and _protocol_blind_retry_for(graph, node, idx=idx) is not None)
    if (observation not in _RULE1_OBSERVATIONS and not failed_command_retry) or raw is None or not signature:
        return None
    # Only the pending action is needed: adapt it from the pending node plus
    # the prompts that decide Rule ①'s user_requested (C2).
    view = CausalGraph()
    for candidate in idx.nodes_of_kind_with("prompt", node.node_id):
        view.add_node(candidate)
    current = next(
        (action for action in actions_from_graph(view) if action.tool_use_id == tool_use_id),
        None,
    )
    if current is None or current.subtype not in {FILE_READ, COMMAND_RETRY}:
        return None
    target = f"request:{signature}"
    nodes_by_tool_use_id = _node_by_tool_use_id(graph, idx=idx)
    priors = []
    for entry in json.loads(raw):
        prior_node = nodes_by_tool_use_id.get(str(entry.get("tool_use_id")))
        if prior_node is None:
            continue
        # A file read repeats only what the prior proved it returned (§4.2):
        # a truncated or unproven prior covers nothing, even for Rule ①.
        if observation == "file_read" and _protocol_read_cover(
                keys.get("evidence_request_ranges"), [entry]) is None:
            continue
        # A complete prior whose output R only filters (`cmd` then `cmd | head`)
        # counts as the same request (expansion 2.0 A.2).
        same = (prior_node.entity_keys.get("request_signature") == signature
                or entry.get("appended_filter") is True)
        priors.append(PriorObservation(
            target=target if same else "",
            strict_identity=signature if same else prior_node.entity_keys.get("request_signature"),
            relaxed_identity=None,
            target_write_epoch=0,
            tool_use_id=str(entry["tool_use_id"]),
            observable=True,
            terminal_event="tool_result:completed",
            success_proven=True,
        ))
    if failed_command_retry:
        for edge in idx.in_edges(node.node_id):
            if edge.edge_type != "feedback" or edge.target_node_id != node.node_id:
                continue
            result = idx.require(edge.source_node_id)
            prior_id = result.entity_keys.get("tool_use_id")
            if prior_id:
                priors.append(PriorObservation(
                    target=target, strict_identity=signature, relaxed_identity=None,
                    target_write_epoch=0, tool_use_id=prior_id, observable=True,
                    terminal_event="tool_result:failed", success_proven=False,
                ))
    # M4 (P1): a matched prior whose result shows the queried object itself
    # still running can still be answered anew; Rule ① abstains.
    results_by_use_id = idx.results_by_tool_use_id()
    for prior in priors:
        if prior.target != target:
            continue
        if any(_query_result_in_progress(result)
               for result in results_by_use_id.get(prior.tool_use_id, ())):
            return None
    current = replace(current, target=target, strict_identity=signature, relaxed_identity=None)
    decision = evaluate_rule1(BalanceCandidate(
        target=target,
        strict_identity=signature,
        relaxed_identity=None,
        target_write_epoch=0,
        prior_observations=tuple(priors),
        user_requested=current.user_requested,
    ))
    return current, decision


def _rule1_decision(
    graph: CausalGraph,
    pending_call: AdaptedCall,
    *, idx: GraphIndex | None = None,
) -> tuple[ReplayAction, Any] | None:
    """Rule ① for an evidence-protocol pending node; anything else has none."""
    if idx is None:
        idx = GraphIndex(graph)
    call_id = str(getattr(pending_call.call, "call_id", ""))
    trace_id = str(getattr(pending_call.call, "trace_id", ""))
    pending = idx.node(f"tool-execution:{trace_id}:{call_id}")
    if pending is None or pending.entity_keys.get("evidence_protocol") != "rq1-v1":
        return None
    return _rule1_from_evidence(graph, pending_call, idx=idx)


class RQ1Detector:
    """Apply Rule①, existing structural facts, then the existing intent judge."""

    def __init__(
        self,
        provider: Any | None = None,
        *,
        mode: DetectionMode = "full",
        escalation: Any | None = None,
        online_diagnostics: bool = False,
    ) -> None:
        if mode not in {"full", "structure-only"}:
            raise ValueError(f"unsupported detection mode {mode!r}")
        if mode == "full" and not bool(getattr(provider, "is_available", False)):
            raise ProviderUnavailableError(
                "full detection mode requires an available analysis provider"
            )
        self.provider = provider
        self.mode = mode
        self.escalation = escalation
        self.online_diagnostics = bool(online_diagnostics)
        self.intent_checklists: dict[str, IntentChecklist] = {}
        self.failed_checklists: dict[str, str] = {}
        self.last_stats: dict[str, Any] = {}

    def predict(
        self,
        graph: CausalGraph,
        pending_call: AdaptedCall,
        rule1_state: tuple[ReplayAction, ...],
        *, idx: GraphIndex | None = None,
    ) -> DetectorPrediction:
        if idx is None:
            idx = GraphIndex(graph)
        self.last_stats = {
            "requests_by_stage": dict.fromkeys(("derive_intent_checklists", "map_actions_to_checklist", "confirm_intent_flag", "judge_premise_rework", "judge_repeat_error"), 0),
            "format_retry_count_by_stage": dict.fromkeys(("derive_intent_checklists", "map_actions_to_checklist", "confirm_intent_flag", "judge_premise_rework", "judge_repeat_error"), 0),
            "format_retry_recovered_by_stage": dict.fromkeys(("derive_intent_checklists", "map_actions_to_checklist", "confirm_intent_flag", "judge_premise_rework", "judge_repeat_error"), 0),
            "checklist_cache_hits": 0,
            "checklist_failure_cache_hits": 0,
        }
        call_id = str(getattr(pending_call.call, "call_id", ""))
        trace_id = str(getattr(pending_call.call, "trace_id", ""))
        pending_node_id = f"tool-execution:{trace_id}:{call_id}"
        node = idx.node(pending_node_id)
        if node is None or node.kind != "tool_execution":
            raise ValueError(
                f"pending call {call_id!r} is missing from its prefix graph"
            )

        rule1 = _rule1_decision(graph, pending_call, idx=idx)
        if rule1 is not None:
            action, decision = rule1
            if decision.deletable:
                prior = decision.attributes["A2"].prior_observation
                failed_retry = prior is not None and prior.terminal_event == "tool_result:failed"
                subtype = (
                    "repeat_read" if action.subtype == FILE_READ else "repeat_command"
                )
                return _prediction(
                    call_id=call_id,
                    verdict=RedundancyVerdict(
                        "REDUNDANT",
                        [pending_node_id],
                        category="idle_loop" if failed_retry else subtype,
                        kind="blind_retry:v1" if failed_retry else None,
                        rationale=(
                            "Rule① matched an unchanged failed command with no possible intervening state change."
                            if failed_retry else
                            "Rule① matched an identical earlier request whose "
                            "observation is still valid under the evidence protocol."
                        ),
                    ),
                    decided_by="rule1",
                    detector_type="rule1",
                    evidence_refs=(decision.prior_tool_use_id or pending_node_id,),
                )

        # Failed reads stay in the graph: they cover nothing (the evidence
        # list never holds them) but C.1 needs the failed attempt.
        facts = compute_structural_facts(graph, detectors=RQ1_PRE_DETECTORS, idx=idx)
        structural = StructuralJudge(facts).judge_or_abstain(pending_node_id)
        if structural is not None and pending_node_id in structural.redundant_node_ids:
            return _prediction(
                call_id=call_id,
                verdict=structural,
                decided_by="structural",
                detector_type="structural",
                evidence_refs=tuple(structural.redundant_node_ids),
            )

        from src.engine.detection.redundancy.e_scope import e_scope_reason  # noqa: PLC0415
        reason = e_scope_reason(node)
        if reason:
            return _prediction(
                call_id=call_id,
                verdict=RedundancyVerdict("CANNOT_DECIDE", category="goal_inflation", rationale=reason),
                decided_by="none", detector_type="none",
                evidence_refs=(pending_node_id,), error_reason=reason,
            )

        if self.mode == "structure-only":
            return _prediction(
                call_id=call_id,
                verdict=RedundancyVerdict(
                    "CANNOT_DECIDE",
                    category="goal_inflation",
                    rationale="semantic_detection_disabled",
                ),
                decided_by="none",
                detector_type="structure-only",
                evidence_refs=(pending_node_id,),
                error_reason="semantic_detection_disabled",
            )

        if not bool(getattr(self.provider, "is_available", False)):
            error = ProviderErrorRecord(
                call_id=call_id,
                stage="provider_availability",
                error_kind="provider_unavailable",
            )
            return _prediction(
                call_id=call_id,
                verdict=RedundancyVerdict(
                    "CANNOT_DECIDE",
                    category="goal_inflation",
                    rationale="provider_unavailable",
                ),
                decided_by="llm",
                detector_type="llm",
                evidence_refs=(pending_node_id,),
                error_reason="provider_unavailable",
                provider_errors=(error,),
            )

        candidate = Candidate(
            node_id=pending_node_id,
            resource_cost=0,
            evidence={
                "what": node.what or "",
                "kind": node.kind,
                "entity_keys": dict(node.entity_keys or {}),
            },
        )
        chain = extract_chain(graph, pending_node_id, idx=idx)
        prepared = PreparedCandidate(
            order=0,
            candidate=candidate,
            chain=chain,
            structural_verdict=None,
        )
        recording_provider = _RecordingProvider(self.provider, call_id)
        intent_model = build_intent_model(graph, recording_provider, idx=idx)
        intent_model.seed_persisted_checklists(self.intent_checklists, self.failed_checklists)
        intent_judge = IntentJudge(recording_provider, intent_model)
        try:
            with online_diagnostic_scope(self.online_diagnostics):
                resolved = resolve_prepared_candidates(
                    [prepared],
                    intent_judge,
                    escalation=self.escalation,
                )
            verdict, decided_by = resolved.get(
                pending_node_id,
                (
                    RedundancyVerdict(
                        "CANNOT_DECIDE",
                        category="goal_inflation",
                        rationale="missing_detector_verdict",
                    ),
                    "none",
                ),
            )
        except Exception:  # noqa: BLE001 -- preserve failures as run evidence.
            recording_provider._record(
                stage="intent_resolution",
                error_kind="unexpected_error",
                candidate_id=pending_node_id,
            )
            verdict = RedundancyVerdict(
                "CANNOT_DECIDE",
                category="goal_inflation",
                rationale="unexpected_error",
            )
            decided_by = "llm"

        self.intent_checklists.update(intent_model.new_checklists)
        self.failed_checklists.update(intent_model.new_checklist_failures)
        self.last_stats = {
            "requests_by_stage": dict(recording_provider.requests_by_stage),
            "format_retry_count_by_stage": dict(recording_provider.format_retry_count_by_stage),
            "format_retry_recovered_by_stage": dict(recording_provider.format_retry_recovered_by_stage),
            "checklist_cache_hits": intent_model.checklist_cache_hit_count,
            "checklist_failure_cache_hits": intent_model.checklist_failure_cache_hit_count,
        }
        errors = tuple(recording_provider.errors)
        error_reason = (
            errors[0].error_kind
            if errors and verdict.verdict == "CANNOT_DECIDE"
            else verdict.rationale
            if verdict.verdict == "CANNOT_DECIDE"
            else None
        )
        return _prediction(
            call_id=call_id,
            verdict=verdict,
            decided_by=decided_by,
            detector_type=decided_by,
            evidence_refs=(pending_node_id,),
            error_reason=error_reason,
            provider_errors=errors,
        )
