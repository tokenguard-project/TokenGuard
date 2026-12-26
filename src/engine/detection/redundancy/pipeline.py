"""Orchestration: recall -> chain extraction -> verdict ladder -> findings.

Four-stage, future-free, threshold-free pipeline:
  1. Recall (``recall.recall_candidates``) — purely RESOURCE-driven (any
     resource cost > 0, sorted by cost desc). No structural rules.
  2. Upstream-only context (``chain.extract_chain``) + session-level
     :class:`~src.engine.detection.redundancy.intent.IntentModel` (both
     zero-downstream).
  3. Verdict ladder (categorical, no confidence):
     a. :class:`~src.engine.detection.redundancy.judge.StructuralJudge` —
        past-provable facts -> REDUNDANT, else abstain.
     b. :class:`~src.engine.detection.redundancy.judge.IntentJudge` (LLM) —
        mapped -> NOT_REDUNDANT; unmapped -> REDUNDANT; error ->
        CANNOT_DECIDE.
     c. :class:`~src.engine.detection.redundancy.judge.AgenticEscalation` —
        only on CANNOT_DECIDE -> agent verdict.
  4. Persist (``decided_by="structural"|"llm"|"agent"``; categorical; no
     confidence).

``locate_redundant_nodes`` is pure (no DB access) so it can be unit-tested
against hand-built graphs. ``locate_from_db`` is the thin DB-integrated
wrapper used in production.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from src.engine import settings
from src.engine.detection.redundancy import kinds
from src.engine.detection.redundancy.chain import extract_chain
from src.engine.detection.redundancy.contracts import (
    LocatorContractError,
    validate_locator_verdict,
)
from src.engine.detection.redundancy.judge import RedundancyVerdict, StructuralJudge
from src.engine.detection.redundancy.premise_rework import scan_premise_rework
from src.engine.detection.redundancy.recall import recall_candidates
from src.engine.detection.redundancy.storage import (
    RedundancyFinding,
    build_chain_signature,
    extract_pid,
    extract_wasted_tokens,
    replace_session_findings,
    upsert_chain_pattern,
)
from src.engine.detection.redundancy.structural_facts import (
    compute_structural_facts,
    low_yield_version,
    scan_low_yield,
    scan_repeat_error,
)
from src.engine.modeling.graph.queries import GraphIndex

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from src.engine.detection.redundancy.chain import ChainSummary
    from src.engine.detection.redundancy.judge import RedundancyJudge
    from src.engine.detection.redundancy.premise_rework import (
        PremiseReworkCandidate,
        PremiseReworkScan,
    )
    from src.engine.detection.redundancy.recall import Candidate
    from src.engine.detection.redundancy.structural_facts import (
        LowYieldCandidate,
        RepeatErrorCandidate,
    )
    from src.engine.modeling.graph.edges import CausalGraph
    from src.engine.modeling.graph.nodes import BehaviorNode


# What an E-r2 package shows of the time before the first call: every user
# prompt, plus the most recent tool facts (bounded so a long session cannot
# flood the three-question request).
_PREMISE_PREFIX_KINDS = frozenset(
    {
        "prompt",
        "tool_decision",
        "tool_execution",
        "tool_result",
        "feedback_event",
        "permission_wait",
    }
)
_PREMISE_PREFIX_RECENT_TOOL_NODES = 20


def _evidence_text(node: "BehaviorNode") -> str:
    keys = node.entity_keys or {}
    if node.kind == "tool_result" and "result_excerpt" in keys:
        return f"{keys.get('tool_name', 'tool')} result ({node.status}): {keys['result_excerpt']}"
    if node.kind in {"tool_decision", "tool_execution"} and keys.get("action_command"):
        return f"{keys.get('tool_name', 'tool')}: {keys['action_command']}"
    return node.what or ""


def _premise_rework_evidence(
    graph: "CausalGraph", found: "PremiseReworkCandidate"
) -> dict:
    """The judge's package for one E-r2 candidate, built from graph nodes."""
    prefix = [
        graph.nodes[ref.node_id]
        for ref in found.prefix_evidence
        if graph.nodes[ref.node_id].kind in _PREMISE_PREFIX_KINDS
    ]
    # A product call is a tool_decision + tool_execution pair sharing one
    # (session_id, tool_use_id); the decision already carries the request, so
    # list the call once.  RQ1 replay graphs record only tool_execution and
    # keep it.
    decided_calls = {
        (node.session_id, str((node.entity_keys or {}).get("tool_use_id")))
        for node in prefix
        if node.kind == "tool_decision"
        and (node.entity_keys or {}).get("tool_use_id")
    }
    prefix = [
        node
        for node in prefix
        if not (
            node.kind == "tool_execution"
            and (node.session_id, str((node.entity_keys or {}).get("tool_use_id")))
            in decided_calls
        )
    ]
    prompts = {node.node_id for node in prefix if node.kind == "prompt"}
    recent = {
        node.node_id
        for node in [node for node in prefix if node.kind != "prompt"][
            -_PREMISE_PREFIX_RECENT_TOOL_NODES:
        ]
    }
    before_call = [
        {"node_id": node.node_id, "kind": node.kind, "text": _evidence_text(node)}
        for node in prefix
        if (node.node_id in prompts or node.node_id in recent) and _evidence_text(node)
    ]
    return {
        "first": {
            "node_id": found.first_node_id,
            "text": _evidence_text(graph.nodes[found.first_node_id]),
        },
        "failure": {
            "node_id": found.failure_node_id,
            "text": _evidence_text(graph.nodes[found.failure_node_id]),
        },
        "redo": {
            "node_id": found.redo_node_id,
            "text": _evidence_text(graph.nodes[found.redo_node_id]),
        },
        "before_call": before_call,
        "premise": dict(found.premise),
        "result_hash": found.result_hash,
        "first_action_identity": found.first_action_identity,
        "first_started_at": found.first_started_at,
        "failure_observed_at": found.failure_observed_at,
        "evidence_available_at": found.evidence_available_at,
    }


def _repeat_error_call_text(node: "BehaviorNode") -> str:
    """A call's tool name plus the full request the graph recorded."""
    keys = node.entity_keys or {}
    tool = keys.get("tool_name") or (node.what or "").split(":", 1)[0].strip() or "tool"
    request = keys.get("action_command") or keys.get("action_detail") or ""
    text = f"{tool}: {request}" if request else str(tool)
    file_path = keys.get("file_path")
    if file_path:
        text = f"{text}; file_path: {file_path}"
    return text


def _repeat_error_request_complete(node: "BehaviorNode") -> bool:
    raw = (node.entity_keys or {}).get("request_complete")
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return True
    return str(raw).strip().lower() != "false"


def _repeat_error_evidence(
    graph: "CausalGraph", found: "RepeatErrorCandidate"
) -> dict:
    """The judge's package for one repeat-error candidate, built from graph nodes.

    The later call's own result is never included: the candidate is judged on
    what the earlier error said and what changed before the later request.
    """
    between = [
        graph.nodes[node_id]
        for node_id in found.between_node_ids
        if node_id in graph.nodes
    ][-_PREMISE_PREFIX_RECENT_TOOL_NODES:]
    later = graph.nodes[found.later_call_id]
    return {
        "earlier_call": {
            "node_id": found.earlier_call_id,
            "text": _repeat_error_call_text(graph.nodes[found.earlier_call_id]),
        },
        "earlier_error": {
            "node_id": found.earlier_error_id,
            "text": _evidence_text(graph.nodes[found.earlier_error_id]),
        },
        "between": [
            {"node_id": node.node_id, "kind": node.kind, "text": _evidence_text(node)}
            for node in between
            if _evidence_text(node)
        ],
        "later_call": {
            "node_id": found.later_call_id,
            "text": _repeat_error_call_text(later),
            "request_complete": _repeat_error_request_complete(later),
        },
    }


_LOW_YIELD_REQUEST_CHARS = 600
_LOW_YIELD_RESULT_CHARS = 1500
_LOW_YIELD_V2_RESULT_CHARS = 4000


def _low_yield_user_message(
    graph: "CausalGraph", later: "BehaviorNode"
) -> "BehaviorNode | None":
    """The latest human-written entry before the later call, if any."""
    session = str(later.session_id or "")
    prompts = [
        node for node in graph.nodes.values()
        if (node.entity_keys or {}).get("intent_source") == "user_prompt"
        and node.when_start < later.when_start
        and (not session or not node.session_id or str(node.session_id) == session)
        and (node.what or "").strip()
    ]
    if not prompts:
        return None
    return max(prompts, key=lambda node: (node.when_start, node.node_id))


def _low_yield_evidence(
    graph: "CausalGraph", found: "LowYieldCandidate"
) -> dict:
    """The judge's package for one low-yield candidate, built from graph nodes.

    The later call is shown by its request only: its result has not been seen
    at the moment the call is judged.  Each earlier call carries its request
    and the start of the result it returned.
    """
    result_chars = (
        _LOW_YIELD_V2_RESULT_CHARS if low_yield_version() == 2
        else _LOW_YIELD_RESULT_CHARS
    )
    earlier_calls = []
    for call_id, result_id in found.earlier_calls:
        call = graph.nodes.get(call_id)
        result = graph.nodes.get(result_id)
        if call is None or result is None:
            continue
        earlier_calls.append({
            "node_id": call_id,
            "text": _repeat_error_call_text(call)[:_LOW_YIELD_REQUEST_CHARS],
            "result": {
                "node_id": result_id,
                "text": _evidence_text(result)[:result_chars],
            },
        })
    later = graph.nodes[found.later_call_id]
    evidence = {
        "earlier_calls": earlier_calls,
        "later_call": {
            "node_id": found.later_call_id,
            "text": _repeat_error_call_text(later)[:_LOW_YIELD_REQUEST_CHARS],
        },
    }
    user_message = _low_yield_user_message(graph, later)
    if user_message is not None:
        evidence["user_message"] = {
            "node_id": user_message.node_id,
            "text": (user_message.what or "")[:_LOW_YIELD_REQUEST_CHARS],
        }
    return evidence


@dataclass(frozen=True)
class PreparedCandidate:
    """A candidate whose upstream-only context and structural verdict are ready.

    This is the output of Phase 1 (prepare).  It carries no DB session,
    no ORM object, and no provider reference — it is a pure-data handoff
    to the resolve phase.
    """

    order: int
    candidate: "Candidate"
    chain: "ChainSummary"
    structural_verdict: "RedundancyVerdict | None"


@dataclass(frozen=True)
class LocatorReport:
    """Complete categorical outcome for one locator pass."""

    findings: list[RedundancyFinding]
    candidate_count: int
    undecidable_node_ids: list[str]
    not_redundant_node_ids: list[str]
    decided_by_counts: dict[str, int]
    evaluated_candidate_count: int = 0
    reused_candidate_count: int = 0
    evaluated_node_ids: tuple[str, ...] = ()
    no_longer_candidate_node_ids: tuple[str, ...] = ()
    llm_request_count: int = 0
    resolved_verdicts: dict = field(default_factory=dict, repr=False)

    @property
    def undecidable_count(self) -> int:
        return len(self.undecidable_node_ids)


def prepare_candidates(
    graph: "CausalGraph",
    *,
    facts: dict | None = None,
    candidate_node_ids: set[str] | None = None,
    premise_rework_scan: "PremiseReworkScan | None" = None,
    repeat_error_scan: "dict[str, RepeatErrorCandidate] | None" = None,
    low_yield_scan: "dict[str, LowYieldCandidate] | None" = None,
    idx: GraphIndex | None = None,
) -> list[PreparedCandidate]:
    """Phase 1: recall, extract upstream-only chains, compute structural verdicts.

    Pure — no DB, no provider, no I/O.  Returns candidates in stable recall
    order so later phases can restore that ordering regardless of what the
    resolve phase does.
    """
    facts = compute_structural_facts(graph) if facts is None else facts
    structural_judge = StructuralJudge(facts)
    candidates = recall_candidates(graph)
    premise_rework = (
        scan_premise_rework(graph).candidates
        if premise_rework_scan is None
        else premise_rework_scan.candidates
    )
    repeat_error = (
        scan_repeat_error(graph)
        if repeat_error_scan is None
        else repeat_error_scan
    )
    low_yield = (
        scan_low_yield(graph)
        if low_yield_scan is None
        else low_yield_scan
    )

    if idx is None:
        idx = GraphIndex(graph)
    prepared: list[PreparedCandidate] = []
    for order, candidate in enumerate(candidates):
        node_id = candidate.node_id
        if candidate_node_ids is not None and node_id not in candidate_node_ids:
            continue
        if node_id not in graph.nodes:
            raise LocatorContractError(
                "UNKNOWN_RECALLED_NODE",
                f"recalled candidate {node_id!r} is not in graph.nodes",
            )
        node = graph.nodes[node_id]
        if node.kind == "prompt":
            raise LocatorContractError(
                "PROMPT_RECALLED",
                f"recalled candidate {node_id!r} is a prompt node",
            )

        chain = extract_chain(graph, node_id, idx=idx)
        verdict = structural_judge.judge_or_abstain(node_id)
        found = premise_rework.get(node_id)
        if found is not None:
            from src.engine.balance.shell_forms import premise_rework_eligible
            missing = found.premise.get("identity") if found.premise.get("kind") == "missing_binary" else None
            if not premise_rework_eligible(found.first_command, missing):
                found = None  # A useful earlier segment prevents whole-call C.3 attribution.
        if verdict is None and found is not None:
            # A recalled first trip with a structural E-r2 candidate: the
            # structural layer abstains and only the three-question route
            # may decide it.  Nothing is attached to unrecalled nodes.
            candidate = replace(
                candidate,
                kind=kinds.E_R2,
                category="goal_inflation",
                evidence={
                    **candidate.evidence,
                    "premise_rework": _premise_rework_evidence(graph, found),
                },
            )
        repeat = repeat_error.get(node_id) if verdict is None and found is None else None
        if repeat is not None:
            # A recalled later call with a structural repeat-error candidate:
            # E-r2 wins when both match, and only the semantic question may
            # decide this one.
            candidate = replace(
                candidate,
                kind=kinds.REPEAT_ERROR,
                category="idle_loop",
                evidence={
                    **candidate.evidence,
                    "repeat_error": _repeat_error_evidence(graph, repeat),
                },
            )
        low = (
            low_yield.get(node_id)
            if verdict is None and found is None and repeat is None
            else None
        )
        if low is not None:
            # Another rule's structural verdict and E-r2 take precedence; a
            # low-yield match only routes the later call to its own question.
            candidate = replace(
                candidate,
                kind=kinds.LOW_YIELD,
                category="irrelevant_read",
                evidence={
                    **candidate.evidence,
                    "low_yield": _low_yield_evidence(graph, low),
                },
            )
        prepared.append(
            PreparedCandidate(
                order=order,
                candidate=candidate,
                chain=chain,
                structural_verdict=verdict,
            )
        )
    return prepared


def resolve_prepared_candidates(
    prepared: list[PreparedCandidate],
    llm_judge: "RedundancyJudge",
    *,
    escalation: "RedundancyJudge | None" = None,
    decision_cache: dict | None = None,
    provider_key: str = "",
    policy_version: str = "",
    cache_writes: list | None = None,
    cache_metrics: dict[str, int] | None = None,
) -> dict[str, tuple["RedundancyVerdict", str]]:
    """Phase 2: resolve structural abstains through the semantic (LLM) judge.

    *prepared* candidates whose structural_verdict is already set are passed
    through unchanged with ``decided_by="structural"``.  All others reach
    *llm_judge* (and optionally *escalation* on CANNOT_DECIDE).

    Returns a dict mapping ``candidate_id -> (verdict, decided_by)``.
    Pure — no DB, no provider lifecycle management.
    """
    resolved: dict[str, tuple["RedundancyVerdict", str]] = {}

    seen_node_ids: set[str] = set()
    for pc in prepared:
        node_id = pc.candidate.node_id
        if node_id in seen_node_ids:
            raise LocatorContractError(
                "DUPLICATE_PREPARED_CANDIDATE",
                f"node {node_id!r} appears more than once in prepared candidates",
            )
        seen_node_ids.add(node_id)

    semantic = [pc for pc in prepared if pc.structural_verdict is None]
    # E-r2 and repeat-error candidates never take the checklist mapping or the
    # generic escalation: their own routes decide them, before everything else.
    resolved.update(
        _resolve_premise_rework(
            [pc for pc in semantic if pc.candidate.kind == kinds.E_R2],
            llm_judge,
            decision_cache=decision_cache,
            provider_key=provider_key,
            policy_version=policy_version,
            cache_writes=cache_writes,
            cache_metrics=cache_metrics,
        )
    )
    resolved.update(
        _resolve_repeat_error(
            [pc for pc in semantic if pc.candidate.kind == kinds.REPEAT_ERROR],
            llm_judge,
            decision_cache=decision_cache,
            provider_key=provider_key,
            policy_version=policy_version,
            cache_writes=cache_writes,
            cache_metrics=cache_metrics,
        )
    )
    resolved.update(
        _resolve_low_yield(
            [pc for pc in semantic if pc.candidate.kind == kinds.LOW_YIELD],
            llm_judge,
            decision_cache=decision_cache,
            provider_key=provider_key,
            policy_version=policy_version,
            cache_writes=cache_writes,
            cache_metrics=cache_metrics,
        )
    )
    semantic = [
        pc for pc in semantic
        if pc.candidate.kind not in {kinds.E_R2, kinds.REPEAT_ERROR, kinds.LOW_YIELD}
    ]
    from .e_scope import candidate_scope_reason  # noqa: PLC0415
    for pc in semantic:
        reason = candidate_scope_reason(pc.candidate, pc.chain)
        if reason:
            resolved[pc.candidate.node_id] = (
                RedundancyVerdict("CANNOT_DECIDE", category=pc.candidate.category or "goal_inflation",
                                  rationale=reason), "none",
            )
    semantic = [pc for pc in semantic if pc.candidate.node_id not in resolved]
    batch_verdicts: dict[str, "RedundancyVerdict"] | None = None
    if hasattr(llm_judge, "prepare_many") and hasattr(llm_judge, "judge_many"):
        from src.engine.detection.redundancy.decision_cache import (
            fingerprint_judge_case,  # noqa: PLC0415
        )

        items = [(pc.order, pc.chain, pc.candidate) for pc in semantic]
        llm_judge.prepare_many(items)
        misses = []
        case_fingerprints = {}
        for pc in semantic:
            node_id = pc.candidate.node_id
            case = llm_judge.build_case(pc.chain, pc.candidate, pc.order)
            if case is None:
                # No batch case was built for this candidate: the judge's own
                # single verdict is authoritative (including a real
                # CANNOT_DECIDE).  It never joins the batch's expected set.
                verdict = validate_locator_verdict(
                    llm_judge.judge(pc.chain, pc.candidate), context=node_id
                )
                resolved[node_id] = (verdict, "llm")
                continue
            fingerprint = fingerprint_judge_case(
                case, provider_key=provider_key, policy_version=policy_version
            )
            case_fingerprints[node_id] = fingerprint
            cached = (decision_cache or {}).get(node_id)
            if cached is not None and cached.fingerprint == fingerprint:
                cached_verdict = validate_locator_verdict(
                    cached.verdict, context=f"decision cache {node_id}"
                )
                resolved[node_id] = (cached_verdict, cached.decided_by)
                if cache_metrics is not None:
                    cache_metrics["hit_count"] = cache_metrics.get("hit_count", 0) + 1
            else:
                misses.append(case)
        batch_verdicts = llm_judge.judge_many(misses)
        expected_ids = {case.candidate.node_id for case in misses}
        returned_ids = set(batch_verdicts)
        missing_ids = sorted(expected_ids - returned_ids)
        if missing_ids:
            raise LocatorContractError(
                "LLM_BATCH_MISSING_VERDICT",
                f"batch judge returned no verdict for nodes {missing_ids}",
            )
        unexpected_ids = sorted(returned_ids - expected_ids)
        if unexpected_ids:
            raise LocatorContractError(
                "LLM_BATCH_UNEXPECTED_VERDICT",
                f"batch judge returned verdicts for unrequested nodes "
                f"{unexpected_ids}",
            )
        for case in misses:
            node_id = case.candidate.node_id
            verdict = validate_locator_verdict(batch_verdicts[node_id], context=node_id)
            if cache_writes is not None and verdict.verdict in {
                "REDUNDANT",
                "NOT_REDUNDANT",
            }:
                from src.engine.detection.redundancy.decision_cache import (
                    CachedDecision,  # noqa: PLC0415
                )
                cache_writes.append(
                    CachedDecision(
                        session_id="",
                        node_id=node_id,
                        fingerprint=case_fingerprints[node_id],
                        verdict=verdict,
                        decided_by="llm",
                        provider_key=provider_key,
                        policy_version=policy_version,
                    )
                )
    for pc in prepared:
        node_id = pc.candidate.node_id
        if pc.structural_verdict is not None:
            structural_verdict = validate_locator_verdict(
                pc.structural_verdict, context=f"structural {node_id}"
            )
            resolved[node_id] = (structural_verdict, "structural")
            continue

        if node_id in resolved:
            continue

        decided_by = "llm"
        if batch_verdicts is None:
            verdict = validate_locator_verdict(
                llm_judge.judge(pc.chain, pc.candidate), context=node_id
            )
        else:
            verdict = batch_verdicts[node_id]
        if verdict.verdict == "CANNOT_DECIDE" and escalation is not None:
            decided_by = "agent"
            verdict = validate_locator_verdict(
                escalation.judge(pc.chain, pc.candidate), context=f"escalation {node_id}"
            )

        resolved[node_id] = (verdict, decided_by)
    return resolved


def _resolve_premise_rework(
    prepared: list[PreparedCandidate],
    llm_judge: "RedundancyJudge",
    *,
    decision_cache: dict | None,
    provider_key: str,
    policy_version: str,
    cache_writes: list | None,
    cache_metrics: dict[str, int] | None,
) -> dict[str, tuple["RedundancyVerdict", str]]:
    """Decide E-r2 candidates through the judge's three-question route."""
    if not prepared:
        return {}
    from src.engine.detection.redundancy.decision_cache import (  # noqa: PLC0415
        CachedDecision,
        fingerprint_premise_rework,
    )

    resolved: dict[str, tuple["RedundancyVerdict", str]] = {}
    fingerprints: dict[str, str] = {}
    misses = []
    for pc in prepared:
        node_id = pc.candidate.node_id
        fingerprint = fingerprint_premise_rework(
            pc.candidate, provider_key=provider_key, policy_version=policy_version
        )
        fingerprints[node_id] = fingerprint
        cached = (decision_cache or {}).get(node_id)
        if cached is not None and cached.fingerprint == fingerprint:
            resolved[node_id] = (
                validate_locator_verdict(cached.verdict, context=f"decision cache {node_id}"),
                cached.decided_by,
            )
            if cache_metrics is not None:
                cache_metrics["hit_count"] = cache_metrics.get("hit_count", 0) + 1
        else:
            misses.append(pc.candidate)
    if not misses:
        return resolved

    judge_premise_rework = getattr(llm_judge, "judge_premise_rework", None)
    if judge_premise_rework is None:
        verdicts = {
            candidate.node_id: RedundancyVerdict(
                "CANNOT_DECIDE", category="goal_inflation",
                rationale="premise_rework_judge_unavailable",
            )
            for candidate in misses
        }
    else:
        verdicts = judge_premise_rework(misses)
    expected_ids = {candidate.node_id for candidate in misses}
    if set(verdicts) != expected_ids:
        raise LocatorContractError(
            "PREMISE_REWORK_VERDICT_MISMATCH",
            f"premise rework judge returned {sorted(verdicts)} for {sorted(expected_ids)}",
        )
    for candidate in misses:
        node_id = candidate.node_id
        verdict = validate_locator_verdict(verdicts[node_id], context=node_id)
        resolved[node_id] = (verdict, "llm")
        if cache_writes is not None and verdict.verdict in {"REDUNDANT", "NOT_REDUNDANT"}:
            cache_writes.append(
                CachedDecision(
                    session_id="",
                    node_id=node_id,
                    fingerprint=fingerprints[node_id],
                    verdict=verdict,
                    decided_by="llm",
                    provider_key=provider_key,
                    policy_version=policy_version,
                )
            )
    return resolved


def _resolve_repeat_error(
    prepared: list[PreparedCandidate],
    llm_judge: "RedundancyJudge",
    *,
    decision_cache: dict | None,
    provider_key: str,
    policy_version: str,
    cache_writes: list | None,
    cache_metrics: dict[str, int] | None,
) -> dict[str, tuple["RedundancyVerdict", str]]:
    """Decide repeat-error candidates through the judge's one-question route."""
    if not prepared:
        return {}
    if settings.enabled("RQ1_M1_REPEAT_DIRECT"):
        # The candidate rule already proved the same error, no user words and
        # no state change between the calls; it decides without the model.
        resolved: dict[str, tuple["RedundancyVerdict", str]] = {}
        for pc in prepared:
            candidate = pc.candidate
            evidence = candidate.evidence.get("repeat_error")
            if isinstance(evidence, dict):
                earlier = evidence.get("earlier_call")
                earlier_id = (
                    earlier.get("node_id") if isinstance(earlier, dict) else None
                )
                resolved[candidate.node_id] = (
                    RedundancyVerdict(
                        "REDUNDANT", [candidate.node_id], "idle_loop",
                        f"repeat error: same error as {earlier_id}; "
                        "decided by the candidate rule",
                        kinds.REPEAT_ERROR,
                    ),
                    "rule",
                )
            else:
                resolved[candidate.node_id] = (
                    RedundancyVerdict(
                        "CANNOT_DECIDE", category="idle_loop",
                        rationale="repeat_error_evidence_missing",
                    ),
                    "none",
                )
        return resolved
    from src.engine.detection.redundancy.decision_cache import (  # noqa: PLC0415
        CachedDecision,
        fingerprint_repeat_error,
    )

    resolved: dict[str, tuple["RedundancyVerdict", str]] = {}
    fingerprints: dict[str, str] = {}
    misses = []
    for pc in prepared:
        node_id = pc.candidate.node_id
        fingerprint = fingerprint_repeat_error(
            pc.candidate, provider_key=provider_key, policy_version=policy_version
        )
        fingerprints[node_id] = fingerprint
        cached = (decision_cache or {}).get(node_id)
        if cached is not None and cached.fingerprint == fingerprint:
            resolved[node_id] = (
                validate_locator_verdict(cached.verdict, context=f"decision cache {node_id}"),
                cached.decided_by,
            )
            if cache_metrics is not None:
                cache_metrics["hit_count"] = cache_metrics.get("hit_count", 0) + 1
        else:
            misses.append(pc.candidate)
    if not misses:
        return resolved

    judge_repeat_error = getattr(llm_judge, "judge_repeat_error", None)
    if judge_repeat_error is None:
        verdicts = {
            candidate.node_id: RedundancyVerdict(
                "CANNOT_DECIDE", category="idle_loop",
                rationale="repeat_error_judge_unavailable",
            )
            for candidate in misses
        }
    else:
        verdicts = judge_repeat_error(misses)
    expected_ids = {candidate.node_id for candidate in misses}
    if set(verdicts) != expected_ids:
        raise LocatorContractError(
            "REPEAT_ERROR_VERDICT_MISMATCH",
            f"repeat error judge returned {sorted(verdicts)} for {sorted(expected_ids)}",
        )
    for candidate in misses:
        node_id = candidate.node_id
        verdict = validate_locator_verdict(verdicts[node_id], context=node_id)
        resolved[node_id] = (verdict, "llm")
        if cache_writes is not None and verdict.verdict in {"REDUNDANT", "NOT_REDUNDANT"}:
            cache_writes.append(
                CachedDecision(
                    session_id="",
                    node_id=node_id,
                    fingerprint=fingerprints[node_id],
                    verdict=verdict,
                    decided_by="llm",
                    provider_key=provider_key,
                    policy_version=policy_version,
                )
            )
    return resolved


def _resolve_low_yield(
    prepared: list[PreparedCandidate],
    llm_judge: "RedundancyJudge",
    *,
    decision_cache: dict | None,
    provider_key: str,
    policy_version: str,
    cache_writes: list | None,
    cache_metrics: dict[str, int] | None,
) -> dict[str, tuple["RedundancyVerdict", str]]:
    """Decide low-yield candidates through the judge's one-question route."""
    if not prepared:
        return {}
    from src.engine.detection.redundancy.decision_cache import (  # noqa: PLC0415
        CachedDecision,
        fingerprint_low_yield,
    )

    resolved: dict[str, tuple["RedundancyVerdict", str]] = {}
    fingerprints: dict[str, str] = {}
    misses = []
    for pc in prepared:
        node_id = pc.candidate.node_id
        fingerprint = fingerprint_low_yield(
            pc.candidate, provider_key=provider_key, policy_version=policy_version
        )
        fingerprints[node_id] = fingerprint
        cached = (decision_cache or {}).get(node_id)
        if cached is not None and cached.fingerprint == fingerprint:
            resolved[node_id] = (
                validate_locator_verdict(cached.verdict, context=f"decision cache {node_id}"),
                cached.decided_by,
            )
            if cache_metrics is not None:
                cache_metrics["hit_count"] = cache_metrics.get("hit_count", 0) + 1
        else:
            misses.append(pc.candidate)
    if not misses:
        return resolved

    judge_low_yield = getattr(llm_judge, "judge_low_yield", None)
    if judge_low_yield is None:
        verdicts = {
            candidate.node_id: RedundancyVerdict(
                "CANNOT_DECIDE", category="irrelevant_read",
                rationale="low_yield_judge_unavailable",
            )
            for candidate in misses
        }
    else:
        verdicts = judge_low_yield(misses)
    expected_ids = {candidate.node_id for candidate in misses}
    if set(verdicts) != expected_ids:
        raise LocatorContractError(
            "LOW_YIELD_VERDICT_MISMATCH",
            f"low yield judge returned {sorted(verdicts)} for {sorted(expected_ids)}",
        )
    for candidate in misses:
        node_id = candidate.node_id
        verdict = validate_locator_verdict(verdicts[node_id], context=node_id)
        resolved[node_id] = (verdict, "llm")
        if cache_writes is not None and verdict.verdict in {"REDUNDANT", "NOT_REDUNDANT"}:
            cache_writes.append(
                CachedDecision(
                    session_id="",
                    node_id=node_id,
                    fingerprint=fingerprints[node_id],
                    verdict=verdict,
                    decided_by="llm",
                    provider_key=provider_key,
                    policy_version=policy_version,
                )
            )
    return resolved


def build_locator_report(
    graph: "CausalGraph",
    prepared: list[PreparedCandidate],
    resolved_verdicts: dict[str, tuple["RedundancyVerdict", str]],
    session_id: str,
) -> LocatorReport:
    """Phase 3: restore recall order, dedup findings, assemble the report.

    Pure — no DB, no provider.  Receives the outputs of Phase 1 and Phase 2
    and produces the final :class:`LocatorReport`.
    """
    findings: list[RedundancyFinding] = []
    judged_node_ids: set[str] = set()
    candidate_ids = [pc.candidate.node_id for pc in prepared]
    candidate_id_set = set(candidate_ids)
    candidate_status: dict[str, str] = {}
    decided_by_counts: dict[str, int] = {}

    for pc in prepared:
        node_id = pc.candidate.node_id
        entry = resolved_verdicts.get(node_id)
        if entry is None:
            raise LocatorContractError(
                "MISSING_RESOLVED_VERDICT",
                f"no resolved verdict for prepared candidate {node_id!r}",
            )
        verdict, decided_by = entry
        verdict = validate_locator_verdict(verdict, context=node_id)

        decided_by_counts[decided_by] = decided_by_counts.get(decided_by, 0) + 1

        if verdict.verdict == "CANNOT_DECIDE":
            candidate_status[node_id] = "undecidable"
        elif verdict.verdict == "NOT_REDUNDANT":
            candidate_status[node_id] = "not_redundant"

        if verdict.verdict != "REDUNDANT":
            continue

        signature = build_chain_signature(pc.chain)

        for redundant_id in verdict.redundant_node_ids:
            if redundant_id in judged_node_ids:
                continue
            redundant_node = graph.nodes.get(redundant_id)
            if redundant_node is None:
                raise LocatorContractError(
                    "UNKNOWN_REDUNDANT_NODE",
                    f"REDUNDANT target {redundant_id!r} from candidate "
                    f"{node_id!r} is not in graph.nodes",
                )
            if redundant_node.kind == "prompt":
                raise LocatorContractError(
                    "PROMPT_AS_REDUNDANT_TARGET",
                    f"REDUNDANT target {redundant_id!r} from candidate "
                    f"{node_id!r} is a prompt node",
                )
            judged_node_ids.add(redundant_id)
            if redundant_id in candidate_id_set:
                candidate_status[redundant_id] = "finding"

            findings.append(
                RedundancyFinding(
                    session_id=session_id,
                    node_id=redundant_id,
                    span_id=redundant_node.primary_span_id,
                    pid=extract_pid(redundant_node.resource_usage),
                    category=verdict.category,
                    decided_by=decided_by,
                    criteria={
                        "source_candidate_node_id": node_id,
                        "resource_cost": pc.candidate.resource_cost,
                        "evidence": pc.candidate.evidence,
                    },
                    evidence={"rationale": verdict.rationale, "decided_by": decided_by},
                    chain_signature=signature,
                    wasted_tokens=extract_wasted_tokens(redundant_node.resource_usage),
                    rationale=verdict.rationale,
                    kind=verdict.kind,
                )
            )

    finding_ids = {f.node_id for f in findings if f.node_id in candidate_id_set}
    undecidable_node_ids = [
        node_id
        for node_id in candidate_ids
        if node_id not in finding_ids and candidate_status.get(node_id) == "undecidable"
    ]
    undecidable_set = set(undecidable_node_ids)
    not_redundant_node_ids = [
        node_id
        for node_id in candidate_ids
        if node_id not in finding_ids and node_id not in undecidable_set
    ]

    return LocatorReport(
        findings=findings,
        candidate_count=len(prepared),
        undecidable_node_ids=undecidable_node_ids,
        not_redundant_node_ids=not_redundant_node_ids,
        decided_by_counts=decided_by_counts,
    )


def locate_redundant_nodes(
    graph: "CausalGraph",
    llm_judge: "RedundancyJudge",
    session_id: str,
    *,
    escalation: "RedundancyJudge | None" = None,
    decision_cache: dict | None = None,
    provider_key: str = "",
    policy_version: str = "",
    cache_writes: list | None = None,
    cache_metrics: dict[str, int] | None = None,
    facts: dict | None = None,
    candidate_node_ids: set[str] | None = None,
    cached_verdicts: dict[str, tuple["RedundancyVerdict", str]] | None = None,
    no_longer_candidate_node_ids: set[str] | None = None,
    premise_rework_scan: "PremiseReworkScan | None" = None,
    repeat_error_scan: "dict[str, RepeatErrorCandidate] | None" = None,
    low_yield_scan: "dict[str, LowYieldCandidate] | None" = None,
    idx: GraphIndex | None = None,
) -> LocatorReport:
    """Locate redundant nodes on *graph* using *llm_judge*. Pure — no DB.

    Composes the three-phase pipeline:
    1. :func:`prepare_candidates` — recall, chains, structural verdicts
    2. :func:`resolve_prepared_candidates` — semantic (LLM) judge
    3. :func:`build_locator_report` — restore order, dedup, assemble report
    """
    all_prepared = prepare_candidates(
        graph, facts=facts, premise_rework_scan=premise_rework_scan,
        repeat_error_scan=repeat_error_scan, low_yield_scan=low_yield_scan,
        idx=idx,
    )
    prepared = (
        all_prepared
        if candidate_node_ids is None
        else [
            candidate
            for candidate in all_prepared
            if candidate.candidate.node_id in candidate_node_ids
        ]
    )
    resolved = resolve_prepared_candidates(
        prepared,
        llm_judge,
        escalation=escalation,
        decision_cache=decision_cache,
        provider_key=provider_key,
        policy_version=policy_version,
        cache_writes=cache_writes,
        cache_metrics=cache_metrics,
    )
    combined = {
        pc.candidate.node_id: (pc.structural_verdict, "structural")
        for pc in all_prepared
        if pc.structural_verdict is not None
    }
    combined.update(cached_verdicts or {})
    combined.update(resolved)
    report = build_locator_report(graph, all_prepared, combined, session_id)
    return replace(
        report,
        evaluated_candidate_count=len(prepared),
        reused_candidate_count=len(all_prepared) - len(prepared),
        evaluated_node_ids=tuple(pc.candidate.node_id for pc in prepared),
        no_longer_candidate_node_ids=tuple(
            sorted(no_longer_candidate_node_ids or set())
        ),
        llm_request_count=(int(getattr(llm_judge, "mapping_request_count", 0))
                           + int(getattr(llm_judge, "confirm_request_count", 0))),
        resolved_verdicts=combined,
    )


def locate_from_db(
    db_session: "Session",
    session_id: str,
    provider: object,
    *,
    escalation: "RedundancyJudge | None" = None,
) -> LocatorReport:
    """Load graph -> build session-level intent model -> locate_redundant_nodes
    -> persist findings + KB upsert.

    The DB session is released (committed) after the read phase and before
    any provider-backed calls, so network I/O does not hold a transaction.

    *provider* is a ``DeepSeekProvider``-shaped object (duck-typed to avoid
    a hard import cycle); it is used both to build the session-level
    :class:`~src.engine.detection.redundancy.intent.IntentModel` (front-
    loaded, built ONCE) and to construct the :class:`IntentJudge`.
    """
    from src.engine.detection.redundancy.intent import build_intent_model  # noqa: PLC0415
    from src.engine.detection.redundancy.judge import IntentJudge  # noqa: PLC0415
    from src.engine.modeling.graph.storage import load_graph  # noqa: PLC0415

    graph = load_graph(db_session, session_id)

    intent_model = build_intent_model(graph, provider)
    idx = GraphIndex(graph)
    llm_judge = IntentJudge(provider, intent_model)

    # Release the DB read transaction before any network calls.  On SQLite
    # WAL this isn't strictly necessary for writer starvation, but it keeps
    # the transaction short and makes concurrency behaviour predictable.
    db_session.commit()

    report = locate_redundant_nodes(
        graph, llm_judge, session_id, escalation=escalation, idx=idx
    )

    replace_session_findings(
        db_session,
        session_id,
        report.findings,
        preserve_node_ids=report.undecidable_node_ids,
    )

    # Group findings by chain_signature so multiple redundant nodes sharing
    # one chain upsert the KB pattern ONCE per session (occurrence_count must
    # increment at most once per session per signature, and nodes_to_clear
    # must carry ALL of that signature's redundant nodes, not just the last).
    findings_by_signature: dict[str, list["RedundancyFinding"]] = {}
    for finding in report.findings:
        findings_by_signature.setdefault(finding.chain_signature, []).append(finding)

    for signature, sig_findings in findings_by_signature.items():
        representative = sig_findings[0]
        chain = extract_chain(graph, representative.node_id, idx=idx)
        sig_kinds = {f.kind for f in sig_findings}
        # Categorical: any grouped signature with findings is a confirmed
        # redundant pattern — no numeric confidence gate.
        upsert_chain_pattern(
            db_session,
            chain_signature=signature,
            category=representative.category,
            verdict="confirmed_redundant",
            nodes_to_clear=[
                {"node_id": f.node_id, "category": f.category, "kind": f.kind}
                for f in sig_findings
            ],
            root_prompt_summary=chain.root_prompt_summary,
            chain_summary=signature,
            session_id=session_id,
            # One kind for the whole signature only when every finding agrees.
            kind=next(iter(sig_kinds)) if len(sig_kinds) == 1 else None,
        )

    return report
