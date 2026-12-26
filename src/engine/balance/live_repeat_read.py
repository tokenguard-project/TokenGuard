"""Live PreToolUse adapter for balance second-batch rule R1.

First-batch ``evaluate_rule1`` already decides whether the prospective action
is a repeat read (A2 AND B1).  This adapter only re-shells that verdict into a
``CandidateContract`` and sets the R1 replacement-delivery gate from its
adapter-level assumption; it never re-judges redundancy and never assigns F/C
attributes.  Pure function, no I/O, no storage.
"""

from __future__ import annotations

from src.engine.balance.registry import BalanceCandidate, evaluate_rule1
from src.engine.balance.safety import CandidateContract, SafetyState


def build_repeat_read_candidate(
    candidate: BalanceCandidate,
) -> tuple[CandidateContract, SafetyState] | None:
    """Map a balance rule-① repeat-read verdict into a second-batch contract.

    Returns ``None`` when rule ① does not find a deletable earlier equivalent
    read, so the caller may let the action proceed.
    """

    decision = evaluate_rule1(candidate)
    if not decision.deletable:
        return None

    a2 = decision.attributes["A2"]
    match_level = a2.match_level
    pending_id = candidate.strict_identity or candidate.relaxed_identity or candidate.target
    replacement_ref = decision.prior_tool_use_id

    contract = CandidateContract(
        candidate_id=f"repeat_read:{pending_id}",
        target_id=pending_id,
        redundancy_type="repeat_read",
        detection_evidence={
            "a2": True,
            "b1": True,
            "match_level": match_level,
            "prior_tool_use_id": replacement_ref,
            "target": candidate.target,
            "gate_source": "adapter_assumption",
        },
        replacement_ref=replacement_ref,
        treatment_set=frozenset({pending_id}),
        evidence_level="structural",
    )

    state = SafetyState(
        stage="pre_execution",
        target_kind="read",
        target_has_irreversible_write=False,
        # Adapter-level assumption, recorded as ``gate_source`` in the
        # contract evidence above: the replacement for a repeated read is the
        # earlier read's own output -- re-reading an unchanged file returns
        # "File unchanged", so the prior result is always deliverable.
        replacement_deliverable=True,
    )

    return contract, state
