"""Source-neutral offline replay for second-batch deletion-safety rules.

The replay receives a detection-owned candidate contract, independently
collected safety facts, and an independently supported post-hoc safety truth.
It never calls a redundancy detector and never derives truth from a safety
attribute, preventing either direction of circular validation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from src.engine.balance.replay import Classification, ConfusionMatrix
from src.engine.balance.safety import (
    SAFETY_ATTRIBUTE_REGISTRY,
    SAFETY_RULE_TABLE,
    CandidateContract,
    SafetyDecision,
    SafetyState,
    evaluate_safety_rules,
)

_RULE_IDS = tuple(rule.rule_id for rule in SAFETY_RULE_TABLE)


@dataclass(frozen=True)
class SafetyReplayAction:
    """One candidate with independent safety truth for offline scoring."""

    action_id: str
    contract: CandidateContract
    state: SafetyState
    truth_safe: bool | None
    independent_truth_evidence: Mapping[str, object]
    detector_truth: bool | None = None


@dataclass
class AttributeCoverage:
    """Natural yes/no/unknown evidence counts for one safety attribute."""

    true_count: int = 0
    false_count: int = 0
    unknown_count: int = 0

    def record(self, value: bool | None) -> None:
        if value is True:
            self.true_count += 1
        elif value is False:
            self.false_count += 1
        else:
            self.unknown_count += 1


@dataclass
class CandidateFunnel:
    """Counts retained before and after each formal replay eligibility gate."""

    candidate_count: int = 0
    contract_complete_count: int = 0
    shape_count: int = 0
    truth_resolved_count: int = 0
    scored_count: int = 0


@dataclass(frozen=True)
class SafetyReplayOutcome:
    """A scored or excluded candidate retained with its decision audit."""

    action_id: str
    decision: SafetyDecision
    evaluated_rule_id: str | None
    truth_safe: bool | None
    detector_truth: bool | None
    classification: Classification | None


@dataclass(frozen=True)
class SafetyReplayExclusion:
    """Reason an input candidate remains outside the formal four-cell matrix."""

    action_id: str
    reason: str


@dataclass(frozen=True)
class SafetyReplayReport:
    """Rule-scoped matrices plus all coverage and exclusion evidence."""

    overall: ConfusionMatrix
    by_rule: Mapping[str, ConfusionMatrix]
    attribute_coverage: Mapping[str, AttributeCoverage]
    funnel: CandidateFunnel
    outcomes: tuple[SafetyReplayOutcome, ...]
    exclusions: tuple[SafetyReplayExclusion, ...]


def _classification(decision: SafetyDecision, truth_safe: bool) -> Classification:
    if decision.allowed:
        return "TP" if truth_safe else "FP"
    return "FN" if truth_safe else "TN"


def replay_safety(actions: Sequence[SafetyReplayAction]) -> SafetyReplayReport:
    """Evaluate second-batch rules and score only independently verifiable rows.

    An eligible denominator is fixed by ``decision.evaluated_rule_id`` before
    the safe/unsafe prediction is considered.  Thus a downgrade contributes a
    TN or FN to the same rule that would have made the strong action possible.
    """

    overall = ConfusionMatrix()
    by_rule = {rule_id: ConfusionMatrix() for rule_id in _RULE_IDS}
    coverage = {
        name: AttributeCoverage() for name in SAFETY_ATTRIBUTE_REGISTRY
    }
    funnel = CandidateFunnel()
    outcomes: list[SafetyReplayOutcome] = []
    exclusions: list[SafetyReplayExclusion] = []

    for action in actions:
        funnel.candidate_count += 1
        decision = evaluate_safety_rules(action.contract, action.state)
        for name, evidence in decision.attributes.items():
            coverage[name].record(evidence.value)

        classification: Classification | None = None
        if decision.contract_errors:
            exclusions.append(
                SafetyReplayExclusion(action.action_id, "candidate_contract_incomplete")
            )
        else:
            funnel.contract_complete_count += 1
            truth_resolved = (
                action.truth_safe is not None and bool(action.independent_truth_evidence)
            )
            if truth_resolved:
                funnel.truth_resolved_count += 1
            if decision.evaluated_rule_id is None:
                exclusions.append(
                    SafetyReplayExclusion(action.action_id, "outside_strong_rule_shape")
                )
            else:
                funnel.shape_count += 1
                if not truth_resolved:
                    exclusions.append(
                        SafetyReplayExclusion(action.action_id, "truth_unresolved")
                    )
                else:
                    assert action.truth_safe is not None
                    classification = _classification(decision, action.truth_safe)
                    overall.record(classification)
                    by_rule[decision.evaluated_rule_id].record(classification)
                    funnel.scored_count += 1

        outcomes.append(
            SafetyReplayOutcome(
                action_id=action.action_id,
                decision=decision,
                evaluated_rule_id=decision.evaluated_rule_id,
                truth_safe=action.truth_safe,
                detector_truth=action.detector_truth,
                classification=classification,
            )
        )

    return SafetyReplayReport(
        overall=overall,
        by_rule=by_rule,
        attribute_coverage=coverage,
        funnel=funnel,
        outcomes=tuple(outcomes),
        exclusions=tuple(exclusions),
    )
