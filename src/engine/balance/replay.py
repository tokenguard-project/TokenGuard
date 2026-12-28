"""Source-neutral offline replay for balance front-stage Rule ①.

This module deliberately accepts independent contribution truth as input.
It does not derive either an attribute or a label from an existing redundancy
judgement, so the offline result cannot validate Rule ① circularly.  A graph
or trace adapter is responsible for supplying the ordered actions and truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from src.engine.balance.registry import (
    BalanceCandidate,
    PriorObservation,
    RuleDecision,
    evaluate_rule1,
)

FILE_READ = "file_read"
COMMAND_RETRY = "command_retry"
WRITE = "write"
COMPACTION = "compaction"
"""Marker action (issue #73): advances the global compaction generation.

It carries no target and scores nothing; it only bumps the running counter so
every candidate and observation recorded after it is stamped one generation
higher, mirroring the live ledger's ``record_compaction``.
"""
RULE1_SUBTYPES = (FILE_READ, COMMAND_RETRY)
CoverageStatus = Literal["covered", "deferred_coverage_insufficient"]
Classification = Literal["TP", "FP", "TN", "FN"]


@dataclass(frozen=True)
class ReplayAction:
    """One ordered fact supplied by a trace or causal-graph adapter.

    ``truth_deletable`` is intentionally independent of Rule ①: ``True``
    means the current output has no later non-replaceable contribution and is
    absent from final delivery; ``False`` means it does contribute; ``None``
    means the evidence is incomplete and is excluded from the matrix.
    """

    action_id: str
    subtype: str
    target: str | None
    strict_identity: str | None = None
    relaxed_identity: str | None = None
    terminal_event: str = ""
    observable: bool = False
    truth_deletable: bool | None = None
    tool_use_id: str | None = None
    user_requested: bool = False
    """Issue #73: the user named this target in the current turn (verbatim).

    Defaults to ``False`` so a trace without a naming user prompt keeps the
    reread flagged; only a positive verbatim match excuses it.
    """


@dataclass
class ConfusionMatrix:
    """Four-cell result for one scope, with no rate threshold baked in."""

    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.tn + self.fn

    @property
    def coverage_status(self) -> CoverageStatus:
        if all((self.tp, self.fp, self.tn, self.fn)):
            return "covered"
        return "deferred_coverage_insufficient"

    def record(self, classification: Classification) -> None:
        if classification == "TP":
            self.tp += 1
        elif classification == "FP":
            self.fp += 1
        elif classification == "TN":
            self.tn += 1
        else:
            self.fn += 1


@dataclass(frozen=True)
class ReplayOutcome:
    """A scored or unscored Rule ① candidate, retained for audit."""

    action_id: str
    subtype: str
    decision: RuleDecision
    truth_deletable: bool | None
    classification: Classification | None


@dataclass(frozen=True)
class ReplayExclusion:
    """One action omitted from the formal matrix and the reason why."""

    action_id: str
    subtype: str
    reason: str


@dataclass(frozen=True)
class ReplayReport:
    """Rule ① aggregate, subtype aggregates, and complete audit trail."""

    overall: ConfusionMatrix
    by_subtype: dict[str, ConfusionMatrix]
    outcomes: tuple[ReplayOutcome, ...]
    exclusions: tuple[ReplayExclusion, ...]


def _candidate_exclusion_reason(action: ReplayAction) -> str | None:
    if not action.target:
        return "target_missing"
    if not (action.strict_identity or action.relaxed_identity):
        return "identity_missing"
    if not action.terminal_event:
        return "terminal_event_missing"
    if not action.observable:
        return "observation_not_reusable"
    return None


def _classification(
    decision: RuleDecision,
    truth_deletable: bool,
) -> Classification:
    if decision.deletable:
        return "TP" if truth_deletable else "FP"
    return "FN" if truth_deletable else "TN"


def replay_rule1(actions: Sequence[ReplayAction]) -> ReplayReport:
    """Replay ordered atomic facts through the same registry as the live hook.

    Write facts advance only their target's epoch.  Candidate facts are limited
    to the defined file-read and command-retry scopes.  An unscorable current
    candidate still becomes a prior observation when its terminal result is
    reusable, because label evidence and A2 evidence intentionally differ.
    """

    write_epochs: dict[str, int] = {}
    prior_observations: list[PriorObservation] = []
    compaction_generation = 0
    overall = ConfusionMatrix()
    by_subtype = {subtype: ConfusionMatrix() for subtype in RULE1_SUBTYPES}
    outcomes: list[ReplayOutcome] = []
    exclusions: list[ReplayExclusion] = []

    for action in actions:
        if action.subtype == WRITE:
            if action.target:
                write_epochs[action.target] = write_epochs.get(action.target, 0) + 1
            else:
                exclusions.append(
                    ReplayExclusion(action.action_id, action.subtype, "write_target_missing")
                )
            continue

        if action.subtype == COMPACTION:
            # A compaction is a global read-invalidation barrier (issue #73):
            # every candidate/observation after it is one generation higher, so
            # a reread of content read before it is excused by C1.
            compaction_generation += 1
            continue

        if action.subtype not in RULE1_SUBTYPES:
            exclusions.append(
                ReplayExclusion(action.action_id, action.subtype, "outside_rule1_scope")
            )
            continue

        reason = _candidate_exclusion_reason(action)
        if reason:
            exclusions.append(ReplayExclusion(action.action_id, action.subtype, reason))
            continue

        target = action.target
        assert target is not None  # narrowed by _candidate_exclusion_reason
        candidate = BalanceCandidate(
            target=target,
            strict_identity=action.strict_identity,
            relaxed_identity=action.relaxed_identity,
            target_write_epoch=write_epochs.get(target, 0),
            prior_observations=tuple(prior_observations),
            compaction_generation=compaction_generation,
            user_requested=action.user_requested,
        )
        decision = evaluate_rule1(candidate)
        classification: Classification | None = None
        if action.truth_deletable is None:
            exclusions.append(
                ReplayExclusion(action.action_id, action.subtype, "truth_incomplete")
            )
        else:
            classification = _classification(decision, action.truth_deletable)
            overall.record(classification)
            by_subtype[action.subtype].record(classification)

        outcomes.append(
            ReplayOutcome(
                action_id=action.action_id,
                subtype=action.subtype,
                decision=decision,
                truth_deletable=action.truth_deletable,
                classification=classification,
            )
        )
        prior_observations.append(
            PriorObservation(
                target=target,
                strict_identity=action.strict_identity,
                relaxed_identity=action.relaxed_identity,
                target_write_epoch=write_epochs.get(target, 0),
                tool_use_id=action.tool_use_id or action.action_id,
                observable=True,
                terminal_event=action.terminal_event,
                compaction_generation=compaction_generation,
            )
        )

    return ReplayReport(
        overall=overall,
        by_subtype=by_subtype,
        outcomes=tuple(outcomes),
        exclusions=tuple(exclusions),
    )
