"""Data-driven, pure evaluation for balance front-stage rule ①.

The rule is a finite conjunction of categorical attributes:

* ``A2`` — the prospective action has an earlier, observable equivalent;
* ``B1`` — no write invalidated that earlier observation;
* ``C1`` — no compaction invalidated that earlier observation (issue #73);
* ``C2`` — the user did not explicitly request this action (issue #73).

``A2``/``B1`` establish the ordinary redundant repeat.  ``C1``/``C2`` are the
issue #73 exclusions: each is a strictly additive *suppressor* whose signal
defaults to a value that keeps the finding flagged, so a missing or mis-shaped
signal never silently hides a redundant repeat (conservative failure toward
flagging).  ``C1`` excludes only when a compaction is *positively observed*
strictly between the prior observation and the reread; ``C2`` excludes only on
a *positive* user-requested signal.

The hook and offline replay adapt their own event/graph data into
``BalanceCandidate``.  This module never reads storage or performs I/O, so
both paths execute precisely the same attribute and rule logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

MatchLevel = Literal["strict", "relaxed"]
"""Which A2 identity level established the earlier equivalent action."""


@dataclass(frozen=True)
class PriorObservation:
    """A completed prior action that may serve as the reusable source."""

    target: str
    strict_identity: str | None
    relaxed_identity: str | None
    target_write_epoch: int
    tool_use_id: str
    observable: bool
    terminal_event: str = ""
    outcome_masked: bool = False
    has_output: bool = True
    success_proven: bool = False
    compaction_generation: int = 0
    """Compaction counter in effect when this observation was recorded (#73).

    Defaults to ``0`` so a ledger/graph that never saw a compaction leaves
    every observation at generation ``0`` and ``C1`` stays satisfied.
    """


@dataclass(frozen=True)
class BalanceCandidate:
    """Everything rule ① needs to decide a prospective action."""

    target: str
    strict_identity: str | None
    relaxed_identity: str | None
    target_write_epoch: int
    prior_observations: tuple[PriorObservation, ...] = ()
    compaction_generation: int = 0
    """Compaction counter in effect at this prospective action (#73).

    ``C1`` compares this to the selected prior's counter; when a compaction
    occurred strictly between them the counters differ and the reread is
    excused.  Defaults to ``0`` so an absent compaction signal keeps the
    finding flagged.
    """
    user_requested: bool = False
    """Whether the user explicitly named this target in the current turn (#73).

    A narrow verbatim lexical proxy captured upstream in the hook/adapter
    layer; the pure rule only sees the boolean.  Defaults to ``False`` so an
    absent/ambiguous/paraphrased request keeps the finding flagged.
    """


@dataclass(frozen=True)
class AttributeEvidence:
    """One categorical attribute result plus its minimal audit evidence."""

    name: str
    value: bool
    prior_observation: PriorObservation | None = None
    match_level: MatchLevel | None = None


@dataclass(frozen=True)
class Rule:
    """One finite conjunction in the balance rule table."""

    rule_id: str
    required_attributes: tuple[str, ...]
    action: str


@dataclass(frozen=True)
class RuleDecision:
    """The rule-table result for one prospective action."""

    deletable: bool
    action: str | None
    rule_id: str | None
    prior_tool_use_id: str | None
    attributes: dict[str, AttributeEvidence]


def _equivalent_prior(
    candidate: BalanceCandidate,
    *,
    identity: str | None,
    level: MatchLevel,
) -> AttributeEvidence:
    """Return the most recent observable prior observation at one identity level."""

    if not identity:
        return AttributeEvidence(name="A2", value=False)

    for prior in reversed(candidate.prior_observations):
        if not prior.observable or prior.target != candidate.target:
            continue
        prior_identity = (
            prior.strict_identity if level == "strict" else prior.relaxed_identity
        )
        if prior_identity == identity:
            return AttributeEvidence(
                name="A2",
                value=True,
                prior_observation=prior,
                match_level=level,
            )
    return AttributeEvidence(name="A2", value=False)


def evaluate_a2(candidate: BalanceCandidate) -> AttributeEvidence:
    """Evaluate repeated identity, preferring strict over relaxed matching."""

    strict = _equivalent_prior(
        candidate,
        identity=candidate.strict_identity,
        level="strict",
    )
    if strict.value:
        return strict
    return _equivalent_prior(
        candidate,
        identity=candidate.relaxed_identity,
        level="relaxed",
    )


def evaluate_b1(
    candidate: BalanceCandidate,
    a2: AttributeEvidence,
) -> AttributeEvidence:
    """Evaluate whether the selected prior observation remains uninvalidated."""

    prior = a2.prior_observation
    return AttributeEvidence(
        name="B1",
        value=prior is not None and prior.target_write_epoch == candidate.target_write_epoch,
        prior_observation=prior,
    )


def evaluate_c1(
    candidate: BalanceCandidate,
    a2: AttributeEvidence,
) -> AttributeEvidence:
    """Evaluate whether no compaction invalidated the selected prior (issue #73).

    A compaction is a global read-invalidation barrier: when one occurred
    strictly between the prior observation and this reread, the earlier content
    was legitimately evicted from context and the reread is necessary rather
    than redundant.  Mirrors ``B1`` and consumes A2's selected prior: the value
    is ``True`` only while the prior's compaction generation equals the
    candidate's.  When no compaction was ever observed both are ``0`` (equal),
    so the missing signal never suppresses a finding; a compaction that
    happened *before* the prior read leaves both at the same higher generation
    and likewise does not excuse a later redundant reread.
    """

    prior = a2.prior_observation
    return AttributeEvidence(
        name="C1",
        value=prior is not None
        and prior.compaction_generation == candidate.compaction_generation,
        prior_observation=prior,
    )


def evaluate_c2(candidate: BalanceCandidate) -> AttributeEvidence:
    """Evaluate whether the user did not explicitly request this action (#73).

    ``user_requested`` is a narrow verbatim lexical proxy resolved upstream; the
    pure rule only sees the boolean.  Default ``False`` (no positive request
    observed) yields ``True`` and leaves an ordinary redundant repeat flagged;
    only a positively observed user request flips this to ``False`` and excuses
    the reread.
    """

    return AttributeEvidence(name="C2", value=not candidate.user_requested)


AttributeEvaluator = Callable[[BalanceCandidate], AttributeEvidence]
ATTRIBUTE_REGISTRY: dict[str, AttributeEvaluator] = {"A2": evaluate_a2}
"""First-batch attribute registry; B1 consumes A2's selected prior evidence."""


RULE_TABLE: tuple[Rule, ...] = (
    Rule(
        rule_id="rule1",
        required_attributes=("A2", "B1", "C1", "C2"),
        action="deny_before_execution",
    ),
)
"""Finite, data-driven first-batch balance rule table.

``C1`` (no intervening compaction) and ``C2`` (not user-requested) are the
issue #73 exclusion attributes; both default to satisfied so their absence
preserves the pre-#73 A2 ∧ B1 behaviour.
"""


def evaluate_rule1(candidate: BalanceCandidate) -> RuleDecision:
    """Evaluate the only first-batch rule without side effects or I/O."""

    a2 = ATTRIBUTE_REGISTRY["A2"](candidate)
    attributes = {
        "A2": a2,
        "B1": evaluate_b1(candidate, a2),
        "C1": evaluate_c1(candidate, a2),
        "C2": evaluate_c2(candidate),
    }
    rule = RULE_TABLE[0]
    deletable = all(attributes[name].value for name in rule.required_attributes)
    prior = a2.prior_observation
    return RuleDecision(
        deletable=deletable,
        action=rule.action if deletable else None,
        rule_id=rule.rule_id if deletable else None,
        prior_tool_use_id=prior.tool_use_id if deletable and prior else None,
        attributes=attributes,
    )
