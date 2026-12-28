"""Pure second-batch deletion-safety rules for the balance front stage.

Detection owns whether a behavior is redundant.  This module consumes that
candidate contract plus independently collected process/graph facts and answers
only whether a particular strong action stays within the requested safety
boundary.  It performs no I/O and is shared by offline replay and live adapters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Mapping


EvidenceLevel = Literal["structural", "knowledge", "semantic"]
Stage = Literal["pre_execution", "in_flight"]
TargetKind = Literal["read", "write", "execute"]
ScopeKind = Literal["target", "process_closure", "subtree"]
R1GateValue = Literal["true", "false", "unknown"]


@dataclass(frozen=True)
class CandidateContract:
    """The detection-owned input passed to the balance safety layer."""

    candidate_id: str
    target_id: str
    redundancy_type: str
    detection_evidence: Mapping[str, object]
    replacement_ref: str | None
    treatment_set: frozenset[str]
    evidence_level: EvidenceLevel


@dataclass(frozen=True)
class SafetyState:
    """Runtime or replay facts used exclusively for deletion-safety checks.

    All member identifiers share the ``CandidateContract.treatment_set``
    namespace.  An adapter maps graph nodes and process observations into that
    namespace before calling the pure evaluator.
    """

    stage: Stage | None = None
    target_kind: TargetKind | None = None
    target_has_irreversible_write: bool | None = None
    replacement_deliverable: bool | None = None
    target_process_id: str | None = None
    session_root_process_id: str | None = None
    process_closure_members: frozenset[str] | None = None
    live_process_members: frozenset[str] | None = None
    contains_subtree_members: frozenset[str] | None = None
    live_child_behaviors: frozenset[str] | None = None
    inflight_waiters: frozenset[str] | None = None
    forward_live_behaviors: frozenset[str] | None = None
    same_file_live_behaviors: frozenset[str] | None = None
    is_container: bool | None = None


@dataclass(frozen=True)
class SafetyAttributeEvidence:
    """One atomic safety fact, including the source facts used to decide it."""

    name: str
    value: bool | None
    raw_evidence: Mapping[str, object]

    @property
    def evidence_complete(self) -> bool:
        """Whether this is a proven yes/no fact rather than an unknown."""

        return self.value is not None


@dataclass(frozen=True)
class SafetyRule:
    """One finite strong-action rule in the second-batch decision table."""

    rule_id: str
    required_attributes: tuple[str, ...]
    action: str
    scope_kind: ScopeKind


@dataclass(frozen=True)
class SafetyDecision:
    """Pure decision plus complete audit evidence for one candidate.

    ``r1_gate`` renders the R1-only replacement-deliverable gate whenever the
    R1 rule shape (``stage == "pre_execution"`` with a non-empty
    ``replacement_ref``) was matched, and is ``None`` for every other shape.
    """

    allowed: bool
    action: str | None
    rule_id: str | None
    evaluated_rule_id: str | None
    scope: frozenset[str]
    attributes: Mapping[str, SafetyAttributeEvidence]
    contract_errors: tuple[str, ...]
    failed_attributes: tuple[str, ...]
    r1_gate: R1GateValue | None = None


def _members(value: frozenset[str] | None) -> tuple[str, ...] | None:
    return tuple(sorted(value)) if value is not None else None


def _attribute(
    name: str,
    value: bool | None,
    **raw_evidence: object,
) -> SafetyAttributeEvidence:
    return SafetyAttributeEvidence(name=name, value=value, raw_evidence=raw_evidence)


def evaluate_r1_replacement_gate(state: SafetyState) -> SafetyAttributeEvidence:
    """The R1-only replacement-deliverable gate (not a registry attribute).

    R1 refuses a redundant action before it runs, so the downstream keeps its
    input only if the earlier result can actually be delivered.  ``None`` means
    the adapter could not prove delivery, and the gate fails closed.  Per
    balance-algorithm.md §1.2 this gate serves R1 alone; it is never registered
    as a safety attribute and never consulted by R2-R4.
    """

    return _attribute(
        "r1_gate",
        state.replacement_deliverable,
        replacement_deliverable=state.replacement_deliverable,
    )


def evaluate_f1(contract: CandidateContract, state: SafetyState) -> SafetyAttributeEvidence:
    """Whether an individual, non-session-root process can be controlled."""

    del contract
    if state.target_process_id is None or state.session_root_process_id is None:
        return _attribute(
            "F1",
            None,
            target_process_id=state.target_process_id,
            session_root_process_id=state.session_root_process_id,
        )
    return _attribute(
        "F1",
        state.target_process_id != state.session_root_process_id,
        target_process_id=state.target_process_id,
        session_root_process_id=state.session_root_process_id,
    )


def evaluate_f2(contract: CandidateContract, state: SafetyState) -> SafetyAttributeEvidence:
    """Whether no live process outside the treatment set would be killed."""

    closure = state.process_closure_members
    live = state.live_process_members
    if closure is None or live is None:
        return _attribute(
            "F2",
            None,
            process_closure_members=_members(closure),
            live_process_members=_members(live),
            treatment_set=_members(contract.treatment_set),
        )
    out_of_set = (closure & live) - contract.treatment_set
    return _attribute(
        "F2",
        not out_of_set,
        process_closure_members=_members(closure),
        live_process_members=_members(live),
        out_of_set_live_processes=_members(out_of_set),
        treatment_set=_members(contract.treatment_set),
    )


def evaluate_f4(contract: CandidateContract, state: SafetyState) -> SafetyAttributeEvidence:
    """Whether no live child behavior outside the treatment set would die."""

    children = state.live_child_behaviors
    if children is None:
        return _attribute(
            "F4",
            None,
            live_child_behaviors=None,
            treatment_set=_members(contract.treatment_set),
        )
    out_of_set = children - contract.treatment_set
    return _attribute(
        "F4",
        not out_of_set,
        live_child_behaviors=_members(children),
        out_of_set_live_children=_members(out_of_set),
        treatment_set=_members(contract.treatment_set),
    )


def evaluate_c1(contract: CandidateContract, state: SafetyState) -> SafetyAttributeEvidence:
    """Whether no currently running behavior waits for the target output."""

    del contract
    waiters = state.inflight_waiters
    return _attribute("C1", None if waiters is None else not waiters, inflight_waiters=_members(waiters))


def evaluate_c2(contract: CandidateContract, state: SafetyState) -> SafetyAttributeEvidence:
    """Whether every in-flight waiter is explicitly in the treatment set."""

    waiters = state.inflight_waiters
    if waiters is None:
        return _attribute("C2", None, inflight_waiters=None, treatment_set=_members(contract.treatment_set))
    out_of_set = waiters - contract.treatment_set
    return _attribute(
        "C2",
        not out_of_set,
        inflight_waiters=_members(waiters),
        out_of_set_waiters=_members(out_of_set),
        treatment_set=_members(contract.treatment_set),
    )


def evaluate_c3(contract: CandidateContract, state: SafetyState) -> SafetyAttributeEvidence:
    """Whether the live forward closure stays inside the treatment set."""

    forward_live = state.forward_live_behaviors
    if forward_live is None:
        return _attribute(
            "C3",
            None,
            forward_live_behaviors=None,
            treatment_set=_members(contract.treatment_set),
        )
    out_of_set = forward_live - contract.treatment_set
    return _attribute(
        "C3",
        not out_of_set,
        forward_live_behaviors=_members(forward_live),
        out_of_set_forward_behaviors=_members(out_of_set),
        treatment_set=_members(contract.treatment_set),
    )


def evaluate_c4(contract: CandidateContract, state: SafetyState) -> SafetyAttributeEvidence:
    """Record a same-file risk signal without using it as a hard blocker."""

    del contract
    active = state.same_file_live_behaviors
    return _attribute(
        "C4",
        None if active is None else not active,
        same_file_live_behaviors=_members(active),
    )


SafetyAttributeEvaluator = Callable[[CandidateContract, SafetyState], SafetyAttributeEvidence]
SAFETY_ATTRIBUTE_REGISTRY: dict[str, SafetyAttributeEvaluator] = {
    "F1": evaluate_f1,
    "F2": evaluate_f2,
    "F4": evaluate_f4,
    "C1": evaluate_c1,
    "C2": evaluate_c2,
    "C3": evaluate_c3,
    "C4": evaluate_c4,
}
"""The complete second-batch safety-attribute registry: the seven attributes
of balance-algorithm.md §1.2.  ``stage`` stays a rule-shape field and the R1
``replacement_deliverable`` gate stays a rule-specific contract gate; neither
is registered here."""


SAFETY_RULE_TABLE: tuple[SafetyRule, ...] = (
    SafetyRule(
        rule_id="R1",
        required_attributes=(),
        action="deny_before_execution",
        scope_kind="target",
    ),
    SafetyRule(
        rule_id="R2",
        required_attributes=("F1", "F2", "F4", "C1"),
        action="terminate_target",
        scope_kind="target",
    ),
    SafetyRule(
        rule_id="R3",
        required_attributes=("F1", "F2", "F4", "C2", "C3"),
        action="terminate_process_closure",
        scope_kind="process_closure",
    ),
    SafetyRule(
        rule_id="R4",
        required_attributes=("F1", "F2", "F4", "C2", "C3"),
        action="terminate_subtree",
        scope_kind="subtree",
    ),
)
"""Finite table; rules are selected by safe action shape, not type name."""


_RULE_PRIORITY = ("R4", "R3", "R2", "R1")


def _contract_errors(contract: CandidateContract) -> tuple[str, ...]:
    errors: list[str] = []
    if not contract.candidate_id:
        errors.append("candidate_id_missing")
    if not contract.target_id:
        errors.append("target_id_missing")
    if not contract.redundancy_type:
        errors.append("redundancy_type_missing")
    if not contract.detection_evidence:
        errors.append("detection_evidence_missing")
    if not contract.treatment_set:
        errors.append("treatment_set_missing")
    elif contract.target_id not in contract.treatment_set:
        errors.append("target_not_in_treatment_set")
    if contract.evidence_level not in {"structural", "knowledge", "semantic"}:
        errors.append("evidence_level_invalid")
    return tuple(errors)


def evaluate_safety_attributes(
    contract: CandidateContract,
    state: SafetyState,
) -> dict[str, SafetyAttributeEvidence]:
    """Evaluate all second-batch atomic properties once for audit and rules."""

    return {
        name: evaluator(contract, state)
        for name, evaluator in SAFETY_ATTRIBUTE_REGISTRY.items()
    }


def _shape_matches(rule: SafetyRule, contract: CandidateContract, state: SafetyState) -> bool:
    if rule.rule_id == "R1":
        return state.stage == "pre_execution" and bool(contract.replacement_ref)
    if rule.rule_id == "R2":
        return state.stage == "in_flight" and len(contract.treatment_set) == 1
    if rule.rule_id == "R3":
        closure = state.process_closure_members
        return (
            state.stage == "in_flight"
            and closure is not None
            and len(closure) > 1
            and closure <= contract.treatment_set
        )
    if rule.rule_id == "R4":
        subtree = state.contains_subtree_members
        return (
            state.stage == "in_flight"
            and state.is_container is True
            and subtree is not None
            and len(subtree) > 1
            and subtree <= contract.treatment_set
        )
    raise ValueError(f"unknown safety rule: {rule.rule_id}")


def _scope_for(rule: SafetyRule, contract: CandidateContract, state: SafetyState) -> frozenset[str]:
    if rule.scope_kind == "target":
        return frozenset({contract.target_id})
    if rule.scope_kind == "process_closure":
        assert state.process_closure_members is not None
        return state.process_closure_members
    assert rule.scope_kind == "subtree"
    assert state.contains_subtree_members is not None
    return state.contains_subtree_members


def evaluate_safety_rules(contract: CandidateContract, state: SafetyState) -> SafetyDecision:
    """Choose the strongest safe action, otherwise conservatively downgrade.

    R4, R3, and R2 are ordered from most-specific scope to least-specific
    scope.  R1 is stage-exclusive, so it can remain in the same finite table.
    ``C4`` is evaluated and audited but intentionally absent from every rule.

    R1 carries no safety attributes: F / C have no object before execution.
    Its shape match (``stage == "pre_execution"`` with a non-empty
    ``replacement_ref``) fixes the R1 denominator row, and the R1-only
    replacement-deliverable gate decides whether the denial is authorized.
    """

    attributes = evaluate_safety_attributes(contract, state)
    contract_errors = _contract_errors(contract)
    rules_by_id = {rule.rule_id: rule for rule in SAFETY_RULE_TABLE}
    shape_rules = [
        rules_by_id[rule_id]
        for rule_id in _RULE_PRIORITY
        if _shape_matches(rules_by_id[rule_id], contract, state)
    ]
    r1_gate: R1GateValue | None = None
    if rules_by_id["R1"] in shape_rules:
        gate_value = evaluate_r1_replacement_gate(state).value
        if gate_value is True:
            r1_gate = "true"
        elif gate_value is False:
            r1_gate = "false"
        else:
            r1_gate = "unknown"
    failed_attributes = tuple(
        sorted(
            {
                name
                for rule in shape_rules
                for name in rule.required_attributes
                if attributes[name].value is not True
            }
        )
    )

    if not contract_errors:
        for rule in shape_rules:
            if not all(
                attributes[name].value is True for name in rule.required_attributes
            ):
                continue
            if rule.rule_id == "R1" and r1_gate != "true":
                continue
            return SafetyDecision(
                allowed=True,
                action=rule.action,
                rule_id=rule.rule_id,
                evaluated_rule_id=rule.rule_id,
                scope=_scope_for(rule, contract, state),
                attributes=attributes,
                contract_errors=(),
                failed_attributes=(),
                r1_gate=r1_gate,
            )

    return SafetyDecision(
        allowed=False,
        action=None,
        rule_id=None,
        evaluated_rule_id=shape_rules[0].rule_id if shape_rules else None,
        scope=frozenset(),
        attributes=attributes,
        contract_errors=contract_errors,
        failed_attributes=failed_attributes,
        r1_gate=r1_gate,
    )
