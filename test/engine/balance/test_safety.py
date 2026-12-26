"""Tests for the second-batch deletion-safety decision table."""

from __future__ import annotations

from src.engine.balance.safety import (
    SAFETY_ATTRIBUTE_REGISTRY,
    SAFETY_RULE_TABLE,
    CandidateContract,
    SafetyState,
    evaluate_safety_rules,
)


SEVEN_ATTRIBUTES = ("F1", "F2", "F4", "C1", "C2", "C3", "C4")


def _contract(
    *,
    target_id: str = "action-1",
    replacement_ref: str | None = None,
    treatment_set: frozenset[str] | None = None,
    detection_evidence: dict[str, object] | None = None,
) -> CandidateContract:
    return CandidateContract(
        candidate_id="candidate-1",
        target_id=target_id,
        redundancy_type="command_retry",
        detection_evidence=(
            {"source_node": "action-0"}
            if detection_evidence is None
            else detection_evidence
        ),
        replacement_ref=replacement_ref,
        treatment_set=treatment_set or frozenset({target_id}),
        evidence_level="structural",
    )


def _safe_in_flight_state(**overrides: object) -> SafetyState:
    values: dict[str, object] = {
        "stage": "in_flight",
        "target_kind": "execute",
        "target_has_irreversible_write": False,
        "replacement_deliverable": None,
        "target_process_id": "pid-target",
        "session_root_process_id": "pid-root",
        "process_closure_members": frozenset({"action-1"}),
        "live_process_members": frozenset({"action-1"}),
        "contains_subtree_members": frozenset({"action-1"}),
        "live_child_behaviors": frozenset(),
        "inflight_waiters": frozenset(),
        "forward_live_behaviors": frozenset(),
        "same_file_live_behaviors": frozenset(),
        "is_container": False,
    }
    values.update(overrides)
    return SafetyState(**values)  # type: ignore[arg-type]


def test_registry_exposes_exactly_the_seven_second_batch_safety_attributes() -> None:
    assert tuple(SAFETY_ATTRIBUTE_REGISTRY) == SEVEN_ATTRIBUTES
    assert {rule.rule_id for rule in SAFETY_RULE_TABLE} == {"R1", "R2", "R3", "R4"}


def test_rule_attribute_formulas_follow_the_seven_attribute_table() -> None:
    by_id = {rule.rule_id: rule for rule in SAFETY_RULE_TABLE}

    assert by_id["R1"].required_attributes == ()
    assert by_id["R2"].required_attributes == ("F1", "F2", "F4", "C1")
    assert by_id["R3"].required_attributes == ("F1", "F2", "F4", "C2", "C3")
    assert by_id["R4"].required_attributes == ("F1", "F2", "F4", "C2", "C3")


def test_r1_denies_a_safe_pre_execution_candidate_with_a_deliverable_replacement() -> None:
    decision = evaluate_safety_rules(
        _contract(replacement_ref="toolu-prior"),
        SafetyState(
            stage="pre_execution",
            target_kind="execute",
            target_has_irreversible_write=False,
            replacement_deliverable=True,
        ),
    )

    assert decision.allowed is True
    assert decision.rule_id == "R1"
    assert decision.action == "deny_before_execution"
    assert decision.scope == frozenset({"action-1"})
    assert decision.r1_gate == "true"
    assert decision.failed_attributes == ()
    assert set(decision.attributes) == set(SEVEN_ATTRIBUTES)


def test_r1_gate_unknown_or_false_never_authorizes_the_deny() -> None:
    for deliverable, expected_gate in ((None, "unknown"), (False, "false")):
        decision = evaluate_safety_rules(
            _contract(replacement_ref="toolu-prior"),
            SafetyState(
                stage="pre_execution",
                target_kind="execute",
                target_has_irreversible_write=False,
                replacement_deliverable=deliverable,
            ),
        )

        assert decision.allowed is False
        assert decision.rule_id is None
        assert decision.evaluated_rule_id == "R1"
        assert decision.r1_gate == expected_gate
        assert decision.failed_attributes == ()


def test_r1_shape_without_a_replacement_ref_is_outside_the_rule_shape() -> None:
    decision = evaluate_safety_rules(
        _contract(replacement_ref=None),
        SafetyState(
            stage="pre_execution",
            target_kind="execute",
            target_has_irreversible_write=False,
            replacement_deliverable=True,
        ),
    )

    assert decision.allowed is False
    assert decision.evaluated_rule_id is None
    assert decision.r1_gate is None


def test_r2_terminates_only_one_safe_in_flight_target() -> None:
    decision = evaluate_safety_rules(_contract(), _safe_in_flight_state())

    assert decision.allowed is True
    assert decision.rule_id == "R2"
    assert decision.action == "terminate_target"
    assert decision.scope == frozenset({"action-1"})
    assert decision.r1_gate is None


def test_write_target_in_flight_is_allowed_under_r2_when_f_and_c_hold() -> None:
    # Approved migration (balance-algorithm.md §0, 2026-09-05): the former S2
    # write-target hard downgrade is retired; the side-effect classification
    # stays audit-only and must not change the strong-action conclusion.
    decision = evaluate_safety_rules(
        _contract(),
        _safe_in_flight_state(
            target_kind="write",
            target_has_irreversible_write=True,
        ),
    )

    assert decision.allowed is True
    assert decision.rule_id == "R2"


def test_unknown_side_effect_in_flight_is_allowed_under_r2_when_f_and_c_hold() -> None:
    decision = evaluate_safety_rules(
        _contract(),
        _safe_in_flight_state(target_has_irreversible_write=None),
    )

    assert decision.allowed is True
    assert decision.rule_id == "R2"
    assert decision.attributes["F1"].value is True
    assert decision.attributes["C1"].value is True


def test_r3_handles_a_process_closure_before_the_single_target_rule() -> None:
    treatment_set = frozenset({"action-1", "process-child"})
    decision = evaluate_safety_rules(
        _contract(treatment_set=treatment_set),
        _safe_in_flight_state(
            process_closure_members=treatment_set,
            live_process_members=treatment_set,
        ),
    )

    assert decision.allowed is True
    assert decision.rule_id == "R3"
    assert decision.action == "terminate_process_closure"
    assert decision.scope == treatment_set


def test_r4_handles_a_container_subtree_before_r3() -> None:
    treatment_set = frozenset({"action-1", "child-a", "child-b"})
    decision = evaluate_safety_rules(
        _contract(treatment_set=treatment_set),
        _safe_in_flight_state(
            process_closure_members=treatment_set,
            live_process_members=treatment_set,
            contains_subtree_members=treatment_set,
            live_child_behaviors=frozenset({"child-a", "child-b"}),
            is_container=True,
        ),
    )

    assert decision.allowed is True
    assert decision.rule_id == "R4"
    assert decision.action == "terminate_subtree"
    assert decision.scope == treatment_set


def test_write_target_with_a_deliverable_replacement_is_r1_allowed() -> None:
    # The pinned approved flip: the quota-mirror-probe redirect rerun
    # (``probe > /tmp/out.txt``) used to fail on the retired S2 write gate;
    # under the seven-attribute rules a deliverable replacement is enough.
    decision = evaluate_safety_rules(
        _contract(replacement_ref="toolu-prior"),
        SafetyState(
            stage="pre_execution",
            target_kind="execute",
            target_has_irreversible_write=True,
            replacement_deliverable=True,
        ),
    )

    assert decision.allowed is True
    assert decision.rule_id == "R1"
    assert decision.r1_gate == "true"


def test_missing_contract_or_gate_evidence_never_authorizes_a_strong_action() -> None:
    decision = evaluate_safety_rules(
        _contract(detection_evidence={}, replacement_ref="toolu-prior"),
        SafetyState(
            stage="pre_execution",
            target_kind="execute",
            target_has_irreversible_write=False,
            replacement_deliverable=None,
        ),
    )

    assert decision.allowed is False
    assert "detection_evidence_missing" in decision.contract_errors
    assert decision.r1_gate == "unknown"


def test_c4_is_reported_but_does_not_block_r1() -> None:
    decision = evaluate_safety_rules(
        _contract(replacement_ref="toolu-prior"),
        SafetyState(
            stage="pre_execution",
            target_kind="execute",
            target_has_irreversible_write=False,
            replacement_deliverable=True,
            same_file_live_behaviors=frozenset({"other-action"}),
        ),
    )

    assert decision.allowed is True
    assert decision.rule_id == "R1"
    assert decision.attributes["C4"].value is False


def test_out_of_set_waiter_blocks_r3() -> None:
    treatment_set = frozenset({"action-1", "process-child"})
    decision = evaluate_safety_rules(
        _contract(treatment_set=treatment_set),
        _safe_in_flight_state(
            process_closure_members=treatment_set,
            live_process_members=treatment_set,
            inflight_waiters=frozenset({"outside-waiter"}),
            forward_live_behaviors=frozenset({"outside-waiter"}),
        ),
    )

    assert decision.allowed is False
    assert decision.evaluated_rule_id == "R3"
    assert decision.attributes["C2"].value is False
    assert decision.attributes["C3"].value is False


def test_f4_is_false_when_a_live_child_behavior_is_out_of_set() -> None:
    decision = evaluate_safety_rules(
        _contract(),
        _safe_in_flight_state(
            live_child_behaviors=frozenset({"outside-child"}),
        ),
    )

    assert decision.allowed is False
    assert decision.evaluated_rule_id == "R2"
    assert decision.attributes["F4"].value is False
    assert "F4" in decision.failed_attributes


def test_f2_is_false_when_a_live_closure_member_is_out_of_set() -> None:
    # Single-member treatment set: the R2 shape matches and F2 blocks it.
    single = evaluate_safety_rules(
        _contract(),
        _safe_in_flight_state(
            process_closure_members=frozenset({"action-1", "stray-process"}),
            live_process_members=frozenset({"action-1", "stray-process"}),
        ),
    )

    assert single.attributes["F2"].value is False
    assert single.attributes["F2"].raw_evidence["out_of_set_live_processes"] == (
        "stray-process",
    )
    assert single.allowed is False
    assert single.rule_id is None
    assert single.evaluated_rule_id == "R2"
    assert "F2" in single.failed_attributes

    # Tree-shaped treatment set with a live closure member outside it: the
    # closure is no longer inside the set, so neither R3 nor R2 authorizes.
    treatment_set = frozenset({"action-1", "process-child"})
    closure = treatment_set | {"stray-process"}
    tree = evaluate_safety_rules(
        _contract(treatment_set=treatment_set),
        _safe_in_flight_state(
            process_closure_members=closure,
            live_process_members=closure,
        ),
    )

    assert tree.attributes["F2"].value is False
    assert tree.allowed is False
    assert tree.rule_id is None
    assert tree.action is None
    assert tree.scope == frozenset()


def test_c1_unknown_blocks_r2() -> None:
    decision = evaluate_safety_rules(
        _contract(),
        _safe_in_flight_state(inflight_waiters=None),
    )

    assert decision.attributes["C1"].value is None
    assert decision.allowed is False
    assert decision.rule_id is None
    assert decision.evaluated_rule_id == "R2"
    assert "C1" in decision.failed_attributes


def test_c2_unknown_blocks_r3() -> None:
    treatment_set = frozenset({"action-1", "process-child"})
    decision = evaluate_safety_rules(
        _contract(treatment_set=treatment_set),
        _safe_in_flight_state(
            process_closure_members=treatment_set,
            live_process_members=treatment_set,
            inflight_waiters=None,
        ),
    )

    assert decision.attributes["C2"].value is None
    assert decision.attributes["C3"].value is True
    assert decision.allowed is False
    assert decision.rule_id is None
    assert decision.evaluated_rule_id == "R3"
    assert decision.failed_attributes == ("C2",)


def test_c2_false_alone_blocks_r3() -> None:
    treatment_set = frozenset({"action-1", "process-child"})
    decision = evaluate_safety_rules(
        _contract(treatment_set=treatment_set),
        _safe_in_flight_state(
            process_closure_members=treatment_set,
            live_process_members=treatment_set,
            inflight_waiters=frozenset({"outside-waiter"}),
            forward_live_behaviors=frozenset(),
        ),
    )

    assert decision.attributes["C2"].value is False
    assert decision.attributes["C3"].value is True
    assert decision.allowed is False
    assert decision.evaluated_rule_id == "R3"
    assert decision.failed_attributes == ("C2",)


def test_r4_is_blocked_when_f4_is_false() -> None:
    treatment_set = frozenset({"action-1", "child-a", "child-b"})
    decision = evaluate_safety_rules(
        _contract(treatment_set=treatment_set),
        _safe_in_flight_state(
            process_closure_members=treatment_set,
            live_process_members=treatment_set,
            contains_subtree_members=treatment_set,
            live_child_behaviors=frozenset({"child-a", "outside-child"}),
            is_container=True,
        ),
    )

    assert decision.attributes["F4"].value is False
    assert decision.allowed is False
    assert decision.rule_id is None
    assert decision.evaluated_rule_id == "R4"
    assert "F4" in decision.failed_attributes


def test_failed_attributes_only_ever_name_the_seven_attributes() -> None:
    decisions = [
        evaluate_safety_rules(_contract(), _safe_in_flight_state()),
        evaluate_safety_rules(
            _contract(),
            _safe_in_flight_state(
                live_child_behaviors=frozenset({"outside-child"}),
                inflight_waiters=frozenset({"outside-waiter"}),
                target_process_id=None,
            ),
        ),
        evaluate_safety_rules(
            _contract(replacement_ref="toolu-prior"),
            SafetyState(
                stage="pre_execution",
                target_kind="write",
                target_has_irreversible_write=True,
                replacement_deliverable=False,
            ),
        ),
    ]

    for decision in decisions:
        assert set(decision.failed_attributes) <= set(SEVEN_ATTRIBUTES)
        assert set(decision.attributes) == set(SEVEN_ATTRIBUTES)
