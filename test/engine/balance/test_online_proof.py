"""C23: dependency-aware online proof invalidation.

A write must only invalidate the *proven consumers* of the written resource,
never every candidate.  These tests pin the proof index on its own (link,
reserve, settle, snapshot, compact, budget) and its integration with the
lightweight loop (bound targets, workspace mutations and matching successes).
They use small synthetic resource graphs, never a real workspace or host.
"""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, replace
from types import MappingProxyType

import pytest

from src.engine.balance.followup import generic_tool_identity
from src.engine.balance.lightweight_loop import (
    BalanceDecisionKind,
    LightweightBalanceLoop,
)
from src.engine.balance.online_proof import (
    GateResult,
    PreProof,
    ProofIndex,
    Scope,
    Stamp,
    canonical_request_digest,
)
from src.engine.balance.safety import (
    CandidateContract,
    SafetyState,
    evaluate_safety_rules,
)
from src.engine.modeling.observation.records import PendingCall

SESSION = "session-1"
TURN = "turn-1"
REVISION = "rev-1"
CWD = "/repo"
A = "/repo/a.py"
FIXTURE = "/repo/fixture"
PYTEST = "/repo/pytest"
B = "/repo/b.py"
OTHER = "/repo/other"


def _scope(
    *,
    host: str = "host-1",
    run: str = "run-1",
    session: str = SESSION,
    actor: str = "actor-1",
    generation: int = 1,
) -> Scope:
    return Scope(
        host=host,
        run=run,
        session=session,
        actor=actor,
        generation=generation,
        version="build-1",
        revision=REVISION,
        platform="posix",
    )


def _chain(*, budget: int | None = None) -> ProofIndex:
    index = (
        ProofIndex(_scope())
        if budget is None
        else ProofIndex(_scope(), budget=budget)
    )
    index.link(A, frozenset(), complete=True)
    index.link(FIXTURE, frozenset({A}), complete=True)
    index.link(PYTEST, frozenset({FIXTURE}), complete=True)
    return index


def _write(index: ProofIndex, attempt_id: str, paths: frozenset[str]) -> frozenset[str]:
    index.reserve(attempt_id, paths)
    return index.settle(attempt_id, paths, executed=True)


def _pre(
    loop: LightweightBalanceLoop,
    attempt_id: str,
    *,
    command: str = "pytest -q",
    turn_id: str = TURN,
):
    return loop.evaluate_pre_block(
        session_id=SESSION,
        turn_id=turn_id,
        attempt_id=attempt_id,
        policy_revision=REVISION,
        tool_name="Bash",
        tool_input={"command": command},
        cwd=CWD,
        path_platform="posix",
    )


def _read(
    loop: LightweightBalanceLoop,
    attempt_id: str,
    path: str,
    *,
    turn_id: str = TURN,
):
    return loop.evaluate_pre_block(
        session_id=SESSION,
        turn_id=turn_id,
        attempt_id=attempt_id,
        policy_revision=REVISION,
        tool_name="Read",
        tool_input={"file_path": path},
        cwd=CWD,
        path_platform="posix",
    )


def _confirm(loop: LightweightBalanceLoop, attempt_id: str, delivery_id: str) -> None:
    assert loop.bind_delivery(SESSION, TURN, REVISION, attempt_id, delivery_id)
    assert loop.confirm_deny_delivered(
        SESSION, TURN, attempt_id, delivery_id
    )


# ---------------------------------------------------------------------------
# Scope and stamp shape
# ---------------------------------------------------------------------------


def test_scope_tuple_order_is_host_run_session_actor_generation() -> None:
    scope = _scope(host="h", run="r", session="s", actor="a", generation=7)
    assert scope.as_tuple() == ("h", "r", "s", "a", 7)
    assert scope.version == "build-1"
    assert scope.revision == REVISION


def test_scope_and_stamp_are_immutable() -> None:
    scope = _scope()
    stamp = Stamp(scope=scope, epoch=0, fence=0, versions=((A, 0),))
    assert stamp.scope is scope
    assert stamp.versions == ((A, 0),)
    with pytest.raises(FrozenInstanceError):
        scope.host = "other"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        stamp.epoch = 1  # type: ignore[misc]


# ---------------------------------------------------------------------------
# ProofIndex: ordering, snapshots and propagation
# ---------------------------------------------------------------------------


def test_snapshot_orders_upstream_versions_before_the_target() -> None:
    index = _chain()
    stamp = index.snapshot(PYTEST)
    assert stamp is not None
    names = [name for name, _ in stamp.versions]
    assert names.index(A) < names.index(FIXTURE) < names.index(PYTEST)
    assert index.current(PYTEST, stamp)


def test_a_known_resource_with_no_inputs_has_a_proven_empty_closure() -> None:
    index = ProofIndex(_scope())
    index.link(A, frozenset(), complete=True)
    stamp = index.snapshot(A)
    assert stamp is not None
    assert stamp.versions == ((A, 0),)


def test_a_write_propagates_to_every_reachable_consumer() -> None:
    index = _chain()
    before = index.snapshot(PYTEST)
    assert before is not None

    affected = _write(index, "w1", frozenset({A}))

    assert {A, FIXTURE, PYTEST} <= affected
    after = index.snapshot(PYTEST)
    assert after is not None
    assert after != before
    assert not index.current(PYTEST, before)


def test_an_independent_write_never_invalidates_other_candidates() -> None:
    index = _chain()
    index.link(B, frozenset(), complete=True)
    index.link(OTHER, frozenset({B}), complete=True)
    pytest_stamp = index.snapshot(PYTEST)
    other_stamp = index.snapshot(OTHER)
    assert pytest_stamp is not None and other_stamp is not None

    affected = _write(index, "w1", frozenset({B}))

    assert OTHER in affected
    assert PYTEST not in affected
    assert index.current(PYTEST, pytest_stamp)
    assert not index.current(OTHER, other_stamp)


def test_directory_watch_matches_path_segments_not_string_prefixes() -> None:
    index = ProofIndex(_scope())
    index.link("/repo/src", frozenset(), complete=True)
    index.link("search", frozenset({"/repo/src"}), complete=True)
    stamp = index.snapshot("search")
    assert stamp is not None

    # A sibling whose *string* starts with the watched root is unrelated.
    sibling = _write(index, "w1", frozenset({"/repo/src2/x.py"}))
    assert "search" not in sibling
    assert index.current("search", stamp)

    descendant = _write(index, "w2", frozenset({"/repo/src/x.py"}))
    assert "search" in descendant
    assert not index.current("search", stamp)


def test_a_rename_invalidates_both_ends() -> None:
    index = ProofIndex(_scope())
    index.link("/repo/old.py", frozenset(), complete=True)
    index.link("/repo/new.py", frozenset(), complete=True)
    index.link("target", frozenset({"/repo/old.py", "/repo/new.py"}), complete=True)
    stamp = index.snapshot("target")
    assert stamp is not None

    affected = _write(
        index, "rename", frozenset({"/repo/old.py", "/repo/new.py"})
    )

    assert {"/repo/old.py", "/repo/new.py", "target"} <= affected
    assert not index.current("target", stamp)


def test_modify_then_restore_still_invalidates() -> None:
    index = _chain()
    stamp = index.snapshot(PYTEST)
    assert stamp is not None

    _write(index, "m1", frozenset({A}))
    _write(index, "m2", frozenset({A}))

    # Restoring the bytes does not restore the proof: the versions advanced.
    assert not index.current(PYTEST, stamp)
    assert index.snapshot(PYTEST) != stamp


def test_an_unsettled_write_blocks_snapshot_unless_excluded() -> None:
    index = _chain()
    index.reserve("w", frozenset({A}))

    assert index.snapshot(PYTEST) is None
    own = index.snapshot(PYTEST, exclude_attempt="w")
    assert own is not None

    assert index.settle("w", frozenset(), executed=False) == frozenset()
    assert index.snapshot(PYTEST) is not None


def test_unknown_execution_keeps_uncertainty_until_an_authoritative_result() -> None:
    index = _chain()
    index.reserve("w", frozenset({A}))

    affected = index.settle("w", frozenset({A}), executed=None)
    assert PYTEST in affected
    assert index.snapshot(PYTEST) is None

    index.settle("w", frozenset({A}), executed=False)
    assert index.snapshot(PYTEST) is not None


def test_a_repeated_terminal_state_does_not_count_twice() -> None:
    index = _chain()
    first = _write(index, "w", frozenset({A}))
    after_first = index.snapshot(PYTEST)
    assert after_first is not None

    second = index.settle("w", frozenset({A}), executed=True)

    assert first
    assert second == frozenset()
    assert index.snapshot(PYTEST) == after_first


def test_a_late_written_result_supplements_a_no_write_once() -> None:
    index = _chain()
    before = index.snapshot(PYTEST)
    assert before is not None

    index.reserve("w", frozenset({A}))
    assert index.settle("w", frozenset({A}), executed=False) == frozenset()
    assert index.current(PYTEST, before)

    affected = index.settle("w", frozenset({A}), executed=True)
    assert PYTEST in affected
    assert not index.current(PYTEST, before)

    after_late = index.snapshot(PYTEST)
    assert index.settle("w", frozenset({A}), executed=True) == frozenset()
    assert index.snapshot(PYTEST) == after_late


def test_an_unknown_scope_write_bumps_the_fence_and_expires_candidates() -> None:
    index = _chain()
    stamp = index.snapshot(PYTEST)
    assert stamp is not None

    index.reserve("w", None)
    affected = index.settle("w", None, executed=True)

    assert PYTEST in affected
    assert not index.current(PYTEST, stamp)


# ---------------------------------------------------------------------------
# ProofIndex: abstention boundaries
# ---------------------------------------------------------------------------


def test_an_incomplete_dependency_list_has_no_snapshot() -> None:
    index = ProofIndex(_scope())
    index.link(A, frozenset(), complete=True)
    index.link("t", frozenset({A}), complete=False)
    assert index.snapshot("t") is None
    assert not index.current("t", Stamp(_scope(), 0, 0, ()))


def test_a_missing_upstream_link_has_no_ordering() -> None:
    index = ProofIndex(_scope())
    index.link("t", frozenset({"unlinked"}), complete=True)
    assert index.snapshot("t") is None


def test_a_dependency_cycle_has_no_snapshot() -> None:
    index = ProofIndex(_scope())
    index.link("a", frozenset({"b"}), complete=True)
    index.link("b", frozenset({"a"}), complete=True)
    assert index.snapshot("a") is None


def test_a_restart_gap_abstains_until_the_index_is_rebuilt() -> None:
    index = _chain()
    assert index.snapshot(PYTEST) is not None
    index.note_restart_gap()
    assert index.snapshot(PYTEST) is None


def test_compact_invalidates_every_old_stamp() -> None:
    index = _chain()
    stamp = index.snapshot(PYTEST)
    assert stamp is not None

    index.compact()

    assert not index.current(PYTEST, stamp)
    fresh = index.snapshot(PYTEST)
    assert fresh is not None
    assert fresh.epoch > stamp.epoch
    assert fresh != stamp


def test_a_snapshot_over_budget_abstains() -> None:
    index = _chain(budget=2)
    assert index.snapshot(PYTEST) is None


def test_a_snapshot_within_budget_is_produced() -> None:
    index = _chain(budget=16)
    assert index.snapshot(PYTEST) is not None


def test_current_rejects_a_stamp_from_another_scope() -> None:
    index = _chain()
    stamp = index.snapshot(PYTEST)
    assert stamp is not None
    foreign = ProofIndex(_scope(host="host-2", run="run-2", session="session-2"))
    assert foreign.current(PYTEST, stamp) is False


# ---------------------------------------------------------------------------
# Loop integration: bound targets and workspace mutations
# ---------------------------------------------------------------------------


def test_a_dependency_mutation_restarts_a_shell_chain() -> None:
    index = _chain()
    loop = LightweightBalanceLoop(proof_index=index)
    assert _pre(loop, "a1").decision is BalanceDecisionKind.BLOCK_FIRST
    _confirm(loop, "a1", "d1")
    assert loop.bind_target(SESSION, TURN, "a1", PYTEST)

    loop.record_workspace_mutation(
        SESSION, ["a.py"], cwd=CWD, path_platform="posix"
    )

    after = _pre(loop, "a2")
    assert after.decision is BalanceDecisionKind.BLOCK_FIRST
    assert after.persistence_count == 1


def test_an_unrelated_dependency_mutation_keeps_a_shell_chain() -> None:
    index = _chain()
    index.link(B, frozenset(), complete=True)
    index.link(OTHER, frozenset({B}), complete=True)
    loop = LightweightBalanceLoop(proof_index=index)

    assert _pre(loop, "a1").decision is BalanceDecisionKind.BLOCK_FIRST
    _confirm(loop, "a1", "d1")
    assert loop.bind_target(SESSION, TURN, "a1", PYTEST)
    assert _pre(loop, "b1", command="make").decision is BalanceDecisionKind.BLOCK_FIRST
    _confirm(loop, "b1", "d2")
    assert loop.bind_target(SESSION, TURN, "b1", OTHER)

    loop.record_workspace_mutation(
        SESSION, ["b.py"], cwd=CWD, path_platform="posix"
    )

    assert _pre(loop, "a2").decision is (
        BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    )
    assert _pre(loop, "b2", command="make").decision is (
        BalanceDecisionKind.BLOCK_FIRST
    )


def test_bind_target_rejects_unknown_attempts_and_empty_targets() -> None:
    loop = LightweightBalanceLoop()
    assert not loop.bind_target(SESSION, TURN, "missing", PYTEST)
    assert _pre(loop, "a1").decision is BalanceDecisionKind.BLOCK_FIRST
    assert not loop.bind_target(SESSION, TURN, "a1", "")
    assert loop.bind_target(SESSION, TURN, "a1", PYTEST)


def test_invalidate_targets_none_resets_every_chain_in_the_scope() -> None:
    loop = LightweightBalanceLoop()
    assert _pre(loop, "a1").decision is BalanceDecisionKind.BLOCK_FIRST
    _confirm(loop, "a1", "d1")
    assert _read(loop, "r1", A).decision is BalanceDecisionKind.BLOCK_FIRST
    _confirm(loop, "r1", "d2")

    loop.invalidate_targets(SESSION, None)

    assert _pre(loop, "a2").decision is BalanceDecisionKind.BLOCK_FIRST
    assert _read(loop, "r2", A).decision is BalanceDecisionKind.BLOCK_FIRST


def test_invalidate_targets_resets_only_the_bound_chains() -> None:
    index = _chain()
    loop = LightweightBalanceLoop(proof_index=index)
    assert _pre(loop, "a1").decision is BalanceDecisionKind.BLOCK_FIRST
    _confirm(loop, "a1", "d1")
    assert loop.bind_target(SESSION, TURN, "a1", PYTEST)
    assert _read(loop, "r1", A).decision is BalanceDecisionKind.BLOCK_FIRST
    _confirm(loop, "r1", "d2")

    loop.invalidate_targets(SESSION, frozenset({PYTEST}))

    assert _pre(loop, "a2").decision is BalanceDecisionKind.BLOCK_FIRST
    assert _read(loop, "r2", A).decision is (
        BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    )


# ---------------------------------------------------------------------------
# Loop integration: matching success
# ---------------------------------------------------------------------------


def test_record_matching_success_resets_only_the_current_generation() -> None:
    loop = LightweightBalanceLoop()
    read = {"file_path": A}
    identity = generic_tool_identity(
        "Read", read, cwd=CWD, path_platform="posix"
    )
    assert identity is not None
    assert _read(loop, "r1", A).decision is BalanceDecisionKind.BLOCK_FIRST
    _confirm(loop, "r1", "d1")

    assert loop.record_matching_success(
        SESSION, TURN, identity, generation=0
    )
    # The chain moved to generation 1; the old generation is audit-only.
    assert not loop.record_matching_success(
        SESSION, TURN, identity, generation=0
    )

    assert _read(loop, "r2", A).decision is BalanceDecisionKind.BLOCK_FIRST
    _confirm(loop, "r2", "d2")
    # A replayed success must not clear the newer chain.
    assert not loop.record_matching_success(
        SESSION, TURN, identity, generation=0
    )
    assert _read(loop, "r3", A).decision is (
        BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    )


def test_record_matching_success_rejects_a_different_identity() -> None:
    loop = LightweightBalanceLoop()
    assert _read(loop, "r1", A).decision is BalanceDecisionKind.BLOCK_FIRST
    _confirm(loop, "r1", "d1")
    other = generic_tool_identity(
        "Read", {"file_path": B}, cwd=CWD, path_platform="posix"
    )
    assert other is not None
    assert not loop.record_matching_success(
        SESSION, TURN, other, generation=0
    )


# ---------------------------------------------------------------------------
# C25: substitute references, reachability and version become R1 evidence
# ---------------------------------------------------------------------------

_GOOD_FLAGS: dict[str, bool | None] = {
    "authorized": True,
    "recoverable": True,
    "effects_safe": True,
    "unchanged": True,
    "no_new_diagnostics": True,
    "explicit_repeat": False,
    "fresh_required": False,
    "uncertain_commit": False,
    "requires_new_effect": False,
    "deterministic_failure": False,
    "direct_feedback": False,
    "transient_fault": False,
    "diagnostics_equivalent": False,
    "visible": True,
    "transport": True,
}

_FAILURE_FLAGS: dict[str, bool | None] = {
    **_GOOD_FLAGS,
    "deterministic_failure": True,
    "direct_feedback": True,
    "transient_fault": False,
    "diagnostics_equivalent": True,
}


def _tool_call(
    *,
    tool_name: str = "Read",
    arguments: dict[str, object] | None = None,
    trace_id: str = SESSION,
    call_id: str = "prior-call",
    complete: bool | None = True,
    argument_status: str = "valid",
) -> PendingCall:
    payload: dict[str, object] = (
        {"file_path": A, "offset": 1, "limit": 90}
        if arguments is None
        else dict(arguments)
    )
    return PendingCall(
        trace_id=trace_id,
        call_id=call_id,
        original_call_id=None,
        message_index=0,
        call_index=0,
        tool_name_raw=tool_name,
        arguments_raw=json.dumps(payload, ensure_ascii=False, sort_keys=True),
        arguments=payload,
        argument_status=argument_status,  # type: ignore[arg-type]
        source_ref={},
        request_complete=complete,
    )


def _result_facts(call: PendingCall, **overrides: object) -> dict[str, object]:
    digest = canonical_request_digest(call)
    facts: dict[str, object] = {
        "target": A,
        "selector": "read",
        "operation": "file_read",
        "digest": digest or "digest",
        "ref": "ref-1",
        "status": "success",
        "actor": "actor-1",
        "epoch": 0,
        "expires_at": 1000.0,
        "ranges": [[1, 90]],
        "complete": True,
        "truncated": False,
        "inputs": [],
        "input_coverage": True,
        "source_id": "src-1",
    }
    facts.update(overrides)
    return facts


def _prep_facts(**overrides: object) -> dict[str, object]:
    facts: dict[str, object] = {
        "target": A,
        "selector": "read",
        "operation": "file_read",
        "producer": "res-1",
        "required": [[1, 90]],
        "source_id": "src-1",
        "flags": dict(_GOOD_FLAGS),
    }
    facts.update(overrides)
    return facts


def _index_with_result(
    *,
    call: PendingCall | None = None,
    **result_overrides: object,
) -> tuple[ProofIndex, PendingCall]:
    index = ProofIndex(_scope())
    call = _tool_call() if call is None else call
    assert index.record_result(
        "res-1", _result_facts(call, **result_overrides)
    ) is True
    return index, call


def _proof(
    index: ProofIndex,
    call: PendingCall | None = None,
    **prep_overrides: object,
) -> PreProof:
    call = _tool_call() if call is None else call
    proof = index.prepare("att-2", call, _prep_facts(**prep_overrides))
    assert proof is not None
    return proof


def _contract(**overrides: object) -> CandidateContract:
    contract = CandidateContract(
        candidate_id="candidate-1",
        target_id=A,
        redundancy_type="repeat_read",
        detection_evidence={
            "target": A,
            "prior_tool_use_id": "ref-1",
            "source_id": "src-1",
        },
        replacement_ref="ref-1",
        treatment_set=frozenset({A}),
        evidence_level="structural",
    )
    return replace(contract, **overrides)


def _pytest_setup() -> tuple[ProofIndex, PendingCall]:
    call = _tool_call(tool_name="Bash", arguments={"command": "pytest -q"})
    index = ProofIndex(_scope())
    assert index.record_result(
        "res-1",
        _result_facts(
            call,
            target=CWD,
            selector="pytest",
            operation="shell",
            inputs=[],
        ),
    ) is True
    return index, call


def test_prepare_builds_an_immutable_proof_from_a_trusted_result() -> None:
    index, call = _index_with_result()
    flags = dict(_GOOD_FLAGS)

    proof = index.prepare("att-2", call, _prep_facts(flags=flags))

    assert proof is not None
    assert proof.attempt_id == "att-2"
    assert proof.target == A
    assert proof.selector == "read"
    assert proof.operation == "file_read"
    assert proof.producer == "res-1"
    assert proof.required == ((1, 90),)
    assert proof.source_id == "src-1"
    assert proof.request_digest == canonical_request_digest(call)
    assert proof.stamp == index.snapshot(A)

    flags["authorized"] = False
    assert proof.flags["authorized"] is True
    with pytest.raises(TypeError):
        proof.flags["authorized"] = False  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        proof.target = B  # type: ignore[misc]


def test_prepare_rejects_a_changed_request_semantics_and_incomplete_requests() -> None:
    index, prior = _pytest_setup()
    assert index.prepare(
        "att-2",
        prior,
        _prep_facts(target=CWD, selector="pytest", operation="shell"),
    ) is not None

    verbose = _tool_call(
        tool_name="Bash", arguments={"command": "pytest -q -vv"}, call_id="new"
    )
    assert index.prepare(
        "att-3",
        verbose,
        _prep_facts(target=CWD, selector="pytest", operation="shell"),
    ) is None

    incomplete = _tool_call(
        tool_name="Bash",
        arguments={"command": "pytest -q"},
        call_id="new-2",
        complete=False,
    )
    assert index.prepare(
        "att-4",
        incomplete,
        _prep_facts(target=CWD, selector="pytest", operation="shell"),
    ) is None

    missing_args = _tool_call(
        tool_name="Bash",
        arguments={"command": "pytest -q"},
        call_id="new-3",
        argument_status="missing",
    )
    assert index.prepare(
        "att-5",
        missing_args,
        _prep_facts(target=CWD, selector="pytest", operation="shell"),
    ) is None


@pytest.mark.parametrize(
    "required",
    [
        [[9, 0]],
        [[-1, 4]],
        [[0, "9"]],
        [[0]],
        "not-ranges",
    ],
)
def test_prepare_rejects_invalid_required_ranges(required: object) -> None:
    index, call = _index_with_result()
    assert index.prepare("att-2", call, _prep_facts(required=required)) is None


def test_prepare_rejects_missing_source_and_unknown_flags() -> None:
    index, call = _index_with_result()
    facts = _prep_facts()
    facts.pop("source_id")
    assert index.prepare("att-2", call, facts) is None
    assert index.prepare("att-2", call, _prep_facts(source_id="")) is None
    assert index.prepare(
        "att-2",
        call,
        _prep_facts(flags={**_GOOD_FLAGS, "unknown": True}),
    ) is None
    assert index.prepare(
        "att-2",
        call,
        _prep_facts(flags={**_GOOD_FLAGS, "authorized": 1}),
    ) is None


def test_prepare_rejects_another_actor_compaction_and_a_foreign_session() -> None:
    index, call = _index_with_result(actor="actor-2")
    assert index.prepare("att-2", call, _prep_facts()) is None

    index, call = _index_with_result()
    assert index.prepare("att-2", call, _prep_facts()) is not None
    index.compact()
    assert index.prepare("att-3", call, _prep_facts()) is None

    index, _call = _index_with_result()
    foreign = _tool_call(trace_id="session-2")
    assert index.prepare("att-2", foreign, _prep_facts()) is None


def test_prepare_never_replaces_a_stale_stamp_with_a_fresh_snapshot() -> None:
    index, call = _index_with_result()
    before = index.snapshot(A)
    assert before is not None

    index.record_write(frozenset({A}))

    assert index.snapshot(A) != before
    assert index.prepare("att-2", call, _prep_facts()) is None


def test_common_gate_allows_only_an_explicit_non_final_deliverable() -> None:
    index, call = _index_with_result()
    proof = _proof(index, call)

    assert index.common_gate(
        proof, is_final_deliverable=False
    ).passed is True
    for value in (None, True):
        result = index.common_gate(proof, is_final_deliverable=value)
        assert result.passed is False


@pytest.mark.parametrize(
    "name",
    [
        "authorized",
        "recoverable",
        "effects_safe",
        "unchanged",
        "no_new_diagnostics",
    ],
)
def test_common_gate_withdraws_on_a_false_required_flag(name: str) -> None:
    index, call = _index_with_result()
    proof = _proof(index, call, flags={**_GOOD_FLAGS, name: False})
    result = index.common_gate(proof, is_final_deliverable=False)
    assert result.passed is False
    assert result.reason == f"pass:{name}"


@pytest.mark.parametrize(
    "name",
    [
        "authorized",
        "recoverable",
        "effects_safe",
        "unchanged",
        "no_new_diagnostics",
    ],
)
def test_common_gate_fails_closed_when_a_required_flag_is_missing(name: str) -> None:
    index, call = _index_with_result()
    missing = dict(_GOOD_FLAGS)
    missing.pop(name)
    for flags in (missing, {**_GOOD_FLAGS, name: None}):
        proof = _proof(index, call, flags=flags)
        result = index.common_gate(proof, is_final_deliverable=False)
        assert result.passed is False
        assert result.reason == f"flag_missing:{name}"


@pytest.mark.parametrize(
    "name",
    [
        "explicit_repeat",
        "fresh_required",
        "uncertain_commit",
        "requires_new_effect",
    ],
)
def test_common_gate_withdraws_on_a_true_forbidden_flag(name: str) -> None:
    index, call = _index_with_result()
    proof = _proof(index, call, flags={**_GOOD_FLAGS, name: True})
    result = index.common_gate(proof, is_final_deliverable=False)
    assert result.passed is False
    assert result.reason == f"pass:{name}"


@pytest.mark.parametrize(
    "name",
    [
        "explicit_repeat",
        "fresh_required",
        "uncertain_commit",
        "requires_new_effect",
    ],
)
def test_common_gate_fails_closed_when_a_forbidden_flag_is_missing(
    name: str,
) -> None:
    index, call = _index_with_result()
    missing = dict(_GOOD_FLAGS)
    missing.pop(name)
    for flags in (missing, {**_GOOD_FLAGS, name: None}):
        proof = _proof(index, call, flags=flags)
        result = index.common_gate(proof, is_final_deliverable=False)
        assert result.passed is False
        assert result.reason == f"flag_missing:{name}"


def test_common_gate_rejects_a_changed_target_operation_selector_or_source() -> None:
    index, call = _index_with_result()
    proof = _proof(index, call)
    cases = [
        ({"target": B}, "target_mismatch"),
        ({"operation": "file_write"}, "operation_mismatch"),
        ({"selector": "search"}, "selector_mismatch"),
        ({"source_id": "src-2"}, "source_mismatch"),
        ({"request_digest": "0" * 64}, "pass:request_changed"),
    ]
    for overrides, reason in cases:
        result = index.common_gate(
            replace(proof, **overrides), is_final_deliverable=False
        )
        assert result.passed is False
        assert result.reason == reason


def test_common_gate_rejects_a_different_version_vector_or_scope() -> None:
    index, call = _index_with_result()
    proof = _proof(index, call)

    bumped = Stamp(
        scope=proof.stamp.scope,
        epoch=proof.stamp.epoch,
        fence=proof.stamp.fence,
        versions=tuple(
            (name, version + 1) for name, version in proof.stamp.versions
        ),
    )
    result = index.common_gate(
        replace(proof, stamp=bumped), is_final_deliverable=False
    )
    assert result.passed is False
    assert result.reason == "stamp_mismatch"

    foreign = replace(
        proof.stamp, scope=_scope(host="host-2", run="run-2")
    )
    result = index.common_gate(
        replace(proof, stamp=foreign), is_final_deliverable=False
    )
    assert result.passed is False
    assert result.reason == "stamp_mismatch"


def test_common_gate_rejects_a_competing_unsettled_write() -> None:
    index, call = _index_with_result()
    proof = _proof(index, call)

    index.reserve("other", frozenset({A}))

    result = index.common_gate(proof, is_final_deliverable=False)
    assert result.passed is False
    assert result.reason == "stale_proof"


def test_common_gate_requires_the_required_ranges_to_be_covered() -> None:
    call = _tool_call(tool_name="Read", arguments={"file_path": A})
    index, call = _index_with_result(call=call, ranges=[[1, 40]])
    covered = _proof(index, call, required=[[1, 40]])
    assert index.common_gate(
        covered, is_final_deliverable=False
    ).passed is True

    gapped = _proof(index, call, required=[[30, 70]])
    result = index.common_gate(gapped, is_final_deliverable=False)
    assert result.passed is False
    assert result.reason == "range_not_covered"


def test_common_gate_retry_requires_deterministic_failure_evidence() -> None:
    index, call = _index_with_result(status="deterministic_failure")
    proof = _proof(index, call, flags=dict(_FAILURE_FLAGS))
    assert index.common_gate(
        proof, is_final_deliverable=False
    ).passed is True

    for name in (
        "deterministic_failure",
        "direct_feedback",
        "diagnostics_equivalent",
    ):
        proof = _proof(index, call, flags={**_FAILURE_FLAGS, name: False})
        result = index.common_gate(proof, is_final_deliverable=False)
        assert result.passed is False
        assert result.reason == f"pass:{name}"

    proof = _proof(index, call, flags={**_FAILURE_FLAGS, "transient_fault": True})
    result = index.common_gate(proof, is_final_deliverable=False)
    assert result.passed is False
    assert result.reason == "pass:transient_fault"


def test_common_gate_treats_a_transient_failure_as_a_reason_to_rerun() -> None:
    index, call = _index_with_result()
    proof = _proof(index, call, flags={**_GOOD_FLAGS, "transient_fault": True})
    result = index.common_gate(proof, is_final_deliverable=False)
    assert result.passed is False
    assert result.reason == "pass:transient_fault"


def test_common_gate_does_not_decide_by_the_write_label_alone() -> None:
    index, call = _index_with_result(
        selector="write",
        operation="file_write",
    )
    proof = _proof(index, call, selector="write", operation="file_write")

    result = index.common_gate(proof, is_final_deliverable=False)

    assert result.passed is True


def test_r1_gate_authorizes_a_current_structural_single_target_ref() -> None:
    index, call = _index_with_result()
    proof = _proof(index, call)
    contract = _contract()

    pure = evaluate_safety_rules(
        contract,
        SafetyState(stage="pre_execution", replacement_deliverable=True),
    )
    assert pure.allowed is True
    assert pure.rule_id == "R1"

    result = index.r1_gate(proof, contract, now=999.0)

    assert result.passed is True
    assert result.reason == "r1_allowed"
    assert result.replacement_deliverable is True
    assert result.ref == "ref-1"
    assert result.decision is not None
    assert result.decision.rule_id == "R1"
    assert result.decision.r1_gate == "true"


@pytest.mark.parametrize(
    "contract",
    [
        _contract(evidence_level="semantic"),
        _contract(treatment_set=frozenset({A, B})),
    ],
)
def test_r1_gate_rejects_shapes_the_pure_rules_still_accept(
    contract: CandidateContract,
) -> None:
    index, call = _index_with_result()
    proof = _proof(index, call)

    pure = evaluate_safety_rules(
        contract,
        SafetyState(stage="pre_execution", replacement_deliverable=True),
    )
    assert pure.allowed is True
    assert pure.rule_id == "R1"

    result = index.r1_gate(proof, contract, now=999.0)

    assert result.passed is False
    assert result.reason == "shape_missing"
    assert result.decision is None


def test_r1_gate_lists_a_missing_ref_as_shape_missing_without_a_decision() -> None:
    index, call = _index_with_result()
    proof = _proof(index, call)

    result = index.r1_gate(
        proof, _contract(replacement_ref=None), now=999.0
    )

    assert result == GateResult(
        passed=False,
        reason="shape_missing",
        replacement_deliverable=None,
        ref=None,
        decision=None,
    )


@pytest.mark.parametrize(
    "evidence",
    [
        {"target": B, "prior_tool_use_id": "ref-1", "source_id": "src-1"},
        {"target": A, "prior_tool_use_id": "other", "source_id": "src-1"},
        {"target": A, "prior_tool_use_id": "ref-1", "source_id": "other"},
    ],
)
def test_r1_gate_requires_detection_target_and_source_to_match_the_hit(
    evidence: dict[str, object],
) -> None:
    index, call = _index_with_result()
    proof = _proof(index, call)

    result = index.r1_gate(
        proof, _contract(detection_evidence=evidence), now=999.0
    )

    assert result.passed is False
    assert result.reason == "shape_missing"
    assert result.decision is None


def test_r1_gate_does_not_stitch_ranges_across_producers() -> None:
    index = ProofIndex(_scope())
    call = _tool_call(tool_name="Read", arguments={"file_path": A})
    assert index.record_result("res-1", _result_facts(call, ranges=[[1, 40]])) is True
    assert index.record_result("res-2", _result_facts(call, ranges=[[61, 90]])) is True

    proof = _proof(index, call, required=[[30, 70]])
    gapped = index.r1_gate(proof, _contract(), now=999.0)

    assert gapped.passed is False
    assert gapped.replacement_deliverable is False
    assert gapped.decision is not None
    assert gapped.decision.allowed is False

    assert index.record_result("res-3", _result_facts(call, ranges=[[41, 90]])) is True
    still_gapped = index.r1_gate(proof, _contract(), now=999.0)

    assert still_gapped.passed is False
    assert still_gapped.reason == "range_not_covered"
    assert still_gapped.replacement_deliverable is False


def test_r1_gate_sorts_unsorted_single_producer_ranges() -> None:
    index = ProofIndex(_scope())
    call = _tool_call(tool_name="Read", arguments={"file_path": A})
    assert index.record_result(
        "res-1", _result_facts(call, ranges=[[41, 90], [1, 40]])
    ) is True

    proof = _proof(index, call, required=[[30, 70]])

    assert index.r1_gate(proof, _contract(), now=999.0).passed is True


def test_r1_gate_expiry_is_strictly_before_the_boundary() -> None:
    index, call = _index_with_result()
    proof = _proof(index, call)

    before = index.r1_gate(proof, _contract(), now=999.999)
    at_boundary = index.r1_gate(proof, _contract(), now=1000.0)

    assert before.passed is True
    assert at_boundary.passed is False
    assert at_boundary.replacement_deliverable is False
    assert at_boundary.decision is not None
    assert at_boundary.decision.allowed is False


@pytest.mark.parametrize(
    "name,value,mapped",
    [
        ("visible", False, False),
        ("transport", False, False),
        ("visible", None, None),
        ("transport", None, None),
    ],
)
def test_r1_gate_requires_visible_and_transport_flags(
    name: str, value: bool | None, mapped: bool | None
) -> None:
    index, call = _index_with_result()
    proof = _proof(index, call, flags={**_GOOD_FLAGS, name: value})

    result = index.r1_gate(proof, _contract(), now=999.0)

    assert result.passed is False
    assert result.replacement_deliverable is mapped
    assert result.decision is not None
    assert result.decision.allowed is False


def test_r1_gate_rejects_a_ref_from_another_actor_by_value_false() -> None:
    index, call = _index_with_result(actor="actor-2")
    record = index._results["res-1"]
    proof = PreProof(
        attempt_id="att-2",
        target=A,
        selector="read",
        operation="file_read",
        producer="res-1",
        stamp=record.stamp,  # type: ignore[arg-type]
        request_digest=record.digest,
        required=((1, 90),),
        source_id="src-1",
        flags=MappingProxyType(dict(_GOOD_FLAGS)),
    )

    result = index.r1_gate(proof, _contract(), now=999.0)

    assert result.passed is False
    assert result.replacement_deliverable is False
    assert result.decision is not None
    assert result.decision.allowed is False


def test_two_identical_facts_repeat_no_decision_work_or_state() -> None:
    index, call = _index_with_result()
    proof = _proof(index, call)
    contract = _contract()
    before = index.snapshot(A)

    first = index.r1_gate(proof, contract, now=999.0)
    second = index.r1_gate(proof, contract, now=999.0)

    assert first == second
    assert index.snapshot(A) == before
    assert list(index._results) == ["res-1"]


# ---------------------------------------------------------------------------
# B5: single-producer full-coverage proof chain for A.1/B.1/C.1/C.2
# ---------------------------------------------------------------------------


def _assert_chain_allows(
    index: ProofIndex,
    call: PendingCall,
    proof: PreProof,
    *,
    facts: dict[str, object],
) -> None:
    common = index.common_gate(proof, is_final_deliverable=False)
    assert common.passed is True
    assert common.reason == "common_allowed"
    r1 = index.r1_gate(proof, _contract(), now=999.0)
    assert r1.passed is True
    assert r1.reason == "r1_allowed"
    evaluated = index.evaluate_single_producer_proof(
        "att-eval",
        call,
        facts,
        _contract(),
        now=999.0,
        is_final_deliverable=False,
    )
    assert evaluated.passed is True
    assert evaluated.reason == "r1_allowed"


def test_b5_single_producer_full_coverage_passes_for_a1_b1_c1_c2() -> None:
    # A.1: full-file read and an explicitly ranged read 101-150.
    full_call = _tool_call(
        tool_name="Read", arguments={"file_path": A}, call_id="a1-full"
    )
    index, _ = _index_with_result(call=full_call, ranges=[[1, 90]])
    proof = _proof(index, full_call, required=[[1, 90]])
    _assert_chain_allows(
        index,
        full_call,
        proof,
        facts=_prep_facts(required=[[1, 90]]),
    )

    ranged_call = _tool_call(
        tool_name="Read",
        arguments={"file_path": A, "offset": 101, "limit": 50},
        call_id="a1-range",
    )
    index, _ = _index_with_result(call=ranged_call, ranges=[[101, 150]])
    proof = _proof(index, ranged_call, required=[[101, 150]])
    _assert_chain_allows(
        index,
        ranged_call,
        proof,
        facts=_prep_facts(required=[[101, 150]]),
    )

    search_call = _tool_call(
        tool_name="Grep",
        arguments={"pattern": "needle", "path": A},
        call_id="a1-search",
    )
    index, _ = _index_with_result(
        call=search_call,
        selector="search",
        operation="search",
        ranges=[[1, 10]],
    )
    proof = _proof(
        index,
        search_call,
        selector="search",
        operation="search",
        required=[[1, 10]],
    )
    _assert_chain_allows(
        index,
        search_call,
        proof,
        facts=_prep_facts(
            selector="search",
            operation="search",
            required=[[1, 10]],
        ),
    )

    # B.1: identical unchanged write substitute.
    write_call = _tool_call(
        tool_name="Write",
        arguments={"file_path": A, "content": "unchanged"},
        call_id="b1-write",
    )
    index, _ = _index_with_result(
        call=write_call,
        selector="write",
        operation="file_edit",
        ranges=[[1, 5]],
    )
    proof = _proof(
        index,
        write_call,
        selector="write",
        operation="file_edit",
        required=[[1, 5]],
        flags={**_GOOD_FLAGS, "unchanged": True},
    )
    _assert_chain_allows(
        index,
        write_call,
        proof,
        facts=_prep_facts(
            selector="write",
            operation="file_edit",
            required=[[1, 5]],
            flags={**_GOOD_FLAGS, "unchanged": True},
        ),
    )

    # C.1: deterministic failure retry with all failure evidence flags.
    failure_call = _tool_call(call_id="c1-failure")
    index, _ = _index_with_result(
        call=failure_call, status="deterministic_failure"
    )
    proof = _proof(index, failure_call, flags=dict(_FAILURE_FLAGS))
    _assert_chain_allows(
        index,
        failure_call,
        proof,
        facts=_prep_facts(flags=dict(_FAILURE_FLAGS)),
    )

    # C.2: proven infeasible premise with a deterministic failure producer.
    infeasible_call = _tool_call(
        tool_name="Edit",
        arguments={"file_path": A, "old_string": "x", "new_string": "y"},
        call_id="c2-infeasible",
    )
    index = ProofIndex(_scope())
    assert index.record_result(
        "res-1",
        _result_facts(
            infeasible_call,
            target=A,
            selector="edit",
            operation="file_edit",
            status="deterministic_failure",
            complete=True,
            truncated=False,
            input_coverage=True,
            source_id="src-1",
        ),
    ) is True
    proof = _proof(
        index,
        infeasible_call,
        selector="edit",
        operation="file_edit",
        flags=dict(_FAILURE_FLAGS),
    )
    _assert_chain_allows(
        index,
        infeasible_call,
        proof,
        facts=_prep_facts(
            selector="edit",
            operation="file_edit",
            flags=dict(_FAILURE_FLAGS),
        ),
    )


def test_b5_rejects_cross_producer_range_stitching() -> None:
    index = ProofIndex(_scope())
    call = _tool_call(tool_name="Read", arguments={"file_path": A})
    assert index.record_result(
        "p1", _result_facts(call, ranges=[[1, 50]])
    ) is True
    assert index.record_result(
        "p2", _result_facts(call, ranges=[[51, 100]])
    ) is True

    proof = _proof(index, call, producer="p1", required=[[1, 100]])

    common = index.common_gate(proof, is_final_deliverable=False)
    assert common.passed is False
    assert common.reason == "range_not_covered"

    r1 = index.r1_gate(proof, _contract(), now=999.0)
    assert r1.passed is False
    assert r1.reason == "range_not_covered"
    assert r1.replacement_deliverable is False


def test_b5_fail_closed_on_unknown_flag_competing_write_or_synthetic_read_res_ref() -> None:
    index, call = _index_with_result()
    for name in _GOOD_FLAGS:
        flags = {**_GOOD_FLAGS, name: None}
        proof = _proof(index, call, flags=flags)
        common = index.common_gate(proof, is_final_deliverable=False)
        r1 = index.r1_gate(proof, _contract(), now=999.0)
        evaluated = index.evaluate_single_producer_proof(
            f"att-missing-{name}",
            call,
            _prep_facts(flags=flags),
            _contract(),
            now=999.0,
            is_final_deliverable=False,
        )
        assert r1.passed is False
        assert evaluated.passed is False
        if name in {"visible", "transport"}:
            assert common.passed is True
            assert r1.reason == "replacement_unknown"
            assert evaluated.reason == "replacement_unknown"
        else:
            assert common.passed is False
            assert common.reason == f"flag_missing:{name}"
            assert r1.reason == f"flag_missing:{name}"
            assert evaluated.reason == f"flag_missing:{name}"

    failure_index, failure_call = _index_with_result(
        status="deterministic_failure"
    )
    for name in (
        "deterministic_failure",
        "direct_feedback",
        "diagnostics_equivalent",
        "transient_fault",
    ):
        flags = {**_FAILURE_FLAGS, name: None}
        proof = _proof(failure_index, failure_call, flags=flags)
        common = failure_index.common_gate(proof, is_final_deliverable=False)
        r1 = failure_index.r1_gate(proof, _contract(), now=999.0)
        assert common.passed is False
        assert common.reason == f"flag_missing:{name}"
        assert r1.passed is False
        assert r1.reason == f"flag_missing:{name}"

    for paths in (frozenset({A}), frozenset({CWD}), None):
        pending_index, pending_call = _index_with_result()
        proof = _proof(pending_index, pending_call)
        pending_index.reserve("other-actor-attempt", paths)
        assert pending_index.prepare(
            "att-3", pending_call, _prep_facts()
        ) is None
        result = pending_index.common_gate(proof, is_final_deliverable=False)
        assert result.passed is False
        assert result.reason == "stale_proof"

    uncertain_index, uncertain_call = _index_with_result()
    proof = _proof(uncertain_index, uncertain_call)
    uncertain_index.reserve("other-actor-attempt", frozenset({A}))
    uncertain_index.settle(
        "other-actor-attempt", frozenset({A}), executed=None
    )
    assert uncertain_index.prepare(
        "att-3", uncertain_call, _prep_facts()
    ) is None
    uncertain = uncertain_index.common_gate(
        proof, is_final_deliverable=False
    )
    assert uncertain.passed is False
    assert uncertain.reason == "stale_proof"

    epoch_index, epoch_call = _index_with_result()
    epoch_proof = _proof(epoch_index, epoch_call)
    epoch_index.compact()
    assert epoch_index.prepare("att-3", epoch_call, _prep_facts()) is None
    assert epoch_index.common_gate(
        epoch_proof, is_final_deliverable=False
    ).passed is False
    assert epoch_index.r1_gate(
        epoch_proof, _contract(), now=999.0
    ).passed is False

    revision_index, revision_call = _index_with_result()
    revision_proof = _proof(revision_index, revision_call)
    revision_index.record_write(frozenset({A}))
    assert revision_index.prepare(
        "att-3", revision_call, _prep_facts()
    ) is None
    assert revision_index.common_gate(
        revision_proof, is_final_deliverable=False
    ).passed is False
    assert revision_index.r1_gate(
        revision_proof, _contract(), now=999.0
    ).passed is False

    fence_index, fence_call = _index_with_result()
    fence_proof = _proof(fence_index, fence_call)
    fence_index.link(B, frozenset(), complete=False)
    assert fence_index.prepare("att-3", fence_call, _prep_facts()) is None
    assert fence_index.common_gate(
        fence_proof, is_final_deliverable=False
    ).passed is False
    assert fence_index.r1_gate(
        fence_proof, _contract(), now=999.0
    ).passed is False

    synthetic_index = ProofIndex(_scope())
    synthetic_call = _tool_call(call_id="synthetic")
    assert synthetic_index.record_result(
        "res-1", _result_facts(synthetic_call, ref="read_res_1")
    ) is False
    assert synthetic_index.record_result(
        "res-2", _result_facts(synthetic_call, ref="")
    ) is False
    assert synthetic_index.record_result(
        "res-3", _result_facts(synthetic_call, ref="   ")
    ) is False
    assert synthetic_index.prepare(
        "att-3", synthetic_call, _prep_facts()
    ) is None
    record = synthetic_index._results["res-1"]
    synthetic_proof = PreProof(
        attempt_id="att-3",
        target=A,
        selector="read",
        operation="file_read",
        producer="res-1",
        stamp=record.stamp,  # type: ignore[arg-type]
        request_digest=record.digest,
        required=((1, 90),),
        source_id="src-1",
        flags=MappingProxyType(dict(_GOOD_FLAGS)),
    )
    common = synthetic_index.common_gate(
        synthetic_proof, is_final_deliverable=False
    )
    assert common.passed is False
    assert common.reason == "untrusted_synthetic_ref"
    r1 = synthetic_index.r1_gate(
        synthetic_proof,
        _contract(replacement_ref="read_res_1"),
        now=999.0,
    )
    assert r1.passed is False
    assert r1.reason == "untrusted_synthetic_ref"


def test_b5_01_ranged_call_rejects_empty_or_shrunk_required_and_partial_producer_cannot_cover_full_request() -> None:
    producer_call = _tool_call(
        tool_name="Read",
        arguments={"file_path": A, "offset": 1, "limit": 10},
        call_id="prod-1-10",
    )
    index = ProofIndex(_scope())
    result_facts = _result_facts(producer_call, ranges=[[1, 10]])
    result_facts["call"] = producer_call
    assert index.record_result("res-1", result_facts) is True

    ranged_call = _tool_call(
        tool_name="Read",
        arguments={"file_path": A, "offset": 101, "limit": 50},
        call_id="req-101-150",
    )
    for required in ([], [[1, 10]]):
        facts = _prep_facts(required=required)
        assert index.prepare("att-2", ranged_call, facts) is None
        evaluated = index.evaluate_single_producer_proof(
            "att-eval",
            ranged_call,
            facts,
            _contract(),
            now=999.0,
            is_final_deliverable=False,
        )
        assert evaluated.passed is False

    matching = _prep_facts(required=[[101, 150]])
    proof = index.prepare("att-2", ranged_call, matching)
    assert proof is not None
    common = index.common_gate(proof, is_final_deliverable=False)
    assert common.passed is False
    assert common.reason == "range_not_covered"
    r1 = index.r1_gate(proof, _contract(), now=999.0)
    assert r1.passed is False
    assert r1.reason == "range_not_covered"

    full_call = _tool_call(
        tool_name="Read", arguments={"file_path": A}, call_id="req-full"
    )
    full_proof = index.prepare(
        "att-3", full_call, _prep_facts(required=[])
    )
    assert full_proof is not None
    common_full = index.common_gate(
        full_proof, is_final_deliverable=False
    )
    assert common_full.passed is False
    assert common_full.reason == "range_not_covered"
    r1_full = index.r1_gate(full_proof, _contract(), now=999.0)
    assert r1_full.passed is False
    assert r1_full.reason == "range_not_covered"


def test_b5_03_gates_reject_unknown_flag_keys_and_reversed_ranges_bypassing_prepare() -> None:
    index, call = _index_with_result()
    proof = _proof(index, call)

    bad_flags = [
        {**_GOOD_FLAGS, "competing_write": True},
        {**_GOOD_FLAGS, "visible": "true"},
        {**_GOOD_FLAGS, "authorized": 1},
    ]
    for flags in bad_flags:
        bad = replace(proof, flags=dict(flags))  # type: ignore[arg-type]
        common = index.common_gate(bad, is_final_deliverable=False)
        assert common.passed is False
        assert common.reason == "shape_missing"
        r1 = index.r1_gate(bad, _contract(), now=999.0)
        assert r1.passed is False
        assert r1.reason == "shape_missing"

    for required in (((9, 0),), ((-1, 5),), (("a", "b"),)):
        bad = replace(proof, required=required)  # type: ignore[arg-type]
        common = index.common_gate(bad, is_final_deliverable=False)
        assert common.passed is False
        assert common.reason == "shape_missing"
        r1 = index.r1_gate(bad, _contract(), now=999.0)
        assert r1.passed is False
        assert r1.reason == "shape_missing"
