"""Pure live adapter mapping supervised repeats into in-flight shape-gated
candidates.  The safety shape gate (safety.py) routes a single-process
candidate to R2 and a process-tree candidate to R3; this module never
selects a rule itself."""

from __future__ import annotations

from dataclasses import dataclass

from src.engine.balance.live_repeat_command import classify_command_side_effect
from src.engine.balance.safety import CandidateContract, SafetyState


@dataclass(frozen=True)
class SupervisedRepeat:
    """Detection's verdict: this running execution repeats a finished one."""

    execution_id: str
    action_identity: str
    prior_execution_id: str
    prior_state: str
    pid: int | None
    running_seconds: float | None


@dataclass(frozen=True)
class ProcessFacts:
    """Independently observed runtime facts; None anywhere means unknown."""

    session_root_pid: int | None = None
    process_closure_pids: frozenset[int] | None = None
    live_pids: frozenset[int] | None = None
    live_child_behaviors: frozenset[str] | None = None
    inflight_waiters: frozenset[str] | None = None
    forward_live_behaviors: frozenset[str] | None = None


def build_supervised_repeat_candidate(
    repeat: SupervisedRepeat,
    *,
    facts: ProcessFacts,
    registered_command: str | None,
    read_only_heads: frozenset[str] | None = None,
) -> tuple[CandidateContract, SafetyState] | None:
    """Adapt a detector-owned supervised repeat verdict into an in-flight
    candidate; the shape gate in safety.py routes it to R2 (single
    process) or R3 (process closure)."""

    if not repeat.execution_id:
        return None

    if facts.process_closure_pids is None:
        # No closure observable: the treatment set stays the single
        # execution node and F2 truthfully stays unknown.
        treatment_set = frozenset({repeat.execution_id})
    else:
        # Plan C7: "this execution repeats a finished one" points at the
        # whole execution, whose physical footprint is this process tree.
        # The treatment set therefore covers the execution's own closure:
        # the target PID maps to the execution ID (below), every other
        # closure PID joins the set under its own name.  The closure is a
        # subset of the treatment set by construction, so the shape gate
        # routes a single-process candidate to R2 and a tree candidate to
        # R3 without touching the rule table.
        treatment_set = frozenset({repeat.execution_id}) | frozenset(
            str(pid)
            for pid in facts.process_closure_pids
            if pid != repeat.pid
        )

    contract = CandidateContract(
        candidate_id=f"supervised_repeat:{repeat.execution_id}",
        target_id=repeat.execution_id,
        redundancy_type="repeat_command_in_flight",
        detection_evidence={
            "action_identity": repeat.action_identity,
            "prior_execution_id": repeat.prior_execution_id,
            "prior_state": repeat.prior_state,
            "running_seconds": repeat.running_seconds,
            "pid": repeat.pid,
        },
        replacement_ref=repeat.prior_execution_id,
        treatment_set=treatment_set,
        evidence_level="structural",
    )

    if registered_command is None:
        target_has_irreversible_write = None
    else:
        target_has_irreversible_write = classify_command_side_effect(
            registered_command,
            read_only_heads=read_only_heads,
        )

    if repeat.pid is None or facts.session_root_pid is None:
        target_process_id = None
        session_root_process_id = None
    else:
        target_process_id = str(repeat.pid)
        session_root_process_id = str(facts.session_root_pid)

    if facts.process_closure_pids is None or facts.live_pids is None:
        process_closure_members = None
        live_process_members = None
    else:
        # F2 intersects closure/live with treatment_set.  The treatment
        # namespace contains execution IDs, so map the target PID in the
        # closure to execution_id; otherwise it is falsely treated as an
        # out-of-set live process.
        process_closure_members = frozenset(
            repeat.execution_id if pid == repeat.pid else str(pid)
            for pid in facts.process_closure_pids
        )
        live_process_members = frozenset(str(pid) for pid in facts.live_pids)

    state = SafetyState(
        stage="in_flight",
        target_kind="execute",
        target_has_irreversible_write=target_has_irreversible_write,
        replacement_deliverable=None,
        target_process_id=target_process_id,
        session_root_process_id=session_root_process_id,
        process_closure_members=process_closure_members,
        live_process_members=live_process_members,
        contains_subtree_members=frozenset(),
        live_child_behaviors=facts.live_child_behaviors,
        inflight_waiters=facts.inflight_waiters,
        forward_live_behaviors=facts.forward_live_behaviors,
        is_container=False,
    )

    return contract, state
