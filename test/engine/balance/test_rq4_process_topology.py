"""R2/R3 process-fact collection must not invent an empty topology.

The collector observes F1/F2 from psutil.  F4/C1/C2/C3 are graph facts the
collector cannot read, so they stay unknown unless a trusted caller explicitly
proves that the supervised target is a single isolated behavior/execution.
Every fixture here is synthetic; no real host process is inspected.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.engine.balance import process_facts
from src.engine.balance.live_supervised_repeat import (
    SupervisedRepeat,
    build_supervised_repeat_candidate,
)
from src.engine.balance.safety import evaluate_safety_rules


class _FakePsutilError(Exception):
    pass


class _FakeNoSuchProcess(_FakePsutilError):
    pass


class _FakeAccessDenied(_FakePsutilError):
    pass


class _FakeProcess:
    def __init__(
        self,
        pid: int,
        create_time: float,
        *,
        parents: tuple["_FakeProcess", ...] = (),
        children: tuple["_FakeProcess", ...] = (),
        status: str = "running",
    ) -> None:
        self.pid = pid
        self._create_time = create_time
        self._parents = parents
        self._children = children
        self._status = status

    def create_time(self) -> float:
        return self._create_time

    def is_running(self) -> bool:
        return self._status != "dead"

    def status(self) -> str:
        return self._status

    def parents(self) -> list["_FakeProcess"]:
        return list(self._parents)

    def children(self, recursive: bool = False) -> list["_FakeProcess"]:
        del recursive
        return list(self._children)


class _FakePsutil:
    Error = _FakePsutilError
    NoSuchProcess = _FakeNoSuchProcess
    AccessDenied = _FakeAccessDenied
    STATUS_ZOMBIE = "zombie"

    def __init__(self, processes: dict[int, _FakeProcess]) -> None:
        self._processes = processes

    def Process(self, pid: int) -> _FakeProcess:
        try:
            return self._processes[pid]
        except KeyError:
            raise _FakeNoSuchProcess(pid) from None


TARGET_PID = 4242
TARGET_CREATE_TIME = 1717171717.0
OWNER_PID = 4000
BEHAVIOR_SETS = ("live_child_behaviors", "inflight_waiters", "forward_live_behaviors")
TOPOLOGY_ATTRIBUTES = ("F4", "C1", "C2", "C3")


def _install(monkeypatch: pytest.MonkeyPatch) -> None:
    owner = _FakeProcess(OWNER_PID, 1717171700.0)
    target = _FakeProcess(
        TARGET_PID,
        TARGET_CREATE_TIME,
        parents=(owner,),
    )
    monkeypatch.setattr(
        process_facts,
        "psutil",
        _FakePsutil({OWNER_PID: owner, TARGET_PID: target}),
    )


def _collect(**kwargs: object):
    return process_facts.collect_process_facts(
        TARGET_PID,
        TARGET_CREATE_TIME,
        OWNER_PID,
        **kwargs,
    )


def _candidate(facts):
    # Mirror the production adapter: the owner is the session root only when
    # the target was observed below it.
    facts = replace(
        facts,
        session_root_pid=OWNER_PID if facts.f1_descendant_of_owner is True else None,
    )
    repeat = SupervisedRepeat(
        execution_id="execution-1",
        action_identity="action-1",
        prior_execution_id="execution-0",
        prior_state="finished",
        pid=TARGET_PID,
        running_seconds=None,
    )
    contract, state = build_supervised_repeat_candidate(
        repeat,
        facts=facts,
        registered_command=None,
    )
    return contract, state


def test_general_call_without_isolation_evidence_reports_unknown_behavior_sets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The concurrent service holds no topology proof, so nothing is empty."""

    _install(monkeypatch)

    facts = _collect()

    # F1/F2 still come from the (synthetic) psutil observation.
    assert facts.process_closure_pids == frozenset({TARGET_PID})
    assert facts.live_pids == frozenset({TARGET_PID})
    assert facts.f1_descendant_of_owner is True

    for name in BEHAVIOR_SETS:
        assert getattr(facts, name) is None, name
    for attribute in TOPOLOGY_ATTRIBUTES:
        assert facts.provenance[attribute] == "unavailable", attribute
    assert facts.provenance["F1"] == "runtime_psutil"
    assert facts.provenance["F2"] == "runtime_psutil"
    assert facts.provenance["C4"] == "unavailable"


def test_explicit_topology_isolation_proves_empty_behavior_sets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only an explicit caller proof yields the empty invariant sets."""

    _install(monkeypatch)

    facts = _collect(topology_isolated=True)

    for name in BEHAVIOR_SETS:
        assert getattr(facts, name) == frozenset(), name
    for attribute in TOPOLOGY_ATTRIBUTES:
        assert facts.provenance[attribute] == "adapter_topology_invariant", attribute
    assert facts.provenance["C4"] == "unavailable"


def test_unknown_topology_cannot_serve_as_a_safety_proof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unproven F4/C1 leaves R2 unauthorized instead of passing vacuously."""

    _install(monkeypatch)
    contract, state = _candidate(_collect())

    decision = evaluate_safety_rules(contract, state)

    assert decision.evaluated_rule_id == "R2"
    assert decision.allowed is False
    assert decision.action is None
    assert {"F4", "C1"} <= set(decision.failed_attributes)
    assert decision.attributes["F4"].value is None
    assert decision.attributes["C1"].value is None


def test_proven_isolation_still_authorizes_the_single_target_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The explicit invariant remains the only path that can satisfy R2."""

    _install(monkeypatch)
    contract, state = _candidate(_collect(topology_isolated=True))

    decision = evaluate_safety_rules(contract, state)

    assert decision.allowed is True
    assert decision.rule_id == "R2"
    assert decision.attributes["F4"].value is True
    assert decision.attributes["C1"].value is True
