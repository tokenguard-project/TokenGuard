"""Tests for the product-side supervised process fact collector."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import psutil
import pytest

from src.engine.balance import process_facts as process_facts_module
from src.engine.balance.live_supervised_repeat import ProcessFacts
from src.engine.balance.process_facts import collect_process_facts
from src.harness.mcp.supervised_execute import PsutilOwnedTreeTerminator

# A venv interpreter on Windows is a launcher that spawns the real one as a
# child; spawn the base interpreter so a "single process" really is one.
_PYTHON = getattr(sys, "_base_executable", None) or sys.executable
_SLEEP = "import time; time.sleep(60)"
_SPAWN_CHILD = (
    "import subprocess, sys, time\n"
    "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
    "print(child.pid, flush=True)\n"
    "time.sleep(60)\n"
)


@pytest.fixture
def spawn():
    spawned: list[subprocess.Popen] = []

    def _spawn(code: str) -> subprocess.Popen:
        process = subprocess.Popen(
            [_PYTHON, "-c", code],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            text=True,
        )
        spawned.append(process)
        return process

    yield _spawn
    for process in spawned:
        try:
            tree = [psutil.Process(process.pid), *psutil.Process(process.pid).children(recursive=True)]
        except psutil.NoSuchProcess:
            tree = []
        for member in tree:
            try:
                member.kill()
            except psutil.NoSuchProcess:
                pass
        psutil.wait_procs(tree, timeout=5)
        process.wait(timeout=5)
        if process.stdout is not None:
            process.stdout.close()


def _create_time(pid: int) -> float:
    return float(psutil.Process(pid).create_time())


def _topology_constants(facts: ProcessFacts) -> None:
    assert facts.session_root_pid is None
    assert facts.live_child_behaviors is None
    assert facts.inflight_waiters is None
    assert facts.forward_live_behaviors is None
    assert facts.provenance == {
        "F1": "runtime_psutil",
        "F2": "runtime_psutil",
        "F4": "unavailable",
        "C1": "unavailable",
        "C2": "unavailable",
        "C3": "unavailable",
        "C4": "unavailable",
    }


def test_a_live_child_process_is_observed_as_a_descendant(spawn) -> None:
    process = spawn(_SLEEP)

    facts = collect_process_facts(process.pid, _create_time(process.pid), os.getpid())

    assert isinstance(facts, ProcessFacts)
    assert facts.process_closure_pids == frozenset({process.pid})
    assert facts.live_pids == frozenset({process.pid})
    assert facts.f1_descendant_of_owner is True
    _topology_constants(facts)


def test_a_process_tree_is_observed_as_its_whole_closure(spawn) -> None:
    process = spawn(_SPAWN_CHILD)
    child_pid = int(process.stdout.readline())

    facts = collect_process_facts(process.pid, _create_time(process.pid), os.getpid())

    assert facts.process_closure_pids == frozenset({process.pid, child_pid})
    assert facts.live_pids == frozenset({process.pid, child_pid})
    assert facts.f1_descendant_of_owner is True


def test_a_process_outside_the_owner_tree_is_not_a_descendant(spawn) -> None:
    process = spawn(_SLEEP)
    unrelated = spawn(_SLEEP)

    facts = collect_process_facts(process.pid, _create_time(process.pid), unrelated.pid)

    assert facts.f1_descendant_of_owner is False
    assert facts.process_closure_pids == frozenset({process.pid})


def test_a_mismatched_create_time_withholds_every_process_fact(spawn) -> None:
    process = spawn(_SLEEP)

    facts = collect_process_facts(
        process.pid, _create_time(process.pid) - 10.0, os.getpid()
    )

    assert facts.process_closure_pids is None
    assert facts.live_pids is None
    assert facts.f1_descendant_of_owner is None
    _topology_constants(facts)


def test_a_vanished_process_withholds_every_process_fact(spawn) -> None:
    process = spawn(_SLEEP)
    create_time = _create_time(process.pid)
    process.kill()
    process.wait(timeout=5)
    deadline = time.monotonic() + 5
    while psutil.pid_exists(process.pid) and time.monotonic() < deadline:
        time.sleep(0.05)

    facts = collect_process_facts(process.pid, create_time, os.getpid())

    assert facts.process_closure_pids is None
    assert facts.live_pids is None
    assert facts.f1_descendant_of_owner is None


def test_the_terminator_discovery_supplies_the_closure(spawn) -> None:
    process = spawn(_SPAWN_CHILD)
    child_pid = int(process.stdout.readline())
    calls: list[int] = []
    discover = PsutilOwnedTreeTerminator()._discover_processes

    def recording_discover(root, root_pid, root_create_time, known):
        calls.append(root_pid)
        return discover(root, root_pid, root_create_time, known)

    facts = collect_process_facts(
        process.pid,
        _create_time(process.pid),
        os.getpid(),
        discover=recording_discover,
    )

    assert calls == [process.pid]
    assert facts.process_closure_pids == frozenset({process.pid, child_pid})
    assert facts.live_pids == frozenset({process.pid, child_pid})


_ROOT_PID = 4100
_CHILD_PID = 4101
_OWNER_PID = 4000
_ROOT_CREATE_TIME = 100.0
_CHILD_CREATE_TIME = 50.0


class _StubProcess:
    """A psutil.Process stand-in whose reads a test can make fail."""

    def __init__(
        self,
        pid: int,
        create_time: float,
        *,
        running: bool = True,
        status: str = psutil.STATUS_RUNNING,
        parents: tuple[object, ...] = (),
        create_time_error: BaseException | None = None,
        running_error: BaseException | None = None,
        status_error: BaseException | None = None,
    ) -> None:
        self.pid = pid
        self.create_time_value = create_time
        self.running = running
        self.status_value = status
        self.parents_value = parents
        self.create_time_error = create_time_error
        self.running_error = running_error
        self.status_error = status_error

    def create_time(self) -> float:
        if self.create_time_error is not None:
            raise self.create_time_error
        return self.create_time_value

    def parents(self) -> list[object]:
        return list(self.parents_value)

    def is_running(self) -> bool:
        if self.running_error is not None:
            raise self.running_error
        return self.running

    def status(self) -> str:
        if self.status_error is not None:
            raise self.status_error
        return self.status_value


class _StubPsutil:
    """A psutil module stand-in; exceptions stay the real psutil classes."""

    Error = psutil.Error
    NoSuchProcess = psutil.NoSuchProcess
    AccessDenied = psutil.AccessDenied
    STATUS_ZOMBIE = psutil.STATUS_ZOMBIE

    def __init__(
        self,
        root: _StubProcess | None = None,
        *,
        root_error: BaseException | None = None,
    ) -> None:
        self.root = root
        self.root_error = root_error

    def Process(self, pid: int) -> _StubProcess:
        if self.root_error is not None:
            raise self.root_error
        if self.root is not None and pid == self.root.pid:
            return self.root
        raise psutil.NoSuchProcess(pid)


@pytest.mark.parametrize(
    "scenario",
    (
        "known_live",
        "confirmed_exit",
        "access_denied",
        "member_missing",
        "create_time_changed",
        "closure_error",
        "root_unknown",
    ),
)
def test_supervised_liveness_contract(monkeypatch, scenario: str) -> None:
    root = _StubProcess(
        _ROOT_PID, _ROOT_CREATE_TIME, parents=(_StubProcess(_OWNER_PID, 1.0),)
    )
    child = _StubProcess(_CHILD_PID, _CHILD_CREATE_TIME)
    stub_psutil = _StubPsutil(root)

    def discover(root_arg, pid, create_time, known):
        assert root_arg is root
        if scenario == "closure_error":
            raise psutil.AccessDenied(pid)
        known[pid] = (root, create_time)
        if scenario == "member_missing":
            # The closure names a member the discovery never recorded.
            return {pid, _CHILD_PID}
        if scenario == "create_time_changed":
            # The recorded instance time no longer matches the live instance.
            known[_CHILD_PID] = (child, _CHILD_CREATE_TIME)
        else:
            known[_CHILD_PID] = (child, child.create_time())
        return {pid, _CHILD_PID}

    if scenario == "confirmed_exit":
        child.running = False
    elif scenario == "access_denied":
        child.status_error = psutil.AccessDenied(_CHILD_PID)
    elif scenario == "create_time_changed":
        child.create_time_value = _CHILD_CREATE_TIME + 5.0
    elif scenario == "root_unknown":
        stub_psutil = _StubPsutil(root_error=psutil.AccessDenied(_ROOT_PID))

    monkeypatch.setattr(process_facts_module, "psutil", stub_psutil)

    facts = collect_process_facts(
        _ROOT_PID,
        _ROOT_CREATE_TIME,
        _OWNER_PID,
        discover=None if scenario == "root_unknown" else discover,
    )

    if scenario == "known_live":
        assert facts.process_closure_pids == frozenset({_ROOT_PID, _CHILD_PID})
        assert facts.live_pids == frozenset({_ROOT_PID, _CHILD_PID})
        assert facts.f1_descendant_of_owner is True
    elif scenario == "confirmed_exit":
        assert facts.process_closure_pids == frozenset({_ROOT_PID, _CHILD_PID})
        assert facts.live_pids == frozenset({_ROOT_PID})
        assert facts.f1_descendant_of_owner is True
    elif scenario == "access_denied":
        # The closure stays provable, but one unreadable member makes the
        # whole live set unknown rather than a confirmed empty remainder.
        assert facts.process_closure_pids == frozenset({_ROOT_PID, _CHILD_PID})
        assert facts.live_pids is None
        assert facts.f1_descendant_of_owner is True
    elif scenario == "member_missing":
        assert facts.process_closure_pids is None
        assert facts.live_pids is None
        assert facts.f1_descendant_of_owner is True
    elif scenario == "create_time_changed":
        # A reused PID is not the recorded instance, so neither the closure
        # nor its liveness may be reported as observed.
        assert facts.process_closure_pids is None
        assert facts.live_pids is None
        assert facts.f1_descendant_of_owner is True
    elif scenario == "closure_error":
        assert facts.process_closure_pids is None
        assert facts.live_pids is None
        assert facts.f1_descendant_of_owner is True
    else:
        assert facts.process_closure_pids is None
        assert facts.live_pids is None
        assert facts.f1_descendant_of_owner is None


def test_a_failing_discovery_leaves_the_closure_unknown(spawn) -> None:
    process = spawn(_SLEEP)

    def broken_discover(root, root_pid, root_create_time, known):
        raise psutil.AccessDenied(root_pid)

    facts = collect_process_facts(
        process.pid,
        _create_time(process.pid),
        os.getpid(),
        discover=broken_discover,
    )

    assert facts.process_closure_pids is None
    assert facts.live_pids is None
    assert facts.f1_descendant_of_owner is True
