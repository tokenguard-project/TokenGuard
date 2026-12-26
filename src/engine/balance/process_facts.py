"""Collect the in-flight process facts a supervised cancel is judged on.

Runs inside the process that owns the supervised execution.  The target's
closure and liveness come from psutil.  The behavior-level sets (live child
behaviors, in-flight waiters, forward consumers) are graph facts this collector
cannot observe, so they stay unknown unless a trusted caller explicitly proves
that the target is a single isolated behavior/execution.  The same-file signal
has no input.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping

from src.engine.balance.live_supervised_repeat import ProcessFacts

try:
    import psutil
except ImportError:  # pragma: no cover - production packaging includes psutil
    psutil = None  # type: ignore[assignment]


ISOLATED_TOPOLOGY_PROVENANCE = "adapter_topology_invariant"
UNPROVEN_TOPOLOGY_PROVENANCE = "unavailable"

FACT_PROVENANCE: Mapping[str, str] = {
    "F1": "runtime_psutil",
    "F2": "runtime_psutil",
    "F4": ISOLATED_TOPOLOGY_PROVENANCE,
    "C1": ISOLATED_TOPOLOGY_PROVENANCE,
    "C2": ISOLATED_TOPOLOGY_PROVENANCE,
    "C3": ISOLATED_TOPOLOGY_PROVENANCE,
    "C4": "unavailable",
}

UNPROVEN_FACT_PROVENANCE: Mapping[str, str] = {
    "F1": "runtime_psutil",
    "F2": "runtime_psutil",
    "F4": UNPROVEN_TOPOLOGY_PROVENANCE,
    "C1": UNPROVEN_TOPOLOGY_PROVENANCE,
    "C2": UNPROVEN_TOPOLOGY_PROVENANCE,
    "C3": UNPROVEN_TOPOLOGY_PROVENANCE,
    "C4": "unavailable",
}

Discover = Callable[[object, int, float, dict], set]
"""The owned-tree discovery of a terminator: ``(root, pid, create_time,
known) -> pids``; it fills ``known`` with ``pid -> (process, create_time)``."""


@dataclass(frozen=True)
class SupervisedProcessFacts(ProcessFacts):
    """Process facts plus whether the target descends from the owner."""

    f1_descendant_of_owner: bool | None = None
    provenance: Mapping[str, str] = field(
        default_factory=lambda: dict(UNPROVEN_FACT_PROVENANCE)
    )


def collect_process_facts(
    pid: int,
    create_time: float,
    owner_pid: int,
    discover: Discover | None = None,
    *,
    topology_isolated: bool = False,
) -> SupervisedProcessFacts:
    """Observe the target's closure, liveness and ancestry; None = unknown.

    ``topology_isolated`` is the caller's explicit proof that this target is a
    single behavior in a single execution, with no child behavior, no in-flight
    waiter and no forward live consumer.  It defaults to ``False`` (unknown):
    the collector itself cannot read those graph facts, so a caller that only
    observes processes (for example a concurrent execution service) must not
    obtain the proven-empty sets.  Only a literal ``True`` from a trusted
    caller yields them; any other value leaves all four attributes unknown.
    """

    process_closure_pids: frozenset[int] | None = None
    live_pids: frozenset[int] | None = None
    descendant: bool | None = None

    root = _verified_root(pid, create_time)
    if root is not None:
        try:
            descendant = owner_pid in {parent.pid for parent in root.parents()}
        except Exception:  # noqa: BLE001 - an unreadable ancestry is unknown
            descendant = None
        try:
            known: dict[int, tuple[object, float]] = {}
            if discover is None:
                known[pid] = (root, create_time)
                for child in root.children(recursive=True):
                    known[int(child.pid)] = (child, float(child.create_time()))
                closure = set(known)
            else:
                closure = {int(member) for member in discover(root, pid, create_time, known)}
            closure_trusted = True
            confirmed_live: set[int] = set()
            unknown_liveness = False
            for member in closure:
                member_process, member_create_time = known.get(member, (None, None))
                if member_process is None or member_create_time is None:
                    # The closure names a member the discovery never recorded,
                    # so this link of the closure cannot be identified at all.
                    closure_trusted = False
                    unknown_liveness = True
                    continue
                state = _is_live(
                    member_process, member, create_time=member_create_time
                )
                if state is None and _identity_reused(member_process, member_create_time):
                    # The recorded PID now names another instance; the
                    # discovered closure no longer describes this process tree.
                    closure_trusted = False
                if state is None:
                    unknown_liveness = True
                elif state:
                    confirmed_live.add(member)
            process_closure_pids = frozenset(closure) if closure_trusted else None
            # One unreadable member makes the whole live set unknown; an empty
            # or partial set is only reported when every member was judged.
            live_pids = None if unknown_liveness else frozenset(confirmed_live)
        except Exception:  # noqa: BLE001 - an unobservable closure is unknown
            process_closure_pids = None
            live_pids = None

    # Graph facts are not observable from here.  Only an explicit caller proof
    # of single-behavior/single-execution isolation turns them into proven
    # empty sets; otherwise they stay unknown and cannot authorize a rule.
    topology_proven = topology_isolated is True
    behavior_sets = frozenset() if topology_proven else None
    return SupervisedProcessFacts(
        session_root_pid=None,
        process_closure_pids=process_closure_pids,
        live_pids=live_pids,
        live_child_behaviors=behavior_sets,
        inflight_waiters=behavior_sets,
        forward_live_behaviors=behavior_sets,
        f1_descendant_of_owner=descendant,
        provenance=dict(
            FACT_PROVENANCE if topology_proven else UNPROVEN_FACT_PROVENANCE
        ),
    )


def _verified_root(pid: int, create_time: float):
    if psutil is None:
        return None
    try:
        root = psutil.Process(pid)
        if float(root.create_time()) != create_time:
            return None
        if not root.is_running() or root.status() == psutil.STATUS_ZOMBIE:
            return None
    except (psutil.Error, ValueError):
        return None
    return root


def _is_live(
    process: object | None,
    pid: int,
    *,
    create_time: float | None = None,
) -> bool | None:
    """Three-state observation of the instance recorded for ``pid``.

    True only when the instance is identifiable (its creation time is
    comparable and unchanged), running and not a zombie.  False only when the
    recorded instance is confirmed gone or a zombie.  AccessDenied, an
    unidentifiable process, a reused PID and any other read failure stay
    unknown (None); a new process never stands in for the recorded one.
    """

    if psutil is None or create_time is None:
        return None
    try:
        member = process if process is not None else psutil.Process(pid)
        if float(member.create_time()) != create_time:
            # A different instance now holds the PID.
            return None
        if not member.is_running():
            return False
        return member.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:
        return None
    except psutil.Error:
        return None
    except (ValueError, TypeError, AttributeError):
        return None


def _identity_reused(process: object, create_time: float) -> bool:
    """True when the recorded PID now names a different instance."""

    if psutil is None:
        return True
    try:
        return float(process.create_time()) != create_time
    except psutil.NoSuchProcess:
        # The recorded instance is confirmed gone, not replaced.
        return False
    except psutil.AccessDenied:
        return False
    except psutil.Error:
        return False
    except (ValueError, TypeError, AttributeError):
        return False
