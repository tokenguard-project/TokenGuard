"""Freeze the session's process tree and snapshot in-flight behaviors.

The guard's job at inspection time is to see the world in a single,
consistent instant: every descendant process of the session root is
suspended (SIGSTOP) first, so nothing can spawn, exit, or mutate files
while we build the picture, then we read the (now-frozen) process tree
and reconcile it against the causal graph.

Real telemetry (L1a: spans/logs already turned into ``log_only`` /
``normalized`` graph nodes via ``IncrementalGraphBuilder.extend``) is
NOT handled here — the caller does that before calling
:func:`freeze_and_snapshot`. This module only fills in the process-tree
side (L1b): PIDs that are running right now but have no (or not-yet-
reconciled) telemetry node of their own.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from src.engine.detection.redundancy.realtime.dispositions import FrozenState, InFlightBehavior
from src.engine.modeling.graph.edges import CausalEdge
from src.engine.modeling.graph.nodes import BehaviorNode, SourceRef

try:
    import psutil
except ImportError:
    psutil = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from src.engine.modeling.graph.edges import CausalGraph
    from src.harness.process_controller import ProcessController

_logger = logging.getLogger(__name__)

_FRONTIER_TOP_K = 3
_MAX_FREEZE_ROUNDS = 3


# ---------------------------------------------------------------------------
# Process observation
# ---------------------------------------------------------------------------


@dataclass
class ProcObs:
    """A single process observation from a probe."""

    pid: int
    ppid: int | None
    cmdline: list[str] = field(default_factory=list)
    create_time: float = 0.0
    open_files: list[str] = field(default_factory=list)


class ProcessProbe(Protocol):
    """Injectable process-tree observer."""

    def snapshot(self, session_root_pid: int) -> list[ProcObs]:
        """Return an observation for *session_root_pid* and every live
        descendant, root-first. Must be safe to call on a PID that no
        longer exists (return an empty list, never raise)."""
        ...


class PsutilProcessProbe:
    """Real process-tree probe backed by ``psutil``.

    Enumerates *session_root_pid* and its full descendant subtree via
    ``psutil.Process.children(recursive=True)``. Individual PIDs that
    vanish between listing and inspection (``NoSuchProcess``,
    ``ZombieProcess``, ``AccessDenied``) are skipped rather than raised —
    a racing process exit must never crash a detection cycle.
    """

    def snapshot(self, session_root_pid: int) -> list[ProcObs]:
        if psutil is None:
            return []

        try:
            root = psutil.Process(session_root_pid)
        except (psutil.NoSuchProcess, psutil.ZombieProcess, psutil.AccessDenied, ValueError):
            return []

        procs = [root]
        try:
            procs.extend(root.children(recursive=True))
        except (psutil.NoSuchProcess, psutil.ZombieProcess, psutil.AccessDenied):
            pass

        observations: list[ProcObs] = []
        for proc in procs:
            obs = self._observe(proc)
            if obs is not None:
                observations.append(obs)
        return observations

    @staticmethod
    def _observe(proc: "psutil.Process") -> ProcObs | None:
        try:
            pid = proc.pid
            ppid = proc.ppid()
            cmdline = proc.cmdline()
            create_time = proc.create_time()
        except (psutil.NoSuchProcess, psutil.ZombieProcess, psutil.AccessDenied):
            return None

        open_files: list[str] = []
        try:
            open_files = [f.path for f in proc.open_files()]
        except (psutil.NoSuchProcess, psutil.ZombieProcess, psutil.AccessDenied, Exception):
            open_files = []

        return ProcObs(
            pid=pid,
            ppid=ppid,
            cmdline=list(cmdline or []),
            create_time=create_time,
            open_files=open_files,
        )


class StaticProcessProbe:
    """Fixed-response probe for tests — returns the same list every call,
    regardless of *session_root_pid*."""

    def __init__(self, observations: list[ProcObs]) -> None:
        self._observations = list(observations)

    def snapshot(self, session_root_pid: int) -> list[ProcObs]:
        return list(self._observations)


# ---------------------------------------------------------------------------
# Freeze + snapshot
# ---------------------------------------------------------------------------


def freeze_and_snapshot(
    graph: "CausalGraph",
    session_root_pid: int,
    controller: "ProcessController",
    probe: ProcessProbe,
) -> FrozenState:
    """Suspend the session's process tree, then reconcile it against
    *graph*.

    Steps:
      1. Probe the (still-running) process tree once to get the PID list,
         then suspend every observed PID (root-first list passed to
         ``controller.suspend_tree`` — ``ProcessController.suspend_tree``
         itself suspends leaves-before-ancestors internally).
      2. Select ``frontier_node_ids``: the ``_FRONTIER_TOP_K`` non-prompt
         nodes with the largest ``when_end`` in the whole graph (the most
         recently completed behaviors — anchor points for process
         observations that cannot be matched any other way).
      3. For each observed process, resolve it onto the graph via PID
         lineage, then cmdline/feature matching, then (if both miss) a new
         synthetic ``derived`` node anchored to the frontier.

    Returns:
        A :class:`FrozenState` with ``snapshot_ok=False`` when the probe
        returned nothing at all (nothing to suspend, nothing to reconcile)
        — callers must resume-and-bail in that case rather than guessing.
    """
    observations, suspended_identities = _freeze_until_converged(
        session_root_pid,
        controller,
        probe,
    )

    if observations is None:
        return FrozenState(
            graph=graph,
            frontier_node_ids=[],
            inflight=[],
            observations=(),
            suspended_identities=(),
            snapshot_ok=False,
        )

    try:
        return _reconcile_frozen_state(
            graph, observations, suspended_identities
        )
    except Exception:
        _logger.exception("failed to reconcile a confirmed frozen process tree")
        _resume_confirmed(
            controller,
            dict(suspended_identities),
            observations,
        )
        return FrozenState(
            graph=graph,
            frontier_node_ids=[],
            inflight=[],
            observations=(),
            suspended_identities=(),
            snapshot_ok=False,
        )


def _reconcile_frozen_state(
    graph: "CausalGraph",
    observations: list[ProcObs],
    suspended_identities: list[tuple[int, float]],
) -> FrozenState:
    frontier_node_ids = _select_frontier(graph, top_k=_FRONTIER_TOP_K)
    pid_to_node_id = _build_pid_index(graph)
    inflight: list[InFlightBehavior] = []
    obs_by_pid = {obs.pid: obs for obs in observations}

    for obs in observations:
        anchored_node_id = _anchor_via_pid_lineage(obs, obs_by_pid, pid_to_node_id)
        if anchored_node_id is not None:
            inflight.append(
                InFlightBehavior(
                    node_id=anchored_node_id,
                    pids=[obs.pid],
                    source="process",
                    anchored_to=anchored_node_id,
                )
            )
            continue

        matched_node_id = _match_by_feature(obs, graph)
        if matched_node_id is not None:
            inflight.append(
                InFlightBehavior(
                    node_id=matched_node_id,
                    pids=[obs.pid],
                    source="process",
                    anchored_to=matched_node_id,
                )
            )
            continue

        derived_node_id = _create_derived_node(graph, obs, frontier_node_ids)
        inflight.append(
            InFlightBehavior(
                node_id=derived_node_id,
                pids=[obs.pid],
                source="process",
                anchored_to=frontier_node_ids[0] if frontier_node_ids else None,
            )
        )

    return FrozenState(
        graph=graph,
        frontier_node_ids=frontier_node_ids,
        inflight=inflight,
        observations=tuple(observations),
        suspended_identities=tuple(suspended_identities),
        snapshot_ok=True,
    )


def _freeze_until_converged(
    session_root_pid: int,
    controller: "ProcessController",
    probe: ProcessProbe,
) -> tuple[list[ProcObs] | None, list[tuple[int, float]]]:
    """Freeze, re-probe, and supplement new descendants for at most 3 rounds."""
    try:
        current = probe.snapshot(session_root_pid)
    except Exception:
        return None, []
    root = _valid_root(current, session_root_pid)
    if root is None or not _valid_lineage(current, session_root_pid):
        return None, []
    root_identity = (root.pid, root.create_time)
    confirmed: dict[int, float] = {}
    last_observations = current

    for _round in range(_MAX_FREEZE_ROUNDS):
        pending = [
            observation
            for observation in current
            if confirmed.get(observation.pid) != observation.create_time
        ]
        if pending:
            expected = {
                observation.pid: observation.create_time
                for observation in pending
            }
            order = _root_first_order(pending, current)
            result = controller.suspend_tree(
                order,
                expected_create_times=expected,
            )
            newly_confirmed = dict(result.suspended_identities)
            confirmed.update(newly_confirmed)
            for pid, create_time in expected.items():
                if newly_confirmed.get(pid) != create_time and controller.is_alive(pid):
                    _resume_confirmed(controller, confirmed, last_observations)
                    return None, []

        try:
            post = probe.snapshot(session_root_pid)
        except Exception:
            _resume_confirmed(controller, confirmed, last_observations)
            return None, []
        post_root = _valid_root(post, session_root_pid)
        if (
            post_root is None
            or (post_root.pid, post_root.create_time) != root_identity
            or not _valid_lineage(post, session_root_pid)
        ):
            _resume_confirmed(controller, confirmed, last_observations)
            return None, []

        post_identities = {observation.pid: observation.create_time for observation in post}
        if any(post_identities.get(pid) != create_time for pid, create_time in confirmed.items()):
            _resume_confirmed(controller, confirmed, last_observations)
            return None, []
        unconfirmed = [
            observation
            for observation in post
            if confirmed.get(observation.pid) != observation.create_time
        ]
        last_observations = post
        if not unconfirmed:
            ordered_identities = [
                (observation.pid, observation.create_time)
                for observation in post
            ]
            return post, ordered_identities
        current = post

    _resume_confirmed(controller, confirmed, last_observations)
    return None, []


def _valid_root(
    observations: list[ProcObs],
    session_root_pid: int,
) -> ProcObs | None:
    for observation in observations:
        if observation.pid == session_root_pid and observation.create_time > 0:
            return observation
    return None


def _valid_lineage(observations: list[ProcObs], session_root_pid: int) -> bool:
    by_pid = {observation.pid: observation for observation in observations}
    if len(by_pid) != len(observations):
        return False
    for observation in observations:
        if observation.create_time <= 0:
            return False
        current = observation
        seen: set[int] = set()
        while current.pid != session_root_pid:
            if current.pid in seen or current.ppid is None:
                return False
            seen.add(current.pid)
            parent = by_pid.get(current.ppid)
            if parent is None:
                return False
            current = parent
    return True


def _root_first_order(
    selected: list[ProcObs],
    all_observations: list[ProcObs],
) -> list[int]:
    by_pid = {observation.pid: observation for observation in all_observations}

    def depth(observation: ProcObs) -> int:
        value = 0
        current = observation
        seen: set[int] = set()
        while current.ppid in by_pid and current.pid not in seen:
            seen.add(current.pid)
            value += 1
            current = by_pid[current.ppid]
        return value

    return [observation.pid for observation in sorted(selected, key=depth)]


def _resume_confirmed(
    controller: "ProcessController",
    confirmed: dict[int, float],
    observations: list[ProcObs],
) -> None:
    if not confirmed:
        return
    selected = [
        observation
        for observation in observations
        if confirmed.get(observation.pid) == observation.create_time
    ]
    present = {observation.pid for observation in selected}
    selected.extend(
        ProcObs(pid=pid, ppid=None, create_time=create_time)
        for pid, create_time in confirmed.items()
        if pid not in present
    )
    controller.resume_tree(
        _root_first_order(selected, observations),
        expected_create_times=confirmed,
    )


# ---------------------------------------------------------------------------
# Frontier selection
# ---------------------------------------------------------------------------


def _select_frontier(graph: "CausalGraph", *, top_k: int) -> list[str]:
    """Top-K non-prompt nodes by ``when_end`` descending (most recently
    completed behaviors in the whole graph)."""
    candidates = [n for n in graph.nodes.values() if n.kind != "prompt"]
    candidates.sort(key=lambda n: n.when_end, reverse=True)
    return [n.node_id for n in candidates[:top_k]]


# ---------------------------------------------------------------------------
# PID lineage anchoring
# ---------------------------------------------------------------------------


def _build_pid_index(graph: "CausalGraph") -> dict[int, str]:
    """Map ``resource_usage["pid"] -> node_id`` for every enriched node."""
    index: dict[int, str] = {}
    for node in graph.nodes.values():
        if not node.resource_usage:
            continue
        pid = node.resource_usage.get("pid")
        if isinstance(pid, int):
            index[pid] = node.node_id
    return index


def _anchor_via_pid_lineage(
    obs: ProcObs, obs_by_pid: dict[int, ProcObs], pid_to_node_id: dict[int, str]
) -> str | None:
    """Walk *obs*'s ppid chain (including itself) looking for a PID that a
    graph node has already been enriched with (``resource_usage["pid"]``).

    This is the "process is a descendant of a known bound PID" case — the
    observed process was spawned by (or IS) a process a graph node was
    already bound to via ``enrich_nodes_with_pid``.
    """
    seen: set[int] = set()
    current: ProcObs | None = obs
    while current is not None and current.pid not in seen:
        if current.pid in pid_to_node_id:
            return pid_to_node_id[current.pid]
        seen.add(current.pid)
        if current.ppid is None:
            break
        current = obs_by_pid.get(current.ppid)
    return None


# ---------------------------------------------------------------------------
# Feature matching
# ---------------------------------------------------------------------------


def _match_by_feature(obs: ProcObs, graph: "CausalGraph") -> str | None:
    """Heuristic-but-categorical match: does *obs*'s ``cmdline[0]``/argv
    appear verbatim in some non-prompt node's ``what`` or
    ``entity_keys`` values? Exact substring containment only — no scoring.
    """
    if not obs.cmdline:
        return None

    argv_tokens = [tok for tok in obs.cmdline if tok]
    if not argv_tokens:
        return None

    for node in graph.nodes.values():
        if node.kind == "prompt":
            continue
        what = (node.what or "")
        entity_values = " ".join(str(v) for v in (node.entity_keys or {}).values())
        haystack = f"{what} {entity_values}"
        for token in argv_tokens:
            if token and token in haystack:
                return node.node_id
    return None


# ---------------------------------------------------------------------------
# Derived node creation
# ---------------------------------------------------------------------------


def _infer_kind(cmdline: list[str]) -> str:
    """Coarse, categorical kind inference from argv[0] — never a
    confidence score, just a bucket."""
    if not cmdline:
        return "tool_execution"
    exe = cmdline[0].lower()
    if any(marker in exe for marker in ("python", "node", "bash", "sh", "zsh")):
        return "tool_execution"
    return "tool_execution"


def _entity_keys_from_obs(obs: ProcObs) -> dict[str, str]:
    keys: dict[str, str] = {"pid": str(obs.pid)}
    if obs.cmdline:
        keys["cmd"] = " ".join(obs.cmdline)
    if obs.open_files:
        keys["file_path"] = obs.open_files[0]
    return keys


def _create_derived_node(
    graph: "CausalGraph", obs: ProcObs, frontier_node_ids: list[str]
) -> str:
    """Create a synthetic ``node_mode="derived"`` node for a process-tree
    PID with no telemetry counterpart, and trigger-link it from the
    frontier (best-effort — this is process-visible-only work whose
    causal parent is "whatever most recently happened in this session").
    """
    node_id = f"proc:{obs.pid}"
    if node_id in graph.nodes:
        return node_id

    what = " ".join(obs.cmdline) if obs.cmdline else f"pid {obs.pid}"
    node = BehaviorNode(
        node_id=node_id,
        kind=_infer_kind(obs.cmdline),
        node_mode="derived",
        what=f"[process] {what}",
        entity_keys=_entity_keys_from_obs(obs),
        source_refs=[
            SourceRef(
                ref_type="derived",
                ref_id=str(obs.pid),
                join_strategy="heuristic",
                confidence=0.0,
            )
        ],
        when_start=obs.create_time,
        when_end=obs.create_time,
        primary_span_id=None,
        resource_usage={"pid": obs.pid},
        status="unknown",
        session_id=next(iter(graph.nodes.values())).session_id if graph.nodes else "",
    )
    graph.add_node(node)

    if frontier_node_ids:
        frontier_id = frontier_node_ids[0]
        edge_id = f"e-frontier-{frontier_id}-{node_id}"
        if edge_id not in graph.edges:
            edge = CausalEdge(
                edge_id=edge_id,
                source_node_id=frontier_id,
                target_node_id=node_id,
                edge_type="trigger",
                source_confidence="heuristic",
                confidence=0.0,
                direction_reason="process-tree-only behavior anchored to most recent frontier node",
                evidence_keys=[],
                session_id=node.session_id,
                rule_id="REALTIME_FRONTIER_ANCHOR",
            )
            graph.add_edge(edge)

    return node_id
