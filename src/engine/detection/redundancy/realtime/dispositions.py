"""Data models for current-state redundancy detection + disposition.

Zero-LLM, zero-threshold real-time layer: freeze the session's process
tree, identify every currently in-flight/just-completed behavior (whether
visible via log/span telemetry already merged into the graph, or only
visible via the OS process tree), decide per-behavior whether it is a
redundant continuation using only categorical facts (chain-signature
equality against a knowledge base, graph-reachability from an already
confirmed-redundant node, or past-provable structural facts), and either
kill or resume the underlying OS process(es).

See ``guard.py`` for the orchestration and ``snapshot.py`` for how
in-flight (process-only) behaviors are constructed and anchored onto the
causal graph.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.engine.balance.safety import SafetyDecision
    from src.engine.detection.redundancy.realtime.snapshot import ProcObs
    from src.engine.detection.redundancy.storage import RedundancyFinding
    from src.engine.modeling.graph.edges import CausalGraph


@dataclass
class InFlightBehavior:
    """One currently-in-flight (or just-completed, not yet reconciled)
    behavior observed at freeze time.

    Attributes:
        node_id: The graph node id this behavior corresponds to — either a
            real ``log_only``/``normalized`` node that ``builder.extend``
            already materialized from newly-arrived telemetry, or a
            synthetic ``node_mode="derived"`` node created by
            ``snapshot.freeze_and_snapshot`` for a process-tree PID with no
            matching telemetry yet.
        pids: Live descendant PIDs attributed to this behavior (may be
            empty when the behavior is purely log-visible with no bound
            process, e.g. a remote/inference-only node).
        source: Provenance of this behavior — ``"log"`` (real telemetry
            node reached via ``IncrementalGraphBuilder.extend``),
            ``"process"`` (process-tree-only, no telemetry seen yet), or
            ``"merged"`` (present in both).
        anchored_to: The node_id this behavior was anchored to via PID
            lineage or feature matching, if different from ``node_id``
            (e.g. a process matched onto an existing frontier node rather
            than getting its own synthetic node). ``None`` when
            self-anchored (this IS the node) or anchoring is unresolved.
    """

    node_id: str
    pids: list[int] = field(default_factory=list)
    source: str = "log"
    anchored_to: str | None = None


@dataclass
class Disposition:
    """The decision + outcome for one currently in-flight behavior.

    Attributes:
        node_id: The behavior's graph node id.
        action: ``"kill"``, ``"resume"``, ``"not_killable"`` (confirmed
            redundant but no PID to act on), or ``"undecidable"`` (no
            judgment tier fired; conservatively resumed, distinguished
            from an explicit NOT_REDUNDANT resume for observability).
        reason_path: Which short-circuit tier decided this —
            ``"kb_match"`` (chain-signature hit in the pattern KB),
            ``"propagation"`` (reachable from an already-redundant node
            via trigger/dataflow), ``"structural"`` (past-provable
            structural fact), or ``"none"`` (no tier fired).
        visibility: Which detection layer this behavior surfaced at —
            ``"L1a_log"`` (already a real telemetry node via
            ``builder.extend``), ``"L1b_process"`` (process-tree-only,
            PID-lineage or feature matched, or a brand-new derived node),
            ``"L2_propagation"`` (decided via propagation, independent of
            how it surfaced), or ``"L3"`` (decided via structural facts).
        pids: The live PIDs this disposition acts on (kill/resume target).
        finding: The persisted :class:`RedundancyFinding`, when action is
            ``"kill"`` or ``"not_killable"``; ``None`` otherwise.
        pattern_id: The matched ``CausalChainPattern.id``, when
            ``reason_path == "kb_match"``.
        balance_safety_decision: The second-batch balance result that gated
            this disposition, if that experiment arm was enabled.
        balance_safety_reason: A categorical audit reason when balance
            downgraded a detector-confirmed kill without a full decision.
    """

    node_id: str
    action: str
    reason_path: str = "none"
    visibility: str = "L1a_log"
    pids: list[int] = field(default_factory=list)
    finding: "RedundancyFinding | None" = None
    pattern_id: str | None = None
    balance_safety_decision: "SafetyDecision | None" = None
    balance_safety_reason: str | None = None


@dataclass
class FrozenState:
    """Snapshot of the session's causal graph + process tree taken while
    every descendant PID is suspended (SIGSTOP).

    Attributes:
        graph: The causal graph as of freeze time (post ``builder.extend``
            and post ``enrich_nodes_with_pid``).
        frontier_node_ids: The most-recently-completed non-prompt node ids
            in *graph* (see ``snapshot.freeze_and_snapshot`` for the exact
            selection rule) — anchor points for process-tree-only
            behaviors that cannot be PID- or feature-matched onto an
            existing node.
        inflight: Every :class:`InFlightBehavior` observed at freeze time
            (process-tree side; does not duplicate pure-log behaviors,
            those come from the ``ExtendResult.new_node_ids`` the caller
            already has).
        snapshot_ok: ``False`` when the process probe could not observe
            anything useful (e.g. empty process tree with no new graph
            nodes either) — callers must resume everything and skip
            disposition in that case, never guess.
    """

    graph: "CausalGraph"
    frontier_node_ids: list[str] = field(default_factory=list)
    inflight: list[InFlightBehavior] = field(default_factory=list)
    observations: tuple["ProcObs", ...] = ()
    suspended_identities: tuple[tuple[int, float], ...] = ()
    snapshot_ok: bool = True
