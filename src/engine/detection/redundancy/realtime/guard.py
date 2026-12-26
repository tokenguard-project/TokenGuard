"""``CurrentStateGuard``: freeze -> identify -> judge -> dispose, in a loop.

This is the real-time counterpart to the batch redundancy locator
(``src.engine.detection.redundancy.pipeline``): instead of mining a
finished session's full graph, it inspects the CURRENT state of a live
session — freeze the process tree, identify every behavior in flight
right now (whether already visible via telemetry or only visible via the
OS process tree), and decide per-behavior whether to kill or let it
continue, using only categorical, zero-LLM judgment tiers:

  1. ``propagation`` — is this behavior downstream of an already-confirmed
     redundant node (this cycle or a prior persisted finding)?
  2. ``kb_match`` — does this behavior's upstream chain signature match a
     previously-confirmed-redundant pattern in the knowledge base?
  3. ``structural`` — does a past-provable structural fact
     (repetition_read / verification_gap / blind_retry / idle_loop) apply?

Each tier is checked in that order and the first hit wins (short-circuit);
a miss on all three tiers means "no evidence this is redundant" ->
resume (or, for a synthetic process-only node that matched no evidence at
all, "undecidable").
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Collection
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import wraps
from typing import TYPE_CHECKING, Any, Callable, Mapping

from sqlalchemy.orm import Session

from src.engine.balance.safety import (
    CandidateContract,
    SafetyDecision,
    SafetyState,
    evaluate_safety_rules,
)
from src.engine.collection.monitoring.process_identity import SessionRootBinding
from src.engine.detection.redundancy import kinds
from src.engine.detection.redundancy.chain import extract_chain
from src.engine.modeling.graph.queries import GraphIndex
from src.engine.detection.redundancy.judge import StructuralJudge
from src.engine.detection.redundancy.realtime.dispositions import Disposition, FrozenState
from src.engine.detection.redundancy.realtime.fact_cache import IncrementalFactCache
from src.engine.detection.redundancy.realtime.kb_index import KbIndex
from src.engine.detection.redundancy.realtime.killer import execute_disposition
from src.engine.detection.redundancy.realtime.live_action_registry import (
    LiveActionTarget,
    normalize_legacy_process_argv,
)
from src.engine.detection.redundancy.realtime.propagation import redundant_forward_closure
from src.engine.detection.redundancy.realtime.snapshot import ProcessProbe, freeze_and_snapshot
from src.engine.detection.redundancy.storage import (
    RedundancyFinding,
    build_chain_signature,
    extract_pid,
    extract_wasted_tokens,
    node_resource_cost,
    sync_chain_pattern_contributions,
)
from src.engine.detection.redundancy.structural_facts import compute_structural_facts
from src.engine.modeling.graph.resource_enrichment import enrich_nodes_with_pid
from src.engine.modeling.graph.storage import load_graph
from src.engine.modeling.tool_action_identity import (
    ToolActionIdentity,
    process_matches_action,
)
from src.engine.platform.storage.models import CausalChainPattern, RedundancyFindingRecord

if TYPE_CHECKING:
    from src.engine.modeling.graph.edges import CausalGraph
    from src.engine.modeling.graph.incremental import ExtendResult, IncrementalGraphBuilder
    from src.harness.process_controller import ProcessController, ProcessControlResult

_logger = logging.getLogger(__name__)

_NON_ACTION_NODE_KINDS = frozenset({"prompt", "permission_wait"})
_ACTIVE_LEGACY_FREEZE: ContextVar[tuple[tuple[int, float], ...]] = ContextVar(
    "active_legacy_freeze", default=()
)


class _ScopedProcessController:
    """Apply one frozen snapshot's process-safety scope to termination."""

    def __init__(
        self,
        controller: "ProcessController",
        *,
        expected_create_times: Mapping[int, float],
        protected_pids: Collection[int],
        resume_suspended: bool = False,
    ) -> None:
        self._controller = controller
        self._expected_create_times = dict(expected_create_times)
        self._protected_pids = set(protected_pids)
        self._resume_suspended = resume_suspended

    def __getattr__(self, name: str) -> object:
        return getattr(self._controller, name)

    def terminate_tree(
        self,
        pid_tree: list[int],
        *,
        expected_create_times: Mapping[int, float] | None = None,
        protected_pids: Collection[int] | None = None,
        resume_suspended: bool = False,
    ) -> "ProcessControlResult":
        expected = dict(expected_create_times or {})
        expected.update(self._expected_create_times)
        protected = set(self._protected_pids)
        protected.update(protected_pids or ())
        return self._controller.terminate_tree(
            pid_tree,
            expected_create_times=expected,
            protected_pids=protected,
            resume_suspended=self._resume_suspended or resume_suspended,
        )


def _create_times_from_frozen(frozen: FrozenState) -> dict[int, float]:
    create_times = {
        observation.pid: observation.create_time
        for observation in frozen.observations
    }
    create_times.update(dict(frozen.suspended_identities))
    return create_times


def _restore_legacy_freeze_on_error(method):
    """Ensure the legacy all-in-one guard cannot leak a suspended tree."""
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        token = _ACTIVE_LEGACY_FREEZE.set(())
        try:
            return method(self, *args, **kwargs)
        except BaseException:
            identities = _ACTIVE_LEGACY_FREEZE.get()
            if identities:
                self._resume_confirmed_identities(identities)
            raise
        finally:
            _ACTIVE_LEGACY_FREEZE.reset(token)

    return wrapped


@dataclass(frozen=True)
class FrozenEvaluation:
    """Pure judgment output produced from one frozen process snapshot."""

    dispositions_by_node_id: dict[str, Disposition]
    frozen_pids: frozenset[int]
    root_pid: int
    graph: "CausalGraph | None" = None
    create_times_by_pid: Mapping[int, float] = field(default_factory=dict)


@dataclass(frozen=True)
class SelectedLivePreview:
    """Side-effect-free dispositions keyed by their selected Finding."""

    dispositions_by_finding_id: dict[str, Disposition]
    fingerprints_by_finding_id: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class BalanceSafetyHandoff:
    """Explicit detection-to-balance input for one live behavior.

    The detector owns ``contract``.  The adapter that observes the frozen
    graph/process tree owns ``state`` and the member-to-PID mapping.  This
    guard only validates the resulting safety decision and never reconstructs
    redundancy evidence, treatment membership, or a process scope.
    """

    contract: CandidateContract
    state: SafetyState
    pids_by_member: Mapping[str, frozenset[int]]


class PreviewStaleError(RuntimeError):
    """The current state no longer matches the user's preview."""

    code = "PREVIEW_STALE"
    status_code = 409

    def __init__(self) -> None:
        super().__init__("Preview is stale")


@dataclass(frozen=True)
class GuardExecutionItem:
    finding_id: str
    node_id: str
    action: str
    reason_path: str
    status: str
    operation_id: str | None = None
    pids: tuple[int, ...] = ()
    message: str | None = None

    @classmethod
    def from_non_destructive(
        cls, finding_id: str, disposition: Disposition
    ) -> "GuardExecutionItem":
        return cls(
            finding_id=finding_id,
            node_id=disposition.node_id,
            action=disposition.action,
            reason_path=disposition.reason_path,
            status="completed",
            pids=tuple(disposition.pids),
        )

    @classmethod
    def from_result(
        cls,
        finding_id: str,
        disposition: Disposition,
        result: object,
        operation_id: str,
    ) -> "GuardExecutionItem":
        return cls(
            finding_id=finding_id,
            node_id=disposition.node_id,
            action=disposition.action,
            reason_path=disposition.reason_path,
            status=str(getattr(result, "status", "completed")),
            operation_id=operation_id,
            pids=tuple(disposition.pids),
            message=getattr(result, "message", None),
        )


@dataclass(frozen=True)
class GuardExecutionReport:
    status: str
    items: list[GuardExecutionItem] = field(default_factory=list)


class CurrentStateGuard:
    """Orchestrates one freeze -> identify -> judge -> dispose cycle for a
    live session.

    Args:
        db: SQLAlchemy session for reads/writes (KB lookups, persisted
            findings, chain-pattern outcomes).
        controller: Process controller used to suspend/resume/terminate
            the session's process tree.
        probe: Process-tree observer (real ``PsutilProcessProbe`` in
            production, ``StaticProcessProbe`` in tests).
        kb: Optional pre-loaded :class:`KbIndex`. When ``None``, a fresh
            index is loaded from *db* on every :meth:`inspect_current_state`
            call (simplest correct default; callers doing many cycles in a
            tight loop may pass a reused index and refresh it themselves).
        builder: Optional :class:`IncrementalGraphBuilder` for turning
            newly-arrived spans/logs into real graph nodes before
            inspection. When ``None`` (or no new records are passed), the
            guard falls back to ``load_graph(db, session_id)`` — the
            existing persisted graph.
        balance_batch2: Enable the second-batch deletion-safety gate.  When
            true, detector-confirmed kills without a complete explicit
            handoff are conservatively resumed.
        balance_handoffs_by_node_id: Detection-owned candidate contracts and
            independently observed safety/process facts, keyed by the live
            graph node they may authorize.
    """

    def __init__(
        self,
        db: Session,
        controller: "ProcessController",
        probe: "ProcessProbe",
        kb: KbIndex | None = None,
        builder: "IncrementalGraphBuilder | None" = None,
        *,
        balance_batch2: bool = False,
        balance_handoffs_by_node_id: Mapping[str, BalanceSafetyHandoff] | None = None,
    ) -> None:
        self._db = db
        self._controller = controller
        self._probe = probe
        self._kb = kb
        self._builder = builder
        self._balance_batch2 = balance_batch2
        self._balance_handoffs_by_node_id = dict(balance_handoffs_by_node_id or {})

    @_restore_legacy_freeze_on_error
    def inspect_current_state(
        self,
        session_id: str,
        session_root_pid: int,
        *,
        new_spans: list[Any] | None = None,
        new_logs: list[Any] | None = None,
    ) -> list[Disposition]:
        """Run one full freeze -> identify -> judge -> dispose cycle.

        Returns the list of :class:`Disposition` produced this cycle (one
        per currently in-flight behavior). All kills/resumes/persistence
        implied by those dispositions have already been executed by the
        time this method returns.
        """
        graph, new_node_ids, delta = self._build_or_load_graph(session_id, new_spans, new_logs)

        enrich_nodes_with_pid(graph, self._db)

        frozen = freeze_and_snapshot(graph, session_root_pid, self._controller, self._probe)

        if not frozen.snapshot_ok:
            return []
        _ACTIVE_LEGACY_FREEZE.set(frozen.suspended_identities)

        current_behavior_ids = _collect_current_behavior_ids(
            new_node_ids, frozen.inflight, frozen.frontier_node_ids, graph
        )

        # Build the NetworkX export once per cycle and reuse it for both the
        # structural-facts computation and propagation-closure traversal
        # below (each previously rebuilt it independently).
        from src.engine.modeling.graph.nx_export import to_networkx  # noqa: PLC0415

        nxg = to_networkx(graph)

        fact_cache = self._get_fact_cache()
        if fact_cache is not None:
            facts = fact_cache.compute_incremental(graph, delta)
        else:
            facts = compute_structural_facts(graph, nxg=nxg)
        structural_judge = StructuralJudge(facts)

        redundant_set = _load_prior_redundant_set(self._db, session_id, graph)
        # Grow incrementally as kills add to redundant_set during this
        # cycle (see the "kill" branch below) instead of rebuilding the
        # closure from scratch on every candidate node.
        propagated_closure = redundant_forward_closure(graph, redundant_set, nxg=nxg)

        kb = self._kb if self._kb is not None else KbIndex.load(self._db)

        pids_by_node_id = _index_pids(frozen.inflight, graph)

        # Contract A: a behavior's ``visibility`` reflects HOW it was
        # observed this cycle (its telemetry/process provenance), decoupled
        # from WHICH judgment tier ultimately decides it. Resolve it once,
        # up front, from the InFlightBehavior source + node attributes, and
        # carry it into every Disposition — the judge tiers never touch it.
        visibility_by_node_id = _index_observation_visibility(frozen.inflight, graph)

        dispositions: list[Disposition] = []
        ordered_ids = _order_by_resource_cost(current_behavior_ids, graph)
        idx = GraphIndex(graph)

        for node_id in ordered_ids:
            node = graph.nodes.get(node_id)
            if node is None or node.kind in _NON_ACTION_NODE_KINDS:
                continue

            disposition = self._judge_one(
                graph=graph,
                node_id=node_id,
                redundant_set=redundant_set,
                propagated_closure=propagated_closure,
                kb=kb,
                structural_judge=structural_judge,
                session_id=session_id,
                pids=pids_by_node_id.get(node_id, []),
                visibility=visibility_by_node_id.get(node_id),
                session_root_pid=session_root_pid,
                nxg=nxg,
                idx=idx,
            )
            disposition = self._gate_balance_batch2_disposition(disposition)
            dispositions.append(disposition)

            if disposition.action == "kill":
                redundant_set.add(node_id)
                # Grow the closure incrementally: everything newly reachable
                # from this fresh seed (one more forward BFS from just this
                # node) joins the closure so later candidates in this same
                # cycle see it without recomputing from all seeds. The seed
                # itself is intentionally NOT added to propagated_closure —
                # closure membership means "triggered BY a redundant node",
                # matching is_triggered_by_redundant's contract that a node
                # in redundant_set is not itself "triggered by" redundant.
                propagated_closure |= redundant_forward_closure(graph, {node_id}, nxg=nxg)

            # Close the self-healing loop: every kill/not_killable confirms a
            # redundant chain, so it must land in the KB (next time the same
            # signature is an instant kb_match) AND get a CausalChainOutcome
            # row. kb_match dispositions already carry the matched pattern_id;
            # propagation/structural ones upsert their chain into the KB now
            # and adopt the resulting pattern id so the outcome row (whose FK
            # pattern_id is non-null) can be written.
            if disposition.action in ("kill", "not_killable"):
                if disposition.pattern_id is None:
                    disposition.pattern_id = self._ensure_kb_pattern(
                        graph, disposition, session_id
                    )

            execute_disposition(
                self._db, self._controller, disposition, pattern_id=disposition.pattern_id
            )

        # Resume only identities whose suspension was confirmed. The
        # controller ignores identities that were killed or whose PID was
        # reused while this cycle ran.
        self._resume_confirmed_identities(frozen.suspended_identities)

        return dispositions

    def preview_current_state(
        self,
        session_id: str,
        session_root_pid: int,
        selected_node_ids: set[str],
    ) -> list[Disposition]:
        """Judge selected current behaviors without persistence or disposal."""
        evaluation = self._evaluate_frozen_cycle(
            session_id,
            session_root_pid,
            selected_node_ids=selected_node_ids,
        )
        return list(evaluation.dispositions_by_node_id.values())

    def preview_selected_live_targets(
        self,
        session_id: str,
        root: SessionRootBinding,
        targets_by_finding_id: Mapping[str, LiveActionTarget],
    ) -> SelectedLivePreview:
        """Revalidate registry targets and judge only fresh idle-loop facts.

        This path deliberately does not call the generic judge: historical
        KB matches and propagation are not authority to stop a live process.
        """
        if (
            not root.is_authoritative
            or root.session_id != session_id
            or root.pid is None
            or root.create_time is None
        ):
            return SelectedLivePreview({}, {})

        graph, _new_node_ids, _delta = self._build_or_load_graph(
            session_id, None, None
        )
        frozen = None
        try:
            frozen = self._freeze_selected_live_state(
                graph, root, targets_by_finding_id
            )
            if not frozen.snapshot_ok:
                return SelectedLivePreview({}, {})
            return self._evaluate_selected_live_targets_frozen(
                session_id=session_id,
                root=root,
                targets_by_finding_id=targets_by_finding_id,
                graph=graph,
                frozen=frozen,
            )
        finally:
            if frozen is not None and frozen.snapshot_ok:
                self._resume_confirmed_identities(frozen.suspended_identities)

    def execute_selected_live_targets(
        self,
        session_id: str,
        root: SessionRootBinding,
        targets_by_finding_id: Mapping[str, LiveActionTarget],
        expected_fingerprints_by_finding_id: Mapping[str, str],
        *,
        operation_prefix: str,
        ownership_gate: Callable[[str, LiveActionTarget], None] | None = None,
    ) -> GuardExecutionReport:
        """Atomically revalidate all targets before the first side effect."""
        if (
            not root.is_authoritative
            or root.session_id != session_id
            or root.pid is None
            or root.create_time is None
        ):
            self._raise_preview_stale(expected_fingerprints_by_finding_id)

        graph, _new_node_ids, _delta = self._build_or_load_graph(
            session_id, None, None
        )
        frozen = None
        try:
            frozen = self._freeze_selected_live_state(
                graph, root, targets_by_finding_id
            )
            if not frozen.snapshot_ok:
                self._raise_preview_stale(expected_fingerprints_by_finding_id)
            fresh = self._evaluate_selected_live_targets_frozen(
                session_id=session_id,
                root=root,
                targets_by_finding_id=targets_by_finding_id,
                graph=graph,
                frozen=frozen,
            )
            self._assert_all_live_fingerprints(
                fresh,
                targets_by_finding_id,
                expected_fingerprints_by_finding_id,
            )

            # Patterns here are persistence anchors for operation idempotency,
            # never judgment inputs. This runs only after every target passed
            # the atomic stale gate and before the first terminate call.
            for disposition in fresh.dispositions_by_finding_id.values():
                if disposition.action == "kill" and disposition.pattern_id is None:
                    disposition.pattern_id = self._ensure_kb_pattern(
                        graph, disposition, session_id
                    )
                    if disposition.pattern_id is None:
                        raise RuntimeError("live execution pattern persistence failed")

            by_pid = {observation.pid: observation for observation in frozen.observations}
            expected_create_times = _create_times_from_frozen(frozen)
            scoped_controller = _ScopedProcessController(
                self._controller,
                expected_create_times=expected_create_times,
                protected_pids={root.pid},
                resume_suspended=True,
            )
            items: list[GuardExecutionItem] = []
            for finding_id, target in sorted(targets_by_finding_id.items()):
                disposition = fresh.dispositions_by_finding_id[finding_id]
                disposition.pids = sorted(
                    (pid for pid in disposition.pids if pid != root.pid),
                    key=lambda pid: self._lineage_depth(pid, by_pid),
                    reverse=True,
                )
                if disposition.action not in {"kill", "not_killable"}:
                    items.append(
                        GuardExecutionItem.from_non_destructive(
                            finding_id, disposition
                        )
                    )
                    continue
                operation_id = f"{operation_prefix}:{finding_id}"
                if ownership_gate is not None:
                    ownership_gate(finding_id, target)
                try:
                    result = execute_disposition(
                        self._db,
                        scoped_controller,
                        disposition,
                        pattern_id=disposition.pattern_id,
                        operation_id=operation_id,
                    )
                except Exception as exc:
                    items.append(
                        GuardExecutionItem(
                            finding_id=finding_id,
                            node_id=target.node_id,
                            action=disposition.action,
                            reason_path=disposition.reason_path,
                            status="failed",
                            operation_id=operation_id,
                            pids=tuple(disposition.pids),
                            message=str(exc),
                        )
                    )
                    continue
                items.append(
                    GuardExecutionItem.from_result(
                        finding_id, disposition, result, operation_id
                    )
                )
            status = (
                "partial" if any(item.status == "failed" for item in items)
                else "complete"
            )
            return GuardExecutionReport(status=status, items=items)
        finally:
            if frozen is not None and frozen.snapshot_ok:
                self._resume_confirmed_identities(frozen.suspended_identities)

    def execute_selected(
        self,
        session_id: str,
        session_root_pid: int,
        selected_nodes_by_finding_id: Mapping[str, str],
        expected_fingerprints_by_finding_id: Mapping[str, str],
        *,
        operation_prefix: str,
    ) -> GuardExecutionReport:
        """Fresh-check and execute only the selected current dispositions."""
        fresh = self._evaluate_frozen_cycle(
            session_id,
            session_root_pid,
            selected_node_ids=set(selected_nodes_by_finding_id.values()),
        )
        self._assert_all_fingerprints(
            fresh,
            selected_nodes_by_finding_id,
            expected_fingerprints_by_finding_id,
        )

        items: list[GuardExecutionItem] = []
        scoped_controller = _ScopedProcessController(
            self._controller,
            expected_create_times=fresh.create_times_by_pid,
            protected_pids={session_root_pid},
        )
        for finding_id, node_id in sorted(selected_nodes_by_finding_id.items()):
            disposition = fresh.dispositions_by_node_id[node_id]
            if disposition.action not in {"kill", "not_killable"}:
                items.append(GuardExecutionItem.from_non_destructive(finding_id, disposition))
                continue

            if disposition.pattern_id is None and fresh.graph is not None:
                disposition.pattern_id = self._ensure_kb_pattern(
                    fresh.graph, disposition, session_id
                )
            operation_id = f"{operation_prefix}:{finding_id}"
            try:
                result = execute_disposition(
                    self._db,
                    scoped_controller,
                    disposition,
                    pattern_id=disposition.pattern_id,
                    operation_id=operation_id,
                )
            except Exception as exc:
                items.append(
                    GuardExecutionItem(
                        finding_id=finding_id,
                        node_id=disposition.node_id,
                        action=disposition.action,
                        reason_path=disposition.reason_path,
                        status="failed",
                        operation_id=operation_id,
                        pids=tuple(disposition.pids),
                        message=str(exc),
                    )
                )
                continue
            items.append(
                GuardExecutionItem.from_result(
                    finding_id, disposition, result, operation_id
                )
            )

        status = "partial" if any(item.status == "failed" for item in items) else "complete"
        return GuardExecutionReport(status=status, items=items)

    @staticmethod
    def _assert_all_fingerprints(
        fresh: FrozenEvaluation,
        selected_nodes_by_finding_id: Mapping[str, str],
        expected_fingerprints_by_finding_id: Mapping[str, str],
    ) -> None:
        for finding_id, node_id in selected_nodes_by_finding_id.items():
            disposition = fresh.dispositions_by_node_id.get(node_id)
            expected = expected_fingerprints_by_finding_id.get(finding_id)
            if disposition is None or expected is None:
                raise PreviewStaleError()
            if disposition_fingerprint(disposition) != expected:
                raise PreviewStaleError()

    def _evaluate_frozen_cycle(
        self,
        session_id: str,
        session_root_pid: int,
        *,
        selected_node_ids: set[str] | None = None,
    ) -> FrozenEvaluation:
        """Build, freeze, enrich and judge one cycle without side effects."""
        graph, new_node_ids, delta = self._build_or_load_graph(session_id, None, None)
        enrich_nodes_with_pid(graph, self._db)
        frozen = None
        try:
            frozen = freeze_and_snapshot(
                graph, session_root_pid, self._controller, self._probe
            )
            if not frozen.snapshot_ok:
                return FrozenEvaluation(
                    dispositions_by_node_id={},
                    frozen_pids=frozenset(),
                    root_pid=session_root_pid,
                    graph=graph,
                    create_times_by_pid=_create_times_from_frozen(frozen),
                )

            current_behavior_ids = _collect_current_behavior_ids(
                new_node_ids,
                frozen.inflight,
                frozen.frontier_node_ids,
                graph,
            )
            if selected_node_ids is not None:
                selected = {
                    node_id
                    for node_id in selected_node_ids
                    if node_id in graph.nodes
                    and graph.nodes[node_id].kind not in _NON_ACTION_NODE_KINDS
                }
                actual_current = set(new_node_ids)
                actual_current.update(
                    behavior.node_id
                    for behavior in frozen.inflight
                    if any(pid != session_root_pid for pid in behavior.pids)
                )
                current_behavior_ids = sorted(selected & actual_current)

            from src.engine.modeling.graph.nx_export import to_networkx  # noqa: PLC0415

            nxg = to_networkx(graph)
            fact_cache = self._get_fact_cache()
            facts = (
                fact_cache.compute_incremental(graph, delta)
                if fact_cache is not None
                else compute_structural_facts(graph, nxg=nxg)
            )
            structural_judge = StructuralJudge(facts)
            redundant_set = _load_prior_redundant_set(self._db, session_id, graph)
            propagated_closure = redundant_forward_closure(graph, redundant_set, nxg=nxg)
            kb = self._kb if self._kb is not None else KbIndex.load(self._db)
            pids_by_node_id = _index_pids(frozen.inflight, graph)
            visibility_by_node_id = _index_observation_visibility(frozen.inflight, graph)

            dispositions: dict[str, Disposition] = {}
            idx = GraphIndex(graph)
            for node_id in _order_by_resource_cost(current_behavior_ids, graph):
                disposition = self._judge_one(
                    graph=graph,
                    node_id=node_id,
                    redundant_set=redundant_set,
                    propagated_closure=propagated_closure,
                    kb=kb,
                    structural_judge=structural_judge,
                    session_id=session_id,
                    pids=pids_by_node_id.get(node_id, []),
                    visibility=visibility_by_node_id.get(node_id),
                    session_root_pid=session_root_pid,
                    nxg=nxg,
                    idx=idx,
                )
                dispositions[node_id] = self._gate_balance_batch2_disposition(
                    disposition
                )

            frozen_pids = frozenset(
                pid
                for behavior in frozen.inflight
                for pid in behavior.pids
                if pid != session_root_pid
            )
            return FrozenEvaluation(
                dispositions_by_node_id=dispositions,
                frozen_pids=frozen_pids,
                root_pid=session_root_pid,
                graph=graph,
                create_times_by_pid=_create_times_from_frozen(frozen),
            )
        finally:
            if frozen is not None and frozen.snapshot_ok:
                self._resume_confirmed_identities(frozen.suspended_identities)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _gate_balance_batch2_disposition(self, disposition: Disposition) -> Disposition:
        """Keep a detector-confirmed kill only when balance permits its scope.

        The second-batch gate is deliberately downstream of redundancy
        detection and upstream of process control.  An incomplete handoff,
        an unsafe rule result, or an unproven PID mapping always resumes the
        frozen target instead of guessing a scope.
        """

        if not self._balance_batch2 or disposition.action != "kill":
            return disposition

        handoff = self._balance_handoffs_by_node_id.get(disposition.node_id)
        if handoff is None:
            return self._resume_for_balance(
                disposition,
                decision=None,
                reason="candidate_handoff_missing",
            )

        decision = evaluate_safety_rules(handoff.contract, handoff.state)
        if not decision.allowed or decision.rule_id not in {"R2", "R3", "R4"}:
            return self._resume_for_balance(
                disposition,
                decision=decision,
                reason="strong_action_not_allowed",
            )

        if not decision.scope or any(
            member not in handoff.pids_by_member for member in decision.scope
        ):
            return self._resume_for_balance(
                disposition,
                decision=decision,
                reason="scope_pid_mapping_missing",
            )

        scope_pids = frozenset(
            pid
            for member in decision.scope
            for pid in handoff.pids_by_member[member]
        )
        if not scope_pids or not scope_pids <= set(disposition.pids):
            return self._resume_for_balance(
                disposition,
                decision=decision,
                reason="scope_pids_not_currently_actionable",
            )

        return replace(
            disposition,
            pids=sorted(scope_pids),
            balance_safety_decision=decision,
            balance_safety_reason="strong_action_allowed",
        )

    @staticmethod
    def _resume_for_balance(
        disposition: Disposition,
        *,
        decision: SafetyDecision | None,
        reason: str,
    ) -> Disposition:
        return replace(
            disposition,
            action="resume",
            balance_safety_decision=decision,
            balance_safety_reason=reason,
        )

    def _freeze_selected_live_state(
        self,
        graph: "CausalGraph",
        root: SessionRootBinding,
        targets_by_finding_id: Mapping[str, LiveActionTarget],
    ) -> FrozenState:
        assert root.pid is not None and root.create_time is not None
        requested = [(root.pid, root.create_time)]
        requested.extend(
            (target.anchor.pid, target.anchor.create_time)
            for _finding_id, target in sorted(targets_by_finding_id.items())
            if target.anchor.pid != root.pid
        )
        parts: list[FrozenState] = []
        observations_by_pid: dict[int, Any] = {}
        suspended: dict[int, float] = {}
        for requested_pid, requested_create_time in requested:
            existing = observations_by_pid.get(requested_pid)
            if existing is not None:
                if existing.create_time != requested_create_time:
                    self._resume_confirmed_identities(tuple(suspended.items()))
                    return FrozenState(graph=graph, snapshot_ok=False)
                continue
            part = freeze_and_snapshot(
                graph, requested_pid, self._controller, self._probe
            )
            if not part.snapshot_ok:
                self._resume_confirmed_identities(tuple(suspended.items()))
                return FrozenState(graph=graph, snapshot_ok=False)
            parts.append(part)
            for pid, create_time in part.suspended_identities:
                previous = suspended.get(pid)
                if previous is not None and previous != create_time:
                    self._resume_confirmed_identities(
                        tuple((*suspended.items(), *part.suspended_identities))
                    )
                    return FrozenState(graph=graph, snapshot_ok=False)
                suspended[pid] = create_time
            for observation in part.observations:
                previous = observations_by_pid.get(observation.pid)
                if previous is not None and previous.create_time != observation.create_time:
                    self._resume_confirmed_identities(tuple(suspended.items()))
                    return FrozenState(graph=graph, snapshot_ok=False)
                observations_by_pid[observation.pid] = observation
            verified = observations_by_pid.get(requested_pid)
            if verified is None or verified.create_time != requested_create_time:
                self._resume_confirmed_identities(tuple(suspended.items()))
                return FrozenState(graph=graph, snapshot_ok=False)
        return FrozenState(
            graph=graph,
            frontier_node_ids=list(parts[0].frontier_node_ids) if parts else [],
            inflight=[behavior for part in parts for behavior in part.inflight],
            observations=tuple(observations_by_pid.values()),
            suspended_identities=tuple(suspended.items()),
            snapshot_ok=bool(parts),
        )

    def _evaluate_selected_live_targets_frozen(
        self,
        *,
        session_id: str,
        root: SessionRootBinding,
        targets_by_finding_id: Mapping[str, LiveActionTarget],
        graph: "CausalGraph",
        frozen: Any,
    ) -> SelectedLivePreview:
        from src.engine.modeling.graph.nx_export import to_networkx  # noqa: PLC0415

        nxg = to_networkx(graph)
        structural_judge = StructuralJudge(
            compute_structural_facts(graph, nxg=nxg)
        )
        # FIX-D2 (Plan 14): the selected-live re-judgment is generalized from
        # "structural only" to the same three-tier short-circuit the periodic
        # guard uses (propagation -> kb_match -> structural). Build the same
        # inputs once per freeze so every tier re-checks against the frozen
        # graph + live processes, never stale history.
        redundant_set = _load_prior_redundant_set(self._db, session_id, graph)
        propagated_closure = redundant_forward_closure(
            graph, redundant_set, nxg=nxg
        )
        kb = self._kb if self._kb is not None else KbIndex.load(self._db)
        dispositions: dict[str, Disposition] = {}
        fingerprints: dict[str, str] = {}
        idx = GraphIndex(graph)
        for finding_id, target in sorted(targets_by_finding_id.items()):
            fresh_pids = self._revalidate_live_target(
                session_id=session_id,
                root=root,
                target=target,
                finding_id=finding_id,
                graph=graph,
                observations=frozen.observations,
            )
            if fresh_pids is None:
                continue
            disposition = self._judge_selected_live_target(
                graph=graph,
                session_id=session_id,
                finding_id=finding_id,
                target=target,
                pids=fresh_pids,
                root_pid=root.pid,
                structural_judge=structural_judge,
                propagated_closure=propagated_closure,
                kb=kb,
                idx=idx,
            )
            disposition = self._gate_balance_batch2_disposition(disposition)
            dispositions[finding_id] = disposition
            fingerprints[finding_id] = selected_live_fingerprint(
                finding_id=finding_id,
                session_id=session_id,
                root=root,
                target=target,
                disposition=disposition,
                observations=frozen.observations,
            )
        return SelectedLivePreview(dispositions, fingerprints)

    @classmethod
    def _assert_all_live_fingerprints(
        cls,
        fresh: SelectedLivePreview,
        targets_by_finding_id: Mapping[str, LiveActionTarget],
        expected_fingerprints_by_finding_id: Mapping[str, str],
    ) -> None:
        for finding_id in targets_by_finding_id:
            expected = expected_fingerprints_by_finding_id.get(finding_id)
            actual = fresh.fingerprints_by_finding_id.get(finding_id)
            if expected is None or actual is None or actual != expected:
                cls._raise_preview_stale(
                    expected_fingerprints_by_finding_id,
                    finding_id=finding_id,
                )

    @staticmethod
    def _raise_preview_stale(
        fingerprints: Mapping[str, str],
        *,
        finding_id: str | None = None,
    ) -> None:
        safe_finding = (finding_id or next(iter(fingerprints), "unknown"))[:12]
        _logger.info(
            "event=live_action.preview_stale finding=%s stale_field=fingerprint",
            safe_finding,
        )
        raise PreviewStaleError()

    def _revalidate_live_target(
        self,
        *,
        session_id: str,
        root: SessionRootBinding,
        target: LiveActionTarget,
        finding_id: str,
        graph: "CausalGraph",
        observations: tuple[Any, ...],
    ) -> list[int] | None:
        """Return only fresh target-subtree PIDs, or fail closed."""
        if (
            target.finding_id != finding_id
            or target.session_id != session_id
            or target.node_id not in graph.nodes
            or graph.nodes[target.node_id].session_id != session_id
            or target.root.pid != root.pid
            or target.root.create_time != root.create_time
            or target.root_generation != root.generation
            or target.root_provenance != root.provenance
        ):
            return None

        by_pid = {observation.pid: observation for observation in observations}
        frozen_root = by_pid.get(root.pid)
        if (
            frozen_root is None
            or frozen_root.create_time != root.create_time
            or target.anchor.pid == root.pid
        ):
            return None

        anchor = by_pid.get(target.anchor.pid)
        if (
            anchor is None
            or anchor.create_time != target.anchor.create_time
        ):
            return None

        node = graph.nodes[target.node_id]
        tool_name = node.entity_keys.get("tool_name")
        action_command = node.entity_keys.get("action_command")
        node_action_identity = node.entity_keys.get("action_identity")
        if not isinstance(tool_name, str) or not isinstance(action_command, str):
            return None
        anchor_argv = list(anchor.cmdline)
        if target.tool_use_id.startswith("tw:action:"):
            anchor_argv = normalize_legacy_process_argv(anchor_argv)
        if (
            not process_matches_action(
                anchor_argv,
                ToolActionIdentity(
                    tool_name=tool_name,
                    execution_mode="external",
                    command=action_command,
                    action_identity=target.action_identity,
                ),
            )
            or node_action_identity != target.action_identity
        ):
            return None

        target_identities = {
            identity.pid: identity.create_time for identity in target.subtree
        }
        if target_identities.get(target.anchor.pid) != target.anchor.create_time:
            return None
        for pid, create_time in target_identities.items():
            current = by_pid.get(pid)
            if current is None:
                continue
            if current.create_time != create_time:
                return None
            if not self._is_descendant(
                current.pid, target.anchor.pid, by_pid, include_self=True
            ):
                return None
        matched = [
            observation
            for observation in observations
            if self._is_descendant(
                observation.pid, target.anchor.pid, by_pid, include_self=True
            )
        ]
        if not any(observation.pid == target.anchor.pid for observation in matched):
            return None
        return [
            observation.pid
            for observation in sorted(
                matched,
                key=lambda item: self._lineage_depth(item.pid, by_pid),
            )
        ]

    def _judge_selected_live_target(
        self,
        *,
        graph: "CausalGraph",
        session_id: str,
        finding_id: str,
        target: LiveActionTarget,
        pids: list[int],
        root_pid: int,
        structural_judge: StructuralJudge,
        propagated_closure: set[str],
        kb: KbIndex,
        idx: GraphIndex | None = None,
    ) -> Disposition:
        """Re-judge one selected live target with the SAME three-tier,
        zero-LLM short-circuit as the periodic guard (``_judge_one``):
        propagation -> kb_match -> structural (FIX-D2, Plan 14).

        The finding must still exist and every tier re-checks against the
        frozen graph + live processes — no tier consumes stale history:
        propagation re-tests forward-closure membership, kb_match re-checks the
        chain signature against an ENABLED pattern, structural re-runs
        ``compute_structural_facts``. Any tier firing yields a kill; none
        firing yields ``resume``. The rule-7 live-process gate has already run
        in ``_revalidate_live_target`` (``pids`` are fresh, alive, non-root).
        """
        node_id = target.node_id
        safe_pids = [pid for pid in pids if pid != root_pid]
        finding_record = (
            self._db.query(RedundancyFindingRecord)
            .filter(
                RedundancyFindingRecord.id == finding_id,
                RedundancyFindingRecord.session_id == session_id,
                RedundancyFindingRecord.node_id == node_id,
            )
            .one_or_none()
        )

        def _resume() -> Disposition:
            return Disposition(
                node_id=node_id,
                action="resume",
                reason_path="none",
                visibility="L1b_process",
                pids=safe_pids,
            )

        # A selected finding that no longer exists (deleted between selection
        # and execute) is stale -> resume.
        if finding_record is None:
            return _resume()

        # Tier 1: propagation — still triggered by a confirmed-redundant node?
        if node_id in propagated_closure:
            return self._make_kill_disposition(
                graph=graph,
                node_id=node_id,
                pids=safe_pids,
                reason_path="propagation",
                idx=idx,
                visibility="L1b_process",
                session_id=session_id,
                category="idle_loop",
                decided_by="structural",
                rationale=(
                    "propagation: reachable from confirmed-redundant node(s) via trigger/dataflow"
                ),
                pattern_id=None,
                kind=None,
                session_root_pid=root_pid,
            )

        # Tier 2: kb_match — chain signature still matches an ENABLED pattern?
        signature = build_chain_signature(extract_chain(graph, node_id, idx=idx))
        pattern = _kb_match_in_flight(kb, signature)
        if pattern is not None:
            return self._make_kill_disposition(
                graph=graph,
                node_id=node_id,
                pids=safe_pids,
                reason_path="kb_match",
                visibility="L1b_process",
                session_id=session_id,
                category=pattern.pattern_class or "goal_inflation",
                decided_by="structural",
                rationale=(
                    f"kb_match: chain_signature {signature!r} matches known pattern {pattern.id!r}"
                ),
                pattern_id=pattern.id,
                kind=pattern.kind,
                chain_signature=signature,
                session_root_pid=root_pid,
            )

        # Tier 3: structural — still a provable structural REDUNDANT fact?
        verdict = structural_judge.judge_or_abstain(node_id)
        if verdict is not None and verdict.verdict == "REDUNDANT":
            return self._make_kill_disposition(
                graph=graph,
                node_id=node_id,
                pids=safe_pids,
                reason_path="structural",
                visibility="L1b_process",
                session_id=session_id,
                category=verdict.category or "idle_loop",
                decided_by="structural",
                rationale=verdict.rationale,
                pattern_id=None,
                kind=verdict.kind,
                chain_signature=signature,
                session_root_pid=root_pid,
            )

        # No tier re-confirmed the finding on the frozen graph -> resume.
        return _resume()

    @staticmethod
    def _is_descendant(
        pid: int,
        ancestor_pid: int,
        by_pid: Mapping[int, Any],
        *,
        include_self: bool = False,
    ) -> bool:
        if include_self and pid == ancestor_pid:
            return True
        current = by_pid.get(pid)
        seen: set[int] = set()
        while current is not None and current.pid not in seen:
            seen.add(current.pid)
            if current.ppid == ancestor_pid:
                return True
            current = by_pid.get(current.ppid)
        return False

    @staticmethod
    def _lineage_depth(pid: int, by_pid: Mapping[int, Any]) -> int:
        depth = 0
        current = by_pid.get(pid)
        seen: set[int] = set()
        while current is not None and current.pid not in seen:
            seen.add(current.pid)
            current = by_pid.get(current.ppid)
            if current is not None:
                depth += 1
        return depth

    def _resume_confirmed_identities(
        self, identities: tuple[tuple[int, float], ...]
    ) -> None:
        if not identities:
            return
        expected = dict(identities)
        self._controller.resume_tree(
            [pid for pid, _create_time in identities],
            expected_create_times=expected,
        )

    def _build_or_load_graph(
        self,
        session_id: str,
        new_spans: list[Any] | None,
        new_logs: list[Any] | None,
    ) -> tuple["CausalGraph", list[str], "ExtendResult | None"]:
        if self._builder is not None and (new_spans or new_logs):
            result = self._builder.extend(new_spans or [], new_logs or [])
            return result.graph, list(result.new_node_ids), result
        return load_graph(self._db, session_id), [], None

    def _get_fact_cache(self) -> IncrementalFactCache | None:
        """Return the persistent :class:`IncrementalFactCache` attached to
        ``self._builder`` (lazy-init), or ``None`` when there is no builder
        (the guard is reconstructed every cycle in ``run_live.py``, so a
        guard-local cache would be discarded every cycle — the cache MUST
        live on the builder, which persists across cycles)."""
        if self._builder is None:
            return None
        cache = getattr(self._builder, "_fact_cache", None)
        if cache is None:
            cache = IncrementalFactCache()
            self._builder._fact_cache = cache
        return cache

    def _judge_one(
        self,
        *,
        graph: "CausalGraph",
        node_id: str,
        redundant_set: set[str],
        propagated_closure: set[str],
        kb: KbIndex,
        structural_judge: StructuralJudge,
        session_id: str,
        pids: list[int],
        visibility: str | None,
        session_root_pid: int,
        nxg: Any = None,
        idx: GraphIndex | None = None,
    ) -> Disposition:
        node = graph.nodes[node_id]
        # Contract B: only ALIVE pids (per the controller's liveness check)
        # are actionable — a pid known from telemetry but already exited
        # cannot be killed. Filter here so a confirmed-redundant behavior
        # with no surviving process resolves to not_killable, not a bogus
        # kill of a dead pid. The root pid is never actionable.
        safe_pids = [
            pid for pid in pids
            if pid != session_root_pid and self._controller.is_alive(pid)
        ]

        # Contract A: visibility is the observation provenance resolved by
        # the caller (from InFlightBehavior source + node attributes) — the
        # judgment tier below NEVER overrides it, with one exception: a
        # propagation-decided behavior that has no direct process evidence
        # surfaces as L2_propagation (it was reached purely via graph
        # reachability from a confirmed-redundant node).
        vis = visibility if visibility is not None else _observation_visibility_for(node, safe_pids)

        # Tier 1: propagation. ``propagated_closure`` is the forward closure
        # of ``redundant_set`` (grown incrementally as kills are added
        # during this cycle — see the caller loop) — membership in it is,
        # by construction, identical to ``is_triggered_by_redundant(graph,
        # node_id, redundant_set)`` for every node_id actually in the graph.
        if node_id in propagated_closure:
            prop_vis = vis if safe_pids else "L2_propagation"
            return self._make_kill_disposition(
                graph=graph,
                node_id=node_id,
                pids=safe_pids,
                reason_path="propagation",
                idx=idx,
                visibility=prop_vis,
                session_id=session_id,
                category="idle_loop",
                decided_by="structural",
                rationale=(
                    "propagation: reachable from confirmed-redundant node(s) via trigger/dataflow"
                ),
                pattern_id=None,
                kind=None,
                session_root_pid=session_root_pid,
            )

        # Tier 2: KB chain-signature match.
        chain = extract_chain(graph, node_id, idx=idx)
        signature = build_chain_signature(chain)
        pattern = _kb_match_in_flight(kb, signature)
        if pattern is not None:
            return self._make_kill_disposition(
                graph=graph,
                node_id=node_id,
                pids=safe_pids,
                reason_path="kb_match",
                visibility=vis,
                session_id=session_id,
                category=pattern.pattern_class or "goal_inflation",
                decided_by="structural",
                rationale=(
                    f"kb_match: chain_signature {signature!r} matches known pattern {pattern.id!r}"
                ),
                pattern_id=pattern.id,
                kind=pattern.kind,
                chain_signature=signature,
                session_root_pid=session_root_pid,
            )

        # Tier 3: structural facts.
        verdict = structural_judge.judge_or_abstain(node_id)
        if verdict is not None and verdict.verdict == "REDUNDANT":
            return self._make_kill_disposition(
                graph=graph,
                node_id=node_id,
                pids=safe_pids,
                reason_path="structural",
                visibility=vis,
                session_id=session_id,
                category=verdict.category or "idle_loop",
                decided_by="structural",
                rationale=verdict.rationale,
                pattern_id=None,
                kind=verdict.kind,
                chain_signature=signature,
                session_root_pid=session_root_pid,
            )

        # No tier fired.
        if node.node_mode == "derived" and not safe_pids:
            return Disposition(
                node_id=node_id,
                action="undecidable",
                reason_path="none",
                visibility=vis,
                pids=safe_pids,
            )

        return Disposition(
            node_id=node_id,
            action="resume",
            reason_path="none",
            visibility=vis,
            pids=safe_pids,
        )

    def _make_kill_disposition(
        self,
        *,
        graph: "CausalGraph",
        node_id: str,
        pids: list[int],
        reason_path: str,
        visibility: str,
        session_id: str,
        category: str,
        decided_by: str,
        rationale: str,
        pattern_id: str | None,
        session_root_pid: int,
        kind: str | None,
        chain_signature: str | None = None,
        idx: GraphIndex | None = None,
    ) -> Disposition:
        node = graph.nodes[node_id]
        # Only PIDs observed in this freeze may be acted on. Historical
        # resource_usage data is deliberately not a current-state fallback.
        resolved_pids = [p for p in pids if p != session_root_pid]
        # Historical node PIDs are never current execution targets.
            # Fallback to the node's own bound pid — but honor Contract B:
            # only if it is still alive (an already-exited pid is not
            # actionable and must resolve to not_killable below).
        signature = chain_signature
        if signature is None:
            signature = build_chain_signature(extract_chain(graph, node_id, idx=idx))

        finding = RedundancyFinding(
            session_id=session_id,
            node_id=node_id,
            span_id=node.primary_span_id,
            pid=(resolved_pids[0] if resolved_pids else extract_pid(node.resource_usage)),
            category=category,
            decided_by=decided_by,
            criteria={"reason_path": reason_path, "visibility": visibility},
            evidence={
                "reason_path": reason_path,
                "visibility": visibility,
                "resolved_pids": resolved_pids,
            },
            chain_signature=signature,
            wasted_tokens=extract_wasted_tokens(node.resource_usage),
            rationale=rationale,
            kind=kind,
        )

        action = "kill" if resolved_pids else "not_killable"
        return Disposition(
            node_id=node_id,
            action=action,
            reason_path=reason_path,
            visibility=visibility,
            pids=resolved_pids,
            finding=finding,
            pattern_id=pattern_id,
        )

    def _ensure_kb_pattern(
        self, graph: "CausalGraph", disposition: Disposition, session_id: str
    ) -> str | None:
        """Upsert the confirmed-redundant chain behind *disposition* into the
        KB and return the resulting ``CausalChainPattern.id``.

        Called for propagation/structural-decided kill/not_killable
        dispositions that had no KB match yet. The chain-signature and
        category come from the disposition's finding (always present for
        kill/not_killable). Mirrors the ``upsert_chain_pattern`` call in
        ``pipeline.locate_from_db`` (nodes_to_clear / root_prompt_summary /
        chain_summary), so a chain confirmed redundant in real time becomes
        an instant ``kb_match`` next cycle.
        """
        finding = disposition.finding
        if finding is None:
            return None

        signature = finding.chain_signature

        sync_chain_pattern_contributions(
            self._db,
            source_kind="realtime_guard",
            session_id=session_id,
            source_key=disposition.node_id,
            grouped_findings={signature: [finding]},
        )

        # upsert_chain_pattern returns None (it only add/flushes); read back
        # the row by signature to obtain the FK id the outcome row needs.
        pattern = (
            self._db.query(CausalChainPattern)
            .filter(CausalChainPattern.chain_signature == signature)
            .first()
        )
        return pattern.id if pattern is not None else None

# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def disposition_fingerprint(disposition: Disposition) -> str:
    raw = {
        "node_id": disposition.node_id,
        "action": disposition.action,
        "reason_path": disposition.reason_path,
        "pids": sorted(disposition.pids),
    }
    return hashlib.sha256(
        json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def selected_live_fingerprint(
    *,
    finding_id: str,
    session_id: str,
    root: SessionRootBinding,
    target: LiveActionTarget,
    disposition: Disposition,
    observations: tuple[Any, ...],
) -> str:
    """Fingerprint every authority-bearing field of a live preview."""
    create_times = {
        observation.pid: observation.create_time for observation in observations
    }
    raw = {
        "finding_id": finding_id,
        "node_id": target.node_id,
        "session_id": session_id,
        "root": {
            "generation": root.generation,
            "pid": root.pid,
            "create_time": root.create_time,
            "provenance": root.provenance,
        },
        "tool_use_id": target.tool_use_id,
        "action_identity": target.action_identity,
        "anchor": [target.anchor.pid, target.anchor.create_time],
        "subtree": sorted(
            [pid, create_times[pid]]
            for pid in disposition.pids
            if pid in create_times
        ),
        "action": disposition.action,
        # ``reason_path`` is deliberately NOT fingerprinted (FIX-D2, Plan 14).
        # With the three-tier re-judge (propagation -> kb_match -> structural)
        # the deciding tier can legitimately shift between preview and execute
        # — e.g. the self-healing KB pattern an earlier execute writes makes a
        # later replay decide via kb_match instead of structural. That pattern
        # is only an idempotency anchor and "does not participate in this
        # judgment"; a shifted tier over the SAME node/action/pids is not a
        # stale target. Node identity, action, pids, root and action_identity
        # (all above) remain the authoritative staleness signals.
    }
    return hashlib.sha256(
        json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _observation_visibility_for(node, pids: list[int]) -> str:
    """Contract A: resolve a behavior's ``visibility`` from HOW it was
    observed (its telemetry/process provenance), independent of which
    judgment tier decides it.

    Precedence (per Contract A's bullet order — log provenance first):
    - ``L1a_log``: a log/telemetry-only node (``node_mode == "log_only"``
      or no ``primary_span_id``) — it surfaced via a log first; this holds
      even if a process was later feature-matched onto it (the point of the
      layer label is HOW it first became visible: the log arrived before
      the span/pid binding).
    - ``L1b_process``: a normal (span-backed) node anchored to an observed
      process (has attributed pids).
    - ``L3``: a span-backed node with no process observation of its own (a
      synthetic frontier/derived node with no pid). ``L2_propagation`` is
      applied by the caller only when a propagation verdict fires without
      any direct pids.
    """
    is_log_only = node.node_mode == "log_only" or not node.primary_span_id
    if is_log_only:
        return "L1a_log"
    if pids:
        return "L1b_process"
    return "L3"


def _index_observation_visibility(inflight, graph: "CausalGraph") -> dict[str, str]:
    """Build ``{node_id: visibility}`` from the frozen in-flight behaviors
    (their ``source``/``pids``) plus each node's own attributes. A behavior
    anchored to a live process (``InFlightBehavior.pids`` non-empty, i.e.
    matched via pid lineage or cmdline feature) is ``L1b_process``; a
    log_only node with no process is ``L1a_log``; everything else defers to
    :func:`_observation_visibility_for`."""
    pids_by_node = _index_pids(inflight, graph)
    index: dict[str, str] = {}
    for node_id, node in graph.nodes.items():
        if node.kind == "prompt":
            continue
        index[node_id] = _observation_visibility_for(node, pids_by_node.get(node_id, []))
    return index


def _index_pids(inflight, graph: "CausalGraph") -> dict[str, list[int]]:
    index: dict[str, list[int]] = {}
    for behavior in inflight:
        index.setdefault(behavior.node_id, [])
        for pid in behavior.pids:
            if pid not in index[behavior.node_id]:
                index[behavior.node_id].append(pid)
    return index


def _collect_current_behavior_ids(
    new_node_ids: list[str], inflight, frontier_node_ids: list[str], graph: "CausalGraph"
) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for node_id in list(new_node_ids) + [b.node_id for b in inflight] + list(frontier_node_ids):
        if node_id in seen:
            continue
        node = graph.nodes.get(node_id)
        if node is None or node.kind in _NON_ACTION_NODE_KINDS:
            continue
        seen.add(node_id)
        ordered.append(node_id)
    return ordered


def _order_by_resource_cost(node_ids: list[str], graph: "CausalGraph") -> list[str]:
    def _cost(node_id: str) -> int:
        node = graph.nodes.get(node_id)
        if node is None:
            return 0
        return node_resource_cost(node.resource_usage)

    return sorted(node_ids, key=_cost, reverse=True)


def _load_prior_redundant_set(
    db: Session,
    session_id: str,
    graph: "CausalGraph",
) -> set[str]:
    """Load only prior findings that refer to independently actionable work."""
    rows = (
        db.query(RedundancyFindingRecord)
        .filter(RedundancyFindingRecord.session_id == session_id)
        .all()
    )
    return {
        row.node_id
        for row in rows
        if (node := graph.nodes.get(row.node_id)) is not None
        and node.kind not in _NON_ACTION_NODE_KINDS
        and _allows_in_flight(row.kind)
    }


def _allows_in_flight(kind: object) -> bool:
    """Whether a finding or KB entry of *kind* may seed in-flight action.

    E-r2 names an already-finished failed first attempt: only a pre-tool
    deny of that exact identity may act on it, never a kill, a KB match or a
    propagation seed.  An unknown kind is never trusted to kill either.
    """
    try:
        return kinds.allows_in_flight(kind)
    except kinds.RedundancyKindError:
        return False


def _kb_match_in_flight(kb: KbIndex, signature: str) -> CausalChainPattern | None:
    """The KB pattern for *signature*, unless any part of it is E-r2.

    A mixed pattern has no top-level kind, so each ``nodes_to_clear`` entry
    is checked too: one E-r2 (or unknown) entry makes the whole pattern
    unusable for killing downstream work.
    """
    pattern = kb.match(signature)
    if pattern is None or not _allows_in_flight(pattern.kind):
        return None
    entries = getattr(pattern, "nodes_to_clear", None) or []
    if not all(
        _allows_in_flight(entry.get("kind"))
        for entry in entries
        if isinstance(entry, dict)
    ):
        return None
    return pattern
