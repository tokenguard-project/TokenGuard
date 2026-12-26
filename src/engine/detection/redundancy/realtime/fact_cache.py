"""``IncrementalFactCache``: dependency-scoped incremental structural facts.

The realtime guard's judgment layer (``compute_structural_facts``) is a
PAST-ONLY, no-threshold structural analysis over the ENTIRE session graph.
Recomputing it from scratch every ``inspect_current_state`` cycle is
correct but wasteful once a session graph grows large and only 1-2 new
records arrive per cycle.

This module makes the judgment layer incremental WITHOUT changing its
output: ``IncrementalFactCache.compute_incremental`` must return, for any
graph state, EXACTLY the same ``{node_id: RedundancyVerdict}`` mapping as
calling ``compute_structural_facts(graph)`` fresh — per-node, per-verdict,
per-rationale identical. There is no tolerance for divergence; a
divergence is a correctness bug, not a tuning knob.

Why this cannot be simple append-only caching
----------------------------------------------
OTLP telemetry arrives post-hoc: a "new" record can carry an EARLIER
``when_start`` than nodes already in the graph. So a newly-arrived node
can retroactively:
- become an intervening write between two existing reads (clearing a
  previously-flagged ``repetition_read`` on the LATER read), or
- become an intervening read between two existing writes (clearing a
  previously-flagged ``verification_gap`` on the EARLIER write), or
- complete a new "round" of an existing loop region (changing
  ``idle_loop`` groupings), or
- attach/detach a feedback edge that changes ``blind_retry`` or the loop
  region topology itself.

None of this is monotonic in arrival order, so this cache does NOT do
"only look at what's new". Every non-empty delta reruns repetition_read,
verification_gap, blind_retry, zero_info_undo and zero_info_repeat over the
full graph: their barriers can cross file paths or have no path at all.
Only idle_loop uses dependency-scoped invalidation by loop region, keeping
cached verdicts for untouched regions.

Whenever the delta shape cannot be scoped with certainty, this module
falls back to a full ``compute_structural_facts(graph)`` recompute. A
conservative full-recompute fallback is always correct (just not fast),
so correctness never depends on the scoping being clever — only on the
scoping being SOUND (i.e. it may over-approximate "affected", never
under-approximate it).

NO thresholds/ratios/confidence values anywhere in this module (same
constraint as ``structural_facts.py``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.engine.detection.redundancy import kinds
from src.engine.detection.redundancy.judge import RedundancyVerdict
from src.engine.detection.redundancy.structural_facts import (
    _detect_blind_retry,
    _detect_repetition_read,
    _detect_verification_gap,
    _detect_zero_info_repeat,
    _detect_zero_info_undo,
    _loop_regions,
    _zero_info_undo_pairs,
    compute_structural_facts,
)

if TYPE_CHECKING:
    import networkx as nx

    from src.engine.modeling.graph.edges import CausalGraph
    from src.engine.modeling.graph.incremental import ExtendResult


class IncrementalFactCache:
    """Cross-cycle cache of structural facts, invalidated by dependency
    scope rather than recomputed from scratch every cycle.

    Instances are meant to live on the PERSISTENT ``IncrementalGraphBuilder``
    (one per session), not on the guard (which is reconstructed every
    cycle in ``run_live.py``) — see ``guard.py``'s ``_get_fact_cache``.
    """

    def __init__(self) -> None:
        self._facts: dict[str, RedundancyVerdict] = {}
        self._initialized = False
        self._last_changed_node_ids: frozenset[str] = frozenset()

    @property
    def last_changed_node_ids(self) -> frozenset[str]:
        return self._last_changed_node_ids

    def compute_incremental(
        self, graph: "CausalGraph", delta: "ExtendResult | None"
    ) -> dict[str, RedundancyVerdict]:
        """Return the same mapping ``compute_structural_facts(graph)``
        would, using cached scopes where sound and only recomputing the
        scopes that *delta* could have affected.

        Args:
            graph: The current FULL causal graph (already includes any
                nodes/edges from *delta*).
            delta: The ``ExtendResult`` describing what changed since the
                last call, or ``None`` when the caller has no delta
                information (e.g. the ``load_graph`` fallback path, or the
                very first call) — triggers a full recompute.
        """
        previous = dict(self._facts)
        if delta is None or not self._initialized:
            result = self._full_recompute(graph)
        elif not _delta_has_changes(delta):
            # O(1): nothing changed, cached facts are still exactly correct.
            result = dict(self._facts)
        elif not _delta_is_scopable(delta):
            # Safety fuse: node removals or any shape we can't bound with
            # certainty -> full recompute (always correct, just not fast).
            result = self._full_recompute(graph)
        else:
            result = self._scoped_recompute(graph, delta)
        self._last_changed_node_ids = frozenset(
            node_id
            for node_id in set(previous) | set(result)
            if previous.get(node_id) != result.get(node_id)
        )
        return result

    # ------------------------------------------------------------------
    # Full recompute (baseline / fallback / first call)
    # ------------------------------------------------------------------

    def _full_recompute(self, graph: "CausalGraph") -> dict[str, RedundancyVerdict]:
        facts = compute_structural_facts(graph)
        self._facts = facts
        self._initialized = True
        return dict(facts)

    # ------------------------------------------------------------------
    # Scoped recompute
    # ------------------------------------------------------------------

    def _scoped_recompute(
        self, graph: "CausalGraph", delta: "ExtendResult"
    ) -> dict[str, RedundancyVerdict]:
        from src.engine.modeling.graph.nx_export import to_networkx  # noqa: PLC0415

        nxg = to_networkx(graph)

        changed_node_ids = (
            set(delta.new_node_ids)
            | set(delta.updated_node_ids)
            | set(delta.changed_edge_endpoint_ids)
        )

        # These detectors have barriers across paths or on pathless nodes.
        # Every non-empty delta reruns them over the entire graph. The two
        # undo-pair consumers share one scan of the graph.
        read_facts = _detect_repetition_read(graph)
        proven_undo_pairs = _zero_info_undo_pairs(graph)
        verification_gap_facts = _detect_verification_gap(graph, proven_undo_pairs)
        undo_facts = _detect_zero_info_undo(graph, proven_undo_pairs)
        repeat_facts = _detect_zero_info_repeat(graph)

        # C.1 barriers include late writes to any file, beyond feedback endpoints.
        blind_retry_facts = self._recompute_blind_retry_facts(
            graph, affected=True
        )

        # --- idle_loop: scoped by loop region ------------------------------
        idle_loop_facts = self._recompute_idle_loop_facts(graph, nxg, changed_node_ids, delta)
        if any(not _is_idle_loop_recurrence_verdict(verdict)
               and all(node_id not in facts for facts in (
                   read_facts, verification_gap_facts, blind_retry_facts, undo_facts, repeat_facts
               ))
               for node_id, verdict in self._facts.items()):
            # The first-wins cache did not retain loop facts shadowed by earlier detectors.
            # Recover them when all higher-priority conclusions for a node are retracted.
            idle_loop_facts = compute_structural_facts(graph, detectors=("idle_loop",))

        merged: dict[str, RedundancyVerdict] = {}
        # Preserve the same "first detector wins" precedence as
        # compute_structural_facts: repetition_read, verification_gap,
        # blind_retry, zero_info_undo, zero_info_repeat, idle_loop.
        for source in (
            read_facts,
            verification_gap_facts,
            blind_retry_facts,
            undo_facts,
            repeat_facts,
            idle_loop_facts,
        ):
            for node_id, verdict in source.items():
                merged.setdefault(node_id, verdict)

        # Exemption: never flag prompt nodes (mirrors compute_structural_facts).
        merged = {
            node_id: verdict
            for node_id, verdict in merged.items()
            if node_id in graph.nodes and graph.nodes[node_id].kind != "prompt"
        }

        self._facts = merged
        self._initialized = True
        return dict(merged)

    def _recompute_blind_retry_facts(
        self, graph: "CausalGraph", *, affected: bool
    ) -> dict[str, RedundancyVerdict]:
        if not affected:
            return {
                node_id: verdict
                for node_id, verdict in self._facts.items()
                if node_id in graph.nodes
                and graph.nodes[node_id].kind != "prompt"
                and _is_blind_retry_verdict(verdict)
            }
        return _detect_blind_retry(graph)

    def _recompute_idle_loop_facts(
        self,
        graph: "CausalGraph",
        nxg: "nx.MultiDiGraph",
        changed_node_ids: set[str],
        delta: "ExtendResult",
    ) -> dict[str, RedundancyVerdict]:
        regions = _loop_regions(nxg)

        changed_edge_endpoints: set[str] = set(delta.changed_edge_endpoint_ids)
        for edge_id in (
            list(delta.new_edge_ids)
            + list(delta.updated_edge_ids)
            + list(delta.removed_edge_ids)
        ):
            edge = graph.edges.get(edge_id)
            if edge is not None:
                changed_edge_endpoints.add(edge.source_node_id)
                changed_edge_endpoints.add(edge.target_node_id)
        touch_set = changed_node_ids | changed_edge_endpoints

        affected_regions = [r for r in regions if r & touch_set]
        untouched_regions = [r for r in regions if not (r & touch_set)]
        untouched_region_nodes: set[str] = set()
        for r in untouched_regions:
            untouched_region_nodes |= r

        # Any node that WAS in an idle_loop-flagged cached verdict but is no
        # longer covered by ANY region (region topology changed) must not be
        # blindly trusted -> only trust cached idle_loop verdicts for nodes
        # still inside an untouched region.
        untouched_facts = {
            node_id: verdict
            for node_id, verdict in self._facts.items()
            if node_id in graph.nodes
            and graph.nodes[node_id].kind != "prompt"
            and node_id in untouched_region_nodes
            and _is_idle_loop_recurrence_verdict(verdict)
        }

        if not affected_regions:
            return untouched_facts

        recomputed = _detect_idle_loop_restricted(graph, nxg, affected_regions)
        merged = dict(untouched_facts)
        for node_id, verdict in recomputed.items():
            merged.setdefault(node_id, verdict)
        return merged


# ---------------------------------------------------------------------------
# Delta classification helpers
# ---------------------------------------------------------------------------


def _delta_has_changes(delta: "ExtendResult") -> bool:
    return bool(
        delta.new_node_ids
        or delta.updated_node_ids
        or getattr(delta, "removed_node_ids", None)
        or delta.new_edge_ids
        or delta.updated_edge_ids
        or delta.removed_edge_ids
    )


def _delta_is_scopable(delta: "ExtendResult") -> bool:
    """Safety fuse gate: is this delta shape one we can scope with
    certainty? Node removals are emitted by ``incremental.py``'s
    ``_diff_graphs`` and always require a full recompute: any
    delta shape we can't scope confidently must fall back to full
    recompute. ``removed_edge_ids`` IS scopable here (both repetition_read/
    verification_gap re-derive from the live graph, blind_retry is fully
    recomputed on every changed delta, and idle_loop re-derives
    regions from the current nxg — so an edge removal is always reflected
    by a fresh ``_loop_regions`` call plus the endpoint-based affected-scope
    check). We only refuse to scope when a node was removed outright,
    since none of the detectors below have logic for "a node disappeared".
    """
    return not getattr(delta, "removed_node_ids", None)


def _is_verdict_of(verdict: RedundancyVerdict, kind: str, legacy_prefix: str) -> bool:
    """Classify a cached verdict by its kind.

    Every verdict the current detectors produce names its kind.  The
    rationale prefix is read only for a kind-less (pre-kind) verdict, and it
    is never used to fill the kind in.
    """
    if verdict.kind is not None:
        return verdict.kind == kind
    return verdict.rationale.startswith(legacy_prefix)


def _is_blind_retry_verdict(verdict: RedundancyVerdict) -> bool:
    return _is_verdict_of(verdict, kinds.BLIND_RETRY, "structural: blind_retry")


def _is_idle_loop_recurrence_verdict(verdict: RedundancyVerdict) -> bool:
    return _is_verdict_of(verdict, kinds.IDLE_LOOP, "structural: idle_loop")


def _detect_idle_loop_restricted(
    graph: "CausalGraph", nxg: "nx.MultiDiGraph", regions: list[set[str]]
) -> dict[str, RedundancyVerdict]:
    """Run the exact ``_detect_idle_loop`` algorithm but restricted to the
    given *regions* (a subset of ``_loop_regions(nxg)``), by monkey-patching
    nothing — instead we reimplement the tiny driving loop here, delegating
    all actual logic (rounds/signatures/union-find/grouping) to the same
    helpers ``_detect_idle_loop`` uses, so behavior is provably identical
    per-region."""
    from src.engine.detection.redundancy.structural_facts import (
        _is_subsequence,
        _node_signature,
        _rounds_in_region,
    )

    facts: dict[str, RedundancyVerdict] = {}

    for region in regions:
        rounds = _rounds_in_region(graph, nxg, region)
        if len(rounds) < 2:
            continue

        signatures: list[tuple] = [
            tuple(_node_signature(graph.nodes[n]) for n in r if n in graph.nodes)
            for r in rounds
        ]

        n = len(rounds)
        parent = list(range(n))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(a: int, b: int) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[ra] = rb

        for i in range(n):
            for j in range(i + 1, n):
                si, sj = signatures[i], signatures[j]
                if si == sj:
                    _union(i, j)
                elif len(si) <= len(sj) and _is_subsequence(si, sj):
                    _union(i, j)
                elif len(sj) < len(si) and _is_subsequence(sj, si):
                    _union(i, j)

        groups: dict[int, list[int]] = {}
        for idx in range(n):
            groups.setdefault(_find(idx), []).append(idx)

        for member_idxs in groups.values():
            if len(member_idxs) < 2:
                continue
            member_idxs.sort()
            first_idx = member_idxs[0]
            baseline_signature = signatures[first_idx]

            for idx in member_idxs:
                if idx == first_idx:
                    continue

                if signatures[idx] != baseline_signature:
                    continue

                for node_id in rounds[idx]:
                    if node_id not in graph.nodes:
                        continue
                    if graph.nodes[node_id].kind == "prompt":
                        continue
                    facts[node_id] = RedundancyVerdict(
                        verdict="REDUNDANT",
                        redundant_node_ids=[node_id],
                        category="idle_loop",
                        kind=kinds.IDLE_LOOP,
                        rationale=(
                            "structural: idle_loop — isomorphic recurrence "
                            f"of round {first_idx} (no progress)"
                        ),
                    )

    return facts
