"""Graph query functions for causal analysis.

Provides four query primitives on a CausalGraph:
- why_event: trace backward via trigger edges to find root-cause paths
- counterfactual: find alternative trigger paths from roots
- root_cause: rank ancestor nodes as potential root causes
- impact: count downstream nodes reachable via outgoing trigger edges

Also provides :class:`GraphIndex`, the read-only index that redundancy
detectors build once per graph and share across detectors.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from typing import TYPE_CHECKING

from src.engine.modeling.graph.edges import CausalGraph

if TYPE_CHECKING:
    from src.engine.modeling.graph.edges import CausalEdge
    from src.engine.modeling.graph.nodes import BehaviorNode

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _trigger_in_edges(
    graph: CausalGraph, node_id: str, min_confidence: float = 0.0
) -> list:
    """Incoming trigger edges for *node_id* meeting the confidence threshold.

    Args:
        graph: The causal graph.
        node_id: Target node identifier.
        min_confidence: Minimum edge confidence (inclusive).  Weak causal
            edges below the threshold are excluded from the result.
    """
    return [
        e for e in graph.in_edges_of(node_id)
        if e.edge_type == "trigger" and e.confidence >= min_confidence
    ]


def _trigger_out_edges(
    graph: CausalGraph, node_id: str, min_confidence: float = 0.0
) -> list:
    """Outgoing trigger edges for *node_id* meeting the confidence threshold.

    Args:
        graph: The causal graph.
        node_id: Source node identifier.
        min_confidence: Minimum edge confidence (inclusive).
    """
    return [
        e for e in graph.out_edges_of(node_id)
        if e.edge_type == "trigger" and e.confidence >= min_confidence
    ]


def _dfs_backward_trigger(
    graph: CausalGraph,
    node_id: str,
    min_confidence: float = 0.0,
    max_depth: int | None = None,
    max_paths: int | None = 1000,
) -> tuple[list[list[str]], bool]:
    """DFS backward along trigger edges, returning paths to frontier nodes.

    Returns each path as [frontier, ..., node_id] in causal order (root first).

    Both ``max_depth`` and ``max_paths`` are enforced DURING traversal (not
    as a post-hoc filter), so a node with high trigger fan-in cannot cause
    combinatorial (O(k^d)) path enumeration:

    - ``max_depth`` stops recursion once the path length (in edges) reaches
      the limit — any node still having unexplored incoming trigger edges
      at that depth is returned as a truncated path (best-effort frontier).
    - ``max_paths`` is a hard cap on the total number of paths collected;
      once reached, traversal stops early.

    Args:
        min_confidence: Edges with confidence below this threshold are skipped.
        max_depth: Maximum path length in edges.  ``None`` means unbounded
            depth (only the ``max_paths`` cap applies).
        max_paths: Maximum number of paths to collect.  ``None`` means
            unbounded (only the ``max_depth`` cap applies, if set).

    Returns:
        A tuple ``(paths, truncated)`` where ``truncated`` is True if the
        ``max_paths`` cap was hit before traversal naturally completed
        (i.e. the result may be an incomplete set of paths).
    """
    paths: list[list[str]] = []
    truncated = False

    def _cap_hit() -> bool:
        return max_paths is not None and len(paths) >= max_paths

    def _dfs(current: str, path: list[str]) -> None:
        nonlocal truncated
        if _cap_hit():
            truncated = True
            return
        depth = len(path) - 1  # edges traversed so far
        incoming = _trigger_in_edges(graph, current, min_confidence=min_confidence)
        if not incoming or (max_depth is not None and depth >= max_depth):
            # Reached a frontier node, or hit the depth cap — either way,
            # stop recursing and record the path built so far.
            paths.append(list(reversed(path)))
            return
        for edge in incoming:
            if _cap_hit():
                truncated = True
                return
            prev = edge.source_node_id
            if prev not in path:
                path.append(prev)
                _dfs(prev, path)
                path.pop()

    _dfs(node_id, [node_id])
    return paths, truncated


def _dfs_forward_trigger(
    graph: CausalGraph,
    node_id: str,
    min_confidence: float = 0.0,
) -> set[str]:
    """DFS forward along trigger edges, returning all reachable node ids.

    Args:
        min_confidence: Edges with confidence below this threshold are skipped.
    """
    visited: set[str] = set()
    stack = [node_id]
    while stack:
        current = stack.pop()
        if current in visited:
            continue
        visited.add(current)
        for edge in _trigger_out_edges(graph, current, min_confidence=min_confidence):
            if edge.target_node_id not in visited:
                stack.append(edge.target_node_id)
    visited.discard(node_id)  # Do not count self.
    return visited


# ---------------------------------------------------------------------------
# Public query API
# ---------------------------------------------------------------------------


def why_event(
    graph: CausalGraph,
    node_id: str,
    max_depth: int = 10,
    min_confidence: float = 0.0,
    max_paths: int = 1000,
    return_truncated: bool = False,
) -> list[list[str]] | tuple[list[list[str]], bool]:
    """Trace backward via trigger edges to find root-cause paths.

    ONLY traverses ``edge_type="trigger"`` — never contains, dataflow, or
    feedback.  Returns all causal paths from frontier nodes (nodes with no
    incoming trigger edges) to *node_id*.

    ``max_depth`` and ``max_paths`` are both enforced DURING traversal, so a
    node with high trigger fan-in (many parallel predecessor chains) cannot
    trigger combinatorial path enumeration — traversal stops as soon as
    either cap is hit, rather than building the full path set and filtering
    afterward.

    Args:
        graph: The causal graph to query.
        node_id: Symptom node to start backtracking from.
        max_depth: Maximum path length (edges).  Recursion stops once a
            path reaches this length; the (possibly non-root) node reached
            at that point is returned as the path's start.
        min_confidence: Minimum edge confidence (inclusive).  Edges below
            this threshold are excluded from traversal.
        max_paths: Hard cap on the number of paths collected.  Default 1000
            guards against pathological fan-in graphs.  Pass a larger value
            (or ``float("inf")``-like large int) to widen the search.
        return_truncated: If True, return a ``(paths, truncated)`` tuple
            instead of just ``paths``.  Defaults to False to preserve the
            existing return type for current callers.

    Raises:
        KeyError: If *node_id* is not in the graph.

    Returns:
        List of paths; each path is ``[root_id, ..., node_id]`` in causal
        order.  Returns ``[]`` if no trigger path reaches the node.  If
        ``return_truncated`` is True, returns ``(paths, truncated)`` where
        ``truncated`` is True when the ``max_paths`` cap was hit and the
        result may be an incomplete set of paths.
    """
    if node_id not in graph.nodes:
        raise KeyError(f"Node {node_id!r} not in graph")
    paths, truncated = _dfs_backward_trigger(
        graph,
        node_id,
        min_confidence=min_confidence,
        max_depth=max_depth,
        max_paths=max_paths,
    )
    if return_truncated:
        return paths, truncated
    return paths


def counterfactual(
    graph: CausalGraph,
    node_id: str,
    min_confidence: float = 0.0,
    max_depth: int | None = None,
    max_paths: int = 1000,
) -> list[list[str]]:
    """Find alternative trigger paths from roots to *node_id*.

    For each direct trigger predecessor of *node_id*, traces backward to
    its own root cause.  If *node_id* has multiple incoming trigger edges,
    each predecessor represents a distinct causal pathway --- the
    counterfactual is: "if predecessor A had not fired, would predecessor B
    still have triggered this event?"

    Args:
        min_confidence: Edges with confidence below this threshold are skipped.
        max_depth: Maximum path length (edges) for each predecessor's
            backward search.  ``None`` (default) preserves prior unbounded
            depth behavior; the ``max_paths`` cap still applies per
            predecessor to guard against fan-in explosion.
        max_paths: Hard cap on the number of paths collected PER predecessor
            (not overall).  Default 1000 guards against pathological fan-in.

    Raises:
        KeyError: If *node_id* is not in the graph.

    Returns:
        All trigger paths from roots to the immediate predecessors of
        *node_id*.  Each path ends with the predecessor (not *node_id*
        itself), so each returned path is ``[root_id, ..., predecessor_id]``.
    """
    if node_id not in graph.nodes:
        raise KeyError(f"Node {node_id!r} not in graph")

    all_paths: list[list[str]] = []
    for edge in _trigger_in_edges(graph, node_id, min_confidence=min_confidence):
        pred = edge.source_node_id
        pred_paths, _truncated = _dfs_backward_trigger(
            graph,
            pred,
            min_confidence=min_confidence,
            max_depth=max_depth,
            max_paths=max_paths,
        )
        all_paths.extend(pred_paths)
    return all_paths


def root_cause(
    graph: CausalGraph,
    node_id: str,
    max_depth: int = 10,
    min_confidence: float = 0.0,
) -> list[tuple[str, int, int]]:
    """Rank ancestor nodes as potential root causes for *node_id*.

    Finds all ancestors reachable by traversing backward along trigger
    edges from *node_id*.  Ranks each candidate by:

    1. **in_degree** (ascending) — total incoming edges of any type.
       Lower in_degree = more root-like.
    2. **downstream_count** (descending) — nodes reachable via forward
       trigger-edge traversal.  Higher count = broader impact.

    Args:
        max_depth: Maximum traversal depth for backward search.
        min_confidence: Edges with confidence below this threshold are skipped.

    Raises:
        KeyError: If *node_id* is not in the graph.

    Returns:
        Sorted list of ``(node_id, in_degree, downstream_count)`` tuples.
        The most likely root cause appears first.
    """
    if node_id not in graph.nodes:
        raise KeyError(f"Node {node_id!r} not in graph")

    # Collect all ancestors reachable via backward trigger traversal.
    ancestors: set[str] = set()
    stack = [(node_id, 0)]
    while stack:
        current, depth = stack.pop()
        if depth >= max_depth:
            continue
        for edge in _trigger_in_edges(graph, current, min_confidence=min_confidence):
            prev = edge.source_node_id
            if prev not in ancestors:
                ancestors.add(prev)
                stack.append((prev, depth + 1))

    # For each ancestor, compute in_degree (all edge types) and
    # downstream_count (nodes reachable via forward trigger edges).
    candidates: list[tuple[str, int, int]] = []
    for anc_id in ancestors:
        in_deg = len(graph.in_edges_of(anc_id))
        downstream = len(_dfs_forward_trigger(graph, anc_id, min_confidence=min_confidence))
        candidates.append((anc_id, in_deg, downstream))

    # Sort: in_degree ASC, downstream_count DESC.
    candidates.sort(key=lambda x: (x[1], -x[2]))
    return candidates


def impact(
    graph: CausalGraph,
    node_id: str,
    min_confidence: float = 0.0,
) -> int:
    """Count downstream nodes reachable via outgoing trigger edges.

    Performs a forward DFS along ``edge_type="trigger"`` edges and returns
    the total number of distinct nodes reachable (not counting *node_id*
    itself).

    Args:
        graph: The causal graph to query.
        node_id: The node to measure impact from.
        min_confidence: Edges with confidence below this threshold are skipped.

    Raises:
        KeyError: If *node_id* is not in the graph.

    Returns:
        Number of downstream nodes.  0 if the node has no outgoing trigger
        edges above the confidence threshold.
    """
    if node_id not in graph.nodes:
        raise KeyError(f"Node {node_id!r} not in graph")
    return len(_dfs_forward_trigger(graph, node_id, min_confidence=min_confidence))


# ---------------------------------------------------------------------------
# Shared read-only index
# ---------------------------------------------------------------------------


def tool_use_id(node: "BehaviorNode") -> str:
    """The ``tool_use_id`` carried by *node*, or the empty string."""
    return str((node.entity_keys or {}).get("tool_use_id") or "")


def _node_file_path(node: "BehaviorNode") -> str | None:
    """``file_path``/``notebook_path`` as the caller's precondition path."""
    keys = node.entity_keys or {}
    value = keys.get("file_path") or keys.get("notebook_path")
    return str(value).replace("\\", "/") if value else None


def _file_basename(path: str) -> str:
    """Last path segment, treating backslashes as separators, case-folded."""
    return path.replace("\\", "/").rsplit("/", 1)[-1].casefold()


class _ExecutionIntervals:
    """Static max-end tree over execution intervals.

    An execution meets ``[start, end]`` when its start is at or before
    *end* and its end time (``call_execution_ended_at``; open when missing
    or unreadable, or whatever *ended_of* returns) is above *start*.  That
    is the time part of the caller's ``_changes_state_between``; the caller
    still applies its other tests.
    """

    def __init__(self, nodes, ended_of=None) -> None:
        entries: list[tuple[float, str, float, "BehaviorNode"]] = []
        for node in nodes:
            if ended_of is None:
                keys = node.entity_keys or {}
                try:
                    ended = float(keys["call_execution_ended_at"])
                except (KeyError, TypeError, ValueError):
                    ended = float("inf")
            else:
                ended = ended_of(node)
            if ended != ended:
                continue
            started = node.when_start
            if started != started:
                started = float("-inf")
            entries.append((started, node.node_id, ended, node))
        entries.sort(key=lambda entry: (entry[0], entry[1]))
        self._nodes = [entry[3] for entry in entries]
        self._starts = [entry[0] for entry in entries]
        self._ends = [entry[2] for entry in entries]
        size = 1
        while size < len(entries):
            size <<= 1
        self._size = size
        self._max_end = [float("-inf")] * (2 * size)
        self._max_end[size:size + len(entries)] = self._ends
        for index in range(size - 1, 0, -1):
            self._max_end[index] = max(
                self._max_end[2 * index], self._max_end[2 * index + 1]
            )

    def query(self, start: float, end: float) -> tuple:
        if start != start:
            return ()
        if end != end:
            end = float("inf")
        limit = bisect_right(self._starts, end)
        found: list[int] = []
        stack = [(1, 0, self._size)] if limit else []
        while stack:
            index, left, right = stack.pop()
            if left >= limit or self._max_end[index] <= start:
                continue
            if right - left == 1:
                found.append(left)
                continue
            middle = (left + right) // 2
            stack.append((2 * index + 1, middle, right))
            stack.append((2 * index, left, middle))
        found.sort()
        return tuple(self._nodes[position] for position in found)


class GraphIndex:
    """Read-only lookup tables built once from one :class:`CausalGraph`.

    Detectors receive the same instance instead of walking ``graph.nodes``
    again.  Nodes and edges are exposed only through the named enumeration
    methods below; keyed lookups go straight to the graph.
    """

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph
        self._all_nodes = tuple(graph.nodes.values())
        self._nodes_by_kind: dict[str, list] = {}
        self._lifecycles: dict[tuple[str, str], list] = {}
        self._results_by_call: dict[tuple[str, str], list] = {}
        self._nodes_by_time: list[tuple[float, int]] | None = None
        self._nodes_by_kind_time: dict[
            str, tuple[list[tuple[float, int]], list[float]]
        ] = {}
        self._node_positions: dict[str, int] | None = None
        self._executions_by_tool_use_id: dict[str, "BehaviorNode"] | None = None
        self._results_by_tool_use_id: dict[str, tuple] | None = None
        self._first_executions_by_tool_use_id: dict[str, "BehaviorNode"] | None = None
        self._kind_filtered_times: dict[
            tuple[str, str], tuple[list[tuple[float, int]], list[float]]
        ] = {}
        self._kind_filtered_basename_times: dict[
            tuple[str, str], dict[str, tuple[list[tuple[float, int]], list[float]]]
        ] = {}
        self._kind_value_times: dict[
            tuple[str, str], dict[str, tuple[list[tuple[float, int]], list[float]]]
        ] = {}
        self._execution_intervals: _ExecutionIntervals | None = None
        self._protocol_executions: dict[str, tuple] = {}
        self._protocol_execution_positions: dict[str, dict[str, int]] = {}
        self._protocol_results: dict[str, dict[str, tuple]] = {}
        self._memo: dict[object, object] = {}
        # RQ4 C47: the four behavior-text tables used by fixes_1126d live on
        # this immutable snapshot, one mapping per namespace, so two graphs
        # that reuse a node id can never hand each other their evidence.
        self._rq4_memo: dict[str, dict[str, object]] = {
            "texts": {},
            "lines": {},
            "positions": {},
            "features": {},
        }
        for node in self._all_nodes:
            self._nodes_by_kind.setdefault(node.kind, []).append(node)
            call_id = tool_use_id(node)
            if call_id:
                self._lifecycles.setdefault(
                    (str(node.session_id or ""), call_id), []
                ).append(node)
            if node.kind == "tool_result":
                self._results_by_call.setdefault(
                    (str(node.session_id or ""), call_id), []
                ).append(node)

    def node(self, node_id: str, default=None) -> "BehaviorNode | None":
        return self._graph.nodes.get(node_id, default)

    def require(self, node_id: str) -> "BehaviorNode":
        return self._graph.nodes[node_id]

    def has_node(self, node_id: str) -> bool:
        return node_id in self._graph.nodes

    def node_count(self) -> int:
        return len(self._graph.nodes)

    def edge(self, edge_id: str) -> "CausalEdge":
        return self._graph.edges[edge_id]

    def has_edge(self, edge_id: str) -> bool:
        return edge_id in self._graph.edges

    def in_edges(self, node_id: str) -> list:
        return self._graph.in_edges_of(node_id)

    def out_edges(self, node_id: str) -> list:
        return self._graph.out_edges_of(node_id)

    def nodes_of_kind(self, *kinds: str) -> tuple:
        if not kinds:
            raise ValueError("nodes_of_kind requires at least one kind")
        if len(kinds) == 1:
            return tuple(self._nodes_by_kind.get(kinds[0], ()))
        wanted = set(kinds)
        return tuple(node for node in self._all_nodes if node.kind in wanted)

    def all_nodes(self) -> tuple:
        return self._all_nodes

    def all_edges(self) -> tuple:
        return tuple(self._graph.edges.values())

    def nodes_of_kind_with(self, kind: str, node_id: str) -> tuple:
        """Nodes of *kind* plus *node_id*, in graph insertion order."""
        if self._node_positions is None:
            self._node_positions = {
                node.node_id: position for position, node in enumerate(self._all_nodes)
            }
        nodes = self._nodes_by_kind.get(kind, ())
        position = self._node_positions.get(node_id)
        if position is None or self._all_nodes[position].kind == kind:
            return tuple(nodes)
        offset = bisect_left(nodes, position, key=lambda node: self._node_positions[node.node_id])
        return (*nodes[:offset], self._all_nodes[position], *nodes[offset:])

    def executions_by_tool_use_id(self) -> dict[str, "BehaviorNode"]:
        """Execution by call id; the last inserted node wins across sessions."""
        if self._executions_by_tool_use_id is None:
            self._executions_by_tool_use_id = {
                tool_use_id(node): node
                for node in self._nodes_by_kind.get("tool_execution", ())
                if tool_use_id(node)
            }
        return self._executions_by_tool_use_id

    def results_by_tool_use_id(self) -> dict[str, tuple]:
        """All results by call id, across sessions, in graph insertion order."""
        if self._results_by_tool_use_id is None:
            grouped: dict[str, list] = {}
            for node in self._nodes_by_kind.get("tool_result", ()):
                grouped.setdefault(tool_use_id(node), []).append(node)
            self._results_by_tool_use_id = {
                key: tuple(nodes) for key, nodes in grouped.items()
            }
        return self._results_by_tool_use_id

    def first_execution_by_tool_use_id(self) -> dict[str, "BehaviorNode"]:
        """First inserted execution per call id, across sessions."""
        if self._first_executions_by_tool_use_id is None:
            table: dict[str, "BehaviorNode"] = {}
            for node in self._nodes_by_kind.get("tool_execution", ()):
                table.setdefault(tool_use_id(node), node)
            self._first_executions_by_tool_use_id = table
        return self._first_executions_by_tool_use_id

    def protocol_executions(self, protocol: str) -> tuple:
        """Executions carrying *protocol*, ordered by ``(when_start, node_id)``."""
        executions = self._protocol_executions.get(protocol)
        if executions is None:
            executions = tuple(sorted(
                (node for node in self._nodes_by_kind.get("tool_execution", ())
                 if (node.entity_keys or {}).get("evidence_protocol") == protocol),
                key=lambda node: (node.when_start, node.node_id),
            ))
            self._protocol_executions[protocol] = executions
        return executions

    def uses_protocol_executions(self, protocol: str, executions) -> bool:
        """Whether *executions* is this graph's cached protocol list."""
        return self._protocol_executions.get(protocol) is executions

    def protocol_execution_positions(self, protocol: str) -> dict[str, int]:
        """Each node's position in :meth:`protocol_executions`."""
        positions = self._protocol_execution_positions.get(protocol)
        if positions is None:
            positions = {
                node.node_id: position
                for position, node in enumerate(self.protocol_executions(protocol))
            }
            self._protocol_execution_positions[protocol] = positions
        return positions

    def protocol_results(self, protocol: str) -> dict[str, tuple]:
        """Results carrying *protocol*, grouped by call id, in graph order."""
        results = self._protocol_results.get(protocol)
        if results is None:
            grouped: dict[str, list] = {}
            for node in self._nodes_by_kind.get("tool_result", ()):
                if (node.entity_keys or {}).get("evidence_protocol") == protocol:
                    grouped.setdefault(tool_use_id(node), []).append(node)
            results = {key: tuple(nodes) for key, nodes in grouped.items()}
            self._protocol_results[protocol] = results
        return results

    def memo(self, key: object, build):
        """Build a caller-owned table at most once for this graph."""
        if key not in self._memo:
            self._memo[key] = build()
        return self._memo[key]

    def nodes_between(self, start: float, end: float) -> tuple:
        """Nodes in the open time interval, in graph insertion order."""
        if not start < end:
            return ()
        if self._nodes_by_time is None:
            self._nodes_by_time = sorted(
                (node.when_start, position)
                for position, node in enumerate(self._all_nodes)
                if node.when_start == node.when_start
            )
        first = bisect_right(self._nodes_by_time, start, key=lambda item: item[0])
        last = bisect_left(self._nodes_by_time, end, key=lambda item: item[0])
        positions = sorted(position for _, position in self._nodes_by_time[first:last])
        return tuple(self._all_nodes[position] for position in positions)

    def nodes_within(self, start: float, end: float) -> tuple:
        """Nodes in the closed time interval, in graph insertion order.

        ``start > end`` or a NaN endpoint leaves nothing, as the caller's
        ``start <= when_start <= end`` comparison does.
        """
        if not start <= end:
            return ()
        if self._nodes_by_time is None:
            self._nodes_by_time = sorted(
                (node.when_start, position)
                for position, node in enumerate(self._all_nodes)
                if node.when_start == node.when_start
            )
        first = bisect_left(self._nodes_by_time, start, key=lambda item: item[0])
        last = bisect_right(self._nodes_by_time, end, key=lambda item: item[0])
        positions = sorted(position for _, position in self._nodes_by_time[first:last])
        return tuple(self._all_nodes[position] for position in positions)

    def _kind_time_table(
        self, kind: str,
    ) -> tuple[list[tuple[float, int]], list[float]]:
        table = self._nodes_by_kind_time.get(kind)
        if table is None:
            entries = sorted(
                (node.when_start, position)
                for position, node in enumerate(self._all_nodes)
                if node.kind == kind and node.when_start == node.when_start
            )
            table = (entries, [entry[0] for entry in entries])
            self._nodes_by_kind_time[kind] = table
        return table

    def nodes_of_kind_before(
        self, kind: str, end: float, *, session: str | None = None,
    ) -> tuple:
        """Nodes of *kind* before *end*, in graph insertion order."""
        if end != end:
            return ()
        entries, times = self._kind_time_table(kind)
        last = bisect_left(times, end)
        wanted = None if session is None else str(session or "")
        positions = sorted(
            position for _, position in entries[:last]
            if wanted is None
            or str(self._all_nodes[position].session_id or "") == wanted
        )
        return tuple(self._all_nodes[position] for position in positions)

    def _kind_filtered_time_table(
        self, kind: str, label: str, predicate,
    ) -> tuple[list[tuple[float, int]], list[float]]:
        key = (kind, label)
        table = self._kind_filtered_times.get(key)
        if table is None:
            entries = sorted(
                (node.when_start, position)
                for position, node in enumerate(self._all_nodes)
                if node.kind == kind
                and node.when_start == node.when_start
                and predicate(node)
            )
            table = (entries, [entry[0] for entry in entries])
            self._kind_filtered_times[key] = table
        return table

    def _kind_filtered_basename_tables(
        self, kind: str, label: str, predicate,
    ) -> dict[str, tuple[list[tuple[float, int]], list[float]]]:
        key = (kind, label)
        tables = self._kind_filtered_basename_times.get(key)
        if tables is None:
            grouped: dict[str, list[tuple[float, int]]] = {}
            for position, node in enumerate(self._all_nodes):
                if node.kind != kind or node.when_start != node.when_start:
                    continue
                if predicate is not None and not predicate(node):
                    continue
                path = _node_file_path(node)
                if path is None:
                    continue
                grouped.setdefault(_file_basename(path), []).append(
                    (node.when_start, position)
                )
            tables = {}
            for name, entries in grouped.items():
                entries.sort()
                tables[name] = (entries, [entry[0] for entry in entries])
            self._kind_filtered_basename_times[key] = tables
        return tables

    def _entries_to_nodes(self, entries, session: str | None) -> tuple:
        wanted = None if session is None else str(session or "")
        positions = sorted(
            position for _, position in entries
            if wanted is None
            or str(self._all_nodes[position].session_id or "") == wanted
        )
        return tuple(self._all_nodes[position] for position in positions)

    def nodes_of_kind_before_matching(
        self, kind: str, label: str, predicate, end: float,
        *, session: str | None = None,
    ) -> tuple:
        """Kind nodes matching *predicate* before *end*, in graph order.

        *label* names the query-independent predicate, so its filtered time
        table is built once per graph.
        """
        if end != end:
            return ()
        entries, times = self._kind_filtered_time_table(kind, label, predicate)
        last = bisect_left(times, end)
        return self._entries_to_nodes(entries[:last], session)

    def nodes_of_kind_between_matching(
        self, kind: str, label: str, predicate, start: float, end: float,
        *, session: str | None = None,
    ) -> tuple:
        """Kind nodes matching *predicate* in the open interval, graph order."""
        if not start < end:
            return ()
        entries, times = self._kind_filtered_time_table(kind, label, predicate)
        first = bisect_right(times, start)
        last = bisect_left(times, end)
        return self._entries_to_nodes(entries[first:last], session)

    def nodes_of_kind_before_matching_basename(
        self, kind: str, label: str, predicate, path: str, end: float,
        *, session: str | None = None,
    ) -> tuple:
        """Kind nodes matching *predicate* with *path*'s basename before *end*.

        A superset of ``may_be_same_file``: that predicate only matches paths
        with the same case-folded last segment.  Callers still apply it.
        """
        if end != end:
            return ()
        tables = self._kind_filtered_basename_tables(kind, label, predicate)
        table = tables.get(_file_basename(path))
        if table is None:
            return ()
        entries, times = table
        last = bisect_left(times, end)
        return self._entries_to_nodes(entries[:last], session)

    def nodes_of_kind_between_matching_basename(
        self, kind: str, label: str, predicate, path: str, start: float, end: float,
        *, session: str | None = None,
    ) -> tuple:
        """Kind nodes matching *predicate* with *path*'s basename between times.

        A superset of ``may_be_same_file`` for the same reason as
        :meth:`nodes_of_kind_before_matching_basename`; callers still apply it.
        """
        if not start < end:
            return ()
        tables = self._kind_filtered_basename_tables(kind, label, predicate)
        table = tables.get(_file_basename(path))
        if table is None:
            return ()
        entries, times = table
        first = bisect_right(times, start)
        last = bisect_left(times, end)
        return self._entries_to_nodes(entries[first:last], session)

    def _kind_value_tables(
        self, kind: str, label: str, predicate, values_of,
    ) -> dict[str, tuple[list[tuple[float, int]], list[float]]]:
        key = (kind, label)
        tables = self._kind_value_times.get(key)
        if tables is None:
            grouped: dict[str, list[tuple[float, int]]] = {}
            for position, node in enumerate(self._all_nodes):
                if node.kind != kind or node.when_start != node.when_start:
                    continue
                if predicate is not None and not predicate(node):
                    continue
                for value in values_of(node):
                    if value:
                        grouped.setdefault(value, []).append(
                            (node.when_start, position)
                        )
            tables = {}
            for value, entries in grouped.items():
                entries.sort()
                tables[value] = (entries, [entry[0] for entry in entries])
            self._kind_value_times[key] = tables
        return tables

    def nodes_of_kind_before_matching_value(
        self, kind: str, label: str, predicate, values_of, value: str,
        end: float, *, session: str | None = None,
    ) -> tuple:
        """Kind nodes carrying *value* among ``values_of`` before *end*.

        *label* names the query-independent ``predicate``/``values_of`` pair,
        so its table is built once per graph.
        """
        if end != end:
            return ()
        table = self._kind_value_tables(kind, label, predicate, values_of).get(
            value)
        if table is None:
            return ()
        entries, times = table
        last = bisect_left(times, end)
        return self._entries_to_nodes(entries[:last], session)

    def executions_intersecting(self, start: float, end: float) -> tuple:
        """Protocol executions whose time span meets ``[start, end]``.

        ``when_start <= end`` and ``call_execution_ended_at > start``; a
        missing or unreadable end is open-ended, and a NaN end never meets
        an interval, as in the caller's ``_changes_state_between``.
        """
        if self._execution_intervals is None:
            self._execution_intervals = _ExecutionIntervals(
                node for node in self._nodes_by_kind.get("tool_execution", ())
                if (node.entity_keys or {}).get("evidence_protocol") == "rq1-v1"
            )
        return self._execution_intervals.query(start, end)

    def executions_meeting(
        self, label: str, nodes, ended_of, start: float, end: float,
    ) -> tuple:
        """Nodes among *nodes* whose execution span meets ``[start, end]``.

        ``when_start <= end`` and ``ended_of(node) > start``; a NaN end
        never meets an interval and a NaN start meets nothing, as in
        :meth:`executions_intersecting`.  *label* names the (nodes,
        ended_of) pair, so the max-end tree is built once per graph.  The
        result keeps the tree's ``(when_start, node_id)`` order; callers
        that need graph order re-sort it.
        """
        index = self.memo(
            ("execution-intervals", label),
            lambda: _ExecutionIntervals(nodes, ended_of=ended_of),
        )
        return index.query(start, end)

    def lifecycles(self) -> dict[tuple[str, str], list]:
        return self._lifecycles

    def lifecycle(self, session_id: str, tool_use_id: str) -> list:
        return self._lifecycles.get((str(session_id or ""), tool_use_id), [])

    def results_for(self, call) -> list:
        return self._results_by_call.get(
            (str(call.session_id or ""), tool_use_id(call)), []
        )
