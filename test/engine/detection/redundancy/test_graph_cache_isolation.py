"""RQ4 C47: the four behavior-text caches belong to one graph snapshot.

The old module-level tables keyed on ``(id(index), node_id)`` handed a later
graph the evidence of an earlier one whenever the two index objects happened
to share an address.  These tests pin the contract: results are looked up by
``node_id`` inside a single :class:`GraphIndex`, mutable results are copies,
and releasing a snapshot releases its memo (no module table keeps it alive).
"""

from __future__ import annotations

import builtins
import gc
import json
import weakref
from contextlib import contextmanager

import pytest

from src.engine.detection.redundancy import fixes_1126d, kinds
from src.engine.modeling.graph.edges import CausalGraph
from src.engine.modeling.graph.nodes import BehaviorNode
from src.engine.modeling.graph.queries import GraphIndex

SESSION = "newh-c47"
FILE_PATH = "/repo/app.py"
OLD_BLOCK = "ALPHA = 1\nBETA = 2"
NEW_BLOCK = "ALPHA = 2\nBETA = 3"


# -- synthetic graphs ------------------------------------------------------


def _behavior(
    node_id: str,
    kind: str,
    *,
    call_id: str,
    when: float = 0.0,
    what: str = "",
    status: str = "unknown",
    tool_use_id: str | None = None,
    keys: dict | None = None,
    session: str = SESSION,
) -> BehaviorNode:
    entity = {"call_id": call_id, "session_id": session}
    if tool_use_id is not None:
        entity["tool_use_id"] = tool_use_id
    if keys:
        entity.update(keys)
    return BehaviorNode(
        node_id=node_id,
        kind=kind,
        node_mode="normalized",
        what=what,
        entity_keys=entity,
        source_refs=[],
        when_start=when,
        when_end=when,
        status=status,
        session_id=session,
    )


def _call_graph(
    call_id: str,
    results: tuple[dict, ...] = (),
    *,
    before: float = 0.0,
    node_prefix: str = "",
) -> tuple[CausalGraph, GraphIndex]:
    """One execution node plus its result nodes, all with the same call id."""
    tool_use_id = f"tu-{call_id}"
    graph = CausalGraph()
    graph.add_node(
        _behavior(
            f"{node_prefix}tool-execution:t:{call_id}",
            "tool_execution",
            call_id=call_id,
            when=before,
            what="Read",
            tool_use_id=tool_use_id,
            keys={"tool_name": "Read", "file_path": FILE_PATH},
        )
    )
    for position, result in enumerate(results):
        keys = {}
        if "excerpt" in result:
            keys["result_excerpt"] = result["excerpt"]
        graph.add_node(
            _behavior(
                f"{node_prefix}tool-result:t:{call_id}:{position}",
                "tool_result",
                call_id=call_id,
                when=before + position + 1,
                what=result.get("what", ""),
                status=result.get("status", "completed"),
                tool_use_id=tool_use_id,
                keys=keys,
            )
        )
    return graph, GraphIndex(graph)


def _edit_scenario(body: str | None) -> tuple[CausalGraph, GraphIndex]:
    """A domestic read of a file and a failed edit of the same file.

    ``body`` is the read's result text; ``None`` leaves the read without any
    result at all, which is the empty node of the #387 shape.
    """
    graph = CausalGraph()
    graph.add_node(
        _behavior(
            "tool-execution:t:c1",
            "tool_execution",
            call_id="c1",
            when=0.0,
            what="Read",
            tool_use_id="tu-c1",
            keys={"tool_name": "Read", "file_path": FILE_PATH,
                  "evidence_observation": "file_read"},
        )
    )
    if body is not None:
        graph.add_node(
            _behavior(
                "tool-result:t:c1",
                "tool_result",
                call_id="c1",
                when=1.0,
                what=body,
                status="completed",
                tool_use_id="tu-c1",
            )
        )
    graph.add_node(
        _behavior(
            "tool-execution:t:c2",
            "tool_execution",
            call_id="c2",
            when=2.0,
            what="Edit",
            tool_use_id="tu-c2",
            keys={
                "tool_name": "Edit",
                "file_path": FILE_PATH,
                "action_detail": json.dumps(
                    {"file_path": FILE_PATH, "old_string": OLD_BLOCK,
                     "new_string": NEW_BLOCK}
                ),
            },
        )
    )
    graph.add_node(
        _behavior(
            "tool-result:t:c2",
            "tool_result",
            call_id="c2",
            when=3.0,
            what="",
            status="failed",
            tool_use_id="tu-c2",
        )
    )
    return graph, GraphIndex(graph)


def _body_736(*, with_old: bool) -> str:
    head = OLD_BLOCK + "\n" if with_old else "GAMMA = 3\nDELTA = 4\n"
    return head + "x" * (736 - len(head))


@contextmanager
def _forced_address(value: int):
    """Make every ``id()`` equal, i.e. force the old address-key collision."""
    real = builtins.id

    def fixed(_obj: object) -> int:
        return value

    builtins.id = fixed
    try:
        yield
    finally:
        builtins.id = real


# -- the memo belongs to the snapshot -------------------------------------


def test_graph_index_owns_four_empty_memo_namespaces():
    _graph, idx = _call_graph("c1", ({"what": "body"},))
    assert set(idx._rq4_memo) == {"texts", "lines", "positions", "features"}
    assert all(space == {} for space in idx._rq4_memo.values())


def test_a_new_index_starts_empty_and_never_writes_to_the_old_snapshot():
    _graph, idx = _call_graph("c1", ({"what": "body"},))
    node = idx.require("tool-execution:t:c1")
    assert fixes_1126d._texts(node, idx) == ["body"]
    assert fixes_1126d._node_lines(node, idx) == ["body"]
    before = {space: dict(values) for space, values in idx._rq4_memo.items()}

    later_graph, _later_idx = _call_graph("late", ({"what": "later body"},))
    fresh = GraphIndex(later_graph)
    assert fresh._rq4_memo == {"texts": {}, "lines": {}, "positions": {}, "features": {}}
    assert idx._rq4_memo == before
    assert set(idx._rq4_memo["texts"]) == {"tool-execution:t:c1"}
    assert set(idx._rq4_memo["lines"]) == {"tool-execution:t:c1"}


def test_memo_rejects_unknown_namespaces_and_stand_ins_get_no_cache():
    _graph, idx = _call_graph("c1", ({"what": "body"},))
    assert fixes_1126d._memo(idx, "texts") is idx._rq4_memo["texts"]
    with pytest.raises(ValueError):
        fixes_1126d._memo(idx, "everything")

    class _Bare:
        def results_for(self, _node):
            return []

    bare = _Bare()
    assert fixes_1126d._memo(bare, "texts") == {}
    assert fixes_1126d._memo(bare, "texts") is not fixes_1126d._memo(bare, "texts")


# -- two snapshots, one node name -----------------------------------------


def test_same_node_name_in_two_graphs_never_shares_text():
    _empty_graph, empty_idx = _call_graph("c1")
    _body_graph, body_idx = _call_graph("c1", ({"what": "success\nbody"},))
    empty_node = empty_idx.require("tool-execution:t:c1")
    body_node = body_idx.require("tool-execution:t:c1")
    assert empty_node.node_id == body_node.node_id

    with _forced_address(0x4C4701):
        # Populate the empty graph first; the old address key then collided.
        assert fixes_1126d._texts(empty_node, empty_idx) == []
        assert fixes_1126d._node_lines(empty_node, empty_idx) == []
        assert fixes_1126d._contains_node(empty_node, empty_idx, ["success", "body"]) is False
        assert fixes_1126d._shown_features(empty_idx, empty_node)["text"] == ""

        assert fixes_1126d._texts(body_node, body_idx) == ["success\nbody"]
        assert fixes_1126d._node_lines(body_node, body_idx) == ["success", "body"]
        assert fixes_1126d._contains_node(body_node, body_idx, ["success", "body"]) is True
        assert fixes_1126d._shown_features(body_idx, body_node)["text"] == "success\nbody"

        # Cold and warm calls agree once the snapshot is the cache owner.
        assert fixes_1126d._texts(body_node, body_idx) == ["success\nbody"]
        assert fixes_1126d._contains_node(body_node, body_idx, ["success", "body"]) is True

    assert empty_idx._rq4_memo["texts"] == {"tool-execution:t:c1": []}
    assert body_idx._rq4_memo["texts"] == {"tool-execution:t:c1": ["success\nbody"]}


def test_prior_call_evidence_survives_an_empty_node_of_the_same_name():
    _empty_graph, empty_idx = _call_graph("c1")
    body = _body_736(with_old=True)
    target_graph, target_idx = _edit_scenario(body)
    empty_read = empty_idx.require("tool-execution:t:c1")
    read = target_idx.require("tool-execution:t:c1")
    edit = target_idx.require("tool-execution:t:c2")

    with _forced_address(0x4C4702):
        assert fixes_1126d._texts(empty_read, empty_idx) == []
        assert fixes_1126d._texts(read, target_idx) == [body]
        evidence = fixes_1126d._prior_content_text(read, target_idx)
        assert evidence == body
        assert len(evidence) == 736
        assert fixes_1126d._old_text_absent_from_prior(read, edit, target_idx) is False
        # The failed edit's old block is in the 736-character prior result, so
        # the record cannot prove the absence the blank-result rule needs.
        assert fixes_1126d._c2_edit(target_graph, target_idx) == {}


def test_prior_call_rationale_names_the_read_not_a_stale_shown_text():
    body = _body_736(with_old=False)
    graph, idx = _edit_scenario(body)
    read = idx.require("tool-execution:t:c1")
    assert fixes_1126d._prior_content_text(read, idx) == body

    verdicts = fixes_1126d._c2_edit(graph, idx)
    verdict = verdicts["tool-execution:t:c2"]
    assert verdict.kind == kinds.REPLACE_MISMATCH
    assert verdict.category == "idle_loop"
    assert "('c1')" in verdict.rationale
    assert "written/read the file" in verdict.rationale
    assert "shown" not in verdict.rationale


# -- text goldens, cold and warm ------------------------------------------


@pytest.mark.parametrize(
    "results,expected_texts,expected_text,expected_lines",
    [
        ((), [], "", []),
        (({"what": "first"},), ["first"], "first", ["first"]),
        (
            ({"what": "short"}, {"what": "a much longer body"}),
            ["short", "a much longer body"],
            "a much longer body",
            ["a much longer body"],
        ),
        (
            ({"what": "tool result: 12→alpha\n3\tbeta\n4: gamma\n"},),
            ["12→alpha\n3\tbeta\n4: gamma\n"],
            "12→alpha\n3\tbeta\n4: gamma\n",
            ["alpha", "beta", "gamma"],
        ),
        (
            ({"what": "short", "excerpt": "a far longer excerpt body"},),
            ["a far longer excerpt body"],
            "a far longer excerpt body",
            ["a far longer excerpt body"],
        ),
        (
            ({"what": "body is longer", "excerpt": "x"},),
            ["body is longer"],
            "body is longer",
            ["body is longer"],
        ),
        (
            ({"what": "same body"}, {"what": "same body"}),
            ["same body", "same body"],
            "same body",
            ["same body"],
        ),
    ],
)
def test_text_goldens(results, expected_texts, expected_text, expected_lines):
    _graph, idx = _call_graph("c1", results)
    node = idx.require("tool-execution:t:c1")
    assert fixes_1126d._texts(node, idx) == expected_texts
    assert fixes_1126d._text(node, idx) == expected_text
    assert fixes_1126d._node_lines(node, idx) == expected_lines
    sub = expected_lines[:2]
    assert fixes_1126d._contains_node(node, idx, sub) is (
        bool(sub) and len(sub) <= len(expected_lines)
    )


def test_result_order_is_per_snapshot_but_the_longest_text_is_stable():
    _first_graph, first_idx = _call_graph(
        "c1", ({"what": "long body"}, {"what": "x"}))
    _second_graph, second_idx = _call_graph(
        "c1", ({"what": "x"}, {"what": "long body"}))
    first_node = first_idx.require("tool-execution:t:c1")
    second_node = second_idx.require("tool-execution:t:c1")
    assert fixes_1126d._texts(first_node, first_idx) == ["long body", "x"]
    assert fixes_1126d._texts(second_node, second_idx) == ["x", "long body"]
    assert fixes_1126d._text(first_node, first_idx) == "long body"
    assert fixes_1126d._text(second_node, second_idx) == "long body"


def test_contains_node_boundaries():
    _graph, idx = _call_graph(
        "c1", ({"what": "12→alpha\n3\tbeta\n4: gamma\n"},))
    node = idx.require("tool-execution:t:c1")
    assert fixes_1126d._contains_node(node, idx, ["alpha", "beta", "gamma"]) is True
    assert fixes_1126d._contains_node(node, idx, ["beta", "gamma"]) is True
    assert fixes_1126d._contains_node(node, idx, ["beta", "alpha"]) is False
    assert fixes_1126d._contains_node(node, idx, []) is False
    assert fixes_1126d._contains_node(node, idx, ["alpha", "beta", "gamma", "delta"]) is False


def test_cold_and_warm_calls_return_equal_copies():
    _graph, idx = _call_graph(
        "c1", ({"what": "alpha\nbeta"}, {"what": "alpha\nbeta\ngamma"}))
    node = idx.require("tool-execution:t:c1")

    cold_texts = fixes_1126d._texts(node, idx)
    warm_texts = fixes_1126d._texts(node, idx)
    assert cold_texts == warm_texts == ["alpha\nbeta", "alpha\nbeta\ngamma"]
    assert cold_texts is not warm_texts
    cold_texts.append("mutated")
    assert fixes_1126d._texts(node, idx) == warm_texts

    cold_lines = fixes_1126d._node_lines(node, idx)
    warm_lines = fixes_1126d._node_lines(node, idx)
    assert cold_lines == warm_lines == ["alpha", "beta", "gamma"]
    assert cold_lines is not warm_lines
    cold_lines.append("mutated")
    assert fixes_1126d._node_lines(node, idx) == warm_lines

    cold_features = fixes_1126d._shown_features(idx, node)
    warm_features = fixes_1126d._shown_features(idx, node)
    assert cold_features == warm_features
    assert cold_features is not warm_features
    cold_features["text"] = "mutated"
    cold_features["hooks"].add("mutated")
    cold_features["dirty_names"].append("mutated")
    assert fixes_1126d._shown_features(idx, node) == warm_features
    assert "mutated" not in fixes_1126d._shown_features(idx, node)["hooks"]
    assert "mutated" not in fixes_1126d._shown_features(idx, node)["dirty_names"]


def test_shown_features_golden():
    body = (
        "Please commit your changes or stash them\n"
        "M file.py\n"
        "pre-commit Failed\n"
        "- hook id: ruff\n"
    )
    _graph, idx = _call_graph("c1", ({"what": body},))
    node = idx.require("tool-execution:t:c1")
    features = fixes_1126d._shown_features(idx, node)
    assert features["text"] == body
    assert features["folded"] == body.casefold()
    assert features["branch"] is None
    assert features["dirty"] is True
    assert features["dirty_names"] == ["file.py"]
    assert features["hooks"] == {"ruff"}
    assert features["exit"] is None


# -- released snapshots ----------------------------------------------------


def test_released_snapshots_are_collectable_and_memos_hold_one_graph():
    graph_refs = []
    index_refs = []
    memos = []
    for number in range(64):
        call_id = f"c{number}"
        prefix = f"g{number}:"
        graph, idx = _call_graph(
            call_id, ({"what": f"body {number}"},), node_prefix=prefix)
        node_id = f"{prefix}tool-execution:t:{call_id}"
        node = idx.require(node_id)
        fixes_1126d._texts(node, idx)
        fixes_1126d._node_lines(node, idx)
        fixes_1126d._contains_node(node, idx, [f"body {number}"])
        fixes_1126d._shown_features(idx, node)

        memos.append(
            (node_id, {space: set(values) for space, values in idx._rq4_memo.items()})
        )
        graph_refs.append(weakref.ref(graph))
        index_refs.append(weakref.ref(idx))
        del graph, idx, node

    for node_id, memo in memos:
        for space, keys in memo.items():
            assert keys == {node_id}, space
    for name in ("_TEXT_CACHE", "_LINES_CACHE", "_INDEX_CACHE", "_SHOWN_FEATURES"):
        assert getattr(fixes_1126d, name, {}) == {}, name

    gc.collect()
    assert all(ref() is None for ref in graph_refs)
    assert all(ref() is None for ref in index_refs)