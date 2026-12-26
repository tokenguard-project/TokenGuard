"""Equivalence, isolation, and scaling tests for isolated direct projections."""

from __future__ import annotations

import gc
import json
import time
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.modeling.graph.direct_agent import DirectAgentGraphBuilder
from src.engine.modeling.graph.events import AgentEvent
from src.engine.modeling.observation.records import PendingCall, TraceBundle


TRACE_ID = "incremental-projection"


def _call(
    call_id: str,
    tool: str,
    arguments: dict,
    *,
    index: int = 0,
    batch_id: str | None = None,
) -> PendingCall:
    return PendingCall(
        trace_id=TRACE_ID,
        call_id=call_id,
        original_call_id=f"raw-{call_id}",
        message_index=index,
        call_index=0,
        tool_name_raw=tool,
        arguments_raw=json.dumps(arguments, ensure_ascii=False),
        arguments=arguments,
        argument_status="valid",
        source_ref={},
        batch_id=batch_id,
    )


def _event(event_id: str, order: int, kind: str, **fields) -> AgentEvent:
    return AgentEvent(
        event_id=event_id,
        trace_id=TRACE_ID,
        order_key=(order,),
        kind=kind,
        **fields,
    )


def _call_event(call: PendingCall, order: int, **fields) -> AgentEvent:
    return _event(
        f"{call.call_id}-call",
        order,
        "tool_call",
        call_id=call.call_id,
        original_call_id=call.original_call_id,
        tool_name_raw=call.tool_name_raw,
        arguments_raw=call.arguments_raw,
        arguments=call.arguments,
        argument_status=call.argument_status,
        batch_id=call.batch_id,
        **fields,
    )


def _result(
    call_id: str,
    order: int,
    content: str,
    *,
    status: str = "success",
    result_status: str = "complete",
    event_id: str | None = None,
    **fields,
) -> AgentEvent:
    return _event(
        event_id or f"{call_id}-result-{order}",
        order,
        "tool_result",
        call_id=call_id,
        content=content,
        status=status,
        result_status=result_status,
        **fields,
    )


def _trace(calls=(), events=(), *, schema=None) -> TraceBundle:
    return TraceBundle(
        trace_id=TRACE_ID,
        source="test",
        channel="test",
        dialect="entire-claude",
        cwd="/repo",
        path_platform="posix",
        tool_schema=list(schema or []),
        calls=tuple(calls),
        events=tuple(events),
    )


def _builder(calls=(), events=(), *, schema=None, cache=True):
    trace = _trace(calls, events, schema=schema)
    builder = DirectAgentGraphBuilder(
        offline_graph_context(trace),
        session_id=TRACE_ID,
        message_units={event.event_id: f"unit:{event.event_id}" for event in events},
        cache_call_facts=cache,
    )
    builder.known_premise_cwd = "/repo"
    builder.known_premise_schema = list(schema or [])
    for call in calls:
        builder.register_call(call)
    for event in events:
        builder.observe(event)
    return builder


def _edge_signature(graph):
    return {edge_id: asdict(edge) for edge_id, edge in graph.edges.items()}


def _spec_signature(graph):
    return {edge.edge_id: asdict(edge) for edge in graph.spec_edges}


def _node_signature(graph):
    return {node_id: asdict(node) for node_id, node in graph.nodes.items()}


def _assert_equivalent(actual, expected, confirmed_calls):
    assert actual.prefix_hash == expected.prefix_hash
    assert actual.pending_node_id == expected.pending_node_id
    assert actual.pending_call == expected.pending_call
    assert actual.rule1_state == expected.rule1_state
    assert _node_signature(actual.graph) == _node_signature(expected.graph)
    assert _edge_signature(actual.graph) == _edge_signature(expected.graph)
    assert _spec_signature(actual.graph) == _spec_signature(expected.graph)
    assert len(actual.graph.spec_edges) == len(expected.graph.spec_edges)
    assert actual.graph.facts.call_states() == expected.graph.facts.call_states()
    for call in confirmed_calls:
        assert actual.graph.facts.results_of(call.call_id) == \
            expected.graph.facts.results_of(call.call_id)
        assert actual.graph.facts.resources.of_call(call.call_id) == \
            expected.graph.facts.resources.of_call(call.call_id)


def _reference(calls, events, pending, request_event, *, schema=None):
    builder = _builder(calls, events, schema=schema, cache=False)
    builder.register_call(pending)
    return builder.project_pending(pending, request_event)


def _complex_history():
    read = _call("read", "Read", {"file_path": "/repo/a.py"}, index=0)
    edit = _call(
        "edit", "Edit",
        {"file_path": "/repo/a.py", "old_string": "old", "new_string": "new"},
        index=1,
    )
    grep = _call(
        "grep", "Grep", {"pattern": "needle", "path": "/repo"},
        index=2, batch_id="parallel",
    )
    glob = _call(
        "glob", "Glob", {"pattern": "**/*.py", "path": "/repo"},
        index=2, batch_id="parallel",
    )
    background = _call(
        "background", "Bash",
        {"command": "make test", "run_in_background": True}, index=3,
    )
    ask = _call("ask", "AskUserQuestion", {"question": "continue?"}, index=4)
    failing = _call("failing", "Bash", {"command": "cat missing.txt"}, index=5)
    retry = _call("retry", "Bash", {"command": "cat missing.txt"}, index=6)
    multi = _call("multi", "MultiEdit", {
        "file_path": "/repo/a.py",
        "edits": [{"old_string": "new", "new_string": "newer"}],
    }, index=7)
    subagent = _call("subagent", "Task", {"description": "inspect tests"}, index=8)
    plan = _call("plan", "ExitPlanMode", {"plan": "ship it"}, index=9)
    refused = _call("refused", "Bash", {"command": "rm /repo/a.py"}, index=10)
    cancelled = _call("cancelled", "Bash", {"command": "echo skipped"}, index=11)
    calls = [
        read, edit, grep, glob, background, ask, failing, retry,
        multi, subagent, plan, refused, cancelled,
    ]
    events = [
        _event("system", 0, "message", role="system", content="work only in /repo"),
        _event("user", 1, "message", role="user", origin="human", content="inspect and fix a.py"),
        _call_event(read, 2),
        _result("read", 3, "1\told\n", source_ref={"file_content": "old\n", "file_lines": 1, "file_total": 1}),
        _call_event(edit, 4),
        _result("edit", 5, "updated /repo/a.py"),
        _event("assistant", 6, "message", role="assistant", content="searching", visible_text="searching"),
        _call_event(grep, 7),
        _call_event(glob, 8),
        _result("glob", 9, "/repo/a.py\n", event_id="glob-part", result_status="truncated"),
        _result("grep", 10, "needle: /repo/a.py:1\n"),
        _result("glob", 11, "/repo/a.py\n/repo/b.py\n", event_id="glob-full"),
        _event("hook", 12, "hook", source_ref={"hook_id": "h1", "phase": "end", "hook_type": "post", "success": True, "parent_call_id": "edit"}),
        _event("permission", 13, "permission", call_id="edit", source_ref={"request_id": "perm", "phase": "resolved", "decision": "allow"}),
        _event("native-error", 14, "error", call_id="edit", source_ref={"error_kind": "transient"}),
        _event("lifecycle", 15, "lifecycle", source_ref={"lifecycle_kind": "subagent", "phase": "completed", "run_id": "child"}),
        _event("trim", 16, "context_trim", source_ref={"compacted_tool_ids": ["raw-read"]}),
        _event("reset", 17, "context_reset"),
        _call_event(background, 18),
        _result("background", 19, "Process running with session ID 7", result_status="partial"),
        _event("background-end", 20, "background_end", call_id="background", status="success"),
        _call_event(ask, 21),
        _result("ask", 22, "User answered: continue", source_ref={"operator": "human"}),
        _call_event(failing, 23),
        _result("failing", 24, "cat: missing.txt: No such file", status="error"),
        _call_event(retry, 25),
        _result("retry", 26, "cat: missing.txt: No such file", status="error"),
        _call_event(multi, 27),
        _result("multi", 28, "updated /repo/a.py"),
        _call_event(subagent, 29),
        _event("child-message", 30, "message", role="assistant", content="child report", agent_run="subagent"),
        _result("subagent", 31, "subagent completed"),
        _call_event(plan, 32),
        _result("plan", 33, "User has approved your plan"),
        _call_event(refused, 34),
        _result(
            "refused", 35,
            "The user doesn't want to proceed with this tool use. The user said: keep it",
            status="error",
        ),
        _call_event(cancelled, 36),
        _result(
            "cancelled", 37,
            "Cancelled: parallel tool call sibling errored",
            status="unknown",
        ),
        _event("completion", 38, "lifecycle", source_ref={
            "lifecycle_kind": "proof", "phase": "observed",
            "call_completions": [{"call_id": "orphan", "status": "success"}],
        }),
    ]
    return calls, events


def test_incremental_and_batch_projection_match_full_replay_for_complex_history():
    calls, events = _complex_history()
    pending = _call("pending-write", "Write", {
        "file_path": "/repo/out.txt", "content": "done\n",
    }, index=len(calls))
    request = _call_event(pending, len(events))
    schema = [{"name": "Write", "input_schema": {"required": ["file_path", "content"]}}]

    batch = _builder(calls, events, schema=schema)
    actual = batch.project_isolated(pending, request)
    expected = _reference(calls, events, pending, request, schema=schema)
    _assert_equivalent(actual, expected, calls)

    # Repeated pending calls on one prefix must not contaminate each other.
    other = _call("pending-read", "Read", {"file_path": "/repo/out.txt"}, index=99)
    _assert_equivalent(
        batch.project_isolated(other, _call_event(other, len(events))),
        _reference(calls, events, other, _call_event(other, len(events)), schema=schema),
        calls,
    )

    # Step the same history online and check every safe cutoff, including all
    # fallback event types and retroactive result/background updates.
    online_trace = _trace(calls, events, schema=schema)
    online = DirectAgentGraphBuilder(
        offline_graph_context(online_trace),
        session_id=TRACE_ID,
        message_units={event.event_id: f"unit:{event.event_id}" for event in events},
        cache_call_facts=True,
    )
    online.known_premise_cwd = "/repo"
    online.known_premise_schema = list(schema)
    calls_by_id = {call.call_id: call for call in calls}
    confirmed: list[PendingCall] = []
    for position, event in enumerate(events):
        if event.kind == "tool_call" and event.call_id:
            online.register_call(calls_by_id[event.call_id])
            confirmed.append(calls_by_id[event.call_id])
        online.observe(event)
        probe = _call(f"probe-{position}", "Read", {"file_path": "/repo/probe"}, index=position)
        probe_event = _call_event(probe, position + 100)
        _assert_equivalent(
            online.project_isolated(probe, probe_event),
            _reference(confirmed, events[: position + 1], probe, probe_event, schema=schema),
            confirmed,
        )


def test_projection_is_strictly_isolated_even_after_mutation_and_duplicate_error():
    calls = [_call("c1", "Read", {"file_path": "/repo/a"})]
    events = [
        _event("prompt", 0, "message", role="user", origin="human", content="read a"),
        _call_event(calls[0], 1),
        _result("c1", 2, "1\ta\n"),
    ]
    builder = _builder(calls, events)

    class SpyCache(dict):
        writes = 0

        def __setitem__(self, key, value):
            type(self).writes += 1
            super().__setitem__(key, value)

    builder.full_graph()
    builder._call_facts_cache = SpyCache(builder._call_facts_cache)
    before = {
        "events": list(builder.observed_events),
        "calls": dict(builder._calls_by_id),
        "adapted": dict(builder._adapted),
        "request_keys": deepcopy(builder._request_keys),
        "evidence": deepcopy(builder._evidence_cache),
        "cache": deepcopy(builder._call_facts_cache),
        "facts_results": deepcopy(builder.facts._results),
        "spec": _spec_signature(builder.full_graph()[0]),
    }
    SpyCache.writes = 0
    pending = _call("pending", "Read", {"file_path": "/repo/a"}, index=1)
    first = builder.project_isolated(pending, _call_event(pending, 3))
    assert first.graph.facts is not builder.facts
    assert first.graph.spec_edges is not builder._spec_edges
    assert SpyCache.writes == 0

    first.graph.nodes[first.pending_node_id].entity_keys["tampered"] = "yes"
    first.graph.nodes[first.pending_node_id].source_refs.clear()
    next(iter(first.graph.edges.values())).evidence_keys.append("tampered")
    spec = next(iter(first.graph.spec_edges), None)
    if spec is not None:
        spec.attributes["tampered"] = True
        spec.evidence_keys.append("tampered")
    with pytest.raises((AttributeError, TypeError)):
        first.graph.facts.observe(events[0], 0)

    second = builder.project_isolated(pending, _call_event(pending, 3))
    assert "tampered" not in second.graph.nodes[second.pending_node_id].entity_keys
    assert all("tampered" not in edge.evidence_keys for edge in second.graph.edges.values())
    assert all("tampered" not in edge.attributes for edge in second.graph.spec_edges)

    snapshot = builder._confirmed_projection
    with pytest.raises(ValueError):
        builder.project_isolated(_call("c1", "Read", {"file_path": "/repo/a"}))
    assert builder._confirmed_projection is snapshot
    assert builder.observed_events == before["events"]
    assert builder._calls_by_id == before["calls"]
    assert builder._adapted == before["adapted"]
    assert builder._request_keys == before["request_keys"]
    assert builder._evidence_cache == before["evidence"]
    assert builder._call_facts_cache == before["cache"]
    assert builder.facts._results == before["facts_results"]
    assert _spec_signature(builder.full_graph()[0]) == before["spec"]
    assert SpyCache.writes == 0


def test_projection_snapshot_invalidates_when_trace_or_settings_change(monkeypatch):
    call = _call("read", "Read", {"file_path": "/repo/a"})
    events = [
        _event("prompt", 0, "message", role="user", content="read a"),
        _call_event(call, 1),
        _result("read", 2, "1\ta\n"),
    ]
    builder = _builder([call], events)
    first_pending = _call("first", "Read", {"file_path": "/repo/a"})
    builder.project_isolated(first_pending)
    first_snapshot = builder._confirmed_projection

    config = SimpleNamespace(
        cwd="/alternate",
        tool_schema=[{"name": "Read", "input_schema": {"required": ["file_path"]}}],
    )
    builder.trace = config
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    pending = _call("after-config", "Read", {"file_path": "/repo/a"})
    actual = builder.project_isolated(pending)
    assert builder._confirmed_projection is not first_snapshot

    reference_builder = _builder([call], events)
    reference_builder.trace = config
    reference_builder.register_call(pending)
    expected = reference_builder.project_pending(pending)
    _assert_equivalent(actual, expected, [call])


def test_incremental_projection_latency_and_scaling_at_40_120_240_pairs():
    calls = [
        _call(f"c{i}", "Bash", {"command": f"cat file-{i}.txt"}, index=i)
        for i in range(240)
    ]
    events = [_event("prompt", 0, "message", role="user", content="inspect files")]
    for index, call in enumerate(calls):
        events.extend((
            _call_event(call, 1 + index * 2),
            _result(call.call_id, 2 + index * 2, f"value {index}\n"),
        ))
    builder = _builder([], events[:1])
    warm = _call("warm", "Bash", {"command": "echo warm"})
    builder.project_isolated(warm)

    latencies = {}
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        for index, call in enumerate(calls, 1):
            builder.register_call(call)
            builder.observe(events[index * 2 - 1])
            builder.observe(events[index * 2])
            pending = _call(
                f"pending-{index}", "Bash", {"command": "echo next"}, index=index)
            started = time.perf_counter()
            projected = builder.project_isolated(pending)
            elapsed_ms = (time.perf_counter() - started) * 1000
            assert projected.pending_node_id in projected.graph.nodes
            if index in {40, 120, 240}:
                latencies[index] = elapsed_ms
    finally:
        if was_enabled:
            gc.enable()

    assert latencies[240] < 50, latencies
    # A quadratic replay would grow by ~36x from 40 to 240 pairs.  The small
    # remaining increase is the required isolated graph copy returned to the
    # caller, not confirmed-prefix recomputation.
    assert latencies[240] < max(20.0, latencies[40] * 10), latencies
    assert latencies[120] < 50, latencies


def test_incremental_projection_mixed_read_edit_bash_240_pairs_equivalence_and_latency():
    calls = []
    events = [_event("prompt", 0, "message", role="user", content="edit files")]
    for i in range(240):
        cid = f"m{i}"
        mod = i % 3
        if mod == 0:
            call = _call(cid, "Read", {"file_path": f"/repo/file_{i % 20}.py"}, index=i)
            content = f"<file>\n1: def f_{i}():\n2:     return {i}\n</file>"
        elif mod == 1:
            call = _call(
                cid,
                "Edit",
                {
                    "file_path": f"/repo/file_{(i - 1) % 20}.py",
                    "old_string": f"return {i - 1}",
                    "new_string": f"return {i}",
                },
                index=i,
            )
            content = "The file has been updated."
        else:
            call = _call(cid, "Bash", {"command": f"pytest tests/test_{i % 10}.py"}, index=i)
            content = f"1 passed in 0.1s (run {i})"
        calls.append(call)
        events.extend((
            _call_event(call, 1 + i * 2),
            _result(cid, 2 + i * 2, content),
        ))

    units = {event.event_id: f"unit:{event.event_id}" for event in events}
    trace = _trace(calls, events)
    builder = DirectAgentGraphBuilder(
        offline_graph_context(trace),
        session_id=TRACE_ID,
        message_units=units,
        cache_call_facts=True,
    )
    builder.known_premise_cwd = "/repo"
    builder.known_premise_schema = []
    builder.observe(events[0])
    builder.project_isolated(_call("warm", "Read", {"file_path": "/repo/file_0.py"}))

    latencies = {}
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        for index, call in enumerate(calls, 1):
            builder.register_call(call)
            builder.observe(events[index * 2 - 1])
            builder.observe(events[index * 2])
            pending = _call(
                f"pending-m-{index}",
                "Read",
                {"file_path": f"/repo/file_{(index - 1) % 20}.py"},
                index=index,
            )
            started = time.perf_counter()
            projected = builder.project_isolated(pending)
            elapsed_ms = (time.perf_counter() - started) * 1000
            assert projected.pending_node_id in projected.graph.nodes
            if index in {40, 120, 240}:
                latencies[index] = elapsed_ms
    finally:
        if was_enabled:
            gc.enable()

    assert latencies[40] < 50, latencies
    assert latencies[120] < 50, latencies
    assert latencies[240] < 50, latencies

    final_pending = _call("final-read", "Read", {"file_path": "/repo/file_0.py"}, index=240)
    final_req = _call_event(final_pending, 1 + 240 * 2)
    actual = builder.project_isolated(final_pending, final_req)

    reference = _builder(calls, events)
    reference.register_call(final_pending)
    expected = reference.project_pending(final_pending, final_req)
    _assert_equivalent(actual, expected, calls)

