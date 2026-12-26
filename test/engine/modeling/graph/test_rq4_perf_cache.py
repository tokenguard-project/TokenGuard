"""Tests for RQ4 call_facts caching, prefix cutoff reuse, and single-pass resource classification."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import asdict

import pytest

from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.evaluation.replay import ReplayState
from src.engine.modeling.graph import direct_agent, known_premise
from src.engine.modeling.graph.direct_agent import DirectAgentGraphBuilder
from src.engine.modeling.graph.events import AgentEvent
from src.engine.modeling.graph.known_premise import KNOWN_PREMISE_KEYS
from src.engine.modeling.observation.call_state import (
    PrefixCallStates,
    call_states_as_of,
)
from src.engine.modeling.observation.records import (
    PendingCall,
    ReplayEvent,
    TraceBundle,
)


# -- call_facts extraction reuse --------------------------------------------

_PREMISE_TRACE_ID = "premise-cache"


def _premise_event(event_id: str, order: int, kind: str, **kwargs) -> AgentEvent:
    return AgentEvent(
        event_id=event_id,
        trace_id=_PREMISE_TRACE_ID,
        order_key=(order,),
        kind=kind,
        **kwargs,
    )


def _premise_call(call_id: str, index: int, arguments: dict) -> PendingCall:
    return PendingCall(
        trace_id=_PREMISE_TRACE_ID,
        call_id=call_id,
        original_call_id=None,
        message_index=0,
        call_index=index,
        tool_name_raw="Bash",
        arguments_raw=json.dumps(arguments),
        arguments=arguments,
        argument_status="valid",
    )


def _premise_events(specs) -> tuple[list[PendingCall], list[AgentEvent]]:
    """One user prompt followed by Bash call/result pairs, in order."""
    events = [
        _premise_event("prompt", 0, "message", role="user", content="run the checks")
    ]
    calls: list[PendingCall] = []
    order = 1
    for call_id, command, content, status in specs:
        arguments = {"command": command}
        calls.append(_premise_call(call_id, len(calls), arguments))
        events.append(
            _premise_event(
                f"{call_id}-call",
                order,
                "tool_call",
                call_id=call_id,
                tool_name_raw="Bash",
                arguments=arguments,
                arguments_raw=json.dumps(arguments),
                argument_status="valid",
            )
        )
        order += 1
        events.append(
            _premise_event(
                f"{call_id}-result",
                order,
                "tool_result",
                call_id=call_id,
                content=content,
                status=status,
                result_status="complete",
            )
        )
        order += 1
    return calls, events


def _premise_builder(
    calls, events, *, schema=None, cached=True
) -> DirectAgentGraphBuilder:
    trace = TraceBundle(
        trace_id=_PREMISE_TRACE_ID,
        source="test",
        channel="test",
        dialect="entire-claude",
        cwd="/repo",
        tool_schema=list(schema or []),
        calls=tuple(calls),
        events=tuple(events),
    )
    builder = DirectAgentGraphBuilder(
        offline_graph_context(trace),
        session_id=_PREMISE_TRACE_ID,
        cache_call_facts=cached,
    )
    builder.known_premise_cwd = "/repo"
    builder.known_premise_schema = list(schema or [])
    for call in calls:
        builder.register_call(call)
    for event in events:
        builder.observe(event)
    return builder


def _counting_call_facts(monkeypatch):
    counter = {"value": 0}
    original = known_premise.call_facts

    def wrapped(*args, **kwargs):
        counter["value"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(known_premise, "call_facts", wrapped)
    return counter


def _premise_signature(graph):
    """Known-premise entity keys and spec edges, independent of node order."""
    nodes = {}
    for node_id, node in graph.nodes.items():
        keys = {
            name: value
            for name, value in node.entity_keys.items()
            if name in KNOWN_PREMISE_KEYS or name == "known_premise_facts"
        }
        if keys:
            nodes[node_id] = keys
    edges = {
        edge.edge_id: asdict(edge)
        for edge in graph.spec_edges
        if edge.rule_id.startswith("known_premise")
    }
    return nodes, edges


def test_repeated_observed_build_reuses_call_facts_for_unchanged_inputs(monkeypatch):
    calls, events = _premise_events(
        [
            ("c1", "ls", "a\n", "success"),
            ("c2", "pwd", "/repo\n", "success"),
            ("c3", "cat missing.txt", "Error: File not found: missing.txt", "error"),
        ]
    )
    counter = _counting_call_facts(monkeypatch)

    cold = _premise_builder(calls, events)._build_observed_graph()[0]
    assert counter["value"] == len(calls)

    warm_builder = _premise_builder(calls, events)
    warm_builder.full_graph()
    assert counter["value"] == 2 * len(calls)
    warm, _ = warm_builder.full_graph()

    assert counter["value"] == 2 * len(calls)
    assert _premise_signature(warm) == _premise_signature(cold)


def test_incremental_result_and_new_call_reextract_only_changed_inputs(monkeypatch):
    calls, events = _premise_events(
        [
            ("c1", "ls", "a\n", "success"),
            ("c2", "pwd", "/repo\n", "success"),
        ]
    )
    builder = _premise_builder([calls[0]], events[:2])
    counter = _counting_call_facts(monkeypatch)

    builder.full_graph()
    assert counter["value"] == 1

    builder.register_call(calls[1])
    for event in events[2:]:
        builder.observe(event)
    builder.full_graph()
    assert counter["value"] == 3

    builder.full_graph()
    assert counter["value"] == 3

    cold = _premise_builder(calls, events, cached=False)._build_observed_graph()[0]
    assert _premise_signature(builder.full_graph()[0]) == _premise_signature(cold)


def test_nested_argument_mutation_with_same_event_ids_invalidates_cache(monkeypatch):
    calls, events = _premise_events([("c1", "ls", "a\n", "success")])
    builder = _premise_builder(calls, events)
    counter = _counting_call_facts(monkeypatch)

    builder.full_graph()
    assert counter["value"] == 1

    events[1].arguments["command"] = "pwd"
    warm, _ = builder.full_graph()
    assert counter["value"] == 2

    cold = _premise_builder(calls, events, cached=False)._build_observed_graph()[0]
    assert _premise_signature(warm) == _premise_signature(cold)
    facts = json.loads(
        warm.nodes[f"tool-execution:{_PREMISE_TRACE_ID}:c1"].entity_keys[
            "known_premise_facts"
        ]
    )
    assert facts["command"] == "pwd"


def test_call_facts_cache_key_includes_inherited_cwd(monkeypatch):
    counter = _counting_call_facts(monkeypatch)
    cache: dict = {}
    request = {
        "tool_name_raw": "Bash",
        "arguments": {"command": "ls"},
        "argument_status": "valid",
    }
    results = [{"content": "a\n", "status": "success", "result_status": "complete"}]

    known_premise._cached_call_facts(cache, "c", request, results, "/repo")
    known_premise._cached_call_facts(cache, "c", request, results, "/repo")
    assert counter["value"] == 1

    moved = known_premise._cached_call_facts(cache, "c", request, results, "/repo/sub")
    assert counter["value"] == 2
    assert moved["resolved_cwd"] == "/repo/sub"


def test_cached_facts_share_no_mutable_evidence_with_callers(monkeypatch):
    counter = _counting_call_facts(monkeypatch)
    cache: dict = {}
    request = {
        "tool_name_raw": "Read",
        "arguments": {"filePath": "/repo/a.txt"},
        "argument_status": "valid",
    }
    results = [
        {
            "content": "<file>\n1: alpha\n</file>",
            "status": "success",
            "result_status": "complete",
        }
    ]

    first = known_premise._cached_call_facts(cache, "c", request, results, "/repo")
    expected_path = first["arguments"]["filePath"]
    expected_resources = list(first["resource_key"])
    expected_content = first["content_version"]

    first["resource_key"].append("/tampered")
    first["content_version"] = "tampered"
    first["complete"] = False

    second = known_premise._cached_call_facts(cache, "c", request, results, "/repo")
    assert counter["value"] == 1
    assert second["arguments"]["filePath"] == expected_path
    assert second["resource_key"] == expected_resources
    assert second["content_version"] == expected_content

    second["arguments"]["filePath"] = "/tampered"
    second["resource_key"].append("/tampered")
    third = known_premise._cached_call_facts(cache, "c", request, results, "/repo")
    assert counter["value"] == 1
    assert third["arguments"]["filePath"] == expected_path
    assert third["resource_key"] == expected_resources

    request["arguments"]["filePath"] = "/repo/b.txt"
    changed = known_premise._cached_call_facts(cache, "c", request, results, "/repo")
    assert counter["value"] == 2
    assert changed["arguments"]["filePath"] == "/repo/b.txt"


def test_cached_call_facts_preserve_argument_order_and_container_type():
    cache = {}
    request = {
        "tool_name_raw": "Read",
        "arguments": {"invoice_id": "1", "customer_id": "2", "view_range": [2, 3]},
    }
    first = known_premise._cached_call_facts(cache, "c", request, [], "/repo")
    assert first["object_type"] == "invoice"
    assert first["requested_start"] == 2

    request["arguments"] = {"customer_id": "2", "invoice_id": "1", "view_range": [2, 3]}
    reordered = known_premise._cached_call_facts(cache, "c", request, [], "/repo")
    assert reordered["object_type"] == "customer"

    request["arguments"]["view_range"] = (2, 3)
    as_tuple = known_premise._cached_call_facts(cache, "c", request, [], "/repo")
    assert as_tuple == known_premise.call_facts(request, [], "/repo")
    assert as_tuple["requested_start"] == 1


def test_unencodable_inputs_fall_back_to_uncached_extraction(monkeypatch):
    counter = _counting_call_facts(monkeypatch)
    cache: dict = {}
    request = {
        "tool_name_raw": "Bash",
        "arguments": {"command": "ls"},
        "argument_status": "valid",
        "opaque": object(),
    }

    for _ in range(2):
        known_premise._cached_call_facts(cache, "c", request, [], "/repo")

    assert counter["value"] == 2
    assert cache == {}


def test_projection_isolation_does_not_touch_parent_call_facts_cache(monkeypatch):
    calls, events = _premise_events(
        [("c1", "ls", "a\n", "success"), ("c2", "pwd", "/repo\n", "success")]
    )
    parent = _premise_builder(calls, events)
    _counting_call_facts(monkeypatch)
    parent.full_graph()
    assert set(parent._call_facts_cache) == {"c1", "c2"}
    observed = list(parent.observed_events)

    class _SpyCache(dict):
        writes = 0

        def __setitem__(self, key, value):
            type(self).writes += 1
            super().__setitem__(key, value)

    spy = _SpyCache(parent._call_facts_cache)
    parent._call_facts_cache = spy
    pending = _premise_call("pending", 2, {"command": "echo hi"})

    projected = parent.project_isolated(pending)

    assert _SpyCache.writes == 0
    assert parent._call_facts_cache is spy
    assert set(parent._call_facts_cache) == {"c1", "c2"}
    assert parent.observed_events == observed
    assert projected.pending_node_id in projected.graph.nodes
    assert projected.pending_node_id not in parent.full_graph()[0].nodes


def test_projection_reads_confirmed_call_facts_without_reextracting(monkeypatch):
    calls, events = _premise_events(
        [("c1", "ls", "a\n", "success"), ("c2", "pwd", "/repo\n", "success")]
    )
    parent = _premise_builder(calls, events)
    counter = _counting_call_facts(monkeypatch)
    parent.full_graph()
    parent.full_graph()
    assert counter["value"] == len(calls)

    pending = _premise_call("pending", 2, {"command": "echo hi"})
    projected = parent.project_isolated(pending)
    assert counter["value"] == len(calls)

    cold = _premise_builder(calls, events, cached=False)
    cold_projected = cold.project_isolated(pending)
    assert _premise_signature(projected.graph) == _premise_signature(cold_projected.graph)
    assert projected.graph.nodes.keys() == cold_projected.graph.nodes.keys()


def test_projection_read_hits_copy_source_and_leave_official_cache_untouched(monkeypatch):
    calls, events = _premise_events(
        [("c1", "ls", "a\n", "success"), ("c2", "pwd", "/repo\n", "success")]
    )
    parent = _premise_builder(calls, events)
    _counting_call_facts(monkeypatch)
    parent.full_graph()
    snapshot = deepcopy(parent._call_facts_cache)

    pending = _premise_call("pending", 2, {"command": "echo hi"})
    first = parent.project_isolated(pending)
    assert parent._call_facts_cache == snapshot

    second = parent.project_isolated(pending)
    assert _premise_signature(first.graph) == _premise_signature(second.graph)

    with pytest.raises(ValueError):
        parent.project_isolated(_premise_call("c1", 2, {"command": "pwd"}))
    assert parent._call_facts_cache == snapshot


def test_read_only_source_recomputes_changed_inputs_identically(monkeypatch):
    counter = _counting_call_facts(monkeypatch)
    request = {
        "tool_name_raw": "Read",
        "arguments": {"invoice_id": "1", "customer_id": "2"},
    }
    results = [{"content": "x", "status": "success", "result_status": "complete"}]
    seeded = known_premise._cached_call_facts({}, "c", request, results, "/repo")
    key = known_premise._fact_input_key((request, results, "/repo"))
    source = {"c": (key, deepcopy(seeded))}
    snapshot = deepcopy(source)

    def read(req, res, cwd, *, source=source):
        return known_premise._cached_call_facts(
            None, "c", req, res, cwd, source=source)

    late = results + [
        {"content": "y", "status": "success", "result_status": "complete"}
    ]
    assert read(request, late, "/repo") == known_premise.call_facts(
        request, late, "/repo")
    assert read(request, results, "/repo/sub") == known_premise.call_facts(
        request, results, "/repo/sub")
    reordered = {
        "tool_name_raw": "Read",
        "arguments": {"customer_id": "2", "invoice_id": "1"},
    }
    assert read(reordered, results, "/repo") == known_premise.call_facts(
        reordered, results, "/repo")
    nested = {
        "tool_name_raw": "Read",
        "arguments": {"invoice_id": "1", "customer_id": "2", "view_range": (2, 3)},
    }
    assert read(nested, results, "/repo") == known_premise.call_facts(
        nested, results, "/repo")

    assert source == snapshot
    assert counter["value"] == 1 + 4 + 4


def test_read_only_source_hits_copy_and_never_write(monkeypatch):
    counter = _counting_call_facts(monkeypatch)
    request = {
        "tool_name_raw": "Read",
        "arguments": {"filePath": "/repo/a.txt"},
        "argument_status": "valid",
    }
    results = [
        {"content": "<file>\n1: alpha\n</file>", "status": "success",
         "result_status": "complete"}
    ]
    seeded = known_premise._cached_call_facts({}, "c", request, results, "/repo")
    key = known_premise._fact_input_key((request, results, "/repo"))
    source = {"c": (key, deepcopy(seeded))}
    snapshot = deepcopy(source)

    first = known_premise._cached_call_facts(
        None, "c", request, results, "/repo", source=source)
    second = known_premise._cached_call_facts(
        None, "c", request, results, "/repo", source=source)
    assert counter["value"] == 1

    expected_resources = list(second["resource_key"])
    expected_version = second["content_version"]
    first["resource_key"].append("/tampered")
    first["content_version"] = "tampered"
    third = known_premise._cached_call_facts(
        None, "c", request, results, "/repo", source=source)
    assert third["resource_key"] == expected_resources
    assert third["content_version"] == expected_version
    assert source == snapshot


# -- call-state cutoff reuse ------------------------------------------------

def _counting_prefix_states(monkeypatch):
    made = []
    real = direct_agent.PrefixCallStates

    class _CountingPrefixCallStates(real):
        def __init__(self, events):
            super().__init__(events)
            made.append(self)

    monkeypatch.setattr(direct_agent, "PrefixCallStates", _CountingPrefixCallStates)
    return made


def _counting_call_states_as_of(monkeypatch):
    calls = []
    real = direct_agent.call_states_as_of

    def _counting(*args, **kwargs):
        calls.append(kwargs.get("before"))
        return real(*args, **kwargs)

    monkeypatch.setattr(direct_agent, "call_states_as_of", _counting)
    return calls


def _state_call(event_id, order, call_id, *, tool_name="Bash", **arguments):
    return _premise_event(
        event_id, order, "tool_call", call_id=call_id,
        tool_name_raw=tool_name, arguments=arguments,
        arguments_raw=json.dumps(arguments), argument_status="valid",
    )


def _cutoff_scenarios() -> dict[str, list[AgentEvent]]:
    return {
        "failure": [
            _state_call("c1-call", 0, "c1", command="false"),
            _premise_event(
                "c1-result", 1, "tool_result", call_id="c1",
                content="boom", status="error", result_status="complete"),
        ],
        "late_result": [
            _state_call("c1-call", 0, "c1", tool_name="Read", filePath="/repo/a"),
            _premise_event(
                "c1-partial", 1, "tool_result", call_id="c1",
                content="<file>1: a</file>", status="success",
                result_status="truncated"),
            _premise_event(
                "c1-full", 2, "tool_result", call_id="c1",
                content="<file>1: a\n2: b</file>", status="success",
                result_status="complete"),
        ],
        "background_proof": [
            _state_call(
                "c1-call", 0, "c1", command="npm run build",
                run_in_background=True),
            _premise_event(
                "c1-accepted", 1, "tool_result", call_id="c1",
                content="accepted", status="success", result_status="partial"),
            _premise_event(
                "c1-end", 2, "background_end", call_id="c1", status="success"),
        ],
        "reordered_results": [
            _state_call("a-call", 0, "a", command="ls"),
            _state_call("b-call", 1, "b", command="pwd"),
            _premise_event(
                "b-result", 2, "tool_result", call_id="b",
                content="/repo", status="success", result_status="complete"),
            _premise_event(
                "a-result", 3, "tool_result", call_id="a",
                content="a", status="success", result_status="complete"),
        ],
        "completion_proof": [
            _state_call("c1-call", 0, "c1", command="ls"),
            _premise_event(
                "c1-result", 1, "tool_result", call_id="c1",
                content="a", status="success", result_status="complete"),
            _premise_event(
                "c2-end", 2, "background_end", call_id="c2", status="success",
                source_ref={
                    "call_completions": [
                        {"call_id": "c2", "status": "success"},
                    ],
                }),
        ],
    }


@pytest.mark.parametrize("scenario", sorted(_cutoff_scenarios()))
def test_prefix_call_states_match_explicit_cutoff_aggregation(scenario):
    events = _cutoff_scenarios()[scenario]
    incremental = PrefixCallStates(events)
    for position in range(len(events) + 1):
        assert incremental.advance_to(position) == call_states_as_of(
            events, before=position)
    assert incremental.advance_to(len(events)) == call_states_as_of(
        events, before=len(events))


def test_project_pending_reuses_observed_cutoff_without_reaggregating(monkeypatch):
    calls, events = _premise_events(
        [("c1", "ls", "a\n", "success"), ("c2", "pwd", "/repo\n", "success")]
    )
    builder = _premise_builder(calls, events)
    pending = _premise_call("pending", 2, {"command": "echo hi"})
    made = _counting_prefix_states(monkeypatch)
    reaggregated = _counting_call_states_as_of(monkeypatch)

    builder.project_pending(pending)

    assert len(made) == 1
    assert reaggregated == []


def test_full_graph_cutoff_evidence_matches_explicit_aggregation():
    calls, events = _premise_events(
        [
            ("c1", "ls", "a\n", "success"),
            ("c2", "cat a", "a\n", "success"),
            ("c3", "cat a", "a\n", "success"),
        ]
    )
    builder = _premise_builder(calls, events)
    graph, rule1_state = builder.full_graph()

    for index, event in enumerate(builder.observed_events):
        if event.kind != "tool_call" or not event.call_id:
            continue
        node = graph.nodes[builder.context.dialect.node(
            "tool-execution", f"{builder.session_id}:{event.call_id}")]
        expected = builder._valid_observations_key(
            event.call_id, index,
            call_states_as_of(builder.observed_events, before=index))
        assert node.entity_keys["evidence_valid_observations"] == expected

    assert rule1_state == builder._rule1_state(
        graph,
        call_states_as_of(builder.observed_events, before=len(builder.observed_events)),
    )


def test_repeated_pending_projection_reuses_state_equivalently():
    calls, events = _premise_events(
        [("c1", "ls", "a\n", "success"), ("c2", "false", "boom", "error")]
    )
    builder = _premise_builder(calls, events)
    pending = _premise_call("pending", 2, {"command": "echo hi"})

    first = builder.project_pending(pending)
    second = builder.project_pending(pending)

    expected_states = call_states_as_of(
        builder.observed_events, before=len(builder.observed_events))
    assert first.rule1_state == second.rule1_state
    assert first.rule1_state == builder._rule1_state(first.graph, expected_states)

    first_keys = first.graph.nodes[first.pending_node_id].entity_keys
    second_keys = second.graph.nodes[second.pending_node_id].entity_keys
    assert first_keys == second_keys
    assert first_keys["evidence_valid_observations"] == \
        builder._valid_observations_key(pending.call_id, len(builder.observed_events),
                                        expected_states)


def test_full_graph_preserves_background_evidence_with_an_early_result(monkeypatch):
    monkeypatch.setenv("RQ1_A3_D1_SPEC", "0")
    events = [
        _premise_event("early", 0, "tool_result", call_id="x", content="accepted",
                       status="success", result_status="partial"),
        _state_call("other", 1, "other", command="ls"),
        _state_call("request", 2, "x", command="npm run build", run_in_background=True),
    ]
    builder = _premise_builder([], events)
    graph, _ = builder.full_graph()
    node = graph.nodes[builder.context.dialect.node(
        "tool-execution", f"{builder.session_id}:x")]
    assert node.entity_keys["call_background"] == "true"


# -- single-pass resource classification (from test_graph_indexes) ----------

def _replay_call(call_id, tool_name, arguments, *, trace_id="t", original=None,
                 message_index=0, batch_id=None):
    return PendingCall(
        trace_id=trace_id,
        call_id=call_id,
        original_call_id=original if original is not None else f"raw-{call_id}",
        message_index=message_index,
        call_index=0,
        tool_name_raw=tool_name,
        arguments_raw=json.dumps(arguments, ensure_ascii=False)
        if arguments is not None else None,
        arguments=arguments,
        argument_status="valid",
        source_ref={},
        batch_id=batch_id,
    )


def _replay_trace(calls, *, dialect="entire-claude", cwd="/repo", trace_id="t"):
    return TraceBundle(
        trace_id=trace_id,
        source="github",
        dialect=dialect,
        cwd=cwd,
        path_platform="posix",
        calls=tuple(calls),
    )


def _replay_state(events, calls, *, dialect="entire-claude", cwd="/repo"):
    trace = _replay_trace(calls, dialect=dialect, cwd=cwd)
    state = ReplayState(trace)
    for event in events:
        state.observe(event)
    return state


def _replay_event(position, kind, event_id=None, trace_id="t", **fields):
    return ReplayEvent(event_id or f"e{position}", trace_id, (position,), kind, **fields)


def _replay_call_event(position, call, **fields):
    return _replay_event(
        position, "tool_call", call_id=call.call_id,
        original_call_id=call.original_call_id, tool_name_raw=call.tool_name_raw,
        arguments_raw=call.arguments_raw, arguments=call.arguments,
        argument_status=call.argument_status, batch_id=call.batch_id, **fields,
    )


def test_register_resources_classifies_a_native_bash_request_once(monkeypatch):
    """A native Bash request is classified once, not once per consumer."""
    from src.engine.modeling.graph import facts as facts_module
    from src.engine.modeling.observation import evidence as evidence_module

    real = evidence_module.call_evidence
    classified = []

    def counted(adapted):
        classified.append(adapted.call.call_id)
        return real(adapted)

    monkeypatch.setattr(evidence_module, "call_evidence", counted)
    if hasattr(facts_module, "call_evidence"):
        monkeypatch.setattr(facts_module, "call_evidence", counted)

    call = _replay_call("bash", "Bash", {"command": "cat a.txt"})
    _replay_state([_replay_call_event(0, call)], [call])

    assert classified == ["bash"]


def test_cached_call_facts_bypasses_cache_for_copilot_external_readback(
    tmp_path, monkeypatch
):
    """P1-02: Copilot CLI external JSONL readback must remain uncached."""
    copilot_dir = tmp_path / "Copilot CLI"
    copilot_dir.mkdir()
    log_path = copilot_dir / "session.jsonl"
    log_path.write_text(
        json.dumps({"type": "tool.execution_complete", "data": {"success": True}}) + "\n",
        encoding="utf-8",
    )
    counter = _counting_call_facts(monkeypatch)
    cache: dict = {}
    request = {
        "tool_name_raw": "Bash",
        "arguments": {"command": "ls"},
        "argument_status": "valid",
    }
    results = [
        {
            "content": "",
            "status": "unknown",
            "result_status": "complete",
            "source_ref": {"path": str(log_path), "record_index": 0},
        }
    ]

    first = known_premise._cached_call_facts(cache, "c", request, results, "/repo")
    assert first["record_failed"] is False

    log_path.write_text(
        json.dumps({"type": "tool.execution_complete", "data": {"success": False}}) + "\n",
        encoding="utf-8",
    )
    second = known_premise._cached_call_facts(cache, "c", request, results, "/repo")
    assert second["record_failed"] is True
    assert counter["value"] == 2
    assert cache == {}
