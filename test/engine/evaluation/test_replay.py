from __future__ import annotations

import json
from dataclasses import replace

import pytest

from src.engine.detection.redundancy.chain import extract_chain
from src.engine.evaluation.replay import ReplayState, adapt_call, replay_trace
from src.engine.evaluation.trace import PendingCall, ReplayEvent, TraceBundle
from src.engine.semantics.tools import _TAU2_READ_TOOLS


def test_failure_feedback_pairs_only_the_next_identical_request_before_future_results():
    a = _call("Bash", {"command": "npm run build"}, trace_id="t", call_id="a")
    b = replace(a, call_id="b", message_index=1)
    events = (
        _event("t", "user", (0,), "message", role="user", origin="human", content="build"),
        _event("t", "a-call", (1,), "tool_call", call_id="a"),
        _event("t", "a-fail", (2,), "tool_result", call_id="a", status="error", content="build failed"),
        _event("t", "b-call", (3,), "tool_call", call_id="b"),
        _event("t", "a-late", (4,), "tool_result", call_id="a", status="success", content="late contradiction"),
    )
    state = ReplayState(_trace("t", (a, b), events))
    for event in events[:3]:
        state.observe(event)
    projected = state.project_pending(b)
    edges = [(e.source_node_id, e.target_node_id) for e in projected.graph.edges.values() if e.edge_type == "feedback"]
    assert edges == [("tool-result:t:a-fail", "tool-execution:t:b")]
    for event in events[3:]:
        state.observe(event)
    full, _ = state.full_graph()
    assert [(e.source_node_id, e.target_node_id) for e in full.edges.values() if e.edge_type == "feedback"] == edges


def test_failure_feedback_does_not_cross_turns_or_loosen_request_parameters():
    a = _call("Bash", {"command": "git status", "max_output_tokens": 50}, trace_id="t", call_id="a")
    b = replace(_call("Bash", {"command": "git status", "max_output_tokens": 100}, trace_id="t", call_id="b"), message_index=1)
    for reset in (False, True):
        events = [
            _event("t", "a-call", (0,), "tool_call", call_id="a"),
            _event("t", "a-fail", (1,), "tool_result", call_id="a", status="error", content="failed"),
        ]
        if reset:
            b = replace(a, call_id="b", message_index=1)
            events.append(_event("t", "user", (2,), "message", role="user", origin="human", content="again"))
        events.append(_event("t", "b-call", (3,), "tool_call", call_id="b"))
        state = ReplayState(_trace("t", (a, b), tuple(events)))
        for event in events[:-1]:
            state.observe(event)
        assert not any(e.edge_type == "feedback" for e in state.project_pending(b).graph.edges.values())


def test_call_states_use_only_arrived_evidence_and_keep_nonempty_content():
    from src.engine.evaluation.replay import call_states_as_of

    events = (
        _event("t", "a", (0,), "tool_call", call_id="a"),
        _event("t", "partial", (1,), "tool_result", call_id="a", content="partial",
               status="unknown", result_status="truncated"),
        _event("t", "done", (2,), "tool_result", call_id="a", content=None,
               status="success", result_status="missing"),
        _event("t", "empty", (3,), "tool_result", call_id="a", content="",
               status="unknown", result_status="complete"),
        _event("t", "conflict", (4,), "tool_result", call_id="a", content="error body",
               status="error", result_status="complete"),
    )
    assert "a" not in call_states_as_of(events, before=1)
    early = call_states_as_of(events, before=2)["a"]
    assert (early.status, early.content, early.first_result_at, early.execution_ended_at) == (
        "unknown", "partial", 1, 1
    )
    known = call_states_as_of(events, before=4)["a"]
    assert (known.status, known.content, known.status_known_at) == ("success", "partial", 2)
    assert call_states_as_of(events[:4])["a"] == known
    conflict = call_states_as_of(events)["a"]
    assert (conflict.status, conflict.content, conflict.status_known_at) == ("unknown", "error body", 2)


def test_background_receipt_does_not_finish_execution():
    from src.engine.evaluation.replay import call_states_as_of

    for receipt in ("Process running with session ID 42", "Command running in background with ID: x",
                    "Async agent launched successfully agentId: x"):
        events = (_event("t", "receipt", (0,), "tool_result", call_id="a", content=receipt,
                         status="success", result_status="complete"),)
        outcome = call_states_as_of(events)["a"]
        assert outcome.status == "success"
        assert outcome.first_result_at == 0
        assert outcome.execution_ended_at is None


def test_background_end_cutoff_and_polling_call_are_separate_lifecycles():
    from src.engine.evaluation.replay import call_states_as_of

    events = (
        _event("t", "request", (0,), "tool_call", call_id="a", tool_name_raw="exec_command"),
        _event("t", "receipt", (1,), "tool_result", call_id="a",
               content="Process running with session ID 42", status="unknown", result_status="complete"),
        _event("t", "poll", (2,), "tool_call", call_id="poll", tool_name_raw="write_stdin"),
        _event("t", "poll-result", (3,), "tool_result", call_id="poll",
               content="Process running with session ID 42", status="unknown", result_status="complete"),
    )
    assert call_states_as_of(events, before=2, background_ends={"a": 2})["a"].execution_ended_at is None
    assert call_states_as_of(events, before=3, background_ends={"a": 2})["a"].execution_ended_at == 2
    poll = call_states_as_of(events)["poll"]
    assert not poll.background
    assert poll.execution_ended_at == 3


def test_background_event_closes_execution_only_when_visible_and_never_observes_receipt():
    from src.engine.evaluation.replay import call_states_as_of

    for name, receipt in (("Bash", "Command running in background with ID: job"),
                          ("Task", "Async agent launched successfully agentId: job"),
                          ("exec_command", "Process running with session ID 7")):
        call = _call(name, {"command": "sleep 1"}, trace_id="t", call_id="a")
        events = (
            _event("t", "request", (0,), "tool_call", call_id="a", tool_name_raw=name),
            _event("t", "receipt", (1,), "tool_result", call_id="a", content=receipt,
                   status="success", result_status="complete"),
            _event("t", "end", (3,), "background_end", call_id="a", status="error"),
        )
        assert call_states_as_of(events, before=2)["a"].execution_ended_at is None
        state = ReplayState(_trace("t", (call,), events))
        for event in events:
            state.observe(event)
        graph, actions = state.full_graph()
        node = graph.nodes["tool-execution:t:a"]
        assert node.entity_keys["call_execution_ended_at"] == "2.0"
        assert node.entity_keys["call_background"] == "true"
        assert node.entity_keys["call_execution_status"] == "error"
        assert node.when_end == 2
        assert not actions
        assert not any(n.entity_keys.get("call_countable_result") == "true" for n in graph.nodes.values())


def test_command_background_has_no_end_despite_successful_shell_return():
    from src.engine.evaluation.replay import call_states_as_of

    events = (
        _event("t", "request", (0,), "tool_call", call_id="a", tool_name_raw="Bash",
               arguments={"command": "nohup worker &"}),
        _event("t", "result", (1,), "tool_result", call_id="a", content="launched", status="success"),
    )
    outcome = call_states_as_of(events)["a"]
    assert outcome.background
    assert outcome.execution_ended_at is None


def test_graph_and_rule1_use_synthesized_outcome_not_last_result():
    call = _call("Read", {"file_path": "a.py"}, trace_id="t", call_id="a")
    events = (
        _event("t", "request", (0,), "tool_call", call_id="a"),
        _event("t", "done", (1,), "tool_result", call_id="a", content=None,
               status="success", result_status="missing"),
        _event("t", "output", (2,), "tool_result", call_id="a", content="body",
               status="unknown", result_status="complete"),
        _event("t", "conflict", (3,), "tool_result", call_id="a", content="failed",
               status="error", result_status="complete"),
    )
    state = ReplayState(_trace("t", (call,), events))
    for event in events[:3]:
        state.observe(event)
    graph, _, _ = state._build_observed_graph()
    request = graph.nodes["tool-execution:t:a"]
    assert request.status == "completed"
    assert request.entity_keys["call_execution_ended_at"] == "1.0"
    assert request.entity_keys["call_status_known_at"] == "1.0"
    results = [node for node in graph.nodes.values() if node.kind == "tool_result"]
    assert [node.status for node in results] == ["completed", "unknown"]
    actions = state._rule1_state(graph)
    assert len(actions) == 1 and actions[0].observable
    assert actions[0].terminal_event == "tool_result:completed"
    state.observe(events[3])
    graph, _, _ = state._build_observed_graph()
    assert graph.nodes["tool-execution:t:a"].status == "unknown"
    assert state._rule1_state(graph) == ()


def test_request_signature_includes_full_parameters_and_environment():
    from src.engine.evaluation.replay import _call_entity_keys

    context = {"source": "github", "dialect": "entire-codex", "cwd": "/repo"}
    def signature(call):
        return _call_entity_keys(adapt_call(call, context))["request_signature"]
    original = _call("exec_command", {"cmd": "pwd", "max_output_tokens": 100}, call_id="a")
    assert signature(original) == signature(replace(original, call_id="b"))
    for parameters in ({"cmd": "pwd", "max_output_tokens": 200},
                       {"cmd": "pwd", "max_output_tokens": 100, "workdir": "/other"}):
        assert signature(original) != signature(_call("exec_command", parameters))


def test_write_and_each_result_keep_product_hash_excerpt_and_request_position():
    from src.engine.modeling.graph.builder import _write_content_hash, _tool_result_excerpt

    parameters = {"file_path": "a.py", "content": "full file\n" * 500}
    call = _call("Write", parameters, trace_id="t", call_id="a")
    body = "line\n" * 600
    events = (
        _event("t", "request", (0,), "tool_call", call_id="a"),
        _event("t", "r1", (1,), "tool_result", call_id="a", content=body,
               status="success", result_status="complete"),
        _event("t", "r2", (2,), "tool_result", call_id="a", content="short",
               status="unknown", result_status="complete"),
    )
    state = ReplayState(_trace("t", (call,), events))
    for event in events:
        state.observe(event)
    graph, _ = state.full_graph()
    request = graph.nodes["tool-execution:t:a"]
    assert request.entity_keys["write_content_hash"] == _write_content_hash("Write", parameters)
    for event in events[1:]:
        result = graph.nodes["tool-result:t:" + event.event_id]
        excerpt, truncated = _tool_result_excerpt({"content": event.content})
        assert result.entity_keys["result_excerpt"] == excerpt
        assert result.entity_keys["result_excerpt_truncated"] == str(truncated).lower()
        assert result.entity_keys["request_at"] == "0.0"
        assert result.entity_keys["request_signature"] == request.entity_keys["request_signature"]


def test_codex_result_fingerprint_ignores_only_wrapper_timing_headers():
    from src.engine.evaluation.replay import _result_fingerprint_text

    first = "Chunk ID: a\nWall time: 1 seconds\nOriginal token count: 10\nOutput:\nWall time: literal body\n"
    second = "Chunk ID: b\nWall time: 9 seconds\nOriginal token count: 99\nOutput:\nWall time: literal body\n"
    assert _result_fingerprint_text(first) == _result_fingerprint_text(second)
    assert "Wall time: literal body" in _result_fingerprint_text(first)


def _call(name, arguments, *, trace_id="trace-1", call_id="trace-1-m0000c00"):
    if arguments is None:
        raw, parsed, status = None, None, "missing"
    elif isinstance(arguments, str):
        raw = arguments
        try:
            parsed = json.loads(raw)
            status = "valid"
        except json.JSONDecodeError:
            parsed, status = None, "invalid_json"
    else:
        raw = json.dumps(arguments, ensure_ascii=False)
        parsed, status = arguments, "valid"
    return PendingCall(
        trace_id=trace_id,
        call_id=call_id,
        original_call_id=None,
        message_index=0,
        call_index=0,
        tool_name_raw=name,
        arguments_raw=raw,
        arguments=parsed,
        argument_status=status,
    )


def _event(trace_id, event_id, order_key, kind, **kwargs):
    return ReplayEvent(
        event_id=event_id,
        trace_id=trace_id,
        order_key=order_key,
        kind=kind,
        **kwargs,
    )


def _replay_call(
    trace_id, call_id, index, name="Read", arguments=None, batch_id=None, call_index=0
):
    return replace(
        _call(
            name,
            arguments,
            trace_id=trace_id,
            call_id=call_id,
        ),
        message_index=index,
        call_index=call_index,
        original_call_id=f"original-{call_id}",
        batch_id=batch_id,
    )


def _trace(trace_id, calls, events):
    return TraceBundle(
        trace_id=trace_id,
        source="github",
        channel="test",
        dialect="entire-claude",
        cwd="/repo",
        path_platform="posix",
        calls=tuple(calls),
        events=tuple(events),
    )


class _RecordingDetector:
    def __init__(self, verdict="REDUNDANT"):
        self.verdict = verdict
        self.seen = []

    def predict(self, graph, pending_call, rule1_state):
        self.seen.append((graph, pending_call, tuple(rule1_state)))
        return {"verdict": self.verdict}


def _j36_trace():
    trace_id = "t-j36"
    events = [
        _event(trace_id, "u0", (0,), "message", role="user", origin="human",
               content="Please inspect src/a.py and explain it."),
    ]
    calls = []
    index = 1
    for number in range(3):
        call_id = f"c{number}"
        calls.append(_replay_call(
            trace_id, call_id, number, name="Read",
            arguments={"file_path": "src/a.py"}, call_index=number,
        ))
        events.append(_event(
            trace_id, f"a{number}", (index,), "message", role="assistant",
            origin="agent", content=f"Reading the file again ({number}).",
            visible_text=f"Reading the file again ({number}).",
        ))
        events.append(_event(
            trace_id, f"tc{number}", (index + 1,), "tool_call",
            call_id=call_id, tool_name_raw="Read",
            arguments={"file_path": "src/a.py"}, argument_status="valid",
        ))
        events.append(_event(
            trace_id, f"tr{number}", (index + 2,), "tool_result",
            call_id=call_id, content="same body",
            status="success", result_status="complete",
        ))
        index += 3
    return _trace(trace_id, calls, events)


def test_j36_replay_prediction_callback_order_and_identity():
    trace = _j36_trace()
    trace = replace(trace, calls=tuple(replace(c, call_index=i) for i, c in enumerate(trace.calls)))
    seen = []
    result = replay_trace(trace, _RecordingDetector(), on_prediction=seen.append)
    assert [p.call_id for p in seen] == [c.call_id for c in trace.calls]
    assert len(seen) == len(result.predictions)
    assert all(a is b for a, b in zip(seen, result.predictions))


def test_adapt_call_preserves_claude_file_semantics_and_exact_read_scope():
    arguments = {"file_path": "src/parser.py", "offset": 20, "limit": 7}
    call = _call("Read", arguments)
    grep = _call("Grep", {"pattern": "TODO", "path": "src", "glob": "*.py"})

    adapted = adapt_call(
        call,
        {
            "source": "github",
            "dialect": "entire-claude",
            "cwd": "C:/repo",
            "path_platform": "windows",
        },
    )

    assert adapted.operation == "file_read"
    assert adapted.parameters == arguments
    assert adapted.read_targets == ("src/parser.py",)
    assert adapted.tool_action.tool_name == "Read"
    assert adapted.tool_action.execution_mode == "in_process"
    assert adapted.identity_key[-2:] == ("C:/repo", "windows")
    assert (
        adapt_call(grep, {"source": "github", "dialect": "entire-claude"}).parameters[
            "pattern"
        ]
        == "TODO"
    )


def test_adapt_call_uses_shared_shell_identity_and_keeps_cwd_in_scope():
    arguments = {"cmd": "pytest tests/test_parser.py", "workdir": "/repo"}
    call = _call("exec_command", arguments)

    adapted = adapt_call(
        call,
        {
            "source": "github",
            "dialect": "entire-codex",
            "cwd": "/fallback",
            "path_platform": "posix",
        },
    )
    other_cwd = adapt_call(
        _call("exec_command", {"cmd": arguments["cmd"], "workdir": "/another-root"}),
        {"source": "github", "dialect": "entire-codex", "path_platform": "posix"},
    )

    assert adapted.operation == "shell_command"
    assert adapted.tool_action.tool_name == "Bash"
    assert adapted.tool_action.command == "pytest tests/test_parser.py"
    assert adapted.cwd == "/repo"
    assert adapted.identity_key != other_cwd.identity_key


def test_adapt_call_does_not_turn_undecodable_exec_or_stdin_into_shell_commands():
    javascript = _call("exec", "const out = await tools.exec_command({cmd: which});")
    stdin = _call(
        "write_stdin",
        {"session_id": "process-1", "chars": "", "yield_time_ms": 1000},
        call_id="trace-1-m0001c00",
    )

    exec_call = adapt_call(javascript, {"source": "github", "dialect": "entire-codex"})
    stdin_call = adapt_call(stdin, {"source": "github", "dialect": "entire-codex"})

    assert exec_call.operation == "generic_tool"
    assert exec_call.tool_action.execution_mode == "unknown"
    assert exec_call.tool_action.command is None
    assert stdin_call.operation == "process_io"
    assert stdin_call.tool_action.command is None


_CODEX_CONTEXT = {"source": "github", "dialect": "entire-codex", "cwd": "/trace",
                  "path_platform": "posix"}


@pytest.mark.parametrize(
    ("code", "operation", "tool_name", "command", "cwd", "write_targets"),
    [
        (
            (
                'const r = await tools.exec_command({ cmd: "sed -n \'1,80p\' src/a.ts", '
                'workdir: "/repo", max_output_tokens: 12000, yield_time_ms: 10000 });\ntext(r.output);'
            ),
            "shell_command", "Bash", "sed -n '1,80p' src/a.ts", "/repo", None,
        ),
        (
            (
                'const r = await tools.exec_command({"cmd":"git status --short"}); '
                'text(JSON.stringify(r));'
            ),
            "shell_command", "Bash", "git status --short", "/trace", None,
        ),
        (
            'let r = await tools.exec_command({ cmd: "pnpm test" });\ntext(r);',
            "shell_command", "Bash", "pnpm test", "/trace", None,
        ),
        (
            (
                'const r = await tools.shell_command({"command":"Get-Content -Raw docs.md"});\n'
                'text(JSON.stringify({output:r.output,metadata:{exit_code:r.exit_code}}));'
            ),
            "shell_command", "Bash", "Get-Content -Raw docs.md", "/trace", None,
        ),
        (
            'const r = await tools.exec_command({ cmd: `pwd` }); text(r.output);',
            "shell_command", "Bash", "pwd", "/trace", None,
        ),
        (
            (
                'const r = await tools.exec_command({cmd: "pwd"}); text(r.output);\n'
                'text(ALL_TOOLS.map(t => t.name).join(","));'
            ),
            "shell_command", "Bash", "pwd", "/trace", None,
        ),
        (
            r'const r = await tools.apply_patch({patch:"*** Begin Patch\n*** Add File: c.md\n+x\n*** End Patch"}); text(r);',
            "patch", "Edit", None, "/trace", ("c.md",),
        ),
        (
            'await tools.write_stdin({session_id: 1, chars: "y\\n"});',
            "process_io", "write_stdin", None, "/trace", None,
        ),
        (
            (
                r'const patch = "*** Begin Patch\n*** Update File: /repo/a.ts\n@@\n-x\n+y\n*** End Patch";'
                '\ntext(await tools.apply_patch(patch));'
            ),
            "patch", "Edit", None, "/trace", ("/repo/a.ts",),
        ),
        (
            r'text(await tools.apply_patch("*** Begin Patch\n*** Add File: b.md\n+hi\n*** End Patch"));',
            "patch", "Edit", None, "/trace", ("b.md",),
        ),
    ],
)
def test_adapt_call_maps_a_single_tool_codex_exec_to_the_wrapped_tool(
    code, operation, tool_name, command, cwd, write_targets
):
    call = _call("exec", code)

    adapted = adapt_call(call, _CODEX_CONTEXT)

    assert adapted.operation == operation
    assert adapted.tool_action.tool_name == tool_name
    assert adapted.tool_action.command == command
    assert adapted.cwd == cwd
    assert adapted.write_targets == write_targets
    assert adapted.call is call
    assert (adapted.parameters, adapted.parameter_status) == (code, "invalid_json")


@pytest.mark.parametrize(
    "code",
    [
        'const r = await tools.exec_command({cmd: command}); text(r.output);',
        'const r = await tools.exec_command({cmd: `pw${x}d`}); text(r.output);',
        'text(await tools.exec_command("pwd"));',
        (
            'let patch = ""; for (const line of lines) { patch += line; } '
            'text(await tools.apply_patch(patch));'
        ),
        'const fs = require("fs"); tools.exec_command({cmd: "ls"});',
        'x.tools.exec_command({cmd: "ls"});',
        'const t = tools; t.exec_command({cmd: "ls"});',
        'tools.f(tools.exec_command({cmd: "ls"}));',
        'tools.exec_command({cmd: "a"}); tools.exec_command({cmd: other});',
        'await tools.update_plan({plan: [{step: "a", status: "in_progress"}]});',
    ],
)
def test_adapt_call_leaves_other_codex_exec_javascript_generic(code):
    adapted = adapt_call(_call("exec", code), _CODEX_CONTEXT)

    assert adapted.operation == "generic_tool"
    assert adapted.tool_action.execution_mode == "unknown"
    assert adapted.tool_action.command is None


@pytest.mark.parametrize(
    ("code", "members"),
    [
        (
            'const rs = await Promise.allSettled([\n'
            '  tools.exec_command({cmd: "git status"}),\n'
            '  tools.write_stdin({session_id: 1, chars: "y\\n"}),\n'
            '  tools.shell_command({command: "Get-Content -Raw a.md"})\n'
            ']);\nfor (const r of rs) text(r);',
            (
                ("exec_command", {"cmd": "git status"}),
                ("write_stdin", {"session_id": 1, "chars": "y\n"}),
                ("exec_command", {"cmd": "Get-Content -Raw a.md"}),
            ),
        ),
        (
            'const rs = await Promise.all([tools.exec_command({cmd: "pwd"}), '
            'tools.exec_command({cmd: "ls"})]); for (const r of rs) text(r.output);',
            (("exec_command", {"cmd": "pwd"}), ("exec_command", {"cmd": "ls"})),
        ),
        (
            'text(await tools.exec_command({cmd: "git status"}));\n'
            'text(await tools.mystery({path: "a.py"}));',
            (
                ("exec_command", {"cmd": "git status"}),
                ("generic_tool", {"tool": "mystery", "arguments": {"path": "a.py"}}),
            ),
        ),
    ],
)
def test_adapt_call_decodes_codex_exec_multi_call_into_compound(code, members):
    adapted = adapt_call(_call("exec", code), _CODEX_CONTEXT)

    assert adapted.operation == "compound_tool"
    assert adapted.nested_calls == members


def test_adapt_call_does_not_adapt_exec_javascript_outside_codex():
    code = 'text(await tools.exec_command({ cmd: "pwd" }));'

    adapted = adapt_call(
        _call("exec", code),
        {"source": "github", "dialect": "specstory", "cwd": "/repo"},
    )

    assert adapted.operation == "generic_tool"
    assert adapted.tool_action.command is None


def test_adapt_call_extracts_only_explicit_apply_patch_targets():
    patch = "*** Begin Patch\n*** Update File: src/a.py\n@@ -1 +1 @@\n-old\n+new\n*** End Patch"
    adapted = adapt_call(
        _call("apply_patch", {"patch": patch}),
        {"source": "github", "dialect": "entire-codex", "cwd": "/repo"},
    )
    unheaded = adapt_call(
        _call("apply_patch", {"patch": "change src/b.py to use the new helper"}),
        {"source": "github", "dialect": "entire-codex", "cwd": "/repo"},
    )

    assert adapted.operation == "patch"
    assert adapted.tool_action.tool_name == "Edit"
    assert adapted.write_targets == ("src/a.py",)
    assert adapted.call.call_id == "trace-1-m0000c00"
    assert unheaded.write_targets is None


def test_request_cwd_from_the_call_event_resolves_relative_paths():
    calls = (_replay_call("t", "x", 0, "exec_command", {"cmd": "git status"}),
             _replay_call("t", "y", 1, "exec_command", {"cmd": "git status", "workdir": "/own"}))
    events = (
        _event("t", "q1", (0,), "tool_call", call_id="x", cwd="/repo/sub"),
        _event("t", "q2", (1,), "tool_call", call_id="y", cwd="/repo/sub"),
    )
    trace = replace(_trace("t", calls, events), dialect="entire-codex", cwd=None)
    state = ReplayState(trace)
    state.observe_call_requests(events)
    assert state._adapted["x"].cwd == "/repo/sub"
    assert state._adapted["y"].cwd == "/own"
    assert adapt_call(calls[0], trace).cwd is None


def test_graph_nodes_carry_evidence_as_of_their_own_request():
    calls = tuple(_replay_call("t", call_id, index, "Read", {"file_path": "/repo/a.py"})
                  for index, call_id in enumerate(("r1", "r2")))
    events = (
        _event("t", "q1", (0,), "tool_call", call_id="r1"),
        _event("t", "a1", (1,), "tool_result", call_id="r1", content="body",
               status="success", result_status="complete"),
        _event("t", "q2", (2,), "tool_call", call_id="r2"),
        _event("t", "a2", (3,), "tool_result", call_id="r2", content="body",
               status="success", result_status="complete"),
    )
    state = ReplayState(_trace("t", calls, events))
    for event in events[:2]:
        state.observe(event)
    pending = state.project_pending(calls[1]).graph.nodes["tool-execution:t:r2"].entity_keys
    assert json.loads(pending["evidence_valid_observations"]) == [
        {"tool_use_id": "t:r1", "truncated": False, "ranges": {"/repo/a.py": [1, 2000]}}]
    assert (pending["evidence_observation"], pending["evidence_change"]) == ("file_read", "none")
    assert json.loads(pending["evidence_request_ranges"]) == {"/repo/a.py": [1, 2000]}
    for event in events[2:]:
        state.observe(event)
    graph, _actions = state.full_graph()
    assert graph.nodes["tool-execution:t:r1"].entity_keys["evidence_valid_observations"] == "[]"
    assert (graph.nodes["tool-execution:t:r2"].entity_keys["evidence_valid_observations"]
            == pending["evidence_valid_observations"])


def test_apply_patch_records_every_written_path_and_rejects_partial_patches():
    from src.engine.evaluation.replay import _call_entity_keys

    context = {"source": "github", "dialect": "entire-codex", "cwd": "/repo"}
    moved = adapt_call(_call("apply_patch", (
        "*** Begin Patch\n*** Update File: a.py\n@@\n-x\n+y\n*** Add File: b.py\n+new\n"
        "*** Update File: old.py\n*** Move to: new.py\n@@\n-p\n+q\n*** End Patch")), context)
    keys = _call_entity_keys(moved)
    assert json.loads(keys["write_paths"]) == ["/repo/a.py", "/repo/b.py", "/repo/old.py", "/repo/new.py"]
    assert keys["tool_name"] == "Edit"
    assert "file_path" not in keys
    assert "touched_file_paths" not in keys

    single = _call_entity_keys(adapt_call(_call("apply_patch", (
        "*** Begin Patch\n*** Delete File: gone.py\n*** End Patch")), context))
    assert (single["file_path"], json.loads(single["write_paths"])) == ("/repo/gone.py", ["/repo/gone.py"])

    for partial in ("*** Begin Patch\n*** Update File: a.py\n+x",
                    "*** Begin Patch\n*** Rename File: a.py\n*** End Patch",
                    "*** Begin Patch\n*** End Patch"):
        adapted = adapt_call(_call("apply_patch", partial), context)
        assert adapted.write_targets is None
        assert "write_paths" not in _call_entity_keys(adapted)


def test_adapt_call_maps_cline_file_tools_only_with_known_parameter_protocol():
    read = adapt_call(
        _call("read_file", {"path": "src/a.py", "offset": 3, "limit": 4}),
        {"source": "github", "dialect": "cline"},
    )
    incomplete = adapt_call(
        _call("write_to_file", "opaque parameters"),
        {"source": "github", "dialect": "cline"},
    )
    write = adapt_call(
        _call("write_to_file", {"path": "src/a.py", "content": "replacement"}),
        {"source": "github", "dialect": "cline"},
    )
    xml_command = adapt_call(
        _call(
            "execute_command",
            "<execute_command><command>pytest</command></execute_command>",
        ),
        {"source": "github", "dialect": "cline", "cwd": "/repo"},
    )

    assert read.operation == "file_read"
    assert read.read_targets == ("src/a.py",)
    assert read.parameters["offset"] == 3
    assert incomplete.operation == "generic_tool"
    assert incomplete.write_targets is None
    assert write.operation == "file_write"
    assert write.write_targets == ("src/a.py",)
    assert xml_command.operation == "shell_command"
    assert xml_command.tool_action.command == "pytest"


def test_adapt_call_keeps_apb_remote_tools_and_full_operation_parameters():
    search_args = {"query_list": ["first query", "second query"]}
    fetch_args = {"url": "https://example.test/doc", "purpose": "verify the API"}
    gaia_search = adapt_call(
        _call("search", search_args),
        {"source": "apb", "channel": "GAIA", "cwd": "/repo"},
    )
    hotpot_search = adapt_call(
        _call("search", search_args),
        {"source": "apb", "channel": "HotpotQA", "cwd": "/repo"},
    )
    fetch = adapt_call(
        _call("fetch_url", fetch_args),
        {"source": "apb", "channel": "GAIA"},
    )
    fetch_other_purpose = adapt_call(
        _call("fetch_url", {**fetch_args, "purpose": "compare the schema"}),
        {"source": "apb", "channel": "GAIA"},
    )
    remote_read = adapt_call(
        _call(
            "read_file",
            {"uri": "https://example.test/paper.pdf", "purpose": "extract table"},
        ),
        {"source": "apb", "channel": "GAIA"},
    )

    assert gaia_search.operation == "remote_search"
    assert gaia_search.parameters == search_args
    assert gaia_search.identity_key != hotpot_search.identity_key
    assert fetch.operation == "remote_fetch"
    assert fetch.parameters == fetch_args
    assert fetch.identity_key != fetch_other_purpose.identity_key
    assert remote_read.operation == "remote_read"
    assert remote_read.read_targets == ()


def test_adapt_call_reads_bfcl_and_tau2_queries_and_keeps_their_writes_generic():
    def adapted(name, channel):
        return adapt_call(_call(name, {"id": "1"}), {"source": "apb", "channel": channel})

    assert adapted("get_user_details", "Tau2").operation == "read_only_query"
    assert adapted("check_status_bar", "Tau2").operation == "read_only_query"
    assert adapted("displayCarStatus", "BFCL").operation == "remote_read"
    assert adapted("ls", "BFCL").operation == "remote_read"
    # Writes and anything that changes what later queries see stay generic.
    assert adapted("book_reservation", "Tau2").operation == "generic_tool"
    assert adapted("toggle_airplane_mode", "Tau2").operation == "generic_tool"
    assert adapted("startEngine", "BFCL").operation == "generic_tool"
    assert adapted("cd", "BFCL").operation == "generic_tool"
    assert adapted("get_current_speed", "BFCL").operation == "generic_tool"
    # The lists are per subset.
    assert adapted("ls", "Tau2").operation == "generic_tool"
    assert adapted("get_user_details", "GAIA").operation == "generic_tool"


@pytest.mark.parametrize("name", sorted(_TAU2_READ_TOOLS))
def test_tau2_queries_are_local_readonly_observations(name):
    from src.engine.modeling.observation.evidence import call_evidence
    from src.engine.detection.redundancy.structural_facts import _dependency_resource
    from src.engine.modeling.graph.nodes import BehaviorNode

    adapted = adapt_call(_call(name, {"id": "1"}), {"source": "apb", "channel": "tau2"})
    assert adapted.operation == ("pure_computation" if name == "calculate" else "read_only_query")
    evidence = call_evidence(adapted)
    assert (evidence.observation, evidence.change) == ("read_only_command", "none")
    node = BehaviorNode(node_id="q", kind="tool_execution", node_mode="normalized",
                        what=name, entity_keys={"tool_name": name, "operation": adapted.operation,
                                               "evidence_observation": evidence.observation,
                                               "evidence_change": evidence.change}, source_refs=[],
                        when_start=0, when_end=0)
    assert _dependency_resource(node)[0] != "external"


@pytest.mark.parametrize("source,channel,name,operation", [
    ("apb", "bfcl", "get_order_details", "remote_read"),
    ("apb", "bfcl", "add", "remote_read"),
    ("apb", "gaia", "get_order_details", "generic_tool"),
    ("github", "tau2", "get_order_details", "generic_tool"),
    ("github", "tau2", "calculate", "generic_tool"),
    ("github", "", "WebFetch", "remote_fetch"),
    ("github", "", "WebSearch", "remote_search"),
    ("github", "", "web_search", "remote_search"),
    ("github", "", "web_fetch", "remote_fetch"),
    ("github", "", "fetch_webpage", "remote_fetch"),
])
def test_tau2_classification_preserves_other_tools(source, channel, name, operation):
    from src.engine.modeling.observation.evidence import call_evidence

    adapted = adapt_call(_call(name, {"id": "1", "url": "https://example.test", "query": "q"}),
                         {"source": source, "channel": channel,
                          "dialect": "entire-claude" if name in {"WebFetch", "WebSearch"} else "specstory"})
    assert adapted.operation == operation
    if operation.startswith("remote_"):
        assert call_evidence(adapted).observation == "web"


def _tau2_repeat_graph(name, arguments, between=(), *, first_result='{"value": "same"}',
                       second_arguments=None, context_event=None):
    from pathlib import Path
    from src.engine.evaluation.trace import _apb_events

    def request(call_id, args):
        return {"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function", "function": {
                "name": name, "arguments": json.dumps(args)}}]}

    messages = [{"role": "user", "content": "Look up the record."}, request("a", arguments),
                {"role": "tool", "tool_call_id": "a", "content": first_result},
                *between, request("b", arguments if second_arguments is None else second_arguments),
                {"role": "tool", "tool_call_id": "b", "content": first_result}]
    calls, events = _apb_events(trace_id="t", messages=messages, source_path=Path("tau2.jsonl"),
                                line_number=1, subset="tau2")
    if context_event is not None:
        position = next(i for i, event in enumerate(events) if event.kind == "tool_result") + 1
        events = list(events)
        events.insert(position, _event("t", "compact", (position,), context_event,
                                       source_ref={"compacted_tool_ids": ["a"]}))
        events = tuple(replace(event, order_key=(i,)) for i, event in enumerate(events))
    state = ReplayState(TraceBundle(trace_id="t", source="apb", channel="tau2",
                                    calls=calls, events=events))
    for event in events:
        state.observe(event)
    graph, _ = state.full_graph()
    return graph, calls[-1].call_id


@pytest.mark.parametrize("name,arguments", [
    ("calculate", {"expression": "240 * 0.8"}),
    ("get_reservation_details", {"reservation_id": "HATH3M"}),
    ("get_order_details", {"order_id": "#W0000001"}),
])
@pytest.mark.parametrize("barrier", ["none", "user", "update_reservation_flights",
                                    "cancel_reservation", "book_reservation"])
def test_tau2_exact_repeats_respect_environment_changes(monkeypatch, name, arguments, barrier):
    from src.engine.detection.redundancy.structural_facts import _detect_zero_info_repeat

    monkeypatch.setenv("RQ1_A3_READONLY_REPEAT", "1")
    between = []
    if barrier == "user":
        between = [{"role": "user", "content": "Check again."}]
    elif barrier != "none":
        between = [{"role": "assistant", "content": "", "tool_calls": [{"id": "w",
                    "function": {"name": barrier, "arguments": '{"reservation_id":"HATH3M"}'}}]},
                   {"role": "tool", "tool_call_id": "w", "content": '{"success": true}'}]
    graph, pending = _tau2_repeat_graph(name, arguments, between)
    hits = _detect_zero_info_repeat(graph)
    expected = barrier == "none" or name == "calculate" and barrier != "user"
    assert any(graph.nodes[node_id].entity_keys.get("call_id") == pending
               for node_id in hits) == expected


@pytest.mark.parametrize("case", ["different_arguments", "failed_first"])
def test_tau2_nonrepeats_stay_unflagged(monkeypatch, case):
    from src.engine.detection.redundancy.structural_facts import _detect_zero_info_repeat

    monkeypatch.setenv("RQ1_A3_READONLY_REPEAT", "1")
    kwargs = ({"second_arguments": {"order_id": "#W2"}} if case == "different_arguments"
              else {"first_result": '{"error": "Order not found"}'})
    graph, pending = _tau2_repeat_graph("get_order_details", {"order_id": "#W1"}, **kwargs)
    assert not any(graph.nodes[node_id].entity_keys.get("call_id") == pending
                   for node_id in _detect_zero_info_repeat(graph))


@pytest.mark.parametrize("name", ["calculate", "get_order_details"])
@pytest.mark.parametrize("context_event", ["context_reset", "context_trim"])
def test_tau2_compaction_only_invalidates_state_queries(monkeypatch, name, context_event):
    from src.engine.detection.redundancy.structural_facts import _detect_zero_info_repeat

    monkeypatch.setenv("RQ1_A3_READONLY_REPEAT", "1")
    graph, pending = _tau2_repeat_graph(name, {"id": "1"}, context_event=context_event)
    assert any(graph.nodes[node_id].entity_keys.get("call_id") == pending
               for node_id in _detect_zero_info_repeat(graph)) == (name == "calculate")


def test_adapt_call_retains_unknown_tool_as_generic():
    arguments = {"query": "custom operation", "extra": [1, 2]}
    adapted = adapt_call(
        _call("custom_tool", arguments),
        {"source": "github", "dialect": "entire-codex"},
    )

    assert adapted.operation == "generic_tool"
    assert adapted.parameters == arguments
    assert adapted.tool_action.tool_name == "custom_tool"
    assert adapted.tool_action.execution_mode == "unknown"


def test_adapt_call_reports_malformed_raw_json_for_mapping_inputs():
    adapted = adapt_call(
        {
            "tool_name_raw": "Read",
            "arguments_raw": '{"file_path":',
        },
        {"source": "github", "dialect": "entire-claude"},
    )

    assert adapted.operation == "file_read"
    assert adapted.parameters == '{"file_path":'
    assert adapted.parameter_status == "invalid_json"


def test_replay_observes_each_request_and_intervening_event_before_next_sibling():
    trace_id = "trace-r"
    c1 = _replay_call(trace_id, "c1", 1, arguments={"file_path": "a.py"}, batch_id="b1")
    c2 = _replay_call(
        trace_id,
        "c2",
        1,
        arguments={"file_path": "b.py"},
        batch_id="b1",
        call_index=1,
    )
    c3 = _replay_call(trace_id, "c3", 3, arguments={"file_path": "c.py"})
    events = (
        _event(
            trace_id,
            "user",
            (0, 0, 0),
            "message",
            role="user",
            origin="human",
            content="inspect files",
        ),
        _event(
            trace_id, "call-c1", (1, 0, 1), "tool_call", call_id="c1", batch_id="b1"
        ),
        _event(
            trace_id,
            "same-message-text",
            (1, 1, 0),
            "message",
            role="assistant",
            origin="agent",
            content="both calls were emitted together",
        ),
        _event(
            trace_id, "call-c2", (1, 2, 1), "tool_call", call_id="c2", batch_id="b1"
        ),
        _event(
            trace_id,
            "result-c2",
            (2, 0, 2),
            "tool_result",
            call_id="c2",
            content=None,
            status="unknown",
            result_status="missing",
        ),
        _event(
            trace_id,
            "result-c1",
            (2, 1, 2),
            "tool_result",
            call_id="c1",
            content="contents",
            status="success",
            result_status="complete",
        ),
        _event(trace_id, "call-c3", (3, 0, 1), "tool_call", call_id="c3"),
    )
    detector = _RecordingDetector()

    replay = replay_trace(_trace(trace_id, (c1, c2, c3), events), detector)

    assert [record.call_id for record in replay.predictions] == ["c1", "c2", "c3"]
    assert replay.predictions[0].prefix_hash != replay.predictions[1].prefix_hash
    first_graph, _, _ = detector.seen[0]
    second_graph, _, _ = detector.seen[1]
    assert {
        node.entity_keys.get("call_id")
        for node in first_graph.nodes.values()
        if node.kind == "tool_execution"
    } == {"c1"}
    assert {
        node.entity_keys.get("call_id")
        for node in second_graph.nodes.values()
        if node.kind == "tool_execution"
    } == {"c1", "c2"}
    assert any(
        node.what == "both calls were emitted together"
        for node in second_graph.nodes.values()
    )

    third_graph, _, rule1_state = detector.seen[2]
    assert {
        node.entity_keys.get("call_id")
        for node in third_graph.nodes.values()
        if node.kind == "tool_execution"
    } == {"c1", "c2", "c3"}
    assert any(
        node.what == "both calls were emitted together"
        for node in third_graph.nodes.values()
    )
    result_nodes = {
        node.entity_keys.get("call_id"): node
        for node in third_graph.nodes.values()
        if node.kind == "tool_result"
    }
    assert result_nodes["c1"].entity_keys["result_hash"]
    assert "result_hash" not in result_nodes["c2"].entity_keys
    assert result_nodes["c1"].what == "tool result: contents"
    assert len(rule1_state) == 1
    assert rule1_state[0].target == "/repo/a.py"
    assert all(
        record.prediction["verdict"] == "REDUNDANT" for record in replay.predictions
    )


def test_native_siblings_see_prior_requests_without_future_results_and_results_merge():
    trace_id = "trace-native-parallel"
    c1 = _replay_call(
        trace_id,
        "c1",
        1,
        arguments={"file_path": "a.py"},
        batch_id="assistant-turn-1",
    )
    c2 = _replay_call(
        trace_id,
        "c2",
        1,
        arguments={"file_path": "b.py"},
        batch_id="assistant-turn-1",
        call_index=1,
    )
    c3 = _replay_call(trace_id, "c3", 3, arguments={"file_path": "c.py"})
    events = (
        _event(
            trace_id,
            "user",
            (0, 0),
            "message",
            role="user",
            origin="human",
            content="Inspect the three files.",
        ),
        _event(
            trace_id,
            "assistant-request",
            (1, 0),
            "message",
            role="assistant",
            origin="agent",
            content="I will inspect a.py and b.py in parallel.",
        ),
        _event(
            trace_id,
            "call-c1",
            (1, 1),
            "tool_call",
            call_id="c1",
            batch_id="assistant-turn-1",
        ),
        _event(
            trace_id,
            "call-c2",
            (1, 2),
            "tool_call",
            call_id="c2",
            batch_id="assistant-turn-1",
        ),
        _event(
            trace_id,
            "result-c1",
            (2, 0),
            "tool_result",
            call_id="c1",
            content="a.py contents",
            status="success",
            result_status="complete",
        ),
        _event(
            trace_id,
            "result-c2",
            (2, 1),
            "tool_result",
            call_id="c2",
            content="b.py contents",
            status="success",
            result_status="complete",
        ),
        _event(trace_id, "call-c3", (3, 0), "tool_call", call_id="c3"),
    )
    detector = _RecordingDetector()

    replay = replay_trace(_trace(trace_id, (c1, c2, c3), events), detector)

    assert replay.predictions[0].prefix_hash != replay.predictions[1].prefix_hash
    for index, (graph, pending, _) in enumerate(detector.seen[:2]):
        visible_calls = {
            node.entity_keys.get("call_id")
            for node in graph.nodes.values()
            if node.kind == "tool_execution"
        }
        assert visible_calls == ({"c1"} if index == 0 else {"c1", "c2"})
        assert not any(node.kind == "tool_result" for node in graph.nodes.values())
    graph = detector.seen[2][0]
    c1_node = f"tool-execution:{trace_id}:c1"
    c2_node = f"tool-execution:{trace_id}:c2"
    assert not any(
        {edge.source_node_id, edge.target_node_id} == {c1_node, c2_node}
        for edge in graph.edges.values()
    )
    chain = extract_chain(graph, f"tool-execution:{trace_id}:c3")
    assert {node.node_id for node in chain.upstream} >= {
        c1_node,
        c2_node,
        f"tool-result:{trace_id}:result-c1",
        f"tool-result:{trace_id}:result-c2",
    }


def test_replay_prediction_cannot_see_its_result_or_later_feedback_and_resets_per_run():
    trace_id = "trace-isolated"
    call = _replay_call(trace_id, "c1", 1, arguments={"file_path": "a.py"})

    def run(result_text, feedback):
        events = (
            _event(
                trace_id,
                "user",
                (0, 0, 0),
                "message",
                role="user",
                origin="human",
                content="read a.py",
            ),
            _event(trace_id, "call-c1", (1, 0, 1), "tool_call", call_id="c1"),
            _event(
                trace_id,
                "result-c1",
                (2, 0, 2),
                "tool_result",
                call_id="c1",
                content=result_text,
                status="success",
                result_status="complete",
            ),
            _event(
                trace_id,
                "feedback",
                (3, 0, 0),
                "message",
                role="user",
                origin="human",
                content=feedback,
            ),
        )
        detector = _RecordingDetector("NOT_REDUNDANT")
        replay = replay_trace(_trace(trace_id, (call,), events), detector)
        return detector, replay

    first_detector, first_replay = run("first output", "later feedback one")
    second_detector, second_replay = run(
        "different future output", "later feedback two"
    )

    first_graph, _, first_rule1 = first_detector.seen[0]
    second_graph, _, second_rule1 = second_detector.seen[0]
    first_pending = next(
        node
        for node in first_graph.nodes.values()
        if node.entity_keys.get("call_id") == "c1"
    )
    assert first_pending.kind == "tool_execution"
    assert first_pending.status == "unknown"
    assert first_pending.resource_usage is None
    assert "result_hash" not in first_pending.entity_keys
    assert (
        first_replay.predictions[0].prefix_hash
        == second_replay.predictions[0].prefix_hash
    )
    assert first_rule1 == second_rule1 == ()
    assert first_replay.state is not second_replay.state
    assert not any(
        node.what == "different future output" for node in second_graph.nodes.values()
    )


def test_replay_keeps_failure_compaction_write_and_truncated_result_boundaries():
    trace_id = "trace-boundaries"
    calls = (
        _replay_call(trace_id, "read-failed", 1, arguments={"file_path": "a.py"}),
        _replay_call(
            trace_id,
            "write-failed",
            3,
            name="Write",
            arguments={"file_path": "b.py", "content": "new"},
        ),
        _replay_call(trace_id, "read-truncated", 5, arguments={"file_path": "c.py"}),
        _replay_call(trace_id, "read-after", 7, arguments={"file_path": "d.py"}),
    )
    events = (
        _event(
            trace_id,
            "user",
            (0, 0),
            "message",
            role="user",
            origin="human",
            content="inspect",
        ),
        _event(
            trace_id, "call-read-failed", (1, 0), "tool_call", call_id="read-failed"
        ),
        _event(
            trace_id,
            "result-read-failed",
            (2, 0),
            "tool_result",
            call_id="read-failed",
            content="permission denied",
            status="error",
            result_status="complete",
        ),
        _event(trace_id, "compact", (2, 1), "context_reset", content="summary"),
        _event(
            trace_id, "call-write-failed", (3, 0), "tool_call", call_id="write-failed"
        ),
        _event(
            trace_id,
            "result-write-failed",
            (4, 0),
            "tool_result",
            call_id="write-failed",
            content="disk error",
            status="error",
            result_status="complete",
        ),
        _event(
            trace_id,
            "call-read-truncated",
            (5, 0),
            "tool_call",
            call_id="read-truncated",
        ),
        _event(
            trace_id,
            "result-read-truncated",
            (6, 0),
            "tool_result",
            call_id="read-truncated",
            content="partial output",
            status="success",
            result_status="truncated",
        ),
        _event(trace_id, "call-read-after", (7, 0), "tool_call", call_id="read-after"),
    )
    detector = _RecordingDetector()

    replay_trace(_trace(trace_id, calls, events), detector)

    _, _, before_write_result = detector.seen[1]
    assert [action.subtype for action in before_write_result] == [
        "file_read",
        "compaction",
    ]
    after_truncated_read = detector.seen[3][0]
    truncated_node = next(
        node
        for node in after_truncated_read.nodes.values()
        if node.entity_keys.get("call_id") == "read-truncated"
        and node.kind == "tool_result"
    )
    # Explicit success does not prove that the returned read range is complete.
    assert truncated_node.status == "completed"
    assert "result_hash" not in truncated_node.entity_keys
    assert [action.subtype for action in detector.seen[3][2]] == [
        "file_read",
        "compaction",
        "write",
        "file_read",
    ]
    assert detector.seen[3][2][-1].observable is False


def test_replay_requires_ordered_events_for_indexed_calls():
    trace_id = "trace-no-events"
    call = _replay_call(trace_id, "c1", 1, arguments={"file_path": "a.py"})

    try:
        replay_trace(_trace(trace_id, (call,), ()), _RecordingDetector())
    except ValueError as error:
        assert "no ordered replay events" in str(error)
    else:
        raise AssertionError("replay accepted indexed calls without events")


def test_replay_state_rejects_out_of_order_events():
    trace_id = "trace-order"
    state = ReplayState(_trace(trace_id, (), ()))
    state.observe(
        _event(trace_id, "later", (2, 0), "message", role="user", content="later")
    )

    try:
        state.observe(
            _event(
                trace_id,
                "earlier",
                (1, 0),
                "message",
                role="assistant",
                content="earlier",
            )
        )
    except ValueError as error:
        assert "out of order" in str(error)
    else:
        raise AssertionError("out-of-order event was accepted")


def test_pending_projection_links_visible_message_history_and_user_prompt():
    trace_id = "trace-edges"
    call = replace(
        _replay_call(trace_id, "pending", 3, arguments={"file_path": "a.py"}),
        source_ref={"record_index": 3},
    )
    trace = _trace(
        trace_id,
        (call,),
        (
            _event(
                trace_id,
                "human",
                (0, 0),
                "message",
                role="user",
                origin="human",
                content="inspect a.py",
                source_ref={"record_index": 0},
            ),
            _event(
                trace_id,
                "client-prompt",
                (1, 0),
                "message",
                role="user",
                origin="client",
                content="environment details",
                source_ref={"record_index": 1},
            ),
            _event(
                trace_id,
                "assistant-text",
                (2, 0),
                "message",
                role="assistant",
                origin="agent",
                content="I will inspect it",
                source_ref={"record_index": 2},
            ),
        ),
    )
    state = ReplayState(trace)
    for event in trace.events:
        state.observe(event)

    projected = state.project_pending(call)
    pending = projected.graph.nodes[projected.pending_node_id]
    incoming = projected.graph.in_edges_of(projected.pending_node_id)
    prompts = [
        node
        for node in projected.graph.nodes.values()
        if node.kind == "prompt"
        and node.entity_keys.get("intent_source") == "user_prompt"
    ]
    client_prompt = next(
        node
        for node in projected.graph.nodes.values()
        if node.entity_keys.get("prompt_id") == "client-prompt"
    )

    assert pending.entity_keys["prompt_id"] == "human"
    assert len(prompts) == 1
    assert "intent_source" not in client_prompt.entity_keys
    assert len(incoming) == 1
    assert projected.graph.nodes[incoming[0].source_node_id].kind == "llm_decision"


def test_j37_replay_prediction_and_post_detectors():
    from src.engine.detection.redundancy.structural_facts import compute_structural_facts
    from src.engine.evaluation.detector import RQ1_PRE_DETECTORS, RQ1_POST_DETECTORS
    for name, args, expected in [
        ("Edit", {"file_path": "/a", "old_string": "missing", "new_string": "b"}, "replace_mismatch:v1"),
        ("Edit", {"file_path": "/a", "old_string": "a", "new_string": "a"}, "noop_write:v1"),
    ]:
        a = _call("Write", {"file_path": "/a", "content": "a"}, trace_id="t", call_id="a")
        b = _call(name, args, trace_id="t", call_id="b")
        events = (_event("t", "a", (0,), "tool_call", call_id="a"),
                  _event("t", "r", (1,), "tool_result", call_id="a", content="ok", status="success", result_status="complete"),
                  _event("t", "b", (2,), "tool_call", call_id="b"))
        state = ReplayState(_trace("t", (a, b), events))
        for event in events[:2]: state.observe(event)
        graph = state.project_pending(b).graph
        node = graph.nodes["tool-execution:t:b"]
        prediction = json.loads(node.entity_keys["evidence_write_prediction"])
        if "source" in prediction: assert prediction["source"] == "t:a"
        assert compute_structural_facts(graph, detectors=RQ1_PRE_DETECTORS)[node.node_id].kind == expected
        assert all(f.kind != expected for f in compute_structural_facts(graph).values())
        state.observe(events[2])
        assert "evidence_write_prediction" not in state.full_graph()[0].nodes[node.node_id].entity_keys
    assert RQ1_PRE_DETECTORS[-5:] == ("replace_mismatch", "noop_write", "subagent_task_repeat", "create_existing", "write_read_back")
    assert RQ1_POST_DETECTORS[-6:] == ("poll_repeat", "search_seen", "reply_repeat", "write_read_back", "known_premise", "reply_conditions")
    assert "repeat_error" not in RQ1_POST_DETECTORS


def test_a4b_full_graph_records_full_content_for_a_failed_edit(monkeypatch):
    monkeypatch.setenv("RQ1_A3_KNOWN_CONTENT", "1")
    read = _call("Read", {"file_path": "/a"}, trace_id="t", call_id="r")
    edit = _call("Edit", {"file_path": "/a", "old_string": "missing", "new_string": "b"},
                 trace_id="t", call_id="e")
    for args, content, expected in [
        ({}, "     1→a\n     2→b", "true"),
        ({"offset": 2, "limit": 1}, "     2→b", None),
    ]:
        read = _call("Read", {"file_path": "/a", **args}, trace_id="t", call_id="r")
        events = (
            _event("t", "r", (0,), "tool_call", call_id="r"),
            _event("t", "rr", (1,), "tool_result", call_id="r", content=content,
                   status="success", result_status="complete"),
            _event("t", "e", (2,), "tool_call", call_id="e"),
            _event("t", "er", (3,), "tool_result", call_id="e",
                   content="String to replace not found in file.", status="error",
                   result_status="complete"),
        )
        state = ReplayState(_trace("t", (read, edit), events))
        for event in events:
            state.observe(event)
        node = state.full_graph()[0].nodes["tool-execution:t:e"]
        assert node.entity_keys.get("evidence_known_full_content") == expected


def test_repeat_error_same_error_after_changed_request(monkeypatch):
    """10-25 C.2: the same tool returns exactly an earlier error; a change, user words or a successful call in
    between clear the candidate, and an error that is only an exit status does not count.  The rule only
    proposes candidates; it never returns a verdict."""
    monkeypatch.setenv("RQ1_A3_REPEAT_ERROR_SAME_TOOL", "0")
    for switch in (
        "RQ1_A3_REPLY_INVALIDATE", "RQ1_A3_NO_CREATE_EXISTING",
        "RQ1_A3_ENV_UNAVAILABLE", "RQ1_A3_REPLACE_CTRL",
        "RQ1_A3_READONLY_REPEAT", "RQ1_A3_C2_WRITE", "RQ1_A3_C2_STALE",
        "RQ1_A3_C2_SAME_PREMISE", "RQ1_A3_E_R2_TWO", "RQ1_A3_D1_SPEC",
        "RQ1_A3_KNOWN_CONTENT", "RQ1_A3_B1_SPEC", "RQ1_A3_SUBAGENT_ANY_LEN",
        "RQ1_A3_ACTION_MAP", "RQ1_A3_MCP_READ", "RQ1_A3_POLL_ENDED",
        "RQ1_A3_WEB_TURN",
    ):
        monkeypatch.setenv(switch, "0")
    from src.engine.detection.redundancy.structural_facts import (
        compute_structural_facts, scan_repeat_error,
    )
    from src.engine.evaluation.detector import RQ1_PRE_DETECTORS, RQ1_POST_DETECTORS
    error = '{"error": "parameters is empty"}'
    for between, first_error, second_error, flagged in [
        (None, error, error, True), (None, error, '{"error": "other"}', False),
        ("write", error, error, False), ("user", error, error, False),
        ("read", error, error, False), (None, "Exit code 1", "Exit code 1", False),
    ]:
        a = _call("search", {"query": "one"}, trace_id="t", call_id="a")
        b = _call("search", {"query": "two"}, trace_id="t", call_id="b")
        calls = [a, b]
        events = [_event("t", "a", (0,), "tool_call", call_id="a"),
                  _event("t", "ar", (1,), "tool_result", call_id="a", content=first_error, status="error", result_status="complete")]
        if between == "write":
            calls.insert(1, _call("Write", {"file_path": "/x", "content": "c"}, trace_id="t", call_id="w"))
            events += [_event("t", "w", (2,), "tool_call", call_id="w"),
                       _event("t", "wr", (3,), "tool_result", call_id="w", content="ok", status="success", result_status="complete")]
        elif between == "read":
            calls.insert(1, _call("Read", {"file_path": "/x"}, trace_id="t", call_id="w"))
            events += [_event("t", "w", (2,), "tool_call", call_id="w"),
                       _event("t", "wr", (3,), "tool_result", call_id="w", content="x", status="success", result_status="complete")]
        elif between == "user":
            events.append(_event("t", "u", (2,), "message", role="user", origin="human", content="try again"))
        events += [_event("t", "b", (4,), "tool_call", call_id="b"),
                   _event("t", "br", (5,), "tool_result", call_id="b", content=second_error, status="error", result_status="complete")]
        events = tuple(replace(event, source_ref={"turn_index": i, "message_index": i}) for i, event in enumerate(events))
        trace = replace(_trace("t", tuple(calls), events), source="apb", channel="gaia")
        state = ReplayState(trace)
        for event in events[:-2]: state.observe(event)
        prefix = state.project_pending(b).graph
        assert "tool-execution:t:b" not in scan_repeat_error(prefix)
        assert all(f.kind != "repeat_error:v2" for f in compute_structural_facts(prefix, detectors=RQ1_PRE_DETECTORS).values())
        for event in events[-2:]: state.observe(event)
        graph, _ = state.full_graph()
        candidate = scan_repeat_error(graph).get("tool-execution:t:b")
        assert (candidate is not None) is flagged, (between, first_error, second_error)
        facts = compute_structural_facts(graph, detectors=(*RQ1_PRE_DETECTORS, *RQ1_POST_DETECTORS))
        assert all(f.kind != "repeat_error:v2" for f in facts.values())
        assert all(f.kind != "repeat_error:v2" for f in compute_structural_facts(graph).values())
        if candidate is not None:
            assert candidate.later_call_id == "tool-execution:t:b"
            assert candidate.earlier_call_id == "tool-execution:t:a"
            assert candidate.earlier_error_id == "tool-result:t:ar"


def _repeat_error_pair_graph(first_tool: str, second_tool: str, error: str):
    """Two failed calls of the given tools with exactly the same error text."""
    a = _call(first_tool, {}, trace_id="t", call_id="a")
    b = _call(second_tool, {}, trace_id="t", call_id="b")
    events = (
        _event("t", "p", (0,), "message", role="user", origin="human", content="find it"),
        _event("t", "a", (1,), "tool_call", call_id="a"),
        _event("t", "ar", (2,), "tool_result", call_id="a", content=error,
               status="error", result_status="complete"),
        _event("t", "b", (3,), "tool_call", call_id="b"),
        _event("t", "br", (4,), "tool_result", call_id="b", content=error,
               status="error", result_status="complete"),
    )
    events = tuple(replace(event, source_ref={"turn_index": i, "message_index": i})
                   for i, event in enumerate(events))
    trace = replace(_trace("t", (a, b), events), source="apb", channel="gaia")
    state = ReplayState(trace)
    for event in events:
        state.observe(event)
    graph, _ = state.full_graph()
    return graph


@pytest.mark.parametrize("first_tool,second_tool", [
    ("search", "fetch_url"),
    ("search<tool_sep>[{\"query\": \"one\"}]<tool_call_end>",
     "fetch_url<tool_sep>[{\"url\": \"https://x\"}]<tool_call_end>"),
])
def test_repeat_error_same_tool_switch_ignores_another_tool(
    monkeypatch, first_tool, second_tool,
):
    """A6: with the switch on, an error of another tool is not the same error again."""
    from src.engine.detection.redundancy.structural_facts import scan_repeat_error

    error = '{"error": "parameters is empty"}'
    monkeypatch.setenv("RQ1_A3_REPEAT_ERROR_SAME_TOOL", "0")
    assert "tool-execution:t:b" in scan_repeat_error(
        _repeat_error_pair_graph(first_tool, second_tool, error)
    )
    monkeypatch.setenv("RQ1_A3_REPEAT_ERROR_SAME_TOOL", "1")
    assert "tool-execution:t:b" not in scan_repeat_error(
        _repeat_error_pair_graph(first_tool, second_tool, error)
    )
    monkeypatch.delenv("RQ1_A3_REPEAT_ERROR_SAME_TOOL", raising=False)
    assert "tool-execution:t:b" not in scan_repeat_error(
        _repeat_error_pair_graph(first_tool, second_tool, error)
    )


@pytest.mark.parametrize("value,enabled", [
    (None, True), ("1", True), ("true", True), ("", True), ("0", False),
])
def test_repeat_error_same_tool_switch_turns_off_only_at_a_literal_zero(
    monkeypatch, value, enabled,
):
    """A6: only ``=0`` turns the switch off; unset and any other value keep it on."""
    from src.engine.detection.redundancy.structural_facts import scan_repeat_error

    if value is None:
        monkeypatch.delenv("RQ1_A3_REPEAT_ERROR_SAME_TOOL", raising=False)
    else:
        monkeypatch.setenv("RQ1_A3_REPEAT_ERROR_SAME_TOOL", value)
    graph = _repeat_error_pair_graph(
        "search", "fetch_url", '{"error": "parameters is empty"}'
    )
    assert ("tool-execution:t:b" in scan_repeat_error(graph)) is not enabled


def test_repeat_error_same_tool_switch_keeps_the_same_tool(monkeypatch):
    """A6: two failures of the same tool are still a repeat-error candidate."""
    from src.engine.detection.redundancy.structural_facts import scan_repeat_error

    monkeypatch.setenv("RQ1_A3_REPEAT_ERROR_SAME_TOOL", "1")
    graph = _repeat_error_pair_graph(
        "search", "search", '{"error": "parameters is empty"}'
    )
    assert "tool-execution:t:b" in scan_repeat_error(graph)


def test_repeat_error_same_tool_switch_compares_the_leading_tool_name(monkeypatch):
    """A6: one recorded text of several calls is compared by its leading tool name."""
    from src.engine.detection.redundancy.structural_facts import scan_repeat_error

    first = 'search<tool_sep>[{"query": "one"}]<tool_call_end>fetch_url<tool_sep>[]'
    second = 'search<tool_sep>[{"query": "two"}]<tool_call_end>'
    error = '{"error": "same failure"}'
    monkeypatch.setenv("RQ1_A3_REPEAT_ERROR_SAME_TOOL", "0")
    assert "tool-execution:t:b" not in scan_repeat_error(
        _repeat_error_pair_graph(first, second, error)
    )
    monkeypatch.setenv("RQ1_A3_REPEAT_ERROR_SAME_TOOL", "1")
    candidate = scan_repeat_error(
        _repeat_error_pair_graph(first, second, error)
    ).get("tool-execution:t:b")
    assert candidate is not None
    assert candidate.earlier_call_id == "tool-execution:t:a"
    monkeypatch.delenv("RQ1_A3_REPEAT_ERROR_SAME_TOOL", raising=False)
    candidate = scan_repeat_error(
        _repeat_error_pair_graph(first, second, error)
    ).get("tool-execution:t:b")
    assert candidate is not None
    assert candidate.earlier_call_id == "tool-execution:t:a"


@pytest.mark.parametrize("first_tool,second_tool", [
    ("", "search"),
    ("search", ""),
    ("<tool_sep>[{\"query\": \"one\"}]", "search"),
    ("search", "<tool_sep>[{\"query\": \"two\"}]"),
])
def test_repeat_error_same_tool_switch_keeps_an_unrecognised_tool_name(
    monkeypatch, first_tool, second_tool,
):
    """A6: an empty or unrecognised name on either side does not drop the candidate."""
    from src.engine.detection.redundancy.structural_facts import scan_repeat_error

    monkeypatch.setenv("RQ1_A3_REPEAT_ERROR_SAME_TOOL", "1")
    graph = _repeat_error_pair_graph(
        first_tool, second_tool, '{"error": "parameters is empty"}'
    )
    assert "tool-execution:t:b" in scan_repeat_error(graph)


def _repeat_error_package_graph(*, later_request_complete=None):
    error = '{"error": "parameters is empty"}'
    a = _call("search", {"query": "one"}, trace_id="t", call_id="a")
    mid = _call("Bash", {"command": "ls missing"}, trace_id="t", call_id="mid")
    b = _call("search", {"query": "two"}, trace_id="t", call_id="b")
    if later_request_complete is not None:
        b = replace(b, request_complete=later_request_complete)
    events = (
        _event("t", "p", (0,), "message", role="user", origin="human", content="find the item"),
        _event("t", "a", (1,), "tool_call", call_id="a"),
        _event("t", "ar", (2,), "tool_result", call_id="a", content=error,
               status="error", result_status="complete"),
        _event("t", "agent", (3,), "message", role="assistant", origin="agent",
               content="Try another query"),
        _event("t", "mid", (4,), "tool_call", call_id="mid"),
        _event("t", "midr", (5,), "tool_result", call_id="mid", content="ls: missing: No such file",
               status="error", result_status="complete"),
        _event("t", "b", (6,), "tool_call", call_id="b"),
        _event("t", "br", (7,), "tool_result", call_id="b", content=error,
               status="error", result_status="complete"),
    )
    events = tuple(
        replace(event, source_ref={"turn_index": i, "message_index": i})
        for i, event in enumerate(events)
    )
    trace = replace(_trace("t", (a, mid, b), events), source="apb", channel="gaia")
    state = ReplayState(trace)
    for event in events:
        state.observe(event)
    graph, _ = state.full_graph()
    # A failed read-only check changed nothing: the adapter can prove the
    # attempted command had no file effect even when it failed.
    graph.nodes["tool-execution:t:mid"].entity_keys["evidence_change"] = "none"
    return graph


def test_repeat_error_evidence_package_has_the_between_steps_but_not_the_later_result():
    from src.engine.detection.redundancy.pipeline import _repeat_error_evidence
    from src.engine.detection.redundancy.structural_facts import scan_repeat_error

    graph = _repeat_error_package_graph()
    found = scan_repeat_error(graph)["tool-execution:t:b"]
    evidence = _repeat_error_evidence(graph, found)

    assert set(evidence) == {"earlier_call", "earlier_error", "between", "later_call"}
    assert evidence["earlier_call"] == {
        "node_id": "tool-execution:t:a",
        "text": evidence["earlier_call"]["text"],
    }
    assert "search" in evidence["earlier_call"]["text"]
    assert "one" in evidence["earlier_call"]["text"]
    assert evidence["earlier_error"]["node_id"] == "tool-result:t:ar"
    assert "parameters is empty" in evidence["earlier_error"]["text"]
    assert evidence["later_call"]["node_id"] == "tool-execution:t:b"
    assert "search" in evidence["later_call"]["text"]
    assert "two" in evidence["later_call"]["text"]
    assert evidence["later_call"]["request_complete"] is True

    between = evidence["between"]
    assert between
    assert all(item["node_id"] != "tool-result:t:br" for item in between)
    assert [item["node_id"] for item in between] == sorted(
        (item["node_id"] for item in between),
        key=lambda node_id: graph.nodes[node_id].when_start,
    )
    kinds = {item["kind"] for item in between}
    assert {"llm_decision", "tool_result"} <= kinds
    canonical = [graph.nodes[item["node_id"]] for item in between]
    assert all(
        before.when_start <= after.when_start
        for before, after in zip(canonical, canonical[1:])
    )
    agent_text = next(item for item in between if item["kind"] == "llm_decision")
    assert "Try another query" in agent_text["text"]


def test_repeat_error_evidence_carries_an_incomplete_later_request():
    from src.engine.detection.redundancy.pipeline import _repeat_error_evidence
    from src.engine.detection.redundancy.structural_facts import scan_repeat_error

    graph = _repeat_error_package_graph(later_request_complete=False)
    found = scan_repeat_error(graph)["tool-execution:t:b"]
    evidence = _repeat_error_evidence(graph, found)
    assert evidence["later_call"]["request_complete"] is False


@pytest.mark.parametrize("same_tool_only,middle,flagged", [
    (True, "fetch_url", True),
    (True, "search", True),
    (False, "fetch_url", True),
    (False, "search", True),
])
def test_repeat_error_same_tool_success_switch(monkeypatch, same_tool_only, middle, flagged):
    """RQ1_REPEAT_SUCCESS_SAME_TOOL (on by default since rq1-algo-2): only a same-tool success
    clears a repeat-error candidate.

    Off (=0), any successful call between the two identical failures clears it (10-25 calibration).
    s4e e7 (11-11, user: do not give up recall gains): a success in between clears the candidate only
    when it is the same full request as the failure or the retry. The middle call here is a different
    request, so every case stays flagged.
    """
    from src.engine.detection.redundancy.structural_facts import scan_repeat_error

    monkeypatch.delenv("RQ1_VALIDITY_PER_RESOURCE", raising=False)
    if same_tool_only:
        monkeypatch.delenv("RQ1_REPEAT_SUCCESS_SAME_TOOL", raising=False)
    else:
        monkeypatch.setenv("RQ1_REPEAT_SUCCESS_SAME_TOOL", "0")
    error = '{"error": "parameters is empty"}'
    a = _call("search", {"query": "one"}, trace_id="t", call_id="a")
    w = _call(
        middle,
        {"url": ["https://x"]} if middle == "fetch_url" else {"query": "ok"},
        trace_id="t", call_id="w",
    )
    b = _call("search", {"query": "two"}, trace_id="t", call_id="b")
    events = (
        _event("t", "a", (0,), "tool_call", call_id="a"),
        _event("t", "ar", (1,), "tool_result", call_id="a", content=error,
               status="error", result_status="complete"),
        _event("t", "w", (2,), "tool_call", call_id="w"),
        _event("t", "wr", (3,), "tool_result", call_id="w", content="found",
               status="success", result_status="complete"),
        _event("t", "b", (4,), "tool_call", call_id="b"),
        _event("t", "br", (5,), "tool_result", call_id="b", content=error,
               status="error", result_status="complete"),
    )
    events = tuple(replace(event, source_ref={"turn_index": i, "message_index": i})
                   for i, event in enumerate(events))
    trace = replace(_trace("t", (a, w, b), events), source="apb", channel="gaia")
    state = ReplayState(trace)
    for event in events:
        state.observe(event)
    graph, _ = state.full_graph()
    assert ("tool-execution:t:b" in scan_repeat_error(graph)) is flagged, (same_tool_only, middle)


@pytest.mark.parametrize("per_resource,flagged", [(True, True), (False, False)])
def test_blind_retry_per_resource_ignores_local_writes_for_a_web_search(
    monkeypatch, per_resource, flagged,
):
    """RQ1_VALIDITY_PER_RESOURCE=1: a failed web search depends on the external resource, so a local
    write between it and the identical retry does not block the retry."""
    from src.engine.detection.redundancy.structural_facts import _detect_blind_retry

    if per_resource:
        monkeypatch.setenv("RQ1_VALIDITY_PER_RESOURCE", "1")
    else:
        monkeypatch.delenv("RQ1_VALIDITY_PER_RESOURCE", raising=False)
    a = _call("WebSearch", {"query": "q"}, trace_id="t", call_id="a")
    w = _call("Write", {"file_path": "/repo/notes.txt", "content": "x"}, trace_id="t", call_id="w")
    b = _call("WebSearch", {"query": "q"}, trace_id="t", call_id="b")
    events = (
        _event("t", "a", (0,), "tool_call", call_id="a"),
        _event("t", "ar", (1,), "tool_result", call_id="a", content="query rejected",
               status="error", result_status="complete"),
        _event("t", "w", (2,), "tool_call", call_id="w"),
        _event("t", "wr", (3,), "tool_result", call_id="w", content="ok",
               status="success", result_status="complete"),
        _event("t", "b", (4,), "tool_call", call_id="b"),
    )
    events = tuple(replace(event, source_ref={"turn_index": i, "message_index": i})
                   for i, event in enumerate(events))
    state = ReplayState(_trace("t", (a, w, b), events))
    for event in events:
        state.observe(event)
    graph, _ = state.full_graph()
    assert ("tool-execution:t:b" in _detect_blind_retry(graph)) is flagged


@pytest.mark.parametrize("middle_path,per_resource,flagged", [
    ("/repo/other.py", True, False),
    ("/repo/other.py", False, False),
    ("/elsewhere/other.py", True, True),
    ("/elsewhere/other.py", False, False),
])
def test_blind_retry_per_resource_commands_depend_on_the_whole_workspace(
    monkeypatch, middle_path, per_resource, flagged,
):
    """RQ1_VALIDITY_PER_RESOURCE=1: a failed command depends on its working tree, so a write
    inside that workspace blocks the identical retry; a write outside it does not."""
    from src.engine.detection.redundancy.structural_facts import _detect_blind_retry

    if per_resource:
        monkeypatch.setenv("RQ1_VALIDITY_PER_RESOURCE", "1")
    else:
        monkeypatch.delenv("RQ1_VALIDITY_PER_RESOURCE", raising=False)
    a = _call("Bash", {"command": "python run.py"}, trace_id="t", call_id="a")
    w = _call("Write", {"file_path": middle_path, "content": "x"}, trace_id="t", call_id="w")
    b = _call("Bash", {"command": "python run.py"}, trace_id="t", call_id="b")
    events = (
        _event("t", "a", (0,), "tool_call", call_id="a"),
        _event("t", "ar", (1,), "tool_result", call_id="a", content="run failed",
               status="error", result_status="complete"),
        _event("t", "w", (2,), "tool_call", call_id="w"),
        _event("t", "wr", (3,), "tool_result", call_id="w", content="ok",
               status="success", result_status="complete"),
        _event("t", "b", (4,), "tool_call", call_id="b"),
    )
    events = tuple(replace(event, source_ref={"turn_index": i, "message_index": i})
                   for i, event in enumerate(events))
    state = ReplayState(_trace("t", (a, w, b), events))
    for event in events:
        state.observe(event)
    graph, _ = state.full_graph()
    assert ("tool-execution:t:b" in _detect_blind_retry(graph)) is flagged, middle_path


def test_blind_retry_per_resource_ignores_a_truncated_error(monkeypatch):
    """RQ1_VALIDITY_PER_RESOURCE=1: a failed call is not an observation, so a long (truncated)
    error result does not make the identical retry's state unknown."""
    from src.engine.detection.redundancy.structural_facts import _detect_blind_retry
    from src.engine.modeling.graph.builder import _RESULT_EXCERPT_MAX_CHARS

    monkeypatch.setenv("RQ1_VALIDITY_PER_RESOURCE", "1")
    a = _call("Bash", {"command": "python run.py"}, trace_id="t", call_id="a")
    b = _call("Bash", {"command": "python run.py"}, trace_id="t", call_id="b")
    events = (
        _event("t", "a", (0,), "tool_call", call_id="a"),
        _event("t", "ar", (1,), "tool_result", call_id="a",
               content="run failed\n" + "x" * (_RESULT_EXCERPT_MAX_CHARS + 100),
               status="error", result_status="complete"),
        _event("t", "b", (2,), "tool_call", call_id="b"),
    )
    events = tuple(replace(event, source_ref={"turn_index": i, "message_index": i})
                   for i, event in enumerate(events))
    state = ReplayState(_trace("t", (a, b), events))
    for event in events:
        state.observe(event)
    graph, _ = state.full_graph()
    assert "tool-execution:t:b" in _detect_blind_retry(graph)


def test_j37_post_poll_and_search_end_to_end(monkeypatch):
    from src.engine.detection.redundancy.structural_facts import compute_structural_facts
    from src.engine.evaluation.detector import RQ1_PRE_DETECTORS, RQ1_POST_DETECTORS
    from src.engine.evaluation.post_detection import locate_after_completion
    from src.engine.evaluation.units import build_unit_rows, unit_by_node
    monkeypatch.setenv("RQ1_SEARCH_SEEN_MIN", "1.0")
    for search, same_request in [(False, False), (True, False), (True, True)]:
        name = "search" if search else "TaskOutput"
        args = {"query": "old"} if search else {"task_id": "42"}
        a = _call(name, args, trace_id="t", call_id="a")
        b = _call(name, {"query": "old" if same_request else "new"} if search else args, trace_id="t", call_id="b")
        text = "[a](https://example.com/a)" if search else "<status>completed</status>ok"
        events = (_event("t", "a", (0,), "tool_call", call_id="a"),
                  _event("t", "ar", (1,), "tool_result", call_id="a", content=text, status="success", result_status="complete"),
                  _event("t", "b", (2,), "tool_call", call_id="b"),
                  _event("t", "br", (3,), "tool_result", call_id="b", content=text, status="success", result_status="complete"))
        events = tuple(replace(event, source_ref={"turn_index": i, "message_index": i}) for i, event in enumerate(events))
        trace = _trace("t", (a, b), events)
        if search: trace = replace(trace, source="apb", channel="gaia")
        state = ReplayState(trace)
        for event in events[:2]: state.observe(event)
        prefix = state.project_pending(b).graph
        expected = "search_seen:v1" if search else "poll_repeat:v1"
        assert all(f.kind != expected for f in compute_structural_facts(prefix, detectors=RQ1_PRE_DETECTORS).values())
        for event in events[2:]: state.observe(event)
        graph, actions = state.full_graph()
        node = graph.nodes["tool-execution:t:b"]
        key = "evidence_search_seen" if search else "evidence_poll_repeat"
        assert node.entity_keys[key] == ('["t:a"]' if search else "t:a")
        facts = compute_structural_facts(graph, detectors=(*RQ1_PRE_DETECTORS, *RQ1_POST_DETECTORS))
        assert facts[node.node_id].kind == ("web_repeat:v1" if same_request else expected)
        assert " — " in facts[node.node_id].rationale
        assert all(f.kind != expected for f in compute_structural_facts(graph).values())
        post = locate_after_completion("t", graph, actions, unit_by_node(build_unit_rows(trace, [
            {"call_id": call.call_id, "trace_id": "t", "graph_call_node_id": f"tool-execution:t:{call.call_id}",
             "result_node_ids": [f"tool-result:t:{event.event_id}" for event in events if event.kind == "tool_result" and event.call_id == call.call_id]}
            for call in trace.calls])[0]), provider=None, mode="structure-only")
        if not same_request: assert any(hit["kind"] == expected for hit in post.hits)


_LEGACY_DETECTOR_TAIL = (
    "contract_violation", "replace_mismatch", "noop_write", "poll_repeat",
    "search_seen", "reply_repeat", "subagent_task_repeat", "create_existing",
    "write_read_back", "known_premise", "reply_conditions",
)
_DEFAULT_DETECTOR_SIX = (
    "repetition_read", "verification_gap", "blind_retry", "zero_info_undo",
    "zero_info_repeat", "idle_loop",
)


def assert_ordered_subsequence(actual: tuple[str, ...], expected: tuple[str, ...]) -> None:
    """``expected`` appears in ``actual`` in this order, gaps allowed."""
    start = 0
    for name in expected:
        try:
            start = actual.index(name, start) + 1
        except ValueError:
            raise AssertionError(
                f"{name!r} is missing from or out of order in {actual!r}"
            ) from None


def assert_j37_detector_order(
    order: tuple[str, ...], *, ineff_order: tuple[str, ...]
) -> None:
    assert len(order) == len(set(order)), f"duplicate detector in {order!r}"
    assert_ordered_subsequence(order, _LEGACY_DETECTOR_TAIL)
    assert order[: len(_DEFAULT_DETECTOR_SIX)] == _DEFAULT_DETECTOR_SIX
    assert set(ineff_order) <= set(order)
    assert_ordered_subsequence(order, ineff_order)
    first_ineff = order.index(ineff_order[0])
    assert set(order[:first_ineff]) == set(order) - set(ineff_order), (
        "low-efficiency detectors must run after every structural detector"
    )


def test_j37_detector_order() -> None:
    from src.engine.detection.redundancy.structural_facts import (
        DETECTOR_ORDER,
        _DEFAULT_DETECTORS,
        _INEFF_DETECTOR_ORDER,
    )

    assert_j37_detector_order(DETECTOR_ORDER, ineff_order=_INEFF_DETECTOR_ORDER)
    assert _DEFAULT_DETECTORS == _DEFAULT_DETECTOR_SIX

    # A legal extension (one more structural rule before the low-efficiency
    # block) keeps every invariant.
    first_ineff = DETECTOR_ORDER.index(_INEFF_DETECTOR_ORDER[0])
    extended = (DETECTOR_ORDER[:first_ineff] + ("new_structural_rule",)
                + DETECTOR_ORDER[first_ineff:])
    assert_j37_detector_order(extended, ineff_order=_INEFF_DETECTOR_ORDER)

    # Each regression mode must be rejected.
    swapped = list(DETECTOR_ORDER)
    left, right = swapped.index("contract_violation"), swapped.index("reply_conditions")
    swapped[left], swapped[right] = swapped[right], swapped[left]
    duplicated = DETECTOR_ORDER[:1] + ("noop_write",) + DETECTOR_ORDER[1:]
    removed = tuple(name for name in DETECTOR_ORDER if name != "known_premise")
    inverted = ("reuse_missed",) + tuple(
        name for name in DETECTOR_ORDER if name != "reuse_missed")
    for broken in (tuple(swapped), duplicated, removed, inverted):
        with pytest.raises(AssertionError):
            assert_j37_detector_order(broken, ineff_order=_INEFF_DETECTOR_ORDER)


def test_j37_detector_order_keeps_first_verdict_on_a_shared_node() -> None:
    """With two rules proving the same node, the earlier DETECTOR_ORDER entry
    owns the verdict, regardless of the order the caller listed them in."""
    from src.engine.detection.redundancy import structural_facts
    from src.engine.detection.redundancy.judge import RedundancyVerdict

    a = _call("Bash", {"command": "python run.py"}, trace_id="t", call_id="a")
    events = (_event("t", "a", (0,), "tool_call", call_id="a"),)
    state = ReplayState(_trace("t", (a,), events))
    for event in events:
        state.observe(event)
    graph, _ = state.full_graph()
    node_id = "tool-execution:t:a"

    def verdict(name: str) -> RedundancyVerdict:
        return RedundancyVerdict(
            verdict="REDUNDANT", redundant_node_ids=[node_id],
            category="idle_loop", rationale=name, kind=f"{name}:v1")

    stubs = ("repetition_read", "web_repeat")
    original = {name: getattr(structural_facts, f"_detect_{name}") for name in stubs}
    try:
        for name in stubs:
            setattr(structural_facts, f"_detect_{name}",
                    lambda graph, *, idx=None, _name=name: {node_id: verdict(_name)})
        for detectors in (("web_repeat", "repetition_read"),
                          ("repetition_read", "web_repeat")):
            facts = structural_facts.compute_structural_facts(graph, detectors=detectors)
            assert facts[node_id].kind == "repetition_read:v1"
            assert facts[node_id].rationale == "repetition_read"
    finally:
        for name, function in original.items():
            setattr(structural_facts, f"_detect_{name}", function)


def test_j37_detector_order_kinds_and_taxonomy():
    import csv
    from pathlib import Path
    from src.engine.detection.redundancy import kinds
    from src.engine.detection.redundancy.structural_facts import DETECTOR_ORDER
    from src.engine.evaluation.units import taxonomy_variant
    names = ("replace_mismatch", "noop_write", "poll_repeat", "search_seen")
    assert "repeat_error" not in DETECTOR_ORDER
    for name, category, variant in zip(names, ("idle_loop", "idle_loop", "idle_loop", "irrelevant_read"), ("C.2", "B.1", "A.1", "A.1")):
        kind = name + ":v1"
        assert kinds.category_for_kind(kind) == category
        assert kinds.allows_in_flight(kind) == (name in names[:2])
        assert taxonomy_variant("structural", kind, None) == variant
    for name, category, variant, in_flight in (
        ("reply_repeat", "idle_loop", "A.1", False),
        ("subagent_task_repeat", "idle_loop", "A.1", True),
        ("create_existing", "idle_loop", "B.1", True),
        ("repeat_error", "idle_loop", "C.2", False),
        ("contract_violation_same_premise", "idle_loop", "C.2", False),
    ):
        kind = name + ":v1"
        assert kinds.category_for_kind(kind) == category
        assert kinds.allows_in_flight(kind) is in_flight
        assert taxonomy_variant("structural", kind, None) == variant
    rows = list(csv.reader(Path("tools/rq1/type_mapping.csv").read_text(encoding="utf-8-sig").splitlines()))
    expected = {"A.1": "repetition_read:v1、zero_info_repeat:v1、web_repeat:v1、poll_repeat:v1、search_seen:v1、reply_repeat:v2（旧回放 v1）、subagent_task_repeat:v1；rule1 的 file_read/search/read_only_command/check_command/web 动作", "B.1": "zero_info_undo:v1、noop_write:v1、create_existing:v1", "C.2": "contract_violation:v1、contract_violation_stale:v1、contract_violation_same_premise:v1、replace_mismatch:v1、repeat_error:v2（旧回放 v1）或 E-r2:v1"}
    for row in rows:
        if row[0] in expected: assert row[-1] == expected[row[0]]


def test_j37_poll_fingerprint_matches_result_hash_for_every_dialect():
    for dialect in ("entire-codex", "specstory", "specstory-codex"):
        a = _call("write_stdin", {"session_id": 42, "chars": ""}, trace_id="t", call_id="a")
        b = replace(a, call_id="b")
        events = (_event("t", "a", (0,), "tool_call", call_id="a"),
                  _event("t", "ar", (1,), "tool_result", call_id="a", content="Chunk ID: a\nProcess exited with code 0\nFinal output:\nok", status="success", result_status="complete"),
                  _event("t", "b", (2,), "tool_call", call_id="b"),
                  _event("t", "br", (3,), "tool_result", call_id="b", content="Chunk ID: b\nProcess exited with code 0\nFinal output:\nok", status="success", result_status="complete"))
        state = ReplayState(replace(_trace("t", (a, b), events), dialect=dialect))
        for event in events: state.observe(event)
        graph, _ = state.full_graph()
        equal = graph.nodes["tool-result:t:ar"].entity_keys["result_hash"] == graph.nodes["tool-result:t:br"].entity_keys["result_hash"]
        assert bool(graph.nodes["tool-execution:t:b"].entity_keys.get("evidence_poll_repeat")) == equal
