"""Stage 1 (S1-02): Homogeneous native log converter tests for Claude Code & Codex."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.harness.native_log_converter import (
    ConvertedRunTelemetry,
    convert_claude_native_logs,
    convert_codex_native_logs,
)


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    return path


def test_claude_streaming_dedup_subagent_and_denied_isolation(tmp_path: Path) -> None:
    stream_path = _write_jsonl(
        tmp_path / "claude_stream.jsonl",
        [
            {"type": "system", "subtype": "init", "session_id": "cl-sess-1"},
            # Intermediate streaming snapshot for msg-1 (must be deduplicated)
            {
                "type": "assistant",
                "session_id": "cl-sess-1",
                "requestId": "req-1",
                "message": {
                    "id": "msg-1",
                    "role": "assistant",
                    "stop_reason": None,
                    "content": [{"type": "text", "text": "partial"}],
                    "usage": {
                        "input_tokens": 100,
                        "cache_read_input_tokens": 200,
                        "cache_creation_input_tokens": 50,
                        "output_tokens": 5,
                    },
                },
            },
            # Final snapshot for msg-1 with tool_use + terminal stop_reason
            {
                "type": "assistant",
                "session_id": "cl-sess-1",
                "requestId": "req-1",
                "message": {
                    "id": "msg-1",
                    "role": "assistant",
                    "stop_reason": "tool_use",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tu-1",
                            "name": "Read",
                            "input": {"file_path": "a.py"},
                        },
                        {
                            "type": "tool_use",
                            "id": "tu-denied",
                            "name": "Read",
                            "input": {"file_path": "a.py"},
                        },
                    ],
                    "usage": {
                        "input_tokens": 100,
                        "cache_read_input_tokens": 200,
                        "cache_creation_input_tokens": 50,
                        "output_tokens": 25,
                    },
                },
            },
            {
                "type": "user",
                "session_id": "cl-sess-1",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu-1",
                            "content": "print('ok')",
                            "is_error": False,
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu-denied",
                            "content": "PreToolUse:Read hook error: This action was not executed this time: redundant action A.1",
                            "is_error": True,
                        },
                    ],
                },
            },
            # Final main answer
            {
                "type": "assistant",
                "session_id": "cl-sess-1",
                "requestId": "req-2",
                "message": {
                    "id": "msg-2",
                    "role": "assistant",
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": "All fixed."}],
                    "usage": {
                        "input_tokens": 120,
                        "cache_read_input_tokens": 300,
                        "cache_creation_input_tokens": 0,
                        "output_tokens": 40,
                    },
                },
            },
        ],
    )

    subagent_path = _write_jsonl(
        tmp_path / "subagents" / "agent-sub1.jsonl",
        [
            {
                "type": "assistant",
                "session_id": "cl-sess-1",
                "isSidechain": True,
                "agentId": "sub-1",
                "requestId": "req-sub-1",
                "message": {
                    "id": "msg-sub-1",
                    "role": "assistant",
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": "subagent done"}],
                    "usage": {
                        "input_tokens": 30,
                        "cache_read_input_tokens": 10,
                        "cache_creation_input_tokens": 0,
                        "output_tokens": 12,
                    },
                },
            }
        ],
    )

    res = convert_claude_native_logs(
        run_id="run-cl-1",
        model_revision="claude-sonnet-4-5-mock",
        price_version="v1",
        stream_json_path=stream_path,
        session_jsonl_paths=[subagent_path],
        denied_attempts=[{"call_id": "tu-denied", "denied_before_start": True}],
    )
    assert isinstance(res, ConvertedRunTelemetry)
    assert res.events_source == "host_native_session_log"
    assert res.usage_source == "host_native_provider_usage"
    assert res.session_id == "cl-sess-1"
    assert res.final_response_text == "All fixed."

    # Exactly 3 physical attempts (msg-1 deduped, msg-2, msg-sub-1)
    assert len(res.physical_requests) == 3
    roles = [r["role"] for r in res.physical_requests]
    assert roles.count("main_agent") == 2
    assert roles.count("subagent") == 1
    first_u = res.physical_requests[0]["usage"]
    assert first_u["input_tokens"] == 100
    assert first_u["cache_read_tokens"] == 200
    assert first_u["cache_write_tokens"] == 50
    assert first_u["output_tokens"] == 25
    assert first_u["input_includes_cache"] is False

    # Denied call is marked denied_before_start=True; executed tu-1 is not.
    tu_calls = {
        ev["call_id"]: ev
        for ev in res.events
        if ev["kind"] == "tool_call"
    }
    assert tu_calls["tu-denied"].get("denied_before_start") is True
    assert tu_calls["tu-1"].get("denied_before_start") is not True
    assert all(ev.get("pre_compression") is True for ev in res.events)


def test_codex_cumulative_monotonic_delta_no_double_reasoning_and_compaction(
    tmp_path: Path,
) -> None:
    exec_path = _write_jsonl(
        tmp_path / "codex_exec.jsonl",
        [
            {"type": "thread.started", "thread_id": "th-codex-1"},
            {"type": "turn.started"},
            {
                "type": "item.completed",
                "item": {
                    "id": "item-1",
                    "type": "command_execution",
                    "command": "pytest -q",
                    "aggregated_output": "5 passed",
                    "exit_code": 0,
                },
            },
            {
                "type": "item.completed",
                "item": {
                    "id": "item-2",
                    "type": "agent_message",
                    "text": "Tests are green.",
                },
            },
        ],
    )
    rollout_path = _write_jsonl(
        tmp_path / "rollout.jsonl",
        [
            {
                "type": "session_meta",
                "payload": {"id": "th-codex-1", "cwd": "E:/repo"},
            },
            # Snapshot 1: initial usage (cached=0, reasoning=10)
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 500,
                            "cached_input_tokens": 0,
                            "output_tokens": 80,
                            "reasoning_output_tokens": 10,
                            "total_tokens": 580,
                        },
                        "last_token_usage": {
                            "input_tokens": 500,
                            "cached_input_tokens": 0,
                            "output_tokens": 80,
                            "reasoning_output_tokens": 10,
                            "total_tokens": 580,
                        },
                    },
                },
            },
            # Duplicate snapshot: identical cumulative -> must be ignored!
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 500,
                            "cached_input_tokens": 0,
                            "output_tokens": 80,
                            "reasoning_output_tokens": 10,
                            "total_tokens": 580,
                        },
                    },
                },
            },
            # Snapshot 2: cached stays 0, reasoning stays 10, input/output increase -> VALID!
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 800,
                            "cached_input_tokens": 0,
                            "output_tokens": 120,
                            "reasoning_output_tokens": 10,
                            "total_tokens": 920,
                        },
                    },
                },
            },
            # Compaction event must keep pre_compression_content
            {
                "type": "compacted",
                "payload": {
                    "message": "[COMPRESSED]",
                    "pre_compression_content": "Original long tool output before compaction",
                },
            },
        ],
    )

    res = convert_codex_native_logs(
        run_id="run-cx-1",
        model_revision="gpt-5.3-codex",
        price_version="v1",
        exec_json_path=exec_path,
        rollout_jsonl_paths=[rollout_path],
    )
    assert res.session_id == "th-codex-1"
    assert res.final_response_text == "Tests are green."
    assert len(res.physical_requests) == 2

    # First delta: 500 / 0 / 80 (reasoning 10 NOT added again!)
    u1 = res.physical_requests[0]["usage"]
    assert u1["input_tokens"] == 500
    assert u1["cache_read_tokens"] == 0
    assert u1["cache_write_tokens"] is None
    assert u1["write_applicable"] is False
    assert u1["input_includes_cache"] is True
    assert u1["output_tokens"] == 80

    # Second delta: 300 / 0 / 40 (even though cached & reasoning did not increase)
    u2 = res.physical_requests[1]["usage"]
    assert u2["input_tokens"] == 300
    assert u2["cache_read_tokens"] == 0
    assert u2["output_tokens"] == 40

    comp_evs = [ev for ev in res.events if ev["kind"] == "compaction"]
    assert len(comp_evs) == 1
    assert comp_evs[0]["pre_compression"] is True
    assert (
        comp_evs[0]["pre_compression_content"]
        == "Original long tool output before compaction"
    )


def test_codex_missing_or_regressed_cumulative_records_warning_not_zero(
    tmp_path: Path,
) -> None:
    rollout_path = _write_jsonl(
        tmp_path / "rollout_bad.jsonl",
        [
            {"type": "session_meta", "payload": {"id": "th-bad"}},
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 500,
                            "cached_input_tokens": 100,
                            "output_tokens": 50,
                        }
                    },
                },
            },
            # Regressed total -> warning, never fabricate 0!
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 400,
                            "cached_input_tokens": 100,
                            "output_tokens": 50,
                        }
                    },
                },
            },
        ],
    )
    res = convert_codex_native_logs(
        run_id="run-cx-bad",
        model_revision="gpt-5.3-codex",
        price_version="v1",
        rollout_jsonl_paths=[rollout_path],
    )
    assert len(res.physical_requests) == 2
    assert res.physical_requests[1]["status"] == "unknown"
    assert res.physical_requests[1]["usage"]["input_tokens"] is None
    assert any("rollback" in w or "regressed" in w for w in res.conversion_warnings)


def test_claude_and_codex_dual_source_no_duplicate_events_and_cache_write_delta(
    tmp_path: Path,
) -> None:
    """P0-2, P0-3, P1-2: Dual-source deduplication and Codex cache_write delta."""
    # Claude dual-source: main session.jsonl + stream-json carrying overlapping user/tool_result/summary.
    cl_session = _write_jsonl(
        tmp_path / "cl-sess-dual.jsonl",
        [
            {
                "type": "user",
                "uuid": "u-1",
                "session_id": "cl-dual",
                "message": {"role": "user", "content": "Inspect a.py"},
            },
            {
                "type": "assistant",
                "session_id": "cl-dual",
                "requestId": "req-1",
                "message": {
                    "id": "msg-1",
                    "role": "assistant",
                    "stop_reason": "tool_use",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tu-dual-1",
                            "name": "Read",
                            "input": {"file_path": "a.py"},
                        }
                    ],
                    "usage": {
                        "input_tokens": 50,
                        "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                        "output_tokens": 10,
                    },
                },
            },
            {
                "type": "user",
                "uuid": "u-tr-1",
                "session_id": "cl-dual",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu-dual-1",
                            "content": "ok",
                            "is_error": False,
                        }
                    ],
                },
            },
            {
                "type": "summary",
                "uuid": "sum-1",
                "session_id": "cl-dual",
                "summary": "Compacted summary",
                "pre_compression_content": "Full prior text",
            },
        ],
    )
    cl_stream = _write_jsonl(
        tmp_path / "cl-stream-dual.jsonl",
        [
            {
                "type": "user",
                "uuid": "u-1",
                "session_id": "cl-dual",
                "message": {"role": "user", "content": "Inspect a.py"},
            },
            {
                "type": "assistant",
                "session_id": "cl-dual",
                "requestId": "req-1",
                "message": {
                    "id": "msg-1",
                    "role": "assistant",
                    "stop_reason": "tool_use",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tu-dual-1",
                            "name": "Read",
                            "input": {"file_path": "a.py"},
                        }
                    ],
                    "usage": {
                        "input_tokens": 50,
                        "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                        "output_tokens": 10,
                    },
                },
            },
            {
                "type": "user",
                "uuid": "u-tr-1",
                "session_id": "cl-dual",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu-dual-1",
                            "content": "ok",
                            "is_error": False,
                        }
                    ],
                },
            },
            {
                "type": "summary",
                "uuid": "sum-1",
                "session_id": "cl-dual",
                "summary": "Compacted summary",
                "pre_compression_content": "Full prior text",
            },
        ],
    )
    cl_res = convert_claude_native_logs(
        run_id="run-cl-dual",
        model_revision="claude-sonnet-4-5-mock",
        price_version="v1",
        stream_json_path=cl_stream,
        session_jsonl_paths=[cl_session],
    )
    assert [ev["kind"] for ev in cl_res.events] == [
        "message",
        "tool_call",
        "tool_result",
        "compaction",
    ]

    # Codex dual-source: rollout has call_1 + agent_message; exec --json has item_1 + item_2.
    cx_rollout = _write_jsonl(
        tmp_path / "cx-rollout-dual.jsonl",
        [
            {"type": "session_meta", "payload": {"id": "th-dual"}},
            {
                "type": "response_item",
                "payload": {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "shell_command",
                    "arguments": '{"command":"pytest -q"}',
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "1 passed",
                },
            },
            {
                "type": "event_msg",
                "payload": {
                    "type": "agent_message",
                    "message": "Tests passed.",
                },
            },
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 100,
                            "cached_input_tokens": 0,
                            "cache_write_input_tokens": 80,
                            "output_tokens": 10,
                        }
                    },
                },
            },
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 220,
                            "cached_input_tokens": 50,
                            "cache_write_input_tokens": 120,
                            "output_tokens": 25,
                        }
                    },
                },
            },
        ],
    )
    cx_exec = _write_jsonl(
        tmp_path / "cx-exec-dual.jsonl",
        [
            {"type": "thread.started", "thread_id": "th-dual"},
            {
                "type": "item.completed",
                "item": {
                    "id": "item_1",
                    "type": "command_execution",
                    "command": "pytest -q",
                    "aggregated_output": "1 passed",
                    "exit_code": 0,
                },
            },
            {
                "type": "item.completed",
                "item": {
                    "id": "item_2",
                    "type": "agent_message",
                    "text": "Tests passed.",
                },
            },
        ],
    )
    cx_res = convert_codex_native_logs(
        run_id="run-cx-dual",
        model_revision="gpt-5.3-codex",
        price_version="v1",
        exec_json_path=cx_exec,
        rollout_jsonl_paths=[cx_rollout],
    )
    assert sum(1 for ev in cx_res.events if ev["kind"] == "tool_call") == 1
    assert sum(1 for ev in cx_res.events if ev["kind"] == "tool_result") == 1
    assert sum(1 for ev in cx_res.events if ev["kind"] == "message" and ev.get("role") == "assistant") == 1
    assert cx_res.physical_requests[0]["usage"]["cache_write_tokens"] == 80
    assert cx_res.physical_requests[1]["usage"]["cache_write_tokens"] == 40


def test_codex_exec_fallback_prompt_cwd_web_search_cumulative_delta_and_step_split(
    tmp_path: Path,
) -> None:
    from src.harness.native_log_converter import convert_host_native_logs

    exec_path = _write_jsonl(
        tmp_path / "cx-exec-only.jsonl",
        [
            {"type": "thread.started", "thread_id": "th-exec-5a"},
            {"type": "turn.started"},
            {"type": "item.completed", "item": {"id": "rs_1", "type": "reasoning", "text": "search docs"}},
            {
                "type": "item.completed",
                "item": {"id": "ws_1", "type": "web_search", "query": "python pathlib"},
            },
            {"type": "item.completed", "item": {"id": "rs_2", "type": "reasoning", "text": "run test"}},
            {
                "type": "item.completed",
                "item": {
                    "id": "cmd_1",
                    "type": "command_execution",
                    "command": "pytest -q",
                    "aggregated_output": "ok",
                    "exit_code": 0,
                },
            },
            {
                "type": "item.completed",
                "item": {"id": "msg_1", "type": "agent_message", "text": "Step 1 done."},
            },
            {
                "type": "turn.completed",
                "usage": {
                    "input_tokens": 1000,
                    "cached_input_tokens": 200,
                    "output_tokens": 150,
                },
            },
            # Second turn in same thread: cumulative usage increases cleanly -> delta (500, 100, 60)
            {"type": "turn.started"},
            {
                "type": "item.completed",
                "item": {"id": "msg_2", "type": "agent_message", "text": "Final answer."},
            },
            {
                "type": "turn.completed",
                "usage": {
                    "input_tokens": 1500,
                    "cached_input_tokens": 300,
                    "output_tokens": 210,
                },
            },
        ],
    )
    res = convert_host_native_logs(
        "codex",
        run_id="run-cx-5a",
        model_revision="gpt-6.1-sol",
        price_version="v1",
        primary_stream_path=exec_path,
        initial_prompt="Fix the failing parser",
        default_cwd="E:/proj/demo",
    )
    assert res.events[0]["kind"] == "message"
    assert res.events[0]["role"] == "user"
    assert res.events[0]["origin"] == "human"
    assert res.events[0]["content"] == "Fix the failing parser"
    assert all(ev.get("cwd") == "E:/proj/demo" for ev in res.events)

    tool_calls = [ev for ev in res.events if ev["kind"] == "tool_call"]
    tool_results = [ev for ev in res.events if ev["kind"] == "tool_result"]
    assert [tc["tool_name_raw"] for tc in tool_calls] == ["web_search", "shell_command"]
    assert all(tr["status"] == "success" and tr["result_status"] == "complete" for tr in tool_results)

    # Turn 1 had 3 model steps (reasoning+web_search, reasoning+cmd, agent_message) + Turn 2 (1 step) = 4
    assert len(res.physical_requests) == 4
    total_in = sum(r["usage"]["input_tokens"] for r in res.physical_requests)
    total_cached = sum(r["usage"]["cache_read_tokens"] for r in res.physical_requests)
    total_out = sum(r["usage"]["output_tokens"] for r in res.physical_requests)
    assert total_in == 1500
    assert total_cached == 300
    assert total_out == 210


def test_b2_merges_missing_cli_agent_messages_when_rollout_has_tool_events(
    tmp_path: Path,
) -> None:
    rollout_path = _write_jsonl(
        tmp_path / "rollout_b2_merge.jsonl",
        [
            {
                "type": "session_meta",
                "payload": {"id": "th-b2-merge", "cwd": "E:/repo"},
            },
            {
                "type": "event_msg",
                "payload": {"type": "user_message", "message": "Fix the bug"},
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "function_call",
                    "call_id": "c1",
                    "name": "shell_command",
                    "arguments": '{"command":"pytest -q"}',
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "function_call_output",
                    "call_id": "c1",
                    "output": "1 passed",
                },
            },
        ],
    )
    exec_path = _write_jsonl(
        tmp_path / "exec_b2_merge.jsonl",
        [
            {"type": "thread.started", "thread_id": "th-b2-merge"},
            {"type": "turn.started"},
            {
                "type": "item.completed",
                "item": {
                    "id": "c1",
                    "type": "command_execution",
                    "command": "pytest -q",
                    "aggregated_output": "1 passed",
                    "exit_code": 0,
                },
            },
            {
                "type": "item.completed",
                "item": {
                    "id": "m1",
                    "type": "agent_message",
                    "text": "Done fixing bug.",
                    "phase": "final_answer",
                },
            },
            {"type": "turn.completed"},
        ],
    )
    res = convert_codex_native_logs(
        run_id="run-b2-merge",
        model_revision="gpt-5.3-codex",
        price_version="v1",
        exec_json_path=exec_path,
        rollout_jsonl_paths=[rollout_path],
    )
    call_evs = [
        ev
        for ev in res.events
        if ev["kind"] == "tool_call" and ev.get("call_id") == "c1"
    ]
    result_evs = [
        ev
        for ev in res.events
        if ev["kind"] == "tool_result" and ev.get("call_id") == "c1"
    ]
    assert len(call_evs) == 1
    assert len(result_evs) == 1
    assistant_evs = [
        ev
        for ev in res.events
        if ev["kind"] == "message" and ev.get("role") == "assistant"
    ]
    assert [ev["content"] for ev in assistant_evs] == ["Done fixing bug."]
    assert len(res.events) == 4
    assert res.events.index(assistant_evs[0]) > res.events.index(result_evs[0])

    order_keys = [tuple(ev["order_key"]) for ev in res.events]
    assert order_keys == sorted(order_keys)
    assert len(set(order_keys)) == len(order_keys)

    merged = assistant_evs[0]
    assert merged["source_ref"]["actor"] == "main"
    assert merged["source_ref"]["source"] == "codex_exec_json_merged"
    assert merged["source_ref"]["item_id"] == "m1"
    assert merged["source_ref"]["phase"] == "final_answer"
    assert merged["origin"] == "assistant"
    assert merged["pre_compression_content"] == "Done fixing bug."
    assert merged["visible_text"] == "Done fixing bug."
    assert merged["cwd"] == "E:/repo"
    assert res.final_response_text == "Done fixing bug."


def test_b2_deduplicates_agent_message_present_in_both_rollout_and_exec_json(
    tmp_path: Path,
) -> None:
    rollout_path = _write_jsonl(
        tmp_path / "rollout_b2_dedup.jsonl",
        [
            {"type": "session_meta", "payload": {"id": "th-b2-dedup"}},
            {
                "type": "event_msg",
                "payload": {
                    "type": "agent_message",
                    "message": "Summary complete.",
                },
            },
        ],
    )
    exec_path = _write_jsonl(
        tmp_path / "exec_b2_dedup.jsonl",
        [
            {"type": "thread.started", "thread_id": "th-b2-dedup"},
            {"type": "turn.started"},
            {
                "type": "item.completed",
                "item": {
                    "id": "m1",
                    "type": "agent_message",
                    "text": "Summary complete.",
                },
            },
            {"type": "turn.completed"},
        ],
    )
    res = convert_codex_native_logs(
        run_id="run-b2-dedup",
        model_revision="gpt-5.3-codex",
        price_version="v1",
        exec_json_path=exec_path,
        rollout_jsonl_paths=[rollout_path],
    )
    assistant_evs = [
        ev
        for ev in res.events
        if ev["kind"] == "message" and ev.get("role") == "assistant"
    ]
    assert len(assistant_evs) == 1
    assert assistant_evs[0]["content"] == "Summary complete."
    assert res.final_response_text == "Summary complete."


def test_b2_preserves_interleaved_turn_order_and_final_attribution(
    tmp_path: Path,
) -> None:
    rollout_path = _write_jsonl(
        tmp_path / "rollout_b2_order.jsonl",
        [
            {"type": "session_meta", "payload": {"id": "th-b2-order"}},
            {
                "type": "event_msg",
                "payload": {"type": "user_message", "message": "Do two turns"},
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "function_call",
                    "call_id": "c1",
                    "name": "shell_command",
                    "arguments": '{"command":"echo turn1"}',
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "function_call_output",
                    "call_id": "c1",
                    "output": "turn1",
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "function_call",
                    "call_id": "c2",
                    "name": "shell_command",
                    "arguments": '{"command":"echo turn2"}',
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "function_call_output",
                    "call_id": "c2",
                    "output": "turn2",
                },
            },
        ],
    )
    exec_path = _write_jsonl(
        tmp_path / "exec_b2_order.jsonl",
        [
            {"type": "thread.started", "thread_id": "th-b2-order"},
            {"type": "turn.started"},
            {
                "type": "item.completed",
                "item": {
                    "id": "c1",
                    "type": "command_execution",
                    "command": "echo turn1",
                    "aggregated_output": "turn1",
                    "exit_code": 0,
                },
            },
            {
                "type": "item.completed",
                "item": {
                    "id": "m1",
                    "type": "agent_message",
                    "text": "Turn 1 commentary.",
                    "phase": "commentary",
                },
            },
            {"type": "turn.completed"},
            {"type": "turn.started"},
            {
                "type": "item.completed",
                "item": {
                    "id": "c2",
                    "type": "command_execution",
                    "command": "echo turn2",
                    "aggregated_output": "turn2",
                    "exit_code": 0,
                },
            },
            {
                "type": "item.completed",
                "item": {
                    "id": "m2",
                    "type": "agent_message",
                    "text": "Turn 2 final answer.",
                    "phase": "final_answer",
                },
            },
            {"type": "turn.completed"},
        ],
    )
    res = convert_codex_native_logs(
        run_id="run-b2-order",
        model_revision="gpt-5.3-codex",
        price_version="v1",
        exec_json_path=exec_path,
        rollout_jsonl_paths=[rollout_path],
    )
    sequence: list[tuple[str, str]] = []
    for ev in res.events:
        if ev["kind"] == "message" and ev.get("role") == "user":
            sequence.append(("user", ev["content"]))
        elif ev["kind"] == "tool_call":
            sequence.append(("tool_call", ev["call_id"]))
        elif ev["kind"] == "tool_result":
            sequence.append(("tool_result", ev["call_id"]))
        elif ev["kind"] == "message" and ev.get("role") == "assistant":
            sequence.append(("assistant", ev["content"]))
    assert sequence == [
        ("user", "Do two turns"),
        ("tool_call", "c1"),
        ("tool_result", "c1"),
        ("assistant", "Turn 1 commentary."),
        ("tool_call", "c2"),
        ("tool_result", "c2"),
        ("assistant", "Turn 2 final answer."),
    ]
    order_keys = [tuple(ev["order_key"]) for ev in res.events]
    assert all(
        order_keys[idx] < order_keys[idx + 1]
        for idx in range(len(order_keys) - 1)
    )
    assert res.final_response_text == "Turn 2 final answer."


def test_b2_01_unanchored_turn2_reply_stays_after_user2_never_backfills_into_turn1(
    tmp_path: Path,
) -> None:
    rollout_path = _write_jsonl(
        tmp_path / "rollout_b2_01_unanchored.jsonl",
        [
            {"type": "session_meta", "payload": {"id": "th-b2-01-unanchored"}},
            {
                "type": "event_msg",
                "payload": {"type": "user_message", "message": "First ask"},
            },
            {
                "type": "event_msg",
                "payload": {"type": "agent_message", "message": "First reply"},
            },
            {
                "type": "event_msg",
                "payload": {"type": "user_message", "message": "Second ask"},
            },
        ],
    )
    exec_path = _write_jsonl(
        tmp_path / "exec_b2_01_unanchored.jsonl",
        [
            {"type": "thread.started", "thread_id": "th-b2-01-unanchored"},
            {"type": "turn.started"},
            {
                "type": "item.completed",
                "item": {
                    "id": "m1",
                    "type": "agent_message",
                    "text": "First reply",
                },
            },
            {"type": "turn.completed"},
            {"type": "turn.started"},
            {
                "type": "item.completed",
                "item": {
                    "id": "m2",
                    "type": "agent_message",
                    "text": "Second reply",
                },
            },
            {"type": "turn.completed"},
        ],
    )
    res = convert_codex_native_logs(
        run_id="run-b2-01-unanchored",
        model_revision="gpt-5.3-codex",
        price_version="v1",
        exec_json_path=exec_path,
        rollout_jsonl_paths=[rollout_path],
    )
    sequence = [
        (ev.get("role"), ev["content"])
        for ev in res.events
        if ev["kind"] == "message"
    ]
    assert sequence == [
        ("user", "First ask"),
        ("assistant", "First reply"),
        ("user", "Second ask"),
        ("assistant", "Second reply"),
    ]
    assert res.final_response_text == "Second reply"


def test_b2_01_duplicate_exec_item_id_deduplicated_no_duplicate_event_ids(
    tmp_path: Path,
) -> None:
    exec_path = _write_jsonl(
        tmp_path / "exec_b2_01_dup.jsonl",
        [
            {"type": "thread.started", "thread_id": "th-b2-01-dup"},
            {"type": "turn.started"},
            {
                "type": "item.completed",
                "item": {
                    "id": "item-dup",
                    "type": "agent_message",
                    "text": "Repeated answer.",
                },
            },
            {
                "type": "item.completed",
                "item": {
                    "id": "item-dup",
                    "type": "agent_message",
                    "text": "Repeated answer.",
                },
            },
            {"type": "turn.completed"},
        ],
    )
    res = convert_codex_native_logs(
        run_id="run-b2-01-dup",
        model_revision="gpt-5.3-codex",
        price_version="v1",
        exec_json_path=exec_path,
    )
    dup_events = [
        ev for ev in res.events if ev.get("event_id") == "cx-exec-msg-item-dup"
    ]
    assert len(dup_events) == 1
    event_ids = [ev.get("event_id") for ev in res.events]
    assert len(event_ids) == len(set(event_ids))


def test_b2_01_text_match_scoped_to_same_turn(tmp_path: Path) -> None:
    rollout_path = _write_jsonl(
        tmp_path / "rollout_b2_01_scoped.jsonl",
        [
            {"type": "session_meta", "payload": {"id": "th-b2-01-scoped"}},
            {
                "type": "event_msg",
                "payload": {"type": "user_message", "message": "Turn one"},
            },
            {
                "type": "event_msg",
                "payload": {"type": "agent_message", "message": "Done."},
            },
            {
                "type": "event_msg",
                "payload": {"type": "user_message", "message": "Turn two"},
            },
        ],
    )
    exec_path = _write_jsonl(
        tmp_path / "exec_b2_01_scoped.jsonl",
        [
            {"type": "thread.started", "thread_id": "th-b2-01-scoped"},
            {"type": "turn.started"},
            {"type": "turn.completed"},
            {"type": "turn.started"},
            {
                "type": "item.completed",
                "item": {"id": "m2", "type": "agent_message", "text": "Done."},
            },
            {"type": "turn.completed"},
        ],
    )
    res = convert_codex_native_logs(
        run_id="run-b2-01-scoped",
        model_revision="gpt-5.3-codex",
        price_version="v1",
        exec_json_path=exec_path,
        rollout_jsonl_paths=[rollout_path],
    )
    sequence = [
        (ev.get("role"), ev["content"])
        for ev in res.events
        if ev["kind"] == "message"
    ]
    assert sequence == [
        ("user", "Turn one"),
        ("assistant", "Done."),
        ("user", "Turn two"),
        ("assistant", "Done."),
    ]
    assert res.events[-1]["source_ref"]["source"] == "codex_exec_json_merged"
    order_keys = [tuple(ev["order_key"]) for ev in res.events]
    assert len(set(order_keys)) == len(order_keys)


def _convert_single_claude_tool_result(
    tmp_path: Path,
    *,
    call_id: str,
    content: str,
    is_error: bool,
    tool_result_meta: list[dict] | None = None,
) -> dict:
    row: dict = {
        "type": "user",
        "session_id": "cl-meta-sess",
        "message": {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": call_id,
                    "content": content,
                    "is_error": is_error,
                }
            ],
        },
    }
    if tool_result_meta is not None:
        row["tool_result_meta"] = tool_result_meta
    stream_path = _write_jsonl(tmp_path / f"claude_meta_{call_id}.jsonl", [row])
    converted = convert_claude_native_logs(
        run_id="run-cl-meta",
        model_revision="claude-sonnet-4-5-mock",
        price_version="v1",
        stream_json_path=stream_path,
    )
    return next(ev for ev in converted.events if ev["kind"] == "tool_result")


def test_claude_tool_result_meta_hook_denial_marks_confirmed_unstarted(
    tmp_path: Path,
) -> None:
    tid = "call_read_iso_1"
    ev = _convert_single_claude_tool_result(
        tmp_path,
        call_id=tid,
        content="Blocked: access outside your isolated workspace is prohibited.",
        is_error=True,
        tool_result_meta=[
            {
                "id": tid,
                "non_execution_kind": "permission-rule",
                "refused_by": "hook",
                "permission_decision": {
                    "decision": "reject",
                    "source": "hook",
                    "reason_type": "hook",
                },
            }
        ],
    )
    assert ev["status"] == "denied"
    assert ev["result_status"] == "denied"
    assert ev["denied_before_start"] is True
    assert ev["confirmed_unstarted"] is True
    assert ev["executed"] is False
    assert ev["permission_decision"] == "deny"
    assert ev["refused_by"] == "hook"
    assert ev["non_execution_kind"] == "permission-rule"


def test_claude_tool_result_meta_non_hook_or_success_not_marked_denied(
    tmp_path: Path,
) -> None:
    # (a) accepted permission decision is not a hook denial.
    ev_a = _convert_single_claude_tool_result(
        tmp_path,
        call_id="call_meta_accept",
        content="Blocked: something else",
        is_error=True,
        tool_result_meta=[
            {
                "id": "call_meta_accept",
                "permission_decision": {
                    "decision": "accept",
                    "source": "config",
                    "reason_type": "mode",
                },
            }
        ],
    )
    assert ev_a["status"] == "error"
    assert "denied_before_start" not in ev_a

    # (b) config-sourced rejection without refused_by=hook is not a hook denial.
    ev_b = _convert_single_claude_tool_result(
        tmp_path,
        call_id="call_meta_config_reject",
        content="Blocked: config async agent",
        is_error=True,
        tool_result_meta=[
            {
                "id": "call_meta_config_reject",
                "permission_decision": {
                    "decision": "reject",
                    "source": "config",
                    "reason_type": "asyncAgent",
                },
            }
        ],
    )
    assert ev_b["status"] == "error"
    assert "denied_before_start" not in ev_b

    # (c) non-error result is never marked denied even with refused_by=hook.
    ev_c = _convert_single_claude_tool_result(
        tmp_path,
        call_id="call_meta_success",
        content="ok",
        is_error=False,
        tool_result_meta=[
            {
                "id": "call_meta_success",
                "refused_by": "hook",
                "permission_decision": {
                    "decision": "reject",
                    "source": "hook",
                    "reason_type": "hook",
                },
            }
        ],
    )
    assert ev_c["status"] == "success"
    assert "denied_before_start" not in ev_c

    # (d) meta entry for a different tool_use_id does not apply.
    ev_d = _convert_single_claude_tool_result(
        tmp_path,
        call_id="call_meta_mismatch",
        content="Blocked: access outside your isolated workspace is prohibited.",
        is_error=True,
        tool_result_meta=[
            {
                "id": "call_other_id",
                "non_execution_kind": "permission-rule",
                "refused_by": "hook",
                "permission_decision": {
                    "decision": "reject",
                    "source": "hook",
                    "reason_type": "hook",
                },
            }
        ],
    )
    assert ev_d["status"] == "error"
    assert "denied_before_start" not in ev_d


def test_claude_dual_source_session_first_enriches_hook_denial_from_stream_meta(
    tmp_path: Path,
) -> None:
    tid = "call_read_dual_source"
    cwd = "E:\\work"
    blocked = "Blocked: access outside your isolated workspace is prohibited."
    assistant_msg = {
        "id": "msg-dual-1",
        "role": "assistant",
        "stop_reason": "tool_use",
        "content": [
            {
                "type": "tool_use",
                "id": tid,
                "name": "Read",
                "input": {"file_path": "C:\\secret.txt"},
            }
        ],
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
    user_row = {
        "type": "user",
        "session_id": "cl-dual-sess",
        "cwd": cwd,
        "message": {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": tid,
                    "content": blocked,
                    "is_error": True,
                }
            ],
        },
    }
    session_jsonl = _write_jsonl(
        tmp_path / "session_dual.jsonl",
        [
            {
                "type": "assistant",
                "session_id": "cl-dual-sess",
                "cwd": cwd,
                "message": assistant_msg,
            },
            user_row,
        ],
    )
    stream_jsonl = _write_jsonl(
        tmp_path / "native_stream_dual.jsonl",
        [
            {
                **user_row,
                "tool_result_meta": [
                    {
                        "id": tid,
                        "non_execution_kind": "permission-rule",
                        "refused_by": "hook",
                        "permission_decision": {
                            "decision": "reject",
                            "source": "hook",
                            "reason_type": "hook",
                        },
                    }
                ],
            }
        ],
    )
    converted = convert_claude_native_logs(
        run_id="run-cl-dual",
        model_revision="claude-sonnet-4-5-mock",
        price_version="v1",
        session_jsonl_paths=[session_jsonl],
        stream_json_path=stream_jsonl,
    )
    results = [
        ev
        for ev in converted.events
        if ev["kind"] == "tool_result" and ev.get("call_id") == tid
    ]
    assert len(results) == 1
    ev = results[0]
    assert ev["cwd"] == cwd
    assert ev["status"] == "denied"
    assert ev["result_status"] == "denied"
    assert ev["denied_before_start"] is True
    assert ev["confirmed_unstarted"] is True
    assert ev["executed"] is False
    assert ev["permission_decision"] == "deny"
    assert ev["refused_by"] == "hook"
    assert ev["non_execution_kind"] == "permission-rule"

    # Negative guard: a successful execution from session_jsonl must never be
    # overwritten to "denied" by a later duplicate stream row carrying meta.
    ok_tid = "call_read_dual_ok"
    ok_user_row = {
        "type": "user",
        "session_id": "cl-dual-sess-ok",
        "cwd": cwd,
        "message": {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": ok_tid,
                    "content": "file contents",
                    "is_error": False,
                }
            ],
        },
    }
    ok_session = _write_jsonl(
        tmp_path / "session_dual_ok.jsonl",
        [ok_user_row],
    )
    ok_stream = _write_jsonl(
        tmp_path / "native_stream_dual_ok.jsonl",
        [
            {
                **ok_user_row,
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": ok_tid,
                            "content": "Blocked: access outside your isolated workspace is prohibited.",
                            "is_error": True,
                        }
                    ],
                },
                "tool_result_meta": [
                    {
                        "id": ok_tid,
                        "non_execution_kind": "permission-rule",
                        "refused_by": "hook",
                        "permission_decision": {
                            "decision": "reject",
                            "source": "hook",
                            "reason_type": "hook",
                        },
                    }
                ],
            }
        ],
    )
    ok_converted = convert_claude_native_logs(
        run_id="run-cl-dual-ok",
        model_revision="claude-sonnet-4-5-mock",
        price_version="v1",
        session_jsonl_paths=[ok_session],
        stream_json_path=ok_stream,
    )
    ok_results = [
        ev
        for ev in ok_converted.events
        if ev["kind"] == "tool_result" and ev.get("call_id") == ok_tid
    ]
    assert len(ok_results) == 1
    assert ok_results[0]["status"] == "success"
    assert "denied_before_start" not in ok_results[0]
