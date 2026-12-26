"""Stage 1 (S1-03): Native log converter tests for OpenCode, DSH, and unified dispatch."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from src.harness.native_log_converter import convert_host_native_logs
from src.harness.native_log_converter_oss import (
    convert_dsh_native_logs,
    convert_opencode_native_logs,
)


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    return path


def test_opencode_forbids_global_db_and_folds_parts_and_reasoning(
    tmp_path: Path,
) -> None:
    fake_db = tmp_path / "opencode.db"
    fake_db.write_text("sqlite", encoding="utf-8")
    with pytest.raises(ValueError, match="opencode_db_forbidden"):
        convert_opencode_native_logs(
            run_id="run-oc-bad",
            model_revision="deepseek-chat",
            price_version="v1",
            session_export_paths=[fake_db],
        )

    stdout_path = _write_jsonl(
        tmp_path / "opencode_stdout.jsonl",
        [
            {
                "type": "tool_use",
                "sessionID": "oc-main",
                "messageID": "m1",
                "part": {
                    "id": "p-call-1",
                    "callID": "call-1",
                    "tool": "read",
                    "state": {
                        "status": "pending",
                        "input": {"path": "a.py"},
                    },
                },
            },
            {
                "type": "tool_use",
                "sessionID": "oc-main",
                "messageID": "m1",
                "part": {
                    "id": "p-call-1",
                    "callID": "call-1",
                    "tool": "read",
                    "state": {
                        "status": "running",
                        "input": {"path": "a.py"},
                    },
                },
            },
            {
                "type": "tool_use",
                "sessionID": "oc-main",
                "messageID": "m1",
                "part": {
                    "id": "p-call-1",
                    "callID": "call-1",
                    "tool": "read",
                    "state": {
                        "status": "completed",
                        "input": {"path": "a.py"},
                        "output": "file contents",
                    },
                },
            },
            {
                "type": "step_finish",
                "sessionID": "oc-main",
                "messageID": "m1",
                "part": {
                    "tokens": {
                        "input": 100,
                        "output": 40,
                        "reasoning": 15,
                        "cache": {"read": 250},
                    }
                },
            },
            {
                "type": "text",
                "sessionID": "oc-main",
                "messageID": "m2",
                "part": {"text": "Root OpenCode answer."},
            },
            {
                "type": "step_finish",
                "sessionID": "oc-main",
                "messageID": "m2",
                "part": {
                    "tokens": {
                        "input": 80,
                        "output": 20,
                        "reasoning": 5,
                        "cache": {"read": 300},
                    }
                },
            },
        ],
    )
    sub_export = tmp_path / "oc_sub_export.json"
    sub_export.write_text(
        json.dumps(
            {
                "info": {"id": "oc-sub", "parentID": "oc-main"},
                "messages": [
                    {
                        "info": {
                            "id": "m-sub-1",
                            "sessionID": "oc-sub",
                            "role": "assistant",
                            "tokens": {
                                "input": 50,
                                "output": 10,
                                "reasoning": 2,
                                "cache": {"read": 0},
                            },
                        },
                        "parts": [{"type": "text", "text": "sub result"}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    res = convert_opencode_native_logs(
        run_id="run-oc-1",
        model_revision="deepseek-chat",
        price_version="v1",
        stdout_json_path=stdout_path,
        session_export_paths=[sub_export],
    )
    assert res.session_id == "oc-main"
    assert res.final_response_text == "Root OpenCode answer."
    # Tool state transitions pending -> running -> completed fold into 1 call + 1 result
    tool_calls = [e for e in res.events if e["kind"] == "tool_call"]
    tool_results = [e for e in res.events if e["kind"] == "tool_result"]
    assert len(tool_calls) == 1
    assert len(tool_results) == 1
    assert tool_results[0]["pre_compression_content"] == "file contents"

    assert len(res.physical_requests) == 3
    u0 = res.physical_requests[0]["usage"]
    assert u0["input_tokens"] == 100
    assert u0["cache_read_tokens"] == 250
    assert u0["cache_write_tokens"] is None
    assert u0["write_applicable"] is False
    assert u0["output_tokens"] == 55  # 40 + 15 reasoning
    assert res.physical_requests[2]["role"] == "subagent"


def test_dsh_persisted_session_zstd_captures_retries_subagents_and_untruncated(
    tmp_path: Path,
) -> None:
    node_exe = Path(r"D:\node.exe")
    if not node_exe.is_file():
        pytest.skip("D:\\node.exe required for zstd compression test")

    long_output = "X" * 12_000  # Exceeds headless 8 KiB cap!
    main_rows = [
        {
            "type": "header",
            "id": "dsh-root",
            "cwd": "E:/repo",
        },
        {"seq": 1, "type": "turn/start", "data": {"turn": 0}},
        {"seq": 2, "type": "step/start", "data": {"turn": 0, "step": 0}},
        # Retry attempt 1 failed before assistant/message commit
        {
            "seq": 3,
            "type": "assistant/attempt",
            "data": {
                "turn": 0,
                "step": 0,
                "stream": [
                    {
                        "type": "usage",
                        "usage": {
                            "inputTokens": 90,
                            "outputTokens": 12,
                            "cacheReadTokens": 0,
                            "reasoningTokens": 4,
                        },
                    }
                ],
            },
        },
        {
            "seq": 4,
            "type": "tool/call",
            "data": {
                "callId": "dsh-c1",
                "name": "read",
                "arguments": '{"path":"big.txt"}',
            },
        },
        {
            "seq": 5,
            "type": "tool/result",
            "surfaceOp": "append",
            "data": {
                "message": {
                    "toolCallId": "dsh-c1",
                    "isError": False,
                    "content": [{"type": "text", "text": long_output}],
                }
            },
        },
        {
            "seq": 6,
            "type": "assistant/message",
            "surfaceOp": "append",
            "data": {
                "turn": 0,
                "step": 0,
                "message": {
                    "content": [{"type": "text", "text": "DSH final text."}]
                },
                "usage": {
                    "inputTokens": 150,
                    "outputTokens": 30,
                    "cacheReadTokens": 100,
                    "reasoningTokens": 10,
                },
            },
        },
        {"seq": 7, "type": "step/end", "data": {"turn": 0, "step": 0}},
        {
            "seq": 8,
            "type": "turn/end",
            "data": {"turn": 0, "reason": {"kind": "completed"}},
        },
    ]
    main_raw = "\n".join(json.dumps(r) for r in main_rows) + "\n"
    main_zstd = tmp_path / "sessions" / "proj" / "dsh-root" / "session.jsonl.zstd"
    main_zstd.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            str(node_exe),
            "-e",
            (
                "const fs=require('fs'),z=require('zlib');"
                "const buf=fs.readFileSync(0);"
                "fs.writeFileSync(process.argv[1], z.zstdCompressSync(buf));"
            ),
            str(main_zstd),
        ],
        input=main_raw.encode("utf-8"),
        check=True,
    )

    sub_jsonl = _write_jsonl(
        tmp_path / "sessions" / "proj" / "dsh-sub" / "session.jsonl",
        [
            {
                "type": "header",
                "id": "dsh-sub",
                "parentSession": "dsh-root",
                "origin": "subagent",
                "cwd": "E:/repo",
            },
            {
                "seq": 1,
                "type": "assistant/message",
                "data": {
                    "turn": 0,
                    "step": 0,
                    "message": {
                        "content": [{"type": "text", "text": "Subagent note"}]
                    },
                    "usage": {
                        "inputTokens": 40,
                        "outputTokens": 15,
                        "cacheReadTokens": 0,
                    },
                },
            },
        ],
    )

    # Headless stdout omits subagent and truncates long_output to 8 KiB
    headless_path = _write_jsonl(
        tmp_path / "headless.jsonl",
        [
            {"type": "session", "sessionId": "dsh-root", "cwd": "E:/repo"},
            {
                "type": "status",
                "phase": "step_end",
                "turn": 0,
                "step": 0,
                "usage": {
                    "inputTokens": 240,
                    "outputTokens": 42,
                    "cacheReadTokens": 100,
                },
            },
            {
                "type": "final",
                "sessionId": "dsh-root",
                "reason": {"kind": "completed"},
                "text": "DSH final text.",
            },
        ],
    )

    res = convert_host_native_logs(
        "dsh",
        run_id="run-dsh-1",
        model_revision="deepseek-chat",
        price_version="v1",
        primary_stream_path=headless_path,
        extra_log_paths=[main_zstd, sub_jsonl],
        tool_overhead_requests=[
            {
                "attempt_id": ["run-dsh-1", "main", "f6-1", 1],
                "role": "tool_f6",
                "model_id": "deepseek-chat",
                "price_version": "v1",
                "revision": 1,
                "lifecycle": "terminal",
                "status": "ok",
                "usage": {
                    "input_tokens": 50,
                    "output_tokens": 5,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": None,
                    "input_includes_cache": False,
                    "read_applicable": True,
                    "write_applicable": False,
                },
            }
        ],
    )
    assert res.session_id == "dsh-root"
    assert res.final_response_text == "DSH final text."

    # Primary persisted logs keep full 12,000 char tool output without 8 KiB truncation
    tr = [e for e in res.events if e["kind"] == "tool_result"][0]
    assert len(tr["pre_compression_content"]) == 12_000

    # 3 host attempts (1 retry + 1 main message + 1 subagent) + 1 tool_f6 = 4
    assert len(res.physical_requests) == 4
    roles = [r["role"] for r in res.physical_requests]
    assert roles == ["main_agent", "main_agent", "subagent", "tool_f6"]
    # Reasoning NOT added twice on DSH
    assert res.physical_requests[1]["usage"]["output_tokens"] == 30


def test_dsh_real_session_header_compaction_usage_and_opencode_order_and_export_parts(
    tmp_path: Path,
) -> None:
    """P0-4 + P0-5 regression tests."""
    # P0-4: Authentic DSH root SessionHeader (no "type", no "parentSession") + compaction/summary usage
    dsh_real = _write_jsonl(
        tmp_path / "dsh_real_session.jsonl",
        [
            {
                "version": 2,
                "id": "dsh-real-root",
                "createdAt": "2026-12-16T04:00:00Z",
                "cwd": "E:/repo/dsh",
                "isSeeded": False,
            },
            {
                "seq": 1,
                "type": "compaction/summary",
                "data": {
                    "summary": "Compressed early turns",
                    "pre_compression_content": "Long raw earlier turns",
                    "usage": {
                        "inputTokens": 90,
                        "outputTokens": 25,
                        "cacheReadTokens": 10,
                    },
                },
            },
            {
                "seq": 2,
                "type": "assistant/message",
                "data": {
                    "turn": 0,
                    "step": 0,
                    "message": {"content": [{"type": "text", "text": "Final DSH reply."}]},
                    "usage": {"inputTokens": 40, "outputTokens": 12, "cacheReadTokens": 0},
                },
            },
        ],
    )
    dsh_res = convert_dsh_native_logs(
        run_id="run-dsh-real",
        model_revision="deepseek-chat",
        price_version="v1",
        session_jsonl_paths=[dsh_real],
    )
    assert dsh_res.session_id == "dsh-real-root"
    assert dsh_res.events[0]["cwd"] == "E:/repo/dsh"
    assert dsh_res.events[0]["kind"] == "compaction"
    assert dsh_res.events[0]["pre_compression_content"] == "Long raw earlier turns"
    assert [r["role"] for r in dsh_res.physical_requests] == ["compaction", "main_agent"]
    assert dsh_res.physical_requests[0]["usage"]["input_tokens"] == 90

    # P0-5: OpenCode tool_use before text stays before text; session_export user + tool parts parsed.
    oc_stdout = _write_jsonl(
        tmp_path / "oc_order.jsonl",
        [
            {
                "type": "tool_use",
                "sessionID": "oc-r",
                "messageID": "m1",
                "part": {
                    "id": "p1",
                    "callID": "c1",
                    "tool": "read",
                    "state": {"status": "completed", "input": {"file_path": "x.py"}, "output": "hi"},
                },
            },
            {
                "type": "text",
                "sessionID": "oc-r",
                "messageID": "m2",
                "part": {"text": "Answer after read."},
            },
        ],
    )
    oc_export = tmp_path / "oc_export_full.json"
    oc_export.write_text(
        json.dumps(
            {
                "info": {"id": "oc-sub-2", "parentID": "oc-r"},
                "messages": [
                    {
                        "info": {"id": "mu-1", "sessionID": "oc-sub-2", "role": "user"},
                        "parts": [{"type": "text", "text": "Subagent task prompt"}],
                    },
                    {
                        "info": {"id": "ma-1", "sessionID": "oc-sub-2", "role": "assistant"},
                        "parts": [
                            {
                                "type": "tool",
                                "id": "psub-1",
                                "callID": "csub-1",
                                "tool": "read",
                                "state": {
                                    "status": "completed",
                                    "input": {"file_path": "y.py"},
                                    "output": "sub read out",
                                },
                            },
                            {"type": "text", "text": "Subagent done."},
                        ],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    oc_res = convert_opencode_native_logs(
        run_id="run-oc-order",
        model_revision="deepseek-chat",
        price_version="v1",
        stdout_json_path=oc_stdout,
        session_export_paths=[oc_export],
    )
    # First 3 stdout events MUST be tool_call -> tool_result -> assistant message (NOT inverted!).
    assert [ev["kind"] for ev in oc_res.events[:3]] == [
        "tool_call",
        "tool_result",
        "message",
    ]
    # Exported user message & subagent tool call/result MUST be present.
    assert any(
        ev["kind"] == "message" and ev["role"] == "user" and "Subagent task prompt" in ev["content"]
        for ev in oc_res.events
    )
    assert any(
        ev["kind"] == "tool_call" and ev["call_id"] == "csub-1" and ev["source_ref"]["actor"] == "oc-sub-2"
        for ev in oc_res.events
    )
    assert any(
        ev["kind"] == "tool_result" and ev["call_id"] == "csub-1"
        for ev in oc_res.events
    )


def test_dsh_multiframe_zstd_with_session_header_and_nested_stream_usage(
    tmp_path: Path,
) -> None:
    node_exe = Path(r"D:\node.exe")
    if not node_exe.is_file():
        pytest.skip("D:\\node.exe required for zstd compression test")

    # DSH 0.2.3-alpha.3 appends multiple concatenated zstd frames to session.v4.jsonl.zstd
    # with top-level {"type": "session", "version": 4, "id": ..., "createdAt": ...}.
    frame_rows = [
        {
            "type": "session",
            "version": 4,
            "id": "session-multi-1",
            "createdAt": 1797372481181,
            "cwd": "E:/repo/rbtree",
        },
        {
            "seq": 10,
            "type": "tool/call",
            "data": {"callId": "dsh-mf-1", "name": "read", "arguments": '{"file_path":"src/rbtree.c"}'},
        },
        {
            "seq": 11,
            "type": "tool/result",
            "data": {
                "message": {
                    "toolCallId": "dsh-mf-1",
                    "isError": False,
                    "content": [{"type": "text", "text": "int x = 0;"}],
                }
            },
        },
        {
            "seq": 12,
            "type": "assistant/message",
            "data": {
                "turn": 1,
                "step": 1,
                "message": {"role": "assistant", "content": [{"type": "text", "text": "Multi-frame ok."}]},
                "stream": [
                    {
                        "type": "chunk",
                        "chunk": {
                            "type": "usage",
                            "usage": {
                                "inputTokens": 4018,
                                "outputTokens": 163,
                                "cacheReadTokens": 6144,
                                "cacheWriteTokens": 0,
                            },
                        },
                    }
                ],
            },
        },
    ]
    zstd_path = tmp_path / "session-multi-1" / "session.v4.jsonl.zstd"
    zstd_path.parent.mkdir(parents=True)
    subprocess.run(
        [
            str(node_exe),
            "-e",
            (
                "const fs=require('fs'),z=require('zlib');"
                "const rows=JSON.parse(process.argv[2]);"
                "const chunks=rows.map(r=>z.zstdCompressSync(Buffer.from(JSON.stringify(r)+'\\n','utf8')));"
                "fs.writeFileSync(process.argv[1], Buffer.concat(chunks));"
            ),
            str(zstd_path),
            json.dumps(frame_rows),
        ],
        check=True,
    )
    res = convert_dsh_native_logs(
        run_id="run-dsh-mf",
        model_revision="deepseek-official/deepseek-flash",
        price_version="v1",
        session_jsonl_paths=[zstd_path],
    )
    assert res.session_id == "session-multi-1"
    assert res.final_response_text == "Multi-frame ok."
    assert any(ev["kind"] == "tool_call" and ev["call_id"] == "dsh-mf-1" for ev in res.events)
    assert len(res.physical_requests) == 1
    assert res.physical_requests[0]["usage"]["input_tokens"] == 4018
    assert res.physical_requests[0]["usage"]["cache_read_tokens"] == 6144


def test_opencode_212_stdout_plus_flat_export_dedups_and_recovers_text_only_turns(
    tmp_path: Path,
) -> None:
    stdout_path = _write_jsonl(
        tmp_path / "native_stream.jsonl",
        [
            {
                "type": "tool_use",
                "sessionID": "ses_212_main",
                "part": {
                    "id": "part_t1",
                    "sessionID": "ses_212_main",
                    "messageID": "msg_tool_1",
                    "type": "tool",
                    "tool": "read",
                    "state": {
                        "status": "completed",
                        "input": {"path": "a.txt"},
                        "output": "hello",
                    },
                },
            },
            {
                "type": "step_finish",
                "sessionID": "ses_212_main",
                "part": {
                    "id": "part_sf1",
                    "sessionID": "ses_212_main",
                    "messageID": "msg_tool_1",
                    "type": "step-finish",
                    "tokens": {
                        "input": 250,
                        "output": 40,
                        "reasoning": 10,
                        "cache": {"read": 100, "write": 0},
                    },
                },
            },
            {
                "type": "text",
                "sessionID": "ses_212_main",
                "part": {
                    "id": "part_txt2",
                    "sessionID": "ses_212_main",
                    "messageID": "msg_text_2",
                    "type": "text",
                    "text": "Final prose answer without step_finish.",
                },
            },
        ],
    )
    export_path = tmp_path / "ses_212_main.json"
    export_path.write_text(
        json.dumps(
            {
                "info": {"id": "ses_212_main"},
                "messages": [
                    {
                        "id": "msg_usr_0",
                        "type": "user",
                        "text": "Analyze repo",
                    },
                    {
                        "id": "msg_tool_1",
                        "type": "assistant",
                        "model": {"providerID": "deepseek", "id": "deepseek-flash"},
                        "tokens": {
                            "input": 250,
                            "output": 40,
                            "reasoning": 10,
                            "cache": {"read": 100, "write": 0},
                        },
                        "content": [
                            {
                                "type": "tool",
                                "id": "part_t1",
                                "name": "read",
                                "state": {
                                    "status": "completed",
                                    "input": {"path": "a.txt"},
                                    "content": "hello",
                                },
                            }
                        ],
                    },
                    {
                        "id": "msg_text_2",
                        "type": "assistant",
                        "model": {"providerID": "deepseek", "id": "deepseek-flash"},
                        "tokens": {
                            "input": 300,
                            "output": 120,
                            "reasoning": 30,
                            "cache": {"read": 500, "write": 0},
                        },
                        "content": [
                            {
                                "type": "text",
                                "text": "Final prose answer without step_finish.",
                            }
                        ],
                    },
                    {"id": "msg_idle_3", "type": "idle"},
                ],
            }
        ),
        encoding="utf-8",
    )
    res = convert_opencode_native_logs(
        run_id="run-oc-212",
        model_revision="deepseek/deepseek-flash",
        price_version="v1",
        stdout_json_path=stdout_path,
        session_export_paths=[export_path],
    )
    assert res.final_response_text == "Final prose answer without step_finish."
    assert len([e for e in res.events if e["kind"] == "tool_call"]) == 1
    assert len([e for e in res.events if e["kind"] == "message" and e["role"] == "assistant"]) == 1
    assert len(res.physical_requests) == 2
    assert "msg_tool_1" in res.physical_requests[0]["attempt_id"]
    assert "msg_text_2" in res.physical_requests[1]["attempt_id"]
    assert res.physical_requests[1]["usage"]["input_tokens"] == 300
    assert res.physical_requests[1]["usage"]["output_tokens"] == 150  # 120 + 30 reasoning


def test_opencode_chronological_prompt_cwd_unclosed_warning_and_dsh_origin_and_legacy_title(
    tmp_path: Path,
) -> None:
    from src.harness.native_log_converter import convert_host_native_logs

    # OpenCode: stdout without step_finish & empty export -> initial_prompt goes FIRST, cwd populated, unclosed warning + unknown request
    oc_stdout = _write_jsonl(
        tmp_path / "oc_unclosed.jsonl",
        [
            {
                "type": "tool_use",
                "sessionID": "ses_oc_5a2",
                "messageID": "msg_1",
                "part": {
                    "id": "p1",
                    "callID": "c1",
                    "tool": "read",
                    "state": {"status": "completed", "input": {"filePath": "a.py"}, "output": "ok"},
                },
            },
            {
                "type": "text",
                "sessionID": "ses_oc_5a2",
                "messageID": "msg_2",
                "part": {"text": "Answer"},
            },
        ],
    )
    oc_res = convert_host_native_logs(
        "opencode",
        run_id="run-oc-5a2",
        model_revision="deepseek/deepseek-flash",
        price_version="v1",
        primary_stream_path=oc_stdout,
        initial_prompt="Inspect a.py first",
        default_cwd="E:/proj/oc",
    )
    assert oc_res.events[0]["kind"] == "message"
    assert oc_res.events[0]["role"] == "user"
    assert oc_res.events[0]["origin"] == "human"
    assert oc_res.events[0]["content"] == "Inspect a.py first"
    assert all(ev.get("cwd") == "E:/proj/oc" for ev in oc_res.events)
    tr = [ev for ev in oc_res.events if ev["kind"] == "tool_result"][0]
    assert tr["status"] == "success" and tr["result_status"] == "complete"
    assert any("opencode_missing_usage_unclosed_turn" in w for w in oc_res.conversion_warnings)
    assert any(r["status"] == "unknown" for r in oc_res.physical_requests)

    # When timed_out=True, ONLY a trailing turn killed mid-stream after >=1 completed turn is skipped
    # (logged as opencode_timeout_aborted_trailing_turn), preserving known usage parity with Codex/DSH.
    oc_timeout_stdout = _write_jsonl(
        tmp_path / "oc_timeout_trailing.jsonl",
        [
            {
                "type": "step_start",
                "sessionID": "ses_oc_to",
                "messageID": "msg_done_1",
                "part": {},
            },
            {
                "type": "step_finish",
                "sessionID": "ses_oc_to",
                "messageID": "msg_done_1",
                "part": {
                    "modelID": "deepseek/deepseek-flash",
                    "tokens": {"input": 1000, "output": 80, "reasoning": 0, "cache": {"read": 200, "write": 0}},
                },
            },
            {
                "type": "step_start",
                "sessionID": "ses_oc_to",
                "messageID": "msg_killed_at_timeout",
                "part": {},
            },
        ],
    )
    oc_to_res = convert_host_native_logs(
        "opencode",
        run_id="run-oc-to",
        model_revision="deepseek/deepseek-flash",
        price_version="v1",
        primary_stream_path=oc_timeout_stdout,
        initial_prompt="Long build task",
        default_cwd="E:/proj/oc",
        timed_out=True,
    )
    assert len(oc_to_res.physical_requests) == 1
    assert oc_to_res.physical_requests[0]["status"] == "ok"
    assert any("opencode_timeout_aborted_trailing_turn" in w for w in oc_to_res.conversion_warnings)

    # DSH: source.kind != "user" -> origin="system"; source.kind == "user" -> origin="human"; legacy title-llm warning; write_applicable=False
    dsh_sess = tmp_path / "dsh-s5a2" / "session.jsonl"
    _write_jsonl(
        dsh_sess,
        [
            {"type": "header", "id": "dsh-s5a2", "cwd": "E:/proj/dsh"},
            {"seq": 1, "type": "user/message", "data": {"source": {"kind": "user"}, "content": "Human task"}},
            {"seq": 2, "type": "user/message", "data": {"source": {"kind": "system"}, "content": "<system-reminder>hook</system-reminder>"}},
            {"seq": 3, "type": "session/title-llm-request", "data": {}},
            {
                "seq": 4,
                "type": "assistant/message",
                "data": {
                    "turn": 0,
                    "step": 0,
                    "message": {"content": [{"type": "text", "text": "Done."}]},
                    "usage": {"inputTokens": 50, "outputTokens": 10, "cacheReadTokens": 0, "cacheWriteTokens": 5},
                },
            },
        ],
    )
    dsh_res = convert_host_native_logs(
        "dsh",
        run_id="run-dsh-5a2",
        model_revision="deepseek-official/deepseek-flash",
        price_version="v1",
        extra_log_paths=[dsh_sess],
    )
    user_evs = [ev for ev in dsh_res.events if ev["kind"] == "message" and ev["role"] == "user"]
    assert [ev["origin"] for ev in user_evs] == ["human", "system"]
    assert any("dsh_legacy_title_llm_request" in w for w in dsh_res.conversion_warnings)
    assert dsh_res.physical_requests[0]["usage"]["write_applicable"] is False
