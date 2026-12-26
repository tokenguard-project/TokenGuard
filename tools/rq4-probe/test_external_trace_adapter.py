"""Unit tests for tools/rq4-probe/external_trace_adapter.py (P0-18 / P0-19 / P0-21)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROBE_DIR = Path(__file__).resolve().parent
if str(PROBE_DIR) not in sys.path:
    sys.path.insert(0, str(PROBE_DIR))

import external_trace_adapter  # noqa: E402
import telemetry_proxy  # noqa: E402


def test_adapt_rejects_missing_raw_output_when_compressed_or_coact(tmp_path: Path) -> None:
    events_path = tmp_path / "events.jsonl"
    # CoACT step with missing raw_output must NOT silently fall back to compressed text.
    with pytest.raises(ValueError, match="missing_pre_compression_raw_output"):
        external_trace_adapter.adapt_external_steps_to_canonical_events(
            baseline_id="coact",
            trace_id="run_coact_1",
            steps=[
                {
                    "actor": "main_agent",
                    "tool_name": "bash",
                    "arguments": {"command": "pytest -q"},
                    "output": "[compressed summary]",
                    "compressed_output": "[compressed summary]",
                    "executed": True,
                }
            ],
            events_out_path=events_path,
        )


def test_adapt_emits_canonical_message_role_assistant_and_source_ref_actor(tmp_path: Path) -> None:
    events_path = tmp_path / "events.jsonl"
    events = external_trace_adapter.adapt_external_steps_to_canonical_events(
        baseline_id="coact",
        trace_id="run_coact_2",
        steps=[
            {
                "actor": "worker_a",
                "tool_name": "bash",
                "arguments": {"command": "ls"},
                "raw_output": "README.md\nsrc/\n",
                "compressed_output": "README.md, src/",
                "executed": True,
                "assistant_text": "Inspecting repository layout.",
            }
        ],
        events_out_path=events_path,
    )
    assert len(events) == 3
    tc, tr, msg = events
    assert tc["kind"] == "tool_call"
    assert tc["source_ref"]["actor"] == "worker_a"
    assert tc["order_key"] == [1]

    assert tr["kind"] == "tool_result"
    assert tr["source_ref"]["actor"] == "worker_a"
    assert tr["pre_compression"] is True
    assert tr["pre_compression_content"] == "README.md\nsrc/\n"
    assert tr["post_compression_content"] == "README.md, src/"

    assert msg["kind"] == "message"
    assert msg["role"] == "assistant"
    assert msg["source_ref"]["actor"] == "worker_a"
    assert msg["content"] == "Inspecting repository layout."


def test_summarize_physical_requests_dedups_pending_and_terminal_revisions(tmp_path: Path) -> None:
    req_path = tmp_path / "physical_requests.jsonl"
    rows = [
        {
            "request_id": "req_1",
            "attempt_id": "req_1",
            "revision": 0,
            "lifecycle": "pending",
            "status": "pending",
            "usage_role": "main_agent",
            "model": "deepseek-chat",
            "model_id": "deepseek-chat",
            "billing_available": False,
        },
        {
            "request_id": "req_1",
            "attempt_id": "req_1",
            "revision": 1,
            "lifecycle": "terminal",
            "status": "completed",
            "usage_role": "main_agent",
            "model": "deepseek-chat",
            "model_id": "deepseek-chat",
            "billing_available": True,
            "cache_miss_tokens": 1000,
            "cache_read_tokens": 500,
            "cache_write_tokens": 0,
            "completion_tokens": 200,
        },
        {
            "request_id": "req_2",
            "attempt_id": "req_2",
            "revision": 0,
            "lifecycle": "pending",
            "status": "pending",
            "usage_role": "baseline_coact",
            "model": "Kndy666/CoACT",
            "model_id": "Kndy666/CoACT",
            "billing_available": False,
        },
        {
            "request_id": "req_2",
            "attempt_id": "req_2",
            "revision": 1,
            "lifecycle": "terminal",
            "status": "completed",
            "usage_role": "baseline_coact",
            "model": "Kndy666/CoACT",
            "model_id": "Kndy666/CoACT",
            "billing_available": True,
            "cache_miss_tokens": 2000,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
            "completion_tokens": 300,
        },
    ]
    req_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    pricing = telemetry_proxy.load_pricing_table()
    summary = external_trace_adapter.summarize_physical_requests(req_path, pricing_data=pricing)
    assert summary["billing_available"] is True
    assert summary["open_pending_count"] == 0
    assert summary["main_bucket_M"]["attempt_count"] == 1
    assert summary["aux_bucket_X"]["attempt_count"] == 1
    assert summary["table_display_M_plus_X"]["interaction_turns"] == 2
    assert summary["aux_bucket_X"]["cost_usd"] > 0.0
