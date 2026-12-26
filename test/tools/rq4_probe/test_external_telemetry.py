"""Unit tests for Stage 1 external telemetry proxy and trace adapter (1B-1)."""

from __future__ import annotations

import http.server
import json
import socketserver
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
PROBE_DIR = REPO_ROOT / "tools" / "rq4-probe"
if str(PROBE_DIR) not in sys.path:
    sys.path.insert(0, str(PROBE_DIR))

import external_trace_adapter  # noqa: E402
import telemetry_proxy  # noqa: E402


def _start_stub_openai(response_payload: dict) -> tuple[socketserver.TCPServer, threading.Thread, str]:
    class StubHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps(response_payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = socketserver.TCPServer(("127.0.0.1", 0), StubHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, t, f"http://127.0.0.1:{srv.server_address[1]}/v1"


def test_zero_claude_circuit_breaker_blocks_model_and_host() -> None:
    with pytest.raises(telemetry_proxy.ClaudeModelBlockedError):
        telemetry_proxy.assert_non_claude_target("claude-sonnet-4-5")
    with pytest.raises(telemetry_proxy.ClaudeModelBlockedError):
        telemetry_proxy.assert_non_claude_target("deepseek-chat", "https://api.anthropic.com/v1")
    # Non-Claude DeepSeek & OpenAI pass
    telemetry_proxy.assert_non_claude_target("deepseek-chat", "https://api.deepseek.com/v1")
    telemetry_proxy.assert_non_claude_target("Kndy666/CoACT", "http://127.0.0.1:18080/v1")


def test_telemetry_proxy_logs_deepseek_cache_and_blocks_claude_http_403(tmp_path: Path) -> None:
    stub_srv, stub_t, stub_url = _start_stub_openai(
        {
            "id": "chatcmpl-1",
            "model": "deepseek-chat",
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            "usage": {
                "prompt_tokens": 1000,
                "prompt_cache_hit_tokens": 600,
                "prompt_cache_miss_tokens": 400,
                "completion_tokens": 120,
            },
        }
    )
    log_path = tmp_path / "physical_requests.jsonl"
    proxy = telemetry_proxy.start_telemetry_proxy(
        upstream_base_url=stub_url, log_path=log_path, usage_role="main_agent"
    )
    try:
        # 1. Valid DeepSeek call
        req = urllib.request.Request(
            f"{proxy.base_url}/chat/completions",
            data=json.dumps({"model": "deepseek-chat", "messages": []}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200

        # 2. Claude call must be blocked with HTTP 403!
        bad_req = urllib.request.Request(
            f"{proxy.base_url}/chat/completions",
            data=json.dumps({"model": "claude-opus-4-6", "messages": []}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req, timeout=5)
        assert exc_info.value.code == 403
    finally:
        proxy.close()
        stub_srv.shutdown()
        stub_srv.server_close()
        stub_t.join(timeout=3.0)

    rows = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    assert rows[0]["status"] == "pending"
    assert rows[0]["revision"] == 0
    assert rows[1]["status"] == "completed"
    assert rows[1]["revision"] == 1
    assert rows[1]["billing_available"] is True
    assert rows[1]["cache_read_tokens"] == 600
    assert rows[1]["cache_miss_tokens"] == 400
    assert rows[1]["completion_tokens"] == 120
    assert rows[2]["http_status"] == 403
    assert rows[2]["billing_available"] is False


def test_more_with_less_controller_keeps_reminder_and_single_dynamic_extension() -> None:
    ctrl = external_trace_adapter.MoreWithLessBudgetController(
        initial_turn_budget=2, extension_turns=1, allow_single_extension=True
    )
    t1 = ctrl.on_turn_start()
    assert t1["action"] == "continue" and "1 turns remaining" in t1["reminder"]
    t2 = ctrl.on_turn_start()
    assert t2["action"] == "continue" and "0 turns remaining" in t2["reminder"]
    # Dynamic extension granted once when requested
    t3 = ctrl.on_turn_start(agent_requests_extension=True)
    assert t3["action"] == "continue" and t3["extension_used"] is True
    # Second extension refused
    t4 = ctrl.on_turn_start(agent_requests_extension=True)
    assert t4["action"] == "stop"


def test_coact_pre_compression_and_m_plus_x_closure_and_dual_arm_paths(tmp_path: Path) -> None:
    pricing = {
        "models": {
            "deepseek-chat": {
                "input_per_1m": 0.28,
                "cache_read_per_1m": 0.028,
                "cache_write_per_1m": 0.0,
                "output_per_1m": 0.42,
            },
            "Kndy666/CoACT": {
                "input_per_1m": 0.05,
                "cache_read_per_1m": 0.025,
                "cache_write_per_1m": 0.0,
                "output_per_1m": 0.15,
            },
        }
    }
    events_path = tmp_path / "telemetry" / "events.jsonl"
    canonical = external_trace_adapter.adapt_external_steps_to_canonical_events(
        baseline_id="coact",
        trace_id="tr_coact_1",
        steps=[
            {
                "actor": "main_agent",
                "tool_name": "Bash",
                "arguments": {"command": "pytest -q"},
                "cwd": r"E:\Repo\Work\\",
                "raw_output": "RAW LONG PYTEST TRACEBACK WITH LINE 42",
                "compressed_output": "pytest failed at line 42",
            },
            {
                "actor": "main_agent",
                "tool_name": "Bash",
                "arguments": {"command": "pytest -q"},
                "cwd": "e:/Repo/Work",
                "raw_output": "RAW LONG PYTEST TRACEBACK WITH LINE 42",
                "compressed_output": "pytest failed at line 42",
            },
        ],
        events_out_path=events_path,
    )
    tool_results = [e for e in canonical if e["kind"] == "tool_result"]
    assert len(tool_results) == 2
    assert all(e["pre_compression"] is True for e in tool_results)
    assert tool_results[0]["pre_compression_content"] == "RAW LONG PYTEST TRACEBACK WITH LINE 42"
    assert tool_results[0]["output"] == "RAW LONG PYTEST TRACEBACK WITH LINE 42"
    assert tool_results[0]["post_compression_content"] == "pytest failed at line 42"

    reqs = tmp_path / "telemetry" / "physical_requests.jsonl"
    reqs.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "request_id": "r1",
                        "usage_role": "main_agent",
                        "model": "deepseek-chat",
                        "billing_available": True,
                        "cache_miss_tokens": 1000,
                        "cache_read_tokens": 500,
                        "cache_write_tokens": 0,
                        "completion_tokens": 200,
                    }
                ),
                json.dumps(
                    {
                        "request_id": "r2",
                        "usage_role": "baseline_coact",
                        "model": "Kndy666/CoACT",
                        "billing_available": True,
                        "cache_miss_tokens": 4000,
                        "cache_read_tokens": 0,
                        "cache_write_tokens": 0,
                        "completion_tokens": 300,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    artifact_file = tmp_path / "W1" / "delta.patch"
    artifact_file.parent.mkdir(parents=True, exist_ok=True)
    artifact_file.write_text("--- a/x.py\n+++ b/x.py\n", encoding="utf-8")

    out_method = external_trace_adapter.write_external_baseline_run(
        experiment_root=tmp_path,
        batch_id="stage1_probe",
        baseline_id="coact",
        native_harness="mini-swe-agent",
        arm="baseline_method",
        task_id="T0294_invertix-take-home",
        repeat=1,
        run_id="run001",
        model_id="deepseek-chat",
        aux_model_id="Kndy666/CoACT",
        artifact_modality="code_diff",
        wall_time_sec=12.4,
        requests_jsonl=reqs,
        events_jsonl=events_path,
        pricing_data=pricing,
        binary_completed=True,
        unnecessary_execution_events=2,
        artifact_path=artifact_file,
    )
    out_native = external_trace_adapter.external_baseline_run_path(
        experiment_root=tmp_path,
        batch_id="stage1_probe",
        baseline_id="coact",
        arm="framework_native",
        task_id="T0294_invertix-take-home",
        repeat=1,
        run_id="run001",
    )
    assert out_method != out_native
    data = json.loads(out_method.read_text(encoding="utf-8"))
    # Verify ALL 01b §3.4 canonical keys for zero-adapter direct consumption
    assert data["schema_version"] == "rq4-external-baseline-v1"
    assert data["baseline_name"] == "CoACT"
    assert data["framework_name"] == "mini-swe-agent"
    assert data["arm"] == "baseline_method"
    assert data["run_id"] == "run001"
    assert data["model_revision"] == "deepseek-chat"
    assert data["price_version"] == "v1"
    assert data["repeat_idx"] == 1
    assert data["usage_main"] == {
        "non_cached_input_tokens": 1000,
        "cache_write_tokens": 0,
        "cache_read_tokens": 500,
        "output_tokens": 200,
    }
    assert data["usage_tool_overhead"] == {
        "non_cached_input_tokens": 4000,
        "cache_write_tokens": 0,
        "cache_read_tokens": 0,
        "output_tokens": 300,
    }
    assert data["net_cost_usd"] is not None and data["net_cost_usd"] > 0.0
    assert data["host_llm_turns"] == 1
    assert data["tool_llm_turns"] == 1
    assert data["loop_count"] == 1
    assert data["loop_count_initiated"] == 1
    assert data["unnecessary_events_count"] == 2
    assert data["rescan_mode"] == "structure_only"
    assert data["artifact_path"] == str(artifact_file)
    assert isinstance(data["artifact_text_sha256"], str) and len(data["artifact_text_sha256"]) == 64

    disp = data["table_display_M_plus_X"]
    # Paper-closed arithmetic identity: U + C + O == total_tokens == M + X!
    assert (
        disp["uncached_input_tokens"] + disp["cache_read_tokens"] + disp["output_tokens"]
        == disp["total_tokens"]
    )
    assert disp["tool_overhead_tokens"] == 4300
    assert disp["interaction_turns"] == 2
    assert disp["cost_usd"] == data["net_cost_usd"]
    # Normalized Windows cwd yields 1 executed loop!
    assert data["executed_tool_count"] == 2
    assert data["loop_count_executed"] == 1


def test_followup_auto_reply_respects_max_three_turns() -> None:
    assert (
        external_trace_adapter.should_send_followup_reply(
            "Which AzDO Server version do you use? Please clarify.",
            workspace_changed=False,
            followups_sent=0,
        )
        == external_trace_adapter.FOLLOWUP_AUTO_REPLY
    )
    assert (
        external_trace_adapter.should_send_followup_reply(
            "Which AzDO Server version do you use?",
            workspace_changed=False,
            followups_sent=3,
        )
        is None
    )


def test_trae_create_normalization_status_complete_and_strict_external_recompute(
    tmp_path: Path,
) -> None:
    import importlib.util

    from src.engine.modeling.metrics.rq4_accounting import ModelPrice, PricingTable, make_attempt_id
    from src.harness.experiment_storage import ensure_experiment_tree, resolve_experiment_root, run_artifact_paths

    drill_path = REPO_ROOT / "tools" / "rq4-recompute" / "offline_recompute_drill.py"
    spec = importlib.util.spec_from_file_location("rq4_offline_drill_7a", drill_path)
    assert spec is not None and spec.loader is not None
    drill = importlib.util.module_from_spec(spec)
    sys.modules["rq4_offline_drill_7a"] = drill
    spec.loader.exec_module(drill)

    # 1. str_replace_based_edit_tool(command="create") + non-truncated ok -> success/complete
    events_out = tmp_path / "trae_events.jsonl"
    adapted = external_trace_adapter.adapt_external_steps_to_canonical_events(
        baseline_id="coact",
        trace_id="trae-1",
        events_out_path=events_out,
        steps=[
            {
                "tool_name": "str_replace_based_edit_tool",
                "call_id": "tc_create_1",
                "arguments": {
                    "command": "create",
                    "path": "src/new_mod.py",
                    "file_text": "x = 1\n",
                    "old_str": "",
                    "new_str": "",
                },
                "status": "ok",
                "raw_output": "File created",
                "output": "File created",
            }
        ],
    )
    tc = [e for e in adapted if e["kind"] == "tool_call"][0]
    tr = [e for e in adapted if e["kind"] == "tool_result"][0]
    assert tc["tool_name_raw"] == "create_file"
    assert "old_str" not in tc["arguments"]
    assert "new_str" not in tc["arguments"]
    assert tc["arguments"]["path"] == "src/new_mod.py"
    assert tr["status"] == "success"
    assert tr["result_status"] == "complete"

    # 2. Timeout forces passed=False while preserving raw_verdict_passed, plus external_baselines multi-request recompute
    exp_root = resolve_experiment_root(tmp_path / "exp_7a", allow_test_tmp=True)
    ensure_experiment_tree(exp_root)
    pricing = PricingTable(
        [
            ModelPrice("deepseek-chat", 0.27, 1.10, 0.07, 0.0, "v1"),
            ModelPrice("aux-helper", 0.14, 0.28, 0.014, 0.0, "v1"),
        ]
    )
    pricing_dict = {
        "price_version": "v1",
        "models": {
            "deepseek-chat": {
                "input_per_1m": 0.27,
                "output_per_1m": 1.10,
                "cache_read_per_1m": 0.07,
                "cache_write_per_1m": 0.0,
            },
            "aux-helper": {
                "input_per_1m": 0.14,
                "output_per_1m": 0.28,
                "cache_read_per_1m": 0.014,
                "cache_write_per_1m": 0.0,
            },
        },
    }
    # Create a timed-out host run whose raw verdict said binary_completed=True
    for arm, rid, timed_out_flag in (("vanilla", "r-v-to", True), ("full", "r-f-ok", False)):
        rpaths = run_artifact_paths(exp_root, "b7a", "T0017_fight-ai", "codex", arm, 0, rid)
        rpaths.telemetry_dir.mkdir(parents=True, exist_ok=True)
        rpaths.judge_dir.mkdir(parents=True, exist_ok=True)
        rpaths.events_jsonl_path.write_text(
            json.dumps(
                {
                    "event_id": "u1",
                    "trace_id": "s1",
                    "order_key": [1],
                    "kind": "message",
                    "role": "user",
                    "origin": "human",
                    "content": "go",
                    "pre_compression": True,
                    "pre_compression_content": "go",
                    "source_ref": {"actor": "main"},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        rpaths.physical_requests_path.write_text(
            json.dumps(
                {
                    "attempt_id": make_attempt_id(rid, "main", "1", 1),
                    "role": "main_agent",
                    "model_id": "deepseek-chat",
                    "price_version": "v1",
                    "revision": 1,
                    "lifecycle": "terminal",
                    "status": "ok",
                    "usage": {
                        "input_tokens": 100,
                        "output_tokens": 20,
                        "cache_read_tokens": 0,
                        "cache_write_tokens": None,
                        "input_includes_cache": True,
                        "read_applicable": True,
                        "write_applicable": False,
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        rpaths.denied_attempts_jsonl_path.write_text("", encoding="utf-8")
        rpaths.audit_jsonl_path.write_text("", encoding="utf-8")
        rpaths.run_metadata_path.write_text(
            json.dumps(
                {
                    "schema_version": "rq4-stage0-v1",
                    "run_id": rid,
                    "experiment_batch_id": "b7a",
                    "task_id": "T0017_fight-ai",
                    "task_bundle_version": "rq4-stage0-v1",
                    "host": "codex",
                    "build_id": "0.160.0",
                    "binary_sha256": "fdda5fa3cf3fb3d000b876720742857676293e4315e4b045fae6f8bd7e866d1d",
                    "model_revision": "deepseek-chat",
                    "arm": arm,
                    "repeat_idx": 0,
                    "policy_revision": "rq4-v1.1-provisional",
                    "protocol_digest": "a" * 64,
                    "policy_digest": "b" * 64,
                    "receipt_capability": "not_applicable",
                    "price_version": "v1",
                    "config_digest_by_scope": {f"codex/{rid}/s1/main/0": "c" * 64},
                    "events_source": "host_native_session_log",
                    "usage_source": "host_native_provider_usage",
                    "timed_out": timed_out_flag,
                }
            ),
            encoding="utf-8",
        )
        rpaths.verdict_path.write_text(
            json.dumps(
                {
                    "billing_available": True,
                    "objective_status": "pass",
                    "rubric_passed": None,
                    "similarity_score": None,
                    "prohibition_violated": False,
                    "prohibition_violation_count": 0,
                    "binary_completed": True,
                    "judge_digest": "d" * 64,
                    "completed": True,
                    "failure_category": "none",
                }
            ),
            encoding="utf-8",
        )

    # Create external baseline with 2 main requests + 2 aux requests using aux_model_id
    ext_reqs = exp_root / "runs" / "b7a" / "external_baselines" / "coact_reqs.jsonl"
    ext_reqs.parent.mkdir(parents=True, exist_ok=True)
    ext_reqs.write_text(
        "\n".join(
            json.dumps(r)
            for r in (
                {"request_id": "m1", "model_id": "deepseek-chat", "usage_role": "main_agent", "billing_available": True, "cache_miss_tokens": 500, "cache_read_tokens": 0, "completion_tokens": 50},
                {"request_id": "m2", "model_id": "deepseek-chat", "usage_role": "main_agent", "billing_available": True, "cache_miss_tokens": 600, "cache_read_tokens": 100, "completion_tokens": 60},
                {"request_id": "x1", "model_id": "aux-helper", "usage_role": "baseline_coact", "billing_available": True, "cache_miss_tokens": 200, "cache_read_tokens": 0, "completion_tokens": 20},
                {"request_id": "x2", "model_id": "aux-helper", "usage_role": "baseline_coact", "billing_available": True, "cache_miss_tokens": 300, "cache_read_tokens": 0, "completion_tokens": 30},
            )
        )
        + "\n",
        encoding="utf-8",
    )
    ext_evs = exp_root / "runs" / "b7a" / "external_baselines" / "coact_evs.jsonl"
    ext_evs.write_text(events_out.read_text(encoding="utf-8"), encoding="utf-8")
    ext_json = external_trace_adapter.write_external_baseline_run(
        experiment_root=exp_root,
        batch_id="b7a",
        baseline_id="coact",
        native_harness="mini-swe-agent",
        arm="baseline_method",
        task_id="T0017_fight-ai",
        repeat=0,
        run_id="ext-1",
        model_id="deepseek-chat",
        aux_model_id="aux-helper",
        artifact_modality="code_diff",
        wall_time_sec=5.0,
        requests_jsonl=ext_reqs,
        events_jsonl=ext_evs,
        pricing_data=pricing_dict,
        binary_completed=True,
    )

    batch_rep = drill.recompute_batch(
        exp_root,
        "b7a",
        allocations=[("T0017_fight-ai", "codex", "deepseek-chat", 0)],
        pricing=pricing,
        strict=True,
    )
    by_rid = {r["run_id"]: r for r in batch_rep["runs"]}
    assert by_rid["r-v-to"]["timed_out"] is True
    assert by_rid["r-v-to"]["raw_verdict_passed"] is True
    assert by_rid["r-v-to"]["passed"] is False

    ext_summary = drill.import_external_baseline_run(ext_json, pricing=pricing, strict=True)
    assert ext_summary.main_attempt_count == 2
    assert ext_summary.total_overhead_usage.attempt_count == 2
    assert len(batch_rep["external_baseline_runs"]) == 1
    assert batch_rep["external_baseline_runs"][0]["main_attempt_count"] == 2
