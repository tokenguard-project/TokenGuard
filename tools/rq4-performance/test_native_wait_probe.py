# -*- coding: utf-8 -*-
"""Offline tests for the synthetic local RQ4 native wait probe.

No real host, Agent, trajectory, network or semantic model is used.  The
probe's synthetic payload sentinel proves that neither tool input nor event
content reaches the report; the local transport is the same AF_PIPE/AF_UNIX
channel used by the C32 runner.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import arrival_replay as replay  # noqa: E402
import native_wait_probe as probe  # noqa: E402
from src.harness.receipt_store import Receipt  # noqa: E402


def test_summary_reports_count_and_percentiles() -> None:
    stats = probe.summarize_elapsed_ms([1.0, 2.0, 3.0, 4.0, 5.0])
    assert stats["count"] == 5
    assert stats["min_ms"] == 1.0
    assert stats["p50_ms"] == 3.0
    assert stats["p95_ms"] == 5.0
    assert stats["p99_ms"] == 5.0
    assert stats["max_ms"] == 5.0

    assert probe.summarize_elapsed_ms([]) == {
        "count": 0,
        "min_ms": None,
        "p50_ms": None,
        "p95_ms": None,
        "p99_ms": None,
        "max_ms": None,
        "mean_ms": None,
    }


def test_synthetic_events_are_stable_unique_and_structural() -> None:
    first = probe.synthetic_events(12)
    second = probe.synthetic_events(12)
    assert first == second
    assert len({event["event_id"] for event in first}) == 12

    kinds = [event["payload"]["hook_event_name"] for event in first]
    assert kinds[:6] == [
        "UserPromptSubmit",
        "PreToolUse",
        "PostToolUse",
        "PreToolUse",
        "PostToolUse",
        "Stop",
    ]
    assert all(event["kind"] == "hook" for event in first)
    assert all(event["session_id"] == probe.SESSION_ID for event in first)


def test_config_digest_is_stable_and_config_validates() -> None:
    first = probe.ProbeConfig(events=6, rounds=3)
    second = probe.ProbeConfig(events=6, rounds=3)
    assert first.digest == second.digest
    assert first.digest != probe.ProbeConfig(events=12, rounds=3).digest

    for kwargs in (
        {"events": 0},
        {"events": -1},
        {"rounds": 0},
        {"timeout_ms": 0},
    ):
        with pytest.raises(ValueError):
            probe.ProbeConfig(**kwargs)


def _assert_sample_timestamps(samples) -> None:
    for sample in samples:
        assert sample["ok"] is True
        assert sample["failure_reason"] is None
        assert sample["elapsed_ms"] >= 0.0
        assert (
            sample["started_monotonic_ns"] <= sample["finished_monotonic_ns"]
        )
        datetime.fromisoformat(sample["started_at_utc"])
        datetime.fromisoformat(sample["finished_at_utc"])


def test_direct_mode_times_every_event_and_records_fixed_semantics(
    tmp_path: Path,
) -> None:
    result = probe.run_direct(
        probe.synthetic_events(6), tmp_path / "direct"
    )

    assert result["mode"] == "direct"
    assert result["boundary"] == probe.COVERAGE["direct"]
    assert len(result["samples"]) == 6
    assert result["stats"]["count"] == 6
    assert result["failure_count"] == 0
    assert result["semantic"]["ablation_arm"] == probe.ARM_NAME
    assert result["semantic"]["fixed_f6_calls"] == 0
    assert sum(result["semantic"]["fixed_intent_calls"].values()) >= 1
    _assert_sample_timestamps(result["samples"])
    assert all(sample["detail"]["seq"] == 0 for sample in result["samples"])


def test_empty_collector_uses_only_the_local_family(tmp_path: Path) -> None:
    assert probe.LOCAL_FAMILY in {"AF_PIPE", "AF_UNIX"}
    result = probe.run_empty_collector(
        probe.synthetic_events(4), tmp_path / "empty"
    )

    assert result["mode"] == "empty_collector"
    assert result["transport_family"] == probe.LOCAL_FAMILY
    assert result["stats"]["count"] == 4
    assert result["failure_count"] == 0
    _assert_sample_timestamps(result["samples"])


def test_product_native_run_uses_the_real_store_and_fixed_semantics(
    tmp_path: Path,
) -> None:
    result = probe.run_product_native_run(
        probe.synthetic_events(6), tmp_path / "product"
    )

    assert result["mode"] == "product_native_run"
    assert result["boundary"] == probe.COVERAGE["product_native_run"]
    assert "receipt_store" in result["boundary"]
    assert result["stats"]["count"] == 6
    assert result["failure_count"] == 0
    assert result["semantic"]["fixed_f6_calls"] == 0
    assert sum(result["semantic"]["fixed_intent_calls"].values()) >= 1
    _assert_sample_timestamps(result["samples"])
    # The C31 store allocates a fresh positive sequence for each event.
    assert all(sample["detail"]["seq"] >= 1 for sample in result["samples"])


def test_measure_events_records_faults_without_payload_text() -> None:
    def action(index: int, event):
        del event
        if index == 1:
            raise RuntimeError(probe.CONTENT_SENTINEL)
        return {"seq": index, "delivery_id_count": 0}

    samples = probe.measure_events(probe.synthetic_events(3), action)

    assert [sample["ok"] for sample in samples] == [True, False, True]
    assert samples[1]["failure_reason"] == "RuntimeError"
    assert samples[1]["detail"] is None
    assert probe.CONTENT_SENTINEL not in json.dumps(samples, ensure_ascii=False)


def test_unreachable_runner_fault_is_recorded(tmp_path: Path) -> None:
    fault = probe.probe_unreachable_runner(
        tmp_path / "fault", timeout_ms=50
    )

    assert fault["probe"] == "unreachable_runner"
    assert fault["ok"] is False
    assert fault["failure_reason"] == "instrumentation_failed"
    assert fault["elapsed_ms"] >= 0.0
    assert (
        fault["started_monotonic_ns"] <= fault["finished_monotonic_ns"]
    )
    datetime.fromisoformat(fault["started_at_utc"])
    datetime.fromisoformat(fault["finished_at_utc"])


def test_three_rounds_reuse_the_same_config(tmp_path: Path) -> None:
    report = probe.run_probe(
        events=6,
        rounds=3,
        timeout_ms=2000,
        workspace=tmp_path / "probe",
    )

    assert report["config"]["config_digest"] == probe.ProbeConfig(
        events=6, rounds=3
    ).digest
    assert report["config"]["warmup"]["included_in_stats"] is False
    assert len(report["rounds"]) == 3
    assert [
        round_result["mode_order"] for round_result in report["rounds"]
    ] == [
        ["direct", "empty_collector", "product_native_run"],
        ["empty_collector", "product_native_run", "direct"],
        ["product_native_run", "direct", "empty_collector"],
    ]
    for round_result in report["rounds"]:
        assert set(round_result["modes"]) == set(probe.MODES)
        for mode in probe.MODES:
            result = round_result["modes"][mode]
            assert result["stats"]["count"] == 6
            assert result["failure_count"] == 0
        assert round_result["faults"][0]["ok"] is False

    for mode in probe.MODES:
        aggregate = report["aggregate"][mode]
        assert aggregate["stats"]["count"] == 18
        assert aggregate["failure_count"] == 0


def test_report_never_contains_tool_input_or_event_content(
    tmp_path: Path,
) -> None:
    report = probe.run_probe(
        events=6,
        rounds=1,
        timeout_ms=2000,
        workspace=tmp_path / "clean",
    )
    text = json.dumps(report, ensure_ascii=False)

    assert probe.CONTENT_SENTINEL not in text
    assert "/repo/" not in text
    assert "user request" not in text
    assert "assistant reply" not in text
    assert report["claim_scope"] == probe.CLAIM_SCOPE
    assert "NOT a real Agent wait budget" in report["disclaimer"]
    assert report["coverage"] == probe.COVERAGE
    assert report["unmeasured"] == list(probe.UNMEASURED)


def test_valid_type_with_invalid_receipt_is_not_success() -> None:
    # submit() always returns a Receipt; a business-invalid one is a failure.
    invalid = Receipt(seq=1, body={"output": {}}, valid=False)
    samples = probe.measure_events(
        probe.synthetic_events(1), lambda index, event: invalid
    )

    assert samples[0]["ok"] is False
    assert samples[0]["failure_reason"] == "receipt_invalid"
    assert samples[0]["detail"] == {"seq": 1, "delivery_id_count": 0}


def test_adapter_explicit_rejection_is_not_success(tmp_path: Path) -> None:
    provider, f6 = probe._FixedIntentProvider(), probe._FixedF6Verifier()
    binding = probe._binding(tmp_path, provider, f6)
    bridge = probe.ClaudeOnlineHookBridge(binding=binding)
    receipt = bridge.handle_bound(
        binding,
        {
            "kind": "ack",
            "delivery_id": "",
            "stage": "written",
            "evidence_id": "x",
        },
    )

    assert receipt.valid is True
    assert receipt.body["error"] == "invalid_ack"
    samples = probe.measure_events(
        [
            {
                "event_id": "ack",
                "payload": {"hook_event_name": "PostToolUse"},
            }
        ],
        lambda index, event: receipt,
    )
    assert samples[0]["ok"] is False
    assert samples[0]["failure_reason"] == "adapter_rejected"


def test_timing_stops_before_result_conversion(monkeypatch) -> None:
    ticks: list[int] = []

    def clock() -> int:
        ticks.append(len(ticks))
        return 1_000_000 if len(ticks) == 1 else 5_000_000

    monkeypatch.setattr(probe.time, "perf_counter_ns", clock)

    class Result:
        delivery_ids = ()

        @property
        def seq(self) -> int:
            assert len(ticks) == 2, "summary conversion ran inside the timer"
            return 7

    samples = probe.measure_events(
        [{"event_id": "e", "payload": {"hook_event_name": "X"}}],
        lambda index, event: Result(),
    )

    assert samples[0]["elapsed_ms"] == 4.0
    assert samples[0]["detail"] == {"seq": 7, "delivery_id_count": 0}


def test_open_loop_single_session_burst_reports_backlog(tmp_path: Path) -> None:
    result = probe.run_open_loop_scenario(
        "single_session_burst", 12, tmp_path / "burst", budget_ms=0.0
    )

    assert result["status"] == "ok"
    assert result["events"] == 12
    assert result["synthetic"] is True
    assert result["completed"] == 12
    assert result["failure_count"] == 0
    # A burst at offset zero must leave requests queued behind a busy worker.
    assert result["peak_outstanding"] >= 2
    assert result["backlog_events"] >= 1
    assert result["latency_stats"]["count"] == 12
    for sample in result["samples"]:
        assert sample["timestamp_source"] == replay.SYNTHETIC
        assert sample["planned_s"] == 0.0
        assert sample["actual_s"] is not None
        assert sample["start_s"] is not None
        assert sample["finish_s"] is not None
        assert sample["finish_s"] >= sample["start_s"] >= sample["actual_s"]
    assert probe.CONTENT_SENTINEL not in json.dumps(result, ensure_ascii=False)


def test_open_loop_two_sessions_serve_both_sessions(tmp_path: Path) -> None:
    result = probe.run_open_loop_scenario(
        "two_sessions", 12, tmp_path / "two", budget_ms=0.0
    )

    assert result["status"] == "ok"
    assert len(result["sessions"]) == 2
    assert {sample["session"] for sample in result["samples"]} == set(
        result["sessions"]
    )
    assert result["completed"] == 12
    assert result["failure_count"] == 0
    assert result["peak_outstanding"] >= 2


def test_open_loop_invalid_receipt_counts_as_failure() -> None:
    result = replay.Result(
        0, "s", 0.0, replay.SYNTHETIC,
        planned_arrival=0.0, actual_arrival=0.0, queue_start=0.0,
        completion=0.001,
    )
    report = probe.summarize_open_loop(
        replay.Summary(results=(result,)),
        {0: {"ok": False, "failure_reason": "receipt_invalid"}},
        budget_ms=10.0,
    )

    assert report["failure_count"] == 1
    assert report["receipt_failure_count"] == 1
    assert report["samples"][0]["ok"] is False
    assert report["samples"][0]["failure_reason"] == "receipt_invalid"


def test_open_loop_event_without_completion_counts_as_failure() -> None:
    result = replay.Result(
        0, "s", 0.0, replay.SYNTHETIC,
        planned_arrival=0.0, actual_arrival=0.0,
    )
    report = probe.summarize_open_loop(
        replay.Summary(results=(result,)), {}, budget_ms=10.0
    )

    assert report["not_completed_count"] == 1
    assert report["failure_count"] == 1
    assert report["samples"][0]["failure_reason"] == "not_completed"
    assert report["samples"][0]["finish_s"] is None


def test_open_loop_report_marks_synthetic_and_diagnostic_budget(
    tmp_path: Path,
) -> None:
    report = probe.run_open_loop(
        events=6, budget_ms=5.0, timeout_ms=2000,
        workspace=tmp_path / "open-loop",
    )

    assert report["synthetic"] is True
    assert report["claim_scope"] == probe.OPEN_LOOP_CLAIM_SCOPE
    assert report["config"]["budget_ms_diagnostic_only"] == 5.0
    assert set(report["scenarios"]) == set(probe.OPEN_LOOP_SCENARIOS)
    for scenario in report["scenarios"].values():
        assert scenario["status"] == "ok"
        assert scenario["synthetic"] is True
    assert "NOT a frozen Agent wait budget" in report["disclaimer"]


def test_coverage_declares_covered_and_unmeasured_boundaries() -> None:
    assert set(probe.COVERAGE) == set(probe.MODES)
    assert any(
        "local_transport" in value for value in probe.COVERAGE.values()
    )
    for boundary in (
        "host_hook_process_startup",
        "real_agent_inter_arrival",
        "real_semantic_model_wait",
        "network_transport",
    ):
        assert boundary in probe.UNMEASURED
