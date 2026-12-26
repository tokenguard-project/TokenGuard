"""Validation tests for the RQ4 online-core performance baseline tool.

The tests drive a real, synthetic ``OnlineDetectionSession`` through the same
public baseline entry point the CLI uses.  They cover the pre and post stages,
post-stage added verdicts, the error-rate accounting, the network brake, the
content-free judgement signature, and the explicit sample/path handling.  No
J1 trace file is read and nothing here touches a provider or a socket.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import socket
import sys

import pytest

from src.engine.modeling.observation.records import (
    PendingCall,
    ReplayEvent,
    TraceBundle,
)

_MODULE_PATH = pathlib.Path(__file__).with_name("replay_online_baseline.py")


def _load_baseline():
    spec = importlib.util.spec_from_file_location(
        "replay_online_baseline", _MODULE_PATH
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


baseline = _load_baseline()

TID = "t"


# -- synthetic trace builders ---------------------------------------------


def _call(
    call_id: str,
    name: str,
    arguments: dict,
    message_index: int,
    *,
    call_index: int = 0,
) -> PendingCall:
    return PendingCall(
        trace_id=TID,
        call_id=call_id,
        original_call_id=None,
        message_index=message_index,
        call_index=call_index,
        tool_name_raw=name,
        arguments_raw=json.dumps(arguments),
        arguments=arguments,
        argument_status="valid",
    )


def _event(event_id: str, order: int, kind: str, **kwargs) -> ReplayEvent:
    return ReplayEvent(
        event_id=event_id,
        trace_id=TID,
        order_key=(order,),
        kind=kind,
        **kwargs,
    )


def _trace(
    calls: tuple[PendingCall, ...], events: tuple[ReplayEvent, ...]
) -> TraceBundle:
    return TraceBundle(
        trace_id=TID,
        source="github",
        channel="test",
        dialect="entire-claude",
        cwd="/repo",
        path_platform="posix",
        calls=calls,
        events=events,
    )


def _repeat_read_trace() -> TraceBundle:
    """Read, identical read (pre-hit Rule①), write, read again."""

    read = {"file_path": "/repo/a.py"}
    calls = (
        _call("r1", "Read", read, 0),
        _call("r2", "Read", read, 1),
        _call("w1", "Write", {"file_path": "/repo/a.py", "content": "new\n"}, 2),
        _call("r3", "Read", read, 3),
    )
    events = (
        _event(
            "prompt", 0, "message", role="user", origin="human",
            content="Read, write, read.",
        ),
        _event(
            "r1-call", 1, "tool_call", call_id="r1", tool_name_raw="Read",
            arguments=read, argument_status="valid",
        ),
        _event(
            "r1-result", 2, "tool_result", call_id="r1",
            content="line\n" * 10, status="success", result_status="complete",
        ),
        _event(
            "r2-call", 3, "tool_call", call_id="r2", tool_name_raw="Read",
            arguments=read, argument_status="valid",
        ),
        _event(
            "r2-result", 4, "tool_result", call_id="r2",
            content="line\n" * 10, status="success", result_status="complete",
        ),
        _event(
            "w1-call", 5, "tool_call", call_id="w1", tool_name_raw="Write",
            arguments={"file_path": "/repo/a.py", "content": "new\n"},
            argument_status="valid",
        ),
        _event(
            "w1-result", 6, "tool_result", call_id="w1",
            content="ok", status="success", result_status="complete",
        ),
        _event(
            "r3-call", 7, "tool_call", call_id="r3", tool_name_raw="Read",
            arguments=read, argument_status="valid",
        ),
        _event(
            "r3-result", 8, "tool_result", call_id="r3",
            content="new\n", status="success", result_status="complete",
        ),
    )
    return _trace(calls, events)


def _double_write_trace() -> TraceBundle:
    """Two writes to one file produce a D.1/F.2 post-stage delta."""

    write1 = {"file_path": "/repo/a.py", "content": "first"}
    write2 = {"file_path": "/repo/a.py", "content": "second"}
    calls = (
        _call("w1", "Write", write1, 0),
        _call("w2", "Write", write2, 1),
    )
    events = (
        _event(
            "prompt", 0, "message", role="user", origin="human",
            content="Write the file twice.",
        ),
        _event(
            "w1-call", 1, "tool_call", call_id="w1", tool_name_raw="Write",
            arguments=write1, argument_status="valid",
        ),
        _event(
            "w1-result", 2, "tool_result", call_id="w1",
            content="done", status="success", result_status="complete",
        ),
        _event(
            "w2-call", 3, "tool_call", call_id="w2", tool_name_raw="Write",
            arguments=write2, argument_status="valid",
        ),
        _event(
            "w2-result", 4, "tool_result", call_id="w2",
            content="done", status="success", result_status="complete",
        ),
    )
    return _trace(calls, events)


def _ghost_call_trace() -> TraceBundle:
    """One tool_call event has no PendingCall, forcing a recorded fault."""

    read = {"file_path": "/repo/a.py"}
    calls = (_call("r1", "Read", read, 0),)
    events = (
        _event(
            "prompt", 0, "message", role="user", origin="human",
            content="Read.",
        ),
        _event(
            "r1-call", 1, "tool_call", call_id="r1", tool_name_raw="Read",
            arguments=read, argument_status="valid",
        ),
        _event(
            "r1-result", 2, "tool_result", call_id="r1",
            content="a\n", status="success", result_status="complete",
        ),
        _event(
            "ghost-call", 3, "tool_call", call_id="ghost",
            tool_name_raw="Read", arguments=read, argument_status="valid",
        ),
    )
    return _trace(calls, events)


# -- tests -----------------------------------------------------------------


def test_native_core_measures_pre_and_post_stages():
    result = baseline.run_trace(_repeat_read_trace(), repeat=2)

    assert result["schema"] == "rq4-online-baseline/v1"
    assert result["mode"] == "native_core"
    assert result["scope"] == "local_detection_core_only"

    assert result["counts"]["tool_calls"] == 4
    assert result["counts"]["results"] == 4

    # The identical second read is a pre-stage A.1 hit.
    assert result["judgment"]["pre_small_classes"].get("A.1") == 1

    stages = result["stage_totals"]
    assert stages["pre"]["calls"] == 4
    assert stages["commit"]["calls"] == 4
    assert stages["post"]["calls"] == 4
    assert stages["finalize"]["calls"] == 1

    pre_rows = [row for row in result["timings"] if row["stage"] == "pre"]
    assert len(pre_rows) == 4
    assert [row["seen_calls"] for row in pre_rows] == [1, 2, 3, 4]
    assert all(row["wall_ns"] >= 0 for row in pre_rows)
    assert all(row["cpu_ns"] >= 0 for row in pre_rows)
    assert all(row["event_index"] >= 0 for row in pre_rows)
    assert all(row["step_index"] >= 1 for row in pre_rows)

    assert result["error_rate"]["errors"] == 0
    assert result["error_rate"]["rate"] == 0.0
    assert result["faults"] == []


def test_post_stage_delta_is_captured():
    result = baseline.run_trace(_double_write_trace())

    # A second write to the same path is backtracked at post time.
    assert result["judgment"]["post_added"].get("D.1") == 1
    assert result["judgment"]["changes"]["added"] >= 1
    assert result["stage_totals"]["post"]["calls"] == 2
    post_rows = [row for row in result["timings"] if row["stage"] == "post"]
    assert len(post_rows) == 2
    assert all(row["ok"] for row in post_rows)


def test_error_rate_counts_a_recorded_fault():
    result = baseline.run_trace(_ghost_call_trace())

    assert result["error_rate"]["errors"] == 1
    assert result["error_rate"]["attempts"] > 1
    assert 0.0 < result["error_rate"]["rate"] <= 1.0
    resolve_faults = [
        fault for fault in result["faults"] if fault["stage"] == "resolve"
    ]
    assert len(resolve_faults) == 1
    assert resolve_faults[0]["error"] == "MissingPendingCall"
    # The healthy call still runs through pre and post.
    assert result["stage_totals"]["pre"]["calls"] == 1
    assert result["stage_totals"]["post"]["calls"] == 1


def test_signature_is_stable_and_content_free():
    result = baseline.run_trace(_repeat_read_trace(), repeat=3)

    assert result["signature_repeatable"] is True
    assert len(set(result["signatures"])) == 1
    assert re.fullmatch(r"[0-9a-f]{64}", result["judgment"]["signature"])

    dumped = json.dumps(result, default=str)
    # Raw trace content must never appear in the report.
    assert "Read, write, read." not in dumped
    assert "/repo/a.py" not in dumped
    assert "line\n" not in dumped

    summary = json.dumps(baseline.summarize(result), default=str)
    assert "Read, write, read." not in summary
    assert "/repo/a.py" not in summary


def test_provenance_pins_the_native_core_arm():
    result = baseline.run_trace(_repeat_read_trace())
    provenance = result["provenance"]
    assert provenance["ablation_arm"] == "no_intent"
    assert provenance["enable_f6_online"] is False
    assert provenance["detector_mode"] == "structure-only"
    assert provenance["semantics_attached"] is False


def test_network_guard_blocks_outbound_connect():
    baseline.install_network_guard()
    sock = socket.socket()
    try:
        with pytest.raises(PermissionError):
            sock.connect(("127.0.0.1", 9))
    finally:
        sock.close()
        baseline.disable_network_guard()


def test_select_samples_is_reproducible_and_bounded():
    index = [{"n": 0}, {"n": 1}, {"n": 2}]
    assert baseline.select_samples(index, [2, 0]) == [
        {"n": 2},
        {"n": 0},
    ]
    with pytest.raises(baseline.BaselineError):
        baseline.select_samples(index, [3])
    with pytest.raises(baseline.BaselineError):
        baseline.select_samples(index, [])


def test_missing_sample_path_is_explicit(tmp_path):
    task = {
        "n": 7,
        "trace_id": "x",
        "segment": 0,
        "path": "missing/events.jsonl",
    }
    with pytest.raises(baseline.SampleNotFound, match="missing"):
        baseline._resolve_events_path(task, tmp_path)


def test_index_path_escape_and_non_events_are_rejected(tmp_path):
    escape = {
        "n": 1,
        "trace_id": "x",
        "segment": 0,
        "path": "../evil/events.jsonl",
    }
    with pytest.raises(baseline.BaselineError, match="escapes"):
        baseline._resolve_events_path(escape, tmp_path)

    wrong_name = {
        "n": 1,
        "trace_id": "x",
        "segment": 0,
        "path": "some/trace_index.jsonl",
    }
    with pytest.raises(baseline.BaselineError, match="events.jsonl"):
        baseline._resolve_events_path(wrong_name, tmp_path)


def test_load_index_reports_missing_file(tmp_path):
    with pytest.raises(baseline.BaselineError, match="J1 index not found"):
        baseline.load_index(tmp_path / "absent.json")


# -- review-fix regressions ------------------------------------------------


def _write_index(tmp_path, count=1):
    rows = [
        {
            "n": i,
            "trace_id": TID,
            "segment": 0,
            "path": f"s{i}/events.jsonl",
        }
        for i in range(count)
    ]
    path = tmp_path / "index.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


def test_network_guard_scope_survives_a_fault_and_is_restored():
    with baseline.network_guard():
        for _ in range(2):
            sock = socket.socket()
            try:
                with pytest.raises(PermissionError):
                    sock.connect(("127.0.0.1", 9))
            finally:
                sock.close()
        # A blocked call raising inside the scope must not stand the guard down.
        assert baseline._guard_active is True
    assert baseline._guard_active is False


def test_cli_batch_guard_covers_every_sample(tmp_path, monkeypatch):
    index = _write_index(tmp_path, 2)
    seen = []
    real_run = baseline.run_trace

    def spy(trace, **kwargs):
        seen.append(baseline._guard_active)
        return real_run(trace, **kwargs)

    monkeypatch.setattr(baseline, "run_trace", spy)
    monkeypatch.setattr(
        baseline,
        "load_trace",
        lambda task, root: (_repeat_read_trace(), 0, 4),
    )
    rc = baseline.main(["--index", str(index), "--ids", "0", "1"])
    assert seen == [True, True]
    assert rc == 0
    assert baseline._guard_active is False


def test_run_trace_pins_caller_commit_without_spawning_git(monkeypatch):
    def boom():
        raise AssertionError("run_trace must not spawn git")

    monkeypatch.setattr(baseline, "_git_head", boom)
    result = baseline.run_trace(_repeat_read_trace(), baseline_commit="abc123")
    assert result["provenance"]["baseline_commit"] == "abc123"
    default = baseline.run_trace(_repeat_read_trace())
    assert default["provenance"]["baseline_commit"] is None


def test_repeat_retains_each_round_and_aggregates():
    result = baseline.run_trace(_repeat_read_trace(), repeat=3)
    rounds = result["rounds"]
    assert len(rounds) == 3
    assert [r["round_index"] for r in rounds] == [0, 1, 2]
    assert [r["thermal"] for r in rounds] == ["cold", "warm", "warm"]
    for round_result in rounds:
        assert round_result["timings"]
        assert round_result["faults"] == []

    agg = result["aggregate"]
    assert agg["unit"] == "ns"
    assert agg["rounds"] == 3
    assert agg["by_stage"]["pre"]["count"] == 12  # 4 calls x 3 rounds
    wall = agg["by_stage"]["pre"]["wall_ns"]
    assert wall["p50"] <= wall["p95"] <= wall["p99"] <= wall["max"]
    assert agg["by_call_bucket"]["1-10"]["pre"]["count"] == 12
    assert agg["by_call_bucket"]["0"]["lifecycle"]["count"] == 3
    assert agg["by_thermal"]["cold"]["by_stage"]["pre"]["count"] == 4
    assert agg["by_thermal"]["warm"]["by_stage"]["pre"]["count"] == 8


def test_percentile_interpolates_known_values():
    assert baseline._percentile([1, 2, 3, 4, 5], 0.5) == 3.0
    assert baseline._percentile([1, 2, 3, 4, 5], 0.95) == pytest.approx(4.8)
    assert baseline._percentile([7], 0.99) == 7.0
    assert baseline._percentile([], 0.5) == 0.0


def test_status_reports_stage_fault_and_nonrepeatable_signature():
    fault_status = baseline._status_from_rounds(
        [
            {"faults": [{"stage": "post"}], "judgment": {"signature": "a"}},
            {"faults": [], "judgment": {"signature": "a"}},
        ]
    )
    assert fault_status["state"] == "degraded"
    assert fault_status["stage_faults"] == 1
    assert "stage_faults" in fault_status["problems"]

    signature_status = baseline._status_from_rounds(
        [
            {"faults": [], "judgment": {"signature": "a"}},
            {"faults": [], "judgment": {"signature": "b"}},
        ]
    )
    assert signature_status["state"] == "degraded"
    assert signature_status["signature_repeatable"] is False
    assert "signature_not_repeatable" in signature_status["problems"]


def test_cli_exits_nonzero_on_stage_fault(tmp_path, monkeypatch):
    index = _write_index(tmp_path, 1)
    monkeypatch.setattr(
        baseline,
        "load_trace",
        lambda task, root: (_ghost_call_trace(), 0, 1),
    )
    out = tmp_path / "out"
    rc = baseline.main(
        ["--index", str(index), "--ids", "0", "--out-dir", str(out)]
    )
    assert rc != 0
    record = json.loads((out / "baseline_n0.json").read_text(encoding="utf-8"))
    assert record["status"]["state"] == "degraded"
    assert record["status"]["stage_faults"] == 1
    assert "stage_faults" in record["status"]["problems"]


def test_cli_exits_nonzero_on_nonrepeatable_signature(tmp_path, monkeypatch):
    index = _write_index(tmp_path, 1)
    real_run = baseline.run_trace

    def fake_run(trace, **kwargs):
        result = real_run(trace, **kwargs)
        result["signature_repeatable"] = False
        result["status"] = baseline._status_from_rounds(
            [
                {"faults": [], "judgment": {"signature": "a"}},
                {"faults": [], "judgment": {"signature": "b"}},
            ]
        )
        return result

    monkeypatch.setattr(
        baseline,
        "load_trace",
        lambda task, root: (_repeat_read_trace(), 0, 4),
    )
    monkeypatch.setattr(baseline, "run_trace", fake_run)
    out = tmp_path / "out"
    rc = baseline.main(
        ["--index", str(index), "--ids", "0", "--out-dir", str(out)]
    )
    assert rc != 0
    record = json.loads((out / "baseline_n0.json").read_text(encoding="utf-8"))
    assert "signature_not_repeatable" in record["status"]["problems"]


def test_cli_records_missing_material_and_continues(tmp_path, monkeypatch):
    index = _write_index(tmp_path, 2)
    loads = []

    def fake_load(task, root):
        loads.append(task["n"])
        if task["n"] == 0:
            raise baseline.TraceMaterialMissing("call_map.jsonl", task["trace_id"])
        return _repeat_read_trace(), 0, 4

    monkeypatch.setattr(baseline, "load_trace", fake_load)
    out = tmp_path / "out"
    rc = baseline.main(
        ["--index", str(index), "--ids", "0", "1", "--out-dir", str(out)]
    )
    assert rc != 0
    assert loads == [0, 1]  # the second sample is never silently dropped
    records = {
        path.name: json.loads(path.read_text(encoding="utf-8"))
        for path in out.glob("*.json")
    }
    assert set(records) == {"baseline_n0.json", "baseline_n1.json"}
    missing = records["baseline_n0.json"]
    assert missing["status"]["state"] == "error"
    assert missing["error"]["kind"] == "missing_material"
    assert missing["error"]["type"] == "TraceMaterialMissing"
    assert records["baseline_n1.json"]["status"]["state"] == "ok"


def test_turn_end_coverage_is_unavailable_for_frozen_events():
    result = baseline.run_trace(_repeat_read_trace())
    coverage = result["coverage"]["turn_end"]
    assert coverage["status"] == "unavailable"
    assert coverage["calls"] == 0
    assert coverage["source"] == "none"
    assert "turn_end" not in result["stage_totals"]
    assert result["limits"]["turn_end"] == "coverage_unavailable"
    assert result["status"]["state"] == "ok"


def test_turn_end_runs_at_an_explicit_boundary_without_reordering_events():
    result = baseline.run_trace(
        _repeat_read_trace(), turn_boundaries=[(2, "turn-1")]
    )
    coverage = result["coverage"]["turn_end"]
    assert coverage["status"] == "available"
    assert coverage["calls"] == 1
    assert coverage["source"] == "explicit_boundaries"
    assert result["counts"]["turn_end_calls"] == 1
    assert result["limits"]["turn_end"] == "coverage_available"

    turn_rows = [
        row for row in result["timings"] if row["stage"] == "turn_end"
    ]
    assert len(turn_rows) == 1
    assert turn_rows[0]["event_index"] == 2
    # The boundary is inserted between events; pre-stage event order is intact.
    pre_indices = [
        row["event_index"]
        for row in result["timings"]
        if row["stage"] == "pre"
    ]
    assert pre_indices == [1, 3, 5, 7]
    assert result["signature_repeatable"] is True


def test_scope_limits_are_explicit():
    result = baseline.run_trace(_repeat_read_trace())
    limits = result["limits"]
    assert limits["scope"] == "local_detection_core_only"
    assert limits["ablation_arm"] == "no_intent"
    assert limits["enable_f6_online"] is False
    assert limits["detector_mode"] == "structure-only"
    assert limits["semantics_attached"] is False
    assert limits["comparison"] == "legacy_j1_structure"
    assert limits["full_semantic_mode"] == "not_implemented"
