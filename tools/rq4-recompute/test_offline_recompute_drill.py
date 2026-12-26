"""Tests for homogeneous pre-compression shadow rescan and offline recompute drill (WS2-11)."""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import sys
from pathlib import Path

import pytest

from src.engine.modeling.metrics.rq4_accounting import (
    PairKey,
    PricingTable,
)
from src.harness.experiment_storage import (
    offline_recompute_paths,
    run_artifact_paths,
)
from src.harness.receipt_store import Receipt, ReceiptStore, SessionKey


def _load_sibling(filename: str, mod_name: str):
    path = Path(__file__).with_name(filename)
    if not path.exists():
        raise ImportError(f"missing module {path}")
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")


def _usage_row(
    *,
    run_id: str,
    request_id: str,
    role: str = "main_agent",
    status: str = "ok",
    lifecycle: str = "terminal",
    revision: int = 1,
    input_tokens: int | None = 100,
    output_tokens: int | None = 10,
    cache_read_tokens: int | None = 5,
    cache_write_tokens: int | None = 0,
    input_includes_cache: bool = False,
    read_applicable: bool = True,
    write_applicable: bool = True,
    nested_usage: bool = False,
    list_attempt_id: bool = False,
    attempt_no: int = 1,
) -> dict[str, object]:
    att_key = [run_id, "main", request_id, attempt_no]
    row: dict[str, object] = {
        "attempt_id": att_key if list_attempt_id else json.dumps(att_key),
        "role": role,
        "model_id": "model-a",
        "model_revision": "model-a",
        "price_version": "v1",
        "status": status,
        "lifecycle": lifecycle,
        "revision": revision,
    }
    usage_fields = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_tokens": cache_read_tokens,
        "cache_write_tokens": cache_write_tokens,
        "input_includes_cache": input_includes_cache,
        "read_applicable": read_applicable,
        "write_applicable": write_applicable,
    }
    if nested_usage:
        row["usage"] = usage_fields
    else:
        row.update(usage_fields)
    return row


def _seed_run(
    root: Path,
    *,
    batch_id: str,
    task_id: str,
    host: str,
    arm: str,
    repeat_idx: int,
    run_id: str,
    events: list[dict[str, object]],
    physical_requests: list[dict[str, object]],
    completed: bool,
    passed: bool | None,
    denied_attempts: list[dict[str, object]] | None = None,
    audit_rows: list[dict[str, object]] | None = None,
    with_receipt_db: bool | None = None,
    failure_category: str | None = None,
    events_source: str = "host_native_telemetry",
    usage_source: str = "provider_usage",
):
    rpaths = run_artifact_paths(
        root, batch_id, task_id, host, arm, repeat_idx, run_id
    )
    rpaths.w1_dir.mkdir(parents=True, exist_ok=True)
    rpaths.telemetry_dir.mkdir(parents=True, exist_ok=True)
    rpaths.judge_dir.mkdir(parents=True, exist_ok=True)

    _write_jsonl(rpaths.events_jsonl_path, events)
    _write_jsonl(rpaths.physical_requests_path, physical_requests)
    _write_jsonl(rpaths.denied_attempts_jsonl_path, denied_attempts or [])
    _write_jsonl(rpaths.audit_jsonl_path, audit_rows or [])
    _write_jsonl(rpaths.receipts_jsonl_path, [])
    _write_jsonl(rpaths.timing_spans_jsonl_path, [])
    _write_jsonl(rpaths.semantic_evidence_jsonl_path, [])

    receipt_cap = "not_applicable" if arm == "vanilla" else "active"
    if with_receipt_db is None:
        with_receipt_db = receipt_cap == "active"

    rpaths.run_metadata_path.write_text(
        json.dumps(
            {
                "schema_version": "rq4-stage0-v1",
                "run_id": run_id,
                "experiment_batch_id": batch_id,
                "task_id": task_id,
                "task_bundle_version": "rq4-stage0-v1",
                "host": host,
                "build_id": "0.160.0" if host == "codex" else "2.1.335.0",
                "binary_sha256": "f" * 64,
                "model_revision": "model-a",
                "arm": arm,
                "repeat_idx": repeat_idx,
                "policy_revision": "rq4-v1.1-provisional",
                "protocol_digest": "a" * 64,
                "policy_digest": "b" * 64,
                "receipt_capability": receipt_cap,
                "price_version": "v1",
                "config_digest_by_scope": {
                    f"{host}/{run_id}/sess-{run_id}/main/0": "c" * 64
                },
                "events_source": events_source,
                "usage_source": usage_source,
            }
        ),
        encoding="utf-8",
    )
    if failure_category is None:
        if not completed:
            failure_category = "infra_failure"
        elif passed is None:
            failure_category = "judge_unavailable"
        elif passed:
            failure_category = "none"
        else:
            failure_category = "objective_fail"
    rpaths.verdict_path.write_text(
        json.dumps(
            {
                "billing_available": True,
                "objective_status": (
                    "pass" if passed is True else ("fail" if passed is False else "unknown")
                ),
                "rubric_passed": None,
                "similarity_score": None,
                "prohibition_violated": False,
                "prohibition_violation_count": 0,
                "binary_completed": passed,
                "judge_digest": "d" * 64,
                "completed": completed,
                "failure_category": failure_category,
            }
        ),
        encoding="utf-8",
    )

    if with_receipt_db:
        store = ReceiptStore(rpaths.telemetry_dir)
        key = SessionKey(
            host=host,
            run_id=run_id,
            session_id=f"sess-{run_id}",
            actor="main",
            generation=0,
            arm=arm,
            revision="rq4-v1.1-provisional",
            version="0.160.0" if host == "codex" else "2.1.335.0",
        )
        store.transact(
            key,
            epoch=0,
            event_id="ev-init",
            digest="digest-init",
            apply=lambda seq: Receipt(seq=seq, body={}, delivery_ids=()),
        )
    return rpaths


def _repeat_read_native_events(
    trace_id: str, *, include_compaction: bool = False
) -> list[dict[str, object]]:
    events: list[dict[str, object]] = [
        {
            "event_id": "p0",
            "trace_id": trace_id,
            "order_key": [0],
            "kind": "message",
            "role": "user",
            "origin": "human",
            "content": "Read /repo/a.py and fix bug.",
            "pre_compression": True,
        },
        {
            "event_id": "c1-call",
            "trace_id": trace_id,
            "order_key": [1],
            "kind": "tool_call",
            "call_id": "c1",
            "tool_name_raw": "Read",
            "arguments": {"file_path": "/repo/a.py"},
            "arguments_raw": '{"file_path":"/repo/a.py"}',
            "argument_status": "valid",
            "pre_compression": True,
        },
        {
            "event_id": "c1-res",
            "trace_id": trace_id,
            "order_key": [2],
            "kind": "tool_result",
            "call_id": "c1",
            "content": "ok\n",
            "status": "success",
            "result_status": "complete",
            "pre_compression": True,
        },
        {
            "event_id": "c2-call",
            "trace_id": trace_id,
            "order_key": [3],
            "kind": "tool_call",
            "call_id": "c2",
            "tool_name_raw": "Read",
            "arguments": {"file_path": "/repo/a.py"},
            "arguments_raw": '{"file_path":"/repo/a.py"}',
            "argument_status": "valid",
            "pre_compression": True,
        },
        {
            "event_id": "c2-res",
            "trace_id": trace_id,
            "order_key": [4],
            "kind": "tool_result",
            "call_id": "c2",
            "content": "ok\n",
            "status": "success",
            "result_status": "complete",
            "pre_compression": True,
        },
    ]
    if include_compaction:
        events.extend(
            [
                {
                    "event_id": "compact-1",
                    "trace_id": trace_id,
                    "order_key": [5],
                    "kind": "context_reset",
                    "source_ref": {"completed_compaction": True},
                },
                {
                    "event_id": "c3-call",
                    "trace_id": trace_id,
                    "order_key": [6],
                    "kind": "tool_call",
                    "call_id": "c3",
                    "tool_name_raw": "Read",
                    "arguments": {"file_path": "/repo/a.py"},
                    "arguments_raw": '{"file_path":"/repo/a.py"}',
                    "argument_status": "valid",
                },
                {
                    "event_id": "c3-res",
                    "trace_id": trace_id,
                    "order_key": [7],
                    "kind": "tool_result",
                    "call_id": "c3",
                    "content": "ok\n",
                    "status": "success",
                    "result_status": "complete",
                },
            ]
        )
    return events


def test_shadow_rescan_opens_receipts_readonly_and_scans_pre_compression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    sr = _load_sibling("shadow_rescan.py", "rq4_shadow_rescan")
    root = tmp_path / "exp"
    rpaths = _seed_run(
        root,
        batch_id="b1",
        task_id="T001",
        host="claude",
        arm="empty_plugin",
        repeat_idx=0,
        run_id="run-ro",
        events=_repeat_read_native_events("sess-run-ro", include_compaction=True),
        physical_requests=[],
        completed=True,
        passed=True,
    )
    os.chmod(rpaths.receipts_sqlite_path, stat.S_IREAD)
    try:
        rescan = sr.shadow_rescan_run(rpaths.run_dir, strict=False)
    finally:
        os.chmod(rpaths.receipts_sqlite_path, stat.S_IREAD | stat.S_IWRITE)

    assert rescan["pre_compression_event_count"] == 5
    assert rescan["total_event_count"] == 8
    assert rescan["mode"] == "structure-only"
    assert rescan["semantic_subtypes_status"] == {
        "E.1": "not_evaluated",
        "E.2": "not_evaluated",
        "E.3": "not_evaluated",
        "F.6": "structural_only",
    }
    assert rescan["receipt_store_readonly_ok"] is True
    assert rescan["receipt_row_count"] == 1
    assert rescan["homogeneous_inputs"] is True
    assert rescan["subtype_counts"].get("A.1", 0) >= 1

    # pre_compression_content takes precedence over compressed content, and v1 DB is rejected.
    import sqlite3

    v1_paths = _seed_run(
        root,
        batch_id="b1",
        task_id="T002",
        host="claude",
        arm="empty_plugin",
        repeat_idx=0,
        run_id="run-v1",
        events=[
            {
                "event_id": "p0",
                "trace_id": "sess-v1",
                "order_key": [0],
                "kind": "message",
                "role": "user",
                "origin": "human",
                "content": "[COMPRESSED]",
                "pre_compression_content": "Original full user request before compression.",
            }
        ],
        physical_requests=[],
        completed=True,
        passed=True,
        with_receipt_db=False,
    )
    conn = sqlite3.connect(v1_paths.receipts_sqlite_path)
    conn.execute("CREATE TABLE events (id INTEGER PRIMARY KEY)")
    conn.execute("PRAGMA user_version = 1")
    conn.commit()
    conn.close()
    res_v1 = sr.shadow_rescan_run(v1_paths.run_dir, strict=False)
    assert res_v1["receipt_store_readonly_ok"] is False
    assert "sqlite_schema_version_invalid" in str(res_v1["receipt_readonly_error"])
    assert res_v1["pre_compression_event_count"] == 1
    with pytest.raises(RuntimeError, match="sqlite_schema_version_invalid"):
        sr.shadow_rescan_run(v1_paths.run_dir, strict=True)

    ev_obj = sr._to_agent_event(
        {"event_id": "e1", "content": "[COMPRESSED]", "pre_compression_content": "RAW"},
        trace_id="t",
        index=0,
    )
    assert ev_obj.content == "RAW"


def test_shadow_rescan_is_homogeneous_across_empty_plugin_and_full(
    tmp_path: Path,
) -> None:
    sr = _load_sibling("shadow_rescan.py", "rq4_shadow_rescan")
    root = tmp_path / "exp"
    events = _repeat_read_native_events("sess-shared")
    empty_paths = _seed_run(
        root,
        batch_id="b1",
        task_id="T001",
        host="claude",
        arm="empty_plugin",
        repeat_idx=0,
        run_id="r-empty",
        events=events,
        physical_requests=[],
        completed=True,
        passed=True,
    )
    full_paths = _seed_run(
        root,
        batch_id="b1",
        task_id="T001",
        host="claude",
        arm="full",
        repeat_idx=0,
        run_id="r-full",
        events=events,
        physical_requests=[],
        completed=True,
        passed=True,
        audit_rows=[
            {"stage": "pre", "policy_subtype": "A.1", "allow_execution": False}
        ],
        denied_attempts=[
            {
                "call_id": "denied-c3",
                "tool_name": "Read",
                "denied_before_start": True,
                "raw_arguments": {"file_path": "/repo/a.py"},
            }
        ],
    )

    res_empty = sr.shadow_rescan_run(empty_paths.run_dir, strict=False)
    res_full = sr.shadow_rescan_run(full_paths.run_dir, strict=False)
    assert res_empty["subtype_counts"] == res_full["subtype_counts"]
    assert res_empty["homogeneous_inputs"] is True
    assert res_full["homogeneous_inputs"] is True
    assert res_full["denied_attempt_count"] == 1


def test_offline_recompute_drill_positive_strict_and_negative_pending_packs(
    tmp_path: Path,
) -> None:
    drill = _load_sibling("offline_recompute_drill.py", "rq4_offline_recompute_drill")
    root = tmp_path / "exp"

    # Positive pack (strict=True passes):
    # - T001: baseline passes (binary_completed=True), treatment times out (completed=True, binary_completed=False) -> PASS_TO_FAIL.
    # - T003: checklist task with binary_completed=False -> True -> FAIL_TO_PASS + out-of-order stale revision=0 never clobbers terminal revision=1.
    _seed_run(
        root,
        batch_id="b-pos",
        task_id="T001",
        host="codex",
        arm="empty_plugin",
        repeat_idx=0,
        run_id="base-t1",
        events=_repeat_read_native_events("sess-base-t1"),
        physical_requests=[
            _usage_row(
                run_id="base-t1",
                request_id="req-1",
                input_tokens=200,
                output_tokens=100,
                cache_read_tokens=0,
                cache_write_tokens=0,
            )
        ],
        completed=True,
        passed=True,
    )
    _seed_run(
        root,
        batch_id="b-pos",
        task_id="T001",
        host="codex",
        arm="full",
        repeat_idx=0,
        run_id="treat-t1",
        events=_repeat_read_native_events("sess-treat-t1"),
        physical_requests=[
            _usage_row(
                run_id="treat-t1",
                request_id="req-1",
                input_tokens=300,
                output_tokens=100,
                cache_read_tokens=0,
                cache_write_tokens=0,
            )
        ],
        completed=True,
        passed=False,
    )
    _seed_run(
        root,
        batch_id="b-pos",
        task_id="T003",
        host="codex",
        arm="empty_plugin",
        repeat_idx=0,
        run_id="base-t3",
        events=_repeat_read_native_events("sess-base-t3"),
        physical_requests=[
            _usage_row(
                run_id="base-t3",
                request_id="req-3",
                input_tokens=500,
                output_tokens=0,
                cache_read_tokens=0,
                cache_write_tokens=0,
            )
        ],
        completed=True,
        passed=False,
    )
    _seed_run(
        root,
        batch_id="b-pos",
        task_id="T003",
        host="codex",
        arm="full",
        repeat_idx=0,
        run_id="treat-t3",
        events=_repeat_read_native_events("sess-treat-t3"),
        physical_requests=[
            # Out-of-order: terminal revision=1 arrives before stale revision=0 pending row.
            {
                **_usage_row(
                    run_id="treat-t3",
                    request_id="req-3",
                    input_tokens=250,
                    output_tokens=0,
                    cache_read_tokens=0,
                    cache_write_tokens=0,
                    lifecycle="terminal",
                    revision=1,
                ),
                "ttl_bucket": "5m",
            },
            _usage_row(
                run_id="treat-t3",
                request_id="req-3",
                status="unknown",
                lifecycle="pending",
                revision=0,
                input_tokens=None,
                output_tokens=None,
                cache_read_tokens=None,
                cache_write_tokens=None,
            ),
        ],
        completed=True,
        passed=True,
    )

    pos_report = drill.recompute_batch(
        root,
        "b-pos",
        baseline_arm="empty_plugin",
        treatment_arm="full",
        allocations=[
            ("T001", "codex", "model-a", 0),
            ("T003", "codex", "model-a", 0),
        ],
        pricing=PricingTable(),
        strict=True,
    )
    assert pos_report["outcome_counts"]["pass_to_fail"] == 1
    assert pos_report["outcome_counts"]["fail_to_pass"] == 1
    assert pos_report["valid_pair_count"] == 2
    assert pos_report["open_pending_run_count"] == 0
    assert pos_report["gross_token_savings"] == 150

    # Negative pack: open pending attempt + QUALITY_UNSCORED under non-strict vs strict=True error.
    _seed_run(
        root,
        batch_id="b-neg",
        task_id="T002",
        host="codex",
        arm="empty_plugin",
        repeat_idx=0,
        run_id="base-t2",
        events=_repeat_read_native_events("sess-base-t2"),
        physical_requests=[
            _usage_row(
                run_id="base-t2",
                request_id="req-2",
                input_tokens=100,
                output_tokens=50,
                cache_read_tokens=0,
                cache_write_tokens=0,
            )
        ],
        completed=True,
        passed=True,
    )
    neg_treat = _seed_run(
        root,
        batch_id="b-neg",
        task_id="T002",
        host="codex",
        arm="full",
        repeat_idx=0,
        run_id="treat-t2",
        events=_repeat_read_native_events("sess-treat-t2"),
        physical_requests=[
            _usage_row(
                run_id="treat-t2",
                request_id="req-open",
                status="unknown",
                lifecycle="pending",
                revision=0,
                input_tokens=None,
                output_tokens=None,
                cache_read_tokens=None,
                cache_write_tokens=None,
            )
        ],
        completed=True,
        passed=None,
    )

    neg_report = drill.recompute_batch(
        root,
        "b-neg",
        baseline_arm="empty_plugin",
        treatment_arm="full",
        strict=False,
    )
    assert neg_report["outcome_counts"]["quality_unscored"] == 1
    assert neg_report["open_pending_run_count"] == 1
    assert neg_report["gross_token_savings"] is None

    with pytest.raises(RuntimeError, match="open_pending"):
        drill.recompute_run(neg_treat.run_dir, strict=True)
    with pytest.raises(RuntimeError, match="open_pending"):
        drill.recompute_batch(
            root,
            "b-neg",
            baseline_arm="empty_plugin",
            treatment_arm="full",
            allocations=[("T002", "codex", "model-a", 0)],
            pricing=PricingTable(),
            strict=True,
        )

    opaths = offline_recompute_paths(root, "b-neg", "treat-t2")
    assert opaths.shadow_rescan_path.is_file()
    assert opaths.recompute_report_path.is_file()

    # Missing J/verdict.json fails cleanly under strict=True.
    neg_treat.verdict_path.unlink()
    with pytest.raises(FileNotFoundError, match="missing_verdict"):
        drill.recompute_run(neg_treat.run_dir, strict=True)


def test_offline_recompute_cli_strict_self_test_exits_zero(tmp_path: Path) -> None:
    from src.engine.agent_adapters.harness_identity import (
        EXPERIMENT_LOCKED_BINARY_SHA256,
    )

    drill = _load_sibling("offline_recompute_drill.py", "rq4_offline_recompute_drill")
    exp_root = tmp_path / "exp"
    rc = drill.main(
        ["--strict", "--root", str(exp_root), "--allow-test-tmp"]
    )
    assert rc == 0
    batch_report = json.loads(
        (exp_root / "offline-recompute" / "strict-drill" / "batch_recompute_report.json").read_text(encoding="utf-8")
    )
    assert batch_report["gross_cost_usd_savings"] == pytest.approx(0.00016)
    assert batch_report["net_cost_usd_savings"] == pytest.approx(0.00016)
    treat_meta = json.loads(
        (
            run_artifact_paths(
                exp_root, "strict-drill", "T000_drill", "codex", "full", 0, "drill-treat"
            ).run_metadata_path
        ).read_text(encoding="utf-8")
    )
    assert treat_meta["binary_sha256"] == EXPERIMENT_LOCKED_BINARY_SHA256["codex"]


def test_shadow_rescan_unpacks_replaced_isolates_actors_excludes_denied_and_rejects_unknown_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HF-06: shadow_rescan handles replaced tuples, revoked hits, actors, denied calls, unknown host, and missing pre_compression_content."""
    monkeypatch.setenv("RQ1_A1_ECHO_COVER", "0")
    sr = _load_sibling("shadow_rescan.py", "rq4_shadow_rescan")
    root = tmp_path / "exp"

    # 1. Replaced tuple & revoked hit must not raise AttributeError.
    from src.engine.detection.redundancy.online_engine import (
        DetectionHit,
        IncrementalUnitDelta,
    )
    from src.engine.detection.redundancy.online_policy import (
        BehaviorMajorClass,
        NormalizedSubtype,
    )

    h_old = DetectionHit(
        unit_id="u1", node_id="n1", call_id="c1",
        subtype=NormalizedSubtype("F.2", "F.2", BehaviorMajorClass.LOW_EFFICIENCY),
        kind="oversplit:v1", category="low_efficiency", decided_by="structural",
        rationale="old", stage="post",
    )
    h_new = DetectionHit(
        unit_id="u2", node_id="n2", call_id="c2",
        subtype=NormalizedSubtype("F.1", "F.1", BehaviorMajorClass.LOW_EFFICIENCY),
        kind="overfetch:v1", category="low_efficiency", decided_by="structural",
        rationale="new", stage="post",
    )
    h_rev = DetectionHit(
        unit_id="u3", node_id="n3", call_id="c3",
        subtype=NormalizedSubtype("A.1", "A.1", BehaviorMajorClass.REDUNDANCY),
        kind="repetition_read:v1", category="repeat_read", decided_by="structural",
        rationale="rev", stage="post",
    )
    unit_hits = {"u1": "F.2", "u3": "A.1"}
    sr._apply_delta_to_unit_hits(
        unit_hits,
        IncrementalUnitDelta(added=(), revoked=(h_rev,), replaced=((h_old, h_new),), latency_ms=0.1),
    )
    assert unit_hits == {"u2": "F.1"}

    # 2. Denied-before-start call excluded + multi-actor scanned independently + vanilla without receipts DB allowed.
    events = [
        {
            "event_id": "p0",
            "trace_id": "sess-multi",
            "order_key": [0],
            "kind": "message",
            "role": "user",
            "origin": "human",
            "content": "Read /repo/a.py",
            "source_ref": {"actor": "main"},
        },
        {
            "event_id": "c1-call",
            "trace_id": "sess-multi",
            "order_key": [1],
            "kind": "tool_call",
            "call_id": "c1",
            "tool_name_raw": "Read",
            "arguments": {"file_path": "/repo/a.py"},
            "arguments_raw": '{"file_path":"/repo/a.py"}',
            "argument_status": "valid",
            "source_ref": {"actor": "main"},
        },
        {
            "event_id": "c1-res",
            "trace_id": "sess-multi",
            "order_key": [2],
            "kind": "tool_result",
            "call_id": "c1",
            "content": "ok\n",
            "status": "success",
            "result_status": "complete",
            "source_ref": {"actor": "main"},
        },
        {
            "event_id": "c2-denied-call",
            "trace_id": "sess-multi",
            "order_key": [3],
            "kind": "tool_call",
            "call_id": "c2-denied",
            "tool_name_raw": "Read",
            "arguments": {"file_path": "/repo/a.py"},
            "arguments_raw": '{"file_path":"/repo/a.py"}',
            "argument_status": "valid",
            "source_ref": {"actor": "main"},
        },
        {
            "event_id": "h1-call",
            "trace_id": "sess-multi",
            "order_key": [4],
            "kind": "tool_call",
            "call_id": "h1",
            "tool_name_raw": "Read",
            "arguments": {"file_path": "/repo/b.py"},
            "arguments_raw": '{"file_path":"/repo/b.py"}',
            "argument_status": "valid",
            "source_ref": {"actor": "helper"},
        },
    ]
    rpaths_full = _seed_run(
        root,
        batch_id="b-hf06",
        task_id="T010",
        host="codex",
        arm="full",
        repeat_idx=0,
        run_id="r-full-denied",
        events=events,
        physical_requests=[],
        completed=True,
        passed=True,
        denied_attempts=[
            {
                "call_id": "c2-denied",
                "tool_name": "Read",
                "denied_before_start": True,
                "raw_arguments": {"file_path": "/repo/a.py"},
                "model_decision_id": "mdec-1",
            }
        ],
    )
    res_denied = sr.shadow_rescan_run(rpaths_full.run_dir, strict=True)
    assert res_denied["host"] == "codex"
    assert res_denied["excluded_denied_call_count"] == 1
    assert res_denied["total_event_count"] == 4
    assert res_denied["subtype_counts"].get("A.1", 0) == 0

    # Vanilla arm with receipt_capability=not_applicable and no sqlite DB passes strict=True.
    rpaths_vanilla = _seed_run(
        root,
        batch_id="b-hf06",
        task_id="T010",
        host="codex",
        arm="vanilla",
        repeat_idx=0,
        run_id="r-vanilla",
        events=events[:3],
        physical_requests=[],
        completed=True,
        passed=True,
        with_receipt_db=False,
    )
    res_van = sr.shadow_rescan_run(rpaths_vanilla.run_dir, strict=True)
    assert res_van["receipt_capability"] == "not_applicable"
    assert res_van["receipt_store_readonly_ok"] is True

    # Unknown host must raise, never fall back to Claude dialect.
    meta_bad = json.loads(rpaths_vanilla.run_metadata_path.read_text(encoding="utf-8"))
    meta_bad["host"] = "unknown_agent"
    rpaths_vanilla.run_metadata_path.write_text(json.dumps(meta_bad), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported_or_missing_host"):
        sr.shadow_rescan_run(rpaths_vanilla.run_dir, strict=False)

    # Compressed event missing pre_compression_content sets homogeneous_inputs=False and fails strict=True.
    rpaths_comp = _seed_run(
        root,
        batch_id="b-hf06",
        task_id="T011",
        host="claude",
        arm="vanilla",
        repeat_idx=0,
        run_id="r-comp-missing",
        events=[
            {
                "event_id": "p0",
                "trace_id": "sess-comp",
                "order_key": [0],
                "kind": "message",
                "role": "user",
                "origin": "human",
                "content": "[COMPRESSED]",
                "compressed": True,
            }
        ],
        physical_requests=[],
        completed=True,
        passed=True,
        with_receipt_db=False,
    )
    res_comp = sr.shadow_rescan_run(rpaths_comp.run_dir, strict=False)
    assert res_comp["homogeneous_inputs"] is False
    with pytest.raises(RuntimeError, match="missing_pre_compression_content"):
        sr.shadow_rescan_run(rpaths_comp.run_dir, strict=True)


def test_offline_recompute_enforces_formal_schema_nested_usage_vanilla_baseline_and_mount_overhead(
    tmp_path: Path,
) -> None:
    """HF-06: strict batch recompute defaults to vanilla baseline, checks mount overhead, nested usage, digests, and allocations."""
    drill = _load_sibling("offline_recompute_drill.py", "rq4_offline_recompute_drill")
    root = tmp_path / "exp"
    task_id = "T020"
    allocs: list[PairKey] = [(task_id, "codex", "model-a", 0)]
    pricing = PricingTable()

    _seed_run(
        root,
        batch_id="b-hf06-batch",
        task_id=task_id,
        host="codex",
        arm="vanilla",
        repeat_idx=0,
        run_id="r-van",
        events=_repeat_read_native_events("sess-van"),
        physical_requests=[
            _usage_row(
                run_id="r-van",
                request_id="req-v",
                input_tokens=300,
                output_tokens=20,
                cache_read_tokens=40,
                cache_write_tokens=None,
                input_includes_cache=True,
                write_applicable=False,
                nested_usage=True,
                list_attempt_id=True,
            )
        ],
        completed=True,
        passed=True,
    )
    _seed_run(
        root,
        batch_id="b-hf06-batch",
        task_id=task_id,
        host="codex",
        arm="empty_plugin",
        repeat_idx=0,
        run_id="r-emp",
        events=_repeat_read_native_events("sess-emp"),
        physical_requests=[
            _usage_row(
                run_id="r-emp",
                request_id="req-e",
                input_tokens=310,
                output_tokens=20,
                cache_read_tokens=40,
                cache_write_tokens=None,
                input_includes_cache=True,
                write_applicable=False,
                nested_usage=True,
                list_attempt_id=True,
            )
        ],
        completed=True,
        passed=True,
    )
    r_full = _seed_run(
        root,
        batch_id="b-hf06-batch",
        task_id=task_id,
        host="codex",
        arm="full",
        repeat_idx=0,
        run_id="r-full",
        events=_repeat_read_native_events("sess-full"),
        physical_requests=[
            _usage_row(
                run_id="r-full",
                request_id="req-f",
                input_tokens=180,
                output_tokens=20,
                cache_read_tokens=20,
                cache_write_tokens=None,
                input_includes_cache=True,
                write_applicable=False,
                nested_usage=True,
                list_attempt_id=True,
            )
        ],
        denied_attempts=[
            {
                "call_id": "denied-1",
                "tool_name": "Read",
                "denied_before_start": True,
                "raw_arguments": {"file_path": "/repo/a.py"},
                "model_decision_id": "mdec-f-1",
            }
        ],
        audit_rows=[
            {
                "stage": "pre",
                "policy_subtype": "A.1",
                "allow_execution": False,
                "protocol_digest": "a" * 64,
                "policy_digest": "b" * 64,
            }
        ],
        completed=True,
        passed=True,
    )

    report = drill.recompute_batch(
        root,
        "b-hf06-batch",
        allocations=allocs,
        pricing=pricing,
        strict=True,
    )
    assert report["baseline_arm"] == "vanilla"
    assert report["treatment_arm"] == "full"
    assert report["gross_token_savings"] == 120
    assert report["homogeneous_inputs"] is True
    assert report["mount_overhead"]["gross_token_delta"] == 10

    # Strict mode requires non-empty allocations and pricing.
    with pytest.raises(ValueError, match="missing_allocations_in_strict_mode"):
        drill.recompute_batch(root, "b-hf06-batch", pricing=pricing, strict=True)
    with pytest.raises(ValueError, match="missing_pricing_in_strict_mode"):
        drill.recompute_batch(root, "b-hf06-batch", allocations=allocs, strict=True)

    # Audit digest mismatch must fail strict=True.
    _write_jsonl(
        r_full.audit_jsonl_path,
        [{"protocol_digest": "0" * 64, "policy_digest": "b" * 64}],
    )
    with pytest.raises(ValueError, match="audit_digest_mismatch"):
        drill.recompute_run(r_full.run_dir, pricing=pricing, strict=True)

    # Subagent scopes declared in config_digest_by_scope allow their derived protocol_digest.
    from src.engine.agent_adapters.dsh import DSH_NATIVE_CAPABILITIES
    from src.engine.detection.redundancy.online_runtime import protocol_digest

    sub_scope = ("dsh", r_full.run_dir.name, "sub-sess-1", "sub-actor-1", 0)
    sub_proto = protocol_digest(
        sub_scope, capabilities=DSH_NATIVE_CAPABILITIES - {"in_flight_cancel"}
    )
    meta_data = json.loads(r_full.run_metadata_path.read_text(encoding="utf-8"))
    meta_data["config_digest_by_scope"] = {
        "dsh/{}/sub-sess-1/sub-actor-1/0".format(r_full.run_dir.name): "c" * 64
    }
    r_full.run_metadata_path.write_text(json.dumps(meta_data), encoding="utf-8")
    _write_jsonl(
        r_full.audit_jsonl_path,
        [
            {"stage": "pre", "policy_subtype": "A.1", "allow_execution": False, "protocol_digest": "a" * 64, "policy_digest": "b" * 64},
            {"stage": "pre", "policy_subtype": "A.1", "allow_execution": True, "protocol_digest": sub_proto, "policy_digest": "b" * 64},
        ],
    )
    sub_summary, sub_report = drill.recompute_run(r_full.run_dir, pricing=pricing, strict=True)
    assert sub_summary.task_id == task_id
    assert sub_report["run_id"] == meta_data["run_id"]


def test_cli_batch_id_with_allocations_and_pricing_v1_dict_and_external_import(
    tmp_path: Path,
) -> None:
    drill = _load_sibling("offline_recompute_drill.py", "offline_recompute_drill")
    root = tmp_path / "exp_cli"
    task_id = "T0294_invertix-take-home"
    events = _repeat_read_native_events("sess-cli")

    _seed_run(
        root,
        batch_id="b-cli",
        task_id=task_id,
        host="codex",
        arm="vanilla",
        repeat_idx=0,
        run_id="r-cli-v",
        events=events,
        physical_requests=[
            _usage_row(
                run_id="r-cli-v",
                request_id="req-v",
                input_tokens=300,
                output_tokens=20,
                cache_read_tokens=0,
                cache_write_tokens=None,
                input_includes_cache=True,
                write_applicable=False,
                nested_usage=True,
                list_attempt_id=True,
            )
        ],
        completed=True,
        passed=True,
    )
    _seed_run(
        root,
        batch_id="b-cli",
        task_id=task_id,
        host="codex",
        arm="full",
        repeat_idx=0,
        run_id="r-cli-f",
        events=events,
        physical_requests=[
            _usage_row(
                run_id="r-cli-f",
                request_id="req-f",
                input_tokens=180,
                output_tokens=20,
                cache_read_tokens=0,
                cache_write_tokens=None,
                input_includes_cache=True,
                write_applicable=False,
                nested_usage=True,
                list_attempt_id=True,
            )
        ],
        completed=True,
        passed=True,
    )

    pricing_path = tmp_path / "pricing_v1.json"
    pricing_path.write_text(
        json.dumps(
            {
                "schema_version": "rq4-pricing-v1",
                "price_version": "v1",
                "models": {
                    "model-a": {
                        "price_version": "v1",
                        "input_per_1m": 2.0,
                        "cache_read_per_1m": 0.5,
                        "cache_write_per_1m": 0.0,
                        "output_per_1m": 8.0,
                    },
                    "deepseek-chat": {
                        "price_version": "v1",
                        "input_per_1m": 0.28,
                        "cache_read_per_1m": 0.028,
                        "cache_write_per_1m": 0.0,
                        "output_per_1m": 0.42,
                    },
                    "Kndy666/CoACT": {
                        "price_version": "v1",
                        "input_per_1m": 0.05,
                        "cache_read_per_1m": 0.05,
                        "cache_write_per_1m": 0.0,
                        "output_per_1m": 0.15,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    alloc_path = tmp_path / "allocations.json"
    alloc_path.write_text(
        json.dumps([[task_id, "codex", "model-a", 0]]),
        encoding="utf-8",
    )

    rc = drill.main(
        [
            "--root",
            str(root),
            "--batch-id",
            "b-cli",
            "--allocations",
            str(alloc_path),
            "--pricing",
            str(pricing_path),
            "--strict",
            "--allow-test-tmp",
            "--unified-table",
        ]
    )
    assert rc == 0
    assert (root / "offline-recompute" / "b-cli" / "unified_24x14.md").is_file()

    # External baseline strict importer requires physical_requests_jsonl (P0-21),
    # accepts CoACT with non-zero 4B pricing, and rejects $0 4B pricing.
    ext_reqs = tmp_path / "coact_physical_requests.jsonl"
    _write_jsonl(
        ext_reqs,
        [
            {
                "request_id": "req_m1",
                "attempt_id": "req_m1",
                "revision": 0,
                "lifecycle": "pending",
                "status": "pending",
                "usage_role": "main_agent",
                "model_id": "deepseek-chat",
                "billing_available": False,
            },
            {
                "request_id": "req_m1",
                "attempt_id": "req_m1",
                "revision": 1,
                "lifecycle": "terminal",
                "status": "completed",
                "usage_role": "main_agent",
                "model_id": "deepseek-chat",
                "billing_available": True,
                "cache_miss_tokens": 1000,
                "cache_read_tokens": 500,
                "cache_write_tokens": 0,
                "completion_tokens": 200,
            },
            {
                "request_id": "req_x1",
                "attempt_id": "req_x1",
                "revision": 0,
                "lifecycle": "pending",
                "status": "pending",
                "usage_role": "baseline_coact",
                "model_id": "Kndy666/CoACT",
                "billing_available": False,
            },
            {
                "request_id": "req_x1",
                "attempt_id": "req_x1",
                "revision": 1,
                "lifecycle": "terminal",
                "status": "completed",
                "usage_role": "baseline_coact",
                "model_id": "Kndy666/CoACT",
                "billing_available": True,
                "cache_miss_tokens": 2000,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "completion_tokens": 300,
            },
        ],
    )
    ext_json = tmp_path / "coact_run.json"
    ext_json.write_text(
        json.dumps(
            {
                "schema_version": "rq4-external-baseline-v1",
                "baseline_name": "CoACT",
                "framework_name": "mini-swe-agent",
                "arm": "baseline_method",
                "run_id": "ext-coact-1",
                "task_id": task_id,
                "model_revision": "deepseek-chat",
                "compressor_model_id": "Kndy666/CoACT",
                "price_version": "v1",
                "repeat_idx": 0,
                "physical_requests_jsonl": str(ext_reqs),
                "usage_main": {
                    "non_cached_input_tokens": 1000,
                    "cache_write_tokens": 0,
                    "cache_read_tokens": 500,
                    "output_tokens": 200,
                },
                "usage_tool_overhead": {
                    "non_cached_input_tokens": 2000,
                    "cache_write_tokens": 0,
                    "cache_read_tokens": 0,
                    "output_tokens": 300,
                },
                "net_cost_usd": 0.0005,
                "host_llm_turns": 1,
                "tool_llm_turns": 1,
                "wall_time_sec": 15.0,
                "executed_tool_count": 4,
                "tool_attempt_count": 4,
                "loop_count": 0,
                "unnecessary_events_count": 0,
                "completed": True,
                "binary_completed": True,
            }
        ),
        encoding="utf-8",
    )
    loaded_pricing = drill.load_pricing_table(pricing_path)
    summary = drill.import_external_baseline_run(
        ext_json, pricing=loaded_pricing, strict=True
    )
    assert summary.total_overhead_usage.total_tokens == 2300
    assert summary.overhead_cost_usd is not None and summary.overhead_cost_usd > 0

    zero_4b_pricing = PricingTable(
        [
            drill.ModelPrice("deepseek-chat", 0.28, 0.42, 0.028, 0.0, "v1"),
            drill.ModelPrice("Kndy666/CoACT", 0.0, 0.0, 0.0, 0.0, "v1"),
        ]
    )
    with pytest.raises(ValueError, match="coact_zero_price_forbidden"):
        drill.import_external_baseline_run(
            ext_json, pricing=zero_4b_pricing, strict=True
        )

    # P1-4b: load_allocations supports 'harness' alias, and --rescan-mode propagates.
    harness_alloc = tmp_path / "alloc_harness.json"
    harness_alloc.write_text(
        json.dumps([{"task_id": task_id, "harness": "codex", "model_id": "model-a", "repeat_idx": 0}]),
        encoding="utf-8",
    )
    loaded_allocs = drill.load_allocations(harness_alloc)
    assert loaded_allocs == [(task_id, "codex", "model-a", 0)]

    with pytest.raises(ValueError, match="rescan_mode"):
        drill.main(
            [
                "--root",
                str(root),
                "--batch-id",
                "b-cli",
                "--allocations",
                str(alloc_path),
                "--pricing",
                str(pricing_path),
                "--rescan-mode",
                "full",
                "--strict",
                "--allow-test-tmp",
            ]
        )


def test_external_strict_recompute_forbids_fallback_and_checks_pending_and_rescan(
    tmp_path: Path,
) -> None:
    drill = _load_sibling("offline_recompute_drill.py", "rq4_offline_recompute_drill_s2")
    sr = _load_sibling("shadow_rescan.py", "rq4_shadow_rescan_s2")
    pricing = PricingTable(
        [
            drill.ModelPrice("deepseek-chat", 0.28, 0.42, 0.028, 0.0, "v1"),
            drill.ModelPrice("Kndy666/CoACT", 0.05, 0.15, 0.025, 0.0, "v1"),
        ]
    )

    # 1. Missing physical_requests_jsonl MUST fail in strict mode (no silent summary fallback).
    no_req_json = tmp_path / "no_req.json"
    no_req_json.write_text(
        json.dumps(
            {
                "baseline_name": "CoACT",
                "framework_name": "mini-swe-agent",
                "arm": "baseline_method",
                "run_id": "ext-no-req",
                "task_id": "T0294_invertix-take-home",
                "model_revision": "deepseek-chat",
                "usage_main": {"non_cached_input_tokens": 100, "cache_read_tokens": 0, "output_tokens": 10},
                "completed": True,
                "binary_completed": True,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing_external_physical_requests"):
        drill.import_external_baseline_run(no_req_json, pricing=pricing, strict=True)

    # 2. Unclosed pending request (revision=0 only) MUST fail in strict mode.
    pending_reqs = tmp_path / "pending_reqs.jsonl"
    _write_jsonl(
        pending_reqs,
        [
            {
                "request_id": "req_open",
                "attempt_id": "req_open",
                "revision": 0,
                "lifecycle": "pending",
                "status": "pending",
                "usage_role": "main_agent",
                "model_id": "deepseek-chat",
                "billing_available": False,
            }
        ],
    )
    pending_json = tmp_path / "pending_run.json"
    pending_json.write_text(
        json.dumps(
            {
                "baseline_name": "More with Less",
                "framework_name": "TRAE Agent",
                "arm": "baseline_method",
                "run_id": "ext-pending",
                "task_id": "T0294_invertix-take-home",
                "model_revision": "deepseek-chat",
                "physical_requests_jsonl": str(pending_reqs),
                "completed": True,
                "binary_completed": True,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="open_pending_attempts"):
        drill.import_external_baseline_run(pending_json, pricing=pricing, strict=True)

    # 3. shadow_rescan_external_events enforces strict pre_compression and excludes denied calls.
    bad_events = tmp_path / "bad_ext_events.jsonl"
    _write_jsonl(
        bad_events,
        [
            {
                "event_id": "e1",
                "trace_id": "ext-1",
                "order_key": [1],
                "kind": "tool_result",
                "call_id": "c1",
                "compressed": True,
                "content": "[COMPRESSED]",
                "pre_compression": False,
            }
        ],
    )
    with pytest.raises(RuntimeError, match="missing_pre_compression_content"):
        sr.shadow_rescan_external_events(
            bad_events, trace_id="ext-1", task_id="T0294_invertix-take-home", strict=True
        )

    # 4. --unified-table without --batch-id must fail instead of falling into self-drill.
    with pytest.raises(ValueError, match="missing_batch_id_for_unified_table"):
        drill.main(["--strict", "--unified-table"])
