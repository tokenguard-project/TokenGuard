"""Stage 1 (S1-05): Unified 24x14 table aggregator tests."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from src.engine.modeling.metrics.rq4_accounting import ModelPrice, PricingTable
from src.harness.experiment_storage import (
    ensure_experiment_tree,
    resolve_experiment_root,
    run_artifact_paths,
)
from src.harness.receipt_store import Receipt, ReceiptStore, SessionKey

ROOT = Path(__file__).resolve().parents[3]
AGG_PATH = ROOT / "tools" / "rq4-recompute" / "unified_table_aggregator.py"


def _load_agg():
    spec = importlib.util.spec_from_file_location("rq4_unified_table_aggregator", AGG_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rq4_unified_table_aggregator"] = mod
    spec.loader.exec_module(mod)
    return mod


def _seed_run(
    root: Path,
    batch_id: str,
    task_id: str,
    host: str,
    arm: str,
    repeat_idx: int,
    run_id: str,
    *,
    in_tok: int,
    read_tok: int,
    out_tok: int,
    overhead_in: int = 0,
    overhead_out: int = 0,
    binary_completed: bool = True,
    final_text: str = "Solution ready.",
    timed_out: bool = False,
    variant: str | None = None,
    policy_digest: str = "b" * 64,
    reasoning_tokens: int | None = None,
) -> None:
    version = {
        "claude": "2.1.335.0",
        "codex": "0.160.0",
        "opencode": "2.1.2",
        "dsh": "0.2.3-alpha.3",
    }[host]
    sha = {
        "claude": "4aae08c238a535bc3671ef0d0745a18dafe5f237c008b33bbb48b7b27bfecd49",
        "codex": "fdda5fa3cf3fb3d000b876720742857676293e4315e4b045fae6f8bd7e866d1d",
        "opencode": "bffa56f2d179cb4d02007febd79c0874b696a11b23b36a56357c882abfe7aaaa",
        "dsh": "d35e3bd512c438ff509e4b0d0a39fc63d07076d340ea9d6a2a848c3a7c7e74ce",
    }[host]
    rpaths = run_artifact_paths(
        root, batch_id, task_id, host, arm, repeat_idx, run_id
    )
    rpaths.telemetry_dir.mkdir(parents=True, exist_ok=True)
    rpaths.judge_dir.mkdir(parents=True, exist_ok=True)
    rpaths.w1_dir.mkdir(parents=True, exist_ok=True)
    (rpaths.w1_dir / "final_response.md").write_text(final_text, encoding="utf-8")
    (rpaths.w1_dir / "delta.patch").write_text("", encoding="utf-8")

    events = [
        {
            "event_id": "p0",
            "trace_id": "sess-1",
            "order_key": [1, 0],
            "kind": "message",
            "role": "user",
            "origin": "human",
            "content": "Fix bug",
            "pre_compression": True,
            "pre_compression_content": "Fix bug",
            "source_ref": {"actor": "main", "host": host, "native_line": 1},
        },
        {
            "event_id": "c1",
            "trace_id": "sess-1",
            "order_key": [2, 0],
            "kind": "tool_call",
            "call_id": "c1",
            "tool_name_raw": "read",
            "arguments": {"path": "a.py"},
            "arguments_raw": '{"path":"a.py"}',
            "argument_status": "valid",
            "pre_compression": True,
            "source_ref": {"actor": "main", "host": host, "native_line": 2},
        },
        {
            "event_id": "r1",
            "trace_id": "sess-1",
            "order_key": [3, 0],
            "kind": "tool_result",
            "call_id": "c1",
            "content": "code",
            "pre_compression": True,
            "pre_compression_content": "code",
            "status": "ok",
            "result_status": "ok",
            "source_ref": {"actor": "main", "host": host, "native_line": 3},
        },
    ]
    rpaths.events_jsonl_path.write_text(
        "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8"
    )
    reqs = [
        {
            "attempt_id": [run_id, "main", "m-1", 1],
            "role": "main_agent",
            "model_id": "deepseek-chat",
            "model_revision": "deepseek-chat",
            "price_version": "v1",
            "status": "ok",
            "lifecycle": "terminal",
            "revision": 1,
            "usage": {
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cache_read_tokens": read_tok,
                "cache_write_tokens": None,
                "input_includes_cache": False,
                "read_applicable": True,
                "write_applicable": False,
            },
        }
    ]
    if overhead_in > 0 or overhead_out > 0:
        reqs.append(
            {
                "attempt_id": [run_id, "main", "f6-1", 1],
                "role": "tool_f6",
                "model_id": "deepseek-chat",
                "model_revision": "deepseek-chat",
                "price_version": "v1",
                "status": "ok",
                "lifecycle": "terminal",
                "revision": 1,
                "usage": {
                    "input_tokens": overhead_in,
                    "output_tokens": overhead_out,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": None,
                    "input_includes_cache": False,
                    "read_applicable": True,
                    "write_applicable": False,
                },
            }
        )
    rpaths.physical_requests_path.write_text(
        "\n".join(json.dumps(r) for r in reqs) + "\n", encoding="utf-8"
    )
    rpaths.denied_attempts_jsonl_path.write_text("", encoding="utf-8")
    rpaths.audit_jsonl_path.write_text("", encoding="utf-8")
    receipt_cap = "not_applicable" if arm == "vanilla" else "active"
    meta_obj = {
        "schema_version": "rq4-stage0-v1",
        "run_id": run_id,
        "experiment_batch_id": batch_id,
        "task_id": task_id,
        "task_bundle_version": "rq4-stage0-v1",
        "host": host,
        "build_id": version,
        "binary_sha256": sha,
        "model_revision": "deepseek-chat",
        "arm": arm,
        "repeat_idx": repeat_idx,
        "policy_revision": "rq4-v1.1-provisional",
        "protocol_digest": "a" * 64,
        "policy_digest": policy_digest,
        "receipt_capability": receipt_cap,
        "price_version": "v1",
        "config_digest_by_scope": {
            f"{host}/{run_id}/sess-1/main/0": "c" * 64
        },
        "events_source": "host_native_session_log",
        "usage_source": "host_native_provider_usage",
        "wall_time_sec": 10.5,
        "timed_out": timed_out,
    }
    if variant is not None:
        meta_obj["variant"] = variant
    if reasoning_tokens is not None:
        meta_obj["reasoning_tokens"] = reasoning_tokens
    rpaths.run_metadata_path.write_text(
        json.dumps(meta_obj),
        encoding="utf-8",
    )
    rpaths.verdict_path.write_text(
        json.dumps(
            {
                "billing_available": True,
                "objective_status": "pass" if binary_completed else "fail",
                "rubric_passed": None,
                "similarity_score": None,
                "prohibition_violated": False,
                "prohibition_violation_count": 0,
                "binary_completed": binary_completed,
                "judge_digest": "d" * 64,
                "completed": True,
                "failure_category": "none" if binary_completed else "timeout",
            }
        ),
        encoding="utf-8",
    )
    if receipt_cap == "active":
        store = ReceiptStore(rpaths.telemetry_dir)
        key = SessionKey(
            host=host,
            run_id=run_id,
            session_id="sess-1",
            actor="main",
            generation=0,
            arm=arm,
            revision="rq4-v1.1-provisional",
            version=version,
        )
        store.transact(
            key,
            epoch=0,
            event_id="ev-1",
            digest="dig-1",
            apply=lambda seq: Receipt(seq=seq, body={}, delivery_ids=()),
        )


def test_unified_24x14_table_closure_banned_terms_and_external_baselines(
    tmp_path: Path,
) -> None:
    agg = _load_agg()
    assert len(agg.BANNED_FORMAL_TERMS) == 15
    assert "Trace 占比" in agg.BANNED_FORMAL_TERMS
    assert "提示词约束" in agg.BANNED_FORMAL_TERMS

    root = resolve_experiment_root(tmp_path / "exp", allow_test_tmp=True)
    ensure_experiment_tree(root)
    batch_id = "b-smoke"

    # Freeze judge_spec.json for T0294
    judge_pkg = root / "tasks" / "T0294_invertix-take-home" / "judge_pkg"
    judge_pkg.mkdir(parents=True)
    (judge_pkg / "judge_spec.json").write_text(
        json.dumps({"task_id": "T0294_invertix-take-home", "artifact_modality": "final_response"}),
        encoding="utf-8",
    )

    # Seed DSH vanilla, empty_plugin (must be excluded!), full
    _seed_run(
        root,
        batch_id,
        "T0294_invertix-take-home",
        "dsh",
        "vanilla",
        0,
        "run-dsh-v",
        in_tok=1000,
        read_tok=2000,
        out_tok=400,
        binary_completed=True,
        final_text="Root fix complete.",
    )
    _seed_run(
        root,
        batch_id,
        "T0294_invertix-take-home",
        "dsh",
        "empty_plugin",
        0,
        "run-dsh-empty",
        in_tok=1010,
        read_tok=2000,
        out_tok=400,
        binary_completed=True,
        final_text="Root fix complete.",
    )
    _seed_run(
        root,
        batch_id,
        "T0294_invertix-take-home",
        "dsh",
        "full",
        0,
        "run-dsh-full",
        in_tok=600,
        read_tok=1500,
        out_tok=300,
        overhead_in=80,
        overhead_out=20,
        binary_completed=True,
        final_text="Root fix complete.",
    )

    # Seed external baseline (More with Less native + method)
    ext_dir = root / "runs" / batch_id / "external_baselines"
    ext_dir.mkdir(parents=True)
    nat_art = tmp_path / "ext_nat.txt"
    nat_art.write_text("diff --git a/x b/x\n+fixed\n", encoding="utf-8")
    mwl_art = tmp_path / "ext_mwl.txt"
    mwl_art.write_text("diff --git a/x b/x\n+fixed\n", encoding="utf-8")
    e1_reqs = ext_dir / "e1_reqs.jsonl"
    e1_reqs.write_text(
        "\n".join(
            json.dumps(
                {
                    "request_id": f"e1_r{i}",
                    "model_id": "deepseek-chat",
                    "usage_role": "main_agent",
                    "billing_available": True,
                    "cache_miss_tokens": 200,
                    "cache_read_tokens": 500,
                    "completion_tokens": (400 if i == 0 else 0),
                }
            )
            for i in range(6)
        )
        + "\n",
        encoding="utf-8",
    )
    e2_reqs = ext_dir / "e2_reqs.jsonl"
    e2_reqs.write_text(
        "\n".join(
            [
                *[
                    json.dumps(
                        {
                            "request_id": f"e2_r{i}",
                            "model_id": "deepseek-chat",
                            "usage_role": "main_agent",
                            "billing_available": True,
                            "cache_miss_tokens": 200,
                            "cache_read_tokens": 500,
                            "completion_tokens": (300 if i == 0 else 0),
                        }
                    )
                    for i in range(4)
                ],
                json.dumps(
                    {
                        "request_id": "e2_aux0",
                        "model_id": "deepseek-chat",
                        "usage_role": "baseline_aux",
                        "billing_available": True,
                        "cache_miss_tokens": 100,
                        "cache_read_tokens": 0,
                        "completion_tokens": 50,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (ext_dir / "more_with_less_framework_native_T0294_r0_e1.json").write_text(
        json.dumps(
            {
                "schema_version": "rq4-external-baseline-v1",
                "baseline_name": "More with Less",
                "framework_name": "TRAE Agent",
                "arm": "framework_native",
                "run_id": "e1",
                "task_id": "T0294_invertix-take-home",
                "model_revision": "deepseek-chat",
                "price_version": "v1",
                "repeat_idx": 0,
                "physical_requests_jsonl": str(e1_reqs),
                "usage_main": {
                    "non_cached_input_tokens": 1200,
                    "cache_write_tokens": 0,
                    "cache_read_tokens": 3000,
                    "output_tokens": 400,
                },
                "usage_tool_overhead": {
                    "non_cached_input_tokens": 0,
                    "cache_write_tokens": 0,
                    "cache_read_tokens": 0,
                    "output_tokens": 0,
                },
                "net_cost_usd": 0.0020,
                "host_llm_turns": 6,
                "tool_llm_turns": 0,
                "wall_time_sec": 30.0,
                "executed_tool_count": 8,
                "tool_attempt_count": 8,
                "loop_count": 2,
                "unnecessary_events_count": 3,
                "completed": True,
                "binary_completed": True,
                "artifact_path": str(nat_art),
            }
        ),
        encoding="utf-8",
    )
    (ext_dir / "more_with_less_baseline_method_T0294_r0_e2.json").write_text(
        json.dumps(
            {
                "schema_version": "rq4-external-baseline-v1",
                "baseline_name": "More with Less",
                "framework_name": "TRAE Agent",
                "arm": "baseline_method",
                "run_id": "e2",
                "task_id": "T0294_invertix-take-home",
                "model_revision": "deepseek-chat",
                "price_version": "v1",
                "repeat_idx": 0,
                "physical_requests_jsonl": str(e2_reqs),
                "usage_main": {
                    "non_cached_input_tokens": 800,
                    "cache_write_tokens": 0,
                    "cache_read_tokens": 2000,
                    "output_tokens": 300,
                },
                "usage_tool_overhead": {
                    "non_cached_input_tokens": 100,
                    "cache_write_tokens": 0,
                    "cache_read_tokens": 0,
                    "output_tokens": 50,
                },
                "net_cost_usd": 0.0012,
                "host_llm_turns": 4,
                "tool_llm_turns": 1,
                "wall_time_sec": 21.0,
                "executed_tool_count": 5,
                "tool_attempt_count": 5,
                "loop_count": 0,
                "unnecessary_events_count": 1,
                "completed": True,
                "binary_completed": True,
                "artifact_path": str(mwl_art),
            }
        ),
        encoding="utf-8",
    )

    pricing = PricingTable(
        [
            ModelPrice(
                model_id="deepseek-chat",
                input_per_1m=0.28,
                cache_read_per_1m=0.028,
                cache_write_per_1m=0.0,
                output_per_1m=0.42,
                price_version="v1",
            )
        ]
    )
    table = agg.aggregate_unified_24x14_table(
        root,
        batch_id,
        pricing=pricing,
        external_baseline_dir=ext_dir,
        strict=True,
    )
    rows = table["rows"]
    assert len(rows) == 24
    assert all(r["arm"] != "empty_plugin" for r in rows)

    # Check TRAE Agent | More with Less (row 0)
    mwl_row = rows[0]
    assert mwl_row["framework_display"] == "TRAE Agent"
    assert mwl_row["uncached_input_display"] == 900  # 800 + 100 (M+X)
    assert mwl_row["cache_read_tokens"] == 2000
    assert mwl_row["output_tokens"] == 350  # 300 + 50
    assert mwl_row["net_total_tokens"] == 900 + 2000 + 350
    assert mwl_row["tool_overhead_tokens"] == 150
    assert mwl_row["cost_savings_pct"] == pytest.approx((0.000588 - 0.000455) / 0.000588 * 100.0)
    assert mwl_row["output_similarity_pct"] == pytest.approx(100.0)
    assert mwl_row["native_completion_rate_pct"] == pytest.approx(100.0)

    # Check DSH vanilla (r=1 -> similarity None -> rendered "N/A", pure total & cost)
    dsh_vanilla = next(r for r in rows if r["framework_key"] == "dsh" and r["arm"] == "vanilla")
    assert dsh_vanilla["output_similarity_pct"] is None
    assert dsh_vanilla["cost_delta_pct"] is None
    assert dsh_vanilla["display_cells"][3] == "3400"  # no "(0)"
    assert "(" not in dsh_vanilla["display_cells"][4]  # no "(N/A%)"
    assert dsh_vanilla["display_cells"][11] == "N/A"
    assert dsh_vanilla["display_cells"][10] == "100.00%"

    # Check DSH full (M+X closure, 2-decimal percentages, signed cost delta)
    dsh_full = next(r for r in rows if r["framework_key"] == "dsh" and r["arm"] == "full")
    assert dsh_full["uncached_input_display"] == 680  # 600 + 80
    assert dsh_full["cache_read_tokens"] == 1500
    assert dsh_full["output_tokens"] == 320  # 300 + 20
    assert dsh_full["net_total_tokens"] == 680 + 1500 + 320
    assert dsh_full["tool_overhead_tokens"] == 100
    assert dsh_full["output_similarity_pct"] == pytest.approx(100.0)
    assert dsh_full["display_cells"][10] == "100.00%"
    assert dsh_full["display_cells"][11] == "100.00%"
    assert dsh_full["cost_delta_pct"] == pytest.approx(-dsh_full["cost_savings_pct"])
    assert dsh_full["cost_delta_pct"] < 0  # cheaper than native -> negative net change
    assert dsh_full["display_cells"][4].endswith("%)")
    assert f"({dsh_full['cost_delta_pct']:+.2f}%)" in dsh_full["display_cells"][4]

    # External method row also formats signed net change with 2 decimals
    assert f"({-mwl_row['cost_savings_pct']:+.2f}%)" in mwl_row["display_cells"][4]

    # Unscheduled rows render "N/A" cleanly and no "—" remains anywhere
    claude_vanilla = next(r for r in rows if r["framework_key"] == "claude" and r["arm"] == "vanilla")
    assert claude_vanilla["status"] == "not_scheduled"
    assert claude_vanilla["display_cells"] == ["N/A"] * 12
    assert all("—" not in cell for r in rows for cell in r["display_cells"])

    md = agg.render_unified_24x14_markdown(table)
    for banned in agg.BANNED_FORMAL_TERMS:
        assert banned not in md
    table_lines = [ln for ln in md.splitlines() if ln.startswith("|")]
    # Strictly 1 header + 1 separator + 24 data rows (no extra | --- | inside body!)
    assert len(table_lines) == 26

    csv_path = tmp_path / "unified_24x14.csv"
    agg.write_unified_24x14_csv(table, csv_path)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        csv_rows = list(csv.reader(f))
    assert len(csv_rows) == 25  # 1 header + 24 data rows
    assert len(csv_rows[0]) == 14


def test_external_baseline_dual_empty_sha256_never_claims_100_percent(
    tmp_path: Path,
) -> None:
    """P0-7: Empty string sha256 e3b0c442... on both sides must NOT claim 100.0% similarity."""
    import hashlib

    agg = _load_agg()
    root = tmp_path / "exp_empty_sha"
    batch_id = "b-empty-sha"
    ext_dir = root / "runs" / batch_id / "external_baselines"
    ext_dir.mkdir(parents=True, exist_ok=True)
    empty_sha = hashlib.sha256(b"").hexdigest()
    empty_reqs = ext_dir / "empty_reqs.jsonl"
    empty_reqs.write_text(
        json.dumps(
            {
                "request_id": "emp1",
                "model_id": "deepseek-chat",
                "usage_role": "main_agent",
                "billing_available": True,
                "cache_miss_tokens": 100,
                "cache_read_tokens": 0,
                "completion_tokens": 10,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    (ext_dir / "trae_nat.json").write_text(
        json.dumps(
            {
                "schema_version": "rq4-external-baseline-v1",
                "baseline_name": "More with Less",
                "framework_name": "TRAE Agent",
                "arm": "framework_native",
                "run_id": "nat-empty-1",
                "task_id": "T-empty",
                "model_revision": "deepseek-chat",
                "price_version": "v1",
                "repeat_idx": 0,
                "physical_requests_jsonl": str(empty_reqs),
                "usage_main": {
                    "non_cached_input_tokens": 100,
                    "cache_write_tokens": 0,
                    "cache_read_tokens": 0,
                    "output_tokens": 10,
                },
                "usage_tool_overhead": {
                    "non_cached_input_tokens": 0,
                    "cache_write_tokens": 0,
                    "cache_read_tokens": 0,
                    "output_tokens": 0,
                },
                "net_cost_usd": 0.001,
                "completed": True,
                "binary_completed": False,
                "artifact_text_sha256": empty_sha,
            }
        ),
        encoding="utf-8",
    )
    (ext_dir / "trae_mwl.json").write_text(
        json.dumps(
            {
                "schema_version": "rq4-external-baseline-v1",
                "baseline_name": "More with Less",
                "framework_name": "TRAE Agent",
                "arm": "baseline_method",
                "run_id": "mwl-empty-1",
                "task_id": "T-empty",
                "model_revision": "deepseek-chat",
                "price_version": "v1",
                "repeat_idx": 0,
                "physical_requests_jsonl": str(empty_reqs),
                "usage_main": {
                    "non_cached_input_tokens": 100,
                    "cache_write_tokens": 0,
                    "cache_read_tokens": 0,
                    "output_tokens": 10,
                },
                "usage_tool_overhead": {
                    "non_cached_input_tokens": 0,
                    "cache_write_tokens": 0,
                    "cache_read_tokens": 0,
                    "output_tokens": 0,
                },
                "net_cost_usd": 0.001,
                "completed": True,
                "binary_completed": False,
                "artifact_text_sha256": empty_sha,
            }
        ),
        encoding="utf-8",
    )
    pricing = PricingTable(
        [
            ModelPrice(
                model_id="deepseek-chat",
                input_per_1m=0.28,
                cache_read_per_1m=0.028,
                cache_write_per_1m=0.0,
                output_per_1m=0.42,
                price_version="v1",
            )
        ]
    )
    table = agg.aggregate_unified_24x14_table(
        root,
        batch_id,
        pricing=pricing,
        external_baseline_dir=ext_dir,
        strict=True,
    )
    mwl_row = table["rows"][0]
    assert mwl_row["output_similarity_pct"] is None
    assert mwl_row["display_cells"][11] == "N/A"
    assert "—" not in mwl_row["display_cells"][11]


def test_unified_table_local_mock_tag_dual_counts_sections_and_disclosure(
    tmp_path: Path,
) -> None:
    """7b: [本地模拟] tag, section separation, dual tool/loop fields, and plain-Chinese disclosure without rescan_mode."""
    import csv

    agg = _load_agg()
    root = resolve_experiment_root(tmp_path / "exp_7b", allow_test_tmp=True)
    ensure_experiment_tree(root)
    batch_id = "b-7b"

    judge_pkg = root / "tasks" / "T0226_rbtree-lab" / "judge_pkg"
    judge_pkg.mkdir(parents=True)
    (judge_pkg / "judge_spec.json").write_text(
        json.dumps({"task_id": "T0226_rbtree-lab", "artifact_modality": "final_response"}),
        encoding="utf-8",
    )

    # Seed Claude with a mock/local model and denied attempt so attempt != executed
    _seed_run(
        root,
        batch_id,
        "T0226_rbtree-lab",
        "claude",
        "full",
        0,
        "run-claude-mock",
        in_tok=500,
        read_tok=100,
        out_tok=80,
        overhead_in=40,
        overhead_out=10,
        binary_completed=True,
        final_text="done",
    )
    rpaths = run_artifact_paths(
        root, batch_id, "T0226_rbtree-lab", "claude", "full", 0, "run-claude-mock"
    )
    meta_path = rpaths.run_metadata_path
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["model_revision"] = "claude-local-mock"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    # Also update physical_requests model_id to match claude-local-mock
    preq_path = rpaths.physical_requests_path
    reqs = [json.loads(ln) for ln in preq_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for r in reqs:
        if r.get("role") == "main_agent":
            r["model_id"] = "claude-local-mock"
    preq_path.write_text("\n".join(json.dumps(r) for r in reqs) + "\n", encoding="utf-8")

    pricing = PricingTable(
        [
            ModelPrice(
                model_id="claude-local-mock",
                input_per_1m=0.0,
                cache_read_per_1m=0.0,
                cache_write_per_1m=0.0,
                output_per_1m=0.0,
                price_version="v1",
            ),
            ModelPrice(
                model_id="deepseek-chat",
                input_per_1m=0.28,
                cache_read_per_1m=0.028,
                cache_write_per_1m=0.0,
                output_per_1m=0.42,
                price_version="v1",
            ),
        ]
    )
    table = agg.aggregate_unified_24x14_table(
        root,
        batch_id,
        pricing=pricing,
        strict=False,
    )
    assert "sections" in table
    assert [s["key"] for s in table["sections"]] == ["external_baseline", "host_arm"]

    claude_full = next(
        r for r in table["rows"] if r["framework_key"] == "claude" and r["arm"] == "full"
    )
    assert "[本地模拟]" in claude_full["framework_display"]
    assert "claude-local-mock" in claude_full["frozen_models"]
    assert claude_full["has_local_mock"] is True
    for key in (
        "executed_tool_count",
        "tool_attempt_count",
        "loop_count",
        "loop_count_executed",
        "loop_count_initiated",
    ):
        assert key in claude_full

    md = agg.render_unified_24x14_markdown(table)
    assert "rescan_mode" not in md
    assert "[本地模拟]" in md
    assert "外部开源框架基线" in md
    assert "主实验四宿主消融" in md
    assert "claude-local-mock" in md
    assert "仅结构静态重扫" in md

    csv_path = tmp_path / "unified_7b.csv"
    agg.write_unified_24x14_csv(table, csv_path)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        csv_rows = list(csv.reader(f))
    assert len(csv_rows) == 25
    assert any("[外部基线]" in r[0] for r in csv_rows[1:5])
    assert any("[主实验]" in r[0] for r in csv_rows[5:25])


def test_external_rescan_overrides_stale_create_b1_and_discloses_unequal_host_counts(
    tmp_path: Path,
) -> None:
    """#216: rescan external events_jsonl (normalizing create -> 0) and disclose per-arm n when unequal."""
    agg = _load_agg()
    root = resolve_experiment_root(tmp_path / "exp_216", allow_test_tmp=True)
    ensure_experiment_tree(root)
    batch_id = "b-216"

    judge_pkg = root / "tasks" / "T0294_invertix-take-home" / "judge_pkg"
    judge_pkg.mkdir(parents=True)
    (judge_pkg / "judge_spec.json").write_text(
        json.dumps({"task_id": "T0294_invertix-take-home", "artifact_modality": "final_response"}),
        encoding="utf-8",
    )

    # Seed unequal Codex counts: vanilla n=2 (T0294 + T0001), full n=1 (T0294)
    judge_t1 = root / "tasks" / "T0001_autoapprover" / "judge_pkg"
    judge_t1.mkdir(parents=True)
    (judge_t1 / "judge_spec.json").write_text(
        json.dumps({"task_id": "T0001_autoapprover", "artifact_modality": "final_response"}),
        encoding="utf-8",
    )
    _seed_run(root, batch_id, "T0294_invertix-take-home", "codex", "vanilla", 0, "cx-v0", in_tok=100, read_tok=0, out_tok=20)
    _seed_run(root, batch_id, "T0001_autoapprover", "codex", "vanilla", 0, "cx-v1", in_tok=100, read_tok=0, out_tok=20)
    _seed_run(root, batch_id, "T0294_invertix-take-home", "codex", "full", 0, "cx-f0", in_tok=80, read_tok=0, out_tok=20, overhead_in=10, overhead_out=5)

    # Seed external TRAE baseline with raw str_replace_based_edit_tool(command="create") + stale count=2
    ext_dir = root / "runs" / batch_id / "external_baselines"
    ext_dir.mkdir(parents=True, exist_ok=True)
    ext_events = ext_dir / "trae_events.jsonl"
    ext_events.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                {
                    "event_id": "e1",
                    "trace_id": "ext-trae-1",
                    "order_key": [1],
                    "kind": "tool_call",
                    "call_id": "c_create",
                    "tool_name_raw": "str_replace_based_edit_tool",
                    "arguments": {
                        "command": "create",
                        "path": str(tmp_path / "new_test.py"),
                        "file_text": "print(1)\n",
                        "old_str": "",
                        "new_str": "",
                    },
                    "cwd": str(tmp_path),
                    "pre_compression": True,
                    "pre_compression_content": "create",
                    "source_ref": {"actor": "main"},
                },
                {
                    "event_id": "e2",
                    "trace_id": "ext-trae-1",
                    "order_key": [2],
                    "kind": "tool_result",
                    "call_id": "c_create",
                    "status": "success",
                    "result_status": "complete",
                    "content": "File created",
                    "pre_compression": True,
                    "pre_compression_content": "File created",
                    "source_ref": {"actor": "main"},
                },
            )
        )
        + "\n",
        encoding="utf-8",
    )
    ext_reqs_216 = ext_dir / "trae_216_reqs.jsonl"
    ext_reqs_216.write_text(
        json.dumps(
            {
                "request_id": "r216_1",
                "model_id": "deepseek-chat",
                "usage_role": "main_agent",
                "billing_available": True,
                "cache_miss_tokens": 100,
                "cache_read_tokens": 0,
                "completion_tokens": 10,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (ext_dir / "trae_mwl.json").write_text(
        json.dumps(
            {
                "schema_version": "rq4-external-baseline-v1",
                "baseline_name": "More with Less",
                "framework_name": "TRAE Agent",
                "arm": "baseline_method",
                "run_id": "ext-trae-1",
                "task_id": "T0294_invertix-take-home",
                "model_revision": "deepseek-chat",
                "price_version": "v1",
                "repeat_idx": 0,
                "physical_requests_jsonl": str(ext_reqs_216),
                "usage_main": {"non_cached_input_tokens": 100, "cache_write_tokens": 0, "cache_read_tokens": 0, "output_tokens": 10},
                "usage_tool_overhead": {"non_cached_input_tokens": 0, "cache_write_tokens": 0, "cache_read_tokens": 0, "output_tokens": 0},
                "net_cost_usd": 0.001,
                "unnecessary_events_count": 2,
                "events_jsonl": str(ext_events),
                "completed": True,
                "binary_completed": True,
            }
        ),
        encoding="utf-8",
    )

    pricing = PricingTable(
        [ModelPrice(model_id="deepseek-chat", input_per_1m=0.28, cache_read_per_1m=0.028, cache_write_per_1m=0.0, output_per_1m=0.42, price_version="v1")]
    )
    # 该场景有意安排不等组数：严格模式必须拒绝，非严格模式继续检验原披露。
    with pytest.raises(ValueError, match="pair_key_set_mismatch"):
        agg.aggregate_unified_24x14_table(
            root,
            batch_id,
            pricing=pricing,
            external_baseline_dir=ext_dir,
            strict=True,
        )
    table = agg.aggregate_unified_24x14_table(
        root,
        batch_id,
        pricing=pricing,
        external_baseline_dir=ext_dir,
        strict=False,
    )
    codex_full = next(
        r for r in table["rows"] if r["framework_key"] == "codex" and r["arm"] == "full"
    )
    assert codex_full["cost_savings_pct"] is None
    assert codex_full["task_completion_rate_pct"] is None
    trae_row = table["rows"][0]
    assert trae_row["cost_savings_pct"] is None
    assert trae_row["unnecessary_events_count"] == pytest.approx(0.0)
    assert trae_row["display_cells"][9] == "0"

    md = agg.render_unified_24x14_markdown(table)
    assert "各行样本数：" in md
    assert "原生组=2, 本方法=1" in md
    assert "节省率均按同任务同重复序号配对计算" in md


def test_default_ds_peak_pricing_table_covers_aliases() -> None:
    agg = _load_agg()
    pricing = agg.default_ds_peak_pricing_table()
    for alias in (
        "deepseek-chat",
        "deepseek-flash",
        "deepseek-v4-flash",
        "deepseek-reasoner",
        "deepseek/deepseek-flash",
        "deepseek-official/deepseek-flash",
    ):
        price = pricing.get(alias, "v1")
        assert price is not None
        assert price.input_per_1m == pytest.approx(0.30)
        assert price.cache_read_per_1m == pytest.approx(0.006)
        assert price.cache_write_per_1m == pytest.approx(0.30)
        assert price.output_per_1m == pytest.approx(1.20)


def test_dev_strategy_comparison_separates_full_variants_and_formal_rejects(
    tmp_path: Path,
) -> None:
    import re

    agg = _load_agg()
    root = resolve_experiment_root(tmp_path / "exp_dev", allow_test_tmp=True)
    ensure_experiment_tree(root)
    batch_id = "b-dev-strategy"
    task_id = "T0294_invertix-take-home"
    judge_pkg = root / "tasks" / task_id / "judge_pkg"
    judge_pkg.mkdir(parents=True)
    (judge_pkg / "judge_spec.json").write_text(
        json.dumps({"task_id": task_id, "artifact_modality": "final_response"}),
        encoding="utf-8",
    )

    _seed_run(
        root,
        batch_id,
        task_id,
        "dsh",
        "vanilla",
        0,
        "run-v0",
        in_tok=1000,
        read_tok=2000,
        out_tok=400,
        final_text="Root fix complete.",
        variant="V0",
    )
    _seed_run(
        root,
        batch_id,
        task_id,
        "dsh",
        "full",
        0,
        "run-w1-opt",
        in_tok=600,
        read_tok=1500,
        out_tok=300,
        overhead_in=80,
        overhead_out=20,
        final_text="Root fix complete.",
        variant="W1-OPT",
    )
    _seed_run(
        root,
        batch_id,
        task_id,
        "dsh",
        "full",
        0,
        "run-w1-uesc",
        in_tok=700,
        read_tok=1600,
        out_tok=320,
        overhead_in=70,
        overhead_out=15,
        final_text="Root fix complete.",
        variant="W1-UESC",
    )

    dev = agg.aggregate_dev_strategy_comparison(root, batch_id, strict=True)
    assert dev["view"] == "dev_strategy_comparison"
    assert dev["batch_id"] == batch_id
    assert dev["pricing_profile"] == "ds_peak"
    rows = dev["rows"]
    assert len(rows) == 3
    by_variant = {r["variant"]: r for r in rows}
    assert set(by_variant) == {"V0", "W1-OPT", "W1-UESC"}
    assert by_variant["V0"]["arm"] == "vanilla"
    assert by_variant["W1-OPT"]["arm"] == "full"
    assert by_variant["W1-UESC"]["arm"] == "full"

    # Both full variants pair against the same vanilla run without collision.
    assert by_variant["W1-OPT"]["sample_count"] == 1
    assert by_variant["W1-UESC"]["sample_count"] == 1
    assert by_variant["W1-OPT"]["strategy_key"] != by_variant["W1-UESC"]["strategy_key"]
    assert by_variant["V0"]["pairing_key"] == [
        batch_id,
        "dsh",
        "deepseek-chat",
        "vanilla",
        "V0",
        "b" * 64,
    ]

    for row in rows:
        assert all("—" not in cell for cell in row["display_cells"])
        assert all(
            re.fullmatch(r"[+-]?\d+\.\d{2}%", cell)
            for cell in row["display_cells"]
            if cell.endswith("%")
        )
        assert isinstance(row["diagnostics"], dict)
        assert row["diagnostics"]["variant"] == row["variant"]

    for variant in ("W1-OPT", "W1-UESC"):
        row = by_variant[variant]
        assert row["cost_savings_pct"] is not None
        assert row["cost_savings_pct"] > 0
        assert row["cost_delta_pct"] == pytest.approx(-row["cost_savings_pct"])
        assert row["cost_delta_pct"] < 0
        assert f"({row['cost_delta_pct']:+.2f}%)" in row["display_cells"][4]
        assert row["display_cells"][10] == "100.00%"
        assert row["display_cells"][11] == "100.00%"
        assert row["task_level_similarity_pct"] == pytest.approx(100.0)
        assert row["independent_task_count"] == 1
        assert row["raw_pair_count"] == 1
        assert row["granularity_counts"] == {"char_exact": 1}
        assert row["diagnostics"]["similarity"]["independent_task_count"] == 1
        # No reasoning tokens recorded -> None, never fabricated as 0.
        reasoning = row["diagnostics"]["per_turn"]["mean_reasoning_tokens_per_turn"]
        assert reasoning["native"] is None
        assert reasoning["method"] is None

    assert by_variant["V0"]["output_similarity_pct"] is None
    assert by_variant["V0"]["display_cells"][11] == "N/A"
    assert len(dev["diagnostics"]["strategies"]) == 3
    for key in ("view", "batch_id", "pricing_profile", "rows", "diagnostics"):
        assert key in dev

    with pytest.raises(ValueError, match="duplicate_run_cell_key"):
        agg.aggregate_unified_24x14_table(
            root,
            batch_id,
            external_baseline_dir=None,
            strict=False,
        )


def test_task_level_similarity_uses_independent_tasks_not_shared_pairs() -> None:
    agg = _load_agg()

    def _entries(task_id: str, arm: str, variant: str, artifacts: list[str]) -> list[dict]:
        return [
            {
                "host": "dsh",
                "model_id": "deepseek-chat",
                "arm": arm,
                "variant": variant,
                "policy_version": "p1",
                "task_id": task_id,
                "repeat_idx": idx,
                "artifact_text": text,
            }
            for idx, text in enumerate(artifacts)
        ]

    loaded = [
        *_entries("T1", "vanilla", "vanilla", ["aaaa", "aaaa", "aaaa"]),
        *_entries("T2", "vanilla", "vanilla", ["bbbb", "bbbb", "bbbb"]),
        *_entries(
            "T1", "full", "W1-OPT", ["aaaa", "bbbb", "aaaa"]
        ),
        *_entries("T2", "full", "W1-OPT", ["bbbb", "bbbb", "bbbb"]),
    ]
    summary = agg.summarize_similarity_by_task_and_host(loaded)
    by_key = summary["by_host_strategy"]
    host_key = "dsh|deepseek-chat|full|W1-OPT|p1"
    native_key = "dsh|deepseek-chat|vanilla|vanilla|p1"
    assert host_key in by_key and native_key in by_key

    native = by_key[native_key]
    assert native["independent_task_count"] == 2
    assert native["raw_pair_count"] == 6  # 3 self-pairs per task
    assert native["task_level_similarity_pct"] == pytest.approx(100.0)
    for task in native["tasks"]:
        assert task["raw_pair_count"] == 3
        assert task["task_mean_sim"] == pytest.approx(100.0)

    method = by_key[host_key]
    # Task T1: 6 pairs at 100.0 + 3 pairs at 0.0 -> mean 600/9; T2: 9 pairs at 100.0.
    assert method["tasks"][0]["task_id"] == "T1"
    assert method["tasks"][0]["raw_pair_count"] == 9
    assert method["tasks"][0]["task_mean_sim"] == pytest.approx(600.0 / 9.0)
    assert method["tasks"][1]["task_id"] == "T2"
    assert method["tasks"][1]["raw_pair_count"] == 9
    assert method["tasks"][1]["task_mean_sim"] == pytest.approx(100.0)
    assert method["independent_task_count"] == 2  # NOT 9 or 18 shared-run pairs
    assert method["raw_pair_count"] == 18  # 9 cross-pairs x 2 tasks
    expected = (600.0 / 9.0 + 100.0) / 2.0
    assert method["task_level_similarity_pct"] == pytest.approx(expected)
    assert method["granularity_counts"] == {"char_exact": 18}


def test_internal_diagnostics_four_tiers_billing_selectivity_and_flips() -> None:
    agg = _load_agg()
    Run12 = agg.Run12Metrics

    def _mk_metrics(
        *,
        run_id: str,
        task_id: str,
        arm: str,
        u: int,
        h: int,
        o: int,
        executed: int,
        unnecessary: int,
        binary: bool,
    ) -> object:
        return Run12(
            run_id=run_id,
            task_id=task_id,
            framework="dsh",
            arm=arm,
            repeat_idx=0,
            uncached_input_display=u,
            non_cached_input_tokens=u,
            cache_write_tokens=0,
            cache_read_tokens=h,
            output_tokens=o,
            net_total_tokens=u + h + o,
            tool_overhead_tokens=0,
            net_cost_usd=0.0,
            cost_savings_pct=None,
            interaction_turns=10,
            host_llm_turns=10,
            tool_llm_turns=0,
            wall_time_sec=1.0,
            executed_tool_count=executed,
            tool_attempt_count=executed,
            loop_count=0,
            loop_count_initiated=0,
            unnecessary_events_count=unnecessary,
            completed=True,
            binary_completed=binary,
            output_similarity_pct=None,
            similarity_granularity="na",
        )

    # Native net_total_tokens land in each of the four scale tiers:
    # 160k, 1.0M, 1.8M, 3.2M. Method scales every token column by 0.8.
    task_specs = [
        ("T0", 100_000, 50_000, 10_000, True, True),
        ("T1", 500_000, 300_000, 200_000, True, False),
        ("T2", 1_000_000, 500_000, 300_000, False, True),
        ("T3", 2_000_000, 800_000, 400_000, False, False),
    ]
    loaded_runs: list[dict] = []
    for task_id, u, h, o, native_pass, method_pass in task_specs:
        loaded_runs.append(
            {
                "host": "dsh",
                "model_id": "deepseek-chat",
                "arm": "vanilla",
                "variant": "vanilla",
                "policy_version": "p1",
                "task_id": task_id,
                "repeat_idx": 0,
                "artifact_text": f"native-{task_id}",
                "reasoning_tokens": 1000,
                "metrics": _mk_metrics(
                    run_id=f"n-{task_id}",
                    task_id=task_id,
                    arm="vanilla",
                    u=u,
                    h=h,
                    o=o,
                    executed=12,
                    unnecessary=5,
                    binary=native_pass,
                ),
            }
        )
        loaded_runs.append(
            {
                "host": "dsh",
                "model_id": "deepseek-chat",
                "arm": "full",
                "variant": "W1-OPT",
                "policy_version": "p1",
                "task_id": task_id,
                "repeat_idx": 0,
                "artifact_text": f"method-{task_id}",
                "reasoning_tokens": 400,
                "metrics": _mk_metrics(
                    run_id=f"m-{task_id}",
                    task_id=task_id,
                    arm="full",
                    u=int(u * 0.8),
                    h=int(h * 0.8),
                    o=int(o * 0.8),
                    executed=7,
                    unnecessary=2,
                    binary=method_pass,
                ),
            }
        )

    diag = agg.compute_internal_diagnostics(loaded_runs)
    strategy = next(
        s for s in diag["strategies"] if s["variant"] == "W1-OPT"
    )
    assert strategy["pair_count"] == 4

    staircase = strategy["scale_staircase"]
    assert staircase["all"]["pair_count"] == 4
    assert staircase["all"]["task_count"] == 4
    for tier_key in ("tier0_short", "tier1_routine", "tier2_complex", "tier3_heavy"):
        assert staircase[tier_key]["pair_count"] == 1
        assert staircase[tier_key]["task_count"] == 1
        assert staircase[tier_key]["net_cost_delta_pct"] == pytest.approx(-20.0)
        assert staircase[tier_key]["net_total_tokens_delta_pct"] == pytest.approx(-20.0)
        assert staircase[tier_key]["output_tokens_delta_pct"] == pytest.approx(-20.0)

    # Tier 0 exact ds_peak cached costs: U*0.30 + H*0.006 + O*1.20.
    assert staircase["tier0_short"]["native_ds_peak_cost_usd"] == pytest.approx(0.0423)
    assert staircase["tier0_short"]["method_ds_peak_cost_usd"] == pytest.approx(0.03384)
    assert staircase["all"]["median_pair_cost_delta_pct"] == pytest.approx(-20.0)
    all_flips = staircase["all"]["flip_counts"]
    assert all_flips == {
        "pass_to_pass": 1,
        "pass_to_fail": 1,
        "fail_to_pass": 1,
        "fail_to_fail": 1,
    }

    # Counterfactual uncached vs real ds_peak cached billing.
    billing = strategy["billing"]
    assert billing["real_ds_peak_cached_cost_usd"]["native"] == pytest.approx(2.1819)
    assert billing["real_ds_peak_cached_cost_usd"]["method"] == pytest.approx(1.74552)
    assert billing["real_ds_peak_cached_cost_usd"]["delta_pct"] == pytest.approx(-20.0)
    assert billing["counterfactual_uncached_cost_usd"]["native"] == pytest.approx(2.667)
    assert billing["counterfactual_uncached_cost_usd"]["method"] == pytest.approx(2.1336)
    assert billing["counterfactual_uncached_cost_usd"]["delta_pct"] == pytest.approx(-20.0)
    expected_eff = 2.1819 / 6.16
    assert billing["effective_usd_per_m_tokens"]["native"] == pytest.approx(expected_eff)
    assert billing["effective_usd_per_m_tokens"]["method"] == pytest.approx(expected_eff)
    expected_hit = 1.65 / 5.25 * 100.0
    assert billing["cache_hit_rate_pct"]["native"] == pytest.approx(expected_hit)
    assert billing["cache_hit_rate_pct"]["method"] == pytest.approx(expected_hit)

    # Per-turn output & reasoning compensation.
    per_turn = strategy["per_turn"]
    assert per_turn["mean_output_tokens_per_turn"]["native"] == pytest.approx(22750.0)
    assert per_turn["mean_output_tokens_per_turn"]["method"] == pytest.approx(18200.0)
    assert per_turn["mean_output_tokens_per_turn"]["delta_pct"] == pytest.approx(-20.0)
    assert per_turn["mean_reasoning_tokens_per_turn"]["native"] == pytest.approx(100.0)
    assert per_turn["mean_reasoning_tokens_per_turn"]["method"] == pytest.approx(40.0)
    assert per_turn["mean_reasoning_tokens_per_turn"]["delta_pct"] == pytest.approx(-60.0)

    # Reduction selectivity: event-level counts are never mixed with tool calls.
    selectivity = strategy["selectivity"]
    assert selectivity["unnecessary_events_native"] == 20
    assert selectivity["unnecessary_events_method"] == 8
    assert selectivity["unnecessary_events_delta"] == -12
    assert selectivity["delta_unnecessary_events"] == -12
    assert selectivity["executed_tool_calls_native"] == 48
    assert selectivity["executed_tool_calls_method"] == 28
    assert selectivity["executed_tool_calls_delta"] == -20
    assert selectivity["event_level_proxy"] is True
    assert selectivity["basis"] == "event_level_proxy"
    assert selectivity["non_flagged_tool_calls_est"] is None
    assert "necessary_tool_calls_native" not in selectivity
    assert strategy["unnecessary_events_delta"] == -12
    assert strategy["executed_tool_calls_delta"] == -20
    assert strategy["selectivity_basis"] == "event_level_proxy"
    assert strategy["non_flagged_tool_calls_est"] is None
    assert strategy["u_steps"] == {"native": 20, "method": 8, "delta": -12}

    # Fail<->Pass 4-cell flips and task lists.
    flips = strategy["flips"]
    assert flips["pass_to_pass"] == 1
    assert flips["pass_to_fail"] == 1
    assert flips["fail_to_pass"] == 1
    assert flips["fail_to_fail"] == 1
    assert flips["pass_to_fail_tasks"] == ["T1"]
    assert flips["fail_to_pass_tasks"] == ["T2"]
    assert strategy["pass_to_fail_tasks"] == ["T1"]
    assert strategy["fail_to_pass_tasks"] == ["T2"]


def test_p0_12_stage25_nested_variant_is_extracted_in_dev_view(
    tmp_path: Path,
) -> None:
    agg = _load_agg()
    assert agg._extract_run_policy_version({"stage25": {"policy_digest": "e" * 64}}) == "e" * 64
    root = resolve_experiment_root(tmp_path / "exp_nested_variant", allow_test_tmp=True)
    ensure_experiment_tree(root)
    batch_id = "b-nested-variant"
    task_id = "T0294_invertix-take-home"
    judge_pkg = root / "tasks" / task_id / "judge_pkg"
    judge_pkg.mkdir(parents=True)
    (judge_pkg / "judge_spec.json").write_text(
        json.dumps({"task_id": task_id, "artifact_modality": "final_response"}),
        encoding="utf-8",
    )
    _seed_run(
        root,
        batch_id,
        task_id,
        "dsh",
        "vanilla",
        0,
        "run-v0",
        in_tok=1000,
        read_tok=2000,
        out_tok=400,
        final_text="Root fix complete.",
    )
    _seed_run(
        root,
        batch_id,
        task_id,
        "dsh",
        "full",
        0,
        "run-full",
        in_tok=600,
        read_tok=1500,
        out_tok=300,
        overhead_in=80,
        overhead_out=20,
        final_text="Root fix complete.",
    )
    rpaths = run_artifact_paths(root, batch_id, task_id, "dsh", "full", 0, "run-full")
    meta = json.loads(rpaths.run_metadata_path.read_text(encoding="utf-8"))
    meta.pop("variant", None)
    meta["stage25"] = {"variant": "W1-OPT"}
    rpaths.run_metadata_path.write_text(json.dumps(meta), encoding="utf-8")

    dev = agg.aggregate_dev_strategy_comparison(root, batch_id, strict=True)
    row = next(r for r in dev["rows"] if r["arm"] == "full")
    assert row["variant"] == "W1-OPT"
    assert row["method_display"] == "W1-OPT"


def test_p0_12_formal_table_rejects_single_dev_variant_and_model_mismatch_and_invalid_render(
    tmp_path: Path,
) -> None:
    agg = _load_agg()
    task_id = "T0294_invertix-take-home"

    def _seed_judge(root: Path) -> None:
        judge_pkg = root / "tasks" / task_id / "judge_pkg"
        judge_pkg.mkdir(parents=True)
        (judge_pkg / "judge_spec.json").write_text(
            json.dumps({"task_id": task_id, "artifact_modality": "final_response"}),
            encoding="utf-8",
        )

    # 1) A single dev strategy variant must be rejected in the formal table.
    root_variant = resolve_experiment_root(
        tmp_path / "exp_formal_variant", allow_test_tmp=True
    )
    ensure_experiment_tree(root_variant)
    _seed_judge(root_variant)
    _seed_run(
        root_variant,
        "b-formal-variant",
        task_id,
        "dsh",
        "full",
        0,
        "run-w1-opt",
        in_tok=600,
        read_tok=1500,
        out_tok=300,
        final_text="Root fix complete.",
        variant="W1-OPT",
    )
    with pytest.raises(ValueError, match="dev_strategy_variant_in_formal_table"):
        agg.aggregate_unified_24x14_table(
            root_variant,
            "b-formal-variant",
            strict=True,
        )

    # 2) Model mismatch between paired method and native runs must be rejected.
    root_model = resolve_experiment_root(
        tmp_path / "exp_formal_model", allow_test_tmp=True
    )
    ensure_experiment_tree(root_model)
    _seed_judge(root_model)
    _seed_run(
        root_model,
        "b-formal-model",
        task_id,
        "dsh",
        "vanilla",
        0,
        "run-model-native",
        in_tok=1000,
        read_tok=0,
        out_tok=100,
        final_text="Root fix complete.",
    )
    _seed_run(
        root_model,
        "b-formal-model",
        task_id,
        "dsh",
        "full",
        0,
        "run-model-method",
        in_tok=800,
        read_tok=0,
        out_tok=100,
        final_text="Root fix complete.",
    )
    rpaths = run_artifact_paths(
        root_model, "b-formal-model", task_id, "dsh", "full", 0, "run-model-method"
    )
    meta = json.loads(rpaths.run_metadata_path.read_text(encoding="utf-8"))
    meta["model_revision"] = "deepseek-reasoner"
    rpaths.run_metadata_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="model_id_mismatch_in_formal_pair"):
        agg.aggregate_unified_24x14_table(
            root_model,
            "b-formal-model",
            strict=True,
        )

    # 3) Renderer rejects dev views, non-24-row tables, and wrong row order.
    root_render = resolve_experiment_root(
        tmp_path / "exp_formal_render", allow_test_tmp=True
    )
    ensure_experiment_tree(root_render)
    _seed_judge(root_render)
    _seed_run(
        root_render,
        "b-formal-render",
        task_id,
        "dsh",
        "vanilla",
        0,
        "run-render-native",
        in_tok=1000,
        read_tok=0,
        out_tok=100,
        final_text="Root fix complete.",
    )
    table = agg.aggregate_unified_24x14_table(
        root_render,
        "b-formal-render",
        strict=True,
    )
    assert len(table["rows"]) == 24
    agg.render_unified_24x14_markdown(table)
    with pytest.raises(ValueError, match="invalid_formal_24x14_table_schema"):
        agg.render_unified_24x14_markdown(
            {
                "view": "dev_strategy_comparison",
                "headers": list(agg.TABLE_HEADERS),
                "rows": table["rows"],
            }
        )
    with pytest.raises(ValueError, match="invalid_formal_24x14_table_schema"):
        agg.render_unified_24x14_markdown(
            {
                "headers": list(agg.TABLE_HEADERS),
                "rows": table["rows"][:-1],
            }
        )
    with pytest.raises(ValueError, match="invalid_formal_24x14_table_schema"):
        agg.render_unified_24x14_markdown(
            {
                "headers": list(agg.TABLE_HEADERS),
                "rows": list(reversed(table["rows"])),
            }
        )


def _external_record(
    arm: str,
    task_id: str,
    repeat_idx: int,
    *,
    artifact_text: str,
    baseline_name: str = "More with Less",
    framework_name: str = "TRAE Agent",
    uncached_input: int = 100,
    cache_read: int = 0,
    output: int = 10,
    net_cost_usd: float = 0.001,
) -> dict:
    return {
        "schema_version": "rq4-external-baseline-v1",
        "baseline_name": baseline_name,
        "framework_name": framework_name,
        "arm": arm,
        "run_id": f"ext-{arm}-{task_id}-r{repeat_idx}",
        "task_id": task_id,
        "model_revision": "deepseek-chat",
        "price_version": "v1",
        "repeat_idx": repeat_idx,
        "usage_main": {
            "non_cached_input_tokens": uncached_input,
            "cache_write_tokens": 0,
            "cache_read_tokens": cache_read,
            "output_tokens": output,
        },
        "usage_tool_overhead": {
            "non_cached_input_tokens": 0,
            "cache_write_tokens": 0,
            "cache_read_tokens": 0,
            "output_tokens": 0,
        },
        "net_cost_usd": net_cost_usd,
        "host_llm_turns": 1,
        "tool_llm_turns": 0,
        "wall_time_sec": 10.0,
        "executed_tool_count": 1,
        "tool_attempt_count": 1,
        "loop_count": 0,
        "unnecessary_events_count": 0,
        "completed": True,
        "binary_completed": True,
        "artifact_text": artifact_text,
    }


def test_p0_12_unequal_repeat_tasks_weighted_equally_in_formal_and_external_similarity(
    tmp_path: Path,
) -> None:
    agg = _load_agg()
    root = resolve_experiment_root(tmp_path / "exp_unequal_sim", allow_test_tmp=True)
    ensure_experiment_tree(root)
    batch_id = "b-unequal-sim"
    task_one = "T0300_alpha"
    task_two = "T0301_beta"
    for tid in (task_one, task_two):
        judge_pkg = root / "tasks" / tid / "judge_pkg"
        judge_pkg.mkdir(parents=True)
        (judge_pkg / "judge_spec.json").write_text(
            json.dumps({"task_id": tid, "artifact_modality": "final_response"}),
            encoding="utf-8",
        )
    # Task 1: two repeats at 100% similarity; Task 2: one repeat at 0%.
    for rep in (0, 1):
        _seed_run(
            root,
            batch_id,
            task_one,
            "dsh",
            "vanilla",
            rep,
            f"run-v-{task_one}-{rep}",
            in_tok=100,
            read_tok=0,
            out_tok=10,
            final_text="aaaa",
        )
        _seed_run(
            root,
            batch_id,
            task_one,
            "dsh",
            "full",
            rep,
            f"run-f-{task_one}-{rep}",
            in_tok=80,
            read_tok=0,
            out_tok=10,
            final_text="aaaa",
        )
    _seed_run(
        root,
        batch_id,
        task_two,
        "dsh",
        "vanilla",
        0,
        f"run-v-{task_two}-0",
        in_tok=100,
        read_tok=0,
        out_tok=10,
        final_text="bbbb",
    )
    _seed_run(
        root,
        batch_id,
        task_two,
        "dsh",
        "full",
        0,
        f"run-f-{task_two}-0",
        in_tok=80,
        read_tok=0,
        out_tok=10,
        final_text="aaaa",
    )
    external_records: list[dict] = []
    for rep in (0, 1):
        external_records.append(
            _external_record(
                "framework_native", task_one, rep, artifact_text="aaaa"
            )
        )
        external_records.append(
            _external_record("baseline_method", task_one, rep, artifact_text="aaaa")
        )
    external_records.append(
        _external_record("framework_native", task_two, 0, artifact_text="bbbb")
    )
    external_records.append(
        _external_record("baseline_method", task_two, 0, artifact_text="aaaa")
    )
    table = agg.aggregate_unified_24x14_table(
        root,
        batch_id,
        strict=True,
        precomputed_external_records=external_records,
    )
    full_row = next(
        r for r in table["rows"] if r["framework_key"] == "dsh" and r["arm"] == "full"
    )
    mwl_row = table["rows"][0]
    assert full_row["output_similarity_pct"] == pytest.approx(50.0)
    assert full_row["display_cells"][11] == "50.00%"
    assert mwl_row["output_similarity_pct"] == pytest.approx(50.0)
    assert mwl_row["display_cells"][11] == "50.00%"


def test_p0_12_external_precomputed_cost_is_recomputed_under_ds_peak(
    tmp_path: Path,
) -> None:
    agg = _load_agg()
    root = resolve_experiment_root(tmp_path / "exp_cost_recompute", allow_test_tmp=True)
    ensure_experiment_tree(root)
    records = [
        _external_record(
            "framework_native",
            "T0302_cost",
            0,
            artifact_text="same",
            uncached_input=2_000_000,
            cache_read=0,
            output=0,
            net_cost_usd=99.0,
        ),
        _external_record(
            "baseline_method",
            "T0302_cost",
            0,
            artifact_text="same",
            uncached_input=1_000_000,
            cache_read=0,
            output=0,
            net_cost_usd=99.0,
        ),
    ]
    table = agg.aggregate_unified_24x14_table(
        root,
        "b-cost-recompute",
        strict=True,
        precomputed_external_records=records,
    )
    mwl_row = table["rows"][0]
    assert mwl_row["net_cost_usd"] == pytest.approx(0.30)
    assert mwl_row["display_cells"][4].startswith("$0.3000")
    assert "$99.0000" not in mwl_row["display_cells"][4]
    assert mwl_row["cost_savings_pct"] == pytest.approx(50.0)


def _mk_metrics(
    agg,
    *,
    run_id: str,
    task_id: str,
    arm: str,
    repeat_idx: int = 0,
    u: int | None,
    h: int | None,
    o: int | None,
    net_total_tokens: int | None = None,
    executed: int = 0,
    unnecessary: int = 0,
    binary: bool = True,
):
    Run12 = agg.Run12Metrics
    if net_total_tokens is None and u is not None and h is not None and o is not None:
        net_total_tokens = u + h + o
    return Run12(
        run_id=run_id,
        task_id=task_id,
        framework="dsh",
        arm=arm,
        repeat_idx=repeat_idx,
        uncached_input_display=u,
        non_cached_input_tokens=u,
        cache_write_tokens=0,
        cache_read_tokens=h,
        output_tokens=o,
        net_total_tokens=net_total_tokens,
        tool_overhead_tokens=0,
        net_cost_usd=0.0,
        cost_savings_pct=None,
        interaction_turns=10,
        host_llm_turns=10,
        tool_llm_turns=0,
        wall_time_sec=1.0,
        executed_tool_count=executed,
        tool_attempt_count=executed,
        loop_count=0,
        loop_count_initiated=0,
        unnecessary_events_count=unnecessary,
        completed=True,
        binary_completed=binary,
        output_similarity_pct=None,
        similarity_granularity="na",
    )


def _diag_entry(
    agg,
    *,
    arm: str,
    variant: str,
    task_id: str,
    repeat_idx: int,
    metrics: object,
    meta: dict | None = None,
) -> dict:
    return {
        "host": "dsh",
        "model_id": "deepseek-chat",
        "arm": arm,
        "variant": variant,
        "policy_version": "p1",
        "task_id": task_id,
        "repeat_idx": repeat_idx,
        "artifact_text": f"{arm}-{task_id}-{repeat_idx}",
        "metrics": metrics,
        "meta": meta or {},
    }


def test_p0_12_missing_method_cost_in_tier_never_creates_fake_saving_and_3m_boundary(
    tmp_path: Path,
) -> None:
    agg = _load_agg()
    loaded_runs = [
        _diag_entry(
            agg,
            arm="vanilla",
            variant="vanilla",
            task_id="Tcost1",
            repeat_idx=0,
            metrics=_mk_metrics(
                agg, run_id="n1", task_id="Tcost1", arm="vanilla",
                u=1_000_000, h=0, o=0,
            ),
        ),
        _diag_entry(
            agg,
            arm="full",
            variant="W1-OPT",
            task_id="Tcost1",
            repeat_idx=0,
            metrics=_mk_metrics(
                agg, run_id="m1", task_id="Tcost1", arm="full",
                u=1_000_000, h=0, o=0,
            ),
        ),
        _diag_entry(
            agg,
            arm="vanilla",
            variant="vanilla",
            task_id="Tcost2",
            repeat_idx=0,
            metrics=_mk_metrics(
                agg, run_id="n2", task_id="Tcost2", arm="vanilla",
                u=1_000_000, h=0, o=0,
            ),
        ),
        _diag_entry(
            agg,
            arm="full",
            variant="W1-OPT",
            task_id="Tcost2",
            repeat_idx=0,
            metrics=_mk_metrics(
                agg, run_id="m2", task_id="Tcost2", arm="full",
                u=None, h=0, o=0, net_total_tokens=None,
            ),
        ),
    ]
    diag = agg.compute_internal_diagnostics(loaded_runs)
    strategy = next(s for s in diag["strategies"] if s["variant"] == "W1-OPT")
    all_stats = strategy["scale_staircase"]["all"]
    assert all_stats["net_cost_delta_pct"] == 0.0
    assert all_stats["native_ds_peak_cost_usd"] == pytest.approx(0.30)
    assert all_stats["method_ds_peak_cost_usd"] == pytest.approx(0.30)
    assert all_stats["complete_cost_pair_count"] == 1
    assert all_stats["incomplete_cost_pair_count"] == 1

    cells = agg._format_row_cells(
        is_native=False,
        status="ok",
        uncached=1,
        cache_read=0,
        output=0,
        total_tokens=1,
        overhead_tokens=0,
        cost_usd=0.30,
        savings_pct=0.0,
        turns=1,
        wall_time_sec=1.0,
        tool_calls=0,
        loop_count=0,
        unnecessary_events=0,
        completion_rate_pct=100.0,
        similarity_pct=100.0,
    )
    assert cells[4] == "$0.3000 (0.00%)"
    assert "-0.00%" not in cells[4]

    # P1-05 exact tier boundary: 3,000,000 -> tier2, 3,000,001 -> tier3.
    assert agg._scale_tier_for_tokens(499_999) == "tier0_short"
    assert agg._scale_tier_for_tokens(500_000) == "tier1_routine"
    assert agg._scale_tier_for_tokens(1_500_000) == "tier2_complex"
    assert agg._scale_tier_for_tokens(3_000_000) == "tier2_complex"
    assert agg._scale_tier_for_tokens(3_000_001) == "tier3_heavy"
    boundary_runs = [
        _diag_entry(
            agg,
            arm="vanilla",
            variant="vanilla",
            task_id="T3M",
            repeat_idx=0,
            metrics=_mk_metrics(
                agg, run_id="bn3m", task_id="T3M", arm="vanilla",
                u=3_000_000, h=0, o=0,
            ),
        ),
        _diag_entry(
            agg,
            arm="full",
            variant="W1-OPT",
            task_id="T3M",
            repeat_idx=0,
            metrics=_mk_metrics(
                agg, run_id="bm3m", task_id="T3M", arm="full",
                u=3_000_000, h=0, o=0,
            ),
        ),
        _diag_entry(
            agg,
            arm="vanilla",
            variant="vanilla",
            task_id="T3M1",
            repeat_idx=0,
            metrics=_mk_metrics(
                agg, run_id="bn3m1", task_id="T3M1", arm="vanilla",
                u=3_000_001, h=0, o=0,
            ),
        ),
        _diag_entry(
            agg,
            arm="full",
            variant="W1-OPT",
            task_id="T3M1",
            repeat_idx=0,
            metrics=_mk_metrics(
                agg, run_id="bm3m1", task_id="T3M1", arm="full",
                u=3_000_001, h=0, o=0,
            ),
        ),
    ]
    boundary_diag = agg.compute_internal_diagnostics(boundary_runs)
    boundary_strategy = next(
        s for s in boundary_diag["strategies"] if s["variant"] == "W1-OPT"
    )
    staircase = boundary_strategy["scale_staircase"]
    assert staircase["tier2_complex"]["pair_count"] == 1
    assert staircase["tier3_heavy"]["pair_count"] == 1
    tier2_tasks = {
        p["task_id"]
        for p in boundary_runs
        if p["arm"] == "full" and p["task_id"] == "T3M"
    }
    assert tier2_tasks
    assert boundary_strategy["scale_staircase"]["tier2_complex"]["task_count"] == 1
    assert boundary_strategy["scale_staircase"]["tier3_heavy"]["task_count"] == 1

    # Two repeats of one task straddling 3M must stay in one tier by mean tokens.
    straddle_runs = []
    for rep, tokens in ((0, 2_999_999), (1, 3_000_001)):
        straddle_runs.append(
            _diag_entry(
                agg,
                arm="vanilla",
                variant="vanilla",
                task_id="Tstraddle",
                repeat_idx=rep,
                metrics=_mk_metrics(
                    agg, run_id=f"ns-{rep}", task_id="Tstraddle",
                    arm="vanilla", repeat_idx=rep,
                    u=tokens, h=0, o=0,
                ),
            )
        )
        straddle_runs.append(
            _diag_entry(
                agg,
                arm="full",
                variant="W1-OPT",
                task_id="Tstraddle",
                repeat_idx=rep,
                metrics=_mk_metrics(
                    agg, run_id=f"ms-{rep}", task_id="Tstraddle",
                    arm="full", repeat_idx=rep,
                    u=tokens, h=0, o=0,
                ),
            )
        )
    straddle_diag = agg.compute_internal_diagnostics(straddle_runs)
    straddle_strategy = next(
        s for s in straddle_diag["strategies"] if s["variant"] == "W1-OPT"
    )
    straddle_stair = straddle_strategy["scale_staircase"]
    assert straddle_stair["tier2_complex"]["pair_count"] == 2
    assert straddle_stair["tier3_heavy"]["pair_count"] == 0


def test_p0_12_mwl_external_records_wired_into_internal_diagnostics_counterfactual(
    tmp_path: Path,
) -> None:
    agg = _load_agg()
    records = [
        _external_record(
            "framework_native",
            "T-mwl",
            0,
            artifact_text="same",
            uncached_input=1_000_000,
            cache_read=1_000_000,
            output=1_000_000,
            net_cost_usd=0.0,
        ),
        _external_record(
            "baseline_method",
            "T-mwl",
            0,
            artifact_text="same",
            uncached_input=500_000,
            cache_read=500_000,
            output=500_000,
            net_cost_usd=0.0,
        ),
    ]
    diag = agg.compute_internal_diagnostics([], external_records=records)
    ext = diag["external_baselines"]["more_with_less"]
    assert ext["pair_count"] == 1
    assert ext["real_ds_peak_cached_cost_usd"]["native"] == pytest.approx(1.506)
    assert ext["real_ds_peak_cached_cost_usd"]["method"] == pytest.approx(0.753)
    assert ext["counterfactual_uncached_cost_usd"]["native"] == pytest.approx(1.80)
    assert ext["counterfactual_uncached_cost_usd"]["method"] == pytest.approx(0.90)
    assert ext["effective_usd_per_m_tokens"]["native"] == pytest.approx(1.506 / 3.0)
    assert ext["effective_usd_per_m_tokens"]["method"] == pytest.approx(0.753 / 1.5)

    diag_precomputed = agg.compute_internal_diagnostics(
        [], precomputed_external_records=records
    )
    ext_pre = diag_precomputed["external_baselines"]["more_with_less"]
    assert ext_pre["real_ds_peak_cached_cost_usd"]["native"] == pytest.approx(1.506)

    root = resolve_experiment_root(tmp_path / "exp_mwl_diag", allow_test_tmp=True)
    ensure_experiment_tree(root)
    table = agg.aggregate_unified_24x14_table(
        root,
        "b-mwl-diag",
        strict=True,
        precomputed_external_records=records,
    )
    ext_table = table["diagnostics"]["external_baselines"]["more_with_less"]
    assert ext_table["real_ds_peak_cached_cost_usd"]["native"] == pytest.approx(1.506)
    assert ext_table["counterfactual_uncached_cost_usd"]["method"] == pytest.approx(0.90)


def test_p1_04_meta_infra_invalid_marks_infra_error_in_formal_row(
    tmp_path: Path,
) -> None:
    agg = _load_agg()
    root = resolve_experiment_root(tmp_path / "exp_infra_invalid", allow_test_tmp=True)
    ensure_experiment_tree(root)
    batch_id = "b-infra-invalid"
    task_id = "T0294_invertix-take-home"
    judge_pkg = root / "tasks" / task_id / "judge_pkg"
    judge_pkg.mkdir(parents=True)
    (judge_pkg / "judge_spec.json").write_text(
        json.dumps({"task_id": task_id, "artifact_modality": "final_response"}),
        encoding="utf-8",
    )
    _seed_run(
        root,
        batch_id,
        task_id,
        "dsh",
        "vanilla",
        0,
        "run-infra-v0",
        in_tok=100,
        read_tok=0,
        out_tok=10,
        final_text="Root fix complete.",
    )
    _seed_run(
        root,
        batch_id,
        task_id,
        "dsh",
        "full",
        0,
        "run-infra-f0",
        in_tok=80,
        read_tok=0,
        out_tok=10,
        final_text="Root fix complete.",
    )
    rpaths = run_artifact_paths(
        root, batch_id, task_id, "dsh", "full", 0, "run-infra-f0"
    )
    meta = json.loads(rpaths.run_metadata_path.read_text(encoding="utf-8"))
    meta.pop("infra_error", None)
    meta["infra_invalid"] = True
    rpaths.run_metadata_path.write_text(json.dumps(meta), encoding="utf-8")

    table = agg.aggregate_unified_24x14_table(root, batch_id, strict=True)
    full_row = next(
        r for r in table["rows"] if r["framework_key"] == "dsh" and r["arm"] == "full"
    )
    assert full_row["infra_error_count"] == 1
    assert full_row["task_completion_rate_pct"] is None
    assert full_row["display_cells"][10] == "N/A"


def test_p0_12_stage25_variant_not_shadowed_by_top_level_full_and_conflict_raises(
    tmp_path: Path,
) -> None:
    agg = _load_agg()
    assert (
        agg._extract_run_variant(
            {"variant": "full", "stage25": {"variant": "W1-OPT"}}, "full"
        )
        == "W1-OPT"
    )
    with pytest.raises(ValueError, match="conflicting_strategy_variant"):
        agg._extract_run_variant(
            {"variant": "W1-UREM", "stage25": {"variant": "W1-OPT"}}, "full"
        )

    # Formal table rejects a run that carries both top-level full and a
    # nested stage25 dev strategy variant.
    root = resolve_experiment_root(tmp_path / "exp_stage25_shadow", allow_test_tmp=True)
    ensure_experiment_tree(root)
    batch_id = "b-stage25-shadow"
    task_id = "T0294_invertix-take-home"
    judge_pkg = root / "tasks" / task_id / "judge_pkg"
    judge_pkg.mkdir(parents=True)
    (judge_pkg / "judge_spec.json").write_text(
        json.dumps({"task_id": task_id, "artifact_modality": "final_response"}),
        encoding="utf-8",
    )
    _seed_run(
        root,
        batch_id,
        task_id,
        "dsh",
        "vanilla",
        0,
        "run-v",
        in_tok=100,
        read_tok=0,
        out_tok=10,
        final_text="Root fix complete.",
    )
    _seed_run(
        root,
        batch_id,
        task_id,
        "dsh",
        "full",
        0,
        "run-f",
        in_tok=80,
        read_tok=0,
        out_tok=10,
        final_text="Root fix complete.",
    )
    rpaths = run_artifact_paths(root, batch_id, task_id, "dsh", "full", 0, "run-f")
    meta = json.loads(rpaths.run_metadata_path.read_text(encoding="utf-8"))
    meta["variant"] = "full"
    meta["stage25"] = {"variant": "W1-OPT"}
    rpaths.run_metadata_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="dev_strategy_variant_in_formal_table"):
        agg.aggregate_unified_24x14_table(root, batch_id, strict=True)


def test_p0_12_formal_isolation_has_no_dev_bypass_and_validates_schema_variant_and_external_model(
    tmp_path: Path,
) -> None:
    agg = _load_agg()
    root = resolve_experiment_root(
        tmp_path / "exp_formal_isolation", allow_test_tmp=True
    )
    ensure_experiment_tree(root)
    batch_id = "b-formal-isolation"
    task_id = "T0294_invertix-take-home"
    judge_pkg = root / "tasks" / task_id / "judge_pkg"
    judge_pkg.mkdir(parents=True)
    (judge_pkg / "judge_spec.json").write_text(
        json.dumps({"task_id": task_id, "artifact_modality": "final_response"}),
        encoding="utf-8",
    )
    _seed_run(
        root,
        batch_id,
        task_id,
        "dsh",
        "vanilla",
        0,
        "run-v",
        in_tok=100,
        read_tok=0,
        out_tok=10,
        final_text="Root fix complete.",
    )
    _seed_run(
        root,
        batch_id,
        task_id,
        "dsh",
        "full",
        0,
        "run-f",
        in_tok=80,
        read_tok=0,
        out_tok=10,
        final_text="Root fix complete.",
    )
    with pytest.raises(TypeError):
        agg.aggregate_unified_24x14_table(
            root,
            batch_id,
            strict=True,
            allow_dev_variants_in_formal=True,
        )

    table = agg.aggregate_unified_24x14_table(root, batch_id, strict=True)

    bad_schema = dict(table)
    bad_schema["schema_version"] = "wrong-v99"
    with pytest.raises(ValueError, match="invalid_formal_24x14_table_schema"):
        agg.render_unified_24x14_markdown(bad_schema)

    bad_rows = [dict(r) for r in table["rows"]]
    bad_rows[4]["variant"] = "W1-OPT"
    bad_variant = dict(table)
    bad_variant["rows"] = bad_rows
    with pytest.raises(ValueError, match="invalid_formal_24x14_table_schema"):
        agg.render_unified_24x14_markdown(bad_variant)

    ext_records = [
        _external_record("framework_native", "T0303_model", 0, artifact_text="same"),
        _external_record("baseline_method", "T0303_model", 0, artifact_text="same"),
    ]
    ext_records[0]["model_revision"] = "deepseek-chat"
    ext_records[1]["model_revision"] = "deepseek-reasoner"
    with pytest.raises(ValueError, match="external_model_id_mismatch"):
        agg._build_external_row(
            "TRAE Agent",
            "More with Less",
            "trae_agent",
            "more_with_less",
            ext_records,
            tool_call_display_mode="executed",
            strict=True,
        )
    with pytest.raises(ValueError, match="external_model_id_mismatch"):
        agg.aggregate_unified_24x14_table(
            root,
            "b-formal-external-model",
            strict=True,
            precomputed_external_records=ext_records,
        )


def test_p0_12_ds_peak_reprices_unknown_model_and_rejects_missing_main_or_tokenless_stale_cost() -> None:
    agg = _load_agg()
    pricing = agg.default_ds_peak_pricing_table()

    unknown_rec = _external_record(
        "baseline_method",
        "T0304_unknown",
        0,
        artifact_text="same",
        uncached_input=1_000_000,
        cache_read=0,
        output=0,
        net_cost_usd=99.0,
    )
    unknown_rec["model_revision"] = "custom-unknown-model"
    parsed_unknown = agg._parse_external_records(
        None,
        pricing=pricing,
        strict=True,
        precomputed_records=[unknown_rec],
    )
    assert parsed_unknown[0]["_recomputed_cost_usd"] == pytest.approx(0.30)
    assert parsed_unknown[0]["net_cost_usd"] == pytest.approx(0.30)
    assert parsed_unknown[0]["net_cost_usd"] != 99.0

    tokenless_rec = _external_record(
        "baseline_method",
        "T0304_tokenless",
        0,
        artifact_text="same",
        net_cost_usd=99.0,
    )
    tokenless_rec.pop("usage_main", None)
    tokenless_rec.pop("usage_tool_overhead", None)
    parsed_tokenless = agg._parse_external_records(
        None,
        pricing=pricing,
        strict=True,
        precomputed_records=[tokenless_rec],
    )
    assert parsed_tokenless[0]["_recomputed_cost_usd"] is None
    assert parsed_tokenless[0]["net_cost_usd"] is None

    missing_main_rec = _external_record(
        "baseline_method",
        "T0304_missing_main",
        0,
        artifact_text="same",
        net_cost_usd=99.0,
    )
    missing_main_rec["usage_main"] = None
    missing_main_rec["usage_tool_overhead"] = {
        "non_cached_input_tokens": 0,
        "cache_write_tokens": 0,
        "cache_read_tokens": 0,
        "output_tokens": 0,
    }
    assert (
        agg._recompute_precomputed_external_cost(missing_main_rec, pricing=pricing)
        is None
    )
    parsed_missing_main = agg._parse_external_records(
        None,
        pricing=pricing,
        strict=True,
        precomputed_records=[missing_main_rec],
    )
    assert parsed_missing_main[0]["_recomputed_cost_usd"] is None
    assert parsed_missing_main[0]["net_cost_usd"] is None


def test_p1_05_global_task_scale_tier_consistent_across_strategies_with_asymmetric_repeats() -> None:
    agg = _load_agg()
    loaded_runs = [
        _diag_entry(
            agg,
            arm="vanilla",
            variant="vanilla",
            task_id="Tasym",
            repeat_idx=0,
            metrics=_mk_metrics(
                agg,
                run_id="n0",
                task_id="Tasym",
                arm="vanilla",
                repeat_idx=0,
                u=400_000,
                h=0,
                o=0,
            ),
        ),
        _diag_entry(
            agg,
            arm="vanilla",
            variant="vanilla",
            task_id="Tasym",
            repeat_idx=1,
            metrics=_mk_metrics(
                agg,
                run_id="n1",
                task_id="Tasym",
                arm="vanilla",
                repeat_idx=1,
                u=4_000_000,
                h=0,
                o=0,
            ),
        ),
        _diag_entry(
            agg,
            arm="full",
            variant="StrategyA",
            task_id="Tasym",
            repeat_idx=0,
            metrics=_mk_metrics(
                agg,
                run_id="a0",
                task_id="Tasym",
                arm="full",
                repeat_idx=0,
                u=320_000,
                h=0,
                o=0,
            ),
        ),
        _diag_entry(
            agg,
            arm="full",
            variant="StrategyB",
            task_id="Tasym",
            repeat_idx=1,
            metrics=_mk_metrics(
                agg,
                run_id="b1",
                task_id="Tasym",
                arm="full",
                repeat_idx=1,
                u=3_200_000,
                h=0,
                o=0,
            ),
        ),
    ]
    diag = agg.compute_internal_diagnostics(loaded_runs)
    strat_a = next(s for s in diag["strategies"] if s["variant"] == "StrategyA")
    strat_b = next(s for s in diag["strategies"] if s["variant"] == "StrategyB")
    for strat in (strat_a, strat_b):
        assert strat["pair_count"] == 1
        staircase = strat["scale_staircase"]
        assert staircase["tier2_complex"]["pair_count"] == 1
        assert staircase["tier0_short"]["pair_count"] == 0
        assert staircase["tier3_heavy"]["pair_count"] == 0


def test_p1_06_format_signed_pct_never_renders_negative_zero() -> None:
    agg = _load_agg()
    assert agg._format_signed_pct(-0.001) == "0.00%"
    assert agg._format_signed_pct(-0.0049) == "0.00%"
    assert agg._format_signed_pct(0.001) == "0.00%"
    assert agg._format_signed_pct(-0.0051) == "-0.01%"
    assert agg._format_signed_pct(0.01) == "+0.01%"


def test_p0_12_1_same_level_generic_variant_cannot_shadow_strategy_variant_and_conflicts_raise() -> None:
    agg = _load_agg()
    assert (
        agg._extract_run_variant(
            {"variant": "full", "strategy_variant": "W1-OPT"}, "full"
        )
        == "W1-OPT"
    )
    assert (
        agg._extract_run_variant(
            {
                "variant": "full",
                "strategy_variant": "W1-OPT",
                "config_name": "W1-OPT",
            },
            "full",
        )
        == "W1-OPT"
    )
    assert (
        agg._extract_run_variant({"policy": {"variant": "W1-OPT"}}, "full")
        == "W1-OPT"
    )
    assert (
        agg._extract_run_variant(
            {"config": {"strategy_variant": "W1-OPT"}}, "full"
        )
        == "W1-OPT"
    )
    assert (
        agg._extract_run_variant(
            {"variant": "w1-opt", "strategy_variant": "W1-OPT"}, "full"
        )
        == "w1-opt"
    )
    with pytest.raises(ValueError, match="conflicting_strategy_variant"):
        agg._extract_run_variant(
            {"variant": "W1-OPT", "strategy_variant": "W1-UESC"}, "full"
        )
    with pytest.raises(ValueError, match="conflicting_strategy_variant"):
        agg._extract_run_variant(
            {
                "strategy_variant": "W1-OPT",
                "stage25": {"config_name": "W1-UESC"},
            },
            "full",
        )


def test_p0_12_2_formal_schema_rejects_nested_dev_variant_and_strict_external_requires_both_model_ids(
    tmp_path: Path,
) -> None:
    agg = _load_agg()
    root = resolve_experiment_root(
        tmp_path / "exp_p0_12_2", allow_test_tmp=True
    )
    ensure_experiment_tree(root)
    batch_id = "b-p0-12-2"
    task_id = "T0294_invertix-take-home"
    judge_pkg = root / "tasks" / task_id / "judge_pkg"
    judge_pkg.mkdir(parents=True)
    (judge_pkg / "judge_spec.json").write_text(
        json.dumps({"task_id": task_id, "artifact_modality": "final_response"}),
        encoding="utf-8",
    )
    _seed_run(
        root,
        batch_id,
        task_id,
        "dsh",
        "vanilla",
        0,
        "run-v",
        in_tok=100,
        read_tok=0,
        out_tok=10,
        final_text="Root fix complete.",
    )
    _seed_run(
        root,
        batch_id,
        task_id,
        "dsh",
        "full",
        0,
        "run-f",
        in_tok=80,
        read_tok=0,
        out_tok=10,
        final_text="Root fix complete.",
    )
    table = agg.aggregate_unified_24x14_table(root, batch_id, strict=True)
    agg.render_unified_24x14_markdown(table)
    nested_cases = [
        {"policy": {"variant": "W1-OPT"}},
        {"stage25": {"config_name": "W1-OPT"}},
        {"meta": {"policy": {"strategy_variant": "W1-OPT"}}},
        {"config": {"config_name": "W1-OPT"}},
    ]
    for nested in nested_cases:
        bad_rows = [dict(r) for r in table["rows"]]
        bad_rows[4].update(nested)
        bad_table = dict(table)
        bad_table["rows"] = bad_rows
        with pytest.raises(
            ValueError, match="invalid_formal_24x14_table_schema"
        ):
            agg.render_unified_24x14_markdown(bad_table)

    native = _external_record(
        "framework_native", "T0306_model", 0, artifact_text="same"
    )
    method = _external_record(
        "baseline_method", "T0306_model", 0, artifact_text="same"
    )
    method_missing = dict(method)
    method_missing.pop("model_revision", None)
    with pytest.raises(ValueError, match="external_model_id_missing"):
        agg._build_external_row(
            "TRAE Agent",
            "More with Less",
            "trae_agent",
            "more_with_less",
            [native, method_missing],
            tool_call_display_mode="executed",
            strict=True,
        )
    native_missing = dict(native)
    native_missing.pop("model_revision", None)
    with pytest.raises(ValueError, match="external_model_id_missing"):
        agg._build_external_row(
            "TRAE Agent",
            "More with Less",
            "trae_agent",
            "more_with_less",
            [native_missing, method],
            tool_call_display_mode="executed",
            strict=True,
        )
    with pytest.raises(ValueError, match="external_model_id_missing"):
        agg.aggregate_unified_24x14_table(
            root,
            "b-p0-12-2-external",
            strict=True,
            precomputed_external_records=[native_missing, method],
        )


def test_p0_12_4_usage_known_false_zero_placeholder_and_negative_tokens_yield_na_not_fake_savings(
    tmp_path: Path,
) -> None:
    agg = _load_agg()
    pricing = PricingTable(
        [
            ModelPrice(
                model_id="deepseek-chat",
                input_per_1m=0.30,
                cache_read_per_1m=0.006,
                cache_write_per_1m=0.30,
                output_per_1m=1.20,
                price_version="v1",
            )
        ]
    )
    zero_bucket = {
        "non_cached_input_tokens": 0,
        "cache_write_tokens": 0,
        "cache_read_tokens": 0,
        "output_tokens": 0,
    }
    unknown_main = {**zero_bucket, "usage_known": False}
    assert (
        agg._price_usage_snapshot_usd(
            unknown_main,
            model_id="deepseek-chat",
            price_version="v1",
            pricing=pricing,
        )
        is None
    )
    assert agg._ext_bucket_tokens_lenient(unknown_main) is None
    assert agg._ext_bucket_tokens(unknown_main) is None
    for bad_known in (False, "false", 0):
        bucket = {**zero_bucket, "usage_known": bad_known}
        assert agg._ext_bucket_tokens_lenient(bucket) is None

    native = _external_record(
        "framework_native",
        "T0307_usage",
        0,
        artifact_text="same",
        uncached_input=2_000_000,
        cache_read=0,
        output=0,
        net_cost_usd=0.60,
    )
    unknown_rec = _external_record(
        "baseline_method",
        "T0307_usage",
        0,
        artifact_text="same",
        net_cost_usd=0.0,
    )
    unknown_rec["usage_main"] = unknown_main
    assert (
        agg._recompute_precomputed_external_cost(unknown_rec, pricing=pricing)
        is None
    )
    row_unknown = agg._build_external_row(
        "TRAE Agent",
        "More with Less",
        "trae_agent",
        "more_with_less",
        [native, unknown_rec],
        tool_call_display_mode="executed",
        strict=True,
    )
    assert row_unknown["net_cost_usd"] is None
    assert row_unknown["cost_savings_pct"] is None
    assert row_unknown["display_cells"][4] == "N/A"
    assert "-100.00%" not in " ".join(row_unknown["display_cells"])

    record_level_unknown = _external_record(
        "baseline_method",
        "T0307_usage",
        0,
        artifact_text="same",
        net_cost_usd=0.0,
    )
    record_level_unknown["usage_known"] = False
    assert (
        agg._recompute_precomputed_external_cost(
            record_level_unknown, pricing=pricing
        )
        is None
    )

    neg_bucket = {
        "non_cached_input_tokens": -1000,
        "cache_write_tokens": 0,
        "cache_read_tokens": 0,
        "output_tokens": 0,
    }
    for bad_tokens in (
        (True, 0, 0, 0),
        (-1000, 0, 0, 0),
        (12.5, 0, 0, 0),
        (float("nan"), 0, 0, 0),
        (float("inf"), 0, 0, 0),
        ("100", 0, 0, 0),
    ):
        assert (
            agg._ext_bucket_tokens_lenient(
                {
                    "non_cached_input_tokens": bad_tokens[0],
                    "cache_write_tokens": bad_tokens[1],
                    "cache_read_tokens": bad_tokens[2],
                    "output_tokens": bad_tokens[3],
                }
            )
            is None
        )
        assert (
            agg._price_token_columns_usd(
                bad_tokens,
                model_id="deepseek-chat",
                price_version="v1",
                pricing=pricing,
            )
            is None
        )
    assert (
        agg._flat_external_token_columns(
            {"uncached_input": -1, "output": 10}
        )
        is None
    )
    neg_rec = _external_record(
        "baseline_method",
        "T0307_usage",
        0,
        artifact_text="same",
        net_cost_usd=0.0,
    )
    neg_rec["usage_main"] = neg_bucket
    assert (
        agg._recompute_precomputed_external_cost(neg_rec, pricing=pricing)
        is None
    )

    root = resolve_experiment_root(
        tmp_path / "exp_p0_12_4", allow_test_tmp=True
    )
    ensure_experiment_tree(root)
    table = agg.aggregate_unified_24x14_table(
        root,
        "b-p0-12-4-external",
        pricing=pricing,
        strict=True,
        precomputed_external_records=[native, neg_rec],
    )
    neg_row = table["rows"][0]
    assert neg_row["net_cost_usd"] is None
    assert neg_row["cost_savings_pct"] is None
    assert neg_row["display_cells"][4] == "N/A"
    assert "-200.00%" not in " ".join(neg_row["display_cells"])

    # Host-run pricing must also yield N/A instead of a $0.0000 placeholder.
    host_root = resolve_experiment_root(
        tmp_path / "exp_p0_12_4_host", allow_test_tmp=True
    )
    ensure_experiment_tree(host_root)
    host_batch = "b-p0-12-4-host"
    host_task = "T0294_invertix-take-home"
    judge_pkg = host_root / "tasks" / host_task / "judge_pkg"
    judge_pkg.mkdir(parents=True)
    (judge_pkg / "judge_spec.json").write_text(
        json.dumps(
            {"task_id": host_task, "artifact_modality": "final_response"}
        ),
        encoding="utf-8",
    )
    _seed_run(
        host_root,
        host_batch,
        host_task,
        "dsh",
        "vanilla",
        0,
        "run-hv",
        in_tok=100,
        read_tok=0,
        out_tok=10,
        final_text="Root fix complete.",
    )
    _seed_run(
        host_root,
        host_batch,
        host_task,
        "dsh",
        "full",
        0,
        "run-hf",
        in_tok=80,
        read_tok=0,
        out_tok=10,
        final_text="Root fix complete.",
    )
    full_rpaths = run_artifact_paths(
        host_root, host_batch, host_task, "dsh", "full", 0, "run-hf"
    )
    host_report = {
        "run_dir": str(full_rpaths.run_dir),
        "task_id": host_task,
        "harness": "dsh",
        "model_id": "deepseek-chat",
        "repeat_idx": 0,
        "completed": True,
        "passed": True,
        "main_usage": {**zero_bucket, "usage_known": False},
        "total_overhead_usage": {**zero_bucket, "usage_known": True},
        "net_total_cost_usd": 0.0,
        "main_cost_usd": 0.0,
        "shadow_rescan": {},
    }
    host_table = agg.aggregate_unified_24x14_table(
        host_root,
        host_batch,
        pricing=pricing,
        strict=True,
        precomputed_run_reports=[host_report],
    )
    host_full = next(
        r
        for r in host_table["rows"]
        if r["framework_key"] == "dsh" and r["arm"] == "full"
    )
    assert host_full["net_cost_usd"] is None
    assert host_full["cost_savings_pct"] is None
    assert host_full["display_cells"][4] == "N/A"
    assert "-100.00%" not in " ".join(host_full["display_cells"])
