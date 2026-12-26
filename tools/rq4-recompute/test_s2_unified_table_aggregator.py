"""Unit tests for tools/rq4-recompute/unified_table_aggregator.py (P0-19 / P0-30 / S2-1)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from src.engine.modeling.metrics.rq4_accounting import ModelPrice, PricingTable
from src.harness.experiment_storage import run_artifact_paths


def _load_sibling(filename: str, mod_name: str):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _seed_host_run(
    root: Path,
    *,
    batch_id: str,
    task_id: str,
    host: str,
    arm: str,
    run_id: str,
    inp: int,
    passed: bool,
) -> None:
    rpaths = run_artifact_paths(root, batch_id, task_id, host, arm, 0, run_id)
    rpaths.w1_dir.mkdir(parents=True, exist_ok=True)
    rpaths.telemetry_dir.mkdir(parents=True, exist_ok=True)
    rpaths.judge_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(
        rpaths.events_jsonl_path,
        [
            {
                "event_id": "p0",
                "trace_id": run_id,
                "order_key": [0],
                "kind": "message",
                "role": "user",
                "origin": "human",
                "content": "Fix bug",
                "pre_compression": True,
            }
        ],
    )
    _write_jsonl(
        rpaths.physical_requests_path,
        [
            {
                "attempt_id": [run_id, "main", "r1", 1],
                "role": "main_agent",
                "model_id": "deepseek-chat",
                "model_revision": "deepseek-chat",
                "price_version": "v1",
                "status": "ok",
                "lifecycle": "terminal",
                "revision": 1,
                "usage": {
                    "input_tokens": inp,
                    "output_tokens": 50,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": None,
                    "input_includes_cache": True,
                    "read_applicable": True,
                    "write_applicable": False,
                },
            }
        ],
    )
    _write_jsonl(rpaths.denied_attempts_jsonl_path, [])
    _write_jsonl(rpaths.audit_jsonl_path, [])
    rpaths.run_metadata_path.write_text(
        json.dumps(
            {
                "schema_version": "rq4-stage0-v1",
                "run_id": run_id,
                "experiment_batch_id": batch_id,
                "task_id": task_id,
                "task_bundle_version": "rq4-stage0-v1",
                "host": host,
                "build_id": "0.160.0",
                "binary_sha256": "f" * 64,
                "model_revision": "deepseek-chat",
                "arm": arm,
                "repeat_idx": 0,
                "policy_revision": "rq4-v1.1-provisional",
                "protocol_digest": "a" * 64,
                "policy_digest": "b" * 64,
                "receipt_capability": "not_applicable",
                "price_version": "v1",
                "config_digest_by_scope": {f"{host}/{run_id}/{run_id}/main/0": "c" * 64},
                "events_source": "host_native_telemetry",
                "usage_source": "provider_usage",
                "wall_time_sec": 12.0,
            }
        ),
        encoding="utf-8",
    )
    rpaths.verdict_path.write_text(
        json.dumps(
            {
                "billing_available": True,
                "objective_status": "pass" if passed else "fail",
                "rubric_passed": None,
                "similarity_score": None,
                "prohibition_violated": False,
                "prohibition_violation_count": 0,
                "binary_completed": passed,
                "judge_digest": "d" * 64,
                "completed": True,
                "failure_category": "none" if passed else "objective_fail",
            }
        ),
        encoding="utf-8",
    )


def test_external_timeout_forces_failed_and_codemod_paired_host_subset_exported(
    tmp_path: Path,
) -> None:
    agg = _load_sibling("unified_table_aggregator.py", "rq4_unified_table_agg_s2")
    root = tmp_path / "exp"
    batch_id = "b-s2"
    pricing = PricingTable(
        [
            ModelPrice("deepseek-chat", 0.28, 0.42, 0.028, 0.0, "v1"),
            ModelPrice("Kndy666/CoACT", 0.05, 0.15, 0.025, 0.0, "v1"),
        ]
    )

    # Seed host runs on 2 tasks: T0294 (in Dev_CodeMod) and T0001 (outside Dev_CodeMod)
    _seed_host_run(root, batch_id=batch_id, task_id="T0294_invertix", host="codex", arm="vanilla", run_id="c-v-294", inp=1000, passed=True)
    _seed_host_run(root, batch_id=batch_id, task_id="T0294_invertix", host="codex", arm="full", run_id="c-f-294", inp=600, passed=True)
    _seed_host_run(root, batch_id=batch_id, task_id="T0001_noncode", host="codex", arm="vanilla", run_id="c-v-001", inp=2000, passed=False)
    _seed_host_run(root, batch_id=batch_id, task_id="T0001_noncode", host="codex", arm="full", run_id="c-f-001", inp=1800, passed=False)

    # Seed external baseline on T0294 where method timed_out=True even though raw binary_completed=True
    ext_dir = root / "runs" / batch_id / "external_baselines"
    ext_dir.mkdir(parents=True, exist_ok=True)
    for arm, timed_out, raw_bin, inp in (
        ("framework_native", False, True, 1200),
        ("baseline_method", True, True, 900),
    ):
        reqs = ext_dir / f"trae_{arm}_reqs.jsonl"
        _write_jsonl(
            reqs,
            [
                {
                    "request_id": f"r_{arm}",
                    "attempt_id": f"r_{arm}",
                    "revision": 0,
                    "lifecycle": "pending",
                    "status": "pending",
                    "usage_role": "main_agent",
                    "model_id": "deepseek-chat",
                    "billing_available": False,
                },
                {
                    "request_id": f"r_{arm}",
                    "attempt_id": f"r_{arm}",
                    "revision": 1,
                    "lifecycle": "terminal",
                    "status": "completed",
                    "usage_role": "main_agent",
                    "model_id": "deepseek-chat",
                    "billing_available": True,
                    "cache_miss_tokens": inp,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                    "completion_tokens": 50,
                },
            ],
        )
        evs = ext_dir / f"trae_{arm}_events.jsonl"
        _write_jsonl(
            evs,
            [
                {
                    "event_id": "m1",
                    "trace_id": f"trae_{arm}",
                    "order_key": [1],
                    "kind": "message",
                    "role": "assistant",
                    "source_ref": {"actor": "main_agent"},
                    "content": "done",
                }
            ],
        )
        (ext_dir / f"more_with_less_{arm}_T0294_invertix_r0_{arm}.json").write_text(
            json.dumps(
                {
                    "schema_version": "rq4-external-baseline-v1",
                    "baseline_name": "More with Less",
                    "baseline_id": "more_with_less",
                    "framework_name": "TRAE Agent",
                    "arm": arm,
                    "run_id": f"trae_{arm}",
                    "task_id": "T0294_invertix",
                    "model_revision": "deepseek-chat",
                    "price_version": "v1",
                    "repeat_idx": 0,
                    "usage_main": {
                        "non_cached_input_tokens": inp,
                        "cache_write_tokens": 0,
                        "cache_read_tokens": 0,
                        "output_tokens": 50,
                    },
                    "usage_tool_overhead": {
                        "non_cached_input_tokens": 0,
                        "cache_write_tokens": 0,
                        "cache_read_tokens": 0,
                        "output_tokens": 0,
                    },
                    "net_cost_usd": 0.0003,
                    "host_llm_turns": 1,
                    "tool_llm_turns": 0,
                    "wall_time_sec": 30.0,
                    "executed_tool_count": 0,
                    "tool_attempt_count": 0,
                    "loop_count": 0,
                    "completed": True,
                    "timed_out": timed_out,
                    "binary_completed": raw_bin,
                    "events_jsonl": str(evs),
                    "physical_requests_jsonl": str(reqs),
                }
            ),
            encoding="utf-8",
        )

    table = agg.aggregate_unified_24x14_table(
        root,
        batch_id,
        pricing=pricing,
        external_baseline_dir=ext_dir,
        strict=True,
    )
    mwl_row = next(r for r in table["rows"] if r["arm"] == "more_with_less")
    # timed_out=True MUST override raw binary_completed=True -> 0.0% completion rate!
    assert mwl_row["task_completion_rate_pct"] == 0.0
    assert mwl_row["native_completion_rate_pct"] == 100.0

    # Paired host means on the exact same Dev_CodeMod subset (T0294_invertix only) MUST be present.
    codemod = table.get("paired_host_codemod_subset")
    assert codemod is not None
    assert codemod["task_ids"] == ["T0294_invertix"]
    codex_full = next(
        r for r in codemod["rows"] if r["framework_key"] == "codex" and r["arm"] == "full"
    )
    assert codex_full["sample_count"] == 1
    assert codex_full["task_completion_rate_pct"] == 100.0

    md = agg.render_unified_24x14_markdown(table)
    assert "Dev_CodeMod" in md
    assert "Codex 0.160.0" in md
