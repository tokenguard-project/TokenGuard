"""C10 第一小项：配对键强校验与明确告警的行为回归测试。

覆盖：
- 重复 (host, task_id, repeat_idx) 原生键必须被拒绝；
- 严格模式下宿主臂/外部基线的 (task_id, repeat_idx) 集合必须双向完全一致，
  任一方向孤儿抛 ValueError 并带明细；
- 非严格模式保留缺配告警，缺账不得按 0/忽略，整组净费节省与完成率置 None。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from src.engine.modeling.metrics.rq4_accounting import ModelPrice, PricingTable
from src.harness.experiment_storage import ensure_experiment_tree, resolve_experiment_root

HELPERS_PATH = Path(__file__).with_name("test_unified_table_aggregator.py")


def _load_helpers():
    spec = importlib.util.spec_from_file_location("_rq4_agg_test_helpers", HELPERS_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_rq4_agg_test_helpers"] = mod
    spec.loader.exec_module(mod)
    return mod


def _pricing() -> PricingTable:
    return PricingTable(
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


def _write_judge(root: Path, task_id: str) -> None:
    judge_pkg = root / "tasks" / task_id / "judge_pkg"
    judge_pkg.mkdir(parents=True, exist_ok=True)
    (judge_pkg / "judge_spec.json").write_text(
        json.dumps({"task_id": task_id, "artifact_modality": "final_response"}),
        encoding="utf-8",
    )


def _write_ext_reqs(ext_dir: Path) -> Path:
    reqs = ext_dir / "ext_reqs.jsonl"
    reqs.write_text(
        json.dumps(
            {
                "request_id": "ext_1",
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
    return reqs


def _write_ext_record(
    ext_dir: Path,
    filename: str,
    *,
    arm: str,
    repeat_idx: int,
    task_id: str,
    reqs_path: Path,
) -> None:
    (ext_dir / filename).write_text(
        json.dumps(
            {
                "schema_version": "rq4-external-baseline-v1",
                "baseline_name": "More with Less",
                "framework_name": "TRAE Agent",
                "arm": arm,
                "run_id": f"{arm}-r{repeat_idx}",
                "task_id": task_id,
                "model_revision": "deepseek-chat",
                "price_version": "v1",
                "repeat_idx": repeat_idx,
                "physical_requests_jsonl": str(reqs_path),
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
                "binary_completed": True,
            }
        ),
        encoding="utf-8",
    )


def test_duplicate_native_pair_key_is_rejected(tmp_path: Path) -> None:
    helpers = _load_helpers()
    agg = helpers._load_agg()
    root = resolve_experiment_root(tmp_path / "exp_dup", allow_test_tmp=True)
    ensure_experiment_tree(root)
    batch_id = "b-dup-native"
    task_id = "T0294_invertix-take-home"
    _write_judge(root, task_id)

    helpers._seed_run(
        root,
        batch_id,
        task_id,
        "codex",
        "vanilla",
        0,
        "run-codex-v-a",
        in_tok=100,
        read_tok=0,
        out_tok=20,
    )
    helpers._seed_run(
        root,
        batch_id,
        task_id,
        "codex",
        "vanilla",
        0,
        "run-codex-v-b",
        in_tok=200,
        read_tok=0,
        out_tok=20,
    )

    with pytest.raises(ValueError, match="duplicate"):
        agg.aggregate_unified_24x14_table(
            root,
            batch_id,
            pricing=_pricing(),
            strict=True,
        )


def test_host_arm_bidirectional_orphans_rejected_in_strict(tmp_path: Path) -> None:
    helpers = _load_helpers()
    agg = helpers._load_agg()
    root = resolve_experiment_root(tmp_path / "exp_bidir_host", allow_test_tmp=True)
    ensure_experiment_tree(root)
    batch_id = "b-bidir-host"
    task_id = "T0294_invertix-take-home"
    _write_judge(root, task_id)

    # full 有 (task, 1)，vanilla 有 (task, 0)：两个方向各自都有孤儿。
    helpers._seed_run(
        root, batch_id, task_id, "codex", "vanilla", 0, "run-codex-v0",
        in_tok=100, read_tok=0, out_tok=20,
    )
    helpers._seed_run(
        root, batch_id, task_id, "codex", "full", 1, "run-codex-f1",
        in_tok=80, read_tok=0, out_tok=20, overhead_in=10, overhead_out=5,
    )

    with pytest.raises(ValueError) as excinfo:
        agg.aggregate_unified_24x14_table(
            root, batch_id, pricing=_pricing(), strict=True
        )
    msg = str(excinfo.value)
    assert "pair_key_set_mismatch" in msg
    assert "codex" in msg and "full" in msg and "vanilla" in msg
    assert task_id in msg and "repeat=1" in msg and "repeat=0" in msg

    table = agg.aggregate_unified_24x14_table(
        root, batch_id, pricing=_pricing(), strict=False
    )
    codex_full = next(
        r for r in table["rows"]
        if r["framework_key"] == "codex" and r["arm"] == "full"
    )
    assert codex_full["cost_savings_pct"] is None
    assert codex_full["task_completion_rate_pct"] is None
    assert codex_full["display_cells"][10] == "N/A"

    warnings = table.get("pairing_warnings") or []
    assert any(
        "codex" in w and "full" in w and task_id in w
        and "repeat=1" in w and "原生基线" in w
        for w in warnings
    )
    assert any(
        "codex" in w and "full" in w and task_id in w
        and "repeat=0" in w and "原生基线" in w
        for w in warnings
    )
    assert "配对缺失" in agg.render_unified_24x14_markdown(table)


def test_external_bidirectional_orphans_rejected_in_strict(tmp_path: Path) -> None:
    helpers = _load_helpers()
    agg = helpers._load_agg()
    root = tmp_path / "exp_bidir_ext"
    batch_id = "b-bidir-ext"
    task_id = "T0294_invertix-take-home"
    ext_dir = root / "runs" / batch_id / "external_baselines"
    ext_dir.mkdir(parents=True, exist_ok=True)
    reqs = _write_ext_reqs(ext_dir)
    # method 有 repeat=0、native 有 repeat=1：双向各有一个孤儿。
    _write_ext_record(
        ext_dir, "mwl_method_r0.json", arm="baseline_method",
        repeat_idx=0, task_id=task_id, reqs_path=reqs,
    )
    _write_ext_record(
        ext_dir, "trae_native_r1.json", arm="framework_native",
        repeat_idx=1, task_id=task_id, reqs_path=reqs,
    )

    with pytest.raises(ValueError) as excinfo:
        agg.aggregate_unified_24x14_table(
            root, batch_id, pricing=_pricing(),
            external_baseline_dir=ext_dir, strict=True,
        )
    msg = str(excinfo.value)
    assert "pair_key_set_mismatch" in msg
    assert "more_with_less" in msg
    assert task_id in msg and "repeat=0" in msg and "repeat=1" in msg

    table = agg.aggregate_unified_24x14_table(
        root, batch_id, pricing=_pricing(),
        external_baseline_dir=ext_dir, strict=False,
    )
    mwl_row = table["rows"][0]
    assert mwl_row["cost_savings_pct"] is None
    assert mwl_row["task_completion_rate_pct"] is None
    assert mwl_row["display_cells"][10] == "N/A"

    warnings = table.get("pairing_warnings") or []
    assert any(
        task_id in w and "repeat=0" in w and "framework_native" in w
        for w in warnings
    )
    assert any(
        task_id in w and "repeat=1" in w and "baseline_method" in w
        for w in warnings
    )
    assert "配对缺失" in agg.render_unified_24x14_markdown(table)


def test_cross_repeat_missing_pair_warns_and_completion_stays_na(
    tmp_path: Path,
) -> None:
    helpers = _load_helpers()
    agg = helpers._load_agg()
    root = resolve_experiment_root(tmp_path / "exp_missing", allow_test_tmp=True)
    ensure_experiment_tree(root)
    batch_id = "b-missing"
    task_id = "T0294_invertix-take-home"
    _write_judge(root, task_id)

    helpers._seed_run(
        root,
        batch_id,
        task_id,
        "codex",
        "vanilla",
        0,
        "run-codex-v0",
        in_tok=100,
        read_tok=0,
        out_tok=20,
    )
    helpers._seed_run(
        root,
        batch_id,
        task_id,
        "codex",
        "full",
        1,
        "run-codex-f1",
        in_tok=80,
        read_tok=0,
        out_tok=20,
        overhead_in=10,
        overhead_out=5,
    )

    with pytest.raises(ValueError, match="pair_key_set_mismatch"):
        agg.aggregate_unified_24x14_table(
            root,
            batch_id,
            pricing=_pricing(),
            strict=True,
        )

    table = agg.aggregate_unified_24x14_table(
        root,
        batch_id,
        pricing=_pricing(),
        strict=False,
    )
    codex_full = next(
        r
        for r in table["rows"]
        if r["framework_key"] == "codex" and r["arm"] == "full"
    )
    # 缺少同 repeat 的原生基线：不得把完成率当作 100% 或 0%，费用节省率也必须为 N/A。
    assert codex_full["cost_savings_pct"] is None
    assert codex_full["task_completion_rate_pct"] is None
    assert codex_full["display_cells"][10] == "N/A"

    warnings = table.get("pairing_warnings")
    assert warnings is not None
    assert any(
        "codex" in w and "full" in w and task_id in w and "1" in w
        for w in warnings
    )

    md = agg.render_unified_24x14_markdown(table)
    assert "配对缺失" in md


def test_external_missing_native_pair_warns_and_completion_matches_pair_keyset(
    tmp_path: Path,
) -> None:
    helpers = _load_helpers()
    agg = helpers._load_agg()
    root = tmp_path / "exp_ext_missing"
    batch_id = "b-ext-missing"
    task_id = "T0294_invertix-take-home"
    ext_dir = root / "runs" / batch_id / "external_baselines"
    ext_dir.mkdir(parents=True, exist_ok=True)

    reqs = ext_dir / "mwl_reqs.jsonl"
    reqs.write_text(
        json.dumps(
            {
                "request_id": "mwl_1",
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
    (ext_dir / "mwl_method_only.json").write_text(
        json.dumps(
            {
                "schema_version": "rq4-external-baseline-v1",
                "baseline_name": "More with Less",
                "framework_name": "TRAE Agent",
                "arm": "baseline_method",
                "run_id": "mwl-method-only",
                "task_id": task_id,
                "model_revision": "deepseek-chat",
                "price_version": "v1",
                "repeat_idx": 0,
                "physical_requests_jsonl": str(reqs),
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
                "binary_completed": True,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="pair_key_set_mismatch"):
        agg.aggregate_unified_24x14_table(
            root,
            batch_id,
            pricing=_pricing(),
            external_baseline_dir=ext_dir,
            strict=True,
        )

    table = agg.aggregate_unified_24x14_table(
        root,
        batch_id,
        pricing=_pricing(),
        external_baseline_dir=ext_dir,
        strict=False,
    )
    mwl_row = table["rows"][0]
    assert mwl_row["status"] == "ok"
    assert mwl_row["cost_savings_pct"] is None
    assert mwl_row["task_completion_rate_pct"] is None
    assert mwl_row["display_cells"][10] == "N/A"

    warnings = table.get("pairing_warnings")
    assert warnings is not None
    assert any(
        "more_with_less" in w and "framework_native" in w and task_id in w
        for w in warnings
    )
