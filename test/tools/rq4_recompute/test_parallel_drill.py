"""C10 多进程子任务：离线重算 --workers 并行与串行结果完全一致。

覆盖：
- workers=1 串行、workers=2（Windows spawn）并行，主实验 run 与外部基线
  输出顺序、统计值、落盘 JSON 完全一致，且每个 run/外部基线只处理一次；
- 并行 worker 使用可导入的顶层函数（spawn 安全）；
- 严格模式失败（缺失 run_metadata / 非法外部 arm）不得被并行吞掉；
- 非法 workers 参数被拒绝；CLI --workers 透传生效。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from src.engine.modeling.metrics.rq4_accounting import ModelPrice, PricingTable
from src.harness.experiment_storage import (
    ensure_experiment_tree,
    resolve_experiment_root,
)

ROOT = Path(__file__).resolve().parents[3]
DRILL_PATH = ROOT / "tools" / "rq4-recompute" / "offline_recompute_drill.py"
HELPERS_PATH = Path(__file__).with_name("test_unified_table_aggregator.py")
TASK_ID = "T0294_invertix-take-home"


def _load_drill():
    name = "rq4_parallel_drill_sibling"
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, DRILL_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_helpers():
    name = "_rq4_parallel_drill_helpers"
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, HELPERS_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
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


def _write_events(ev_path: Path) -> None:
    rows = [
        {
            "event_id": "e1",
            "trace_id": "ext-trace-1",
            "order_key": [1],
            "kind": "tool_call",
            "call_id": "c_create",
            "tool_name_raw": "str_replace_based_edit_tool",
            "arguments": {
                "command": "create",
                "path": str(ev_path.parent / "new_test.py"),
                "file_text": "print(1)\n",
                "old_str": "",
                "new_str": "",
            },
            "cwd": str(ev_path.parent),
            "pre_compression": True,
            "pre_compression_content": "create",
            "source_ref": {"actor": "main"},
        },
        {
            "event_id": "e2",
            "trace_id": "ext-trace-1",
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
    ]
    ev_path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )


def _write_reqs(
    ext_dir: Path, name: str, *, cache_miss: int = 100, completion: int = 10
) -> Path:
    reqs = ext_dir / name
    rows = [
        {
            "request_id": "r1",
            "model_id": "deepseek-chat",
            "usage_role": "main_agent",
            "billing_available": True,
            "cache_miss_tokens": cache_miss,
            "cache_read_tokens": 0,
            "completion_tokens": completion,
        },
        {
            "request_id": "r2",
            "model_id": "deepseek-chat",
            "usage_role": "tool_f6",
            "billing_available": True,
            "cache_miss_tokens": 15,
            "cache_read_tokens": 0,
            "completion_tokens": 5,
        },
    ]
    reqs.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    return reqs


def _write_ext(
    ext_dir: Path,
    stem: str,
    *,
    baseline_name: str,
    framework_name: str,
    arm: str,
    run_id: str,
    events_path: Path,
    reqs_path: Path,
    cache_miss: int = 100,
    completion: int = 10,
) -> Path:
    path = ext_dir / f"{stem}.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "rq4-external-baseline-v1",
                "baseline_name": baseline_name,
                "framework_name": framework_name,
                "arm": arm,
                "run_id": run_id,
                "task_id": TASK_ID,
                "model_revision": "deepseek-chat",
                "price_version": "v1",
                "repeat_idx": 0,
                "physical_requests_jsonl": str(reqs_path),
                "events_jsonl": str(events_path),
                "usage_main": {
                    "non_cached_input_tokens": cache_miss,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                    "output_tokens": completion,
                },
                "usage_tool_overhead": {
                    "non_cached_input_tokens": 15,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                    "output_tokens": 5,
                },
                "unnecessary_events_count": 2,
                "net_cost_usd": 0.001,
                "completed": True,
                "binary_completed": True,
            }
        ),
        encoding="utf-8",
    )
    return path


def _seed_batch(tmp_path: Path, helpers, batch_id: str = "b-parallel"):
    root = resolve_experiment_root(tmp_path / "exp", allow_test_tmp=True)
    ensure_experiment_tree(root)
    helpers._seed_run(
        root, batch_id, TASK_ID, "claude", "full", 0, "cl-f0",
        in_tok=90, read_tok=20, out_tok=18, overhead_in=9, overhead_out=6,
    )
    helpers._seed_run(
        root, batch_id, TASK_ID, "claude", "vanilla", 0, "cl-v0",
        in_tok=120, read_tok=5, out_tok=25,
    )
    helpers._seed_run(
        root, batch_id, TASK_ID, "codex", "full", 0, "cx-f0",
        in_tok=80, read_tok=10, out_tok=20, overhead_in=12, overhead_out=8,
    )
    helpers._seed_run(
        root, batch_id, TASK_ID, "codex", "vanilla", 0, "cx-v0",
        in_tok=100, read_tok=0, out_tok=20,
    )
    ext_dir = root / "runs" / batch_id / "external_baselines"
    ext_dir.mkdir(parents=True, exist_ok=True)
    events_a = ext_dir / "events_a.jsonl"
    events_b = ext_dir / "events_b.jsonl"
    events_c = ext_dir / "events_c.jsonl"
    for ev in (events_a, events_b, events_c):
        _write_events(ev)
    reqs_a = _write_reqs(ext_dir, "reqs_a.jsonl", cache_miss=100, completion=10)
    reqs_b = _write_reqs(ext_dir, "reqs_b.jsonl", cache_miss=110, completion=12)
    reqs_c = _write_reqs(ext_dir, "reqs_c.jsonl", cache_miss=70, completion=8)
    _write_ext(
        ext_dir, "a_trae_method", baseline_name="More with Less",
        framework_name="TRAE Agent", arm="baseline_method",
        run_id="ext-a", events_path=events_a, reqs_path=reqs_a,
    )
    _write_ext(
        ext_dir, "b_trae_native", baseline_name="More with Less",
        framework_name="TRAE Agent", arm="framework_native",
        run_id="ext-b", events_path=events_b, reqs_path=reqs_b,
        cache_miss=110, completion=12,
    )
    _write_ext(
        ext_dir, "c_swe_method", baseline_name="Graphectory",
        framework_name="SWE-agent", arm="baseline_method",
        run_id="ext-c", events_path=events_c, reqs_path=reqs_c,
        cache_miss=70, completion=8,
    )
    return root, batch_id


def _json_files_snapshot(root: Path, batch_id: str) -> dict[str, str]:
    base = root / "offline-recompute" / batch_id
    return {
        str(p.relative_to(base)): p.read_text(encoding="utf-8")
        for p in sorted(base.rglob("*.json"))
    }


def test_workers_one_and_two_produce_identical_ordered_output(
    tmp_path: Path,
) -> None:
    drill = _load_drill()
    helpers = _load_helpers()
    root, batch_id = _seed_batch(tmp_path, helpers)
    pricing = _pricing()

    drill._EXTERNAL_RESCAN_CACHE.clear()
    serial = drill.recompute_batch(
        root, batch_id, pricing=pricing, workers=1
    )
    serial_files = _json_files_snapshot(root, batch_id)
    assert serial["run_count"] == 4
    run_dirs = [r["run_dir"] for r in serial["runs"]]
    assert run_dirs == sorted(run_dirs)
    assert [r["run_id"] for r in serial["external_baseline_runs"]] == [
        "ext-a",
        "ext-b",
        "ext-c",
    ]
    assert len(serial["external_baseline_records"]) == 3

    drill._EXTERNAL_RESCAN_CACHE.clear()
    parallel = drill.recompute_batch(
        root, batch_id, pricing=pricing, workers=2
    )
    parallel_files = _json_files_snapshot(root, batch_id)

    assert parallel == serial
    assert parallel_files == serial_files
    assert parallel["valid_pair_count"] == serial["valid_pair_count"] == 2
    assert parallel["gross_token_savings"] == serial["gross_token_savings"]


@pytest.mark.parametrize("workers", [1, 2])
def test_strict_missing_run_metadata_failure_is_not_swallowed(
    tmp_path: Path, workers: int
) -> None:
    drill = _load_drill()
    root = resolve_experiment_root(
        tmp_path / f"exp_strict_run_{workers}", allow_test_tmp=True
    )
    ensure_experiment_tree(root)
    batch_id = "b-strict-bad-run"
    bad_run = root / "runs" / batch_id / "T000_bad" / "codex_vanilla_r0_bad"
    (bad_run / "telemetry").mkdir(parents=True)

    with pytest.raises(FileNotFoundError, match="missing_run_metadata"):
        drill.recompute_batch(
            root,
            batch_id,
            allocations=[("T000_bad", "codex", "deepseek-chat", 0)],
            pricing=_pricing(),
            strict=True,
            workers=workers,
        )


@pytest.mark.parametrize("workers", [1, 2])
def test_strict_external_baseline_failure_is_not_swallowed(
    tmp_path: Path, workers: int
) -> None:
    drill = _load_drill()
    root = resolve_experiment_root(
        tmp_path / f"exp_strict_ext_{workers}", allow_test_tmp=True
    )
    ensure_experiment_tree(root)
    batch_id = "b-strict-bad-ext"
    ext_dir = root / "runs" / batch_id / "external_baselines"
    ext_dir.mkdir(parents=True)
    (ext_dir / "bad_ext.json").write_text(
        json.dumps({"arm": "invalid_arm", "run_id": "bad-ext"}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="invalid_external_arm"):
        drill.recompute_batch(
            root,
            batch_id,
            pricing=_pricing(),
            strict=True,
            workers=workers,
        )


@pytest.mark.parametrize("workers", [0, -1, True])
def test_invalid_workers_are_rejected(tmp_path: Path, workers) -> None:
    drill = _load_drill()
    with pytest.raises(ValueError, match="invalid_workers"):
        drill.recompute_batch(
            tmp_path / "exp_missing", "b-any", workers=workers
        )


def test_cli_accepts_workers_and_writes_parallel_report(
    tmp_path: Path, capsys
) -> None:
    drill = _load_drill()
    helpers = _load_helpers()
    root, batch_id = _seed_batch(tmp_path, helpers, batch_id="b-cli-par")

    rc = drill.main(
        [
            "--root",
            str(root),
            "--batch-id",
            batch_id,
            "--workers",
            "2",
            "--allow-test-tmp",
        ]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["run_count"] == 4
    assert len(report["external_baseline_runs"]) == 3
    written = json.loads(
        (
            root
            / "offline-recompute"
            / batch_id
            / "batch_recompute_report.json"
        ).read_text(encoding="utf-8")
    )
    assert written == report
