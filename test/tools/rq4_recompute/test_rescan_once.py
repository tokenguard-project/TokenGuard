"""C10 去重扫子任务：每场每外部基线仅一次真实重扫，复用同轮结果。

覆盖：
- recompute_batch + aggregate_unified_24x14_table 全链路：主实验 run 与外部基线
  各只触发一次 shadow_rescan，不再跨层重复；
- aggregate 直接调用时外部基线也仅重扫一次（3× -> 1×）；
- 外部重扫结果携带 rescan_total_hits / rescan_subtype_counts 并覆盖陈旧值，
  指标与同轮 batch 结果一致；
- 文件指纹变化会失效缓存；无重扫来源且无显式历史字段时返回缺失而非 0。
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
SHADOW_PATH = ROOT / "tools" / "rq4-recompute" / "shadow_rescan.py"
DRILL_PATH = ROOT / "tools" / "rq4-recompute" / "offline_recompute_drill.py"
AGG_PATH = ROOT / "tools" / "rq4-recompute" / "unified_table_aggregator.py"
HELPERS_PATH = Path(__file__).with_name("test_unified_table_aggregator.py")
TASK_ID = "T0294_invertix-take-home"


def _load(name: str, path: Path):
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _modules():
    sr = _load("rq4_shadow_rescan_sibling", SHADOW_PATH)
    drill = _load("rq4_offline_recompute_drill_sibling", DRILL_PATH)
    agg = _load("rq4_unified_table_aggregator_sibling", AGG_PATH)
    if hasattr(drill, "_EXTERNAL_RESCAN_CACHE"):
        drill._EXTERNAL_RESCAN_CACHE.clear()
    return sr, drill, agg


def _helpers():
    spec = importlib.util.spec_from_file_location("_rq4_rescan_once_helpers", HELPERS_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_rq4_rescan_once_helpers"] = mod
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


def _write_judge(root: Path) -> None:
    judge_pkg = root / "tasks" / TASK_ID / "judge_pkg"
    judge_pkg.mkdir(parents=True, exist_ok=True)
    (judge_pkg / "judge_spec.json").write_text(
        json.dumps({"task_id": TASK_ID, "artifact_modality": "final_response"}),
        encoding="utf-8",
    )


def _write_events(ev_path: Path, *, extra_text: str = "File created") -> None:
    rows = [
        {
            "event_id": "e1",
            "trace_id": "ext-trae-1",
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
            "trace_id": "ext-trae-1",
            "order_key": [2],
            "kind": "tool_result",
            "call_id": "c_create",
            "status": "success",
            "result_status": "complete",
            "content": extra_text,
            "pre_compression": True,
            "pre_compression_content": extra_text,
            "source_ref": {"actor": "main"},
        },
    ]
    ev_path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )


def _write_reqs(ext_dir: Path, name: str) -> Path:
    reqs = ext_dir / name
    reqs.write_text(
        json.dumps(
            {
                "request_id": "r1",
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


def _write_ext(
    ext_dir: Path,
    stem: str,
    *,
    arm: str,
    events_path: Path | None,
    reqs_path: Path,
    **extra,
) -> Path:
    doc = {
        "schema_version": "rq4-external-baseline-v1",
        "baseline_name": "More with Less",
        "framework_name": "TRAE Agent",
        "arm": arm,
        "run_id": f"ext-{stem}",
        "task_id": TASK_ID,
        "model_revision": "deepseek-chat",
        "price_version": "v1",
        "repeat_idx": 0,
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
    if events_path is not None:
        doc["events_jsonl"] = str(events_path)
    doc.update(extra)
    path = ext_dir / f"{stem}.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _seed_batch(tmp_path: Path) -> tuple[Path, str, Path, Path]:
    root = resolve_experiment_root(tmp_path / "exp", allow_test_tmp=True)
    ensure_experiment_tree(root)
    batch_id = "b-rescan-once"
    _write_judge(root)
    helpers = _helpers()
    helpers._seed_run(
        root, batch_id, TASK_ID, "codex", "vanilla", 0, "cx-v0",
        in_tok=100, read_tok=0, out_tok=20,
    )
    helpers._seed_run(
        root, batch_id, TASK_ID, "codex", "full", 0, "cx-f0",
        in_tok=80, read_tok=0, out_tok=20, overhead_in=10, overhead_out=5,
    )
    ext_dir = root / "runs" / batch_id / "external_baselines"
    ext_dir.mkdir(parents=True, exist_ok=True)
    events_m = ext_dir / "trae_method_events.jsonl"
    events_n = ext_dir / "trae_native_events.jsonl"
    _write_events(events_m)
    _write_events(events_n)
    reqs_m = _write_reqs(ext_dir, "trae_method_reqs.jsonl")
    reqs_n = _write_reqs(ext_dir, "trae_native_reqs.jsonl")
    _write_ext(
        ext_dir, "trae_method", arm="baseline_method",
        events_path=events_m, reqs_path=reqs_m,
        unnecessary_events_count=2,
    )
    _write_ext(
        ext_dir, "trae_native", arm="framework_native",
        events_path=events_n, reqs_path=reqs_n,
        unnecessary_events_count=2,
    )
    return root, batch_id, ext_dir, events_m


def _install_counters(monkeypatch, sr, drill):
    calls = {"shadow_run": 0, "shadow_ext": 0, "recompute_run": 0, "import_ext": 0}
    orig_shadow_run = sr.shadow_rescan_run
    orig_shadow_ext = sr.shadow_rescan_external_events
    orig_recompute = drill.recompute_run
    orig_import = drill.import_external_baseline_run

    def shadow_run(run_dir, *, strict=False):
        calls["shadow_run"] += 1
        return orig_shadow_run(run_dir, strict=strict)

    def shadow_ext(events_jsonl, **kwargs):
        calls["shadow_ext"] += 1
        return orig_shadow_ext(events_jsonl, **kwargs)

    def recompute_run(*args, **kwargs):
        calls["recompute_run"] += 1
        return orig_recompute(*args, **kwargs)

    def import_ext(*args, **kwargs):
        calls["import_ext"] += 1
        return orig_import(*args, **kwargs)

    monkeypatch.setattr(sr, "shadow_rescan_run", shadow_run)
    monkeypatch.setattr(sr, "shadow_rescan_external_events", shadow_ext)
    monkeypatch.setattr(drill, "recompute_run", recompute_run)
    monkeypatch.setattr(drill, "import_external_baseline_run", import_ext)
    return calls


def test_batch_then_unified_table_rescans_each_run_and_external_once(
    tmp_path: Path, monkeypatch
) -> None:
    sr, drill, agg = _modules()
    root, batch_id, ext_dir, _events_m = _seed_batch(tmp_path)
    calls = _install_counters(monkeypatch, sr, drill)

    batch = drill.recompute_batch(
        root,
        batch_id,
        pricing=_pricing(),
        rescan_mode="structure-only",
        strict=False,
    )
    # 2 个主实验 run + 2 个外部基线记录，各只真实重扫一次。
    assert calls["shadow_run"] == 2
    assert calls["shadow_ext"] == 2
    assert calls["recompute_run"] == 2
    assert calls["import_ext"] == 2
    ext_runs = batch["external_baseline_runs"]
    assert len(ext_runs) == 2
    assert all(r["rescan_total_hits"] == 0 for r in ext_runs)
    assert all(r["rescan_subtype_counts"] == {} for r in ext_runs)
    method_record = next(
        r for r in batch["external_baseline_records"]
        if r["arm"] == "baseline_method"
    )
    assert method_record["rescan_total_hits"] == 0
    assert method_record["rescan_subtype_counts"] == {}

    table = agg.aggregate_unified_24x14_table(
        root,
        batch_id,
        pricing=_pricing(),
        external_baseline_dir=ext_dir,
        rescan_mode="structure-only",
        strict=False,
        precomputed_run_reports=batch["runs"],
        precomputed_external_records=batch["external_baseline_records"],
    )
    # 跨层复用同轮真实数据，不再触发第 2/3 次重扫或重新汇总。
    assert calls["shadow_run"] == 2
    assert calls["shadow_ext"] == 2
    assert calls["recompute_run"] == 2
    assert calls["import_ext"] == 2

    trae_row = table["rows"][0]
    # 陈旧 JSON 值 2 被真实重扫结果 0 覆盖，且与同轮 batch 记录一致。
    assert trae_row["unnecessary_events_count"] == pytest.approx(0.0)
    assert trae_row["display_cells"][9] == "0"
    codex_full = next(
        r for r in table["rows"]
        if r["framework_key"] == "codex" and r["arm"] == "full"
    )
    assert codex_full["uncached_input_display"] == 90
    assert codex_full["output_tokens"] == 25
    assert codex_full["tool_overhead_tokens"] == 15


def test_standalone_aggregate_rescans_external_once_not_three_times(
    tmp_path: Path, monkeypatch
) -> None:
    sr, drill, agg = _modules()
    root, batch_id, ext_dir, _events_m = _seed_batch(tmp_path)
    calls = _install_counters(monkeypatch, sr, drill)

    table = agg.aggregate_unified_24x14_table(
        root,
        batch_id,
        pricing=_pricing(),
        external_baseline_dir=ext_dir,
        strict=False,
    )
    # 解析阶段每条外部记录一次；行构造直接复用结果，不再兜底重扫。
    assert calls["shadow_ext"] == 2
    assert calls["import_ext"] == 2
    assert calls["shadow_run"] == 2
    trae_row = table["rows"][0]
    assert trae_row["unnecessary_events_count"] == pytest.approx(0.0)
    assert trae_row["display_cells"][9] == "0"


def test_external_rescan_cache_validates_fingerprint_and_missing_is_not_zero(
    tmp_path: Path, monkeypatch
) -> None:
    sr, drill, agg = _modules()
    root, batch_id, ext_dir, events_m = _seed_batch(tmp_path)
    calls = _install_counters(monkeypatch, sr, drill)
    ext_json = ext_dir / "trae_method.json"

    res_out: dict = {}
    drill.import_external_baseline_run(
        ext_json, pricing=_pricing(), strict=False, rescan_out=res_out
    )
    assert calls["shadow_ext"] == 1
    assert res_out["rescan_total_hits"] == 0

    # 相同文件内容（同指纹）复用同轮真实结果，不重复重扫。
    res_again: dict = {}
    drill.import_external_baseline_run(
        ext_json, pricing=_pricing(), strict=False, rescan_out=res_again
    )
    assert calls["shadow_ext"] == 1
    assert res_again["rescan_total_hits"] == 0

    # 文件内容改变后指纹失效，必须重新真实重扫而不是信任旧缓存。
    _write_events(events_m, extra_text="File created again, changed")
    res_changed: dict = {}
    drill.import_external_baseline_run(
        ext_json, pricing=_pricing(), strict=False, rescan_out=res_changed
    )
    assert calls["shadow_ext"] == 2
    assert res_changed["rescan_total_hits"] == 0

    # 无重扫来源且无显式历史字段时返回缺失（None），不得当作 0。
    missing = agg._recompute_external_unnecessary_events(
        {"events_jsonl": str(tmp_path / "does_not_exist.jsonl")}
    )
    assert missing is None
    # 显式历史字段仍可作为无事件文件时的回退值。
    legacy = agg._recompute_external_unnecessary_events(
        {"events_jsonl": str(tmp_path / "does_not_exist.jsonl"), "unnecessary_events_count": 3}
    )
    assert legacy == 3


def test_external_rescan_cache_key_scopes_trace_task_and_metadata(
    tmp_path: Path, monkeypatch
) -> None:
    sr, drill, _agg = _modules()
    _root, _batch_id, _ext_dir, events_m = _seed_batch(tmp_path)
    calls = _install_counters(monkeypatch, sr, drill)

    first = drill.rescan_external_events_once(
        events_m,
        trace_id="trace-a",
        task_id="task-a",
        metadata={"case": "one"},
        strict=False,
    )
    assert first["total_hits"] == 0
    assert calls["shadow_ext"] == 1

    # 同文件、同 trace/task/metadata 才允许复用同轮真实结果。
    same = drill.rescan_external_events_once(
        events_m,
        trace_id="trace-a",
        task_id="task-a",
        metadata={"case": "one"},
        strict=False,
    )
    assert same["total_hits"] == 0
    assert calls["shadow_ext"] == 1

    # trace_id / task_id / metadata 任一变化都必须分开真实重扫。
    other_trace = drill.rescan_external_events_once(
        events_m,
        trace_id="trace-b",
        task_id="task-a",
        metadata={"case": "one"},
        strict=False,
    )
    assert other_trace["trace_id"] == "trace-b"
    assert calls["shadow_ext"] == 2

    other_task = drill.rescan_external_events_once(
        events_m,
        trace_id="trace-a",
        task_id="task-b",
        metadata={"case": "one"},
        strict=False,
    )
    assert other_task["task_id"] == "task-b"
    assert calls["shadow_ext"] == 3

    other_meta = drill.rescan_external_events_once(
        events_m,
        trace_id="trace-a",
        task_id="task-a",
        metadata={"case": "two"},
        strict=False,
    )
    assert other_meta["total_hits"] == 0
    assert calls["shadow_ext"] == 4


def test_forged_raw_rescan_fields_do_not_override_current_round_rescan(
    tmp_path: Path, monkeypatch
) -> None:
    sr, drill, agg = _modules()
    root, batch_id, ext_dir, events_m = _seed_batch(tmp_path)
    ext_json = ext_dir / "trae_method.json"
    doc = json.loads(ext_json.read_text(encoding="utf-8"))
    doc["rescan_total_hits"] = 99
    doc["rescan_subtype_counts"] = {"A.1": 7}
    doc["_rescan_current_round"] = True
    doc["raw_secret"] = "TOP-SECRET-RAW-EXTERNAL"
    ext_json.write_text(json.dumps(doc), encoding="utf-8")
    calls = _install_counters(monkeypatch, sr, drill)

    # 原始记录里的旧/伪造 rescan 字段不得被当作当前重扫结果。
    assert agg._recompute_external_unnecessary_events({"rescan_total_hits": 99}) is None
    assert (
        agg._recompute_external_unnecessary_events(
            {"rescan_total_hits": 99, "unnecessary_events_count": 2}
        )
        == 2
    )
    assert (
        agg._recompute_external_unnecessary_events(
            {
                "events_jsonl": str(events_m),
                "run_id": "ext-method",
                "task_id": TASK_ID,
                "rescan_total_hits": 99,
            }
        )
        == 0
    )

    before_batch = calls["shadow_ext"]
    batch = drill.recompute_batch(
        root,
        batch_id,
        pricing=_pricing(),
        rescan_mode="structure-only",
        strict=False,
    )
    # 两条外部记录各一次真实重扫。
    assert calls["shadow_ext"] == before_batch + 2
    method_run = next(
        r for r in batch["external_baseline_runs"]
        if r["arm"] == "baseline_method"
    )
    assert method_run["rescan_total_hits"] == 0
    assert method_run["rescan_subtype_counts"] == {}
    method_record = next(
        r for r in batch["external_baseline_records"]
        if r["arm"] == "baseline_method"
    )
    assert method_record["rescan_total_hits"] == 0
    assert method_record["rescan_subtype_counts"] == {}

    table = agg.aggregate_unified_24x14_table(
        root,
        batch_id,
        pricing=_pricing(),
        external_baseline_dir=ext_dir,
        rescan_mode="structure-only",
        strict=False,
        precomputed_run_reports=batch["runs"],
        precomputed_external_records=batch["external_baseline_records"],
    )
    assert calls["shadow_ext"] == before_batch + 2
    trae_row = table["rows"][0]
    assert trae_row["unnecessary_events_count"] == pytest.approx(0.0)
    assert trae_row["display_cells"][9] == "0"
    dumped = json.dumps(table, ensure_ascii=False)
    assert "TOP-SECRET-RAW-EXTERNAL" not in dumped
    assert "raw_secret" not in dumped


def test_stale_json_without_events_cannot_claim_current_rescan(
    tmp_path: Path,
) -> None:
    _sr, _drill, agg = _modules()
    root, batch_id, ext_dir, _events_m = _seed_batch(tmp_path)
    ext_json = ext_dir / "trae_method.json"
    doc = json.loads(ext_json.read_text(encoding="utf-8"))
    doc["events_jsonl"] = str(tmp_path / "missing_events.jsonl")
    doc["rescan_total_hits"] = 99
    doc["rescan_subtype_counts"] = {"A.1": 7}
    ext_json.write_text(json.dumps(doc), encoding="utf-8")

    table = agg.aggregate_unified_24x14_table(
        root,
        batch_id,
        pricing=_pricing(),
        external_baseline_dir=ext_dir,
        strict=False,
    )
    trae_row = table["rows"][0]
    # 未发生当次真实重扫：不得宣称伪造的 99，只能回退显式历史字段 2。
    assert trae_row["unnecessary_events_count"] == pytest.approx(2.0)
    assert trae_row["display_cells"][9] == "2"
