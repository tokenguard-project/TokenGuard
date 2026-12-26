"""Stage 2.5 C10 step 1: explicit Dev_CodeMod subset key validation and passthrough.

All fixtures are synthetic task IDs and synthetic runs; no formal dataset is read.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from src.engine.modeling.metrics.rq4_accounting import ModelPrice, PricingTable
from src.harness.experiment_storage import resolve_experiment_root

ROOT = Path(__file__).resolve().parents[3]
AGG_PATH = ROOT / "tools" / "rq4-recompute" / "unified_table_aggregator.py"
DRILL_PATH = ROOT / "tools" / "rq4-recompute" / "offline_recompute_drill.py"
HELPERS_PATH = Path(__file__).with_name("test_unified_table_aggregator.py")

# Intentionally unsorted synthetic lock list: output must preserve this order
# instead of rebuilding (sorting) it from external records.
LOCKED = [
    "T0010_codemod",
    "T0002_codemod",
    "T0007_codemod",
    "T0001_codemod",
    "T0009_codemod",
    "T0003_codemod",
    "T0005_codemod",
    "T0008_codemod",
    "T0004_codemod",
    "T0006_codemod",
]
EXTRA_TASKS = ["T9001_extra", "T9002_extra"]

BID_SPECS = {
    "more_with_less": ("More with Less", "TRAE Agent"),
    "graphectory": ("Graphectory", "SWE-agent"),
    "coact": ("CoACT", "mini-swe-agent"),
    "supervisor_agent": ("SupervisorAgent", "Smolagents"),
}


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_agg():
    return _load_module(AGG_PATH, "rq4_stage25_unified_table_aggregator")


def _load_helpers():
    return _load_module(HELPERS_PATH, "_rq4_stage25_agg_test_helpers")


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


def _ext_record(baseline_id: str, arm: str, task_id: str, repeat: int = 0) -> dict:
    baseline_name, framework_name = BID_SPECS[baseline_id]
    return {
        "schema_version": "rq4-external-baseline-v1",
        "baseline_name": baseline_name,
        "baseline_id": baseline_id,
        "framework_name": framework_name,
        "arm": arm,
        "run_id": f"{baseline_id}-{arm}-{task_id}-r{repeat}",
        "task_id": task_id,
        "model_revision": "deepseek-chat",
        "price_version": "v1",
        "repeat_idx": repeat,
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
        "host_llm_turns": 1,
        "tool_llm_turns": 0,
        "wall_time_sec": 10.0,
        "executed_tool_count": 0,
        "tool_attempt_count": 0,
        "loop_count": 0,
        "unnecessary_events_count": 0,
        "completed": True,
        "timed_out": False,
        "binary_completed": True,
    }


def _base_external_records(
    locked: list[str], *, supervisor_ids: list[str] | None = None
) -> list[dict]:
    records: list[dict] = []
    for bid in ("more_with_less", "graphectory", "coact"):
        for arm in ("baseline_method", "framework_native"):
            for tid in locked:
                records.append(_ext_record(bid, arm, tid))
    sup_ids = locked if supervisor_ids is None else supervisor_ids
    for arm in ("baseline_method", "framework_native"):
        for tid in sup_ids:
            records.append(_ext_record("supervisor_agent", arm, tid))
    return records


def _seed_host_tasks(
    helpers,
    root: Path,
    batch_id: str,
    host: str,
    tasks: list[str],
    *,
    arms: tuple[str, ...] = ("vanilla", "full"),
    repeat_idx: int = 0,
    timed_out_task: str | None = None,
) -> None:
    for tid in tasks:
        for arm in arms:
            helpers._seed_run(
                root,
                batch_id,
                tid,
                host,
                arm,
                repeat_idx,
                f"run-{host}-{arm}-{tid}-r{repeat_idx}",
                in_tok=1000 if arm == "vanilla" else 600,
                read_tok=0,
                out_tok=50,
                binary_completed=True,
                timed_out=(timed_out_task == tid and arm == "full"),
            )


@pytest.mark.parametrize(
    "bad_ids",
    [
        LOCKED[:9],
        LOCKED + ["T9999_extra"],
        LOCKED[:-1] + [LOCKED[0]],
        LOCKED[:-1] + [""],
        LOCKED[:-1] + [" T0010_codemod"],
        LOCKED[:-1] + [123],
        LOCKED[:-1] + ["T001_codemod"],
        LOCKED[:-1] + ["T00100_codemod"],
        LOCKED[:-1] + ["X0010_codemod"],
        LOCKED[:-1] + ["T0010_codemod extra"],
        LOCKED[:-1] + ["T0010_codemod/path"],
        LOCKED[:-1] + ["T0010_"],
        "T0010_codemod",
    ],
)
def test_explicit_codemod_ids_require_ten_unique_complete_ids(
    tmp_path: Path, bad_ids
) -> None:
    agg = _load_agg()
    with pytest.raises(ValueError, match="dev_codemod_task_ids"):
        agg.aggregate_unified_24x14_table(
            tmp_path / "exp",
            "b-bad-ids",
            pricing=_pricing(),
            strict=True,
            dev_codemod_task_ids=bad_ids,
        )


def test_explicit_subset_external_frozen_keys_reject_both_missing_and_extra(
    tmp_path: Path,
) -> None:
    agg = _load_agg()
    root = tmp_path / "exp"

    missing_records = [
        r
        for r in _base_external_records(LOCKED)
        if not (r["baseline_id"] == "more_with_less" and r["task_id"] == LOCKED[0])
    ]
    with pytest.raises(ValueError) as excinfo:
        agg.aggregate_unified_24x14_table(
            root,
            "b-missing",
            pricing=_pricing(),
            strict=True,
            dev_codemod_task_ids=LOCKED,
            precomputed_external_records=missing_records,
        )
    msg = str(excinfo.value)
    assert "codemod_subset_external_key_mismatch" in msg
    assert "more_with_less" in msg and LOCKED[0] in msg

    extra_records = _base_external_records(LOCKED) + [
        _ext_record("coact", arm, "T9999_extra")
        for arm in ("baseline_method", "framework_native")
    ]
    with pytest.raises(ValueError) as excinfo:
        agg.aggregate_unified_24x14_table(
            root,
            "b-extra",
            pricing=_pricing(),
            strict=True,
            dev_codemod_task_ids=LOCKED,
            precomputed_external_records=extra_records,
        )
    msg = str(excinfo.value)
    assert "codemod_subset_external_key_mismatch" in msg
    assert "coact" in msg and "T9999_extra" in msg


def test_explicit_subset_supervisor_agent_subset_key_mismatch_rejected(
    tmp_path: Path,
) -> None:
    agg = _load_agg()
    records = _base_external_records(LOCKED)
    records = [
        r
        for r in records
        if not (
            r["baseline_id"] == "supervisor_agent"
            and r["arm"] == "baseline_method"
            and r["task_id"] == LOCKED[0]
        )
    ]
    with pytest.raises(ValueError) as excinfo:
        agg.aggregate_unified_24x14_table(
            tmp_path / "exp",
            "b-supervisor",
            pricing=_pricing(),
            strict=True,
            dev_codemod_task_ids=LOCKED,
            precomputed_external_records=records,
        )
    msg = str(excinfo.value)
    assert "pair_key_set_mismatch" in msg
    assert "supervisor_agent" in msg and LOCKED[0] in msg


def test_explicit_subset_supervisor_same_task_missing_from_both_arms_rejected(
    tmp_path: Path,
) -> None:
    agg = _load_agg()
    records = [
        r
        for r in _base_external_records(LOCKED)
        if not (
            r["baseline_id"] == "supervisor_agent"
            and r["task_id"] == LOCKED[0]
        )
    ]
    with pytest.raises(ValueError) as excinfo:
        agg.aggregate_unified_24x14_table(
            tmp_path / "exp",
            "b-supervisor-both-missing",
            pricing=_pricing(),
            strict=True,
            dev_codemod_task_ids=LOCKED,
            precomputed_external_records=records,
        )
    msg = str(excinfo.value)
    assert "pair_key_set_mismatch" in msg
    assert "supervisor_agent" in msg and LOCKED[0] in msg


def test_explicit_subset_supervisor_same_extra_repeat_rejected(
    tmp_path: Path,
) -> None:
    agg = _load_agg()
    records = _base_external_records(LOCKED) + [
        _ext_record("supervisor_agent", arm, LOCKED[0], repeat=1)
        for arm in ("baseline_method", "framework_native")
    ]
    with pytest.raises(ValueError) as excinfo:
        agg.aggregate_unified_24x14_table(
            tmp_path / "exp",
            "b-supervisor-extra-repeat",
            pricing=_pricing(),
            strict=True,
            dev_codemod_task_ids=LOCKED,
            precomputed_external_records=records,
        )
    msg = str(excinfo.value)
    assert "pair_key_set_mismatch" in msg
    assert "supervisor_agent" in msg and "repeat=1" in msg


def test_explicit_subset_supervisor_duplicate_key_rejected(
    tmp_path: Path,
) -> None:
    agg = _load_agg()
    records = _base_external_records(LOCKED)
    records.append(_ext_record("supervisor_agent", "baseline_method", LOCKED[0]))
    records.append(_ext_record("supervisor_agent", "framework_native", LOCKED[0]))
    with pytest.raises(ValueError) as excinfo:
        agg.aggregate_unified_24x14_table(
            tmp_path / "exp",
            "b-supervisor-duplicate",
            pricing=_pricing(),
            strict=True,
            dev_codemod_task_ids=LOCKED,
            precomputed_external_records=records,
        )
    msg = str(excinfo.value)
    assert "duplicate" in msg
    assert "supervisor_agent" in msg and LOCKED[0] in msg


def test_explicit_subset_missing_host_rejected(tmp_path: Path) -> None:
    agg = _load_agg()
    helpers = _load_helpers()
    root = resolve_experiment_root(tmp_path / "exp_missing_host", allow_test_tmp=True)
    batch_id = "b-missing-host"
    for host in ("claude", "codex", "opencode"):
        _seed_host_tasks(helpers, root, batch_id, host, [LOCKED[0]])
    with pytest.raises(ValueError) as excinfo:
        agg.aggregate_unified_24x14_table(
            root,
            batch_id,
            pricing=_pricing(),
            strict=True,
            dev_codemod_task_ids=LOCKED,
            precomputed_external_records=_base_external_records(LOCKED),
        )
    msg = str(excinfo.value)
    assert "codemod_subset_missing_host" in msg
    assert "dsh" in msg


def test_explicit_subset_host_full_vanilla_keyset_mismatch_rejected(
    tmp_path: Path,
) -> None:
    agg = _load_agg()
    helpers = _load_helpers()
    root = resolve_experiment_root(tmp_path / "exp_host_mismatch", allow_test_tmp=True)
    batch_id = "b-host-mismatch"
    for host in ("claude", "codex", "opencode", "dsh"):
        _seed_host_tasks(
            helpers,
            root,
            batch_id,
            host,
            [LOCKED[0]],
            arms=("vanilla",) if host == "dsh" else ("vanilla", "full"),
        )
    _seed_host_tasks(
        helpers,
        root,
        batch_id,
        "dsh",
        [LOCKED[0]],
        arms=("full",),
        repeat_idx=1,
    )
    with pytest.raises(ValueError) as excinfo:
        agg.aggregate_unified_24x14_table(
            root,
            batch_id,
            pricing=_pricing(),
            strict=True,
            dev_codemod_task_ids=LOCKED,
            precomputed_external_records=_base_external_records(LOCKED),
        )
    msg = str(excinfo.value)
    assert "pair_key_set_mismatch" in msg
    assert "codemod_subset host=dsh" in msg
    assert f"task={LOCKED[0]!r}" in msg


@pytest.mark.parametrize("target_host", ["claude", "codex", "opencode", "dsh"])
def test_explicit_subset_host_same_task_missing_from_both_arms_rejected(
    tmp_path: Path, target_host: str
) -> None:
    agg = _load_agg()
    helpers = _load_helpers()
    root = resolve_experiment_root(tmp_path / f"exp_host_missing_{target_host}", allow_test_tmp=True)
    batch_id = "b-host-same-missing"
    for host in ("claude", "codex", "opencode", "dsh"):
        tasks = LOCKED[1:] if host == target_host else LOCKED
        _seed_host_tasks(helpers, root, batch_id, host, tasks)
    with pytest.raises(ValueError) as excinfo:
        agg.aggregate_unified_24x14_table(
            root,
            batch_id,
            pricing=_pricing(),
            strict=True,
            dev_codemod_task_ids=LOCKED,
            precomputed_external_records=_base_external_records(LOCKED),
        )
    msg = str(excinfo.value)
    assert "pair_key_set_mismatch" in msg
    assert f"codemod_subset host={target_host}" in msg
    assert f"task={LOCKED[0]!r}" in msg


@pytest.mark.parametrize("target_host", ["claude", "codex", "opencode", "dsh"])
def test_explicit_subset_host_same_extra_repeat_rejected(
    tmp_path: Path, target_host: str
) -> None:
    agg = _load_agg()
    helpers = _load_helpers()
    root = resolve_experiment_root(tmp_path / f"exp_host_repeat_{target_host}", allow_test_tmp=True)
    batch_id = "b-host-extra-repeat"
    for host in ("claude", "codex", "opencode", "dsh"):
        _seed_host_tasks(helpers, root, batch_id, host, LOCKED)
    _seed_host_tasks(
        helpers, root, batch_id, target_host, [LOCKED[0]], repeat_idx=1
    )
    with pytest.raises(ValueError) as excinfo:
        agg.aggregate_unified_24x14_table(
            root,
            batch_id,
            pricing=_pricing(),
            strict=True,
            dev_codemod_task_ids=LOCKED,
            precomputed_external_records=_base_external_records(LOCKED),
        )
    msg = str(excinfo.value)
    assert "pair_key_set_mismatch" in msg
    assert f"codemod_subset host={target_host}" in msg
    assert "repeat=1" in msg


def test_explicit_subset_happy_path_locks_ten_tasks_and_allows_extra_tasks(
    tmp_path: Path,
) -> None:
    agg = _load_agg()
    helpers = _load_helpers()
    root = resolve_experiment_root(tmp_path / "exp_happy", allow_test_tmp=True)
    batch_id = "b-codemod-happy"
    host_tasks = LOCKED + [EXTRA_TASKS[0]]
    for host in ("claude", "codex", "opencode", "dsh"):
        _seed_host_tasks(helpers, root, batch_id, host, host_tasks)

    supervisor_ids = LOCKED + [f"T8{i:03d}_super" for i in range(15)]
    assert len(supervisor_ids) == 25
    records = _base_external_records(LOCKED, supervisor_ids=supervisor_ids)
    table = agg.aggregate_unified_24x14_table(
        root,
        batch_id,
        pricing=_pricing(),
        strict=True,
        dev_codemod_task_ids=LOCKED,
        precomputed_external_records=records,
    )
    assert len(table["rows"]) == 24
    subset = table["paired_host_codemod_subset"]
    assert subset is not None
    assert subset["task_ids"] == LOCKED
    assert subset["task_count"] == 10
    for host in ("claude", "codex", "opencode", "dsh"):
        for arm in ("vanilla", "full"):
            row = next(
                r
                for r in subset["rows"]
                if r["framework_key"] == host and r["arm"] == arm
            )
            assert row["sample_count"] == 10
            assert row["net_total_tokens"] is not None
            assert row["net_cost_usd"] is not None
    codex_full = next(
        r
        for r in table["rows"]
        if r["framework_key"] == "codex" and r["arm"] == "full"
    )
    assert codex_full["sample_count"] == len(host_tasks)
    supervisor_row = table["rows"][3]
    assert supervisor_row["arm"] == "supervisor_agent"
    assert supervisor_row["status"] == "ok"
    assert supervisor_row["sample_count"] == 25


def test_explicit_subset_overrides_external_result_derivation(
    tmp_path: Path,
) -> None:
    agg = _load_agg()
    records = _base_external_records(LOCKED, supervisor_ids=[])
    records += [
        _ext_record("coact", arm, "T9999_extra")
        for arm in ("baseline_method", "framework_native")
    ]
    table = agg.aggregate_unified_24x14_table(
        tmp_path / "exp_derivation",
        "b-derivation",
        pricing=_pricing(),
        strict=False,
        dev_codemod_task_ids=LOCKED,
        precomputed_external_records=records,
    )
    subset = table["paired_host_codemod_subset"]
    assert subset is not None
    assert subset["task_ids"] == LOCKED
    assert "T9999_extra" not in subset["task_ids"]


def test_subset_missing_pair_prohibits_net_amounts(tmp_path: Path) -> None:
    agg = _load_agg()
    helpers = _load_helpers()
    root = resolve_experiment_root(tmp_path / "exp_missing_pair", allow_test_tmp=True)
    batch_id = "b-missing-pair"
    _seed_host_tasks(helpers, root, batch_id, "codex", LOCKED, arms=("vanilla",))
    _seed_host_tasks(helpers, root, batch_id, "codex", LOCKED[:-1], arms=("full",))
    table = agg.aggregate_unified_24x14_table(
        root,
        batch_id,
        pricing=_pricing(),
        strict=False,
        dev_codemod_task_ids=LOCKED,
    )
    subset = table["paired_host_codemod_subset"]
    assert subset is not None
    full_row = next(
        r
        for r in subset["rows"]
        if r["framework_key"] == "codex" and r["arm"] == "full"
    )
    assert full_row["sample_count"] == 9
    assert full_row["net_total_tokens"] is None
    assert full_row["net_cost_usd"] is None
    assert full_row["cost_savings_pct"] is None
    assert full_row["task_completion_rate_pct"] is None


def test_subset_timeout_counts_as_failure(tmp_path: Path) -> None:
    agg = _load_agg()
    helpers = _load_helpers()
    root = resolve_experiment_root(tmp_path / "exp_timeout", allow_test_tmp=True)
    batch_id = "b-subset-timeout"
    _seed_host_tasks(
        helpers,
        root,
        batch_id,
        "codex",
        LOCKED,
        timed_out_task=LOCKED[0],
    )
    table = agg.aggregate_unified_24x14_table(
        root,
        batch_id,
        pricing=_pricing(),
        strict=False,
        dev_codemod_task_ids=LOCKED,
    )
    subset = table["paired_host_codemod_subset"]
    assert subset is not None
    full_row = next(
        r
        for r in subset["rows"]
        if r["framework_key"] == "codex" and r["arm"] == "full"
    )
    assert full_row["sample_count"] == 10
    assert full_row["task_completion_rate_pct"] == pytest.approx(90.0)


def test_cli_codemod_subset_json_reads_only_locked_key_and_passes_through(
    tmp_path: Path,
) -> None:
    drill = _load_module(DRILL_PATH, "rq4_stage25_drill_cli")
    root = tmp_path / "exp_cli"
    root.mkdir(parents=True)
    captured: dict = {}

    class _FakeAgg:
        @staticmethod
        def aggregate_unified_24x14_table(*args, **kwargs):
            captured.update(kwargs)
            return {"rows": []}

        @staticmethod
        def render_unified_24x14_markdown(table):
            return "md"

        @staticmethod
        def write_unified_24x14_csv(table, path):
            path.write_text("csv", encoding="utf-8")

    drill.resolve_experiment_root = lambda *a, **k: root
    drill.load_pricing_table = lambda p: object()
    drill.recompute_batch = lambda *a, **k: {
        "runs": [],
        "external_baseline_records": None,
    }
    drill._load_sibling = lambda *a, **k: _FakeAgg

    subset_path = tmp_path / "codemod_subset.json"
    subset_path.write_text(
        json.dumps(
            {
                "dev_codemod_task_ids": LOCKED,
                "task_ids": ["WRONG_KEY_MUST_NOT_BE_READ"],
                "official_task_ids": ["OFFICIAL_MUST_NOT_BE_READ"],
            }
        ),
        encoding="utf-8",
    )
    rc = drill.main(
        [
            "--root",
            str(root),
            "--allow-test-tmp",
            "--batch-id",
            "b-cli",
            "--pricing",
            str(tmp_path / "pricing.json"),
            "--strict",
            "--unified-table",
            "--codemod-subset-json",
            str(subset_path),
        ]
    )
    assert rc == 0
    assert captured["dev_codemod_task_ids"] == LOCKED
    assert "WRONG_KEY_MUST_NOT_BE_READ" not in json.dumps(captured, default=str)
    assert "OFFICIAL_MUST_NOT_BE_READ" not in json.dumps(captured, default=str)

    missing_path = tmp_path / "missing_key.json"
    missing_path.write_text(json.dumps({"task_ids": LOCKED}), encoding="utf-8")
    with pytest.raises(ValueError, match="dev_codemod_task_ids"):
        drill.main(
            [
                "--root",
                str(root),
                "--allow-test-tmp",
                "--batch-id",
                "b-cli",
                "--pricing",
                str(tmp_path / "pricing.json"),
                "--strict",
                "--unified-table",
                "--codemod-subset-json",
                str(missing_path),
            ]
        )
