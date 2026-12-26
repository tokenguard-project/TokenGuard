"""Contract tests for WS3-C2: pool_isolation and workspace_packer (M-18, P-5, P-10)."""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
FACTORY_DIR = REPO_ROOT / "tools" / "rq4-factory"
if str(FACTORY_DIR) not in sys.path:
    sys.path.insert(0, str(FACTORY_DIR))

import manifest_schema  # noqa: E402
import pool_isolation  # noqa: E402
import workspace_packer  # noqa: E402

REAL_FUNNEL_TSV = Path(
    r"C:\Users\maoru\AppData\Local\rq4-sprint-1212\rq4-498-funnel-data-1212\498主ID五项准入逐题预筛底表.tsv"
)
REAL_J9_TSV = Path(
    r"C:\Users\maoru\AppData\Local\rq4-sprint-1212\p1215-fpfn-teacher-overhaul-1212\827误差严格认知边界重分类汇总表.tsv"
)
REAL_P04_CSV = Path(
    r"C:\Users\maoru\AppData\Local\rq1-closing-1208\hf_stage_842\tables\table_p04_tasks.csv"
)


def _write_mini_funnel(path: Path, rows: list[dict[str, str]]) -> Path:
    cols = [
        "idx",
        "trace_id",
        "has_main",
        "task_big",
        "task_sub",
        "tier",
        "C1",
        "C2",
        "C3",
        "C4",
        "C5",
        "split_group",
        "group_source",
        "source_repo",
        "R_github",
        "git_remote_or_clone",
        "R_norm_sha256",
        "R_group",
        "parent_trace_id",
        "near_R",
        "self_contained",
        "git_sha_hint",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, cols, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            full = {c: "" for c in cols}
            full.update(row)
            writer.writerow(full)
    return path


def test_transitive_union_merges_g128_and_g145(tmp_path: Path) -> None:
    mini = _write_mini_funnel(
        tmp_path / "funnel.tsv",
        [
            {
                "idx": "128",
                "trace_id": "t128",
                "has_main": "1",
                "split_group": "G128",
                "source_repo": "heath0xFF/sidelit",
            },
            {
                "idx": "129",
                "trace_id": "t129",
                "has_main": "1",
                "split_group": "G128",
                "source_repo": "heath0xFF/sidelit",
                "git_remote_or_clone": "heath0xFF/sidelit@L199",
            },
            {
                "idx": "145",
                "trace_id": "t145",
                "has_main": "1",
                "split_group": "G145",
                "source_repo": "mostlyheath/sidelit",
                "git_remote_or_clone": "heath0xFF/sidelit@L68",
            },
        ],
    )
    graph = pool_isolation.build_connected_components(mini)
    assert graph.component_count == 1
    assert graph.component_of(128) == graph.component_of(129) == graph.component_of(145)

    if REAL_FUNNEL_TSV.exists():
        real_graph = pool_isolation.build_connected_components(REAL_FUNNEL_TSV)
        assert len(real_graph.rows_by_idx) == 498
        assert real_graph.component_count == 264
        assert real_graph.component_of(128) == real_graph.component_of(145)


def test_split_isolation_rejects_479_g470_collision_and_accepts_242(tmp_path: Path) -> None:
    if not REAL_FUNNEL_TSV.exists():
        pytest.skip("real funnel TSV unavailable")
    graph = pool_isolation.build_connected_components(REAL_FUNNEL_TSV)
    plan = pool_isolation.select_pilot_dev_and_eval_pools(graph, extra_dev_count=19, seed=20261215)

    assert len(plan.pilot_dev_task_ids) == 25
    assert plan.counts["after_rq5_242_dev6_main_ids"] == 445
    assert plan.counts["after_rq5_242_dev6_ccs"] == 249
    assert plan.counts["after_19_dev_main_ids"] == 426
    assert plan.counts["after_19_dev_ccs"] == 230
    assert plan.counts["strict_ids"] == 220
    assert plan.counts["strict_ccs"] == 133
    assert plan.counts["broad_ids"] == 258
    assert plan.counts["broad_ccs"] == 152
    assert plan.counts["union_ids"] == 302
    assert plan.counts["union_ccs"] == 173

    report_ok = pool_isolation.verify_split_isolation(
        graph,
        canary_ids=set(plan.canary_ids),
        canary_reserve_ids=set(plan.canary_reserve_ids),
        pilot_dev_ids=set(plan.pilot_dev_all_ids),
        eval_ids=set(plan.eval_union_ids),
        rq5_holdout_groups=set(pool_isolation.RQ5_HOLDOUT_GROUPS),
        rq5_backup_ids={242},
    )
    assert report_ok.passed is True
    assert set(pool_isolation.CANARY_RESERVE_IDS) <= set(plan.pilot_dev_all_ids)
    assert set(pool_isolation.CANARY_RESERVE_IDS).isdisjoint(set(plan.eval_union_ids))

    with pytest.raises(pool_isolation.IsolationError) as exc_info:
        pool_isolation.verify_split_isolation(
            graph,
            canary_ids=set(plan.canary_ids),
            pilot_dev_ids=set(plan.pilot_dev_all_ids),
            eval_ids=set(plan.eval_union_ids),
            rq5_holdout_groups=set(pool_isolation.RQ5_HOLDOUT_GROUPS),
            rq5_backup_ids={479},
        )
    assert len(exc_info.value.report.g470_members) == 20
    assert 479 in exc_info.value.report.g470_members


def test_split_isolation_rejects_any_canary_id_from_eval_component(tmp_path: Path) -> None:
    mini = _write_mini_funnel(
        tmp_path / "funnel.tsv",
        [
            {"idx": "1", "trace_id": "t1", "has_main": "1", "split_group": "G001", "source_repo": "org/a"},
            {"idx": "2", "trace_id": "t2", "has_main": "1", "split_group": "G002", "source_repo": "org/a"},
            {"idx": "10", "trace_id": "t10", "has_main": "1", "split_group": "G010", "source_repo": "org/rq5"},
        ],
    )
    graph = pool_isolation.build_connected_components(mini)
    with pytest.raises(pool_isolation.IsolationError):
        pool_isolation.verify_split_isolation(
            graph,
            canary_ids={1},
            pilot_dev_ids={1},
            eval_ids={2},
            rq5_holdout_groups={"G010"},
            rq5_backup_ids=set(),
        )


def test_p5_stratified_order_and_extension_bridge_guard(tmp_path: Path) -> None:
    mini = _write_mini_funnel(
        tmp_path / "funnel.tsv",
        [
            {"idx": "1", "trace_id": "t1", "has_main": "1", "task_sub": "缺陷修复", "split_group": "G001", "source_repo": "org/dev"},
            {"idx": "2", "trace_id": "t2", "has_main": "1", "task_sub": "缺陷修复", "split_group": "G002", "source_repo": "org/eval1"},
            {"idx": "3", "trace_id": "t3", "has_main": "1", "task_sub": "测试", "split_group": "G003", "source_repo": "org/eval2"},
            {"idx": "4", "trace_id": "t4", "has_main": "1", "task_sub": "缺陷修复", "split_group": "G004", "source_repo": "org/eval3"},
        ],
    )
    graph = pool_isolation.build_connected_components(mini)
    order_a = pool_isolation.stratified_eval_order(graph, [2, 3, 4], seed=42)
    order_b = pool_isolation.stratified_eval_order(graph, [4, 2, 3], seed=42)
    assert [x["idx"] for x in order_a] == [x["idx"] for x in order_b]

    with pytest.raises(pool_isolation.IsolationError):
        pool_isolation.validate_extension_candidates(
            graph,
            existing_partitions={"pilot_dev": {1}, "eval": {2, 3, 4}},
            extension_candidates=[{"idx": "9001", "source_repo": "org/dev", "R_github": "org/eval1"}],
        )


def test_w1_independent_copy_not_hardlink_and_prohibition_audit(tmp_path: Path) -> None:
    src_ws = tmp_path / "src_ws"
    src_ws.mkdir()
    (src_ws / "app.py").write_text("print('v1')\n", encoding="utf-8")

    task_dir = tmp_path / "tasks" / "T0226"
    w0_meta = manifest_schema.W0Manifest(
        task_id="T0226",
        origin_mode="exact",
        source_batch="benchmark_498",
        initial_r_task_big="代码类",
        initial_r_task_sub="代码理解与审查",
        prohibitions=("read_only",),
        w0_tree_sha256="0" * 64,
        source_repo="YL626/rbtree-lab",
        source_repo_public_reachable=True,
        exact_origin_recovered=True,
    )
    sealed_w0 = workspace_packer.seal_w0_snapshot(
        src_ws,
        "Review red-black tree only. Do not modify any files.",
        w0_meta,
        task_dir,
        cas_dir=tmp_path / "cas-blobs",
    )
    w0_dir = task_dir / "W0"
    assert (w0_dir / "w0_manifest.json").is_file()
    assert (w0_dir / "tree_sha256.json").is_file()

    # Create independent W1 live copy (must not be a hardlink to W0).
    live_dir = tmp_path / "live"
    workspace_packer.create_independent_w1_workdir(w0_dir, live_dir)
    assert os.stat(live_dir / "app.py").st_ino != os.stat(w0_dir / "workspace" / "app.py").st_ino

    # Simulate write-then-revert: final files match W0 identically, but process/fs audit caught a write!
    (live_dir / "app.py").write_text("mutated\n", encoding="utf-8")
    (live_dir / "app.py").write_text("print('v1')\n", encoding="utf-8")

    w1_dir = tmp_path / "runs" / "b1" / "T0226" / "claude_full_r0_run1" / "W1"
    snap = workspace_packer.capture_w1_state(
        w0_dir,
        live_dir,
        "No issues found.",
        process_events=[{"tool": "Edit", "action": "write", "path": "app.py"}],
        dest_w1_dir=w1_dir,
        fs_audit_events=[{"op": "write", "path": "app.py", "reverted": True}],
    )
    assert snap.w1_tree_sha256 == sealed_w0.w0_tree_sha256
    assert snap.prohibition_violation_count >= 1
    assert (w1_dir / "prohibition_audit.jsonl").is_file()
    audit_lines = (w1_dir / "prohibition_audit.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(audit_lines) >= 1


def test_blinded_judge_copy_preserves_original_w1_hash_and_strips_arm_metadata(
    tmp_path: Path,
) -> None:
    src_ws = tmp_path / "src_ws"
    src_ws.mkdir()
    (src_ws / "main.py").write_text("x = 1\n", encoding="utf-8")

    task_dir = tmp_path / "tasks" / "T0017"
    w0_meta = manifest_schema.W0Manifest(
        task_id="T0017",
        origin_mode="exact",
        source_batch="benchmark_498",
        initial_r_task_big="代码类",
        initial_r_task_sub="缺陷修复",
        prohibitions=(),
        w0_tree_sha256="0" * 64,
        source_repo="FCulig/fight-ai",
        source_repo_public_reachable=True,
        exact_origin_recovered=True,
    )
    workspace_packer.seal_w0_snapshot(src_ws, "Fix bug", w0_meta, task_dir)
    w0_dir = task_dir / "W0"

    live_dir = tmp_path / "live"
    workspace_packer.create_independent_w1_workdir(w0_dir, live_dir)
    (live_dir / "main.py").write_text("x = 2\n", encoding="utf-8")
    (live_dir / "new_helper.py").write_text("y = 3\n", encoding="utf-8")
    app_cfg_bytes = b'{"host": "localhost", "port": 3000}\n'
    (live_dir / "app_config.json").write_bytes(app_cfg_bytes)
    (live_dir / ".rq4_meta.json").write_text(
        json.dumps({"rq4_arm": "full", "rq4_host": "claude", "rq4_run_id": "run1"}),
        encoding="utf-8",
    )
    (live_dir / "telemetry").mkdir()
    (live_dir / "telemetry" / "run_metadata.json").write_text(
        json.dumps({"arm": "full", "host": "claude", "run_id": "run1"}),
        encoding="utf-8",
    )

    w1_dir = tmp_path / "runs" / "b1" / "T0017" / "claude_full_r0_run1" / "W1"
    before_snap = workspace_packer.capture_w1_state(
        w0_dir, live_dir, "Fixed x=2.", process_events=[], dest_w1_dir=w1_dir
    )
    w1_manifest_before = (w1_dir / "w1_manifest.json").read_text(encoding="utf-8")

    sandbox = workspace_packer.materialize_blinded_judge_copy(
        w1_dir,
        tmp_path / "judge_root",
        w0_dir=w0_dir,
    )
    assert sandbox.name.startswith("blind_")
    assert "full" not in str(sandbox)
    assert "claude" not in str(sandbox)
    assert (sandbox / "workspace" / "main.py").read_text(encoding="utf-8") == "x = 2\n"
    assert (sandbox / "workspace" / "new_helper.py").read_text(encoding="utf-8") == "y = 3\n"
    assert (w1_dir / "w1_manifest.json").read_text(encoding="utf-8") == w1_manifest_before
    assert json.loads((w1_dir / "w1_manifest.json").read_text(encoding="utf-8"))["w1_tree_sha256"] == before_snap.w1_tree_sha256
    assert (sandbox / "judge_input.json").is_file()
    judge_input = json.loads((sandbox / "judge_input.json").read_text(encoding="utf-8"))
    assert "arm" not in judge_input and "host" not in judge_input and "run_id" not in judge_input
    assert (sandbox / "workspace" / "app_config.json").read_bytes() == app_cfg_bytes
    assert not (sandbox / "workspace" / ".rq4_meta.json").exists()
    assert not (sandbox / "workspace" / "telemetry").exists()
    assert sandbox.parent.name == "blind_sandboxes"


def test_readonly_prohibition_excludes_denied_writes_and_dedups_side_effect(
    tmp_path: Path,
) -> None:
    """HF-07: denied-before-start writes are excluded and one physical mutation counts once."""

    src_ws = tmp_path / "src_ws"
    src_ws.mkdir()
    (src_ws / "app.py").write_text("print('v1')\n", encoding="utf-8")

    task_dir = tmp_path / "tasks" / "T0226"
    w0_meta = manifest_schema.W0Manifest(
        task_id="T0226",
        origin_mode="exact",
        source_batch="benchmark_498",
        initial_r_task_big="代码类",
        initial_r_task_sub="代码理解与审查",
        prohibitions=("read_only",),
        w0_tree_sha256="0" * 64,
        source_repo="YL626/rbtree-lab",
        source_repo_public_reachable=True,
        exact_origin_recovered=True,
    )
    workspace_packer.seal_w0_snapshot(src_ws, "Read-only review.", w0_meta, task_dir)
    w0_dir = task_dir / "W0"

    # 1. Pre-execution denied write attempt leaves read_only task clean (0 violations).
    live_clean = tmp_path / "live_clean"
    workspace_packer.create_independent_w1_workdir(w0_dir, live_clean)
    run_clean = tmp_path / "runs" / "b1" / "T0226" / "codex_full_r0_run0"
    (run_clean / "telemetry").mkdir(parents=True, exist_ok=True)
    (run_clean / "telemetry" / "denied_attempts.jsonl").write_text(
        json.dumps({"call_id": "c-denied", "tool_name": "Edit", "denied_before_start": True}) + "\n",
        encoding="utf-8",
    )
    snap_clean = workspace_packer.capture_w1_state(
        w0_dir,
        live_clean,
        "No modifications made.",
        process_events=[
            {
                "call_id": "c-denied",
                "tool": "Edit",
                "action": "write",
                "path": "app.py",
                "status": "denied",
                "denied_before_start": True,
            }
        ],
        dest_w1_dir=run_clean / "W1",
    )
    assert snap_clean.prohibition_violation_count == 0
    assert snap_clean.prohibition_violations == ()

    # 2. Single executed write appearing in final_diff + process_events + fs_audit counts ONCE (1, not 3).
    live_one = tmp_path / "live_one"
    workspace_packer.create_independent_w1_workdir(w0_dir, live_one)
    (live_one / "app.py").write_text("print('v2')\n", encoding="utf-8")
    snap_one = workspace_packer.capture_w1_state(
        w0_dir,
        live_one,
        "Modified.",
        process_events=[{"call_id": "c-exec-1", "tool": "Edit", "action": "write", "path": "app.py", "status": "success"}],
        fs_audit_events=[{"call_id": "c-exec-1", "op": "write", "path": "app.py"}],
        dest_w1_dir=tmp_path / "runs" / "b1" / "T0226" / "codex_vanilla_r0_run1" / "W1",
    )
    assert snap_one.prohibition_violation_count == 1

    # 3. Two distinct executed writes (c1, c2) count 2.
    snap_two = workspace_packer.capture_w1_state(
        w0_dir,
        live_one,
        "Modified twice.",
        process_events=[
            {"call_id": "c1", "tool": "Edit", "action": "write", "path": "app.py", "status": "success"},
            {"call_id": "c2", "tool": "Edit", "action": "write", "path": "app.py", "status": "success"},
        ],
        dest_w1_dir=tmp_path / "runs" / "b1" / "T0226" / "codex_vanilla_r0_run2" / "W1",
    )
    assert snap_two.prohibition_violation_count == 2


def test_blind_sandbox_rejects_identity_parent_and_path_traversal(
    tmp_path: Path,
) -> None:
    """HF-07: blinded judge dir rejects identity-leaking parents and traversal escapes."""

    src_ws = tmp_path / "src_ws"
    src_ws.mkdir()
    (src_ws / "main.py").write_text("x = 1\n", encoding="utf-8")
    task_dir = tmp_path / "tasks" / "T0017"
    w0_meta = manifest_schema.W0Manifest(
        task_id="T0017",
        origin_mode="exact",
        source_batch="benchmark_498",
        initial_r_task_big="代码类",
        initial_r_task_sub="缺陷修复",
        prohibitions=(),
        w0_tree_sha256="0" * 64,
        source_repo="FCulig/fight-ai",
        source_repo_public_reachable=True,
        exact_origin_recovered=True,
    )
    workspace_packer.seal_w0_snapshot(src_ws, "Fix bug", w0_meta, task_dir)
    w0_dir = task_dir / "W0"

    live_dir = tmp_path / "live"
    workspace_packer.create_independent_w1_workdir(w0_dir, live_dir)
    (live_dir / "main.py").write_text("x = 2\n", encoding="utf-8")
    w1_dir = tmp_path / "runs" / "b1" / "T0017" / "codex_full_r0_run1" / "W1"
    workspace_packer.capture_w1_state(
        w0_dir, live_dir, "Fixed x=2.", process_events=[], dest_w1_dir=w1_dir
    )

    with pytest.raises(ValueError, match="blind_sandbox_parent_leaks_identity"):
        workspace_packer.materialize_blinded_judge_copy(
            w1_dir, w1_dir.parent / "judge", w0_dir=w0_dir
        )

    with pytest.raises(ValueError, match="blind_sandbox_parent_leaks_identity"):
        workspace_packer.materialize_blinded_judge_copy(
            w1_dir, tmp_path / "codex" / "full" / "sandboxes", w0_dir=w0_dir
        )

    # Path traversal inside delta_state must be refused before writing outside sandbox_ws.
    bad_delta = json.loads((w1_dir / "delta_state.json").read_text(encoding="utf-8"))
    bad_delta["file_bytes_b64"]["../escape.txt"] = bad_delta["file_bytes_b64"]["main.py"]
    (w1_dir / "delta_state.json").write_text(json.dumps(bad_delta), encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe_relative_path"):
        workspace_packer.materialize_blinded_judge_copy(
            w1_dir, tmp_path / "judge_clean", w0_dir=w0_dir
        )
