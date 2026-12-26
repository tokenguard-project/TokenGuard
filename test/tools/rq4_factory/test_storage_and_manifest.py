"""Contract tests for WS3-C1: storage_layout and manifest_schema (M-17, P-1/Q3)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
FACTORY_DIR = REPO_ROOT / "tools" / "rq4-factory"
if str(FACTORY_DIR) not in sys.path:
    sys.path.insert(0, str(FACTORY_DIR))

import manifest_schema  # noqa: E402
import storage_layout  # noqa: E402


def test_rejects_c_and_d_drive_for_production_root() -> None:
    for bad in (r"C:\tmp\rq4", r"D:\tmp\rq4", r"C:\rq4-experiments"):
        with pytest.raises(storage_layout.StoragePolicyError):
            storage_layout.resolve_experiment_root(bad)


def test_rejects_git_repo_and_traversal_escape(tmp_path: Path) -> None:
    git_repo = tmp_path / "repo"
    (git_repo / ".git").mkdir(parents=True)
    inside = git_repo / "sub"
    inside.mkdir()
    with pytest.raises(storage_layout.StoragePolicyError):
        storage_layout.resolve_experiment_root(inside, allow_test_tmp=True)

    with pytest.raises(storage_layout.StoragePolicyError):
        storage_layout.run_artifact_paths(
            tmp_path,
            batch_id="../escape",
            task_id="T0017",
            host="claude",
            arm="full",
            repeat_idx=0,
            run_id="run1",
        )


def test_env_or_cli_cannot_inject_test_bypass(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RQ4_ALLOW_TEST_TMP", "1")
    with pytest.raises(storage_layout.StoragePolicyError):
        storage_layout.resolve_experiment_root(r"C:\rq4-experiments")


def test_disk_headroom_blocks_dispatch_below_50gib_floor(tmp_path: Path) -> None:
    gib = 1024**3
    fake_usage = (500 * gib, 430 * gib, 70 * gib)
    with patch("shutil.disk_usage", return_value=fake_usage):
        ok = storage_layout.check_disk_headroom(
            tmp_path,
            reserved_inflight_bytes=10 * gib,
            next_block_bytes=10 * gib,
        )
        assert ok.allowed is True
        assert ok.available_after_dispatch == 50 * gib

        blocked = storage_layout.check_disk_headroom(
            tmp_path,
            reserved_inflight_bytes=10 * gib,
            next_block_bytes=10 * gib + 1,
        )
        assert blocked.allowed is False
        with pytest.raises(storage_layout.StoragePolicyError):
            storage_layout.require_disk_headroom(
                tmp_path,
                reserved_inflight_bytes=10 * gib,
                next_block_bytes=10 * gib + 1,
            )


def test_atomic_disk_reservation_prevents_double_dispatch(tmp_path: Path) -> None:
    gib = 1024**3
    root = storage_layout.resolve_experiment_root(tmp_path / "exp", allow_test_tmp=True)
    storage_layout.ensure_experiment_tree(root)
    fake_usage = (500 * gib, 440 * gib, 60 * gib)
    with patch("shutil.disk_usage", return_value=fake_usage):
        r1 = storage_layout.reserve_disk_budget(root, "blk-1", 6 * gib)
        assert r1.bytes_reserved == 6 * gib
        assert storage_layout.outstanding_reserved_bytes(root) == 6 * gib
        with pytest.raises(storage_layout.StoragePolicyError):
            storage_layout.reserve_disk_budget(root, "blk-2", 5 * gib)
        storage_layout.release_disk_budget(root, "blk-1")
        assert storage_layout.outstanding_reserved_bytes(root) == 0


def test_m17_unified_run_and_task_paths(tmp_path: Path) -> None:
    root = storage_layout.resolve_experiment_root(tmp_path / "exp", allow_test_tmp=True)
    tree = storage_layout.ensure_experiment_tree(root)
    assert tree.pinned_manifest_path == root / "pinned-harnesses" / "pinned_manifest.json"
    assert tree.allocations_dir == root / "registry" / "allocations"
    assert tree.pricing_dir == root / "registry" / "pricing"

    run_paths = storage_layout.run_artifact_paths(
        root,
        batch_id="b1",
        task_id="T0017",
        host="opencode",
        arm="full",
        repeat_idx=1,
        run_id="r01",
    )
    assert run_paths.telemetry_dir / "physical_requests.jsonl" == run_paths.physical_requests_path
    assert run_paths.telemetry_dir / "run_metadata.json" == run_paths.run_metadata_path
    assert run_paths.telemetry_dir / "receipts.sqlite3" == run_paths.receipts_sqlite_path
    assert run_paths.judge_dir / "verdict.json" == run_paths.verdict_path
    assert run_paths.run_dir / "seal_manifest.json" == run_paths.seal_manifest_path


def test_judge_verdict_allows_rubric_only_with_billing_available_and_objective_na() -> None:
    verdict = manifest_schema.JudgeVerdict(
        billing_available=True,
        objective_status="na",
        rubric_passed=True,
        similarity_score=0.91,
        prohibition_violated=False,
        prohibition_violation_count=0,
        binary_completed=True,
        judge_digest="a" * 64,
        completed=True,
        failure_category="none",
    )
    payload = verdict.to_dict()
    manifest_schema.validate_json_artifact(payload, "verdict")
    assert payload["objective_status"] == "na"
    assert payload["binary_completed"] is True


def test_judge_verdict_rejects_prohibition_violated_with_binary_completed_true() -> None:
    with pytest.raises(manifest_schema.ManifestValidationError):
        manifest_schema.JudgeVerdict(
            billing_available=True,
            objective_status="pass",
            rubric_passed=None,
            similarity_score=None,
            prohibition_violated=True,
            prohibition_violation_count=1,
            binary_completed=True,
            judge_digest="b" * 64,
        )


def test_w0_manifest_rejects_unknown_origin_mode_or_synthetic_batch() -> None:
    base = {
        "task_id": "T0017",
        "origin_mode": "exact",
        "source_batch": "benchmark_498",
        "initial_r_task_big": "代码类",
        "initial_r_task_sub": "缺陷修复",
        "prohibitions": [],
        "w0_tree_sha256": "c" * 64,
        "source_repo": "FCulig/fight-ai",
        "source_repo_public_reachable": True,
        "exact_origin_recovered": True,
    }
    manifest_schema.validate_json_artifact(base, "w0")

    for field, bad_val in (
        ("origin_mode", "fabricated"),
        ("source_batch", "synthetic"),
        ("source_batch", "prospective_new_project"),
    ):
        bad = dict(base)
        bad[field] = bad_val
        with pytest.raises(manifest_schema.ManifestValidationError):
            manifest_schema.validate_json_artifact(bad, "w0")


def test_rejects_fake_booleans_and_non_finite_floats() -> None:
    bad_verdict = {
        "billing_available": 1,
        "objective_status": "pass",
        "rubric_passed": None,
        "similarity_score": 0.5,
        "prohibition_violated": False,
        "prohibition_violation_count": 0,
        "binary_completed": True,
        "judge_digest": "d" * 64,
        "completed": True,
        "failure_category": "none",
    }
    with pytest.raises(manifest_schema.ManifestValidationError):
        manifest_schema.validate_json_artifact(bad_verdict, "verdict")

    bad_count = dict(bad_verdict, billing_available=True, prohibition_violation_count=True)
    with pytest.raises(manifest_schema.ManifestValidationError):
        manifest_schema.validate_json_artifact(bad_count, "verdict")

    bad_nan = dict(bad_verdict, billing_available=True, similarity_score=float("nan"))
    with pytest.raises(manifest_schema.ManifestValidationError):
        manifest_schema.validate_json_artifact(bad_nan, "verdict")


def test_judge_verdict_enforces_bidirectional_completion_invariants() -> None:
    """HF-05: enforce P-1/N-7 positive & negative invariants on JudgeVerdict."""

    base = {
        "billing_available": True,
        "objective_status": "fail",
        "rubric_passed": None,
        "similarity_score": None,
        "prohibition_violated": False,
        "prohibition_violation_count": 0,
        "binary_completed": False,
        "judge_digest": "e" * 64,
        "completed": True,
        "failure_category": "objective_fail",
    }

    # 1. Valid timeout_or_budget and empty_or_no_artifact: completed=True, binary_completed=False
    for cat in ("timeout_or_budget", "empty_or_no_artifact"):
        ok = manifest_schema.JudgeVerdict(**dict(base, failure_category=cat))
        assert ok.completed is True and ok.binary_completed is False
        for bad_bin in (True, None):
            with pytest.raises(manifest_schema.ManifestValidationError):
                manifest_schema.JudgeVerdict(
                    **dict(base, failure_category=cat, binary_completed=bad_bin)
                )
        with pytest.raises(manifest_schema.ManifestValidationError):
            manifest_schema.JudgeVerdict(
                **dict(base, failure_category=cat, completed=False, binary_completed=False)
            )

    # 2. failure_category != "none" forbids binary_completed=True
    for cat in (
        "infra_failure",
        "timeout_or_budget",
        "objective_fail",
        "rubric_fail",
        "empty_or_no_artifact",
        "judge_unavailable",
    ):
        with pytest.raises(manifest_schema.ManifestValidationError):
            manifest_schema.JudgeVerdict(
                **dict(base, failure_category=cat, binary_completed=True)
            )

    # 3. infra_failure requires completed=False; completed=True is rejected
    infra_ok = manifest_schema.JudgeVerdict(
        **dict(base, completed=False, failure_category="infra_failure", binary_completed=None)
    )
    assert infra_ok.completed is False and infra_ok.binary_completed is None
    with pytest.raises(manifest_schema.ManifestValidationError):
        manifest_schema.JudgeVerdict(
            **dict(base, completed=True, failure_category="infra_failure", binary_completed=False)
        )

    # 4. binary_completed=None is ONLY allowed for judge_unavailable or infra_failure (completed=False)
    unavail_ok = manifest_schema.JudgeVerdict(
        **dict(
            base,
            objective_status="unknown",
            completed=True,
            failure_category="judge_unavailable",
            binary_completed=None,
        )
    )
    assert unavail_ok.binary_completed is None
    for cat in ("none", "objective_fail", "rubric_fail", "timeout_or_budget", "empty_or_no_artifact"):
        with pytest.raises(manifest_schema.ManifestValidationError):
            manifest_schema.JudgeVerdict(
                **dict(base, failure_category=cat, binary_completed=None)
            )
