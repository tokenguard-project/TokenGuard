"""Tests for unified E:-drive storage layout and 50 GiB atomic headroom (M-17 / WS2-10)."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pytest

from src.harness.experiment_storage import (
    DEFAULT_EXPERIMENT_ROOT,
    DEFAULT_MIN_FREE_BYTES,
    StoragePolicyError,
    append_jsonl_row,
    check_disk_headroom,
    ensure_experiment_tree,
    offline_recompute_paths,
    outstanding_reserved_bytes,
    release_disk_budget,
    require_disk_headroom,
    reserve_disk_budget,
    resolve_experiment_root,
    run_artifact_paths,
    task_artifact_paths,
    validate_storage_root,
)


def test_default_constants_and_e_drive_root_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert DEFAULT_EXPERIMENT_ROOT == Path(r"E:\rq4-experiments")
    assert DEFAULT_MIN_FREE_BYTES == 50 * 1024**3

    with pytest.raises(StoragePolicyError, match="forbidden_drive"):
        resolve_experiment_root(r"C:\rq4-experiments", allow_test_tmp=False)
    with pytest.raises(StoragePolicyError, match="forbidden_drive"):
        resolve_experiment_root(r"\\server\share\rq4", allow_test_tmp=False)
    with pytest.raises(StoragePolicyError, match="invalid_path"):
        resolve_experiment_root("relative/path", allow_test_tmp=True)
    with pytest.raises(StoragePolicyError, match="path_traversal"):
        resolve_experiment_root(str(tmp_path / ".." / "escape"), allow_test_tmp=True)

    git_dir = tmp_path / "repo"
    (git_dir / ".git").mkdir(parents=True)
    with pytest.raises(StoragePolicyError, match="disallowed_git_repo"):
        resolve_experiment_root(git_dir / "exp", allow_test_tmp=True)

    monkeypatch.setenv("RQ4_EXPERIMENT_ROOT", r"D:\wrong-root")
    with pytest.raises(StoragePolicyError, match="forbidden_drive"):
        resolve_experiment_root(allow_test_tmp=False)

    resolved_tmp = resolve_experiment_root(tmp_path / "exp", allow_test_tmp=True)
    assert resolved_tmp == (tmp_path / "exp").resolve(strict=False)

    # validate_storage_root shares the disallowed error text required by WS34 wrapper.
    with pytest.raises(StoragePolicyError, match="disallowed"):
        validate_storage_root(r"D:\wrong-root", allow_non_e_for_tests=False)


def test_validate_storage_root_rejects_reparse_point_when_possible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target"
    target.mkdir()
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == target)
    with pytest.raises(StoragePolicyError, match="forbidden_reparse_point"):
        resolve_experiment_root(target / "child", allow_test_tmp=False)


def test_ensure_experiment_tree_and_m17_artifact_paths(tmp_path: Path) -> None:
    root = resolve_experiment_root(tmp_path / "exp", allow_test_tmp=True)
    tree = ensure_experiment_tree(root)
    assert tree.pinned_harnesses_dir.is_dir()
    assert tree.allocations_dir.is_dir()
    assert tree.pricing_dir.is_dir()
    assert tree.tasks_dir.is_dir()
    assert tree.runs_dir.is_dir()
    assert tree.offline_recompute_dir.is_dir()

    tpaths = task_artifact_paths(root, "T0001_demo")
    assert tpaths.w0_dir == root / "tasks" / "T0001_demo" / "W0"
    assert tpaths.prompt_r_path == tpaths.w0_dir / "prompt_R.md"
    assert tpaths.judge_spec_path == root / "tasks" / "T0001_demo" / "judge_pkg" / "judge_spec.json"

    rpaths = run_artifact_paths(
        root, "batch-1", "T0001_demo", "codex", "full", 0, "run-xyz"
    )
    expected_run = root / "runs" / "batch-1" / "T0001_demo" / "codex_full_r0_run-xyz"
    assert rpaths.run_dir == expected_run
    assert rpaths.receipts_sqlite_path == expected_run / "telemetry" / "receipts.sqlite3"
    assert rpaths.receipts_jsonl_path == expected_run / "telemetry" / "receipts.jsonl"
    assert rpaths.audit_jsonl_path == expected_run / "telemetry" / "audit.jsonl"
    assert rpaths.events_jsonl_path == expected_run / "telemetry" / "events.jsonl"
    assert rpaths.denied_attempts_jsonl_path == expected_run / "telemetry" / "denied_attempts.jsonl"
    assert rpaths.physical_requests_path == expected_run / "telemetry" / "physical_requests.jsonl"
    assert rpaths.timing_spans_jsonl_path == expected_run / "telemetry" / "timing_spans.jsonl"
    assert rpaths.semantic_evidence_jsonl_path == expected_run / "telemetry" / "semantic_evidence.jsonl"
    assert rpaths.run_metadata_path == expected_run / "telemetry" / "run_metadata.json"
    assert rpaths.verdict_path == expected_run / "J" / "verdict.json"
    assert rpaths.seal_manifest_path == expected_run / "seal_manifest.json"

    opaths = offline_recompute_paths(root, "batch-1", "run-xyz")
    assert opaths.shadow_rescan_path == root / "offline-recompute" / "batch-1" / "run-xyz" / "shadow_rescan.json"
    assert opaths.recompute_report_path == root / "offline-recompute" / "batch-1" / "run-xyz" / "recompute_report.json"

    with pytest.raises(StoragePolicyError, match="invalid_path_segment"):
        run_artifact_paths(root, "../bad", "t", "codex", "full", 0, "r1")
    with pytest.raises(StoragePolicyError, match="invalid_repeat_idx"):
        run_artifact_paths(root, "b1", "t", "codex", "full", True, "r1")  # type: ignore[arg-type]


def test_atomic_50gib_headroom_reservations_prevent_oversubscription(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = resolve_experiment_root(tmp_path / "exp", allow_test_tmp=True)
    ensure_experiment_tree(root)

    # Simulate 60 GiB free on disk -> with 50 GiB floor, at most 10 GiB may be reserved.
    gib = 1024**3
    monkeypatch.setattr(
        "shutil.disk_usage",
        lambda _p: (200 * gib, 140 * gib, 60 * gib),
    )

    verdict = check_disk_headroom(
        root, reserved_inflight_bytes=0, next_block_bytes=6 * gib
    )
    assert verdict.allowed is True
    assert verdict.available_after_dispatch == 54 * gib

    results: list[str] = []
    lock = threading.Lock()

    def try_reserve(idx: int) -> None:
        try:
            reserve_disk_budget(root, f"worker-{idx}", 6 * gib)
            status = "ok"
        except StoragePolicyError as exc:
            status = exc.code
        with lock:
            results.append(status)

    threads = [threading.Thread(target=try_reserve, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sorted(results) == ["insufficient_disk_space", "ok"]
    assert outstanding_reserved_bytes(root) == 6 * gib

    # Releasing restores capacity cleanly.
    ok_id = "worker-0" if (root / "tmp" / "reservations" / "worker-0.lock.json").exists() else "worker-1"
    assert release_disk_budget(root, ok_id) is True
    assert release_disk_budget(root, ok_id) is False
    assert outstanding_reserved_bytes(root) == 0

    with pytest.raises(StoragePolicyError, match="insufficient_disk_space"):
        require_disk_headroom(
            root, reserved_inflight_bytes=0, next_block_bytes=11 * gib
        )


def test_append_jsonl_row_persists_valid_utf8_lines(tmp_path: Path) -> None:
    out = tmp_path / "nested" / "rows.jsonl"
    append_jsonl_row(out, {"b": 2, "a": "中文"})
    append_jsonl_row(out, {"c": True})
    lines = out.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [{"a": "中文", "b": 2}, {"c": True}]


def test_stale_dead_pid_lock_and_gate_are_reclaimed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = resolve_experiment_root(tmp_path / "exp", allow_test_tmp=True)
    ensure_experiment_tree(root)
    gib = 1024**3
    monkeypatch.setattr("shutil.disk_usage", lambda _p: (200 * gib, 140 * gib, 60 * gib))

    rdir = root / "tmp" / "reservations"
    rdir.mkdir(parents=True, exist_ok=True)
    # Leftover lock from a dead process + stale _dispatch.gate from a dead process
    dead_lock = rdir / "run-dead.lock.json"
    dead_lock.write_text(
        json.dumps({"reservation_id": "run-dead", "bytes_reserved": 4 * gib, "pid": 999999999, "created_at": 1.0}),
        encoding="utf-8",
    )
    stale_gate = rdir / "_dispatch.gate"
    stale_gate.write_text(json.dumps({"pid": 999999999, "created_at": 1.0}), encoding="utf-8")
    os.utime(stale_gate, (1.0, 1.0))

    # Dead lock must NOT count against outstanding reserved bytes or block reclaiming same id
    assert outstanding_reserved_bytes(root) == 0
    assert not dead_lock.exists()

    res = reserve_disk_budget(root, "run-dead", 512 * 1024 * 1024)
    try:
        payload = json.loads(res.lock_file.read_text(encoding="utf-8"))
        assert payload["pid"] == os.getpid()
        assert res.pid == os.getpid()
    finally:
        release_disk_budget(root, "run-dead")
