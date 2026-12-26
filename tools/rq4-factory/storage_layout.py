"""Thin compatibility facade delegating all storage primitives to ``src.harness.experiment_storage`` (M-17).

All RQ4 storage layout, path validation, and 50 GiB atomic headroom logic lives
exclusively in ``src.harness.experiment_storage`` so there is a single source of
truth across runtime, factory, probe, and offline recompute tools.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.harness.experiment_storage import (  # noqa: E402, F401
    DEFAULT_EXPERIMENT_ROOT,
    DEFAULT_MIN_FREE_BYTES,
    DiskHeadroomVerdict,
    DiskReservation,
    ExperimentTree,
    OfflineRecomputePaths,
    RunPaths,
    StoragePolicyError,
    TaskPaths,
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

__all__ = [
    "DEFAULT_EXPERIMENT_ROOT",
    "DEFAULT_MIN_FREE_BYTES",
    "DiskHeadroomVerdict",
    "DiskReservation",
    "ExperimentTree",
    "OfflineRecomputePaths",
    "RunPaths",
    "StoragePolicyError",
    "TaskPaths",
    "append_jsonl_row",
    "check_disk_headroom",
    "ensure_experiment_tree",
    "offline_recompute_paths",
    "outstanding_reserved_bytes",
    "release_disk_budget",
    "require_disk_headroom",
    "reserve_disk_budget",
    "resolve_experiment_root",
    "run_artifact_paths",
    "task_artifact_paths",
    "validate_storage_root",
]
