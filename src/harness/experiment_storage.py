"""Unified E:-drive storage layout and 50 GiB atomic headroom guard (M-17 / WS2-10).

This module is the single authoritative RQ4 storage root, path contract, and
disk-headroom reservation engine under ``E:\\rq4-experiments``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

DEFAULT_EXPERIMENT_ROOT: Final[Path] = Path(r"E:\rq4-experiments")
DEFAULT_MIN_FREE_BYTES: Final[int] = 50 * 1024**3
_ALLOWED_PRODUCTION_DRIVES: Final[frozenset[str]] = frozenset({"E:"})
_WINDOWS_DRIVE_RE: Final[re.Pattern[str]] = re.compile(r"^([A-Za-z]):[\\/]")
_MACOS_SYSTEM_SYMLINK_DIRS: Final[frozenset[str]] = frozenset(
    {"/tmp", "/var", "/etc"}
)
_SEGMENT_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9._-]+$")


class StoragePolicyError(RuntimeError):
    """Raised when a storage path, drive, or headroom policy is violated."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        self.detail = detail
        super().__init__(code if not detail else f"{code}: {detail}")


@dataclass(frozen=True)
class DiskHeadroomVerdict:
    """Result of an atomic 50 GiB headroom calculation."""

    allowed: bool
    actual_free_bytes: int
    reserved_inflight_bytes: int
    next_block_bytes: int
    available_after_dispatch: int
    min_free_bytes: int
    reason: str


@dataclass(frozen=True)
class DiskReservation:
    """Persisted cross-process disk reservation record."""

    reservation_id: str
    bytes_reserved: int
    created_at: float
    lock_file: Path
    pid: int = 0


@dataclass(frozen=True)
class ExperimentTree:
    """Top-level directories and registry paths under the experiment root."""

    root: Path
    pinned_harnesses_dir: Path
    pinned_manifest_path: Path
    registry_dir: Path
    connected_components_path: Path
    split_lock_path: Path
    j9_firewall_path: Path
    alignment_table_path: Path
    allocations_dir: Path
    pricing_dir: Path
    cas_blobs_dir: Path
    tasks_dir: Path
    runs_dir: Path
    offline_recompute_dir: Path
    probe_dir: Path
    probe_table_b_dir: Path
    tmp_dir: Path


@dataclass(frozen=True)
class TaskPaths:
    """Standard M-17 layout for one frozen task package."""

    task_dir: Path
    w0_dir: Path
    prompt_r_path: Path
    w0_workspace_dir: Path
    w0_manifest_path: Path
    judge_pkg_dir: Path
    judge_spec_path: Path
    hidden_tests_dir: Path
    mocks_dir: Path
    four_mock_receipt_path: Path


@dataclass(frozen=True)
class RunPaths:
    """Standard M-17 layout for one immutable run directory."""

    run_dir: Path
    w1_dir: Path
    delta_patch_path: Path
    untracked_bundle_path: Path
    final_response_path: Path
    prohibition_audit_path: Path
    w1_manifest_path: Path
    telemetry_dir: Path
    receipts_sqlite_path: Path
    receipts_jsonl_path: Path
    audit_jsonl_path: Path
    events_jsonl_path: Path
    denied_attempts_jsonl_path: Path
    physical_requests_path: Path
    timing_spans_jsonl_path: Path
    semantic_evidence_jsonl_path: Path
    run_metadata_path: Path
    judge_dir: Path
    verdict_path: Path
    raw_judge_log_path: Path
    seal_manifest_path: Path


@dataclass(frozen=True)
class OfflineRecomputePaths:
    """Standard M-17 layout for one offline recompute output directory."""

    recompute_dir: Path
    shadow_rescan_path: Path
    recompute_report_path: Path


def _validate_segment(name: str, label: str) -> str:
    if not isinstance(name, str) or not name or name in {".", ".."}:
        raise StoragePolicyError("invalid_path_segment", f"{label}={name!r}")
    if not _SEGMENT_RE.fullmatch(name):
        raise StoragePolicyError("invalid_path_segment", f"{label}={name!r}")
    return name


def _has_git_ancestor(path: Path) -> bool:
    for candidate in (path, *path.parents):
        if (candidate / ".git").exists():
            return True
    return False


def _is_macos_system_symlink(candidate: Path) -> bool:
    """Return True for macOS top-level OS symlinks (e.g. ``/tmp`` -> ``/private/tmp``)."""
    if os.name == "nt":
        return False
    text = str(candidate)
    if text not in _MACOS_SYSTEM_SYMLINK_DIRS:
        return False
    try:
        return os.path.realpath(text) == f"/private{text}"
    except OSError:
        return False


def _has_reparse_point(path: Path) -> bool:
    """Detect symlink or Windows junction reparse points along existing ancestors."""
    for candidate in (path, *path.parents):
        if not candidate.exists():
            continue
        if candidate.is_symlink():
            if _is_macos_system_symlink(candidate):
                continue
            return True
        if os.name == "nt":
            try:
                is_junction = getattr(os.path, "isjunction", None)
                if callable(is_junction) and is_junction(candidate):
                    return True
            except OSError:
                return True
    return False


def _validate_raw_root_path(
    raw_path: Path,
    *,
    allow_test_tmp: bool,
) -> Path:
    raw_text = str(raw_path)
    if raw_text.startswith("\\\\") or raw_text.startswith("//"):
        raise StoragePolicyError(
            "forbidden_drive", f"UNC path disallowed: {raw_text}"
        )
    win_drive_match = _WINDOWS_DRIVE_RE.match(raw_text)
    if win_drive_match is not None:
        win_drive = f"{win_drive_match.group(1).upper()}:"
        if not allow_test_tmp and win_drive not in _ALLOWED_PRODUCTION_DRIVES:
            raise StoragePolicyError(
                "forbidden_drive",
                f"production root disallowed outside E:\\, got {raw_text}",
            )
        if os.name != "nt":
            raise StoragePolicyError(
                "forbidden_drive",
                f"Windows drive path disallowed on POSIX host: {raw_text}",
            )
    if not raw_path.is_absolute():
        raise StoragePolicyError(
            "invalid_path", f"relative path disallowed: {raw_text}"
        )
    if ".." in raw_path.parts:
        raise StoragePolicyError(
            "path_traversal", f"traversal disallowed: {raw_text}"
        )
    if not allow_test_tmp and _has_reparse_point(raw_path):
        raise StoragePolicyError(
            "forbidden_reparse_point", f"reparse point disallowed: {raw_text}"
        )
    resolved = raw_path.resolve(strict=False)
    if _has_git_ancestor(resolved):
        raise StoragePolicyError(
            "disallowed_git_repo", f"git workspace disallowed: {resolved}"
        )
    if not allow_test_tmp and os.name == "nt":
        drive = resolved.drive.upper()
        if drive not in _ALLOWED_PRODUCTION_DRIVES:
            raise StoragePolicyError(
                "forbidden_drive",
                f"production root disallowed outside E:\\, got {resolved}",
            )
    return resolved


def validate_storage_root(
    root: str | Path,
    *,
    min_free_gib: float = 50.0,
    allow_non_e_for_tests: bool = False,
) -> Path:
    """Validate an experiment storage root and optional GiB headroom."""
    if type(allow_non_e_for_tests) is not bool:
        raise StoragePolicyError(
            "invalid_flag", "allow_non_e_for_tests must be bool"
        )
    if isinstance(root, bool) or not isinstance(root, (str, Path)):
        raise StoragePolicyError("invalid_path", f"root disallowed: {root!r}")
    if (
        isinstance(min_free_gib, bool)
        or not isinstance(min_free_gib, (int, float))
        or min_free_gib < 0
    ):
        raise StoragePolicyError(
            "invalid_byte_count", f"min_free_gib={min_free_gib!r}"
        )
    resolved = _validate_raw_root_path(
        Path(root), allow_test_tmp=allow_non_e_for_tests
    )
    if min_free_gib > 0:
        require_disk_headroom(
            resolved,
            reserved_inflight_bytes=0,
            next_block_bytes=0,
            min_free_bytes=int(float(min_free_gib) * (1024**3)),
        )
    return resolved


def resolve_experiment_root(
    override: str | Path | None = None,
    *,
    allow_test_tmp: bool = False,
) -> Path:
    """Resolve and strictly validate the experiment root path.

    Production roots are restricted to ``E:\\`` and must never reside inside a
    git working tree or cross symlinks/junctions.  ``allow_test_tmp`` may only
    be passed in Python by tests and is never read from environment variables.
    """
    if type(allow_test_tmp) is not bool:
        raise StoragePolicyError("invalid_flag", "allow_test_tmp must be bool")

    if override is None:
        env_root = os.environ.get("RQ4_EXPERIMENT_ROOT", "").strip()
        raw_path = Path(env_root) if env_root else DEFAULT_EXPERIMENT_ROOT
    else:
        if isinstance(override, bool) or not isinstance(override, (str, Path)):
            raise StoragePolicyError("invalid_path", f"override={override!r}")
        raw_path = Path(override)

    return _validate_raw_root_path(raw_path, allow_test_tmp=allow_test_tmp)


def ensure_experiment_tree(root: Path) -> ExperimentTree:
    """Create and return the full M-17 experiment directory tree."""
    tree = ExperimentTree(
        root=root,
        pinned_harnesses_dir=root / "pinned-harnesses",
        pinned_manifest_path=root / "pinned-harnesses" / "pinned_manifest.json",
        registry_dir=root / "registry",
        connected_components_path=(
            root / "registry" / "connected_components_498.json"
        ),
        split_lock_path=root / "registry" / "split_lock.json",
        j9_firewall_path=root / "registry" / "j9_exposure_firewall.json",
        alignment_table_path=root / "registry" / "alignment_11class_table.tsv",
        allocations_dir=root / "registry" / "allocations",
        pricing_dir=root / "registry" / "pricing",
        cas_blobs_dir=root / "cas-blobs",
        tasks_dir=root / "tasks",
        runs_dir=root / "runs",
        offline_recompute_dir=root / "offline-recompute",
        probe_dir=root / "probe",
        probe_table_b_dir=root / "probe" / "table_b_host_selection",
        tmp_dir=root / "tmp",
    )
    for directory in (
        tree.pinned_harnesses_dir,
        tree.registry_dir,
        tree.allocations_dir,
        tree.pricing_dir,
        tree.cas_blobs_dir,
        tree.tasks_dir,
        tree.runs_dir,
        tree.offline_recompute_dir,
        tree.probe_table_b_dir,
        tree.tmp_dir,
        tree.tmp_dir / "reservations",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    return tree


def _validate_non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise StoragePolicyError("invalid_byte_count", f"{name}={value!r}")
    return value


def check_disk_headroom(
    root: Path,
    *,
    reserved_inflight_bytes: int,
    next_block_bytes: int,
    min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
) -> DiskHeadroomVerdict:
    """Compute whether dispatching the next block preserves the 50 GiB floor."""
    reserved = _validate_non_negative_int(
        reserved_inflight_bytes, "reserved_inflight_bytes"
    )
    next_bytes = _validate_non_negative_int(
        next_block_bytes, "next_block_bytes"
    )
    floor_bytes = _validate_non_negative_int(min_free_bytes, "min_free_bytes")

    anchor = root
    while not anchor.exists() and anchor.parent != anchor:
        anchor = anchor.parent
    usage = shutil.disk_usage(anchor)
    actual_free = int(usage[2])
    available_after = actual_free - reserved - next_bytes
    allowed = available_after >= floor_bytes
    reason = (
        "ok"
        if allowed
        else f"available_after_dispatch={available_after} < min_free_bytes={floor_bytes}"
    )
    return DiskHeadroomVerdict(
        allowed=allowed,
        actual_free_bytes=actual_free,
        reserved_inflight_bytes=reserved,
        next_block_bytes=next_bytes,
        available_after_dispatch=available_after,
        min_free_bytes=floor_bytes,
        reason=reason,
    )


def require_disk_headroom(
    root: Path,
    *,
    reserved_inflight_bytes: int,
    next_block_bytes: int,
    min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
) -> DiskHeadroomVerdict:
    """Check disk headroom and raise ``StoragePolicyError`` if below floor."""
    verdict = check_disk_headroom(
        root,
        reserved_inflight_bytes=reserved_inflight_bytes,
        next_block_bytes=next_block_bytes,
        min_free_bytes=min_free_bytes,
    )
    if not verdict.allowed:
        raise StoragePolicyError("insufficient_disk_space", verdict.reason)
    return verdict


def _reservations_dir(root: Path) -> Path:
    rdir = root / "tmp" / "reservations"
    rdir.mkdir(parents=True, exist_ok=True)
    return rdir


def _is_pid_alive(pid: object) -> bool:
    """Return True when *pid* identifies a live OS process."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return kernel32.GetLastError() == 5
        try:
            exit_code = ctypes.c_ulong(0)
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return exit_code.value == 259
            return True
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _reclaim_if_dead_gate(gate_file: Path) -> bool:
    """Remove ``_dispatch.gate`` when its owning process is dead or clearly stale."""
    try:
        age_s = time.time() - gate_file.stat().st_mtime
    except OSError:
        return False
    # Never open/contend on a freshly created gate during normal millisecond holds.
    if age_s < 0.5:
        return False
    try:
        raw = gate_file.read_text(encoding="utf-8")
    except OSError:
        return False
    if raw.strip():
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, Mapping) and "pid" in obj:
            if not _is_pid_alive(obj.get("pid")):
                try:
                    gate_file.unlink(missing_ok=True)
                    return True
                except OSError:
                    return False
            return False
    if age_s > 30.0:
        try:
            gate_file.unlink(missing_ok=True)
            return True
        except OSError:
            return False
    return False


def outstanding_reserved_bytes(root: Path) -> int:
    """Sum active reservation files under ``root/tmp/reservations`` (reclaiming dead PIDs)."""
    rdir = _reservations_dir(root)
    total = 0
    for item in rdir.glob("*.lock.json"):
        try:
            payload = json.loads(item.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        pid = payload.get("pid") if isinstance(payload, Mapping) else None
        if pid is not None and not _is_pid_alive(pid):
            try:
                item.unlink(missing_ok=True)
            except OSError:
                pass
            continue
        val = payload.get("bytes_reserved", 0) if isinstance(payload, Mapping) else 0
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            total += val
    return total


def reserve_disk_budget(
    root: Path,
    reservation_id: str,
    bytes_needed: int,
    *,
    min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
) -> DiskReservation:
    """Atomically reserve disk headroom across processes using lock files."""
    safe_id = _validate_segment(reservation_id, "reservation_id")
    needed = _validate_non_negative_int(bytes_needed, "bytes_needed")
    rdir = _reservations_dir(root)
    lock_file = rdir / f"{safe_id}.lock.json"
    gate_file = rdir / "_dispatch.gate"

    deadline = time.monotonic() + 5.0
    gate_fd: int | None = None
    while gate_fd is None:
        try:
            gate_fd = os.open(
                str(gate_file), os.O_CREAT | os.O_EXCL | os.O_RDWR
            )
            try:
                os.write(
                    gate_fd,
                    json.dumps(
                        {"pid": os.getpid(), "created_at": time.time()}
                    ).encode("utf-8"),
                )
            except OSError:
                pass
        except FileExistsError:
            if _reclaim_if_dead_gate(gate_file):
                continue
            if time.monotonic() >= deadline:
                raise StoragePolicyError(
                    "reservation_timeout", "dispatch gate busy"
                )
            time.sleep(0.01)

    try:
        current_reserved = outstanding_reserved_bytes(root)
        if lock_file.exists():
            raise StoragePolicyError(
                "reservation_conflict", f"{safe_id} already reserved"
            )
        require_disk_headroom(
            root,
            reserved_inflight_bytes=current_reserved,
            next_block_bytes=needed,
            min_free_bytes=min_free_bytes,
        )
        created_at = time.time()
        pid = os.getpid()
        fd = os.open(str(lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        try:
            body = json.dumps(
                {
                    "reservation_id": safe_id,
                    "bytes_reserved": needed,
                    "created_at": created_at,
                    "pid": pid,
                },
                sort_keys=True,
            ).encode("utf-8")
            os.write(fd, body)
            os.fsync(fd)
        finally:
            os.close(fd)
        return DiskReservation(
            reservation_id=safe_id,
            bytes_reserved=needed,
            created_at=created_at,
            lock_file=lock_file,
            pid=pid,
        )
    finally:
        os.close(gate_fd)
        for _ in range(5):
            try:
                gate_file.unlink(missing_ok=True)
                break
            except OSError:
                time.sleep(0.005)


def release_disk_budget(root: Path, reservation_id: str) -> bool:
    """Release an existing disk reservation lock file."""
    safe_id = _validate_segment(reservation_id, "reservation_id")
    lock_file = _reservations_dir(root) / f"{safe_id}.lock.json"
    if not lock_file.exists():
        return False
    lock_file.unlink()
    return True


def task_artifact_paths(root: Path, task_id: str) -> TaskPaths:
    """Return M-17 standard paths for one task package."""
    safe_task = _validate_segment(task_id, "task_id")
    task_dir = root / "tasks" / safe_task
    w0_dir = task_dir / "W0"
    judge_pkg_dir = task_dir / "judge_pkg"
    return TaskPaths(
        task_dir=task_dir,
        w0_dir=w0_dir,
        prompt_r_path=w0_dir / "prompt_R.md",
        w0_workspace_dir=w0_dir / "workspace",
        w0_manifest_path=w0_dir / "w0_manifest.json",
        judge_pkg_dir=judge_pkg_dir,
        judge_spec_path=judge_pkg_dir / "judge_spec.json",
        hidden_tests_dir=judge_pkg_dir / "hidden_tests",
        mocks_dir=judge_pkg_dir / "mocks",
        four_mock_receipt_path=judge_pkg_dir / "four_mock_receipt.json",
    )


def run_artifact_paths(
    root: Path,
    batch_id: str,
    task_id: str,
    host: str,
    arm: str,
    repeat_idx: int,
    run_id: str,
) -> RunPaths:
    """Return M-17 standard paths for one immutable run directory."""
    safe_batch = _validate_segment(batch_id, "batch_id")
    safe_task = _validate_segment(task_id, "task_id")
    safe_host = _validate_segment(host, "host")
    safe_arm = _validate_segment(arm, "arm")
    safe_run = _validate_segment(run_id, "run_id")
    if (
        isinstance(repeat_idx, bool)
        or not isinstance(repeat_idx, int)
        or repeat_idx < 0
    ):
        raise StoragePolicyError(
            "invalid_repeat_idx", f"repeat_idx={repeat_idx!r}"
        )

    run_dir = (
        root
        / "runs"
        / safe_batch
        / safe_task
        / f"{safe_host}_{safe_arm}_r{repeat_idx}_{safe_run}"
    )
    w1_dir = run_dir / "W1"
    telemetry_dir = run_dir / "telemetry"
    judge_dir = run_dir / "J"
    return RunPaths(
        run_dir=run_dir,
        w1_dir=w1_dir,
        delta_patch_path=w1_dir / "delta.patch",
        untracked_bundle_path=w1_dir / "untracked_bundle.tar.zst",
        final_response_path=w1_dir / "final_response.md",
        prohibition_audit_path=w1_dir / "prohibition_audit.jsonl",
        w1_manifest_path=w1_dir / "w1_manifest.json",
        telemetry_dir=telemetry_dir,
        receipts_sqlite_path=telemetry_dir / "receipts.sqlite3",
        receipts_jsonl_path=telemetry_dir / "receipts.jsonl",
        audit_jsonl_path=telemetry_dir / "audit.jsonl",
        events_jsonl_path=telemetry_dir / "events.jsonl",
        denied_attempts_jsonl_path=telemetry_dir / "denied_attempts.jsonl",
        physical_requests_path=telemetry_dir / "physical_requests.jsonl",
        timing_spans_jsonl_path=telemetry_dir / "timing_spans.jsonl",
        semantic_evidence_jsonl_path=telemetry_dir / "semantic_evidence.jsonl",
        run_metadata_path=telemetry_dir / "run_metadata.json",
        judge_dir=judge_dir,
        verdict_path=judge_dir / "verdict.json",
        raw_judge_log_path=judge_dir / "raw_judge_output.log",
        seal_manifest_path=run_dir / "seal_manifest.json",
    )


def offline_recompute_paths(
    root: Path,
    batch_id: str,
    run_id: str,
) -> OfflineRecomputePaths:
    """Return M-17 standard paths for offline recompute artifacts."""
    safe_batch = _validate_segment(batch_id, "batch_id")
    safe_run = _validate_segment(run_id, "run_id")
    recompute_dir = root / "offline-recompute" / safe_batch / safe_run
    return OfflineRecomputePaths(
        recompute_dir=recompute_dir,
        shadow_rescan_path=recompute_dir / "shadow_rescan.json",
        recompute_report_path=recompute_dir / "recompute_report.json",
    )


def append_jsonl_row(path: Path, row: Mapping[str, Any]) -> None:
    """Append one UTF-8 JSON object line with flush + fsync."""
    if not isinstance(row, Mapping):
        raise StoragePolicyError("invalid_jsonl_row", "row must be Mapping")
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n"
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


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
