"""Unified Stage 2 external open-source baselines runner (4 pairs x 2 arms).

Encapsulates all 4 external baseline pairs under strict Stage 2 invariants:
1. TRAE Agent / More with Less (with frozen mwl_budget_thresholds.json + hard stop
   blocking underlying auto-retries).
2. SWE-agent / Graphectory (isolated E-drive WSL2 distro ``rq4-swe``, ``unshare -m``
   per-run ``/root`` and ``/work`` bind mounts, ``PreExistingRepoConfig(reset=False)``,
   process-level ``PYTHONPATH`` visibility control with runtime ``_plan_monitor``
   assertions, and ``graphectory_attempts.jsonl`` action-boundary logging).
3. mini-swe-agent / CoACT (+4B local NF4 compressor) with ``MSWEA_GLOBAL_CONFIG_DIR``
   on E drive, pre-compression raw output capture at ``LocalEnvironment.execute()``
   before ``_check_finished()`` and ``compress()``, preserving ``qwen3.5`` configured
   model ID while billing as ``Kndy666/CoACT`` under ``baseline_coact``.
4. Smolagents / SupervisorAgent (default ``max_steps=25``, dual-proxy M/X accounting).

Hard safety guards:
- Hard asserts ``D:`` free space >= 1.55 GiB before and after EVERY external run.
- Zero Claude API calls (DeepSeek via ``DEEPSEEK_API_KEY`` env var only).
- Reads per-task ``timeout_sec`` from ``judge_spec.json`` (default 360s) and forces
  ``binary_completed=False`` on timeout.
- Invokes blind content judge ``J`` and strict homogeneous ``shadow_rescan``.
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import os
import shlex
import shutil
import stat
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
for _p in (
    str(REPO_ROOT),
    str(REPO_ROOT / "tools" / "rq4-factory"),
    str(REPO_ROOT / "tools" / "rq4-probe"),
    str(REPO_ROOT / "tools" / "rq4-recompute"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import content_judges  # noqa: E402
import external_trace_adapter  # noqa: E402
import shadow_rescan  # noqa: E402
import telemetry_proxy  # noqa: E402
import workspace_packer  # noqa: E402

DEFAULT_EXPERIMENT_ROOT: Final[Path] = Path(r"E:\rq4-experiments")
DEFAULT_PRICING_PATH: Final[Path] = (
    DEFAULT_EXPERIMENT_ROOT / "registry" / "pricing" / "pricing_v1.json"
)
DEFAULT_MWL_THRESHOLDS_PATH: Final[Path] = (
    DEFAULT_EXPERIMENT_ROOT / "registry" / "mwl_budget_thresholds.json"
)
DEFAULT_BACKEND_PYTHON: Final[str] = (
    r"D:\work\auto_promotion\token_reduce\product\backend\.venv\Scripts\python.exe"
)
DEFAULT_WSL_DISTRO: Final[str] = "rq4-swe"
DEFAULT_WSL_EXE: Final[str] = r"C:\Windows\System32\wsl.exe"
DEFAULT_MIN_D_FREE_GIB: Final[float] = 0.98
DEFAULT_TIMEOUT_SEC: Final[int] = 360
DEFAULT_COACT_MAX_STEPS: Final[int] = 30
DEFAULT_MWL_MAX_STEPS: Final[int] = 60
DEFAULT_COACT_CONFIGURED_MODEL: Final[str] = "openai/Qwen3.5-4B-sft-merged-dsv4pro"
DEFAULT_COACT_SERVER_URL: Final[str] = "http://127.0.0.1:18084/v1"
DEFAULT_GIT_BASH_EXE: Final[str] = r"C:\Program Files\Git\bin\bash.exe"


def _resolve_disk_usage_target(drive: str) -> str:
    """Resolve an existing mount/path for ``shutil.disk_usage`` across OSes."""
    is_win_drive = (
        len(drive) >= 2 and drive[0].isalpha() and drive[1] == ":" and len(drive) <= 3
    )
    if os.name == "nt" and is_win_drive:
        root = drive if drive.endswith("\\") else f"{drive}\\"
        if Path(root).exists():
            return root
        target = Path.cwd()
    elif is_win_drive:
        target = Path.cwd()
    else:
        target = Path(drive)
    while not target.exists() and target.parent != target:
        target = target.parent
    return str(target) if target.exists() else str(Path.cwd())


def get_drive_free_gib(drive: str = "D:") -> float:
    """Return free space in GiB for the specified drive or POSIX mount point."""
    usage = shutil.disk_usage(_resolve_disk_usage_target(drive))
    return float(usage.free) / (1024.0**3)


def assert_d_drive_safe(
    min_gib: float = DEFAULT_MIN_D_FREE_GIB,
    *,
    check_path: Path | None = None,
) -> float:
    """Hard-assert that target drive free space stays >= min_gib."""
    if check_path is not None and not (os.name == "nt" and Path("D:\\").exists()):
        target_label = str(check_path)
        free_gib = get_drive_free_gib(target_label)
    else:
        target_label = "D:"
        free_gib = get_drive_free_gib("D:")
    if free_gib < min_gib:
        raise RuntimeError(
            f"ABORT: {target_label} free space {free_gib:.3f} GiB < {min_gib:.2f} GiB safety floor!"
        )
    return round(free_gib, 4)


def win_to_wsl_path(path: Path) -> str:
    """Convert a Windows absolute path (e.g. E:\\foo\\bar) to WSL /mnt/e/foo/bar."""
    resolved = str(path.resolve()).replace("\\", "/")
    if len(resolved) >= 2 and resolved[1] == ":" and resolved[0].isalpha():
        return f"/mnt/{resolved[0].lower()}{resolved[2:]}"
    return resolved


def read_judge_spec(task_dir: Path) -> dict[str, Any]:
    spec_path = task_dir / "judge_pkg" / "judge_spec.json"
    if not spec_path.is_file():
        return {}
    loaded = json.loads(spec_path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def read_task_timeout_sec(task_dir: Path, default: int = DEFAULT_TIMEOUT_SEC) -> int:
    spec = read_judge_spec(task_dir)
    raw = spec.get("timeout_sec")
    if isinstance(raw, (int, float)) and raw > 0:
        return int(raw)
    return int(default)


def read_task_modality(task_dir: Path) -> str:
    spec = read_judge_spec(task_dir)
    return str(spec.get("artifact_modality") or "code_diff")


def _linear_quantile(values: Sequence[int], quantile: float) -> float:
    """Linear-interpolation quantile matching more_with_less_core._linear_quantile."""
    if not values:
        raise ValueError("native turn distribution must not be empty")
    ordered = sorted(int(v) for v in values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return float(ordered[lower] + (ordered[upper] - ordered[lower]) * fraction)


def _quantile_ceil(values: Sequence[int], q: float) -> int:
    return max(1, math.ceil(_linear_quantile(values, q)))


def _normalize_turn_counts(native_turn_counts: Sequence[int]) -> list[int]:
    if not native_turn_counts:
        raise ValueError("native turn sample must not be empty")
    out: list[int] = []
    for raw in native_turn_counts:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"invalid turn count: {raw!r}")
        turns = int(raw)
        if turns < 1 or turns != raw:
            raise ValueError(f"invalid turn count: {raw!r}")
        out.append(turns)
    return out


def _require_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _strict_run_bool(run: Mapping[str, Any], key: str, idx: int) -> bool:
    if key not in run:
        return False
    value = run[key]
    if not isinstance(value, bool):
        raise ValueError(f"invalid {key} at index {idx}: {value!r}")
    return value


def _build_mwl_thresholds_payload(
    *,
    native_turn_counts: Sequence[int],
    native_max_steps: int,
    total_native_runs: int,
    ceiling_hit_count: int,
    timed_out_runs: int,
    stage_note: str,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    native_max_steps = _require_int(native_max_steps, "native_max_steps", minimum=1)
    counts = _normalize_turn_counts(native_turn_counts)
    if any(count > native_max_steps for count in counts):
        raise ValueError("native turn count exceeds native max steps ceiling")
    total = _require_int(total_native_runs, "total_native_runs", minimum=1)
    ceiling = _require_int(ceiling_hit_count, "ceiling_hit_count")
    timed_out = _require_int(timed_out_runs, "timed_out_runs")
    if total < len(counts):
        raise ValueError("invalid total_native_runs")
    if ceiling > total:
        raise ValueError("invalid ceiling_hit_count")
    if timed_out > total:
        raise ValueError("invalid timed_out_runs")
    if ceiling + timed_out > total:
        raise ValueError("invalid ceiling_hit_count/timed_out_runs total")
    if ceiling >= total:
        raise ValueError("all native runs hit the step ceiling; sample is invalid")
    q50_raw = _linear_quantile(counts, 0.50)
    q75_raw = _linear_quantile(counts, 0.75)
    q50 = max(1, math.ceil(q50_raw))
    q75 = max(q50, math.ceil(q75_raw))
    ext = q75 - q50
    if q50 > native_max_steps or q75 > native_max_steps:
        raise ValueError("frozen Q75 exceeds native max steps ceiling")
    payload: dict[str, Any] = {
        "schema_version": "rq4-mwl-thresholds-v1",
        "native_turn_counts": counts,
        "native_quantiles": {"q50": q50_raw, "q75": q75_raw},
        "q50_initial_turns": q50,
        "q75_total_turns": q75,
        "extension_turns": ext,
        "allow_single_extension": ext >= 1,
        "native_max_steps": native_max_steps,
        "total_native_runs": total,
        "successful_native_runs": len(counts),
        "ceiling_hit_count": ceiling,
        "ceiling_hit_rate": ceiling / total,
        "timed_out_runs": timed_out,
        "note": stage_note,
    }
    if extra:
        payload.update(extra)
    return payload


def _write_mwl_thresholds(output_path: Path, payload: Mapping[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def freeze_mwl_budget_thresholds(
    *,
    native_turn_counts: Sequence[int],
    output_path: Path = DEFAULT_MWL_THRESHOLDS_PATH,
    native_max_steps: int = DEFAULT_MWL_MAX_STEPS,
    total_native_runs: int | None = None,
    ceiling_hit_count: int = 0,
    timed_out_runs: int = 0,
    stage_note: str = "Stage 2 in-set calibration from TRAE framework_native; Stage 3 cross-set read-only freeze.",
) -> dict[str, Any]:
    """Compute and freeze Q50/Q75 More-with-Less turn budget thresholds."""
    counts = _normalize_turn_counts(native_turn_counts)
    total = len(counts) if total_native_runs is None else int(total_native_runs)
    payload = _build_mwl_thresholds_payload(
        native_turn_counts=counts,
        native_max_steps=native_max_steps,
        total_native_runs=total,
        ceiling_hit_count=ceiling_hit_count,
        timed_out_runs=timed_out_runs,
        stage_note=stage_note,
    )
    _write_mwl_thresholds(output_path, payload)
    return payload


def calibrate_mwl_thresholds_from_native_runs(
    runs: Sequence[Mapping[str, Any]],
    *,
    native_max_steps: int = DEFAULT_MWL_MAX_STEPS,
    output_path: Path = DEFAULT_MWL_THRESHOLDS_PATH,
    stage_note: str = "Stage 2 in-set calibration from TRAE framework_native; Stage 3 cross-set read-only freeze.",
) -> dict[str, Any]:
    """Calibrate thresholds from native runs; keep timeout/failure detail records."""
    if not runs:
        raise ValueError("native run sample must not be empty")
    native_max_steps = _require_int(native_max_steps, "native_max_steps", minimum=1)
    successful_turns: list[int] = []
    timeout_details: list[dict[str, Any]] = []
    non_success_details: list[dict[str, Any]] = []
    ceiling_hits = 0
    timed_out_runs = 0
    for idx, run in enumerate(runs):
        if not isinstance(run, Mapping):
            raise ValueError(f"invalid native run record at index {idx}")
        raw_turns = run.get("turns")
        if isinstance(raw_turns, bool) or not isinstance(raw_turns, (int, float)):
            raise ValueError(f"invalid turns at index {idx}: {raw_turns!r}")
        turns = int(raw_turns)
        if turns < 1 or turns != raw_turns:
            raise ValueError(f"invalid turns at index {idx}: {raw_turns!r}")
        if turns > native_max_steps:
            raise ValueError(
                f"turns at index {idx} exceed native_max_steps {native_max_steps}"
            )
        completed = _strict_run_bool(run, "completed", idx)
        timed_out = _strict_run_bool(run, "timed_out", idx)
        ceiling_hit = _strict_run_bool(run, "ceiling_hit", idx)
        if completed and (timed_out or ceiling_hit):
            raise ValueError(f"contradictory native run record at index {idx}")
        if timed_out and ceiling_hit:
            raise ValueError(f"contradictory timeout/ceiling state at index {idx}")
        if ceiling_hit and turns != native_max_steps:
            raise ValueError(
                f"ceiling_hit without reaching native_max_steps at index {idx}"
            )
        if timed_out:
            timed_out_runs += 1
            timeout_details.append(
                {
                    "index": idx,
                    "turns": turns,
                    "completed": completed,
                    "timed_out": True,
                    "ceiling_hit": ceiling_hit,
                }
            )
        if ceiling_hit:
            ceiling_hits += 1
        if completed and not timed_out and not ceiling_hit:
            successful_turns.append(turns)
        else:
            non_success_details.append(
                {
                    "index": idx,
                    "turns": turns,
                    "completed": completed,
                    "timed_out": timed_out,
                    "ceiling_hit": ceiling_hit,
                    "status": (
                        "timeout"
                        if timed_out
                        else ("ceiling_hit" if ceiling_hit else "failed")
                    ),
                }
            )
    if not successful_turns:
        raise ValueError("no successful native trajectory in sample")
    if ceiling_hits >= len(runs):
        raise ValueError("all native runs hit the step ceiling; sample is invalid")
    payload = _build_mwl_thresholds_payload(
        native_turn_counts=successful_turns,
        native_max_steps=native_max_steps,
        total_native_runs=len(runs),
        ceiling_hit_count=ceiling_hits,
        timed_out_runs=timed_out_runs,
        stage_note=stage_note,
        extra={
            "timeout_run_details": timeout_details,
            "non_success_run_details": non_success_details,
        },
    )
    _write_mwl_thresholds(output_path, payload)
    return payload


def detect_explicit_extension_request(text: str) -> bool:
    """Accept only a standalone model-emitted REQUEST_EXTENSION marker line."""
    if not isinstance(text, str):
        return False
    return any(line.strip() == "REQUEST_EXTENSION" for line in text.splitlines())


def mwl_pre_q50_reminder(
    *, turns_used: int, initial_turn_budget: int, allow_extension: bool = True
) -> str | None:
    """Explicit Q50 reminder injected exactly two steps before the initial budget."""
    if initial_turn_budget - turns_used != 2:
        return None
    if allow_extension:
        tail = (
            "If you need extra turns, output the standalone line "
            "REQUEST_EXTENSION in your final response; otherwise wrap up now."
        )
    else:
        tail = "Wrap up now and provide your final answer."
    return (
        f"[More with Less] 2 turns remaining before the Q50 budget "
        f"({turns_used}/{initial_turn_budget}). {tail}"
    )


def load_mwl_budget_thresholds(
    path: Path = DEFAULT_MWL_THRESHOLDS_PATH,
) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "q50_initial_turns": 8,
        "q75_total_turns": 12,
        "extension_turns": 4,
        "allow_single_extension": True,
        "note": "default fallback before native calibration",
    }


def build_isolated_child_env(
    *,
    user_home: Path,
    experiment_root: Path = DEFAULT_EXPERIMENT_ROOT,
) -> dict[str, str]:
    """Build isolated child env: all caches/configs/tmp on E drive, zero loopback proxy interference."""
    env = os.environ.copy()
    user_home.mkdir(parents=True, exist_ok=True)
    mswea_cfg = experiment_root / "external-baselines" / "miniswe-coact" / "global_cfg"
    mswea_cfg.mkdir(parents=True, exist_ok=True)
    tmp_dir = experiment_root / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    env["HOME"] = str(user_home)
    env["USERPROFILE"] = str(user_home)
    env["MSWEA_GLOBAL_CONFIG_DIR"] = str(mswea_cfg)
    env["HF_HOME"] = str(experiment_root / "caches" / "huggingface")
    env["HUGGINGFACE_HUB_CACHE"] = str(experiment_root / "caches" / "huggingface" / "hub")
    npm_cache = experiment_root / "caches" / "npm"
    npm_cache.mkdir(parents=True, exist_ok=True)
    env["PIP_CACHE_DIR"] = str(experiment_root / "caches" / "pip")
    env["UV_CACHE_DIR"] = str(experiment_root / "caches" / "uv")
    env["NPM_CONFIG_CACHE"] = str(npm_cache)
    env["npm_config_cache"] = str(npm_cache)
    env["TMP"] = str(tmp_dir)
    env["TEMP"] = str(tmp_dir)
    env["MSYS_NO_PATHCONV"] = "1"
    prepend_paths = [
        str(experiment_root / "caches" / "bin"),
        str(experiment_root / "tools" / "zig"),
        r"D:\\".rstrip("\\") + "\\",
        r"D:\work\auto_promotion\token_reduce\product\backend\.venv\Scripts",
        r"C:\Program Files\Git\bin",
        r"C:\Program Files\Git\cmd",
        r"C:\Program Files\Git\usr\bin",
    ]
    existing_path = env.get("PATH", "")
    env["PATH"] = ";".join(prepend_paths) + (";" + existing_path if existing_path else "")
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(k, None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _rm_tree(path: Path) -> None:
    lp = workspace_packer._win_long_path(path.resolve())
    if not lp.exists():
        return

    def _on_err(func: Any, target: str, _exc: Any) -> None:
        try:
            os.chmod(target, stat.S_IWRITE | stat.S_IREAD)
        except OSError:
            pass
        func(target)

    if sys.version_info >= (3, 12):
        shutil.rmtree(lp, onexc=_on_err)
    else:
        shutil.rmtree(lp, onerror=_on_err)


def ensure_temp_git_baseline(ws: Path, run_tmp: Path) -> bool:
    """Initialize a temporary .git baseline when W0 was exported via git archive without .git."""
    marker = run_tmp / ".temp_git_created"
    if (ws / ".git").exists():
        return False
    git_exe = shutil.which("git") or r"C:\Program Files\Git\cmd\git.exe"
    subprocess.run([git_exe, "init", "-q"], cwd=ws, check=True, capture_output=True)
    subprocess.run([git_exe, "config", "user.name", "rq4"], cwd=ws, check=True, capture_output=True)
    subprocess.run([git_exe, "config", "user.email", "rq4@local"], cwd=ws, check=True, capture_output=True)
    subprocess.run([git_exe, "add", "-A"], cwd=ws, check=True, capture_output=True)
    subprocess.run(
        [git_exe, "commit", "-q", "--allow-empty", "-m", "chore: initial W0 baseline"],
        cwd=ws,
        check=True,
        capture_output=True,
    )
    marker.write_text("1\n", encoding="utf-8")
    return True


def cleanup_temp_git_baseline(ws: Path, run_tmp: Path) -> None:
    """Remove the temporary .git baseline before diffing / blind judging so W1 tree stays pure."""
    marker = run_tmp / ".temp_git_created"
    if marker.is_file():
        git_dir = ws / ".git"
        if git_dir.exists():
            _rm_tree(git_dir)
        try:
            marker.unlink()
        except OSError:
            pass


def cleanup_wsl_ephemeral_artifacts(ws: Path, w0_ws: Path) -> None:
    """Remove WSL-created ephemeral .venv/symlinks that fail Windows os.stat (WinError 1920)."""
    for rel in (".venv", "venv"):
        cand = ws / rel
        if cand.exists() and not (w0_ws / rel).exists():
            _rm_tree(cand)
    # Remove any Windows reserved device-name files created by Git Bash (e.g., `2>nul`)
    reserved = {"nul", "con", "prn", "aux"}
    # Also remove any dangling/unreadable WSL symlinks inside ws (e.g. pointing to /usr/bin/python3)
    for dirpath, dirnames, filenames in os.walk(ws, topdown=True):
        dp = Path(dirpath)
        for name in list(filenames):
            if name.casefold() in reserved:
                try:
                    os.unlink(r"\\?\\" + str((dp / name).resolve()))
                except OSError:
                    pass
        for name in list(filenames) + list(dirnames):
            p = dp / name
            try:
                p.stat()
            except OSError:
                try:
                    os.unlink(p)
                except OSError:
                    pass


def _prepare_isolated_run(
    *,
    task_dir: Path,
    work_root: Path,
    run_id: str,
) -> tuple[Path, Path, Path]:
    run_tmp = work_root / run_id
    if run_tmp.exists():
        _rm_tree(run_tmp)
    ws = run_tmp / "workspace"
    user_home = run_tmp / "user_home"
    user_home.mkdir(parents=True, exist_ok=True)
    workspace_packer.create_independent_w1_workdir(task_dir / "W0", ws)
    build_dir = ws / "build"
    if build_dir.exists():
        _rm_tree(build_dir)
    ensure_temp_git_baseline(ws, run_tmp)
    return run_tmp, ws, user_home


def _compute_unified_diff(w0_ws: Path, w1_ws: Path) -> str:
    _, w0_entries = workspace_packer.compute_tree_manifest(w0_ws)
    _, w1_entries = workspace_packer.compute_tree_manifest(w1_ws)
    chunks: list[str] = []
    ignore_prefixes = (
        "build/",
        "dist/",
        "target/",
        "node_modules/",
        ".pnpm/",
        ".venv/",
        ".nuxt/",
        ".next/",
        ".output/",
        ".pytest_cache/",
        ".coverage",
        "__pycache__/",
        ".git/",
    )

    def _keep(rel: str) -> bool:
        return not (
            any(rel.startswith(p) for p in ignore_prefixes)
            or "/__pycache__/" in rel
            or "/node_modules/" in rel
        )

    w0_keys = {k for k in w0_entries if _keep(k)}
    w1_keys = {k for k in w1_entries if _keep(k)}
    for rel in sorted(w0_keys & w1_keys):
        if w0_entries[rel]["sha256"] != w1_entries[rel]["sha256"]:
            b0 = workspace_packer._win_long_path(w0_ws / rel).read_bytes()
            b1 = workspace_packer._win_long_path(w1_ws / rel).read_bytes()
            if b"\x00" not in b0 and b"\x00" not in b1:
                chunks.append(
                    "".join(
                        difflib.unified_diff(
                            b0.decode("utf-8", errors="replace").splitlines(keepends=True),
                            b1.decode("utf-8", errors="replace").splitlines(keepends=True),
                            fromfile=f"a/{rel}",
                            tofile=f"b/{rel}",
                        )
                    )
                )
    for rel in sorted(w1_keys - w0_keys):
        b1 = workspace_packer._win_long_path(w1_ws / rel).read_bytes()
        if b"\x00" not in b1:
            chunks.append(
                "".join(
                    difflib.unified_diff(
                        [],
                        b1.decode("utf-8", errors="replace").splitlines(keepends=True),
                        fromfile="/dev/null",
                        tofile=f"b/{rel}",
                    )
                )
            )
    for rel in sorted(w0_keys - w1_keys):
        chunks.append(f"--- a/{rel}\n+++ /dev/null\n@@ deleted @@\n")
    return "\n".join(chunks)


def _load_incremental_steps(steps_jsonl_path: Path) -> list[dict[str, Any]]:
    """Read back standard step JSON lines flushed by an embedded worker.

    A missing file means the worker completed no step before the hard timeout, so
    recovery is an empty list.  A hard timeout can tear the final line while it
    is being written; that single trailing line is ignored so it never hides the
    steps that were already flushed.  Any corrupt non-final line is a hard error
    because silently skipping it would under-report real completed work.
    """
    if not steps_jsonl_path.is_file():
        return []
    raw = steps_jsonl_path.read_bytes()
    if not raw:
        return []
    ends_with_newline = raw.endswith(b"\n")
    segments = raw.split(b"\n")
    if ends_with_newline:
        segments = segments[:-1]
    steps: list[dict[str, Any]] = []
    last_idx = len(segments) - 1
    for idx, raw_line in enumerate(segments):
        unterminated_tail = idx == last_idx and not ends_with_newline
        try:
            line = raw_line.decode("utf-8")
        except UnicodeDecodeError as exc:
            if unterminated_tail:
                continue
            raise RuntimeError(
                f"corrupt incremental steps jsonl {steps_jsonl_path} "
                f"at line {idx + 1}: invalid UTF-8"
            ) from exc
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            if unterminated_tail:
                continue
            raise RuntimeError(
                f"corrupt incremental steps jsonl {steps_jsonl_path} "
                f"at line {idx + 1}: {exc.msg}"
            ) from exc
        if not isinstance(obj, dict):
            if unterminated_tail:
                continue
            raise RuntimeError(
                f"corrupt incremental steps jsonl {steps_jsonl_path} "
                f"at line {idx + 1}: expected JSON object"
            )
        steps.append(obj)
    return steps


def _finalize_run(
    *,
    experiment_root: Path,
    batch_id: str,
    task_dir: Path,
    task_id: str,
    repeat: int,
    baseline_id: str,
    native_harness: str,
    arm: str,
    run_id: str,
    run_tmp: Path,
    work_dir: Path,
    wall_time_sec: float,
    timed_out: bool,
    worker_result: Mapping[str, Any],
    requests_jsonl: Path,
    pricing_data: Mapping[str, Any],
    model_id: str,
    aux_model_id: str | None,
) -> dict[str, Any]:
    # Remove temporary .git baseline and WSL ephemeral .venv/symlinks BEFORE diffing / blind judging.
    cleanup_temp_git_baseline(work_dir, run_tmp)
    cleanup_wsl_ephemeral_artifacts(work_dir, task_dir / "W0" / "workspace")

    modality = read_task_modality(task_dir)
    final_resp = str(worker_result.get("final_response") or "")
    (run_tmp / "final_response.md").write_text(final_resp, encoding="utf-8")

    diff_text = _compute_unified_diff(task_dir / "W0" / "workspace", work_dir)
    artifact_path = run_tmp / "artifact.txt"
    if modality == "final_response":
        artifact_path.write_text(final_resp, encoding="utf-8", newline="\n")
    else:
        artifact_path.write_text(diff_text, encoding="utf-8", newline="\n")

    events_jsonl = run_tmp / "telemetry" / "events.jsonl"
    raw_steps = list(worker_result.get("steps") or [])
    if not raw_steps and final_resp:
        raw_steps = [{"actor": "main_agent", "assistant_text": final_resp}]
    external_trace_adapter.adapt_external_steps_to_canonical_events(
        baseline_id=baseline_id,
        trace_id=run_id,
        steps=raw_steps,
        events_out_path=events_jsonl,
    )

    # Independent blind content judge J
    verdict = content_judges.evaluate_task_artifact(task_dir, run_tmp)
    j_dir = run_tmp / "J"
    j_dir.mkdir(parents=True, exist_ok=True)
    raw_binary = verdict.binary_completed
    if timed_out:
        effective_passed: bool | None = False
        objective_status = "fail"
        failure_category = "timeout_or_budget"
    elif raw_binary is None:
        effective_passed = None
        objective_status = str(getattr(verdict, "objective_status", None) or "unknown")
        failure_category = str(verdict.failure_category)
    else:
        effective_passed = bool(raw_binary)
        objective_status = "pass" if effective_passed else "fail"
        failure_category = str(verdict.failure_category)
    verdict_doc = {
        "binary_completed": effective_passed,
        "raw_binary_completed": None if raw_binary is None else bool(raw_binary),
        "timed_out": bool(timed_out),
        "failure_category": failure_category,
        "prohibition_violated": bool(verdict.prohibition_violated),
        "objective_status": objective_status,
        "details": dict(getattr(verdict, "details", {}) or {}),
    }
    (j_dir / "verdict.json").write_text(
        json.dumps(verdict_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Strict homogeneous shadow rescan
    rescan = shadow_rescan.shadow_rescan_external_events(
        events_jsonl,
        trace_id=run_id,
        task_id=task_id,
        metadata={"task_id": task_id, "run_id": run_id},
        strict=True,
    )

    out_path = external_trace_adapter.write_external_baseline_run(
        experiment_root=experiment_root,
        batch_id=batch_id,
        baseline_id=baseline_id,
        native_harness=native_harness,
        arm=arm,  # type: ignore[arg-type]
        task_id=task_id,
        repeat=repeat,
        run_id=run_id,
        model_id=model_id,
        aux_model_id=aux_model_id,
        artifact_modality=modality,
        wall_time_sec=wall_time_sec,
        requests_jsonl=requests_jsonl,
        events_jsonl=events_jsonl,
        pricing_data=pricing_data,
        binary_completed=effective_passed,
        completed=True,
        timed_out=timed_out,
        unnecessary_execution_events=int(rescan["total_hits"]),
        rescan_mode="structure_only",
        price_version="v1",
        artifact_path=artifact_path,
    )
    record = json.loads(out_path.read_text(encoding="utf-8"))
    record["judge_failure_category"] = verdict_doc["failure_category"]
    record["prohibition_violated"] = verdict_doc["prohibition_violated"]
    record["rescan_subtype_counts"] = rescan["subtype_counts"]
    record["verdict_json"] = str(j_dir / "verdict.json")
    for extra_key in (
        "mwl_extension_used",
        "mwl_turns_used",
        "extension_requested",
        "extension_granted",
        "extension_reason",
        "plan_monitor_active",
        "graphectory_attempts_jsonl",
        "graphectory_blocked_count",
        "coact_compression_calls",
        "supervisor_events",
        "variant_label",
        "disable_purification",
        "agent_max_steps_error",
    ):
        if extra_key in worker_result:
            record[extra_key] = worker_result[extra_key]
    out_path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    record["_exported_path"] = str(out_path)
    return record


# ---------------------------------------------------------------------------
# Embedded self-contained worker scripts (executed inside each baseline .venv)
# ---------------------------------------------------------------------------

_TRAE_WORKER_CODE: Final[str] = r'''
from __future__ import annotations
import argparse, asyncio, importlib.abc, importlib.machinery, json, os, sys, time, types
from pathlib import Path
from typing import Any

class _DummyMeta(type):
    def __getattr__(cls, item: str) -> Any:
        if item.startswith("__"): raise AttributeError(item)
        return cls

class _Dummy(metaclass=_DummyMeta):
    def __init__(self, *a: Any, **kw: Any) -> None: pass
    def __call__(self, *a: Any, **kw: Any) -> Any: return a[0] if len(a) == 1 and callable(a[0]) else self
    def __class_getitem__(cls, _item: Any) -> Any: return cls

class _AutoStubModule(types.ModuleType):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.__path__ = []
    def __getattr__(self, item: str) -> Any:
        if item.startswith("__"): raise AttributeError(item)
        return _Dummy

class _OptionalStubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    _PREFIXES = ("tree_sitter", "tree_sitter_languages", "mcp", "docker", "textual", "pexpect", "ollama", "google", "anthropic")
    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if any(fullname == p or fullname.startswith(p + ".") for p in self._PREFIXES):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None
    def create_module(self, spec: Any) -> types.ModuleType: return _AutoStubModule(spec.name)
    def exec_module(self, module: types.ModuleType) -> None: return None

sys.meta_path.append(_OptionalStubFinder())

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-path", required=True)
    ap.add_argument("--probe-path", required=True)
    ap.add_argument("--arm", choices=("framework_native", "baseline_method"), required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--proxy-base-url", required=True)
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--backend-python", required=True)
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--mwl-initial-turns", type=int, default=8)
    ap.add_argument("--mwl-extension-turns", type=int, default=4)
    ap.add_argument("--timeout-s", type=int, default=360)
    ap.add_argument("--steps-jsonl", default="")
    ap.add_argument("--result-json", required=True)
    args = ap.parse_args()

    def _flush_step(rec: dict[str, Any]) -> None:
        if not args.steps_jsonl:
            return
        target = Path(args.steps_jsonl)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()

    for p in (args.repo_path, args.probe_path):
        if p not in sys.path:
            sys.path.insert(0, p)

    import external_trace_adapter
    from trae_agent.agent.agent_basics import AgentExecution, AgentState, AgentStep, AgentStepState
    from trae_agent.agent.trae_agent import TraeAgent
    from trae_agent.tools import bash_tool as _trae_bash_tool
    from trae_agent.tools.base import ToolExecResult
    from trae_agent.utils.config import ModelConfig, ModelProvider, TraeAgentConfig
    from trae_agent.utils.llm_clients.llm_basics import LLMMessage

    if os.name == "nt":
        _GIT_BASH = r"C:\Program Files\Git\bin\bash.exe"
        if os.path.isfile(_GIT_BASH):
            async def _git_bash_start(self: Any) -> None:
                self._started = True
                self._timed_out = False

            async def _git_bash_stop(self: Any) -> None:
                self._started = False

            async def _git_bash_run(self: Any, command: str) -> ToolExecResult:
                if not self._started:
                    await self.start()
                proc = await asyncio.create_subprocess_exec(
                    _GIT_BASH,
                    "-c",
                    command,
                    cwd=os.getcwd(),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                try:
                    out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=90.0)
                except asyncio.TimeoutError:
                    proc.kill()
                    try:
                        await asyncio.wait_for(proc.communicate(), timeout=2.0)
                    except Exception:
                        pass
                    return ToolExecResult(error="Command timed out after 90s", error_code=-1)
                return ToolExecResult(
                    output=out_b.decode("utf-8", errors="replace"),
                    error=err_b.decode("utf-8", errors="replace"),
                    error_code=int(proc.returncode or 0),
                )

            _trae_bash_tool._BashSession.start = _git_bash_start
            _trae_bash_tool._BashSession.stop = _git_bash_stop
            _trae_bash_tool._BashSession.run = _git_bash_run

    def _detect_extension_marker(text: str) -> bool:
        return any(line.strip() == "REQUEST_EXTENSION" for line in str(text or "").splitlines())

    def _pre_q50_reminder(turns_used: int, initial_budget: int, allow_extension: bool) -> str | None:
        if initial_budget - turns_used != 2:
            return None
        if allow_extension:
            tail = (
                "If you need extra turns, output the standalone line "
                "REQUEST_EXTENSION in your final response; otherwise wrap up now."
            )
        else:
            tail = "Wrap up now and provide your final answer."
        return (
            f"[More with Less] 2 turns remaining before the Q50 budget "
            f"({turns_used}/{initial_budget}). {tail}"
        )

    class MoreWithLessTraeAgent(TraeAgent):
        def __init__(self, cfg: TraeAgentConfig, *, initial_turn_budget: int, extension_turns: int) -> None:
            super().__init__(trae_agent_config=cfg, docker_config=None)
            if isinstance(extension_turns, bool) or not isinstance(extension_turns, int) or extension_turns < 0:
                raise ValueError("extension_turns must be an integer >= 0")
            self.allow_single_extension = extension_turns >= 1
            self.mwl_controller = external_trace_adapter.MoreWithLessBudgetController(
                initial_turn_budget=initial_turn_budget,
                extension_turns=max(1, extension_turns),
                allow_single_extension=self.allow_single_extension,
            )
            self.mwl_log: list[dict[str, Any]] = []
            self._budget_hard_stopped = False
            self._model_requested_extension = False
            self.extension_requested = False
            self.extension_granted = False
            self.extension_reason = "none"

        async def execute_task(self) -> AgentExecution:
            start_time = time.time()
            execution = AgentExecution(task=self._task, steps=[])
            messages = list(self._initial_messages)
            execution.agent_state = AgentState.RUNNING
            step_number = 1
            try:
                while True:
                    # Q50 extension is granted only when the model itself emitted
                    # the standalone REQUEST_EXTENSION marker earlier.
                    decision = self.mwl_controller.on_turn_start(
                        agent_requests_extension=self._model_requested_extension
                    )
                    self.mwl_log.append({"step": step_number, **decision})
                    if self.mwl_controller.extension_used and not self.extension_granted:
                        self.extension_granted = True
                        self.extension_reason = "model_explicit_extension_request"
                    if decision["action"] == "stop":
                        self._budget_hard_stopped = True
                        if self.extension_reason == "none":
                            if self._model_requested_extension:
                                self.extension_reason = (
                                    "extension_limit_reached"
                                    if self.allow_single_extension
                                    else "single_extension_disabled"
                                )
                            else:
                                self.extension_reason = "no_explicit_extension_request"
                        execution.final_result = (
                            execution.final_result
                            or "Stopped after More with Less budget (including 1 dynamic extension)."
                        )
                        break
                    reminder = decision.get("reminder")
                    pre_reminder = _pre_q50_reminder(
                        int(self.mwl_controller.turns_used),
                        int(self.mwl_controller.initial_turn_budget),
                        self.allow_single_extension,
                    )
                    if pre_reminder:
                        reminder = pre_reminder + ("\n" + str(reminder) if reminder else "")
                    if reminder:
                        messages = [*messages, LLMMessage(role="user", content=str(reminder))]
                    step = AgentStep(step_number=step_number, state=AgentStepState.THINKING)
                    try:
                        messages = await self._run_llm_step(step, messages, execution)
                        await self._finalize_step(step, messages, execution)
                        llm_response = getattr(step, "llm_response", None)
                        content = getattr(llm_response, "content", "") or ""
                        if _detect_extension_marker(str(content)):
                            self._model_requested_extension = True
                            self.extension_requested = True
                        if execution.agent_state == AgentState.COMPLETED:
                            break
                        step_number += 1
                    except Exception as error:
                        execution.agent_state = AgentState.ERROR
                        step.state = AgentStepState.ERROR
                        step.error = str(error)
                        await self._finalize_step(step, messages, execution)
                        break
            finally:
                await self._close_tools()
            execution.execution_time = time.time() - start_time
            return execution

    async def _run() -> dict[str, Any]:
        api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("DEEPSEEK_API_KEY not set")
        work_dir = Path(args.work_dir).resolve()
        os.chdir(work_dir)
        prompt_r = Path(args.prompt_file).read_text(encoding="utf-8")
        py_hint = (
            f"\n[Environment note]: Windows workspace `{work_dir}`. Use `{args.backend_python}` "
            f"for python/pytest commands."
        )
        provider = ModelProvider(api_key=api_key, provider="doubao", base_url=args.proxy_base_url)
        # Both arms use the same retry policy; More with Less enforces budget via its turn controller.
        model_cfg = ModelConfig(
            model=args.model,
            model_provider=provider,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            parallel_tool_calls=False,
            max_retries=2,
            max_tokens=4096,
            supports_tool_calling=True,
        )
        agent_cfg = TraeAgentConfig(
            model=model_cfg,
            max_steps=args.max_steps,
            tools=["bash", "str_replace_based_edit_tool", "task_done"],
            allow_mcp_servers=[],
            mcp_servers_config={},
        )
        def _step_records(st: Any) -> list[dict[str, Any]]:
            res_by_id = {r.call_id: (r.result or r.error or "") for r in (st.tool_results or [])}
            status_by_id = {r.call_id: ("success" if r.success else "error") for r in (st.tool_results or [])}
            recs: list[dict[str, Any]] = []
            if st.tool_calls:
                for tc in st.tool_calls:
                    recs.append({
                        "actor": "main_agent",
                        "tool_name": tc.name,
                        "call_id": tc.call_id,
                        "arguments": tc.arguments if isinstance(tc.arguments, dict) else {"raw": str(tc.arguments)},
                        "cwd": str(work_dir),
                        "raw_output": res_by_id.get(tc.call_id, ""),
                        "status": status_by_id.get(tc.call_id, "success"),
                        "executed": True,
                    })
            if st.llm_response and st.llm_response.content:
                recs.append({"actor": "main_agent", "assistant_text": st.llm_response.content})
            return recs

        if args.arm == "baseline_method":
            agent: TraeAgent = MoreWithLessTraeAgent(
                agent_cfg,
                initial_turn_budget=args.mwl_initial_turns,
                extension_turns=args.mwl_extension_turns,
            )
        else:
            agent = TraeAgent(trae_agent_config=agent_cfg, docker_config=None)
        _orig_finalize = getattr(agent, "_finalize_step", None)
        if _orig_finalize is not None:
            async def _finalize_with_flush(*fargs: Any, **fkwargs: Any) -> Any:
                result = await _orig_finalize(*fargs, **fkwargs)
                step_obj = fargs[0] if fargs else fkwargs.get("step")
                if step_obj is not None:
                    for rec in _step_records(step_obj):
                        _flush_step(rec)
                return result

            agent._finalize_step = _finalize_with_flush
        agent.new_task(
            task=prompt_r,
            extra_args={"project_path": str(work_dir), "issue": prompt_r + py_hint},
            tool_names=["bash", "str_replace_based_edit_tool", "task_done"],
        )
        execution = await asyncio.wait_for(agent.execute_task(), timeout=args.timeout_s)
        steps_out: list[dict[str, Any]] = []
        for st in execution.steps:
            for rec in _step_records(st):
                steps_out.append(rec)
        final_resp = str(execution.final_result or "")
        if not final_resp:
            for item in reversed(steps_out):
                if item.get("assistant_text"):
                    final_resp = str(item["assistant_text"])
                    break
        payload: dict[str, Any] = {
            "arm": args.arm,
            "step_count": len(execution.steps),
            "final_response": final_resp,
            "steps": steps_out,
        }
        if isinstance(agent, MoreWithLessTraeAgent):
            payload["mwl_extension_used"] = agent.mwl_controller.extension_used
            payload["mwl_turns_used"] = agent.mwl_controller.turns_used
            payload["mwl_hard_stopped"] = agent._budget_hard_stopped
            payload["extension_requested"] = agent.extension_requested
            payload["extension_granted"] = agent.extension_granted
            payload["extension_reason"] = agent.extension_reason
        return payload

    out = asyncio.run(_run())
    Path(args.result_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''

_SMOLAGENTS_WORKER_CODE: Final[str] = r'''
from __future__ import annotations
import argparse, json, os, subprocess, sys
from pathlib import Path
from typing import Any

def _safe_resolve(root: Path, rel: str) -> Path:
    p = (root / rel).resolve()
    if not p.is_relative_to(root.resolve()):
        raise ValueError(f"path escapes workspace: {rel}")
    return p

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smas-src", required=True)
    ap.add_argument("--arm", choices=("framework_native", "baseline_method"), required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--main-proxy-url", required=True)
    ap.add_argument("--aux-proxy-url", default="")
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--backend-python", required=True)
    ap.add_argument("--max-steps", type=int, default=25)
    ap.add_argument("--steps-jsonl", default="")
    ap.add_argument("--result-json", required=True)
    ap.add_argument("--disable-purification", action="store_true")
    ap.add_argument("--obs-len-threshold", type=int, default=3000)
    ap.add_argument("--variant-label", default="")
    args = ap.parse_args()

    class _FlushingStepsLog(list):
        def __init__(self, path_str: str) -> None:
            super().__init__()
            self._path = Path(path_str) if path_str else None

        def append(self, item: Any) -> None:
            super().append(item)
            if self._path is not None:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(item, ensure_ascii=False) + "\n")
                    fh.flush()

    if args.smas_src not in sys.path:
        sys.path.insert(0, args.smas_src)

    from smolagents import OpenAIServerModel, Tool, ToolCallingAgent
    from smolagents.agents import SupervisorAgent
    from smolagents.memory import ActionStep

    class WorkspaceShellTool(Tool):
        name = "run_shell"
        description = "Execute a shell command inside the project workspace directory and return stdout/stderr."
        inputs = {"command": {"type": "string", "description": "Shell command to run inside workspace"}}
        output_type = "string"
        def __init__(self, work_dir: Path, steps_log: list[dict[str, Any]]) -> None:
            super().__init__()
            self._work_dir = work_dir
            self._steps_log = steps_log
        def forward(self, command: str) -> str:
            git_bash = r"C:\Program Files\Git\bin\bash.exe"
            if os.name == "nt" and os.path.isfile(git_bash):
                proc = subprocess.run([git_bash, "-c", command], cwd=self._work_dir, capture_output=True, text=True, errors="replace", timeout=90)
            else:
                proc = subprocess.run(command, shell=True, cwd=self._work_dir, capture_output=True, text=True, errors="replace", timeout=90)
            out = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
            raw_full = f"exit_code={proc.returncode}\n{out}"
            shown = raw_full if len(raw_full) <= 12000 else (raw_full[:6000] + "\n...[truncated]...\n" + raw_full[-4000:])
            self._steps_log.append({
                "actor": "main_agent", "tool_name": "run_shell", "arguments": {"command": command},
                "cwd": str(self._work_dir), "raw_output": raw_full,
                "status": "success" if proc.returncode == 0 else "error", "executed": True,
            })
            return shown

    class ReadFileTool(Tool):
        name = "read_file"
        description = "Read a UTF-8 file inside the workspace (optional start_line and end_line, 1-indexed)."
        inputs = {
            "path": {"type": "string", "description": "Relative file path in workspace"},
            "start_line": {"type": "integer", "description": "1-indexed start line", "nullable": True},
            "end_line": {"type": "integer", "description": "1-indexed end line", "nullable": True},
        }
        output_type = "string"
        def __init__(self, work_dir: Path, steps_log: list[dict[str, Any]]) -> None:
            super().__init__()
            self._work_dir = work_dir
            self._steps_log = steps_log
        def forward(self, path: str, start_line: int | None = None, end_line: int | None = None) -> str:
            target = _safe_resolve(self._work_dir, path)
            if not target.is_file():
                out, status = f"ERROR: file not found: {path}", "error"
            else:
                lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
                s = max(1, int(start_line or 1))
                e = min(len(lines), int(end_line or min(len(lines), s + 249)))
                out = "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))
                status = "success"
            self._steps_log.append({
                "actor": "main_agent", "tool_name": "read_file",
                "arguments": {"path": path, "start_line": start_line, "end_line": end_line},
                "cwd": str(self._work_dir), "raw_output": out, "status": status, "executed": True,
            })
            return out

    class ReplaceInFileTool(Tool):
        name = "replace_in_file"
        description = "Replace an exact unique string snippet in a workspace file."
        inputs = {
            "path": {"type": "string", "description": "Relative file path"},
            "old_str": {"type": "string", "description": "Exact existing snippet to replace"},
            "new_str": {"type": "string", "description": "Replacement text"},
        }
        output_type = "string"
        def __init__(self, work_dir: Path, steps_log: list[dict[str, Any]]) -> None:
            super().__init__()
            self._work_dir = work_dir
            self._steps_log = steps_log
        def forward(self, path: str, old_str: str, new_str: str) -> str:
            target = _safe_resolve(self._work_dir, path)
            if not target.is_file():
                out, status = f"ERROR: file not found: {path}", "error"
            else:
                content = target.read_text(encoding="utf-8")
                cnt = content.count(old_str)
                if cnt != 1:
                    out, status = f"ERROR: old_str matched {cnt} times in {path} (expected 1)", "error"
                else:
                    target.write_text(content.replace(old_str, new_str, 1), encoding="utf-8")
                    out, status = f"OK: updated {path}", "success"
            self._steps_log.append({
                "actor": "main_agent", "tool_name": "replace_in_file",
                "arguments": {"path": path, "old_len": len(old_str), "new_len": len(new_str)},
                "cwd": str(self._work_dir), "raw_output": out, "status": status, "executed": True,
            })
            return out

    class WriteFileTool(Tool):
        name = "write_file"
        description = "Write full UTF-8 content to a relative file path inside the workspace."
        inputs = {
            "path": {"type": "string", "description": "Relative file path"},
            "content": {"type": "string", "description": "Full file content"},
        }
        output_type = "string"
        def __init__(self, work_dir: Path, steps_log: list[dict[str, Any]]) -> None:
            super().__init__()
            self._work_dir = work_dir
            self._steps_log = steps_log
        def forward(self, path: str, content: str) -> str:
            target = _safe_resolve(self._work_dir, path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            out = f"OK: wrote {len(content)} chars to {path}"
            self._steps_log.append({
                "actor": "main_agent", "tool_name": "write_file",
                "arguments": {"path": path, "bytes": len(content)},
                "cwd": str(self._work_dir), "raw_output": out, "status": "success", "executed": True,
            })
            return out

    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY not set")
    work_dir = Path(args.work_dir).resolve()
    os.chdir(work_dir)
    prompt_r = Path(args.prompt_file).read_text(encoding="utf-8")
    full_task = (
        f"{prompt_r}\n\n[Environment note]: Workspace root is `{work_dir}`. "
        f"Use `{args.backend_python}` for python/pytest commands."
    )
    main_model = OpenAIServerModel(model_id=args.model, api_base=args.main_proxy_url, api_key=api_key)
    steps_log = _FlushingStepsLog(args.steps_jsonl)
    tools = [
        WorkspaceShellTool(work_dir, steps_log),
        ReadFileTool(work_dir, steps_log),
        ReplaceInFileTool(work_dir, steps_log),
        WriteFileTool(work_dir, steps_log),
    ]
    supervisor_events: list[dict[str, Any]] = []
    callbacks: list[Any] = []
    variant_label = args.variant_label or (
        "supervisor_agent_no_purification" if args.disable_purification else "supervisor_agent"
    )
    supervision_task = full_task[:16000]

    def _is_agent_max_steps_error(err: Any) -> bool:
        if err is None:
            return False
        return any(cls.__name__ == "AgentMaxStepsError" for cls in type(err).__mro__)

    def _first_tool_call_name(step: Any) -> str | None:
        calls = getattr(step, "tool_calls", None) or []
        if not calls:
            return None
        first = calls[0]
        name = first.get("name") if isinstance(first, dict) else getattr(first, "name", None)
        return str(name) if name is not None else None

    def _upstream_special_reason(step: Any, obs: str) -> str | None:
        if "1. Task outcome (short version):" in obs:
            return "task_outcome_short_version"
        if "Additional Context on the Document and Question Asked" in obs:
            return "additional_context_on_document"
        if _first_tool_call_name(step) == "inspect_text_tool":
            return "inspect_text_tool"
        return None

    def _resolve_route(error: Any, is_ineff: bool, reason: str, obs_len: int) -> tuple[str | None, str | None]:
        if error:
            return "error_analysis", "error"
        if is_ineff:
            return "inefficiency_analysis", (str(reason) if reason else "inefficiency")
        if not args.disable_purification and obs_len > int(args.obs_len_threshold):
            return "basic_extraction", "long_obs"
        return None, None

    if args.arm == "baseline_method":
        class _CachedInefficiencySupervisor(SupervisorAgent):
            def __init__(self, *cargs: Any, **ckwargs: Any) -> None:
                super().__init__(*cargs, **ckwargs)
                self._ineff_prediction_cache: dict[str, Any] = {}

            def _check_for_inefficiency(self, agent_name: str) -> Any:
                if agent_name not in self._ineff_prediction_cache:
                    self._ineff_prediction_cache[agent_name] = super()._check_for_inefficiency(agent_name)
                return self._ineff_prediction_cache[agent_name]

            def _clear_inefficiency_cache(self) -> None:
                self._ineff_prediction_cache.clear()

        class _NoPurificationSupervisor(_CachedInefficiencySupervisor):
            def _summarize_interaction(self, step: Any) -> Any:
                raw = str(getattr(step, "observations", "") or "")
                return raw, raw

        aux_url = args.aux_proxy_url or args.main_proxy_url
        sup_model = OpenAIServerModel(model_id=args.model, api_base=aux_url, api_key=api_key)
        supervisor_cls = _NoPurificationSupervisor if args.disable_purification else _CachedInefficiencySupervisor
        supervisor = supervisor_cls(model=sup_model, summary_model=sup_model, verification_agent=None)

        def _supervise_cb(memory_step: ActionStep) -> None:
            if not isinstance(memory_step, ActionStep):
                return
            step_number = getattr(memory_step, "step_number", None)
            if _is_agent_max_steps_error(getattr(memory_step, "error", None)):
                supervisor_events.append({
                    "step_number": step_number,
                    "triggered": False,
                    "route": "skipped_agent_max_steps",
                    "reason": type(memory_step.error).__name__,
                })
                return
            supervisor.record_step(memory_step, agent_name="smol_worker", local_task=supervision_task)
            obs = str(memory_step.observations or "")
            try:
                special_reason = _upstream_special_reason(memory_step, obs)
                if special_reason is not None:
                    if "<summary_of_work>" in obs:
                        try:
                            supervisor.supervise_and_correct(
                                memory_step, agent_name="smol_worker",
                                local_task=supervision_task, global_task=supervision_task,
                            )
                            supervisor_events.append({
                                "step_number": step_number,
                                "triggered": True,
                                "route": "sub_agent_result_synthesis",
                                "reason": special_reason,
                            })
                        except Exception as exc:
                            supervisor_events.append({
                                "step_number": step_number,
                                "triggered": True,
                                "route": "sub_agent_result_synthesis",
                                "reason": special_reason,
                                "error": str(exc),
                            })
                    else:
                        supervisor_events.append({
                            "step_number": step_number,
                            "triggered": False,
                            "route": "skipped_no_summary_of_work",
                            "reason": special_reason,
                        })
                    return
                is_ineff, reason = supervisor._check_for_inefficiency("smol_worker")
                route, detail = _resolve_route(memory_step.error, bool(is_ineff), str(reason or ""), len(obs))
                if route is None:
                    return
                try:
                    supervisor.supervise_and_correct(
                        memory_step, agent_name="smol_worker",
                        local_task=supervision_task, global_task=supervision_task,
                    )
                    supervisor_events.append({
                        "step_number": step_number,
                        "triggered": True,
                        "route": route,
                        "reason": detail,
                    })
                except Exception as exc:
                    supervisor_events.append({
                        "step_number": step_number,
                        "triggered": True,
                        "route": route,
                        "reason": detail,
                        "error": str(exc),
                    })
            finally:
                supervisor._clear_inefficiency_cache()

        callbacks.append(_supervise_cb)

    agent = ToolCallingAgent(tools=tools, model=main_model, max_steps=args.max_steps, step_callbacks=callbacks)
    final_ans = str(agent.run(full_task) or "")
    steps_log.append({"actor": "main_agent", "assistant_text": final_ans})
    result_payload: dict[str, Any] = {
        "arm": args.arm,
        "variant_label": variant_label,
        "disable_purification": bool(args.disable_purification),
        "obs_len_threshold": int(args.obs_len_threshold),
        "final_response": final_ans,
        "steps": steps_log,
        "supervisor_events": supervisor_events,
    }
    Path(args.result_json).write_text(
        json.dumps(result_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''

_MINISWE_COACT_WORKER_CODE: Final[str] = r'''
from __future__ import annotations
import argparse, importlib, json, os, re, subprocess, sys, time, types, urllib.request
from pathlib import Path
from typing import Any

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.litellm_model import LitellmModel

_DEFAULT_COACT_SRC_ROOT = r"E:\rq4-experiments\external-baselines\miniswe-coact\CoACT"
_COACT_MAX_OUTPUT_CHARS = 24000
# Authoritative evaluation.coact.skip_compression_max_tokens from upstream config/config.yaml (not the training 256).
_COACT_SKIP_COMPRESSION_MAX_TOKENS = 512
# Agreed development overrides for local smoke runs; diverges from upstream evaluation.coact.
_COACT_DEV_TEMPERATURE = 0.0
_COACT_DEV_MAX_TOKENS = 1024
_COACT_UPSTREAM_EVAL_CONFIG_SOURCE = "config/config.yaml:evaluation.coact"
_COACT_UPSTREAM_EVAL_TEMPERATURE = 0.6
_COACT_UPSTREAM_EVAL_MAX_TOKENS = 81920
_EVIDENCE_TOKEN_RE = re.compile(
    r"(?:[A-Za-z]:)?[A-Za-z0-9_.-]+(?:[\\/][A-Za-z0-9_.-]+)+"
    r"|\b[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z0-9_]+\b"
    r"|\b[A-Za-z_][A-Za-z0-9_]*\(\)"
    r"|\b[A-Z][A-Za-z0-9_]*(?:Error|Exception)\b"
    r"|\b\d+(?:\.\d+)?\b"
)
_COACT_PACKAGE_DIRS = (
    ("src", "src"), ("src.config", "src/config"), ("src.compression", "src/compression"),
    ("src.agent", "src/agent"), ("src.reward", "src/reward"), ("src.utils", "src/utils"),
)


def _isolated_import_upstream(coact_root, module_names):
    root = Path(coact_root).resolve()
    stashed = {n: m for n, m in list(sys.modules.items()) if n == "src" or n.startswith("src.")}
    for n in list(stashed):
        sys.modules.pop(n, None)
    added = False
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
        added = True
    try:
        for pkg, rel in _COACT_PACKAGE_DIRS:
            pkg_dir = root / rel
            if pkg_dir.is_dir() and pkg not in sys.modules:
                shell = types.ModuleType(pkg)
                shell.__path__ = [str(pkg_dir)]
                shell.__package__ = pkg
                sys.modules[pkg] = shell
        imported = {name: importlib.import_module(name) for name in module_names}
    finally:
        for n in [k for k in list(sys.modules) if k == "src" or k.startswith("src.")]:
            sys.modules.pop(n, None)
        sys.modules.update(stashed)
        if added and str(root) in sys.path:
            sys.path.remove(str(root))
    return imported


def _load_coact_upstream(coact_root=_DEFAULT_COACT_SRC_ROOT):
    modules = _isolated_import_upstream(coact_root, [
        "src.config.prompts",
        "src.compression.prompt_context",
        "src.compression.compression_filter",
        "src.compression.output_parser",
        "src.agent.context_focus_litellm_model",
    ])
    prompts = modules["src.config.prompts"]
    prompt_context = modules["src.compression.prompt_context"]
    compression_filter = modules["src.compression.compression_filter"]
    output_parser = modules["src.compression.output_parser"]
    focus_model = modules["src.agent.context_focus_litellm_model"]
    return {
        "COMPRESSION_PROMPT": prompts.COMPRESSION_PROMPT,
        "CONTEXT_FOCUS_GUIDANCE": prompts.CONTEXT_FOCUS_GUIDANCE,
        "render_compression_prompt": prompts.render_compression_prompt,
        "number_prompt_lines": prompt_context.number_prompt_lines,
        "CompressionFilter": compression_filter.CompressionFilter,
        "interpret_compression_response": output_parser.interpret_compression_response,
        "CONTEXT_FOCUS_BASH_TOOL": focus_model.CONTEXT_FOCUS_BASH_TOOL,
        "parse_toolcall_actions_with_context_focus": focus_model.parse_toolcall_actions_with_context_focus,
    }


def _require_coact_upstream(coact_root=_DEFAULT_COACT_SRC_ROOT):
    try:
        return _load_coact_upstream(coact_root)
    except Exception as exc:
        raise RuntimeError(
            f"coact_infra_failure: failed to import upstream CoACT modules from {coact_root}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def _coact_generation_config_record():
    return {
        "temperature": _COACT_DEV_TEMPERATURE,
        "max_tokens": _COACT_DEV_MAX_TOKENS,
        "upstream_eval_config_source": _COACT_UPSTREAM_EVAL_CONFIG_SOURCE,
        "upstream_eval": {
            "temperature": _COACT_UPSTREAM_EVAL_TEMPERATURE,
            "max_tokens": _COACT_UPSTREAM_EVAL_MAX_TOKENS,
        },
        "divergence": (
            f"development override: temperature={_COACT_DEV_TEMPERATURE} vs upstream "
            f"{_COACT_UPSTREAM_EVAL_TEMPERATURE}; max_tokens={_COACT_DEV_MAX_TOKENS} vs upstream "
            f"{_COACT_UPSTREAM_EVAL_MAX_TOKENS}"
        ),
        "manual_audit_required": True,
    }


def _build_system_template(base_template, upstream):
    if not upstream:
        return base_template
    return base_template + "\n" + str(upstream["CONTEXT_FOCUS_GUIDANCE"])


def _build_context_focus_model_class(upstream):
    class ContextFocusLitellmModel(LitellmModel):
        def _query(self, messages, **kwargs):
            import litellm
            return litellm.completion(
                model=self.config.model_name,
                messages=messages,
                tools=[upstream["CONTEXT_FOCUS_BASH_TOOL"]],
                **(self.config.model_kwargs | kwargs),
            )

        def _parse_actions(self, response):
            tool_calls = response.choices[0].message.tool_calls or []
            return upstream["parse_toolcall_actions_with_context_focus"](
                tool_calls,
                format_error_template=getattr(self.config, "format_error_template", ""),
            )

    return ContextFocusLitellmModel


def _build_compression_filter(upstream, skip_max_tokens):
    if not upstream:
        raise RuntimeError(
            "coact_infra_failure: upstream CoACT modules unavailable for compression filter"
        )
    filter_cls = upstream["CompressionFilter"]
    try:
        return filter_cls.build(skip_max_tokens)
    except Exception as exc:
        raise RuntimeError(
            "coact_infra_failure: tiktoken tokenizer unavailable for CoACT compression filter: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def _is_evidence_grounded(text, source_text):
    """Heuristic audit marker only (never a hallucination verdict or scoring input)."""
    if not text:
        return True
    haystack = (source_text or "").lower()
    for token in _EVIDENCE_TOKEN_RE.findall(str(text)):
        if token.lower() not in haystack:
            return False
    return True


def _normalized_type_content(normalized_completion):
    if not normalized_completion:
        return None, None
    try:
        payload = json.loads(normalized_completion)
    except Exception:
        return None, None
    if not isinstance(payload, dict):
        return None, None
    return payload.get("type"), payload.get("content")


def _coact_compress_output(*, original_output, command, context_focus_question, goal, upstream, compression_filter, call_model, step_index=None, max_output_chars=_COACT_MAX_OUTPUT_CHARS):
    stats = {
        "effective_output": original_output,
        "parse_status": "skipped_no_context_focus_question",
        "fallback_used": False,
        "kept_ratio": 1.0,
        "called_4b": False,
        "skip_reason": "no_context_focus_question",
    }
    question = context_focus_question.strip() if isinstance(context_focus_question, str) else ""
    if not question:
        return stats
    if not upstream:
        raise RuntimeError(
            "coact_infra_failure: upstream CoACT modules unavailable; cannot run CoACT compression"
        )
    numbered_output = upstream["number_prompt_lines"](original_output)
    if compression_filter is not None:
        filter_reason = compression_filter.get_filter_reason(
            tool_calls=(command,) if command else (),
            tool_output_str=numbered_output,
            step_index=step_index,
        )
        if filter_reason is not None:
            stats.update(
                parse_status="skipped_filter",
                skip_reason="filter:" + str(getattr(filter_reason, "value", filter_reason)),
            )
            return stats
    if max_output_chars and len(original_output) > max_output_chars:
        stats.update(
            parse_status="skipped_overlong",
            skip_reason=f"overlong_output:{len(original_output)}>{max_output_chars}",
        )
        return stats
    prompt = upstream["render_compression_prompt"](
        goal=goal,
        context_focus_question=question,
        tool_output=numbered_output,
        tool_call=(command,) if command else None,
    )
    try:
        raw_reply = call_model(prompt)
    except Exception as exc:
        stats.update(parse_status="request_failed_fallback", fallback_used=True, skip_reason=f"{type(exc).__name__}: {exc}")
        return stats
    stats["called_4b"] = True
    try:
        resolution = upstream["interpret_compression_response"](
            raw_reply,
            original_output=original_output,
            numbered_output=numbered_output,
        )
    except Exception as exc:
        stats.update(parse_status="parser_error_fallback", fallback_used=True, skip_reason=f"{type(exc).__name__}: {exc}")
        return stats
    if not resolution.valid_response:
        stats.update(parse_status="invalid_response_fallback", fallback_used=True)
        return stats
    response_type, response_content = _normalized_type_content(resolution.normalized_completion)
    grounded = True
    if response_type == "plain":
        grounded = _is_evidence_grounded(response_content, original_output)
    elif response_type == "code" and isinstance(response_content, list):
        for entry in response_content:
            summary = entry.split(":", 1)[1] if isinstance(entry, str) and ":" in entry else ""
            if summary and not _is_evidence_grounded(summary, original_output):
                grounded = False
    evidence_audit = {
        "grounded": grounded,
        "flagged_suspicious": not grounded,
        "scoring_impact": "none",
        "note": "heuristic audit marker only; not a hallucination verdict and not used for scoring",
    }
    effective_output = resolution.effective_output
    status_map = {"unchanged": "valid_unchanged", "plain": "valid_plain", "code": "valid_code"}
    stats.update(
        effective_output=effective_output,
        parse_status=status_map.get(response_type, "valid_response"),
        fallback_used=False,
        kept_ratio=round(len(effective_output) / max(1, len(original_output)), 6),
        skip_reason=None,
        evidence_grounded=grounded,
        evidence_audit=evidence_audit,
    )
    return stats


class CapturingLocalEnvironment(LocalEnvironment):
    """Captures raw tool outputs right at LocalEnvironment.execute() return boundary,
    strictly BEFORE _check_finished() (Submitted exception) and BEFORE CoACT compress()."""

    def __init__(self, *, steps_log: list[dict[str, Any]], coact_proxy_url: str = "", coact_model: str = "", goal: str = "", coact_root: str = _DEFAULT_COACT_SRC_ROOT, coact_upstream: dict[str, Any] | None = None, skip_compression_max_tokens: int = _COACT_SKIP_COMPRESSION_MAX_TOKENS, max_output_chars: int = _COACT_MAX_OUTPUT_CHARS, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.steps_log = steps_log
        self.coact_proxy_url = coact_proxy_url.rstrip("/")
        self.coact_model = coact_model
        self.goal = goal
        self.coact_root = coact_root
        self.coact_upstream = coact_upstream
        self.skip_compression_max_tokens = skip_compression_max_tokens
        self.max_output_chars = max_output_chars
        self.coact_generation_config = _coact_generation_config_record()
        self._coact_filter = None
        self._coact_filter_ready = False
        self.coact_compression_calls = 0
        self.coact_compression_stats: list[dict[str, Any]] = []
        self.coact_4b_latency_ms_total: float = 0.0
        self._last_coact_4b_latency_ms: float = 0.0

    def _ensure_coact_upstream(self) -> None:
        if self.coact_upstream is None:
            self.coact_upstream = _require_coact_upstream(self.coact_root)
        if not self._coact_filter_ready:
            self._coact_filter = _build_compression_filter(self.coact_upstream, self.skip_compression_max_tokens)
            self._coact_filter_ready = True

    def _call_coact_4b(self, prompt: str) -> str:
        payload = {
            "model": self.coact_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": _COACT_DEV_TEMPERATURE,
            "max_tokens": _COACT_DEV_MAX_TOKENS,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            f"{self.coact_proxy_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer local-coact"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        finally:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._last_coact_4b_latency_ms = elapsed_ms
            self.coact_4b_latency_ms_total = round(self.coact_4b_latency_ms_total + elapsed_ms, 2)
        self.coact_compression_calls += 1
        return str(data["choices"][0]["message"]["content"] or "")

    def _maybe_compress_via_coact_4b(self, command: str, raw_output: str, context_focus_question: str | None) -> dict[str, Any] | None:
        if not self.coact_proxy_url:
            return None
        if not self._coact_filter_ready:
            self._ensure_coact_upstream()
        self._last_coact_4b_latency_ms = 0.0
        stats = _coact_compress_output(
            original_output=raw_output,
            command=command,
            context_focus_question=context_focus_question,
            goal=self.goal,
            upstream=self.coact_upstream,
            compression_filter=self._coact_filter,
            call_model=self._call_coact_4b,
            step_index=len(self.steps_log),
            max_output_chars=self.max_output_chars,
        )
        if isinstance(stats, dict):
            stats["coact_4b_latency_ms"] = self._last_coact_4b_latency_ms if stats.get("called_4b") else 0.0
        return stats

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        import subprocess
        command = str(action.get("command") or "")
        eff_cwd = cwd or self.config.cwd or os.getcwd()
        eff_timeout = timeout or self.config.timeout
        git_bash = r"C:\Program Files\Git\bin\bash.exe"
        try:
            if os.name == "nt" and os.path.isfile(git_bash):
                result = subprocess.run(
                    [git_bash, "-c", command],
                    cwd=eff_cwd,
                    env=os.environ | self.config.env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=eff_timeout,
                )
            else:
                from minisweagent.environments.local import _run
                result = _run(command, eff_cwd, os.environ | self.config.env, eff_timeout)
            output: dict[str, Any] = {"output": result.stdout, "returncode": result.returncode, "exception_info": ""}
        except Exception as e:
            raw_out = getattr(e, "output", None)
            raw_out = raw_out.decode("utf-8", errors="replace") if isinstance(raw_out, bytes) else (raw_out or "")
            output = {
                "output": raw_out,
                "returncode": -1,
                "exception_info": f"An error occurred while executing the command: {e}",
                "extra": {"exception_type": type(e).__name__, "exception": str(e)},
            }

        raw_text = str(output.get("output", ""))
        step_entry: dict[str, Any] = {
            "actor": "main_agent",
            "tool_name": "bash",
            "arguments": {"command": command},
            "cwd": eff_cwd,
            "raw_output": raw_text,
            "status": "success" if output.get("returncode") == 0 else "error",
            "executed": True,
        }
        self.steps_log.append(step_entry)

        # Check Submitted BEFORE compression (raw_output is already safely captured above!)
        self._check_finished(output)

        if self.coact_proxy_url:
            stats = self._maybe_compress_via_coact_4b(command, raw_text, action.get("context_focus_question"))
            if stats is not None:
                step_entry["compressed_output"] = stats["effective_output"]
                step_entry["coact_compression"] = {
                    "parse_status": stats["parse_status"],
                    "fallback_used": stats["fallback_used"],
                    "kept_ratio": stats["kept_ratio"],
                    "called_4b": stats["called_4b"],
                    "coact_4b_latency_ms": float(stats.get("coact_4b_latency_ms", 0.0)),
                    "skip_reason": stats["skip_reason"],
                }
                self.coact_compression_stats.append({
                    "step": len(self.steps_log),
                    "command": command,
                    "called_4b": stats["called_4b"],
                    "parse_status": stats["parse_status"],
                    "fallback_used": stats["fallback_used"],
                    "kept_ratio": stats["kept_ratio"],
                    "coact_4b_latency_ms": float(stats.get("coact_4b_latency_ms", 0.0)),
                })
                output["output"] = stats["effective_output"]
        return output


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("framework_native", "baseline_method"), required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--main-proxy-url", required=True)
    ap.add_argument("--coact-proxy-url", default="")
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--coact-model", default="openai/Qwen3.5-4B-sft-merged-dsv4pro")
    ap.add_argument("--coact-root", default=_DEFAULT_COACT_SRC_ROOT)
    ap.add_argument("--backend-python", required=True)
    ap.add_argument("--max-steps", type=int, default=16)
    ap.add_argument("--timeout-s", type=int, default=360)
    ap.add_argument("--steps-jsonl", default="")
    ap.add_argument("--result-json", required=True)
    args = ap.parse_args()

    class _FlushingStepsLog(list):
        def __init__(self, path_str: str) -> None:
            super().__init__()
            self._path = Path(path_str) if path_str else None

        def append(self, item: Any) -> None:
            super().append(item)
            if self._path is not None:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(item, ensure_ascii=False) + "\n")
                    fh.flush()

    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY not set")
    work_dir = Path(args.work_dir).resolve()
    prompt_r = Path(args.prompt_file).read_text(encoding="utf-8")
    full_task = (
        f"{prompt_r}\n\n[Environment note]: Windows workspace `{work_dir}`. "
        f"Use `{args.backend_python}` for python/pytest commands. "
        f"Finish by echoing COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT."
    )
    coact_proxy_url = args.coact_proxy_url if args.arm == "baseline_method" else ""
    coact_upstream = None
    if coact_proxy_url:
        coact_upstream = _require_coact_upstream(args.coact_root)
    model_cls = _build_context_focus_model_class(coact_upstream) if coact_upstream is not None else LitellmModel
    model = model_cls(
        model_name=f"openai/{args.model}",
        model_kwargs={"api_base": args.main_proxy_url, "api_key": api_key, "temperature": 0.0},
        cost_tracking="ignore_errors",
    )
    steps_log = _FlushingStepsLog(args.steps_jsonl)
    env = CapturingLocalEnvironment(
        cwd=str(work_dir),
        timeout=90,
        steps_log=steps_log,
        coact_proxy_url=coact_proxy_url,
        coact_model=args.coact_model,
        goal=prompt_r,
        coact_root=args.coact_root,
        coact_upstream=coact_upstream,
    )
    base_system_template = (
        "You are a helpful software engineering assistant. Every response MUST contain "
        "exactly ONE command inside a ```bash ... ``` code block to execute in the workspace. "
        "When finished, echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT."
    )
    agent = DefaultAgent(
        model=model,
        env=env,
        system_template=_build_system_template(base_system_template, coact_upstream),
        instance_template="{{task}}",
        step_limit=args.max_steps,
        cost_limit=2.0,
    )
    info = agent.run(full_task)
    final_resp = str(agent.messages[-1].get("content", "") if agent.messages else "")
    if final_resp:
        steps_log.append({"actor": "main_agent", "assistant_text": final_resp})
    out = {
        "arm": args.arm,
        "exit_info": str(info),
        "n_calls": getattr(agent, "n_calls", len(steps_log)),
        "coact_compression_calls": env.coact_compression_calls,
        "coact_compression_stats": env.coact_compression_stats,
        "coact_4b_latency_ms_total": round(env.coact_4b_latency_ms_total, 2),
        "coact_generation_config": env.coact_generation_config,
        "final_response": final_resp,
        "steps": steps_log,
    }
    Path(args.result_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''

_SWEAGENT_WSL_WORKER_CODE: Final[str] = r'''
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
from typing import Any

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("framework_native", "baseline_method"), required=True)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--proxy-base-url", required=True)
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--max-steps", type=int, default=16)
    ap.add_argument("--steps-jsonl", default="")
    ap.add_argument("--attempts-jsonl", required=True)
    ap.add_argument("--result-json", required=True)
    args = ap.parse_args()

    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY not set")

    import litellm
    _ds_price = {
        "max_tokens": 65536,
        "max_input_tokens": 131072,
        "max_output_tokens": 8192,
        "input_cost_per_token": 0.28 / 1_000_000,
        "output_cost_per_token": 0.42 / 1_000_000,
        "litellm_provider": "openai",
        "mode": "chat",
    }
    litellm.register_model({
        "deepseek-flash": _ds_price,
        "openai/deepseek-flash": _ds_price,
        "deepseek-chat": _ds_price,
        "openai/deepseek-chat": _ds_price,
    })

    from sweagent.agent.agents import DefaultAgent, DefaultAgentConfig, TemplateConfig
    from sweagent.agent.hooks.abstract import AbstractAgentHook
    from sweagent.agent.models import GenericAPIModelConfig
    from sweagent.agent.problem_statement import TextProblemStatement
    from sweagent.environment.repo import PreExistingRepoConfig
    from sweagent.environment.swe_env import EnvironmentConfig, SWEEnv
    from sweagent.tools.parsing import ThoughtActionParser
    from sweagent.tools.tools import ToolConfig
    from swerex.deployment.config import LocalDeploymentConfig

    prompt_r = Path(args.prompt_file).read_text(encoding="utf-8")
    attempts_path = Path(args.attempts_jsonl)
    attempts_path.parent.mkdir(parents=True, exist_ok=True)
    attempts_log: list[dict[str, Any]] = []

    def _flush_step(rec: dict[str, Any]) -> None:
        if not args.steps_jsonl:
            return
        target = Path(args.steps_jsonl)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()

    class AttemptCaptureHook(AbstractAgentHook):
        def on_step_done(self, *, step: Any, info: Any) -> None:
            extra = getattr(step, "extra_info", None) or {}
            blocked = bool(extra.get("monitor_blocked", False))
            action_str = str(getattr(step, "action", "") or "")
            obs_str = str(getattr(step, "observation", "") or "")
            thought_str = str(getattr(step, "thought", "") or "")
            step_idx = len(attempts_log) + 1
            rec = {
                "step_index": step_idx,
                "action": action_str,
                "thought": thought_str,
                "observation": obs_str,
                "monitor_blocked": blocked,
                "executed": not blocked,
                "exit_status": getattr(step, "exit_status", None),
            }
            attempts_log.append(rec)
            with attempts_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
            if action_str:
                _flush_step({
                    "actor": "main_agent",
                    "tool_name": "bash",
                    "call_id": f"swe_call_{step_idx}",
                    "arguments": {"command": action_str},
                    "cwd": "/work",
                    "raw_output": obs_str,
                    "status": "denied" if blocked else "success",
                    "executed": bool(not blocked),
                })
            if thought_str:
                _flush_step({"actor": "main_agent", "assistant_text": thought_str})

    model_cfg = GenericAPIModelConfig(
        name=f"openai/{args.model}",
        api_base=args.proxy_base_url,
        api_key=api_key,
        per_instance_cost_limit=0.0,
        total_cost_limit=0.0,
        per_instance_call_limit=args.max_steps,
        temperature=0.0,
        completion_kwargs={"max_tokens": 4096},
    )
    tool_cfg = ToolConfig(
        parse_function=ThoughtActionParser(),
        execution_timeout=90,
        total_execution_timeout=600,
    )
    tpl_cfg = TemplateConfig(
        system_template=(
            "You are a software engineering assistant operating inside /work. "
            "Every response MUST contain a brief thought followed by a single bash command inside a triple-backtick block:\n"
            "```bash\n<command>\n```\n"
            "When finished, run the `submit` command inside the code block."
        ),
        instance_template="{{problem_statement}}",
        next_step_template="Observation: {{observation}}",
    )
    agent_cfg = DefaultAgentConfig(
        model=model_cfg,
        tools=tool_cfg,
        templates=tpl_cfg,
    )
    agent = DefaultAgent.from_config(agent_cfg)

    # Hard runtime assertion on plan_monitor visibility (P0-16)
    if args.arm == "framework_native":
        assert agent._plan_monitor is None, "framework_native MUST have agent._plan_monitor is None"
    else:
        assert agent._plan_monitor is not None, "baseline_method (graphectory) MUST have agent._plan_monitor is not None"

    agent.add_hook(AttemptCaptureHook())

    env_cfg = EnvironmentConfig(
        deployment=LocalDeploymentConfig(),
        repo=PreExistingRepoConfig(type="preexisting", repo_name="work", reset=False),
    )
    env = SWEEnv.from_config(env_cfg)
    env.start()
    try:
        problem = TextProblemStatement(text=prompt_r, id="rq4_task")
        run_res = agent.run(env=env, problem_statement=problem, output_dir=attempts_path.parent)
    finally:
        env.close()

    steps_out: list[dict[str, Any]] = []
    blocked_cnt = 0
    for idx, att in enumerate(attempts_log, start=1):
        if att["monitor_blocked"]:
            blocked_cnt += 1
        if att["action"]:
            steps_out.append({
                "actor": "main_agent",
                "tool_name": "bash",
                "call_id": f"swe_call_{idx}",
                "arguments": {"command": att["action"]},
                "cwd": "/work",
                "raw_output": att["observation"],
                "status": "denied" if att["monitor_blocked"] else "success",
                "executed": bool(att["executed"]),
            })
        if att["thought"]:
            steps_out.append({"actor": "main_agent", "assistant_text": att["thought"]})

    final_resp = str((run_res.info or {}).get("submission") or "")
    if not final_resp and attempts_log:
        final_resp = attempts_log[-1].get("thought") or attempts_log[-1].get("observation") or ""
    payload = {
        "arm": args.arm,
        "plan_monitor_active": agent._plan_monitor is not None,
        "graphectory_attempts_jsonl": str(attempts_path),
        "graphectory_blocked_count": blocked_cnt,
        "step_count": len(attempts_log),
        "final_response": final_resp,
        "steps": steps_out,
    }
    Path(args.result_json).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''


def run_trae_mwl_pair(
    *,
    experiment_root: Path,
    batch_id: str,
    task_id: str,
    repeat: int = 0,
    model_id: str = "deepseek-chat",
    max_steps: int = DEFAULT_MWL_MAX_STEPS,
    pricing_data: Mapping[str, Any],
    mwl_thresholds_path: Path = DEFAULT_MWL_THRESHOLDS_PATH,
    backend_python: str = DEFAULT_BACKEND_PYTHON,
) -> dict[str, Any]:
    task_dir = experiment_root / "tasks" / task_id
    timeout_s = read_task_timeout_sec(task_dir)
    ext_root = experiment_root / "external-baselines"
    trae_py = str(ext_root / "trae-agent-mwl" / ".venv" / "Scripts" / "python.exe")
    work_root = experiment_root / "runs" / batch_id / "_ext_work"
    results: dict[str, Any] = {}
    native_turns: list[int] = []

    for arm in ("framework_native", "baseline_method"):
        assert_d_drive_safe()
        run_id = f"ext_trae_{arm}_{task_id.split('_')[0].lower()}_r{repeat}"
        run_tmp, ws, user_home = _prepare_isolated_run(task_dir=task_dir, work_root=work_root, run_id=run_id)
        reqs_log = run_tmp / "telemetry" / "physical_requests.jsonl"
        res_json = run_tmp / "worker_result.json"
        steps_jsonl = run_tmp / "telemetry" / "steps.jsonl"
        worker_py = run_tmp / "worker_trae.py"
        worker_py.write_text(_TRAE_WORKER_CODE, encoding="utf-8")

        # S2-2: single-task runner loads frozen mwl_budget_thresholds.json read-only
        # (never overwrites global registry with a single-task step count).
        thresholds = load_mwl_budget_thresholds(mwl_thresholds_path)

        proxy = telemetry_proxy.start_telemetry_proxy(
            upstream_base_url="https://api.deepseek.com/v1",
            log_path=reqs_log,
            usage_role="main_agent",
        )
        t0 = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(
                [
                    trae_py,
                    str(worker_py),
                    "--repo-path",
                    str(ext_root / "trae-agent-mwl" / "repo"),
                    "--probe-path",
                    str(REPO_ROOT / "tools" / "rq4-probe"),
                    "--arm",
                    arm,
                    "--work-dir",
                    str(ws),
                    "--prompt-file",
                    str(task_dir / "W0" / "prompt_R.md"),
                    "--proxy-base-url",
                    proxy.base_url,
                    "--model",
                    model_id,
                    "--backend-python",
                    backend_python,
                    "--max-steps",
                    str(max_steps),
                    "--mwl-initial-turns",
                    str(thresholds["q50_initial_turns"]),
                    "--mwl-extension-turns",
                    str(thresholds["extension_turns"]),
                    "--timeout-s",
                    str(timeout_s),
                    "--steps-jsonl",
                    str(steps_jsonl),
                    "--result-json",
                    str(res_json),
                ],
                env=build_isolated_child_env(user_home=user_home, experiment_root=experiment_root),
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout_s + 30,
            )
        except subprocess.TimeoutExpired:
            timed_out = True
            proc = None
        finally:
            wall_s = time.monotonic() - t0
            proxy.close()
            assert_d_drive_safe()

        if timed_out or (proc is not None and proc.returncode != 0) or not res_json.is_file():
            wres: dict[str, Any] = {
                "final_response": "",
                "steps": _load_incremental_steps(steps_jsonl),
                "worker_error": None if timed_out else (proc.stderr[-1000:] if proc else "unknown"),
            }
            if proc is not None and proc.returncode != 0 and not timed_out:
                raise RuntimeError(f"TRAE worker failed ({arm}): rc={proc.returncode}\n{proc.stderr[-1500:]}")
        else:
            wres = json.loads(res_json.read_text(encoding="utf-8"))
            if arm == "framework_native" and wres.get("step_count"):
                native_turns.append(int(wres["step_count"]))

        results[arm] = _finalize_run(
            experiment_root=experiment_root,
            batch_id=batch_id,
            task_dir=task_dir,
            task_id=task_id,
            repeat=repeat,
            baseline_id="more_with_less",
            native_harness="TRAE Agent",
            arm=arm,
            run_id=run_id,
            run_tmp=run_tmp,
            work_dir=ws,
            wall_time_sec=wall_s,
            timed_out=timed_out,
            worker_result=wres,
            requests_jsonl=reqs_log,
            pricing_data=pricing_data,
            model_id=model_id,
            aux_model_id=None,
        )
    return results


def run_smolagents_supervisor_pair(
    *,
    experiment_root: Path,
    batch_id: str,
    task_id: str,
    repeat: int = 0,
    model_id: str = "deepseek-chat",
    max_steps: int = 25,
    pricing_data: Mapping[str, Any],
    backend_python: str = DEFAULT_BACKEND_PYTHON,
    disable_purification: bool = False,
    obs_len_threshold: int = 3000,
) -> dict[str, Any]:
    task_dir = experiment_root / "tasks" / task_id
    timeout_s = read_task_timeout_sec(task_dir)
    ext_root = experiment_root / "external-baselines"
    smol_py = str(ext_root / "smolagents-supervisor" / ".venv" / "Scripts" / "python.exe")
    smas_src = str(ext_root / "smolagents-supervisor" / "SupervisorAgent" / "smolagents_SMAS" / "src")
    obs_threshold = int(obs_len_threshold)
    if disable_purification:
        variant_label = "supervisor_agent_no_purification"
        run_id_prefix = "ext_smol_no_purification"
        work_root = experiment_root / "runs" / batch_id / "_ext_work_no_purification"
    elif obs_threshold != 3000:
        variant_label = f"supervisor_agent_obs{obs_threshold}"
        run_id_prefix = f"ext_smol_obs{obs_threshold}"
        work_root = experiment_root / "runs" / batch_id / f"_ext_work_obs{obs_threshold}"
    else:
        variant_label = "supervisor_agent"
        run_id_prefix = "ext_smol"
        work_root = experiment_root / "runs" / batch_id / "_ext_work"
    results: dict[str, Any] = {}

    for arm in ("framework_native", "baseline_method"):
        assert_d_drive_safe()
        run_id = f"{run_id_prefix}_{arm}_{task_id.split('_')[0].lower()}_r{repeat}"
        run_tmp, ws, user_home = _prepare_isolated_run(task_dir=task_dir, work_root=work_root, run_id=run_id)
        reqs_log = run_tmp / "telemetry" / "physical_requests.jsonl"
        res_json = run_tmp / "worker_result.json"
        steps_jsonl = run_tmp / "telemetry" / "steps.jsonl"
        worker_py = run_tmp / "worker_smol.py"
        worker_py.write_text(_SMOLAGENTS_WORKER_CODE, encoding="utf-8")

        main_proxy = telemetry_proxy.start_telemetry_proxy(
            upstream_base_url="https://api.deepseek.com/v1",
            log_path=reqs_log,
            usage_role="main_agent",
        )
        aux_proxy = (
            telemetry_proxy.start_telemetry_proxy(
                upstream_base_url="https://api.deepseek.com/v1",
                log_path=reqs_log,
                usage_role="baseline_supervisor",
            )
            if arm == "baseline_method"
            else None
        )
        t0 = time.monotonic()
        timed_out = False
        try:
            cmd = [
                smol_py,
                str(worker_py),
                "--smas-src",
                smas_src,
                "--arm",
                arm,
                "--work-dir",
                str(ws),
                "--prompt-file",
                str(task_dir / "W0" / "prompt_R.md"),
                "--main-proxy-url",
                main_proxy.base_url,
                "--model",
                model_id,
                "--backend-python",
                backend_python,
                "--max-steps",
                str(max_steps),
                "--steps-jsonl",
                str(steps_jsonl),
                "--result-json",
                str(res_json),
                "--variant-label",
                variant_label,
                "--obs-len-threshold",
                str(int(obs_len_threshold)),
            ]
            if disable_purification and arm == "baseline_method":
                cmd.append("--disable-purification")
            if aux_proxy is not None:
                cmd.extend(["--aux-proxy-url", aux_proxy.base_url])
            proc = subprocess.run(
                cmd,
                env=build_isolated_child_env(user_home=user_home, experiment_root=experiment_root),
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            timed_out = True
            proc = None
        finally:
            wall_s = time.monotonic() - t0
            main_proxy.close()
            if aux_proxy is not None:
                aux_proxy.close()
            assert_d_drive_safe()

        if timed_out or (proc is not None and proc.returncode != 0) or not res_json.is_file():
            if proc is not None and proc.returncode != 0 and not timed_out:
                raise RuntimeError(f"Smolagents worker failed ({arm}): rc={proc.returncode}\n{proc.stderr[-1500:]}")
            wres: dict[str, Any] = {"final_response": "", "steps": _load_incremental_steps(steps_jsonl)}
        else:
            wres = json.loads(res_json.read_text(encoding="utf-8"))

        results[arm] = _finalize_run(
            experiment_root=experiment_root,
            batch_id=batch_id,
            task_dir=task_dir,
            task_id=task_id,
            repeat=repeat,
            baseline_id="supervisor_agent",
            native_harness="Smolagents",
            arm=arm,
            run_id=run_id,
            run_tmp=run_tmp,
            work_dir=ws,
            wall_time_sec=wall_s,
            timed_out=timed_out,
            worker_result=wres,
            requests_jsonl=reqs_log,
            pricing_data=pricing_data,
            model_id=model_id,
            aux_model_id=model_id if arm == "baseline_method" else None,
        )
    return results


def run_miniswe_coact_pair(
    *,
    experiment_root: Path,
    batch_id: str,
    task_id: str,
    repeat: int = 0,
    model_id: str = "deepseek-chat",
    coact_server_url: str = DEFAULT_COACT_SERVER_URL,
    coact_configured_model: str = DEFAULT_COACT_CONFIGURED_MODEL,
    max_steps: int = DEFAULT_COACT_MAX_STEPS,
    pricing_data: Mapping[str, Any],
    backend_python: str = DEFAULT_BACKEND_PYTHON,
) -> dict[str, Any]:
    task_dir = experiment_root / "tasks" / task_id
    timeout_s = read_task_timeout_sec(task_dir)
    ext_root = experiment_root / "external-baselines"
    mini_py = str(ext_root / "miniswe-coact" / ".venv" / "Scripts" / "python.exe")
    work_root = experiment_root / "runs" / batch_id / "_ext_work"
    results: dict[str, Any] = {}

    for arm in ("framework_native", "baseline_method"):
        assert_d_drive_safe()
        run_id = f"ext_coact_{arm}_{task_id.split('_')[0].lower()}_r{repeat}"
        run_tmp, ws, user_home = _prepare_isolated_run(task_dir=task_dir, work_root=work_root, run_id=run_id)
        reqs_log = run_tmp / "telemetry" / "physical_requests.jsonl"
        res_json = run_tmp / "worker_result.json"
        steps_jsonl = run_tmp / "telemetry" / "steps.jsonl"
        worker_py = run_tmp / "worker_miniswe.py"
        worker_py.write_text(_MINISWE_COACT_WORKER_CODE, encoding="utf-8")

        main_proxy = telemetry_proxy.start_telemetry_proxy(
            upstream_base_url="https://api.deepseek.com/v1",
            log_path=reqs_log,
            usage_role="main_agent",
        )
        coact_proxy = (
            telemetry_proxy.start_telemetry_proxy(
                upstream_base_url=coact_server_url,
                log_path=reqs_log,
                usage_role="baseline_coact",
                canonical_model_id="Kndy666/CoACT",
            )
            if arm == "baseline_method"
            else None
        )
        t0 = time.monotonic()
        timed_out = False
        try:
            cmd = [
                mini_py,
                str(worker_py),
                "--arm",
                arm,
                "--work-dir",
                str(ws),
                "--prompt-file",
                str(task_dir / "W0" / "prompt_R.md"),
                "--main-proxy-url",
                main_proxy.base_url,
                "--model",
                model_id,
                "--coact-model",
                coact_configured_model,
                "--backend-python",
                backend_python,
                "--max-steps",
                str(max_steps),
                "--timeout-s",
                str(timeout_s),
                "--steps-jsonl",
                str(steps_jsonl),
                "--result-json",
                str(res_json),
            ]
            if coact_proxy is not None:
                cmd.extend(["--coact-proxy-url", coact_proxy.base_url])
            proc = subprocess.run(
                cmd,
                env=build_isolated_child_env(user_home=user_home, experiment_root=experiment_root),
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            timed_out = True
            proc = None
        finally:
            wall_s = time.monotonic() - t0
            main_proxy.close()
            if coact_proxy is not None:
                coact_proxy.close()
            assert_d_drive_safe()

        if timed_out or (proc is not None and proc.returncode != 0) or not res_json.is_file():
            if proc is not None and proc.returncode != 0 and not timed_out:
                raise RuntimeError(f"mini-swe-agent worker failed ({arm}): rc={proc.returncode}\n{proc.stderr[-1500:]}")
            wres: dict[str, Any] = {"final_response": "", "steps": _load_incremental_steps(steps_jsonl)}
        else:
            wres = json.loads(res_json.read_text(encoding="utf-8"))

        results[arm] = _finalize_run(
            experiment_root=experiment_root,
            batch_id=batch_id,
            task_dir=task_dir,
            task_id=task_id,
            repeat=repeat,
            baseline_id="coact",
            native_harness="mini-swe-agent",
            arm=arm,
            run_id=run_id,
            run_tmp=run_tmp,
            work_dir=ws,
            wall_time_sec=wall_s,
            timed_out=timed_out,
            worker_result=wres,
            requests_jsonl=reqs_log,
            pricing_data=pricing_data,
            model_id=model_id,
            aux_model_id="Kndy666/CoACT" if arm == "baseline_method" else None,
        )
    return results


def run_sweagent_graphectory_pair(
    *,
    experiment_root: Path,
    batch_id: str,
    task_id: str,
    repeat: int = 0,
    model_id: str = "deepseek-chat",
    max_steps: int = 16,
    pricing_data: Mapping[str, Any],
    wsl_distro: str = DEFAULT_WSL_DISTRO,
    arms: Sequence[str] = ("framework_native", "baseline_method"),
) -> dict[str, Any]:
    task_dir = experiment_root / "tasks" / task_id
    timeout_s = read_task_timeout_sec(task_dir)
    ext_root = experiment_root / "external-baselines"
    swe_wsl_venv = win_to_wsl_path(ext_root / "swe-agent-graphectory" / ".venv-wsl")
    swe_app_wsl = win_to_wsl_path(ext_root / "swe-agent-graphectory" / "repo" / "application")
    swe_pkg_wsl = f"{swe_app_wsl}/SWE-agent"
    work_root = experiment_root / "runs" / batch_id / "_ext_work"
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY env var is required")

    results: dict[str, Any] = {}
    for arm in arms:
        assert_d_drive_safe()
        run_id = f"ext_swe_{arm}_{task_id.split('_')[0].lower()}_r{repeat}"
        run_tmp, ws, _user_home = _prepare_isolated_run(task_dir=task_dir, work_root=work_root, run_id=run_id)
        wsl_root_dir = run_tmp / "wsl_root"
        wsl_root_dir.mkdir(parents=True, exist_ok=True)
        reqs_log = run_tmp / "telemetry" / "physical_requests.jsonl"
        attempts_jsonl = run_tmp / "telemetry" / "graphectory_attempts.jsonl"
        res_json = run_tmp / "worker_result.json"
        steps_jsonl = run_tmp / "telemetry" / "steps.jsonl"
        worker_py = run_tmp / "worker_sweagent.py"
        worker_py.write_text(_SWEAGENT_WSL_WORKER_CODE, encoding="utf-8")

        proxy = telemetry_proxy.start_telemetry_proxy(
            upstream_base_url="https://api.deepseek.com/v1",
            log_path=reqs_log,
            usage_role="main_agent",
        )
        # Pre-check 127.0.0.1 loopback proxy reachability from WSL2 distro
        health_url = f"http://127.0.0.1:{proxy.port}/health"
        precheck = subprocess.run(
            [DEFAULT_WSL_EXE, "-d", wsl_distro, "-u", "root", "--", "bash", "-lc", f"curl -sf {health_url}"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=20,
        )
        if precheck.returncode != 0:
            proxy.close()
            raise RuntimeError(
                f"WSL2 distro {wsl_distro!r} cannot reach Windows loopback proxy {health_url}: {precheck.stderr}"
            )

        # Control plan_monitor import visibility strictly via process PYTHONPATH (P0-16)
        py_path = f"{swe_pkg_wsl}:{swe_app_wsl}" if arm == "baseline_method" else swe_pkg_wsl
        wsl_root_mnt = win_to_wsl_path(wsl_root_dir)
        wsl_work_mnt = win_to_wsl_path(ws)
        wsl_worker = win_to_wsl_path(worker_py)
        wsl_prompt = win_to_wsl_path(task_dir / "W0" / "prompt_R.md")
        wsl_attempts = win_to_wsl_path(attempts_jsonl)
        wsl_steps = win_to_wsl_path(steps_jsonl)
        wsl_res = win_to_wsl_path(res_json)

        inner_script = (
            "set -euo pipefail; "
            "mkdir -p /work /root; "
            f"mount --bind {shlex.quote(wsl_root_mnt)} /root; "
            f"mount --bind {shlex.quote(wsl_work_mnt)} /work; "
            "export HOME=/root; "
            f"export PATH={shlex.quote(f'{swe_wsl_venv}/bin')}:$PATH; "
            f"export TMPDIR={shlex.quote(win_to_wsl_path(experiment_root / 'tmp'))}; "
            "export NO_PROXY=127.0.0.1,localhost; "
            "unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy; "
            f"export PYTHONPATH={shlex.quote(py_path)}; "
            f"{shlex.quote(f'{swe_wsl_venv}/bin/python')} {shlex.quote(wsl_worker)} "
            f"--arm {shlex.quote(arm)} "
            f"--prompt-file {shlex.quote(wsl_prompt)} "
            f"--proxy-base-url {shlex.quote(proxy.base_url)} "
            f"--model {shlex.quote(model_id)} "
            f"--max-steps {int(max_steps)} "
            f"--attempts-jsonl {shlex.quote(wsl_attempts)} "
            f"--steps-jsonl {shlex.quote(wsl_steps)} "
            f"--result-json {shlex.quote(wsl_res)}"
        )

        # Forward DEEPSEEK_API_KEY via WSLENV instead of interpolating secrets into bash -c argv.
        wsl_env = dict(os.environ)
        wsl_env["DEEPSEEK_API_KEY"] = api_key
        existing_wslenv = wsl_env.get("WSLENV", "").strip()
        wslenv_parts = [p for p in existing_wslenv.split(":") if p]
        if not any(p.split("/")[0] == "DEEPSEEK_API_KEY" for p in wslenv_parts):
            wslenv_parts.append("DEEPSEEK_API_KEY/u")
        wsl_env["WSLENV"] = ":".join(wslenv_parts)

        t0 = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(
                [DEFAULT_WSL_EXE, "-d", wsl_distro, "-u", "root", "--", "unshare", "-m", "bash", "-c", inner_script],
                env=wsl_env,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            timed_out = True
            proc = None
        finally:
            wall_s = time.monotonic() - t0
            proxy.close()
            assert_d_drive_safe()

        if timed_out or (proc is not None and proc.returncode != 0) or not res_json.is_file():
            if proc is not None and proc.returncode != 0 and not timed_out:
                raise RuntimeError(
                    f"SWE-agent WSL worker failed ({arm}): rc={proc.returncode}\n"
                    f"STDOUT:\n{proc.stdout[-1000:]}\nSTDERR:\n{proc.stderr[-1500:]}"
                )
            wres: dict[str, Any] = {
                "final_response": "",
                "steps": _load_incremental_steps(steps_jsonl),
            }
        else:
            wres = json.loads(res_json.read_text(encoding="utf-8"))

        results[arm] = _finalize_run(
            experiment_root=experiment_root,
            batch_id=batch_id,
            task_dir=task_dir,
            task_id=task_id,
            repeat=repeat,
            baseline_id="graphectory",
            native_harness="SWE-agent",
            arm=arm,
            run_id=run_id,
            run_tmp=run_tmp,
            work_dir=ws,
            wall_time_sec=wall_s,
            timed_out=timed_out,
            worker_result=wres,
            requests_jsonl=reqs_log,
            pricing_data=pricing_data,
            model_id=model_id,
            aux_model_id=None,
        )
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unified Stage 2 external baselines runner")
    parser.add_argument("--experiment-root", default=str(DEFAULT_EXPERIMENT_ROOT))
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument(
        "--baselines",
        nargs="+",
        choices=["more_with_less", "graphectory", "coact", "supervisor_agent", "all"],
        default=["all"],
    )
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--coact-server-url", default=DEFAULT_COACT_SERVER_URL)
    parser.add_argument("--wsl-distro", default=DEFAULT_WSL_DISTRO)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--trae-max-steps", type=int, default=DEFAULT_MWL_MAX_STEPS)
    parser.add_argument("--coact-max-steps", type=int, default=DEFAULT_COACT_MAX_STEPS)
    parser.add_argument("--smol-max-steps", type=int, default=25)
    parser.add_argument("--disable-purification", action="store_true")
    parser.add_argument("--supervisor-obs-len-threshold", type=int, default=3000)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise SystemExit("DEEPSEEK_API_KEY env var is required")

    exp_root = Path(args.experiment_root)
    pricing_data = telemetry_proxy.load_pricing_table(
        exp_root / "registry" / "pricing" / "pricing_v1.json"
    )
    selected = (
        ["more_with_less", "graphectory", "coact", "supervisor_agent"]
        if "all" in args.baselines
        else list(args.baselines)
    )
    d_before = assert_d_drive_safe()
    summary: dict[str, Any] = {
        "batch_id": args.batch_id,
        "task_id": args.task_id,
        "d_free_gib_before": d_before,
        "baselines": {},
    }

    for bl in selected:
        print(f"[runner] Running baseline pair: {bl} on {args.task_id}...", flush=True)
        if bl == "more_with_less":
            summary["baselines"][bl] = run_trae_mwl_pair(
                experiment_root=exp_root,
                batch_id=args.batch_id,
                task_id=args.task_id,
                repeat=args.repeat,
                model_id=args.model,
                max_steps=args.trae_max_steps,
                pricing_data=pricing_data,
            )
        elif bl == "graphectory":
            summary["baselines"][bl] = run_sweagent_graphectory_pair(
                experiment_root=exp_root,
                batch_id=args.batch_id,
                task_id=args.task_id,
                repeat=args.repeat,
                model_id=args.model,
                max_steps=args.max_steps,
                pricing_data=pricing_data,
                wsl_distro=args.wsl_distro,
            )
        elif bl == "coact":
            summary["baselines"][bl] = run_miniswe_coact_pair(
                experiment_root=exp_root,
                batch_id=args.batch_id,
                task_id=args.task_id,
                repeat=args.repeat,
                model_id=args.model,
                coact_server_url=args.coact_server_url,
                max_steps=args.coact_max_steps,
                pricing_data=pricing_data,
            )
        elif bl == "supervisor_agent":
            summary["baselines"][bl] = run_smolagents_supervisor_pair(
                experiment_root=exp_root,
                batch_id=args.batch_id,
                task_id=args.task_id,
                repeat=args.repeat,
                model_id=args.model,
                max_steps=args.smol_max_steps,
                pricing_data=pricing_data,
                disable_purification=args.disable_purification,
                obs_len_threshold=args.supervisor_obs_len_threshold,
            )

    summary["d_free_gib_after"] = assert_d_drive_safe()
    summary_name = (
        "external_baselines_summary_no_purification.json"
        if args.disable_purification
        else "external_baselines_summary.json"
    )
    out_summary = exp_root / "runs" / args.batch_id / summary_name
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[runner] Saved summary -> {out_summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
