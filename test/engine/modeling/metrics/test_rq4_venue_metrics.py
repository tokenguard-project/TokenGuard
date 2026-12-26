"""Stage 1 (S1-04): 12 standard venue metrics & boundary tests."""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import tarfile
from pathlib import Path

import pytest

from src.engine.modeling.metrics.rq4_accounting import (
    ModelPrice,
    NormalizedUsage,
    PricingTable,
    TrajectorySummary,
    UsageRole,
)
from src.engine.modeling.metrics.rq4_venue_metrics import (
    Run12Metrics,
    canonical_tool_call_signature,
    compute_loop_count,
    compute_run_12_metrics,
    normalized_levenshtein_similarity,
    normalized_levenshtein_similarity_detailed,
    serialize_run_artifact,
)


def test_full_scope_m_plus_x_arithmetic_closure_and_unknown_guard(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run1"
    (run_dir / "telemetry").mkdir(parents=True)
    (run_dir / "W1").mkdir(parents=True)
    (run_dir / "W1" / "final_response.md").write_text("Fixed.", encoding="utf-8")
    (run_dir / "telemetry" / "events.jsonl").write_text("", encoding="utf-8")
    (run_dir / "telemetry" / "denied_attempts.jsonl").write_text("", encoding="utf-8")

    summary = TrajectorySummary(
        task_id="T0294_invertix-take-home",
        harness="codex",
        model_id="gpt-5.3-codex",
        repeat_idx=0,
        completed=True,
        passed=True,
        main_usage=NormalizedUsage(
            non_cached_input_tokens=1000,
            cache_write_tokens=100,
            cache_read_tokens=4000,
            output_tokens=500,
            usage_known=True,
            read_known=True,
            write_known=True,
            attempt_count=4,
        ),
        total_overhead_usage=NormalizedUsage(
            non_cached_input_tokens=200,
            cache_write_tokens=20,
            cache_read_tokens=300,
            output_tokens=80,
            usage_known=True,
            read_known=True,
            write_known=True,
            attempt_count=2,
        ),
        main_cost_usd=0.015,
        overhead_cost_usd=0.005,
        net_total_cost_usd=0.020,
        main_attempt_count=4,
    )
    metrics = compute_run_12_metrics(
        run_dir,
        summary=summary,
        shadow_rescan={"mode": "structure-only", "subtype_counts": {"A.1": 2}},
        wall_time_sec=12.345,
        baseline_cost_usd=0.025,
        judge_spec={"artifact_modality": "final_response"},
    )
    assert isinstance(metrics, Run12Metrics)
    # Full-scope M+X closure: U + C + O == T
    assert metrics.uncached_input_display == (1000 + 100) + (200 + 20)
    assert metrics.cache_read_tokens == 4000 + 300
    assert metrics.output_tokens == 500 + 80
    assert metrics.tool_overhead_tokens == 200 + 20 + 300 + 80
    assert (
        metrics.uncached_input_display
        + metrics.cache_read_tokens
        + metrics.output_tokens
        == metrics.net_total_tokens
    )
    assert metrics.interaction_turns == 6
    assert metrics.host_llm_turns == 4
    assert metrics.tool_llm_turns == 2
    assert metrics.cost_savings_pct == pytest.approx(20.0)
    assert metrics.wall_time_sec == 12.35
    assert metrics.unnecessary_events_count == 2
    assert metrics.rescan_mode == "structure_only"

    # Unknown usage must produce None, never 0!
    unknown_summary = TrajectorySummary(
        task_id="T0294_invertix-take-home",
        harness="codex",
        model_id="gpt-5.3-codex",
        main_usage=NormalizedUsage(usage_known=False, attempt_count=1),
    )
    unknown_metrics = compute_run_12_metrics(
        run_dir,
        summary=unknown_summary,
        shadow_rescan={"mode": "structure-only", "subtype_counts": {}},
        judge_spec={"artifact_modality": "final_response"},
    )
    assert unknown_metrics.uncached_input_display is None
    assert unknown_metrics.cache_read_tokens is None
    assert unknown_metrics.output_tokens is None
    assert unknown_metrics.net_total_tokens is None


def test_loop_count_actor_isolation_windows_cwd_and_denied_exclusion() -> None:
    events = [
        {
            "trace_id": "t1",
            "kind": "tool_call",
            "call_id": "c1",
            "tool_name_raw": "Bash",
            "arguments": {"command": "pytest -q\r\n"},
            "argument_status": "valid",
            "cwd": "E:\\worktrees\\demo\\",
            "source_ref": {"actor": "main"},
        },
        # Same command with lowercase drive + forward slashes -> loop!
        {
            "trace_id": "t1",
            "kind": "tool_call",
            "call_id": "c2",
            "tool_name_raw": "shell_command",
            "arguments": {"command": "pytest -q"},
            "argument_status": "valid",
            "cwd": "e:/worktrees/demo",
            "source_ref": {"actor": "main"},
        },
        # Denied before start -> counted in initiated, excluded from executed!
        {
            "trace_id": "t1",
            "kind": "tool_call",
            "call_id": "c3-denied",
            "tool_name_raw": "bash",
            "arguments": {"command": "pytest -q"},
            "argument_status": "valid",
            "cwd": "e:/worktrees/demo/",
            "denied_before_start": True,
            "source_ref": {"actor": "main"},
        },
        # Independent subagent reading same file is NOT a loop in main!
        {
            "trace_id": "t1",
            "kind": "tool_call",
            "call_id": "c4-sub",
            "tool_name_raw": "Read",
            "arguments": {"file_path": "./src\\app.py"},
            "argument_status": "valid",
            "source_ref": {"actor": "sub-1"},
        },
        {
            "trace_id": "t1",
            "kind": "tool_call",
            "call_id": "c5-main",
            "tool_name_raw": "read_file",
            "arguments": {"file_path": "src/app.py"},
            "argument_status": "valid",
            "source_ref": {"actor": "main"},
        },
    ]
    assert canonical_tool_call_signature(events[0]) == canonical_tool_call_signature(events[1])
    assert canonical_tool_call_signature(events[3]) == canonical_tool_call_signature(events[4])
    assert compute_loop_count(events) == 1
    assert compute_loop_count(events, exclude_denied_call_ids=frozenset()) == 1
    # Initiated count (when not excluding denied) would be 2:
    no_denied_events = [{k: v for k, v in ev.items() if k != "denied_before_start"} for ev in events]
    assert compute_loop_count(no_denied_events) == 2


def test_similarity_frozen_modality_both_empty_and_long_line_fallback(
    tmp_path: Path,
) -> None:
    # Dual empty disallowed by default -> (None, "na")
    sim_empty, gran_empty = normalized_levenshtein_similarity("", "")
    assert sim_empty is None
    assert gran_empty == "na"

    # Explicit allow_both_empty -> 100.0
    sim_ok, gran_ok = normalized_levenshtein_similarity("", "", allow_both_empty=True)
    assert sim_ok == 100.0
    assert gran_ok == "char"

    # Single-side empty -> 0.0
    assert normalized_levenshtein_similarity("abc", "") == (0.0, "char")

    # Long text triggers line fallback instead of O(N^2) hang
    big_a = "\n".join(f"line-{i}" for i in range(6000))
    big_b = "\n".join(f"line-{i}" for i in range(6000))
    sim_big, gran_big = normalized_levenshtein_similarity(big_a, big_b, max_char_len=5000)
    assert sim_big == 100.0
    assert gran_big == "line"

    # Frozen artifact_modality never falls back across modalities
    run_dir = tmp_path / "run_mod"
    (run_dir / "W1").mkdir(parents=True)
    (run_dir / "W1" / "delta.patch").write_text("", encoding="utf-8")
    (run_dir / "W1" / "final_response.md").write_text("Analysis text", encoding="utf-8")

    # Frozen to code_diff -> stays "" even though final_response.md is non-empty!
    assert serialize_run_artifact(run_dir, judge_spec={"artifact_modality": "code_diff"}) == ""
    assert (
        serialize_run_artifact(run_dir, judge_spec={"artifact_modality": "final_response"})
        == "Analysis text"
    )
    resp_plus = serialize_run_artifact(
        run_dir, judge_spec={"artifact_modality": "response_plus_diff"}
    )
    assert "Analysis text" in resp_plus


def test_non_cache_read_known_false_does_not_null_tokens_when_usage_known(
    tmp_path: Path,
) -> None:
    """P0-1: read_applicable=False folds cache_read_tokens=0, read_known=False, usage_known=True."""
    run_dir = tmp_path / "run_non_cache"
    (run_dir / "telemetry").mkdir(parents=True)
    (run_dir / "W1").mkdir(parents=True)
    (run_dir / "W1" / "final_response.md").write_text("Done.", encoding="utf-8")
    (run_dir / "telemetry" / "events.jsonl").write_text("", encoding="utf-8")
    (run_dir / "telemetry" / "denied_attempts.jsonl").write_text("", encoding="utf-8")

    summary = TrajectorySummary(
        task_id="T1",
        harness="dsh",
        model_id="deepseek-chat",
        repeat_idx=0,
        completed=True,
        passed=True,
        main_usage=NormalizedUsage(
            non_cached_input_tokens=500,
            cache_write_tokens=0,
            cache_read_tokens=0,
            output_tokens=100,
            usage_known=True,
            read_known=False,
            write_known=False,
            attempt_count=2,
        ),
        total_overhead_usage=NormalizedUsage(
            non_cached_input_tokens=60,
            cache_write_tokens=0,
            cache_read_tokens=0,
            output_tokens=15,
            usage_known=True,
            read_known=False,
            write_known=False,
            attempt_count=1,
        ),
        main_cost_usd=0.001,
        overhead_cost_usd=0.0001,
        net_total_cost_usd=0.0011,
        main_attempt_count=2,
    )
    metrics = compute_run_12_metrics(
        run_dir,
        summary=summary,
        shadow_rescan={"mode": "structure-only", "subtype_counts": {}},
    )
    assert metrics.cache_read_tokens == 0
    assert metrics.net_total_tokens == (500 + 60) + 0 + (100 + 15)


def test_denied_attempts_only_rows_included_in_attempt_and_loop_counts_and_delta_state_fallback(
    tmp_path: Path,
) -> None:
    """P0-6 + P1-3: denied_attempts-only calls count toward attempt/loop_initiated; delta_state fallback."""
    run_dir = tmp_path / "run_denied_only"
    (run_dir / "telemetry").mkdir(parents=True)
    (run_dir / "W1").mkdir(parents=True)
    # Only the first Read was written to native events.jsonl; the 2nd denied Read is only in denied_attempts.jsonl.
    (run_dir / "telemetry" / "events.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "trace_id": "t-p06",
                        "kind": "tool_call",
                        "call_id": "c1",
                        "tool_name_raw": "Read",
                        "arguments": {"file_path": "src/a.py"},
                        "argument_status": "valid",
                        "source_ref": {"actor": "main"},
                    }
                ),
                json.dumps(
                    {
                        "trace_id": "t-p06",
                        "kind": "tool_result",
                        "call_id": "c1",
                        "status": "ok",
                        "source_ref": {"actor": "main"},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "telemetry" / "denied_attempts.jsonl").write_text(
        json.dumps(
            {
                "call_id": "c2-denied-only",
                "tool_name": "Read",
                "raw_arguments": {"file_path": "src/a.py"},
                "denied_before_start": True,
                "trace_id": "t-p06",
                "actor": "main",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "W1" / "delta_state.json").write_text(
        json.dumps(
            {
                "modified_files": ["src/out.py"],
                "deleted_files": [],
                "file_bytes_b64": {
                    "src/out.py": base64.b64encode(b"def ok():\n    return 1\n").decode("ascii")
                },
            }
        ),
        encoding="utf-8",
    )

    summary = TrajectorySummary(
        task_id="T1",
        harness="codex",
        model_id="gpt-5.3-codex",
        repeat_idx=0,
        completed=True,
        passed=True,
        main_usage=NormalizedUsage(
            non_cached_input_tokens=100,
            cache_write_tokens=0,
            cache_read_tokens=0,
            output_tokens=20,
            usage_known=True,
            read_known=True,
            write_known=True,
            attempt_count=1,
        ),
        total_overhead_usage=NormalizedUsage(
            non_cached_input_tokens=0,
            cache_write_tokens=0,
            cache_read_tokens=0,
            output_tokens=0,
            usage_known=True,
            read_known=True,
            write_known=True,
            attempt_count=0,
        ),
        main_cost_usd=0.001,
        overhead_cost_usd=0.0,
        net_total_cost_usd=0.001,
        main_attempt_count=1,
    )
    metrics = compute_run_12_metrics(
        run_dir,
        summary=summary,
        shadow_rescan={"mode": "structure-only", "subtype_counts": {}},
    )
    assert metrics.executed_tool_count == 1
    assert metrics.tool_attempt_count == 2
    assert metrics.loop_count == 0
    assert metrics.loop_count_initiated == 1

    # P1-3: specified_files decodes from W1/delta_state.json when W1/workspace absent.
    extracted = serialize_run_artifact(
        run_dir,
        judge_spec={
            "artifact_modality": "specified_files",
            "similarity_artifact_paths": ["src/out.py"],
        },
    )
    assert "def ok():" in extracted


def test_similarity_prefix_suffix_trim_and_ultra_long_diff_speed() -> None:
    """Lossless prefix/suffix trim + ultra-long (>200k chars) line diff finishes quickly."""
    import time

    prefix = "common-header-line\n" * 2_000
    suffix = "common-footer-line\n" * 2_000
    a = prefix + "changed-a\n" + suffix
    b = prefix + "changed-b\n" + suffix
    t0 = time.perf_counter()
    sim_same_edges, gran = normalized_levenshtein_similarity(a, b, max_char_len=1_000)
    elapsed_edges = time.perf_counter() - t0
    assert gran == "line"
    assert sim_same_edges is not None and sim_same_edges > 99.9
    assert elapsed_edges < 0.5

    # Simulate 53MB asymmetric diff (>200_000 chars, ~250k vs ~200 lines)
    huge_a = "\n".join(f"dep-line-{i}-payload-0123456789abcdef" for i in range(250_000))
    small_b = "\n".join(f"src-line-{j}-other" for j in range(300))
    t1 = time.perf_counter()
    sim_huge, gran_huge = normalized_levenshtein_similarity(huge_a, small_b)
    elapsed_huge = time.perf_counter() - t1
    assert gran_huge == "line"
    assert sim_huge is not None and sim_huge < 1.0
    assert elapsed_huge < 1.0

    # Char-mode (<50k chars) large pair (~48k x ~12k) completes in <1s via exact Myers
    char_a = ("abcdef0123456789\n" * 2800).strip()
    char_b = ("xyz9876543210\n" * 800).strip()
    assert len(char_a) < 50_000 and len(char_b) < 50_000
    t2 = time.perf_counter()
    sim_char, gran_char = normalized_levenshtein_similarity(char_a, char_b)
    elapsed_char = time.perf_counter() - t2
    assert gran_char == "char"
    assert sim_char is not None and 0.0 <= sim_char <= 100.0
    assert elapsed_char < 1.0


def test_capture_w1_state_skips_runtime_cache_dirs_in_delta_patch_only(tmp_path: Path) -> None:
    """Runtime-added node_modules/.venv/__pycache__ skip delta.patch while W1 state stays lossless."""
    import sys

    factory_dir = str(Path(__file__).resolve().parents[4] / "tools" / "rq4-factory")
    if factory_dir not in sys.path:
        sys.path.insert(0, factory_dir)
    import workspace_packer

    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "app.py").write_text("print('v0')\n", encoding="utf-8")
    (repo / "existing" / "node_modules").mkdir(parents=True)
    (repo / "existing" / "node_modules" / "keep.js").write_text("keep=1\n", encoding="utf-8")

    task_dir = tmp_path / "task"
    w0_manifest = workspace_packer.seal_w0_snapshot(
        src_workspace=repo,
        prompt_r="update src/app.py",
        meta={
            "task_id": "T_CACHE",
            "origin_mode": "exact",
            "source_batch": "benchmark_498",
            "initial_r_task_big": "Code",
            "initial_r_task_sub": "功能开发",
            "prohibitions": [],
            "w0_tree_sha256": "0" * 64,
        },
        dest_task_dir=task_dir,
    )
    w0_dir = task_dir / "W0"

    live_dir = tmp_path / "live"
    workspace_packer.create_independent_w1_workdir(w0_dir, live_dir)
    (live_dir / "src" / "app.py").write_text("print('v1')\n", encoding="utf-8")
    # Runtime-added caches/deps absent from W0 -> excluded from delta.patch
    (live_dir / "node_modules" / "pkg").mkdir(parents=True)
    (live_dir / "node_modules" / "pkg" / "index.js").write_text("export default 1;\n", encoding="utf-8")
    (live_dir / ".venv" / "lib").mkdir(parents=True)
    (live_dir / ".venv" / "lib" / "site.py").write_text("x = 1\n", encoding="utf-8")
    (live_dir / "src" / "__pycache__").mkdir(parents=True)
    (live_dir / "src" / "__pycache__" / "app.cpython-312.pyc").write_text("fake\n", encoding="utf-8")
    # Added file under existing W0 node_modules -> included in delta.patch
    (live_dir / "existing" / "node_modules" / "added.js").write_text("added=1\n", encoding="utf-8")

    w1_dir = tmp_path / "run_x" / "W1"
    snap = workspace_packer.capture_w1_state(
        w0_dir=w0_dir,
        live_work_dir=live_dir,
        final_response="done",
        process_events=[],
        dest_w1_dir=w1_dir,
        clean_exit=True,
        denied_attempts=[],
    )
    patch_text = (w1_dir / "delta.patch").read_text(encoding="utf-8")
    assert "src/app.py" in patch_text
    assert "existing/node_modules/added.js" in patch_text
    assert "node_modules/pkg/index.js" not in patch_text
    assert ".venv/lib/site.py" not in patch_text
    assert "__pycache__/app.cpython-312.pyc" not in patch_text
    # Lossless W1 reconstruction still includes everything in delta_state / tree sha
    assert "node_modules/pkg/index.js" in snap.modified_files
    judge_root = tmp_path / "judge"
    sandbox = workspace_packer.materialize_blinded_judge_copy(w1_dir, judge_root, w0_dir=w0_dir)
    assert (sandbox / "workspace" / "node_modules" / "pkg" / "index.js").read_text(encoding="utf-8") == "export default 1;\n"


def _write_tar_gz(path: Path, members: dict[str, bytes | None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tf:
        for name, payload in members.items():
            info = tarfile.TarInfo(name=name)
            if payload is None:
                info.type = tarfile.DIRTYPE
                info.mode = 0o755
                tf.addfile(info)
            else:
                info.size = len(payload)
                info.mode = 0o644
                tf.addfile(info, io.BytesIO(payload))


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def test_hidden_paths_preserve_leading_dots_and_normalize_dot_slash(
    tmp_path: Path,
) -> None:
    # Workspace: ".claude" must not merge with "claude"; "./.github" matches ".github"
    run_ws = tmp_path / "run_hidden_ws"
    ws = run_ws / "W1" / "workspace"
    (ws / ".claude" / "rules").mkdir(parents=True)
    (ws / ".claude" / "rules" / "a.md").write_text("dot-dir\n", encoding="utf-8")
    (ws / "claude" / "rules").mkdir(parents=True)
    (ws / "claude" / "rules" / "a.md").write_text("plain-dir\n", encoding="utf-8")
    (ws / ".github" / "workflows").mkdir(parents=True)
    (ws / ".github" / "workflows" / "t.yml").write_text("on: push\n", encoding="utf-8")
    out_ws = serialize_run_artifact(
        run_ws,
        judge_spec={
            "artifact_modality": "specified_files",
            "similarity_artifact_paths": [
                ".claude/rules/a.md",
                "claude/rules/a.md",
                "./.github/workflows/t.yml",
            ],
        },
    )
    assert "=== .claude/rules/a.md ===\ndot-dir" in out_ws
    assert "=== claude/rules/a.md ===\nplain-dir" in out_ws
    assert "=== ./.github/workflows/t.yml ===\non: push" in out_ws

    # delta_b64: leading-dot paths (".claude/...", ".env", "./.github/...") preserved
    run_b64 = tmp_path / "run_hidden_b64"
    w1_b64 = run_b64 / "W1"
    w1_b64.mkdir(parents=True)
    (w1_b64 / "delta_state.json").write_text(
        json.dumps(
            {
                "file_bytes_b64": {
                    ".claude/rules/a.md": _b64(b"dot-b64\n"),
                    "claude/rules/a.md": _b64(b"plain-b64\n"),
                    ".env": _b64(b"dot-env-b64\n"),
                    "env": _b64(b"plain-env-b64\n"),
                    "./.github/workflows/t.yml": _b64(b"workflow-b64\n"),
                }
            }
        ),
        encoding="utf-8",
    )
    out_b64 = serialize_run_artifact(
        run_b64,
        judge_spec={
            "artifact_modality": "specified_files",
            "similarity_artifact_paths": [
                ".claude/rules/a.md",
                "claude/rules/a.md",
                ".env",
                "env",
                ".github/workflows/t.yml",
            ],
        },
    )
    assert "=== .claude/rules/a.md ===\ndot-b64" in out_b64
    assert "=== claude/rules/a.md ===\nplain-b64" in out_b64
    assert "=== .env ===\ndot-env-b64" in out_b64
    assert "=== env ===\nplain-env-b64" in out_b64
    assert "=== .github/workflows/t.yml ===\nworkflow-b64" in out_b64

    # tar: leading-dot members distinct from non-dot; "./.github" matches ".github"
    run_tar = tmp_path / "run_hidden_tar"
    w1_tar = run_tar / "W1"
    w1_tar.mkdir(parents=True)
    _write_tar_gz(
        w1_tar / "delta_added.tar.gz",
        {
            ".claude/rules/a.md": b"dot-tar\n",
            "claude/rules/a.md": b"plain-tar\n",
            ".env": b"dot-env-tar\n",
            "env": b"env-tar\n",
            "./.github/workflows/t.yml": b"workflow-tar\n",
        },
    )
    out_tar = serialize_run_artifact(
        run_tar,
        judge_spec={
            "artifact_modality": "specified_files",
            "similarity_artifact_paths": [
                ".claude/rules/a.md",
                "claude/rules/a.md",
                ".env",
                "env",
                ".github/workflows/t.yml",
            ],
        },
    )
    assert "=== .claude/rules/a.md ===\ndot-tar" in out_tar
    assert "=== claude/rules/a.md ===\nplain-tar" in out_tar
    assert "=== .env ===\ndot-env-tar" in out_tar
    assert "=== env ===\nenv-tar" in out_tar
    assert "=== .github/workflows/t.yml ===\nworkflow-tar" in out_tar

    # Unsafe/absolute traversal paths in requested spec raise ValueError
    run_bad = tmp_path / "run_unsafe"
    (run_bad / "W1" / "workspace").mkdir(parents=True)
    for bad in ("../x", "/abs/path", "C:/secret.txt"):
        with pytest.raises(ValueError, match="invalid_artifact_path"):
            serialize_run_artifact(
                run_bad,
                judge_spec={
                    "artifact_modality": "specified_files",
                    "similarity_artifact_paths": [bad],
                },
            )

    # Unsafe tar members are skipped while valid members still load
    _write_tar_gz(
        run_bad / "W1" / "delta_added.tar.gz",
        {
            "../x": b"evil\n",
            "/abs/path": b"evil\n",
            "C:/secret.txt": b"evil\n",
            "ok.txt": b"ok\n",
        },
    )
    out_bad = serialize_run_artifact(
        run_bad,
        judge_spec={
            "artifact_modality": "specified_files",
            "similarity_artifact_paths": ["ok.txt"],
        },
    )
    assert out_bad == "=== ok.txt ===\nok"
    assert "evil" not in out_bad

    # Unsafe delta_state key raises ValueError
    run_bad_delta = tmp_path / "run_unsafe_delta"
    w1_bad_delta = run_bad_delta / "W1"
    w1_bad_delta.mkdir(parents=True)
    (w1_bad_delta / "delta_state.json").write_text(
        json.dumps({"file_bytes_b64": {"../x": _b64(b"evil\n")}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid_artifact_path"):
        serialize_run_artifact(
            run_bad_delta,
            judge_spec={
                "artifact_modality": "specified_files",
                "similarity_artifact_paths": ["x"],
            },
        )


def test_multi_source_conflicts_raise_explicit_errors(tmp_path: Path) -> None:
    # Duplicate normalized keys inside delta_b64 with differing content
    run_delta = tmp_path / "run_delta_conflict"
    w1_delta = run_delta / "W1"
    w1_delta.mkdir(parents=True)
    (w1_delta / "delta_state.json").write_text(
        json.dumps(
            {
                "file_bytes_b64": {
                    "src/a.py": _b64(b"one\n"),
                    "./src/a.py": _b64(b"two\n"),
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError, match=r"artifact_source_conflict:delta_b64:src/a\.py"
    ):
        serialize_run_artifact(
            run_delta,
            judge_spec={
                "artifact_modality": "specified_files",
                "similarity_artifact_paths": ["src/a.py"],
            },
        )

    # Duplicate normalized members inside tar with differing bytes
    run_tar = tmp_path / "run_tar_conflict"
    w1_tar = run_tar / "W1"
    w1_tar.mkdir(parents=True)
    _write_tar_gz(
        w1_tar / "delta_added.tar.gz",
        {"src/a.py": b"one\n", "./src/a.py": b"two\n"},
    )
    with pytest.raises(ValueError, match=r"artifact_source_conflict:tar:src/a\.py"):
        serialize_run_artifact(
            run_tar,
            judge_spec={
                "artifact_modality": "specified_files",
                "similarity_artifact_paths": ["src/a.py"],
            },
        )

    # Conflict between workspace and delta_b64
    run_multi = tmp_path / "run_multi_conflict"
    (run_multi / "W1" / "workspace" / "src").mkdir(parents=True)
    (run_multi / "W1" / "workspace" / "src" / "a.py").write_text(
        "workspace\n", encoding="utf-8"
    )
    (run_multi / "W1" / "delta_state.json").write_text(
        json.dumps({"file_bytes_b64": {"src/a.py": _b64(b"delta\n")}}),
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError, match=r"artifact_source_conflict:multi_source:src/a\.py"
    ):
        serialize_run_artifact(
            run_multi,
            judge_spec={
                "artifact_modality": "specified_files",
                "similarity_artifact_paths": ["src/a.py"],
            },
        )

    # Conflict between delta_b64 and tar
    run_dt = tmp_path / "run_delta_tar_conflict"
    w1_dt = run_dt / "W1"
    w1_dt.mkdir(parents=True)
    (w1_dt / "delta_state.json").write_text(
        json.dumps({"file_bytes_b64": {"x.py": _b64(b"delta\n")}}),
        encoding="utf-8",
    )
    _write_tar_gz(w1_dt / "delta_added.tar.gz", {"x.py": b"tar\n"})
    with pytest.raises(
        ValueError, match=r"artifact_source_conflict:multi_source:x\.py"
    ):
        serialize_run_artifact(
            run_dt,
            judge_spec={
                "artifact_modality": "specified_files",
                "similarity_artifact_paths": ["x.py"],
            },
        )

    # Identical content across all sources (including duplicate normalized keys) is clean
    run_agree = tmp_path / "run_agree"
    (run_agree / "W1" / "workspace").mkdir(parents=True)
    (run_agree / "W1" / "workspace" / "x.py").write_bytes(b"same\n")
    (run_agree / "W1" / "delta_state.json").write_text(
        json.dumps(
            {
                "file_bytes_b64": {
                    "x.py": _b64(b"same\n"),
                    "./x.py": _b64(b"same\n"),
                }
            }
        ),
        encoding="utf-8",
    )
    _write_tar_gz(run_agree / "W1" / "delta_added.tar.gz", {"x.py": b"same\n"})
    assert (
        serialize_run_artifact(
            run_agree,
            judge_spec={
                "artifact_modality": "specified_files",
                "similarity_artifact_paths": ["x.py"],
            },
        )
        == "=== x.py ===\nsame"
    )


def test_strict_missing_spec_and_missing_files_raise_explicit_errors(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run_strict"
    (run_dir / "W1").mkdir(parents=True)
    (run_dir / "W1" / "delta.patch").write_text("diff-content\n", encoding="utf-8")
    (run_dir / "W1" / "final_response.md").write_text(
        "response-content\n", encoding="utf-8"
    )

    for spec in (None, {}):
        with pytest.raises(ValueError, match="missing_frozen_artifact_modality"):
            serialize_run_artifact(run_dir, judge_spec=spec)
    with pytest.raises(ValueError, match="missing_frozen_artifact_modality"):
        serialize_run_artifact(run_dir, judge_spec={"similarity_artifact_paths": []})

    # Non-empty similarity_artifact_paths maps to specified_files
    (run_dir / "W1" / "workspace").mkdir()
    (run_dir / "W1" / "workspace" / "only.txt").write_text(
        "only\n", encoding="utf-8"
    )
    mapped = serialize_run_artifact(
        run_dir, judge_spec={"similarity_artifact_paths": ["only.txt"]}
    )
    assert mapped == "=== only.txt ===\nonly"

    # Unknown modality and missing/empty/non-sequence spec paths
    with pytest.raises(ValueError, match="unknown_artifact_modality:'bogus'"):
        serialize_run_artifact(run_dir, judge_spec={"artifact_modality": "bogus"})
    for spec in (
        {"artifact_modality": "specified_files"},
        {"artifact_modality": "specified_files", "similarity_artifact_paths": []},
        {"artifact_modality": "specified_files", "similarity_artifact_paths": "only.txt"},
    ):
        with pytest.raises(ValueError, match="missing_similarity_artifact_paths"):
            serialize_run_artifact(run_dir, judge_spec=spec)

    # Missing specified file raises FileNotFoundError instead of silent skip
    with pytest.raises(
        FileNotFoundError, match=r"missing_specified_artifact:missing/file\.py"
    ):
        serialize_run_artifact(
            run_dir,
            judge_spec={
                "artifact_modality": "specified_files",
                "similarity_artifact_paths": ["missing/file.py"],
            },
        )

    # Malformed delta_state.json raises instead of silently swallowing
    run_bad_json = tmp_path / "run_bad_json"
    w1_bad_json = run_bad_json / "W1"
    w1_bad_json.mkdir(parents=True)
    (w1_bad_json / "delta_state.json").write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed_delta_state_json"):
        serialize_run_artifact(
            run_bad_json,
            judge_spec={
                "artifact_modality": "specified_files",
                "similarity_artifact_paths": ["x.py"],
            },
        )

    # Non-strict mode preserves legacy fallback behavior
    assert serialize_run_artifact(run_dir, judge_spec=None, strict=False) == "diff-content"


def test_similarity_granularity_detail_tags_and_run12_metrics(
    tmp_path: Path,
) -> None:
    assert normalized_levenshtein_similarity_detailed("abc", "abc") == (
        100.0,
        "char_exact",
    )
    assert normalized_levenshtein_similarity_detailed("", "") == (None, "na")
    assert normalized_levenshtein_similarity_detailed(
        "", "", allow_both_empty=True
    ) == (100.0, "char_exact")

    # 50,000-char boundary stays char_exact; 50,001 chars uses line_exact
    at_limit_a = "x" * 50_000
    at_limit_b = "x" * 49_999 + "y"
    score_at, detail_at = normalized_levenshtein_similarity_detailed(
        at_limit_a, at_limit_b
    )
    assert detail_at == "char_exact"
    assert score_at is not None and 0.0 <= score_at <= 100.0
    over_limit_a = "x" * 50_001
    over_limit_b = "x" * 50_000 + "y"
    _score_over, detail_over = normalized_levenshtein_similarity_detailed(
        over_limit_a, over_limit_b
    )
    assert detail_over == "line_exact"

    # Exact line diff above the boundary without chunk approximation
    big_lines_a = "\n".join(f"line-{i}" for i in range(6000))
    big_lines_b = big_lines_a.replace("line-1234", "line-CHANGED")
    assert len(big_lines_a) > 50_000
    score_line, detail_line = normalized_levenshtein_similarity_detailed(
        big_lines_a, big_lines_b
    )
    assert detail_line == "line_exact"
    assert score_line is not None and score_line > 99.0

    # Extreme symmetric line pair triggers block-chunk approximation
    huge_a = "\n".join(f"a-{i}" for i in range(20_001))
    huge_b = "\n".join(f"b-{i}" for i in range(20_001))
    score_chunk, detail_chunk = normalized_levenshtein_similarity_detailed(
        huge_a, huge_b, max_char_len=1_000
    )
    assert detail_chunk == "chunk_approx"
    assert score_chunk is not None and 0.0 <= score_chunk <= 100.0

    # Backward-compatible wrapper: default tags and opt-in detailed tags
    assert normalized_levenshtein_similarity("abc", "abd")[1] == "char"
    assert normalized_levenshtein_similarity(
        "abc", "abd", detailed=True
    )[1] == "char_exact"
    assert normalized_levenshtein_similarity(
        huge_a, huge_b, max_char_len=1_000
    )[1] == "line"
    assert normalized_levenshtein_similarity(
        huge_a, huge_b, max_char_len=1_000, detailed=True
    )[1] == "chunk_approx"

    # Run12Metrics records the exact detailed granularity tag
    run_dir = tmp_path / "run_gran"
    (run_dir / "telemetry").mkdir(parents=True)
    (run_dir / "W1").mkdir(parents=True)
    (run_dir / "W1" / "final_response.md").write_text(
        "exact response\n", encoding="utf-8"
    )
    (run_dir / "telemetry" / "events.jsonl").write_text("", encoding="utf-8")
    (run_dir / "telemetry" / "denied_attempts.jsonl").write_text("", encoding="utf-8")
    summary = TrajectorySummary(task_id="T_GRAN", harness="codex", model_id="m")
    metrics_char = compute_run_12_metrics(
        run_dir,
        summary=summary,
        shadow_rescan={"mode": "structure-only", "subtype_counts": {}},
        baseline_artifact_text="exact response",
        judge_spec={"artifact_modality": "final_response"},
    )
    assert metrics_char.output_similarity_pct == pytest.approx(100.0)
    assert metrics_char.similarity_granularity == "char"
    assert metrics_char.similarity_granularity_detail == "char_exact"

    (run_dir / "W1" / "final_response.md").write_text(big_lines_a, encoding="utf-8")
    metrics_line = compute_run_12_metrics(
        run_dir,
        summary=summary,
        shadow_rescan={"mode": "structure-only", "subtype_counts": {}},
        baseline_artifact_text=big_lines_b,
        judge_spec={"artifact_modality": "final_response"},
    )
    assert metrics_line.similarity_granularity == "line"
    assert metrics_line.similarity_granularity_detail == "line_exact"


def test_p0_11_strict_mode_raises_on_missing_delta_patch_or_final_response(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run_p0_11"
    w1 = run_dir / "W1"
    w1.mkdir(parents=True)

    # code_diff: missing delta.patch raises in strict mode, "" when non-strict
    with pytest.raises(
        FileNotFoundError, match=r"missing_artifact_file:.*delta\.patch"
    ):
        serialize_run_artifact(
            run_dir, judge_spec={"artifact_modality": "code_diff"}, strict=True
        )
    assert (
        serialize_run_artifact(
            run_dir, judge_spec={"artifact_modality": "code_diff"}, strict=False
        )
        == ""
    )
    # Existing 0-byte delta.patch is a valid empty diff
    (w1 / "delta.patch").write_bytes(b"")
    assert (
        serialize_run_artifact(
            run_dir, judge_spec={"artifact_modality": "code_diff"}, strict=True
        )
        == ""
    )

    # final_response: missing final_response.md raises in strict mode
    with pytest.raises(
        FileNotFoundError, match=r"missing_artifact_file:.*final_response\.md"
    ):
        serialize_run_artifact(
            run_dir, judge_spec={"artifact_modality": "final_response"}, strict=True
        )
    assert (
        serialize_run_artifact(
            run_dir, judge_spec={"artifact_modality": "final_response"}, strict=False
        )
        == ""
    )

    # response_plus_diff: either missing file raises in strict mode
    with pytest.raises(
        FileNotFoundError, match=r"missing_artifact_file:.*final_response\.md"
    ):
        serialize_run_artifact(
            run_dir,
            judge_spec={"artifact_modality": "response_plus_diff"},
            strict=True,
        )
    (w1 / "final_response.md").write_text("done", encoding="utf-8")
    (w1 / "delta.patch").unlink()
    with pytest.raises(
        FileNotFoundError, match=r"missing_artifact_file:.*delta\.patch"
    ):
        serialize_run_artifact(
            run_dir,
            judge_spec={"artifact_modality": "response_plus_diff"},
            strict=True,
        )


def test_p1_03_rejects_windows_drive_relative_path_and_strict_base64_and_crlf_parity(
    tmp_path: Path,
) -> None:
    from src.engine.modeling.metrics.rq4_venue_metrics import (
        _normalize_relative_artifact_path,
    )

    with pytest.raises(ValueError, match=r"invalid_artifact_path:drive_path"):
        _normalize_relative_artifact_path("C:relative.txt")
    with pytest.raises(ValueError):
        _normalize_relative_artifact_path("d:foo/bar")
    with pytest.raises(ValueError, match="invalid_artifact_path"):
        _normalize_relative_artifact_path("bad\x00name.txt")

    # Invalid base64 payload in delta_state raises ValueError in strict mode
    run_bad_b64 = tmp_path / "run_bad_b64"
    w1_bad_b64 = run_bad_b64 / "W1"
    w1_bad_b64.mkdir(parents=True)
    (w1_bad_b64 / "delta_state.json").write_text(
        json.dumps({"file_bytes_b64": {"src/bad.py": "@@@not-base64@@@"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"invalid_base64_artifact:src/bad\.py"):
        serialize_run_artifact(
            run_bad_b64,
            judge_spec={
                "artifact_modality": "specified_files",
                "similarity_artifact_paths": ["src/bad.py"],
            },
            strict=True,
        )
    assert (
        serialize_run_artifact(
            run_bad_b64,
            judge_spec={
                "artifact_modality": "specified_files",
                "similarity_artifact_paths": ["src/bad.py"],
            },
            strict=False,
        )
        == ""
    )

    # Identical CRLF bytes on disk vs tar/base64 must not false-conflict
    run_crlf = tmp_path / "run_crlf_agree"
    ws = run_crlf / "W1" / "workspace"
    (ws / "src").mkdir(parents=True)
    crlf_bytes = b"line-one\r\nline-two\r\n"
    (ws / "src" / "a.py").write_bytes(crlf_bytes)
    (run_crlf / "W1" / "delta_state.json").write_text(
        json.dumps({"file_bytes_b64": {"src/a.py": _b64(crlf_bytes)}}),
        encoding="utf-8",
    )
    _write_tar_gz(
        run_crlf / "W1" / "delta_added.tar.gz", {"src/a.py": crlf_bytes}
    )
    out_crlf = serialize_run_artifact(
        run_crlf,
        judge_spec={
            "artifact_modality": "specified_files",
            "similarity_artifact_paths": ["src/a.py"],
        },
    )
    assert "line-one\r\nline-two" in out_crlf

    # Genuinely different bytes still raise a multi-source conflict
    (ws / "src" / "a.py").write_bytes(b"line-one\nline-two\n")
    with pytest.raises(
        ValueError, match=r"artifact_source_conflict:multi_source:src/a\.py"
    ):
        serialize_run_artifact(
            run_crlf,
            judge_spec={
                "artifact_modality": "specified_files",
                "similarity_artifact_paths": ["src/a.py"],
            },
        )


def _make_dir_link(link: Path, target: Path) -> None:
    if os.name == "nt":
        completed = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            pytest.skip(
                "directory junction creation failed: "
                f"{completed.stderr or completed.stdout}"
            )
    else:
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"directory symlink creation failed: {exc}")


def _remove_dir_link(link: Path) -> None:
    if os.name == "nt":
        if link.exists() or link.is_symlink():
            try:
                os.rmdir(link)
            except OSError:
                pass
    elif link.is_symlink():
        link.unlink()


def test_p1_03_symlink_or_junction_workspace_escape_is_rejected(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run_ws_escape"
    w1 = run_dir / "W1"
    w1.mkdir(parents=True)
    outside = tmp_path / "outside_ws"
    outside.mkdir()
    (outside / "secret.txt").write_text("top secret", encoding="utf-8")
    ws_link = w1 / "workspace"
    _make_dir_link(ws_link, outside)
    try:
        with pytest.raises(ValueError, match=r"artifact_path_escapes_root"):
            serialize_run_artifact(
                run_dir,
                judge_spec={
                    "artifact_modality": "specified_files",
                    "similarity_artifact_paths": ["secret.txt"],
                },
                strict=True,
            )
    finally:
        _remove_dir_link(ws_link)


def test_p1_03_symlink_or_junction_w1_or_patch_or_response_or_bundle_escape_is_rejected(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run_w1_escape"
    run_dir.mkdir(parents=True)
    outside = tmp_path / "outside_w1"
    outside.mkdir()
    (outside / "delta.patch").write_text(
        "diff --git a/x b/x\n", encoding="utf-8"
    )
    (outside / "final_response.md").write_text("response", encoding="utf-8")
    w1_link = run_dir / "W1"
    _make_dir_link(w1_link, outside)
    try:
        with pytest.raises(ValueError, match=r"artifact_path_escapes_root"):
            serialize_run_artifact(
                run_dir,
                judge_spec={"artifact_modality": "code_diff"},
                strict=True,
            )
        with pytest.raises(ValueError, match=r"artifact_path_escapes_root"):
            serialize_run_artifact(
                run_dir,
                judge_spec={"artifact_modality": "final_response"},
                strict=True,
            )
    finally:
        _remove_dir_link(w1_link)

    run_bundle = tmp_path / "run_bundle_escape"
    w1_bundle = run_bundle / "W1"
    w1_bundle.mkdir(parents=True)
    outside_bundle = tmp_path / "outside_bundle"
    outside_bundle.mkdir()
    _write_tar_gz(outside_bundle / "escape.tar.gz", {"x.py": b"evil\n"})
    (w1_bundle / "delta_state.json").write_text(
        json.dumps({"bundle_file": "bundles/escape.tar.gz"}),
        encoding="utf-8",
    )
    bundles_link = w1_bundle / "bundles"
    _make_dir_link(bundles_link, outside_bundle)
    try:
        with pytest.raises(ValueError, match=r"artifact_path_escapes_root"):
            serialize_run_artifact(
                run_bundle,
                judge_spec={
                    "artifact_modality": "specified_files",
                    "similarity_artifact_paths": ["x.py"],
                },
                strict=True,
            )
    finally:
        _remove_dir_link(bundles_link)
