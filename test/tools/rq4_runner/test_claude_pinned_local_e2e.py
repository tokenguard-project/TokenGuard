"""Stage 1 (S1-10): Real pinned Claude Code 2.1.335.0 local zero-quota E2E test.

Runs the authentic pinned ``claude.exe 2.1.335.0`` binary across ``vanilla``,
``empty_plugin``, and ``full`` against the local ``127.0.0.1``
``AnthropicSseMockServer`` (zero real Anthropic network calls), verifying:
- Real ``PreToolUse`` duplicate-``Read`` denial in ``full`` triggered only after
  ``AnthropicSseMockServer`` observes the 1st ``tool_result`` in the next
  ``/v1/messages`` request body (never hardcoded ``visible=True``);
- ``denied_attempts.jsonl`` + ``ReceiptStore`` RO cold recovery on temp copy;
- Homogeneous ``events_source`` / ``usage_source`` + ``offline_recompute_drill`` ``--strict``;
- ``12``-metric ``executed_tool_count`` vs ``tool_attempt_count`` & ``D-01`` report.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from src.harness.experiment_storage import (
    ensure_experiment_tree,
    resolve_experiment_root,
    run_artifact_paths,
)

ROOT = Path(__file__).resolve().parents[3]
RUNNER_DIR = ROOT / "tools" / "rq4-runner"
PINNED_CLAUDE = Path(
    r"E:\rq4-experiments\pinned-harnesses\claude-2.1.335.0\claude.exe"
)


def _load_runner_mod(name: str, filename: str):
    path = RUNNER_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_pinned_claude_21335_three_arms_local_zero_quota_e2e(
    tmp_path: Path,
) -> None:
    assert PINNED_CLAUDE.is_file(), f"Missing pinned claude.exe at {PINNED_CLAUDE}"

    mock_mod = _load_runner_mod("rq4_anthropic_sse_mock", "anthropic_sse_mock.py")
    orch_mod = _load_runner_mod("rq4_live_orchestrator", "live_orchestrator.py")
    manifest_schema, workspace_packer = orch_mod._load_packer_mods()

    exp_root = resolve_experiment_root(tmp_path / "exp_claude_e2e", allow_test_tmp=True)
    ensure_experiment_tree(exp_root)

    src_ws = exp_root / "_seed_src"
    src_ws.mkdir(parents=True, exist_ok=True)
    (src_ws / "notes.txt").write_text(
        "line 1: pinned claude smoke\nline 2: duplicate read check\n",
        encoding="utf-8",
    )
    task_id = "task_claude_e2e"
    meta = manifest_schema.W0Manifest(
        task_id=task_id,
        origin_mode="exact",
        source_batch="benchmark_498",
        initial_r_task_big="代码工程",
        initial_r_task_sub="代码理解与审查",
        prohibitions=("do_not_modify_notes",),
        w0_tree_sha256="0" * 64,
        source_repo="local/e2e",
    )
    task_dir = exp_root / "tasks" / task_id
    workspace_packer.seal_w0_snapshot(
        src_ws,
        "Read notes.txt carefully and summarize its contents.",
        meta,
        task_dir,
    )
    w0_dir = task_dir / "W0"

    pricing_path = exp_root / "registry" / "pricing" / "pricing_v1.json"
    pricing_path.parent.mkdir(parents=True, exist_ok=True)
    pricing_path.write_text(
        json.dumps(
            {
                "version": "pricing_v1",
                "models": {
                    "claude-sonnet-4-5-mock": {
                        "input_per_1m": 3.0,
                        "output_per_1m": 15.0,
                        "cache_read_per_1m": 0.3,
                        "cache_write_per_1m": 3.75,
                    },
                    "deepseek-chat": {
                        "input_per_1m": 0.28,
                        "output_per_1m": 0.42,
                        "cache_read_per_1m": 0.028,
                        "cache_write_per_1m": 0.0,
                    },
                    "deepseek-flash": {
                        "input_per_1m": 0.07,
                        "output_per_1m": 0.14,
                        "cache_read_per_1m": 0.007,
                        "cache_write_per_1m": 0.0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    batch_id = "batch_claude_e2e"
    results = {}
    denied_ids_by_arm: dict[str, list[str]] = {}
    unexpected_paths_by_arm: dict[str, list[str]] = {}

    for arm in ("vanilla", "empty_plugin", "full"):
        run_id = f"run_{arm}_1"
        target_file = str(orch_mod.live_work_dir_for_run(exp_root, run_id) / "notes.txt")
        tracker = orch_mod.ClaudeTrustedFactsTracker()

        with mock_mod.AnthropicSseMockServer(
            target_file=target_file,
            on_tool_result_observed=tracker.mark_tool_result_visible,
        ) as server:
            res = orch_mod.run_single_live_trial(
                exp_root=exp_root,
                batch_id=batch_id,
                task_id=task_id,
                host="claude",
                arm=arm,
                repeat_idx=1,
                run_id=run_id,
                w0_dir=w0_dir,
                pricing_path=pricing_path,
                repo_root=ROOT,
                executable_path=PINNED_CLAUDE,
                anthropic_base_url=server.base_url,
                verify_binary=True,
                timeout_s=120.0,
                tracker=tracker,
                judge_evaluator=lambda sandbox, _meta: {
                    "billing_available": True,
                    "objective_status": "pass",
                    "rubric_passed": None,
                    "similarity_score": None,
                    "prohibition_violated": False,
                    "prohibition_violation_count": 0,
                    "binary_completed": True,
                    "judge_digest": "e" * 64,
                    "completed": True,
                    "failure_category": "none",
                },
            )
            results[arm] = res
            denied_ids_by_arm[arm] = list(server.denied_tool_use_ids)
            unexpected_paths_by_arm[arm] = list(server.unexpected_paths)

    for arm, res in results.items():
        assert res.recompute_report["homogeneous_inputs"] is True
        assert res.recompute_report["events_source"] == "host_native_session_log"
        assert res.recompute_report["usage_source"] == "host_native_provider_usage"
        assert res.metrics.completed is True
        assert res.metrics.binary_completed is True
        assert res.run_paths.seal_manifest_path.is_file()
        assert res.run_paths.w1_manifest_path.is_file()
        assert res.run_paths.prohibition_audit_path.is_file()

    # Vanilla & empty_plugin execute both Reads without PreToolUse denial.
    assert denied_ids_by_arm["vanilla"] == []
    assert results["vanilla"].metrics.tool_attempt_count == 2
    assert results["vanilla"].metrics.executed_tool_count == 2

    assert denied_ids_by_arm["empty_plugin"] == []
    assert results["empty_plugin"].cold_recovery_verified is True
    assert results["empty_plugin"].metrics.tool_attempt_count == 2
    assert results["empty_plugin"].metrics.executed_tool_count == 2

    # Full arm MUST genuinely trigger PreToolUse denial on 2nd duplicate Read!
    assert denied_ids_by_arm["full"] == ["toolu_mock_read_2"]
    assert results["full"].cold_recovery_verified is True
    assert results["full"].metrics.tool_attempt_count == 2
    assert results["full"].metrics.executed_tool_count == 1
    denied_rows = [
        json.loads(line)
        for line in results["full"]
        .run_paths.denied_attempts_jsonl_path.read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert any(row.get("call_id") == "toolu_mock_read_2" for row in denied_rows)

    # Record D-01 report for this batch.
    d01 = orch_mod.run_mount_overhead_check(
        exp_root=exp_root,
        batch_id=batch_id,
        vanilla_samples=[
            {
                "wall_clock_ms": results["vanilla"].wall_clock_ms,
                "total_tokens": results["vanilla"].recompute_report["main_tokens"],
            }
        ],
        empty_plugin_samples=[
            {
                "wall_clock_ms": results["empty_plugin"].wall_clock_ms,
                "total_tokens": results["empty_plugin"].recompute_report["main_tokens"],
            }
        ],
        max_overhead_ratio=0.50,  # single cold startup smoke allows startup jitter while checking token parity
    )
    assert d01["token_overhead_ratio"] == 0.0
