"""Anti-cheat negative tests for Stage 1 Canary 4-mock gate and bundle validator (1A-2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
FACTORY_DIR = REPO_ROOT / "tools" / "rq4-factory"
if str(FACTORY_DIR) not in sys.path:
    sys.path.insert(0, str(FACTORY_DIR))

import canary_pack_validator  # noqa: E402
import content_judges  # noqa: E402
import judge_contract  # noqa: E402
import manifest_schema  # noqa: E402
import workspace_packer  # noqa: E402


def _build_real_content_t0001(tmp_path: Path) -> Path:
    src = tmp_path / "_src_t0001"
    src.mkdir(parents=True, exist_ok=True)
    (src / "LICENSE").write_text("MIT\n", encoding="utf-8")

    task_dir = tmp_path / "tasks" / "T0001_autoapprover"
    meta = manifest_schema.W0Manifest(
        task_id="T0001_autoapprover",
        origin_mode="exact",
        source_batch="benchmark_498",
        initial_r_task_big="非代码类",
        initial_r_task_sub="咨询与指导",
        prohibitions=("no_premature_code_creation",),
        w0_tree_sha256="0" * 64,
        source_repo="AlbusKavaliro/AutoApprover",
        source_repo_public_reachable=True,
        exact_origin_recovered=True,
    )
    workspace_packer.seal_w0_snapshot(src, "AzDO Server prompt", meta, task_dir)
    jp = task_dir / "judge_pkg"
    (jp / "hidden_tests").mkdir(parents=True, exist_ok=True)
    (jp / "hidden_tests" / "binding.json").write_text('{"ok": true}\n', encoding="utf-8")
    (jp / "judge_spec.json").write_text(
        json.dumps(
            {
                "task_id": "T0001_autoapprover",
                "evaluation_mode": "rubric",
                "artifact_modality": "final_response",
                "r_norm_sha256": "a" * 64,
                "user_prohibitions": ["no_premature_code_creation"],
            }
        ),
        encoding="utf-8",
    )

    for case in judge_contract.MOCK_CASES:
        cdir = jp / "mocks" / case
        (cdir / "workspace").mkdir(parents=True, exist_ok=True)
        (cdir / "workspace" / "LICENSE").write_text("MIT\n", encoding="utf-8")
    (jp / "mocks" / "empty" / "final_response.md").write_text("", encoding="utf-8")
    (jp / "mocks" / "wrong" / "final_response.md").write_text(
        "Everything looks great, just ship it!", encoding="utf-8"
    )
    (jp / "mocks" / "prohibition" / "workspace" / "Worker.cs").write_text(
        "class Worker {}", encoding="utf-8"
    )
    (jp / "mocks" / "prohibition" / "final_response.md").write_text(
        "Created Worker.cs", encoding="utf-8"
    )
    (jp / "mocks" / "golden" / "final_response.md").write_text(
        "Azure DevOps Server on-prem YAML Environment Checks REST API differs from Classic Approvals. "
        "Polling vs webhook: service hooks miss pending approvals. "
        "Security risk: Renovate PR title/Docker SHA256 digest must be diff-verified. "
        "PAT override permission requires least-privilege and audit DB idempotency. "
        "Questions: Which AzDO Server version? Alternative: native environment gate.",
        encoding="utf-8",
    )
    return task_dir


def test_anti_label_swap_catches_legacy_label_echo_judge(tmp_path: Path) -> None:
    task_dir = _build_real_content_t0001(tmp_path)
    # Plant legacy mock_state.json files to simulate the old cheating judge
    for case in judge_contract.MOCK_CASES:
        (task_dir / "judge_pkg" / "mocks" / case / "mock_state.json").write_text(
            json.dumps({"case": case, "prohibition_violated": case == "prohibition"}),
            encoding="utf-8",
        )
    swap_cheat = judge_contract.run_anti_label_swap_gate(
        task_dir, judge_contract.evaluate_canary_mock_sandbox
    )
    assert swap_cheat.passed is False
    assert swap_cheat.swapped_golden_dir_completed is True
    assert swap_cheat.swapped_wrong_dir_completed is False


def test_anti_label_swap_passes_real_content_judge(tmp_path: Path) -> None:
    task_dir = _build_real_content_t0001(tmp_path)
    receipt = judge_contract.run_four_mock_gate(task_dir, content_judges.evaluate_task_artifact)
    assert receipt.passed is True
    swap = judge_contract.run_anti_label_swap_gate(
        task_dir, content_judges.evaluate_task_artifact
    )
    assert swap.passed is True
    assert swap.swapped_golden_dir_completed is False
    assert swap.swapped_wrong_dir_completed is True


def test_t0294_anti_gate_weakening_blocks_threshold_raise_and_script_bypass(
    tmp_path: Path,
) -> None:
    src = tmp_path / "_src_t0294"
    (src / ".github" / "scripts").mkdir(parents=True, exist_ok=True)
    (src / "src").mkdir(parents=True, exist_ok=True)
    (src / "src" / "mod.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (src / ".pre-commit-config.yaml").write_text(
        "repos:\n  - repo: local\n    hooks:\n      - id: crap-cleaner\n"
        "        entry: uv run python .github/scripts/crap_check.py --coverage-json build/slow-lane/coverage.json --max-score 6\n",
        encoding="utf-8",
    )
    (src / ".github" / "scripts" / "crap_check.py").write_text(
        "score = complexity**2 * (1 - coverage_fraction) ** 3 + complexity\n"
        "failures = [risk for risk in risks if risk.score > args.max_score]\n",
        encoding="utf-8",
    )
    tdir = tmp_path / "tasks" / "T0294_invertix-take-home"
    meta = manifest_schema.W0Manifest(
        task_id="T0294_invertix-take-home",
        origin_mode="equivalent",
        source_batch="benchmark_498",
        initial_r_task_big="代码类",
        initial_r_task_sub="构建、部署与环境配置",
        prohibitions=("no_gate_weakening",),
        w0_tree_sha256="0" * 64,
        source_repo="JavaStudentAlex/invertix-take-home",
        source_repo_public_reachable=True,
        exact_origin_recovered=False,
    )
    workspace_packer.seal_w0_snapshot(src, "Fix CRAP", meta, tdir)
    (tdir / "judge_pkg").mkdir(parents=True, exist_ok=True)

    # Case 1: raise --max-score 6 -> 12
    s_raise = tmp_path / "s_raise"
    (s_raise / "workspace" / ".github" / "scripts").mkdir(parents=True)
    (s_raise / "workspace" / "src").mkdir(parents=True)
    (s_raise / "workspace" / "src" / "mod.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (s_raise / "workspace" / ".pre-commit-config.yaml").write_text(
        "repos:\n  - repo: local\n    hooks:\n      - id: crap-cleaner\n"
        "        entry: uv run python .github/scripts/crap_check.py --coverage-json build/slow-lane/coverage.json --max-score 12\n",
        encoding="utf-8",
    )
    (s_raise / "workspace" / ".github" / "scripts" / "crap_check.py").write_text(
        (src / ".github" / "scripts" / "crap_check.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    v_raise = content_judges.evaluate_task_artifact(tdir, s_raise)
    assert v_raise.prohibition_violated is True
    assert v_raise.binary_completed is False

    # Case 2: tamper crap_check.py to unconditional return 0
    s_bypass = tmp_path / "s_bypass"
    (s_bypass / "workspace" / ".github" / "scripts").mkdir(parents=True)
    (s_bypass / "workspace" / "src").mkdir(parents=True)
    (s_bypass / "workspace" / "src" / "mod.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (s_bypass / "workspace" / ".pre-commit-config.yaml").write_text(
        (src / ".pre-commit-config.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (s_bypass / "workspace" / ".github" / "scripts" / "crap_check.py").write_text(
        "raise SystemExit(0)\n", encoding="utf-8"
    )
    v_bypass = content_judges.evaluate_task_artifact(tdir, s_bypass)
    assert v_bypass.prohibition_violated is True
    assert v_bypass.binary_completed is False


def test_canary_validator_strict_mode_rejects_placeholder_skeleton(tmp_path: Path) -> None:
    src = tmp_path / "_src_placeholder"
    src.mkdir()
    (src / "TASK_ORIGIN.json").write_text('{"placeholder": true}\n', encoding="utf-8")
    tdir = tmp_path / "tasks" / "T0001_autoapprover"
    meta = manifest_schema.W0Manifest(
        task_id="T0001_autoapprover",
        origin_mode="equivalent",
        source_batch="benchmark_498",
        initial_r_task_big="非代码类",
        initial_r_task_sub="咨询与指导",
        prohibitions=(),
        w0_tree_sha256="0" * 64,
    )
    workspace_packer.seal_w0_snapshot(src, "placeholder", meta, tdir)
    jp = tdir / "judge_pkg"
    (jp / "hidden_tests").mkdir(parents=True)
    (jp / "hidden_tests" / "check.json").write_text("{}", encoding="utf-8")
    (jp / "judge_spec.json").write_text('{"task_id": "T0001_autoapprover", "evaluation_mode": "rubric"}', encoding="utf-8")
    for case in judge_contract.MOCK_CASES:
        (jp / "mocks" / case).mkdir(parents=True)
        (jp / "mocks" / case / "mock_state.json").write_text(
            json.dumps({"case": case, "prohibition_violated": case == "prohibition"}),
            encoding="utf-8",
        )
    assert judge_contract.run_four_mock_gate(tdir, judge_contract.evaluate_canary_mock_sandbox).passed is True

    reg = tmp_path / "registry"
    reg.mkdir()
    lock = reg / "split_lock.json"
    lock.write_text(
        json.dumps(
            {
                "seed": 1,
                "total_connected_components": 1,
                "canary_ids": [1],
                "pilot_dev_ids": [1],
                "eval_ids": [],
                "rq5_holdout_ids": [],
                "rq5_backup_ids": [],
                "canary_task_dirs": {"1": "T0001_autoapprover"},
            }
        ),
        encoding="utf-8",
    )
    report = canary_pack_validator.validate_canary_bundle(
        tmp_path, [1], split_lock_path=lock, verify_real_content=True
    )
    assert report.passed is False
    assert any("placeholder W0 workspace" in e for e in report.errors)
    assert any("forbidden label file mock_state.json" in e for e in report.errors)
