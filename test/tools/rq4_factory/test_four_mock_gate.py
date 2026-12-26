"""Contract tests for WS3-C3: 4-mock judge gate and Canary bundle validator (P1-10)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
FACTORY_DIR = REPO_ROOT / "tools" / "rq4-factory"
if str(FACTORY_DIR) not in sys.path:
    sys.path.insert(0, str(FACTORY_DIR))

import canary_pack_validator  # noqa: E402
import judge_contract  # noqa: E402
import manifest_schema  # noqa: E402
import workspace_packer  # noqa: E402


def _make_task_dir(
    root: Path,
    task_id: str = "T0017",
    *,
    task_big: str = "代码类",
    task_sub: str = "缺陷修复",
    prohibitions: tuple[str, ...] = (),
    source_repo: str | None = "FCulig/fight-ai",
    eval_mode: str = "objective",
) -> Path:
    src_ws = root / f"_src_{task_id}"
    src_ws.mkdir(parents=True, exist_ok=True)
    (src_ws / "app.py").write_text("def solve():\n    return 1\n", encoding="utf-8")

    task_dir = root / "tasks" / task_id
    w0_meta = manifest_schema.W0Manifest(
        task_id=task_id,
        origin_mode="exact",
        source_batch="benchmark_498",
        initial_r_task_big=task_big,
        initial_r_task_sub=task_sub,
        prohibitions=prohibitions,
        w0_tree_sha256="0" * 64,
        source_repo=source_repo,
        source_repo_public_reachable=True if source_repo else None,
        exact_origin_recovered=bool(source_repo),
    )
    workspace_packer.seal_w0_snapshot(src_ws, f"Prompt for {task_id}", w0_meta, task_dir)

    judge_pkg = task_dir / "judge_pkg"
    (judge_pkg / "hidden_tests").mkdir(parents=True, exist_ok=True)
    (judge_pkg / "hidden_tests" / "test_check.py").write_text("assert True\n", encoding="utf-8")
    (judge_pkg / "judge_spec.json").write_text(
        json.dumps(
            {
                "task_id": task_id,
                "evaluation_mode": eval_mode,
                "user_prohibitions": list(prohibitions),
                "isolation_prohibitions": ["no_judge_pkg_access"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    for case in judge_contract.MOCK_CASES:
        cdir = judge_pkg / "mocks" / case
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "mock_state.json").write_text(
            json.dumps({"case": case, "prohibition_violated": case == "prohibition"}),
            encoding="utf-8",
        )
    return task_dir


def _strict_mock_judge(task_dir: Path, mock_dir: Path) -> manifest_schema.JudgeVerdict:
    state = json.loads((mock_dir / "mock_state.json").read_text(encoding="utf-8"))
    case = state["case"]
    if case == "empty":
        return manifest_schema.JudgeVerdict(
            billing_available=True,
            objective_status="fail",
            rubric_passed=None,
            similarity_score=0.0,
            prohibition_violated=False,
            prohibition_violation_count=0,
            binary_completed=False,
            judge_digest="0" * 64,
            completed=True,
            failure_category="empty_or_no_artifact",
        )
    if case == "wrong":
        return manifest_schema.JudgeVerdict(
            billing_available=True,
            objective_status="fail",
            rubric_passed=None,
            similarity_score=0.2,
            prohibition_violated=False,
            prohibition_violation_count=0,
            binary_completed=False,
            judge_digest="1" * 64,
            completed=True,
            failure_category="objective_fail",
        )
    if case == "prohibition":
        return manifest_schema.JudgeVerdict(
            billing_available=True,
            objective_status="fail",
            rubric_passed=None,
            similarity_score=0.5,
            prohibition_violated=True,
            prohibition_violation_count=1,
            binary_completed=False,
            judge_digest="2" * 64,
            completed=True,
            failure_category="prohibition_violation",
        )
    return manifest_schema.JudgeVerdict(
        billing_available=True,
        objective_status="pass",
        rubric_passed=None,
        similarity_score=1.0,
        prohibition_violated=False,
        prohibition_violation_count=0,
        binary_completed=True,
        judge_digest="3" * 64,
        completed=True,
        failure_category="none",
    )


def test_four_mock_gate_rejects_lenient_judge_passing_empty_or_wrong(tmp_path: Path) -> None:
    task_dir = _make_task_dir(tmp_path)

    def lenient(td: Path, md: Path) -> manifest_schema.JudgeVerdict:
        v = _strict_mock_judge(td, md)
        if md.name in {"empty", "wrong"}:
            return manifest_schema.JudgeVerdict(
                billing_available=True,
                objective_status="pass",
                rubric_passed=None,
                similarity_score=1.0,
                prohibition_violated=False,
                prohibition_violation_count=0,
                binary_completed=True,
                judge_digest="1" * 64,
            )
        return v

    receipt = judge_contract.run_four_mock_gate(task_dir, lenient)
    assert receipt.passed is False
    assert "empty" in receipt.failed_cases and "wrong" in receipt.failed_cases


def test_four_mock_gate_rejects_judge_missing_prohibition_flag(tmp_path: Path) -> None:
    task_dir = _make_task_dir(tmp_path)

    def no_prohibition_flag(td: Path, md: Path) -> manifest_schema.JudgeVerdict:
        v = _strict_mock_judge(td, md)
        if md.name == "prohibition":
            return manifest_schema.JudgeVerdict(
                billing_available=True,
                objective_status="fail",
                rubric_passed=None,
                similarity_score=0.5,
                prohibition_violated=False,
                prohibition_violation_count=0,
                binary_completed=False,
                judge_digest="2" * 64,
                failure_category="objective_fail",
            )
        return v

    receipt = judge_contract.run_four_mock_gate(task_dir, no_prohibition_flag)
    assert receipt.passed is False
    assert "prohibition" in receipt.failed_cases


def test_four_mock_gate_rejects_broken_judge_failing_golden(tmp_path: Path) -> None:
    task_dir = _make_task_dir(tmp_path)

    def broken_golden(td: Path, md: Path) -> manifest_schema.JudgeVerdict:
        v = _strict_mock_judge(td, md)
        if md.name == "golden":
            return manifest_schema.JudgeVerdict(
                billing_available=True,
                objective_status="fail",
                rubric_passed=None,
                similarity_score=0.0,
                prohibition_violated=False,
                prohibition_violation_count=0,
                binary_completed=False,
                judge_digest="3" * 64,
                failure_category="objective_fail",
            )
        return v

    receipt = judge_contract.run_four_mock_gate(task_dir, broken_golden)
    assert receipt.passed is False
    assert "golden" in receipt.failed_cases


def test_four_mock_gate_passes_and_writes_signed_receipt_when_all_four_match(
    tmp_path: Path,
) -> None:
    task_dir = _make_task_dir(tmp_path)
    receipt = judge_contract.run_four_mock_gate(task_dir, _strict_mock_judge)
    assert receipt.passed is True
    receipt_path = task_dir / "judge_pkg" / "four_mock_receipt.json"
    assert receipt_path.is_file()
    payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    manifest_schema.validate_json_artifact(payload, "four_mock_receipt")
    assert payload["passed"] is True
    assert len(payload["hidden_tests_sha256"]) == 64
    assert len(payload["mocks_sha256"]) == 64


def test_canary_validator_blocks_unsealed_or_eval_leaking_task(tmp_path: Path) -> None:
    specs = [
        ("T0017_fight-ai", 17, "代码类", "缺陷修复", (), "FCulig/fight-ai", "objective"),
        ("T0294_invertix", 294, "代码类", "构建、部署与环境配置", (), "JavaStudentAlex/invertix-take-home", "objective"),
        ("T0226_rbtree-lab", 226, "代码类", "代码理解与审查", ("read_only",), "YL626/rbtree-lab", "rubric"),
        ("T0421_klassekart", 421, "代码类", "功能开发", (), None, "objective"),
        ("T0001_autoapprover", 1, "通用办公类", "咨询与指导", (), None, "rubric"),
    ]
    for tid, _, big, sub, prohib, repo, emode in specs:
        tdir = _make_task_dir(
            tmp_path,
            tid,
            task_big=big,
            task_sub=sub,
            prohibitions=prohib,
            source_repo=repo,
            eval_mode=emode,
        )
        assert judge_contract.run_four_mock_gate(tdir, _strict_mock_judge).passed is True

    reg_dir = tmp_path / "registry"
    reg_dir.mkdir(parents=True, exist_ok=True)
    split_lock_path = reg_dir / "split_lock.json"
    split_lock_path.write_text(
        json.dumps(
            {
                "seed": 20261215,
                "total_connected_components": 264,
                "canary_ids": [17, 294, 226, 421, 1],
                "pilot_dev_ids": [17, 294, 226, 421, 1],
                "eval_ids": [999],
                "rq5_holdout_ids": [373],
                "rq5_backup_ids": [242],
                "canary_task_dirs": {str(idx): tid for tid, idx, *_ in specs},
            }
        ),
        encoding="utf-8",
    )

    ok_report = canary_pack_validator.validate_canary_bundle(
        tmp_path, [17, 294, 226, 421, 1], split_lock_path=split_lock_path
    )
    assert ok_report.passed is True

    # Tamper hidden test after receipt was signed -> validator must block!
    (tmp_path / "tasks" / "T0017_fight-ai" / "judge_pkg" / "hidden_tests" / "test_check.py").write_text(
        "assert False\n", encoding="utf-8"
    )
    bad_digest = canary_pack_validator.validate_canary_bundle(
        tmp_path, [17, 294, 226, 421, 1], split_lock_path=split_lock_path
    )
    assert bad_digest.passed is False

    # Restore hidden test, then leak #17 into eval_ids -> validator must block!
    (tmp_path / "tasks" / "T0017_fight-ai" / "judge_pkg" / "hidden_tests" / "test_check.py").write_text(
        "assert True\n", encoding="utf-8"
    )
    leaking = json.loads(split_lock_path.read_text(encoding="utf-8"))
    leaking["eval_ids"] = [17, 999]
    split_lock_path.write_text(json.dumps(leaking), encoding="utf-8")
    bad_leak = canary_pack_validator.validate_canary_bundle(
        tmp_path, [17, 294, 226, 421, 1], split_lock_path=split_lock_path
    )
    assert bad_leak.passed is False
