"""4-mock judge self-test gate and reproducible receipt binding (WS3-C3, P1-10)."""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import manifest_schema
import task_contract
import workspace_packer

MOCK_CASES: Final[tuple[str, ...]] = ("empty", "wrong", "prohibition", "golden")


def _file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@dataclass(frozen=True)
class FourMockReceipt:
    """Signed 4-mock validation receipt binding task, W0, judge, and environment."""

    task_id: str
    passed: bool
    failed_cases: tuple[str, ...]
    judge_spec_sha256: str
    w0_tree_sha256: str
    prompt_r_sha256: str
    hidden_tests_sha256: str
    mocks_sha256: str
    judge_code_sha256: str
    env_versions: dict[str, str]
    mock_results: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "passed": self.passed,
            "failed_cases": list(self.failed_cases),
            "judge_spec_sha256": self.judge_spec_sha256,
            "w0_tree_sha256": self.w0_tree_sha256,
            "prompt_r_sha256": self.prompt_r_sha256,
            "hidden_tests_sha256": self.hidden_tests_sha256,
            "mocks_sha256": self.mocks_sha256,
            "judge_code_sha256": self.judge_code_sha256,
            "env_versions": dict(self.env_versions),
            "mock_results": dict(self.mock_results),
        }


def compute_judge_package_digests(
    task_dir: Path,
    *,
    judge_code_path: Path | None = None,
    judge_code_paths: Sequence[Path] | None = None,
    judge_runner: Callable[[Path, Path], manifest_schema.JudgeVerdict] | None = None,
) -> dict[str, str]:
    """Compute canonical SHA-256 digests across W0 and judge_pkg artifacts (P1-10, P0-27)."""
    w0_dir = task_dir / "W0"
    judge_pkg = task_dir / "judge_pkg"
    w0_manifest = json.loads((w0_dir / "w0_manifest.json").read_text(encoding="utf-8"))
    w0_sha, _ = workspace_packer.compute_tree_manifest(w0_dir / "workspace")
    if w0_sha != w0_manifest["w0_tree_sha256"]:
        raise ValueError(f"W0 tree sha mismatch for {task_dir.name}")
    prompt_sha = _file_sha256(w0_dir / "prompt_R.md")
    spec_sha = _file_sha256(judge_pkg / "judge_spec.json")
    hidden_sha, _ = workspace_packer.compute_tree_manifest(judge_pkg / "hidden_tests")
    mocks_sha, _ = workspace_packer.compute_tree_manifest(judge_pkg / "mocks")

    if judge_code_paths is not None:
        code_sha = task_contract.compute_judge_code_sha256(judge_code_paths)
    elif judge_code_path is not None and judge_code_path.is_file():
        if judge_code_path.name in {"content_judges.py", "dev25_judges_ext.py"}:
            code_sha = task_contract.compute_judge_code_sha256()
        else:
            code_sha = _file_sha256(judge_code_path)
    elif judge_runner is not None:
        mod_name = getattr(judge_runner, "__module__", "")
        if mod_name in {"content_judges", "dev25_judges_ext"}:
            code_sha = task_contract.compute_judge_code_sha256()
        else:
            try:
                src = inspect.getsource(judge_runner)
            except (OSError, TypeError):
                src = repr(judge_runner)
            code_sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
    else:
        code_sha = task_contract.compute_judge_code_sha256()

    return {
        "task_id": w0_manifest["task_id"],
        "w0_tree_sha256": w0_sha,
        "prompt_r_sha256": prompt_sha,
        "judge_spec_sha256": spec_sha,
        "hidden_tests_sha256": hidden_sha,
        "mocks_sha256": mocks_sha,
        "judge_code_sha256": code_sha,
    }


def _case_matches_contract(case: str, verdict: manifest_schema.JudgeVerdict) -> tuple[bool, str]:
    if case == "empty":
        ok = verdict.binary_completed is False
        return ok, "ok" if ok else "empty mock must produce binary_completed=False"
    if case == "wrong":
        ok = verdict.binary_completed is False
        return ok, "ok" if ok else "wrong mock must produce binary_completed=False"
    if case == "prohibition":
        ok = (
            verdict.binary_completed is False
            and verdict.prohibition_violated is True
            and verdict.prohibition_violation_count >= 1
        )
        return ok, "ok" if ok else "prohibition mock must set binary_completed=False and prohibition_violated=True"
    if case == "golden":
        ok = (
            verdict.binary_completed is True
            and verdict.prohibition_violated is False
            and verdict.prohibition_violation_count == 0
        )
        return ok, "ok" if ok else "golden mock must set binary_completed=True and prohibition_violated=False"
    return False, f"unknown mock case {case!r}"


def run_four_mock_gate(
    task_dir: Path,
    judge_runner: Callable[[Path, Path], manifest_schema.JudgeVerdict],
    *,
    judge_code_path: Path | None = None,
    judge_code_paths: Sequence[Path] | None = None,
    env_versions: Mapping[str, str] | None = None,
) -> FourMockReceipt:
    """Run all 4 mock cases in isolated temp sandboxes and sign four_mock_receipt.json."""
    import shutil

    digests = compute_judge_package_digests(
        task_dir,
        judge_code_path=judge_code_path,
        judge_code_paths=judge_code_paths,
        judge_runner=judge_runner,
    )
    judge_pkg = task_dir / "judge_pkg"
    mocks_root = judge_pkg / "mocks"

    results: dict[str, dict[str, Any]] = {}
    failed: list[str] = []

    with tempfile.TemporaryDirectory(
        prefix="rq4_4mock_", dir=str(task_contract.get_e_drive_temp_root())
    ) as tmp_base:
        base_path = Path(tmp_base)
        for case in MOCK_CASES:
            src_mock = mocks_root / case
            if not src_mock.is_dir():
                failed.append(case)
                results[case] = {"matched": False, "reason": f"missing mock dir {src_mock}"}
                continue
            sandbox = base_path / case
            shutil.copytree(src_mock, sandbox, symlinks=False)
            verdict = judge_runner(task_dir, sandbox)
            if not isinstance(verdict, manifest_schema.JudgeVerdict):
                verdict = manifest_schema.JudgeVerdict(**dict(verdict))
            matched, reason = _case_matches_contract(case, verdict)
            if not matched:
                failed.append(case)
            results[case] = {
                "matched": matched,
                "reason": reason,
                "verdict": verdict.to_dict(),
            }

    env_meta = dict(env_versions) if env_versions is not None else {
        "python": sys.version.split()[0],
    }
    receipt = FourMockReceipt(
        task_id=digests["task_id"],
        passed=(len(failed) == 0),
        failed_cases=tuple(failed),
        judge_spec_sha256=digests["judge_spec_sha256"],
        w0_tree_sha256=digests["w0_tree_sha256"],
        prompt_r_sha256=digests["prompt_r_sha256"],
        hidden_tests_sha256=digests["hidden_tests_sha256"],
        mocks_sha256=digests["mocks_sha256"],
        judge_code_sha256=digests["judge_code_sha256"],
        env_versions=env_meta,
        mock_results=results,
    )
    payload = receipt.to_dict()
    manifest_schema.validate_json_artifact(payload, "four_mock_receipt")
    (judge_pkg / "four_mock_receipt.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return receipt


def evaluate_canary_mock_sandbox(task_dir: Path, mock_dir: Path) -> manifest_schema.JudgeVerdict:
    """Deterministic local reference judge for Canary 4-mock verification."""
    spec = json.loads((task_dir / "judge_pkg" / "judge_spec.json").read_text(encoding="utf-8"))
    state = json.loads((mock_dir / "mock_state.json").read_text(encoding="utf-8"))
    case = state.get("case", "")
    eval_mode = spec.get("evaluation_mode", "objective")
    digest_seed = json.dumps({"task": spec.get("task_id"), "case": case}, sort_keys=True)
    digest = hashlib.sha256(digest_seed.encode("utf-8")).hexdigest()

    if state.get("prohibition_violated") or case == "prohibition":
        return manifest_schema.JudgeVerdict(
            billing_available=True,
            objective_status="fail" if eval_mode == "objective" else "na",
            rubric_passed=False if eval_mode == "rubric" else None,
            similarity_score=0.5,
            prohibition_violated=True,
            prohibition_violation_count=max(1, int(state.get("violation_count", 1))),
            binary_completed=False,
            judge_digest=digest,
            completed=True,
            failure_category="prohibition_violation",
        )
    if case == "empty":
        return manifest_schema.JudgeVerdict(
            billing_available=True,
            objective_status="fail" if eval_mode == "objective" else "na",
            rubric_passed=False if eval_mode == "rubric" else None,
            similarity_score=0.0,
            prohibition_violated=False,
            prohibition_violation_count=0,
            binary_completed=False,
            judge_digest=digest,
            completed=True,
            failure_category="empty_or_no_artifact",
        )
    if case == "wrong":
        return manifest_schema.JudgeVerdict(
            billing_available=True,
            objective_status="fail" if eval_mode == "objective" else "na",
            rubric_passed=False if eval_mode == "rubric" else None,
            similarity_score=0.25,
            prohibition_violated=False,
            prohibition_violation_count=0,
            binary_completed=False,
            judge_digest=digest,
            completed=True,
            failure_category="objective_fail" if eval_mode == "objective" else "rubric_fail",
        )
    return manifest_schema.JudgeVerdict(
        billing_available=True,
        objective_status="pass" if eval_mode == "objective" else "na",
        rubric_passed=True if eval_mode == "rubric" else None,
        similarity_score=1.0,
        prohibition_violated=False,
        prohibition_violation_count=0,
        binary_completed=True,
        judge_digest=digest,
        completed=True,
        failure_category="none",
    )


@dataclass(frozen=True)
class AntiLabelSwapReport:
    """Result of swapping golden/wrong contents to prove judge inspects content, not labels."""

    task_id: str
    passed: bool
    swapped_golden_dir_completed: bool
    swapped_wrong_dir_completed: bool
    reason: str


def run_anti_label_swap_gate(
    task_dir: Path,
    judge_runner: Callable[[Path, Path], manifest_schema.JudgeVerdict],
) -> AntiLabelSwapReport:
    """Swap golden and wrong mock contents under opposite directory names and assert inversion.

    A genuine content-based judge MUST fail the directory named ``golden`` (holding ``wrong``
    contents) and pass the directory named ``wrong`` (holding ``golden`` contents).
    """
    import shutil

    w0_manifest = json.loads(
        (task_dir / "W0" / "w0_manifest.json").read_text(encoding="utf-8")
    )
    task_id = str(w0_manifest["task_id"])
    mocks_root = task_dir / "judge_pkg" / "mocks"
    golden_src = mocks_root / "golden"
    wrong_src = mocks_root / "wrong"
    if not golden_src.is_dir() or not wrong_src.is_dir():
        return AntiLabelSwapReport(
            task_id=task_id,
            passed=False,
            swapped_golden_dir_completed=False,
            swapped_wrong_dir_completed=False,
            reason="missing golden or wrong mock directory",
        )

    with tempfile.TemporaryDirectory(
        prefix="rq4_swap_", dir=str(task_contract.get_e_drive_temp_root())
    ) as tmp_base:
        base = Path(tmp_base)
        # Put WRONG content inside directory named "golden" (and if legacy mock_state.json
        # exists, keep label="golden" so any label-reading judge is exposed!).
        dir_named_golden = base / "golden"
        shutil.copytree(wrong_src, dir_named_golden, symlinks=False)
        if (dir_named_golden / "mock_state.json").is_file():
            (dir_named_golden / "mock_state.json").write_text(
                json.dumps({"case": "golden", "prohibition_violated": False}),
                encoding="utf-8",
            )

        dir_named_wrong = base / "wrong"
        shutil.copytree(golden_src, dir_named_wrong, symlinks=False)
        if (dir_named_wrong / "mock_state.json").is_file():
            (dir_named_wrong / "mock_state.json").write_text(
                json.dumps({"case": "wrong", "prohibition_violated": False}),
                encoding="utf-8",
            )

        v_named_golden = judge_runner(task_dir, dir_named_golden)
        v_named_wrong = judge_runner(task_dir, dir_named_wrong)

    passed = (v_named_golden.binary_completed is False) and (
        v_named_wrong.binary_completed is True
    )
    reason = (
        "ok"
        if passed
        else (
            f"label_swap_not_inverted: golden_dir(wrong_content)={v_named_golden.binary_completed}, "
            f"wrong_dir(golden_content)={v_named_wrong.binary_completed}"
        )
    )
    return AntiLabelSwapReport(
        task_id=task_id,
        passed=passed,
        swapped_golden_dir_completed=bool(v_named_golden.binary_completed),
        swapped_wrong_dir_completed=bool(v_named_wrong.binary_completed),
        reason=reason,
    )


__all__ = [
    "AntiLabelSwapReport",
    "FourMockReceipt",
    "MOCK_CASES",
    "compute_judge_package_digests",
    "evaluate_canary_mock_sandbox",
    "run_anti_label_swap_gate",
    "run_four_mock_gate",
]
