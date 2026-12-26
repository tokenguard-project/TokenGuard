"""Read-only subcheck progress-rate sidecar tests (A8 / ISSUE-11)."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = ROOT / "tools" / "rq4-recompute" / "progress_rate_sidecar.py"

FROZEN_FILE_PREFIXES: dict[str, str] = {
    "src/engine/detection/redundancy/e_scope.py": "2013517b52c36d99",
    "src/engine/detection/redundancy/fixes_1126d.py": "a388eb64b7ea97a4",
    "src/engine/detection/redundancy/judge.py": "d4798619243bd881",
    "src/engine/detection/redundancy/intent.py": "eb642e6799a44a22",
    "src/engine/detection/redundancy/structural_facts.py": "08a62d2f057384e9",
    "src/engine/evaluation/detector.py": "f56e8d025e47af4b",
    "tools/rq4-factory/content_judges.py": "d1ba15e950bf8a17",
}


def _load():
    spec = importlib.util.spec_from_file_location(
        "rq4_progress_rate_sidecar", MODULE_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rq4_progress_rate_sidecar"] = mod
    spec.loader.exec_module(mod)
    return mod


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _snapshot_tree(root: Path) -> dict[str, bytes | None]:
    snap: dict[str, bytes | None] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        snap[rel] = path.read_bytes() if path.is_file() else None
    return snap


def _four_checks(mod):
    return [
        mod.RegisteredSubcheck(check_id=f"check_{idx}") for idx in range(1, 5)
    ]


def test_early_exit_preserves_fixed_denominator():
    mod = _load()
    checks = _four_checks(mod)
    verdict = {
        "binary_completed": False,
        "completed": True,
        "failure_category": "objective_fail",
        "prohibition_violated": False,
        "prohibition_violation_count": 0,
    }

    report = mod.evaluate_progress_rate_sidecar(
        task_id="T-EARLY",
        run_id="run-1",
        registered_checks=checks,
        observed_results={"check_1": "pass"},
        frozen_verdict=verdict,
        early_exit=True,
    )

    assert report.support_status == "supported"
    assert report.applicable_count == 4
    assert report.passed_count == 1
    assert report.failed_count == 0
    assert report.unexecuted_count == 3
    assert report.undetermined_count == 0
    assert report.not_applicable_count == 0
    assert report.subcheck_progress_rate == pytest.approx(0.25)
    assert report.subcheck_progress_rate != pytest.approx(1.0)
    assert report.early_exit_detected is True
    assert report.required_failed_ids == ("check_2", "check_3", "check_4")
    assert report.overall_eligible is False
    assert report.frozen_binary_completed is False
    assert report.consistent_with_frozen_verdict is True
    assert [o.status for o in report.outcomes] == [
        "pass",
        "unexecuted",
        "unexecuted",
        "unexecuted",
    ]
    assert all(o.reason == "early_exit" for o in report.outcomes[1:])

    # Missing observations alone must also never shrink the denominator or yield 1.0.
    omitted = mod.evaluate_progress_rate_sidecar(
        task_id="T-EARLY",
        run_id="run-2",
        registered_checks=checks,
        observed_results={"check_1": "pass"},
        frozen_verdict=verdict,
    )
    assert omitted.applicable_count == 4
    assert omitted.unexecuted_count == 3
    assert omitted.subcheck_progress_rate == pytest.approx(0.25)
    assert omitted.overall_eligible is False


def test_prohibition_violation_is_non_compensable():
    mod = _load()
    checks = _four_checks(mod)
    verdict = {
        "binary_completed": False,
        "completed": True,
        "failure_category": "prohibition_violation",
        "prohibition_violated": True,
        "prohibition_violation_count": 2,
    }

    report = mod.evaluate_progress_rate_sidecar(
        task_id="T-PROHIBIT",
        run_id="run-1",
        registered_checks=checks,
        observed_results={f"check_{idx}": "pass" for idx in range(1, 5)},
        frozen_verdict=verdict,
    )

    assert report.subcheck_progress_rate == pytest.approx(1.0)
    assert report.passed_count == 4
    assert report.applicable_count == 4
    assert report.prohibition_violated is True
    assert report.prohibition_violation_count == 2
    assert report.overall_eligible is False
    assert report.frozen_binary_completed is False
    assert report.consistent_with_frozen_verdict is True


def test_timeout_marks_unexecuted_and_stays_in_denominator():
    mod = _load()
    checks = _four_checks(mod)
    verdict = {
        "binary_completed": False,
        "completed": True,
        "failure_category": "timeout_or_budget",
        "prohibition_violated": False,
        "prohibition_violation_count": 0,
    }

    report = mod.evaluate_progress_rate_sidecar(
        task_id="T-TIMEOUT",
        run_id="run-1",
        registered_checks=checks,
        observed_results={"check_1": "pass", "check_2": "pass"},
        frozen_verdict=verdict,
        timed_out=True,
        infra_error=False,
    )

    assert report.support_status == "supported"
    assert report.applicable_count == 4
    assert report.passed_count == 2
    assert report.unexecuted_count == 2
    assert report.subcheck_progress_rate == pytest.approx(0.50)
    assert report.timed_out is True
    assert report.infra_error is False
    assert report.overall_eligible is False
    assert report.consistent_with_frozen_verdict is True
    assert [o.reason for o in report.outcomes[2:]] == ["timed_out", "timed_out"]


def test_timeout_defaults_from_run_metadata(tmp_path: Path):
    mod = _load()
    run_dir = tmp_path / "run_timeout"
    _write(
        run_dir / "telemetry" / "run_metadata.json",
        json.dumps({"timed_out": True}),
    )
    checks = _four_checks(mod)

    report = mod.evaluate_progress_rate_sidecar(
        task_id="T-TIMEOUT-META",
        run_id="run-1",
        run_dir=run_dir,
        registered_checks=checks,
    )

    assert report.timed_out is True
    assert report.infra_error is False
    assert report.applicable_count == 4
    assert report.unexecuted_count == 4
    assert report.subcheck_progress_rate == pytest.approx(0.0)
    assert report.overall_eligible is False


def test_infra_error_yields_undetermined_and_no_rate():
    mod = _load()
    checks = [
        mod.RegisteredSubcheck(check_id="c1"),
        mod.RegisteredSubcheck(check_id="c2"),
        mod.RegisteredSubcheck(check_id="c3"),
        mod.RegisteredSubcheck(check_id="c4", applicable=False),
    ]
    verdict = {
        "binary_completed": False,
        "completed": False,
        "failure_category": "infra_failure",
        "prohibition_violated": True,
        "prohibition_violation_count": 1,
    }

    report = mod.evaluate_progress_rate_sidecar(
        task_id="T-INFRA",
        run_id="run-1",
        registered_checks=checks,
        frozen_verdict=verdict,
        infra_error=True,
    )

    assert report.support_status == "infra_error"
    assert report.infra_error is True
    assert report.applicable_count == 3
    assert report.undetermined_count == 3
    assert report.not_applicable_count == 1
    assert report.passed_count == 0
    assert report.subcheck_progress_rate is None
    assert report.overall_eligible is None
    assert report.consistent_with_frozen_verdict is None
    assert report.prohibition_violated is True
    assert report.prohibition_violation_count == 1
    assert all(
        o.status == "undetermined" and o.reason == "infra_error"
        for o in report.outcomes[:3]
    )
    assert report.outcomes[3].status == "not_applicable"

    # failure_category == "judge_unavailable" implies infra_error when not explicit.
    unavailable = mod.evaluate_progress_rate_sidecar(
        task_id="T-INFRA",
        run_id="run-2",
        registered_checks=_four_checks(mod),
        frozen_verdict={
            "binary_completed": None,
            "completed": True,
            "failure_category": "judge_unavailable",
            "prohibition_violated": False,
            "prohibition_violation_count": 0,
        },
    )
    assert unavailable.support_status == "infra_error"
    assert unavailable.infra_error is True
    assert unavailable.subcheck_progress_rate is None
    assert unavailable.applicable_count == 4
    assert unavailable.undetermined_count == 4
    assert unavailable.overall_eligible is None
    assert unavailable.consistent_with_frozen_verdict is None

    # completed=False also implies infra_error when not explicit.
    incomplete = mod.evaluate_progress_rate_sidecar(
        task_id="T-INFRA",
        run_id="run-3",
        registered_checks=_four_checks(mod),
        frozen_verdict={
            "binary_completed": None,
            "completed": False,
            "failure_category": "infra_failure",
            "prohibition_violated": False,
            "prohibition_violation_count": 0,
        },
    )
    assert incomplete.support_status == "infra_error"
    assert incomplete.subcheck_progress_rate is None
    assert incomplete.overall_eligible is None


def test_no_subchecks_or_unsupported_never_fabricates_rate():
    mod = _load()
    verdict = {
        "binary_completed": False,
        "completed": True,
        "failure_category": "objective_fail",
        "prohibition_violated": False,
        "prohibition_violation_count": 0,
    }

    empty = mod.evaluate_progress_rate_sidecar(
        task_id="T-UNSUPPORTED",
        run_id="run-1",
        registered_checks=(),
        frozen_verdict=verdict,
    )
    assert empty.support_status == "not_supported"
    assert empty.applicable_count == 0
    assert empty.subcheck_progress_rate is None
    assert empty.overall_eligible is None
    assert empty.consistent_with_frozen_verdict is None

    inapplicable = mod.evaluate_progress_rate_sidecar(
        task_id="T-UNSUPPORTED",
        run_id="run-2",
        registered_checks=[
            mod.RegisteredSubcheck(check_id="a", applicable=False),
            mod.RegisteredSubcheck(check_id="b", applicable=False, required=False),
        ],
        frozen_verdict=verdict,
    )
    assert inapplicable.support_status == "not_supported"
    assert inapplicable.applicable_count == 0
    assert inapplicable.not_applicable_count == 2
    assert inapplicable.subcheck_progress_rate is None
    assert inapplicable.overall_eligible is None

    prohibited = mod.evaluate_progress_rate_sidecar(
        task_id="T-UNSUPPORTED",
        run_id="run-3",
        registered_checks=[],
        frozen_verdict={
            **verdict,
            "prohibition_violated": True,
            "prohibition_violation_count": 1,
        },
    )
    assert prohibited.support_status == "not_supported"
    assert prohibited.subcheck_progress_rate is None
    assert prohibited.overall_eligible is False


def test_required_check_failure_blocks_eligibility():
    mod = _load()
    checks = [
        mod.RegisteredSubcheck(check_id="opt_1", required=False),
        mod.RegisteredSubcheck(check_id="opt_2", required=False),
        mod.RegisteredSubcheck(check_id="opt_3", required=False),
        mod.RegisteredSubcheck(check_id="req_check", required=True),
    ]
    verdict = {
        "binary_completed": False,
        "completed": True,
        "failure_category": "objective_fail",
        "prohibition_violated": False,
        "prohibition_violation_count": 0,
    }

    report = mod.evaluate_progress_rate_sidecar(
        task_id="T-REQ",
        run_id="run-1",
        registered_checks=checks,
        observed_results={
            "opt_1": "pass",
            "opt_2": "pass",
            "opt_3": "pass",
            "req_check": {"status": "fail", "reason": "assertion_missing"},
        },
        frozen_verdict=verdict,
    )

    assert report.support_status == "supported"
    assert report.applicable_count == 4
    assert report.passed_count == 3
    assert report.failed_count == 1
    assert report.subcheck_progress_rate == pytest.approx(0.75)
    assert report.required_failed_ids == ("req_check",)
    assert report.overall_eligible is False
    assert report.consistent_with_frozen_verdict is True
    assert report.outcomes[-1].reason == "assertion_missing"


def test_filesystem_evaluators_read_only_and_frozen_consistency(tmp_path: Path):
    mod = _load()

    # Passing run with a frozen verdict of binary_completed=True.
    run_ok = tmp_path / "run_ok"
    _write(run_ok / "W1" / "workspace" / "solution.py", "def solve():\n    return 42\n")
    _write(run_ok / "W1" / "workspace" / "config.json", '{"ok": true}\n')
    _write(run_ok / "W1" / "workspace" / "notes.md", "status: DONE\n")
    _write(run_ok / "W1" / "workspace" / "artifact.txt", "artifact\n")
    _write(run_ok / "W1" / "final_response.md", "Implemented the solution.\n")
    _write(
        run_ok / "J" / "verdict.json",
        json.dumps(
            {
                "binary_completed": True,
                "completed": True,
                "failure_category": "none",
                "prohibition_violated": False,
                "prohibition_violation_count": 0,
            }
        ),
    )
    _write(run_ok / "telemetry" / "run_metadata.json", json.dumps({"timed_out": False}))
    ok_checks = [
        mod.RegisteredSubcheck(
            check_id="py_ast", kind="python_ast_valid", path="solution.py"
        ),
        mod.RegisteredSubcheck(
            check_id="json_ok", kind="json_valid", path="workspace/config.json"
        ),
        mod.RegisteredSubcheck(
            check_id="regex_ok",
            kind="regex_in_file",
            path="notes.md",
            pattern=r"status:\s*DONE",
        ),
        mod.RegisteredSubcheck(
            check_id="exists", kind="file_exists", path="workspace/artifact.txt"
        ),
        mod.RegisteredSubcheck(
            check_id="nonempty", kind="non_empty_file", path="solution.py"
        ),
        mod.RegisteredSubcheck(check_id="final", kind="final_response_non_empty"),
    ]
    before_ok = _snapshot_tree(run_ok)

    ok_report = mod.evaluate_progress_rate_sidecar(
        task_id="T-CORE18-OK",
        run_id="run-ok",
        run_dir=run_ok,
        registered_checks=ok_checks,
    )

    assert ok_report.support_status == "supported"
    assert ok_report.applicable_count == 6
    assert ok_report.passed_count == 6
    assert ok_report.failed_count == 0
    assert ok_report.subcheck_progress_rate == pytest.approx(1.0)
    assert ok_report.overall_eligible is True
    assert ok_report.frozen_binary_completed is True
    assert ok_report.consistent_with_frozen_verdict is True
    assert ok_report.prohibition_violated is False
    assert _snapshot_tree(run_ok) == before_ok

    # Failing run with a frozen verdict of binary_completed=False.
    run_bad = tmp_path / "run_bad"
    _write(run_bad / "W1" / "workspace" / "broken.py", "def broken(:\n")
    _write(run_bad / "W1" / "workspace" / "bad.json", "{not json")
    _write(run_bad / "W1" / "workspace" / "notes.md", "status: PENDING\n")
    _write(run_bad / "W1" / "workspace" / "empty.txt", "")
    _write(run_bad / "W1" / "final_response.md", "   \n")
    _write(
        run_bad / "J" / "verdict.json",
        json.dumps(
            {
                "binary_completed": False,
                "completed": True,
                "failure_category": "objective_fail",
                "prohibition_violated": False,
                "prohibition_violation_count": 0,
            }
        ),
    )
    bad_checks = [
        mod.RegisteredSubcheck(
            check_id="py_ast", kind="python_ast_valid", path="broken.py"
        ),
        mod.RegisteredSubcheck(
            check_id="json_ok", kind="json_valid", path="bad.json"
        ),
        mod.RegisteredSubcheck(
            check_id="regex_ok",
            kind="regex_in_file",
            path="notes.md",
            pattern=r"status:\s*DONE",
        ),
        mod.RegisteredSubcheck(
            check_id="exists", kind="file_exists", path="workspace/missing.txt"
        ),
        mod.RegisteredSubcheck(
            check_id="nonempty", kind="non_empty_file", path="empty.txt"
        ),
        mod.RegisteredSubcheck(check_id="final", kind="final_response_non_empty"),
    ]
    before_bad = _snapshot_tree(run_bad)

    bad_report = mod.evaluate_progress_rate_sidecar(
        task_id="T-CORE18-BAD",
        run_id="run-bad",
        run_dir=run_bad,
        registered_checks=bad_checks,
    )

    assert bad_report.support_status == "supported"
    assert bad_report.applicable_count == 6
    assert bad_report.passed_count == 0
    assert bad_report.failed_count == 6
    assert bad_report.subcheck_progress_rate == pytest.approx(0.0)
    assert bad_report.overall_eligible is False
    assert bad_report.frozen_binary_completed is False
    assert bad_report.consistent_with_frozen_verdict is True
    assert _snapshot_tree(run_bad) == before_bad


def test_validation_and_mapping_inputs(tmp_path: Path):
    mod = _load()

    with pytest.raises(ValueError, match="duplicate_subcheck_id"):
        mod.evaluate_progress_rate_sidecar(
            task_id="T-DUP",
            registered_checks=[
                mod.RegisteredSubcheck(check_id="dup"),
                mod.RegisteredSubcheck(check_id="dup"),
            ],
        )

    with pytest.raises(ValueError):
        mod.RegisteredSubcheck(check_id="bad", kind="file_exists", path="../escape.txt")
    with pytest.raises(ValueError):
        mod.RegisteredSubcheck(check_id="bad", kind="file_exists", path="/abs.txt")
    with pytest.raises(ValueError):
        mod.RegisteredSubcheck(
            check_id="bad", kind="file_exists", path="C:/abs.txt"
        )

    with pytest.raises(ValueError):
        mod.evaluate_progress_rate_sidecar(
            task_id="T-BAD-STATUS",
            registered_checks=[mod.RegisteredSubcheck(check_id="c1")],
            observed_results={"c1": "maybe"},
        )

    # Mapping form of registered checks is accepted.
    report = mod.evaluate_progress_rate_sidecar(
        task_id="T-MAP",
        registered_checks=[
            {"check_id": "m1", "required": True, "kind": "observed"},
            {
                "check_id": "m2",
                "required": False,
                "kind": "file_exists",
                "path": "exists.txt",
            },
        ],
        run_dir=tmp_path / "run",
        observed_results={"m1": "pass"},
    )
    assert report.applicable_count == 2
    assert report.passed_count == 1
    # Evaluator runs read-only against the missing W1 file -> fail, never dropped.
    assert report.failed_count == 1
    assert report.unexecuted_count == 0
    assert report.outcomes[1].reason == "file_missing"
    assert report.subcheck_progress_rate == pytest.approx(0.5)

    serialized = json.dumps(report.to_dict())
    payload: dict[str, Any] = json.loads(serialized)
    assert payload["applicable_count"] == 2
    assert payload["outcomes"][0]["check_id"] == "m1"


def test_aggregate_progress_rates():
    mod = _load()
    checks = _four_checks(mod)

    early = mod.evaluate_progress_rate_sidecar(
        task_id="T1",
        registered_checks=checks,
        observed_results={"check_1": "pass"},
        early_exit=True,
        frozen_verdict={"binary_completed": False},
    )
    all_pass_mismatch = mod.evaluate_progress_rate_sidecar(
        task_id="T2",
        registered_checks=checks,
        observed_results={f"check_{idx}": "pass" for idx in range(1, 5)},
        frozen_verdict={"binary_completed": False},
    )
    prohibited = mod.evaluate_progress_rate_sidecar(
        task_id="T3",
        registered_checks=checks,
        observed_results={f"check_{idx}": "pass" for idx in range(1, 5)},
        frozen_verdict={
            "binary_completed": False,
            "prohibition_violated": True,
            "prohibition_violation_count": 1,
        },
    )
    infra = mod.evaluate_progress_rate_sidecar(
        task_id="T4",
        registered_checks=checks,
        infra_error=True,
    )
    unsupported = mod.evaluate_progress_rate_sidecar(
        task_id="T5",
        registered_checks=[],
    )

    summary = mod.aggregate_progress_rates(
        [early, all_pass_mismatch, prohibited, infra, unsupported]
    )

    assert summary["total_runs"] == 5
    assert summary["supported_runs"] == 3
    assert summary["not_supported_runs"] == 1
    assert summary["infra_error_runs"] == 1
    assert summary["prohibition_violated_runs"] == 1
    assert summary["mean_subcheck_progress_rate"] == pytest.approx(
        (0.25 + 1.0 + 1.0) / 3
    )
    assert summary["frozen_verdict_agreement_rate"] == pytest.approx(2 / 3)

    empty = mod.aggregate_progress_rates([])
    assert empty["total_runs"] == 0
    assert empty["mean_subcheck_progress_rate"] is None
    assert empty["frozen_verdict_agreement_rate"] is None


def test_p0_11_runtime_not_applicable_cannot_shrink_frozen_denominator():
    mod = _load()
    checks = [
        mod.RegisteredSubcheck(check_id="c1", required=True, applicable=True),
        mod.RegisteredSubcheck(check_id="c2", required=True, applicable=True),
    ]

    with pytest.raises(
        ValueError, match="cannot_override_applicable_check_to_not_applicable:c2"
    ):
        mod.evaluate_progress_rate_sidecar(
            task_id="T-R8-P0-11",
            run_id="run-1",
            registered_checks=checks,
            observed_results={"c1": "pass", "c2": "not_applicable"},
        )


def test_p1_04_meta_infra_invalid_marks_infra_error(tmp_path: Path):
    mod = _load()
    run_dir = tmp_path / "run_infra_invalid"
    _write(
        run_dir / "telemetry" / "run_metadata.json",
        json.dumps({"infra_invalid": True}),
    )

    report = mod.evaluate_progress_rate_sidecar(
        task_id="T-R8-P1-04",
        run_id="run-1",
        run_dir=run_dir,
        registered_checks=_four_checks(mod),
    )

    assert report.support_status == "infra_error"
    assert report.subcheck_progress_rate is None
    assert report.overall_eligible is None


def test_zero_touch_frozen_files():
    source = MODULE_PATH.read_text(encoding="utf-8")
    for token in (
        "content_judges",
        "sys.modules",
        "setattr(",
        "monkeypatch",
        "e_scope",
        "fixes_1126d",
        "structural_facts",
        "detector",
    ):
        assert token not in source

    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported.add(node.module)
    forbidden_parts = {
        "content_judges",
        "detector",
        "e_scope",
        "fixes_1126d",
        "judge",
        "intent",
        "structural_facts",
    }
    for module_name in imported:
        assert not (forbidden_parts & set(module_name.split("."))), module_name

    for rel_path, prefix in FROZEN_FILE_PREFIXES.items():
        frozen_path = ROOT / rel_path
        assert frozen_path.is_file(), rel_path
        digest = hashlib.sha256(frozen_path.read_bytes()).hexdigest()
        assert digest.startswith(prefix), f"{rel_path}: {digest}"
