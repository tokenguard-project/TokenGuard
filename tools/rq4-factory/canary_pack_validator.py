"""Canary 5-task and Stage 2 Dev 25 bundle integrity, isolation, and 4-mock validator (P0-22, P0-27, P0-28)."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import content_judges
import dev25_specs
import judge_contract
import manifest_schema
import storage_layout
import task_contract

VALID_ARTIFACT_MODALITIES = manifest_schema.ARTIFACT_MODALITIES
_TASK_DIR_PREFIX_RE = re.compile(r"^T(\d{4})(?:_|$)")


@dataclass(frozen=True)
class CanaryBundleReport:
    """Validation summary across sealed Canary or Dev 25 tasks."""

    passed: bool
    checked_task_ids: tuple[str, ...]
    errors: tuple[str, ...]
    coverage: dict[str, Any]


def _resolve_task_dir(tasks_root: Path, idx: int, task_dir_map: dict[str, str]) -> Path | None:
    if str(idx) in task_dir_map:
        candidate = tasks_root / task_dir_map[str(idx)]
        if candidate.is_dir():
            return candidate
    prefix = f"T{idx:04d}"
    matches = sorted(p for p in tasks_root.glob(f"{prefix}*") if p.is_dir())
    if len(matches) == 1:
        return matches[0]
    if matches:
        return matches[0]
    return None


def _check_three_pool_cc_isolation(
    split_lock: dict[str, Any],
    cc_path: Path | None,
) -> list[str]:
    """Verify pairwise zero intersection across Dev, Eval, and RQ5 (including connected components)."""
    errors: list[str] = []
    pilot_dev = set(split_lock.get("pilot_dev_ids", []))
    eval_ids = set(split_lock.get("eval_ids", []))
    rq5_ids = set(split_lock.get("rq5_holdout_ids", [])) | set(split_lock.get("rq5_backup_ids", []))

    for name_a, set_a, name_b, set_b in (
        ("pilot_dev", pilot_dev, "eval", eval_ids),
        ("pilot_dev", pilot_dev, "rq5", rq5_ids),
        ("eval", eval_ids, "rq5", rq5_ids),
    ):
        overlap = sorted(set_a & set_b)
        if overlap:
            errors.append(f"pool ID overlap between {name_a} and {name_b}: {overlap[:10]}")

    if cc_path is not None and cc_path.is_file():
        cc_data = json.loads(cc_path.read_text(encoding="utf-8"))
        components = cc_data.get("components", {})
        id_to_cc: dict[int, str] = {}
        for cc_name, members in components.items():
            for mid in members:
                id_to_cc[int(mid)] = str(cc_name)

        dev_ccs = {id_to_cc[i] for i in pilot_dev if i in id_to_cc}
        eval_ccs = {id_to_cc[i] for i in eval_ids if i in id_to_cc}
        rq5_ccs = {id_to_cc[i] for i in rq5_ids if i in id_to_cc}

        for name_a, ccs_a, name_b, ccs_b in (
            ("pilot_dev", dev_ccs, "eval", eval_ccs),
            ("pilot_dev", dev_ccs, "rq5", rq5_ccs),
            ("eval", eval_ccs, "rq5", rq5_ccs),
        ):
            cc_overlap = sorted(ccs_a & ccs_b)
            if cc_overlap:
                errors.append(
                    f"three-pool connected-component overlap between {name_a} and {name_b}: {cc_overlap[:10]}"
                )
    return errors


def validate_canary_bundle(
    experiment_root: Path,
    canary_ids: Sequence[int],
    *,
    split_lock_path: Path | None = None,
    verify_digests: bool = True,
    verify_real_content: bool = False,
) -> CanaryBundleReport:
    """Validate 5-task Canary sealing, 4-mock receipts, split isolation, and coverage."""
    errors: list[str] = []
    if len(set(canary_ids)) < 5:
        errors.append(f"canary_ids must contain at least 5 distinct tasks, got {list(canary_ids)}")

    lock_path = split_lock_path or (experiment_root / "registry" / "split_lock.json")
    task_dir_map: dict[str, str] = {}
    if not lock_path.is_file():
        errors.append(f"missing split_lock.json at {lock_path}")
    else:
        split_lock = json.loads(lock_path.read_text(encoding="utf-8"))
        try:
            manifest_schema.validate_json_artifact(split_lock, "split_lock")
        except manifest_schema.ManifestValidationError as exc:
            errors.append(f"invalid split_lock.json: {exc}")
        pilot_dev = set(split_lock.get("pilot_dev_ids", []))
        eval_ids = set(split_lock.get("eval_ids", []))
        rq5_ids = set(split_lock.get("rq5_holdout_ids", [])) | set(split_lock.get("rq5_backup_ids", []))
        task_dir_map = {str(k): str(v) for k, v in split_lock.get("canary_task_dirs", {}).items()}

        for cid in canary_ids:
            if cid not in pilot_dev:
                errors.append(f"canary id #{cid} not in frozen pilot_dev_ids")
            if cid in eval_ids:
                errors.append(f"canary id #{cid} leaks into eval_ids")
            if cid in rq5_ids:
                errors.append(f"canary id #{cid} collides with rq5 holdout/backup")

    tasks_root = experiment_root / "tasks"
    checked_task_ids: list[str] = []
    repo_code_count = 0
    readonly_prohibition_count = 0
    rubric_only_count = 0

    for cid in canary_ids:
        tdir = _resolve_task_dir(tasks_root, cid, task_dir_map)
        if tdir is None:
            errors.append(f"missing task directory for canary #{cid} under {tasks_root}")
            continue

        w0_manifest_path = tdir / "W0" / "w0_manifest.json"
        receipt_path = tdir / "judge_pkg" / "four_mock_receipt.json"
        judge_spec_path = tdir / "judge_pkg" / "judge_spec.json"
        if not w0_manifest_path.is_file() or not receipt_path.is_file() or not judge_spec_path.is_file():
            errors.append(f"incomplete W0/judge_pkg artifacts in {tdir}")
            continue

        w0_data = json.loads(w0_manifest_path.read_text(encoding="utf-8"))
        receipt_data = json.loads(receipt_path.read_text(encoding="utf-8"))
        judge_spec = json.loads(judge_spec_path.read_text(encoding="utf-8"))

        try:
            manifest_schema.validate_json_artifact(w0_data, "w0")
            manifest_schema.validate_json_artifact(receipt_data, "four_mock_receipt")
        except manifest_schema.ManifestValidationError as exc:
            errors.append(f"schema error in {tdir.name}: {exc}")
            continue

        checked_task_ids.append(w0_data["task_id"])
        if receipt_data.get("passed") is not True:
            errors.append(f"four_mock_receipt passed != true for {tdir.name}")

        if verify_digests:
            try:
                current = judge_contract.compute_judge_package_digests(tdir)
                keys = [
                    "w0_tree_sha256",
                    "prompt_r_sha256",
                    "judge_spec_sha256",
                    "hidden_tests_sha256",
                    "mocks_sha256",
                ]
                if verify_real_content:
                    keys.append("judge_code_sha256")
                for key in keys:
                    if receipt_data.get(key) != current[key]:
                        errors.append(
                            f"digest mismatch {key} in {tdir.name}: "
                            f"receipt={receipt_data.get(key)} != current={current[key]}"
                        )
            except (OSError, ValueError, KeyError) as exc:
                errors.append(f"digest check failed for {tdir.name}: {exc}")

        if verify_real_content:
            ws_files = sorted(
                p.relative_to(tdir / "W0" / "workspace").as_posix()
                for p in (tdir / "W0" / "workspace").rglob("*")
                if p.is_file()
            )
            if not ws_files or ws_files == ["TASK_ORIGIN.json"]:
                errors.append(f"placeholder W0 workspace detected in {tdir.name}")
            modality = judge_spec.get("artifact_modality")
            if modality not in VALID_ARTIFACT_MODALITIES:
                errors.append(
                    f"missing or invalid frozen artifact_modality in {tdir.name}: {modality!r}"
                )
            if not isinstance(judge_spec.get("r_norm_sha256"), str) or len(
                judge_spec["r_norm_sha256"]
            ) != 64:
                errors.append(f"missing 64-hex r_norm_sha256 in {tdir.name}")
            for case in judge_contract.MOCK_CASES:
                if (tdir / "judge_pkg" / "mocks" / case / "mock_state.json").exists():
                    errors.append(
                        f"forbidden label file mock_state.json found in {tdir.name}/mocks/{case}"
                    )
            swap = judge_contract.run_anti_label_swap_gate(
                tdir, content_judges.evaluate_task_artifact
            )
            if not swap.passed:
                errors.append(f"anti-label-swap gate failed in {tdir.name}: {swap.reason}")

        if w0_data.get("source_repo") and w0_data.get("initial_r_task_big") == "代码类":
            repo_code_count += 1
        if "read_only" in w0_data.get("prohibitions", []):
            readonly_prohibition_count += 1
        if judge_spec.get("evaluation_mode") == "rubric" or w0_data.get("initial_r_task_sub") in {
            "咨询与指导",
            "文档撰写与编辑",
        }:
            rubric_only_count += 1

    if repo_code_count < 2:
        errors.append(f"need >= 2 real-repo code tasks in Canary, got {repo_code_count}")
    if readonly_prohibition_count < 1:
        errors.append("need >= 1 explicit read_only prohibition task in Canary")
    if rubric_only_count < 1:
        errors.append("need >= 1 rubric non-test task in Canary")

    coverage = {
        "distinct_tasks": len(set(checked_task_ids)),
        "repo_code_tasks": repo_code_count,
        "readonly_prohibition_tasks": readonly_prohibition_count,
        "rubric_tasks": rubric_only_count,
    }
    return CanaryBundleReport(
        passed=(len(errors) == 0),
        checked_task_ids=tuple(checked_task_ids),
        errors=tuple(errors),
        coverage=coverage,
    )


def validate_dev25_bundle(
    experiment_root: Path,
    *,
    split_lock_path: Path | None = None,
    connected_components_path: Path | None = None,
    verify_real_content: bool = True,
) -> CanaryBundleReport:
    """Strict Stage 2 Dev 25 acceptance gate (P0-22, P0-27, P0-28):

    1. Packaged directories under ``tasks/`` MUST equal ``pilot_dev_task_ids`` (exact 25 IDs,
       1-to-1 unique directory mapping, zero CC254 sibling leaks like #254/#255/#256/#258).
    2. Three-pool (Dev, Eval, RQ5+backup) connected-component zero intersection.
    3. Frozen task contract validation (``timeout_sec in {360, 480}``, ``artifact_modality``,
       ``similarity_artifact_paths``, ``r_norm_sha256``, joint ``judge_code_sha256``).
    4. Live execution of ALL 25 x 4 = 100 zero-label real-content mocks + 25 golden<->wrong
       anti-label-swap tests.
    """
    errors: list[str] = []
    reg_dir = experiment_root / "registry"
    lock_path = split_lock_path or (reg_dir / "split_lock.json")
    cc_path = connected_components_path or (reg_dir / "connected_components_498.json")

    expected_ids: list[int] = list(dev25_specs.DEV25_TASK_IDS)
    if not lock_path.is_file():
        errors.append(f"missing split_lock.json at {lock_path}")
    else:
        split_lock = json.loads(lock_path.read_text(encoding="utf-8"))
        try:
            manifest_schema.validate_json_artifact(split_lock, "split_lock")
        except manifest_schema.ManifestValidationError as exc:
            errors.append(f"invalid split_lock.json: {exc}")

        raw_dev_ids = split_lock.get("pilot_dev_task_ids")
        if not isinstance(raw_dev_ids, list) or len(raw_dev_ids) != 25:
            errors.append(
                f"split_lock.pilot_dev_task_ids must contain exactly 25 IDs, got {raw_dev_ids!r}"
            )
        else:
            expected_ids = sorted(int(x) for x in raw_dev_ids)
            if set(expected_ids) != set(dev25_specs.DEV25_TASK_IDS):
                errors.append(
                    f"split_lock.pilot_dev_task_ids mismatch with DEV25_TASK_IDS: "
                    f"lock={expected_ids} vs specs={list(dev25_specs.DEV25_TASK_IDS)}"
                )
        errors.extend(_check_three_pool_cc_isolation(split_lock, cc_path))

    tasks_root = experiment_root / "tasks"
    if not tasks_root.is_dir():
        errors.append(f"missing tasks directory at {tasks_root}")
        return CanaryBundleReport(passed=False, checked_task_ids=(), errors=tuple(errors), coverage={})

    # Enforce EXACT 1-to-1 set equality between tasks/ directories and expected 25 IDs (P0-22)
    dirs_by_idx: dict[int, list[Path]] = {}
    unexpected_dirs: list[str] = []
    for entry in sorted(p for p in tasks_root.iterdir() if p.is_dir()):
        m = _TASK_DIR_PREFIX_RE.match(entry.name)
        if not m:
            unexpected_dirs.append(entry.name)
            continue
        idx = int(m.group(1))
        dirs_by_idx.setdefault(idx, []).append(entry)

    if unexpected_dirs:
        errors.append(f"unexpected non-task directories under tasks/: {unexpected_dirs}")

    found_id_set = set(dirs_by_idx.keys())
    expected_id_set = set(expected_ids)
    missing_ids = sorted(expected_id_set - found_id_set)
    extra_ids = sorted(found_id_set - expected_id_set)
    if missing_ids:
        errors.append(f"missing Dev 25 task IDs under tasks/: {missing_ids}")
    if extra_ids:
        errors.append(f"unexpected extra task IDs under tasks/ (must exact-match pilot_dev_task_ids): {extra_ids}")
    for idx, paths in sorted(dirs_by_idx.items()):
        if len(paths) > 1:
            errors.append(f"duplicate directories for task #{idx}: {[p.name for p in paths]}")

    current_judge_code_sha = task_contract.compute_judge_code_sha256()
    checked_task_ids: list[str] = []
    mocks_passed_total = 0
    swaps_passed_total = 0
    objective_count = 0
    rubric_count = 0
    modality_counts: dict[str, int] = {}
    timeout_counts: dict[str, int] = {}

    for idx in expected_ids:
        matches = dirs_by_idx.get(idx, [])
        if len(matches) != 1:
            continue
        tdir = matches[0]
        try:
            contract = task_contract.load_frozen_task_contract(
                tdir, verify_tree_sha=True, verify_judge_code_sha=True
            )
        except (OSError, ValueError, manifest_schema.ManifestValidationError) as exc:
            errors.append(f"frozen contract error in {tdir.name}: {exc}")
            continue

        checked_task_ids.append(contract.task_id)
        if contract.evaluation_mode == "objective":
            objective_count += 1
        else:
            rubric_count += 1
        modality_counts[contract.artifact_modality] = modality_counts.get(contract.artifact_modality, 0) + 1
        timeout_counts[str(contract.timeout_sec)] = timeout_counts.get(str(contract.timeout_sec), 0) + 1

        receipt_path = tdir / "judge_pkg" / "four_mock_receipt.json"
        if not receipt_path.is_file():
            errors.append(f"missing four_mock_receipt.json in {tdir.name}")
            continue
        receipt_data = json.loads(receipt_path.read_text(encoding="utf-8"))
        try:
            manifest_schema.validate_json_artifact(receipt_data, "four_mock_receipt")
        except manifest_schema.ManifestValidationError as exc:
            errors.append(f"invalid four_mock_receipt in {tdir.name}: {exc}")
            continue
        if receipt_data.get("passed") is not True:
            errors.append(f"four_mock_receipt.passed != True in {tdir.name}")

        # Verify all 6 digests including live joint judge_code_sha256 (P0-27)
        try:
            digests = judge_contract.compute_judge_package_digests(
                tdir, judge_code_path=task_contract.FACTORY_DIR / "content_judges.py"
            )
            for key in (
                "w0_tree_sha256",
                "prompt_r_sha256",
                "judge_spec_sha256",
                "hidden_tests_sha256",
                "mocks_sha256",
                "judge_code_sha256",
            ):
                if receipt_data.get(key) != digests[key]:
                    errors.append(
                        f"receipt digest mismatch {key} in {tdir.name}: "
                        f"receipt={receipt_data.get(key)} != current={digests[key]}"
                    )
            if digests["judge_code_sha256"] != current_judge_code_sha:
                errors.append(f"judge_code_sha256 mismatch in {tdir.name}")
        except (OSError, ValueError, KeyError) as exc:
            errors.append(f"digest check failed in {tdir.name}: {exc}")

        if verify_real_content:
            ws_files = sorted(
                p.relative_to(tdir / "W0" / "workspace").as_posix()
                for p in (tdir / "W0" / "workspace").rglob("*")
                if p.is_file()
            )
            spec_raw = json.loads((tdir / "judge_pkg" / "judge_spec.json").read_text(encoding="utf-8"))
            if not ws_files or ws_files == ["TASK_ORIGIN.json"]:
                errors.append(f"placeholder W0 workspace in {tdir.name}")
            if spec_raw.get("empty_repo_origin") is True:
                # Verify offline template mirror exists for T0302
                mirror_dir = dev25_specs.DEFAULT_TASK_ASSETS_ROOT / "T0302" / "conference-website-template"
                if not (mirror_dir / "index.html").is_file():
                    errors.append(f"missing frozen offline template mirror at {mirror_dir}")

            # Zero mock_state.json label files allowed
            for case in judge_contract.MOCK_CASES:
                mock_dir = tdir / "judge_pkg" / "mocks" / case
                if not mock_dir.is_dir():
                    errors.append(f"missing mock directory {tdir.name}/mocks/{case}")
                    continue
                if (mock_dir / "mock_state.json").exists():
                    errors.append(f"forbidden mock_state.json in {tdir.name}/mocks/{case}")

            # Live execute all 4 real-content mocks (25 x 4 = 100 total)
            for case in judge_contract.MOCK_CASES:
                mock_dir = tdir / "judge_pkg" / "mocks" / case
                if not mock_dir.is_dir():
                    continue
                verdict = content_judges.evaluate_task_artifact(tdir, mock_dir)
                matched, reason = judge_contract._case_matches_contract(case, verdict)
                if matched:
                    mocks_passed_total += 1
                else:
                    errors.append(f"live 4-mock check failed in {tdir.name}/{case}: {reason} (verdict={verdict.to_dict()})")

            # Live golden<->wrong swap anti-cheat gate (25 total)
            swap = judge_contract.run_anti_label_swap_gate(
                tdir, content_judges.evaluate_task_artifact
            )
            if swap.passed:
                swaps_passed_total += 1
            else:
                errors.append(f"anti-label-swap gate failed in {tdir.name}: {swap.reason}")

    if verify_real_content:
        if mocks_passed_total != 100:
            errors.append(f"expected 100/100 live real-content mocks passing, got {mocks_passed_total}/100")
        if swaps_passed_total != 25:
            errors.append(f"expected 25/25 anti-label-swap gates passing, got {swaps_passed_total}/25")

    coverage = {
        "distinct_tasks": len(set(checked_task_ids)),
        "expected_tasks": 25,
        "objective_tasks": objective_count,
        "rubric_tasks": rubric_count,
        "modality_counts": modality_counts,
        "timeout_counts": timeout_counts,
        "judge_code_sha256": current_judge_code_sha,
        "live_mocks_passed": mocks_passed_total,
        "anti_label_swaps_passed": swaps_passed_total,
    }
    return CanaryBundleReport(
        passed=(len(errors) == 0),
        checked_task_ids=tuple(checked_task_ids),
        errors=tuple(errors),
        coverage=coverage,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate RQ4 Canary 5 or Dev 25 task bundle.")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--dev25", action="store_true", help="Validate full 25-task Pilot_Dev bundle")
    parser.add_argument("--canary-ids", nargs="+", type=int, default=[17, 294, 226, 421, 1])
    parser.add_argument("--verify-real-content", action="store_true")
    args = parser.parse_args(argv)

    root = storage_layout.resolve_experiment_root(args.root)
    if args.dev25:
        report = validate_dev25_bundle(root, verify_real_content=args.verify_real_content)
    else:
        report = validate_canary_bundle(
            root, args.canary_ids, verify_real_content=args.verify_real_content
        )
    print(json.dumps(
        {
            "passed": report.passed,
            "checked_task_ids": list(report.checked_task_ids),
            "coverage": report.coverage,
            "errors": list(report.errors),
        },
        ensure_ascii=False,
        indent=2,
    ))
    return 0 if report.passed else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = ["CanaryBundleReport", "main", "validate_canary_bundle", "validate_dev25_bundle"]
