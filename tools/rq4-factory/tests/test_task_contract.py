"""Stage 2 tests for task_contract.py and multi-file judge_code_sha256 (P0-23, P0-27, P0-28, P1-18)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

FACTORY_DIR = Path(__file__).resolve().parents[1]
if str(FACTORY_DIR) not in sys.path:
    sys.path.insert(0, str(FACTORY_DIR))

import judge_contract  # noqa: E402
import manifest_schema  # noqa: E402
import task_contract  # noqa: E402
import workspace_packer  # noqa: E402


def test_r_norm_sha256_matches_funnel_498_nfkc_and_wrapper_stripping() -> None:
    # Trailing separator "---" stripped (matches #0421/#0410/#0424/#0425 style)
    raw_sep = "After Login or after the registration.\n\n---\n"
    clean = "After Login or after the registration."
    assert task_contract.compute_r_norm_sha256(raw_sep) == task_contract.compute_r_norm_sha256(clean)

    # <user_query> wrapper stripped
    raw_uq = "<system>ignore</system><user_query>\n  Hello   WORLD \n</user_query>"
    assert task_contract.compute_r_norm_sha256(raw_uq) == task_contract.compute_r_norm_sha256("hello world")

    # NFKC full-width punctuation normalization (e.g. #0034 full-width "？？" -> "??")
    raw_fw = "现在mac版本是不是不用？？"
    raw_hw = "现在mac版本是不是不用??"
    assert task_contract.compute_r_norm_sha256(raw_fw) == task_contract.compute_r_norm_sha256(raw_hw)

    # Codex IDE wrapper stripping
    raw_ide = "# Context from my IDE setup\nfoo.py\n## My request for Codex:\nFix bug now\n"
    assert task_contract.compute_r_norm_sha256(raw_ide) == task_contract.compute_r_norm_sha256("Fix bug now")


def test_similarity_artifact_paths_preserves_dotfiles_and_rejects_traversal() -> None:
    # P1-18: must NOT strip leading dot from dotfiles like .claude/rules/context.md
    norm = task_contract.validate_similarity_artifact_paths(
        ["./.claude/rules/context.md", "CLAUDE.md"],
        modality="specified_files",
    )
    assert norm == (".claude/rules/context.md", "CLAUDE.md")

    with pytest.raises(ValueError, match="non-empty"):
        task_contract.validate_similarity_artifact_paths([], modality="specified_files")

    for bad in ("../secret.txt", "/etc/passwd", "C:/Windows/win.ini", ""):
        with pytest.raises(ValueError):
            task_contract.validate_similarity_artifact_paths([bad], modality="specified_files")

    with pytest.raises(ValueError, match="duplicate"):
        task_contract.validate_similarity_artifact_paths(
            ["CLAUDE.md", "./CLAUDE.md"], modality="specified_files"
        )


def test_joint_judge_code_sha256_detects_dependency_changes(tmp_path: Path) -> None:
    f1 = tmp_path / "content_judges.py"
    f2 = tmp_path / "dev25_judges_ext.py"
    f1.write_text("def a(): return 1\n", encoding="utf-8")
    f2.write_text("def b(): return 2\n", encoding="utf-8")

    h_before = task_contract.compute_judge_code_sha256([f1, f2])
    assert len(h_before) == 64

    # Editing the second file MUST change the joint SHA-256 (P0-27)
    f2.write_text("def b(): return 3\n", encoding="utf-8")
    h_after = task_contract.compute_judge_code_sha256([f1, f2])
    assert h_after != h_before


def test_load_frozen_task_contract_validates_timeout_modality_and_digests(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "README.md").write_text("# Demo\n", encoding="utf-8")

    prompt = "Do a read-only check.\n\n---\n"
    r_norm = task_contract.compute_r_norm_sha256(prompt)
    code_sha = task_contract.compute_judge_code_sha256()

    tdir = tmp_path / "tasks" / "T0080_demo"
    meta = manifest_schema.W0Manifest(
        task_id="T0080_demo",
        origin_mode="exact",
        source_batch="benchmark_498",
        initial_r_task_big="代码类",
        initial_r_task_sub="代码理解与审查",
        prohibitions=(),
        w0_tree_sha256="0" * 64,
        source_repo="org/demo",
        source_repo_public_reachable=True,
        exact_origin_recovered=True,
        r_norm_sha256=r_norm,
        source_trace_path="normalized-groups/demo/events.jsonl",
        source_prompt_line=2,
        r_extraction_version=task_contract.R_EXTRACTION_VERSION,
        artifact_modality="final_response",
        timeout_sec=360,
    )
    sealed = workspace_packer.seal_w0_snapshot(src, prompt, meta, tdir)

    jp = tdir / "judge_pkg"
    (jp / "hidden_tests").mkdir(parents=True)
    (jp / "mocks").mkdir(parents=True)
    spec_payload = {
        "task_id": "T0080_demo",
        "evaluation_mode": "rubric",
        "artifact_modality": "final_response",
        "timeout_sec": 360,
        "similarity_artifact_paths": [],
        "origin_mode": "exact",
        "user_prohibitions": [],
        "r_norm_sha256": r_norm,
        "prompt_r_sha256": sealed.prompt_r_sha256,
        "judge_code_sha256": code_sha,
    }
    (jp / "judge_spec.json").write_text(json.dumps(spec_payload), encoding="utf-8")

    contract = task_contract.load_frozen_task_contract(tdir)
    assert contract.task_id == "T0080_demo"
    assert contract.timeout_sec == 360
    assert contract.artifact_modality == "final_response"
    assert contract.r_norm_sha256 == r_norm
    assert contract.judge_code_sha256 == code_sha

    # Invalid timeout_sec=300 MUST fail
    bad_spec = dict(spec_payload, timeout_sec=300)
    (jp / "judge_spec.json").write_text(json.dumps(bad_spec), encoding="utf-8")
    with pytest.raises(ValueError, match="timeout_sec"):
        task_contract.load_frozen_task_contract(tdir)

    # Stale judge_code_sha256 MUST fail when verify_judge_code_sha=True
    stale_spec = dict(spec_payload, judge_code_sha256="f" * 64)
    (jp / "judge_spec.json").write_text(json.dumps(stale_spec), encoding="utf-8")
    with pytest.raises(ValueError, match="judge_code_sha256"):
        task_contract.load_frozen_task_contract(tdir)

    # compute_judge_package_digests with content_judges path uses joint code sha
    (jp / "judge_spec.json").write_text(json.dumps(spec_payload), encoding="utf-8")
    digests = judge_contract.compute_judge_package_digests(
        tdir, judge_code_path=FACTORY_DIR / "content_judges.py"
    )
    assert digests["judge_code_sha256"] == code_sha
