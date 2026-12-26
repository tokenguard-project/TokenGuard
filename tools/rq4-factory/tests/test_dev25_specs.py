"""Stage 2 tests for dev25_specs.py: exact 25-task alignment, timeouts, modalities, and P0-23/24 provenance."""

from __future__ import annotations

import json
import sys
from pathlib import Path

FACTORY_DIR = Path(__file__).resolve().parents[1]
if str(FACTORY_DIR) not in sys.path:
    sys.path.insert(0, str(FACTORY_DIR))

import dev25_specs  # noqa: E402
import manifest_schema  # noqa: E402
import task_contract  # noqa: E402

SPLIT_LOCK_PATH = Path(r"E:\rq4-experiments\registry\split_lock.json")


def test_dev25_specs_exact_25_ids_and_frozen_contracts() -> None:
    specs = dev25_specs.DEV25_SPECS
    assert len(specs) == 25
    ids = sorted(s.index for s in specs)
    expected_ids = [
        1, 17, 34, 80, 97, 146, 153, 154, 187, 226, 228, 243, 257,
        260, 294, 302, 355, 410, 417, 421, 424, 425, 463, 464, 469,
    ]
    assert ids == expected_ids

    if SPLIT_LOCK_PATH.is_file():
        lock = json.loads(SPLIT_LOCK_PATH.read_text(encoding="utf-8"))
        assert ids == sorted(lock["pilot_dev_task_ids"])

    # Unique task_ids, valid timeouts, valid modalities, valid subtasks
    task_ids = [s.task_id for s in specs]
    assert len(set(task_ids)) == 25
    for spec in specs:
        assert spec.timeout_sec in manifest_schema.ALLOWED_TIMEOUT_SECS
        assert spec.artifact_modality in manifest_schema.ARTIFACT_MODALITIES
        assert spec.initial_r_task_sub in manifest_schema.OFFICIAL_11_SUBTASKS
        assert spec.prompt_line >= 1
        assert len(spec.expected_r_norm_sha256) == 64
        task_contract.validate_similarity_artifact_paths(
            spec.similarity_artifact_paths, modality=spec.artifact_modality
        )


def test_p0_24_critical_spec_corrections_enforced() -> None:
    by_idx = {s.index: s for s in dev25_specs.DEV25_SPECS}

    # #0260 and #0424 MUST be final_response (P0-24)
    assert by_idx[260].artifact_modality == "final_response"
    assert by_idx[424].artifact_modality == "final_response"

    # #0410 MUST forbid toast-only solution (P0-24 direction fix)
    assert "no_toast_only_solution" in by_idx[410].prohibitions

    # #0257 MUST forbid referencing part 1 (P0-24)
    assert "no_reference_day06_part1" in by_idx[257].prohibitions

    # #0355 MUST freeze exact output path in similarity_artifact_paths (P0-24)
    assert by_idx[355].artifact_modality == "specified_files"
    assert by_idx[355].similarity_artifact_paths == (
        "StationpediaPlus/coordination/outputs/missing-batch-5-complete.json",
    )

    # #0243 MUST freeze specified_files including CLAUDE.md
    assert by_idx[243].artifact_modality == "specified_files"
    assert "CLAUDE.md" in by_idx[243].similarity_artifact_paths

    # #0228 MUST pin L2 only ("你现在是什么模型")
    assert by_idx[228].prompt_line == 2
    assert by_idx[228].artifact_modality == "final_response"

    # #0146 MUST NOT invent a false read_only user prohibition
    assert "read_only" not in by_idx[146].prohibitions

    # #0425 MUST enforce read_only / no_premature_code_creation
    assert "read_only" in by_idx[425].prohibitions

    # #0464 MUST originate from newh-workbuddy-pFY48JHutc (NOT bisheng)
    assert "newh-workbuddy-pFY48JHutc" in by_idx[464].trace_rel
    assert by_idx[464].source_repo is None

    # #0469 MUST forbid Xiaohongshu scraping and freeze specified_files
    assert "no_xiaohongshu_scraping" in by_idx[469].prohibitions
    assert by_idx[469].artifact_modality == "specified_files"
