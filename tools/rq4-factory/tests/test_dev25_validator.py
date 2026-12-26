"""Stage 2 tests for canary_pack_validator.py --dev25 strict gates (P0-22, P0-27, P0-28)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

FACTORY_DIR = Path(__file__).resolve().parents[1]
if str(FACTORY_DIR) not in sys.path:
    sys.path.insert(0, str(FACTORY_DIR))

import canary_pack_validator  # noqa: E402
import dev25_specs  # noqa: E402


def test_dev25_validator_rejects_missing_tasks_cc254_leak_and_cc_overlap(tmp_path: Path) -> None:
    reg = tmp_path / "registry"
    reg.mkdir(parents=True)
    (tmp_path / "tasks").mkdir(parents=True)

    # Create a split_lock with exact 25 pilot_dev_task_ids + CC254 closure
    lock = {
        "seed": 20261215,
        "total_connected_components": 264,
        "canary_ids": [17, 294, 226, 421, 1],
        "pilot_dev_task_ids": list(dev25_specs.DEV25_TASK_IDS),
        "pilot_dev_ids": sorted(set(dev25_specs.DEV25_TASK_IDS) | {254, 255, 256, 258}),
        "eval_ids": [2, 3, 4],
        "rq5_holdout_ids": [373],
        "rq5_backup_ids": [242],
    }
    lock_path = reg / "split_lock.json"
    lock_path.write_text(json.dumps(lock), encoding="utf-8")

    # Connected components with intentional collision between pilot_dev (257) and eval (2) -> MUST FAIL
    cc_bad = {
        "total_ids": 498,
        "total_connected_components": 264,
        "components": {
            "CC254": [254, 255, 256, 257, 258, 2],
            "CC001": [1],
            "CC373": [373],
        },
    }
    (reg / "connected_components_498.json").write_text(json.dumps(cc_bad), encoding="utf-8")

    # Plant an illegal CC254 sibling task directory T0254_leak
    (tmp_path / "tasks" / "T0254_leak").mkdir(parents=True)

    report = canary_pack_validator.validate_dev25_bundle(
        tmp_path, split_lock_path=lock_path, verify_real_content=True
    )
    assert report.passed is False
    joined = "\n".join(report.errors)
    assert "T0254_leak" in joined or "exact set" in joined or "unexpected" in joined
    assert "connected-component" in joined or "CC254" in joined


def test_export_git_archive_skips_absolute_symlinks(tmp_path: Path) -> None:
    import subprocess
    import canary_realizer

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "README.md").write_text("# ok\n", encoding="utf-8")
    # Create a git symlink blob pointing to an absolute path directly in the git index
    blob = subprocess.run(
        ["git", "hash-object", "-w", "--stdin"],
        cwd=repo,
        input=b"/Users/someone/secret",
        capture_output=True,
        check=True,
    ).stdout.decode().strip()
    subprocess.run(
        ["git", "update-index", "--add", "--cacheinfo", f"120000,{blob},debug/latest"],
        cwd=repo,
        check=True,
    )
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    out_dir = tmp_path / "exported"
    canary_realizer._export_git_archive(repo, "HEAD", out_dir)
    assert (out_dir / "README.md").is_file()
    assert not (out_dir / "debug" / "latest").exists()


def test_t0302_and_t0469_offline_asset_indices_include_both_windows_and_wsl_paths(
    tmp_path: Path,
) -> None:
    import canary_realizer

    assets_root = tmp_path / "assets"
    (assets_root / "T0302" / "conference-website-template").mkdir(parents=True)

    # T0302
    ws302 = tmp_path / "ws302"
    spec302 = dev25_specs.DEV25_SPECS_BY_INDEX[302]
    canary_realizer._prepare_w0_workspace(
        spec302, tmp_path / "clones", ws302, assets_root=assets_root
    )
    mirror_txt = (ws302 / "OFFLINE_TEMPLATE_MIRROR.txt").read_text(encoding="utf-8")
    assert "Windows:" in mirror_txt
    assert "Linux/WSL:" in mirror_txt
    assert "/mnt/" in mirror_txt

    # T0469
    ws469 = tmp_path / "ws469"
    spec469 = dev25_specs.DEV25_SPECS_BY_INDEX[469]
    canary_realizer._prepare_w0_workspace(
        spec469, tmp_path / "clones", ws469, assets_root=assets_root
    )
    idx_data = json.loads((ws469 / "OFFLINE_CORPUS_INDEX.json").read_text(encoding="utf-8"))
    for key in (
        "offline_corpus_root_wsl",
        "teacher_prompts_source_wsl",
        "campus_tips_source_wsl",
    ):
        assert key in idx_data and idx_data[key].startswith("/mnt/")
    assert idx_data["teacher_prompts_source_wsl"].endswith("/teacher_prompt_pages.jsonl")
    assert idx_data["campus_tips_source_wsl"].endswith("/campus_tip_pages.jsonl")


