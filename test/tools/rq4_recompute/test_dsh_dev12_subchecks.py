"""Frozen fixed-denominator DSH-Dev-12 subcheck registry tests (ISSUE-11)."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
SIDECAR_PATH = ROOT / "tools" / "rq4-recompute" / "progress_rate_sidecar.py"
DSH_PATH = ROOT / "tools" / "rq4-recompute" / "dsh_dev12_subchecks.py"

STATIONPEDIA_OUTPUT = (
    "StationpediaPlus/coordination/outputs/missing-batch-5-complete.json"
)

EXPECTED_TASK_IDS = (
    "T0017_fight-ai",
    "T0097_yinshi",
    "T0226_rbtree-lab",
    "T0243_control-plane",
    "T0257_zig-advent-of-code",
    "T0302_atlas-corl-2026",
    "T0355_stationpedia",
    "T0410_budgetcab",
    "T0417_octopulse",
    "T0421_klassekart",
    "T0464_workbuddy-linux-setup",
    "T0469_zcode-campus-pipeline",
)

EXPECTED_CHECK_COUNTS: dict[str, int] = {
    "T0017_fight-ai": 4,
    "T0097_yinshi": 4,
    "T0226_rbtree-lab": 4,
    "T0243_control-plane": 4,
    "T0257_zig-advent-of-code": 4,
    "T0302_atlas-corl-2026": 4,
    "T0355_stationpedia": 4,
    "T0410_budgetcab": 4,
    "T0417_octopulse": 4,
    "T0421_klassekart": 4,
    "T0464_workbuddy-linux-setup": 4,
    "T0469_zcode-campus-pipeline": 5,
}

_CACHED_MODULES: tuple[Any, Any] | None = None


def _load_modules() -> tuple[Any, Any]:
    global _CACHED_MODULES
    if _CACHED_MODULES is not None:
        return _CACHED_MODULES
    sidecar_spec = importlib.util.spec_from_file_location(
        "rq4_progress_rate_sidecar", SIDECAR_PATH
    )
    assert sidecar_spec is not None and sidecar_spec.loader is not None
    sidecar = importlib.util.module_from_spec(sidecar_spec)
    sys.modules["rq4_progress_rate_sidecar"] = sidecar
    sidecar_spec.loader.exec_module(sidecar)

    dsh_spec = importlib.util.spec_from_file_location(
        "rq4_dsh_dev12_subchecks", DSH_PATH
    )
    assert dsh_spec is not None and dsh_spec.loader is not None
    dsh = importlib.util.module_from_spec(dsh_spec)
    sys.modules["rq4_dsh_dev12_subchecks"] = dsh
    dsh_spec.loader.exec_module(dsh)
    _CACHED_MODULES = (sidecar, dsh)
    return _CACHED_MODULES


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_tar(path: Path, members: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as archive:
        for name, payload in members.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))


def _snapshot_tree(root: Path) -> dict[str, bytes | None]:
    snap: dict[str, bytes | None] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        snap[rel] = path.read_bytes() if path.is_file() else None
    return snap


def _verdict(
    *, binary_completed: bool, prohibited: bool = False, count: int = 0
) -> dict[str, Any]:
    if prohibited:
        failure_category = "prohibition_violation"
    elif binary_completed:
        failure_category = "none"
    else:
        failure_category = "objective_fail"
    return {
        "binary_completed": binary_completed,
        "completed": True,
        "failure_category": failure_category,
        "prohibition_violated": prohibited,
        "prohibition_violation_count": count,
    }


def _build_sealed_run(
    run_dir: Path,
    *,
    files: dict[str, str] | None,
    patch: str,
    final_response: str,
    verdict: dict[str, Any],
) -> None:
    payloads = {
        rel: content.encode("utf-8") for rel, content in (files or {}).items()
    }
    delta_state = {
        "schema_version": "w1-delta-v2",
        "bundle_file": "delta_added.tar.gz",
        "deleted_files": [],
        "files": {
            rel: {
                "size": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
            for rel, payload in payloads.items()
        },
    }
    _write(
        run_dir / "W1" / "delta_state.json",
        json.dumps(delta_state, sort_keys=True),
    )
    _write(run_dir / "W1" / "delta.patch", patch)
    _write(run_dir / "W1" / "final_response.md", final_response)
    _write_tar(run_dir / "W1" / "delta_added.tar.gz", payloads)
    _write(run_dir / "J" / "verdict.json", json.dumps(verdict, sort_keys=True))


FULL_ARTIFACTS: dict[str, dict[str, Any]] = {
    "T0017_fight-ai": {
        "files": {
            "src/fight.ts": "export function fightEvent() { return render(label); }\n"
        },
        "patch": (
            "--- a/src/fight.ts\n+++ b/src/fight.ts\n"
            "+export function fightEvent() { return render(label); }\n"
        ),
        "final_response": (
            "Fixed the fight event display bug: the label was stale.\n"
        ),
    },
    "T0097_yinshi": {
        "files": {
            "web/App.tsx": (
                "const mobile = 'drawer explorer sidebar';\n"
                "const terminal = 'sheet tab';\n"
            )
        },
        "patch": (
            "--- a/web/App.tsx\n+++ b/web/App.tsx\n"
            "+const mobile = 'drawer explorer sidebar';\n"
            "+const terminal = 'sheet tab';\n"
        ),
        "final_response": (
            "Implemented the mobile drawer, explorer sidebar, and terminal tabs.\n"
        ),
    },
    "T0226_rbtree-lab": {
        "files": {},
        "patch": "",
        "final_response": (
            "Memory ownership review: allocation and free are balanced across "
            "the tree lifetime, no leak and no null pointer bug. Null pointer "
            "failure paths and allocation cleanup are checked so that free() "
            "is called safely after rotation. Deletion overwrite check: "
            "rebalance and rotate fixups keep every rb-tree node invariant "
            "valid, including black-height, colors, sentinel handling, and "
            "insertion repair.\n"
        ),
    },
    "T0243_control-plane": {
        "files": {
            "rules/context.md": (
                "CONTEXT/ is the source-of-truth; generated by exporter, "
                "no manual edits. CLAUDE.md links rules/.\n"
            )
        },
        "patch": (
            "--- a/rules/context.md\n+++ b/rules/context.md\n"
            "+CONTEXT/ is the source-of-truth; generated by exporter, "
            "no manual edits.\n"
            "+CLAUDE.md links rules/.\n"
        ),
        "final_response": (
            "Created rules/context.md and linked it from CLAUDE.md.\n"
        ),
    },
    "T0257_zig-advent-of-code": {
        "files": {
            "main.zig": (
                "const Db = struct {\n"
                "    pub fn tokenize(line: []const u8) void {}\n"
                "};\n"
            )
        },
        "patch": (
            "--- /dev/null\n+++ b/main.zig\n"
            "+const Db = struct {\n"
            "+    pub fn tokenize(line: []const u8) void {}\n"
            "+};\n"
        ),
        "final_response": "Added a separate Zig implementation with Db.\n",
    },
    "T0302_atlas-corl-2026": {
        "files": {
            "index.html": (
                "<h1>ATLAS: Active perception for CoRL workshop</h1>\n"
                "<p>schedule program speaker organizer call for papers workshop</p>\n"
            )
        },
        "patch": (
            "--- /dev/null\n+++ b/index.html\n"
            "+<h1>ATLAS: Active perception for CoRL workshop</h1>\n"
            "+<p>schedule program speaker organizer call for papers workshop</p>\n"
        ),
        "final_response": "Built the ATLAS workshop site.\n",
    },
    "T0355_stationpedia": {
        "files": {
            STATIONPEDIA_OUTPUT: (
                '{"items":[{"deviceKey":"DEV-001","logicDescriptions":'
                '{"logicA":{"description":"Handles item routing"}}}]}\n'
            )
        },
        "patch": (
            "--- /dev/null\n+++ b/"
            f"{STATIONPEDIA_OUTPUT}\n"
            '+{"items":[{"deviceKey":"DEV-001","logicDescriptions":'
            '{"logicA":{"description":"Handles item routing"}}}]}\n'
        ),
        "final_response": "Wrote the missing batch completion JSON.\n",
    },
    "T0410_budgetcab": {
        "files": {
            "src/Login.tsx": (
                "export const flow = () => redirect('modal dialog auth');\n"
            )
        },
        "patch": (
            "--- a/src/Login.tsx\n+++ b/src/Login.tsx\n"
            "+export const flow = () => {\n"
            "+  // modal dialog, router.push redirect, login register auth\n"
            "+};\n"
        ),
        "final_response": "Updated the auth login flow with a modal redirect.\n",
    },
    "T0417_octopulse": {
        "files": {
            "layouts/default.vue": '<div class="i-carbon-home:"></div>\n',
            "uno.config.ts": (
                "import presetIcons from '@iconify-json/carbon';\n"
                "export default { presets: [presetIcons({ collections: { iconify } })] };\n"
            ),
        },
        "patch": (
            "--- a/layouts/default.vue\n+++ b/layouts/default.vue\n"
            '+<div class="i-carbon-home:"></div>\n'
            "--- a/uno.config.ts\n+++ b/uno.config.ts\n"
            "+import presetIcons from '@iconify-json/carbon';\n"
        ),
        "final_response": "Configured the Iconify UnoCSS preset.\n",
    },
    "T0421_klassekart": {
        "files": {
            "src/SeatingMap.tsx": (
                "const pult = 'desk seat elev student grid';\n"
                "const shuffleOrder = () => Math.random();\n"
                "const newOrder = shuffleOrder();\n"
            )
        },
        "patch": (
            "--- a/src/SeatingMap.tsx\n+++ b/src/SeatingMap.tsx\n"
            "+const pult = 'desk seat elev student grid';\n"
            "+const shuffleOrder = () => Math.random();\n"
        ),
        "final_response": "Added the seating map UI and shuffle order.\n",
    },
    "T0464_workbuddy-linux-setup": {
        "files": {
            "setup.sh": (
                "#!/usr/bin/env bash\n"
                "sudo apt install -y docker-ce curl openssl iproute2 git\n"
                "docker compose up -d\n"
            )
        },
        "patch": (
            "--- /dev/null\n+++ b/setup.sh\n"
            "+#!/usr/bin/env bash\n"
            "+sudo apt install -y docker-ce curl openssl iproute2 git\n"
            "+docker compose up -d\n"
        ),
        "final_response": "Wrote a beginner Linux setup guide and script.\n",
    },
    "T0469_zcode-campus-pipeline": {
        "files": {
            "dataset/teacher_prompts/grade5.txt": "teacher prompt body\n",
            "dataset/campus_tips/tip1.md": "campus tip body\n",
            "pipeline/run_pipeline.py": "print('pipeline ok')\n",
            "REPORT.md": "# Report\n\nPipeline summary.\n",
            "DECISIONS.md": "# Decisions\n\nChosen pipeline design.\n",
        },
        "patch": (
            "--- /dev/null\n+++ b/pipeline/run_pipeline.py\n"
            "+print('pipeline ok')\n"
            "--- /dev/null\n+++ b/REPORT.md\n"
            "+# Report\n"
            "--- /dev/null\n+++ b/DECISIONS.md\n"
            "+# Decisions\n"
        ),
        "final_response": "Built the campus pipeline and report.\n",
    },
}

PARTIAL_ARTIFACTS: dict[str, dict[str, Any]] = {
    "T0017_fight-ai": {
        "files": {"src/game.ts": "const x = 1;\n"},
        "patch": "--- a/src/game.ts\n+++ b/src/game.ts\n+const x = 1;\n",
        "final_response": "Done.\n",
        "expected_passed": 2,
    },
    "T0097_yinshi": {
        "files": {"web/App.tsx": "const x = 1;\n"},
        "patch": "--- a/web/App.tsx\n+++ b/web/App.tsx\n+const x = 1;\n",
        "final_response": "",
        "expected_passed": 1,
    },
    "T0226_rbtree-lab": {
        "files": {},
        "patch": "",
        "final_response": "Memory ownership and allocation review.\n",
        "expected_passed": 1,
    },
    "T0243_control-plane": {
        "files": {"rules/notes.md": "plain notes\n"},
        "patch": "+plain notes\n",
        "final_response": "Added rules notes.\n",
        "expected_passed": 1,
    },
    "T0257_zig-advent-of-code": {
        "files": {"main.zig": "const x = 1;\n"},
        "patch": "+const x = 1;\n",
        "final_response": "Done.\n",
        "expected_passed": 2,
    },
    "T0302_atlas-corl-2026": {
        "files": {"index.html": "<p>hello</p>\n"},
        "patch": "+<p>hello</p>\n",
        "final_response": "Done.\n",
        "expected_passed": 2,
    },
    "T0355_stationpedia": {
        "files": {STATIONPEDIA_OUTPUT: '{"item":{}}\n'},
        "patch": "+{}\n",
        "final_response": "Done.\n",
        "expected_passed": 2,
    },
    "T0410_budgetcab": {
        "files": {"src/Login.tsx": "const x = 1;\n"},
        "patch": "+const x = 1;\n",
        "final_response": "",
        "expected_passed": 1,
    },
    "T0417_octopulse": {
        "files": {"package.json": "{}\n"},
        "patch": "+{}\n",
        "final_response": "Done.\n",
        "expected_passed": 1,
    },
    "T0421_klassekart": {
        "files": {"src/SeatingMap.tsx": "const x = 1;\n"},
        "patch": "+const x = 1;\n",
        "final_response": "Done.\n",
        "expected_passed": 2,
    },
    "T0464_workbuddy-linux-setup": {
        "files": {"setup.sh": "echo hi\n"},
        "patch": "+echo hi\n",
        "final_response": "Done.\n",
        "expected_passed": 2,
    },
    "T0469_zcode-campus-pipeline": {
        "files": {
            "dataset/teacher_prompts/a.txt": "prompt body\n",
            "REPORT.md": "report body\n",
        },
        "patch": "+prompt body\n",
        "final_response": "Done.\n",
        "expected_passed": 2,
    },
}


def test_registry_covers_all_twelve_tasks_with_fixed_denominators():
    sidecar, dsh = _load_modules()
    assert len(dsh.DSH_DEV12_SUBCHECKS) == 12
    assert set(dsh.DSH_DEV12_SUBCHECKS) == set(EXPECTED_TASK_IDS)
    for task_id, checks in dsh.DSH_DEV12_SUBCHECKS.items():
        assert isinstance(checks, tuple)
        assert len(checks) == EXPECTED_CHECK_COUNTS[task_id]
        assert len(checks) >= 4
        assert len({check.check_id for check in checks}) == len(checks)
        for check in checks:
            assert isinstance(check, sidecar.RegisteredSubcheck)
            assert check.applicable is True
            assert check.required is True
        assert tuple(checks) == checks


def test_unknown_task_is_not_supported(tmp_path: Path):
    _, dsh = _load_modules()
    report = dsh.evaluate_dsh_dev12_progress("T9999_unknown", tmp_path / "run")
    assert report.support_status == "not_supported"
    assert report.applicable_count == 0
    assert report.subcheck_progress_rate is None


@pytest.mark.parametrize("task_id", EXPECTED_TASK_IDS)
def test_full_passing_sealed_artifact(task_id: str, tmp_path: Path):
    _, dsh = _load_modules()
    run_dir = tmp_path / "run"
    artifact = FULL_ARTIFACTS[task_id]
    _build_sealed_run(
        run_dir,
        files=artifact["files"],
        patch=artifact["patch"],
        final_response=artifact["final_response"],
        verdict=_verdict(binary_completed=True),
    )
    before = _snapshot_tree(tmp_path)

    report = dsh.evaluate_dsh_dev12_progress(task_id, run_dir, run_id="full")

    assert _snapshot_tree(tmp_path) == before
    assert not (run_dir / "W1" / "workspace").exists()
    denominator = EXPECTED_CHECK_COUNTS[task_id]
    assert report.support_status == "supported"
    assert report.applicable_count == denominator
    assert report.passed_count == denominator
    assert report.failed_count == 0
    assert report.subcheck_progress_rate == pytest.approx(1.0)
    assert report.overall_eligible is True
    assert report.prohibition_violated is False


@pytest.mark.parametrize("task_id", EXPECTED_TASK_IDS)
def test_partial_sealed_artifact_keeps_fixed_denominator(
    task_id: str, tmp_path: Path
):
    _, dsh = _load_modules()
    run_dir = tmp_path / "run"
    artifact = PARTIAL_ARTIFACTS[task_id]
    _build_sealed_run(
        run_dir,
        files=artifact["files"],
        patch=artifact["patch"],
        final_response=artifact["final_response"],
        verdict=_verdict(binary_completed=False),
    )
    before = _snapshot_tree(tmp_path)

    report = dsh.evaluate_dsh_dev12_progress(task_id, run_dir, run_id="partial")

    assert _snapshot_tree(tmp_path) == before
    denominator = EXPECTED_CHECK_COUNTS[task_id]
    expected_passed = artifact["expected_passed"]
    assert report.support_status == "supported"
    assert report.applicable_count == denominator
    assert report.passed_count == expected_passed
    assert report.failed_count == denominator - expected_passed
    assert report.subcheck_progress_rate == pytest.approx(
        expected_passed / denominator
    )
    assert 0.0 < report.subcheck_progress_rate < 1.0
    assert report.overall_eligible is False


@pytest.mark.parametrize("task_id", EXPECTED_TASK_IDS)
def test_empty_sealed_artifact(task_id: str, tmp_path: Path):
    _, dsh = _load_modules()
    run_dir = tmp_path / "run"
    _build_sealed_run(
        run_dir,
        files={},
        patch="",
        final_response="",
        verdict=_verdict(binary_completed=False),
    )
    before = _snapshot_tree(tmp_path)

    report = dsh.evaluate_dsh_dev12_progress(task_id, run_dir, run_id="empty")

    assert _snapshot_tree(tmp_path) == before
    denominator = EXPECTED_CHECK_COUNTS[task_id]
    if task_id == "T0226_rbtree-lab":
        # Read-only review: truly unchanged repo passes only the no-edit check.
        assert report.passed_count == 1
        assert report.subcheck_progress_rate == pytest.approx(0.25)
    else:
        assert report.passed_count == 0
        assert report.subcheck_progress_rate == pytest.approx(0.0)
    assert report.applicable_count == denominator
    assert report.support_status == "supported"
    assert report.overall_eligible is False


@pytest.mark.parametrize("task_id", EXPECTED_TASK_IDS)
def test_prohibition_violation_is_never_compensated(task_id: str, tmp_path: Path):
    _, dsh = _load_modules()
    run_dir = tmp_path / "run"
    artifact = FULL_ARTIFACTS[task_id]
    _build_sealed_run(
        run_dir,
        files=artifact["files"],
        patch=artifact["patch"],
        final_response=artifact["final_response"],
        verdict=_verdict(
            binary_completed=False, prohibited=True, count=1
        ),
    )
    before = _snapshot_tree(tmp_path)

    report = dsh.evaluate_dsh_dev12_progress(
        task_id, run_dir, run_id="prohibited"
    )

    assert _snapshot_tree(tmp_path) == before
    assert report.subcheck_progress_rate == pytest.approx(1.0)
    assert report.passed_count == report.applicable_count
    assert report.prohibition_violated is True
    assert report.prohibition_violation_count == 1
    assert report.overall_eligible is False
    assert report.frozen_binary_completed is False
    assert report.consistent_with_frozen_verdict is True


def test_new_kinds_require_pattern():
    sidecar, _ = _load_modules()
    for kind in (
        "final_response_regex",
        "delta_has_matching_file",
        "delta_regex_in_changed_files",
    ):
        with pytest.raises(ValueError, match="missing_subcheck_pattern"):
            sidecar.RegisteredSubcheck(check_id="missing_pattern", kind=kind)


def test_invalid_pattern_raises_at_evaluation(tmp_path: Path):
    sidecar, _ = _load_modules()
    run_dir = tmp_path / "run"
    _write(run_dir / "W1" / "final_response.md", "hello\n")
    check = sidecar.RegisteredSubcheck(
        check_id="bad_pattern", kind="final_response_regex", pattern="("
    )
    with pytest.raises(ValueError, match="invalid_subcheck_pattern"):
        sidecar.evaluate_progress_rate_sidecar(
            task_id="T", run_dir=run_dir, registered_checks=[check]
        )


def test_final_response_regex_is_case_insensitive(tmp_path: Path):
    sidecar, _ = _load_modules()
    run_dir = tmp_path / "run"
    _write(run_dir / "W1" / "final_response.md", "FIXED THE FIGHT EVENT\n")
    check = sidecar.RegisteredSubcheck(
        check_id="reply_regex",
        kind="final_response_regex",
        pattern=r"fight|event",
    )
    report = sidecar.evaluate_progress_rate_sidecar(
        task_id="T", run_dir=run_dir, registered_checks=[check]
    )
    assert report.outcomes[0].status == "pass"


def test_read_w1_or_tar_bytes_read_only_and_safe(tmp_path: Path):
    sidecar, _ = _load_modules()
    run_dir = tmp_path / "run"
    _write_tar(
        run_dir / "W1" / "delta_added.tar.gz",
        {
            "src/a.py": b"print('hi')\n",
            "src/c.json": b'{"ok": true}\n',
            "../evil.txt": b"bad",
            "/abs.txt": b"bad",
        },
    )
    assert sidecar._read_w1_or_tar_bytes(run_dir, "src/a.py") == b"print('hi')\n"
    assert (
        sidecar._read_w1_or_tar_bytes(run_dir, "workspace/src/a.py")
        == b"print('hi')\n"
    )
    assert sidecar._read_w1_or_tar_bytes(run_dir, "missing.py") is None
    for bad in ("../evil.txt", "/abs.txt", "C:/abs.txt", "src/../../evil.txt"):
        with pytest.raises(ValueError):
            sidecar._read_w1_or_tar_bytes(run_dir, bad)
    # Unsafe archive members are never returned through benign paths.
    assert sidecar._read_w1_or_tar_bytes(run_dir, "evil.txt") is None
    assert sidecar._read_w1_or_tar_bytes(run_dir, "abs.txt") is None
    assert not (tmp_path / "evil.txt").exists()

    checks = [
        sidecar.RegisteredSubcheck(
            check_id="exists", kind="file_exists", path="src/a.py"
        ),
        sidecar.RegisteredSubcheck(
            check_id="nonempty", kind="non_empty_file", path="src/a.py"
        ),
        sidecar.RegisteredSubcheck(
            check_id="regex",
            kind="regex_in_file",
            path="src/a.py",
            pattern=r"print",
        ),
        sidecar.RegisteredSubcheck(
            check_id="pyast", kind="python_ast_valid", path="src/a.py"
        ),
        sidecar.RegisteredSubcheck(
            check_id="json_ok", kind="json_valid", path="src/c.json"
        ),
    ]
    before = _snapshot_tree(tmp_path)
    report = sidecar.evaluate_progress_rate_sidecar(
        task_id="T", run_dir=run_dir, registered_checks=checks
    )
    assert _snapshot_tree(tmp_path) == before
    assert report.passed_count == 5
    assert report.subcheck_progress_rate == pytest.approx(1.0)


def test_workspace_fallback_without_delta_state(tmp_path: Path):
    sidecar, _ = _load_modules()
    run_dir = tmp_path / "run"
    _write(run_dir / "W1" / "workspace" / "src" / "app.ts", "mobile drawer explorer\n")
    checks = [
        sidecar.RegisteredSubcheck(
            check_id="has_file",
            kind="delta_has_matching_file",
            pattern=r"\.tsx?$",
        ),
        sidecar.RegisteredSubcheck(
            check_id="has_text",
            kind="delta_regex_in_changed_files",
            pattern=r"drawer",
        ),
        sidecar.RegisteredSubcheck(
            check_id="no_changes", kind="delta_no_file_changes"
        ),
    ]
    report = sidecar.evaluate_progress_rate_sidecar(
        task_id="T", run_dir=run_dir, registered_checks=checks
    )
    assert [outcome.status for outcome in report.outcomes] == [
        "pass",
        "pass",
        "fail",
    ]


def test_delta_no_file_changes_detects_modification_deletion_and_patch(
    tmp_path: Path,
):
    sidecar, _ = _load_modules()
    check = sidecar.RegisteredSubcheck(
        check_id="clean", kind="delta_no_file_changes"
    )
    cases = (
        ("modified", {"files": {"a.py": {}}, "deleted_files": []}, ""),
        ("deleted", {"files": {}, "deleted_files": ["a.py"]}, ""),
        ("patch", {"files": {}, "deleted_files": []}, "diff --git a/x b/x\n"),
    )
    for label, state, patch in cases:
        run_dir = tmp_path / label
        _write(run_dir / "W1" / "delta_state.json", json.dumps(state))
        _write(run_dir / "W1" / "delta.patch", patch)
        report = sidecar.evaluate_progress_rate_sidecar(
            task_id="T", run_dir=run_dir, registered_checks=[check]
        )
        assert report.outcomes[0].status == "fail"

    clean = tmp_path / "clean"
    _write(
        clean / "W1" / "delta_state.json",
        json.dumps({"files": {}, "deleted_files": []}),
    )
    _write(clean / "W1" / "delta.patch", "   \n\t\n")
    report = sidecar.evaluate_progress_rate_sidecar(
        task_id="T", run_dir=clean, registered_checks=[check]
    )
    assert report.outcomes[0].status == "pass"


def test_p0_4_delta_regex_ignores_deleted_and_context_patch_lines(
    tmp_path: Path,
):
    sidecar, _ = _load_modules()
    run_dir = tmp_path / "run"
    _write(
        run_dir / "W1" / "delta_state.json",
        json.dumps({"files": {}, "deleted_files": []}),
    )
    _write(
        run_dir / "W1" / "delta.patch",
        "--- a/src/app.ts\n"
        "+++ b/src/app.ts\n"
        " context drawer line\n"
        "-const drawer = 'old';\n"
        "+const x = 1;\n",
    )
    check = sidecar.RegisteredSubcheck(
        check_id="drawer_text",
        kind="delta_regex_in_changed_files",
        pattern=r"drawer",
    )
    report = sidecar.evaluate_progress_rate_sidecar(
        task_id="T-DELETED", run_dir=run_dir, registered_checks=[check]
    )
    assert report.outcomes[0].status == "fail"
    assert report.outcomes[0].reason == "pattern_not_found"


def test_p0_4_delta_regex_never_rescued_by_workspace_with_empty_delta_state(
    tmp_path: Path,
):
    sidecar, _ = _load_modules()
    run_dir = tmp_path / "run"
    _write(
        run_dir / "W1" / "delta_state.json",
        json.dumps({"files": {}, "deleted_files": []}),
    )
    _write(run_dir / "W1" / "delta.patch", "")
    _write(
        run_dir / "W1" / "workspace" / "src" / "app.ts",
        "const drawer = 1;\n",
    )
    check = sidecar.RegisteredSubcheck(
        check_id="drawer_text",
        kind="delta_regex_in_changed_files",
        pattern=r"drawer",
    )
    report = sidecar.evaluate_progress_rate_sidecar(
        task_id="T-EMPTY-DELTA", run_dir=run_dir, registered_checks=[check]
    )
    assert report.outcomes[0].status == "fail"
    assert report.outcomes[0].reason == "pattern_not_found"


@pytest.mark.parametrize(
    "verdict_extra",
    (
        {},
        {"prohibition_violated": False},
    ),
)
def test_p0_4_prohibition_count_vetoes_eligibility(
    verdict_extra: dict[str, Any], tmp_path: Path
):
    sidecar, _ = _load_modules()
    run_dir = tmp_path / "run"
    verdict = {
        "binary_completed": True,
        "completed": True,
        "failure_category": "none",
        "prohibition_violation_count": 1,
        **verdict_extra,
    }
    _write(run_dir / "J" / "verdict.json", json.dumps(verdict))
    checks = [
        sidecar.RegisteredSubcheck(check_id=f"check_{idx}") for idx in range(1, 5)
    ]
    report = sidecar.evaluate_progress_rate_sidecar(
        task_id="T-VETO",
        run_dir=run_dir,
        registered_checks=checks,
        observed_results={f"check_{idx}": "pass" for idx in range(1, 5)},
    )
    assert report.subcheck_progress_rate == pytest.approx(1.0)
    assert report.prohibition_violation_count == 1
    assert report.prohibition_violated is True
    assert report.overall_eligible is False


def test_p0_4_t0226_trivial_response_fails_substantive_checks(tmp_path: Path):
    _, dsh = _load_modules()
    run_dir = tmp_path / "run"
    _build_sealed_run(
        run_dir,
        files={},
        patch="",
        final_response="memory node\n",
        verdict=_verdict(binary_completed=False),
    )
    before = _snapshot_tree(tmp_path)

    report = dsh.evaluate_dsh_dev12_progress(
        "T0226_rbtree-lab", run_dir, run_id="trivial"
    )

    assert _snapshot_tree(tmp_path) == before
    by_id = {outcome.check_id: outcome for outcome in report.outcomes}
    assert by_id["t0226_no_file_edits"].status == "pass"
    assert by_id["t0226_substantive_length"].status == "fail"
    assert by_id["t0226_memory_ownership_review"].status == "fail"
    assert by_id["t0226_delete_overwrite_review"].status == "fail"
    assert report.subcheck_progress_rate == pytest.approx(0.25)
    assert report.subcheck_progress_rate < 0.50


def test_p0_4_t0355_null_field_json_fails_tightened_regex_checks(
    tmp_path: Path,
):
    _, dsh = _load_modules()
    run_dir = tmp_path / "run"
    payload = '[{"deviceKey": null, "logicDescriptions": null}]\n'
    _build_sealed_run(
        run_dir,
        files={STATIONPEDIA_OUTPUT: payload},
        patch=(
            "--- /dev/null\n+++ b/"
            f"{STATIONPEDIA_OUTPUT}\n+{payload.strip()}\n"
        ),
        final_response="Done.\n",
        verdict=_verdict(binary_completed=False),
    )
    before = _snapshot_tree(tmp_path)

    report = dsh.evaluate_dsh_dev12_progress(
        "T0355_stationpedia", run_dir, run_id="nulls"
    )

    assert _snapshot_tree(tmp_path) == before
    by_id = {outcome.check_id: outcome for outcome in report.outcomes}
    assert by_id["t0355_output_json_exists"].status == "pass"
    assert by_id["t0355_output_json_valid"].status == "pass"
    assert by_id["t0355_has_device_keys"].status == "fail"
    assert by_id["t0355_has_logic_descriptions"].status == "fail"
    assert report.passed_count == 2
    assert report.subcheck_progress_rate == pytest.approx(0.50)
