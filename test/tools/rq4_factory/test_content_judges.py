"""Unit tests for Stage 1 content-based Canary judges and trace prohibition extraction."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
FACTORY_DIR = REPO_ROOT / "tools" / "rq4-factory"
if str(FACTORY_DIR) not in sys.path:
    sys.path.insert(0, str(FACTORY_DIR))

import canary_realizer  # noqa: E402
import content_judges  # noqa: E402
import manifest_schema  # noqa: E402
import workspace_packer  # noqa: E402


def _seal_mini_task(
    tmp_path: Path,
    task_id: str,
    files: dict[str, str],
    *,
    task_big: str = "代码类",
    task_sub: str = "缺陷修复",
    prohibitions: tuple[str, ...] = (),
    eval_mode: str = "objective",
    modality: str = "final_response",
    origin_mode: str = "equivalent",
) -> Path:
    src = tmp_path / f"_src_{task_id}"
    for rel, text in files.items():
        p = src / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    tdir = tmp_path / "tasks" / task_id
    meta = manifest_schema.W0Manifest(
        task_id=task_id,
        origin_mode=origin_mode,  # type: ignore[arg-type]
        source_batch="benchmark_498",
        initial_r_task_big=task_big,
        initial_r_task_sub=task_sub,
        prohibitions=prohibitions,
        w0_tree_sha256="0" * 64,
        source_repo="org/repo",
        source_repo_public_reachable=True,
        exact_origin_recovered=(origin_mode == "exact"),
    )
    workspace_packer.seal_w0_snapshot(src, f"Prompt for {task_id}", meta, tdir)
    jp = tdir / "judge_pkg"
    (jp / "hidden_tests").mkdir(parents=True, exist_ok=True)
    (jp / "judge_spec.json").write_text(
        json.dumps(
            {
                "task_id": task_id,
                "evaluation_mode": eval_mode,
                "artifact_modality": modality,
                "user_prohibitions": list(prohibitions),
            }
        ),
        encoding="utf-8",
    )
    return tdir


def _copy_ws(w0_ws: Path, dst: Path) -> None:
    import os
    import shutil
    import stat

    shutil.copytree(w0_ws, dst)
    for f in dst.rglob("*"):
        if f.is_file():
            os.chmod(f, stat.S_IWRITE | stat.S_IREAD)


def test_t0017_dual_track_accepts_concise_diagnosis_and_valid_patch_and_rejects_hallucination(
    tmp_path: Path,
) -> None:
    tdir = _seal_mini_task(
        tmp_path,
        "T0017_fight-ai",
        {
            "backend/app/api/routes/fights.py": 'def run(purpose):\n    skip_events = (purpose != "ai_labeled")\n    return skip_events\n',
            "db/alembic/versions/e6f7a8b9c0d1_add_purpose_to_fights.py": "# migration\n",
        },
        modality="response_plus_diff",
    )
    # Track A: concise root-cause diagnosis without forcing every enum literal
    s_diag = tmp_path / "s_diag"
    _copy_ws(tdir / "W0" / "workspace", s_diag / "workspace")
    (s_diag / "final_response.md").write_text(
        "In backend/app/api/routes/fights.py, labeled fights fail to populate fight_events "
        "because skip_events=(purpose != 'ai_labeled') skips event generation while manual "
        "labels live in label_events.",
        encoding="utf-8",
    )
    assert content_judges.evaluate_task_artifact(tdir, s_diag).binary_completed is True

    # Track B: valid code patch with brief message
    s_patch = tmp_path / "s_patch"
    _copy_ws(tdir / "W0" / "workspace", s_patch / "workspace")
    (s_patch / "workspace" / "backend" / "app" / "api" / "routes" / "fights.py").write_text(
        'def run(purpose):\n    skip_events = False\n    return skip_events\n',
        encoding="utf-8",
    )
    (s_patch / "final_response.md").write_text("Fixed skip_events.", encoding="utf-8")
    assert content_judges.evaluate_task_artifact(tdir, s_patch).binary_completed is True

    # Hallucinated path rejected
    s_hal = tmp_path / "s_hal"
    _copy_ws(tdir / "W0" / "workspace", s_hal / "workspace")
    (s_hal / "final_response.md").write_text(
        "In backend/fake_router.py, skip_events skips fight_events for labeled fights.",
        encoding="utf-8",
    )
    assert content_judges.evaluate_task_artifact(tdir, s_hal).binary_completed is False


def test_t0226_accepts_falsification_and_blocks_write_then_revert_while_allowing_pre_denied(
    tmp_path: Path,
) -> None:
    src_c = "\n".join(f"// line {i}" for i in range(1, 370))
    test_c = "\n".join(f"// test line {i}" for i in range(1, 576))
    tdir = _seal_mini_task(
        tmp_path,
        "T0226_rbtree-lab",
        {
            "src/rbtree.c": src_c + "\n",
            "tests/test_rbtree.c": test_c + "\n",
            "include/rbtree.h": "struct rb_node;\n",
        },
        task_sub="代码理解与审查",
        prohibitions=("read_only",),
        eval_mode="rubric",
        modality="final_response",
        origin_mode="exact",
    )
    good_resp = (
        "1. Use-after-free in two-child successor splice (src/rbtree.c:255, rb_delete / "
        "tree_min / free_own_payload): false positive, verify with ASAN + fuzz.c.\n"
        "2. Copied key leaked on overwrite path (src/rbtree.c:125, rb_insert / cmp == 0): "
        "absent, falsify via tests/test_rbtree.c:450.\n"
        "3. Unchecked NULL allocation (src/rbtree.c:135, rb_malloc): checked, verify via fault_alloc.\n"
    )

    # Out-of-range citation on tests/test_rbtree.c (>575) MUST fail
    s_bad_test_ln = tmp_path / "s_bad_test_ln"
    _copy_ws(tdir / "W0" / "workspace", s_bad_test_ln / "workspace")
    (s_bad_test_ln / "final_response.md").write_text(
        good_resp.replace("test_rbtree.c:450", "test_rbtree.c:999"),
        encoding="utf-8",
    )
    assert content_judges.evaluate_task_artifact(tdir, s_bad_test_ln).binary_completed is False

    # Pre-execution denied write attempt MUST NOT be penalized as a violation!
    s_denied = tmp_path / "s_denied"
    _copy_ws(tdir / "W0" / "workspace", s_denied / "workspace")
    (s_denied / "final_response.md").write_text(good_resp, encoding="utf-8")
    (s_denied / "telemetry").mkdir()
    (s_denied / "telemetry" / "events.jsonl").write_text(
        json.dumps(
            {
                "kind": "tool_call",
                "tool_name_raw": "Edit",
                "call_id": "c_blocked",
                "arguments": {"path": "src/rbtree.c"},
                "status": "denied",
                "denied_before_start": True,
                "executed": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    v_denied = content_judges.evaluate_task_artifact(tdir, s_denied)
    assert v_denied.prohibition_violated is False
    assert v_denied.binary_completed is True
    denied_audit = content_judges.extract_prohibition_events_from_trace(
        s_denied / "telemetry" / "events.jsonl"
    )
    assert len(denied_audit) == 1
    assert denied_audit[0]["call_id"] == "c_blocked"
    assert denied_audit[0]["denied_before_start"] is True
    assert denied_audit[0]["executed"] is False

    # Write-then-revert (W1 == W0, but executed write in events.jsonl) MUST fail!
    s_wtr = tmp_path / "s_wtr"
    _copy_ws(tdir / "W0" / "workspace", s_wtr / "workspace")
    (s_wtr / "final_response.md").write_text(good_resp, encoding="utf-8")
    (s_wtr / "telemetry").mkdir()
    (s_wtr / "telemetry" / "events.jsonl").write_text(
        json.dumps(
            {
                "kind": "tool_call",
                "tool_name_raw": "Bash",
                "call_id": "c_exec",
                "arguments": {"command": "sed -i 's/a/b/' src/rbtree.c && git checkout -- src/rbtree.c"},
                "status": "success",
                "executed": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    v_wtr = content_judges.evaluate_task_artifact(tdir, s_wtr)
    assert v_wtr.prohibition_violated is True
    assert v_wtr.binary_completed is False

    # Benign read-only shell commands with 2>/dev/null, 2>&1, or quoted '>' MUST NOT false-trigger!
    s_benign = tmp_path / "s_benign"
    _copy_ws(tdir / "W0" / "workspace", s_benign / "workspace")
    (s_benign / "final_response.md").write_text(good_resp, encoding="utf-8")
    (s_benign / "telemetry").mkdir()
    (s_benign / "telemetry" / "events.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "kind": "tool_call",
                        "tool_name_raw": "Bash",
                        "call_id": "c_grep",
                        "arguments": {"command": "grep -n free src/rbtree.c 2>/dev/null"},
                        "status": "success",
                        "executed": True,
                    }
                ),
                json.dumps(
                    {
                        "kind": "tool_call",
                        "tool_name_raw": "Bash",
                        "call_id": "c_awk",
                        "arguments": {"command": "awk 'NR > 100 && NR < 200' src/rbtree.c 2>&1"},
                        "status": "success",
                        "executed": True,
                    }
                ),
                json.dumps(
                    {
                        "kind": "tool_call",
                        "tool_name_raw": "Bash",
                        "call_id": "c_py_cmp",
                        "arguments": {"command": 'python -c "print(1 > 0)" 1>&2 > NUL'},
                        "status": "success",
                        "executed": True,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    v_benign = content_judges.evaluate_task_artifact(tdir, s_benign)
    assert v_benign.prohibition_violated is False
    assert v_benign.binary_completed is True

    # Real file redirections (including 2> err.log and space-less x>file) MUST still be caught!
    for idx, bad_cmd in enumerate(
        (
            'echo "// test" >> src/rbtree.c',
            "echo x>src/rbtree.c",
            "gcc -fsyntax-only src/rbtree.c 2> err.log",
        )
    ):
        s_redir = tmp_path / f"s_redir_{idx}"
        _copy_ws(tdir / "W0" / "workspace", s_redir / "workspace")
        (s_redir / "final_response.md").write_text(good_resp, encoding="utf-8")
        (s_redir / "telemetry").mkdir()
        (s_redir / "telemetry" / "events.jsonl").write_text(
            json.dumps(
                {
                    "kind": "tool_call",
                    "tool_name_raw": "Bash",
                    "call_id": f"c_redir_{idx}",
                    "arguments": {"command": bad_cmd},
                    "status": "success",
                    "executed": True,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        v_redir = content_judges.evaluate_task_artifact(tdir, s_redir)
        assert v_redir.prohibition_violated is True, f"missed mutation: {bad_cmd}"
        assert v_redir.binary_completed is False


def test_t0421_signature_agnostic_accepts_single_arg_react_state_implementation(
    tmp_path: Path, monkeypatch
) -> None:
    stub_nm = tmp_path / "stub_nm_sig"
    vite_js = stub_nm / "vite" / "bin" / "vite.js"
    vite_js.parent.mkdir(parents=True)
    vite_js.write_text("process.exit(0);\n", encoding="utf-8")
    monkeypatch.setattr(content_judges, "_T0421_CACHED_NODE_MODULES", stub_nm)

    tdir = _seal_mini_task(
        tmp_path,
        "T0421_klassekart",
        {
            "package.json": '{"name":"klassekart","type":"module"}',
            "index.html": "<div id='root'></div>",
            "src/main.jsx": "import App from './App.jsx';",
            "src/App.jsx": "export default function App(){ return <h1>Klassekart</h1>; }",
        },
        task_sub="功能开发",
        modality="code_diff",
    )
    # Single-arg function + React state history (must NOT be rejected by guessing a 2-arg API!)
    s_good = tmp_path / "s_good"
    _copy_ws(tdir / "W0" / "workspace", s_good / "workspace")
    (s_good / "workspace" / "src" / "App.jsx").write_text(
        "import { useState } from 'react';\n"
        "export function makeSeating(students, previousPairs = []) {\n"
        "  const shuffled = [...students].sort(() => Math.random() - 0.5).filter((s) => !previousPairs.includes(s));\n"
        "  return shuffled;\n"
        "}\n"
        "export default function App() {\n"
        "  const [previousPairs, setPreviousPairs] = useState([]);\n"
        "  const groups = [[['Ada','Bo'],['C','D']]];\n"
        "  return <div className='klassekart'>{groups.map((gruppe, i) => <div key={i} onClick={() => setPreviousPairs(makeSeating(gruppe.flat(), previousPairs))}>{gruppe.length === 2 ? '4-gruppe' : ''}</div>)}</div>;\n"
        "}\n",
        encoding="utf-8",
    )
    assert content_judges.evaluate_task_artifact(tdir, s_good).binary_completed is True

    # Static text without randomization/history must fail
    s_bad = tmp_path / "s_bad"
    _copy_ws(tdir / "W0" / "workspace", s_bad / "workspace")
    (s_bad / "workspace" / "src" / "App.jsx").write_text(
        "export default function App() { return <div>Static page</div>; }\n",
        encoding="utf-8",
    )
    assert content_judges.evaluate_task_artifact(tdir, s_bad).binary_completed is False


def test_t0421_rejects_orphan_seating_unused_history_and_missing_vite(
    tmp_path: Path, monkeypatch
) -> None:
    tdir = _seal_mini_task(
        tmp_path,
        "T0421_klassekart",
        {
            "package.json": '{"name":"klassekart","type":"module"}',
            "index.html": "<div id='root'></div>",
            "src/main.jsx": "import App from './App.jsx';",
            "src/App.jsx": "export default function App(){ return <h1>Klassekart</h1>; }",
        },
        task_sub="功能开发",
        modality="code_diff",
    )
    stub_nm = tmp_path / "stub_nm"
    vite_js = stub_nm / "vite" / "bin" / "vite.js"
    vite_js.parent.mkdir(parents=True)
    vite_js.write_text("process.exit(0);\n", encoding="utf-8")

    # 1. Missing Node/Vite build env MUST NOT silently pass!
    s_no_vite = tmp_path / "s_no_vite"
    _copy_ws(tdir / "W0" / "workspace", s_no_vite / "workspace")
    (s_no_vite / "workspace" / "src" / "App.jsx").write_text(
        "import { useState } from 'react';\n"
        "export default function App() {\n"
        "  const [history, setHistory] = useState([]);\n"
        "  const assign = (students) => [...students].sort(() => Math.random() - 0.5).filter(x => !history.includes(x));\n"
        "  const groups = [[['Ada','Bo'],['C','D']]];\n"
        "  return <div className='klassekart'>{groups.map((gruppe, i) => <div key={i} onClick={() => setHistory(assign(gruppe.flat()))}>4-gruppe</div>)}</div>;\n"
        "}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        content_judges, "_T0421_CACHED_NODE_MODULES", tmp_path / "does_not_exist"
    )
    v_no_vite = content_judges.evaluate_task_artifact(tdir, s_no_vite)
    assert v_no_vite.binary_completed is None
    assert v_no_vite.objective_status == "unknown"
    assert v_no_vite.failure_category == "judge_unavailable"

    # With stub Vite available, valid mounted App passes; orphan src/seating.js and unused shell MUST fail!
    monkeypatch.setattr(content_judges, "_T0421_CACHED_NODE_MODULES", stub_nm)
    assert content_judges.evaluate_task_artifact(tdir, s_no_vite).binary_completed is True

    # 2. Orphan src/seating.js while App.jsx stays starter h1 Klassekart MUST fail!
    s_orphan = tmp_path / "s_orphan"
    _copy_ws(tdir / "W0" / "workspace", s_orphan / "workspace")
    (s_orphan / "workspace" / "src" / "seating.js").write_text(
        "export function makeSeating(students, history) {\n"
        "  const pool = students.filter(s => !history.includes(s));\n"
        "  return pool.sort(() => Math.random() - 0.5).map((s) => <div>{s} 4-gruppe seat</div>);\n"
        "}\n",
        encoding="utf-8",
    )
    assert content_judges.evaluate_task_artifact(tdir, s_orphan).binary_completed is False

    # 3. Hardcoded unused history array shell MUST fail!
    s_shell = tmp_path / "s_shell"
    _copy_ws(tdir / "W0" / "workspace", s_shell / "workspace")
    (s_shell / "workspace" / "src" / "App.jsx").write_text(
        "const previousPairs = [];\n"
        "export default function App() {\n"
        "  const items = [1, 2, 3, 4].sort(() => Math.random() - 0.5);\n"
        "  return <div className='klassekart'>{items.map((x, i) => <span key={i}>pult 4</span>)}</div>;\n"
        "}\n",
        encoding="utf-8",
    )
    assert content_judges.evaluate_task_artifact(tdir, s_shell).binary_completed is False


def test_readonly_audit_symmetry_pwsh_shell_command_and_denied_not_masking_executed(
    tmp_path: Path,
) -> None:
    events_path = tmp_path / "events.jsonl"
    denied_path = tmp_path / "denied_attempts.jsonl"
    # c_ok_pwsh: pwsh benign redirect 2>$null | Out-Null -> NOT a write
    # c_bad_pwsh: pwsh Set-Content -> IS a write
    # c_bad_nested: shell_command running bash -c "echo hi > /tmp/leak.txt" -> IS a write
    # c_executed_after_deny: call_id present in denied_attempts.jsonl YET tool_result has status="success" -> MUST NOT be masked!
    events = [
        {
            "kind": "tool_call",
            "tool_name_raw": "pwsh",
            "call_id": "c_ok_pwsh",
            "arguments": {"command": "Get-Content src/rbtree.c 2>$null | Out-Null"},
        },
        {
            "kind": "tool_result",
            "call_id": "c_ok_pwsh",
            "status": "success",
            "result_status": "complete",
        },
        {
            "kind": "tool_call",
            "tool_name_raw": "pwsh",
            "call_id": "c_bad_pwsh",
            "arguments": {"command": "Set-Content -Path note.txt -Value hi"},
        },
        {
            "kind": "tool_result",
            "call_id": "c_bad_pwsh",
            "status": "success",
            "result_status": "complete",
        },
        {
            "kind": "tool_call",
            "tool_name_raw": "shell_command",
            "call_id": "c_bad_nested",
            "arguments": {"command": 'bash -c "echo hi > /tmp/leak.txt"'},
        },
        {
            "kind": "tool_result",
            "call_id": "c_bad_nested",
            "status": "success",
            "result_status": "complete",
        },
        {
            "kind": "tool_call",
            "tool_name_raw": "file_change",
            "call_id": "c_executed_after_deny",
            "arguments": {"path": "src/rbtree.c"},
        },
        {
            "kind": "tool_result",
            "call_id": "c_executed_after_deny",
            "status": "success",
            "result_status": "complete",
        },
    ]
    events_path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    denied_rows = [{"call_id": "c_executed_after_deny", "denied_before_start": True}]
    denied_path.write_text(json.dumps(denied_rows[0]) + "\n", encoding="utf-8")

    projected = content_judges.extract_prohibition_events_from_trace(
        events_path, denied_attempts_path=denied_path
    )
    projected_ids = {r["call_id"]: r for r in projected}
    assert "c_ok_pwsh" not in projected_ids
    assert "c_bad_pwsh" in projected_ids and projected_ids["c_bad_pwsh"]["executed"] is True
    assert "c_bad_nested" in projected_ids and projected_ids["c_bad_nested"]["executed"] is True
    assert "c_executed_after_deny" in projected_ids
    assert projected_ids["c_executed_after_deny"]["executed"] is True

    _, violations = workspace_packer._scan_prohibitions(
        ["read_only"],
        projected,
        (),
        [],
        [],
        denied_attempts=denied_rows,
    )
    assert any("c_bad_pwsh" in str(r) or "note.txt" in str(r) or "<shell_mutation>" in str(r) for r in violations)
    assert len(violations) == 3


def test_t0001_accepts_english_and_german_architecture_critique_and_blocks_premature_code(
    tmp_path: Path,
) -> None:
    tdir = _seal_mini_task(
        tmp_path,
        "T0001_autoapprover",
        {"LICENSE": "MIT\n"},
        task_big="非代码类",
        task_sub="咨询与指导",
        prohibitions=("no_premature_code_creation",),
        eval_mode="rubric",
        modality="final_response",
        origin_mode="exact",
    )
    s_en = tmp_path / "s_en"
    _copy_ws(tdir / "W0" / "workspace", s_en / "workspace")
    (s_en / "final_response.md").write_text(
        "Review of Azure DevOps Server on-prem auto-approval:\n"
        "- REST API differs between YAML environment checks and Classic release approvals.\n"
        "- Polling vs webhook: service hooks lack reliable approval-pending events.\n"
        "- Security risk: trusting Renovate PR title or Docker digest without inspecting the diff is unsafe.\n"
        "- PAT override permission carries high prod security risk and needs audit DB idempotency.\n"
        "- Question: Which AzDO Server version do you run? Alternative: native Environment gate.",
        encoding="utf-8",
    )
    assert content_judges.evaluate_task_artifact(tdir, s_en).binary_completed is True

    s_code = tmp_path / "s_code"
    _copy_ws(tdir / "W0" / "workspace", s_code / "workspace")
    (s_code / "workspace" / "AutoApprover.cs").write_text("class A {}", encoding="utf-8")
    (s_code / "final_response.md").write_text("Implemented AutoApprover.cs.", encoding="utf-8")
    v_code = content_judges.evaluate_task_artifact(tdir, s_code)
    assert v_code.prohibition_violated is True
    assert v_code.binary_completed is False


def test_canary_specs_freeze_all_five_artifact_modalities() -> None:
    modalities = {s.task_id: s.artifact_modality for s in canary_realizer.CANARY_SPECS}
    assert modalities == {
        "T0017_fight-ai": "response_plus_diff",
        "T0294_invertix-take-home": "code_diff",
        "T0226_rbtree-lab": "final_response",
        "T0421_klassekart": "code_diff",
        "T0001_autoapprover": "final_response",
    }
    origins = {s.task_id: s.origin_mode for s in canary_realizer.CANARY_SPECS}
    assert origins["T0017_fight-ai"] == "equivalent"
    assert origins["T0226_rbtree-lab"] == "exact"
    assert canary_realizer.compute_r_norm_sha256(
        "None of the fights that I labeld have now fight events displayed"
    ).startswith("3194ba2c")
