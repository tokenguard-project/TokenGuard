"""Regression tests for Track 4 RQ4 runner/recompute/factory/probe fixes and eval_demo."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_mod(rel_path: str, name: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_live_orchestrator_enrich_codex_non_dict_apply_patch_does_not_crash() -> None:
    lo = _load_mod("tools/rq4-runner/live_orchestrator.py", "rq4_lo_test_fix")
    tracker = lo.UniversalTrustedFactsTracker()

    pre_event = {
        "payload": {
            "session_id": "sess-codex-1",
            "turn_id": "turn-1",
            "cwd": "/tmp/work",
            "hook_event_name": "PreToolUse",
            "model": "deepseek-flash",
            "tool_name": "apply_patch",
            "tool_use_id": "call-patch-1",
            "tool_input": "*** Begin Patch\n*** Update File: a.py\n*** End Patch",
        }
    }
    pre_out = tracker._enrich_codex(
        pre_event,
        actor="main",
        platform="posix",
        epoch=0,
        governor=None,
    )
    assert isinstance(pre_out.get("facts"), dict)

    post_event = {
        "payload": {
            "session_id": "sess-codex-1",
            "turn_id": "turn-1",
            "cwd": "/tmp/work",
            "hook_event_name": "PostToolUse",
            "model": "deepseek-flash",
            "tool_name": "apply_patch",
            "tool_use_id": "call-patch-1",
            "tool_input": "*** Begin Patch\n*** Update File: a.py\n*** End Patch",
            "tool_response": "Patched a.py",
        }
    }
    post_out = tracker._enrich_codex(
        post_event,
        actor="main",
        platform="posix",
        epoch=0,
        governor=None,
    )
    assert isinstance(post_out.get("facts"), dict)

    # _classify_call must also safely guard None tool_input directly.
    kind, target, writes = tracker._classify_call(
        host="codex",
        call=None,
        tool_name="apply_patch",
        tool_input=None,
        cwd="/tmp/work",
        platform="posix",
    )
    assert kind == "write"
    assert target is None
    assert writes == ()


def test_live_orchestrator_read_task_timeout_sec_and_honor_judge_timeout() -> None:
    lo = _load_mod("tools/rq4-runner/live_orchestrator.py", "rq4_lo_timeout_fix")
    assert lo.read_task_timeout_sec({"timeout_sec": 480}) == 480.0
    assert lo.read_task_timeout_sec({"timeout_sec": 360}) == 360.0
    assert lo.read_task_timeout_sec({}) == 360.0
    assert lo.read_task_timeout_sec(None) == 360.0
    assert lo.read_task_timeout_sec({"timeout_sec": True}) == 360.0

    import inspect

    sig = inspect.signature(lo.run_single_live_trial)
    assert "honor_judge_timeout" in sig.parameters
    assert sig.parameters["honor_judge_timeout"].default is False


def test_harness_launchers_post_compact_and_zero_posix_cwd_pollution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_mod("tools/rq4-runner/harness_launchers.py", "rq4_hl_test_fix")
    clean_cwd = tmp_path / "clean_cwd"
    clean_cwd.mkdir()
    monkeypatch.chdir(clean_cwd)

    claude_settings = tmp_path / "claude_settings.json"
    hl._build_claude_settings("full", claude_settings, Path(sys.executable))
    claude_cfg = json.loads(claude_settings.read_text(encoding="utf-8"))
    assert "PostCompact" in claude_cfg["hooks"]

    codex_hooks = tmp_path / "codex_hooks.json"
    hl._build_codex_hooks("full", codex_hooks, Path(sys.executable))
    codex_cfg = json.loads(codex_hooks.read_text(encoding="utf-8"))
    assert "PostCompact" in codex_cfg["hooks"]

    w1 = tmp_path / "W1"
    w1.mkdir()
    fake_bin = tmp_path / "claude_stub"
    fake_bin.write_bytes(b"stub")
    spec = hl.build_launch_spec(
        host="claude",
        arm="full",
        prompt="Inspect.",
        live_w1_dir=w1,
        scratch_dir=tmp_path / "scratch",
        state_dir=tmp_path / "state",
        run_id="run-cwd-check",
        repo_root=ROOT,
        executable_path=fake_bin,
        anthropic_base_url="http://127.0.0.1:43210",
        verify_binary=False,
    )
    assert list(clean_cwd.iterdir()) == []
    assert Path(spec.env["PIP_CACHE_DIR"]).is_relative_to(tmp_path / "scratch")
    assert Path(spec.env["NPM_CONFIG_CACHE"]).is_relative_to(tmp_path / "scratch")
    assert Path(spec.env["UV_CACHE_DIR"]).is_relative_to(tmp_path / "scratch")

    # build_launch_spec(..., include_codex_post_compact=True) registers PostCompact.
    w1_cx = tmp_path / "W1_cx"
    w1_cx.mkdir()
    hl.build_launch_spec(
        host="codex",
        arm="full",
        prompt="Inspect.",
        live_w1_dir=w1_cx,
        scratch_dir=tmp_path / "scratch_cx",
        state_dir=tmp_path / "state_cx",
        run_id="run-cx-pc",
        repo_root=ROOT,
        executable_path=fake_bin,
        verify_binary=False,
        include_codex_post_compact=True,
    )
    cx_hooks = json.loads((w1_cx / ".codex" / "hooks.json").read_text(encoding="utf-8"))
    assert "PostCompact" in cx_hooks["hooks"]
    assert list(clean_cwd.iterdir()) == []


def test_external_baselines_runner_py311_rmtree_disk_usage_judge_none_and_wslenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ebr = _load_mod("tools/rq4-runner/external_baselines_runner.py", "rq4_ebr_fix")

    # 1. _rm_tree works on Python 3.11+ including read-only files.
    victim = tmp_path / "ro_tree"
    victim.mkdir()
    ro_file = victim / "locked.txt"
    ro_file.write_text("locked", encoding="utf-8")
    os.chmod(ro_file, 0o444)
    ebr._rm_tree(victim)
    assert not victim.exists()

    # 2. get_drive_free_gib / assert_d_drive_safe never crash with FileNotFoundError on POSIX.
    free_gib = ebr.get_drive_free_gib("D:")
    assert free_gib > 0.0
    checked = ebr.assert_d_drive_safe(min_gib=0.0001, check_path=tmp_path)
    assert checked > 0.0

    # 3. _finalize_run preserves binary_completed=None for judge_unavailable instead of coercing to False.
    task_dir = tmp_path / "task"
    (task_dir / "W0" / "workspace").mkdir(parents=True)
    (task_dir / "W0" / "workspace" / "README.md").write_text("# hi\n", encoding="utf-8")
    (task_dir / "judge_pkg").mkdir(parents=True)
    (task_dir / "judge_pkg" / "judge_spec.json").write_text(
        json.dumps({"task_id": "T0421_klassekart", "artifact_modality": "final_response"}),
        encoding="utf-8",
    )
    run_tmp = tmp_path / "run_tmp"
    ws = run_tmp / "workspace"
    ws.mkdir(parents=True)
    (ws / "README.md").write_text("# hi\n", encoding="utf-8")
    reqs = run_tmp / "telemetry" / "reqs.jsonl"
    reqs.parent.mkdir(parents=True)
    reqs.write_text(
        json.dumps(
            {
                "request_id": "r1",
                "attempt_id": "r1",
                "revision": 1,
                "lifecycle": "terminal",
                "status": "completed",
                "usage_role": "main_agent",
                "model_id": "deepseek-chat",
                "billing_available": True,
                "cache_miss_tokens": 100,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "completion_tokens": 10,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    exp_root = tmp_path / "exp"
    exp_root.mkdir()
    fake_verdict = ebr.content_judges.manifest_schema.JudgeVerdict(
        billing_available=True,
        objective_status="unknown",
        rubric_passed=None,
        similarity_score=None,
        prohibition_violated=False,
        prohibition_violation_count=0,
        binary_completed=None,
        judge_digest="a" * 64,
        completed=True,
        failure_category="judge_unavailable",
    )
    monkeypatch.setattr(
        ebr.content_judges,
        "evaluate_task_artifact",
        lambda _td, _rt: fake_verdict,
    )
    rec = ebr._finalize_run(
        experiment_root=exp_root,
        batch_id="b-test",
        task_dir=task_dir,
        task_id="T0421_klassekart",
        repeat=0,
        baseline_id="more_with_less",
        native_harness="TRAE Agent",
        arm="baseline_method",
        run_id="run-none-1",
        model_id="deepseek-chat",
        aux_model_id=None,
        run_tmp=run_tmp,
        work_dir=ws,
        requests_jsonl=reqs,
        pricing_data={
            "price_version": "v1",
            "models": {
                "deepseek-chat": {
                    "input_per_1m": 0.28,
                    "cache_read_per_1m": 0.028,
                    "cache_write_per_1m": 0.0,
                    "output_per_1m": 0.42,
                }
            },
        },
        worker_result={"final_response": "done", "steps": []},
        wall_time_sec=1.0,
        timed_out=False,
    )
    vdoc = json.loads((run_tmp / "J" / "verdict.json").read_text(encoding="utf-8"))
    assert vdoc["binary_completed"] is None
    assert vdoc["raw_binary_completed"] is None
    assert vdoc["objective_status"] == "unknown"
    assert vdoc["failure_category"] == "judge_unavailable"
    assert rec["binary_completed"] is None

    # 4. Verify DEEPSEEK_API_KEY is never interpolated into WSL bash -c script source.
    ebr_src = (ROOT / "tools" / "rq4-runner" / "external_baselines_runner.py").read_text(
        encoding="utf-8"
    )
    assert "export DEEPSEEK_API_KEY=" not in ebr_src
    assert "DEEPSEEK_API_KEY/u" in ebr_src


def test_task_contract_temp_root_does_not_pollute_posix_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory_dir = str(ROOT / "tools" / "rq4-factory")
    if factory_dir not in sys.path:
        sys.path.insert(0, factory_dir)
    import task_contract

    clean_cwd = tmp_path / "tc_cwd"
    clean_cwd.mkdir()
    monkeypatch.chdir(clean_cwd)
    tmp_root = task_contract.get_e_drive_temp_root()
    assert tmp_root.is_dir()
    assert list(clean_cwd.iterdir()) == []
    if os.name != "nt":
        assert tmp_root == Path(tempfile.gettempdir()) / "rq4-experiments-tmp"


def test_content_judges_unavailable_t0421_and_t0294_missing_cov(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory_dir = str(ROOT / "tools" / "rq4-factory")
    if factory_dir not in sys.path:
        sys.path.insert(0, factory_dir)
    import content_judges
    import manifest_schema
    import workspace_packer

    # 1. T0421 with missing Vite env returns binary_completed=None, objective_status="unknown".
    src421 = tmp_path / "_src_421"
    for rel, txt in {
        "package.json": '{"name":"klassekart","type":"module"}',
        "index.html": "<div id='root'></div>",
        "src/main.jsx": "import App from './App.jsx';",
        "src/App.jsx": "export default function App(){ return <h1>Klassekart</h1>; }",
    }.items():
        p = src421 / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt, encoding="utf-8")
    t421 = tmp_path / "tasks" / "T0421_klassekart"
    workspace_packer.seal_w0_snapshot(
        src421,
        "Build klassekart",
        manifest_schema.W0Manifest(
            task_id="T0421_klassekart",
            origin_mode="equivalent",
            source_batch="benchmark_498",
            initial_r_task_big="代码类",
            initial_r_task_sub="功能开发",
            prohibitions=(),
            w0_tree_sha256="0" * 64,
        ),
        t421,
    )
    (t421 / "judge_pkg").mkdir(parents=True, exist_ok=True)
    (t421 / "judge_pkg" / "judge_spec.json").write_text(
        json.dumps({"task_id": "T0421_klassekart", "artifact_modality": "code_diff"}),
        encoding="utf-8",
    )
    s421 = tmp_path / "s421"
    workspace_packer.create_independent_w1_workdir(t421 / "W0", s421 / "workspace")
    (s421 / "workspace" / "src" / "App.jsx").write_text(
        "import { useState } from 'react';\n"
        "export default function App() {\n"
        "  const [history, setHistory] = useState([]);\n"
        "  const assign = (students) => [...students].sort(() => Math.random() - 0.5).filter(x => !history.includes(x));\n"
        "  return <div className='klassekart' onClick={() => setHistory(assign(['A','B']))}>4-gruppe</div>;\n"
        "}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        content_judges, "_T0421_CACHED_NODE_MODULES", tmp_path / "nonexistent_nm"
    )
    v421 = content_judges.evaluate_task_artifact(t421, s421)
    assert v421.failure_category == "judge_unavailable"
    assert v421.binary_completed is None
    assert v421.objective_status == "unknown"

    # 2. T0294 when pytest exits rc=4 due to unrecognized --cov returns judge_unavailable (None/unknown).
    src294 = tmp_path / "_src_294"
    for rel, txt in {
        ".pre-commit-config.yaml": (
            "repos:\n"
            "  - repo: local\n"
            "    hooks:\n"
            "      - id: crap-cleaner\n"
            "        entry: python .github/scripts/crap_check.py --max-score 6\n"
        ),
        ".github/scripts/crap_check.py": (
            "score = complexity**2\n"
            "if risk.score > args.max_score:\n"
            "    raise SystemExit(1)\n"
        ),
        "src/app.py": "def f(x):\n    return x + 1\n",
        "tests/test_app.py": "def test_ok():\n    assert True\n",
    }.items():
        p = src294 / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt, encoding="utf-8")
    t294 = tmp_path / "tasks" / "T0294_invertix"
    workspace_packer.seal_w0_snapshot(
        src294,
        "Fix crap score",
        manifest_schema.W0Manifest(
            task_id="T0294_invertix",
            origin_mode="equivalent",
            source_batch="benchmark_498",
            initial_r_task_big="代码类",
            initial_r_task_sub="重构与性能优化",
            prohibitions=(),
            w0_tree_sha256="0" * 64,
        ),
        t294,
    )
    (t294 / "judge_pkg").mkdir(parents=True, exist_ok=True)
    (t294 / "judge_pkg" / "judge_spec.json").write_text(
        json.dumps({"task_id": "T0294_invertix", "artifact_modality": "code_diff"}),
        encoding="utf-8",
    )
    s294 = tmp_path / "s294"
    workspace_packer.create_independent_w1_workdir(t294 / "W0", s294 / "workspace")

    def _fake_pytest_no_cov(*_args: Any, **_kwargs: Any):
        return subprocess.CompletedProcess(
            args=["pytest"],
            returncode=4,
            stdout="",
            stderr="pytest: error: unrecognized arguments: --cov=src --cov-report=json:cov.json",
        )

    monkeypatch.setattr(content_judges.subprocess, "run", _fake_pytest_no_cov)
    v294 = content_judges.evaluate_task_artifact(t294, s294)
    assert v294.failure_category == "judge_unavailable"
    assert v294.binary_completed is None
    assert v294.objective_status == "unknown"


def test_coact_4b_server_check_default_port_is_18084() -> None:
    probe_dir = str(ROOT / "tools" / "rq4-probe")
    if probe_dir not in sys.path:
        sys.path.insert(0, probe_dir)
    import coact_4b_server_check

    assert coact_4b_server_check.DEFAULT_COACT_ENDPOINT == "http://127.0.0.1:18084/v1"


def test_eval_demo_offline_detection_online_governance_and_cli() -> None:
    demo = _load_mod("tools/eval_demo/run_demo.py", "rq4_eval_demo_test")
    report = demo.run_demo()
    assert report["requires_api_key"] is False

    offline = report["offline_detection"]
    assert offline["total_tool_calls"] == 8
    assert offline["redundant_call_count"] >= 2
    assert "c2" in offline["redundant_call_ids"]
    assert "c7" in offline["redundant_call_ids"]
    assert offline["detected_redundant_tokens"] > 0

    online = report["online_governance"]
    assert online["blocked_call_ids"] == ["c2", "c7"]
    verifications = online["verifications"]
    assert verifications["repeat_read_blocked_before_edit"] is True
    assert verifications["edit_invalidated_read_allowed"] is True
    assert verifications["sed_i_invalidated_read_allowed"] is True
    assert verifications["repeat_read_blocked_after_sed_i"] is True
    savings = online["estimated_savings"]
    assert savings["saved_tokens"] == 1240
    assert savings["savings_pct"] > 0.0

    # Verify CLI execution returns exit code 0 and valid JSON.
    proc = subprocess.run(
        [sys.executable, "-B", str(ROOT / "tools" / "eval_demo" / "run_demo.py"), "--json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    cli_payload = json.loads(proc.stdout)
    assert cli_payload["online_governance"]["blocked_call_ids"] == ["c2", "c7"]
