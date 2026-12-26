"""Unit tests for tools/rq4-runner/external_baselines_runner.py (P0-14..21, P0-29/30)."""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

RUNNER_DIR = Path(__file__).resolve().parent
if str(RUNNER_DIR) not in sys.path:
    sys.path.insert(0, str(RUNNER_DIR))

import external_baselines_runner as runner  # noqa: E402


def test_assert_d_drive_free_space_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "get_drive_free_gib", lambda drive="D:": 1.64)
    assert runner.assert_d_drive_safe(min_gib=1.55) == 1.64

    monkeypatch.setattr(runner, "get_drive_free_gib", lambda drive="D:": 1.50)
    with pytest.raises(RuntimeError, match="D: free space"):
        runner.assert_d_drive_safe(min_gib=1.55)


def test_read_task_timeout_from_judge_spec_with_360_default(tmp_path: Path) -> None:
    task_dir = tmp_path / "T0294_demo"
    (task_dir / "judge_pkg").mkdir(parents=True)
    # Missing timeout_sec -> defaults to 360s
    (task_dir / "judge_pkg" / "judge_spec.json").write_text(
        json.dumps({"task_id": "T0294_demo", "artifact_modality": "code_diff"}),
        encoding="utf-8",
    )
    assert runner.read_task_timeout_sec(task_dir) == 360
    assert runner.read_task_modality(task_dir) == "code_diff"

    # Explicit timeout_sec=480 -> respected
    (task_dir / "judge_pkg" / "judge_spec.json").write_text(
        json.dumps({"task_id": "T0294_demo", "timeout_sec": 480}),
        encoding="utf-8",
    )
    assert runner.read_task_timeout_sec(task_dir) == 480


def test_mwl_budget_thresholds_freeze_and_load(tmp_path: Path) -> None:
    reg_path = tmp_path / "mwl_budget_thresholds.json"
    frozen = runner.freeze_mwl_budget_thresholds(
        native_turn_counts=[6, 8, 10, 12],
        output_path=reg_path,
        stage_note="Stage 2 in-set calibration; Stage 3 cross-set read-only freeze",
    )
    assert reg_path.is_file()
    assert frozen["q50_initial_turns"] >= 1
    assert frozen["q75_total_turns"] >= frozen["q50_initial_turns"]
    assert frozen["extension_turns"] >= 1

    loaded = runner.load_mwl_budget_thresholds(reg_path)
    assert loaded["q50_initial_turns"] == frozen["q50_initial_turns"]
    assert loaded["extension_turns"] == frozen["extension_turns"]


def test_windows_path_to_wsl_and_miniswe_env_isolation(tmp_path: Path) -> None:
    assert runner.win_to_wsl_path(Path(r"E:\rq4-experiments\runs\b1")) == "/mnt/e/rq4-experiments/runs/b1"
    env = runner.build_isolated_child_env(
        user_home=tmp_path / "home",
        experiment_root=Path(r"E:\rq4-experiments"),
    )
    assert env["MSWEA_GLOBAL_CONFIG_DIR"].lower().startswith(r"e:\rq4-experiments")
    assert env["HF_HOME"].lower().startswith(r"e:\rq4-experiments")
    assert env["PIP_CACHE_DIR"].lower().startswith(r"e:\rq4-experiments")
    assert env["MSYS_NO_PATHCONV"] == "1"
    path_parts = [p.strip().lower() for p in env["PATH"].split(";") if p.strip()]
    for expected in (
        r"e:\rq4-experiments\caches\bin",
        r"e:\rq4-experiments\tools\zig",
        r"d:\work\auto_promotion\token_reduce\product\backend\.venv\scripts",
        r"c:\program files\git\cmd",
        r"c:\program files\git\usr\bin",
    ):
        assert expected in path_parts[:10]
    assert "HTTP_PROXY" not in env
    assert "HTTPS_PROXY" not in env


def test_temp_git_baseline_lifecycle_and_cleanup(tmp_path: Path) -> None:
    run_tmp = tmp_path / "run1"
    ws = run_tmp / "workspace"
    ws.mkdir(parents=True)
    (ws / "hello.py").write_text("print('hi')\n", encoding="utf-8")

    created = runner.ensure_temp_git_baseline(ws, run_tmp)
    assert created is True
    assert (ws / ".git").is_dir()

    runner.cleanup_temp_git_baseline(ws, run_tmp)
    assert not (ws / ".git").exists()
    assert (ws / "hello.py").is_file()


def test_worker_templates_use_git_bash_and_register_deepseek_flash(tmp_path: Path) -> None:
    assert "litellm.register_model" in runner._SWEAGENT_WSL_WORKER_CODE
    assert "deepseek-flash" in runner._SWEAGENT_WSL_WORKER_CODE
    assert "per_instance_cost_limit=0.0" in runner._SWEAGENT_WSL_WORKER_CODE
    assert "total_cost_limit=0.0" in runner._SWEAGENT_WSL_WORKER_CODE
    assert "Git\\\\bin\\\\bash.exe" in runner._TRAE_WORKER_CODE or "Git\\bin\\bash.exe" in runner._TRAE_WORKER_CODE
    assert "Git\\\\bin\\\\bash.exe" in runner._SMOLAGENTS_WORKER_CODE or "Git\\bin\\bash.exe" in runner._SMOLAGENTS_WORKER_CODE
    assert "Git\\\\bin\\\\bash.exe" in runner._MINISWE_COACT_WORKER_CODE or "Git\\bin\\bash.exe" in runner._MINISWE_COACT_WORKER_CODE
    assert runner.DEFAULT_COACT_MAX_STEPS >= 30

    # Git\bin MUST precede C:\Windows\System32 so bare `bash` never boots WSL Ubuntu-22.04 on D:
    ext_env = runner.build_isolated_child_env(
        user_home=tmp_path / "ext_home",
        experiment_root=Path(r"E:\rq4-experiments"),
    )
    ext_parts = [p.strip().lower() for p in ext_env["PATH"].split(";") if p.strip()]
    assert r"c:\program files\git\bin" in ext_parts[:10]
    if r"c:\windows\system32" in ext_parts:
        assert ext_parts.index(r"c:\program files\git\bin") < ext_parts.index(r"c:\windows\system32")
    assert ext_env["NPM_CONFIG_CACHE"].lower().startswith(r"e:\rq4-experiments")

    import harness_launchers

    spec = harness_launchers.build_launch_spec(
        host="opencode",
        arm="vanilla",
        prompt="hi",
        live_w1_dir=tmp_path / "w1",
        scratch_dir=tmp_path / "scratch",
        state_dir=tmp_path / "state",
        run_id="t_gitbash_order",
        repo_root=runner.REPO_ROOT,
        verify_binary=False,
    )
    hl_parts = [p.strip().lower() for p in spec.env["PATH"].split(";") if p.strip()]
    assert r"c:\program files\git\bin" in hl_parts[:12]
    if r"c:\windows\system32" in hl_parts:
        assert hl_parts.index(r"c:\program files\git\bin") < hl_parts.index(r"c:\windows\system32")
    assert spec.env["NPM_CONFIG_CACHE"].lower().startswith(r"e:\rq4-experiments")
    assert spec.env["PIP_CACHE_DIR"].lower().startswith(r"e:\rq4-experiments")
    assert Path(spec.env["TMP"]).resolve() == (tmp_path / "scratch" / "tmp").resolve()
    assert spec.env["TEMP"] == spec.env["TMP"]


def test_supervisor_worker_obs_len_threshold_configurable() -> None:
    worker_code = runner._SMOLAGENTS_WORKER_CODE
    assert 'ap.add_argument("--obs-len-threshold", type=int, default=3000)' in worker_code
    assert "obs_len > int(args.obs_len_threshold)" in worker_code
    assert "obs_len > 3000" not in worker_code
    assert '"obs_len_threshold": int(args.obs_len_threshold)' in worker_code

    sig = inspect.signature(runner.run_smolagents_supervisor_pair)
    assert sig.parameters["obs_len_threshold"].default == 3000
    sig.bind(
        experiment_root=Path("."),
        batch_id="b",
        task_id="T",
        pricing_data={},
        obs_len_threshold=10000,
    )


def test_unified_diff_skips_node_modules_and_handles_windows_long_paths(tmp_path: Path) -> None:
    w0 = tmp_path / "w0"
    w1 = tmp_path / "w1"
    w0.mkdir()
    w1.mkdir()
    (w0 / "app.vue").write_text("<template>old</template>\n", encoding="utf-8")
    (w1 / "app.vue").write_text("<template>new</template>\n", encoding="utf-8")

    # Build a >260-char path under node_modules/.pnpm plus a >260-char source path
    deep_nm = (
        "node_modules/.pnpm/"
        + ("a" * 80)
        + "/node_modules/"
        + ("b" * 80)
        + "/dist/lib/util"
    )
    deep_nm_file = runner.workspace_packer._win_long_path(w1 / deep_nm / "convert-path-to-posix.d.ts")
    deep_nm_file.parent.mkdir(parents=True, exist_ok=True)
    deep_nm_file.write_text("export {};\n", encoding="utf-8")

    deep_src = "src/" + ("nested_" * 32) + "dir"
    deep_src_file = runner.workspace_packer._win_long_path(w1 / deep_src / "feature.ts")
    deep_src_file.parent.mkdir(parents=True, exist_ok=True)
    deep_src_file.write_text("export const x = 1;\n", encoding="utf-8")

    diff_txt = runner._compute_unified_diff(w0, w1)
    assert "app.vue" in diff_txt
    assert "feature.ts" in diff_txt
    assert "node_modules" not in diff_txt

    runner._rm_tree(w1)
    assert not runner.workspace_packer._win_long_path(w1).exists()


def test_coact_4b_latency_ms_recorded_when_called_and_zero_when_skipped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def add_stub(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    class _FakeLocalEnvironment:
        def __init__(self, **kwargs: object) -> None:
            self.config = types.SimpleNamespace(
                cwd=kwargs.get("cwd", ""), timeout=kwargs.get("timeout", 30), env={}
            )

        def _check_finished(self, output: dict) -> None:
            return None

    add_stub("minisweagent")
    add_stub("minisweagent.agents")
    add_stub("minisweagent.agents.default").DefaultAgent = type("DefaultAgent", (), {})
    add_stub("minisweagent.environments")
    local_mod = add_stub("minisweagent.environments.local")
    local_mod.LocalEnvironment = _FakeLocalEnvironment
    local_mod._run = lambda *a, **k: None
    add_stub("minisweagent.models")
    add_stub("minisweagent.models.litellm_model").LitellmModel = type("LitellmModel", (), {})

    ns: dict = {"__name__": "worker_miniswe_coact_latency_test", "__file__": "worker_miniswe_coact.py"}
    exec(compile(runner._MINISWE_COACT_WORKER_CODE, "worker_miniswe_coact.py", "exec"), ns)

    clock = iter([10.0, 10.25])
    monkeypatch.setitem(ns, "time", types.SimpleNamespace(perf_counter=lambda: next(clock)))

    class _Resp:
        def __enter__(self) -> "_Resp":
            return self

        def __exit__(self, *a: object) -> bool:
            return False

        def read(self) -> bytes:
            payload = {
                "choices": [
                    {"message": {"content": json.dumps({"type": "plain", "content": "alpha.py"})}}
                ]
            }
            return json.dumps(payload).encode("utf-8")

    urlopen_calls: list[str] = []

    def fake_urlopen(req, timeout=None):
        urlopen_calls.append(req.full_url)
        return _Resp()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    class _NoFilter:
        @classmethod
        def build(cls, skip_max_tokens: int) -> None:
            return None

    class _Resolution:
        valid_response = True
        normalized_completion = json.dumps({"type": "plain", "content": "alpha.py"})
        effective_output = "alpha.py"

    upstream = {
        "CompressionFilter": _NoFilter,
        "number_prompt_lines": lambda text: "\n".join(
            f"{i}> {line}" for i, line in enumerate(text.splitlines(), 1)
        ),
        "render_compression_prompt": lambda **kwargs: "PROMPT",
        "interpret_compression_response": lambda raw_reply, **kwargs: _Resolution(),
    }

    raw_stdout = "alpha.py:10: import os\nbeta.py:20: helper()\n"
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: types.SimpleNamespace(stdout=raw_stdout, returncode=0),
    )

    steps_log: list[dict] = []
    env = ns["CapturingLocalEnvironment"](
        cwd=str(tmp_path),
        timeout=10,
        steps_log=steps_log,
        coact_proxy_url="http://127.0.0.1:9/v1",
        coact_model="coact",
        goal="Inspect alpha",
        coact_upstream=upstream,
    )
    assert env.coact_4b_latency_ms_total == 0.0

    out = env.execute({"command": "cat alpha.py", "context_focus_question": "what is in alpha.py?"})
    assert out["output"] == "alpha.py"
    assert len(urlopen_calls) == 1
    called_entry = env.coact_compression_stats[-1]
    assert called_entry["called_4b"] is True
    assert called_entry["coact_4b_latency_ms"] == 250.0
    assert steps_log[-1]["coact_compression"]["coact_4b_latency_ms"] == 250.0
    assert env.coact_4b_latency_ms_total == 250.0

    out_skipped = env.execute({"command": "cat alpha.py"})
    assert out_skipped["output"] == raw_stdout
    assert len(urlopen_calls) == 1
    skipped_entry = env.coact_compression_stats[-1]
    assert skipped_entry["called_4b"] is False
    assert skipped_entry["coact_4b_latency_ms"] == 0.0
    assert steps_log[-1]["coact_compression"]["coact_4b_latency_ms"] == 0.0
    assert env.coact_4b_latency_ms_total == 250.0
