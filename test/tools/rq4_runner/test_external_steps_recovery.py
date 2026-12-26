"""Regression tests for Stage 2.5 external-baseline timeout step recovery."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
RUNNER_PATH = ROOT / "tools" / "rq4-runner" / "external_baselines_runner.py"


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location(
        "rq4_external_baselines_runner_recovery", RUNNER_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


RECOVERY_STEPS = [
    {
        "actor": "main_agent",
        "tool_name": "bash",
        "call_id": "call_1",
        "arguments": {"command": "pwd"},
        "cwd": "/work",
        "raw_output": "/work",
        "status": "success",
        "executed": True,
    },
    {
        "actor": "main_agent",
        "tool_name": "bash",
        "call_id": "call_2",
        "arguments": {"command": "ls"},
        "cwd": "/work",
        "raw_output": "app.py",
        "status": "success",
        "executed": True,
    },
    {"actor": "main_agent", "assistant_text": "thinking after two commands"},
]


def _write_steps_jsonl(run_tmp: Path) -> None:
    tele = run_tmp / "telemetry"
    tele.mkdir(parents=True, exist_ok=True)
    (tele / "steps.jsonl").write_text(
        "".join(json.dumps(step, ensure_ascii=False) + "\n" for step in RECOVERY_STEPS),
        encoding="utf-8",
    )


def _install_timeout_harness(
    runner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, precheck_success: bool = False
) -> dict[str, object]:
    monkeypatch.setattr(runner, "assert_d_drive_safe", lambda *a, **k: 1.0)
    monkeypatch.setattr(runner, "read_task_timeout_sec", lambda task_dir: 1)
    monkeypatch.setattr(
        runner,
        "load_mwl_budget_thresholds",
        lambda path: {"q50_initial_turns": 2, "extension_turns": 1},
    )

    class FakeProxy:
        base_url = "http://127.0.0.1:1"
        port = 1

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        runner.telemetry_proxy, "start_telemetry_proxy", lambda *a, **k: FakeProxy()
    )

    def fake_prepare(task_dir, work_root, run_id):
        run_tmp = tmp_path / run_id
        run_tmp.mkdir(parents=True, exist_ok=True)
        (run_tmp / "workspace").mkdir(parents=True, exist_ok=True)
        (run_tmp / "user_home").mkdir(parents=True, exist_ok=True)
        _write_steps_jsonl(run_tmp)
        return run_tmp, run_tmp / "workspace", run_tmp / "user_home"

    monkeypatch.setattr(runner, "_prepare_isolated_run", fake_prepare)

    captured: dict[str, object] = {}

    def fake_finalize(**kwargs):
        captured.clear()
        captured.update(kwargs)
        captured["worker_result"] = dict(kwargs["worker_result"])
        return {"finalized": True, "run_id": kwargs["run_id"]}

    monkeypatch.setattr(runner, "_finalize_run", fake_finalize)

    def fake_run(*args, **kwargs):
        cmd = args[0] if args else ""
        if isinstance(cmd, (list, tuple)) and any(
            "curl -sf" in str(part) for part in cmd
        ):
            # WSL loopback health pre-check only; the real worker call below it
            # is the one that times out.
            return subprocess.CompletedProcess(cmd, 0, "", "")
        raise subprocess.TimeoutExpired(
            cmd=cmd, timeout=kwargs.get("timeout", 1)
        )

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    return captured


def test_load_incremental_steps_recovers_prior_steps_and_ignores_torn_last_line(
    runner, tmp_path: Path
) -> None:
    path = tmp_path / "steps.jsonl"
    path.write_text(
        json.dumps(RECOVERY_STEPS[0], ensure_ascii=False)
        + "\n"
        + json.dumps(RECOVERY_STEPS[1], ensure_ascii=False)
        + "\n"
        + '{"actor": "main_agent", "tool_name": "bash", "arg',
        encoding="utf-8",
    )
    assert runner._load_incremental_steps(path) == RECOVERY_STEPS[:2]


def test_load_incremental_steps_rejects_corrupt_nonfinal_line(
    runner, tmp_path: Path
) -> None:
    path = tmp_path / "steps.jsonl"
    path.write_text(
        json.dumps(RECOVERY_STEPS[0], ensure_ascii=False)
        + "\n"
        + "{broken json\n"
        + json.dumps(RECOVERY_STEPS[2], ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="line 2"):
        runner._load_incremental_steps(path)


def test_load_incremental_steps_missing_file_is_empty(runner, tmp_path: Path) -> None:
    assert runner._load_incremental_steps(tmp_path / "nope.jsonl") == []


def test_load_incremental_steps_tolerates_torn_utf8_tail(
    runner, tmp_path: Path
) -> None:
    path = tmp_path / "steps.jsonl"
    path.write_bytes(
        json.dumps(RECOVERY_STEPS[0], ensure_ascii=False).encode("utf-8")
        + b"\n"
        + b'{"actor": "\xe4\xb8'
    )
    assert runner._load_incremental_steps(path) == RECOVERY_STEPS[:1]


def test_load_incremental_steps_rejects_corrupt_newline_terminated_last_line(
    runner, tmp_path: Path
) -> None:
    path = tmp_path / "steps.jsonl"
    path.write_bytes(
        json.dumps(RECOVERY_STEPS[0], ensure_ascii=False).encode("utf-8")
        + b"\n"
        + b"{broken json\n"
    )
    with pytest.raises(RuntimeError, match="line 2"):
        runner._load_incremental_steps(path)


@pytest.mark.parametrize(
    "baseline",
    ["trae", "smolagents", "coact", "graphectory"],
)
def test_timeout_recovers_flushed_steps_for_all_four_baselines(
    runner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, baseline: str
) -> None:
    if baseline == "graphectory":
        monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
        captured = _install_timeout_harness(
            runner, monkeypatch, tmp_path, precheck_success=True
        )
        runner.run_sweagent_graphectory_pair(
            experiment_root=tmp_path,
            batch_id="b1",
            task_id="T001_demo",
            repeat=0,
            model_id="deepseek-chat",
            max_steps=2,
            pricing_data={},
        )
    elif baseline == "trae":
        captured = _install_timeout_harness(runner, monkeypatch, tmp_path)
        runner.run_trae_mwl_pair(
            experiment_root=tmp_path,
            batch_id="b1",
            task_id="T001_demo",
            repeat=0,
            model_id="deepseek-chat",
            max_steps=2,
            pricing_data={},
            mwl_thresholds_path=tmp_path / "mwl.json",
            backend_python=sys.executable,
        )
    elif baseline == "smolagents":
        captured = _install_timeout_harness(runner, monkeypatch, tmp_path)
        runner.run_smolagents_supervisor_pair(
            experiment_root=tmp_path,
            batch_id="b1",
            task_id="T001_demo",
            repeat=0,
            model_id="deepseek-chat",
            max_steps=2,
            pricing_data={},
            backend_python=sys.executable,
        )
    else:
        captured = _install_timeout_harness(runner, monkeypatch, tmp_path)
        runner.run_miniswe_coact_pair(
            experiment_root=tmp_path,
            batch_id="b1",
            task_id="T001_demo",
            repeat=0,
            model_id="deepseek-chat",
            max_steps=2,
            pricing_data={},
            backend_python=sys.executable,
        )

    assert captured["timed_out"] is True
    assert captured["worker_result"]["steps"] == RECOVERY_STEPS
