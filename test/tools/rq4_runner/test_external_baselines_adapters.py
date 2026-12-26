"""Stage 2.5 C9b offline adapter tests for Smolagents SupervisorAgent worker."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
RUNNER_PATH = ROOT / "tools" / "rq4-runner" / "external_baselines_runner.py"

STUB_INIT = """\
from smolagents.agents import OpenAIServerModel, Tool, ToolCallingAgent
"""

STUB_MEMORY = """\
class ActionStep:
    def __init__(self, step_number=0, observations="", error=None, tool_calls=None, action=None):
        self.step_number = step_number
        self.observations = observations
        self.error = error
        self.tool_calls = tool_calls or []
        self.action = action

class SummaryStep(ActionStep):
    pass
"""

STUB_AGENTS = """\
import json, os
from pathlib import Path

from smolagents.memory import ActionStep, SummaryStep

_STATE = {"current_step": None}

def _trace(event):
    path = os.environ.get("RQ4_SMOL_STUB_TRACE")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, ensure_ascii=False) + "\\n")

class AgentMaxStepsError(Exception):
    pass

class OpenAIServerModel:
    def __init__(self, model_id=None, api_base=None, api_key=None, **kwargs):
        self.model_id = model_id
        self.api_base = api_base

    def __call__(self, *args, **kwargs):
        _trace({"event": "model_call", "model_id": self.model_id})
        return "stub-model-reply"

class Tool:
    def __init__(self, *args, **kwargs):
        pass

class SupervisorAgent:
    def __init__(self, model=None, summary_model=None, verification_agent=None, **kwargs):
        self.model = model
        self.summary_model = summary_model
        self.verification_agent = verification_agent

    def record_step(self, step, agent_name="", local_task="", **kwargs):
        _trace({
            "event": "record_step",
            "step": getattr(step, "step_number", None),
            "agent_name": agent_name,
            "local_task_len": len(local_task or ""),
            "local_task": local_task,
        })

    def _check_for_inefficiency(self, agent_name):
        step = _STATE.get("current_step")
        _trace({
            "event": "check_actual",
            "step": getattr(step, "step_number", None),
            "agent_name": agent_name,
        })
        ineff = bool(getattr(step, "ineff", False))
        return ineff, (getattr(step, "ineff_reason", "") or ("rule2" if ineff else ""))

    def _summarize_interaction(self, step):
        _trace({"event": "summary_model_call", "step": getattr(step, "step_number", None)})
        if callable(self.summary_model):
            self.summary_model("summarize")
        return "interaction_summary", "basic_summary"

    def supervise_and_correct(self, step, agent_name="", local_task="", global_task="", **kwargs):
        is_ineff, _reason = self._check_for_inefficiency(agent_name)
        interaction_summary, basic_summary = self._summarize_interaction(step)
        _trace({
            "event": "supervise",
            "step": getattr(step, "step_number", None),
            "agent_name": agent_name,
            "ineff": bool(is_ineff),
            "local_task_len": len(local_task or ""),
            "global_task_len": len(global_task or ""),
            "local_task": local_task,
            "global_task": global_task,
            "summary_pair": [interaction_summary, basic_summary],
        })

class ToolCallingAgent:
    def __init__(self, tools=None, model=None, max_steps=25, step_callbacks=None, **kwargs):
        self.tools = tools
        self.model = model
        self.max_steps = max_steps
        self.step_callbacks = step_callbacks or []
        self.memory = []

    def run(self, task):
        scenario = json.loads(
            Path(os.environ["RQ4_SMOL_STUB_SCENARIO"]).read_text(encoding="utf-8")
        )
        for idx, spec in enumerate(scenario.get("steps", []), start=1):
            cls = SummaryStep if spec.get("summary_class") else ActionStep
            error = None
            err_type = spec.get("error_type")
            if err_type == "AgentMaxStepsError":
                error = AgentMaxStepsError(spec.get("error_message", "Reached max steps."))
            elif err_type:
                error = RuntimeError(spec.get("error_message", err_type))
            step = cls(
                step_number=spec.get("step_number", idx),
                observations=spec.get("observations", ""),
                error=error,
                tool_calls=spec.get("tool_calls") or [],
                action=spec.get("action"),
            )
            step.ineff = bool(spec.get("ineff", False))
            step.ineff_reason = spec.get("ineff_reason", "")
            self.memory.append(step)
            _STATE["current_step"] = step
            for callback in self.step_callbacks:
                callback(step)
        raise_at_end = scenario.get("raise_at_end")
        if raise_at_end == "AgentMaxStepsError":
            raise AgentMaxStepsError("Reached max steps.")
        if raise_at_end:
            raise RuntimeError(f"{raise_at_end}: boom")
        return scenario.get("final_answer", "done")
"""


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("rq4_external_baselines_adapters", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_stub_pkg(tmp_path: Path) -> Path:
    pkg = tmp_path / "stub_src" / "smolagents"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(STUB_INIT, encoding="utf-8")
    (pkg / "memory.py").write_text(STUB_MEMORY, encoding="utf-8")
    (pkg / "agents.py").write_text(STUB_AGENTS, encoding="utf-8")
    return tmp_path / "stub_src"


def _run_worker(
    runner,
    tmp_path: Path,
    scenario: dict,
    *,
    prompt: str = "task prompt",
    disable_purification: bool = False,
    tag: str = "run",
) -> tuple[subprocess.CompletedProcess[str], dict, list[dict]]:
    stub_src = _write_stub_pkg(tmp_path / tag)
    work_dir = tmp_path / tag / "workspace"
    work_dir.mkdir(parents=True)
    prompt_path = tmp_path / tag / "prompt.md"
    prompt_path.write_text(prompt, encoding="utf-8")
    scenario_path = tmp_path / tag / "scenario.json"
    scenario_path.write_text(json.dumps(scenario), encoding="utf-8")
    trace_path = tmp_path / tag / "trace.jsonl"
    result_path = tmp_path / tag / "result.json"
    steps_path = tmp_path / tag / "steps.jsonl"
    worker = tmp_path / tag / "worker_smol.py"
    worker.write_text(runner._SMOLAGENTS_WORKER_CODE, encoding="utf-8")

    cmd = [
        sys.executable,
        str(worker),
        "--smas-src", str(stub_src),
        "--arm", "baseline_method",
        "--work-dir", str(work_dir),
        "--prompt-file", str(prompt_path),
        "--main-proxy-url", "http://127.0.0.1:9",
        "--model", "deepseek-chat",
        "--backend-python", sys.executable,
        "--max-steps", "25",
        "--steps-jsonl", str(steps_path),
        "--result-json", str(result_path),
        "--variant-label",
        "supervisor_agent_no_purification" if disable_purification else "supervisor_agent",
    ]
    if disable_purification:
        cmd.append("--disable-purification")
    env = {
        **os.environ,
        "DEEPSEEK_API_KEY": "offline-stub-key",
        "RQ4_SMOL_STUB_SCENARIO": str(scenario_path),
        "RQ4_SMOL_STUB_TRACE": str(trace_path),
    }
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=60)
    result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {}
    trace = []
    if trace_path.is_file():
        trace = [
            json.loads(line)
            for line in trace_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    return proc, result, trace


def _events(trace: list[dict], name: str) -> list[dict]:
    return [e for e in trace if e.get("event") == name]


def test_full_variant_dedup_routes_logging_and_task_cap(runner, tmp_path: Path) -> None:
    prompt = "T" * 17000
    scenario = {
        "steps": [
            {"step_number": 1, "observations": "short"},
            {
                "step_number": 2,
                "summary_class": True,
                "observations": "1. Task outcome (short version):\n<summary_of_work>\n" + "S" * 4000,
            },
            {
                "step_number": 3,
                "observations": "short",
                "tool_calls": [{"name": "inspect_text_tool"}],
            },
            {
                "step_number": 4,
                "observations": "E" * 4000,
                "error_type": "RuntimeError",
                "ineff": True,
                "ineff_reason": "rule2_repeat",
            },
            {
                "step_number": 5,
                "observations": "I" * 4000,
                "ineff": True,
                "ineff_reason": "rule2_repeat",
            },
            {"step_number": 6, "observations": "L" * 4000},
            {"step_number": 7, "observations": "short"},
        ],
        "final_answer": "FINAL",
    }
    proc, result, trace = _run_worker(runner, tmp_path, scenario, prompt=prompt, tag="full")
    assert proc.returncode == 0, proc.stderr

    records = _events(trace, "record_step")
    supervises = _events(trace, "supervise")
    checks = _events(trace, "check_actual")
    assert len(records) == 7
    for rec in records:
        assert rec["local_task_len"] == 16000
        assert rec["local_task"].startswith("TTTT")
    assert len(supervises) == 4
    for sup in supervises:
        assert sup["local_task_len"] == 16000
        assert sup["global_task_len"] == 16000
        assert sup["local_task"] == sup["global_task"]

    # One real _check_for_inefficiency per routed action step; inner
    # supervise_and_correct reuse must not hit the upstream method again.
    assert sorted(e["step"] for e in checks) == [1, 2, 4, 5, 6, 7]
    assert [e["step"] for e in supervises] == [2, 4, 5, 6]
    assert len(_events(trace, "summary_model_call")) == 4

    routes = {e["step_number"]: (e["triggered"], e["route"]) for e in result["supervisor_events"]}
    assert routes[2] == (True, "sub_agent_result_synthesis")
    assert routes[3] == (False, "skipped_no_summary_of_work")
    assert routes[4] == (True, "error_analysis")
    assert routes[5] == (True, "inefficiency_analysis")
    assert routes[6] == (True, "basic_extraction")
    assert 1 not in routes and 7 not in routes


def test_agent_max_steps_error_skips_callback_but_propagates_without_obs_fallback(
    runner, tmp_path: Path
) -> None:
    scenario = {
        "steps": [
            {"step_number": 1, "observations": "ok"},
            {
                "step_number": 2,
                "observations": "TOOL_OBSERVATION_MUST_NOT_BECOME_ANSWER",
                "error_type": "AgentMaxStepsError",
                "ineff": True,
            },
        ],
        "raise_at_end": "AgentMaxStepsError",
        "final_answer": "never",
    }
    proc, result, trace = _run_worker(runner, tmp_path, scenario, tag="maxsteps")
    assert proc.returncode != 0
    assert "AgentMaxStepsError" in proc.stderr
    assert _events(trace, "supervise") == []
    assert sorted(e["step"] for e in _events(trace, "check_actual")) == [1]
    assert sorted(e["step"] for e in _events(trace, "record_step")) == [1]
    assert not (tmp_path / "maxsteps" / "result.json").is_file()
    assert result == {}


def test_worker_run_error_propagates_without_fabricated_answer(runner, tmp_path: Path) -> None:
    scenario = {
        "steps": [{"step_number": 1, "observations": "tool output"}],
        "raise_at_end": "RuntimeError",
        "final_answer": "never",
    }
    proc, result, trace = _run_worker(runner, tmp_path, scenario, tag="runerr")
    assert proc.returncode != 0
    assert "RuntimeError: boom" in proc.stderr
    assert not (tmp_path / "runerr" / "result.json").is_file()
    assert result == {}


def test_upstream_markers_route_synthesis_or_direct_return_without_class_guess(
    runner, tmp_path: Path
) -> None:
    scenario = {
        "steps": [
            {
                "step_number": 1,
                "observations": "Additional Context on the Document and Question Asked\n" + "A" * 4000,
            },
            {
                "step_number": 2,
                "observations": "1. Task outcome (short version):\n<summary_of_work>\ndone",
            },
            {
                "step_number": 3,
                "observations": "<summary_of_work> body",
                "tool_calls": [{"name": "inspect_text_tool"}],
            },
            {
                "step_number": 4,
                "observations": "short",
                "tool_calls": [{"name": "inspect_text_tool_replacement"}],
            },
            {"step_number": 5, "summary_class": True, "observations": "S" * 4000},
            {
                "step_number": 6,
                "observations": "<summary_of_work> tail",
                "tool_calls": [{"name": "other_tool"}, {"name": "inspect_text_tool"}],
            },
        ],
        "final_answer": "FINAL",
    }
    proc, result, trace = _run_worker(runner, tmp_path, scenario, tag="markers")
    assert proc.returncode == 0, proc.stderr
    assert [e["step"] for e in _events(trace, "supervise")] == [2, 3, 5]
    assert sorted(e["step"] for e in _events(trace, "check_actual")) == [2, 3, 4, 5, 6]
    events = {e["step_number"]: e for e in result["supervisor_events"]}
    assert set(events) == {1, 2, 3, 5}
    assert events[1]["triggered"] is False
    assert events[1]["route"] == "skipped_no_summary_of_work"
    assert events[1]["reason"] == "additional_context_on_document"
    assert events[2]["triggered"] is True
    assert events[2]["route"] == "sub_agent_result_synthesis"
    assert events[2]["reason"] == "task_outcome_short_version"
    assert events[3]["triggered"] is True
    assert events[3]["route"] == "sub_agent_result_synthesis"
    assert events[3]["reason"] == "inspect_text_tool"
    assert events[5]["triggered"] is True
    assert events[5]["route"] == "basic_extraction"


def test_disable_purification_routes_error_and_drops_long_obs_only(runner, tmp_path: Path) -> None:
    long_err = "E" * 4200
    long_obs = "L" * 4100
    ineff_obs = "I" * 500
    scenario = {
        "steps": [
            {"step_number": 1, "observations": long_obs},
            {
                "step_number": 2,
                "observations": long_err,
                "error_type": "RuntimeError",
                "ineff": True,
            },
            {
                "step_number": 3,
                "observations": ineff_obs,
                "ineff": True,
                "ineff_reason": "rule2_repeat",
            },
        ],
        "final_answer": "FINAL",
    }
    proc, result, trace = _run_worker(
        runner, tmp_path, scenario, disable_purification=True, tag="nopurif"
    )
    assert proc.returncode == 0, proc.stderr
    supervises = _events(trace, "supervise")
    assert [e["step"] for e in supervises] == [2, 3]
    # No summary model route at all; raw observations are returned for both slots.
    assert _events(trace, "summary_model_call") == []
    assert _events(trace, "model_call") == []
    assert supervises[0]["summary_pair"] == [long_err, long_err]
    assert supervises[1]["summary_pair"] == [ineff_obs, ineff_obs]
    assert sorted(e["step"] for e in _events(trace, "check_actual")) == [1, 2, 3]
    assert result["disable_purification"] is True
    assert result["variant_label"] == "supervisor_agent_no_purification"
    routes = {e["step_number"]: (e["triggered"], e["route"]) for e in result["supervisor_events"]}
    assert routes == {
        2: (True, "error_analysis"),
        3: (True, "inefficiency_analysis"),
    }


def test_runner_pair_variant_labels_and_dirs_do_not_overwrite_full(
    runner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(runner, "assert_d_drive_safe", lambda *a, **k: 1.0)
    monkeypatch.setattr(runner, "read_task_timeout_sec", lambda task_dir: 1)

    class FakeProxy:
        base_url = "http://127.0.0.1:1"
        port = 1

        def close(self) -> None:
            pass

    monkeypatch.setattr(runner.telemetry_proxy, "start_telemetry_proxy", lambda *a, **k: FakeProxy())

    prepared: list[tuple[Path, str]] = []
    finalized: list[dict] = []
    cmds: list[list[str]] = []

    def fake_prepare(*, task_dir, work_root, run_id):
        prepared.append((Path(work_root), run_id))
        run_tmp = tmp_path / "prepared" / run_id
        run_tmp.mkdir(parents=True, exist_ok=True)
        (run_tmp / "workspace").mkdir(exist_ok=True)
        (run_tmp / "user_home").mkdir(exist_ok=True)
        return run_tmp, run_tmp / "workspace", run_tmp / "user_home"

    def fake_finalize(**kwargs):
        finalized.append(kwargs)
        out_path = runner.external_trace_adapter.external_baseline_run_path(
            experiment_root=kwargs["experiment_root"],
            batch_id=kwargs["batch_id"],
            baseline_id=kwargs["baseline_id"],
            arm=kwargs["arm"],
            task_id=kwargs["task_id"],
            repeat=kwargs["repeat"],
            run_id=kwargs["run_id"],
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"run_id": kwargs["run_id"], "arm": kwargs["arm"]}, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return {"run_id": kwargs["run_id"], "_exported_path": str(out_path)}

    def fake_run(cmd, **kwargs):
        cmds.append(list(cmd))
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=1)

    monkeypatch.setattr(runner, "_prepare_isolated_run", fake_prepare)
    monkeypatch.setattr(runner, "_finalize_run", fake_finalize)
    monkeypatch.setattr(runner.subprocess, "run", fake_run)

    runner.run_smolagents_supervisor_pair(
        experiment_root=tmp_path,
        batch_id="b1",
        task_id="T0017_demo",
        pricing_data={},
    )
    full_prepared = list(prepared)
    full_cmds = list(cmds)
    full_finalized = list(finalized)
    persisted_dir = tmp_path / "runs" / "b1" / "external_baselines"
    full_files = {
        p.name: p.read_text(encoding="utf-8") for p in sorted(persisted_dir.glob("*.json"))
    }
    assert len(full_files) == 2

    prepared.clear()
    cmds.clear()
    finalized.clear()
    runner.run_smolagents_supervisor_pair(
        experiment_root=tmp_path,
        batch_id="b1",
        task_id="T0017_demo",
        pricing_data={},
        disable_purification=True,
    )

    assert [run_id for _, run_id in full_prepared] == [
        "ext_smol_framework_native_t0017_r0",
        "ext_smol_baseline_method_t0017_r0",
    ]
    assert [run_id for _, run_id in prepared] == [
        "ext_smol_no_purification_framework_native_t0017_r0",
        "ext_smol_no_purification_baseline_method_t0017_r0",
    ]
    assert all(not run_id.startswith("ext_smol_no_purification") for _, run_id in full_prepared)
    assert all(Path(w).name == "_ext_work" for w, _ in full_prepared)
    assert all(Path(w).name == "_ext_work_no_purification" for w, _ in prepared)
    assert all("--disable-purification" not in cmd for cmd in full_cmds)
    assert [i for i, cmd in enumerate(cmds) if "--disable-purification" in cmd] == [1]
    assert all("--variant-label" in cmd for cmd in full_cmds + cmds)
    assert all(call["baseline_id"] == "supervisor_agent" for call in full_finalized + finalized)

    after_files = {
        p.name: p.read_text(encoding="utf-8") for p in sorted(persisted_dir.glob("*.json"))
    }
    assert len(after_files) == 4
    for name, content in full_files.items():
        assert after_files[name] == content
    no_purif_names = sorted(set(after_files) - set(full_files))
    assert len(no_purif_names) == 2
    assert all("no_purification" in name for name in no_purif_names)
    assert all(
        "no_purification" in json.loads(after_files[name])["run_id"]
        for name in no_purif_names
    )


def test_cli_summary_separated_by_variant_and_never_overwrites_full(
    runner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-stub-key")
    monkeypatch.setattr(runner, "assert_d_drive_safe", lambda *a, **k: 1.0)
    monkeypatch.setattr(runner.telemetry_proxy, "load_pricing_table", lambda *a, **k: {})

    calls: list[bool] = []

    def fake_pair(**kwargs):
        calls.append(bool(kwargs.get("disable_purification")))
        return {"disable_purification": bool(kwargs.get("disable_purification"))}

    monkeypatch.setattr(runner, "run_smolagents_supervisor_pair", fake_pair)
    base_args = [
        "--experiment-root", str(tmp_path),
        "--batch-id", "b1",
        "--task-id", "T001_demo",
        "--baselines", "supervisor_agent",
    ]
    assert runner.main(base_args) == 0
    full_path = tmp_path / "runs" / "b1" / "external_baselines_summary.json"
    full_content = full_path.read_text(encoding="utf-8")
    assert json.loads(full_content)["baselines"]["supervisor_agent"]["disable_purification"] is False

    assert runner.main(base_args + ["--disable-purification"]) == 0
    assert full_path.read_text(encoding="utf-8") == full_content
    no_purif_path = tmp_path / "runs" / "b1" / "external_baselines_summary_no_purification.json"
    assert no_purif_path.is_file()
    assert (
        json.loads(no_purif_path.read_text(encoding="utf-8"))["baselines"]["supervisor_agent"][
            "disable_purification"
        ]
        is True
    )
    assert calls == [False, True]
