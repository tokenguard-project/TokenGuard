"""Regression tests for TRAE More-with-Less step calibration and hard stop."""

from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
RUNNER_PATH = ROOT / "tools" / "rq4-runner" / "external_baselines_runner.py"


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location(
        "rq4_external_baselines_runner_trae_calibration", RUNNER_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_freeze_rejects_empty_native_sample(runner, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        runner.freeze_mwl_budget_thresholds(
            native_turn_counts=[], output_path=tmp_path / "empty.json"
        )
    with pytest.raises(ValueError):
        runner.calibrate_mwl_thresholds_from_native_runs(
            [], output_path=tmp_path / "empty_runs.json"
        )
    assert not (tmp_path / "empty.json").exists()
    assert not (tmp_path / "empty_runs.json").exists()


def test_quantiles_follow_more_with_less_core_linear_ceil(runner, tmp_path: Path) -> None:
    out = tmp_path / "thresholds.json"
    frozen = runner.freeze_mwl_budget_thresholds(
        native_turn_counts=[6, 8, 10, 12],
        output_path=out,
        native_max_steps=60,
    )
    # more_with_less_core._linear_quantile + ceil: Q50=9.0 -> 9, Q75=10.5 -> 11.
    assert frozen["q50_initial_turns"] == 9
    assert frozen["q75_total_turns"] == 11
    assert frozen["extension_turns"] == 2
    assert frozen["native_max_steps"] == 60
    assert frozen["q75_total_turns"] <= frozen["native_max_steps"]
    assert frozen["successful_native_runs"] == 4
    assert frozen["total_native_runs"] == 4
    assert frozen["ceiling_hit_count"] == 0
    assert frozen["ceiling_hit_rate"] == pytest.approx(0.0)
    assert frozen["native_quantiles"]["q50"] == pytest.approx(9.0)
    assert frozen["native_quantiles"]["q75"] == pytest.approx(10.5)


def test_calibration_records_totals_timeouts_and_ceiling_hits(runner, tmp_path: Path) -> None:
    runs = [
        {"turns": 4, "completed": True},
        {"turns": 6, "completed": True},
        {"turns": 60, "completed": False, "ceiling_hit": True},
        {"turns": 9, "completed": False, "timed_out": True},
    ]
    frozen = runner.calibrate_mwl_thresholds_from_native_runs(
        runs, native_max_steps=60, output_path=tmp_path / "thresholds.json"
    )
    # Timeouted and ceiling-hit runs stay in the totals, never silently dropped.
    assert frozen["total_native_runs"] == 4
    assert frozen["successful_native_runs"] == 2
    assert frozen["timed_out_runs"] == 1
    assert frozen["ceiling_hit_count"] == 1
    assert frozen["ceiling_hit_rate"] == pytest.approx(0.25)
    assert frozen["native_turn_counts"] == [4, 6]
    # Successful trajectories only: [4, 6] -> Q50=5.0->5, Q75=5.5->6.
    assert frozen["q50_initial_turns"] == 5
    assert frozen["q75_total_turns"] == 6
    assert frozen["q75_total_turns"] <= frozen["native_max_steps"]


def test_calibration_rejects_no_success_or_all_ceiling_hits(runner, tmp_path: Path) -> None:
    all_ceiling = [
        {"turns": 60, "completed": False, "ceiling_hit": True},
        {"turns": 60, "completed": False, "ceiling_hit": True},
    ]
    with pytest.raises(ValueError):
        runner.calibrate_mwl_thresholds_from_native_runs(
            all_ceiling, native_max_steps=60, output_path=tmp_path / "x.json"
        )
    with pytest.raises(ValueError):
        runner.calibrate_mwl_thresholds_from_native_runs(
            [{"turns": 5, "completed": False, "timed_out": True}],
            native_max_steps=60,
            output_path=tmp_path / "y.json",
        )
    assert not (tmp_path / "x.json").exists()
    assert not (tmp_path / "y.json").exists()


def test_freeze_rejects_invalid_thresholds_above_ceiling(runner, tmp_path: Path) -> None:
    out = tmp_path / "bad.json"
    with pytest.raises(ValueError):
        runner.freeze_mwl_budget_thresholds(
            native_turn_counts=[6, 8, 10, 12],
            output_path=out,
            native_max_steps=10,
        )
    with pytest.raises(ValueError):
        runner.freeze_mwl_budget_thresholds(
            native_turn_counts=[60, 60, 60, 60],
            output_path=out,
            native_max_steps=60,
            total_native_runs=4,
            ceiling_hit_count=4,
        )
    assert not out.exists()


def test_extension_request_only_accepts_standalone_model_marker(runner) -> None:
    assert runner.detect_explicit_extension_request("REQUEST_EXTENSION") is True
    assert (
        runner.detect_explicit_extension_request(
            "还需要继续验证。\n  REQUEST_EXTENSION  \n请批准。"
        )
        is True
    )
    # Substrings, prompt/reminder prose echoes and tool-like text do not count.
    assert runner.detect_explicit_extension_request("NO_REQUEST_EXTENSION") is False
    assert (
        runner.detect_explicit_extension_request("NOT_REQUEST_EXTENSION_YET") is False
    )
    assert (
        runner.detect_explicit_extension_request(
            "如需延期，请单独输出独立标识 REQUEST_EXTENSION。"
        )
        is False
    )
    assert runner.detect_explicit_extension_request("") is False


def test_pre_q50_reminder_is_injected_exactly_two_steps_before_budget(runner) -> None:
    reminder = runner.mwl_pre_q50_reminder(turns_used=6, initial_turn_budget=8)
    assert reminder is not None
    assert "2" in reminder
    assert "REQUEST_EXTENSION" in reminder
    assert runner.mwl_pre_q50_reminder(turns_used=5, initial_turn_budget=8) is None
    assert runner.mwl_pre_q50_reminder(turns_used=7, initial_turn_budget=8) is None
    assert runner.mwl_pre_q50_reminder(turns_used=8, initial_turn_budget=8) is None


def test_trae_worker_retries_steps_and_hard_stop_wiring(runner) -> None:
    code = runner._TRAE_WORKER_CODE
    assert "max_retries=2" in code
    assert "max_retries=0" not in code
    assert 'ap.add_argument("--max-steps", type=int, default=60)' in code
    assert "REQUEST_EXTENSION" in code
    assert "agent_requests_extension=needs_ext" not in code
    assert "extension_requested" in code
    assert "extension_granted" in code
    assert "extension_reason" in code
    assert runner.DEFAULT_MWL_MAX_STEPS == 60
    assert inspect.signature(runner.run_trae_mwl_pair).parameters["max_steps"].default == 60
    finalize_src = inspect.getsource(runner._finalize_run)
    assert "extension_requested" in finalize_src
    assert "extension_granted" in finalize_src
    assert "extension_reason" in finalize_src


def test_equal_quantile_freezes_zero_extension_and_disables_single_extension(
    runner, tmp_path: Path
) -> None:
    frozen = runner.freeze_mwl_budget_thresholds(
        native_turn_counts=[5, 5, 5, 5],
        output_path=tmp_path / "equal.json",
        native_max_steps=60,
    )
    assert frozen["q50_initial_turns"] == 5
    assert frozen["q75_total_turns"] == 5
    assert frozen["extension_turns"] == 0
    assert frozen["allow_single_extension"] is False
    reminder = runner.mwl_pre_q50_reminder(
        turns_used=3, initial_turn_budget=5, allow_extension=False
    )
    assert reminder is not None and "REQUEST_EXTENSION" not in reminder
    enabled = runner.mwl_pre_q50_reminder(turns_used=3, initial_turn_budget=5)
    assert enabled is not None and "REQUEST_EXTENSION" in enabled


def test_calibration_rejects_oversized_sample_string_bools_and_contradictions(
    runner, tmp_path: Path
) -> None:
    out = tmp_path / "bad.json"
    with pytest.raises(ValueError):
        runner.freeze_mwl_budget_thresholds(
            native_turn_counts=[1, 1, 1, 1, 61],
            output_path=out,
            native_max_steps=60,
        )
    with pytest.raises(ValueError):
        runner.calibrate_mwl_thresholds_from_native_runs(
            [{"turns": 5, "completed": True}, {"turns": 61, "completed": True}],
            native_max_steps=60,
            output_path=out,
        )
    good = {"turns": 5, "completed": True}
    for bad in (
        {"turns": 5, "completed": "false"},
        {"turns": 5, "completed": False, "timed_out": "false"},
        {"turns": 5, "completed": False, "ceiling_hit": "false"},
        {"turns": 5, "completed": True, "timed_out": True},
        {"turns": 5, "completed": True, "ceiling_hit": True},
        {"turns": 4, "completed": False, "ceiling_hit": True},
        {"turns": 60, "completed": False, "timed_out": True, "ceiling_hit": True},
    ):
        with pytest.raises(ValueError):
            runner.calibrate_mwl_thresholds_from_native_runs(
                [good, bad], native_max_steps=60, output_path=out
            )
    assert not out.exists()


def _run_generated_trae_worker(
    runner,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    initial_turns: int,
    extension_turns: int,
    script: list[dict[str, object]],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    import json
    import os
    import sys
    import types

    calls: list[dict[str, object]] = []

    class _AgentState:
        RUNNING = "running"
        COMPLETED = "completed"
        ERROR = "error"

    class _AgentStepState:
        THINKING = "thinking"
        ERROR = "error"

    class _LLMMessage:
        def __init__(self, role: str = "user", content: object = "") -> None:
            self.role = role
            self.content = content

    class _LLMResponse:
        def __init__(self, content: str = "", tool_calls: object = None) -> None:
            self.content = content
            self.tool_calls = tool_calls

    class _AgentStep:
        def __init__(self, step_number: int = 0, state: object = None) -> None:
            self.step_number = step_number
            self.state = state
            self.llm_response = None
            self.tool_calls = None
            self.tool_results = None
            self.error = None

    class _AgentExecution:
        def __init__(self, task: str = "", steps: object = None) -> None:
            self.task = task
            self.steps = steps if steps is not None else []
            self.agent_state = None
            self.final_result = None
            self.execution_time = 0.0

    class _ToolExecResult:
        def __init__(self, output: str = "", error: str | None = None, error_code: int = 0) -> None:
            self.output = output
            self.error = error
            self.error_code = error_code

    class _BashSession:
        async def start(self) -> None:
            pass

        async def stop(self) -> None:
            pass

        async def run(self, command: str) -> _ToolExecResult:
            return _ToolExecResult()

    class _Config:
        def __init__(self, **kwargs: object) -> None:
            self.__dict__.update(kwargs)

    class _TraeAgent:
        def __init__(self, trae_agent_config: object = None, docker_config: object = None) -> None:
            self.trae_agent_config = trae_agent_config
            self.docker_config = docker_config
            self._initial_messages: list[object] = []
            self._task = ""

        def new_task(self, task: str = "", extra_args: object = None, tool_names: object = None) -> None:
            self._task = task
            self._initial_messages = [_LLMMessage(role="user", content=task)]

        async def _run_llm_step(self, step: object, messages: list[object], execution: object) -> list[object]:
            idx = step.step_number - 1
            item = script[idx] if idx < len(script) else {"content": ""}
            calls.append(
                {
                    "step": step.step_number,
                    "last_user": messages[-1].content if messages and messages[-1].role == "user" else "",
                }
            )
            step.llm_response = _LLMResponse(content=str(item.get("content", "")))
            step._fake_final = bool(item.get("final", False))
            return [*messages, _LLMMessage(role="assistant", content=str(item.get("content", "")))]

        async def _finalize_step(self, step: object, messages: list[object], execution: object) -> None:
            execution.steps.append(step)
            if getattr(step, "_fake_final", False):
                execution.final_result = step.llm_response.content
                execution.agent_state = _AgentState.COMPLETED

        async def _close_tools(self) -> None:
            pass

    def _mod(name: str, **attrs: object) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = []  # type: ignore[attr-defined]
        for key, val in attrs.items():
            setattr(mod, key, val)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    trae_pkg = _mod("trae_agent")
    agent_pkg = _mod("trae_agent.agent")
    tools_pkg = _mod("trae_agent.tools")
    utils_pkg = _mod("trae_agent.utils")
    llm_pkg = _mod("trae_agent.utils.llm_clients")
    basics_mod = _mod(
        "trae_agent.agent.agent_basics",
        AgentExecution=_AgentExecution,
        AgentState=_AgentState,
        AgentStep=_AgentStep,
        AgentStepState=_AgentStepState,
    )
    trae_mod = _mod("trae_agent.agent.trae_agent", TraeAgent=_TraeAgent)
    bash_mod = _mod("trae_agent.tools.bash_tool", _BashSession=_BashSession)
    base_mod = _mod("trae_agent.tools.base", ToolExecResult=_ToolExecResult)
    config_mod = _mod(
        "trae_agent.utils.config",
        ModelConfig=_Config,
        ModelProvider=_Config,
        TraeAgentConfig=_Config,
    )
    llm_basics_mod = _mod(
        "trae_agent.utils.llm_clients.llm_basics",
        LLMMessage=_LLMMessage,
        LLMResponse=_LLMResponse,
    )
    trae_pkg.agent = agent_pkg
    trae_pkg.tools = tools_pkg
    trae_pkg.utils = utils_pkg
    agent_pkg.agent_basics = basics_mod
    agent_pkg.trae_agent = trae_mod
    tools_pkg.bash_tool = bash_mod
    tools_pkg.base = base_mod
    utils_pkg.config = config_mod
    utils_pkg.llm_clients = llm_pkg
    llm_pkg.llm_basics = llm_basics_mod

    work = tmp_path / "work"
    work.mkdir()
    prompt = tmp_path / "prompt.md"
    prompt.write_text("solve task", encoding="utf-8")
    result_path = tmp_path / "result.json"
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-test-key")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "worker_trae.py",
            "--repo-path", str(tmp_path / "stub_repo"),
            "--probe-path", str(ROOT / "tools" / "rq4-probe"),
            "--arm", "baseline_method",
            "--work-dir", str(work),
            "--prompt-file", str(prompt),
            "--proxy-base-url", "http://127.0.0.1:1",
            "--model", "deepseek-chat",
            "--backend-python", sys.executable,
            "--max-steps", "60",
            "--mwl-initial-turns", str(initial_turns),
            "--mwl-extension-turns", str(extension_turns),
            "--timeout-s", "10",
            "--steps-jsonl", str(tmp_path / "steps.jsonl"),
            "--result-json", str(result_path),
        ],
    )
    old_cwd = os.getcwd()
    old_path = list(sys.path)
    old_meta = list(sys.meta_path)
    try:
        with pytest.raises(SystemExit) as exc:
            exec(
                compile(runner._TRAE_WORKER_CODE, "<generated_trae_worker>", "exec"),
                {"__name__": "__main__"},
            )
        assert exc.value.code == 0
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_path
        sys.meta_path[:] = old_meta
    return json.loads(result_path.read_text(encoding="utf-8")), calls


def test_generated_trae_worker_loop_grants_extension_on_request_and_timing(
    runner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result, calls = _run_generated_trae_worker(
        runner,
        monkeypatch,
        tmp_path,
        initial_turns=4,
        extension_turns=2,
        script=[
            {"content": "working 1"},
            {"content": "need more\nREQUEST_EXTENSION"},
            {"content": "working 3"},
            {"content": "working 4"},
            {"content": "done", "final": True},
        ],
    )
    assert [c["step"] for c in calls] == [1, 2, 3, 4, 5]
    # on_turn_start already incremented turns_used: reminder lands at step 2 == Q50-2.
    assert "[More with Less] 2 turns remaining" not in str(calls[0]["last_user"])
    assert "(2/4)" in str(calls[1]["last_user"])
    assert "REQUEST_EXTENSION" in str(calls[1]["last_user"])
    assert "[More with Less]" not in str(calls[2]["last_user"])
    assert result["mwl_turns_used"] == 5
    assert result["mwl_extension_used"] is True
    assert result["extension_requested"] is True
    assert result["extension_granted"] is True
    assert result["extension_reason"] == "model_explicit_extension_request"
    assert result["mwl_hard_stopped"] is False


def test_generated_trae_worker_loop_without_request_stops_at_q50(
    runner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result, calls = _run_generated_trae_worker(
        runner,
        monkeypatch,
        tmp_path,
        initial_turns=4,
        extension_turns=2,
        script=[{"content": "working"}] * 4,
    )
    assert [c["step"] for c in calls] == [1, 2, 3, 4]
    assert "(2/4)" in str(calls[1]["last_user"])
    assert result["mwl_turns_used"] == 4
    assert result["mwl_extension_used"] is False
    assert result["extension_requested"] is False
    assert result["extension_granted"] is False
    assert result["extension_reason"] == "no_explicit_extension_request"
    assert result["mwl_hard_stopped"] is True


def test_generated_trae_worker_loop_zero_extension_never_reminds_or_grants(
    runner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result, calls = _run_generated_trae_worker(
        runner,
        monkeypatch,
        tmp_path,
        initial_turns=3,
        extension_turns=0,
        script=[
            {"content": "REQUEST_EXTENSION"},
            {"content": "working"},
            {"content": "working"},
        ],
    )
    assert [c["step"] for c in calls] == [1, 2, 3]
    assert result["mwl_turns_used"] == 3
    assert result["mwl_extension_used"] is False
    assert result["extension_requested"] is True
    assert result["extension_granted"] is False
    assert result["extension_reason"] == "single_extension_disabled"
    assert result["mwl_hard_stopped"] is True
    for call in calls:
        user = str(call["last_user"])
        assert "REQUEST_EXTENSION" not in user
        assert "extension available" not in user
