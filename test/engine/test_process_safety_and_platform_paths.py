from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from src.engine.agent_adapters import codex, dsh
from src.engine.agent_adapters.native_session import Binding
from src.engine.detection.redundancy.online_policy import AblationArm
from src.engine.detection.redundancy.online_runtime import POLICY_REVISION
from src.engine.detection.redundancy.realtime import guard as guard_module
from src.engine.detection.redundancy.realtime.dispositions import (
    Disposition,
    FrozenState,
)
from src.engine.detection.redundancy.realtime.guard import (
    CurrentStateGuard,
    FrozenEvaluation,
    SelectedLivePreview,
    disposition_fingerprint,
)
from src.engine.detection.redundancy.realtime.snapshot import ProcObs
from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
from src.engine.modeling.observation.records import PendingCall, ReplayEvent
from src.engine.platform.schemas.intervention import InterventionCreate
from src.engine.platform.schemas.redundancy import RuntimeOptions
from src.engine.platform.storage.models import MonitoringSettings
from src.engine.collection.monitoring.process_identity import SessionRootBinding
from src.harness.process_controller import (
    FakeProcessAdapter,
    OsProcessAdapter,
    ProcessController,
    ProcessControlResult,
)
from src.harness.span_pid_resolver import SpanPidResolution


@pytest.fixture
def interventions_module():
    # Import after the session's database-isolation fixture has configured a
    # throwaway database; the API module bootstraps storage during import.
    from src.engine.platform.api import interventions

    return interventions


def _call(tool_name: str, arguments: dict[str, object]) -> PendingCall:
    return PendingCall(
        trace_id="session",
        call_id="call",
        original_call_id="call",
        message_index=0,
        call_index=0,
        tool_name_raw=tool_name,
        arguments_raw=None,
        arguments=arguments,
        argument_status="valid",
    )


def _event(cwd: str | None) -> ReplayEvent:
    return ReplayEvent(
        event_id="event",
        trace_id="session",
        order_key=(0,),
        kind="tool_call",
        call_id="call",
        cwd=cwd,
    )


@pytest.mark.parametrize(
    ("module", "tool_name", "arguments"),
    [
        (dsh, "read", {"file_path": "D:/Repo/A.py"}),
        (codex, "read_file", {"path": "D:/Repo/A.py"}),
    ],
)
def test_unbound_graph_context_infers_windows_and_explicit_platform_wins(
    module, tool_name: str, arguments: dict[str, object], tmp_path: Path
) -> None:
    call = _call(tool_name, arguments)
    event = _event("D:/Repo")

    inferred = module._DIRECT_GRAPH_CONTEXT.adapt_call(call, event)
    assert inferred == module._graph_context(None).adapt_call(call, event)
    assert inferred == module._graph_context("windows").adapt_call(call, event)
    assert inferred != module._graph_context("posix").adapt_call(call, event)
    assert module._infer_path_platform(None, {"directory": r"\\server\share"}) == "windows"

    binding = Binding(
        scope=(module.__name__.rsplit(".", 1)[-1], "run", "session", "actor", 0),
        version="test",
        arm=AblationArm.VANILLA,
        revision=POLICY_REVISION,
        ledger=TrajectoryLedger(task_id="task", harness="test", model_id="model"),
        audit_path=tmp_path / "audit.jsonl",
        semantic=None,
        capabilities=frozenset(),
        path_platform="posix",
    )
    assert module._graph_context(binding.path_platform).adapt_call(call, event) != inferred
    assert binding.path_platform == "posix"


def test_path_platform_inference_uses_path_arguments_and_host_fallback() -> None:
    for module in (dsh, codex):
        assert module._infer_path_platform(None, {"target_file": r"C:\Repo\A.py"}) == "windows"
        assert module._infer_path_platform("/repo", {"path": "/repo/a.py"}) == (
            "windows" if os.name == "nt" else "posix"
        )


class _StickyProcessAdapter(FakeProcessAdapter):
    """SIGTERM succeeds but the process remains alive until resume/kill."""

    exit_on_resume = False

    def terminate(self, pid: int) -> bool:
        if pid not in self._alive or not self.terminate_result:
            return False
        self._terminate_calls.append(pid)
        return True

    def resume(self, pid: int) -> bool:
        resumed = super().resume(pid)
        if resumed and self.exit_on_resume:
            self._alive.discard(pid)
        return resumed


def test_terminate_tree_rejects_reused_pid_before_sigterm() -> None:
    adapter = FakeProcessAdapter()
    adapter.add_alive(41001, create_times={41001: 1.0})
    result = ProcessController(adapter, timeout=0).terminate_tree(
        [41001], expected_create_times={41001: 2.0}
    )

    assert result.status == "failed"
    assert result.stale_pids == [41001]
    assert adapter.terminate_calls == []
    assert adapter.kill_calls == []
    assert "stale=[41001]" in result.message


def test_terminate_tree_rechecks_identity_before_sigkill() -> None:
    adapter = _StickyProcessAdapter()
    adapter.add_alive(41002, create_times={41002: 1.0})
    adapter.create_time_sequence[41002] = [1.0, 2.0]
    result = ProcessController(adapter, timeout=0).terminate_tree(
        [41002], expected_create_times={41002: 1.0}
    )

    assert result.status == "executed"
    assert result.terminated_pids == [41002]
    assert result.killed_pids == []
    assert result.stale_pids == [41002]
    assert adapter.kill_calls == []


def test_terminate_tree_never_touches_protected_or_invalid_pids() -> None:
    adapter = FakeProcessAdapter()
    protected = [os.getpid(), os.getppid(), -1, 0, 41003]
    adapter.add_alive(*protected)
    result = ProcessController(adapter, timeout=0).terminate_tree(
        protected, protected_pids={41003}
    )

    assert result.status == "not_executable"
    assert adapter.terminate_calls == []
    assert adapter.kill_calls == []
    assert "protected=" in result.message


def test_terminate_tree_resumes_suspended_process_after_sigterm() -> None:
    adapter = _StickyProcessAdapter()
    adapter.exit_on_resume = True
    adapter.add_alive(41004, create_times={41004: 4.0})
    assert adapter.suspend(41004)

    result = ProcessController(adapter, timeout=0).terminate_tree(
        [41004],
        expected_create_times={41004: 4.0},
        resume_suspended=True,
    )

    assert result.status == "executed"
    assert result.terminated_pids == [41004]
    assert result.resumed_pids == [41004]
    assert result.killed_pids == []
    assert adapter.resume_calls == [41004]


@pytest.mark.skipif(os.name == "nt", reason="SIGSTOP/SIGCONT are POSIX-only")
def test_real_stopped_process_exits_gracefully_after_term_and_resume() -> None:
    script = (
        "import signal,time,sys;"
        "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0));"
        "print('ready', flush=True);"
        "time.sleep(30)"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout is not None
        assert process.stdout.readline().strip() == "ready"
        adapter = OsProcessAdapter()
        created = adapter.create_time(process.pid)
        assert created is not None
        os.kill(process.pid, signal.SIGSTOP)

        result = ProcessController(adapter, timeout=2.0).terminate_tree(
            [process.pid],
            expected_create_times={process.pid: created},
            resume_suspended=True,
        )

        assert process.wait(timeout=2.0) == 0
        assert result.terminated_pids == [process.pid]
        assert result.killed_pids == []
        assert result.resumed_pids == [process.pid]
    finally:
        if process.poll() is None:
            os.kill(process.pid, signal.SIGCONT)
            process.kill()
            process.wait(timeout=2.0)


class _RecordingController:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def terminate_tree(self, pid_tree: list[int], **kwargs) -> ProcessControlResult:
        self.calls.append({"pid_tree": list(pid_tree), **kwargs})
        return ProcessControlResult(
            status="executed", terminated_pids=list(pid_tree), message="ok"
        )


def _execute_through_controller(_db, controller, disposition, **_kwargs):
    result = controller.terminate_tree(list(disposition.pids))
    return SimpleNamespace(status=result.status, message=result.message)


def test_execute_selected_forwards_frozen_identities_and_protects_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_pid, target_pid = 42000, 42001
    controller = _RecordingController()
    guard = CurrentStateGuard(None, controller, None)
    disposition = Disposition("node", "kill", "structural", pids=[target_pid])
    fresh = FrozenEvaluation(
        {"node": disposition},
        frozenset({target_pid}),
        root_pid,
        create_times_by_pid={root_pid: 1.0, target_pid: 2.0},
    )
    monkeypatch.setattr(guard, "_evaluate_frozen_cycle", lambda *_a, **_k: fresh)
    monkeypatch.setattr(guard_module, "execute_disposition", _execute_through_controller)

    guard.execute_selected(
        "session",
        root_pid,
        {"finding": "node"},
        {"finding": disposition_fingerprint(disposition)},
        operation_prefix="operation",
    )

    assert controller.calls == [
        {
            "pid_tree": [target_pid],
            "expected_create_times": {root_pid: 1.0, target_pid: 2.0},
            "protected_pids": {root_pid},
            "resume_suspended": False,
        }
    ]


def test_execute_selected_blocks_pid_reuse_after_frozen_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_pid, target_pid = 42500, 42501
    adapter = FakeProcessAdapter()
    adapter.add_alive(target_pid, create_times={target_pid: 9.0})
    controller = ProcessController(adapter, timeout=0)
    guard = CurrentStateGuard(None, controller, None)
    disposition = Disposition("node", "kill", "structural", pids=[target_pid])
    fresh = FrozenEvaluation(
        {"node": disposition},
        frozenset({target_pid}),
        root_pid,
        create_times_by_pid={target_pid: 8.0},
    )
    monkeypatch.setattr(guard, "_evaluate_frozen_cycle", lambda *_a, **_k: fresh)
    monkeypatch.setattr(
        guard_module, "execute_disposition", _execute_through_controller
    )

    report = guard.execute_selected(
        "session",
        root_pid,
        {"finding": "node"},
        {"finding": disposition_fingerprint(disposition)},
        operation_prefix="operation",
    )

    assert report.status == "partial"
    assert adapter.terminate_calls == []
    assert adapter.kill_calls == []
    assert "stale" in (report.items[0].message or "")


def test_execute_selected_live_targets_resumes_frozen_target_on_sigterm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_pid, target_pid = 43000, 43001
    controller = _RecordingController()
    guard = CurrentStateGuard(None, controller, None)
    root = SessionRootBinding(
        session_id="session",
        generation=0,
        status="bound",
        pid=root_pid,
        create_time=10.0,
        provenance="launcher_or_hook_pid",
        can_authorize_kill=True,
        reason_code="ok",
    )
    graph = SimpleNamespace()
    frozen = FrozenState(
        graph=graph,
        observations=(
            ProcObs(root_pid, None, create_time=10.0),
            ProcObs(target_pid, root_pid, create_time=11.0),
        ),
        suspended_identities=((root_pid, 10.0), (target_pid, 11.0)),
    )
    disposition = Disposition(
        "node", "kill", "structural", pids=[root_pid, target_pid], pattern_id="pattern"
    )
    preview = SelectedLivePreview(
        {"finding": disposition}, {"finding": "fingerprint"}
    )
    target = SimpleNamespace(node_id="node")
    monkeypatch.setattr(guard, "_build_or_load_graph", lambda *_a, **_k: (graph, [], None))
    monkeypatch.setattr(guard, "_freeze_selected_live_state", lambda *_a, **_k: frozen)
    monkeypatch.setattr(
        guard, "_evaluate_selected_live_targets_frozen", lambda **_k: preview
    )
    monkeypatch.setattr(guard, "_resume_confirmed_identities", lambda *_a: None)
    monkeypatch.setattr(guard_module, "execute_disposition", _execute_through_controller)

    guard.execute_selected_live_targets(
        "session",
        root,
        {"finding": target},
        {"finding": "fingerprint"},
        operation_prefix="operation",
    )

    assert controller.calls == [
        {
            "pid_tree": [target_pid],
            "expected_create_times": {root_pid: 10.0, target_pid: 11.0},
            "protected_pids": {root_pid},
            "resume_suspended": True,
        }
    ]


def test_runtime_options_uses_absolute_posix_bash_default() -> None:
    options = RuntimeOptions(session_id="session", working_directory="/tmp")
    assert Path(options.bash_path).is_absolute()
    with pytest.raises(ValidationError):
        RuntimeOptions(
            session_id="session", working_directory="/tmp", bash_path="bin/bash"
        )


def test_windows_bash_default_is_git_bash(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.engine.platform.schemas import redundancy

    monkeypatch.setattr(redundancy.os, "name", "nt")
    assert redundancy._default_bash_path() == "C:/Program Files/Git/bin/bash.exe"


@pytest.mark.parametrize(
    ("level", "confirmed", "secondary", "status", "needs_secondary"),
    [
        (None, None, None, "denied", False),
        ("invalid", None, None, "denied", False),
        ("L3", None, None, "denied", False),
        ("L4", None, None, "denied", True),
        ("L4", None, True, "executed", False),
        ("L5", None, None, "executed", False),
        ("L5", False, True, "denied", False),
    ],
)
def test_cleanup_execution_uses_configured_level_and_explicit_confirmations(
    monkeypatch: pytest.MonkeyPatch,
    interventions_module,
    level: str | None,
    confirmed: bool | None,
    secondary: bool | None,
    status: str,
    needs_secondary: bool,
) -> None:
    interventions = interventions_module
    settings = None if level is None else MonitoringSettings(intervention_level=level)
    monkeypatch.setattr(interventions, "get_monitoring_settings", lambda _db: settings)
    monkeypatch.setattr(
        interventions, "_find_session_id_for_spans", lambda _db, _spans: "session"
    )
    adapter = FakeProcessAdapter()
    adapter.add_alive(44001)
    result = interventions._build_result_with_execution(
        InterventionCreate(action="cleanup_execute", span_ids=["span"]),
        db=object(),
        process_controller=ProcessController(adapter, timeout=0),
        span_pid_resolver=lambda *_a: SpanPidResolution(
            span_id="span",
            executable=True,
            pid_tree=[44001],
            reason="matched",
            binding_method="command_match",
            binding_confidence="high",
        ),
        confirmed=confirmed,
        secondary_confirmed=secondary,
    )

    assert result["results"][0]["status"] == status
    assert bool(result["requires_secondary_confirmation"]) is needs_secondary
    assert adapter.terminate_calls == ([44001] if status == "executed" else [])


def test_create_intervention_reads_strict_boolean_confirmations(
    monkeypatch: pytest.MonkeyPatch,
    interventions_module,
) -> None:
    interventions = interventions_module
    captured: dict[str, object] = {}

    def build(body, **kwargs):
        captured.update(kwargs)
        return {"action": body.action}

    class FakeDb:
        def add(self, row) -> None:
            row.id = "intervention"

        def commit(self) -> None:
            return None

        def refresh(self, _row) -> None:
            return None

    class FakeRequest:
        app = SimpleNamespace(state=SimpleNamespace(session_resource_monitor=None))

        async def json(self):
            return {
                "confirmed": False,
                "secondary_confirmed": True,
                "ignored_string": "false",
            }

    monkeypatch.setattr(interventions, "_ensure_system_records", lambda _db: "suggestion")
    monkeypatch.setattr(interventions, "_build_result_with_execution", build)

    asyncio.run(
        interventions.create_intervention(
            FakeRequest(),
            InterventionCreate(action="cleanup_execute"),
            FakeDb(),
        )
    )

    assert captured["confirmed"] is False
    assert captured["secondary_confirmed"] is True
