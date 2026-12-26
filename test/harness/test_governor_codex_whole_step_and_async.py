"""Tests for Sprint Track B: governor whole_step, async request_kind, and sessions hot-path."""

from __future__ import annotations

import json
import threading
import time
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from src.engine.agent_adapters.claude_online import CLAUDE_NATIVE_CAPABILITIES
from src.engine.agent_adapters.codex import (
    CODEX_NATIVE_CAPABILITIES,
    validate_codex_0160_output,
)
from src.engine.balance.lightweight_loop import LightweightBalanceLoop
from src.engine.detection.redundancy.online_engine import OnlineDetectionSession
from src.engine.detection.redundancy.online_governor import OnlineGovernor
from src.engine.detection.redundancy.online_runtime import (
    POLICY_REVISION,
    SemanticRuntime,
    build_stage25_policy,
)
from src.engine.detection.redundancy.request_detection import RQ1Detector
from src.engine.modeling.graph.direct_agent import (
    DirectGraphContext,
    DirectGraphDialect,
)
from src.engine.modeling.metrics.rq4_accounting import (
    RawUsageRecord,
    TrajectoryLedger,
    UsageRole,
    make_attempt_id,
)
from src.engine.modeling.observation.actions import adapt_call
from src.engine.modeling.observation.records import PendingCall, ReplayEvent
from src.harness.receipt_store import Receipt
from src.harness.user_plugin import sessions as sessions_mod
from src.harness.user_plugin.config import PluginConfig
from src.harness.user_plugin.sessions import DEFAULT_RUN_ID, SessionManager
from src.harness.user_plugin.telemetry import (
    SessionLedgerStore,
    TelemetryLogger,
)
from src.harness.user_plugin.usage import UsageSnapshot


def _make_direct_context(host: str) -> DirectGraphContext:
    dialect_name = {
        "claude": "entire-claude",
        "codex": "entire-codex",
        "dsh": "dsh-oss",
    }[host]
    trace_ctx = {
        "source": "github",
        "channel": f"{host}-native-hook",
        "dialect": dialect_name,
        "path_platform": "posix",
        "cwd": None,
    }
    return DirectGraphContext(
        dialect=DirectGraphDialect(
            node_prefix="",
            source_ref_type=f"{host}_hook",
            tool_call_ref_type=f"{host}_tool_use",
            edge_prefix="RQ4",
        ),
        project_tool=lambda *args, **kwargs: None,
        scoped_action_key=lambda sid, rid, aid, cid: f"{sid}:{cid}",
        adapt_call=lambda call, ev: adapt_call(
            call, trace_ctx, cwd=ev.cwd if ev is not None else None
        ),
    )


def _make_governor(
    *, host: str, preset: str = "W1-MATURE-V29"
) -> tuple[OnlineGovernor, OnlineDetectionSession]:
    policy = build_stage25_policy(preset)
    caps = (
        CLAUDE_NATIVE_CAPABILITIES
        if host == "claude"
        else CODEX_NATIVE_CAPABILITIES
        if host == "codex"
        else frozenset({"pre_tool_deny", "prompt_context", "output_shaping"})
    )
    tid = "sess"
    session = OnlineDetectionSession(
        _make_direct_context(host),
        session_id=tid,
        policy=policy,
        detector=RQ1Detector(mode="structure-only"),
    )
    governor = OnlineGovernor(
        session,
        policy=policy,
        host_capabilities=caps,
        balance=LightweightBalanceLoop(),
        scope=(host, "run-1", tid, "main", 0),
        ledger=TrajectoryLedger(
            task_id="task-track-b",
            harness=host,
            model_id="deepseek-chat",
        ),
    )
    return governor, session


def _prompt_event(text: str, *, event_id: str = "ev-prompt-1") -> ReplayEvent:
    return ReplayEvent(
        event_id=event_id,
        trace_id="sess",
        order_key=(0,),
        kind="message",
        role="user",
        origin="human",
        content=text,
        visible_text=text,
    )


def _call(
    call_id: str,
    tool_name: str,
    arguments: dict[str, Any],
    *,
    seq: int,
    step_id: str | None = None,
    output_text: str = "ok",
) -> tuple[PendingCall, ReplayEvent, ReplayEvent]:
    pending = PendingCall(
        trace_id="sess",
        call_id=call_id,
        original_call_id=None,
        message_index=seq,
        call_index=0,
        tool_name_raw=tool_name,
        arguments_raw=json.dumps(arguments),
        arguments=arguments,
        argument_status="valid",
    )
    source_ref: dict[str, Any] = {}
    if step_id is not None:
        source_ref["decision_batch_id"] = step_id
        source_ref["model_decision_id"] = step_id
    pre_ev = ReplayEvent(
        event_id=f"pre-{call_id}",
        trace_id="sess",
        order_key=(seq,),
        kind="tool_call",
        call_id=call_id,
        tool_name_raw=tool_name,
        arguments=arguments,
        argument_status="valid",
        cwd="/repo",
        source_ref=source_ref,
    )
    post_ref = dict(source_ref)
    post_ref["content"] = output_text
    post_ev = ReplayEvent(
        event_id=f"post-{call_id}",
        trace_id="sess",
        order_key=(seq, 1),
        kind="tool_result",
        call_id=call_id,
        tool_name_raw=tool_name,
        status="success",
        content=output_text,
        cwd="/repo",
        source_ref=post_ref,
    )
    return pending, pre_ev, post_ev


def _cfg(tmp_path: Path, **overrides: Any) -> PluginConfig:
    base: dict[str, Any] = {
        "state_dir": str(tmp_path / "state"),
        "api_key": None,
        "api_key_env": "TOKENGUARD_TEST_MISSING_KEY",
        "semantic_mode_preference": "local_only",
        "mode": "active",
    }
    base.update(overrides)
    return PluginConfig(**base)


def _claude_event(
    hook_event_name: str,
    session_id: str,
    *,
    extra_payload: dict[str, Any] | None = None,
    event_id: str | None = None,
    is_probe: bool | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "hook_event_name": hook_event_name,
        "session_id": session_id,
    }
    if extra_payload:
        payload.update(extra_payload)
    event: dict[str, Any] = {
        "kind": "hook",
        "session_id": session_id,
        "hook_event_name": hook_event_name,
        "payload": payload,
    }
    if event_id is not None:
        event["event_id"] = event_id
    if is_probe is not None:
        event["is_probe"] = is_probe
    return event


def _codex_event(
    hook_event_name: str,
    session_id: str,
    *,
    extra_payload: dict[str, Any] | None = None,
    event_id: str | None = None,
    is_probe: bool | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "hook_event_name": hook_event_name,
        "session_id": session_id,
    }
    if extra_payload:
        payload.update(extra_payload)
    event: dict[str, Any] = {
        "session_id": session_id,
        "hook_event_name": hook_event_name,
        "payload": payload,
    }
    if event_id is not None:
        event["event_id"] = event_id
    if is_probe is not None:
        event["is_probe"] = is_probe
    return event


# ---------------------------------------------------------------------------
# 1. P0 whole_step=True on Claude Code & Codex unlocks finish & write_check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("host", ["claude", "codex"])
def test_non_dsh_whole_step_unlocks_finish_and_write_check(host: str) -> None:
    governor, session = _make_governor(host=host, preset="W1-MATURE-V29")
    staged = governor._staged_levers
    assert staged is not None
    assert staged.finish is not None

    class _StubClient:
        def __init__(self) -> None:
            self.prompts: list[str] = []

        def verify_json(self, prompt: str, parse: Any, *, reasoning: bool) -> Any:
            self.prompts.append(prompt)
            if '"kind"' in prompt:
                return parse(
                    json.dumps(
                        {
                            "kind": "change",
                            "first": "",
                            "items": ["Fix helper.py", "Run pytest"],
                        }
                    )
                )
            return parse(
                json.dumps(
                    {
                        "items": [
                            {
                                "need": "Fix helper.py",
                                "status": "delivered",
                                "evidence": "edited",
                            },
                            {
                                "need": "Run pytest",
                                "status": "delivered",
                                "evidence": "pytest passed",
                            },
                        ]
                    }
                )
            )

    client = _StubClient()
    session.attach_semantics(
        SimpleNamespace(f6_client=client, deadline=lambda: float("inf"))
    )
    governor.handle_lifecycle_event(
        _prompt_event("Fix helper.py and run pytest to verify.")
    )

    write_tool = "Write" if host == "claude" else "edit"
    # Step 1: edit file (split write #1) — no observe_step_size() called!
    c1, pre1, post1 = _call(
        "c1",
        write_tool,
        {"file_path": "/repo/helper.py", "content": "def f():\n    return 1\n"},
        seq=1,
        step_id="b1",
    )
    assert governor.handle_pre_tool_call(
        turn_id="t1",
        attempt_id="c1",
        call=c1,
        event=pre1,
        tool_name=write_tool,
        tool_input=c1.arguments,
        cwd="/repo",
        is_final_deliverable=False,
        path_platform="posix",
    ).allow_execution
    governor.handle_post_tool_result(
        turn_id="t1",
        event=post1,
        call_succeeded=True,
        tool_name=write_tool,
        tool_input=c1.arguments,
        cwd="/repo",
        path_platform="posix",
        proof_facts={"output_text": "Wrote /repo/helper.py"},
    )
    # Without observe_step_size(), settled batch sets finish.whole_step=True!
    assert staged.finish.whole_step is True

    # Step 2: second split write triggers write_check because whole_step=True!
    c2, pre2, post2 = _call(
        "c2",
        write_tool,
        {"file_path": "/repo/helper2.py", "content": "def g():\n    return 2\n"},
        seq=2,
        step_id="b2",
    )
    governor.handle_pre_tool_call(
        turn_id="t1",
        attempt_id="c2",
        call=c2,
        event=pre2,
        tool_name=write_tool,
        tool_input=c2.arguments,
        cwd="/repo",
        is_final_deliverable=False,
        path_platform="posix",
    )
    decisions_2 = governor.handle_post_tool_result(
        turn_id="t1",
        event=post2,
        call_succeeded=True,
        tool_name=write_tool,
        tool_input=c2.arguments,
        cwd="/repo",
        path_platform="posix",
        proof_facts={"output_text": "Wrote /repo/helper2.py"},
    )
    assert any(
        d.audit.reason_code == "v23_write_check" and d.payload is not None
        for d in decisions_2
    )

    # Step 3: run verification command -> VerifiedFinishTracker is NOT blocked by step_not_whole!
    c3, pre3, post3 = _call(
        "c3",
        "exec_command" if host == "codex" else "Bash",
        {"cmd": "pytest -q"} if host == "codex" else {"command": "pytest -q"},
        seq=3,
        step_id="b3",
    )
    governor.handle_pre_tool_call(
        turn_id="t1",
        attempt_id="c3",
        call=c3,
        event=pre3,
        tool_name=c3.tool_name_raw,
        tool_input=c3.arguments,
        cwd="/repo",
        is_final_deliverable=False,
        path_platform="posix",
    )
    governor.handle_post_tool_result(
        turn_id="t1",
        event=post3,
        call_succeeded=True,
        tool_name=c3.tool_name_raw,
        tool_input=c3.arguments,
        cwd="/repo",
        path_platform="posix",
        proof_facts={"output_text": "2 passed in 0.12s"},
    )
    assert staged.finish.whole_step is True
    assert staged.finish.blocked_by() != "step_not_whole"


def test_parallel_unsettled_siblings_keep_whole_step_false_until_settled() -> None:
    governor, _session = _make_governor(host="claude", preset="W1-MATURE-V29")
    staged = governor._staged_levers
    assert staged is not None
    assert staged.finish is not None
    governor.handle_lifecycle_event(_prompt_event("Edit two files."))

    c1, pre1, post1 = _call(
        "c1",
        "write_file",
        {"file_path": "/repo/a.py", "content": "a = 1\n"},
        seq=1,
        step_id="parallel-batch",
    )
    c2, pre2, post2 = _call(
        "c2",
        "write_file",
        {"file_path": "/repo/b.py", "content": "b = 2\n"},
        seq=2,
        step_id="parallel-batch",
    )
    # Register BOTH siblings before settling c1.
    for c, pre in ((c1, pre1), (c2, pre2)):
        governor.handle_pre_tool_call(
            turn_id="t1",
            attempt_id=c.call_id,
            call=c,
            event=pre,
            tool_name="write_file",
            tool_input=c.arguments,
            cwd="/repo",
            is_final_deliverable=False,
            path_platform="posix",
        )

    # Set whole_step to False sentinel to verify unsettled sibling does NOT flip it True.
    staged.finish.whole_step = False
    governor.handle_post_tool_result(
        turn_id="t1",
        event=post1,
        call_succeeded=True,
        tool_name="write_file",
        tool_input=c1.arguments,
        cwd="/repo",
        path_platform="posix",
        proof_facts={"output_text": "ok"},
    )
    assert staged.finish.whole_step is False

    # Once c2 settles, the batch is complete and whole_step becomes True.
    governor.handle_post_tool_result(
        turn_id="t1",
        event=post2,
        call_succeeded=True,
        tool_name="write_file",
        tool_input=c2.arguments,
        cwd="/repo",
        path_platform="posix",
        proof_facts={"output_text": "ok"},
    )
    assert staged.finish.whole_step is True


def test_dsh_observe_step_size_still_gates_whole_step() -> None:
    governor, _session = _make_governor(host="dsh", preset="W1-MATURE-V29")
    staged = governor._staged_levers
    assert staged is not None
    assert staged.finish is not None
    governor.handle_lifecycle_event(_prompt_event("Edit two files."))
    governor.observe_step_size("dsh-step-1", 2)
    staged.finish.whole_step = False

    c1, pre1, post1 = _call(
        "c1",
        "write",
        {"file_path": "/repo/a.py", "content": "a = 1\n"},
        seq=1,
        step_id="dsh-step-1",
    )
    governor.handle_pre_tool_call(
        turn_id="t1",
        attempt_id="c1",
        call=c1,
        event=pre1,
        tool_name="write",
        tool_input=c1.arguments,
        cwd="/repo",
        is_final_deliverable=False,
        path_platform="posix",
    )
    governor.handle_post_tool_result(
        turn_id="t1",
        event=post1,
        call_succeeded=True,
        tool_name="write",
        tool_input=c1.arguments,
        cwd="/repo",
        path_platform="posix",
        proof_facts={"output_text": "ok"},
    )
    # Only 1 of 2 DSH step calls has started, so whole_step stays False.
    assert staged.finish.whole_step is False

    c2, pre2, post2 = _call(
        "c2",
        "write",
        {"file_path": "/repo/b.py", "content": "b = 2\n"},
        seq=2,
        step_id="dsh-step-1",
    )
    governor.handle_pre_tool_call(
        turn_id="t1",
        attempt_id="c2",
        call=c2,
        event=pre2,
        tool_name="write",
        tool_input=c2.arguments,
        cwd="/repo",
        is_final_deliverable=False,
        path_platform="posix",
    )
    governor.handle_post_tool_result(
        turn_id="t1",
        event=post2,
        call_succeeded=True,
        tool_name="write",
        tool_input=c2.arguments,
        cwd="/repo",
        path_platform="posix",
        proof_facts={"output_text": "ok"},
    )
    assert staged.finish.whole_step is True


@pytest.mark.parametrize(
    ("host", "expected_whole_step"),
    [("dsh", False), ("claude", True), ("codex", True)],
)
def test_missing_step_size_uses_host_whole_step_policy(
    host: str, expected_whole_step: bool
) -> None:
    governor, _session = _make_governor(host=host, preset="W1-MATURE-V30")
    staged = governor._staged_levers
    assert staged is not None
    assert staged.finish is not None
    governor.handle_lifecycle_event(_prompt_event("Edit app.py."))
    staged.finish.whole_step = not expected_whole_step

    call, pre, post = _call(
        "c1",
        "write",
        {"file_path": "/repo/app.py", "content": "answer = 42\n"},
        seq=1,
        step_id="unknown-size",
    )
    governor.handle_pre_tool_call(
        turn_id="t1",
        attempt_id=call.call_id,
        call=call,
        event=pre,
        tool_name=call.tool_name_raw,
        tool_input=call.arguments,
        cwd="/repo",
        is_final_deliverable=False,
        path_platform="posix",
    )
    assert governor._step_sizes.get("unknown-size") is None
    governor.handle_post_tool_result(
        turn_id="t1",
        event=post,
        call_succeeded=True,
        tool_name=call.tool_name_raw,
        tool_input=call.arguments,
        cwd="/repo",
        path_platform="posix",
        proof_facts={"output_text": "ok"},
    )
    assert staged.finish.whole_step is expected_whole_step


# ---------------------------------------------------------------------------
# 2. Async request_kind pre-fetch on UserPromptSubmit -> 0ms hit on PostToolUse
# ---------------------------------------------------------------------------


def test_async_request_kind_prefetch_warms_cache_for_zero_ms_post_tool_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = threading.Event()
    release = threading.Event()
    threads: list[threading.Thread] = []

    def verify(_prompt: str, parse: Any, *, reasoning: bool) -> Any:
        started.set()
        assert release.wait(timeout=5.0)
        return parse(
            json.dumps({"kind": "change", "first": "", "items": ["Update app.py"]})
        )

    verify_json = Mock(side_effect=verify)
    prefetch = OnlineGovernor.prefetch_request_kind_async

    @wraps(prefetch)
    def capture_thread(
        self: OnlineGovernor, *args: Any, **kwargs: Any
    ) -> threading.Thread | None:
        thread = prefetch(self, *args, **kwargs)
        if thread is not None:
            threads.append(thread)
        return thread

    monkeypatch.setattr(OnlineGovernor, "prefetch_request_kind_async", capture_thread)

    class _StubIntentProvider:
        is_available = True

        def close(self) -> None:
            return None

    def _semantic_factory(
        _cfg_obj: PluginConfig, _model: str, _timeout_s: float
    ) -> SemanticRuntime:
        return SemanticRuntime(
            intent_provider=_StubIntentProvider(),
            f6_client=SimpleNamespace(verify_json=verify_json),
            intent_model="deepseek-chat",
            f6_model="deepseek-chat",
            revision=POLICY_REVISION,
            deadline=lambda: float("inf"),
            emit=lambda _row: None,
            next_id=lambda: "req-1",
            test_only=True,
        )

    cfg = _cfg(
        tmp_path,
        api_key="sk-test-fake-key",
        semantic_mode_preference="full",
    )
    mgr = SessionManager(
        cfg, environ={}, semantic_factory=_semantic_factory
    )
    request = "Update app.py to return 42."
    try:
        mgr.handle_wire_request(
            "claude",
            _claude_event(
                "UserPromptSubmit",
                "prefetch-sess",
                extra_payload={"prompt": request, "cwd": str(tmp_path)},
            ),
        )
        assert len(threads) == 1
        assert started.wait(timeout=2.0)
        assert threads[0].is_alive()
    finally:
        release.set()
        for thread in threads:
            thread.join(timeout=2.0)
    assert not threads[0].is_alive()

    scope = mgr._scopes[("claude", DEFAULT_RUN_ID, "prefetch-sess", "main", 0)]
    governor = scope.session.governor
    t1 = time.monotonic()
    kind = governor._staged_request_kind(
        request,
        event=_prompt_event(request),
        call_id="call-1",
    )
    lookup_elapsed = time.monotonic() - t1
    assert kind == "change"
    assert lookup_elapsed < 0.05
    verify_json.assert_called_once()


def test_async_request_kind_prefetch_fails_open_while_pending() -> None:
    governor, session = _make_governor(host="claude", preset="W1-MATURE-V30")
    started = threading.Event()
    release = threading.Event()

    def verify(_prompt: str, parse: Any, *, reasoning: bool) -> Any:
        if not started.is_set():
            started.set()
            assert release.wait(timeout=5.0)
        return parse(json.dumps({"kind": "change", "first": "", "items": []}))

    verify_json = Mock(side_effect=verify)
    session.attach_semantics(
        SimpleNamespace(
            f6_client=SimpleNamespace(verify_json=verify_json),
            deadline=lambda: float("inf"),
        )
    )
    request = "Update app.py to return 42."
    event = _prompt_event(request)
    governor.handle_lifecycle_event(event)
    thread = governor.prefetch_request_kind_async(request)
    assert thread is not None
    try:
        assert started.wait(timeout=2.0)
        lookup_start = time.monotonic()
        kind = governor._staged_request_kind(request, event=event, call_id="call-1")
        lookup_elapsed = time.monotonic() - lookup_start

        assert lookup_elapsed < 0.25
        assert kind == "unclear"
        assert thread.is_alive()
        verify_json.assert_called_once()
    finally:
        release.set()
        thread.join(timeout=2.0)
    assert not thread.is_alive()


def test_async_request_kind_prefetch_skips_in_local_only_and_swallows_errors() -> None:
    governor, session = _make_governor(host="codex", preset="W1-MATURE-V29")
    # Without f6_client (local_only), prefetch spawns no thread.
    assert governor.prefetch_request_kind_async("Fix bug") is None

    # With failing f6_client, prefetch swallows errors cleanly and clears inflight.
    class _BrokenClient:
        def verify_json(self, prompt: str, parse: Any, *, reasoning: bool) -> Any:
            raise RuntimeError("network down")

    session.attach_semantics(
        SimpleNamespace(f6_client=_BrokenClient(), deadline=lambda: float("inf"))
    )
    thread = governor.prefetch_request_kind_async("Fix bug")
    assert thread is not None
    thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert governor._request_kind_inflight == {}
    assert governor._request_kind_cache == {}


# ---------------------------------------------------------------------------
# 3. Non-blocking baseline usage discovery in _enroll_root
# ---------------------------------------------------------------------------


def test_enroll_root_baseline_usage_runs_in_background_without_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    called = threading.Event()

    def _slow_extract(host: str, session_id: str) -> UsageSnapshot:
        called.set()
        release.wait(timeout=5.0)
        return UsageSnapshot(
            host=host,
            session_id=session_id,
            source_path="/tmp/fake-native-log.jsonl",
            input_tokens=120,
            output_tokens=30,
            cache_read_tokens=0,
            cache_write_tokens=0,
            reasoning_tokens=0,
            total_tokens=150,
            model="claude-sonnet-4-6",
            usage_coverage="full",
            missing_reason=None,
        )

    monkeypatch.setattr(sessions_mod, "extract_session_usage", _slow_extract)
    cfg = _cfg(tmp_path)
    mgr = SessionManager(cfg, environ={})
    schedule = mgr._schedule_baseline_usage_discovery
    threads: list[threading.Thread] = []

    def capture_thread(
        host: str, session_id: str, record: sessions_mod.RootSessionRecord
    ) -> threading.Thread:
        thread = schedule(host, session_id, record)
        threads.append(thread)
        return thread

    monkeypatch.setattr(mgr, "_schedule_baseline_usage_discovery", capture_thread)
    try:
        t0 = time.monotonic()
        mgr.handle_wire_request("claude", _claude_event("Stop", "async-base"))
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0
        assert called.wait(timeout=2.0)
        assert len(threads) == 1
        root = mgr._roots[("claude", "async-base")]
        assert root.baseline_usage is None
        assert root.native_log_path is None
    finally:
        release.set()
        for thread in threads:
            thread.join(timeout=2.0)

    assert not threads[0].is_alive()
    assert root.baseline_usage is not None
    assert root.baseline_usage["total_tokens"] == 150
    assert root.native_log_path == "/tmp/fake-native-log.jsonl"
    persisted = SessionLedgerStore(cfg.state_dir).get_session("async-base")
    assert persisted is not None
    assert persisted["native_log_path"] == "/tmp/fake-native-log.jsonl"
    assert persisted["baseline_usage"]["total_tokens"] == 150


# ---------------------------------------------------------------------------
# 4. Doctor probes never pollute sessions, telemetry, or savings
# ---------------------------------------------------------------------------


def test_doctor_probes_do_not_enroll_or_pollute_telemetry_and_savings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded: list[dict[str, Any]] = []
    monkeypatch.setattr(
        sessions_mod,
        "record_savings_event",
        lambda *args, **kwargs: recorded.append({"args": args, "kwargs": kwargs}),
    )
    cfg = _cfg(tmp_path)
    mgr = SessionManager(cfg, environ={})

    claude_res = mgr.handle_wire_request(
        "claude",
        _claude_event("PreToolUse", "tokenguard-doctor-12345"),
    )
    codex_res = mgr.handle_wire_request(
        "codex",
        _codex_event("PreToolUse", "tokenguard-doctor-12345"),
    )
    dsh_res = mgr.handle_wire_request(
        "dsh",
        {
            "event": "tools/pre-execute",
            "session_id": "tokenguard-doctor-12345",
            "run_id": "doctor-probe",
            "agent_id": "doctor",
            "call_id": "doctor-call-1",
        },
    )
    explicit_probe = mgr.handle_wire_request(
        "claude",
        _claude_event("Stop", "normal-sess-id", is_probe=True),
    )

    assert claude_res == {"seq": 0, "body": {"output": {}}, "delivery_ids": []}
    assert codex_res == {"seq": 0, "body": {}, "delivery_ids": []}
    assert dsh_res == {
        "seq": 0,
        "body": {"decision": "allow"},
        "delivery_ids": [],
    }
    assert explicit_probe == {
        "seq": 0,
        "body": {"output": {}},
        "delivery_ids": [],
    }
    assert mgr.status_snapshot()["active_root_sessions"] == 0
    assert mgr._roots == {}
    assert mgr._scopes == {}
    assert SessionLedgerStore(cfg.state_dir).list_sessions() == []
    assert TelemetryLogger(cfg.state_dir).read_events() == []
    assert recorded == []


# ---------------------------------------------------------------------------
# 5. lever_ids, aux_* usage flushing, and record_savings_event contract
# ---------------------------------------------------------------------------


def test_lever_ids_aux_usage_flushing_and_savings_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    savings_calls: list[dict[str, Any]] = []

    def _fake_record_savings(state_dir: Any, **kwargs: Any) -> None:
        savings_calls.append({"state_dir": state_dir, **kwargs})

    monkeypatch.setattr(
        sessions_mod, "record_savings_event", _fake_record_savings
    )
    cfg = _cfg(tmp_path, mode="active")
    mgr = SessionManager(cfg, environ={})

    target_file = tmp_path / "big.py"
    target_file.write_text("x" * 4000, encoding="utf-8")

    # Enroll session and cache an observed tool output size.
    mgr.handle_wire_request(
        "claude",
        _claude_event(
            "PostToolUse",
            "sav-sess",
            extra_payload={
                "tool_name": "Read",
                "tool_input": {"file_path": str(target_file)},
                "tool_response": "x" * 4000,
                "tool_use_id": "call-read-1",
                "cwd": str(tmp_path),
            },
        ),
    )
    root = mgr._roots[("claude", "sav-sess")]
    scope = mgr._scopes[("claude", DEFAULT_RUN_ID, "sav-sess", "main", 0)]

    # Simulate a revision-0 incomplete aux attempt (must not flush yet).
    att_id = make_attempt_id("run-1", "main", "req-1", 1)
    root.ledger.record_usage(
        RawUsageRecord(
            role=UsageRole.TOOL_F6,
            model_id="deepseek-chat",
            attempt_id=att_id,
            status="unknown",
            input_tokens=None,
            output_tokens=None,
            input_includes_cache=True,
        ),
        revision=0,
    )
    # Update to revision-1 complete usage (with cache read tokens included).
    root.ledger.record_usage(
        RawUsageRecord(
            role=UsageRole.TOOL_F6,
            model_id="deepseek-chat",
            attempt_id=att_id,
            status="ok",
            input_tokens=1000,
            output_tokens=200,
            cache_read_tokens=800,
            cache_write_tokens=0,
            input_includes_cache=True,
        ),
        revision=1,
    )

    # Mock a BLOCK_PRE deny delivery registered in governor._deliveries.
    deny_did = "deliv-a1-1"
    scope.session.governor._deliveries[deny_did] = SimpleNamespace(
        subtype="A.1",
        audit=SimpleNamespace(reason_code="repeat_read_unchanged"),
    )

    def _deny_handle(_bound: Any, _data: Any) -> Receipt:
        return Receipt(
            seq=0,
            body={
                "output": {
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "deny",
                        "permissionDecisionReason": "Already read unchanged.",
                    }
                }
            },
            delivery_ids=(deny_did,),
            written_delivery_ids=(deny_did,),
        )

    scope.adapter.handle_bound = _deny_handle  # type: ignore[method-assign]
    mgr.handle_wire_request(
        "claude",
        _claude_event(
            "PreToolUse",
            "sav-sess",
            extra_payload={
                "tool_name": "Read",
                "tool_input": {"file_path": str(target_file)},
                "tool_use_id": "call-read-2",
                "cwd": str(tmp_path),
            },
        ),
    )

    assert len(savings_calls) == 1
    call = savings_calls[0]
    assert call["state_dir"] == cfg.state_dir
    assert call["host"] == "claude"
    assert call["session_id"] == "sav-sess"
    assert call["tool_name"] == "Read"
    assert call["decision"] == "deny"
    assert call["lever_ids"] == ("A.1",)
    assert call["subtype"] == "A.1"
    assert call["reason_code"] == "repeat_read_unchanged"
    # 4000 chars // 4 + 250 = 1250 input, 60 output
    assert call["est_saved_input_tokens"] == 1250
    assert call["est_saved_output_tokens"] == 60
    assert call["aux_input_tokens"] == 1000
    assert call["aux_output_tokens"] == 200
    assert call["aux_cost_usd"] > 0.0
    assert call["aux_model"] == "deepseek-chat"
    assert call["main_model"] is None

    # A second event must NOT double-count the already flushed attempt!
    scope.adapter.handle_bound = lambda _b, _d: Receipt(
        seq=0, body={"output": {}}, delivery_ids=()
    )  # type: ignore[method-assign]
    mgr.handle_wire_request(
        "claude", _claude_event("Stop", "sav-sess", event_id="stop-after-deny")
    )
    assert len(savings_calls) == 1

    # Verify telemetry logged lever_ids and aux_* fields.
    events = TelemetryLogger(cfg.state_dir).read_events(
        root_session_id="sav-sess"
    )
    deny_ev = [e for e in events if e.get("decision") == "deny"][0]
    assert deny_ev["lever_ids"] == ["A.1"]
    assert deny_ev["aux_input_tokens"] == 1000
    assert deny_ev["aux_output_tokens"] == 200
    assert deny_ev["aux_cost_usd"] > 0.0
    assert deny_ev["model"] == "deepseek-chat"

    # Observe mode: est_saved_* must be 0, while aux overhead is still recorded.
    mgr.set_mode("observe")
    mgr.handle_wire_request(
        "claude", _claude_event("Stop", "obs-sess", event_id="obs-init")
    )
    obs_root = mgr._roots[("claude", "obs-sess")]
    obs_scope = mgr._scopes[("claude", DEFAULT_RUN_ID, "obs-sess", "main", 0)]
    obs_att = make_attempt_id("run-1", "main", "obs-req", 1)
    obs_root.ledger.record_usage(
        RawUsageRecord(
            role=UsageRole.TOOL_INTENT,
            model_id="deepseek-chat",
            attempt_id=obs_att,
            status="ok",
            input_tokens=500,
            output_tokens=50,
            cache_read_tokens=0,
            cache_write_tokens=0,
            input_includes_cache=True,
        ),
        revision=0,
    )
    obs_scope.adapter.handle_bound = _deny_handle  # type: ignore[method-assign]
    mgr.handle_wire_request(
        "claude",
        _claude_event(
            "PreToolUse",
            "obs-sess",
            extra_payload={
                "tool_name": "Read",
                "tool_input": {"file_path": str(target_file)},
                "tool_use_id": "call-obs-1",
                "cwd": str(tmp_path),
            },
        ),
    )
    assert len(savings_calls) == 2
    obs_call = savings_calls[1]
    assert obs_call["est_saved_input_tokens"] == 0
    assert obs_call["est_saved_output_tokens"] == 0
    assert obs_call["aux_input_tokens"] == 500
    assert obs_call["aux_output_tokens"] == 50


def test_dsh_shape_post_computes_char_delta_savings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    savings_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        sessions_mod,
        "record_savings_event",
        lambda state_dir, **kwargs: savings_calls.append(kwargs),
    )
    cfg = _cfg(tmp_path, mode="active")
    mgr = SessionManager(cfg, environ={})
    init_ev = {
        "event": "tools/pre-execute",
        "session_id": "dsh-sav",
        "run_id": "r1",
        "agent_id": "main",
        "cwd": str(tmp_path),
        "call_id": "c1",
        "attempt_id": "c1",
        "turn_id": "t1",
        "tool_name": "shell",
        "tool_input": {"command": "pytest"},
        "is_final_deliverable": False,
        "generation": 0,
    }
    mgr.handle_wire_request("dsh", init_ev)
    scope = mgr._scopes[("dsh", "r1", "dsh-sav", "main", 0)]
    scope.session.governor._deliveries["shape-1"] = SimpleNamespace(
        subtype="F.4",
        audit=SimpleNamespace(reason_code="output_folded"),
    )
    scope.adapter.handle_bound = lambda _b, _d: Receipt(
        seq=0,
        body={"replacement_content": "[pointer: 400 chars]"},
        delivery_ids=("shape-1",),
        written_delivery_ids=("shape-1",),
    )  # type: ignore[method-assign]
    mgr.handle_wire_request(
        "dsh",
        {
            **init_ev,
            "event": "tools/post-execute",
            "tool_output": {"content": "L" * 8020},
            "is_error": False,
        },
    )
    assert len(savings_calls) == 1
    assert savings_calls[0]["decision"] == "shape"
    assert savings_calls[0]["est_saved_input_tokens"] == (8020 - 20) // 4
    assert savings_calls[0]["est_saved_output_tokens"] == 0


# ---------------------------------------------------------------------------
# 6. Proactive Turn-1 steering + Large-output narrowing on Claude & Codex
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("host", ["claude", "codex"])
def test_v29_retains_turn1_steering_and_large_output_narrowing(
    tmp_path: Path, host: str
) -> None:
    # The canonical config spelling is also the default selector for V30.
    cfg = _cfg(tmp_path, preset="w1_mature_v29")
    mgr = SessionManager(cfg, environ={})
    make_ev = _claude_event if host == "claude" else _codex_event

    # Turn 1 prompt receives concise-execution steering once.
    env1 = mgr.handle_wire_request(
        host,
        make_ev(
            "UserPromptSubmit",
            f"proactive-{host}",
            extra_payload={"prompt": "Fix the bug in parser.py", "cwd": str(tmp_path)},
        ),
    )
    assert mgr._roots[(host, f"proactive-{host}")].resolved_base_preset == "W1-MATURE-V29"
    assert len(env1["delivery_ids"]) == 1
    did_turn1 = env1["delivery_ids"][0]
    assert did_turn1.startswith("tg-turn1-steer:")
    if host == "claude":
        specific = env1["body"]["output"]["hookSpecificOutput"]
    else:
        specific = env1["body"]["hookSpecificOutput"]
    assert specific["hookEventName"] == "UserPromptSubmit"
    assert "concise" in specific["additionalContext"].lower()

    # Synthetic ACK is handled cleanly without touching the host adapter.
    ack_res = mgr.handle_wire_request(
        host,
        {
            "kind": "ack",
            "session_id": f"proactive-{host}",
            "delivery_ids": [did_turn1],
            "stage": "written",
            "evidence_id": "ev-ack-1",
        },
    )
    assert ack_res["body"] == {"acked": True}

    # Turn 2 prompt does NOT re-emit Turn-1 steering; it emits the compact
    # cross-turn delta reminder instead.
    env2 = mgr.handle_wire_request(
        host,
        make_ev(
            "UserPromptSubmit",
            f"proactive-{host}",
            extra_payload={"prompt": "Now add another test", "cwd": str(tmp_path)},
        ),
    )
    assert len(env2["delivery_ids"]) == 1
    assert env2["delivery_ids"][0].startswith("tg-turn-delta-steer:")
    if host == "claude":
        specific2 = env2["body"]["output"]["hookSpecificOutput"]
    else:
        specific2 = env2["body"]["hookSpecificOutput"]
    assert "prior unmodified files remain in context" in (
        specific2["additionalContext"].lower()
    )

    # Small PostToolUse output (<12,000 chars) does NOT trigger F.4 narrowing.
    small_post = mgr.handle_wire_request(
        host,
        make_ev(
            "PostToolUse",
            f"proactive-{host}",
            extra_payload={
                "turn_id": "t1",
                "cwd": str(tmp_path),
                "tool_name": "Read" if host == "claude" else "read_file",
                "tool_input": {"file_path": str(tmp_path / "a.py")},
                "tool_use_id": "call-small",
                "tool_response": "small output",
            },
        ),
    )
    assert small_post["delivery_ids"] == []

    # Huge PostToolUse output (>12,000 chars) triggers compact 1-line F.4 narrowing.
    huge_post = mgr.handle_wire_request(
        host,
        make_ev(
            "PostToolUse",
            f"proactive-{host}",
            extra_payload={
                "turn_id": "t1",
                "cwd": str(tmp_path),
                "tool_name": "Read" if host == "claude" else "read_file",
                "tool_input": {"file_path": str(tmp_path / "huge.log")},
                "tool_use_id": "call-huge",
                "tool_response": "A" * 15_000,
            },
        ),
    )
    assert len(huge_post["delivery_ids"]) == 1
    assert huge_post["delivery_ids"][0].startswith("tg-f4-narrow:")
    if host == "claude":
        post_specific = huge_post["body"]["output"]["hookSpecificOutput"]
    else:
        validate_codex_0160_output(
            huge_post["body"], hook_event_name="PostToolUse"
        )
        post_specific = huge_post["body"]["hookSpecificOutput"]
    assert post_specific["hookEventName"] == "PostToolUse"
    assert "F.4" in post_specific["additionalContext"]
    assert "\n" not in post_specific["additionalContext"]

    # Observe mode suppresses BOTH Turn-1 steering and F.4 large-output narrowing.
    mgr.set_mode("observe")
    obs_turn1 = mgr.handle_wire_request(
        host,
        make_ev(
            "UserPromptSubmit",
            f"obs-{host}",
            extra_payload={"prompt": "Fix the bug", "cwd": str(tmp_path)},
        ),
    )
    obs_huge = mgr.handle_wire_request(
        host,
        make_ev(
            "PostToolUse",
            f"obs-{host}",
            extra_payload={
                "turn_id": "t1",
                "cwd": str(tmp_path),
                "tool_name": "Read" if host == "claude" else "read_file",
                "tool_input": {"file_path": str(tmp_path / "huge.log")},
                "tool_use_id": "call-huge-obs",
                "tool_response": "B" * 15_000,
            },
        ),
    )
    assert obs_turn1["delivery_ids"] == []
    assert obs_huge["delivery_ids"] == []


@pytest.mark.parametrize("host", ["claude", "codex"])
def test_default_v30_disables_f4_narrowing_and_emits_safe_concise_steering(
    tmp_path: Path, host: str
) -> None:
    mgr = SessionManager(_cfg(tmp_path), environ={})
    make_ev = _claude_event if host == "claude" else _codex_event
    session_id = f"default-v30-{host}"

    turn1 = mgr.handle_wire_request(
        host,
        make_ev(
            "UserPromptSubmit",
            session_id,
            extra_payload={"prompt": "Fix the bug in parser.py", "cwd": str(tmp_path)},
        ),
    )
    assert mgr._roots[(host, session_id)].resolved_base_preset == "W1-MATURE-V30"
    assert len(turn1["delivery_ids"]) == 1
    assert turn1["delivery_ids"][0].startswith("tg-turn1-steer:")
    specific = (
        turn1["body"]["output"]["hookSpecificOutput"]
        if host == "claude"
        else turn1["body"]["hookSpecificOutput"]
    )
    assert "make the requested change" not in specific["additionalContext"].lower()
    assert "when edits are requested" in specific["additionalContext"].lower()

    # Out-of-band >12k F.4 narrowing stays disabled on V30 (F.4 = OBSERVE_ONLY).
    huge_post = mgr.handle_wire_request(
        host,
        make_ev(
            "PostToolUse",
            session_id,
            extra_payload={
                "turn_id": "t1",
                "cwd": str(tmp_path),
                "tool_name": "Read" if host == "claude" else "read_file",
                "tool_input": {"file_path": str(tmp_path / "huge.log")},
                "tool_use_id": "call-huge",
                "tool_response": "A" * 15_000,
            },
        ),
    )
    assert huge_post["delivery_ids"] == []
    post_output = huge_post["body"]["output"] if host == "claude" else huge_post["body"]
    assert post_output == {}
