"""W1-MATURE-EXP unit tests: preset controls, scope separation, F.6 retirement.

Every test is deterministic and offline: semantic model interactions are
replaced by counting doubles, never a live transport.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.balance.lightweight_loop import LightweightBalanceLoop
from src.engine.detection.redundancy.online_engine import (
    IncrementalUnitDelta,
    OnlineDetectionSession,
)
from src.engine.detection.redundancy.online_governor import (
    OnlineGovernor,
    _EXPLORATION_DRIFT_FALLBACK_GUIDANCE,
)
from src.engine.detection.redundancy.online_policy import (
    AblationArm,
    InterventionAction,
    OnlinePolicyConfig,
)
from src.engine.detection.redundancy.online_runtime import (
    POLICY_REVISION,
    SemanticRuntime,
    build_governor,
    build_stage25_policy,
)
from src.engine.detection.redundancy.request_detection import RQ1Detector
from src.engine.evaluation.units import agent_message_indices, model_message_id
from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
from src.engine.modeling.observation.records import (
    PendingCall,
    ReplayEvent,
    TraceBundle,
)

RUNNER_DIR = Path(__file__).resolve().parents[4] / "tools" / "rq4-runner"
REPO_ROOT = RUNNER_DIR.parents[1]
for _path in (RUNNER_DIR, REPO_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

TID = "t"
SCOPE = ("host", "run", "sess", "actor", 0)

_NEW_MATURE_FIELDS = (
    "separate_authorized_and_evidence_scope",
    "enable_exploration_drift_semantic",
    "exploration_drift_streak_threshold",
    "exploration_drift_turn_threshold",
    "exploration_drift_max_calls",
    "exploration_drift_cooldown_calls",
)

_LEGACY_VARIANTS = (
    "V0-V3",
    "W1-V3",
    "W1-V3-F4SILENT",
    "W1-V3-B2",
    "W1-V3-FULL",
    "TERSE-PROMPT",
    "W1-OPT",
    "W1-UESC",
)


# -- shared fixtures --------------------------------------------------------


def _call(
    call_id: str,
    tool_name: str,
    arguments: dict,
    *,
    message_index: int = 0,
    batch_id: str | None = None,
) -> PendingCall:
    return PendingCall(
        trace_id=TID,
        call_id=call_id,
        original_call_id=None,
        message_index=message_index,
        call_index=0,
        tool_name_raw=tool_name,
        arguments_raw=json.dumps(arguments, sort_keys=True),
        arguments=dict(arguments),
        argument_status="valid",
        batch_id=batch_id,
    )


def _event(event_id: str, order: int, kind: str, **kwargs) -> ReplayEvent:
    return ReplayEvent(
        event_id=event_id,
        trace_id=TID,
        order_key=(order,),
        kind=kind,
        **kwargs,
    )


def _prompt(content: str) -> ReplayEvent:
    return _event(
        "prompt",
        0,
        "message",
        role="user",
        origin="human",
        content=content,
        visible_text=content,
    )


def _tool_call_event(
    call_id: str,
    order: int,
    tool_name: str,
    arguments: dict,
    *,
    cwd: str = "/repo",
) -> ReplayEvent:
    return _event(
        f"{call_id}-call",
        order,
        "tool_call",
        call_id=call_id,
        tool_name_raw=tool_name,
        arguments=dict(arguments),
        argument_status="valid",
        cwd=cwd,
    )


def _trace(
    calls: tuple[PendingCall, ...],
    events: tuple[ReplayEvent, ...],
) -> TraceBundle:
    return TraceBundle(
        trace_id=TID,
        source="github",
        channel="test",
        dialect="entire-claude",
        cwd="/repo",
        path_platform="posix",
        calls=calls,
        events=events,
    )


def _message_units(trace: TraceBundle) -> dict[str, str]:
    return {
        event_id: model_message_id(trace.trace_id, index)
        for event_id, index in agent_message_indices(
            trace, strict=False
        ).items()
    }


def _session(
    trace: TraceBundle, policy: OnlinePolicyConfig
) -> OnlineDetectionSession:
    return OnlineDetectionSession(
        offline_graph_context(trace),
        session_id=trace.trace_id,
        policy=policy,
        detector=RQ1Detector(mode="structure-only"),
        message_units=_message_units(trace),
    )


def _ledger() -> TrajectoryLedger:
    return TrajectoryLedger(task_id="task", harness="test", model_id="main")


# -- 1. W1-MATURE-EXP preset and F.6 retirement -----------------------------


def test_w1_mature_exp_preset_fields_and_f6_retired():
    for variant in ("W1-MATURE-EXP", "w1_mature_exp"):
        policy = build_stage25_policy(variant)
        assert policy.stage25_variant == "W1-MATURE-EXP"
        assert policy.detect_only is False
        assert policy.enable_f6_online is False
        assert policy.enable_f6_online_llm is False
        assert policy.max_intent_llm_calls_per_run == 0
        assert policy.separate_authorized_and_evidence_scope is True
        assert policy.enable_exploration_drift_semantic is True
        assert policy.exploration_drift_streak_threshold == 8
        assert policy.exploration_drift_turn_threshold == 5
        assert policy.exploration_drift_max_calls == 2
        assert policy.exploration_drift_cooldown_calls == 6
        assert policy.f4_guidance_mode == "v3_anchored"
        assert policy.f4_session_cap == 1

    import stage25_dev_dsh as dsh

    assert dsh.arm_for_variant("W1-MATURE-EXP") == "full"
    plan = dsh.plan_v3_dsh_dev("W1-MATURE-EXP", tasks=("17",))
    assert len(plan) == 1
    assert plan[0].variant == "W1-MATURE-EXP"
    assert plan[0].arm == "full"
    assert plan[0].wave == 5


# -- 2. legacy presets stay inert -------------------------------------------


def test_legacy_preset_digests_unchanged_and_no_v3_control_leak():
    for variant in _LEGACY_VARIANTS:
        policy = build_stage25_policy(variant)
        assert policy.separate_authorized_and_evidence_scope is False
        assert policy.enable_exploration_drift_semantic is False
        v3_controls = policy.canonical_policy_payload().get("v3_controls", {})
        for field in _NEW_MATURE_FIELDS:
            assert field not in v3_controls


# -- 3. policy validation ---------------------------------------------------


@pytest.mark.parametrize(
    "field,value",
    [
        ("exploration_drift_streak_threshold", True),
        ("exploration_drift_streak_threshold", 1),
        ("exploration_drift_turn_threshold", True),
        ("exploration_drift_turn_threshold", 0),
        ("exploration_drift_max_calls", True),
        ("exploration_drift_max_calls", -1),
        ("exploration_drift_cooldown_calls", True),
        ("exploration_drift_cooldown_calls", 0),
        ("separate_authorized_and_evidence_scope", 1),
        ("enable_exploration_drift_semantic", "yes"),
    ],
)
def test_policy_validation_rejects_invalid_mature_controls(field, value):
    with pytest.raises(ValueError):
        OnlinePolicyConfig(**{field: value})


# -- 4. scope separation ----------------------------------------------------


def test_scope_separation_explored_file_does_not_authorize_write():
    prompt = _prompt("Please edit src/a.py.")
    read_args = {"file_path": "/repo/other/b.py"}
    read_call = _call("r1", "Read", read_args, message_index=0)
    read_event = _tool_call_event("r1", 1, "Read", read_args)

    edit_other_args = {
        "file_path": "/repo/other/b.py",
        "old_string": "a",
        "new_string": "b",
    }
    edit_other_call = _call("e1", "Edit", edit_other_args, message_index=1)
    edit_other_event = _tool_call_event("e1", 2, "Edit", edit_other_args)

    edit_authorized_args = {
        "file_path": "/repo/src/a.py",
        "old_string": "a",
        "new_string": "b",
    }
    edit_authorized_call = _call(
        "e2", "Edit", edit_authorized_args, message_index=2
    )
    edit_authorized_event = _tool_call_event(
        "e2", 3, "Edit", edit_authorized_args
    )

    trace = _trace(
        (read_call, edit_other_call, edit_authorized_call),
        (prompt, read_event, edit_other_event, edit_authorized_event),
    )

    def _observed(policy: OnlinePolicyConfig) -> OnlineDetectionSession:
        session = _session(trace, policy)
        session.on_lifecycle_event(prompt)
        session.commit_tool_call(read_call, read_event)
        return session

    mature = _observed(build_stage25_policy("W1-MATURE-EXP"))
    assert mature._evaluate_scoped_zero_cost_intent_gate(
        None, {}, edit_other_call, edit_other_event
    ) == (True, "scoped_gate_e1_out_of_scope_first_write", ["other"])
    assert mature._evaluate_scoped_zero_cost_intent_gate(
        None, {}, edit_authorized_call, edit_authorized_event
    ) == (False, "pre_intent_gate_scoped_in_explored_scope", [])

    legacy = _observed(build_stage25_policy("W1-V3"))
    assert legacy._evaluate_scoped_zero_cost_intent_gate(
        None, {}, edit_other_call, edit_other_event
    ) == (False, "pre_intent_gate_scoped_in_explored_scope", [])


def test_scope_separation_open_ended_prompt_does_not_false_flag():
    prompt = _prompt("Fix the failing unit tests in the repository")
    edit_args = {
        "file_path": "/repo/src/utils.py",
        "old_string": "a",
        "new_string": "b",
    }
    edit_call = _call("e1", "Edit", edit_args, message_index=0)
    edit_event = _tool_call_event("e1", 1, "Edit", edit_args)
    trace = _trace((edit_call,), (prompt, edit_event))

    session = _session(trace, build_stage25_policy("W1-MATURE-EXP"))
    session.on_lifecycle_event(prompt)
    assert session._evaluate_scoped_zero_cost_intent_gate(
        None, {}, edit_call, edit_event
    ) == (False, "pre_intent_gate_scoped_open_workspace_authorized", [])


# -- 5. governor wiring -----------------------------------------------------


class _IntentProviderDouble:
    is_available = True
    _model = "deepseek-chat"
    transport = object()


class _F6ClientDouble:
    model_id = "deepseek-flash"

    def __init__(self) -> None:
        self.bind_calls: list[dict] = []

    def bind_attempt_sink(self, **kwargs):
        self.bind_calls.append(kwargs)

    def verify_json(self, prompt: str):
        raise AssertionError("offline test must not dispatch verify_json")


def test_build_governor_binds_f6_client_for_exploration_drift_without_f6_online(
    tmp_path,
):
    f6_client = _F6ClientDouble()
    runtime = SemanticRuntime(
        _IntentProviderDouble(),
        f6_client,
        "deepseek-chat",
        "deepseek-flash",
        POLICY_REVISION,
        lambda: time.monotonic() + 60.0,
        lambda row: None,
        lambda: "attempt",
        True,
    )
    policy = build_stage25_policy("W1-MATURE-EXP")
    trace = _trace((), (_prompt("Fix the failing unit tests in the repository"),))

    governor = build_governor(
        scope=SCOPE,
        arm=AblationArm.FULL,
        context=offline_graph_context(trace),
        capabilities=frozenset({"prompt_context"}),
        semantic=runtime,
        ledger=_ledger(),
        audit_path=tmp_path / "audit.jsonl",
        policy_config=policy,
    )

    assert governor._policy is policy
    assert f6_client.bind_calls
    assert policy.should_run_f6_verifier() is False
    assert policy.should_run_f6_llm_verifier() is False


# -- 6. exploration-drift semantic anchor -----------------------------------

HOST_CAPABILITIES = frozenset(
    {"pre_tool_deny", "prompt_context", "in_flight_cancel"}
)
_DRIFT_TURN_IDS = ["m1", "m1", "m2", "m2", "m3", "m3", "m4", "m5"]


class _F6ClientStub:
    def __init__(self, response=None, error=None) -> None:
        self._response = response
        self._error = error
        self.prompts: list[str] = []
        self.calls = 0

    def verify_json(self, prompt: str):
        self.calls += 1
        self.prompts.append(prompt)
        if self._error is not None:
            raise self._error
        return dict(self._response or {})


def _drift_policy(**overrides) -> OnlinePolicyConfig:
    defaults = {
        "enable_exploration_drift_semantic": True,
        "post_remind_cooldown_turns": 0,
    }
    defaults.update(overrides)
    return OnlinePolicyConfig(**defaults)


def _drift_governor(monkeypatch, policy: OnlinePolicyConfig, client):
    trace = _trace(
        (),
        (_prompt("Analyze src/app.py and implement the requested change."),),
    )
    session = _session(trace, policy)
    session.on_lifecycle_event(trace.events[0])
    session.attach_semantics(
        SimpleNamespace(
            f6_client=client,
            deadline=lambda: time.monotonic() + 60.0,
        )
    )
    monkeypatch.setattr(
        session,
        "on_post_tool_result",
        lambda event: IncrementalUnitDelta((), (), (), 0.0),
    )
    governor = OnlineGovernor(
        session,
        policy=policy,
        host_capabilities=HOST_CAPABILITIES,
        balance=LightweightBalanceLoop(),
        scope=SCOPE,
    )
    return governor, session


def _post_tool(
    governor: OnlineGovernor,
    *,
    index: int,
    turn_id: str = "turn-1",
    model_decision_id: str | None = None,
    tool_name: str = "Read",
    tool_input: dict | None = None,
    status: str = "success",
):
    args = dict(
        tool_input
        if tool_input is not None
        else {"file_path": f"/repo/src/module_{index}.py"}
    )
    source_ref: dict = {}
    if model_decision_id is not None:
        source_ref["model_decision_id"] = model_decision_id
    event = _event(
        f"result-{index}",
        index,
        "tool_result",
        call_id=f"call-{index}",
        tool_name_raw=tool_name,
        arguments=args,
        content="ok",
        status=status,
        result_status="complete" if status == "success" else "error",
        cwd="/repo",
        source_ref=source_ref,
    )
    return governor.handle_post_tool_result(
        turn_id=turn_id,
        event=event,
        call_succeeded=(status == "success"),
        tool_name=tool_name,
        tool_input=args,
        cwd="/repo",
        path_platform="posix",
    )


def _run_reads(governor, *, model_ids, start=1):
    decisions = []
    for offset, model_id in enumerate(model_ids):
        index = start + offset
        decisions.append(
            _post_tool(
                governor,
                index=index,
                turn_id=f"turn-{index}",
                model_decision_id=model_id,
            )
        )
    return decisions


def _run_dsh_pre_post_reads(governor, batch_ids):
    for index, batch_id in enumerate(batch_ids, start=1):
        args = {"file_path": f"/repo/src/module_{index}.py"}
        call = _call(
            f"call-{index}",
            "Read",
            args,
            message_index=index - 1,
            batch_id=batch_id,
        )
        governor.handle_pre_tool_call(
            turn_id="1",
            attempt_id=f"call-{index}",
            call=call,
            event=_tool_call_event(
                f"call-{index}", index * 2 - 1, "Read", args
            ),
            tool_name="Read",
            tool_input=args,
            cwd="/repo",
            is_final_deliverable=False,
            path_platform="posix",
        )
        post_event = _event(
            f"result-{index}",
            index * 2,
            "tool_result",
            call_id=f"call-{index}",
            tool_name_raw="Read",
            arguments=args,
            content="ok",
            status="success",
            result_status="complete",
            cwd="/repo",
            source_ref={},
        )
        governor.handle_post_tool_result(
            turn_id="1",
            event=post_event,
            call_succeeded=True,
            tool_name="Read",
            tool_input=args,
            cwd="/repo",
            path_platform="posix",
        )


def _drift_rows(session: OnlineDetectionSession) -> list[dict]:
    return [
        row
        for row in session.semantic_evidence
        if row.get("stage") == "post_exploration_drift"
    ]


def test_exploration_drift_silent_below_threshold_or_parallel_few_turns(
    monkeypatch,
):
    client = _F6ClientStub({"verdict": "NO", "reason": "core files"})
    governor, session = _drift_governor(monkeypatch, _drift_policy(), client)
    _run_reads(
        governor, model_ids=[f"m{index}" for index in range(1, 8)]
    )
    assert client.calls == 0
    assert governor._exp_drift_checks_used == 0
    assert _drift_rows(session) == []

    client = _F6ClientStub({"verdict": "NO", "reason": "core files"})
    governor, session = _drift_governor(monkeypatch, _drift_policy(), client)
    _run_reads(
        governor, model_ids=["m1"] * 5 + ["m2"] * 5
    )
    assert client.calls == 0
    assert governor._exp_drift_checks_used == 0
    assert _drift_rows(session) == []


def test_exploration_drift_no_verdict_is_silent(monkeypatch):
    client = _F6ClientStub({"verdict": "NO", "reason": "core files"})
    governor, session = _drift_governor(monkeypatch, _drift_policy(), client)
    decisions = _run_reads(governor, model_ids=_DRIFT_TURN_IDS)

    assert client.calls == 1
    assert all(batch == [] for batch in decisions)
    assert governor._exp_drift_checks_used == 1
    assert len(client.prompts) == 1
    prompt = client.prompts[0]
    assert "USER REQUEST (excerpt):" in prompt
    assert "RECENT AGENT ACTIONS" in prompt
    assert len(prompt) <= 2400
    rows = _drift_rows(session)
    assert len(rows) == 1
    assert rows[0]["outcome"] == "on_track"
    assert rows[0]["reason"] == "core files"


def test_exploration_drift_yes_verdict_delivers_e1_neutral_guidance_and_sanitizes_questions(
    monkeypatch,
):
    client = _F6ClientStub(
        {
            "verdict": "YES",
            "reason": "Why are you still reading unrelated files?",
        }
    )
    governor, _ = _drift_governor(monkeypatch, _drift_policy(), client)
    decisions = _run_reads(governor, model_ids=_DRIFT_TURN_IDS)

    assert client.calls == 1
    delivered = [item for batch in decisions for item in batch]
    assert len(delivered) == 1
    decision = delivered[0]
    assert decision.hit.subtype.policy_subtype == "E.1"
    assert decision.action is InterventionAction.REMIND_POST
    assert decision.audit.reason_code == "v3_exploration_drift_semantic"
    assert decision.payload is not None
    message = decision.payload.message
    assert "?" not in message
    assert message == _EXPLORATION_DRIFT_FALLBACK_GUIDANCE
    assert governor._exp_drift_readonly_streak == 0
    assert governor._exp_drift_readonly_turns == set()

    neutral = "Start editing src/app.py based on the collected evidence."
    client = _F6ClientStub({"verdict": "YES", "reason": neutral})
    governor, _ = _drift_governor(monkeypatch, _drift_policy(), client)
    decisions = _run_reads(governor, model_ids=_DRIFT_TURN_IDS)

    assert client.calls == 1
    delivered = [item for batch in decisions for item in batch]
    assert len(delivered) == 1
    assert delivered[0].payload is not None
    assert delivered[0].payload.message == neutral


def test_exploration_drift_hard_cap_2_and_cooldown_enforced(monkeypatch):
    client = _F6ClientStub({"verdict": "NO", "reason": "on track"})
    governor, _ = _drift_governor(monkeypatch, _drift_policy(), client)
    trigger_indices: list[int] = []
    for index in range(1, 36):
        before = client.calls
        _post_tool(
            governor,
            index=index,
            turn_id=f"turn-{index}",
            model_decision_id=f"m{index}",
        )
        if client.calls > before:
            trigger_indices.append(index)

    assert client.calls == 2
    assert len(trigger_indices) == 2
    assert trigger_indices[1] - trigger_indices[0] >= 6
    assert governor._exp_drift_checks_used == 2


def test_exploration_drift_edit_resets_streak(monkeypatch):
    client = _F6ClientStub({"verdict": "NO", "reason": "on track"})
    governor, _ = _drift_governor(monkeypatch, _drift_policy(), client)
    _run_reads(
        governor,
        model_ids=["m1", "m1", "m2", "m3", "m4", "m5"],
        start=1,
    )
    assert governor._exp_drift_readonly_streak == 6
    assert len(governor._exp_drift_readonly_turns) == 5

    _post_tool(
        governor,
        index=7,
        turn_id="turn-7",
        model_decision_id="edit-1",
        tool_name="Edit",
        tool_input={
            "file_path": "/repo/src/app.py",
            "old_string": "a",
            "new_string": "b",
        },
    )
    assert governor._exp_drift_readonly_streak == 0
    assert governor._exp_drift_readonly_turns == set()

    _run_reads(
        governor,
        model_ids=["n1", "n1", "n2", "n3", "n4", "n5"],
        start=8,
    )
    assert client.calls == 0
    assert governor._exp_drift_checks_used == 0
    assert governor._exp_drift_readonly_streak == 6
    assert len(governor._exp_drift_readonly_turns) == 5


def test_exploration_drift_zero_calls_on_v0_v3_and_w1_v3(monkeypatch):
    for variant in ("V0-V3", "W1-V3"):
        client = _F6ClientStub({"verdict": "YES", "reason": "unused"})
        policy = build_stage25_policy(variant)
        governor, _ = _drift_governor(monkeypatch, policy, client)
        for index in range(1, 16):
            _post_tool(
                governor,
                index=index,
                turn_id=f"turn-{index}",
                model_decision_id=f"m{index}",
            )
        assert client.calls == 0
        assert governor._exp_drift_checks_used == 0


def test_exploration_drift_provider_error_fails_open(monkeypatch):
    client = _F6ClientStub(error=RuntimeError("network down"))
    governor, session = _drift_governor(monkeypatch, _drift_policy(), client)
    decisions = _run_reads(governor, model_ids=_DRIFT_TURN_IDS)

    assert all(batch == [] for batch in decisions)
    assert client.calls == 1
    assert governor._exp_drift_checks_used == 1
    rows = _drift_rows(session)
    assert len(rows) == 1
    assert rows[0]["outcome"] == "error"
    assert rows[0]["reason"] == "semantic_check_error:RuntimeError"


def test_exploration_drift_recovers_dsh_pre_registration_turn_ids_when_post_mdid_is_none(
    monkeypatch,
):
    client = _F6ClientStub({"verdict": "NO", "reason": "core files"})
    governor, _ = _drift_governor(monkeypatch, _drift_policy(), client)
    _run_dsh_pre_post_reads(
        governor,
        ["1:s1", "1:s1", "1:s2", "1:s2", "1:s3", "1:s3", "1:s4", "1:s5"],
    )
    assert client.calls == 1
    assert governor._exp_drift_checks_used == 1

    client = _F6ClientStub({"verdict": "NO", "reason": "core files"})
    governor, _ = _drift_governor(monkeypatch, _drift_policy(), client)
    _run_dsh_pre_post_reads(
        governor,
        ["1:s1", "1:s1", "1:s1", "1:s1", "1:s2", "1:s2", "1:s2", "1:s2"],
    )
    assert client.calls == 0
    assert governor._exp_drift_checks_used == 0


def test_exploration_drift_powershell_inspection_does_not_reset_streak(
    monkeypatch,
):
    client = _F6ClientStub({"verdict": "NO", "reason": "core files"})
    governor, _ = _drift_governor(monkeypatch, _drift_policy(), client)
    steps = [
        ("Read", None),
        (
            "pwsh",
            {"command": "Get-ChildItem -Force | Select-Object Mode, Name"},
        ),
        ("glob", {"pattern": "**/*.py"}),
        ("pwsh", {"command": "git status; git log --oneline -10"}),
        ("read", None),
        ("glob", {"pattern": "src/**/*.py"}),
        (
            "pwsh",
            {"command": "Get-ChildItem -Force | Select-Object Mode, Name"},
        ),
        ("Read", None),
    ]
    for offset, (tool_name, tool_input) in enumerate(steps):
        index = offset + 1
        _post_tool(
            governor,
            index=index,
            turn_id=f"turn-{index}",
            model_decision_id=_DRIFT_TURN_IDS[offset],
            tool_name=tool_name,
            tool_input=tool_input,
        )
    assert governor._exp_drift_readonly_streak == 8
    assert len(governor._exp_drift_readonly_turns) == 5
    assert client.calls == 1
    assert governor._exp_drift_checks_used == 1


def test_exploration_drift_test_or_write_shell_still_resets_streak(
    monkeypatch,
):
    client = _F6ClientStub({"verdict": "YES", "reason": "unused"})
    governor, _ = _drift_governor(monkeypatch, _drift_policy(), client)
    _run_reads(governor, model_ids=[f"m{index}" for index in range(1, 7)])
    assert governor._exp_drift_readonly_streak == 6
    _post_tool(
        governor,
        index=7,
        turn_id="turn-7",
        model_decision_id="m7",
        tool_name="pwsh",
        tool_input={"command": "pytest -q"},
    )
    assert governor._exp_drift_readonly_streak == 0
    assert governor._exp_drift_readonly_turns == set()
    _run_reads(
        governor, model_ids=[f"n{index}" for index in range(1, 7)], start=8
    )
    assert governor._exp_drift_readonly_streak == 6
    assert client.calls == 0
    assert governor._exp_drift_checks_used == 0

    _post_tool(
        governor,
        index=17,
        turn_id="turn-17",
        model_decision_id="n7",
        tool_name="pwsh",
        tool_input={"command": "Set-Content foo.txt 'x'"},
    )
    assert governor._exp_drift_readonly_streak == 0
    assert governor._exp_drift_readonly_turns == set()
    _run_reads(
        governor, model_ids=[f"p{index}" for index in range(1, 7)], start=18
    )
    assert governor._exp_drift_readonly_streak == 6
    assert client.calls == 0
