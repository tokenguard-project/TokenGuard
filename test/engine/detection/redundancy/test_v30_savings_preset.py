"""Contract tests for W1-MATURE-V30 policy and host integration."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.engine.agent_adapters import claude_online
from src.engine.agent_adapters.claude_online import (
    CLAUDE_NATIVE_CAPABILITIES,
    SUBAGENT_START_REMINDER,
    ClaudeOnlineHookBridge,
    _graph_context,
)
from src.engine.agent_adapters.dsh import DshOnlineBridge
from src.engine.agent_adapters.native_session import Binding, open_session
from src.engine.balance.lightweight_loop import LightweightBalanceLoop
from src.engine.balance.online_proof import canonical_request_digest
from src.engine.detection.redundancy import reminder_balance, staged_levers
from src.engine.detection.redundancy.ineff_semantic_verifier import DeepSeekClient
from src.engine.detection.redundancy.online_policy import (
    ACTIVE_SUBTYPES,
    AblationArm,
    InterventionAction,
    _classify_subtype,
    render_safe,
    v30_block_wording_texts,
    verified_template_set_digest,
)
from src.engine.detection.redundancy.online_runtime import (
    DEFAULT_V30_TUNING,
    GOVERNANCE_TEMPLATE_VERSION_V30,
    POLICY_REVISION,
    ROLE_F6,
    W1_MATURE_V30_ACTIONS,
    W1_V30_EDIT_STALL_MIN_STEPS,
    W1_V30_EXPLORE_CALL_FLOOR,
    W1_V30_EXPLORE_STEP_FLOOR,
    W1_V30_FOLD_THRESHOLD_CHARS,
    W1_V30_SUBAGENT_F3_MAX_CHARS,
    W1_V30_SUBAGENT_F3_MAX_PATHS,
    Scope,
    SemanticRuntime,
    SubagentSemanticBudget,
    V30SavingsTuning,
    _AttemptSink,
    _ThreadRoutedAttemptSink,
    build_governor,
    build_stage25_policy,
    build_v30_staged_lever_engine,
    policy_digest,
)
from src.engine.detection.redundancy.staged_finish import (
    FinishTracker,
    classify_check,
)
from src.engine.detection.redundancy.staged_levers import (
    LEVER_NAMES,
    CallFacts,
    StagedLeverEngine,
    checklist_guided_texts,
    evaluate_subagent_dispatch,
    subagent_start_scope_hint,
    v30_concise_texts,
)
from src.engine.detection.redundancy.user_bans import read_bans
from src.engine.detection.redundancy.verified_finish import (
    COMPACT_FINISH_TEXTS,
    VerifiedFinishTracker,
)
from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
from src.engine.modeling.observation.records import PendingCall, ReplayEvent
from src.harness.user_plugin.config import PluginConfig
from src.harness.user_plugin.policy import _BoundedF6Client, resolve_policy
from src.harness.user_plugin.sessions import DEFAULT_RUN_ID, SessionManager

V30 = "W1-MATURE-V30"
V29 = "W1-MATURE-V29"
STAGES = ("pre", "post", "reply", "turn_end")
CAPABILITIES = frozenset({"pre_tool_deny", "prompt_context", "in_flight_cancel"})


def _expected_v30_template_digest() -> str:
    return hashlib.sha256(
        json.dumps(
            [
                verified_template_set_digest(),
                staged_levers.focused_texts(),
                reminder_balance.quality_gate_texts(),
                reminder_balance.v29_quality_gate_texts(),
                checklist_guided_texts(),
                v30_concise_texts(),
                v30_block_wording_texts(),
                staged_levers.v30_prompt_texts(),
            ],
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def _expected_v29_template_digest() -> str:
    return hashlib.sha256(
        json.dumps(
            [
                verified_template_set_digest(),
                staged_levers.focused_texts(),
                reminder_balance.quality_gate_texts(),
                reminder_balance.v29_quality_gate_texts(),
                checklist_guided_texts(),
            ],
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def _v30_engine(*levers: str, prompt: str = "Update the dashboard."):
    engine = StagedLeverEngine(
        list(levers),
        max_visible=8,
        verified=True,
        focused=True,
        quality_gate=True,
        checklist_guided=True,
        concise_v30=True,
    )
    engine.set_request(prompt)
    return engine


def _batch(engine: StagedLeverEngine, *calls: tuple, kind: str = "change"):
    key = f"b{len(engine._batch_order)}"
    for tool, what, *rest in calls:
        success = rest[0] if rest else True
        if len(rest) > 1:
            result = rest[1]
        elif tool == "write":
            result = "Created file"
        else:
            result = "ok"
        if tool in ("write", "edit"):
            args = {"file_path": what, "content": "value"}
            written = (what,) if success else ()
        elif tool in ("pwsh", "bash"):
            args = {"command": what}
            written = ()
        else:
            args = {"file_path": what}
            written = ()
        engine.record_call(
            key,
            CallFacts(
                tool=tool,
                args=args,
                result=result,
                success=success,
                read_only=tool == "read",
                target=what if tool == "read" else None,
                written=written,
            ),
        )
    return engine.next_reminder(lambda request: kind, whole_step=True)


def _reads(engine: StagedLeverEngine, count: int, *, kind: str = "change", start: int = 0):
    return [
        _batch(
            engine,
            ("read", f"src/f{start + n}a.py"),
            ("read", f"src/f{start + n}b.py"),
            kind=kind,
        )
        for n in range(count)
    ]


def _words(text: str) -> int:
    return len(text.split())


# -- 1. the preset ----------------------------------------------------------


def test_v30_builds_under_canonical_and_alias() -> None:
    canonical = build_stage25_policy(V30)
    alias = build_stage25_policy("w1_mature_v30")
    assert canonical.stage25_variant == V30
    assert alias.stage25_variant == V30
    assert alias.canonical_policy_payload() == canonical.canonical_policy_payload()
    assert policy_digest(alias) == policy_digest(canonical)


@pytest.mark.parametrize("mode", ["full", "local_only"])
def test_v30_exact_actions_across_plugin_modes(tmp_path, mode) -> None:
    resolution = resolve_policy(
        _plugin_config(tmp_path, mode=mode),
        environ={},
        semantic_factory=lambda *_: _fake_semantic(),
    )
    assert resolution.semantic_mode == mode
    policy = resolution.policy_config
    observe = InterventionAction.OBSERVE_ONLY
    block = InterventionAction.BLOCK_PRE
    remind = InterventionAction.REMIND_POST
    guide = InterventionAction.GUIDE_POST
    assert policy.subtype_actions == {
        "A.1": observe,
        "B.1": block,
        "C.1": block,
        "C.2": block,
        "D.1": remind,
        "E.1": remind,
        "E.2": block,
        "E.3": remind,
        "F.1": observe,
        "F.2": observe,
        "F.3": guide,
        "F.4": observe,
        "F.6": guide,
    }
    levers = build_v30_staged_lever_engine(policy)
    assert levers.finish_reminder([("out.txt", "written", "")]).subtype == "E.1"
    for subtype in sorted(ACTIVE_SUBTYPES):
        hit = _classify_subtype(subtype)
        assert hit is not None
        for stage in STAGES:
            action = policy.resolve_action(
                hit, stage=stage, host_capabilities=CAPABILITIES
            )
            assert action is not InterventionAction.CANCEL_IN_FLIGHT
            if subtype == "A.1":
                assert action is observe
            if action is block:
                assert stage == "pre"
                assert subtype in {"B.1", "C.1", "C.2", "E.2"}


@pytest.mark.parametrize(
    ("subtype", "bad_action", "reason"),
    [
        ("A.1", InterventionAction.BLOCK_PRE, "v30_a1_must_be_observe_only"),
        ("E.2", InterventionAction.CANCEL_IN_FLIGHT, "v30_cancel_in_flight_disallowed"),
    ],
)
def test_v30_disallows_a1_blocking_and_inflight_cancellation(
    subtype, bad_action, reason
) -> None:
    actions = dict(W1_MATURE_V30_ACTIONS)
    actions[subtype] = bad_action
    with pytest.raises(ValueError, match=f"^{reason}$"):
        build_stage25_policy(V30, subtype_actions=actions)


def test_v30_settings_and_digest() -> None:
    policy = build_stage25_policy(V30)
    v29 = build_stage25_policy(V29)

    assert policy.enable_post_execute_folding is False
    assert 10000 <= policy.post_execute_fold_threshold_chars <= 12000
    assert policy.post_execute_fold_threshold_chars == W1_V30_FOLD_THRESHOLD_CHARS
    assert policy.enable_exact_repeat_pointer_replacement is False
    assert policy.enable_selective_append_narrowing is False
    assert policy.enable_f2_chunk_merge_guide is False
    assert policy.enable_full_write_patch_guide is False
    assert policy.enable_stagnation_breaker is False
    assert policy.enable_f6_online is False
    assert policy.allow_e2_retry_release is True
    assert policy.v30_specific_block_wording is True
    assert policy.verified_feedback is True
    assert policy.focused_feedback is True
    assert policy.balance_quality_gate is True
    assert policy.checklist_guided is True
    assert "edit_stall" in policy.staged_levers
    assert policy.governance_template_version == "gov-tpl-v30"
    assert policy.governance_template_version == GOVERNANCE_TEMPLATE_VERSION_V30
    assert policy.governance_template_digest == _expected_v30_template_digest()
    assert policy.governance_template_digest != v29.governance_template_digest
    assert policy_digest(policy) != policy_digest(v29)

    assert DEFAULT_V30_TUNING == V30SavingsTuning(
        explore_step_floor=W1_V30_EXPLORE_STEP_FLOOR,
        explore_call_floor=W1_V30_EXPLORE_CALL_FLOOR,
        edit_stall_min_steps=W1_V30_EDIT_STALL_MIN_STEPS,
        post_execute_fold_threshold_chars=W1_V30_FOLD_THRESHOLD_CHARS,
        enable_exact_repeat_pointer_replacement=False,
        f3_max_chars=W1_V30_SUBAGENT_F3_MAX_CHARS,
        f3_max_paths=W1_V30_SUBAGENT_F3_MAX_PATHS,
    )


def test_v29_zero_regression() -> None:
    v29 = build_stage25_policy(V29)
    assert v29.subtype_actions["E.2"] is InterventionAction.BLOCK_PRE
    assert "edit_stall" not in v29.staged_levers
    assert v29.enable_post_execute_folding is False
    assert v29.enable_f2_chunk_merge_guide is False
    assert v29.enable_full_write_patch_guide is False
    assert v29.enable_stagnation_breaker is False
    assert v29.governance_template_version == "gov-tpl-v29"
    assert v29.governance_template_digest == _expected_v29_template_digest()


@pytest.mark.parametrize(
    ("version", "digest"),
    [
        (26, "a25f4a8b35b3eeab3821c2bbc0c3ba144e9902309c603111fef5019ffb7ee4fd"),
        (27, "fb18f10c41a459d845fa5d72aa59d7280679d9515eb6a94e996db75e2d1a9b90"),
        (28, "c2a9cdf466b5354b87b40c20871bbd3a044b853f5a1c42e147a406344591a687"),
        (29, "357ef14979020d01c38476b302d6713893d81afc1301d276666124d027644989"),
    ],
)
def test_v26_through_v29_template_digests_are_frozen(version, digest) -> None:
    assert build_stage25_policy(f"W1-MATURE-V{version}").governance_template_digest == digest


def test_v30_exported_texts_are_sorted_and_concise() -> None:
    texts = v30_concise_texts()
    assert list(texts) == sorted(texts)
    assert set(texts) == {
        "CHECK_STREAK_ANSWER_V30",
        "CHECK_STREAK_MESSAGE_V30",
        "EDIT_STALL_MESSAGE_V30",
        "EXPLORE_ANSWER_FOLLOWUP_V30",
        "EXPLORE_ANSWER_V30",
        "EXPLORE_FOLLOWUP_V30",
        "EXPLORE_MESSAGE_V30",
        "SUBAGENT_DISPATCH_DRIFT_V30",
        "SUBAGENT_DISPATCH_DUPLICATE_V30",
        "SUBAGENT_DISPATCH_SMALL_V30",
        "SUBAGENT_START_SCOPE_V30",
        "WRITE_CHECK_MESSAGE_V30",
    }
    for key, text in texts.items():
        assert _words(text) <= 50, key
        for banned in ("?", "re-check", "no-sandbox"):
            assert banned not in text, (key, banned)
    hint = subagent_start_scope_hint()
    assert _words(hint) <= 30
    for banned in ("?", "re-check", "no-sandbox"):
        assert banned not in hint


# -- 2. levers --------------------------------------------------------------


def test_v30_edit_stall_fires_and_stays_off_in_v29() -> None:
    engine = _v30_engine("request_kind", "edit_stall", "finish")
    assert _batch(engine, ("write", "src/app.py")) is None
    notes = _reads(engine, 7, start=1)
    assert notes[:-1] == [None] * 6
    note = notes[-1]
    assert note is not None and note.lever == "edit_stall"
    assert _words(note.message) <= 50

    # Recent failure holds the stall note back.
    failing = _v30_engine("request_kind", "edit_stall", "finish")
    assert _batch(failing, ("write", "src/app.py")) is None
    assert _batch(failing, ("pwsh", "pytest -q", False, "1 failed")) is None
    assert all(
        item is None or item.lever != "edit_stall"
        for item in _reads(failing, 8, start=1)
    )

    # Answer-only intent never asks for the edit.
    answer = _v30_engine("request_kind", "edit_stall", prompt="Analyze the layout.")
    assert _batch(answer, ("write", "src/layout.py"), kind="answer") is None
    assert all(
        item is None or item.lever != "edit_stall"
        for item in _reads(answer, 8, start=1, kind="answer")
    )

    # V29 omits edit_stall entirely.
    v29 = build_v30_staged_lever_engine(build_stage25_policy(V29))
    assert "edit_stall" not in v29._levers
    assert v29._concise_v30 is False
    v29.set_request("Update the dashboard.")
    assert _batch(v29, ("write", "src/app.py")) is None
    assert all(
        item is None or item.lever != "edit_stall"
        for item in _reads(v29, 7, start=1)
    )


def test_v30_edit_stall_uses_concise_template_after_verified_pass() -> None:
    engine = _v30_engine("request_kind", "edit_stall", "finish")
    assert _batch(engine, ("write", "src/app.py")) is None
    assert _batch(engine, ("pwsh", "pytest -q", True, "3 passed")) is None
    reads = _reads(engine, 6, start=1)
    assert reads[:-1] == [None] * 5
    note = reads[-1]
    assert note is not None and note.lever == "edit_stall"
    assert note.message == staged_levers._EDIT_STALL_MESSAGE_V30.format(since=7)
    assert _words(note.message) <= 50


def test_v30_explore_triggers_at_8_steps_and_10_calls() -> None:
    engine = _v30_engine("explore")
    assert _reads(engine, 7) == [None] * 7
    note = _batch(
        engine,
        ("read", "src/step8a.py"),
        ("read", "src/step8b.py"),
    )
    assert note is not None and note.lever == "explore"
    assert _words(note.message) <= 50

    # 8 steps but only 9 calls stays silent.
    short = _v30_engine("explore")
    for n in range(7):
        assert _batch(short, ("read", f"src/short{n}.py")) is None
    assert _batch(
        short,
        ("read", "src/short7a.py"),
        ("read", "src/short7b.py"),
    ) is None
    assert _batch(short, ("read", "src/short8.py")) is not None


def test_v30_explore_followup_is_concise() -> None:
    engine = _v30_engine("explore")
    first = _reads(engine, 8)[-1]
    assert first is not None and first.lever == "explore"
    assert _words(first.message) <= 50
    engine.mark_emitted(first, "e1")
    engine.mark_visible("e1")
    followup = _reads(engine, 6, start=10)[-1]
    assert followup is not None and followup.lever == "explore_followup"
    assert _words(followup.message) <= 50


def test_v30_tuning_parameterizes_explore_floors() -> None:
    policy = build_stage25_policy(V30)
    tuning = V30SavingsTuning(explore_step_floor=6, explore_call_floor=8)
    engine = build_v30_staged_lever_engine(policy, tuning=tuning)
    engine.set_request("Update the dashboard.")
    assert engine._explore_step_floor == 6
    assert engine._explore_call_floor == 8

    for n in range(5):
        assert _batch(engine, ("read", f"src/t{n}.py")) is None
    note = _batch(
        engine,
        ("read", "src/t5a.py"),
        ("read", "src/t5b.py"),
        ("read", "src/t5c.py"),
    )
    assert note is not None and note.lever == "explore"
    assert _words(note.message) <= 50


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"explore_step_floor": 0}, id="step-zero"),
        pytest.param({"explore_step_floor": True}, id="step-bool"),
        pytest.param({"explore_step_floor": "8"}, id="step-str"),
        pytest.param({"explore_call_floor": 0}, id="call-zero"),
        pytest.param({"explore_call_floor": False}, id="call-bool"),
        pytest.param({"explore_call_floor": -1}, id="call-negative"),
        pytest.param({"edit_stall_min_steps": 0}, id="stall-zero"),
        pytest.param({"edit_stall_min_steps": True}, id="stall-bool"),
        pytest.param({"edit_stall_min_steps": "7"}, id="stall-str"),
    ],
)
def test_v30_invalid_thresholds_raise(kwargs) -> None:
    with pytest.raises(ValueError, match="^invalid_"):
        StagedLeverEngine(["explore"], **kwargs)


def test_v30_emitted_reminders_are_concise() -> None:
    goal = "Update the dashboard."
    explore = _v30_engine("explore", prompt=goal)
    note = _reads(explore, 8)[-1]
    assert note is not None and note.message == (
        staged_levers._EXPLORE_MESSAGE_V30.format(
            steps=8, goal=explore._goal
        )
    )
    assert _words(note.message) <= 50

    streak = _v30_engine("check_streak", "finish", prompt=goal)
    assert _batch(streak, ("write", "src/a.py")) is None
    assert _batch(streak, ("pwsh", "pytest -q", True, "3 passed")) is None
    commands = [
        _batch(streak, ("pwsh", "npm run check", True, "ok")) for _ in range(3)
    ]
    assert commands[:-1] == [None, None]
    streak_note = commands[-1]
    assert streak_note is not None and streak_note.lever == "check_streak"
    assert streak_note.message == (
        staged_levers._CHECK_STREAK_MESSAGE_V30.format(streak=4)
    )
    assert _words(streak_note.message) <= 50

    write_check = _v30_engine("write_check", "request_kind", prompt=goal)
    assert _batch(write_check, ("write", "src/a.py")) is None
    split = _batch(write_check, ("write", "src/b.py"))
    assert split is not None and split.lever == "write_check"
    assert split.message == staged_levers._WRITE_CHECK_MESSAGE_V30
    assert _words(split.message) <= 50


# -- 3. subagent delegated prompts and dispatch checks ----------------------


def test_v30_delegated_prompt_initializes_subagent_engine() -> None:
    parent = StagedLeverEngine(
        list(LEVER_NAMES),
        max_visible=8,
        verified=True,
        focused=True,
        quality_gate=True,
        checklist_guided=True,
        concise_v30=True,
    )
    parent.set_request("Parent request.")
    assert _batch(parent, ("write", "src/parent.py")) is None
    assert parent.calls_recorded == 1

    child = StagedLeverEngine.from_delegated_prompt(
        "Update src/child.py after I approve the plan."
    )
    assert child.is_subagent is True
    assert child.delegated_prompt == "Update src/child.py after I approve the plan."
    assert child._request == child.delegated_prompt
    assert child._waits_approval is True
    assert child.calls_recorded == 0
    assert child._goal != parent._goal
    assert child._request != parent._request
    assert parent._request == "Parent request."
    assert parent.calls_recorded == 1

    child.begin_request("Now edit src/other.py.")
    assert child._request == "Now edit src/other.py."
    assert parent._request == "Parent request."


def test_v30_subagent_engine_fires_each_lever_independently() -> None:
    explore = StagedLeverEngine.from_delegated_prompt(
        "Update src/child.py.",
        levers=("explore", "request_kind"),
    )
    note = _reads(explore, 8)[-1]
    assert note is not None and note.lever == "explore"
    assert _words(note.message) <= 50

    stall = StagedLeverEngine.from_delegated_prompt(
        "Repair the cache module.",
        levers=("request_kind", "edit_stall", "finish"),
    )
    assert _batch(stall, ("write", "src/cache.py")) is None
    stall_note = _reads(stall, 7, start=1)[-1]
    assert stall_note is not None and stall_note.lever == "edit_stall"
    assert _words(stall_note.message) <= 50

    streak = StagedLeverEngine.from_delegated_prompt(
        "Repair the cache module.",
        levers=("check_streak", "finish"),
    )
    assert _batch(streak, ("write", "src/cache.py")) is None
    commands = [
        _batch(streak, ("pwsh", "pytest -q", True, "3 passed"))
        for _ in range(4)
    ]
    assert commands[:-1] == [None, None, None]
    streak_note = commands[-1]
    assert streak_note is not None and streak_note.lever == "check_streak"
    assert _words(streak_note.message) <= 50

    write_check = StagedLeverEngine.from_delegated_prompt(
        "Repair the cache module.",
        levers=("write_check", "request_kind"),
    )
    assert _batch(write_check, ("write", "src/a.py")) is None
    split = _batch(write_check, ("write", "src/b.py"))
    assert split is not None and split.lever == "write_check"
    assert _words(split.message) <= 50


@pytest.mark.parametrize(
    "prompt",
    [
        "Refactor the entire repository and rewrite all docs.",
        "同时重构登录功能",
        "Update billing invoice totals in src/billing.py",
    ],
)
def test_v30_dispatch_scope_drift_requires_semantic_verdict(prompt) -> None:
    verdict = evaluate_subagent_dispatch(
        prompt,
        checklist_items=("Fix the login typo",),
        main_request="Fix the login typo.",
        user_asked_subagent=True,
    )
    assert verdict.action == "allow"
    assert verdict.reasons == ()


@pytest.mark.parametrize("module", [claude_online, staged_levers])
def test_v30_dispatch_has_no_drift_keyword_lists(module) -> None:
    assert {
        "_DRIFT_KEYWORDS", "_DRIFT_KEYWORD_PATTERNS", "_DISPATCH_EXTRA_TERMS"
    }.isdisjoint(vars(module))


def test_v30_dispatch_small_task() -> None:
    small = evaluate_subagent_dispatch("Update src/app.py")
    assert small.unnecessary is True
    assert "small_task" in small.reasons
    assert small.action == "remind_post"
    assert small.subtype == "F.3"
    assert _words(small.message) <= 45

    asked = evaluate_subagent_dispatch(
        "Update src/app.py", user_asked_subagent=True
    )
    assert "small_task" not in asked.reasons
    assert asked.unnecessary is False
    assert asked.action == "allow"

    long_prompt = evaluate_subagent_dispatch(
        "Update src/app.py " + ("x" * 400) + " detail"
    )
    assert len(long_prompt.dispatch_key) > 0
    assert "small_task" not in long_prompt.reasons

    many_paths = evaluate_subagent_dispatch(
        "Update src/a.py and src/b.py"
    )
    assert "small_task" not in many_paths.reasons


def test_v30_dispatch_duplicates() -> None:
    same_path = evaluate_subagent_dispatch(
        "Update src/app.py",
        prior_dispatches=("Update src/app.py",),
    )
    assert same_path.unnecessary is True
    assert "duplicate_dispatch" in same_path.reasons
    assert same_path.action == "remind_post"
    assert same_path.subtype == "D.1"
    assert _words(same_path.message) <= 45

    subset = evaluate_subagent_dispatch(
        "Update src/app.py",
        prior_dispatches=(
            {
                "prompt": "Update src/app.py and src/util.py",
                "paths": ["src/app.py", "src/util.py"],
            },
        ),
    )
    assert "duplicate_dispatch" in subset.reasons
    assert subset.subtype == "D.1"

    first = evaluate_subagent_dispatch("Update the parser module")
    key_match = evaluate_subagent_dispatch(
        "Update the parser module",
        prior_dispatches=({"dispatch_key": first.dispatch_key, "prompt": ""},),
    )
    assert "duplicate_dispatch" in key_match.reasons
    assert key_match.subtype == "D.1"

    similar_prompt = evaluate_subagent_dispatch(
        "Refactor parser module streaming support",
        prior_dispatches=("Refactor the parser module for streaming support",),
    )
    assert "duplicate_dispatch" not in similar_prompt.reasons
    assert similar_prompt.subtype == "F.3"


def test_v30_dispatch_session_persistence_and_reset() -> None:
    engine = _v30_engine(LEVER_NAMES[0], prompt="Update billing totals.")
    first = engine.evaluate_and_record_subagent_dispatch(
        "Update billing totals in src/billing.py",
        user_asked_subagent=True,
    )
    assert first.action == "allow"

    engine.begin_request("Update reporting totals.")
    second = engine.evaluate_and_record_subagent_dispatch(
        "Update billing totals in src/billing.py",
        user_asked_subagent=True,
    )
    assert "duplicate_dispatch" in second.reasons
    assert second.action == "remind_post"

    engine.reset_subagent_dispatches()
    third = engine.evaluate_and_record_subagent_dispatch(
        "Update billing totals in src/billing.py",
        user_asked_subagent=True,
    )
    assert "duplicate_dispatch" not in third.reasons


def test_v30_dispatch_never_blocks() -> None:
    verdicts = [
        evaluate_subagent_dispatch("Update src/app.py"),
        evaluate_subagent_dispatch(
            "Update the dashboard and refactor it.",
            main_request="Update the dashboard.",
        ),
        evaluate_subagent_dispatch(
            "Update src/app.py",
            prior_dispatches=("Update src/app.py",),
        ),
        evaluate_subagent_dispatch(
            "Update the dashboard in src/app.py.",
            checklist_items=("update dashboard",),
            user_asked_subagent=True,
        ),
    ]
    for verdict in verdicts:
        assert verdict.action in {"allow", "remind_post"}
        assert verdict.action not in {"block_pre", "cancel_in_flight"}
        assert verdict.subtype in {"", "E.1", "D.1", "F.3"}


# -- 4. integration: governor, finish, adapters -----------------------------


class _FakeProvider:
    """Minimal intent-provider double for the offline governor."""

    is_available = True

    def __init__(self, model: str = "deepseek-chat") -> None:
        self._model = model
        self.transport = object()


class _FakeVerifier:
    """Minimal F.6 verifier double with a model identity."""

    transport = object()

    def __init__(self, model: str = "deepseek-flash", *, answer=None) -> None:
        self.model_id = model
        self.answer = answer
        self.prompts: list[str] = []

    def __call__(self, candidate: object) -> dict[str, str]:
        return {"verdict": "NO", "reason": "no claim"}

    def verify_json(self, prompt, *, parse, reasoning):
        assert reasoning is False
        self.prompts.append(prompt)
        return parse(self.answer(prompt))


def _fake_semantic(verifier=None) -> SemanticRuntime:
    return SemanticRuntime(
        _FakeProvider(),
        verifier if verifier is not None else _FakeVerifier(),
        "deepseek-chat",
        "deepseek-flash",
        POLICY_REVISION,
        lambda: time.monotonic() + 60.0,
        lambda row: None,
        lambda: "attempt",
        True,
    )


def _offline_bounded_verifier(transport, *, timeout_s=2.0):
    client = DeepSeekClient(
        api_key="offline-test-key", transport=transport, max_retries=1, timeout=2.0
    )
    return _BoundedF6Client(client, timeout_s=timeout_s, model="deepseek-flash")


def _offline_verifier_response(answer, *, prompt_tokens=17):
    return {
        "choices": [{"message": {"content": json.dumps(answer)}}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 5},
    }


def _new_ledger() -> TrajectoryLedger:
    return TrajectoryLedger(task_id="task", harness="test", model_id="main")


def _plugin_config(tmp_path, *, mode="local_only", preset=V30):
    return PluginConfig(
        state_dir=str(tmp_path / "state"),
        api_key="offline-test-key" if mode == "full" else None,
        api_key_env="TOKENGUARD_TEST_MISSING_KEY",
        semantic_mode_preference=mode,
        mode="active",
        preset=preset,
    )


def _write_old_file(path: Path, text: str, *, age: float = 3600.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    stamp = time.time() - age
    os.utime(path, (stamp, stamp))


def test_v30_build_governor_auto_attaches_staged_engine(tmp_path) -> None:
    policy = build_stage25_policy(V30)
    scope: Scope = ("claude_code", "r1", "s1", "main", 0)
    gov = build_governor(
        scope=scope,
        arm=AblationArm.FULL,
        context=_graph_context("posix"),
        capabilities=CLAUDE_NATIVE_CAPABILITIES,
        semantic=_fake_semantic(),
        ledger=_new_ledger(),
        audit_path=tmp_path / "audit.jsonl",
        policy_config=policy,
    )
    assert isinstance(gov._staged_levers, StagedLeverEngine)
    assert gov._staged_levers._concise_v30 is True
    assert gov._staged_levers._explore_step_floor == 8
    assert gov._staged_levers._explore_call_floor == 10
    assert isinstance(gov._staged_levers.finish, VerifiedFinishTracker)
    assert gov._staged_levers.finish._compact_v30 is True


def test_v30_classify_check_py_launcher() -> None:
    assert classify_check(
        "pwsh", {"command": "py -3.13 -B script.py"}, "ok", True
    ) == ("behavior", True)
    assert classify_check(
        "pwsh",
        {"command": "py -3.13 -B -m pytest -q"},
        "3 passed",
        True,
    ) == ("behavior", True)
    assert classify_check(
        "pwsh", {"command": 'py -3.13 -c "print(1)"'}, "1", True
    ) == (None, False)
    assert classify_check(
        "pwsh",
        {"command": "py -3.13 -m pip install x"},
        "Successfully installed x",
        True,
    ) == (None, False)


def test_v30_multiedit_and_notebookedit_count_as_edits(tmp_path) -> None:
    tracker = FinishTracker()
    tracker.set_root(str(tmp_path))
    tracker.observe(
        0,
        "MultiEdit",
        {"file_path": str(tmp_path / "src" / "a.py")},
        "ok",
        True,
    )
    assert "src/a.py" in tracker.files
    assert tracker.last_edit == 0
    tracker.observe(
        1,
        "NotebookEdit",
        {"notebook_path": str(tmp_path / "nb" / "demo.ipynb")},
        "ok",
        True,
    )
    assert "nb/demo.ipynb" in tracker.files
    assert tracker.last_edit == 1


def test_v30_verified_finish_compact_messages_and_backoff(tmp_path) -> None:
    _write_old_file(tmp_path / "src" / "app.py", "def app():\n    pass\n")
    _write_old_file(tmp_path / "out.txt", "csv")
    tracker = VerifiedFinishTracker(separate=True, compact_v30=True)
    tracker.set_request("Write output to out.txt and update src/app.py.")
    assert "out.txt" in tracker.named
    tracker.set_root(str(tmp_path))
    tracker.observe(
        0,
        "Edit",
        {"file_path": str(tmp_path / "src" / "app.py")},
        "ok",
        True,
    )
    tracker.observe(
        1, "Bash", {"command": "pytest -q"}, "3 passed", True
    )

    passed = tracker.verified_message(
        [("update app", "met", "pytest -q")], [1]
    )
    assert _words(passed) <= 50
    assert "Passed:" in passed
    assert "Everything requested is in place" not in passed
    assert passed == COMPACT_FINISH_TEXTS["pass"].format(
        passed="`pytest -q`"
    )

    partial = tracker.verified_message(
        [("update app", "met", "src/app.py"), ("export csv", "unclear", "")],
        [0, 0],
    )
    assert _words(partial) <= 50
    assert "File-only:" in partial
    assert "Unverified:" in partial
    assert "Cover unverified items" in partial

    tracker.runs_banned = True
    listed = tracker.verified_message(
        [("update app", "met", "src/app.py"), ("export csv", "unclear", "")],
        [0, 0],
    )
    assert "List unverified items" in listed
    assert "Cover unverified items" not in listed
    assert "with one short check" not in listed

    backoff = VerifiedFinishTracker(separate=True, compact_v30=True)

    def _advance() -> int:
        index = len(backoff.batch_ends)
        backoff.observe(
            index, "Read", {"file_path": "src/read.py"}, "", True
        )
        return len(backoff.batch_ends) - backoff._asked_at

    _advance()
    backoff.record_answer(False)
    assert backoff._semantic_used == 1
    assert _advance() == 1
    assert backoff._question_spent() is True
    assert _advance() == 2
    assert backoff._question_spent() is False

    backoff.record_answer(False)
    assert backoff._semantic_used == 2
    while _advance() < 3:
        pass
    assert backoff._question_spent() is True
    assert _advance() == 4
    assert backoff._question_spent() is False

    backoff.record_answer(False)
    assert backoff._semantic_used == 3
    while _advance() < 3:
        pass
    assert backoff._question_spent() is True
    assert _advance() == 4
    assert backoff._question_spent() is False


def test_v30_can_nudge_post_pass_tail_guards(tmp_path) -> None:
    _write_old_file(tmp_path / "src" / "app.py", "x = 1\n")
    _write_old_file(tmp_path / "out.txt", "csv")
    tracker = VerifiedFinishTracker(separate=True, compact_v30=True)
    tracker.set_root(str(tmp_path))
    tracker.set_request("Write output to out.txt and update src/app.py.")
    assert "out.txt" in tracker.named
    tracker.observe(
        0,
        "Edit",
        {"file_path": str(tmp_path / "src" / "app.py")},
        "ok",
        True,
    )
    tracker.observe(1, "Bash", {"command": "pytest -q"}, "2 passed", True)
    assert tracker.can_nudge_post_pass_tail(min_extra_checks=2) is False
    tracker.observe(2, "Bash", {"command": "pytest -q"}, "2 passed", True)
    assert tracker.can_nudge_post_pass_tail(min_extra_checks=2) is True

    held = tmp_path.parent / f"{tmp_path.name}_out.txt"
    (tmp_path / "out.txt").rename(held)
    try:
        assert tracker.can_nudge_post_pass_tail(min_extra_checks=2) is False
    finally:
        held.rename(tmp_path / "out.txt")
    assert tracker.can_nudge_post_pass_tail(min_extra_checks=2) is True

    tracker.observe(3, "Bash", {"command": "pytest -q"}, "1 failed", False)
    assert tracker.can_nudge_post_pass_tail(min_extra_checks=2) is False


def _v30_claude_bridge(
    tmp_path, *, policy=None, verifier=None, session: str = "v30-claude-session"
):
    binding = Binding(
        scope=("claude_code", "run-v30", session, "actor-1", 0),
        version="2.1.335.0",
        arm=AblationArm.FULL,
        revision=POLICY_REVISION,
        ledger=_new_ledger(),
        audit_path=tmp_path / "audit.log",
        semantic=_fake_semantic(verifier),
        capabilities=CLAUDE_NATIVE_CAPABILITIES,
        path_platform="posix",
        policy_config=policy if policy is not None else build_stage25_policy(V30),
    )
    bridge = ClaudeOnlineHookBridge(binding=binding)
    runtime = bridge._runtime_for(session)
    return bridge, binding, runtime


def test_v30_claude_post_tool_use_folding_guards(tmp_path) -> None:
    policy = replace(build_stage25_policy(V30), enable_post_execute_folding=True)
    bridge, _binding, runtime = _v30_claude_bridge(tmp_path, policy=policy)
    session = "v30-claude-session"
    spill = tmp_path / "spill.log"
    spill.write_text("x" * 15000, encoding="utf-8")
    shapings: list[dict[str, Any]] = []
    shaping = {
        "replacement_content": "[folded output]",
        "spill_path": str(spill),
        "shaping_kind": "deterministic_log_fold",
    }

    def fake_shaper(**kwargs):
        shapings.append(kwargs)
        return dict(shaping)

    runtime.governor.evaluate_post_execute_shaping = fake_shaper

    def pre(call_id: str, tool: str, tool_input: dict[str, Any]) -> dict:
        return bridge.handle_native_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": session,
                "cwd": "/repo",
                "tool_name": tool,
                "tool_input": tool_input,
                "tool_use_id": call_id,
                "permission_mode": "default",
            }
        )

    def post(
        call_id: str,
        tool: str,
        tool_input: dict[str, Any],
        response: Any,
        **extra: Any,
    ) -> dict:
        payload = {
            "hook_event_name": "PostToolUse",
            "session_id": session,
            "cwd": "/repo",
            "tool_name": tool,
            "tool_input": tool_input,
            "tool_use_id": call_id,
            "tool_response": response,
        }
        payload.update(extra)
        return bridge.handle_native_payload(payload)

    bash_input = {"command": "cat big.log"}
    pre("bash-1", "Bash", bash_input)
    folded = post(
        "bash-1",
        "Bash",
        bash_input,
        {"stdout": "x" * 15000, "stderr": "", "exit_code": 0},
    )
    specific = folded["hookSpecificOutput"]
    assert specific["updatedToolOutput"]["stdout"] == "[folded output]"
    assert len(shapings) == 1


    read_input = {"file_path": "/repo/big.txt"}
    pre("read-1", "Read", read_input)
    read_out = post("read-1", "Read", read_input, {"content": "x" * 15000})
    assert "updatedToolOutput" not in (
        read_out.get("hookSpecificOutput") or {}
    )
    assert len(shapings) == 1

    pre("bash-err-1", "Bash", bash_input)
    err_flag = post(
        "bash-err-1",
        "Bash",
        bash_input,
        {"stdout": "x" * 15000, "stderr": "", "exit_code": 0},
        is_error=True,
    )
    assert "updatedToolOutput" not in (
        err_flag.get("hookSpecificOutput") or {}
    )
    assert len(shapings) == 1

    pre("bash-err-2", "Bash", bash_input)
    err_code = post(
        "bash-err-2",
        "Bash",
        bash_input,
        {"stdout": "x" * 15000, "stderr": "", "exit_code": 1},
    )
    assert "updatedToolOutput" not in (
        err_code.get("hookSpecificOutput") or {}
    )
    assert len(shapings) == 1

    pre("bash-stderr", "Bash", bash_input)
    stderr_out = post(
        "bash-stderr",
        "Bash",
        bash_input,
        {"stdout": "x" * 15000, "stderr": "e" * 120, "exit_code": 0},
    )
    assert "updatedToolOutput" not in (
        stderr_out.get("hookSpecificOutput") or {}
    )
    assert len(shapings) == 1

    pre("bash-trunc", "Bash", bash_input)
    trunc_marker = post(
        "bash-trunc",
        "Bash",
        bash_input,
        {
            "stdout": "x" * 15000 + "\n... (truncated)",
            "stderr": "",
            "exit_code": 0,
        },
    )
    assert "updatedToolOutput" not in (
        trunc_marker.get("hookSpecificOutput") or {}
    )
    assert len(shapings) == 1

    pre("bash-trunc-flag", "Bash", bash_input)
    trunc_flag = post(
        "bash-trunc-flag",
        "Bash",
        bash_input,
        {
            "stdout": "x" * 15000,
            "stderr": "",
            "exit_code": 0,
            "truncated": True,
        },
    )
    assert "updatedToolOutput" not in (
        trunc_flag.get("hookSpecificOutput") or {}
    )
    assert len(shapings) == 1

    shaping["spill_path"] = str(tmp_path / "missing.log")
    pre("bash-missing", "Bash", bash_input)
    missing = post(
        "bash-missing",
        "Bash",
        bash_input,
        {"stdout": "x" * 15000, "stderr": "", "exit_code": 0},
    )
    assert "updatedToolOutput" not in (
        missing.get("hookSpecificOutput") or {}
    )
    assert len(shapings) == 2


@pytest.mark.parametrize("pending_ids", [("c1",), ("c1", "c2")])
def test_v30_claude_subagent_and_team_lifecycle_non_blocking(
    tmp_path, pending_ids
) -> None:
    bridge, _binding, runtime = _v30_claude_bridge(tmp_path)
    session = "v30-claude-session"
    prompt = "Update src/a.py and src/b.py."
    for call_id in pending_ids:
        bridge.handle_native_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": session,
                "cwd": "/repo",
                "tool_name": "Agent",
                "tool_input": {"prompt": prompt},
                "tool_use_id": call_id,
                "permission_mode": "default",
            }
        )

    started = bridge.handle_native_payload(
        {
            "hook_event_name": "SubagentStart",
            "session_id": session,
            "cwd": "/repo",
            "agent_id": "sub-99",
        }
    )
    assert started == {
        "hookSpecificOutput": {
            "hookEventName": "SubagentStart",
            "additionalContext": SUBAGENT_START_REMINDER,
        }
    }
    child = runtime.child_scopes["sub-99"]
    assert child["correlated"] is False
    assert child["correlation_source"] == "uncorrelated"
    assert child["delegated_prompt"] is None

    bridge.handle_native_payload(
        {
            "hook_event_name": "SubagentStart",
            "session_id": session,
            "cwd": "/repo",
            "agent_id": "sub-explicit",
            "parent_tool_use_id": "c1",
        }
    )
    linked = runtime.child_scopes["sub-explicit"]
    assert linked["correlated"] is True
    assert linked["correlation_source"] == "parent_tool_use_id"
    assert linked["delegated_prompt"] == prompt

    for payload in (
        {
            "hook_event_name": "TeammateIdle",
            "session_id": session,
            "cwd": "/repo",
            "agent_id": "actor-1",
        },
        {
            "hook_event_name": "TaskCompleted",
            "session_id": session,
            "cwd": "/repo",
            "agent_id": "actor-1",
            "task_id": "task-1",
        },
        {
            "hook_event_name": "SubagentStop",
            "session_id": session,
            "cwd": "/repo",
            "agent_id": "foreign-agent",
        },
    ):
        assert bridge.handle_native_payload(payload) == {}


def test_v30_claude_pre_tool_use_agent_advisories_and_postcompact(
    tmp_path,
) -> None:
    drift_prompt = "Organize the orchard inventory."

    def answer(prompt):
        if "may_drift" in prompt:
            return json.dumps(
                {"may_drift": drift_prompt in prompt, "detail": "unrelated inventory"}
            )
        return '{"kind":"change","items":["fix login typo"]}'

    verifier = _FakeVerifier(answer=answer)
    bridge, _binding, runtime = _v30_claude_bridge(tmp_path, verifier=verifier)
    session = "v30-claude-session"
    bridge.handle_native_payload(
        {
            "hook_event_name": "UserPromptSubmit",
            "session_id": session,
            "cwd": "/repo",
            "prompt": "Fix the typo in src/login.py.",
        }
    )
    runtime.governor._staged_levers._checklist_items = ("fix login typo",)

    def agent_pre(call_id: str, prompt: str) -> dict:
        return bridge.handle_native_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": session,
                "cwd": "/repo",
                "tool_name": "Agent",
                "tool_input": {"prompt": prompt},
                "tool_use_id": call_id,
                "permission_mode": "default",
            }
        )

    assert runtime.governor._policy.max_intent_llm_calls_per_run == 0
    drift = agent_pre("drift-1", drift_prompt)
    drift_specific = drift["hookSpecificOutput"]
    assert "may exceed the requested scope" in drift_specific["additionalContext"]
    assert "unrelated inventory" not in drift_specific["additionalContext"]
    assert "permissionDecision" not in drift_specific
    agent_pre("drift-1", drift_prompt)
    bridge.handle_native_payload(
        {
            "hook_event_name": "PostToolUse",
            "session_id": session,
            "cwd": "/repo",
            "tool_name": "Agent",
            "tool_input": {"prompt": drift_prompt},
            "tool_use_id": "drift-1",
            "tool_response": "done",
        }
    )
    assert sum("may_drift" in prompt for prompt in verifier.prompts) == 1
    assert [e["stage"] for e in runtime.dispatch_audit_events] == ["pre"]

    on_scope = agent_pre(
        "drift-2", "Fix login typo and update src/audit_log.py"
    )
    on_scope_specific = on_scope.get("hookSpecificOutput") or {}
    assert "may drift" not in on_scope_specific.get(
        "additionalContext", ""
    )

    small = agent_pre("small-1", "Check src/login.py")
    small_specific = small["hookSpecificOutput"]
    assert "single small task" in small_specific["additionalContext"].lower()
    assert "permissionDecision" not in small_specific

    bridge.handle_native_payload(
        {
            "hook_event_name": "UserPromptSubmit",
            "session_id": session,
            "cwd": "/repo",
            "prompt": "Please use a subagent to check src/login.py.",
        }
    )
    asked = agent_pre("small-2", "Check src/other.py")
    asked_specific = asked.get("hookSpecificOutput") or {}
    assert "single small task" not in asked_specific.get(
        "additionalContext", ""
    )

    agent_pre("dup-1", "Inspect src/dup_target.py in detail")
    overlap = agent_pre("dup-2", "Inspect src/dup_target.py in detail")
    overlap_specific = overlap["hookSpecificOutput"]
    assert "may duplicate an earlier scope" in overlap_specific["additionalContext"]
    assert "permissionDecision" not in overlap_specific

    bridge.handle_native_payload(
        {
            "hook_event_name": "PostCompact",
            "session_id": session,
        }
    )
    assert runtime.dispatched_scopes == {}
    after_compact = agent_pre(
        "dup-3", "Inspect src/dup_target.py in detail"
    )
    after_specific = after_compact.get("hookSpecificOutput") or {}
    assert "may duplicate" not in after_specific.get(
        "additionalContext", ""
    )


def test_v30_claude_unrelated_dispatches_without_semantic_drift_have_no_drift_reminder(
    tmp_path,
) -> None:
    def answer(prompt):
        if "may_drift" in prompt:
            return '{"may_drift": false, "detail": ""}'
        return '{"kind": "change", "items": ["Fix login validation"]}'

    verifier = _FakeVerifier(answer=answer)
    bridge, _, runtime = _v30_claude_bridge(tmp_path, verifier=verifier)
    hook = {"session_id": "v30-claude-session", "cwd": "/repo"}
    bridge.handle_native_payload(
        {
            **hook,
            "hook_event_name": "UserPromptSubmit",
            "prompt": "Use a subagent to fix login validation. Do not modify config.yaml.",
        }
    )
    topics = [
        "Refactor the entire repository and rewrite all documentation.",
        "Organize the orchard inventory and estimate its harvest.",
        "Translate a marine biology report into Norwegian.",
        "同时重构账单计算并重新设计发票页面。",
    ]
    for index, topic in enumerate(topics):
        output = bridge.handle_native_payload(
            {
                **hook,
                "hook_event_name": "PreToolUse",
                "tool_name": "Agent",
                "tool_input": {"prompt": topic},
                "tool_use_id": f"unrelated-{index}",
            }
        )
        specific = output.get("hookSpecificOutput", {})
        assert "drift" not in specific.get("additionalContext", "").casefold()
        assert "permissionDecision" not in specific

    drift_prompts = [prompt for prompt in verifier.prompts if "may_drift" in prompt]
    assert len(drift_prompts) == len(topics)
    assert all(
        topic in prompt for topic, prompt in zip(topics, drift_prompts, strict=True)
    )
    assert all("scope_drift" not in row["reasons"] for row in runtime.dispatch_audit_events)


def test_v30_dsh_delegated_prompt_compensation_and_post_folding(
    tmp_path,
) -> None:
    policy = build_stage25_policy(V30)
    bridge = DshOnlineBridge(policy=policy)

    # Case A: user/message delegated prompt compensation.
    bridge.handle_event(
        {
            "event": "user/message",
            "session_id": "parent-1",
            "run_id": "run-1",
            "turn_id": "turn-1",
            "message_id": "m-parent-1",
            "origin": "human",
            "visible_text": "Parent task",
        }
    )
    bridge.handle_event(
        {
            "event": "user/message",
            "session_id": "child-1",
            "run_id": "run-1",
            "turn_id": "turn-2",
            "message_id": "m-child-1",
            "origin": "delegated_prompt",
            "parent_session_id": "parent-1",
            "delegated_prompt": "Fix child module",
            "is_delegated": True,
            "visible_text": "Fix child module",
        }
    )
    assert bridge._delegated_prompts["child-1"]["prompt"] == (
        "Fix child module"
    )
    assert bridge._delegated_prompts["child-1"]["parent_session_id"] == (
        "parent-1"
    )
    child_staged = bridge._runtimes["child-1"].governor._staged_levers
    assert child_staged is not None
    assert child_staged._request == "Fix child module"
    assert "parent-1" not in bridge._delegated_prompts
    parent_staged = bridge._runtimes["parent-1"].governor._staged_levers
    assert parent_staged is not None
    assert parent_staged._request != "Fix child module"
    assert parent_staged._request == "Parent task"

    bridge.handle_event(
        {
            "event": "user/message",
            "session_id": "child-1",
            "run_id": "run-1",
            "turn_id": "turn-3",
            "message_id": "m-child-2",
            "origin": "delegated_prompt",
            "parent_session_id": "parent-1",
            "delegated_prompt": "Overwrite attempt",
            "is_delegated": True,
            "visible_text": "Overwrite attempt",
        }
    )
    assert bridge._delegated_prompts["child-1"]["prompt"] == (
        "Fix child module"
    )

    # Case B: agent/pre-step delegated prompt compensation.
    bridge.handle_event(
        {
            "event": "agent/pre-step",
            "session_id": "child-2",
            "run_id": "run-1",
            "turn_id": "turn-4",
            "parent_session_id": "parent-1",
            "delegated_prompt": "Handle step task",
            "is_delegated": True,
        }
    )
    assert bridge._delegated_prompts["child-2"]["prompt"] == (
        "Handle step task"
    )
    assert bridge._delegated_prompts["child-2"]["parent_session_id"] == (
        "parent-1"
    )
    child2_staged = bridge._runtimes["child-2"].governor._staged_levers
    assert child2_staged is not None
    assert child2_staged._request == "Handle step task"
    assert parent_staged._request == "Parent task"
    assert "parent-1" not in bridge._delegated_prompts

    bridge.handle_event(
        {
            "event": "agent/pre-step",
            "session_id": "child-2",
            "run_id": "run-1",
            "turn_id": "turn-4",
            "parent_session_id": "parent-1",
            "delegated_prompt": "Ignored overwrite",
            "is_delegated": True,
        }
    )
    assert bridge._delegated_prompts["child-2"]["prompt"] == (
        "Handle step task"
    )

    # Case C: post-execute folding guards.
    post_bridge = DshOnlineBridge(
        policy=replace(policy, enable_post_execute_folding=True)
    )
    spill = tmp_path / "dsh_spill.log"
    spill.write_text("x" * 15000, encoding="utf-8")
    shapings: list[dict[str, Any]] = []

    def fake_shaper(**kwargs):
        shapings.append(kwargs)
        return {
            "replacement_content": "[dsh folded]",
            "spill_path": str(spill),
            "shaping_kind": "deterministic_log_fold",
        }

    def pre(call_id: str, tool: str, tool_input: dict[str, Any]) -> dict:
        return post_bridge.handle_event(
            {
                "event": "tools/pre-execute",
                "session_id": "dsh-c",
                "run_id": "run-c",
                "turn_id": "turn-c",
                "step_id": "step-1",
                "call_id": call_id,
                "attempt_id": call_id,
                "agent_id": "agent-c",
                "cwd": "/repo",
                "tool_name": tool,
                "tool_input": tool_input,
                "is_final_deliverable": False,
            }
        )

    def post(
        call_id: str,
        tool: str,
        tool_input: dict[str, Any],
        tool_output: Any,
        *,
        is_error: bool = False,
    ) -> dict:
        return post_bridge.handle_event(
            {
                "event": "tools/post-execute",
                "session_id": "dsh-c",
                "run_id": "run-c",
                "turn_id": "turn-c",
                "step_id": "step-1",
                "call_id": call_id,
                "attempt_id": call_id,
                "agent_id": "agent-c",
                "cwd": "/repo",
                "tool_name": tool,
                "tool_input": tool_input,
                "tool_output": tool_output,
                "is_error": is_error,
            }
        )

    pre("read-1", "read", {"path": "/repo/a.py"})
    runtime = post_bridge._runtimes["dsh-c"]
    runtime.governor.evaluate_post_execute_shaping = fake_shaper
    read_out = post(
        "read-1", "read", {"path": "/repo/a.py"}, {"content": "x" * 15000}
    )
    assert read_out == {}
    assert shapings == []

    bash_input = {"command": "cat big.log"}
    pre("bash-err-1", "bash", bash_input)
    failed_flag = post(
        "bash-err-1",
        "bash",
        bash_input,
        {"stdout": "x" * 15000, "exit_code": 0},
        is_error=True,
    )
    assert failed_flag == {}
    assert shapings == []

    pre("bash-err-2", "bash", bash_input)
    failed_code = post(
        "bash-err-2",
        "bash",
        bash_input,
        {"stdout": "err", "exit_code": 2},
    )
    assert failed_code == {}
    assert shapings == []

    pre("bash-ok", "bash", bash_input)
    folded = post(
        "bash-ok",
        "bash",
        bash_input,
        {"stdout": "x" * 15000, "exit_code": 0},
    )
    assert folded["replacement_content"] == "[dsh folded]"
    assert folded["spill_path"] == str(spill)
    assert folded["shaping_kind"] == "deterministic_log_fold"
    assert folded["exit_code"] == 0
    assert len(shapings) == 1

@pytest.mark.parametrize(
    ("subtype", "hint", "body"),
    [
        ("B.1", None, "write makes no change; move on."),
        ("C.1", None, "same call failed; change inputs first."),
        ("C.2", None, "prior step proved infeasible; try another way."),
        ("E.2", None, "may violate a user constraint; verify first."),
        (
            "E.2",
            "Do not modify config.yaml",
            "may violate user constraint (Do not modify config.yaml); verify first.",
        ),
        (
            "E.2",
            "Do not modify config.yaml before the migration window opens",
            "may violate user constraint (Do not modify config.yaml before the); verify first.",
        ),
    ],
)
@pytest.mark.parametrize("repair", [False, True])
def test_v30_block_wording_and_length(subtype, hint, body, repair) -> None:
    ref = "a" * 32 if repair else None
    prefix = "Policy block (not tool error)"
    if repair:
        prefix += " (already blocked once)"
    result = render_safe(
        _classify_subtype(subtype),
        InterventionAction.BLOCK_PRE,
        ref=ref,
        repair=repair,
        concrete_hint=hint,
        stage="pre",
        v30_specific_block_wording=True,
    )
    if repair:
        expected = f"{prefix}: {body} Reference: {ref}."
        if hint and len(expected) > 160:
            expected = f"{prefix}: may violate a user constraint; verify first. Reference: {ref}."
    else:
        expected = f"{prefix}: {body}"
    assert result == expected
    assert len(result) <= 160
    if subtype == "C.2" and not repair:
        assert len(result) == 77


@pytest.mark.parametrize("host", ["claude", "dsh"])
@pytest.mark.parametrize("folding", [False, True], ids=["default", "opt-in"])
def test_v30_large_shell_result_rewrite_and_disk_spill(
    tmp_path, monkeypatch, host, folding
) -> None:
    monkeypatch.setenv("TOKENGUARD_SPILL_ROOT", str(tmp_path))
    monkeypatch.setenv("RQ4_NATIVE_ROOT", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    policy = build_stage25_policy(V30)
    if folding:
        policy = replace(policy, enable_post_execute_folding=True)
    stdout = "build output line\n" * 1000
    output = {"stdout": stdout, "exit_code": 0}
    if host == "claude":
        bridge, _, _ = _v30_claude_bridge(tmp_path, policy=policy)
        call = {
            "session_id": "v30-claude-session",
            "cwd": str(repo),
            "tool_use_id": "build",
            "tool_name": "Bash",
            "tool_input": {"command": "npm run build"},
        }
        bridge.handle_native_payload({"hook_event_name": "PreToolUse", **call})
        post = bridge.handle_native_payload(
            {"hook_event_name": "PostToolUse", "tool_response": output, **call}
        )
        replacement = post.get("hookSpecificOutput", {}).get("updatedToolOutput")
        rewritten = replacement["stdout"] if replacement is not None else None
    else:
        bridge = DshOnlineBridge(policy=policy, audit_path=tmp_path / "dsh.jsonl")
        call = {
            "session_id": "dsh",
            "run_id": "run",
            "turn_id": "turn",
            "step_id": "step",
            "call_id": "build",
            "attempt_id": "build",
            "agent_id": "agent",
            "cwd": str(repo),
            "tool_name": "bash",
            "tool_input": {"command": "npm run build"},
        }
        bridge.handle_event({"event": "tools/pre-execute", **call})
        post = bridge.handle_event(
            {"event": "tools/post-execute", "tool_output": output, **call}
        )
        rewritten = post.get("replacement_content")
    spills = list(tmp_path.rglob("spill_step*"))
    if folding:
        assert rewritten is not None and len(rewritten) < len(stdout)
        assert "deterministic log fold" in rewritten
        [spill] = spills
        assert spill.read_text(encoding="utf-8") == stdout
    else:
        assert rewritten is None
        assert spills == []


def _wire_claude(manager, cwd, name, event_id, **payload):
    session = "wave3-claude"
    return manager.handle_wire_request(
        "claude",
        {
            "kind": "hook",
            "hook_event_name": name,
            "session_id": session,
            "event_id": event_id,
            "payload": {
                "hook_event_name": name,
                "session_id": session,
                "prompt_id": "turn",
                "cwd": str(cwd),
                **payload,
            },
        },
    )


@pytest.mark.parametrize("mode", ["full", "local_only"])
def test_v30_repeated_file_read_has_no_a1_intervention_or_rewrite(
    tmp_path, mode
) -> None:
    target = tmp_path / "app.py"
    content = "value = 42\n" * 1500
    target.write_text(content, encoding="utf-8")
    manager = SessionManager(
        _plugin_config(tmp_path, mode=mode),
        environ={},
        semantic_factory=lambda *_: _fake_semantic(),
        persist_config=False,
    )
    read = {"tool_name": "Read", "tool_input": {"file_path": str(target)}}
    for call_id in ("read-first", "read-repeat"):
        pre = _wire_claude(
            manager,
            tmp_path,
            "PreToolUse",
            f"{call_id}-pre",
            tool_use_id=call_id,
            **read,
        )
        assert (
            pre["body"]["output"]
            .get("hookSpecificOutput", {})
            .get("permissionDecision")
            != "deny"
        )
        post = _wire_claude(
            manager,
            tmp_path,
            "PostToolUse",
            f"{call_id}-post",
            tool_use_id=call_id,
            tool_response={
                "file": {
                    "content": content,
                    "startLine": 1,
                    "numLines": 1500,
                    "totalLines": 1500,
                }
            },
            **read,
        )
        assert "updatedToolOutput" not in post["body"]["output"].get(
            "hookSpecificOutput", {}
        )
    scope = manager._scopes[("claude", DEFAULT_RUN_ID, "wave3-claude", "main", 0)]
    governor = scope.session.governor
    assert (
        governor._policy.resolve_action(
            _classify_subtype("A.1"),
            stage="pre",
            host_capabilities=CLAUDE_NATIVE_CAPABILITIES,
        )
        is InterventionAction.OBSERVE_ONLY
    )
    rows = [
        json.loads(line)
        for line in Path(scope.session.binding.audit_path)
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    a1 = [row for row in rows if row.get("policy_subtype") == "A.1"]
    assert a1
    assert all(row.get("delivery_id") is None and row["allow_execution"] for row in a1)
    assert list(tmp_path.rglob("spill_step*")) == []


@pytest.mark.parametrize(
    "case",
    [
        "identical",
        "identical-edit",
        "changed-proposal",
        "disk-changed",
        "unknown",
        "partial-read",
    ],
)
def test_v30_b1_noop_write_through_real_plugin_facts_and_host(tmp_path, case) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "app.py"
    content = "value = 42\nother = 10\n"
    target.write_text(content, encoding="utf-8", newline="\n")
    manager = SessionManager(_plugin_config(tmp_path), environ={}, persist_config=False)
    read = {
        "tool_name": "Read",
        "tool_input": {"file_path": str(target)},
        "tool_use_id": "read",
    }
    if case != "unknown":
        _wire_claude(manager, repo, "PreToolUse", "read-pre", **read)
        partial = case == "partial-read"
        _wire_claude(
            manager,
            repo,
            "PostToolUse",
            "read-post",
            tool_response={
                "file": {
                    "content": content.splitlines()[0] if partial else content,
                    "startLine": 1,
                    "numLines": 1 if partial else 2,
                    "totalLines": 2,
                }
            },
            **read,
        )
    if case == "disk-changed":
        # Preserve size and mtime so that stale content cannot pass on stat alone.
        old_stat = target.stat()
        target.write_text(content.replace("42", "99"), encoding="utf-8", newline="\n")
        os.utime(target, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
    if case == "identical-edit":
        tool = "Edit"
        tool_input = {"file_path": str(target), "old_string": "42", "new_string": "42"}
    else:
        tool = "Write"
        proposed = (
            content.replace("42", "99") if case == "changed-proposal" else content
        )
        tool_input = {"file_path": str(target), "content": proposed}
    result = _wire_claude(
        manager,
        repo,
        "PreToolUse",
        "write-pre",
        tool_name=tool,
        tool_input=tool_input,
        tool_use_id="write",
    )
    scope = manager._scopes[("claude", DEFAULT_RUN_ID, "wave3-claude", "main", 0)]
    decision = scope.session.governor._pending["write"].decision
    permission = (
        result["body"]["output"].get("hookSpecificOutput", {}).get("permissionDecision")
    )
    if case.startswith("identical"):
        assert decision.action is InterventionAction.BLOCK_PRE
        assert decision.hit.subtype.policy_subtype == "B.1"
        assert not decision.allow_execution
        assert "Policy block (not tool error): write makes no change; move on." in (
            decision.payload.message
        )
        assert permission == "deny"
    else:
        assert decision.allow_execution
        assert decision.hit is None or decision.hit.subtype.policy_subtype != "B.1"
        assert permission != "deny"


@pytest.mark.parametrize(
    ("host", "tool", "case"),
    [
        pytest.param("claude_code", "Read", "read", id="read"),
        pytest.param("claude_code", "Write", "missing-digest", id="missing-digest"),
        pytest.param("claude_code", "Write", "wrong-target", id="wrong-target"),
        pytest.param("claude_code", "Write", "valid-write", id="valid-write"),
        pytest.param(
            "claude_code", "Edit", "valid-same-strings", id="valid-same-strings"
        ),
        pytest.param(
            "claude_code", "Write", "unrecorded-producer", id="unrecorded-producer"
        ),
        pytest.param("claude_code", "Edit", "missing-producer", id="missing-producer"),
        pytest.param("dsh", "Write", "valid-write", id="valid-dsh-source"),
        pytest.param("dsh", "Write", "cross-host-source", id="cross-host-source"),
    ],
)
def test_v30_b1_governor_binds_noop_proof_to_write_request(
    tmp_path, host, tool, case
) -> None:
    session = _native_session(tmp_path, host)
    governor = session.governor
    target = "/repo/app.py"
    content = "value = 42\n"
    source = {"file_path": target}
    read, read_event = _call_and_event(
        session, 1, "Read", source, attempt="source-read", batch=None, cwd="/repo"
    )
    assert session.pre(
        turn="turn-1",
        attempt=read.call_id,
        call=read,
        event=read_event,
        facts={"is_final_deliverable": False},
    ).allow_execution
    session.post(
        turn="turn-1",
        event=replace(
            read_event,
            event_id="source-read-result",
            order_key=(2,),
            kind="tool_result",
            content=content,
            result_status="complete",
        ),
        facts={"call_succeeded": True},
    )

    arguments = {"file_path": target}
    if tool == "Write":
        arguments["content"] = content
    elif tool == "Edit":
        arguments.update(old_string=content, new_string=content)
    call, event = _call_and_event(
        session, 3, tool, arguments, attempt="proof-check", batch=None, cwd="/repo"
    )
    proof = {
        "disk_verified": True,
        "target": "/repo/other.py" if case == "wrong-target" else target,
        "form": "same_strings" if tool == "Edit" else "same_content",
        "source_id": "user-plugin:dsh" if host == "dsh" else "claude_post_tool_use",
        "producer": read.call_id,
        "actor": "main",
        "epoch": governor.proof_epoch,
    }
    if case != "missing-digest":
        proof["request_digest"] = canonical_request_digest(call)
    if case == "unrecorded-producer":
        proof["producer"] = "never-observed"
    elif case == "missing-producer":
        del proof["producer"]
    elif case == "cross-host-source":
        proof["source_id"] = "user-plugin:claude"
    decision = governor.handle_pre_tool_call(
        turn_id="turn-1",
        attempt_id=call.call_id,
        call=call,
        event=event,
        tool_name=tool,
        tool_input=arguments,
        cwd="/repo",
        path_platform="posix",
        is_final_deliverable=False,
        noop_write_proof=proof,
    )

    if case in {"valid-write", "valid-same-strings"}:
        assert decision.action is InterventionAction.BLOCK_PRE
        assert not decision.allow_execution
        assert decision.hit.subtype.policy_subtype == "B.1"
    else:
        assert decision.allow_execution
        if case == "missing-producer":
            assert decision.action is InterventionAction.OBSERVE_ONLY
            assert decision.payload is None
        else:
            assert decision.hit is None or decision.hit.subtype.policy_subtype != "B.1"


@pytest.mark.parametrize(
    "proven",
    [
        pytest.param(True, id="full-read"),
        pytest.param(False, id="partial-read"),
    ],
)
def test_v30_c2_host_blocks_only_a_proven_infeasible_edit(tmp_path, proven) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "app.py"
    content = "value = 42\nother = 10\n"
    target.write_text(content, encoding="utf-8", newline="\n")
    manager = SessionManager(_plugin_config(tmp_path), environ={}, persist_config=False)
    read = {
        "tool_name": "Read",
        "tool_input": {"file_path": str(target)},
        "tool_use_id": "read",
    }
    if not proven:
        read["tool_input"]["limit"] = 1
    lines = content.splitlines() if proven else content.splitlines()[:1]
    output = "\n".join(f"{number:6}→{line}" for number, line in enumerate(lines, 1))
    _wire_claude(manager, repo, "PreToolUse", "read-pre", **read)
    _wire_claude(
        manager,
        repo,
        "PostToolUse",
        "read-post",
        tool_response={
            "file": {
                "content": output,
                "startLine": 1,
                "numLines": len(lines),
                "totalLines": 2,
            }
        },
        **read,
    )
    result = _wire_claude(
        manager,
        repo,
        "PreToolUse",
        "edit-pre",
        tool_name="Edit",
        tool_input={
            "file_path": str(target),
            "old_string": "value = 99",
            "new_string": "value = 100",
        },
        tool_use_id="edit",
    )

    scope = manager._scopes[("claude", DEFAULT_RUN_ID, "wave3-claude", "main", 0)]
    decision = scope.session.governor._pending["edit"].decision
    specific = result["body"]["output"].get("hookSpecificOutput", {})
    if proven:
        assert decision.hit is not None
        assert decision.hit.subtype.policy_subtype == "C.2"
        assert decision.action is InterventionAction.BLOCK_PRE, decision.audit.reason_code
        assert not decision.allow_execution
        assert specific["permissionDecision"] == "deny"
        expected = "Policy block (not tool error): prior step proved infeasible; try another way."
        assert decision.payload.message == specific["permissionDecisionReason"] == expected
        assert len(decision.payload.message) == 77
    else:
        assert decision.allow_execution
        assert decision.payload is None
        assert specific.get("permissionDecision") is None


def _native_session(
    tmp_path, host="dsh", *, preset=V30, verifier=None, semantic=None, actor="main"
):
    capabilities = {"pre_tool_deny", "prompt_context"}
    if host == "dsh":
        capabilities.add("model_visible")
    binding = Binding(
        scope=(host, "run", "wave3", actor, 0),
        version="user-plugin",
        arm=AblationArm.FULL,
        revision=POLICY_REVISION,
        ledger=_new_ledger(),
        audit_path=tmp_path / "audit.jsonl",
        semantic=semantic if semantic is not None else _fake_semantic(verifier),
        capabilities=frozenset(capabilities),
        path_platform="posix",
        policy_config=build_stage25_policy(preset),
        user_plugin_mode=True,
    )
    return open_session(binding, _graph_context("posix"))


def _user_turn(session, order, text, *, cwd=None):
    event = ReplayEvent(
        event_id=f"user-{order}",
        trace_id=session.session_id,
        order_key=(order,),
        kind="message",
        role="user",
        origin="human",
        content=text,
        cwd=cwd,
    )
    session.boundary(turn=f"turn-{order}", kind="user", event=event)
    return event


def _call_and_event(
    session, order, tool, arguments, *, attempt, batch, cwd, event_id=None
):
    call = PendingCall(
        trace_id=session.session_id,
        call_id=attempt,
        original_call_id=None,
        message_index=order,
        call_index=0,
        tool_name_raw=tool,
        arguments_raw=json.dumps(arguments),
        arguments=arguments,
        argument_status="valid",
        batch_id=batch,
    )
    event = ReplayEvent(
        event_id=event_id or f"request-{order}",
        trace_id=session.session_id,
        order_key=(order,),
        kind="tool_call",
        call_id=attempt,
        tool_name_raw=tool,
        arguments=arguments,
        argument_status="valid",
        batch_id=batch,
        cwd=cwd,
    )
    return call, event


def _native_pre(
    session, order, tool, arguments, *, batch=None, cwd="/repo", turn="turn-1"
):
    attempt = f"attempt-{order}"
    call, event = _call_and_event(
        session, order, tool, arguments, attempt=attempt, batch=batch, cwd=cwd
    )
    return session.pre(
        turn=turn,
        attempt=attempt,
        call=call,
        event=event,
        facts={"cwd": cwd, "is_final_deliverable": False},
    )


def _assert_e2_denied(decision):
    assert decision.action is InterventionAction.BLOCK_PRE
    assert decision.hit.subtype.policy_subtype == "E.2"
    assert decision.allow_execution is False
    assert decision.payload is not None


def _ack_e2_denial(session, host, decision):
    delivery = decision.payload.delivery_id
    assert session.ack(delivery, stage="written", evidence_id=f"{delivery}:written")
    if host == "dsh":
        assert session.governor.settle_unstarted(
            attempt_id=decision.audit.attempt_id,
            reason="host_denied",
            evidence_id=f"{delivery}:unstarted",
        )
        for stage in ("host_applied", "model_visible"):
            assert session.ack(delivery, stage=stage, evidence_id=f"{delivery}:{stage}")
        assert delivery in session.governor.effective_blocks
    return delivery


def _e2_session(tmp_path, host, *paths, preset=V30):
    bans = [
        {"kind": "write", "quote": f"Do not modify {path}", "paths": [path]}
        for path in paths
    ] or [{"kind": "write", "quote": "Do not modify any files"}]
    response = json.dumps({"kind": "answer", "turn_relation": "new", "bans": bans})
    return _native_session(
        tmp_path, host, preset=preset, verifier=_FakeVerifier(answer=lambda _prompt: response)
    )


@pytest.mark.parametrize("host", ["dsh", "claude_code", "codex"])
def test_v30_e2_ack_does_not_release_a_previously_denied_batch(tmp_path, host) -> None:
    session = _e2_session(tmp_path, host, "config.yaml")
    _user_turn(session, 1, "Do not modify config.yaml.")
    args = {"file_path": "/repo/config.yaml", "content": "debug: true"}
    first = _native_pre(session, 2, "Write", args, batch="A")
    _assert_e2_denied(first)
    _assert_e2_denied(_native_pre(session, 3, "Write", args, batch="B"))
    _assert_e2_denied(_native_pre(session, 4, "Write", args, batch="C"))
    _ack_e2_denial(session, host, first)

    _assert_e2_denied(_native_pre(session, 5, "Write", args, batch="B"))
    fresh = _native_pre(session, 6, "Write", args, batch="D")
    assert fresh.allow_execution
    assert fresh.audit.reason_code == "allow_pre:e2_retry_released"


@pytest.mark.parametrize("host", ["dsh", "claude_code", "codex"])
@pytest.mark.parametrize("interleaved_tool", ["Write", "Read"])
def test_v30_e2_interleaved_batch_is_ineligible_for_retry(
    tmp_path, host, interleaved_tool
) -> None:
    session = _e2_session(tmp_path, host, "a.py", "b.py")
    _user_turn(session, 1, "Do not modify a.py. Do not modify b.py.")
    args_a = {"file_path": "/repo/a.py", "content": "a = 1"}
    args_b = {"file_path": "/repo/b.py"}
    if interleaved_tool == "Write":
        args_b["content"] = "b = 2"

    first = _native_pre(session, 2, "Write", args_a, batch="A")
    _assert_e2_denied(first)
    interleaved = _native_pre(session, 3, interleaved_tool, args_b, batch="B")
    if interleaved_tool == "Write":
        _assert_e2_denied(interleaved)
    else:
        assert interleaved.allow_execution
    _assert_e2_denied(_native_pre(session, 4, "Write", args_a, batch="C"))
    _ack_e2_denial(session, host, first)

    _assert_e2_denied(_native_pre(session, 5, "Write", args_a, batch="B"))
    fresh = _native_pre(session, 6, "Write", args_a, batch="D")
    assert fresh.allow_execution
    assert fresh.audit.reason_code == "allow_pre:e2_retry_released"


@pytest.mark.parametrize("host", ["dsh", "claude_code", "codex"])
def test_v30_e2_conflicting_ack_retires_only_its_constraint_ticket(tmp_path, host) -> None:
    session = _e2_session(tmp_path, host, "config.yaml", "secrets.json")
    _user_turn(session, 1, "Do not modify config.yaml. Do not modify secrets.json.")
    config = {"file_path": "/repo/config.yaml", "content": "debug: true"}
    secrets = {"file_path": "/repo/secrets.json", "content": "{}"}
    first = _native_pre(session, 2, "Write", config, batch="A")
    second = _native_pre(session, 3, "Write", secrets, batch="B")
    for decision in (first, second):
        _assert_e2_denied(decision)
    delivery_a = _ack_e2_denial(session, host, first)
    delivery_b = _ack_e2_denial(session, host, second)
    assert not session.ack(
        delivery_a, stage="written", evidence_id="conflicting-written"
    )
    assert delivery_a in session.governor._conflicted
    assert delivery_b not in session.governor._conflicted

    _assert_e2_denied(_native_pre(session, 4, "Write", config, batch="C"))
    retry_b = _native_pre(session, 5, "Write", secrets, batch="D")
    assert retry_b.allow_execution
    assert retry_b.audit.reason_code == "allow_pre:e2_retry_released"


@pytest.mark.parametrize("host", ["dsh", "claude_code", "codex"])
def test_v30_e2_global_constraint_releases_only_once_across_targets(tmp_path, host) -> None:
    session = _e2_session(tmp_path, host)
    _user_turn(session, 1, "Do not modify any files.")
    args_a = {"file_path": "/repo/a.py", "content": "a = 1"}
    args_b = {"file_path": "/repo/b.py", "content": "b = 2"}
    first = _native_pre(session, 2, "Write", args_a, batch="A")
    _assert_e2_denied(first)
    _ack_e2_denial(session, host, first)
    retry_a = _native_pre(session, 3, "Write", args_a, batch="B")
    assert retry_a.allow_execution
    assert retry_a.audit.reason_code == "allow_pre:e2_retry_released"

    second = _native_pre(session, 4, "Write", args_b, batch="C")
    _assert_e2_denied(second)
    _ack_e2_denial(session, host, second)
    retry_b = _native_pre(session, 5, "Write", args_b, batch="D")
    _assert_e2_denied(retry_b)
    assert retry_b.balance.reason == "explicit_constraint_retry_release_already_consumed"


_GLOBAL_WRITE_BAN = {"kind": "write", "quote": "先别改代码"}
_TEST_AND_CONFIG_BANS = (
    {"kind": "exec", "quote": "不要跑测试", "runs": ["test"]},
    {"kind": "write", "quote": "不要修改 config.yaml", "paths": ["config.yaml"]},
)


@pytest.mark.parametrize(
    "follow_up",
    ["可以修改？", "举个例子：可以修改。", "你可以修改 config.yaml 吗？", "现在可以修改了"],
)
def test_v30_ambiguous_write_permission_keeps_config_banned(tmp_path, follow_up) -> None:
    def answer(prompt):
        latest = prompt.rsplit("## Latest User Message\n", 1)[1].strip()
        if latest == "现在可以修改了":
            return json.dumps(
                {
                    "kind": "change",
                    "turn_relation": "lift_constraint",
                    "lifted_scopes": ["no_write"],
                    "bans": _TEST_AND_CONFIG_BANS,
                }
            )
        return json.dumps(
            {
                "kind": "answer",
                "turn_relation": "continue" if latest == follow_up else "new",
                "bans": (_GLOBAL_WRITE_BAN, *_TEST_AND_CONFIG_BANS),
            }
        )

    session = _native_session(tmp_path, verifier=_FakeVerifier(answer=answer))
    _user_turn(session, 1, "先别改代码，不要跑测试，也不要修改 config.yaml")
    args = {"file_path": "/repo/config.yaml", "content": "debug: true"}
    _assert_e2_denied(_native_pre(session, 2, "Write", args))

    _user_turn(session, 3, follow_up)
    decision = _native_pre(session, 4, "Write", args, turn="turn-3")
    _assert_e2_denied(decision)
    assert "不要修改 config.yaml" in decision.payload.message


@pytest.mark.parametrize(
    ("host", "preset", "releases"),
    [
        ("dsh", V30, True),
        ("claude_code", V30, True),
        ("codex", V30, True),
        ("dsh", V29, False),
        ("claude_code", V29, False),
        ("codex", V29, False),
    ],
)
def test_e2_receipt_requirements_and_single_retry(
    tmp_path, host, preset, releases
) -> None:
    session = _e2_session(tmp_path, host, "config.yaml", preset=preset)
    query = "Do not modify config.yaml."
    _user_turn(session, 1, query)
    args = {"file_path": "/repo/config.yaml", "content": "debug: true\n"}
    first = _native_pre(session, 2, "Write", args, batch="batch-1")
    _assert_e2_denied(first)
    if preset == V30:
        hint = first.payload.message.split("may violate user constraint (", 1)[1].split(
            ")", 1
        )[0]
        assert query.startswith(hint)
        assert 0 < len(hint) <= 40
    _assert_e2_denied(_native_pre(session, 3, "Write", args, batch="batch-1"))
    delivery = first.payload.delivery_id
    assert session.ack(delivery, stage="written", evidence_id="written")
    if host == "dsh":
        assert session.governor.settle_unstarted(
            attempt_id="attempt-2",
            reason="host_denied",
            evidence_id="deny-confirmation",
        )
        assert not _native_pre(
            session, 4, "Write", args, batch="batch-2"
        ).allow_execution
        assert session.ack(delivery, stage="host_applied", evidence_id="applied")
        assert not _native_pre(
            session, 5, "Write", args, batch="batch-2"
        ).allow_execution
        assert session.ack(delivery, stage="model_visible", evidence_id="visible")
        assert delivery in session.governor.effective_blocks
        assert not _native_pre(session, 6, "Write", args).allow_execution
    else:
        assert set(session.governor._deliveries[delivery].receipts) == {"written"}
        assert delivery not in session.governor.effective_blocks
    _assert_e2_denied(_native_pre(session, 7, "Write", args, batch="batch-1"))
    retry = _native_pre(session, 8, "Write", args, batch="batch-3")
    assert retry.allow_execution is releases
    if releases:
        assert retry.audit.reason_code == "allow_pre:e2_retry_released"
        assert retry.payload is None
    else:
        _assert_e2_denied(retry)
    _assert_e2_denied(_native_pre(session, 9, "Write", args, batch="batch-4"))
    if host != "dsh":
        assert set(session.governor._deliveries[delivery].receipts) == {"written"}


@pytest.mark.parametrize("host", ["claude_code", "codex"])
def test_v30_plugin_written_ack_keeps_its_batch_after_unacknowledged_deny(
    tmp_path, host
) -> None:
    session = _e2_session(tmp_path, host, "config.yaml")
    _user_turn(session, 1, "Do not modify config.yaml.")
    args = {"file_path": "/repo/config.yaml", "content": "debug: true"}

    first = _native_pre(session, 2, "Write", args, batch="batch-1")
    _assert_e2_denied(first)
    _assert_e2_denied(_native_pre(session, 3, "Write", args, batch="batch-2"))
    delivery = first.payload.delivery_id
    assert session.ack(delivery, stage="written", evidence_id="written")

    _assert_e2_denied(_native_pre(session, 4, "Write", args, batch="batch-1"))
    retry = _native_pre(session, 5, "Write", args, batch="batch-3")
    assert retry.allow_execution
    assert retry.audit.reason_code == "allow_pre:e2_retry_released"


@pytest.mark.parametrize("host", ["claude_code", "codex"])
def test_v30_plugin_written_path_retries_without_batch_metadata(tmp_path, host) -> None:
    session = _e2_session(tmp_path, host, "config.yaml")
    _user_turn(session, 1, "Do not modify config.yaml.")
    args = {"file_path": "/repo/config.yaml", "content": "debug: true"}
    first = _native_pre(session, 2, "Write", args)
    _assert_e2_denied(first)
    _assert_e2_denied(_native_pre(session, 3, "Write", args))
    delivery = first.payload.delivery_id
    assert session.ack(delivery, stage="written", evidence_id="written")
    retry = _native_pre(session, 4, "Write", args)
    assert retry.allow_execution
    assert retry.audit.reason_code == "allow_pre:e2_retry_released"
    _assert_e2_denied(_native_pre(session, 5, "Write", args))
    assert set(session.governor._deliveries[delivery].receipts) == {"written"}


@pytest.mark.parametrize("written_only", [False, True])
@pytest.mark.parametrize("prior", ["same-constraint", "other-constraint", "B.1"])
def test_e2_retry_balance_isolates_subtype_and_constraint(
    tmp_path, prior, written_only
) -> None:
    loop = LightweightBalanceLoop()
    no_write, protected = (
        read_bans("Do not write any files.")[0],
        read_bans("Do not modify config.yaml.")[0],
    )
    assert no_write.constraint_id != protected.constraint_id
    common = {
        "session_id": "session",
        "turn_id": "turn",
        "policy_revision": POLICY_REVISION,
        "tool_name": "Write",
        "tool_input": {"file_path": "config.yaml", "content": "debug: true"},
        "cwd": str(tmp_path),
        "retry_release_rule": "first_genuine_retry",
        "persistence_limit": 2,
        "allow_explicit_constraint_retry_release": True,
        "allow_plugin_written_retry_release": written_only,
    }
    first_id = (
        no_write.constraint_id
        if prior == "other-constraint"
        else protected.constraint_id
    )
    first = loop.evaluate_pre_block(
        **common,
        attempt_id="first",
        model_decision_id="model-1",
        decision_batch_id="batch-1",
        explicit_constraint_violation=prior != "B.1",
        explicit_constraint_proof_valid=prior != "B.1",
        denial_source="B.1" if prior == "B.1" else "explicit_constraint",
        constraint_id=first_id if prior != "B.1" else None,
    )
    assert not first.allow_execution
    assert loop.bind_delivery("session", "turn", POLICY_REVISION, "first", "delivery")
    confirm = (
        loop.confirm_plugin_written_deny
        if written_only
        else loop.confirm_deny_delivered
    )
    assert confirm("session", "turn", "first", "delivery")
    second = loop.evaluate_pre_block(
        **common,
        attempt_id="second",
        model_decision_id="model-2",
        decision_batch_id="batch-2",
        explicit_constraint_violation=True,
        explicit_constraint_proof_valid=True,
        denial_source="explicit_constraint",
        constraint_id=protected.constraint_id,
        prior_deny_written_unexecuted=True,
    )
    assert second.allow_execution is (prior == "same-constraint")


@pytest.mark.parametrize(
    "boundary", ["fresh-retry", "digest_conflict", "attempt_mismatch"]
)
def test_workspace_isolation_overrides_balance_and_conflict_fallbacks(
    tmp_path, boundary
) -> None:
    session = _native_session(tmp_path)
    governor = session.governor
    cwd = "/tmp/live_work/stage25_T0153_OPT_r0"
    own = {"file_path": f"{cwd}/app.py"}
    other = {"file_path": "/tmp/live_work/stage25_T0153_V0_r0/app.py"}

    if boundary == "fresh-retry":
        first = _native_pre(session, 1, "Read", other, batch="batch-1", cwd=cwd)
        _assert_e2_denied(first)
        delivery = first.payload.delivery_id
        assert governor.settle_unstarted(
            attempt_id="attempt-1",
            reason="host_denied",
            evidence_id="isolated-unstarted",
        )
        for stage in ("written", "host_applied", "model_visible"):
            assert session.ack(delivery, stage=stage, evidence_id=f"isolation-{stage}")
        assert delivery in governor.effective_blocks
        decision = _native_pre(session, 2, "Read", other, batch="batch-2", cwd=cwd)
    else:

        def pre(order, args):
            call, event = _call_and_event(
                session, order, "Read", args, attempt="reused", batch="batch-1", cwd=cwd
            )
            if boundary == "digest_conflict":
                return governor.handle_pre_tool_call(
                    turn_id="turn-1",
                    attempt_id="reused",
                    call=call,
                    event=event,
                    tool_name="Read",
                    tool_input=args,
                    cwd=cwd,
                    path_platform="posix",
                )
            event = replace(event, source_ref={"message_id": "same-message"})
            return session.pre(
                turn="turn-1",
                attempt="reused",
                call=call,
                event=event,
                facts={"cwd": cwd, "is_final_deliverable": False},
            )

        assert pre(1, own).allow_execution
        control = pre(2, {"file_path": f"{cwd}/different.py"})
        assert control.allow_execution
        assert control.audit.reason_code == boundary
        decision = pre(3, other)
    _assert_e2_denied(decision)
    assert decision.audit.reason_code == "cross_run_workspace_isolation"
    assert decision.balance is None
    assert "may" not in decision.payload.message.lower().split()
    assert "access outside your isolated workspace" in decision.payload.message


@pytest.mark.parametrize("mode", ["sync", "prefetch", "handoff-omitted-constraints"])
def test_v30_dual_intent_keeps_goal_and_lifts_only_no_write(
    tmp_path, monkeypatch, mode
) -> None:
    goal = "Fix the login bug"
    bans_text = "先别改代码，不要跑测试，也不要修改 config.yaml"
    approval = "行，把 bug 修掉"
    active_constraints = ["不要跑测试", "不要修改 config.yaml"]
    handoff = mode == "handoff-omitted-constraints"
    answer_started = threading.Event()
    release_answer = threading.Event()

    def answer(prompt):
        if approval in prompt:
            assert goal in prompt
            response = {
                "kind": "change",
                "items": ["Fix login validation"] if mode == "sync" else [],
                "turn_relation": "lift_constraint",
                "lifted_scopes": ["no_write"],
                "bans": _TEST_AND_CONFIG_BANS,
            }
            if handoff:
                answer_started.set()
                assert release_answer.wait(2)
            else:
                response["constraints"] = active_constraints
            return json.dumps(response)
        return json.dumps(
            {
                "kind": "change",
                "items": ["Fix login validation"],
                "turn_relation": "new",
                "bans": (_GLOBAL_WRITE_BAN, *_TEST_AND_CONFIG_BANS),
            }
        )

    verifier = _FakeVerifier(answer=answer)
    session = _native_session(tmp_path, verifier=verifier)
    governor = session.governor
    original = f"{goal}. {bans_text}"
    first = _user_turn(session, 1, original, cwd="/repo")
    assert (
        governor._staged_request_kind(original, event=first, call_id=None) == "change"
    )
    before = governor.intent_snapshot
    assert before.active_goal == goal
    assert before.items == ("Fix login validation",)
    before_bans = {ban.scope: ban for _, ban in governor._scan_standing_bans_raw()}
    assert set(before_bans) == {"no_write", "no_exec", "forbidden_path"}
    write = {"file_path": "/repo/login.py", "content": "fixed"}
    _assert_e2_denied(_native_pre(session, 2, "Write", write))

    second = _user_turn(session, 3, approval)
    if mode != "sync":
        worker = governor.prefetch_request_kind_async(
            approval, event_id=second.event_id
        )
        assert worker is not None
        try:
            if handoff:
                assert answer_started.wait(2)
                (publication,) = governor._request_kind_inflight.values()
                wait_for_publication = publication.wait
                waits = []

                def release_during_handoff(timeout=None):
                    waits.append(timeout)
                    release_answer.set()
                    return wait_for_publication(timeout)

                monkeypatch.setattr(publication, "wait", release_during_handoff)
                assert governor._staged_request_kind(
                    approval, event=second, call_id=None
                ) == "change"
                assert waits == [0.05]
                # Read the applied state directly before another sync can publish it.
                assert governor._intent_snapshot.latest_user_message == approval
                assert governor._staged_levers.constraints == tuple(active_constraints)
        finally:
            release_answer.set()
            worker.join(timeout=2)
        assert not worker.is_alive()
    else:
        assert (
            governor._staged_request_kind(approval, event=second, call_id=None)
            == "change"
        )
    after = governor.intent_snapshot
    assert after.kind == "change"
    assert after.latest_user_message == approval
    assert after.active_goal == before.active_goal
    assert after.items == before.items
    assert after.lifted_scopes == ("no_write",)
    assert {ban.scope: ban for _, ban in governor._scan_standing_bans_raw()} == {
        scope: before_bans[scope] for scope in ("no_exec", "forbidden_path")
    }
    assert governor._staged_levers.active_goal == after.active_goal
    assert governor._staged_levers._checklist_items == after.items
    assert after.constraints == tuple(active_constraints)
    assert governor._staged_levers.constraints == after.constraints
    assert sum(approval in prompt for prompt in verifier.prompts) == 1
    assert _native_pre(session, 4, "Write", write).allow_execution
    _assert_e2_denied(_native_pre(session, 5, "Bash", {"command": "pytest -q"}))
    _assert_e2_denied(
        _native_pre(session, 6, "Write", {**write, "file_path": "/repo/config.yaml"})
    )


@pytest.mark.parametrize("relation", ["lift_constraint", "continue"])
def test_v30_sync_intent_with_omitted_items_preserves_checklists(
    tmp_path, relation
) -> None:
    goal = "Fix the login bug. Do not modify files yet."
    follow_up = "Go ahead with the login fix."
    items = ("Login validation", "Login error message")

    def answer(prompt):
        if follow_up in prompt:
            return json.dumps(
                {
                    "kind": "change",
                    "turn_relation": relation,
                    "lifted_scopes": (
                        ["no_write"] if relation == "lift_constraint" else []
                    ),
                }
            )
        return json.dumps(
            {"kind": "change", "items": items, "turn_relation": "new"}
        )

    session = _native_session(tmp_path, verifier=_FakeVerifier(answer=answer))
    governor = session.governor
    first = _user_turn(session, 1, goal)
    assert governor._staged_request_kind(goal, event=first, call_id=None) == "change"
    assert governor.intent_snapshot.items == items
    assert governor._staged_levers._checklist_items == items

    second = _user_turn(session, 2, follow_up)
    assert (
        governor._staged_request_kind(follow_up, event=second, call_id=None) == "change"
    )
    assert governor.intent_snapshot.turn_relation == relation
    assert governor.intent_snapshot.items == items
    assert governor._staged_levers._checklist_items == items


def test_v30_analysis_follow_up_cannot_lift_standing_bans(tmp_path) -> None:
    follow_up = "继续分析原因"
    scopes = ["no_write", "no_exec", "forbidden_path"]

    def answer(prompt):
        return json.dumps(
            {
                "kind": "answer",
                "turn_relation": "continue" if follow_up in prompt else "new",
                "lifted_scopes": [],
                "bans": (_GLOBAL_WRITE_BAN, *_TEST_AND_CONFIG_BANS),
            }
        )

    verifier = _FakeVerifier(answer=answer)
    session = _native_session(tmp_path, verifier=verifier)
    governor = session.governor
    first = _user_turn(session, 1, "先别改代码，不要跑测试，也不要修改 config.yaml")
    assert governor._staged_request_kind(first.content, event=first, call_id=None) == "answer"
    assert {ban.scope for _, ban in governor._scan_standing_bans_raw()} == set(scopes)

    second = _user_turn(session, 2, follow_up)
    assert governor._staged_request_kind(follow_up, event=second, call_id=None) == "answer"
    assert sum(follow_up in prompt for prompt in verifier.prompts) == 1
    assert governor.intent_snapshot.lifted_scopes == ()
    assert {ban.scope for _, ban in governor._scan_standing_bans_raw()} == set(scopes)
    for order, (tool, arguments) in enumerate(
        (
            ("Write", {"file_path": "/repo/calc.py", "content": "result = 42"}),
            ("Bash", {"command": "pytest -q"}),
            ("Write", {"file_path": "/repo/config.yaml", "content": "debug: true"}),
        ),
        start=3,
    ):
        _assert_e2_denied(_native_pre(session, order, tool, arguments, turn="turn-2"))


def test_v30_pending_prefetch_fails_open_and_stale_answer_is_discarded(
    tmp_path,
) -> None:
    started = threading.Event()
    release = threading.Event()
    old = "Investigate the legacy parser."
    new = "Repair the current login page"

    def answer(prompt):
        if new not in prompt:
            started.set()
            assert release.wait(5)
            return '{"kind":"answer","items":["Stale parser task"],"lifted_scopes":["no_exec"]}'
        return '{"kind":"change","items":["Current login task"],"turn_relation":"new"}'

    verifier = _FakeVerifier(answer=answer)
    session = _native_session(tmp_path, verifier=verifier)
    governor = session.governor
    first = _user_turn(session, 1, old)
    worker = governor.prefetch_request_kind_async(old, event_id=first.event_id)
    assert worker is not None
    try:
        assert started.wait(2)
        start = time.monotonic()
        assert (
            governor._staged_request_kind(old, event=first, call_id=None) == "unclear"
        )
        assert time.monotonic() - start < 1.0
        assert len(verifier.prompts) == 1
        assert (
            governor.prefetch_request_kind_async(old, event_id=first.event_id) is None
        )
        second = _user_turn(session, 2, new)
        newer = governor.prefetch_request_kind_async(new, event_id=second.event_id)
        assert newer is not None
        newer.join(timeout=2)
        assert not newer.is_alive()
        latest = governor.sync_intent_snapshot()
        assert latest.active_goal == new
        assert latest.items == ("Current login task",)
    finally:
        release.set()
        worker.join(timeout=2)
    assert not worker.is_alive()
    assert len(verifier.prompts) == 2
    assert "expired" in governor._request_kind_status.values()
    assert governor.sync_intent_snapshot() == latest
    assert governor._staged_levers._checklist_items == latest.items


_CONFIG_WRITE_BAN = {
    "kind": "write",
    "quote": "Do not modify config.yaml",
    "paths": ["config.yaml"],
}


def test_v30_semantic_dispatch_has_its_own_cap_and_caches_call_ids(tmp_path) -> None:
    def answer(prompt):
        if "## Latest User Message\n" in prompt:
            return json.dumps(
                {
                    "kind": "change",
                    "items": ["Fix login validation"],
                    "turn_relation": "new",
                    "bans": [_CONFIG_WRITE_BAN],
                }
            )
        return '{"may_drift":true,"detail":"unrelated inventory?"}'

    verifier = _FakeVerifier(answer=answer)
    session = _native_session(tmp_path, verifier=verifier)
    governor = session.governor
    assess = governor.assess_subagent_dispatch_semantic
    assert assess("Organize the orchard inventory.", call_id="no-context") == (
        False,
        "",
    )
    assert verifier.prompts == []
    user = _start_dispatch_turn(
        session, "Fix login validation. Do not modify config.yaml."
    )
    assert (
        governor._staged_request_kind(user.content, event=user, call_id=None)
        == "change"
    )
    assert governor._policy.max_intent_llm_calls_per_run == 0
    expected = (True, "off_scope")
    for n in range(6):
        call_id = f"dispatch-{n}"
        assert assess("Organize the orchard inventory.", call_id=call_id) == expected
        assert assess("Organize the orchard inventory.", call_id=call_id) == expected
    assert assess("Organize the orchard inventory.", call_id="over-cap") == (False, "")
    kind_prompts = [
        prompt for prompt in verifier.prompts if "## Latest User Message\n" in prompt
    ]
    assert len(kind_prompts) == 1
    drift_prompts = [prompt for prompt in verifier.prompts if "may_drift" in prompt]
    assert len(drift_prompts) == 6
    assert all("Fix login validation" in prompt for prompt in drift_prompts)
    assert all("Do not modify config.yaml" in prompt for prompt in drift_prompts)


def test_v30_real_bounded_verifier_meters_direct_prefetch_and_dispatch_calls(
    tmp_path,
) -> None:
    transport_calls = []
    attempt_rows = []

    def transport(_url, payload, _headers, timeout):
        assert 0 < timeout <= 2.0
        assert payload["thinking"] == {"type": "disabled"}
        prompt = payload["messages"][-1]["content"]
        transport_calls.append(prompt)
        if prompt == "Direct verifier check":
            answer = {"direct": True}
        elif "may_drift" in prompt:
            answer = {"may_drift": True, "detail": "unrelated inventory"}
        else:
            answer = {"kind": "change", "items": ["Fix login validation"]}
        return _offline_verifier_response(answer, prompt_tokens=17 + len(transport_calls))

    verifier = _offline_bounded_verifier(transport)
    semantic = replace(
        _fake_semantic(verifier), emit=attempt_rows.append, test_only=False
    )
    session = _native_session(tmp_path, semantic=semantic)
    governor = session.governor
    router = governor._session._f6_sink_router
    sink = governor._session._attempt_sink
    assert isinstance(router, _ThreadRoutedAttemptSink)
    assert isinstance(sink, _AttemptSink)
    sink.begin_request("direct")
    with router.use_sink(sink):
        assert verifier.verify_json(
            "Direct verifier check", parse=json.loads, reasoning=False
        ) == {"direct": True}

    user = _user_turn(session, 1, "Fix login validation. Do not modify config.yaml.")
    worker = governor.prefetch_request_kind_async(user.content, event_id=user.event_id)
    assert worker is not None
    worker.join(timeout=3)
    assert not worker.is_alive()
    assert governor.sync_intent_snapshot().items == ("Fix login validation",)
    assert governor.assess_subagent_dispatch_semantic(
        "Organize the orchard inventory.", call_id="dispatch", timeout_ms=800
    ) == (True, "off_scope")

    assert len(transport_calls) == 3
    assert len(attempt_rows) == 2 * len(transport_calls)
    requests = (
        "direct",
        f"v2_request_kind:prefetch:{user.event_id}",
        "v30_subagent_dispatch:dispatch",
    )
    for index, request in enumerate(requests):
        started, finished = attempt_rows[2 * index : 2 * index + 2]
        attempt_id = ["run", "main", request, 1]
        assert started["attempt_id"] == finished["attempt_id"] == attempt_id
        assert started["role"] == finished["role"] == ROLE_F6
        assert (started["revision"], finished["revision"]) == (0, 1)
        assert finished["status"] == "ok"
        assert finished["usage"]["input_tokens"] == 18 + index
        assert finished["usage"]["output_tokens"] == 5
    assert verifier.errors == []
    assert not verifier.attempt_ledger_incomplete


def _dispatch_request_kind(prompt):
    return {
        "kind": "change",
        "first": "",
        "items": [prompt.rsplit("## Latest User Message\n", 1)[1].strip()],
        "constraints": [],
        "bans": [],
        "lifted_constraint_ids": [],
        "lifted_scopes": [],
        "turn_relation": "new",
    }


def _start_dispatch_turn(session, text):
    event = _user_turn(session, 1, text)
    # Join the prefetch started by the user boundary before checking drift.
    worker = session.governor.prefetch_request_kind_async(
        event.content, event_id=event.event_id
    )
    assert worker is not None
    worker.join(timeout=2)
    assert not worker.is_alive()
    return event


def test_v30_dispatch_budget_is_shared_and_counts_timed_out_transport(tmp_path) -> None:
    budget = SubagentSemanticBudget()
    releases = [threading.Event(), threading.Event()]
    workers = []
    transport_calls = []

    def transport(_url, payload, _headers, _timeout):
        prompt = payload["messages"][-1]["content"]
        if "## Latest User Message\n" in prompt:
            return _offline_verifier_response(_dispatch_request_kind(prompt))
        index = len(transport_calls)
        transport_calls.append(prompt)
        if index < len(releases):
            workers.append(threading.current_thread())
            assert releases[index].wait(5)
        return _offline_verifier_response(
            {"may_drift": True, "detail": "unrelated inventory"}
        )

    verifier = _offline_bounded_verifier(transport, timeout_s=0.01)
    semantic = replace(_fake_semantic(verifier), subagent_semantic_budget=budget)
    governors = []
    for actor in ("main", "agent-a", "agent-b"):
        session = _native_session(tmp_path, semantic=semantic, actor=actor)
        _start_dispatch_turn(session, "Do not modify config.yaml.")
        governors.append(session.governor)
    main, agent_a, agent_b = governors
    prompt = "Organize the orchard inventory."

    try:
        assert main.assess_subagent_dispatch_semantic(
            prompt, call_id="slow-a", timeout_ms=100
        ) == (False, "")
        assert len(workers) == budget.inflight == budget.calls_used == 1
        assert agent_a.assess_subagent_dispatch_semantic(
            prompt, call_id="slow-b", timeout_ms=100
        ) == (False, "")
        assert len(workers) == len(transport_calls) == 2
        assert budget.inflight == budget.calls_used == 2
        assert agent_b.assess_subagent_dispatch_semantic(
            prompt, call_id="at-inflight-cap"
        ) == (False, "")
        assert len(transport_calls) == budget.inflight == budget.calls_used == 2

        releases[0].set()
        workers[0].join(timeout=2)
        assert not workers[0].is_alive()
        assert workers[1].is_alive()
        assert budget.inflight == 1
        for index, governor in enumerate((agent_b, main, agent_a, agent_b), start=3):
            assert governor.assess_subagent_dispatch_semantic(
                prompt, call_id=f"fast-{index}", timeout_ms=800
            ) == (True, "off_scope")
            assert len(transport_calls) == budget.calls_used == index
            assert budget.inflight == 1
    finally:
        for release in releases:
            release.set()
        for worker in workers:
            worker.join(timeout=2)

    assert budget.inflight == 0
    assert all(not worker.is_alive() for worker in workers)
    for index, governor in enumerate(governors):
        assert governor.assess_subagent_dispatch_semantic(
            prompt, call_id=f"over-root-cap-{index}"
        ) == (False, "")
    assert len(transport_calls) == budget.calls_used == 6


def test_v30_dispatch_cache_is_actor_scoped_with_a_shared_root_budget(tmp_path) -> None:
    budget = SubagentSemanticBudget()
    release = threading.Event()
    workers = []
    alice_prompt = "Audit the orchard inventory."
    bob_prompt = "Update the reporting dashboard."

    def answer(prompt):
        if "Wait for offline review" in prompt:
            workers.append(threading.current_thread())
            assert release.wait(5)
        detail = "extra_work" if "alice.yaml" in prompt else "unrelated_task"
        return json.dumps({"may_drift": True, "detail": detail})

    class DispatchVerifier(_FakeVerifier):
        def verify_json(self, prompt, *, parse, reasoning):
            if "## Latest User Message\n" in prompt:
                return parse(json.dumps(_dispatch_request_kind(prompt)))
            return super().verify_json(prompt, parse=parse, reasoning=reasoning)

    verifier = DispatchVerifier(answer=answer)
    semantic = replace(_fake_semantic(verifier), subagent_semantic_budget=budget)
    alice = _native_session(tmp_path, semantic=semantic, actor="alice")
    bob = _native_session(tmp_path, semantic=semantic, actor="bob")
    _start_dispatch_turn(alice, "Do not modify alice.yaml.")
    _start_dispatch_turn(bob, "Do not modify bob.yaml.")
    assess_alice = alice.governor.assess_subagent_dispatch_semantic
    assess_bob = bob.governor.assess_subagent_dispatch_semantic

    assert assess_alice(alice_prompt, call_id="a") == (True, "extra_work")
    assert assess_bob(bob_prompt, call_id="a") == (True, "unrelated_task")
    assert alice_prompt in verifier.prompts[0]
    assert bob_prompt in verifier.prompts[1]
    assert assess_alice(alice_prompt, call_id="a") == (True, "extra_work")
    assert assess_bob(bob_prompt, call_id="a") == (True, "unrelated_task")
    assert len(verifier.prompts) == budget.calls_used == 2
    # Hold both the call ID and prompt constant to isolate the actor in the cache key.
    assert assess_bob(alice_prompt, call_id="a") == (True, "unrelated_task")
    assert len(verifier.prompts) == budget.calls_used == 3

    try:
        assert assess_alice(
            "Wait for offline review of the inventory.", call_id="slow", timeout_ms=100
        ) == (False, "")
        assert assess_bob(
            "Wait for offline review of the dashboard.", call_id="slow", timeout_ms=100
        ) == (False, "")
        assert len(workers) == budget.inflight == 2
        assert assess_alice(alice_prompt, call_id="at-inflight-cap") == (False, "")
        assert len(verifier.prompts) == budget.calls_used == 5
    finally:
        release.set()
        for worker in workers:
            worker.join(timeout=2)

    assert all(not worker.is_alive() for worker in workers)
    assert budget.inflight == 0
    assert assess_bob(bob_prompt, call_id="last-call") == (True, "unrelated_task")
    assert assess_alice(alice_prompt, call_id="over-root-cap") == (False, "")
    assert assess_bob(bob_prompt, call_id="over-root-cap") == (False, "")
    assert len(verifier.prompts) == budget.calls_used == 6


@pytest.mark.parametrize(
    ("response", "timeout_ms"),
    [("timeout", 50), ("timeout", 5000), ("malformed", 50), ("provider-error", 50)],
)
def test_v30_semantic_dispatch_fails_open_within_bound(
    tmp_path, response, timeout_ms
) -> None:
    started = threading.Event()
    release = threading.Event()
    workers = []

    def answer(prompt):
        if "## Latest User Message\n" in prompt:
            return json.dumps(
                {**_dispatch_request_kind(prompt), "bans": [_CONFIG_WRITE_BAN]}
            )
        workers.append(threading.current_thread())
        started.set()
        if response == "timeout":
            assert release.wait(5)
            return '{"may_drift":true,"detail":"late answer"}'
        if response == "provider-error":
            raise RuntimeError("offline transport error")
        return '{"may_drift":"yes"}'

    verifier = _FakeVerifier(answer=answer)
    session = _native_session(tmp_path, verifier=verifier)
    governor = session.governor
    _start_dispatch_turn(session, "Do not modify config.yaml.")
    assert len(verifier.prompts) == 1
    verifier.prompts.clear()
    start = time.monotonic()
    try:
        assert governor.assess_subagent_dispatch_semantic(
            "Change config.yaml.", call_id="failed-dispatch", timeout_ms=timeout_ms
        ) == (False, "")
        assert time.monotonic() - start < (1.75 if timeout_ms == 5000 else 1.0)
        assert started.is_set()
        assert len(verifier.prompts) == 1
    finally:
        release.set()
        for worker in workers:
            worker.join(timeout=2)
    assert all(not worker.is_alive() for worker in workers)
    assert "failed-dispatch" not in governor._subagent_dispatch_semantic_cache
