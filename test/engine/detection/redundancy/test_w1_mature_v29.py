"""W1-MATURE-V29: checklist-guided levers, reactive page checks and direction guard."""

from __future__ import annotations

import hashlib
import json

import pytest

from src.engine.detection.redundancy import (
    reminder_balance,
    staged_levers,
    verified_finish,
)
from src.engine.detection.redundancy.online_policy import (
    InterventionAction,
    OnlinePolicyConfig,
    verified_template_set_digest,
)
from src.engine.detection.redundancy.online_runtime import (
    build_stage25_policy,
    policy_digest,
)
from src.engine.detection.redundancy.reminder_balance import (
    CHECK_STREAK_MISSING_ITEMS_V29,
    CHECK_STREAK_NO_EDIT_V29,
    EXPLORE_CHECKLIST_V29,
    EXPLORE_FOLLOWUP_CHECKLIST_V29,
    EXPLORE_FOLLOWUP_NO_CHECKLIST_V29,
    EXPLORE_INSTALL_FOLLOWUP_V29,
    EXPLORE_INSTALL_V29,
    EXPLORE_NO_CHECKLIST_V29,
    EXPLORE_NO_WRITE_CHECKLIST_V29,
    EXPLORE_NO_WRITE_FOLLOWUP_V28,
    EXPLORE_NO_WRITE_V28,
    resolve_quality_gated_reminder,
)
from src.engine.detection.redundancy.staged_levers import (
    CallFacts,
    LeverReminder,
    StagedLeverEngine,
    checklist_guided_texts,
    parse_request_kind,
    request_kind_prompt,
)
from src.engine.detection.redundancy.workspace_readiness import WorkspaceReadiness
from test_w1_mature_v2 import (
    _FinishClientStub,
    _delivered,
    _read_batches,
    _v2_governor,
    _v2_rows,
    _v23_codes,
)

V29 = "W1-MATURE-V29"
V28 = "W1-MATURE-V28"
CHECKLIST = ("add email claim", "fix consent route")
CHECKLIST_TEXT = "add email claim; fix consent route"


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


def _v29_engine(*levers: str, prompt: str = "Update the dashboard.") -> StagedLeverEngine:
    engine = StagedLeverEngine(
        list(levers),
        max_visible=8,
        verified=True,
        focused=True,
        quality_gate=True,
        checklist_guided=True,
    )
    engine.set_request(prompt)
    return engine


def _batch(
    engine: StagedLeverEngine,
    *calls: tuple,
    kind: str = "change",
    whole_step: bool = True,
    finish_check=None,
    ask_kind=None,
):
    key = f"b{len(engine._batch_order)}"
    for call in calls:
        tool, what = call[0], call[1]
        success = call[2] if len(call) > 2 else True
        if len(call) > 3:
            result = call[3]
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
        elif tool in ("read", "read_image"):
            args = {"file_path": what}
            written = ()
        elif tool == "job_output":
            args = {"job_id": what}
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
                read_only=tool in ("read", "read_image"),
                target=what if tool == "read" else None,
                written=written,
            ),
        )
    ask = ask_kind if ask_kind is not None else (lambda request: kind)
    return engine.next_reminder(
        ask, whole_step=whole_step, finish_check=finish_check
    )


def _reads(
    engine: StagedLeverEngine,
    count: int,
    *,
    kind: str = "change",
    start: int = 0,
    ask_kind=None,
):
    return [
        _batch(
            engine,
            ("read", f"src/f{start + n}a.ts"),
            ("read", f"src/f{start + n}b.ts"),
            kind=kind,
            ask_kind=ask_kind,
        )
        for n in range(count)
    ]


def _readiness(
    status: str = "unknown",
    *,
    installable_deps: bool = False,
    install_cmd: str = "",
) -> WorkspaceReadiness:
    return WorkspaceReadiness(
        status=status,
        installable_deps=installable_deps,
        install_cmd=install_cmd,
    )


def _gate(lever: str, **overrides):
    kwargs = {
        "kind": "change",
        "default_message": "default note",
        "writes_banned": False,
        "runs_banned": False,
        "recent_failure": False,
        "has_verified_pass": False,
        "background_active": False,
        "readiness": _readiness(),
        "fields": {
            "steps": 10,
            "since": 6,
            "streak": 4,
            "goal": "Update the dashboard.",
            "first": "",
        },
        "checklist_guided": True,
    }
    kwargs.update(overrides)
    return resolve_quality_gated_reminder(lever, **kwargs)


# -- 1. the preset ----------------------------------------------------------


def test_v29_builds_under_canonical_and_alias() -> None:
    canonical = build_stage25_policy(V29)
    alias = build_stage25_policy("w1_mature_v29")
    assert canonical.stage25_variant == V29
    assert alias.stage25_variant == V29
    assert alias.canonical_policy_payload() == canonical.canonical_policy_payload()
    assert policy_digest(alias) == policy_digest(canonical)


def test_v29_settings_and_digests() -> None:
    policy = build_stage25_policy(V29)
    v28 = build_stage25_policy(V28)

    assert policy.verified_feedback is True
    assert policy.focused_feedback is True
    assert policy.staged_drop_low_leverage is True
    assert policy.balance_quality_gate is True
    assert policy.checklist_guided is True
    assert policy.balance_soft_reminder_session_cap == 0
    assert policy.subtype_actions["F.1"] is InterventionAction.OBSERVE_ONLY
    assert policy.staged_levers == (
        "explore,page_check,check_streak,finish,request_kind,write_check,"
        "unasked_edit"
    )
    assert "edit_stall" not in policy.staged_levers

    assert policy.governance_template_version == "gov-tpl-v29"
    payload = policy.canonical_policy_payload()
    assert payload["governance_template_version"] == "gov-tpl-v29"
    assert payload["v3_controls"]["checklist_guided"] is True
    assert payload["v3_controls"]["balance_quality_gate"] is True

    expected = _expected_v29_template_digest()
    assert policy.governance_template_digest == expected
    assert policy.governance_template_digest != v28.governance_template_digest
    assert policy_digest(policy) != policy_digest(v28)


def test_v29_exported_text_sets_match_the_digest_inputs() -> None:
    v29_texts = reminder_balance.v29_quality_gate_texts()
    assert len(v29_texts) == 14
    assert list(v29_texts) == sorted(v29_texts)
    assert v29_texts["EXPLORE_INSTALL_V29"] == EXPLORE_INSTALL_V29
    assert v29_texts["CHECK_STREAK_NO_EDIT_V29"] == CHECK_STREAK_NO_EDIT_V29

    guided = checklist_guided_texts()
    assert list(guided) == sorted(guided)
    assert set(guided) == {
        "PAGE_CHECK_BACKGROUND_V29",
        "PAGE_CHECK_PATH_V29",
        "PAGE_CHECK_TIMEOUT_V29",
        "REQUEST_KIND_PROMPT_V29",
    }


def test_checklist_guided_requires_balance_quality_gate() -> None:
    with pytest.raises(
        ValueError, match="^checklist_guided_needs_balance_quality_gate$"
    ):
        OnlinePolicyConfig(
            checklist_guided=True,
            balance_quality_gate=False,
        )
    OnlinePolicyConfig(
        verified_feedback=True,
        focused_feedback=True,
        balance_quality_gate=True,
        checklist_guided=True,
    )


def test_v28_canonical_payload_has_no_checklist_guided_key() -> None:
    payload = build_stage25_policy(V28).canonical_policy_payload()
    assert "checklist_guided" not in payload
    assert "checklist_guided" not in payload.get("v3_controls", {})
    assert "checklist_guided" not in json.dumps(payload)


# -- 2. checklist extraction and continuity ---------------------------------


def test_v29_request_kind_prompt_asks_for_items_only_when_guided() -> None:
    request = "Add an export button."
    guided = request_kind_prompt(request, focused=True, checklist_guided=True)
    assert guided == staged_levers._REQUEST_KIND_PROMPT_V29 + request
    assert '"items"' in guided

    assert request_kind_prompt(request, focused=True) == (
        staged_levers._REQUEST_KIND_PROMPT_V27 + request
    )
    assert request_kind_prompt(request, focused=False) == (
        staged_levers._REQUEST_KIND_PROMPT + request
    )
    assert request_kind_prompt(
        request, focused=True, checklist_guided=False
    ) == request_kind_prompt(request, focused=True)


def test_parse_request_kind_cleans_dedupes_and_caps_items() -> None:
    items = [f"item {n}" for n in range(10)]
    answer = parse_request_kind(
        json.dumps({"kind": "change", "first": "a plan", "items": items})
    )
    assert answer["kind"] == "change"
    assert answer["first"] == "a plan"
    assert answer["items"] == items[:8]

    answer = parse_request_kind(
        json.dumps(
            {
                "kind": "answer",
                "items": [
                    "  add   email claim? ",
                    "Add Email Claim",
                    "fix   consent route  ?",
                    "",
                    None,
                    "x" * 100,
                ],
            }
        )
    )
    assert answer["items"] == ["add email claim", "fix consent route", "x" * 80]


@pytest.mark.parametrize(
    "payload",
    [
        {"kind": "change"},
        {"kind": "change", "items": None},
        {"kind": "change", "items": "add email claim"},
        {"kind": "change", "items": {"claim": "email"}},
    ],
)
def test_parse_request_kind_missing_or_non_list_items_is_empty(payload) -> None:
    answer = parse_request_kind(json.dumps(payload))
    assert answer["kind"] == "change"
    assert answer["items"] == []


def test_v29_explore_waits_for_step_ten_and_embeds_checklist() -> None:
    engine = _v29_engine("explore")
    engine.set_checklist_items(CHECKLIST)

    notes = _reads(engine, 9)
    assert notes == [None] * 9
    note = _batch(
        engine,
        ("read", "src/step10a.ts"),
        ("read", "src/step10b.ts"),
    )
    assert note is not None and note.lever == "explore"
    assert note.reason_code == "v23_explore"
    assert note.message == EXPLORE_CHECKLIST_V29.format(
        steps=10, goal=engine._goal, checklist=CHECKLIST_TEXT
    )
    assert "Requested items: add email claim; fix consent route." in note.message
    assert "in the next step" not in note.message
    assert note.balance_reason == "v29_checklist_explore"


def test_v29_explore_answer_embeds_checklist_and_forbids_editing() -> None:
    engine = _v29_engine("explore", "request_kind")
    engine.set_checklist_items(CHECKLIST)

    notes = _reads(engine, 9, kind="answer")
    assert notes == [None] * 9
    note = _batch(
        engine,
        ("read", "src/answer10a.ts"),
        ("read", "src/answer10b.ts"),
        kind="answer",
    )
    assert note is not None and note.lever == "explore"
    assert note.reason_code == "v23_explore_answer"
    assert note.message == EXPLORE_NO_WRITE_CHECKLIST_V29.format(
        steps=10, checklist=CHECKLIST_TEXT
    )
    assert "without editing files" in note.message
    assert "in the next step" not in note.message


def _ask_unclear_on_error(_request: str) -> str:
    try:
        raise RuntimeError("semantic provider failed")
    except RuntimeError:
        return "unclear"


@pytest.mark.parametrize(
    "ask",
    [
        pytest.param(lambda _request: "unclear", id="unclear"),
        pytest.param(_ask_unclear_on_error, id="error-fallback"),
    ],
)
def test_v29_explore_is_silent_on_unclear(ask) -> None:
    engine = _v29_engine("explore", "request_kind")
    assert _reads(engine, 10, ask_kind=ask) == [None] * 10
    assert engine._kind == "unclear"


def test_v29_explore_followup_backoff_read_only_and_at_most_once() -> None:
    engine = _v29_engine("explore")
    engine.set_checklist_items(CHECKLIST)
    first = _reads(engine, 10)[-1]
    assert first is not None and first.lever == "explore"
    engine.mark_emitted(first, "e1")
    engine.mark_visible("e1")

    # Steps 11-12: still inside the six-step gap.
    assert _reads(engine, 2, start=10) == [None, None]
    # Steps 13-14: commands make the recent four batches not mostly read-only.
    for _ in range(2):
        assert _batch(engine, ("pwsh", "pytest -q", True, "3 passed")) is None
    assert _batch(
        engine, ("read", "src/r15a.ts"), ("read", "src/r15b.ts")
    ) is None
    # Step 16 is six steps after visibility, but only 2 of the last 4
    # batches were read-only.
    assert _batch(
        engine, ("read", "src/r16a.ts"), ("read", "src/r16b.ts")
    ) is None
    followup = _batch(
        engine, ("read", "src/r17a.ts"), ("read", "src/r17b.ts")
    )
    assert followup is not None and followup.lever == "explore_followup"
    assert followup.reason_code == "v23_explore_followup"
    assert followup.message == EXPLORE_FOLLOWUP_CHECKLIST_V29.format(
        since=7, checklist=CHECKLIST_TEXT
    )
    assert "in the next step" not in followup.message

    engine.mark_emitted(followup, "f1")
    engine.mark_visible("f1")
    assert _reads(engine, 8, start=20) == [None] * 8


def test_v29_explore_followup_is_silent_on_unclear() -> None:
    engine = _v29_engine("explore", "request_kind")
    first = _reads(engine, 10, kind="change")[-1]
    assert first is not None and first.lever == "explore"
    engine.mark_emitted(first, "e1")
    engine.mark_visible("e1")
    engine._kind = None
    later = _reads(engine, 8, start=10, kind="unclear")
    assert later == [None] * 8
    assert engine._kind == "unclear"


def test_v29_empty_checklist_keeps_calm_non_rushed_wording() -> None:
    change = _v29_engine("explore")
    note = _reads(change, 10)[-1]
    assert note is not None and note.lever == "explore"
    assert note.message == EXPLORE_NO_CHECKLIST_V29.format(
        steps=10, goal=change._goal
    )
    assert "in the next step" not in note.message
    change.mark_emitted(note, "e1")
    change.mark_visible("e1")
    followup = _reads(change, 6, start=10)[-1]
    assert followup is not None and followup.lever == "explore_followup"
    assert followup.message == EXPLORE_FOLLOWUP_NO_CHECKLIST_V29.format(
        since=6, goal=change._goal
    )
    assert "in the next step" not in followup.message

    answer = _v29_engine("explore", "request_kind")
    note = _reads(answer, 10, kind="answer")[-1]
    assert note is not None and note.reason_code == "v23_explore_answer"
    assert note.message == EXPLORE_NO_WRITE_V28.format(steps=10)
    assert "without editing files" in note.message
    assert "in the next step" not in note.message
    answer.mark_emitted(note, "a1")
    answer.mark_visible("a1")
    followup = _reads(answer, 6, start=10, kind="answer")[-1]
    assert followup is not None and followup.lever == "explore_followup"
    assert followup.message == EXPLORE_NO_WRITE_FOLLOWUP_V28.format(since=6)
    assert "in the next step" not in followup.message


def test_v29_set_checklist_items_filters_forbidden_actions() -> None:
    runs_banned = _v29_engine("explore")
    runs_banned.set_bans(writes=False, runs=True)
    runs_banned.set_checklist_items(
        ["run pytest", "edit config", "name the affected file"]
    )
    assert runs_banned._checklist_items == (
        "edit config",
        "name the affected file",
    )

    writes_banned = _v29_engine("explore")
    writes_banned.set_bans(writes=True, runs=False)
    writes_banned.set_checklist_items(
        ["edit config", "run pytest", "show the error message"]
    )
    assert writes_banned._checklist_items == (
        "run pytest",
        "show the error message",
    )

    both = _v29_engine("explore")
    both.set_bans(writes=True, runs=True)
    both.set_checklist_items(
        ["run pytest", "edit config", "show the error message"]
    )
    assert both._checklist_items == ("show the error message",)


def test_v29_finish_prompt_includes_request_checklist() -> None:
    engine = _v29_engine("finish")
    assert isinstance(engine.finish, verified_finish.VerifiedFinishTracker)
    empty_prompt = engine.finish.prompt()
    assert empty_prompt.startswith(verified_finish._PROMPT)
    assert "## Request checklist" not in empty_prompt

    engine.set_checklist_items(CHECKLIST)
    prompt = engine.finish.prompt()
    assert prompt.startswith(verified_finish._PROMPT_WITH_CHECKLIST)
    assert "## Request checklist (evaluate these exact items)" in prompt
    assert "- add email claim" in prompt
    assert "- fix consent route" in prompt


def _streak_engine_with_checklist() -> StagedLeverEngine:
    engine = _v29_engine("check_streak", "finish")
    engine.set_checklist_items(CHECKLIST)
    assert _batch(engine, ("write", "src/app.py")) is None
    for _ in range(3):
        assert _batch(engine, ("pwsh", "pytest -q", True, "3 passed")) is None
    return engine


def test_v29_finish_check_runs_before_check_streak() -> None:
    engine = _streak_engine_with_checklist()
    called: list[bool] = []

    def finish_check():
        called.append(True)
        engine.finish.record_answer(True)
        return engine.finish_reminder(
            [
                ("add email claim", "met", "src/app.py"),
                ("fix consent route", "met", "src/app.py"),
            ],
            [0, 0],
        )

    note = _batch(
        engine,
        ("pwsh", "pytest -q", True, "3 passed"),
        finish_check=finish_check,
    )
    assert called == [True]
    assert note is not None and note.lever == "finish"
    assert note.reason_code == "v23_finish"
    assert "4 command-only steps" not in note.message
    assert engine.finish.last_missing_items == ()


def test_v29_finish_check_missing_falls_through_to_check_streak() -> None:
    engine = _streak_engine_with_checklist()

    def finish_check():
        engine.record_finish_missing(list(CHECKLIST))
        engine.finish.record_answer(False)
        return None

    note = _batch(
        engine,
        ("pwsh", "pytest -q", True, "3 passed"),
        finish_check=finish_check,
    )
    assert note is not None and note.lever == "check_streak"
    assert note.reason_code == "v23_check_streak"
    assert note.message == CHECK_STREAK_MISSING_ITEMS_V29.format(
        streak=4, missing=CHECKLIST_TEXT
    )
    assert "add email claim" in note.message
    assert "fix consent route" in note.message
    assert note.encourages_delivery is False
    assert note.balance_reason == "missing_checklist_items"
    assert engine.finish.last_missing_items == CHECKLIST

    # A later passing finish check clears the missing verdict.
    engine.finish.record_answer(True)
    assert engine.finish.last_missing_items == ()

    # A subsequent product edit clears it, too.
    engine.record_finish_missing(["fix consent route"])
    assert engine.finish.last_missing_items == ("fix consent route",)
    assert _batch(engine, ("write", "src/other.py")) is None
    assert engine.finish.last_missing_items == ()


def test_v29_begin_request_clears_request_state() -> None:
    engine = _v29_engine(
        "explore",
        "check_streak",
        "finish",
        "page_check",
        "unasked_edit",
        "request_kind",
    )
    engine.set_checklist_items(CHECKLIST)
    engine.record_finish_missing(["add email claim"])
    nudge = LeverReminder(
        lever="explore",
        reason_code="v23_explore",
        subtype="E.1",
        message="Start implementing.",
        target_key="v23:explore",
        urges_edit=True,
    )
    engine.mark_emitted(nudge, "e1")
    engine.mark_visible("e1")
    assert engine._write_nudge_visible is True
    assert engine.observe_reasoning(
        "The user did not ask for any code changes."
    ) is True
    assert engine._asked_only is True

    _batch(
        engine,
        ("read_image", "/tmp/shot.png", False, "Blocked: access outside workspace"),
    )
    assert engine._page_check.done is True
    assert engine._page_check_hit == "capture_path"
    assert engine._page_check_due_n == 1

    engine.begin_request("Now add the export button.")
    assert engine._checklist_items == ()
    assert engine.finish.checklist_items == ()
    assert engine.finish.last_missing_items == ()
    assert engine._write_nudge_visible is False
    assert engine._asked_only is False
    assert engine._page_check.done is False
    assert engine._page_check_hit is None
    assert engine._page_check_due_n == 0
    assert engine._page_check_expired is False


# -- 3. codex-verified regressions: direction guard (M6) --------------------


@pytest.mark.parametrize(
    ("prompt", "bans"),
    [
        pytest.param(
            "Update the dashboard.",
            {"writes": True, "runs": False},
            id="writes-banned",
        ),
        pytest.param(
            "Update the dashboard after I approve the plan.",
            {"writes": False, "runs": False},
            id="waits-approval",
        ),
    ],
)
def test_v29_check_streak_direction_guard_never_says_fix_what_it_shows(
    prompt: str, bans: dict[str, bool]
) -> None:
    engine = _v29_engine("check_streak", prompt=prompt)
    engine.set_bans(**bans)
    assert _batch(engine, ("write", "src/app.py")) is None
    notes = [
        _batch(engine, ("pwsh", "pytest -q", True, "3 passed"))
        for _ in range(4)
    ]
    assert notes[:-1] == [None, None, None]
    note = notes[-1]
    assert note is not None and note.lever == "check_streak"
    assert note.message == CHECK_STREAK_NO_EDIT_V29.format(streak=4)
    assert "fix what it shows" not in note.message
    assert "without editing files" in note.message
    assert note.encourages_delivery is False
    assert note.balance_action == "rewrite"
    assert note.balance_reason == "no_edit_allowed_check_streak"


@pytest.mark.parametrize(
    "flag", ["writes_banned", "runs_banned", "waits_approval"]
)
def test_v29_page_check_direction_guard_in_quality_gate(flag: str) -> None:
    message, decision = _gate(
        "page_check",
        default_message=staged_levers._PAGE_CHECK_PATH_V29,
        **{flag: True},
    )
    assert message is None
    assert decision.action == "suppress"
    assert decision.reason == "direction_guard_page_check"


@pytest.mark.parametrize(
    ("flag", "prompt"),
    [
        ("writes_banned", "Update the dashboard."),
        ("runs_banned", "Update the dashboard."),
        (
            "waits_approval",
            "Update the dashboard after I approve the plan.",
        ),
    ],
)
def test_v29_engine_page_check_suppressed_by_direction_guard(
    flag: str, prompt: str
) -> None:
    engine = _v29_engine("page_check", prompt=prompt)
    if flag == "writes_banned":
        engine.set_bans(writes=True, runs=False)
    elif flag == "runs_banned":
        engine.set_bans(writes=False, runs=True)
    note = _batch(
        engine,
        (
            "pwsh",
            "chrome --headless --screenshot=a.png file:///a.html",
            True,
            "TimeoutError: timed out",
        ),
    )
    assert note is None
    assert engine._page_check_hit == "capture_timeout"
    if flag in ("writes_banned", "runs_banned"):
        # The engine skips page_check before the gate; the gate itself also
        # suppresses it under the same constraint.
        assert engine._page_check_reminder() is None
    decisions = engine.drain_balance_decisions()
    assert any(
        decision.lever == "page_check"
        and decision.action == "suppress"
        and decision.reason == "direction_guard_page_check"
        for decision in decisions
    )


def test_v29_install_rewrites_never_say_in_the_next_step() -> None:
    readiness = _readiness(
        "missing", installable_deps=True, install_cmd="npm install"
    )
    explore, explore_decision = _gate("explore", readiness=readiness)
    assert explore == EXPLORE_INSTALL_V29.format(
        steps=10, install_cmd="npm install"
    )
    assert "in the next step" not in explore.lower()
    assert explore_decision.action == "rewrite"
    assert explore_decision.reason == "missing_installable_node_deps"
    assert explore_decision.suggests_install is True

    followup, followup_decision = _gate(
        "explore_followup", readiness=readiness
    )
    assert followup == EXPLORE_INSTALL_FOLLOWUP_V29.format(
        since=6, install_cmd="npm install"
    )
    assert "in the next step" not in followup.lower()
    assert followup_decision.action == "rewrite"
    assert followup_decision.reason == "missing_installable_node_deps"
    assert followup_decision.suggests_install is True


def test_v29_urges_edit_action_closes_first_working_version_gap() -> None:
    phrase = "Start a first working version next."
    assert reminder_balance._urges_first_edit(phrase) is False
    assert reminder_balance._urges_edit_action(phrase) is True
    assert reminder_balance._urges_edit_action(
        "Answer each item from what is already open without editing files."
    ) is False


# -- 4. codex-verified regressions: reactive page check (M7) ----------------


def test_v29_install_does_not_burn_reactive_page_check() -> None:
    engine = _v29_engine("page_check")
    install = _batch(
        engine,
        (
            "pwsh",
            "pip install openai playwright pypdf",
            True,
            "Successfully installed openai playwright pypdf",
        ),
    )
    assert install is None
    assert engine._page_check.done is False
    assert engine._page_check_hit is None

    timeout = _batch(
        engine,
        (
            "pwsh",
            "chrome --headless --screenshot=a.png file:///a.html",
            True,
            "TimeoutError: page.goto timed out",
        ),
    )
    assert timeout is not None and timeout.lever == "page_check"
    assert timeout.reason_code == "v23_page_check_timeout"
    assert timeout.message == staged_levers._PAGE_CHECK_TIMEOUT_V29
    assert "every page and width" not in timeout.message
    assert engine._page_check.done is True


def test_v29_missing_template_icon_does_not_trigger_capture_path() -> None:
    engine = _v29_engine("page_check")
    note = _batch(
        engine,
        (
            "read_image",
            "src/templates/icon.png",
            False,
            "Error: cannot read src/templates/icon.png: not found",
        ),
    )
    assert note is None
    assert engine._page_check.done is False
    assert engine._page_check_hit is None


def test_v29_blocked_temp_image_triggers_calm_capture_path() -> None:
    engine = _v29_engine("page_check")
    note = _batch(
        engine,
        ("read_image", "/tmp/shot.png", False, "Blocked: access outside workspace"),
    )
    assert note is not None and note.lever == "page_check"
    assert note.reason_code == "v23_page_check_path"
    assert note.message == staged_levers._PAGE_CHECK_PATH_V29
    assert "save it inside the workspace" in note.message
    assert "every page and width" not in note.message


def test_v29_lookup_headless_command_with_timeout_is_ignored() -> None:
    engine = _v29_engine("page_check")
    note = _batch(
        engine,
        (
            "pwsh",
            "rg --headless --screenshot=shot.png src",
            False,
            "TimeoutError: timed out",
        ),
    )
    assert note is None
    assert engine._page_check.done is False
    assert engine._page_check_hit is None


def test_v29_plain_websocket_timeout_is_not_a_capture() -> None:
    engine = _v29_engine("page_check")
    note = _batch(
        engine,
        (
            "pwsh",
            "node -e \"new WebSocket('ws://localhost:9222')\"",
            False,
            "TIMEOUT",
        ),
    )
    assert note is None
    assert engine._page_check.done is False
    assert engine._page_check_hit is None


def test_v29_background_capture_message_is_calm_and_fires_once() -> None:
    engine = _v29_engine("page_check")
    result = "still running after 20000 ms; moved to background job pwsh-abc"
    note = _batch(
        engine,
        (
            "pwsh",
            "chrome --headless --screenshot=a.png file:///a.html",
            True,
            result,
        ),
    )
    assert note is not None and note.lever == "page_check"
    assert note.reason_code == "v23_page_check_background"
    assert note.message == staged_levers._PAGE_CHECK_BACKGROUND_V29.format(
        seconds=20
    )
    assert "Wait for it to finish" in note.message
    assert "every page and width" not in note.message
    engine.mark_emitted(note, "p1")
    engine.mark_visible("p1")
    assert _batch(
        engine,
        (
            "pwsh",
            "chrome --headless --screenshot=b.png file:///b.html",
            True,
            result,
        ),
    ) is None


def test_v29_begin_request_resets_page_check_tracker() -> None:
    engine = _v29_engine("page_check")
    first = _batch(
        engine,
        (
            "pwsh",
            "chrome --headless --screenshot=a.png file:///a.html",
            False,
            "TimeoutError: timed out",
        ),
    )
    assert first is not None and first.reason_code == "v23_page_check_timeout"
    engine.mark_emitted(first, "p1")
    engine.mark_visible("p1")
    assert engine._page_check.done is True

    engine.begin_request("Second request.")
    assert engine._page_check.done is False
    assert engine._page_check_hit is None
    assert engine._page_check_expired is False

    second = _batch(
        engine,
        ("read_image", "/tmp/shot.png", False, "Blocked: access outside workspace"),
    )
    assert second is not None and second.lever == "page_check"
    assert second.reason_code == "v23_page_check_path"


# -- 5. codex-verified regressions: check_streak backoff (M8) ----------------


def test_v29_check_streak_request_level_exponential_backoff() -> None:
    engine = _v29_engine("check_streak")
    step_no = 0
    fired: list[int] = []

    def step(*calls):
        nonlocal step_no
        step_no += 1
        note = _batch(engine, *calls)
        if note is not None:
            assert note.lever == "check_streak"
            fired.append(step_no)
            delivery = f"d{len(engine._emitted)}"
            engine.mark_emitted(note, delivery)
            engine.mark_visible(delivery)
        return note

    assert step(("write", "src/a.py")) is None
    for _ in range(3):
        assert step(("pwsh", "npm run check")) is None
    assert step(("pwsh", "npm run check")) is not None  # step 5
    for _ in range(3):
        assert step(("pwsh", "npm run check")) is None
    assert step(("pwsh", "npm run check")) is not None  # step 9: 4 steps later

    # A new product edit does not reset the request-level backoff: the
    # third note must wait 8 steps after the second, not 4.
    assert step(("write", "src/b.py")) is None  # step 10
    for _ in range(6):
        assert step(("pwsh", "npm run check")) is None
    assert step(("pwsh", "npm run check")) is not None  # step 17: 8 steps later

    # The fourth note must wait 16 steps after the third, not 4.
    assert step(("write", "src/c.py")) is None  # step 18
    for _ in range(14):
        assert step(("pwsh", "npm run check")) is None
    assert step(("pwsh", "npm run check")) is not None  # step 33: 16 steps later

    assert fired == [5, 9, 17, 33]
    assert fired[1] - fired[0] >= 4
    assert fired[2] - fired[1] >= 8
    assert fired[3] - fired[2] >= 16


# -- 6. codex-verified regressions: reasoning and BALANCE post-3 (M9) --------


def test_v29_reasoning_no_change_ignored_until_write_nudge_visible() -> None:
    engine = _v29_engine("explore", "request_kind")
    reason = "The user did not ask for any code changes."

    # Before any note.
    assert engine.observe_reasoning(reason) is False
    assert engine._asked_only is False

    first = _reads(engine, 10)[-1]
    assert first is not None and first.lever == "explore"
    assert first.urges_edit is True
    engine.mark_emitted(first, "e1")
    # Emitted but not visible yet: still ignored.
    assert engine.observe_reasoning(reason) is False

    # Withdrawn before becoming visible: no live explore record remains.
    engine.drop("e1")
    assert engine._live_record("explore") is None
    assert engine.observe_reasoning(reason) is False
    assert engine._asked_only is False


def test_v29_visible_write_nudge_then_reasoning_suppresses_edits() -> None:
    engine = _v29_engine(
        "explore", "check_streak", "write_check", "request_kind"
    )
    first = _reads(engine, 10)[-1]
    assert first is not None and first.lever == "explore"
    assert first.urges_edit is True
    engine.mark_emitted(first, "e1")
    engine.mark_visible("e1")
    assert engine._write_nudge_visible is True
    assert engine.observe_reasoning(
        "The user did not ask for any code changes."
    ) is True
    assert engine._asked_only is True

    # explore_followup is suppressed for the rest of the request.
    assert _reads(engine, 7, start=10) == [None] * 7

    # write_check is suppressed even on two split writes.
    assert _batch(engine, ("write", "src/a.py")) is None
    assert _batch(engine, ("write", "src/b.py")) is None

    # check_streak is rewritten to the no-edit report-only wording.
    commands = [
        _batch(engine, ("pwsh", "pytest -q", True, "3 passed"))
        for _ in range(4)
    ]
    assert commands[:-1] == [None, None, None]
    note = commands[-1]
    assert note is not None and note.lever == "check_streak"
    assert note.message == CHECK_STREAK_NO_EDIT_V29.format(streak=4)
    assert "without editing files" in note.message
    assert "fix what it shows" not in note.message
    assert note.encourages_delivery is False
    assert note.balance_reason == "no_edit_allowed_check_streak"


def test_v29_visible_unasked_edit_sets_asked_only_for_the_request() -> None:
    engine = _v29_engine(
        "unasked_edit",
        "request_kind",
        prompt="What does the sorter do?",
    )
    note = _batch(engine, ("write", "src/sorter.py"), kind="answer")
    assert note is not None and note.lever == "unasked_edit"
    assert engine._asked_only is False
    engine.mark_emitted(note, "u1")
    assert engine._asked_only is False
    engine.mark_visible("u1")
    assert engine._asked_only is True

    assert _batch(engine, ("read", "src/sorter.py"), kind="answer") is None
    assert engine._asked_only is True

    engine.begin_request("Now update the sorter.")
    assert engine._asked_only is False
    assert engine._write_nudge_visible is False


# -- 7. governor route: request_kind items flow to explore and finish --------


def test_v29_request_kind_items_flow_through_governor(monkeypatch) -> None:
    items = list(CHECKLIST)
    client = _FinishClientStub(
        json.dumps({"kind": "change", "items": items})
    )
    governor, session = _v2_governor(
        monkeypatch, build_stage25_policy(V29), client
    )
    results, _ = _read_batches(governor, 0, range(1, 11))

    assert _v23_codes(results) == ["v23_explore"]
    assert client.prompts
    assert client.prompts[0].startswith(staged_levers._REQUEST_KIND_PROMPT_V29)
    assert '"items"' in client.prompts[0]
    rows = _v2_rows(session, "v2_request_kind")
    assert rows and rows[0]["checklist_items"] == items

    engine = governor._staged_levers
    assert engine._checklist_items == tuple(items)
    assert engine.finish.checklist_items == tuple(items)
    delivered = _delivered(results)
    message = delivered[0].payload.message
    assert f"Requested items: {CHECKLIST_TEXT}." in message
    assert "in the next step" not in message

    prompt = engine.finish.prompt()
    assert prompt.startswith(verified_finish._PROMPT_WITH_CHECKLIST)
    assert "## Request checklist" in prompt
    assert "- add email claim" in prompt
