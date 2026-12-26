"""V28: constraint-first quality gate for staged reminders."""

from __future__ import annotations

import json

import pytest

from src.engine.detection.redundancy import reminder_balance, staged_levers
from src.engine.detection.redundancy import workspace_readiness
from src.engine.detection.redundancy.reminder_balance import (
    CHECK_STREAK_INSTALL_MESSAGE,
    CHECK_STREAK_NO_DELIVER_MESSAGE,
    EDIT_STALL_INSTALL_MESSAGE,
    EDIT_STALL_NO_DELIVER_MESSAGE,
    EXPLORE_APPROVAL_FOLLOWUP_V28,
    EXPLORE_APPROVAL_V28,
    EXPLORE_FIRST_FOLLOWUP_V28,
    EXPLORE_FIRST_V28,
    EXPLORE_FOLLOWUP_V28,
    EXPLORE_INSTALL_FOLLOWUP_MESSAGE,
    EXPLORE_INSTALL_MESSAGE,
    EXPLORE_MESSAGE_V28,
    EXPLORE_NO_WRITE_FOLLOWUP_V28,
    EXPLORE_NO_WRITE_V28,
    WRITE_CHECK_INSTALL_MESSAGE,
    WRITE_CHECK_OPEN_FAILURE_MESSAGE,
    BalanceDecision,
    quality_gate_texts,
    resolve_quality_gated_reminder,
)
from src.engine.detection.redundancy.staged_levers import (
    CallFacts,
    StagedLeverEngine,
)


def _engine(
    *levers: str,
    prompt: str = "Update the dashboard.",
    root=None,
    quality_gate: bool = True,
    verified: bool = True,
    focused: bool = True,
) -> StagedLeverEngine:
    engine = StagedLeverEngine(
        list(levers),
        max_visible=8,
        verified=verified,
        focused=focused,
        quality_gate=quality_gate,
    )
    if root is not None:
        engine.set_root(str(root))
    engine.set_request(prompt)
    return engine


def _batch(
    engine: StagedLeverEngine,
    *calls: tuple,
    kind: str = "change",
    whole_step: bool = True,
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
    return engine.next_reminder(lambda request: kind, whole_step=whole_step)


def _reads(
    engine: StagedLeverEngine,
    count: int,
    *,
    kind: str = "change",
    start: int = 0,
):
    return [
        _batch(
            engine,
            ("read", f"src/f{start + n}a.ts"),
            ("read", f"src/f{start + n}b.ts"),
            kind=kind,
        )
        for n in range(count)
    ]


def _explore(engine: StagedLeverEngine, *, kind: str = "change"):
    return _reads(engine, 7, kind=kind)[-1]


def _node_root(tmp_path, *, lockfile: str | None = None):
    (tmp_path / "package.json").write_text(
        json.dumps({"dependencies": {"lodash": "^4.17.21"}}),
        encoding="utf-8",
    )
    if lockfile is not None:
        (tmp_path / lockfile).write_text("lockfileVersion: 9\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def npm_available(monkeypatch):
    monkeypatch.setattr(
        workspace_readiness.shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name == "npm" else None,
    )


# -- 1. default path is byte-identical to V27 -------------------------------


def test_quality_gate_off_keeps_v27_explore_and_edit_stall_messages() -> None:
    explore_engine = _engine("explore", "request_kind", quality_gate=False)
    explore_note = _explore(explore_engine)
    assert explore_note is not None and explore_note.lever == "explore"
    assert explore_note.message == staged_levers._EXPLORE_MESSAGE_V27.format(
        steps=7, goal=explore_engine._goal
    )
    assert explore_note.encourages_delivery is False
    assert explore_note.suggests_install is False
    assert explore_note.balance_action == ""
    assert explore_note.balance_reason == ""

    stall_engine = _engine("edit_stall", "request_kind", quality_gate=False)
    _batch(stall_engine, ("write", "src/a.ts"))
    stall_notes = _reads(stall_engine, 7)
    stall_note = stall_notes[-1]
    assert stall_note is not None and stall_note.lever == "edit_stall"
    assert stall_note.message == staged_levers._EDIT_STALL_MESSAGE.format(since=7)
    assert "or deliver what works" in stall_note.message
    assert stall_note.balance_action == ""


def test_quality_gate_off_keeps_v27_check_streak_and_finish_due() -> None:
    streak_engine = _engine("check_streak", "request_kind", quality_gate=False)
    _batch(streak_engine, ("write", "src/a.ts"))
    notes = [_batch(streak_engine, ("pwsh", "ls")) for _ in range(4)]
    assert notes[-1] is not None and notes[-1].lever == "check_streak"
    assert notes[-1].message == staged_levers._CHECK_STREAK_MESSAGE.format(streak=4)
    assert notes[-1].balance_action == ""

    finish_engine = _engine("finish", quality_gate=False)
    _batch(finish_engine, ("write", "src/a.ts"))
    _batch(finish_engine, ("read_image", "shot.png"))
    assert finish_engine.finish_due() is True
    assert finish_engine.drain_balance_decisions() == []


# -- 2. check_streak ---------------------------------------------------------


def test_check_streak_with_open_failure_rewrites_without_deliver() -> None:
    engine = _engine("check_streak", "finish")
    _batch(engine, ("write", "src/a.ts"))
    for _ in range(3):
        _batch(engine, ("pwsh", "ls"))
    note = _batch(engine, ("pwsh", "pytest -q", False, "1 failed"))
    assert note is not None and note.lever == "check_streak"
    assert note.message == CHECK_STREAK_NO_DELIVER_MESSAGE.format(streak=4)
    assert "or deliver" not in note.message
    assert note.encourages_delivery is False
    assert note.balance_action == "rewrite"
    assert note.balance_reason == "unverified_or_open_failure_no_deliver"


def test_check_streak_after_edit_without_real_pass_is_rewritten() -> None:
    engine = _engine("check_streak", "finish")
    _batch(engine, ("write", "src/a.ts"))
    _batch(engine, ("read_image", "shot.png"))
    notes = [_batch(engine, ("pwsh", "ls")) for _ in range(4)]
    note = notes[-1]
    assert note is not None and note.lever == "check_streak"
    assert note.message == CHECK_STREAK_NO_DELIVER_MESSAGE.format(streak=4)
    assert "or deliver" not in note.message
    assert note.encourages_delivery is False


def test_check_streak_after_verified_pass_is_allowed() -> None:
    engine = _engine("check_streak", "finish")
    _batch(engine, ("write", "src/a.ts"))
    _batch(engine, ("pwsh", "pytest -q", True, "3 passed"))
    for _ in range(3):
        _batch(engine, ("pwsh", "ls"))
    note = _batch(engine, ("pwsh", "ls"))
    assert note is not None and note.lever == "check_streak"
    assert note.message == staged_levers._CHECK_STREAK_MESSAGE.format(streak=5)
    assert note.encourages_delivery is True
    assert note.balance_action == "allow"


# -- 3. edit_stall -----------------------------------------------------------


def test_edit_stall_without_verified_pass_rewrites_without_delivery() -> None:
    engine = _engine("edit_stall", "finish")
    _batch(engine, ("write", "src/a.ts"))
    notes = _reads(engine, 7)
    note = notes[-1]
    assert note is not None and note.lever == "edit_stall"
    assert note.message == EDIT_STALL_NO_DELIVER_MESSAGE.format(since=7)
    assert "or deliver what works" not in note.message
    assert note.encourages_delivery is False
    assert note.balance_reason == "unverified_or_open_failure_no_deliver"


def test_edit_stall_with_verified_pass_is_allowed() -> None:
    engine = _engine("edit_stall", "finish")
    _batch(engine, ("write", "src/a.ts"))
    _batch(engine, ("pwsh", "pytest -q", True, "3 passed"))
    notes = _reads(engine, 6)
    note = notes[-1]
    assert note is not None and note.lever == "edit_stall"
    assert note.message == staged_levers._EDIT_STALL_MESSAGE.format(since=7)
    assert note.encourages_delivery is True
    assert note.balance_action == "allow"


# -- 4. missing installable Node dependencies --------------------------------


def test_explore_and_followup_suggest_install_for_missing_node_deps(
    tmp_path, npm_available
) -> None:
    root = _node_root(tmp_path)
    engine = _engine("explore", root=root)
    state = engine.readiness.state
    assert state.status == "missing" and state.install_cmd == "npm install"
    note = _explore(engine)
    assert note is not None and note.lever == "explore"
    assert "npm install" in note.message
    assert "as an assumption" not in note.message
    assert note.suggests_install is True
    assert note.encourages_delivery is False
    assert note.balance_action == "rewrite"
    assert note.balance_reason == "missing_installable_node_deps"
    assert note.message == EXPLORE_INSTALL_MESSAGE.format(
        steps=7, goal=engine._goal, install_cmd="npm install"
    )

    engine.mark_emitted(note, "e1")
    engine.mark_visible("e1")
    notes = _reads(engine, 3, start=10)
    followup = notes[-1]
    assert followup is not None and followup.lever == "explore_followup"
    assert "npm install" in followup.message
    assert "as an assumption" not in followup.message
    assert followup.suggests_install is True
    assert followup.encourages_delivery is False
    assert followup.message == EXPLORE_INSTALL_FOLLOWUP_MESSAGE.format(
        since=3, goal=engine._goal, install_cmd="npm install"
    )


def _make_node_dir(tmp_path, name: str):
    directory = tmp_path / name
    directory.mkdir()
    return _node_root(directory)


def test_edit_stall_suggests_install(tmp_path, npm_available) -> None:
    engine = _engine("edit_stall", root=_make_node_dir(tmp_path, "stall"))
    _batch(engine, ("write", "src/a.ts"))
    note = _reads(engine, 7)[-1]
    assert note is not None and note.lever == "edit_stall"
    assert note.message == EDIT_STALL_INSTALL_MESSAGE.format(
        since=7, install_cmd="npm install"
    )
    assert note.suggests_install is True
    assert note.encourages_delivery is False
    assert "as an assumption" not in note.message


def test_check_streak_suggests_install(tmp_path, npm_available) -> None:
    engine = _engine("check_streak", root=_make_node_dir(tmp_path, "streak"))
    _batch(engine, ("write", "src/a.ts"))
    notes = [_batch(engine, ("pwsh", "ls")) for _ in range(4)]
    note = notes[-1]
    assert note is not None and note.lever == "check_streak"
    assert note.message == CHECK_STREAK_INSTALL_MESSAGE.format(
        streak=4, install_cmd="npm install"
    )
    assert note.suggests_install is True
    assert note.encourages_delivery is False


def test_no_install_when_runs_banned(tmp_path, npm_available) -> None:
    engine = _engine("explore", root=_node_root(tmp_path))
    engine.set_bans(writes=False, runs=True)
    assert engine.readiness.state.status == "missing"
    note = _explore(engine)
    assert note is not None and note.lever == "explore"
    assert note.suggests_install is False
    assert "npm install" not in note.message
    assert note.message == EXPLORE_MESSAGE_V28.format(
        steps=7, goal=engine._goal
    )


def test_no_install_when_kind_is_answer(tmp_path, npm_available) -> None:
    engine = _engine("explore", "request_kind", root=_node_root(tmp_path))
    assert engine.readiness.state.status == "missing"
    note = _explore(engine, kind="answer")
    assert note is not None and note.lever == "explore"
    assert note.suggests_install is False
    assert "npm install" not in note.message
    assert note.balance_action == "allow"
    assert note.encourages_delivery is True


def test_no_install_when_readiness_is_unknown(tmp_path, npm_available) -> None:
    root = _node_root(tmp_path, lockfile="pnpm-lock.yaml")
    engine = _engine("explore", root=root)
    assert engine.readiness.state.status == "unknown"
    note = _explore(engine)
    assert note is not None and note.lever == "explore"
    assert note.suggests_install is False
    assert "npm install" not in note.message
    assert note.message == EXPLORE_MESSAGE_V28.format(
        steps=7, goal=engine._goal
    )


def test_no_install_after_a_failed_install(tmp_path, npm_available) -> None:
    engine = _engine("explore", root=_node_root(tmp_path))
    _batch(engine, ("pwsh", "npm install", False, "install failed"))
    assert engine.readiness.state.install_failed is True
    notes = _reads(engine, 7)
    note = notes[-1]
    assert note is not None and note.lever == "explore"
    assert note.suggests_install is False
    assert "npm install" not in note.message
    assert note.message == EXPLORE_MESSAGE_V28.format(
        steps=8, goal=engine._goal
    )
    assert note.balance_reason == "remove_assumption_wording"


def test_wants_first_skips_install_suggestion(tmp_path, npm_available) -> None:
    engine = _engine("explore", "request_kind", root=_node_root(tmp_path))
    engine.set_wants_first("a plan")
    note = _explore(engine)
    assert note is not None and note.lever == "explore"
    assert note.suggests_install is False
    assert "npm install" not in note.message
    assert note.message == EXPLORE_FIRST_V28.format(
        steps=7, goal=engine._goal, first="the plan"
    )


def test_waits_approval_skips_install_suggestion(
    tmp_path, npm_available
) -> None:
    engine = _engine(
        "explore",
        "request_kind",
        prompt="Update the dashboard after I approve the plan.",
        root=_node_root(tmp_path),
    )
    engine.set_wants_first("a plan")
    note = _explore(engine)
    assert note is not None and note.lever == "explore"
    assert note.suggests_install is False
    assert "npm install" not in note.message
    assert "wait for the user to confirm" in note.message
    assert note.message == EXPLORE_APPROVAL_V28.format(
        steps=7, goal=engine._goal, first="the plan"
    )

    engine.mark_emitted(note, "e1")
    engine.mark_visible("e1")
    followup = _reads(engine, 3, start=10)[-1]
    assert followup is not None and followup.lever == "explore_followup"
    assert followup.suggests_install is False
    assert "npm install" not in followup.message
    assert "as an assumption" not in followup.message
    assert followup.balance_action == "rewrite"
    assert followup.balance_reason == "remove_assumption_wording"
    assert followup.message == EXPLORE_APPROVAL_FOLLOWUP_V28.format(
        since=3, first="the plan"
    )


# -- 5. background job local single-step deferral ----------------------------


def test_background_job_defers_only_its_step() -> None:
    engine = _engine("check_streak", "finish")
    _batch(engine, ("write", "src/a.ts"))
    _batch(engine, ("pwsh", "pytest -q", True, "3 passed"))
    _batch(engine, ("pwsh", "ls"))
    _batch(engine, ("pwsh", "ls"))
    deferred = _batch(
        engine,
        (
            "pwsh",
            "node server.js",
            True,
            "[still running after 20000ms; moved to background job pwsh-abc]",
        ),
    )
    assert deferred is None
    decisions = engine.drain_balance_decisions()
    assert len(decisions) == 1
    assert decisions[0].lever == "check_streak"
    assert decisions[0].action == "defer"
    assert decisions[0].reason == "current_step_background_job_active"
    assert decisions[0].background_active is True

    next_note = _batch(engine, ("pwsh", "ls"))
    assert next_note is not None and next_note.lever == "check_streak"
    assert next_note.balance_action == "allow"
    assert next_note.encourages_delivery is True
    assert next_note.message == staged_levers._CHECK_STREAK_MESSAGE.format(streak=5)


def test_job_output_defers_only_while_running() -> None:
    engine = _engine("check_streak", "finish")
    _batch(engine, ("write", "src/a.ts"))
    _batch(engine, ("pwsh", "pytest -q", True, "3 passed"))
    _batch(engine, ("pwsh", "ls"))
    _batch(engine, ("pwsh", "ls"))
    running = _batch(
        engine, ("job_output", "pwsh-abc", True, "still running\n[status: running]")
    )
    assert running is None
    decisions = engine.drain_balance_decisions()
    assert decisions[-1].action == "defer"
    assert decisions[-1].background_active is True

    done = _batch(
        engine, ("job_output", "pwsh-abc", True, "added 1 package\n[status: completed]")
    )
    assert done is not None and done.lever == "check_streak"
    assert done.balance_action == "allow"
    assert done.encourages_delivery is True


def test_is_batch_background_active_reads_structured_job_status() -> None:
    running = CallFacts(
        tool="job_output",
        args={"job_id": "pwsh-abc"},
        result="1 test FAILED\ncompleted step 1\n[status: running]",
        success=True,
        read_only=False,
        target=None,
    )
    assert reminder_balance.is_batch_background_active([running]) is True
    completed = CallFacts(
        tool="job_output",
        args={"job_id": "pwsh-abc"},
        result="added 2 packages\n[status: completed]",
        success=True,
        read_only=False,
        target=None,
    )
    assert reminder_balance.is_batch_background_active([completed]) is False


def test_background_install_job_failure_does_not_suggest_install_again(
    tmp_path, npm_available
) -> None:
    engine = _engine("edit_stall", "finish", root=_node_root(tmp_path))
    assert engine.readiness.state.status == "missing"
    _batch(
        engine,
        (
            "pwsh",
            "npm install",
            True,
            "[still running after 20000ms; moved to background job pwsh-inst9]",
        ),
    )
    _batch(
        engine,
        (
            "job_output",
            "pwsh-inst9",
            False,
            "ERR! network\n[status: failed]",
        ),
    )
    assert engine.readiness.state.install_failed is True
    _batch(engine, ("write", "src/a.ts"))
    note = _reads(engine, 7)[-1]
    assert note is not None and note.lever == "edit_stall"
    assert note.suggests_install is False
    assert "npm install" not in note.message


# -- 6. explore wording ------------------------------------------------------


def test_quality_gate_explore_never_says_as_an_assumption() -> None:
    engine = _engine("explore", "request_kind")
    note = _explore(engine)
    assert note is not None and note.lever == "explore"
    assert "as an assumption" not in note.message
    assert note.message == EXPLORE_MESSAGE_V28.format(
        steps=7, goal=engine._goal
    )
    engine.mark_emitted(note, "e1")
    engine.mark_visible("e1")
    followup = _reads(engine, 3, start=10)[-1]
    assert followup is not None and followup.lever == "explore_followup"
    assert "as an assumption" not in followup.message
    assert followup.message == EXPLORE_FOLLOWUP_V28.format(
        since=3, goal=engine._goal
    )

    first_engine = _engine("explore", "request_kind")
    first_engine.set_wants_first("the cause")
    first_note = _explore(first_engine)
    assert first_note is not None and "as an assumption" not in first_note.message
    assert first_note.message == EXPLORE_FIRST_V28.format(
        steps=7, goal=first_engine._goal, first="the cause"
    )
    first_engine.mark_emitted(first_note, "e1")
    first_engine.mark_visible("e1")
    first_followup = _reads(first_engine, 3, start=10)[-1]
    assert first_followup is not None
    assert "as an assumption" not in first_followup.message
    assert first_followup.message == EXPLORE_FIRST_FOLLOWUP_V28.format(
        since=3, goal=first_engine._goal, first="the cause"
    )


# -- 7. finish_due -----------------------------------------------------------


def test_finish_due_quality_gate_needs_real_check_and_defers_background() -> None:
    engine = _engine("finish")
    _batch(engine, ("write", "src/a.ts"))
    _batch(engine, ("read_image", "shot.png"))
    assert engine.finish_due() is False

    _batch(engine, ("pwsh", "pytest -q", True, "3 passed"))
    assert engine.finish_due() is True

    _batch(
        engine,
        (
            "pwsh",
            "node server.js",
            True,
            "[still running after 20000ms; moved to background job pwsh-abc]",
        ),
    )
    assert engine.finish_due() is False
    decisions = engine.drain_balance_decisions()
    assert any(
        decision.lever == "finish" and decision.action == "defer"
        for decision in decisions
    )


# -- 8. structured decisions and templates ----------------------------------


def test_drain_balance_decisions_returns_records_and_clears() -> None:
    engine = _engine("explore")
    assert _explore(engine) is not None
    decisions = engine.drain_balance_decisions()
    assert len(decisions) == 1
    assert isinstance(decisions[0], BalanceDecision)
    audit = decisions[0].to_audit_dict()
    assert set(audit) == {
        "lever",
        "action",
        "reason",
        "readiness_status",
        "has_verified_pass",
        "recent_failure",
        "background_active",
        "encourages_delivery",
        "suggests_install",
    }
    assert audit["lever"] == "explore"
    assert audit["action"] == "rewrite"
    assert audit["reason"] == "remove_assumption_wording"
    assert audit["readiness_status"] == "unknown"
    assert audit["has_verified_pass"] is False
    assert audit["recent_failure"] is False
    assert audit["background_active"] is False
    assert audit["encourages_delivery"] is False
    assert audit["suggests_install"] is False
    json.dumps(audit)
    assert engine.drain_balance_decisions() == []


def test_quality_gate_texts_lists_all_templates_sorted() -> None:
    texts = quality_gate_texts()
    assert len(texts) == 16
    assert list(texts) == sorted(texts)
    assert texts["EXPLORE_MESSAGE_V28"] == reminder_balance.EXPLORE_MESSAGE_V28
    assert (
        texts["CHECK_STREAK_NO_DELIVER_MESSAGE"]
        == reminder_balance.CHECK_STREAK_NO_DELIVER_MESSAGE
    )


# -- 9. write-push guard and write_check gating ------------------------------


def _readiness(
    status: str = "unknown",
    *,
    installable_deps: bool = False,
    install_cmd: str = "",
) -> workspace_readiness.WorkspaceReadiness:
    return workspace_readiness.WorkspaceReadiness(
        status=status,
        installable_deps=installable_deps,
        install_cmd=install_cmd,
    )


def _gate(lever: str, **overrides):
    kwargs = {
        "kind": "change",
        "default_message": staged_levers._WRITE_CHECK_MESSAGE,
        "writes_banned": False,
        "runs_banned": False,
        "recent_failure": False,
        "has_verified_pass": False,
        "background_active": False,
        "readiness": _readiness(),
        "fields": {
            "steps": 7,
            "since": 3,
            "goal": "Update the dashboard.",
            "first": "a plan",
        },
    }
    kwargs.update(overrides)
    return resolve_quality_gated_reminder(lever, **kwargs)


def test_explore_writes_banned_rewrites_without_pushing_edits() -> None:
    msg, decision = _gate("explore", writes_banned=True)
    assert msg == EXPLORE_NO_WRITE_V28.format(steps=7)
    assert "Write a first working version" not in msg
    assert decision.action == "rewrite"
    assert decision.reason == "writes_banned_no_edit_push"
    assert decision.encourages_delivery is True

    followup, decision = _gate("explore_followup", writes_banned=True)
    assert followup == EXPLORE_NO_WRITE_FOLLOWUP_V28.format(since=3)
    assert "Write the first version" not in followup
    assert decision.action == "rewrite"
    assert decision.reason == "writes_banned_no_edit_push"
    assert decision.encourages_delivery is True


def test_explore_followup_waits_approval_never_urges_writing() -> None:
    msg, decision = _gate("explore_followup", waits_approval=True)
    assert msg == EXPLORE_APPROVAL_FOLLOWUP_V28.format(
        since=3, first="a plan"
    )
    assert "wait for the user to confirm before editing" in msg
    assert "Write the first version" not in msg
    assert decision.action == "rewrite"
    assert decision.reason == "remove_assumption_wording"


def test_write_check_suppressed_when_writes_banned_or_waits_approval() -> None:
    for overrides in (
        {"writes_banned": True},
        {"waits_approval": True},
    ):
        msg, decision = _gate("write_check", **overrides)
        assert msg is None
        assert decision.action == "suppress"
        assert decision.reason == "writes_banned_or_waits_approval"


def test_write_check_suppressed_by_engine_when_waits_approval() -> None:
    engine = _engine(
        "write_check",
        "request_kind",
        prompt="Update the dashboard after I approve the plan.",
    )
    _batch(engine, ("write", "src/a.ts"))
    note = _batch(engine, ("write", "src/b.ts"))
    assert note is None
    decisions = engine.drain_balance_decisions()
    assert decisions[-1].lever == "write_check"
    assert decisions[-1].action == "suppress"
    assert decisions[-1].reason == "writes_banned_or_waits_approval"


def test_write_check_suggests_install_for_missing_node_deps(
    tmp_path, npm_available
) -> None:
    engine = _engine("write_check", "request_kind", root=_node_root(tmp_path))
    _batch(engine, ("write", "src/a.ts"))
    note = _batch(engine, ("write", "src/b.ts"))
    assert note is not None and note.lever == "write_check"
    assert note.message == WRITE_CHECK_INSTALL_MESSAGE.format(
        install_cmd="npm install"
    )
    assert note.suggests_install is True
    assert note.balance_action == "rewrite"
    assert note.balance_reason == "missing_installable_node_deps"


def test_write_check_with_open_failure_fixes_check_first() -> None:
    msg, decision = _gate("write_check", recent_failure=True)
    assert msg == WRITE_CHECK_OPEN_FAILURE_MESSAGE
    assert decision.action == "rewrite"
    assert decision.reason == "open_failure_fix_before_expanding"


def test_write_check_clean_state_is_allowed() -> None:
    engine = _engine("write_check", "request_kind")
    _batch(engine, ("write", "src/a.ts"))
    note = _batch(engine, ("write", "src/b.ts"))
    assert note is not None and note.lever == "write_check"
    assert note.message == staged_levers._WRITE_CHECK_MESSAGE
    assert note.balance_action == "allow"
    assert note.balance_reason == "pass"


def test_direction_guard_suppresses_first_edit_urge_when_writes_banned() -> None:
    msg, decision = _gate(
        "edit_stall",
        writes_banned=True,
        has_verified_pass=True,
        default_message="Write the first version in the next step.",
    )
    assert msg is None
    assert decision.action == "suppress"
    assert decision.reason == "direction_guard_writes_banned"
    assert reminder_balance._urges_first_edit(
        "Write a first working version next."
    )
    assert not reminder_balance._urges_first_edit("Answer from what is open.")
