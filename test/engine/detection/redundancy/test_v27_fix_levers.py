"""W1-MATURE-V27: regression tests for the second audit's lever fixes."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from types import SimpleNamespace

from src.engine.agent_adapters.dsh import DshOnlineBridge
from src.engine.detection.redundancy import staged_levers
from src.engine.detection.redundancy.online_policy import OnlinePolicyConfig
from src.engine.detection.redundancy.online_runtime import build_stage25_policy
from src.engine.detection.redundancy.reminder_balance import (
    CHECK_STREAK_NO_DELIVER_MESSAGE,
    EDIT_STALL_NO_DELIVER_MESSAGE,
)
from src.engine.detection.redundancy.staged_levers import (
    CallFacts,
    StagedLeverEngine,
)
from src.engine.detection.redundancy.verified_finish import VerifiedFinishTracker

V27 = "W1-MATURE-V27"


def _engine(*levers: str, prompt: str = "Update the dashboard.") -> StagedLeverEngine:
    engine = StagedLeverEngine(
        list(levers), max_visible=8, verified=True, focused=True
    )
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
        else:
            args = {"command": what} if tool == "pwsh" else {"file_path": what}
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
    return engine.next_reminder(lambda request: kind, whole_step=whole_step)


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


def _explore(engine: StagedLeverEngine, *, kind: str = "change"):
    notes = _reads(engine, 7, kind=kind)
    return notes[-1]


def test_a_failing_check_holds_back_explore_followup_and_stall_notes() -> None:
    engine = _engine("explore", "request_kind", "edit_stall", "finish",
                     prompt="Repair the cache key.")
    _batch(engine, ("write", "src/cache.py"), kind="change")
    assert _reads(engine, 5, start=2, kind="change") == [None] * 5
    failed = _batch(
        engine, ("pwsh", "pytest -q", False, "1 failed"), kind="change"
    )
    assert failed is None
    assert engine.finish._failing
    assert _batch(engine, ("read", "src/other.py"), kind="change") is None
    assert _batch(engine, ("read", "src/other.py"), kind="change") is None


def test_a_recent_tool_error_holds_back_the_finish_note() -> None:
    engine = _engine("finish", "request_kind", prompt="Implement the parser.")
    assert _batch(engine, ("write", "src/parser.py")) is None
    assert _batch(engine, ("pwsh", "pytest -q", True, "3 passed")) is None
    assert engine.finish_due()
    assert _batch(
        engine, ("read", "src/parser.py", False, "not found")
    ) is None
    assert _batch(engine, ("read", "src/parser.py")) is None
    assert not engine.finish_due()


def test_first_is_kept_to_a_kind_and_dropped_when_forbidden() -> None:
    engine = _engine("explore", "request_kind", prompt="Refactor the loader.")
    engine.set_bans(writes=False, runs=True)
    engine.set_wants_first("Run the pytest suite")
    note = _explore(engine)
    assert note is not None and not engine._wants_first
    assert "Run the pytest suite" not in note.message

    free = _engine("explore", "request_kind", prompt="Refactor the loader.")
    free.set_wants_first("the suspected cause, drawn as a chart")
    note = _explore(free)
    assert note is not None
    assert "before the edit: the cause." in note.message
    assert "chart" not in note.message

    blocked = _engine("explore", "request_kind", prompt="Refactor the loader.")
    blocked.set_bans(writes=True, runs=False)
    blocked.set_wants_first("Save a patch")
    assert not blocked._wants_first

    question = _engine("explore", "request_kind", prompt="Refactor the loader.")
    question.set_wants_first("Why keep checking?")
    assert not question._wants_first


def test_waiting_for_confirmation_asks_for_the_item_only() -> None:
    engine = _engine(
        "explore",
        "request_kind",
        prompt="Update the mailer after I approve the plan.",
    )
    engine.set_wants_first("a plan")
    note = _explore(engine)
    assert note is not None
    assert "the plan" in note.message
    assert "wait for the user to confirm" in note.message
    assert "together with" not in note.message


def test_unasked_edit_note_stays_in_the_current_turn() -> None:
    engine = _engine(
        "explore", "request_kind", "unasked_edit", prompt="What does the sorter do?"
    )
    note = _explore(engine, kind="answer")
    assert note is not None and note.lever == "explore"
    engine.mark_emitted(note, "e1")
    engine.mark_visible("e1")
    edit = _batch(engine, ("write", "src/sorter.py"), kind="answer")
    assert edit is not None and edit.lever == "unasked_edit"
    assert "once the user asks" not in edit.message
    assert "continue it" in edit.message
    engine.mark_emitted(edit, "u1")
    engine.mark_visible("u1")
    assert _batch(engine, ("read", "src/sorter.py"), kind="answer") is None
    assert _batch(engine, ("read", "src/sorter.py"), kind="answer") is None

    authorised = _engine(
        "request_kind",
        "unasked_edit",
        prompt="Please update src/widget.py to use the new API.",
    )
    assert _batch(authorised, ("write", "src/widget.py"), kind="answer") is None

    stale = _engine(
        "request_kind", "unasked_edit", prompt="Update the banner."
    )
    assert _batch(stale, ("write", "src/banner.py"), kind="change") is None
    stale.begin_request("Why did that change?")
    assert _batch(stale, ("read", "src/banner.py"), kind="answer") is None


def test_a_new_user_message_resets_request_and_stall_state() -> None:
    engine = _engine(
        "explore",
        "request_kind",
        "edit_stall",
        "unasked_edit",
        "finish",
        prompt="Summarize the build output.",
    )
    note = _explore(engine, kind="answer")
    assert note is not None and note.lever == "explore"
    engine.mark_emitted(note, "e1")
    engine.mark_visible("e1")
    engine.begin_request("Now implement retry handling.")
    assert engine._request == "Now implement retry handling."
    assert "Now implement retry handling" in engine._goal
    assert engine.finish.request == "Now implement retry handling."
    assert engine._kind is None
    assert _reads(engine, 3, start=8, kind="change") == [None] * 3

    banned = _engine("request_kind", "unasked_edit", prompt="Explain the parser.")
    banned.set_bans(writes=True, runs=True)
    banned.begin_request("Now fix the parser.")
    assert banned._writes_banned and banned._runs_banned
    assert banned._request_kind(None) == "answer"


def test_stall_note_needs_a_change_request_and_a_correction_resets_guessing() -> None:
    for kind in ("unclear", "answer"):
        engine = _engine("request_kind", "edit_stall", prompt="Analyze the layout.")
        assert _batch(engine, ("write", "src/layout.py"), kind=kind) is None
        notes = _reads(engine, 7, start=2, kind=kind)
        assert notes == [None] * 7

    reasoned = _engine(
        "explore", "request_kind", "edit_stall", prompt="Explain the layout."
    )
    note = _explore(reasoned, kind="change")
    assert note is not None
    reasoned.mark_emitted(note, "e1")
    reasoned.mark_visible("e1")
    assert reasoned.observe_reasoning(
        "The user only asked for an explanation."
    )
    assert reasoned._asked_only
    assert _batch(reasoned, ("write", "src/layout.py"), kind="change") is None
    assert _reads(reasoned, 7, start=2, kind="change") == [None] * 7
    assert reasoned.observe_reasoning(
        "The user explicitly requests code changes."
    )
    assert not reasoned._asked_only

    assert not staged_levers.says_no_change_asked(
        "For the logs, no change requested. Implement the retry as requested."
    )
    assert staged_levers.says_no_change_asked(
        "The user is only asking for an explanation."
    )


def test_scratch_build_and_disk_edits_follow_the_finish_rule() -> None:
    engine = _engine("request_kind", "unasked_edit", prompt="Describe the page.")
    for path in (
        "temp/tool.py",
        "dist/bundle.js",
        "src/cache.tmp",
        "scratch-3/helper.py",
    ):
        note = _batch(engine, ("write", path), kind="answer")
        assert note is None and engine._edits == 0

    failed = _engine("request_kind", "unasked_edit", prompt="Describe the page.")
    assert _batch(
        failed, ("write", "src/page.py", False, "denied"), kind="answer"
    ) is None
    assert failed._edits == 0

    class _Disk:
        def __init__(self) -> None:
            self.rows: list[tuple[str, float, float]] = []

        def changes(self, named, since):
            return list(self.rows)

    disk = _engine(
        "request_kind", "unasked_edit", "finish", prompt="Describe the page."
    )
    disk.finish.set_root("/workspace")
    workspace = _Disk()
    disk.finish.workspace = workspace
    assert _batch(disk, ("pwsh", "ls"), kind="answer") is None
    workspace.rows = [
        (
            "pkg/page.py",
            disk.finish._started_at - 5,
            disk.finish.batch_ends[0],
        )
    ]
    note = _batch(disk, ("read", "pkg/page.py"), kind="answer")
    assert disk._edits == 1
    assert note is not None and note.lever == "unasked_edit"


def test_notes_never_ask_for_a_forbidden_action() -> None:
    engine = _engine("finish", prompt="Fix the job runner.")
    engine.set_bans(writes=False, runs=True)
    reminder = engine.finish_reminder(
        [("Run the integration suite", "met", "src/job.py")], [0]
    )
    assert "Run the integration suite" not in reminder.message
    assert "requested item" not in reminder.message

    page = _engine("page_check", "request_kind", prompt="Inspect the demo page.")
    page.record_call(
        "b0",
        CallFacts(
            tool="read_image",
            args={"file_path": "temp/shot.png"},
            result="cannot read shot.png not found",
            success=False,
            read_only=True,
            target=None,
        ),
    )
    page.set_bans(writes=True, runs=False)
    assert page.next_reminder(lambda request: "answer") is None

    named = _engine("request_kind", "unasked_edit", prompt="Describe the script.")
    note = _batch(named, ("write", "src/Halt now.py"), kind="answer")
    assert note is not None and note.lever == "unasked_edit"
    assert "halt now" not in note.message.lower()
    assert "a file was edited" in note.message


def test_repeated_withdrawals_do_not_repropose_every_step() -> None:
    engine = _engine("request_kind", "unasked_edit", prompt="Explain the queue.")
    note = _batch(engine, ("write", "src/queue.py"), kind="answer")
    assert note is not None and note.lever == "unasked_edit"
    engine.mark_emitted(note, "d1")
    engine.drop("d1")
    for n in range(3):
        assert _batch(engine, ("read", f"src/q{n}.py"), kind="answer") is None

    repeated = _engine(
        "request_kind", "unasked_edit", prompt="Explain the cache."
    )
    proposed = []
    for n in range(1, 6):
        note = _batch(repeated, ("write", f"src/c{n}.py"), kind="answer")
        if note is not None:
            proposed.append(n)
            repeated.mark_emitted(note, f"d{n}")
            repeated.drop(f"d{n}")
    assert len(proposed) < 5


@dataclass(frozen=True)
class _BalanceQualityPolicy(OnlinePolicyConfig):
    balance_quality_gate: bool = False


class _Channel:
    """A minimal single-session bridge for one denied sibling call."""

    def __init__(
        self,
        prompt: str,
        *,
        kind: str = "answer",
        quality_gate: bool | None = None,
    ) -> None:
        policy = build_stage25_policy(V27)
        if quality_gate is not None:
            kw = {f.name: getattr(policy, f.name) for f in fields(OnlinePolicyConfig)}
            kw['balance_quality_gate'] = quality_gate
            policy = OnlinePolicyConfig(**kw)
        self.bridge = DshOnlineBridge(policy=policy)
        self.kind = kind
        self.send(
            "user/message",
            origin="human",
            role="user",
            visible_text=prompt,
            message_id="p1",
        )
        self.governor = self.bridge._runtimes["s"].governor
        self.governor._session.attach_semantics(
            SimpleNamespace(f6_client=self, deadline=lambda: float("inf"))
        )

    def verify_json(self, prompt, parse, *, reasoning):
        if prompt.startswith("A user sent"):
            return parse(json.dumps({"kind": self.kind, "first": ""}))
        return parse(
            json.dumps(
                {
                    "items": [
                        {
                            "need": "Fix the worker",
                            "status": "met",
                            "evidence": "src/job.py",
                            "check": 0,
                        }
                    ]
                }
            )
        )

    def send(self, name: str, **data):
        fields = {
            "session_id": "s",
            "agent_id": "a",
            "run_id": "r",
            "turn_id": "1",
            "cwd": "/repo",
        }
        return self.bridge.handle_event({"event": name, **fields, **data})


def test_a_step_whose_last_call_is_denied_is_still_settled() -> None:
    channel = _Channel("Describe the worker. Do not run any tests.")
    write = {
        "call_id": "c1",
        "step_id": "1",
        "tool_name": "write",
        "tool_input": {"file_path": "src/job.py", "content": "x"},
    }
    reply = channel.send("tools/pre-execute", step_tool_calls=2, **write)
    assert reply["decision"] == "allow"
    channel.send(
        "tools/result", **write, tool_output={"content": "Created file"}
    )
    denied = {
        "call_id": "c2",
        "step_id": "1",
        "tool_name": "pwsh",
        "tool_input": {"command": "npm test"},
    }
    assert channel.send("tools/pre-execute", **denied)["decision"] == "deny"
    codes = [
        row.get("reason_code")
        for row in channel.governor._session.semantic_evidence
        if row.get("reason_code")
    ]
    assert "v23_unasked_edit" in codes


# -- V28: verified pass helper and quality gate wiring -----------------------


def _tracker(*calls: tuple[int, str, str, str, bool]):
    tracker = VerifiedFinishTracker(separate=True)
    for step, tool, what, output, success in calls:
        if tool == "write":
            args = {"file_path": what, "content": "x"}
        elif tool == "pwsh":
            args = {"command": what}
        else:
            args = {"file_path": what}
        tracker.observe(step, tool, args, output, success)
    return tracker


def test_has_verified_pass_after_edit_ignores_views_ran_and_open_failures() -> None:
    after_edit = _tracker((0, "write", "src/app.py", "ok", True))
    assert after_edit.has_verified_pass_after_edit() is False

    viewed = _tracker(
        (0, "write", "src/app.py", "ok", True),
        (1, "read_image", "shot.png", "ok", True),
    )
    assert viewed.has_verified_pass_after_edit() is False

    ran = _tracker(
        (0, "write", "src/app.py", "ok", True),
        (1, "pwsh", "python scripts/make.py", "done", True),
    )
    assert ran.has_verified_pass_after_edit() is False

    open_failure = _tracker(
        (0, "write", "src/app.py", "ok", True),
        (1, "pwsh", "pytest -q", "1 failed", False),
        (2, "pwsh", "npm run build", "Build succeeded", True),
    )
    assert open_failure._failing
    assert open_failure._after_edit()[0]
    assert open_failure.has_verified_pass_after_edit() is False

    passed = _tracker(
        (0, "write", "src/app.py", "ok", True),
        (1, "pwsh", "pytest -q", "3 passed", True),
    )
    assert passed.has_verified_pass_after_edit() is True

    stale = _tracker(
        (0, "write", "src/app.py", "ok", True),
        (1, "pwsh", "pytest -q", "3 passed", True),
        (2, "write", "src/app.py", "ok", True),
    )
    assert stale.has_verified_pass_after_edit() is False


def _qg_engine(*levers: str, prompt: str = "Update the dashboard.") -> StagedLeverEngine:
    engine = StagedLeverEngine(
        list(levers),
        max_visible=8,
        verified=True,
        focused=True,
        quality_gate=True,
    )
    engine.set_request(prompt)
    return engine


def _spy_verified_pass(engine: StagedLeverEngine) -> list[bool]:
    calls: list[bool] = []
    original = engine.finish.has_verified_pass_after_edit

    def wrapped() -> bool:
        calls.append(True)
        return original()

    engine.finish.has_verified_pass_after_edit = wrapped
    return calls


def test_quality_gate_uses_verified_pass_across_check_streak_edit_stall_and_finish() -> None:
    streak = _qg_engine("check_streak", "finish")
    streak_calls = _spy_verified_pass(streak)
    _batch(streak, ("write", "src/a.py"))
    _batch(streak, ("read_image", "shot.png"))
    notes = [_batch(streak, ("pwsh", "ls")) for _ in range(4)]
    assert notes[-1] is not None
    assert notes[-1].message == CHECK_STREAK_NO_DELIVER_MESSAGE.format(streak=4)
    assert not streak.finish.has_verified_pass_after_edit()
    assert streak_calls

    streak_passed = _qg_engine("check_streak", "finish")
    _batch(streak_passed, ("write", "src/a.py"))
    _batch(streak_passed, ("pwsh", "pytest -q", True, "3 passed"))
    for _ in range(3):
        _batch(streak_passed, ("pwsh", "ls"))
    allowed = _batch(streak_passed, ("pwsh", "ls"))
    assert allowed is not None and allowed.lever == "check_streak"
    assert allowed.message == staged_levers._CHECK_STREAK_MESSAGE.format(streak=5)
    assert allowed.encourages_delivery is True

    stall = _qg_engine("edit_stall", "finish")
    stall_calls = _spy_verified_pass(stall)
    _batch(stall, ("write", "src/a.py"))
    _batch(stall, ("pwsh", "python scripts/make.py", True, "done"))
    stall_note = _reads(stall, 6)[-1]
    assert stall_note is not None and stall_note.lever == "edit_stall"
    assert stall_note.message == EDIT_STALL_NO_DELIVER_MESSAGE.format(since=7)
    assert not stall.finish.has_verified_pass_after_edit()
    assert stall_calls

    stall_passed = _qg_engine("edit_stall", "finish")
    _batch(stall_passed, ("write", "src/a.py"))
    _batch(stall_passed, ("pwsh", "pytest -q", True, "3 passed"))
    stall_allowed = _reads(stall_passed, 6)[-1]
    assert stall_allowed is not None and stall_allowed.lever == "edit_stall"
    assert stall_allowed.encourages_delivery is True
    assert stall_allowed.balance_action == "allow"

    finish_pending = _qg_engine("finish")
    finish_calls = _spy_verified_pass(finish_pending)
    _batch(finish_pending, ("write", "src/a.py"))
    _batch(finish_pending, ("read_image", "shot.png"))
    assert finish_pending.finish_due() is False
    assert finish_pending._has_verified_pass_after_edit() is False

    finish_ran = _qg_engine("finish")
    _batch(finish_ran, ("write", "src/a.py"))
    _batch(finish_ran, ("pwsh", "python scripts/make.py", True, "done"))
    assert finish_ran.finish_due() is False

    finish_passed = _qg_engine("finish")
    passed_calls = _spy_verified_pass(finish_passed)
    _batch(finish_passed, ("write", "src/a.py"))
    _batch(finish_passed, ("pwsh", "pytest -q", True, "3 passed"))
    assert finish_passed._has_verified_pass_after_edit() is True
    assert finish_passed.finish_due() is True
    assert finish_pending is not None and finish_calls
    assert passed_calls


def _drive_call(
    channel: _Channel,
    *,
    call_id: str,
    tool_name: str,
    tool_input: dict,
    cwd: str | None = None,
    output: str = "ok",
) -> None:
    call = {
        "call_id": call_id,
        "step_id": call_id,
        "tool_name": tool_name,
        "tool_input": tool_input,
    }
    extra = {"cwd": cwd} if cwd is not None else {}
    channel.send("tools/pre-execute", step_tool_calls=1, **call, **extra)
    channel.send(
        "tools/result",
        **call,
        tool_output={"content": output},
        **extra,
    )


def _drive_write(channel: _Channel, *, call_id: str = "c1", cwd: str | None = None):
    _drive_call(
        channel,
        call_id=call_id,
        tool_name="write",
        tool_input={"file_path": "src/job.py", "content": "x"},
        cwd=cwd,
        output="Created file",
    )


def test_governor_quality_gate_off_emits_no_v28_evidence_and_matches_v27() -> None:
    default = _Channel("Describe the worker.", kind="answer")
    assert not getattr(default.bridge._policy, "balance_quality_gate", False)
    _drive_write(default)
    assert default.governor._staged_levers._quality_gate is False
    assert default.governor._staged_levers.readiness is None
    assert not [
        row
        for row in default.governor._session.semantic_evidence
        if row.get("stage") == "v28_balance_quality_gate"
    ]
    default_contexts = list(default.bridge.pending_contexts.get("s", []))

    explicit = _Channel("Describe the worker.", kind="answer", quality_gate=False)
    _drive_write(explicit)
    assert explicit.governor._staged_levers._quality_gate is False
    assert explicit.governor._staged_levers.readiness is None
    assert not [
        row
        for row in explicit.governor._session.semantic_evidence
        if row.get("stage") == "v28_balance_quality_gate"
    ]
    assert list(explicit.bridge.pending_contexts.get("s", [])) == default_contexts
    assert default_contexts and "src/job.py was edited" in str(default_contexts[0])


def test_governor_quality_gate_on_locks_root_and_records_balance_evidence(
    tmp_path,
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    channel = _Channel(
        "Update the worker.", kind="change", quality_gate=True
    )
    levers = channel.governor._staged_levers
    assert levers._quality_gate is True
    assert levers.readiness is not None

    _drive_write(channel, call_id="c1", cwd=str(first))
    assert levers.readiness.root == first
    assert levers.finish.root.replace("\\", "/") == str(first).replace("\\", "/")
    for n in range(2, 6):
        _drive_call(
            channel,
            call_id=f"c{n}",
            tool_name="pwsh",
            tool_input={"command": "ls"},
            cwd=str(second),
        )
    assert levers.readiness.root == first

    rows = [
        row
        for row in channel.governor._session.semantic_evidence
        if row.get("stage") == "v28_balance_quality_gate"
    ]
    assert rows
    row = rows[-1]
    assert row["outcome"] == "rewrite"
    assert row["reason"] == "unverified_or_open_failure_no_deliver"
    assert row["lever"] == "check_streak"
    assert row["call_id"] == "c5"
    assert row["readiness_status"] == "ready"
    assert row["has_verified_pass"] is False
    contexts = channel.bridge.pending_contexts.get("s", [])
    assert contexts and "steps in a row" in str(contexts[-1])
    assert "v28_balance_quality_gate" not in str(contexts[-1])
    assert "unverified_or_open_failure_no_deliver" not in str(contexts[-1])
