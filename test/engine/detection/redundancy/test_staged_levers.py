"""Unit tests for fact-only staged lever reminders."""

from __future__ import annotations

import pytest

from src.engine.detection.redundancy import staged_levers
from src.engine.detection.redundancy.staged_levers import (
    LEVER_NAMES,
    CallFacts,
    LeverReminder,
    StagedLeverEngine,
    parse_request_kind,
)

_EXPLORE_MESSAGE = staged_levers._EXPLORE_MESSAGE
_FOLLOWUP_MESSAGE = staged_levers._EXPLORE_FOLLOWUP_MESSAGE
_PLAN_MESSAGE = staged_levers._PAGE_CHECK_PLAN_MESSAGE
_HUNG_MESSAGE = staged_levers._PAGE_CHECK_HUNG_MESSAGE
_PATH_MESSAGE = staged_levers._PAGE_CHECK_PATH_MESSAGE


def _call(
    tool: str = "read",
    *,
    args: dict | None = None,
    result: str = "",
    success: bool = True,
    read_only: bool = True,
    target: str | None = None,
    written: tuple[str, ...] = (),
) -> CallFacts:
    return CallFacts(
        tool=tool,
        args=args or {},
        result=result,
        success=success,
        read_only=read_only,
        target=target,
        written=written,
    )


def _headless_call() -> CallFacts:
    return _call(
        tool="pwsh",
        args={"command": "chrome --headless --screenshot=shot.png https://example.test"},
        result="saved",
        success=True,
        read_only=False,
    )


def _add_explore_batch(engine: StagedLeverEngine, index: int) -> None:
    if index == 1:
        for target in (
            "src/a.py",
            "src/b.py",
            "src/c.py",
            "src/d.py",
            "src/e.py",
        ):
            engine.record_call("b1", _call(target=target))
    else:
        engine.record_call(f"b{index}", _call(target="src/a.py"))


def _fill_explore_batches(engine: StagedLeverEngine, count: int) -> None:
    for index in range(1, count + 1):
        _add_explore_batch(engine, index)


def _emit_explore(
    engine: StagedLeverEngine,
    delivery_id: str = "e1",
    *,
    visible: bool = True,
) -> LeverReminder:
    _fill_explore_batches(engine, 9)
    reminder = engine.next_reminder()
    assert reminder is not None and reminder.lever == "explore"
    engine.mark_emitted(reminder, delivery_id)
    if visible:
        engine.mark_visible(delivery_id)
    return reminder


# -- explore lever ----------------------------------------------------------


def test_first_explore_note_fires_exactly_at_first_qualifying_batch() -> None:
    engine = StagedLeverEngine(("explore",))
    _fill_explore_batches(engine, 7)
    assert engine.next_reminder() is None  # eleven calls so far
    _add_explore_batch(engine, 8)
    reminder = engine.next_reminder()
    assert reminder is not None
    assert reminder.lever == "explore"
    assert reminder.reason_code == "v23_explore"
    assert reminder.subtype == "E.1"
    assert reminder.target_key == "v23:explore"
    assert reminder.message == _EXPLORE_MESSAGE.format(
        steps=8, goal="the requested change"
    )


def test_explore_needs_seven_steps_and_quotes_the_request() -> None:
    engine = StagedLeverEngine(("explore",))
    engine.set_request("Fix the login page. It fails on mobile.")
    for index in range(1, 8):
        assert engine.next_reminder() is None
        for part in range(3):
            engine.record_call(f"b{index}", _call(target=f"{index}/{part}.py"))
    reminder = engine.next_reminder()
    assert reminder is not None
    assert '7 steps in' in reminder.message
    assert '("Fix the login page")' in reminder.message


def test_shell_lookups_count_as_reading() -> None:
    engine = StagedLeverEngine(("explore",))
    for index in range(1, 8):
        for part in range(2):
            engine.record_call(
                f"b{index}",
                _call(
                    tool="pwsh",
                    args={"command": f"Get-Content {index}{part}.py; rg main src"},
                    read_only=False,
                    target=f"{index}{part}.py",
                ),
            )
    reminder = engine.next_reminder()
    assert reminder is not None and reminder.lever == "explore"


@pytest.mark.parametrize(
    ("request_text", "phrase"),
    [
        ("Add a page. Then test it.", "Add a page"),
        ("# Task\n\nMake `app.py` faster", "Task Make app.py faster"),
        ("把提示框换掉。然后测试", "把提示框换掉"),
        ("=======\nBatch five\n=======", "Batch five"),
        ("", ""),
    ],
)
def test_goal_phrase_is_the_first_sentence(request_text, phrase) -> None:
    assert staged_levers.goal_phrase(request_text) == phrase


def test_goal_phrase_is_cut_at_a_word() -> None:
    phrase = staged_levers.goal_phrase("word " * 60)
    assert len(phrase) <= 113 and phrase.endswith("word...")


def test_explore_first_note_requires_twelve_calls() -> None:
    engine = StagedLeverEngine(("explore",))
    for index in range(1, 10):
        engine.record_call(f"b{index}", _call(target="src/a.py"))
    assert engine.next_reminder() is None
    engine.record_call("b10", _call(target="src/a.py"))
    engine.record_call("b10", _call(target="src/a.py"))
    engine.record_call("b10", _call(target="src/a.py"))
    reminder = engine.next_reminder()
    assert reminder is not None and reminder.lever == "explore"


def test_explore_waits_for_three_batches_without_new_targets() -> None:
    engine = StagedLeverEngine(("explore",))
    for index in range(1, 7):
        calls = 5 if index == 1 else 1
        for _ in range(calls):
            engine.record_call(f"b{index}", _call(target="src/a.py"))
    engine.record_call("b7", _call(target="src/b.py"))
    engine.record_call("b8", _call(target="src/c.py"))
    engine.record_call("b9", _call(target="src/d.py"))
    assert engine.next_reminder() is None
    engine.record_call("b10", _call(target="src/d.py"))
    engine.record_call("b11", _call(target="src/d.py"))
    engine.record_call("b12", _call(target="src/d.py"))
    reminder = engine.next_reminder()
    assert reminder is not None and reminder.lever == "explore"


def test_npm_ci_scratch_and_log_writes_are_not_real_edits() -> None:
    engine = StagedLeverEngine(("explore",))
    engine.record_call(
        "b1",
        _call(
            tool="pwsh",
            args={"command": "npm ci"},
            success=True,
            read_only=False,
        ),
    )
    engine.record_call(
        "b2",
        _call(
            tool="write",
            success=True,
            read_only=False,
            target="tmp/scratch.py",
            written=("tmp/scratch.py",),
        ),
    )
    engine.record_call(
        "b3",
        _call(
            tool="write",
            success=True,
            read_only=False,
            target="logs/run.log",
            written=("logs/run.log",),
        ),
    )
    for target in ("src/a.py", "src/b.py", "src/c.py", "src/d.py"):
        engine.record_call("b4", _call(target=target))
    for index in range(5, 10):
        engine.record_call(f"b{index}", _call(target="src/a.py"))
    reminder = engine.next_reminder()
    assert reminder is not None and reminder.lever == "explore"


def test_real_edit_before_threshold_silences_explore_notes() -> None:
    engine = StagedLeverEngine(("explore",))
    _fill_explore_batches(engine, 8)
    engine.record_call(
        "b9",
        _call(
            tool="write",
            success=True,
            read_only=False,
            target="src/app.py",
            written=("src/app.py",),
        ),
    )
    assert engine.next_reminder() is None
    for index in range(10, 15):
        _add_explore_batch(engine, index)
    assert engine.next_reminder() is None


def test_real_edit_after_first_note_silences_followup() -> None:
    engine = StagedLeverEngine(("explore",))
    reminder = _emit_explore(engine)
    assert reminder is not None
    engine.record_call(
        "b10",
        _call(
            tool="write",
            success=True,
            read_only=False,
            target="src/app.py",
            written=("src/app.py",),
        ),
    )
    for index in range(11, 13):
        _add_explore_batch(engine, index)
    assert engine.next_reminder() is None


def test_declared_target_counts_as_product_path() -> None:
    engine = StagedLeverEngine(("explore",))
    engine.set_declared_targets(["tmp/scratch.py"])
    _fill_explore_batches(engine, 8)
    engine.record_call(
        "b9",
        _call(
            tool="write",
            success=True,
            read_only=False,
            target="tmp/scratch.py",
            written=("tmp/scratch.py",),
        ),
    )
    assert engine.next_reminder() is None


def test_explore_followup_requires_mark_visible_and_three_batches() -> None:
    hidden = StagedLeverEngine(("explore",))
    _emit_explore(hidden, visible=False)
    for index in range(10, 13):
        _add_explore_batch(hidden, index)
    assert hidden.next_reminder() is None

    engine = StagedLeverEngine(("explore",))
    _emit_explore(engine, visible=True)
    _add_explore_batch(engine, 10)
    _add_explore_batch(engine, 11)
    assert engine.next_reminder() is None
    _add_explore_batch(engine, 12)
    followup = engine.next_reminder()
    assert followup is not None
    assert followup.lever == "explore_followup"
    assert followup.reason_code == "v23_explore_followup"
    assert followup.subtype == "E.1"
    assert followup.target_key == "v23:explore_followup"
    assert followup.message == _FOLLOWUP_MESSAGE.format(
        since=3, goal="the requested change"
    )


def test_explore_followup_is_not_blocked_by_non_read_only_batches() -> None:
    engine = StagedLeverEngine(("explore",))
    _emit_explore(engine, visible=True)
    for index in range(10, 13):
        engine.record_call(
            f"b{index}",
            _call(
                tool="pwsh",
                args={"command": "npm ci"},
                success=True,
                read_only=False,
            ),
        )
    followup = engine.next_reminder()
    assert followup is not None
    assert followup.lever == "explore_followup"
    assert followup.message == _FOLLOWUP_MESSAGE.format(
        since=3, goal="the requested change"
    )


def test_next_reminder_is_idempotent_before_mark_emitted() -> None:
    engine = StagedLeverEngine(("explore",))
    _fill_explore_batches(engine, 9)
    first = engine.next_reminder()
    second = engine.next_reminder()
    assert first is not None
    assert first == second
    engine.mark_emitted(first, "e1")
    assert engine.next_reminder() is None


def test_budget_is_max_visible_minus_reserved_for_finish() -> None:
    placeholder = LeverReminder(
        lever="explore",
        reason_code="v23_explore",
        subtype="E.1",
        message="",
        target_key="v23:explore",
    )
    engine = StagedLeverEngine(("page_check",), max_visible=4, min_gap=0)
    for index in range(3):
        engine.mark_emitted(placeholder, f"d{index}")
    engine.record_call("b1", _headless_call())
    assert engine.next_reminder() is None
    engine.drop("d0")
    reminder = engine.next_reminder()
    assert reminder is not None and reminder.lever == "page_check"

    roomy = StagedLeverEngine(("page_check",), max_visible=4, min_gap=0)
    roomy.mark_emitted(placeholder, "d0")
    roomy.mark_emitted(placeholder, "d1")
    roomy.record_call("b1", _headless_call())
    allowed = roomy.next_reminder()
    assert allowed is not None and allowed.lever == "page_check"


def test_drop_frees_slot_and_lets_lever_fire_again() -> None:
    engine = StagedLeverEngine(("explore",))
    _fill_explore_batches(engine, 9)
    first = engine.next_reminder()
    assert first is not None
    engine.mark_emitted(first, "e1")
    engine.drop("e1")
    second = engine.next_reminder()
    assert second == first
    engine.drop("missing")
    engine.mark_visible("missing")


def test_drop_lets_page_check_fire_again() -> None:
    engine = StagedLeverEngine(("page_check",))
    engine.record_call("b1", _headless_call())
    first = engine.next_reminder()
    assert first is not None
    engine.mark_emitted(first, "p1")
    engine.drop("p1")
    second = engine.next_reminder()
    assert second == first


def test_min_gap_blocks_a_new_reminder() -> None:
    engine = StagedLeverEngine(("explore", "page_check"))
    _fill_explore_batches(engine, 9)
    first = engine.next_reminder()
    assert first is not None and first.lever == "explore"
    engine.mark_emitted(first, "e1")
    engine.mark_visible("e1")
    engine.record_call("b10", _headless_call())
    assert engine.next_reminder() is None
    engine.record_call("b11", _call(target="src/a.py"))
    second = engine.next_reminder()
    assert second is not None and second.lever == "page_check"


# -- page_check lever -------------------------------------------------------


def test_page_check_fires_once_for_direct_headless_command() -> None:
    engine = StagedLeverEngine(("page_check",))
    engine.record_call("b1", _headless_call())
    reminder = engine.next_reminder()
    assert reminder is not None
    assert reminder.lever == "page_check"
    assert reminder.reason_code == "v23_page_check_plan"
    assert reminder.subtype == "E.1"
    assert reminder.target_key == "v23:page_check"
    assert reminder.message == _PLAN_MESSAGE
    engine.mark_emitted(reminder, "p1")
    engine.record_call("b2", _call(target="src/a.py"))
    engine.record_call("b3", _call(target="src/a.py"))
    assert engine.next_reminder() is None


def test_page_check_fires_for_helper_script_written_then_run() -> None:
    engine = StagedLeverEngine(("page_check",))
    engine.record_call(
        "b1",
        _call(
            tool="write",
            args={
                "file_path": "scripts/capture.py",
                "content": "from playwright.sync_api import sync_playwright\nbrowser = chromium.launch()\n",
            },
            success=True,
            read_only=False,
            target="scripts/capture.py",
            written=("scripts/capture.py",),
        ),
    )
    assert engine.next_reminder() is None
    engine.record_call(
        "b2",
        _call(
            tool="pwsh",
            args={"command": "python scripts/capture.py"},
            result="done",
            success=True,
            read_only=False,
        ),
    )
    reminder = engine.next_reminder()
    assert reminder is not None
    assert reminder.lever == "page_check"
    assert reminder.reason_code == "v23_page_check_plan"


def test_page_check_fires_for_hung_command() -> None:
    engine = StagedLeverEngine(("page_check",))
    engine.record_call(
        "b1",
        _call(
            tool="pwsh",
            args={
                "command": "chrome --headless --screenshot=shot.png https://example.test"
            },
            result="Command timed out after 30 seconds",
            success=False,
            read_only=False,
        ),
    )
    reminder = engine.next_reminder()
    assert reminder is not None
    assert reminder.lever == "page_check"
    assert reminder.reason_code == "v23_page_check_hung"
    assert reminder.message == _HUNG_MESSAGE


def test_page_check_fires_for_blocked_image_under_temp_path() -> None:
    engine = StagedLeverEngine(("page_check",))
    engine.record_call(
        "b1",
        _call(
            tool="read_image",
            args={"file_path": "C:/Users/dev/AppData/Local/Temp/shot.png"},
            result="Error: Blocked: access outside workspace",
            success=False,
            read_only=True,
        ),
    )
    reminder = engine.next_reminder()
    assert reminder is not None
    assert reminder.lever == "page_check"
    assert reminder.reason_code == "v23_page_check_path"
    assert reminder.message == _PATH_MESSAGE


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(
            _call(
                tool="pwsh",
                args={"command": "npx playwright test"},
                result="ok",
                read_only=False,
            ),
            id="playwright-test",
        ),
        pytest.param(
            _call(
                tool="pwsh",
                args={"command": "Get-Command chrome"},
                result="chrome",
            ),
            id="get-command",
        ),
        pytest.param(
            _call(
                tool="write",
                args={"file_path": "vite.config.js", "content": "export default {}"},
                success=True,
                read_only=False,
                target="vite.config.js",
                written=("vite.config.js",),
            ),
            id="vite-config-write",
        ),
        pytest.param(
            _call(
                tool="pwsh",
                args={"command": "node vite.config.js"},
                result="ok",
                read_only=False,
            ),
            id="vite-config-run",
        ),
    ],
)
def test_page_check_ignores_non_capture_commands_and_files(call: CallFacts) -> None:
    engine = StagedLeverEngine(("page_check",))
    engine.record_call("b1", call)
    assert engine.next_reminder() is None


def test_page_check_waiting_behind_gap_is_delivered_within_three_batches() -> None:
    engine = StagedLeverEngine(("explore", "page_check"))
    _fill_explore_batches(engine, 9)
    first = engine.next_reminder()
    assert first is not None and first.lever == "explore"
    engine.mark_emitted(first, "e1")
    engine.record_call("b10", _headless_call())
    for index in range(11, 14):
        engine.record_call(f"b{index}", _call(target="src/a.py"))
    reminder = engine.next_reminder()
    assert reminder is not None
    assert reminder.lever == "page_check"


def test_page_check_expires_after_waiting_more_than_three_batches() -> None:
    engine = StagedLeverEngine(("explore", "page_check"))
    _fill_explore_batches(engine, 9)
    first = engine.next_reminder()
    assert first is not None and first.lever == "explore"
    engine.mark_emitted(first, "e1")
    engine.record_call("b10", _headless_call())
    for index in range(11, 15):
        engine.record_call(f"b{index}", _call(target="src/a.py"))
    assert engine.next_reminder() is None
    engine.record_call("b15", _headless_call())
    for index in range(16, 18):
        engine.record_call(f"b{index}", _call(target="src/a.py"))
    assert engine.next_reminder() is None


def test_skipped_next_reminder_calls_are_caught_up() -> None:
    page_engine = StagedLeverEngine(("page_check",))
    page_engine.record_call("b1", _headless_call())
    page_engine.record_call("b2", _call(target="src/a.py"))
    page_engine.record_call("b3", _call(target="src/a.py"))
    page_reminder = page_engine.next_reminder()
    assert page_reminder is not None and page_reminder.lever == "page_check"

    explore_engine = StagedLeverEngine(("explore",))
    _fill_explore_batches(explore_engine, 9)
    explore_reminder = explore_engine.next_reminder()
    assert explore_reminder is not None and explore_reminder.lever == "explore"


def test_unknown_lever_name_raises_value_error() -> None:
    assert LEVER_NAMES == ("explore", "page_check", "check_streak", "finish",
        "request_kind", "write_check", "unasked_edit", "edit_stall")
    with pytest.raises(ValueError) as excinfo:
        StagedLeverEngine(("explore", "bogus"))
    assert str(excinfo.value) == "unknown_lever: 'bogus'"


# -- check_streak: several command-only steps in a row ----------------------

_EDIT = [_call(tool="write", read_only=False, written=("src/a.py",))]
_COMMAND = [_call(tool="pwsh", args={"command": "npm test"}, read_only=False)]
_WAIT = [_call(tool="job_output", args={"job_id": "1"})]
_READ = [_call(target="src/a.py")]


@pytest.mark.parametrize(
    ("steps", "expected"),
    [
        ([_COMMAND] * 5, []),
        ([_EDIT] + [_COMMAND] * 6, [4]),
        ([_EDIT, _COMMAND, _WAIT, _COMMAND], [4]),
        ([_EDIT, _COMMAND, _COMMAND, _READ, _COMMAND], []),
        ([_EDIT, _COMMAND, _COMMAND, _EDIT, _COMMAND, _COMMAND, _COMMAND], [7]),
    ],
)
def test_check_streak_fires_once_at_the_third_step(steps, expected) -> None:
    engine = StagedLeverEngine(("check_streak",))
    fired = []
    for number, calls in enumerate(steps, 1):
        for call in calls:
            engine.record_call(f"b{number}", call)
        reminder = engine.next_reminder()
        if reminder is not None:
            assert reminder.reason_code == "v23_check_streak"
            assert reminder.message.startswith("3 command-only steps")
            engine.mark_emitted(reminder, f"d{number}")
            fired.append(number)
    assert fired == expected


@pytest.mark.parametrize(
    "command",
    [
        "npm run dev",
        "python -m http.server 8000",
        "@'\nfrom http.server import HTTPServer\n'@ | python -",
    ],
)
def test_starting_a_server_is_not_a_page_check(command) -> None:
    engine = StagedLeverEngine(("page_check",))
    engine.record_call(
        "b1", _call(tool="pwsh", args={"command": command}, read_only=False)
    )
    assert engine.next_reminder() is None


def test_result_arriving_after_its_batch_was_examined_still_counts():
    engine = StagedLeverEngine(["explore"])
    for number in range(1, 10):
        for part in range(2):
            engine.record_call(
                f"b{number}",
                CallFacts(
                    tool="read", args={}, result="", success=True,
                    read_only=True, target=f"f{number}_{part}",
                ),
            )
            reminder = engine.next_reminder()
    assert reminder is not None
    assert "9 steps in and nothing written yet" in reminder.message


def test_note_already_seen_is_not_sent_again_after_a_rollback():
    engine = StagedLeverEngine(("check_streak",))
    for number, calls in enumerate([_EDIT] + [_COMMAND] * 3, 1):
        engine.record_call(f"b{number}", calls[0])
    reminder = engine.next_reminder()
    engine.mark_emitted(reminder, "d1")
    engine.mark_visible("d1")
    engine.drop("d1")
    for number in range(5, 9):
        engine.record_call(f"b{number}", _COMMAND[0])
        assert engine.next_reminder() is None


def test_messages_carry_no_sandbox_or_guessing_advice():
    texts = " ".join(
        value
        for name, value in vars(staged_levers).items()
        if name.endswith("_MESSAGE")
    )
    for phrase in ("no-sandbox", "500 px", "most likely reading", "?", "re-check"):
        assert phrase not in texts


# -- request kind: notes that assume a file change --------------------------


def _kind_engine(answers: list[str], asked: list[str]) -> StagedLeverEngine:
    engine = StagedLeverEngine(("explore", "check_streak", "request_kind"))
    engine.set_request("Does the mac build always ask for a fingerprint?")

    def ask(request: str) -> str:
        asked.append(request)
        return answers.pop(0)

    engine.ask = ask  # type: ignore[attr-defined]
    return engine


def test_a_question_gets_the_answer_note_and_no_followup() -> None:
    asked: list[str] = []
    engine = _kind_engine(["answer"], asked)
    _fill_explore_batches(engine, 9)
    reminder = engine.next_reminder(engine.ask)
    assert reminder is not None
    assert reminder.reason_code == "v23_explore_answer"
    assert "Start the change" not in reminder.message
    engine.mark_emitted(reminder, "e1")
    engine.mark_visible("e1")
    for index in range(10, 20):
        _add_explore_batch(engine, index)
        assert engine.next_reminder(engine.ask) is None
    assert len(asked) == 1


def test_a_change_request_keeps_the_original_notes() -> None:
    engine = _kind_engine(["change"], [])
    _fill_explore_batches(engine, 9)
    reminder = engine.next_reminder(engine.ask)
    assert reminder is not None and reminder.reason_code == "v23_explore"


def test_an_unclear_request_gets_no_explore_note_and_is_asked_once() -> None:
    asked: list[str] = []
    engine = _kind_engine(["unclear"], asked)
    for index in range(1, 15):
        _add_explore_batch(engine, index)
        assert engine.next_reminder(engine.ask) is None
    assert len(asked) == 1


def test_a_new_request_is_asked_again() -> None:
    asked: list[str] = []
    engine = _kind_engine(["unclear", "change"], asked)
    _fill_explore_batches(engine, 9)
    assert engine.next_reminder(engine.ask) is None
    engine.set_request("Now fix it.")
    assert engine.next_reminder(engine.ask) is not None
    assert asked[-1] == "Now fix it."


def test_nothing_is_asked_before_a_note_is_due() -> None:
    asked: list[str] = []
    engine = _kind_engine([], asked)
    for index in range(1, 7):
        _add_explore_batch(engine, index)
        assert engine.next_reminder(engine.ask) is None
    assert asked == []


@pytest.mark.parametrize("raw", ["", "{}", '{"kind": "edit"}', "change"])
def test_a_malformed_kind_is_rejected(raw) -> None:
    with pytest.raises(ValueError):
        parse_request_kind(raw)
