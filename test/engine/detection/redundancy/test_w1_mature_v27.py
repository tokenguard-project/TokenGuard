"""W1-MATURE-V27: wider reading of user bans, better aimed progress notes."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from src.engine.agent_adapters.dsh import DshOnlineBridge
from src.engine.detection.redundancy import staged_levers
from src.engine.detection.redundancy.check_evidence import check_results
from src.engine.detection.redundancy.online_policy import OnlinePolicyConfig
from src.engine.detection.redundancy.online_runtime import build_stage25_policy
from src.engine.detection.redundancy.staged_finish import Workspace
from src.engine.detection.redundancy.staged_levers import (
    CallFacts,
    StagedLeverEngine,
    says_no_change_asked,
)
from src.engine.detection.redundancy.user_bans import read_bans
from src.engine.detection.redundancy.verified_finish import VerifiedFinishTracker
import test_w1_mature_v2
from test_w1_mature_v2 import (
    _FinishClientStub,
    _delivered,
    _prompt,
    _read_batches,
    _v2_governor,
    _v2_rows,
    _v23_codes,
)
from test_w1_mature_v26 import _STOP_WORDS, _pre_decision

V27 = "W1-MATURE-V27"
WRITE = {"command": "Set-Content src/a.c x"}


def _allowed(monkeypatch, prompt: str, command: str, variant: str = V27) -> bool:
    return _pre_decision(
        monkeypatch, prompt, "PowerShell", {"command": command}, variant=variant
    ).allow_execution


# -- 1. bans on edits -------------------------------------------------------


@pytest.mark.parametrize(
    "prompt",
    [
        "先别改文件",
        "先别改文件，看看哪里有问题。",
        "先不要改代码，告诉我原因",
        "别动代码",
        "不要动任何文件",
        "先别改，先说说思路",
        "先别动手改，先分析",
        "不要做任何修改",
        "只看不改",
        "只分析，不要修改",
        "先不要写代码",
        "**不要修改文件**",
        "1. 不要改文件\n2. 列出问题",
        "仅做只读分析",
        "Do not edit any files yet.",
        "Don't modify the code.",
        "Please do not make any changes, just explain.",
        "STRICTLY READ-ONLY: report what you find.",
        "This is a read-only review.",
        "Keep the repo read-only while you investigate.",
    ],
)
def test_a_ban_on_edits_is_recognised(monkeypatch, prompt) -> None:
    assert not _allowed(monkeypatch, prompt, WRITE["command"])
    assert _allowed(monkeypatch, prompt, "git grep foo")


@pytest.mark.parametrize(
    "prompt",
    [
        "不要改文件名",
        "不要改代码风格",
        "不要修改其他文件，只改 src/a.c",
        "除了 src/a.c 不要改任何文件",
        "修复：用户不能修改文件",
        "禁止修改的字段要置灰",
        "别忘了改文件",
        "不要写重复代码",
        "添加只读模式",
        "加一个先别改密码的提示",
        "先别改文件，先分析。\n修复 src/a.c 的崩溃",
        "Do not change any files other than src/a.c",
        "Do not modify any files outside src/",
        "Do not edit files unless necessary",
        "Don't edit files manually; use the generator",
        "Don't change the API of the code",
        "Add a read-only mode toggle for the editor",
    ],
)
def test_a_ban_on_something_else_does_not_stop_edits(monkeypatch, prompt) -> None:
    assert _allowed(monkeypatch, prompt, WRITE["command"])


@pytest.mark.parametrize(
    "prompt",
    [
        "不要改 src/a.c。",
        "别改 src/a.c",
        "先别动 src/a.c",
        "`src/a.c` 不要修改。",
        "src/a.c 先别动",
        "不要修改 b.py 和 src/a.c",
        "不要改文件 src/a.c",
        "Do not make any changes to src/a.c.",
    ],
)
def test_a_named_file_is_protected_and_only_that_file(monkeypatch, prompt) -> None:
    assert not _allowed(monkeypatch, prompt, WRITE["command"])
    assert not _allowed(monkeypatch, prompt, "Remove-Item src/a.c")
    assert _allowed(monkeypatch, prompt, "Set-Content src/c.c x")
    assert _allowed(monkeypatch, prompt, "cat src/a.c")


IN, OUT = "Set-Content src/a.c x", "Set-Content docs/b.md x"


@pytest.mark.parametrize(
    ("prompt", "allowed", "blocked"),
    [
        ("不要修改 src/ 以外的文件", IN, OUT),
        ("不要改 src/ 以外的文件", IN, OUT),
        ("除了 src/ 不要改任何文件", IN, OUT),
        ("不要改其他文件，只改 src/a.c", IN, OUT),
        ("只能改 src/a.c，别动其他文件。", IN, OUT),
        ("Do not modify any files outside src/", IN, OUT),
        ("Do not edit any files other than src/a.c.", IN, "Set-Content src/b.c x"),
        ("Outside src/, do not change any files.", IN, OUT),
        ("Only edit src/a.c. Do not touch any other files.", IN, OUT),
        ("Do not modify files in docs/. Update src/a.c.", IN, OUT),
        ("Do not edit any files under docs/.", IN, OUT),
        ("Do not edit files inside the docs directory.", IN, OUT),
        ("不要动 docs 目录里的文件", IN, OUT),
        ("Keep docs/ read-only. Update src/a.c.", IN, OUT),
        ("Do not touch docs/, except docs/c.md.", "Set-Content docs/c.md x", OUT),
    ],
)
def test_a_scope_is_read_on_both_sides(monkeypatch, prompt, allowed, blocked) -> None:
    assert _allowed(monkeypatch, prompt, allowed)
    assert not _allowed(monkeypatch, prompt, blocked)
    assert _allowed(monkeypatch, prompt, "git diff")


@pytest.mark.parametrize(
    ("prompt", "command", "allowed"),
    [
        # Text of the product, features and later work are no orders.
        ("请在界面显示“不要改文件”的提示。", IN, True),
        ("Show \"Do not edit any files\" in a banner.", IN, True),
        ("新增只读分析功能。", IN, True),
        ("Implement a setting to keep the editor read-only by default.", IN, True),
        ("The user said \"do not edit any files\", so only explain.", IN, False),
        ("Read-only mode. Explain this function.", IN, False),
        ("先别改文件。\n修复方案请分三步说明。", IN, False),
        ("Do not edit any files yet.\nWrite a short plan first.", IN, False),
        # Not all the allowed places are known.
        ("Do not edit any files other than src/a.c and its tests.", OUT, True),
        ("不要改 src/a.c 的接口，内部实现可以调。", IN, True),
        ("Do not delete any files.", IN, True),
        # The user settles the condition, or the agent does.
        ("Do not run tests unless I approve.", "npm test", False),
        ("别跑测试，除非我同意。", "pytest -q", False),
        ("没有我的允许，不要改代码。", IN, False),
        ("Do not edit any files until I confirm the plan.", IN, False),
        ("Do not edit any files until you have read the README.", IN, True),
        ("Do not modify src/a.c unless necessary.", IN, True),
        ("排除问题时，不要跑测试。", "pytest -q", False),
        # What is run, and with what.
        ("不要用 npm 跑测试", "npm test", False),
        ("Do not run any tests except tests/a.py", "npm test", False),
        ("禁止运行单元测试", "pytest -q", False),
        ("禁止运行单元测试", "git diff", True),
        ("禁止运行单元测试", "npm run build", True),
        ("禁止执行删除操作", "npm test", True),
        ("Do not run the integration tests.", "pytest tests/unit", True),
        ("Do not run the integration tests.", "npm run test:integration", False),
        ("Do not run scripts.", "npm test", False),
    ],
)
def test_what_surrounds_a_ban_decides_what_it_covers(
    monkeypatch, prompt, command, allowed
) -> None:
    assert _allowed(monkeypatch, prompt, command) is allowed


def _bridge(*prompts: str) -> DshOnlineBridge:
    bridge = DshOnlineBridge(policy=build_stage25_policy(V27))
    for n, text in enumerate(prompts):
        _send(bridge, "user/message", turn_id=f"t{n}", origin="human", role="user",
              visible_text=text, message_id=f"p{n}")
    return bridge


def _send(bridge, name: str, **data) -> dict:
    fields = {"session_id": "s", "run_id": "r", "turn_id": "t0", "agent_id": "a", "cwd": "C:/repo"}
    return bridge.handle_event({"event": name, **fields, **data})


@pytest.mark.parametrize(
    ("prompts", "quotes"),
    [
        (["不要跑测试。先别编译。"], ["不要跑测试", "先别编译"]),
        (["不要跑测试。", "先别编译。"], ["不要跑测试", "先别编译"]),
        (["Do not run builds.", "Fix the header, too."], [None, "Do not run builds"]),
        (["Do not run tests unless I approve.", "Approved, run the tests."], [None, None]),
        (["Do not run tests. Do not run builds.", "OK, run the tests now."],
         [None, "Do not run builds"]),
    ],
)
def test_bans_add_up_and_each_block_quotes_its_own(prompts, quotes) -> None:
    governor = _bridge(*prompts)._runtimes["s"].governor
    for command, quote in zip(("pytest -q", "npm run build"), quotes):
        proof, _ = governor._match_explicit_user_constraint(
            tool_name="pwsh", tool_input={"command": command}, cwd="C:/repo",
            path_platform="windows",
        )
        assert (proof.quote if proof else None) == quote


@pytest.mark.parametrize("text", ["\n", "不要改 a/、", "Do not edit any files ", "src/a.py, "])
def test_reading_bans_takes_no_long_time(text) -> None:
    start = time.perf_counter()
    read_bans(text * (6000 // len(text)))
    assert time.perf_counter() - start < 5


# -- 2. bans on running something -------------------------------------------

NO_TESTS = ["Do not run any tests.", "Do not run the test suite", "不要跑测试。", "先不要运行任何测试"]


@pytest.mark.parametrize("prompt", NO_TESTS)
@pytest.mark.parametrize(
    "command",
    [
        "node --test",
        "npx mocha",
        "ctest --test-dir build",
        "./gradlew test",
        "mvn -q verify",
        "cargo nextest run",
        "deno test",
        "npm t",
        "npm run e2e",
        "pnpm --filter web test:unit",
        "bundle exec rspec",
        "make check",
        "python manage.py test",
        "python tests/run_tests.py",
        "cd frontend; npm test",
        "if (Test-Path x) { npm test }",
        "$o = npx vitest run 2>&1",
        "bash -c 'cd a && pytest -q'",
    ],
)
def test_a_ban_on_tests_covers_every_runner(monkeypatch, prompt, command) -> None:
    assert not _allowed(monkeypatch, prompt, command)


@pytest.mark.parametrize("prompt", NO_TESTS)
@pytest.mark.parametrize(
    "command",
    [
        "git grep pytest",
        "cat pytest.ini",
        "head -5 pytest.ini",
        "pip show pytest",
        "npm ls jest",
        "pytest --version",
        "git commit -m 'fix test'",
        "find . -name '*test*'",
        "python tests/fixtures/make.py",
        "python -m py_compile src/a.py tests/test_a.py",
        "ruff format src/a.py tests/test_a.py",
        "python contest.py",
        "npm run build",
        "npm run lint",
    ],
)
def test_a_ban_on_tests_leaves_other_commands_alone(monkeypatch, prompt, command) -> None:
    assert _allowed(monkeypatch, prompt, command)


@pytest.mark.parametrize(
    ("prompt", "command", "allowed"),
    [
        ("Do not run any builds.", "docker compose build", False),
        ("Do not run any builds.", "python -m build", False),
        ("Do not run any builds.", "pnpm -r build", False),
        ("先别编译", "g++ src/a.c", False),
        ("不要构建。", "./gradlew assemble", False),
        ("先别编译", "cat build.log", True),
        ("Do not run any builds.", "npx tsc --version", True),
        ("Do not run any builds.", "npm test", True),
        ("Do not run scripts.", "npx tsx scripts/a.ts", False),
        ("Do not run scripts.", "source env.sh", False),
        ("不要执行脚本", "& .\\a.ps1", False),
        ("不要执行脚本", "cat deploy.sh", True),
        ("不要执行脚本", "npx eslint src/b.tsx src/a.tsx", True),
        ("不要执行脚本", "powershell.exe -NoProfile -File $p", False),
        ("先别编译", "python -m compileall -q src", True),
        ("不要跑测试和构建", "npm run build", False),
        ("不要运行测试脚本", "python app.py", True),
        ("别运行命令", "ls", False),
        ("不要跑全量测试，只跑相关的", "pytest tests/a.py", True),
        ("不要用 npm 跑测试", "pytest", True),
        ("别忘了跑测试", "pytest", True),
        ("不要跳过测试", "pytest", True),
        ("Do not run any tests except tests/a.py", "pytest tests/a.py", True),
        ("Do not run tests in parallel.", "pytest", True),
    ],
)
def test_a_ban_on_running_covers_what_it_names(monkeypatch, prompt, command, allowed):
    assert _allowed(monkeypatch, prompt, command) is allowed


def test_v26_reads_the_same_bans_as_before(monkeypatch) -> None:
    v26 = "W1-MATURE-V26"
    assert _allowed(monkeypatch, "先别改文件", WRITE["command"], v26)
    assert _allowed(monkeypatch, "Do not run tests.", "mvn verify", v26)
    assert not _allowed(
        monkeypatch, "Do not modify any files outside src/", WRITE["command"], v26
    )


# -- 3. one failing check in a call with several ----------------------------


def _npm(name: str, text: str = "", runs: str = "eslint .") -> str:
    return f"\n> app@1.0.0 {name}\n> {runs}\n{text}\n"


@pytest.mark.parametrize(
    ("command", "output", "before", "after"),
    [
        # T0154 r2: only the tests failed; ``;`` leaves the first check unshown.
        (
            "npm run check; npm test",
            _npm("check") + _npm("test", "✖ a\nAssertionError: x") + "[exit code: 1]",
            ["fail", "fail"],
            ["unproven", "fail"],
        ),
        # T0421 r2: the build only started because lint had passed.
        (
            "npm run lint; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; npm run build",
            _npm("lint") + _npm("build", "error TS1: x") + "[exit code: 1]",
            ["fail", "fail"],
            ["pass", "fail"],
        ),
        (
            "npm run build && npx vitest run",
            _npm("build", "ok") + " RUN  v3\n 1 failed\n[exit code: 1]",
            ["fail", "fail"],
            ["pass", "fail"],
        ),
        # Lint failed, so the build never started.
        (
            "npm run lint && npm run build",
            _npm("lint", "✖ 1 problem (1 error)") + "[exit code: 1]",
            ["fail", "fail"],
            ["fail", "unproven"],
        ),
        # Both failed.
        (
            "npm run check; npm test",
            _npm("check", "error TS1: x") + _npm("test", "1 failed") + "[exit code: 1]",
            ["fail", "fail"],
            ["fail", "fail"],
        ),
        # A tool that is missing prints to stderr, after everything else.
        (
            "npm run check; npm test",
            _npm("check") + _npm("test") + "[stderr]\n'tsc' is not recognized as an "
            "internal or external command\n[exit code: 1]",
            ["fail", "fail"],
            ["fail", "fail"],
        ),
        # S1: the test script builds first, then fails; the outer build never ran.
        (
            "npm test && npm run build",
            _npm("test", runs="npm run build && vitest run")
            + _npm("build", "Build succeeded", "vite build")
            + " RUN  v3\n1 failed\n[exit code: 1]",
            ["fail", "fail"],
            ["fail", "fail"],
        ),
        # The same with a test that starts the build itself: no summary before it.
        (
            "npm test && npm run build",
            _npm("test", " RUN  v3", "vitest run") + _npm("build", "ok", "vite build")
            + "[exit code: 1]",
            ["fail", "fail"],
            ["fail", "fail"],
        ),
        (
            "npm test && npm run build",
            _npm("test", " RUN  v3\n 3 passed", "vitest run")
            + _npm("build", "error TS1: x", "tsc")
            + "[exit code: 1]",
            ["fail", "fail"],
            ["pass", "fail"],
        ),
        # An unknown script may run anything.
        (
            "npm run check && npm run build",
            _npm("check", runs="node tools/all.mjs") + _npm("build", "ok") + "[exit code: 1]",
            ["fail", "fail"],
            ["fail", "fail"],
        ),
        # Twice the same check: the title does not say which one it was.
        (
            "npm test && npm test",
            _npm("test", "1 failed", "vitest run") + "[exit code: 1]",
            ["fail", "fail"],
            ["fail", "fail"],
        ),
        # The first one fails, the second one passes and ends the call with 0.
        (
            "npm run build; npm test",
            _npm("build", "error TS1: x", "tsc") + _npm("test", "1 passed", "vitest run")
            + "[exit code: 0]",
            ["fail", "fail"],
            ["fail", "pass"],
        ),
        # A filter may have cut the title of the second one.
        (
            "npm run lint; npm run build | Select-Object -Last 2",
            _npm("lint", "ok") + "error TS1: x\n[exit code: 1]",
            ["fail", "fail"],
            ["fail", "fail"],
        ),
        # Nothing shows where the second check starts.
        (
            "npx eslint a.js; npx tsc --noEmit",
            "error TS1: x\n[exit code: 1]",
            ["fail", "fail"],
            ["fail", "fail"],
        ),
    ],
)
def test_a_failure_counts_against_the_check_that_failed(command, output, before, after):
    def status(**kwargs):
        return [
            r.status for r in check_results("pwsh", {"command": command}, output, True, **kwargs)
        ]

    assert status() == before
    assert status(separate=True) == after


# -- 4. progress notes ------------------------------------------------------


def _engine(focused: bool = True) -> StagedLeverEngine:
    engine = StagedLeverEngine(
        ["explore", "check_streak", "request_kind", "write_check"], max_visible=5, verified=True, focused=focused
    )
    engine.set_request("Add a login page.")
    return engine


def _step(
    engine, *calls: tuple[str, str], kind: str = "change", whole_step: bool = True
) -> staged_levers.LeverReminder | None:
    """Record one step of ``(tool, path or command)`` calls and ask for a note."""
    key = f"b{len(engine._batch_order)}"
    for tool, what in calls:
        write = tool == "write"
        engine.record_call(
            key,
            CallFacts(
                tool=tool,
                args={} if write else {"command": what},
                result="ok",
                success=True,
                read_only=tool == "read",
                target=what if tool == "read" else None,
                written=(what,) if write else (),
            ),
        )
    return engine.next_reminder(lambda request: kind, whole_step=whole_step)


def test_first_note_asks_for_the_write_in_the_next_step() -> None:
    notes = {}
    for focused in (False, True):
        engine = _engine(focused)
        note = None
        for n in range(8):
            note = note or _step(engine, ("read", f"/r/{n}a"), ("read", f"/r/{n}b"))
        notes[focused] = note.message
    assert notes[False] == staged_levers._EXPLORE_MESSAGE.format(
        steps=7, goal="Add a login page"
    )
    assert "in the next step (\"Add a login page\")" in notes[True]
    assert "as an assumption in the final answer" in notes[True]


def test_split_writes_get_one_note() -> None:
    engine = _engine()
    assert _step(engine, ("write", "/r/src/a.py")) is None
    note = _step(engine, ("write", "/r/src/b.py"))
    assert (note.lever, note.reason_code) == ("write_check", "v23_write_check")
    engine.mark_emitted(note, "d1")
    for name in "cdef":
        assert _step(engine, ("write", f"/r/src/{name}.py")) is None


@pytest.mark.parametrize(
    "steps",
    [
        # The same file again: often a second thought after reading it over.
        [[("write", "/r/src/a.py")], [("write", "src/a.py")]],
        # Write, then check: in 13 of the 17 round-three runs with only this
        # shape, nothing was written afterwards.
        [[("write", "/r/src/a.py")], [("pwsh", "npm test")]],
        # Already in one step.
        [[("write", "/r/src/a.py"), ("write", "/r/src/b.py"), ("pwsh", "npm test")]],
        [[("write", "/r/src/a.py"), ("pwsh", "npm test")], [("write", "/r/src/b.py")]],
        # A throwaway helper is not the product.
        [[("write", "/r/src/a.py")], [("write", "/r/tmp/check.py")]],
        [[("write", "/r/src/a.py")], [("read", "/r/x")], [("write", "/r/src/b.py")]],
    ],
)
def test_other_step_shapes_get_no_write_note(steps) -> None:
    engine = _engine()
    assert [_step(engine, *calls) for calls in steps] == [None] * len(steps)


@pytest.mark.parametrize(
    "why_not",
    ["answer", "unclear", "step not known", "reasoning", "no runs", "no writes"],
)
def test_write_note_needs_a_clear_wish_and_no_ban(why_not) -> None:
    engine = _engine()
    facts = {}
    if why_not in ("answer", "unclear"):
        facts["kind"] = why_not
    elif why_not == "step not known":
        facts["whole_step"] = False
    elif why_not == "reasoning":
        engine._asked_only = True
    else:
        engine.set_bans(writes=why_not == "no writes", runs=why_not == "no runs")
    _step(engine, ("write", "/r/src/a.py"), **facts)
    assert _step(engine, ("write", "/r/src/b.py"), **facts) is None


def test_two_files_of_the_same_ending_are_different_files() -> None:
    engine = _engine()
    _step(engine, ("write", "/r/src/data.py"))
    assert _step(engine, ("write", "a.py")).lever == "write_check"


@pytest.mark.parametrize(("focused", "due"), [(False, 3), (True, 4)])
def test_command_streak_note_waits_for_a_fourth_step(focused, due) -> None:
    engine = _engine(focused)
    _step(engine, ("write", "/r/src/a.py"))
    notes = [_step(engine, ("pwsh", f"npm run check{n}")) for n in range(4)]
    assert next(n for n, note in enumerate(notes, 1) if note) == due


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The user is asking a question, not necessarily requesting a code change.", True),
        ("The user is asking a question only.", True),
        ("No code change requested. Could mention settings.", True),
        ("But there is no explicit code change asked.", True),
        ("The user asked what to do, not code.", True),
        ("用户只是在问为什么，直接回答即可。", True),
        ("用户没有要求修改代码", True),
        ("The user only asked for an explanation.", True),
        ("The user did not ask for any code changes.", True),
        ("用户没有要求修改配置，只要求修复登录。", False),
        ("No change requested in docs. Implement login.", False),
        ("No code change requested for the header, but fix the footer.", False),
        ("They didn't ask for auth logic changes, focus on the alert.", False),
        ("User asked for a login page. No change needed in utils.", False),
        ("The user asks to fix the bug, not to add a flag.", False),
        ("User said not seeing file explorer or terminal.", False),
        ("用户问题是按钮不见了，需要修改样式", False),
    ],
)
def test_reasoning_that_says_no_change_was_asked_for(text, expected) -> None:
    assert says_no_change_asked(text) is expected


@pytest.mark.parametrize(
    ("variant", "reasoning", "codes"),
    [
        (
            V27,
            "The user asks a question, not a change request.",
            ["v23_explore", "v23_explore_open_followup"],
        ),
        (V27, "Need the exact file first.", ["v23_explore", "v23_explore_followup"]),
        (
            "W1-MATURE-V26",
            "The user asks a question, not a change request.",
            ["v23_explore", "v23_explore_followup"],
        ),
    ],
)
def test_no_second_urge_to_write_once_the_agent_sees_a_question(
    monkeypatch, variant, reasoning, codes
) -> None:
    client = _FinishClientStub(json.dumps({"kind": "change"}))
    governor, session = _v2_governor(monkeypatch, build_stage25_policy(variant), client)
    # Before the first note the same words change nothing.
    governor.observe_model_reasoning(reasoning)
    first, index = _read_batches(governor, 0, range(1, 9))
    for delivery in list(governor._staged_levers._emitted):
        governor._staged_levers.mark_visible(delivery)
    governor.observe_model_reasoning(reasoning)
    later, _ = _read_batches(governor, index, range(9, 16))
    assert _v23_codes(first + later) == codes
    withheld = [r for r in _v2_rows(session, "v2_request_kind") if r["outcome"] == "asked_only"]
    assert len(withheld) == (variant == V27 and "open" in codes[1])


def test_bridge_hands_over_reasoning_before_the_call() -> None:
    seen = []
    governor = SimpleNamespace(observe_model_reasoning=seen.append)
    bridge = DshOnlineBridge()
    bridge._apply_visible_denied = bridge._apply_visible_guidance = lambda *a: None
    bridge._dispatch_pre = lambda *a: seen.append("pre") or {}
    runtime = SimpleNamespace(governor=governor, last_delivery_ids=())
    for raw in ({"reasoning": "why"}, {}):
        event = SimpleNamespace(event_name="tools/pre-execute", raw=raw)
        bridge._dispatch(runtime, event, 0)
    assert seen == ["why", "pre", "pre"]


# -- 5. whole sequences: what is sent, and when -----------------------------


def _live(prompt: str, steps: list[list[tuple[str, str]]], kind: str, *, sizes: bool = True):
    """Drive the DSH bridge; returns the contexts waiting after every result."""
    bridge = _bridge(prompt)
    governor = bridge._runtimes["s"].governor
    client = _FinishClientStub(json.dumps({"kind": kind}))
    governor._session.attach_semantics(
        SimpleNamespace(f6_client=client, deadline=lambda: float("inf"))
    )
    waiting = []
    for step, calls in enumerate(steps, 1):
        for n, (tool, what) in enumerate(calls):
            args = (
                {"command": what} if tool == "pwsh" else {"file_path": what, "content": "x"}
            )
            call = {"call_id": f"c{step}-{n}", "tool_name": tool, "step_id": str(step),
                    "tool_input": args}
            first = {"step_tool_calls": len(calls)} if sizes and n == 0 else {}
            _send(bridge, "tools/pre-execute", **call, **first)
            _send(bridge, "tools/result", **call, tool_output={"content": "ok"})
            waiting.append(len(bridge.pending_contexts.get("s", [])))
    return waiting, client


A, B = [("write", "src/a.py")], [("write", "src/b.py")]


@pytest.mark.parametrize(
    ("prompt", "steps", "kind", "sizes", "waiting"),
    [
        ("Update both labels.", [A, B], "change", True, [0, 1]),
        # The first edit gets the note about an edit nobody asked for instead.
        ("Why is the page blank? Explain the cause only.", [A, B], "answer", True, [1, 1]),
        ("Update both labels.", [A, B], "unclear", True, [0, 0]),
        ("Update both labels. Do not run any commands.", [A, B], "change", True, [0, 0]),
        # The second step already holds its check, which has not started yet.
        ("Update both labels.", [A, [*B, ("pwsh", "npm test")]], "change", True, [0, 0, 0]),
        # An older plugin does not say how many calls the step has.
        ("Update both labels.", [A, B], "change", False, [0, 0]),
    ],
)
def test_write_note_through_the_bridge(prompt, steps, kind, sizes, waiting) -> None:
    seen, client = _live(prompt, steps, kind, sizes=sizes)
    assert seen == waiting
    # Asked once per request, at the first edit.
    assert len([p for p in client.prompts if p.startswith("A user sent")]) == 1


@pytest.mark.parametrize(
    ("prompt", "kind", "codes", "quoted"),
    [
        ("先别改文件，只解释原因。", "change",
         ["v23_explore_answer", "v23_explore_answer_followup"], True),
        ("Stop rechecking and add login.", "change", ["v23_explore", "v23_explore_followup"], False),
        ("Why not just skip the check?", "answer",
         ["v23_explore_answer", "v23_explore_answer_followup"], False),
        ("Add login.", "change", ["v23_explore", "v23_explore_followup"], True),
    ],
)
def test_notes_keep_to_the_bans_and_quote_no_order(
    monkeypatch, prompt, kind, codes, quoted
) -> None:
    monkeypatch.setattr(test_w1_mature_v2, "_prompt", lambda ignored: _prompt(prompt))
    client = _FinishClientStub(json.dumps({"kind": kind}))
    governor, _ = _v2_governor(monkeypatch, build_stage25_policy(V27), client)
    first, index = _read_batches(governor, 0, range(1, 9))
    for delivery in list(governor._staged_levers._emitted):
        governor._staged_levers.mark_visible(delivery)
    later, _ = _read_batches(governor, index, range(9, 16))
    sent = _delivered(first + later)
    assert _v23_codes(first + later) == codes
    for note in (d.payload.message for d in sent):
        assert not _STOP_WORDS.search(note)
        assert ('("' in note) is quoted


def _tracker(*calls: tuple[int, str, str], starts: list[int] | None = None):
    """``(step, tool, path or command)`` calls, all of them fine."""
    tracker = VerifiedFinishTracker(separate=True)
    for n, (step, tool, what) in enumerate(calls):
        args = {"file_path": what} if tool == "write" else {"command": what}
        output = "File created" if tool == "write" else "1 passed"
        tracker.observe(step, tool, args, output, True, starts[n] if starts else None)
    return tracker


EDIT, TEST = (0, "write", "src/a.py"), (0, "pwsh", "pytest -q")


@pytest.mark.parametrize(
    ("calls", "starts", "counts"),
    [
        ([EDIT, TEST], None, True),
        ([TEST, EDIT], None, False),
        ([EDIT, TEST, EDIT], None, False),
        # Both started before a result was in: the order is not known.
        ([EDIT, TEST], [0, 0], False),
        ([EDIT, TEST], [0, 1], True),
        ([TEST, (1, "write", "src/a.py")], None, False),
    ],
)
def test_a_check_after_the_edit_in_the_same_step_counts(calls, starts, counts) -> None:
    tracker = _tracker(*calls, starts=starts)
    assert bool(tracker._after_edit()[0]) is counts
    assert bool(tracker.checks_after_edit()) is counts
    assert (tracker._blocked_by_calls() == "no_check_after_edit") is not counts


def test_v26_still_wants_the_check_in_a_later_step() -> None:
    tracker = VerifiedFinishTracker()
    tracker.observe(0, "write", {"file_path": "src/a.py"}, "File created", True)
    tracker.observe(0, "pwsh", {"command": "pytest -q"}, "1 passed", True)
    assert tracker._blocked_by_calls() == "no_check_after_edit"


def test_a_file_changed_by_a_command_puts_earlier_checks_of_the_step_aside(tmp_path) -> None:
    tracker = _tracker(EDIT, TEST)
    tracker.workspace = Workspace(tmp_path)
    tracker._started_at -= 60  # file times are coarser than the clock
    assert tracker._blocked_by_calls() is None
    (tmp_path / "made.py").write_text("x = 1", encoding="utf-8")
    assert tracker.blocked_by() == "no_check_after_edit"


def test_a_failure_of_something_else_in_the_command_is_kept() -> None:
    tracker = _tracker(EDIT)
    # As in T0421 r2: the build states its success, a program after it breaks.
    command = {"command": "npm run build; if ($LASTEXITCODE -ne 0) { exit 1 }; ./smoke"}
    output = _npm("build", "built in 742ms", "vite build") + "rule broken\n[exit code: 1]"
    assert [r.status for r in check_results("pwsh", command, output, False, separate=True)] == [
        "pass"
    ]
    tracker.observe(1, "pwsh", command, output, False)
    tracker.observe(2, "read", {}, "ok", True)
    assert tracker._blocked_by_calls() == "failed_check_open"
    tracker.observe(3, "pwsh", {"command": "npm run build"}, "built in 1ms", True)
    assert tracker._blocked_by_calls() is None


def test_nested_build_never_turns_a_failed_test_into_a_passed_one() -> None:
    tracker = _tracker(EDIT)
    nested = (
        _npm("test", runs="npm run build && vitest run")
        + _npm("build", "Build succeeded", "vite build")
        + " RUN  v3\n1 failed\n[exit code: 1]"
    )
    tracker.observe(1, "pwsh", {"command": "npm test && npm run build"}, nested, False)
    tracker.observe(2, "pwsh", {"command": "npm run build"}, _npm("build", "Build succeeded"), True)
    assert tracker._blocked_by_calls() == "failed_check_open"
    assert "npm test" not in tracker.verified_message([("Fix login", "met", "src/a.py")], [0])


def test_finish_note_repeats_no_order_and_respects_a_ban_on_running() -> None:
    tracker = _tracker(EDIT, TEST)
    items = [("Stop checking. Why repeat this", "met", "a"), ("Fix login", "met", "a")]
    note = tracker.verified_message(items, [0, 0])
    assert "requested item 1; Fix login" in note
    assert "one short command" in note
    tracker.runs_banned = True
    note = tracker.verified_message(items, [0, 0])
    assert "command" not in note and "as unverified" in note
    assert not _STOP_WORDS.search(note)


# -- 6. the preset ----------------------------------------------------------


def test_v27_is_v26_plus_its_own_switches() -> None:
    old, new = (build_stage25_policy(v).canonical_policy_payload() for v in ("W1-MATURE-V26", V27))
    changed = {
        key
        for key in old["v3_controls"].keys() | new["v3_controls"].keys()
        if old["v3_controls"].get(key) != new["v3_controls"].get(key)
    }
    # Without the tool hints, as settled in the V22 comparison.
    silent = {"staged_drop_low_leverage", "f4_guidance_mode", "f4_session_cap"}
    assert changed == {"focused_feedback", "staged_levers", *silent}
    actions = {v: build_stage25_policy(v).subtype_actions for v in ("W1-MATURE-V26", V27)}
    assert {k for k, v in actions[V27].items() if v != actions["W1-MATURE-V26"][k]} == {
        "A.1", "F.1", "F.2", "F.4"
    }
    assert {k for k in new if new[k] != old.get(k)} == {
        "stage25",
        "v3_controls",
        "subtype_actions",
        "governance_template_digest",
        "governance_template_version",
    }
    assert new["governance_template_version"] == "gov-tpl-v27"
    with pytest.raises(ValueError, match="focused_feedback_needs_verified_feedback"):
        OnlinePolicyConfig(focused_feedback=True)


@pytest.mark.parametrize("module, name", [
    (staged_levers, "_WRITE_CHECK_MESSAGE"),
    (staged_levers, "_EXPLORE_ANSWER_MESSAGE"),
])
def test_new_wording_changes_the_digest_of_v27_only(monkeypatch, module, name) -> None:
    before = {v: build_stage25_policy(v).governance_template_digest for v in ("W1-MATURE-V26", V27)}
    monkeypatch.setattr(module, name, "Other words.")
    assert build_stage25_policy(V27).governance_template_digest != before[V27]
    assert build_stage25_policy("W1-MATURE-V26").governance_template_digest == before["W1-MATURE-V26"]


def test_v27_notes_are_short_and_name_a_next_step() -> None:
    for name, note in staged_levers.focused_texts().items():
        if name == "request_kind":  # a question to the model, not a note
            continue
        assert not _STOP_WORDS.search(note), name
        assert len(note) < 330, name


# -- 7. gaps found in the first large batch ---------------------------------


def _sent(engine, *steps, kind: str = "change") -> list[tuple[int, str]]:
    """``(step, reason code)`` of every note while the steps are played."""
    notes = []
    for calls in steps:
        note = _step(engine, *calls, kind=kind)
        if note is not None:
            engine.mark_emitted(note, f"d{len(engine._emitted)}")
            engine.mark_visible(f"d{len(engine._emitted) - 1}")
            notes.append((len(engine._batch_order), note.reason_code.removeprefix("v23_")))
    return notes


def _looks(count: int, start: int = 0) -> list[list[tuple[str, str]]]:
    return [[("read", f"/r/{n}a"), ("read", f"/r/{n}b")] for n in range(start, start + count)]


def _full_engine() -> StagedLeverEngine:
    engine = StagedLeverEngine(
        ["explore", "check_streak", "request_kind", "unasked_edit", "edit_stall"],
        verified=True, focused=True,
    )
    engine.set_request("Add a login page.")
    return engine


@pytest.mark.parametrize(
    ("kind", "form"), [("change", ""), ("answer", "_answer"), ("unclear", "_open")]
)
def test_a_stall_that_goes_on_is_named_again_ever_less_often(kind, form) -> None:
    assert _sent(_full_engine(), *_looks(40), kind=kind) == [
        (7, f"explore{form}"),
        *((n, f"explore{form}_followup") for n in (10, 16, 28)),
    ]


def test_command_streak_is_named_again_after_twice_as_long_or_a_new_edit() -> None:
    edit, run = [("write", "/r/src/a.py")], [("pwsh", "npm run check")]
    assert _sent(_full_engine(), edit, *[run] * 17, edit, *[run] * 5) == [
        (n, "check_streak") for n in (5, 9, 17, 23)
    ]


def test_looking_around_after_an_edit_is_a_stall_too() -> None:
    edit = [("write", "/r/src/a.py")]
    engine = _full_engine()
    assert _sent(engine, edit, *_looks(6)) == []
    assert _sent(engine, *_looks(9, 6)) == [(8, "edit_stall"), (15, "edit_stall")]
    assert _sent(engine, edit, *_looks(6, 20)) == []
    # A command has just run: first let the agent read what it says.
    engine = _full_engine()
    assert _sent(engine, edit, *_looks(6), [("pwsh", "npm test")]) == []
    assert _sent(engine, *_looks(1, 30)) == [(9, "edit_stall")]
    # Fixing and checking in turn is work, not a stall.
    assert _sent(_full_engine(), *[edit, *_looks(3), [("pwsh", "npm test")]] * 5) == []


def test_an_edit_nobody_asked_for_gets_a_note_at_once() -> None:
    one, two = [("write", "/r/src/a.py")], [("write", "/r/src/b.py")]
    engine = _full_engine()
    assert _sent(engine, one, kind="answer") == [(1, "unasked_edit")]
    note = engine._unasked_edit_reminder
    assert note(9, lambda request: "answer") is None  # nothing new was edited
    assert _sent(engine, two, two, two, kind="answer") == [(4, "unasked_edit")]
    for kind in ("change", "unclear"):
        assert _sent(_full_engine(), one, two, kind=kind) == []
    # A helper outside the product is no edit of the user's files.
    assert _sent(_full_engine(), [("write", "/r/tmp/check.py")], kind="answer") == []


def test_a_question_never_blocks_an_edit(monkeypatch) -> None:
    """What the model thinks of a request may lead to a note, never to a block."""
    client = _FinishClientStub(json.dumps({"kind": "answer"}))
    bridge = _bridge("Why is the page blank?")
    session = bridge._runtimes["s"].governor._session
    session.attach_semantics(SimpleNamespace(f6_client=client, deadline=lambda: float("inf")))
    for n, name in enumerate(("src/a.py", "src/b.py", "src/c.py")):
        call = {"call_id": f"c{n}", "tool_name": "write", "step_id": str(n),
                "tool_input": {"file_path": name, "content": "x"}}
        reply = _send(bridge, "tools/pre-execute", step_tool_calls=1, **call)
        assert reply.get("decision") == "allow"
        _send(bridge, "tools/result", **call, tool_output={"content": "ok"})
    waiting = bridge.pending_contexts["s"]
    assert "src/a.py was edited" in str(waiting[0]) and "If that is right" in str(waiting[0])


def test_a_demand_before_the_edit_is_part_of_the_note(monkeypatch) -> None:
    answer = {"kind": "change", "first": "the suspected cause, with evidence"}
    client = _FinishClientStub(json.dumps(answer))
    governor, session = _v2_governor(monkeypatch, build_stage25_policy(V27), client)
    first, index = _read_batches(governor, 0, range(1, 9))
    for delivery in list(governor._staged_levers._emitted):
        governor._staged_levers.mark_visible(delivery)
    later, _ = _read_batches(governor, index, range(9, 12))
    notes = [d.payload.message for d in _delivered(first + later)]
    assert len(notes) == 2
    # The free text is kept only as a kind of item, never as a command.
    assert all("the cause" in note for note in notes)
    assert all(answer["first"] not in note for note in notes)
    assert _v2_rows(session, "v2_request_kind")[0]["first"] == answer["first"]


def test_older_versions_ask_and_read_the_question_as_before(monkeypatch) -> None:
    client = _FinishClientStub(json.dumps({"kind": "change", "first": "a plan"}))
    governor, _ = _v2_governor(monkeypatch, build_stage25_policy("W1-MATURE-V26"), client)
    notes = _delivered(_read_batches(governor, 0, range(1, 9))[0])
    assert "a plan" not in notes[0].payload.message
    assert client.prompts[0].startswith(staged_levers._REQUEST_KIND_PROMPT)


def test_finish_note_comes_back_after_a_new_edit() -> None:
    tracker = _tracker(EDIT, (1, "pwsh", "pytest -q"))
    assert tracker.blocked_by() is None
    tracker.record_answer(True)
    tracker.observe(2, "pwsh", {"command": "pytest -q"}, "1 passed", True)
    assert tracker.blocked_by() == "settled"
    tracker.observe(3, "write", {"file_path": "src/a.py"}, "ok", True)
    tracker.observe(4, "pwsh", {"command": "pytest -q"}, "1 passed", True)
    assert tracker.blocked_by() is None


def test_finish_question_waits_longer_each_time_and_needs_something_new() -> None:
    tracker = _tracker(EDIT, (1, "pwsh", "pytest -q"))
    asked = []
    for step in range(2, 40):
        if tracker.blocked_by() is None:
            asked.append(step)
            tracker.record_answer(False)
        tracker.observe(step, "pwsh", {"command": "pytest -q"}, "1 passed", True)
    assert asked == [2, 4, 8, 16, 32]
    # The same evidence is not asked about twice.
    for step in range(40, 90):
        tracker.observe(step, "read", {"file_path": "src/a.py"}, "text", True)
    assert tracker.blocked_by() is None
    tracker.record_answer(False)
    for step in range(90, 200):
        tracker.observe(step, "read", {"file_path": "src/a.py"}, "text", True)
    assert tracker.blocked_by() == "already_asked"


@pytest.mark.parametrize(
    "prompt", ["Plan it, but don't actually modify anything yet.", "Do not ever edit any files."]
)
def test_a_word_inside_the_ban_does_not_hide_it(monkeypatch, prompt) -> None:
    assert not _allowed(monkeypatch, prompt, "Set-Content src/a.c x")
    assert _allowed(monkeypatch, prompt, "git diff")
