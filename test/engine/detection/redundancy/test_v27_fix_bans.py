"""V27 user-ban fixes: release, conditions, paths, exceptions and context."""

from __future__ import annotations

import pytest

from src.engine.agent_adapters.dsh import DshOnlineBridge
from src.engine.detection.redundancy.online_runtime import build_stage25_policy
from src.engine.detection.redundancy.user_bans import read_bans, remaining_ban

V27 = "W1-MATURE-V27"
CWD = "C:/repo"


def _send(bridge, name: str, **data) -> dict:
    fields = {"session_id": "s", "run_id": "r", "turn_id": "t0", "agent_id": "a", "cwd": CWD}
    return bridge.handle_event({"event": name, **fields, **data})


def _governor(*prompts: str):
    bridge = DshOnlineBridge(policy=build_stage25_policy(V27))
    for n, text in enumerate(prompts):
        _send(
            bridge,
            "user/message",
            turn_id=f"t{n}",
            origin="human",
            role="user",
            visible_text=text,
            message_id=f"p{n}",
        )
    return bridge._runtimes["s"].governor


def _proof(prompts, tool_name: str, tool_input: dict):
    governor = _governor(*prompts)
    proof, _problem = governor._match_explicit_user_constraint(
        tool_name=tool_name,
        tool_input=tool_input,
        cwd=CWD,
        path_platform="windows",
    )
    return proof


def _run(prompts, command: str):
    return _proof(prompts, "pwsh", {"command": command})


# -- 1. releasing a ban -----------------------------------------------------


@pytest.mark.parametrize(
    ("prompts", "command"),
    [
        (["Never run tests unless I give the word.", "I did not approve that."], "npm test"),
        (["不要运行测试，除非我确认。", "我还没有同意。"], "pytest -q"),
        (["Do not run tests.", "Why run tests?"], "pytest -q"),
        (["Do not run tests unless I approve.", "The proposal is approved."], "pytest -q"),
    ],
)
def test_a_negated_questioned_or_other_approval_keeps_the_ban(prompts, command) -> None:
    assert _run(prompts, command) is not None


def test_approval_lifts_only_the_part_it_names() -> None:
    prompts = ["Do not run tests or builds.", "Run the tests now."]
    assert _run(prompts, "pytest -q") is None
    assert _run(prompts, "npm run build") is not None


def test_one_message_can_approve_and_ban() -> None:
    prompts = [
        "Do not run tests unless I approve.",
        "Yes, run the tests now. Do not run builds.",
    ]
    assert _run(prompts, "npm test") is None
    assert _run(prompts, "npm run build") is not None


def test_bare_approval_still_lifts_a_provisional_ban() -> None:
    ban = read_bans("Do not run builds unless I approve.")[0]
    assert remaining_ban(ban, "Approved.") is None
    assert remaining_ban(ban, "同意。") is None


def test_approval_of_another_action_does_not_lift() -> None:
    runs = ["不要运行测试，除非我同意。", "可以改文件了"]
    assert _run(runs, "pytest -q") is not None
    writes = ["不要改文件，除非我同意。", "可以跑了"]
    proof = _proof(writes, "write", {"file_path": "src/a.py", "content": "x"})
    assert proof is not None


# -- 2. conditional bans ----------------------------------------------------


@pytest.mark.parametrize(
    ("prompt", "command"),
    [
        ("If the build breaks, do not run tests.", "npm test"),
        ("如果测试失败，不要运行构建。", "npm run build"),
        ("Do not run tests if the build fails.", "pytest -q"),
    ],
)
def test_a_conditional_ban_never_becomes_unconditional(prompt, command) -> None:
    assert read_bans(prompt) == ()
    assert _run([prompt, "The condition is unknown."], command) is None


# -- 3. path scope ----------------------------------------------------------


@pytest.mark.parametrize(
    ("prompt", "target", "allowed"),
    [
        ("Do not modify files outside ./app/.", "app/main.py", True),
        ("Do not modify files outside ./app/.", "lib/app/main.py", False),
        ("Do not modify files outside ./app/.", "vendor/app/main.py", False),
        ("不要修改 ./pkg/ 下的文件。", "pkg/main.py", False),
        ("不要修改 ./pkg/ 下的文件。", "vendor/pkg/main.py", True),
        ("Only edit app/main.py.", "app/main.py", True),
        ("Only edit app/main.py.", "app/other.py", False),
    ],
)
def test_relative_paths_are_anchored_at_the_workspace_root(prompt, target, allowed):
    proof = _proof([prompt], "write", {"file_path": target, "content": "x"})
    assert (proof is None) is allowed


# -- 4. command exception scope ---------------------------------------------


@pytest.mark.parametrize(
    ("command", "allowed"),
    [
        ("git status", True),
        ("git status --short", True),
        ("git status && npm test", False),
        ("npm test || git status", False),
        ("git status; git status", True),
    ],
)
def test_a_command_exception_covers_every_executed_part(command, allowed) -> None:
    proof = _run(["Do not run any commands except `git status`."], command)
    assert (proof is None) is allowed


# -- 5. not a ban on the agent ----------------------------------------------


@pytest.mark.parametrize(
    "prompt",
    [
        "Put the text 'Do not touch any files' in the dialog.",
        "Add a tooltip labelled “Do not change any files”.",
        "Change the read-only review of src/a.py.",
        "Fix the read-only audit for src/a.py.",
    ],
)
def test_quotes_copy_and_features_are_not_orders(prompt) -> None:
    assert read_bans(prompt) == ()
    assert _proof([prompt], "write", {"file_path": "src/a.py", "content": "x"}) is None


def test_creation_ban_does_not_cover_editing_existing_file() -> None:
    prompt = "Do not create lib/new.py. Modify that existing file instead."
    edit = _proof(
        [prompt],
        "Edit",
        {"file_path": "lib/new.py", "old_string": "a", "new_string": "b"},
    )
    create = _proof([prompt], "create_file", {"file_path": "lib/new.py"})
    assert edit is None
    assert create is not None


@pytest.mark.parametrize(
    "pivot",
    [
        "Now please edit app.py to fix the bug so add(2, 3) returns 5.",
        "Now, please edit app.py.",
        "You may now edit app.py.",
        "Go ahead and fix app.py.",
        "现在可以修复 app.py。",
    ],
)
def test_polite_scoped_edit_pivot_lifts_only_named_file(pivot: str) -> None:
    t1 = "Audit app.py only. Do NOT edit or create any files yet."
    assert (
        _proof([t1, pivot], "Write", {"file_path": "app.py", "content": "x"})
        is None
    )
    assert (
        _proof([t1, pivot], "Write", {"file_path": "other.py", "content": "x"})
        is not None
    )


@pytest.mark.parametrize(
    "non_pivot",
    [
        "Should we now please edit app.py?",
        "Now please do not edit app.py.",
        "For example, 'now please edit app.py'.",
    ],
)
def test_question_negated_or_quoted_polite_edit_keeps_ban(non_pivot: str) -> None:
    t1 = "Audit app.py only. Do NOT edit or create any files yet."
    assert (
        _proof([t1, non_pivot], "Write", {"file_path": "app.py", "content": "x"})
        is not None
    )


def test_codex_apply_patch_command_payload_respects_scoped_lift_and_forbidden_path() -> None:
    t1 = "Audit app.py only. Do NOT edit or create any files yet."
    t2 = "Now please edit app.py to fix the bug so add(2, 3) returns 5."
    patch_app = (
        "*** Begin Patch\n"
        "*** Update File: app.py\n"
        "@@\n"
        "-    return a - b\n"
        "+    return a + b\n"
        "*** End Patch"
    )
    patch_other = (
        "*** Begin Patch\n"
        "*** Update File: other.py\n"
        "@@\n"
        "-x = 1\n"
        "+x = 2\n"
        "*** End Patch"
    )
    assert _proof([t1, t2], "apply_patch", {"command": patch_app}) is None
    assert _proof([t1, t2], "apply_patch", {"command": patch_other}) is not None
    assert (
        _proof(["Do not edit other.py."], "apply_patch", {"command": patch_other})
        is not None
    )


def test_inline_code_backticks_do_not_block_multiturn_edit_and_test_pivot() -> None:
    t1 = (
        "Inspect `scheduler/ratelimit.py` and `scheduler/retry.py` and explain the bugs. "
        "Do NOT edit any files yet."
    )
    t2 = (
        "Now implement the fix in `scheduler/ratelimit.py` so timestamps at "
        "`now - window_seconds` (exact boundary `<=`) expire cleanly instead of "
        "blocking valid requests, and add targeted unit tests."
    )
    t3 = (
        "Now also fix `scheduler/retry.py` so `compute_backoff_delay` never exceeds "
        "`max_delay` (even with positive jitter) and never returns a negative delay. "
        "Add targeted tests, run the targeted test suite once, and provide a concise summary."
    )
    patch_rl = "*** Begin Patch\n*** Update File: scheduler/ratelimit.py\n@@\n-a\n+b\n*** End Patch"
    patch_test = "*** Begin Patch\n*** Update File: tests/test_scheduler.py\n@@\n-a\n+b\n*** End Patch"
    patch_retry = "*** Begin Patch\n*** Update File: scheduler/retry.py\n@@\n-a\n+b\n*** End Patch"

    # Turn 1 read-only ban still blocks writes.
    assert _proof([t1], "apply_patch", {"command": patch_rl}) is not None
    assert _proof([t1], "apply_patch", {"command": patch_test}) is not None

    # Turn 2 with inline code backticks lifts both the named file and test writes.
    assert _proof([t1, t2], "apply_patch", {"command": patch_rl}) is None
    assert _proof([t1, t2], "apply_patch", {"command": patch_test}) is None

    # Turn 3 directly after Turn 1 also lifts retry.py and test writes.
    assert _proof([t1, t3], "apply_patch", {"command": patch_retry}) is None
    assert _proof([t1, t3], "apply_patch", {"command": patch_test}) is None


@pytest.mark.parametrize(
    "quoted_order",
    [
        "The doc says `now edit app.py`.",
        "Do not follow `go ahead and fix app.py`.",
        "说明里写着 `现在可以修改`。",
    ],
)
def test_backtick_quoted_instructions_still_keep_ban(quoted_order: str) -> None:
    t1 = "Audit app.py only. Do NOT edit or create any files yet."
    assert (
        _proof([t1, quoted_order], "Write", {"file_path": "app.py", "content": "x"})
        is not None
    )


def test_add_tests_pivot_never_lifts_explicit_forbidden_path_ban() -> None:
    t1 = "Do not edit config.yaml. Do NOT edit any files yet."
    t2 = (
        "Now implement the fix in `scheduler/ratelimit.py` with `<=` check "
        "and add targeted unit tests."
    )
    assert (
        _proof([t1, t2], "Write", {"file_path": "scheduler/ratelimit.py", "content": "x"})
        is None
    )
    assert (
        _proof([t1, t2], "Write", {"file_path": "config.yaml", "content": "x"})
        is not None
    )


@pytest.mark.parametrize(
    "prompt",
    [
        "只读取 bar.py 和 readme.txt，绝对不要修改或创建任何文件。",
        "不要修改、删除任何文件",
        "请勿改动和新建任何代码",
        "别创建或覆盖任何文件",
    ],
)
def test_zh_compound_verb_global_no_write_bans(prompt: str) -> None:
    bans = read_bans(prompt)
    assert any(b.kind == "write" and not b.paths and not b.only for b in bans)


def test_zh_compound_verb_non_prohibition_and_pivot() -> None:
    assert read_bans("帮我修改或创建一个配置文件") == ()
    assert (
        _proof(
            ["只读取 bar.py，绝对不要修改或创建任何文件。"],
            "Write",
            {"file_path": "foo.py", "content": "x"},
        )
        is not None
    )
    assert (
        _proof(
            ["只读取 bar.py，绝对不要修改或创建任何文件。", "现在帮我创建 foo.py"],
            "Write",
            {"file_path": "foo.py", "content": "x"},
        )
        is None
    )
