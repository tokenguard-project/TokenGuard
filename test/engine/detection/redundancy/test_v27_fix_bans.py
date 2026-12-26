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
