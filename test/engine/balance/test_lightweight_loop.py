"""The lightweight 3-step loop and cross-host tool identity.

The identity tests pin the P1-5 aliases and the anti-merge rules; the loop
tests pin the 3-step chain, its delivered-deny ledger (P0-6), and the
unmanaged-topology degradation (P2-2).
"""

from __future__ import annotations

import os
import time
from dataclasses import replace

import pytest

from src.engine.balance.followup import (
    generic_tool_identity,
    same_tool_action,
    tool_path_key,
)
from src.engine.balance.lightweight_loop import (
    BalanceDecisionKind,
    LightweightBalanceLoop,
    TopologyProof,
    UnmanagedTopologyProvider,
)
from src.engine.balance.safety import (
    CandidateContract,
    SafetyState,
    evaluate_safety_rules,
)

SESSION = "session-1"
TURN = "turn-1"
REVISION = "rev-1"
CWD = "D:/work/task"
PATH = "D:/work/task/a.py"
POSIX_CWD = "/repo"
POSIX_PATH = "/repo/a.py"


def _identity(
    tool_name: str,
    tool_input: dict,
    *,
    cwd: str | None = CWD,
    path_platform: str | None = None,
):
    return generic_tool_identity(
        tool_name, tool_input, cwd=cwd, path_platform=path_platform
    )


def _evaluate(
    loop: LightweightBalanceLoop,
    attempt_id: str,
    *,
    tool_name: str = "Bash",
    tool_input: dict | None = None,
    cwd: str | None = CWD,
    turn_id: str = TURN,
    policy_revision: str = REVISION,
    path_platform: str | None = None,
    **kwargs,
):
    if tool_input is None:
        tool_input = {"command": "pytest -q"}
    return loop.evaluate_pre_block(
        session_id=SESSION,
        turn_id=turn_id,
        attempt_id=attempt_id,
        policy_revision=policy_revision,
        tool_name=tool_name,
        tool_input=tool_input,
        cwd=cwd,
        path_platform=path_platform,
        **kwargs,
    )


def _bind(
    loop: LightweightBalanceLoop,
    attempt_id: str,
    delivery_id: str,
    *,
    turn_id: str = TURN,
    policy_revision: str = REVISION,
) -> bool:
    return loop.bind_delivery(
        SESSION, turn_id, policy_revision, attempt_id, delivery_id
    )


def _confirm(
    loop: LightweightBalanceLoop,
    attempt_id: str,
    delivery_id: str,
    *,
    turn_id: str = TURN,
) -> bool:
    assert _bind(loop, attempt_id, delivery_id, turn_id=turn_id)
    return loop.confirm_deny_delivered(
        SESSION, turn_id, attempt_id, delivery_id
    )


# ---------------------------------------------------------------------------
# Cross-host aliases (P1-5 positives)
# ---------------------------------------------------------------------------


def test_shell_aliases_share_one_strict_identity() -> None:
    base = _identity("Bash", {"command": "pytest -q"})
    assert base is not None and base.operation == "shell"
    for alias in ("bash", "exec_command", "shell", "run_command"):
        other = _identity(alias, {"command": "pytest -q"})
        assert other is not None
        assert same_tool_action(base, other)
    supervised = _identity(
        "mcp__q_cleanup__supervised_execute", {"command": "pytest -q"}
    )
    assert supervised is not None
    assert same_tool_action(base, supervised)


def test_shell_alias_accepts_the_cmd_field() -> None:
    left = _identity("Bash", {"command": "pytest -q"})
    right = _identity("bash", {"cmd": "pytest -q"})
    assert left is not None and right is not None
    assert same_tool_action(left, right)


def test_read_aliases_share_one_identity() -> None:
    base = _identity("Read", {"file_path": PATH, "offset": 0, "limit": 20})
    assert base is not None and base.operation == "file_read"
    for alias in ("read", "read_file", "view_file"):
        other = _identity(alias, {"path": PATH, "offset": 0, "limit": 20})
        assert other is not None
        assert same_tool_action(base, other)


def test_edit_aliases_share_one_identity() -> None:
    payload = {"file_path": PATH, "old_string": "x", "new_string": "y"}
    base = _identity("Edit", payload)
    assert base is not None and base.operation == "file_edit"
    for alias in ("edit", "MultiEdit"):
        other = _identity(alias, dict(payload))
        assert other is not None
        assert same_tool_action(base, other)
    write = _identity("Write", {"file_path": PATH, "content": "hello"})
    assert write is not None
    assert same_tool_action(write, _identity("write", {"file_path": PATH, "content": "hello"}))


def test_content_search_aliases_share_one_identity() -> None:
    payload = {"pattern": "needle", "path": CWD, "output_mode": "content"}
    base = _identity("Grep", payload)
    assert base is not None and base.operation == "search"
    assert base.variant == "content_search"
    for alias in ("grep", "ripgrep", "search"):
        other = _identity(alias, dict(payload))
        assert other is not None
        assert same_tool_action(base, other)


def test_glob_aliases_share_one_identity() -> None:
    payload = {"pattern": "*.py", "path": CWD}
    base = _identity("Glob", payload)
    assert base is not None and base.operation == "search"
    assert base.variant == "path_glob"
    for alias in ("glob",):
        other = _identity(alias, dict(payload))
        assert other is not None
        assert same_tool_action(base, other)


def test_paths_normalise_separators_and_windows_case() -> None:
    assert tool_path_key(r"D:\work\task\a.py") == tool_path_key("D:/work/task/a.py")
    if os.name == "nt":
        assert tool_path_key("D:/Work/Task/a.py") == tool_path_key("D:/work/task/a.py")


# ---------------------------------------------------------------------------
# Identity anti-merge rules (P1-5 negatives)
# ---------------------------------------------------------------------------


def test_same_path_different_read_range_is_a_different_action() -> None:
    first = _identity("Read", {"file_path": PATH, "offset": 0, "limit": 20})
    second = _identity("Read", {"file_path": PATH, "offset": 20, "limit": 20})
    assert first is not None and second is not None
    assert first.canonical_key != second.canonical_key
    assert not same_tool_action(first, second)


def test_same_path_different_edit_patch_is_a_different_action() -> None:
    first = _identity(
        "Edit", {"file_path": PATH, "old_string": "x", "new_string": "y"}
    )
    second = _identity(
        "Edit", {"file_path": PATH, "old_string": "x", "new_string": "z"}
    )
    third = _identity(
        "Edit",
        {
            "file_path": PATH,
            "old_string": "x",
            "new_string": "y",
            "replace_all": True,
        },
    )
    assert first is not None and second is not None and third is not None
    assert not same_tool_action(first, second)
    assert not same_tool_action(first, third)


def test_different_mcp_servers_or_arguments_never_merge() -> None:
    left = _identity("mcp__filesystem__read", {"path": PATH})
    other_server = _identity("mcp__git__read", {"path": PATH})
    other_args = _identity("mcp__filesystem__read", {"path": "D:/work/other.py"})
    same = _identity("mcp__filesystem__read", {"path": PATH})
    assert left is not None
    assert other_server is not None and other_args is not None and same is not None
    assert left.canonical_key != other_server.canonical_key
    assert left.canonical_key != other_args.canonical_key
    assert left.canonical_key == same.canonical_key


def test_mcp_empty_arguments_are_legal_but_none_input_is_not() -> None:
    assert generic_tool_identity("mcp__filesystem__list", {}) is not None
    assert generic_tool_identity("mcp__filesystem__list", None) is None


def test_unknown_or_incomplete_input_has_no_identity() -> None:
    assert generic_tool_identity("Mystery", {"anything": 1}) is None
    assert generic_tool_identity("Bash", {}) is None
    assert generic_tool_identity("Read", {"offset": 1}) is None
    assert generic_tool_identity("Grep", {"path": CWD}) is None
    assert generic_tool_identity("Edit", {"file_path": PATH}) is None
    assert generic_tool_identity("Edit", None) is None


def test_shell_identity_requires_a_proven_launch_directory() -> None:
    left = _identity("Bash", {"command": "pytest -q"}, cwd=None)
    right = _identity("Bash", {"command": "pytest -q"}, cwd=None)
    assert left is not None and right is not None
    assert not same_tool_action(left, right)
    other_cwd = _identity("Bash", {"command": "pytest -q"}, cwd="D:/work/other")
    in_task = _identity("Bash", {"command": "pytest -q"}, cwd=CWD)
    assert other_cwd is not None and in_task is not None
    assert not same_tool_action(in_task, other_cwd)


def test_relative_paths_are_anchored_to_cwd() -> None:
    here = _identity("Read", {"file_path": "a.py"}, cwd=CWD)
    elsewhere = _identity("Read", {"file_path": "a.py"}, cwd="D:/work/other")
    assert here is not None and elsewhere is not None
    assert not same_tool_action(here, elsewhere)
    absolute = _identity("Read", {"file_path": PATH}, cwd="D:/work/other")
    assert absolute is not None
    assert same_tool_action(here, absolute)


def test_relative_path_without_a_base_has_no_identity() -> None:
    assert (
        _identity(
            "Read", {"file_path": "a.py"}, cwd=None, path_platform="posix"
        )
        is None
    )


def test_unknown_platform_never_proves_two_calls_are_the_same() -> None:
    assert (
        generic_tool_identity(
            "Read",
            {"file_path": POSIX_PATH},
            cwd=POSIX_CWD,
            path_platform="unknown",  # type: ignore[arg-type]
        )
        is None
    )
    assert (
        tool_path_key(POSIX_PATH, path_platform="unknown")  # type: ignore[arg-type]
        == ""
    )


# ---------------------------------------------------------------------------
# BA03: action identity is finer than "same tool family"
# ---------------------------------------------------------------------------


def test_grep_and_glob_with_one_pattern_are_different_actions() -> None:
    grep = _identity(
        "Grep",
        {"pattern": "needle", "path": POSIX_CWD},
        cwd=POSIX_CWD,
        path_platform="posix",
    )
    glob = _identity(
        "Glob",
        {"pattern": "needle", "path": POSIX_CWD},
        cwd=POSIX_CWD,
        path_platform="posix",
    )
    assert grep is not None and glob is not None
    assert grep.operation == glob.operation == "search"
    assert grep.variant == "content_search"
    assert glob.variant == "path_glob"
    assert not same_tool_action(grep, glob)


def test_grep_offsets_are_different_actions() -> None:
    first = _identity(
        "Grep",
        {"pattern": "needle", "path": POSIX_CWD, "offset": 0},
        cwd=POSIX_CWD,
        path_platform="posix",
    )
    second = _identity(
        "Grep",
        {"pattern": "needle", "path": POSIX_CWD, "offset": 100},
        cwd=POSIX_CWD,
        path_platform="posix",
    )
    assert first is not None and second is not None
    assert not same_tool_action(first, second)


def test_read_pages_1_and_2_are_different_actions() -> None:
    first = _identity(
        "Read",
        {"file_path": "/repo/a.pdf", "pages": "1"},
        cwd=POSIX_CWD,
        path_platform="posix",
    )
    second = _identity(
        "Read",
        {"file_path": "/repo/a.pdf", "pages": "2"},
        cwd=POSIX_CWD,
        path_platform="posix",
    )
    assert first is not None and second is not None
    assert not same_tool_action(first, second)


def test_read_limits_3_and_4_are_different_actions() -> None:
    first = _identity(
        "Read",
        {"file_path": POSIX_PATH, "limit": 3},
        cwd=POSIX_CWD,
        path_platform="posix",
    )
    second = _identity(
        "Read",
        {"file_path": POSIX_PATH, "limit": 4},
        cwd=POSIX_CWD,
        path_platform="posix",
    )
    assert first is not None and second is not None
    assert not same_tool_action(first, second)


def test_shell_workdir_is_the_launch_directory() -> None:
    first = _identity(
        "exec_command",
        {"command": "pwd", "workdir": "/x"},
        cwd=POSIX_CWD,
        path_platform="posix",
    )
    second = _identity(
        "exec_command",
        {"command": "pwd", "workdir": "/y"},
        cwd=POSIX_CWD,
        path_platform="posix",
    )
    assert first is not None and second is not None
    assert first.cwd == "/x"
    assert second.cwd == "/y"
    assert not same_tool_action(first, second)


def test_mcp_name_endpoint_keeps_business_server_argument() -> None:
    first = _identity(
        "mcp__db__query",
        {"server": "x"},
        cwd=POSIX_CWD,
        path_platform="posix",
    )
    second = _identity(
        "mcp__db__query",
        {"server": "y"},
        cwd=POSIX_CWD,
        path_platform="posix",
    )
    assert first is not None and second is not None
    assert first.variant == "mcp"
    assert not same_tool_action(first, second)


def test_mcp_argument_key_order_does_not_change_the_action() -> None:
    first = _identity(
        "mcp__db__query",
        {"table": "t", "filter": "f", "limit": 1},
        cwd=POSIX_CWD,
        path_platform="posix",
    )
    second = _identity(
        "mcp__db__query",
        {"limit": 1, "filter": "f", "table": "t"},
        cwd=POSIX_CWD,
        path_platform="posix",
    )
    assert first is not None and second is not None
    assert same_tool_action(first, second)


def test_cmd_and_command_aliases_share_one_action() -> None:
    left = _identity(
        "Bash", {"command": "pytest -q"}, cwd=POSIX_CWD, path_platform="posix"
    )
    right = _identity(
        "bash", {"cmd": "pytest -q"}, cwd=POSIX_CWD, path_platform="posix"
    )
    assert left is not None and right is not None
    assert same_tool_action(left, right)


def test_conflicting_command_aliases_are_unknown() -> None:
    assert (
        _identity(
            "Bash",
            {"command": "pytest -q", "cmd": "pytest -x"},
            cwd=POSIX_CWD,
            path_platform="posix",
        )
        is None
    )


def test_conflicting_path_aliases_are_unknown() -> None:
    assert (
        _identity(
            "Read",
            {"file_path": POSIX_PATH, "path": "/repo/b.py"},
            cwd=POSIX_CWD,
            path_platform="posix",
        )
        is None
    )


def test_equivalent_paths_in_the_same_directory_share_one_action() -> None:
    anchored = _identity(
        "Read",
        {"file_path": "a.py"},
        cwd=POSIX_CWD,
        path_platform="posix",
    )
    dotted = _identity(
        "Read",
        {"file_path": "/repo/./a.py"},
        cwd=POSIX_CWD,
        path_platform="posix",
    )
    absolute = _identity(
        "Read",
        {"file_path": POSIX_PATH},
        cwd="/elsewhere",
        path_platform="posix",
    )
    assert anchored is not None and dotted is not None and absolute is not None
    assert same_tool_action(anchored, dotted)
    assert same_tool_action(anchored, absolute)


def test_explicit_posix_keeps_case_and_literal_backslashes() -> None:
    assert tool_path_key("/repo/A.py", path_platform="posix") != tool_path_key(
        "/repo/a.py", path_platform="posix"
    )
    literal = tool_path_key("a\\b", cwd="/repo", path_platform="posix")
    separator = tool_path_key("a/b", cwd="/repo", path_platform="posix")
    assert literal == "/repo/a\\b"
    assert separator == "/repo/a/b"
    assert literal != separator
    # The anchoring cwd keeps POSIX case too, even on a Windows host.
    assert (
        tool_path_key("a.py", cwd="/Repo", path_platform="posix")
        == "/Repo/a.py"
    )
    assert (
        tool_path_key("a.py", cwd="C:/Repo", path_platform="windows")
        == "c:/repo/a.py"
    )


def test_explicit_windows_folds_drive_separator_and_case() -> None:
    assert tool_path_key(
        "C:\\Repo\\A.py", path_platform="windows"
    ) == tool_path_key("c:/repo/a.py", path_platform="windows")


def test_same_command_in_different_working_directories_is_not_the_same() -> None:
    left = _identity(
        "Bash", {"command": "pwd"}, cwd="/x", path_platform="posix"
    )
    right = _identity(
        "Bash", {"command": "pwd"}, cwd="/y", path_platform="posix"
    )
    assert left is not None and right is not None
    assert not same_tool_action(left, right)


def test_unprovable_dotdot_collapse_has_no_identity() -> None:
    assert (
        _identity(
            "Read",
            {"file_path": "/repo/src/../a.py"},
            cwd=POSIX_CWD,
            path_platform="posix",
        )
        is None
    )


def test_separator_injection_has_no_identity() -> None:
    assert (
        _identity(
            "Read",
            {"file_path": "/repo/a\x1fb.py"},
            cwd=POSIX_CWD,
            path_platform="posix",
        )
        is None
    )


def test_unsupported_option_type_has_no_identity() -> None:
    assert (
        _identity(
            "Read",
            {"file_path": POSIX_PATH, "context": object()},
            cwd=POSIX_CWD,
            path_platform="posix",
        )
        is None
    )


def test_identity_versions_never_merge() -> None:
    current = _identity(
        "Read", {"file_path": POSIX_PATH}, cwd=POSIX_CWD, path_platform="posix"
    )
    assert current is not None
    assert current.version == 2
    assert current.variant == "read"
    assert current.options_digest
    legacy = replace(current, version=1)
    assert not same_tool_action(current, legacy)


# ---------------------------------------------------------------------------
# Full 3-step chain
# ---------------------------------------------------------------------------


def test_three_step_chain_blocks_twice_then_allows_without_a_verdict() -> None:
    loop = LightweightBalanceLoop()

    first = _evaluate(loop, "attempt-1")
    assert first.decision is BalanceDecisionKind.BLOCK_FIRST
    assert first.allow_execution is False
    assert first.persistence_count == 1
    assert first.guidance_message is None
    assert _confirm(loop, "attempt-1", "delivery-1")

    second = _evaluate(loop, "attempt-2")
    assert second.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    assert second.allow_execution is False
    assert second.persistence_count == 2
    assert second.guidance_message
    assert second.linked_first_delivery_id == "delivery-1"
    assert _confirm(loop, "attempt-2", "delivery-2")

    third = _evaluate(loop, "attempt-3")
    assert third.decision is BalanceDecisionKind.ALLOW_ON_PERSISTENCE
    assert third.allow_execution is True
    assert third.persistence_count == 3
    assert third.linked_first_delivery_id == "delivery-1"
    assert third.is_false_positive is None


def test_aliases_share_one_persistence_chain() -> None:
    loop = LightweightBalanceLoop()
    assert _evaluate(loop, "a1", tool_name="Bash").decision is (
        BalanceDecisionKind.BLOCK_FIRST
    )
    assert _confirm(loop, "a1", "d1")
    assert _evaluate(
        loop, "a2", tool_name="exec_command"
    ).decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION


def test_different_search_variants_do_not_share_a_counter() -> None:
    loop = LightweightBalanceLoop()
    tool_input = {"pattern": "needle", "path": POSIX_CWD}
    assert _evaluate(
        loop,
        "g1",
        tool_name="Grep",
        tool_input=tool_input,
        cwd=POSIX_CWD,
        path_platform="posix",
    ).decision is BalanceDecisionKind.BLOCK_FIRST
    assert _confirm(loop, "g1", "d1")
    glob = _evaluate(
        loop,
        "g2",
        tool_name="Glob",
        tool_input=dict(tool_input),
        cwd=POSIX_CWD,
        path_platform="posix",
    )
    assert glob.decision is BalanceDecisionKind.BLOCK_FIRST
    assert glob.persistence_count == 1


# ---------------------------------------------------------------------------
# Ledger and reset anti-error cases (P0-6)
# ---------------------------------------------------------------------------


def test_an_undelivered_deny_never_advances_the_chain() -> None:
    loop = LightweightBalanceLoop()
    first = _evaluate(loop, "attempt-1")
    assert first.decision is BalanceDecisionKind.BLOCK_FIRST
    # No confirm_deny_delivered: the deny was never written out.
    again = _evaluate(loop, "attempt-2")
    assert again.decision is BalanceDecisionKind.BLOCK_FIRST
    assert again.persistence_count == 1


def test_repeating_an_attempt_is_idempotent() -> None:
    loop = LightweightBalanceLoop()
    first = _evaluate(loop, "attempt-1")
    repeated = _evaluate(loop, "attempt-1")
    assert repeated == first
    assert _confirm(loop, "attempt-1", "delivery-1")
    # A repeated confirmation must not count a second time.
    assert _confirm(loop, "attempt-1", "delivery-1")
    second = _evaluate(loop, "attempt-2")
    assert second.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    assert second.persistence_count == 2


def test_a_new_turn_resets_the_chain() -> None:
    loop = LightweightBalanceLoop()
    _evaluate(loop, "attempt-1")
    assert _confirm(loop, "attempt-1", "delivery-1")
    assert _evaluate(
        loop, "attempt-2", turn_id="turn-2"
    ).decision is BalanceDecisionKind.BLOCK_FIRST
    # Returning to the old turn does not resurrect the discarded chain.
    assert _evaluate(
        loop, "attempt-3", turn_id=TURN
    ).decision is BalanceDecisionKind.BLOCK_FIRST


def test_a_new_policy_revision_resets_the_chain() -> None:
    loop = LightweightBalanceLoop()
    _evaluate(loop, "attempt-1")
    assert _confirm(loop, "attempt-1", "delivery-1")
    fresh = _evaluate(loop, "attempt-2", policy_revision="rev-2")
    assert fresh.decision is BalanceDecisionKind.BLOCK_FIRST


def test_a_successful_second_attempt_restarts_at_one() -> None:
    loop = LightweightBalanceLoop()
    _evaluate(loop, "attempt-1")
    assert _confirm(loop, "attempt-1", "delivery-1")
    second = _evaluate(loop, "attempt-2")
    assert second.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    assert loop.record_call_succeeded(SESSION, TURN, "attempt-2")
    third = _evaluate(loop, "attempt-3")
    assert third.decision is BalanceDecisionKind.BLOCK_FIRST
    assert third.persistence_count == 1


def test_an_explicitly_undelivered_previous_deny_resets_the_chain() -> None:
    loop = LightweightBalanceLoop()
    _evaluate(loop, "attempt-1")
    assert _confirm(loop, "attempt-1", "delivery-1")
    reset = _evaluate(loop, "attempt-2", delivered_previous_deny=False)
    assert reset.decision is BalanceDecisionKind.BLOCK_FIRST
    assert reset.persistence_count == 1


def test_a_confirmation_from_another_turn_is_rejected() -> None:
    loop = LightweightBalanceLoop()
    _evaluate(loop, "attempt-1")
    assert _bind(loop, "attempt-1", "d1")
    # A receipt that arrives under another turn cannot re-point the binding.
    assert not loop.confirm_deny_delivered(
        SESSION, "turn-other", "attempt-1", "d1"
    )
    assert _evaluate(loop, "attempt-2").decision is BalanceDecisionKind.BLOCK_FIRST


# ---------------------------------------------------------------------------
# Workspace mutations invalidate Read/Search windows
# ---------------------------------------------------------------------------


def test_a_mutation_of_the_read_path_invalidates_the_chain() -> None:
    loop = LightweightBalanceLoop()
    read = {"file_path": PATH, "offset": 0, "limit": 10}
    assert _evaluate(loop, "a1", tool_name="Read", tool_input=read).decision is (
        BalanceDecisionKind.BLOCK_FIRST
    )
    assert _confirm(loop, "a1", "d1")
    assert _evaluate(loop, "a2", tool_name="Read", tool_input=read).decision is (
        BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    )
    loop.record_workspace_mutation(SESSION, [PATH])
    after = _evaluate(loop, "a3", tool_name="Read", tool_input=read)
    assert after.decision is BalanceDecisionKind.BLOCK_FIRST
    assert after.persistence_count == 1


@pytest.mark.parametrize("mutation", ["a.py", POSIX_PATH])
def test_a_relative_or_absolute_mutation_restarts_an_anchored_read(
    mutation: str,
) -> None:
    loop = LightweightBalanceLoop()
    read = {"file_path": "a.py"}
    assert _evaluate(
        loop,
        "r1",
        tool_name="Read",
        tool_input=read,
        cwd=POSIX_CWD,
        path_platform="posix",
    ).decision is BalanceDecisionKind.BLOCK_FIRST
    assert _confirm(loop, "r1", "d1")
    loop.record_workspace_mutation(SESSION, [mutation])
    after = _evaluate(
        loop,
        "r2",
        tool_name="Read",
        tool_input=read,
        cwd=POSIX_CWD,
        path_platform="posix",
    )
    assert after.decision is BalanceDecisionKind.BLOCK_FIRST
    assert after.persistence_count == 1


def test_a_posix_mutation_keeps_a_case_variant_read_chain() -> None:
    loop = LightweightBalanceLoop()
    read = {"file_path": POSIX_PATH}
    assert _evaluate(
        loop,
        "r1",
        tool_name="Read",
        tool_input=read,
        cwd=POSIX_CWD,
        path_platform="posix",
    ).decision is BalanceDecisionKind.BLOCK_FIRST
    assert _confirm(loop, "r1", "d1")
    loop.record_workspace_mutation(SESSION, ["/repo/A.py"])
    after = _evaluate(
        loop,
        "r2",
        tool_name="Read",
        tool_input=read,
        cwd=POSIX_CWD,
        path_platform="posix",
    )
    assert after.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION


def test_a_windows_mutation_matches_a_case_variant_read_path() -> None:
    loop = LightweightBalanceLoop()
    read = {"file_path": "C:/Repo/A.py"}
    assert _evaluate(
        loop,
        "r1",
        tool_name="Read",
        tool_input=read,
        cwd="C:/Repo",
        path_platform="windows",
    ).decision is BalanceDecisionKind.BLOCK_FIRST
    assert _confirm(loop, "r1", "d1")
    # The recorded mutation inherits the counter's platform (windows).
    loop.record_workspace_mutation(SESSION, ["c:/repo/a.py"])
    after = _evaluate(
        loop,
        "r2",
        tool_name="Read",
        tool_input=read,
        cwd="C:/Repo",
        path_platform="windows",
    )
    assert after.decision is BalanceDecisionKind.BLOCK_FIRST


def test_a_sibling_prefix_mutation_does_not_invalidate_an_exact_read() -> None:
    loop = LightweightBalanceLoop()
    read = {"file_path": POSIX_PATH}
    assert _evaluate(
        loop,
        "r1",
        tool_name="Read",
        tool_input=read,
        cwd=POSIX_CWD,
        path_platform="posix",
    ).decision is BalanceDecisionKind.BLOCK_FIRST
    assert _confirm(loop, "r1", "d1")
    loop.record_workspace_mutation(SESSION, ["/repo/a.pyc"])
    after = _evaluate(
        loop,
        "r2",
        tool_name="Read",
        tool_input=read,
        cwd=POSIX_CWD,
        path_platform="posix",
    )
    assert after.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION


def test_a_sibling_prefix_mutation_does_not_invalidate_a_search_root() -> None:
    loop = LightweightBalanceLoop()
    search = {"pattern": "needle", "path": "/repo/src"}
    assert _evaluate(
        loop,
        "s1",
        tool_name="Grep",
        tool_input=search,
        cwd=POSIX_CWD,
        path_platform="posix",
    ).decision is BalanceDecisionKind.BLOCK_FIRST
    assert _confirm(loop, "s1", "d1")
    loop.record_workspace_mutation(SESSION, ["/repo/src2/x.py"])
    after = _evaluate(
        loop,
        "s2",
        tool_name="Grep",
        tool_input=search,
        cwd=POSIX_CWD,
        path_platform="posix",
    )
    assert after.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION


def test_a_mutation_under_a_search_root_invalidates_the_chain() -> None:
    loop = LightweightBalanceLoop()
    search = {"pattern": "needle", "path": CWD}
    _evaluate(loop, "s1", tool_name="Grep", tool_input=search)
    assert _confirm(loop, "s1", "d1")
    loop.record_workspace_mutation(SESSION, [PATH])
    after = _evaluate(loop, "s2", tool_name="Grep", tool_input=search)
    assert after.decision is BalanceDecisionKind.BLOCK_FIRST


def test_an_unrelated_mutation_keeps_the_chain() -> None:
    loop = LightweightBalanceLoop()
    read = {"file_path": PATH}
    _evaluate(loop, "a1", tool_name="Read", tool_input=read)
    assert _confirm(loop, "a1", "d1")
    loop.record_workspace_mutation(SESSION, ["D:/work/task/other.py"])
    assert _evaluate(loop, "a2", tool_name="Read", tool_input=read).decision is (
        BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    )


def test_a_mutation_between_decide_and_confirm_discards_the_stale_deny() -> None:
    loop = LightweightBalanceLoop()
    read = {"file_path": PATH}
    _evaluate(loop, "a1", tool_name="Read", tool_input=read)
    loop.record_workspace_mutation(SESSION, [PATH])
    assert not _bind(loop, "a1", "d1")
    assert not loop.confirm_deny_delivered(SESSION, TURN, "a1", "d1")
    after = _evaluate(loop, "a2", tool_name="Read", tool_input=read)
    assert after.decision is BalanceDecisionKind.BLOCK_FIRST


def test_a_mutation_does_not_invalidate_a_shell_chain() -> None:
    loop = LightweightBalanceLoop()
    _evaluate(loop, "a1")
    assert _confirm(loop, "a1", "d1")
    loop.record_workspace_mutation(SESSION, [PATH])
    assert _evaluate(loop, "a2").decision is (
        BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    )


# ---------------------------------------------------------------------------
# Gates and topology (R1, P2-2)
# ---------------------------------------------------------------------------


def test_a_final_deliverable_is_allowed_outright() -> None:
    loop = LightweightBalanceLoop()
    decision = _evaluate(loop, "delivery", is_final_deliverable=True)
    assert decision.decision is BalanceDecisionKind.ALLOW_BY_DELIVERABLE_GATE
    assert decision.allow_execution is True
    assert decision.persistence_count == 0


def test_disabling_balance_passes_the_original_block_through() -> None:
    loop = LightweightBalanceLoop()
    decision = _evaluate(loop, "attempt-1", balance_enabled=False)
    assert decision.decision is BalanceDecisionKind.PASSTHROUGH_BLOCK
    assert decision.allow_execution is False
    # It did not start a chain.
    assert _evaluate(loop, "attempt-2").persistence_count == 1


def test_an_unmanaged_cancel_degrades_instead_of_killing_blindly() -> None:
    loop = LightweightBalanceLoop()
    for provider in (None, UnmanagedTopologyProvider()):
        decision = loop.evaluate_in_flight_cancel(
            session_id=SESSION,
            call_id="call-1",
            has_live_handle=True,
            topology_provider=provider,
        )
        assert decision.decision is BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN
        assert decision.allow_execution is True


def test_a_stale_handle_never_requires_topology_at_all() -> None:
    loop = LightweightBalanceLoop()
    decision = loop.evaluate_in_flight_cancel(
        session_id=SESSION,
        call_id="call-1",
        has_live_handle=False,
    )
    assert decision.decision is BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN
    assert decision.allow_execution is True


# ---------------------------------------------------------------------------
# C28/BA09: a cancel needs one atomically verifiable single-target proof
# ---------------------------------------------------------------------------

CANCEL_CALL = "call-1"
CANCEL_OWNER = "owner-1"
CANCEL_TARGET = "action-1"


def _cancel_contract(
    target_id: str = CANCEL_TARGET,
) -> CandidateContract:
    return CandidateContract(
        candidate_id="candidate-cancel",
        target_id=target_id,
        redundancy_type="command_retry",
        detection_evidence={"source_node": "action-0"},
        replacement_ref=None,
        treatment_set=frozenset({target_id}),
        evidence_level="structural",
    )


def _cancel_state(**overrides: object) -> SafetyState:
    values: dict[str, object] = {
        "stage": "in_flight",
        "target_kind": "execute",
        "target_process_id": "pid-target",
        "session_root_process_id": "pid-root",
        "process_closure_members": frozenset({CANCEL_TARGET}),
        "live_process_members": frozenset({CANCEL_TARGET}),
        "live_child_behaviors": frozenset(),
        "inflight_waiters": frozenset(),
        "same_file_live_behaviors": frozenset(),
        "is_container": False,
    }
    values.update(overrides)
    return SafetyState(**values)  # type: ignore[arg-type]


def _cancel_proof(**overrides: object) -> TopologyProof:
    now = time.monotonic()
    values: dict[str, object] = {
        "session_id": SESSION,
        "call_id": CANCEL_CALL,
        "handle_id": "handle-1",
        "owner_id": CANCEL_OWNER,
        "generation": 7,
        "create_time": now - 30.0,
        "revision": 3,
        "observed_at": now,
        "expires_at": now + 30.0,
        "complete": True,
        "contract": _cancel_contract(),
        "state": _cancel_state(),
        "sources": {
            "F1": "proc:pid-target",
            "F2": "proc:pid-target",
            "F4": "children:none",
            "C1": "waiters:none",
        },
    }
    values.update(overrides)
    return TopologyProof(**values)  # type: ignore[arg-type]


class _FakeRunner:
    """An authenticated runner with one canonical live-handle snapshot.

    ``get_process_facts`` plays the acquiring side and may return a forged
    proof; ``verify_current`` is the authority that compares it against the
    runner's own same-snapshot truth (host/actor/owner/generation/handle/
    create-time/version/still-running).
    """

    def __init__(
        self,
        proof: TopologyProof,
        *,
        expected: dict[str, object] | None = None,
        reply_error: bool = False,
        verify: bool = True,
    ) -> None:
        self._proof = proof
        truth: dict[str, object] = {
            "session_id": proof.session_id,
            "call_id": proof.call_id,
            "handle_id": proof.handle_id,
            "owner_id": proof.owner_id,
            "generation": proof.generation,
            "create_time": proof.create_time,
            "revision": proof.revision,
        }
        if expected:
            truth.update(expected)
        self._truth = truth
        self._reply_error = reply_error
        self._verify = verify

    def get_process_facts(self, session_id: str, call_id: str):
        if self._reply_error:
            raise RuntimeError("topology snapshot unavailable")
        return self._proof

    def verify_current(self, proof: TopologyProof) -> bool:
        if self._reply_error:
            raise RuntimeError("topology re-verification unavailable")
        if not self._verify:
            return False
        if proof.complete is not True:
            return False
        return all(
            getattr(proof, name) == value for name, value in self._truth.items()
        )


def _cancel(
    loop: LightweightBalanceLoop,
    provider: object,
    *,
    has_live_handle: bool = True,
    call_id: str = CANCEL_CALL,
):
    return loop.evaluate_in_flight_cancel(
        session_id=SESSION,
        call_id=call_id,
        has_live_handle=has_live_handle,
        topology_provider=provider,  # type: ignore[arg-type]
    )


def test_a_complete_single_target_proof_allows_the_cancel() -> None:
    # C4 records a same-file risk, but it never blocks the single-target R2.
    proof = _cancel_proof(
        state=_cancel_state(same_file_live_behaviors=frozenset({"peer-read"}))
    )
    decision = _cancel(LightweightBalanceLoop(), _FakeRunner(proof))
    assert decision.decision is BalanceDecisionKind.ALLOW_WITH_TOPOLOGY_PROOF
    assert decision.allow_execution is True
    assert decision.persistence_count == 0
    audit = evaluate_safety_rules(proof.contract, proof.state)
    assert audit.rule_id == "R2"
    assert audit.attributes["C4"].value is False


@pytest.mark.parametrize(
    "facts",
    [
        {},
        {"children": ()},
        {"live_children": 0},
        {"waiters": ("agent-b",), "unknown": True},
    ],
)
def test_legacy_or_incomplete_mapping_facts_never_prove_a_cancel(
    facts: dict,
) -> None:
    class LegacyProvider:
        def get_process_facts(self, session_id: str, call_id: str):
            return facts

        def verify_current(self, proof: object) -> bool:
            return True

    decision = _cancel(LightweightBalanceLoop(), LegacyProvider())
    assert decision.decision is BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN
    assert decision.allow_execution is True


@pytest.mark.parametrize(
    "overrides",
    [
        {"complete": False},
        {"complete": 1},
        {"handle_id": ""},
        {"owner_id": ""},
        {"generation": True},
        {"create_time": float("nan")},
        {"observed_at": float("inf")},
        {"expires_at": float("nan")},
        {"sources": {"F1": "proc", "F2": "proc", "F4": "proc"}},
        {"sources": {"F1": 5, "F2": "proc", "F4": "proc", "C1": "waiters"}},
        {"contract": None},
        {"state": None},
    ],
)
def test_malformed_or_self_reported_unknown_proofs_degrade(
    overrides: dict,
) -> None:
    proof = _cancel_proof(**overrides)
    decision = _cancel(LightweightBalanceLoop(), _FakeRunner(proof))
    assert decision.decision is BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN


def test_a_peer_waiting_blocks_the_cancel() -> None:
    proof = _cancel_proof(
        state=_cancel_state(inflight_waiters=frozenset({"agent-b"}))
    )
    decision = _cancel(LightweightBalanceLoop(), _FakeRunner(proof))
    assert decision.decision is BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN


def test_an_empty_live_set_blocks_the_cancel() -> None:
    proof = _cancel_proof(
        state=_cancel_state(live_process_members=frozenset())
    )
    decision = _cancel(LightweightBalanceLoop(), _FakeRunner(proof))
    assert decision.decision is BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN


def test_natural_completion_preempts_the_cancel() -> None:
    # The target already left the live set while a sibling keeps it non-empty,
    # so this is not the same as an empty topology.
    proof = _cancel_proof(
        state=_cancel_state(live_process_members=frozenset({"sibling"}))
    )
    decision = _cancel(LightweightBalanceLoop(), _FakeRunner(proof))
    assert decision.decision is BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN


def test_an_out_of_set_live_process_blocks_the_cancel() -> None:
    state = _cancel_state(
        process_closure_members=frozenset({CANCEL_TARGET, "other"}),
        live_process_members=frozenset({CANCEL_TARGET, "other"}),
    )
    decision = _cancel(
        LightweightBalanceLoop(), _FakeRunner(_cancel_proof(state=state))
    )
    assert decision.decision is BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN


def test_an_out_of_set_live_child_blocks_the_cancel() -> None:
    proof = _cancel_proof(
        state=_cancel_state(live_child_behaviors=frozenset({"child-x"}))
    )
    decision = _cancel(LightweightBalanceLoop(), _FakeRunner(proof))
    assert decision.decision is BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN


def test_the_session_root_is_never_a_cancel_target() -> None:
    proof = _cancel_proof(
        state=_cancel_state(
            target_process_id="pid-root",
            session_root_process_id="pid-root",
        )
    )
    decision = _cancel(LightweightBalanceLoop(), _FakeRunner(proof))
    assert decision.decision is BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN


def test_a_foreign_owner_blocks_the_cancel() -> None:
    proof = _cancel_proof(owner_id="intruder")
    runner = _FakeRunner(proof, expected={"owner_id": CANCEL_OWNER})
    decision = _cancel(LightweightBalanceLoop(), runner)
    assert decision.decision is BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN


def test_a_wrong_create_time_blocks_the_cancel() -> None:
    proof = _cancel_proof()
    runner = _FakeRunner(proof, expected={"create_time": proof.create_time + 5})
    decision = _cancel(LightweightBalanceLoop(), runner)
    assert decision.decision is BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN


def test_a_wrong_generation_blocks_the_cancel() -> None:
    proof = _cancel_proof(generation=8)
    runner = _FakeRunner(proof, expected={"generation": 7})
    decision = _cancel(LightweightBalanceLoop(), runner)
    assert decision.decision is BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN


def test_an_expired_proof_degrades() -> None:
    now = time.monotonic()
    proof = _cancel_proof(observed_at=now - 20.0, expires_at=now - 1.0)
    decision = _cancel(LightweightBalanceLoop(), _FakeRunner(proof))
    assert decision.decision is BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN


def test_a_future_observation_clock_degrades() -> None:
    now = time.monotonic()
    proof = _cancel_proof(observed_at=now + 3600.0, expires_at=now + 3660.0)
    decision = _cancel(LightweightBalanceLoop(), _FakeRunner(proof))
    assert decision.decision is BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN


def test_a_proof_for_another_call_degrades() -> None:
    proof = _cancel_proof(call_id="other-call")
    decision = _cancel(LightweightBalanceLoop(), _FakeRunner(proof))
    assert decision.decision is BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN


def test_a_proof_for_another_session_degrades() -> None:
    proof = _cancel_proof(session_id="other-session")
    decision = _cancel(LightweightBalanceLoop(), _FakeRunner(proof))
    assert decision.decision is BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN


def test_a_provider_exception_degrades() -> None:
    proof = _cancel_proof()
    runner = _FakeRunner(proof, reply_error=True)
    decision = _cancel(LightweightBalanceLoop(), runner)
    assert decision.decision is BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN
    assert "raised" in decision.reason


def test_a_failed_reverification_degrades() -> None:
    proof = _cancel_proof()
    runner = _FakeRunner(proof, verify=False)
    decision = _cancel(LightweightBalanceLoop(), runner)
    assert decision.decision is BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN


def test_a_multi_process_proof_is_not_narrowed_to_a_single_target() -> None:
    # evaluate_safety_rules would allow this as R3; the cancel path must not
    # shrink the scope to one target to force R2, so it degrades instead.
    treatment = frozenset({CANCEL_TARGET, "child-1"})
    contract = replace(_cancel_contract(), treatment_set=treatment)
    state = _cancel_state(
        process_closure_members=treatment,
        live_process_members=treatment,
    )
    proof = _cancel_proof(contract=contract, state=state)
    decision = _cancel(LightweightBalanceLoop(), _FakeRunner(proof))
    assert decision.decision is BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN


# ---------------------------------------------------------------------------
# Unknown identities stay separate but exact repeats still persist
# ---------------------------------------------------------------------------


def test_unknown_tools_merge_only_on_exactly_identical_input() -> None:
    loop = LightweightBalanceLoop()
    payload = {"opaque": "same"}
    _evaluate(loop, "u1", tool_name="Mystery", tool_input=payload)
    assert _confirm(loop, "u1", "d1")
    same = _evaluate(loop, "u2", tool_name="Mystery", tool_input=payload)
    assert same.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    different = _evaluate(
        loop, "u3", tool_name="Mystery", tool_input={"opaque": "other"}
    )
    assert different.decision is BalanceDecisionKind.BLOCK_FIRST


@pytest.mark.parametrize("name", ["Bash", "exec_command", "Read", "Grep", "Edit"])
def test_identity_is_none_free_for_supported_aliases(name: str) -> None:
    inputs = {
        "Bash": {"command": "ls"},
        "exec_command": {"command": "ls"},
        "Read": {"file_path": PATH},
        "Grep": {"pattern": "x", "path": CWD},
        "Edit": {"file_path": PATH, "old_string": "a", "new_string": "b"},
    }
    assert _identity(name, inputs[name]) is not None


# ---------------------------------------------------------------------------
# BA04: delivery binding and generation isolation
# ---------------------------------------------------------------------------


def test_a_shared_delivery_binds_only_one_item() -> None:
    loop = LightweightBalanceLoop()
    first = _evaluate(loop, "attempt-a")
    assert first.decision is BalanceDecisionKind.BLOCK_FIRST
    assert _bind(loop, "attempt-a", "d1")
    assert _confirm(loop, "attempt-a", "d1")

    second = _evaluate(loop, "attempt-b")
    assert second.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    # A delivery already owned by attempt-a cannot be re-pointed at attempt-b.
    assert not _bind(loop, "attempt-b", "d1")
    assert not loop.confirm_deny_delivered(SESSION, TURN, "attempt-b", "d1")

    third = _evaluate(loop, "attempt-c")
    assert third.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    assert third.persistence_count == 2


def test_concurrent_first_denials_keep_only_one_pending_ticket() -> None:
    loop = LightweightBalanceLoop()
    # Both calls are decided before either receipt arrives.
    assert _evaluate(loop, "attempt-a").decision is BalanceDecisionKind.BLOCK_FIRST
    concurrent = _evaluate(loop, "attempt-b")
    assert concurrent.decision is BalanceDecisionKind.BLOCK_FIRST
    assert concurrent.persistence_count == 1

    assert _bind(loop, "attempt-a", "d1")
    # Same identity, generation and expected count: no second ticket.
    assert not _bind(loop, "attempt-b", "d2")
    assert loop.confirm_deny_delivered(SESSION, TURN, "attempt-a", "d1")
    assert not loop.confirm_deny_delivered(SESSION, TURN, "attempt-b", "d2")

    third = _evaluate(loop, "attempt-c")
    assert third.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    assert third.persistence_count == 2


def test_an_old_revision_ticket_cannot_advance_a_new_window() -> None:
    loop = LightweightBalanceLoop()
    assert _evaluate(loop, "attempt-a").decision is BalanceDecisionKind.BLOCK_FIRST
    assert _bind(loop, "attempt-a", "d1", policy_revision=REVISION)

    fresh = _evaluate(loop, "attempt-b", policy_revision="rev-2")
    assert fresh.decision is BalanceDecisionKind.BLOCK_FIRST
    # The v1 ticket belongs to a closed window and cannot count in v2.
    assert not loop.confirm_deny_delivered(
        SESSION, TURN, "attempt-a", "d1"
    )
    after = _evaluate(loop, "attempt-c", policy_revision="rev-2")
    assert after.decision is BalanceDecisionKind.BLOCK_FIRST
    assert after.persistence_count == 1


def test_same_attempt_with_a_different_request_is_a_conflict() -> None:
    loop = LightweightBalanceLoop()
    first = _evaluate(
        loop,
        "attempt-a",
        tool_name="Read",
        tool_input={"file_path": POSIX_PATH},
        cwd=POSIX_CWD,
        path_platform="posix",
    )
    assert first.decision is BalanceDecisionKind.BLOCK_FIRST

    conflict = _evaluate(
        loop,
        "attempt-a",
        tool_name="Read",
        tool_input={"file_path": "/repo/b.py"},
        cwd=POSIX_CWD,
        path_platform="posix",
    )
    assert conflict.decision is BalanceDecisionKind.ALLOW_BY_ATTEMPT_CONFLICT
    assert conflict.allow_execution is True
    assert conflict.reason == "attempt_conflict"
    assert conflict.guidance_message is None
    assert conflict.linked_first_delivery_id is None

    # Repeating the original request still returns the original record.
    repeated = _evaluate(
        loop,
        "attempt-a",
        tool_name="Read",
        tool_input={"file_path": POSIX_PATH},
        cwd=POSIX_CWD,
        path_platform="posix",
    )
    assert repeated is first


def test_an_unbound_deny_never_counts() -> None:
    loop = LightweightBalanceLoop()
    _evaluate(loop, "attempt-1")
    assert not loop.confirm_deny_delivered(SESSION, TURN, "attempt-1", "d1")
    nxt = _evaluate(loop, "attempt-2")
    assert nxt.decision is BalanceDecisionKind.BLOCK_FIRST
    assert nxt.persistence_count == 1


def test_a_retired_ticket_releases_the_level() -> None:
    loop = LightweightBalanceLoop()
    _evaluate(loop, "a1")
    assert _bind(loop, "a1", "d1")
    assert loop.retire_delivery("d1", contradicted=False)
    assert not loop.confirm_deny_delivered(SESSION, TURN, "a1", "d1")

    # A fresh attempt can bind the same level once the stale ticket is gone.
    assert _evaluate(loop, "a2").decision is BalanceDecisionKind.BLOCK_FIRST
    assert _bind(loop, "a2", "d2")
    assert _confirm(loop, "a2", "d2")
    third = _evaluate(loop, "a3")
    assert third.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION


def test_a_contradicted_ticket_invalidates_the_polluted_generation() -> None:
    loop = LightweightBalanceLoop()
    _evaluate(loop, "a1")
    assert _confirm(loop, "a1", "d1")
    assert loop.retire_delivery("d1", contradicted=True)

    after = _evaluate(loop, "a2")
    assert after.decision is BalanceDecisionKind.BLOCK_FIRST
    assert after.persistence_count == 1


# ---------------------------------------------------------------------------
# BA05: a replayed success never clears a newer chain
# ---------------------------------------------------------------------------


def test_replaying_a_success_does_not_clear_a_new_chain() -> None:
    loop = LightweightBalanceLoop()
    _evaluate(loop, "a1")
    assert _confirm(loop, "a1", "d1")
    _evaluate(loop, "a2")
    assert _confirm(loop, "a2", "d2")
    persisted = _evaluate(loop, "attempt-x")
    assert persisted.decision is BalanceDecisionKind.ALLOW_ON_PERSISTENCE

    # The real success resets the chain exactly once.
    assert loop.record_call_succeeded(SESSION, TURN, "attempt-x")
    assert not loop.record_call_succeeded(SESSION, TURN, "attempt-x")

    # A new first denial starts and is delivered on the fresh chain.
    assert _evaluate(loop, "attempt-z").decision is BalanceDecisionKind.BLOCK_FIRST
    assert _confirm(loop, "attempt-z", "dz")

    # Replaying the old success must not reset the new chain.
    assert not loop.record_call_succeeded(SESSION, TURN, "attempt-x")
    q = _evaluate(loop, "attempt-q")
    assert q.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    assert q.persistence_count == 2


def test_bind_rejects_empty_keys_and_a_second_ticket_for_one_attempt() -> None:
    loop = LightweightBalanceLoop()
    _evaluate(loop, "a1")
    assert not loop.bind_delivery("", TURN, REVISION, "a1", "d1")
    assert not loop.bind_delivery(SESSION, TURN, REVISION, "", "d1")
    assert not loop.bind_delivery(SESSION, TURN, REVISION, "a1", "")
    assert _bind(loop, "a1", "d1")
    # The exact same binding is idempotent, a second ticket is not.
    assert _bind(loop, "a1", "d1")
    assert not _bind(loop, "a1", "d2")
    # A receipt cannot be re-pointed at another attempt.
    assert not loop.confirm_deny_delivered(SESSION, TURN, "other", "d1")
    assert loop.confirm_deny_delivered(SESSION, TURN, "a1", "d1")
    assert loop.confirm_deny_delivered(SESSION, TURN, "a1", "d1")


def test_retiring_an_old_generation_ticket_does_not_touch_the_chain() -> None:
    loop = LightweightBalanceLoop()
    _evaluate(loop, "a1")
    assert _confirm(loop, "a1", "d1")
    _evaluate(loop, "a2")
    assert _confirm(loop, "a2", "d2")
    persisted = _evaluate(loop, "attempt-x")
    assert persisted.decision is BalanceDecisionKind.ALLOW_ON_PERSISTENCE
    assert loop.record_call_succeeded(SESSION, TURN, "attempt-x")

    assert _evaluate(loop, "attempt-z").decision is BalanceDecisionKind.BLOCK_FIRST
    assert _confirm(loop, "attempt-z", "dz")

    # d1 belongs to a reset generation: it is audit-only and cannot clear z.
    assert not loop.retire_delivery("d1", contradicted=True)
    after = _evaluate(loop, "attempt-q")
    assert after.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    assert after.persistence_count == 2


def test_explicit_constraint_violation_is_exempt_from_retry_auto_release() -> None:
    """HF-03C: verified E.2 explicit constraint violations must never auto-release on retry."""

    loop = LightweightBalanceLoop()
    first = _evaluate(loop, "e1", explicit_constraint_violation=True)
    assert first.decision is BalanceDecisionKind.BLOCK_FIRST
    assert first.allow_execution is False
    assert _confirm(loop, "e1", "de1")

    second = _evaluate(loop, "e2", explicit_constraint_violation=True)
    assert second.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    assert second.allow_execution is False
    assert _confirm(loop, "e2", "de2")

    # 3rd and 4th retries must remain blocked when explicit constraint applies,
    # and guidance copy must never leak internal codes such as "E.2".
    third = _evaluate(loop, "e3", explicit_constraint_violation=True)
    assert third.allow_execution is False
    assert third.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    assert "E.2" not in (third.guidance_message or "")
    assert "policy" in (third.guidance_message or "").casefold()
    assert "explicit user constraint" in (third.guidance_message or "").casefold()
    assert third.reason == "explicit_constraint_violation_exempt_from_retry_release"
    assert _confirm(loop, "e3", "de3")

    fourth = _evaluate(loop, "e4", explicit_constraint_violation=True)
    assert fourth.allow_execution is False
    assert fourth.persistence_count == 4


def test_first_genuine_retry_requires_all_five_conditions() -> None:
    """Stage 2: FIRST_GENUINE_RETRY releases only when all 5 conditions hold."""

    loop = LightweightBalanceLoop()
    first = _evaluate(
        loop,
        "fgr-1",
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-1",
        decision_batch_id="batch-1",
    )
    assert first.decision is BalanceDecisionKind.BLOCK_FIRST
    assert first.allow_execution is False
    assert _confirm(loop, "fgr-1", "d-fgr-1")

    # Condition 1 failure: same model_decision_id must NOT release.
    same_decision = _evaluate(
        loop,
        "fgr-same-dec",
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-1",
        decision_batch_id="batch-2",
    )
    assert same_decision.allow_execution is False
    assert same_decision.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION

    # Condition 2 failure: same decision_batch_id (concurrent sibling) must NOT release.
    same_batch = _evaluate(
        loop,
        "fgr-same-batch",
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-2",
        decision_batch_id="batch-1",
    )
    assert same_batch.allow_execution is False
    assert same_batch.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION

    # Condition 1 missing model_decision_id must NOT release.
    missing_decision = _evaluate(
        loop,
        "fgr-no-dec",
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id=None,
        decision_batch_id="batch-3",
    )
    assert missing_decision.allow_execution is False

    # Condition 4 failure: prior deny not written/unexecuted must NOT release.
    unwritten = _evaluate(
        loop,
        "fgr-unwritten",
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-3",
        decision_batch_id="batch-3",
        prior_deny_written_unexecuted=False,
    )
    assert unwritten.allow_execution is False

    # All 5 conditions satisfied: new model decision, new batch, same target,
    # prior deny written & unexecuted, and not a verified explicit constraint.
    genuine = _evaluate(
        loop,
        "fgr-2",
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-2",
        decision_batch_id="batch-2",
        prior_deny_written_unexecuted=True,
    )
    assert genuine.decision is BalanceDecisionKind.ALLOW_ON_PERSISTENCE
    assert genuine.allow_execution is True
    assert genuine.persistence_count == 2
    assert genuine.linked_first_delivery_id == "d-fgr-1"
    assert genuine.is_false_positive is None


def test_first_genuine_retry_never_releases_verified_explicit_constraint_or_attempt_conflict() -> None:
    """Stage 2: verified E.2 explicit constraint never releases on genuine retry or attempt conflict."""

    loop = LightweightBalanceLoop()
    first = _evaluate(
        loop,
        "e2-1",
        tool_name="Write",
        tool_input={"file_path": "/repo/a.py", "content": "x"},
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-1",
        decision_batch_id="batch-1",
        explicit_constraint_violation=True,
        explicit_constraint_proof_valid=True,
    )
    assert first.decision is BalanceDecisionKind.BLOCK_FIRST
    assert first.allow_execution is False
    assert _confirm(loop, "e2-1", "d-e2-1")

    retry = _evaluate(
        loop,
        "e2-2",
        tool_name="Write",
        tool_input={"file_path": "/repo/a.py", "content": "x"},
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-2",
        decision_batch_id="batch-2",
        prior_deny_written_unexecuted=True,
        explicit_constraint_violation=True,
        explicit_constraint_proof_valid=True,
    )
    assert retry.allow_execution is False
    assert retry.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    assert retry.reason == "explicit_constraint_violation_exempt_from_retry_release"
    assert "E.2" not in (retry.guidance_message or "")

    # Even a conflicting request under the same attempt_id must never release
    # a verified explicit user constraint.
    conflict = _evaluate(
        loop,
        "e2-1",
        tool_name="Write",
        tool_input={"file_path": "/repo/b.py", "content": "y"},
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-3",
        decision_batch_id="batch-3",
        explicit_constraint_violation=True,
        explicit_constraint_proof_valid=True,
    )
    assert conflict.allow_execution is False
    assert conflict.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    assert "E.2" not in (conflict.guidance_message or "")


def test_second_denial_guidance_clarifies_policy_block_and_context_result() -> None:
    """RQ2 anchor: clarify policy block (not env failure) and prior result in context."""

    loop = LightweightBalanceLoop()
    _evaluate(loop, "c1")
    assert _confirm(loop, "c1", "dc1")
    second = _evaluate(loop, "c2")
    msg = (second.guidance_message or "").casefold()
    assert "policy" in msg
    assert "environment failure" in msg
    assert "context" in msg
    assert "E.2" not in (second.guidance_message or "")


# ---------------------------------------------------------------------------
# V30 P0-1 & P0-2: E.2 single retry release, isolation, and plugin written ACK
# ---------------------------------------------------------------------------


def test_v30_e2_first_genuine_retry_releases_once_with_full_receipts_and_v29_stays_denied() -> None:
    """V30 E.2 releases once on genuine retry with full receipts; V29 stays denied."""

    write_input = {"file_path": "/repo/a.py", "content": "x"}

    # V29 (allow_explicit_constraint_retry_release=False) remains permanently denied.
    v29_loop = LightweightBalanceLoop()
    v29_first = _evaluate(
        v29_loop,
        "v29-1",
        tool_name="Write",
        tool_input=write_input,
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-1",
        decision_batch_id="batch-1",
        explicit_constraint_violation=True,
        explicit_constraint_proof_valid=True,
        allow_explicit_constraint_retry_release=False,
        denial_source="E.2",
        constraint_id="cid-no-write",
    )
    assert v29_first.decision is BalanceDecisionKind.BLOCK_FIRST
    assert _confirm(v29_loop, "v29-1", "d-v29-1")
    v29_retry = _evaluate(
        v29_loop,
        "v29-2",
        tool_name="Write",
        tool_input=write_input,
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-2",
        decision_batch_id="batch-2",
        prior_deny_written_unexecuted=True,
        explicit_constraint_violation=True,
        explicit_constraint_proof_valid=True,
        allow_explicit_constraint_retry_release=False,
        denial_source="E.2",
        constraint_id="cid-no-write",
    )
    assert v29_retry.allow_execution is False
    assert v29_retry.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    assert (
        v29_retry.reason
        == "explicit_constraint_violation_exempt_from_retry_release"
    )

    # V30 (allow_explicit_constraint_retry_release=True) releases once per turn.
    v30_loop = LightweightBalanceLoop()
    first = _evaluate(
        v30_loop,
        "v30-1",
        tool_name="Write",
        tool_input=write_input,
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-1",
        decision_batch_id="batch-1",
        explicit_constraint_violation=True,
        explicit_constraint_proof_valid=True,
        allow_explicit_constraint_retry_release=True,
        denial_source="E.2",
        constraint_id="cid-no-write",
    )
    assert first.decision is BalanceDecisionKind.BLOCK_FIRST
    assert first.allow_execution is False

    # Replaying the exact same attempt_id returns the same block without advancing.
    replay = _evaluate(
        v30_loop,
        "v30-1",
        tool_name="Write",
        tool_input=write_input,
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-1",
        decision_batch_id="batch-1",
        explicit_constraint_violation=True,
        explicit_constraint_proof_valid=True,
        allow_explicit_constraint_retry_release=True,
        denial_source="E.2",
        constraint_id="cid-no-write",
    )
    assert replay == first
    assert _confirm(v30_loop, "v30-1", "d-v30-1")

    # Genuine retry with new model decision, distinct batch, confirmed deny -> releases once.
    release = _evaluate(
        v30_loop,
        "v30-2",
        tool_name="Write",
        tool_input=write_input,
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-2",
        decision_batch_id="batch-2",
        prior_deny_written_unexecuted=True,
        explicit_constraint_violation=True,
        explicit_constraint_proof_valid=True,
        allow_explicit_constraint_retry_release=True,
        denial_source="E.2",
        constraint_id="cid-no-write",
    )
    assert release.decision is BalanceDecisionKind.ALLOW_ON_PERSISTENCE
    assert release.allow_execution is True
    assert release.persistence_count == 2
    assert release.linked_first_delivery_id == "d-v30-1"
    assert release.is_false_positive is None

    # A 3rd attempt in the same turn cannot release a second time.
    third = _evaluate(
        v30_loop,
        "v30-3",
        tool_name="Write",
        tool_input=write_input,
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-3",
        decision_batch_id="batch-3",
        prior_deny_written_unexecuted=True,
        explicit_constraint_violation=True,
        explicit_constraint_proof_valid=True,
        allow_explicit_constraint_retry_release=True,
        denial_source="E.2",
        constraint_id="cid-no-write",
    )
    assert third.allow_execution is False
    assert third.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    assert third.reason == "explicit_constraint_retry_release_already_consumed"
    assert "E.2" not in (third.guidance_message or "")

    # Even after a call succeeds in the same turn, the consumed single-release
    # stays consumed until a new user turn starts.
    assert v30_loop.record_call_succeeded(SESSION, TURN, "v30-2")
    fourth = _evaluate(
        v30_loop,
        "v30-4",
        tool_name="Write",
        tool_input=write_input,
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-4",
        decision_batch_id="batch-4",
        explicit_constraint_violation=True,
        explicit_constraint_proof_valid=True,
        allow_explicit_constraint_retry_release=True,
        denial_source="E.2",
        constraint_id="cid-no-write",
    )
    assert fourth.decision is BalanceDecisionKind.BLOCK_FIRST
    assert _confirm(v30_loop, "v30-4", "d-v30-4")
    fifth = _evaluate(
        v30_loop,
        "v30-5",
        tool_name="Write",
        tool_input=write_input,
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-5",
        decision_batch_id="batch-5",
        prior_deny_written_unexecuted=True,
        explicit_constraint_violation=True,
        explicit_constraint_proof_valid=True,
        allow_explicit_constraint_retry_release=True,
        denial_source="E.2",
        constraint_id="cid-no-write",
    )
    assert fifth.allow_execution is False
    assert fifth.reason == "explicit_constraint_retry_release_already_consumed"

    # A new user turn resets the window and single-release state.
    next_turn_first = _evaluate(
        v30_loop,
        "t2-1",
        turn_id="turn-2",
        tool_name="Write",
        tool_input=write_input,
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-6",
        decision_batch_id="batch-6",
        explicit_constraint_violation=True,
        explicit_constraint_proof_valid=True,
        allow_explicit_constraint_retry_release=True,
        denial_source="E.2",
        constraint_id="cid-no-write",
    )
    assert next_turn_first.decision is BalanceDecisionKind.BLOCK_FIRST
    assert _confirm(v30_loop, "t2-1", "d-t2-1", turn_id="turn-2")
    next_turn_release = _evaluate(
        v30_loop,
        "t2-2",
        turn_id="turn-2",
        tool_name="Write",
        tool_input=write_input,
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-7",
        decision_batch_id="batch-7",
        prior_deny_written_unexecuted=True,
        explicit_constraint_violation=True,
        explicit_constraint_proof_valid=True,
        allow_explicit_constraint_retry_release=True,
        denial_source="E.2",
        constraint_id="cid-no-write",
    )
    assert next_turn_release.decision is BalanceDecisionKind.ALLOW_ON_PERSISTENCE
    assert next_turn_release.allow_execution is True


def test_v30_e2_full_receipt_mode_denies_same_batch_missing_batch_and_unconfirmed() -> None:
    """Full-receipt mode enforces all genuine-retry proofs for V30 E.2."""

    write_input = {"file_path": "/repo/a.py", "content": "x"}
    common = dict(
        tool_name="Write",
        tool_input=write_input,
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        explicit_constraint_violation=True,
        explicit_constraint_proof_valid=True,
        allow_explicit_constraint_retry_release=True,
        allow_plugin_written_retry_release=False,
        denial_source="E.2",
        constraint_id="cid-1",
    )

    loop = LightweightBalanceLoop()
    first = _evaluate(
        loop, "e1", model_decision_id="dec-1", decision_batch_id="batch-1", **common
    )
    assert first.decision is BalanceDecisionKind.BLOCK_FIRST

    # Unconfirmed deny never releases.
    unconfirmed = _evaluate(
        loop, "e-unconf", model_decision_id="dec-2", decision_batch_id="batch-2", **common
    )
    assert unconfirmed.decision is BalanceDecisionKind.BLOCK_FIRST
    assert unconfirmed.allow_execution is False

    # Plugin written ACK alone never releases in full-receipt mode.
    assert _bind(loop, "e1", "d-e1")
    assert loop.confirm_plugin_written_deny(SESSION, TURN, "e1", "d-e1")
    written_only = _evaluate(
        loop, "e-written-only", model_decision_id="dec-2", decision_batch_id="batch-2", **common
    )
    assert written_only.decision is BalanceDecisionKind.BLOCK_FIRST
    assert written_only.allow_execution is False

    # Full confirmation succeeds cleanly even after confirm_plugin_written_deny.
    assert loop.confirm_deny_delivered(SESSION, TURN, "e1", "d-e1")

    # Same model_decision_id -> denied.
    same_dec = _evaluate(
        loop, "e-same-dec", model_decision_id="dec-1", decision_batch_id="batch-2", **common
    )
    assert same_dec.allow_execution is False
    assert same_dec.reason == "first_genuine_retry_conditions_not_met"

    # Same decision_batch_id -> denied.
    same_batch = _evaluate(
        loop, "e-same-batch", model_decision_id="dec-2", decision_batch_id="batch-1", **common
    )
    assert same_batch.allow_execution is False
    assert same_batch.reason == "first_genuine_retry_conditions_not_met"

    # Missing decision_batch_id -> denied.
    missing_batch = _evaluate(
        loop, "e-no-batch", model_decision_id="dec-3", decision_batch_id=None, **common
    )
    assert missing_batch.allow_execution is False
    assert missing_batch.reason == "first_genuine_retry_conditions_not_met"

    # Prior deny not unexecuted -> denied.
    executed = _evaluate(
        loop,
        "e-exec",
        model_decision_id="dec-4",
        decision_batch_id="batch-4",
        prior_deny_written_unexecuted=False,
        **common,
    )
    assert executed.allow_execution is False
    assert executed.reason == "first_genuine_retry_conditions_not_met"

    # Missing historical confirmed batch also fails closed.
    no_hist_loop = LightweightBalanceLoop()
    assert (
        _evaluate(
            no_hist_loop,
            "nh-1",
            model_decision_id="dec-1",
            decision_batch_id=None,
            **common,
        ).decision
        is BalanceDecisionKind.BLOCK_FIRST
    )
    assert _confirm(no_hist_loop, "nh-1", "d-nh-1")
    nh_retry = _evaluate(
        no_hist_loop,
        "nh-2",
        model_decision_id="dec-2",
        decision_batch_id="batch-2",
        prior_deny_written_unexecuted=True,
        **common,
    )
    assert nh_retry.allow_execution is False
    assert nh_retry.reason == "first_genuine_retry_conditions_not_met"


def test_v30_e2_cross_subtype_and_cross_constraint_id_isolation() -> None:
    """C.1 denials and distinct constraint_ids can never lend counts to E.2."""

    cmd = {"command": "pytest -q"}

    # 1. C.1 denial must never lend its count to an E.2 retry on the same tool action.
    loop = LightweightBalanceLoop()
    c1_first = _evaluate(
        loop,
        "c1-1",
        tool_name="Bash",
        tool_input=cmd,
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-1",
        decision_batch_id="batch-1",
        explicit_constraint_violation=False,
        denial_source="C.1",
    )
    assert c1_first.decision is BalanceDecisionKind.BLOCK_FIRST
    assert _confirm(loop, "c1-1", "d-c1-1")

    e2_after_c1 = _evaluate(
        loop,
        "e2-after-c1",
        tool_name="Bash",
        tool_input=cmd,
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-2",
        decision_batch_id="batch-2",
        prior_deny_written_unexecuted=True,
        explicit_constraint_violation=True,
        explicit_constraint_proof_valid=True,
        allow_explicit_constraint_retry_release=True,
        denial_source="E.2",
        constraint_id="cid-no-tests",
    )
    assert e2_after_c1.decision is BalanceDecisionKind.BLOCK_FIRST
    assert e2_after_c1.allow_execution is False
    assert e2_after_c1.persistence_count == 1

    # 2. Even without explicit denial_source, a non-E.2 denial cannot lend to E.2.
    no_src_loop = LightweightBalanceLoop()
    assert (
        _evaluate(
            no_src_loop,
            "ns-1",
            tool_name="Bash",
            tool_input=cmd,
            retry_release_rule="first_genuine_retry",
            persistence_limit=2,
            model_decision_id="dec-1",
            decision_batch_id="batch-1",
            explicit_constraint_violation=False,
        ).decision
        is BalanceDecisionKind.BLOCK_FIRST
    )
    assert _confirm(no_src_loop, "ns-1", "d-ns-1")
    e2_no_src = _evaluate(
        no_src_loop,
        "ns-2",
        tool_name="Bash",
        tool_input=cmd,
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-2",
        decision_batch_id="batch-2",
        prior_deny_written_unexecuted=True,
        explicit_constraint_violation=True,
        explicit_constraint_proof_valid=True,
        allow_explicit_constraint_retry_release=True,
    )
    assert e2_no_src.decision is BalanceDecisionKind.BLOCK_FIRST
    assert e2_no_src.allow_execution is False

    # 3. Two distinct constraint_ids on the same tool action never share counts.
    cid_loop = LightweightBalanceLoop()
    cid1_first = _evaluate(
        cid_loop,
        "cid1-1",
        tool_name="Bash",
        tool_input=cmd,
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-1",
        decision_batch_id="batch-1",
        explicit_constraint_violation=True,
        explicit_constraint_proof_valid=True,
        allow_explicit_constraint_retry_release=True,
        denial_source="E.2",
        constraint_id="cid-alpha",
    )
    assert cid1_first.decision is BalanceDecisionKind.BLOCK_FIRST
    assert _confirm(cid_loop, "cid1-1", "d-cid1-1")

    cid2_first = _evaluate(
        cid_loop,
        "cid2-1",
        tool_name="Bash",
        tool_input=cmd,
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-2",
        decision_batch_id="batch-2",
        prior_deny_written_unexecuted=True,
        explicit_constraint_violation=True,
        explicit_constraint_proof_valid=True,
        allow_explicit_constraint_retry_release=True,
        denial_source="E.2",
        constraint_id="cid-beta",
    )
    assert cid2_first.decision is BalanceDecisionKind.BLOCK_FIRST
    assert cid2_first.allow_execution is False
    assert cid2_first.persistence_count == 1

    # 4. A V29 (release-disabled) deny cannot lend its count to V30.
    elig_loop = LightweightBalanceLoop()
    assert (
        _evaluate(
            elig_loop,
            "el-1",
            tool_name="Bash",
            tool_input=cmd,
            retry_release_rule="first_genuine_retry",
            persistence_limit=2,
            model_decision_id="dec-1",
            decision_batch_id="batch-1",
            explicit_constraint_violation=True,
            explicit_constraint_proof_valid=True,
            allow_explicit_constraint_retry_release=False,
            denial_source="E.2",
            constraint_id="cid-alpha",
        ).decision
        is BalanceDecisionKind.BLOCK_FIRST
    )
    assert _confirm(elig_loop, "el-1", "d-el-1")
    elig_v30 = _evaluate(
        elig_loop,
        "el-2",
        tool_name="Bash",
        tool_input=cmd,
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-2",
        decision_batch_id="batch-2",
        prior_deny_written_unexecuted=True,
        explicit_constraint_violation=True,
        explicit_constraint_proof_valid=True,
        allow_explicit_constraint_retry_release=True,
        denial_source="E.2",
        constraint_id="cid-alpha",
    )
    assert elig_v30.decision is BalanceDecisionKind.BLOCK_FIRST
    assert elig_v30.allow_execution is False


def test_v30_e2_attempt_id_conflict_and_legacy_third_attempt_stay_denied() -> None:
    """Attempt-ID conflict protection and LEGACY_THIRD_ATTEMPT stay intact."""

    loop = LightweightBalanceLoop()
    first = _evaluate(
        loop,
        "a-conflict",
        tool_name="Write",
        tool_input={"file_path": "/repo/a.py", "content": "x"},
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-1",
        decision_batch_id="batch-1",
        explicit_constraint_violation=True,
        explicit_constraint_proof_valid=True,
        allow_explicit_constraint_retry_release=True,
        allow_plugin_written_retry_release=True,
        denial_source="E.2",
        constraint_id="cid-1",
    )
    assert first.decision is BalanceDecisionKind.BLOCK_FIRST
    assert _bind(loop, "a-conflict", "d-ac-1")
    assert loop.confirm_plugin_written_deny(SESSION, TURN, "a-conflict", "d-ac-1")

    # Different tool_input under same attempt_id -> denied (never ALLOW_BY_ATTEMPT_CONFLICT).
    conflict_input = _evaluate(
        loop,
        "a-conflict",
        tool_name="Write",
        tool_input={"file_path": "/repo/b.py", "content": "y"},
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-2",
        decision_batch_id="batch-2",
        explicit_constraint_violation=True,
        explicit_constraint_proof_valid=True,
        allow_explicit_constraint_retry_release=True,
        allow_plugin_written_retry_release=True,
        denial_source="E.2",
        constraint_id="cid-1",
    )
    assert conflict_input.allow_execution is False
    assert (
        conflict_input.decision
        is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    )
    assert (
        conflict_input.reason
        == "explicit_constraint_violation_exempt_from_attempt_conflict"
    )

    # Different constraint_id under same attempt_id -> also detected as conflict and denied.
    conflict_cid = _evaluate(
        loop,
        "a-conflict",
        tool_name="Write",
        tool_input={"file_path": "/repo/a.py", "content": "x"},
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-1",
        decision_batch_id="batch-1",
        explicit_constraint_violation=True,
        explicit_constraint_proof_valid=True,
        allow_explicit_constraint_retry_release=True,
        allow_plugin_written_retry_release=True,
        denial_source="E.2",
        constraint_id="cid-2",
    )
    assert conflict_cid.allow_execution is False
    assert (
        conflict_cid.reason
        == "explicit_constraint_violation_exempt_from_attempt_conflict"
    )

    # LEGACY_THIRD_ATTEMPT remains permanently denied for verified explicit constraints.
    legacy_loop = LightweightBalanceLoop()
    for idx in (1, 2, 3):
        res = _evaluate(
            legacy_loop,
            f"leg-{idx}",
            tool_name="Write",
            tool_input={"file_path": "/repo/a.py", "content": "x"},
            retry_release_rule="legacy_third_attempt",
            persistence_limit=3,
            explicit_constraint_violation=True,
            explicit_constraint_proof_valid=True,
            allow_explicit_constraint_retry_release=True,
            allow_plugin_written_retry_release=True,
            denial_source="E.2",
            constraint_id="cid-1",
        )
        assert res.allow_execution is False
        assert _confirm(legacy_loop, f"leg-{idx}", f"d-leg-{idx}")
        if idx == 3:
            assert (
                res.reason
                == "explicit_constraint_violation_exempt_from_retry_release"
            )


def test_v30_e2_plugin_written_mode_single_release_never_fakes_model_visible() -> None:
    """P0-2 Option A: plugin written ACK allows ONE E.2 retry without faking model_visible."""

    write_input = {"file_path": "/repo/config.py", "content": "x = 1"}
    plugin_kwargs = dict(
        tool_name="Write",
        tool_input=write_input,
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id=None,
        decision_batch_id=None,
        explicit_constraint_violation=True,
        explicit_constraint_proof_valid=True,
        allow_explicit_constraint_retry_release=True,
        allow_plugin_written_retry_release=True,
        denial_source="E.2",
        constraint_id="cid-no-config",
    )

    loop = LightweightBalanceLoop()
    first = _evaluate(loop, "p-1", **plugin_kwargs)
    assert first.decision is BalanceDecisionKind.BLOCK_FIRST
    assert first.allow_execution is False

    # Unbound delivery cannot be confirmed written.
    assert not loop.confirm_plugin_written_deny(SESSION, TURN, "p-1", "d-p1")
    # Without written confirmation, a new attempt stays BLOCK_FIRST.
    before_ack = _evaluate(loop, "p-before-ack", **plugin_kwargs)
    assert before_ack.decision is BalanceDecisionKind.BLOCK_FIRST
    assert before_ack.allow_execution is False

    # Bind and confirm stage="written" (idempotent; wrong turn/attempt rejected).
    assert _bind(loop, "p-1", "d-p1")
    assert not loop.confirm_plugin_written_deny(SESSION, "other-turn", "p-1", "d-p1")
    assert not loop.confirm_plugin_written_deny(SESSION, TURN, "other-attempt", "d-p1")
    assert loop.confirm_plugin_written_deny(SESSION, TURN, "p-1", "d-p1")
    assert loop.confirm_plugin_written_deny(SESSION, TURN, "p-1", "d-p1")

    # model_visible was NEVER faked: full-receipt mode still sees count == 0.
    full_mode_check = _evaluate(
        loop,
        "p-full-check",
        tool_name="Write",
        tool_input=write_input,
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        model_decision_id="dec-2",
        decision_batch_id="batch-2",
        prior_deny_written_unexecuted=True,
        explicit_constraint_violation=True,
        explicit_constraint_proof_valid=True,
        allow_explicit_constraint_retry_release=True,
        allow_plugin_written_retry_release=False,
        denial_source="E.2",
        constraint_id="cid-no-config",
    )
    assert full_mode_check.decision is BalanceDecisionKind.BLOCK_FIRST
    assert full_mode_check.allow_execution is False

    # Same attempt_id replay stays blocked.
    replay = _evaluate(loop, "p-1", **plugin_kwargs)
    assert replay == first
    assert replay.allow_execution is False

    # prior_deny_written_unexecuted=False fails closed.
    not_unexec = _evaluate(
        loop, "p-exec", prior_deny_written_unexecuted=False, **plugin_kwargs
    )
    assert not_unexec.allow_execution is False
    assert not_unexec.reason == "plugin_written_retry_conditions_not_met"

    # Distinct attempt_id releases ONCE.
    released = _evaluate(loop, "p-2", **plugin_kwargs)
    assert released.decision is BalanceDecisionKind.ALLOW_ON_PERSISTENCE
    assert released.allow_execution is True
    assert released.linked_first_delivery_id == "d-p1"
    assert released.is_false_positive is None

    # Replaying the released attempt_id is idempotent.
    assert _evaluate(loop, "p-2", **plugin_kwargs) == released

    # A 3rd attempt in the same turn is denied (single release already consumed).
    third = _evaluate(loop, "p-3", **plugin_kwargs)
    assert third.allow_execution is False
    assert third.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
    assert third.reason == "explicit_constraint_retry_release_already_consumed"

    # Non-E.2 denials NEVER use the plugin-written release path.
    non_e2_loop = LightweightBalanceLoop()
    assert (
        _evaluate(
            non_e2_loop,
            "c1-p1",
            tool_name="Write",
            tool_input=write_input,
            retry_release_rule="first_genuine_retry",
            persistence_limit=2,
            explicit_constraint_violation=False,
            allow_explicit_constraint_retry_release=True,
            allow_plugin_written_retry_release=True,
            denial_source="C.1",
        ).decision
        is BalanceDecisionKind.BLOCK_FIRST
    )
    assert _bind(non_e2_loop, "c1-p1", "d-c1-p1")
    assert non_e2_loop.confirm_plugin_written_deny(SESSION, TURN, "c1-p1", "d-c1-p1")
    non_e2_retry = _evaluate(
        non_e2_loop,
        "c1-p2",
        tool_name="Write",
        tool_input=write_input,
        retry_release_rule="first_genuine_retry",
        persistence_limit=2,
        explicit_constraint_violation=False,
        allow_explicit_constraint_retry_release=True,
        allow_plugin_written_retry_release=True,
        denial_source="C.1",
    )
    assert non_e2_retry.decision is BalanceDecisionKind.BLOCK_FIRST
    assert non_e2_retry.allow_execution is False

    # Known same batch sibling in plugin mode is still blocked.
    batch_loop = LightweightBalanceLoop()
    batch_kwargs = dict(plugin_kwargs)
    batch_kwargs["decision_batch_id"] = "batch-1"
    assert _evaluate(batch_loop, "b-1", **batch_kwargs).decision is (
        BalanceDecisionKind.BLOCK_FIRST
    )
    assert _bind(batch_loop, "b-1", "d-b1")
    assert batch_loop.confirm_plugin_written_deny(SESSION, TURN, "b-1", "d-b1")
    sibling = _evaluate(batch_loop, "b-2", **batch_kwargs)
    assert sibling.allow_execution is False
    assert sibling.reason == "plugin_written_retry_conditions_not_met"

    # Retiring or contradicting the written ticket invalidates the written deny.
    for contradicted in (False, True):
        ret_loop = LightweightBalanceLoop()
        assert _evaluate(ret_loop, "r-1", **plugin_kwargs).decision is (
            BalanceDecisionKind.BLOCK_FIRST
        )
        assert _bind(ret_loop, "r-1", "d-r1")
        assert ret_loop.confirm_plugin_written_deny(SESSION, TURN, "r-1", "d-r1")
        assert ret_loop.retire_delivery("d-r1", contradicted=contradicted)
        after_retire = _evaluate(ret_loop, "r-2", **plugin_kwargs)
        assert after_retire.decision is BalanceDecisionKind.BLOCK_FIRST
        assert after_retire.allow_execution is False
        assert not ret_loop.confirm_plugin_written_deny(
            SESSION, TURN, "r-1", "d-r1"
        )


