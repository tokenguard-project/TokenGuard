"""Stage 2 judgment: only the call right after a proven intervention.

The decision order is readable from these cases: not the single next call
-> unknown; a real failure -> next_tool_error; same context and the same
strict identity (or the same single effective identity with the effective
directory proven unchanged) -> retry_after_intervention; otherwise
no_signal when the call completed, unknown when it did not.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.engine.balance import followup
from src.engine.balance.followup import (
    NEXT_TOOL_ERROR,
    NO_SIGNAL,
    RETRY_AFTER_INTERVENTION,
    UNKNOWN,
    InterventionFact,
    NextCall,
    classify_next_call,
    command_identity,
)

CWD = "D:/work/task"


def _intervention(command: str = "pytest -q", *, cwd: str | None = CWD) -> InterventionFact:
    identity = command_identity("Bash", command)
    assert identity is not None
    return InterventionFact(
        host_session_id="host-1",
        turn=1,
        call_id="toolu_a",
        source="hook_deny",
        identity=identity,
        cwd=cwd,
        deny_text="原文",
        revision="rev-1",
    )


def _next(
    command: str | None = "pytest -q",
    *,
    tool_name: str = "Bash",
    outcome: str = "success",
    cwd: str | None = CWD,
    turn: int = 1,
    host_session_id: str = "host-1",
    call_id: str = "toolu_b",
    single_next: bool = True,
) -> NextCall:
    return NextCall(
        host_session_id=host_session_id,
        turn=turn,
        call_id=call_id,
        identity=command_identity(tool_name, command) if command else None,
        cwd=cwd,
        outcome=outcome,  # type: ignore[arg-type]
        single_next=single_next,
    )


def test_same_strict_identity_is_a_retry() -> None:
    assert classify_next_call(_intervention(), _next()) == RETRY_AFTER_INTERVENTION


def test_supervised_tool_and_bash_share_the_strict_identity() -> None:
    call = _next(tool_name="mcp__q_cleanup__supervised_execute")
    assert classify_next_call(_intervention(), call) == RETRY_AFTER_INTERVENTION


def test_single_effective_identity_with_stable_directory_is_a_retry() -> None:
    fact = _intervention("python mirror.py")
    call = _next("python mirror.py | od -c")
    assert fact.identity.strict != call.identity.strict
    assert classify_next_call(fact, call) == RETRY_AFTER_INTERVENTION


def test_a_dropped_cd_leaves_the_effective_directory_unproven() -> None:
    # v5 drops the cd, so the effective identities agree -- but the launch
    # directory no longer proves the script ran in the same place.
    fact = _intervention("pytest -q")
    call = _next("cd sub && pytest -q")
    assert fact.identity.effective == call.identity.effective
    assert call.identity.directory_stable is False
    assert classify_next_call(fact, call) == NO_SIGNAL


def test_a_different_launch_directory_is_not_a_retry() -> None:
    assert classify_next_call(_intervention(), _next(cwd="D:/work/other")) == NO_SIGNAL


def test_an_unknown_launch_directory_is_not_a_retry() -> None:
    assert classify_next_call(_intervention(), _next(cwd=None)) == NO_SIGNAL


def test_changed_arguments_are_not_a_retry() -> None:
    fact = _intervention("pytest -q tests/a.py")
    assert classify_next_call(fact, _next("pytest -q tests/b.py")) == NO_SIGNAL


def test_multi_invocation_has_no_effective_identity_and_abstains() -> None:
    fact = _intervention("make")
    call = _next("make && make test")
    assert call.identity.effective is None
    assert classify_next_call(fact, call) == NO_SIGNAL


def test_shared_prefix_or_same_file_is_not_a_retry() -> None:
    fact = _intervention("git log --oneline")
    assert classify_next_call(fact, _next("git log --stat")) == NO_SIGNAL


def test_read_and_write_tools_get_no_command_identity() -> None:
    assert command_identity("Read", "a.py") is None
    assert command_identity("Write", "echo hi") is None
    assert command_identity("Bash", "   ") is None
    assert command_identity("Bash", None) is None


def test_a_real_error_wins_over_a_retry() -> None:
    call = _next(outcome="error")
    assert classify_next_call(_intervention(), call) == NEXT_TOOL_ERROR


def test_a_real_error_on_an_unrelated_call_is_still_an_error() -> None:
    call = _next("ls", outcome="error")
    assert classify_next_call(_intervention(), call) == NEXT_TOOL_ERROR


def test_our_own_rejection_is_not_an_error() -> None:
    assert classify_next_call(_intervention(), _next(outcome="intervened")) == (
        RETRY_AFTER_INTERVENTION
    )
    assert classify_next_call(_intervention(), _next("ls", outcome="intervened")) == UNKNOWN


def test_host_cancel_and_undecodable_are_not_errors() -> None:
    for outcome in ("host_cancelled", "undecodable"):
        assert classify_next_call(_intervention(), _next("ls", outcome=outcome)) == UNKNOWN


def test_a_plain_success_is_no_signal_not_a_safety_proof() -> None:
    assert classify_next_call(_intervention(), _next("ls")) == NO_SIGNAL


def test_a_call_without_a_result_is_unknown() -> None:
    assert classify_next_call(_intervention(), _next("ls", outcome="pending")) == UNKNOWN
    assert classify_next_call(_intervention(), _next(None, tool_name="Read")) == NO_SIGNAL


@pytest.mark.parametrize(
    "overrides",
    [
        {"turn": 2},
        {"host_session_id": "host-2"},
        {"call_id": "toolu_a"},
        {"single_next": False},
    ],
)
def test_anything_but_the_single_next_call_is_unknown(overrides) -> None:
    call = _next(**overrides)
    assert classify_next_call(_intervention(), call) == UNKNOWN


def test_the_judgment_does_not_recompute_the_seven_attributes() -> None:
    source = Path(followup.__file__).read_text(encoding="utf-8")
    assert "balance.safety" not in source
    assert "balance.registry" not in source
    assert "live_repeat" not in source
