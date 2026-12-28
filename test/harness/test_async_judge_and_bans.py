"""V30 request-kind publication and deterministic E.2 enforcement."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

from src.engine.agent_adapters.normalized_bridge import normalized_graph_context
from src.engine.detection.redundancy.online_engine import OnlineDetectionSession
from src.engine.detection.redundancy.online_governor import _HOST_DIRECT_TOOLS, OnlineGovernor
from src.engine.detection.redundancy.online_runtime import build_stage25_policy
from src.engine.detection.redundancy.request_detection import RQ1Detector
from src.engine.detection.redundancy.user_bans import read_bans
from src.engine.modeling.observation.records import PendingCall, ReplayEvent


def _attach_judge(governor: OnlineGovernor, answer: Callable[[], str | None]) -> None:
    def verify_json(prompt: str, *, parse: Callable[[str], Any], reasoning: bool) -> Any:
        raw = answer()
        return parse(raw) if raw is not None else None

    governor._session.attach_semantics(SimpleNamespace(
        f6_client=SimpleNamespace(verify_json=verify_json), deadline=lambda: float("inf")
    ))


def _governor(host: str = "cursor") -> OnlineGovernor:
    policy = build_stage25_policy("W1-MATURE-V30")
    session = OnlineDetectionSession(
        normalized_graph_context(host, "linux"), session_id="session", policy=policy,
        detector=RQ1Detector(mode="structure-only"),
    )
    return OnlineGovernor(
        session, policy=policy, host_capabilities=frozenset({"pre_tool_deny"}),
        scope=(host, "run", "session", "main", 0),
    )


def _prompt(governor: OnlineGovernor, text: str, turn: int = 1) -> ReplayEvent:
    event = ReplayEvent(
        event_id=f"prompt-{turn}", trace_id="session", order_key=(turn,),
        kind="message", role="user", origin="human", content=text, cwd="/repo",
    )
    governor.handle_lifecycle_event(event)
    return event


def _join_prefetch(governor: OnlineGovernor, text: str) -> None:
    worker = governor.prefetch_request_kind_async(text)
    assert worker is not None
    worker.join(timeout=2)
    assert not worker.is_alive()


def _pre(governor: OnlineGovernor, tool: str, args: dict[str, str], attempt: int = 10):
    call_id = f"call-{attempt}"
    call = PendingCall(
        trace_id="session", call_id=call_id, original_call_id=None, message_index=attempt,
        call_index=0, tool_name_raw=tool, arguments_raw=json.dumps(args),
        arguments=args, argument_status="valid",
    )
    event = ReplayEvent(
        event_id=f"pre-{attempt}", trace_id="session", order_key=(attempt,),
        kind="tool_call", call_id=call_id, tool_name_raw=tool, arguments=args,
        argument_status="valid", cwd="/repo",
    )
    return governor.handle_pre_tool_call(
        turn_id=f"turn-{governor.intent_snapshot.request_epoch}", attempt_id=call_id,
        call=call, event=event, tool_name=tool, tool_input=args, cwd="/repo",
        path_platform="posix", is_final_deliverable=False,
    )


def _assert_denied(governor: OnlineGovernor, tool: str, path: str, attempt: int = 10) -> None:
    decision = _pre(governor, tool, {"file_path": path, "content": "changed"}, attempt)
    assert not decision.allow_execution
    assert decision.audit.policy_subtype == "E.2"


@pytest.mark.parametrize(("host", "tool"), [("antigravity", "write_file"), ("cursor", "Write")])
@pytest.mark.parametrize("failure", ["none", "timeout", "broken", "invalid-json", "malformed-bans"])
def test_explicit_floor_survives_judge_failure(host: str, tool: str, failure: str) -> None:
    def answer() -> str | None:
        if failure == "timeout":
            raise TimeoutError("test judge timed out")
        if failure == "broken":
            raise RuntimeError("test judge broke")
        return {"invalid-json": "{", "malformed-bans": '{"kind":"change","bans":42}'}.get(failure)

    governor = _governor(host)
    _attach_judge(governor, answer)
    text = "不要修改 config.py"
    _prompt(governor, text)
    _join_prefetch(governor, text)
    _assert_denied(governor, tool, "config.py")
    assert _pre(governor, tool, {"file_path": "app.py", "content": "changed"}, 11).allow_execution


@pytest.mark.parametrize("budget_ms", ["50", "0"])
def test_only_write_waits_and_late_result_still_merges(
    monkeypatch: pytest.MonkeyPatch, budget_ms: str,
) -> None:
    monkeypatch.setenv("TOKENGUARD_FIRST_WRITE_BAN_WAIT_MS", budget_ms)
    governor = _governor()
    started, release = threading.Event(), threading.Event()
    implicit = "Keep secrets.py pristine"
    explicit = "不要修改 config.py"
    assert not read_bans(implicit)

    def answer() -> str:
        started.set()
        assert release.wait(5)
        return json.dumps({"kind": "change", "bans": [
            {"kind": "write", "quote": implicit, "paths": ["secrets.py"]},
            {"kind": "write", "quote": explicit, "paths": ["config.py"]},
        ]})

    _attach_judge(governor, answer)
    text = f"{explicit}。 {implicit}."
    _prompt(governor, text)
    worker = governor.prefetch_request_kind_async(text)
    assert worker is not None
    try:
        assert started.wait(2)
        with governor._request_kind_cache_lock:
            (publication,) = governor._request_kind_inflight.values()
        waits = []
        real_wait = publication.wait

        def record_wait(timeout: float | None = None) -> bool:
            waits.append(timeout)
            return real_wait(timeout)

        monkeypatch.setattr(publication, "wait", record_wait)
        assert _pre(governor, "Read", {"file_path": "config.py"}, 8).allow_execution
        assert _pre(governor, "Glob", {"pattern": "*.py"}, 9).allow_execution
        _assert_denied(governor, "Write", "config.py")
        assert waits == []
        start = time.monotonic()
        governor._await_v30_bans("Write", {"file_path": "secrets.py"}, "/repo", "posix")
        assert time.monotonic() - start < 0.2
        if budget_ms == "50":
            (timeout,) = waits
            assert timeout is not None and 0 < timeout <= 0.05
        else:
            assert waits == []
        assert _pre(governor, "Write", {"file_path": "secrets.py", "content": "x"}, 11).allow_execution
        assert len(waits) == int(budget_ms != "0")
    finally:
        release.set()
        worker.join(timeout=2)
    assert {ban.quote for ban in governor.active_standing_bans()} == {explicit, implicit}
    assert len(governor.active_standing_bans()) == 2
    _assert_denied(governor, "Write", "secrets.py", 12)
    _assert_denied(governor, "Write", "config.py", 13)


def test_empty_semantic_bans_need_an_authorized_lift() -> None:
    governor = _governor()
    answer: dict[str, Any] = {"kind": "change", "bans": []}
    _attach_judge(governor, lambda: json.dumps(answer))
    turns = [
        ("Do not modify any files.", {}),
        ("Continue the review.", {"turn_relation": "modify", "lifted_scopes": ["no_write"]}),
        ("May we edit the files?", {"turn_relation": "lift_constraint", "lifted_scopes": ["no_write"]}),
    ]
    for turn, (text, fields) in enumerate(turns, start=1):
        answer.update(fields)
        _prompt(governor, text, turn)
        _join_prefetch(governor, text)
        assert governor.intent_snapshot.lifted_scopes == ()
        _assert_denied(governor, "Write", "config.py", 10 + turn)

    text = "You may edit files now."
    _prompt(governor, text, 4)
    _join_prefetch(governor, text)
    assert governor.intent_snapshot.lifted_scopes == ("no_write",)
    assert _pre(governor, "Write", {"file_path": "config.py", "content": "changed"}, 14).allow_execution


def test_request_kind_starts_prefetch_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOKENGUARD_FIRST_WRITE_BAN_WAIT_MS", "0")
    governor = _governor()
    text = "不要修改 config.py"
    event = _prompt(governor, text)
    started, release = threading.Event(), threading.Event()

    def answer() -> str:
        started.set()
        assert release.wait(5)
        return '{"kind":"change","bans":[]}'

    _attach_judge(governor, answer)
    try:
        assert governor._staged_request_kind(text, event=event, call_id="post") == "unclear"
        assert started.wait(2)
        _assert_denied(governor, "Write", "config.py")
    finally:
        release.set()
        _join_prefetch(governor, text)
    assert governor._staged_request_kind(text, event=event, call_id="next") == "change"


@pytest.mark.parametrize(("host", "names"), [
    ("antigravity", ("run_command", "read_file", "write_file", "edit_file", "grep_search", "find_by_name")),
    ("cursor", ("Shell", "Read", "Write", "Edit", "Grep", "Glob")),
])
def test_host_direct_tools(host: str, names: tuple[str, ...]) -> None:
    operations = ("shell", "file_read", "file_write", "file_edit", "search", "glob")
    assert _HOST_DIRECT_TOOLS[host] == dict(zip(operations, names, strict=True))


@pytest.mark.parametrize("tool", ["write_to_file", "replace_file_content", "multi_replace_file_content"])
def test_antigravity_ide_write_tools_enforced_by_e2(tool: str) -> None:
    governor = _governor("antigravity")
    _prompt(governor, "不要修改 config.py")
    _assert_denied(governor, tool, "config.py")
    assert _pre(governor, tool, {"file_path": "app.py", "content": "ok"}, 12).allow_execution


def test_slow_cli_zero_jank_nonblocking_and_cost_positive_gating() -> None:
    governor = _governor("codex")
    started = threading.Event()
    release = threading.Event()
    calls: list[str] = []

    def slow_verify(prompt: str, *, parse: Callable[[str], Any], reasoning: bool) -> Any:
        calls.append(prompt)
        started.set()
        assert release.wait(5)
        return parse(json.dumps({
            "kind": "change",
            "bans": [{"kind": "write", "quote": "Keep secrets.py pristine", "paths": ["secrets.py"]}],
        }))

    governor._session.attach_semantics(SimpleNamespace(
        f6_client=SimpleNamespace(verify_json=slow_verify, is_slow_cli=True),
        deadline=lambda: float("inf"),
        step_timeout_s=1e-9,
    ))
    # Trivial affirmative turn with no standing bans skips heavy host_cli dispatch.
    _prompt(governor, "Fix the typo in app.py", turn=1)
    assert not calls

    # Turn with prohibition cue dispatches asynchronously without blocking hooks.
    t0 = time.monotonic()
    _prompt(governor, "不要修改 config.py。 Keep secrets.py pristine.", turn=2)
    assert time.monotonic() - t0 < 0.15
    assert started.wait(2)
    try:
        # Explicit floor denies config.py in <150ms without waiting on slow CLI.
        t1 = time.monotonic()
        _assert_denied(governor, "Write", "config.py", 10)
        assert time.monotonic() - t1 < 0.15

        # Write to secrets.py does NOT stall waiting on slow CLI (0ms hook wait).
        t2 = time.monotonic()
        assert _pre(governor, "Write", {"file_path": "secrets.py", "content": "x"}, 11).allow_execution
        assert time.monotonic() - t2 < 0.15
    finally:
        release.set()
        worker = governor.prefetch_request_kind_async("不要修改 config.py。 Keep secrets.py pristine.")
        if worker is not None:
            worker.join(timeout=2)

    # Once background CLI completes, implicit ban is enforced on subsequent writes.
    _assert_denied(governor, "Write", "secrets.py", 12)


def test_slow_cli_gating_avoids_coding_false_triggers_and_soft_constraints() -> None:
    governor = _governor("codex")
    dispatched: list[str] = []

    def slow_verify(prompt: str, *, parse: Callable[[str], Any], reasoning: bool) -> Any:
        dispatched.append(prompt)
        return parse(json.dumps({
            "kind": "change",
            "constraints": ["verify with targeted tests"],
            "bans": [],
        }))

    governor._session.attach_semantics(SimpleNamespace(
        f6_client=SimpleNamespace(verify_json=slow_verify, is_slow_cli=True),
        deadline=lambda: float("inf"),
        step_timeout_s=1e-9,
    ))

    # Temporal "just" + "Inspect my change, re-export..., and include..." is a coding turn.
    _prompt(
        governor,
        "I just edited ledger/models.py in my IDE. Inspect my change, "
        "re-export format_entry_tag, and include a tags list. Verify with targeted tests.",
        turn=1,
    )
    assert not dispatched

    # Code-spec "never exceeds" / "never returns" is not a tool-execution ban.
    _prompt(
        governor,
        "Fix scheduler/retry.py so compute_backoff_delay never exceeds max_delay "
        "and never returns a negative delay.",
        turn=2,
    )
    assert not dispatched

    # Pure read-only review/question prompt DOES trigger slow CLI.
    _prompt(governor, "Review the fix in scheduler/retry.py and explain why it works.", turn=3)
    worker = governor.prefetch_request_kind_async(
        "Review the fix in scheduler/retry.py and explain why it works."
    )
    if worker is not None:
        worker.join(timeout=2)
    assert len(dispatched) == 1

    # Soft non-ban constraints from Turn 3 must NOT force slow CLI on Turn 4 coding prompt.
    _prompt(governor, "Extend ledger/invoicing.py with compute_invoice_total.", turn=4)
    assert len(dispatched) == 1

    # Explicit global no_write with no residual prohibition cues is already
    # enforced deterministically by read_bans() -> skip heavy host_cli dispatch.
    _prompt(governor, "Inspect ratelimit.py. Do NOT edit any files yet.", turn=5)
    assert governor.prefetch_request_kind_async(
        "Inspect ratelimit.py. Do NOT edit any files yet."
    ) is None
    assert len(dispatched) == 1
    _assert_denied(governor, "Write", "ratelimit.py", 20)

    # When an explicit standing ban still survives deterministic lifting
    # (ambiguous narrow prompt), follow-up coding turns DO dispatch to detect lifts.
    _prompt(governor, "Now implement the fix in ratelimit.py.", turn=6)
    worker6 = governor.prefetch_request_kind_async("Now implement the fix in ratelimit.py.")
    if worker6 is not None:
        worker6.join(timeout=2)
    assert len(dispatched) == 2

    # When a provisional explicit ban IS lifted deterministically by an explicit
    # edit+test pivot, neither Turn 1 nor Turn 2 dispatches slow CLI (0 aux tokens).
    gov_pivot = _governor("codex")
    pivot_dispatched: list[str] = []

    def slow_pivot(prompt: str, *, parse: Callable[[str], Any], reasoning: bool) -> Any:
        pivot_dispatched.append(prompt)
        return parse(json.dumps({"kind": "change", "bans": []}))

    gov_pivot._session.attach_semantics(SimpleNamespace(
        f6_client=SimpleNamespace(verify_json=slow_pivot, is_slow_cli=True),
        deadline=lambda: float("inf"),
        step_timeout_s=1e-9,
    ))
    _prompt(gov_pivot, "Inspect a.py and b.py and explain the bugs. Do NOT edit any files yet.", turn=1)
    assert not pivot_dispatched
    _assert_denied(gov_pivot, "Write", "a.py", 30)
    _prompt(gov_pivot, "Now implement the fix in a.py and add targeted unit tests.", turn=2)
    assert not pivot_dispatched
    assert _pre(gov_pivot, "Write", {"file_path": "a.py", "content": "fixed"}, 31).allow_execution

    # Mixed explicit + implicit ban still dispatches slow CLI for residual cue.
    _prompt(gov_pivot, "Do NOT edit config.py. Keep secrets.py pristine.", turn=3)
    worker_mix = gov_pivot.prefetch_request_kind_async(
        "Do NOT edit config.py. Keep secrets.py pristine."
    )
    if worker_mix is not None:
        worker_mix.join(timeout=2)
    assert len(pivot_dispatched) == 1

    # Passive observe/off suppression flag blocks slow CLI even on prohibition prompts.
    governor._suppress_slow_cli_prefetch = True
    _prompt(governor, "Do not touch anything in config.py.", turn=7)
    assert len(dispatched) == 2


def test_slow_cli_dispatches_turn2_to_lift_prior_llm_structured_ban() -> None:
    """Turn 1 LLM-published structured_bans must still trigger Turn 2 slow CLI for lifts."""
    gov = _governor("codex")
    dispatched: list[str] = []
    t1_done = threading.Event()
    t2_done = threading.Event()

    def slow_cli(prompt: str, *, parse: Callable[[str], Any], reasoning: bool) -> Any:
        dispatched.append(prompt)
        if len(dispatched) == 1:
            result = parse(json.dumps({
                "kind": "change",
                "bans": [
                    {
                        "kind": "write",
                        "quote": "Keep secrets.py pristine",
                        "paths": ["secrets.py"],
                    }
                ],
            }))
            t1_done.set()
            return result
        result = parse(json.dumps({
            "kind": "change",
            "bans": [],
            "turn_relation": "lift_constraint",
            "lifted_scopes": ["secrets.py"],
        }))
        t2_done.set()
        return result

    gov._session.attach_semantics(SimpleNamespace(
        f6_client=SimpleNamespace(verify_json=slow_cli, is_slow_cli=True),
        deadline=lambda: float("inf"),
    ))

    t1 = "Keep secrets.py pristine while refactoring app.py."
    _prompt(gov, t1, turn=1)
    assert t1_done.wait(2)
    w1 = gov.prefetch_request_kind_async(t1)
    if w1 is not None:
        w1.join(timeout=2)
    assert len(dispatched) == 1
    _assert_denied(gov, "Write", "secrets.py", 40)

    # Turn 2 natural lift phrasing MUST dispatch slow CLI so structured_bans clears.
    t2 = "Now update secrets.py with the rotated key."
    _prompt(gov, t2, turn=2)
    assert t2_done.wait(2)
    w2 = gov.prefetch_request_kind_async(t2)
    if w2 is not None:
        w2.join(timeout=2)
    gov._apply_published_intent_snapshot()
    assert len(dispatched) == 2
    assert _pre(gov, "Write", {"file_path": "secrets.py", "content": "rotated"}, 41).allow_execution
    assert not gov.intent_snapshot.structured_bans
